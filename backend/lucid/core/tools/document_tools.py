"""内置文档读取与编撰生成工具：Word (.docx/.doc)、PDF (.pdf) 与 Markdown (.md)。

能力覆盖：
1. `read_document`：本地解析 .docx（保留段落/标题/表格顺序）、.pdf（按页提取 + 目录 + 扫描件自动回退 DeepSeek OCR）、
   .doc/.ppt/.pptx/图片（支持自动回退 DeepSeek OCR）与 .md/.txt。
2. `generate_docx_document`：将结构化 Markdown 编撰为支持中文字体、标题层级、表格、代码块与页码的专业 Word (.docx)。
3. `edit_docx_document`：对现有 .docx 文档做占位符/关键字批量替换（保留样式）与末尾追加 Markdown 章节。
4. `generate_pdf_document`：基于 PyMuPDF Story + 系统/内置中文字体，将 Markdown 编撰渲染为排版精美的中文 PDF。
5. `generate_markdown_document`：编撰结构化 Markdown 文档（可选 YAML Frontmatter 与自动生成目录 TOC）。
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from html import escape as html_escape
import io
import logging
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any, Callable, Literal, Optional

import httpx
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from lucid.config import AppSettings, WorkspacePaths
from lucid.mcp import ToolDescriptor
from lucid.schemas import RiskLevel

from .deepseek_tools import call_deepseek_ocr, resolve_deepseek_credentials
from .file_access import (
    OutputLocation,
    extract_tool_context,
    resolve_output_location,
    resolve_readable_file,
)

logger = logging.getLogger("lucid.core.tools.document")

_OCR_FALLBACK_EXTENSIONS = frozenset(
    {".doc", ".ppt", ".pptx", ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
)
_TEXT_DOC_EXTENSIONS = frozenset({".md", ".markdown", ".txt", ".rst", ".csv", ".json", ".yaml", ".yml"})
_INLINE_TOKEN_RE = re.compile(
    r"(`[^`\n]+`|\*\*[^*\n]+\*\*|__[^_\n]+__|\*[^*\n]+\*|\[[^\]\n]+\]\([^)\n]+\))"
)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_UL_RE = re.compile(r"^(\s*)[-*+]\s+(.+)$")
_OL_RE = re.compile(r"^(\s*)\d+[.)]\s+(.+)$")
_HR_RE = re.compile(r"^\s*([-*_])\s*\1\s*\1+\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$")


def _mirror_if_needed(loc: OutputLocation) -> None:
    if loc.mirror_path is not None and loc.primary_path.is_file():
        loc.mirror_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(loc.primary_path, loc.mirror_path)


def _format_output_summary(
    *,
    kind_label: str,
    loc: OutputLocation,
    extra_lines: Optional[list[str]] = None,
) -> str:
    size_bytes = loc.primary_path.stat().st_size if loc.primary_path.is_file() else 0
    size_str = f"{size_bytes / 1024:.1f} KB" if size_bytes >= 1024 else f"{size_bytes} B"
    scope_desc = "当前绑定本地工作区" if loc.storage_scope == "workspace" else "当前会话导出文件目录"
    lines = [
        f"已生成 {kind_label}：`{loc.display_path}`（{size_str}）",
        f"- 存储位置（{scope_desc}）：`{loc.primary_path}`",
    ]
    if extra_lines:
        lines.extend(extra_lines)
    if loc.download_url:
        lines.append(f"- 快捷下载/打开：[{loc.primary_path.name}]({loc.download_url})")
    return "\n".join(lines)


# ==============================================================================
# 一、文档读取实现（.docx / .pdf / .md / .txt + 扫描件/.doc 自动回退 DeepSeek OCR）
# ==============================================================================


def _read_docx_blocks(file_path: Path) -> tuple[list[str], dict[str, int]]:
    """按文档正文真实顺序提取 .docx 段落、标题与表格，并转为易读 Markdown 块。"""
    from docx import Document
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(str(file_path))
    blocks: list[str] = []
    para_count = 0
    table_count = 0

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            text = para.text.strip()
            if not text:
                continue
            para_count += 1
            style_name = (para.style.name if para.style is not None else "") or ""
            low_style = style_name.lower()
            prefix = ""
            if "heading 1" in low_style or "标题 1" in style_name or low_style == "title":
                prefix = "# "
            elif "heading 2" in low_style or "标题 2" in style_name or low_style == "subtitle":
                prefix = "## "
            elif "heading 3" in low_style or "标题 3" in style_name:
                prefix = "### "
            elif "heading 4" in low_style or "标题 4" in style_name:
                prefix = "#### "
            elif "list" in low_style or "列表" in style_name:
                prefix = "- "
            blocks.append(f"{prefix}{text}")
        elif isinstance(child, CT_Tbl):
            tbl = Table(child, doc)
            rows_data: list[list[str]] = []
            for row in tbl.rows:
                cells = [" ".join(cell.text.split()).replace("|", "\\|") for cell in row.cells]
                if any(cells):
                    rows_data.append(cells)
            if not rows_data:
                continue
            table_count += 1
            col_n = max(len(r) for r in rows_data)
            padded = [r + [""] * (col_n - len(r)) for r in rows_data]
            md_rows = [
                "| " + " | ".join(padded[0]) + " |",
                "| " + " | ".join("---" for _ in range(col_n)) + " |",
            ]
            for r in padded[1:]:
                md_rows.append("| " + " | ".join(r) + " |")
            blocks.append("\n".join(md_rows))

    # 提取非空页眉/页脚摘要（去重）
    hf_notes: list[str] = []
    seen_hf: set[str] = set()
    for sec in doc.sections:
        for label, part in (("页眉", sec.header), ("页脚", sec.footer)):
            if part is None:
                continue
            hf_text = " ".join(p.text.strip() for p in part.paragraphs if p.text.strip()).strip()
            if hf_text and hf_text not in seen_hf:
                seen_hf.add(hf_text)
                hf_notes.append(f"[{label}] {hf_text}")
    if hf_notes:
        blocks.insert(0, " / ".join(hf_notes))

    return blocks, {"paragraphs": para_count, "tables": table_count}


def _read_pdf_pages(
    file_path: Path,
    *,
    start_page: int,
    end_page: Optional[int],
) -> dict[str, Any]:
    """使用 PyMuPDF 按页提取 PDF 文本、目录与扫描件特征判断。"""
    import pymupdf

    with pymupdf.open(str(file_path)) as doc:
        total_pages = len(doc)
        metadata = doc.metadata or {}
        toc = doc.get_toc(simple=True) or []
        if total_pages == 0:
            return {
                "total_pages": 0,
                "start_page": 1,
                "end_page": 0,
                "metadata": metadata,
                "toc": [],
                "pages": [],
                "looks_scanned": False,
            }

        safe_start = max(1, min(start_page, total_pages))
        safe_end = (
            min(total_pages, safe_start + 19)
            if end_page is None
            else max(safe_start, min(end_page, total_pages))
        )

        pages_out: list[tuple[int, str]] = []
        non_ws_chars = 0
        image_pages = 0
        for pno in range(safe_start, safe_end + 1):
            page = doc[pno - 1]
            txt = (page.get_text("text") or "").strip()
            non_ws_chars += len("".join(txt.split()))
            if page.get_images(full=False):
                image_pages += 1
            pages_out.append((pno, txt))

        avg_chars = non_ws_chars / max(1, len(pages_out))
        looks_scanned = (non_ws_chars == 0) or (avg_chars < 25 and image_pages > 0)
        return {
            "total_pages": total_pages,
            "start_page": safe_start,
            "end_page": safe_end,
            "metadata": metadata,
            "toc": toc[:25],
            "pages": pages_out,
            "looks_scanned": looks_scanned,
        }


def _read_plain_document(
    file_path: Path,
    *,
    start_page: int,
    end_page: Optional[int],
    lines_per_page: int = 150,
) -> tuple[str, int, int, int]:
    raw = file_path.read_bytes()
    if b"\x00" in raw[:4096]:
        raise ValueError(f"文件 `{file_path.name}` 包含二进制空字节，请确认格式或改用 `ocr_document`。")
    text: Optional[str] = None
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        text = raw.decode("utf-8", errors="replace")

    lines = text.splitlines()
    total_lines = len(lines)
    if total_lines == 0:
        return "(空文件)", 0, 1, 0

    start_line = max(1, (max(1, start_page) - 1) * lines_per_page + 1)
    if start_line > total_lines:
        start_line = max(1, total_lines - lines_per_page + 1)
    if end_page is not None:
        end_line = min(total_lines, max(start_page, end_page) * lines_per_page)
    else:
        end_line = min(total_lines, start_line + lines_per_page * 2 - 1)

    numbered = [f"{idx:>5} | {lines[idx - 1]}" for idx in range(start_line, end_line + 1)]
    return "\n".join(numbered), total_lines, start_line, end_line


# ==============================================================================
# 二、Word (.docx) 编撰与修订（完整 Markdown 块级 + 行内排版 + 中文字体设置）
# ==============================================================================


def _apply_east_asia_font(run: Any, font_name: str, *, size_pt: Optional[float] = None, bold: Optional[bool] = None, italic: Optional[bool] = None, color_rgb: Optional[tuple[int, int, int]] = None) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt, RGBColor

    run.font.name = font_name
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:eastAsia"), font_name)
    rfonts.set(qn("w:ascii"), font_name)
    rfonts.set(qn("w:hAnsi"), font_name)
    if size_pt is not None:
        run.font.size = Pt(size_pt)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color_rgb is not None:
        run.font.color.rgb = RGBColor(*color_rgb)


def _set_cell_shading(cell: Any, fill_hex: str) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    tc_pr.append(shd)


def _set_paragraph_left_border(paragraph: Any, color_hex: str = "94A3B8", sz: str = "18") -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    ppr = paragraph._p.get_or_add_pPr()
    pbdr = OxmlElement("w:pBdr")
    left = OxmlElement("w:left")
    left.set(qn("w:val"), "single")
    left.set(qn("w:sz"), sz)
    left.set(qn("w:space"), "8")
    left.set(qn("w:color"), color_hex)
    pbdr.append(left)
    ppr.append(pbdr)


def _set_paragraph_bottom_border(paragraph: Any, color_hex: str = "CBD5E1", sz: str = "6") -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    ppr = paragraph._p.get_or_add_pPr()
    pbdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), sz)
    bottom.set(qn("w:space"), "4")
    bottom.set(qn("w:color"), color_hex)
    pbdr.append(bottom)
    ppr.append(pbdr)


def _add_page_number_footer(section: Any, font_name: str) -> None:
    """在 Word 页脚写入原生动态页码：第 X 页 / 共 Y 页。"""
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    footer = section.footer
    para = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER

    def _add_field(field_name: str) -> None:
        r = para.add_run()
        _apply_east_asia_font(r, font_name, size_pt=9, color_rgb=(120, 125, 135))
        fld_begin = OxmlElement("w:fldChar")
        fld_begin.set(qn("w:fldCharType"), "begin")
        instr = OxmlElement("w:instrText")
        instr.set(qn("xml:space"), "preserve")
        instr.text = f" {field_name} "
        fld_sep = OxmlElement("w:fldChar")
        fld_sep.set(qn("w:fldCharType"), "separate")
        fld_end = OxmlElement("w:fldChar")
        fld_end.set(qn("w:fldCharType"), "end")
        r._r.append(fld_begin)
        r._r.append(instr)
        r._r.append(fld_sep)
        r._r.append(fld_end)

    r1 = para.add_run("第 ")
    _apply_east_asia_font(r1, font_name, size_pt=9, color_rgb=(120, 125, 135))
    _add_field("PAGE")
    r2 = para.add_run(" 页 / 共 ")
    _apply_east_asia_font(r2, font_name, size_pt=9, color_rgb=(120, 125, 135))
    _add_field("NUMPAGES")
    r3 = para.add_run(" 页")
    _apply_east_asia_font(r3, font_name, size_pt=9, color_rgb=(120, 125, 135))


def _add_inline_markdown_runs(
    paragraph: Any,
    text: str,
    *,
    font_name: str,
    base_size_pt: float = 10.5,
    base_color: tuple[int, int, int] = (30, 41, 59),
    base_bold: bool = False,
    base_italic: bool = False,
) -> None:
    """解析行内 **粗体** / *斜体* / `代码` / [文字](链接) 并追加到 Word 段落。"""
    pos = 0
    for match in _INLINE_TOKEN_RE.finditer(text):
        if match.start() > pos:
            r = paragraph.add_run(text[pos : match.start()])
            _apply_east_asia_font(
                r, font_name, size_pt=base_size_pt, bold=base_bold, italic=base_italic, color_rgb=base_color
            )
        token = match.group(0)
        if token.startswith("`") and token.endswith("`"):
            r = paragraph.add_run(token[1:-1])
            _apply_east_asia_font(
                r, "Consolas", size_pt=max(8.5, base_size_pt - 1.0), color_rgb=(180, 35, 24)
            )
        elif (token.startswith("**") and token.endswith("**")) or (
            token.startswith("__") and token.endswith("__")
        ):
            r = paragraph.add_run(token[2:-2])
            _apply_east_asia_font(
                r, font_name, size_pt=base_size_pt, bold=True, italic=base_italic, color_rgb=base_color
            )
        elif token.startswith("*") and token.endswith("*"):
            r = paragraph.add_run(token[1:-1])
            _apply_east_asia_font(
                r, font_name, size_pt=base_size_pt, bold=base_bold, italic=True, color_rgb=base_color
            )
        elif token.startswith("[") and "](" in token and token.endswith(")"):
            sep_idx = token.index("](")
            label = token[1:sep_idx]
            href = token[sep_idx + 2 : -1]
            r = paragraph.add_run(f"{label} ({href})" if href and href != label else label)
            _apply_east_asia_font(
                r, font_name, size_pt=base_size_pt, bold=base_bold, color_rgb=(29, 78, 216)
            )
        pos = match.end()

    if pos < len(text):
        r = paragraph.add_run(text[pos:])
        _apply_east_asia_font(
            r, font_name, size_pt=base_size_pt, bold=base_bold, italic=base_italic, color_rgb=base_color
        )


def _split_md_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _append_markdown_to_docx(doc: Any, markdown_content: str, *, font_name: str) -> int:
    """将 Markdown 正文渲染追加到 python-docx Document 对象，返回写入的块数量。"""
    from docx.shared import Cm, Pt

    lines = (markdown_content or "").replace("\r\n", "\n").split("\n")
    idx = 0
    total = len(lines)
    blocks_written = 0

    heading_sizes = {1: 16.0, 2: 14.0, 3: 12.0, 4: 11.0, 5: 10.5, 6: 10.5}
    heading_colors = {
        1: (15, 23, 42),
        2: (30, 58, 95),
        3: (51, 65, 85),
        4: (71, 85, 105),
    }

    while idx < total:
        line = lines[idx]
        stripped = line.strip()
        if not stripped:
            idx += 1
            continue

        # 1. 围栏代码块
        if stripped.startswith("```"):
            code_lines: list[str] = []
            idx += 1
            while idx < total and not lines[idx].strip().startswith("```"):
                code_lines.append(lines[idx])
                idx += 1
            if idx < total:
                idx += 1
            tbl = doc.add_table(rows=1, cols=1)
            tbl.style = "Table Grid"
            cell = tbl.cell(0, 0)
            _set_cell_shading(cell, "F8FAFC")
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.15
            run = p.add_run("\n".join(code_lines) or " ")
            _apply_east_asia_font(run, "Consolas", size_pt=9.0, color_rgb=(30, 41, 59))
            blocks_written += 1
            continue

        # 2. 标题 (# ~ ######)
        h_match = _HEADING_RE.match(stripped)
        if h_match:
            level = min(4, len(h_match.group(1)))
            heading_text = h_match.group(2).strip()
            p = doc.add_heading(level=level)
            p.paragraph_format.space_before = Pt(12 if level <= 2 else 8)
            p.paragraph_format.space_after = Pt(4)
            _add_inline_markdown_runs(
                p,
                heading_text,
                font_name=font_name,
                base_size_pt=heading_sizes.get(level, 11.0),
                base_color=heading_colors.get(level, (30, 41, 59)),
                base_bold=True,
            )
            blocks_written += 1
            idx += 1
            continue

        # 3. 水平分割线
        if _HR_RE.match(stripped):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            _set_paragraph_bottom_border(p)
            blocks_written += 1
            idx += 1
            continue

        # 4. Markdown 表格
        if "|" in stripped and idx + 1 < total and _TABLE_SEP_RE.match(lines[idx + 1]):
            header_cells = _split_md_table_row(stripped)
            idx += 2
            body_rows: list[list[str]] = []
            while idx < total and "|" in lines[idx] and lines[idx].strip():
                body_rows.append(_split_md_table_row(lines[idx]))
                idx += 1
            col_count = max([len(header_cells)] + [len(r) for r in body_rows] + [1])
            all_rows = [header_cells] + body_rows
            table = doc.add_table(rows=len(all_rows), cols=col_count)
            table.style = "Table Grid"
            for r_idx, row_vals in enumerate(all_rows):
                padded = row_vals + [""] * (col_count - len(row_vals))
                for c_idx, cell_text in enumerate(padded[:col_count]):
                    cell = table.cell(r_idx, c_idx)
                    if r_idx == 0:
                        _set_cell_shading(cell, "E2E8F0")
                    elif r_idx % 2 == 0:
                        _set_cell_shading(cell, "F8FAFC")
                    p = cell.paragraphs[0]
                    p.paragraph_format.space_before = Pt(3)
                    p.paragraph_format.space_after = Pt(3)
                    _add_inline_markdown_runs(
                        p,
                        cell_text,
                        font_name=font_name,
                        base_size_pt=9.5,
                        base_color=(15, 23, 42) if r_idx == 0 else (30, 41, 59),
                        base_bold=(r_idx == 0),
                    )
            blocks_written += 1
            continue

        # 5. 引用块 (>)
        if stripped.startswith(">"):
            quote_lines: list[str] = []
            while idx < total and lines[idx].strip().startswith(">"):
                quote_lines.append(lines[idx].strip().lstrip(">").strip())
                idx += 1
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.8)
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.line_spacing = 1.35
            _set_paragraph_left_border(p)
            _add_inline_markdown_runs(
                p,
                "\n".join(quote_lines),
                font_name=font_name,
                base_size_pt=10.0,
                base_color=(71, 85, 105),
                base_italic=True,
            )
            blocks_written += 1
            continue

        # 6. 无序列表
        ul_match = _UL_RE.match(line)
        if ul_match:
            indent_spaces = len(ul_match.group(1).replace("\t", "    "))
            item_text = ul_match.group(2).strip()
            p = doc.add_paragraph(style="List Bullet")
            if indent_spaces >= 2:
                p.paragraph_format.left_indent = Cm(0.8 + min(indent_spaces // 2, 3) * 0.6)
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.35
            _add_inline_markdown_runs(p, item_text, font_name=font_name, base_size_pt=10.5)
            blocks_written += 1
            idx += 1
            continue

        # 7. 有序列表
        ol_match = _OL_RE.match(line)
        if ol_match:
            indent_spaces = len(ol_match.group(1).replace("\t", "    "))
            item_text = ol_match.group(2).strip()
            p = doc.add_paragraph(style="List Number")
            if indent_spaces >= 2:
                p.paragraph_format.left_indent = Cm(0.8 + min(indent_spaces // 2, 3) * 0.6)
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.35
            _add_inline_markdown_runs(p, item_text, font_name=font_name, base_size_pt=10.5)
            blocks_written += 1
            idx += 1
            continue

        # 8. 普通段落（合并连续非特殊文本行）
        para_lines = [stripped]
        idx += 1
        while idx < total:
            nxt = lines[idx]
            nxt_s = nxt.strip()
            if (
                not nxt_s
                or nxt_s.startswith("```")
                or nxt_s.startswith(">")
                or _HEADING_RE.match(nxt_s)
                or _HR_RE.match(nxt_s)
                or _UL_RE.match(nxt)
                or _OL_RE.match(nxt)
                or ("|" in nxt_s and idx + 1 < total and _TABLE_SEP_RE.match(lines[idx + 1]))
            ):
                break
            para_lines.append(nxt_s)
            idx += 1
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.line_spacing = 1.45
        _add_inline_markdown_runs(p, " ".join(para_lines), font_name=font_name, base_size_pt=10.5)
        blocks_written += 1

    return blocks_written


def _build_docx_sync(
    output_path: Path,
    *,
    markdown_content: str,
    title: str,
    subtitle: str,
    header_text: str,
    font_name: str,
) -> dict[str, int]:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Cm, Pt

    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.54)
    sec.bottom_margin = Cm(2.54)
    sec.left_margin = Cm(2.54)
    sec.right_margin = Cm(2.54)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = font_name
    normal_style.font.size = Pt(10.5)

    if header_text.strip():
        hdr_p = sec.header.paragraphs[0]
        hdr_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hr = hdr_p.add_run(header_text.strip())
        _apply_east_asia_font(hr, font_name, size_pt=9.0, color_rgb=(120, 125, 135))

    _add_page_number_footer(sec, font_name)

    if title.strip():
        tp = doc.add_paragraph()
        tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        tp.paragraph_format.space_before = Pt(6)
        tp.paragraph_format.space_after = Pt(6)
        tr = tp.add_run(title.strip())
        _apply_east_asia_font(tr, font_name, size_pt=20.0, bold=True, color_rgb=(15, 23, 42))

    if subtitle.strip():
        sp = doc.add_paragraph()
        sp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        sp.paragraph_format.space_before = Pt(0)
        sp.paragraph_format.space_after = Pt(10)
        sr = sp.add_run(subtitle.strip())
        _apply_east_asia_font(sr, font_name, size_pt=10.5, color_rgb=(100, 116, 139))
        _set_paragraph_bottom_border(sp, color_hex="CBD5E1", sz="6")

    blocks = _append_markdown_to_docx(doc, markdown_content, font_name=font_name)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    return {"blocks": blocks, "paragraphs": len(doc.paragraphs), "tables": len(doc.tables)}


def _replace_in_paragraph(paragraph: Any, replacements: dict[str, str]) -> int:
    """在 Word 段落中执行关键字替换：优先单 run 替换保留精细格式，跨 run 拆分时回退整段替换。"""
    hits = 0
    full_text = paragraph.text
    if not full_text or not any(k in full_text for k in replacements):
        return 0

    for old, new in replacements.items():
        if not old or old not in paragraph.text:
            continue
        replaced_in_runs = False
        for run in paragraph.runs:
            if old in run.text:
                cnt = run.text.count(old)
                run.text = run.text.replace(old, new)
                hits += cnt
                replaced_in_runs = True
        if not replaced_in_runs and old in paragraph.text:
            cnt = paragraph.text.count(old)
            merged = paragraph.text.replace(old, new)
            if paragraph.runs:
                paragraph.runs[0].text = merged
                for extra in paragraph.runs[1:]:
                    extra.text = ""
            else:
                paragraph.text = merged
            hits += cnt
    return hits


def _edit_docx_sync(
    source_path: Path,
    output_path: Path,
    *,
    replacements: dict[str, str],
    append_markdown: str,
    page_break_before_append: bool,
    font_name: str,
) -> dict[str, int]:
    from docx import Document

    doc = Document(str(source_path))
    replace_hits = 0

    clean_reps = {k: str(v) for k, v in (replacements or {}).items() if k}
    if clean_reps:
        for para in doc.paragraphs:
            replace_hits += _replace_in_paragraph(para, clean_reps)
        for tbl in doc.tables:
            for row in tbl.rows:
                for cell in row.cells:
                    for para in cell.paragraphs:
                        replace_hits += _replace_in_paragraph(para, clean_reps)
        for sec in doc.sections:
            for part in (sec.header, sec.footer):
                if part is not None:
                    for para in part.paragraphs:
                        replace_hits += _replace_in_paragraph(para, clean_reps)

    appended_blocks = 0
    if append_markdown.strip():
        if page_break_before_append:
            doc.add_page_break()
        appended_blocks = _append_markdown_to_docx(doc, append_markdown, font_name=font_name)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    return {"replace_hits": replace_hits, "appended_blocks": appended_blocks}


# ==============================================================================
# 三、PDF 编撰生成（PyMuPDF Story + Markdown -> HTML + 中文 TrueType 字体）
# ==============================================================================


def _locate_cjk_font_dir_and_file() -> tuple[Optional[Path], Optional[str], Optional[str]]:
    """探测系统可用的中文字体目录与字体文件，返回 (font_dir, regular_filename, bold_filename)。"""
    candidates: list[tuple[Path, str, Optional[str]]] = []
    if sys.platform == "win32":
        win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        candidates.extend(
            [
                (win_fonts, "msyh.ttc", "msyhbd.ttc"),
                (win_fonts, "simhei.ttf", None),
                (win_fonts, "simsun.ttc", None),
                (win_fonts, "NotoSansSC-VF.ttf", None),
                (win_fonts, "Deng.ttf", "Dengb.ttf"),
            ]
        )
    elif sys.platform == "darwin":
        mac_fonts = Path("/System/Library/Fonts")
        candidates.extend(
            [
                (mac_fonts, "PingFang.ttc", None),
                (mac_fonts, "STHeiti Light.ttc", None),
                (Path("/Library/Fonts"), "Arial Unicode.ttf", None),
            ]
        )
    else:
        for base in (
            Path("/usr/share/fonts/opentype/noto"),
            Path("/usr/share/fonts/truetype/noto"),
            Path("/usr/share/fonts/truetype/wqy"),
            Path("/usr/share/fonts"),
        ):
            candidates.extend(
                [
                    (base, "NotoSansCJK-Regular.ttc", "NotoSansCJK-Bold.ttc"),
                    (base, "NotoSansSC-Regular.ttf", None),
                    (base, "wqy-zenhei.ttc", None),
                ]
            )

    for folder, regular_name, bold_name in candidates:
        if (folder / regular_name).is_file():
            resolved_bold = bold_name if (bold_name and (folder / bold_name).is_file()) else None
            return folder, regular_name, resolved_bold
    return None, None, None


def _build_pdf_sync(
    output_path: Path,
    *,
    markdown_content: str,
    title: str,
    subtitle: str,
    page_size: Literal["A4", "Letter"],
    footer_text: str,
) -> dict[str, Any]:
    import markdown as md_lib
    import pymupdf

    body_html = md_lib.markdown(
        markdown_content or "",
        extensions=["tables", "fenced_code", "sane_lists", "nl2br"],
    )

    font_dir, reg_font, bold_font = _locate_cjk_font_dir_and_file()
    font_face_css = ""
    if font_dir is not None and reg_font is not None:
        font_face_css = (
            f"@font-face {{ font-family: 'LucidCJK'; src: url('{reg_font}'); font-weight: normal; }}\n"
        )
        if bold_font:
            font_face_css += (
                f"@font-face {{ font-family: 'LucidCJK'; src: url('{bold_font}'); font-weight: bold; }}\n"
            )
        family_stack = "'LucidCJK', sans-serif"
        archive = pymupdf.Archive(str(font_dir))
    else:
        family_stack = "china-ss, sans-serif"
        archive = None

    header_parts: list[str] = []
    if title.strip():
        header_parts.append(f"<h1 class='doc-title'>{html_escape(title.strip())}</h1>")
    if subtitle.strip():
        header_parts.append(f"<div class='doc-subtitle'>{html_escape(subtitle.strip())}</div>")
    if header_parts:
        header_parts.append("<hr class='doc-divider' />")

    full_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="utf-8" /></head>
<body>
{"".join(header_parts)}
{body_html}
</body>
</html>"""

    user_css = f"""
{font_face_css}
body {{
    font-family: {family_stack};
    font-size: 10.5pt;
    line-height: 1.65;
    color: #1E293B;
}}
.doc-title {{
    font-size: 20pt;
    font-weight: bold;
    color: #0F172A;
    text-align: center;
    margin: 0 0 6pt 0;
    border-bottom: none;
}}
.doc-subtitle {{
    font-size: 10pt;
    color: #64748B;
    text-align: center;
    margin: 0 0 10pt 0;
}}
.doc-divider {{
    border: none;
    border-top: 1pt solid #CBD5E1;
    margin: 6pt 0 14pt 0;
}}
h1 {{ font-size: 16pt; font-weight: bold; color: #0F172A; margin: 14pt 0 6pt 0; }}
h2 {{ font-size: 13.5pt; font-weight: bold; color: #1E3A5F; margin: 12pt 0 5pt 0; border-bottom: 0.6pt solid #E2E8F0; padding-bottom: 2pt; }}
h3 {{ font-size: 11.5pt; font-weight: bold; color: #334155; margin: 10pt 0 4pt 0; }}
h4 {{ font-size: 10.5pt; font-weight: bold; color: #475569; margin: 8pt 0 3pt 0; }}
p {{ margin: 4pt 0 7pt 0; }}
ul, ol {{ margin: 4pt 0 8pt 0; padding-left: 18pt; }}
li {{ margin: 2pt 0; }}
blockquote {{
    margin: 8pt 0;
    padding: 6pt 10pt;
    border-left: 3pt solid #94A3B8;
    background-color: #F8FAFC;
    color: #475569;
}}
code {{
    font-family: monospace, {family_stack};
    font-size: 9.2pt;
    background-color: #F1F5F9;
    color: #B42318;
    padding: 1pt 3pt;
}}
pre {{
    font-family: monospace, {family_stack};
    font-size: 8.8pt;
    line-height: 1.4;
    background-color: #F8FAFC;
    border: 0.6pt solid #CBD5E1;
    padding: 8pt 10pt;
    margin: 8pt 0;
    white-space: pre-wrap;
}}
pre code {{
    background-color: transparent;
    color: #1E293B;
    padding: 0;
}}
table {{
    border-collapse: collapse;
    width: 100%;
    margin: 8pt 0 12pt 0;
    font-size: 9.5pt;
}}
th, td {{
    border: 0.6pt solid #CBD5E1;
    padding: 5pt 7pt;
    text-align: left;
    vertical-align: top;
}}
th {{
    background-color: #E2E8F0;
    font-weight: bold;
    color: #0F172A;
}}
tr:nth-child(even) td {{
    background-color: #F8FAFC;
}}
hr {{
    border: none;
    border-top: 0.8pt solid #CBD5E1;
    margin: 10pt 0;
}}
"""

    mediabox = pymupdf.paper_rect("letter" if page_size == "Letter" else "a4")
    margin_x = 50
    margin_top = 50
    margin_bottom = 54
    where = mediabox + (margin_x, margin_top, -margin_x, -margin_bottom)

    story = pymupdf.Story(html=full_html, user_css=user_css, archive=archive)
    raw_buf = io.BytesIO()
    writer = pymupdf.DocumentWriter(raw_buf)
    more = 1
    page_num = 0
    while more and page_num < 300:
        page_num += 1
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()

    # 统一补写页码与可选页脚文字，执行字体子集化以大幅减小体积，再一次性落盘（零 Windows 文件锁冲突）
    output_path.parent.mkdir(parents=True, exist_ok=True)
    font_path_for_footer = str(font_dir / reg_font) if (font_dir and reg_font) else None
    with pymupdf.open(stream=raw_buf.getvalue(), filetype="pdf") as pdf_doc:
        total_pages = len(pdf_doc)
        for idx, page in enumerate(pdf_doc, 1):
            label = (
                f"{footer_text.strip()}   |   第 {idx} 页 / 共 {total_pages} 页"
                if footer_text.strip()
                else f"第 {idx} 页 / 共 {total_pages} 页"
            )
            footer_rect = pymupdf.Rect(
                margin_x, mediabox.height - 34, mediabox.width - margin_x, mediabox.height - 14
            )
            if font_path_for_footer:
                page.insert_font(fontname="lucid_ft", fontfile=font_path_for_footer)
                page.insert_textbox(
                    footer_rect,
                    label,
                    fontsize=8.5,
                    fontname="lucid_ft",
                    color=(0.45, 0.48, 0.55),
                    align=pymupdf.TEXT_ALIGN_CENTER,
                )
            else:
                page.insert_textbox(
                    footer_rect,
                    label,
                    fontsize=8.5,
                    fontname="china-ss",
                    color=(0.45, 0.48, 0.55),
                    align=pymupdf.TEXT_ALIGN_CENTER,
                )
        try:
            pdf_doc.subset_fonts()
        except Exception:
            pass
        pdf_doc.save(str(output_path), deflate=True, garbage=3)

    return {
        "pages": total_pages,
        "font": reg_font or "china-ss",
    }


# ==============================================================================
# 四、Markdown (.md) 编撰生成
# ==============================================================================


def _slugify_heading(text: str) -> str:
    cleaned = re.sub(r"[`*_~]", "", text).strip().lower()
    cleaned = re.sub(r"[^\w\u4e00-\u9fff\s-]", "", cleaned)
    return re.sub(r"\s+", "-", cleaned)


def _compose_markdown_text(
    *,
    content: str,
    title: str,
    subtitle: str,
    tags: list[str],
    include_frontmatter: bool,
    include_toc: bool,
) -> str:
    body = (content or "").replace("\r\n", "\n").strip()
    parts: list[str] = []

    if include_frontmatter:
        fm_lines = ["---"]
        if title.strip():
            fm_lines.append(f"title: {title.strip()}")
        fm_lines.append(f"date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        clean_tags = [t.strip() for t in tags if t and t.strip()]
        if clean_tags:
            tag_list = ", ".join(clean_tags)
            fm_lines.append(f"tags: [{tag_list}]")
        fm_lines.append("---")
        parts.append("\n".join(fm_lines))

    has_h1 = bool(re.match(r"^\s*#\s+", body))
    if title.strip() and not has_h1:
        parts.append(f"# {title.strip()}")
    if subtitle.strip():
        parts.append(f"> {subtitle.strip()}")

    if include_toc:
        toc_lines: list[str] = []
        in_code = False
        for line in body.splitlines():
            s = line.strip()
            if s.startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                continue
            m = _HEADING_RE.match(s)
            if m and 2 <= len(m.group(1)) <= 3:
                lvl = len(m.group(1))
                htext = m.group(2).strip()
                indent = "  " * (lvl - 2)
                toc_lines.append(f"{indent}- [{htext}](#{_slugify_heading(htext)})")
        if toc_lines:
            parts.append("## 目录\n\n" + "\n".join(toc_lines))

    if body:
        parts.append(body)

    return "\n\n".join(parts).rstrip() + "\n"


# ==============================================================================
# 五、工具 Schema 与 ToolDescriptor 工厂
# ==============================================================================


class _ReadDocumentArgs(BaseModel):
    path: str = Field(
        ...,
        min_length=1,
        description=(
            "要读取的文档路径：支持聊天上传附件路径（如 'uploads/sess_xxx/file_xxx.docx' 或直接传上传文件名）"
            "或当前绑定本地工作区内的相对路径，支持 .docx / .doc / .pdf / .md / .txt"
        ),
    )
    start_page: int = Field(default=1, ge=1, description="起始页码（PDF 为页码，文本/Word 为分页块，默认 1）")
    end_page: Optional[int] = Field(default=None, ge=1, description="可选结束页码（不填按安全默认窗口返回）")
    max_chars: int = Field(default=16000, ge=500, le=50000, description="单次返回最大字符数（默认 16000）")
    auto_ocr_fallback: bool = Field(
        default=True,
        description="遇到扫描版无文字层 PDF、老式 .doc 或图片/PPT 时，是否自动回退调用 DeepSeek OCR 识别",
    )


class _GenerateDocxArgs(BaseModel):
    filename: str = Field(
        ...,
        min_length=1,
        description="输出 Word 文件名或工作区相对路径（例如 '项目方案.docx' 或 'docs/合同草稿.docx'）",
    )
    markdown_content: str = Field(
        ...,
        min_length=1,
        description="Markdown 格式的完整文档正文（支持多级标题、加粗/斜体/代码、列表、引用块、代码块与表格）",
    )
    title: str = Field(default="", description="可选文档居中主标题")
    subtitle: str = Field(default="", description="可选副标题/日期/作者说明")
    header_text: str = Field(default="", description="可选页眉文字")
    font_name: str = Field(default="微软雅黑", description="正文中文字体名称（默认微软雅黑，可选宋体/黑体等）")
    output_target: Literal["auto", "workspace", "session_files"] = Field(
        default="auto",
        description="落盘位置：auto（已绑定工作区时写入工作区并附下载链接，未绑定时写入会话导出目录）/ workspace / session_files",
    )


class _EditDocxArgs(BaseModel):
    source_path: str = Field(
        ...,
        min_length=1,
        description="待修订的源 .docx 文件路径（支持会话上传附件或绑定工作区内文件）",
    )
    replacements: dict[str, str] = Field(
        default_factory=dict,
        description="文本替换映射（如 {'{{甲方}}': '某某科技', '2025年': '2026年'}），同时作用于正文、表格和页眉页脚",
    )
    append_markdown: str = Field(
        default="",
        description="可选：以规范 Word 排版在文档末尾追加的新章节 Markdown 内容",
    )
    page_break_before_append: bool = Field(
        default=False,
        description="追加新内容前是否先插入分页符",
    )
    output_path: str = Field(
        default="",
        description="输出文件名或相对路径（推荐另存为新版本，例如 '合同_修订版.docx'；留空则自动按规则命名或覆写工作区原文件）",
    )
    font_name: str = Field(default="微软雅黑", description="追加章节使用的中文字体")
    output_target: Literal["auto", "workspace", "session_files"] = Field(
        default="auto",
        description="输出落盘目标：auto / workspace / session_files",
    )


class _GeneratePdfArgs(BaseModel):
    filename: str = Field(
        ...,
        min_length=1,
        description="输出 PDF 文件名或工作区相对路径（例如 '季度报告.pdf' 或 'reports/summary.pdf'）",
    )
    markdown_content: str = Field(
        ...,
        min_length=1,
        description="Markdown 格式的完整文档正文（支持中文、多级标题、表格、列表、引用与代码块）",
    )
    title: str = Field(default="", description="可选居中文档大标题")
    subtitle: str = Field(default="", description="可选副标题/日期/作者")
    page_size: Literal["A4", "Letter"] = Field(default="A4", description="纸张尺寸：A4（默认）或 Letter")
    footer_text: str = Field(default="", description="可选页脚文字（自动附带页码）")
    output_target: Literal["auto", "workspace", "session_files"] = Field(
        default="auto",
        description="落盘位置：auto / workspace / session_files",
    )


class _GenerateMarkdownArgs(BaseModel):
    filename: str = Field(
        ...,
        min_length=1,
        description="输出 Markdown 文件名或工作区相对路径（例如 '架构设计.md' 或 'docs/notes.md'）",
    )
    content: str = Field(..., min_length=1, description="Markdown 文档正文内容")
    title: str = Field(default="", description="可选文档主标题（若正文未含一级标题将自动置顶）")
    subtitle: str = Field(default="", description="可选副标题或导语")
    tags: list[str] = Field(default_factory=list, description="可选标签列表（仅在 include_frontmatter=true 时写入 YAML 头）")
    include_frontmatter: bool = Field(default=False, description="是否在顶部写入 YAML Frontmatter 元信息")
    include_toc: bool = Field(default=False, description="是否根据正文二级/三级标题自动在顶部生成目录")
    output_target: Literal["auto", "workspace", "session_files"] = Field(
        default="auto",
        description="落盘位置：auto / workspace / session_files",
    )


def create_document_tool_descriptors(
    *,
    settings: AppSettings,
    paths: WorkspacePaths,
    llm_config_service: Optional[Any] = None,
    http_client_factory: Optional[Callable[[float], httpx.AsyncClient]] = None,
) -> list[ToolDescriptor]:
    """创建 5 个文档读取与编撰生成内置工具（1 个只读 + 4 个本地写入走 HITL 门控）。"""

    async def _read_document(
        path: str,
        start_page: int = 1,
        end_page: Optional[int] = None,
        max_chars: int = 16000,
        auto_ocr_fallback: bool = True,
        config: RunnableConfig = None,  # type: ignore[assignment]
    ) -> str:
        session_id, workspace_path = extract_tool_context(config)
        try:
            target, display_label = resolve_readable_file(
                path,
                paths=paths,
                session_id=session_id,
                workspace_path=workspace_path,
            )
        except Exception as exc:
            return f"读取文档失败：{exc}"

        suffix = target.suffix.lower()
        cap = max(500, min(max_chars, 50000))

        # 1. Word (.docx)
        if suffix == ".docx":
            try:
                blocks, stats = await asyncio.to_thread(_read_docx_blocks, target)
            except Exception as exc:
                return f"解析 Word 文档 `{display_label}` 失败：{exc}"
            if not blocks:
                if auto_ocr_fallback and settings.deepseek_tools_enabled:
                    api_key, _ = resolve_deepseek_credentials(settings, llm_config_service)
                    if api_key:
                        try:
                            return await call_deepseek_ocr(
                                target,
                                settings=settings,
                                llm_config_service=llm_config_service,
                                purpose="rich_layout_recognition",
                                start_page=start_page,
                                end_page=end_page,
                                display_name=display_label,
                                http_client_factory=http_client_factory,
                            )
                        except Exception as exc:
                            return f"Word 文档 `{display_label}` 未提取到纯文本，且自动 OCR 回退失败：{exc}"
                return f"Word 文档 `{display_label}` 中未提取到文本或表格（可能为纯图片文档，可尝试调用 `ocr_document`）。"

            # 按每页约 60 个块切片（兼容大文档分块阅读）
            blocks_per_page = 60
            total_pages = max(1, (len(blocks) + blocks_per_page - 1) // blocks_per_page)
            safe_start = max(1, min(start_page, total_pages))
            safe_end = (
                total_pages
                if end_page is None
                else max(safe_start, min(end_page, total_pages))
            )
            sliced = blocks[(safe_start - 1) * blocks_per_page : safe_end * blocks_per_page]
            body = "\n\n".join(sliced)
            if len(body) > cap:
                body = body[:cap] + f"\n... [结果已按 {cap} 字符上限截断，可通过 start_page/end_page 分段继续读取]"
            return (
                f"【Word 文档内容：{display_label}】\n"
                f"- 段落数：{stats['paragraphs']} | 表格数：{stats['tables']} | 分段：第 {safe_start}~{safe_end} 段 / 共 {total_pages} 段\n\n"
                f"{body}"
            )

        # 2. PDF (.pdf)
        if suffix == ".pdf":
            try:
                info = await asyncio.to_thread(
                    _read_pdf_pages, target, start_page=start_page, end_page=end_page
                )
            except Exception as exc:
                return f"解析 PDF 文档 `{display_label}` 失败：{exc}"

            if info["looks_scanned"]:
                if auto_ocr_fallback and settings.deepseek_tools_enabled:
                    api_key, _ = resolve_deepseek_credentials(settings, llm_config_service)
                    if api_key:
                        try:
                            ocr_text = await call_deepseek_ocr(
                                target,
                                settings=settings,
                                llm_config_service=llm_config_service,
                                purpose="rich_layout_recognition",
                                start_page=start_page,
                                end_page=end_page,
                                display_name=display_label,
                                http_client_factory=http_client_factory,
                            )
                            return f"[检测到该 PDF 为扫描件/低文本层，已自动调用 DeepSeek OCR 识别]\n\n{ocr_text}"
                        except Exception as exc:
                            logger.warning("PDF 自动回退 OCR 失败: %s", exc)
                return (
                    f"PDF 文档 `{display_label}`（共 {info['total_pages']} 页）疑似扫描图片版，"
                    "本地未提取到有效文字层。请调用 `ocr_document` 进行 DeepSeek OCR 逐页识别。"
                )

            header = [
                f"【PDF 文档内容：{display_label}】",
                f"- 总页数：{info['total_pages']} | 当前展示：第 {info['start_page']}~{info['end_page']} 页",
            ]
            meta_title = str((info["metadata"] or {}).get("title") or "").strip()
            if meta_title:
                header.append(f"- 文档标题：{meta_title}")
            if info["toc"]:
                toc_preview = " / ".join(f"{t[1]} (P{t[2]})" for t in info["toc"][:12])
                header.append(f"- 目录概览：{toc_preview}")

            page_blocks = [
                f"--- 第 {pno} 页 ---\n{txt or '(本页无文本)'}" for pno, txt in info["pages"]
            ]
            if info["end_page"] < info["total_pages"]:
                page_blocks.append(
                    f"... [后文还有 {info['total_pages'] - info['end_page']} 页，可传 start_page={info['end_page'] + 1} 继续读取]"
                )
            body = "\n\n".join(page_blocks)
            if len(body) > cap:
                body = body[:cap] + f"\n... [正文已按 {cap} 字符上限截断，请缩小页码范围]"
            return "\n".join(header) + "\n\n" + body

        # 3. 老版 .doc / .ppt / .pptx / 图片 → 自动走 DeepSeek OCR
        if suffix in _OCR_FALLBACK_EXTENSIONS:
            if auto_ocr_fallback and settings.deepseek_tools_enabled:
                api_key, _ = resolve_deepseek_credentials(settings, llm_config_service)
                if api_key:
                    try:
                        return await call_deepseek_ocr(
                            target,
                            settings=settings,
                            llm_config_service=llm_config_service,
                            purpose="text_recognition" if suffix in (".doc", ".ppt", ".pptx") else "rich_layout_recognition",
                            start_page=start_page,
                            end_page=end_page,
                            display_name=display_label,
                            http_client_factory=http_client_factory,
                        )
                    except Exception as exc:
                        return f"自动调用 DeepSeek OCR 识别 `{display_label}` 失败：{exc}"
            return (
                f"格式 `{suffix}` 无法直接按本地纯文本读取，请配置 DeepSeek API Key 后调用 `ocr_document` 进行识别。"
            )

        # 4. Markdown / 纯文本类文档
        if suffix in _TEXT_DOC_EXTENSIONS or not suffix:
            try:
                content, total_lines, s_line, e_line = await asyncio.to_thread(
                    _read_plain_document, target, start_page=start_page, end_page=end_page
                )
            except Exception as exc:
                return f"读取文本文档 `{display_label}` 失败：{exc}"
            if len(content) > cap:
                content = content[:cap] + f"\n... [内容已按 {cap} 字符上限截断]"
            return (
                f"【文本文档内容：{display_label}（第 {s_line}~{e_line} 行 / 共 {total_lines} 行）】\n"
                f"{content}"
            )

        return (
            f"暂不支持通过 `read_document` 直接解析 `{suffix}` 格式。"
            "如果是图片、PDF 或 Office 文件，请尝试调用 `ocr_document`；如果是代码文件，请使用 `read_workspace_file`。"
        )

    async def _generate_docx(
        filename: str,
        markdown_content: str,
        title: str = "",
        subtitle: str = "",
        header_text: str = "",
        font_name: str = "微软雅黑",
        output_target: Literal["auto", "workspace", "session_files"] = "auto",
        config: RunnableConfig = None,  # type: ignore[assignment]
    ) -> str:
        session_id, workspace_path = extract_tool_context(config)
        try:
            loc = resolve_output_location(
                filename,
                required_ext=".docx",
                output_target=output_target,
                paths=paths,
                session_id=session_id,
                workspace_path=workspace_path,
                create_download_mirror=True,
            )
            stats = await asyncio.to_thread(
                _build_docx_sync,
                loc.primary_path,
                markdown_content=markdown_content,
                title=title,
                subtitle=subtitle,
                header_text=header_text,
                font_name=font_name.strip() or "微软雅黑",
            )
            await asyncio.to_thread(_mirror_if_needed, loc)
            return _format_output_summary(
                kind_label="Word 文档 (.docx)",
                loc=loc,
                extra_lines=[
                    f"- 排版统计：共写入 {stats['blocks']} 个内容块（段落 {stats['paragraphs']} / 表格 {stats['tables']}），字体 `{font_name.strip() or '微软雅黑'}`"
                ],
            )
        except Exception as exc:
            return f"生成 Word 文档失败：{exc}"

    async def _edit_docx(
        source_path: str,
        replacements: dict[str, str] = {},  # noqa: B006
        append_markdown: str = "",
        page_break_before_append: bool = False,
        output_path: str = "",
        font_name: str = "微软雅黑",
        output_target: Literal["auto", "workspace", "session_files"] = "auto",
        config: RunnableConfig = None,  # type: ignore[assignment]
    ) -> str:
        if not replacements and not append_markdown.strip():
            return "修订 Word 失败：请至少提供 `replacements`（替换映射）或 `append_markdown`（追加正文）之一。"
        session_id, workspace_path = extract_tool_context(config)
        try:
            src_resolved, src_label = resolve_readable_file(
                source_path,
                paths=paths,
                session_id=session_id,
                workspace_path=workspace_path,
            )
            if src_resolved.suffix.lower() != ".docx":
                return f"修订失败：仅支持直接编辑 `.docx` 格式（收到 `{src_resolved.name}`）。若是 `.doc`，请先用 `read_document` 读取后再用 `generate_docx_document` 生成新版 `.docx`。"

            target_name = output_path.strip()
            effective_target = output_target
            if not target_name:
                # 若源文件就在当前绑定工作区内，允许原位修订；否则自动另存为 *_edited.docx 保护原始上传附件
                if workspace_path and src_resolved.is_relative_to(Path(workspace_path).expanduser().resolve()):
                    target_name = src_resolved.relative_to(Path(workspace_path).expanduser().resolve()).as_posix()
                    effective_target = "workspace"
                else:
                    target_name = f"{src_resolved.stem}_edited.docx"

            loc = resolve_output_location(
                target_name,
                required_ext=".docx",
                output_target=effective_target,
                paths=paths,
                session_id=session_id,
                workspace_path=workspace_path,
                create_download_mirror=True,
            )
            stats = await asyncio.to_thread(
                _edit_docx_sync,
                src_resolved,
                loc.primary_path,
                replacements=replacements or {},
                append_markdown=append_markdown,
                page_break_before_append=page_break_before_append,
                font_name=font_name.strip() or "微软雅黑",
            )
            await asyncio.to_thread(_mirror_if_needed, loc)
            return _format_output_summary(
                kind_label="修订后的 Word 文档 (.docx)",
                loc=loc,
                extra_lines=[
                    f"- 源文件：`{src_label}`",
                    f"- 变更统计：完成 {stats['replace_hits']} 处文本替换，追加 {stats['appended_blocks']} 个新内容块",
                ],
            )
        except Exception as exc:
            return f"修订 Word 文档失败：{exc}"

    async def _generate_pdf(
        filename: str,
        markdown_content: str,
        title: str = "",
        subtitle: str = "",
        page_size: Literal["A4", "Letter"] = "A4",
        footer_text: str = "",
        output_target: Literal["auto", "workspace", "session_files"] = "auto",
        config: RunnableConfig = None,  # type: ignore[assignment]
    ) -> str:
        session_id, workspace_path = extract_tool_context(config)
        try:
            loc = resolve_output_location(
                filename,
                required_ext=".pdf",
                output_target=output_target,
                paths=paths,
                session_id=session_id,
                workspace_path=workspace_path,
                create_download_mirror=True,
            )
            stats = await asyncio.to_thread(
                _build_pdf_sync,
                loc.primary_path,
                markdown_content=markdown_content,
                title=title,
                subtitle=subtitle,
                page_size=page_size,
                footer_text=footer_text,
            )
            await asyncio.to_thread(_mirror_if_needed, loc)
            return _format_output_summary(
                kind_label="PDF 文档 (.pdf)",
                loc=loc,
                extra_lines=[
                    f"- 排版统计：共 {stats['pages']} 页（纸张 {page_size}，中文字体 `{stats['font']}`）"
                ],
            )
        except Exception as exc:
            return f"生成 PDF 文档失败：{exc}"

    async def _generate_markdown(
        filename: str,
        content: str,
        title: str = "",
        subtitle: str = "",
        tags: list[str] = [],  # noqa: B006
        include_frontmatter: bool = False,
        include_toc: bool = False,
        output_target: Literal["auto", "workspace", "session_files"] = "auto",
        config: RunnableConfig = None,  # type: ignore[assignment]
    ) -> str:
        session_id, workspace_path = extract_tool_context(config)
        try:
            loc = resolve_output_location(
                filename,
                required_ext=".md",
                output_target=output_target,
                paths=paths,
                session_id=session_id,
                workspace_path=workspace_path,
                create_download_mirror=True,
            )
            final_text = _compose_markdown_text(
                content=content,
                title=title,
                subtitle=subtitle,
                tags=tags or [],
                include_frontmatter=include_frontmatter,
                include_toc=include_toc,
            )

            def _write_md() -> None:
                loc.primary_path.parent.mkdir(parents=True, exist_ok=True)
                loc.primary_path.write_text(final_text, encoding="utf-8")

            await asyncio.to_thread(_write_md)
            await asyncio.to_thread(_mirror_if_needed, loc)
            line_count = len(final_text.splitlines())
            return _format_output_summary(
                kind_label="Markdown 文档 (.md)",
                loc=loc,
                extra_lines=[f"- 内容统计：{len(final_text)} 字符 / {line_count} 行"],
            )
        except Exception as exc:
            return f"生成 Markdown 文档失败：{exc}"

    return [
        ToolDescriptor(
            tool=StructuredTool.from_function(
                coroutine=_read_document,
                name="read_document",
                description=(
                    "读取本地绑定工作区或聊天上传的 Word（.docx/.doc）、PDF（.pdf）、Markdown（.md）与纯文本文档。"
                    "支持保留 Word 标题与表格结构、按页读取 PDF 与目录，遇到扫描版 PDF 或老版 .doc 时可自动调用 DeepSeek OCR 识别。"
                ),
                args_schema=_ReadDocumentArgs,
            ),
            source="builtin",
            raw_name="read_document",
            risk_level=RiskLevel.READ_ONLY,
            timeout_sec=150,
            tags=["document", "docx", "doc", "pdf", "markdown", "读取文档", "解析合同"],
        ),
        ToolDescriptor(
            tool=StructuredTool.from_function(
                coroutine=_generate_docx,
                name="generate_docx_document",
                description=(
                    "将 Markdown 内容编撰生成排版规范、原生支持中文字体、标题层级、表格、代码块与页码的 Word 文档（.docx）。"
                    "本地写入操作，将触发人工确认后生成并提供快捷下载链接。"
                ),
                args_schema=_GenerateDocxArgs,
            ),
            source="builtin",
            raw_name="generate_docx_document",
            risk_level=RiskLevel.WRITE,
            timeout_sec=90,
            tags=["document", "docx", "word", "生成word", "编撰文档"],
        ),
        ToolDescriptor(
            tool=StructuredTool.from_function(
                coroutine=_edit_docx,
                name="edit_docx_document",
                description=(
                    "对现有 Word（.docx）文档进行精准编撰修订：支持正文/表格/页眉页脚关键字批量替换与末尾追加规范 Markdown 章节。"
                    "本地写入操作，将触发人工确认后执行。"
                ),
                args_schema=_EditDocxArgs,
            ),
            source="builtin",
            raw_name="edit_docx_document",
            risk_level=RiskLevel.WRITE,
            timeout_sec=90,
            tags=["document", "docx", "word", "修改word", "编辑文档"],
        ),
        ToolDescriptor(
            tool=StructuredTool.from_function(
                coroutine=_generate_pdf,
                name="generate_pdf_document",
                description=(
                    "将 Markdown 内容编撰渲染为排版精美、完整支持中文、表格、代码块与自动页码的 PDF 文档（.pdf）。"
                    "本地写入操作，将触发人工确认后生成并提供快捷下载链接。"
                ),
                args_schema=_GeneratePdfArgs,
            ),
            source="builtin",
            raw_name="generate_pdf_document",
            risk_level=RiskLevel.WRITE,
            timeout_sec=120,
            tags=["document", "pdf", "生成pdf", "导出报告"],
        ),
        ToolDescriptor(
            tool=StructuredTool.from_function(
                coroutine=_generate_markdown,
                name="generate_markdown_document",
                description=(
                    "编撰生成结构化 Markdown 文档（.md），支持自动添加主标题、YAML Frontmatter 元信息与目录 TOC，"
                    "可保存至当前绑定工作区或会话导出目录并生成快捷下载链接（触发人工确认后落盘）。"
                ),
                args_schema=_GenerateMarkdownArgs,
            ),
            source="builtin",
            raw_name="generate_markdown_document",
            risk_level=RiskLevel.WRITE,
            timeout_sec=60,
            tags=["document", "markdown", "md", "生成markdown", "写文档"],
        ),
    ]
