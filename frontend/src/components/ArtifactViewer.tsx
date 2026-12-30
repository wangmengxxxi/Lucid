/** 共享大文件引用（Artifact）预览器：自动去除行号前缀并默认 Markdown 排版渲染，支持切换原文源码、复制与置顶 */

import React, { useEffect, useMemo, useRef, useState } from "react";
import { Check, Code2, Copy, Eye, Pin, PinOff } from "lucide-react";
import type { ArtifactMeta, ArtifactReadResult } from "../types/lucid";
import { MarkdownContent } from "./MarkdownContent";

/** 剥离后端 read_artifact 返回的 `   1 | ` 行号前缀，还原纯净文本用于 Markdown 排版渲染 */
export function stripArtifactLineNumbers(raw: string): string {
  return raw
    .split("\n")
    .map((line) => line.replace(/^\s*\d+\s*\|\s?/, ""))
    .join("\n");
}

/** 判断 Artifact 是否适合默认走 Markdown 排版预览（代码类文件默认源码，文档/简报/子节点输出默认预览） */
export function shouldDefaultMarkdownPreview(meta: ArtifactMeta, cleanText: string): boolean {
  const titleLower = (meta.title || "").toLowerCase();
  if (/\.(py|ts|tsx|js|jsx|json|yaml|yml|toml|sql|sh|ps1|css|html|xml|go|rs|java|c|cpp|h)$/.test(titleLower)) {
    return false;
  }
  if (
    meta.source_tool === "dag_subagent" ||
    meta.source_tool.startsWith("subagent:") ||
    titleLower.includes(".md") ||
    titleLower.includes("输出") ||
    titleLower.includes("简报")
  ) {
    return true;
  }
  return /(^#{1,3}\s|\*\*[^*]+\*\*|^\|.+\||```)/m.test(cleanText);
}

interface ArtifactViewerProps {
  artifact: ArtifactReadResult;
  onTogglePin?: () => void;
  onArtifactClick?: (artifactId: string) => void;
  onCopySuccess?: () => void;
  maxBodyHeightClass?: string;
}

export const ArtifactViewer: React.FC<ArtifactViewerProps> = ({
  artifact,
  onTogglePin,
  onArtifactClick,
  onCopySuccess,
  maxBodyHeightClass = "max-h-[460px]",
}) => {
  const cleanContent = useMemo(
    () => stripArtifactLineNumbers(artifact.content),
    [artifact.content]
  );

  const [viewMode, setViewMode] = useState<"preview" | "source">(() =>
    shouldDefaultMarkdownPreview(artifact.meta, cleanContent) ? "preview" : "source"
  );
  const [copied, setCopied] = useState(false);
  const latestMetaRef = useRef(artifact.meta);
  const latestCleanRef = useRef(cleanContent);
  latestMetaRef.current = artifact.meta;
  latestCleanRef.current = cleanContent;

  // F4: 仅在切换不同 artifact_id 时重置默认视图，避免点击「置顶」刷新 meta 对象时覆盖用户手选模式
  useEffect(() => {
    setViewMode(
      shouldDefaultMarkdownPreview(latestMetaRef.current, latestCleanRef.current)
        ? "preview"
        : "source"
    );
    setCopied(false);
  }, [artifact.meta.artifact_id]);

  const handleCopy = () => {
    const textToCopy = viewMode === "preview" ? cleanContent : artifact.content;
    void navigator.clipboard
      .writeText(textToCopy)
      .then(() => {
        setCopied(true);
        onCopySuccess?.();
        window.setTimeout(() => setCopied(false), 1600);
      })
      .catch(() => {});
  };

  return (
    <div className="space-y-2.5 min-w-0">
      <div className="rounded-2xl liquid-pill p-3 space-y-2">
        <div className="flex items-start justify-between gap-2">
          <div className="min-w-0">
            <div className="text-[12.5px] font-semibold text-[var(--text-primary)] truncate">
              {artifact.meta.title || artifact.meta.artifact_id}
            </div>
            <div className="text-[11px] font-mono text-[var(--text-tertiary)]">
              共 {artifact.total_lines} 行 · {artifact.meta.char_count} 字
            </div>
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              onClick={handleCopy}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-[11px] font-semibold bg-[var(--accent-soft)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer transition-colors"
              title="复制当前内容"
            >
              {copied ? (
                <>
                  <Check className="w-3 h-3 text-emerald-500" />
                  <span>已复制</span>
                </>
              ) : (
                <>
                  <Copy className="w-3 h-3" />
                  <span>复制</span>
                </>
              )}
            </button>

            {onTogglePin && (
              <button
                type="button"
                onClick={onTogglePin}
                className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-[11px] font-semibold cursor-pointer transition-colors ${
                  artifact.meta.pinned
                    ? "bg-[var(--accent)] text-[var(--accent-fg)]"
                    : "bg-[var(--accent-soft)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
                title={artifact.meta.pinned ? "取消永久置顶" : "置顶保护，免受过期清理"}
              >
                {artifact.meta.pinned ? (
                  <>
                    <PinOff className="w-3 h-3" />
                    <span>已置顶</span>
                  </>
                ) : (
                  <>
                    <Pin className="w-3 h-3" />
                    <span>置顶</span>
                  </>
                )}
              </button>
            )}
          </div>
        </div>

        {/* 排版预览 / 原文源码 切换栏 */}
        <div className="flex items-center justify-between gap-2 pt-1.5 border-t border-[var(--divider)] flex-wrap">
          <div className="inline-flex p-0.5 rounded-full bg-[var(--accent-soft)] border border-[var(--divider)]">
            <button
              type="button"
              onClick={() => setViewMode("preview")}
              className={`inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-semibold cursor-pointer transition-colors ${
                viewMode === "preview"
                  ? "bg-[var(--accent)] text-[var(--accent-fg)]"
                  : "text-[var(--text-secondary)]"
              }`}
            >
              <Eye className="w-3 h-3" />
              <span>排版预览</span>
            </button>
            <button
              type="button"
              onClick={() => setViewMode("source")}
              className={`inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-semibold cursor-pointer transition-colors ${
                viewMode === "source"
                  ? "bg-[var(--accent)] text-[var(--accent-fg)]"
                  : "text-[var(--text-secondary)]"
              }`}
            >
              <Code2 className="w-3 h-3" />
              <span>原文源码</span>
            </button>
          </div>
          <span className="font-mono text-[10px] text-[var(--text-tertiary)] truncate">
            {artifact.meta.artifact_id}
          </span>
        </div>
      </div>

      {(artifact.truncated || artifact.end_line < artifact.total_lines) && (
        <div className="px-3 py-1.5 rounded-xl bg-[var(--accent-soft)] border border-[var(--divider)] text-[11px] text-[var(--text-secondary)]">
          当前展示第 {artifact.start_line}–{artifact.end_line} 行（全文共 {artifact.total_lines} 行）。
        </div>
      )}

      {viewMode === "preview" ? (
        <div
          className={`rounded-2xl liquid-pill p-4 ${maxBodyHeightClass} overflow-y-auto text-[13px]`}
        >
          <MarkdownContent content={cleanContent} onArtifactClick={onArtifactClick} />
        </div>
      ) : (
        <div
          className={`rounded-2xl bg-[var(--code-bg)] border border-[var(--code-border)] overflow-auto ${maxBodyHeightClass}`}
        >
          <pre className="m-0 p-3 font-mono text-[11.5px] leading-relaxed text-[var(--text-primary)] whitespace-pre-wrap break-all">
            {artifact.content}
          </pre>
        </div>
      )}
    </div>
  );
};
