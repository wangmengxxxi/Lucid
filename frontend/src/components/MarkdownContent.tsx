/** Markdown 渲染器：支持 GFM、代码块语法高亮与一键复制、Artifact 引用药丸联动 */

import React, { useMemo, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import rehypeHighlight from "rehype-highlight";
import { Check, Copy, Download, FileCode2 } from "lucide-react";
import { resolveBackendUrl } from "../utils/desktop";

interface MarkdownContentProps {
  content: string;
  onArtifactClick?: (artifactId: string) => void;
  streaming?: boolean;
}

/** 将正文中的 art_xxxx 引用安全转换为可点击锚点（跳过代码块与行内代码） */
function linkifyArtifactIds(markdown: string): string {
  const segments = markdown.split(/(```[\s\S]*?```|`[^`\n]+`)/g);
  return segments
    .map((seg, idx) => {
      if (idx % 2 === 1) return seg;
      return seg.replace(/(?<![\w#/])(art_[a-zA-Z0-9_-]{6,})(?![\w-])/g, "[$1](#lucid-artifact:$1)");
    })
    .join("");
}

function CodeBlock({
  className,
  children,
}: {
  className?: string;
  children?: React.ReactNode;
}) {
  const [copied, setCopied] = useState(false);
  const rawText = useMemo(() => {
    const extract = (node: React.ReactNode): string => {
      if (typeof node === "string") return node;
      if (typeof node === "number") return String(node);
      if (Array.isArray(node)) return node.map(extract).join("");
      if (React.isValidElement<{ children?: React.ReactNode }>(node)) {
        return extract(node.props.children);
      }
      return "";
    };
    return extract(children).replace(/\n$/, "");
  }, [children]);

  const lang = className?.replace("language-", "").replace("hljs", "").trim() || "code";

  const handleCopy = () => {
    void navigator.clipboard.writeText(rawText).then(() => {
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    });
  };

  return (
    <div className="relative group my-3 rounded-2xl overflow-hidden border border-[var(--code-border)] bg-[var(--code-bg)]">
      <div className="flex items-center justify-between px-3.5 py-1.5 border-b border-[var(--divider)] text-[11px] font-medium text-[var(--text-tertiary)]">
        <span className="uppercase tracking-wider">{lang}</span>
        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full hover:bg-black/5 dark:hover:bg-white/10 transition-colors text-[var(--text-secondary)] cursor-pointer"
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
      </div>
      <pre className="!m-0 !border-0 !rounded-none !bg-transparent px-4 py-3 overflow-x-auto text-[12.8px] leading-relaxed">
        <code className={className}>{children}</code>
      </pre>
    </div>
  );
}

export const MarkdownContent: React.FC<MarkdownContentProps> = ({
  content,
  onArtifactClick,
  streaming = false,
}) => {
  const processed = useMemo(() => linkifyArtifactIds(content), [content]);

  return (
    <div className="lucid-markdown">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        rehypePlugins={[rehypeHighlight]}
        components={{
          pre: ({ children }) => {
            if (React.isValidElement<{ className?: string; children?: React.ReactNode }>(children)) {
              return (
                <CodeBlock className={children.props.className}>
                  {children.props.children}
                </CodeBlock>
              );
            }
            return <pre>{children}</pre>;
          },
          a: ({ href, children }) => {
            if (href && href.startsWith("#lucid-artifact:")) {
              const artifactId = href.replace("#lucid-artifact:", "");
              return (
                <button
                  type="button"
                  onClick={() => onArtifactClick?.(artifactId)}
                  className="inline-flex items-center gap-1 mx-0.5 px-2 py-0.5 rounded-full text-[12px] font-mono font-medium bg-[var(--accent-soft)] text-[var(--text-primary)] border border-[var(--divider)] hover:bg-[var(--accent)] hover:text-[var(--accent-fg)] transition-colors cursor-pointer align-baseline"
                  title="在右侧透明审计台查看完整文件内容"
                >
                  <FileCode2 className="w-3 h-3 shrink-0" />
                  <span>{artifactId}</span>
                </button>
              );
            }
            if (href && href.startsWith("/api/files/")) {
              const resolvedHref = resolveBackendUrl(href);
              return (
                <a
                  href={resolvedHref}
                  target="_blank"
                  rel="noreferrer"
                  download
                  className="inline-flex items-center gap-1 mx-0.5 px-2.5 py-0.5 rounded-full text-[12px] font-medium bg-[var(--accent-soft)] text-[var(--text-primary)] border border-[var(--divider)] hover:bg-[var(--accent)] hover:text-[var(--accent-fg)] transition-colors no-underline align-baseline"
                  title="点击下载或查看生成的文档"
                >
                  <Download className="w-3 h-3 shrink-0" />
                  <span>{children}</span>
                </a>
              );
            }
            return (
              <a href={href} target="_blank" rel="noreferrer">
                {children}
              </a>
            );
          },
        }}
      >
        {processed}
      </ReactMarkdown>
      {streaming && <span className="ai-stream-cursor" aria-hidden="true" />}
    </div>
  );
};
