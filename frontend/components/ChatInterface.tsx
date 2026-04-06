"use client";

import { useState, useRef, useEffect, FormEvent } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

interface SourceInfo {
  filename: string;
  score: number;
  chunks: number;
  passages: string[];
}

interface EvalMetrics {
  context_precision: number;    // fraction of chunks with reranker score >= 0.5
  avg_retrieval_score: number;  // mean reranker score across retrieved chunks
  answer_faithfulness: number;  // cosine similarity: answer embedding vs context embedding
}

interface Message {
  role: "user" | "assistant";
  content: string;       // answer text (thinking stripped)
  thinking?: string;     // content inside <think>…</think>
  thinkingDone?: boolean;
  sources?: SourceInfo[];
  eval_metrics?: EvalMetrics;
  isStreaming?: boolean;
  error?: boolean;
}

const FORMAT_ARTIFACTS = /<\|im_end\|>|<\|im_start\|>|<\|\/?(?:system|user|assistant)\|>|<\/s>/g;

/** Split raw model output into reasoning and answer parts. */
function parseContent(raw: string): {
  thinking: string;
  thinkingDone: boolean;
  answer: string;
} {
  // Strip any leaked prompt-format tokens first
  const text = raw.replace(FORMAT_ARTIFACTS, "");

  const openIdx = text.indexOf("<think>");
  const closeIdx = text.indexOf("</think>");

  if (openIdx === -1) {
    // No thinking block at all
    return { thinking: "", thinkingDone: true, answer: text.trim() };
  }

  const beforeThink = text.slice(0, openIdx).trim();

  if (closeIdx === -1) {
    // Still inside the think block — answer not available yet
    return {
      thinking: text.slice(openIdx + 7),
      thinkingDone: false,
      answer: beforeThink,
    };
  }

  const thinking = text.slice(openIdx + 7, closeIdx);
  const afterThink = text.slice(closeIdx + 8).trim();
  const answer = beforeThink
    ? `${beforeThink}\n\n${afterThink}`.trim()
    : afterThink;

  return { thinking, thinkingDone: true, answer };
}

/** Collapsible reasoning block shown above the assistant answer. */
function ThinkingSection({
  thinking,
  done,
}: {
  thinking: string;
  done: boolean;
}) {
  const [open, setOpen] = useState(true);
  const finishedRef = useRef(false);

  // Auto-collapse exactly once when thinking finishes
  useEffect(() => {
    if (done && !finishedRef.current) {
      finishedRef.current = true;
      setOpen(false);
    }
  }, [done]);

  if (!thinking) return null;

  return (
    <div style={{ marginBottom: 8, maxWidth: "85%" }}>
      <button
        onClick={() => setOpen((o) => !o)}
        style={{
          display: "flex",
          alignItems: "center",
          gap: 6,
          background: "none",
          border: "1px solid var(--border)",
          borderRadius: 6,
          padding: "4px 10px",
          fontSize: 12,
          color: "var(--text-muted)",
          cursor: "pointer",
          fontFamily: "var(--font-sans)",
        }}
      >
        {!done && (
          <span
            style={{
              width: 7,
              height: 7,
              borderRadius: "50%",
              background: "var(--accent)",
              display: "inline-block",
              animation: "pulse 1s ease-in-out infinite",
            }}
          />
        )}
        <span style={{ fontSize: 11 }}>{open ? "▾" : "▸"}</span>
        {done ? "View reasoning" : "Thinking…"}
      </button>

      {open && (
        <div
          style={{
            marginTop: 6,
            padding: "10px 14px",
            background: "var(--source-bg)",
            border: "1px solid var(--border)",
            borderRadius: 6,
            fontSize: 12,
            color: "var(--text-muted)",
            fontFamily: "var(--font-mono)",
            whiteSpace: "pre-wrap",
            maxHeight: 280,
            overflowY: "auto",
            lineHeight: 1.6,
          }}
        >
          {thinking}
        </div>
      )}
    </div>
  );
}

/** Renders assistant answer text as GitHub-flavoured markdown. */
function MarkdownContent({ content }: { content: string }) {
  return (
    <ReactMarkdown
      remarkPlugins={[remarkGfm]}
      components={{
        p: ({ children }) => (
          <p style={{ margin: "0 0 8px 0", lineHeight: 1.65 }}>{children}</p>
        ),
        ul: ({ children }) => (
          <ul style={{ paddingLeft: 20, margin: "0 0 8px 0" }}>{children}</ul>
        ),
        ol: ({ children }) => (
          <ol style={{ paddingLeft: 20, margin: "0 0 8px 0" }}>{children}</ol>
        ),
        li: ({ children }) => (
          <li style={{ marginBottom: 2 }}>{children}</li>
        ),
        code: ({ inline, children, ...props }: any) =>
          inline ? (
            <code
              style={{
                fontFamily: "var(--font-mono)",
                background: "rgba(0,0,0,0.06)",
                padding: "1px 4px",
                borderRadius: 3,
                fontSize: "0.9em",
              }}
              {...props}
            >
              {children}
            </code>
          ) : (
            <pre
              style={{
                fontFamily: "var(--font-mono)",
                background: "rgba(0,0,0,0.04)",
                border: "1px solid var(--border)",
                borderRadius: 6,
                padding: "10px 14px",
                overflowX: "auto",
                fontSize: 12,
                margin: "8px 0",
              }}
            >
              <code {...props}>{children}</code>
            </pre>
          ),
        strong: ({ children }) => (
          <strong style={{ fontWeight: 600 }}>{children}</strong>
        ),
        blockquote: ({ children }) => (
          <blockquote
            style={{
              borderLeft: "3px solid var(--border)",
              paddingLeft: 12,
              margin: "8px 0",
              color: "var(--text-muted)",
            }}
          >
            {children}
          </blockquote>
        ),
        h1: ({ children }) => (
          <h1 style={{ fontSize: 16, fontWeight: 600, margin: "12px 0 6px" }}>{children}</h1>
        ),
        h2: ({ children }) => (
          <h2 style={{ fontSize: 15, fontWeight: 600, margin: "10px 0 5px" }}>{children}</h2>
        ),
        h3: ({ children }) => (
          <h3 style={{ fontSize: 14, fontWeight: 600, margin: "8px 0 4px" }}>{children}</h3>
        ),
      }}
    >
      {content}
    </ReactMarkdown>
  );
}

/** Modal that shows the raw passages that were fed to the LLM for a source. */
function SourceModal({
  source,
  onClose,
}: {
  source: SourceInfo;
  onClose: () => void;
}) {
  // Close on Escape key
  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [onClose]);

  return (
    <div
      onClick={onClose}
      style={{
        position: "fixed",
        inset: 0,
        background: "rgba(0,0,0,0.4)",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        zIndex: 100,
        padding: 24,
      }}
    >
      <div
        onClick={(e) => e.stopPropagation()}
        style={{
          background: "var(--surface)",
          border: "1px solid var(--border)",
          borderRadius: 10,
          width: "100%",
          maxWidth: 680,
          maxHeight: "80vh",
          display: "flex",
          flexDirection: "column",
          boxShadow: "0 8px 32px rgba(0,0,0,0.18)",
        }}
      >
        {/* Header */}
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            padding: "14px 18px",
            borderBottom: "1px solid var(--border)",
            flexShrink: 0,
          }}
        >
          <div>
            <div style={{ fontWeight: 600, fontSize: 14 }}>
              &#128196; {source.filename}
            </div>
            <div style={{ fontSize: 12, color: "var(--text-muted)", marginTop: 2 }}>
              {source.chunks} passage{source.chunks !== 1 ? "s" : ""} retrieved
              &nbsp;·&nbsp;
              <span
                style={{
                  color: "var(--accent)",
                  fontWeight: 600,
                }}
              >
                {Math.round(source.score * 100)}% relevance
              </span>
            </div>
          </div>
          <button
            onClick={onClose}
            style={{
              background: "none",
              border: "none",
              fontSize: 20,
              cursor: "pointer",
              color: "var(--text-muted)",
              lineHeight: 1,
              padding: "2px 6px",
            }}
          >
            ×
          </button>
        </div>

        {/* Passages */}
        <div style={{ overflowY: "auto", padding: "16px 18px", display: "flex", flexDirection: "column", gap: 12 }}>
          {source.passages.map((text, i) => (
            <div key={i}>
              <div
                style={{
                  fontSize: 11,
                  color: "var(--text-muted)",
                  marginBottom: 6,
                  textTransform: "uppercase",
                  letterSpacing: "0.05em",
                  fontWeight: 500,
                }}
              >
                Passage {i + 1}
              </div>
              <div
                style={{
                  background: "var(--source-bg)",
                  border: "1px solid var(--border)",
                  borderRadius: 6,
                  padding: "10px 14px",
                  fontSize: 13,
                  lineHeight: 1.7,
                  whiteSpace: "pre-wrap",
                  wordBreak: "break-word",
                  fontFamily: "var(--font-mono)",
                  color: "var(--text)",
                }}
              >
                {text}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

type UploadStatus =
  | { state: "idle" }
  | { state: "uploading"; filenames: string[] }
  | { state: "indexing"; filenames: string[] }
  | { state: "done"; documents: number; chunks: number }
  | { state: "error"; message: string };

function UploadPanel() {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [uploadStatus, setUploadStatus] = useState<UploadStatus>({ state: "idle" });

  async function handleFiles(files: FileList | null) {
    if (!files || files.length === 0) return;

    const filenames = Array.from(files).map((f) => f.name);
    setUploadStatus({ state: "uploading", filenames });

    const formData = new FormData();
    for (const file of Array.from(files)) {
      formData.append("files", file);
    }

    try {
      setUploadStatus({ state: "indexing", filenames });
      const res = await fetch(`${API_BASE}/upload`, {
        method: "POST",
        body: formData,
      });

      if (!res.ok) {
        const err = await res.json().catch(() => null);
        throw new Error(err?.detail || `Server error ${res.status}`);
      }

      const data = await res.json();
      setUploadStatus({
        state: "done",
        documents: data.documents_processed,
        chunks: data.chunks_created,
      });
    } catch (err: any) {
      setUploadStatus({ state: "error", message: err.message || "Upload failed" });
    }

    if (fileInputRef.current) fileInputRef.current.value = "";
  }

  const busy = uploadStatus.state === "uploading" || uploadStatus.state === "indexing";

  return (
    <div
      style={{
        background: "var(--surface)",
        border: "1px solid var(--border)",
        borderRadius: "var(--radius)",
        padding: "12px 14px",
        display: "flex",
        alignItems: "center",
        gap: 12,
        flexShrink: 0,
      }}
    >
      <input
        ref={fileInputRef}
        type="file"
        accept=".pdf,.txt"
        multiple
        style={{ display: "none" }}
        onChange={(e) => handleFiles(e.target.files)}
        disabled={busy}
      />

      <button
        onClick={() => fileInputRef.current?.click()}
        disabled={busy}
        style={{
          display: "flex",
          alignItems: "center",
          gap: 6,
          padding: "6px 14px",
          borderRadius: 6,
          border: "1px solid var(--border)",
          background: busy ? "var(--border)" : "var(--surface)",
          color: busy ? "var(--text-muted)" : "var(--text)",
          fontSize: 13,
          fontWeight: 500,
          cursor: busy ? "not-allowed" : "pointer",
          fontFamily: "var(--font-sans)",
          whiteSpace: "nowrap",
          transition: "border-color 0.15s",
        }}
        onMouseEnter={(e) => {
          if (!busy) (e.currentTarget as HTMLButtonElement).style.borderColor = "var(--accent)";
        }}
        onMouseLeave={(e) => {
          (e.currentTarget as HTMLButtonElement).style.borderColor = "var(--border)";
        }}
      >
        &#128196; Upload documents
      </button>

      <div style={{ fontSize: 13, color: "var(--text-muted)", flex: 1 }}>
        {uploadStatus.state === "idle" && (
          <span>PDF or TXT files</span>
        )}
        {uploadStatus.state === "uploading" && (
          <span style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <Spinner />
            Uploading {uploadStatus.filenames.join(", ")}…
          </span>
        )}
        {uploadStatus.state === "indexing" && (
          <span style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <Spinner />
            <span>
              Building vector index for{" "}
              <strong style={{ color: "var(--text)" }}>
                {uploadStatus.filenames.join(", ")}
              </strong>
              … this may take a moment
            </span>
          </span>
        )}
        {uploadStatus.state === "done" && (
          <span style={{ color: "#16a34a" }}>
            ✓ Indexed {uploadStatus.documents} document{uploadStatus.documents !== 1 ? "s" : ""}
            {" "}({uploadStatus.chunks} chunks)
          </span>
        )}
        {uploadStatus.state === "error" && (
          <span style={{ color: "var(--error)" }}>
            ✗ {uploadStatus.message}
          </span>
        )}
      </div>
    </div>
  );
}

function Spinner() {
  return (
    <span
      style={{
        display: "inline-block",
        width: 13,
        height: 13,
        border: "2px solid var(--border)",
        borderTopColor: "var(--accent)",
        borderRadius: "50%",
        animation: "spin 0.7s linear infinite",
        flexShrink: 0,
      }}
    />
  );
}

/** Colour-coded badge for a 0-1 metric value. */
function MetricBadge({ label, value, tooltip }: { label: string; value: number; tooltip: string }) {
  const pct = Math.round(value * 100);
  const color =
    pct >= 70 ? "#16a34a"   // green
    : pct >= 40 ? "#d97706" // amber
    : "#dc2626";             // red

  return (
    <div
      title={tooltip}
      style={{
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        gap: 3,
        cursor: "help",
      }}
    >
      <span
        style={{
          fontSize: 13,
          fontWeight: 700,
          color,
        }}
      >
        {pct}%
      </span>
      <span
        style={{
          fontSize: 10,
          color: "var(--text-muted)",
          textTransform: "uppercase",
          letterSpacing: "0.04em",
          whiteSpace: "nowrap",
        }}
      >
        {label}
      </span>
    </div>
  );
}

/** Three-metric quality panel shown below sources after each assistant turn. */
function EvalMetricsPanel({ metrics }: { metrics: EvalMetrics }) {
  return (
    <div
      style={{
        marginTop: 8,
        maxWidth: "85%",
      }}
    >
      <div
        style={{
          fontSize: 11,
          color: "var(--text-muted)",
          marginBottom: 4,
          textTransform: "uppercase",
          letterSpacing: "0.05em",
          fontWeight: 500,
        }}
      >
        RAG Quality
      </div>
      <div
        style={{
          display: "flex",
          gap: 12,
          padding: "8px 14px",
          background: "var(--source-bg)",
          border: "1px solid var(--border)",
          borderRadius: 6,
        }}
      >
        <MetricBadge
          label="Context Precision"
          value={metrics.context_precision}
          tooltip="Fraction of retrieved chunks the reranker rated as relevant (score ≥ 0.5). Higher = less noise in the retrieved set."
        />
        <div style={{ width: 1, background: "var(--border)" }} />
        <MetricBadge
          label="Retrieval Score"
          value={metrics.avg_retrieval_score}
          tooltip="Mean reranker confidence across all retrieved chunks. Higher = the retrieved passages are strongly relevant to the question."
        />
        <div style={{ width: 1, background: "var(--border)" }} />
        <MetricBadge
          label="Faithfulness"
          value={metrics.answer_faithfulness}
          tooltip="Semantic similarity between the answer and the retrieved context. Higher = the answer stays close to source material (less hallucination risk)."
        />
      </div>
    </div>
  );
}

export default function ChatInterface() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [activeSource, setActiveSource] = useState<SourceInfo | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  function handleInputChange(value: string) {
    setInput(value);
    if (inputRef.current) {
      inputRef.current.style.height = "auto";
      inputRef.current.style.height = inputRef.current.scrollHeight + "px";
    }
  }

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    const question = input.trim();
    if (!question || loading) return;

    setInput("");
    if (inputRef.current) inputRef.current.style.height = "auto";

    const userMsg: Message = { role: "user", content: question };
    const assistantMsg: Message = {
      role: "assistant",
      content: "",
      thinking: "",
      thinkingDone: false,
      isStreaming: true,
    };
    setMessages((prev) => [...prev, userMsg, assistantMsg]);
    setLoading(true);

    try {
      // Build history from settled (non-streaming, non-error) messages before this turn.
      // Cap at last 10 messages (5 turns) to stay within context limits.
      const history = messages
        .filter((m) => !m.isStreaming && !m.error && m.content)
        .slice(-10)
        .map((m) => ({ role: m.role, content: m.content }));

      const response = await fetch(`${API_BASE}/ask/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, history }),
      });

      if (!response.ok) {
        const errBody = await response.json().catch(() => null);
        throw new Error(
          errBody?.detail || `Server returned ${response.status}`
        );
      }

      const reader = response.body?.getReader();
      if (!reader) throw new Error("No response body");

      const decoder = new TextDecoder();
      let buffer = "";
      let accumulated = ""; // raw token stream including <think> tags
      let sources: SourceInfo[] = [];
      let evalMetrics: EvalMetrics | undefined;
      // currentEvent persists across chunk boundaries per the SSE spec.
      // It is reset only when a blank line signals the end of an SSE message.
      let currentEvent = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";

        for (const line of lines) {
          if (line === "") {
            // Blank line = end of SSE message; reset event type for next message.
            currentEvent = "";
            continue;
          }

          if (line.startsWith("event:")) {
            currentEvent = line.slice(6).trim();
            continue;
          }

          if (!line.startsWith("data:")) continue;

          const raw = line.slice(5).trim();
          if (!raw) continue;

          let payload: any;
          try {
            payload = JSON.parse(raw);
          } catch {
            continue; // not JSON (e.g. SSE comment), skip
          }

          console.log("[SSE] event:", currentEvent, "| payload keys:", Object.keys(payload));

          if (currentEvent === "token" && payload.token) {
            accumulated += payload.token;
            const parsed = parseContent(accumulated);
            setMessages((prev) => {
              const updated = [...prev];
              const last = updated[updated.length - 1];
              if (last.role === "assistant") {
                updated[updated.length - 1] = {
                  ...last,
                  content: parsed.answer,
                  thinking: parsed.thinking,
                  thinkingDone: parsed.thinkingDone,
                };
              }
              return updated;
            });
          } else if (currentEvent === "done") {
            console.log("[SSE done] sources:", payload.sources?.length, "| eval_metrics:", payload.eval_metrics);
            sources = payload.sources ?? [];
            evalMetrics = payload.eval_metrics ?? undefined;
          } else if (currentEvent === "error") {
            console.error("[SSE error]", payload.error);
            throw new Error(payload.error || "Stream error");
          } else {
            console.warn("[SSE] unhandled event type:", JSON.stringify(currentEvent), "payload:", payload);
          }
        }
      }

      console.log("[SSE stream ended] sources:", sources.length, "| evalMetrics:", evalMetrics);

      const parsed = parseContent(accumulated);
      setMessages((prev) => {
        const updated = [...prev];
        const last = updated[updated.length - 1];
        if (last.role === "assistant") {
          updated[updated.length - 1] = {
            ...last,
            content: parsed.answer || "No response generated.",
            thinking: parsed.thinking,
            thinkingDone: true,
            sources,
            eval_metrics: evalMetrics,
            isStreaming: false,
          };
        }
        return updated;
      });
    } catch (err: any) {
      setMessages((prev) => {
        const updated = [...prev];
        const last = updated[updated.length - 1];
        if (last.role === "assistant") {
          updated[updated.length - 1] = {
            ...last,
            content: err.message || "Something went wrong.",
            isStreaming: false,
            error: true,
          };
        }
        return updated;
      });
    } finally {
      setLoading(false);
    }
  }

  return (
    <div style={{ flex: 1, display: "flex", flexDirection: "column", gap: 16 }}>
      {activeSource && (
        <SourceModal source={activeSource} onClose={() => setActiveSource(null)} />
      )}
      {/* Document upload */}
      <UploadPanel />
      {/* Message history */}
      <div style={{ flex: 1, overflowY: "auto" }}>
        {messages.length === 0 && (
          <div
            style={{
              textAlign: "center",
              padding: "60px 20px",
              color: "var(--text-muted)",
              fontSize: 14,
            }}
          >
            <p style={{ fontSize: 28, marginBottom: 12 }}>📚</p>
            <p>No messages yet. Ask something about your documents.</p>
          </div>
        )}

        {messages.map((msg, i) => (
          <div
            key={i}
            style={{
              marginBottom: 20,
              display: "flex",
              flexDirection: "column",
              alignItems: msg.role === "user" ? "flex-end" : "flex-start",
            }}
          >
            {/* Reasoning section (assistant only) */}
            {msg.role === "assistant" && msg.thinking !== undefined && (
              <ThinkingSection
                thinking={msg.thinking}
                done={msg.thinkingDone ?? true}
              />
            )}

            {/* Message bubble */}
            <div
              style={{
                maxWidth: "85%",
                padding: "10px 14px",
                borderRadius: "var(--radius)",
                fontSize: 14,
                lineHeight: 1.65,
                wordBreak: "break-word",
                ...(msg.role === "user"
                  ? {
                      background: "var(--accent)",
                      color: "#fff",
                      whiteSpace: "pre-wrap",
                    }
                  : {
                      background: msg.error ? "#fef2f2" : "var(--surface)",
                      border: `1px solid ${
                        msg.error ? "#fecaca" : "var(--border)"
                      }`,
                      color: msg.error ? "var(--error)" : "var(--text)",
                    }),
              }}
            >
              {msg.role === "assistant" && !msg.error ? (
                <>
                  {msg.content ? (
                    <MarkdownContent content={msg.content} />
                  ) : (
                    !msg.thinkingDone && (
                      <span style={{ color: "var(--text-muted)", fontSize: 13 }}>
                        …
                      </span>
                    )
                  )}
                  {msg.isStreaming && msg.content && (
                    <span
                      style={{
                        display: "inline-block",
                        width: 6,
                        height: 16,
                        background: "var(--accent)",
                        marginLeft: 2,
                        verticalAlign: "text-bottom",
                        animation: "blink 0.8s step-end infinite",
                      }}
                    />
                  )}
                </>
              ) : (
                <span style={{ whiteSpace: "pre-wrap" }}>{msg.content}</span>
              )}
            </div>

            {/* RAG quality metrics */}
            {msg.eval_metrics && !msg.isStreaming && (
              <EvalMetricsPanel metrics={msg.eval_metrics} />
            )}

            {/* Sources */}
            {msg.sources && msg.sources.length > 0 && (
              <div style={{ marginTop: 8, maxWidth: "85%" }}>
                <div
                  style={{
                    fontSize: 11,
                    color: "var(--text-muted)",
                    marginBottom: 4,
                    textTransform: "uppercase",
                    letterSpacing: "0.05em",
                    fontWeight: 500,
                  }}
                >
                  Sources
                </div>
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                  {msg.sources.map((src) => (
                    <button
                      key={src.filename}
                      onClick={() => setActiveSource(src)}
                      title="Click to view retrieved passages"
                      style={{
                        display: "flex",
                        alignItems: "center",
                        gap: 6,
                        fontSize: 12,
                        padding: "4px 10px",
                        borderRadius: 6,
                        background: "var(--source-bg)",
                        border: "1px solid var(--border)",
                        color: "var(--text)",
                        cursor: "pointer",
                        fontFamily: "var(--font-sans)",
                        transition: "border-color 0.15s, background 0.15s",
                      }}
                      onMouseEnter={(e) => {
                        (e.currentTarget as HTMLButtonElement).style.borderColor = "var(--accent)";
                        (e.currentTarget as HTMLButtonElement).style.background = "var(--accent-light)";
                      }}
                      onMouseLeave={(e) => {
                        (e.currentTarget as HTMLButtonElement).style.borderColor = "var(--border)";
                        (e.currentTarget as HTMLButtonElement).style.background = "var(--source-bg)";
                      }}
                    >
                      <span style={{ color: "var(--text-muted)", fontSize: 13 }}>
                        &#128196;
                      </span>
                      <span style={{ fontWeight: 500 }}>{src.filename}</span>
                      <span
                        style={{
                          background: "var(--accent-light)",
                          color: "var(--accent)",
                          fontSize: 11,
                          fontWeight: 600,
                          padding: "1px 5px",
                          borderRadius: 4,
                        }}
                      >
                        {Math.round(src.score * 100)}%
                      </span>
                      {src.chunks > 1 && (
                        <span style={{ color: "var(--text-muted)", fontSize: 11 }}>
                          {src.chunks} passages
                        </span>
                      )}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        ))}
        <div ref={bottomRef} />
      </div>

      {/* Input form */}
      <form
        onSubmit={handleSubmit}
        style={{
          display: "flex",
          gap: 10,
          alignItems: "flex-end",
          background: "var(--surface)",
          border: "1px solid var(--border)",
          borderRadius: "var(--radius)",
          padding: "8px 10px",
        }}
      >
        <textarea
          ref={inputRef}
          value={input}
          onChange={(e) => handleInputChange(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              handleSubmit(e);
            }
          }}
          placeholder="Ask a question..."
          rows={1}
          disabled={loading}
          style={{
            flex: 1,
            border: "none",
            outline: "none",
            resize: "none",
            fontSize: 14,
            lineHeight: 1.5,
            fontFamily: "var(--font-sans)",
            background: "transparent",
            color: "var(--text)",
            maxHeight: 120,
            overflow: "auto",
          }}
        />
        <button
          type="submit"
          disabled={loading || !input.trim()}
          style={{
            padding: "8px 18px",
            borderRadius: 6,
            border: "none",
            background:
              loading || !input.trim() ? "var(--border)" : "var(--accent)",
            color: loading || !input.trim() ? "var(--text-muted)" : "#fff",
            fontSize: 13,
            fontWeight: 500,
            cursor: loading || !input.trim() ? "not-allowed" : "pointer",
            transition: "background 0.15s ease",
            whiteSpace: "nowrap",
          }}
        >
          {loading ? "Thinking..." : "Send"}
        </button>
      </form>

      <style>{`
        @keyframes blink {
          50% { opacity: 0; }
        }
        @keyframes pulse {
          0%, 100% { opacity: 1; }
          50% { opacity: 0.3; }
        }
        @keyframes spin {
          to { transform: rotate(360deg); }
        }
      `}</style>
    </div>
  );
}
