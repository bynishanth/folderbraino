import { useMemo, useRef, useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import {
  Bot,
  FileCheck2,
  Filter,
  Image as ImageIcon,
  Send,
  Square,
  Trash2,
  User,
} from 'lucide-react';
import type { ChatFilter, ChatTurn, FileRecord, RetrievedChunk } from '../types';

interface ChatPanelProps {
  turns: ChatTurn[];
  isStreaming: boolean;
  files: FileRecord[];
  selectedFilePaths: string[];
  onSendMessage: (query: string, filters: ChatFilter) => void;
  onStopStreaming: () => void;
  onClearChat: () => void;
  onCitationClick: (chunk: RetrievedChunk, allSources: RetrievedChunk[]) => void;
}

const CITATION_REGEX = /(\[[^\]\n]+\.(?:pdf|png|jpe?g|webp|bmp|docx|pptx|xlsx|csv|tsv|json|md|txt|html?|py|js|ts|jsx|tsx|java|cpp|sql|yaml|yml|mp3|wav|m4a|mp4|mov)[^\]\n]*\])/gi;

function findMatchingSource(
  citationText: string,
  sources: RetrievedChunk[]
): RetrievedChunk | undefined {
  const clean = citationText.slice(1, -1).toLowerCase();
  return sources.find(
    (s) =>
      clean.includes(s.filename.toLowerCase()) ||
      clean.includes(s.rel_path.toLowerCase())
  );
}

function CitationAwareText({
  text,
  sources,
  onCitationClick,
}: {
  text: string;
  sources: RetrievedChunk[];
  onCitationClick: (chunk: RetrievedChunk, allSources: RetrievedChunk[]) => void;
}) {
  const parts = text.split(CITATION_REGEX);
  return (
    <>
      {parts.map((part, idx) => {
        if (idx % 2 === 1) {
          const matched = findMatchingSource(part, sources);
          return (
            <button
              key={idx}
              type="button"
              onClick={() => matched && onCitationClick(matched, sources)}
              title={
                matched
                  ? `Inspect ${matched.rel_path} (${matched.location})`
                  : part
              }
              className={`inline-flex items-center gap-1 mx-0.5 px-1.5 py-0.5 rounded-md text-[11px] font-medium align-baseline transition-colors ${
                matched
                  ? 'bg-indigo-500/15 text-indigo-600 dark:text-indigo-300 hover:bg-indigo-500/25 cursor-pointer border border-indigo-500/25'
                  : 'bg-zinc-200/70 dark:bg-zinc-800 text-zinc-700 dark:text-zinc-300'
              }`}
            >
              {part}
            </button>
          );
        }
        return <span key={idx}>{part}</span>;
      })}
    </>
  );
}

export function ChatPanel({
  turns,
  isStreaming,
  files,
  selectedFilePaths,
  onSendMessage,
  onStopStreaming,
  onClearChat,
  onCitationClick,
}: ChatPanelProps) {
  const [input, setInput] = useState('');
  const [subfolder, setSubfolder] = useState<string>('');
  const [fileTypeFilter, setFileTypeFilter] = useState<string>('');
  const bottomRef = useRef<HTMLDivElement>(null);

  const subfolders = useMemo(() => {
    const dirs = new Set<string>();
    for (const f of files) {
      const parts = f.rel_path.split('/');
      if (parts.length > 1) {
        for (let i = 1; i < parts.length; i++) {
          dirs.add(parts.slice(0, i).join('/'));
        }
      }
    }
    return Array.from(dirs).sort();
  }, [files]);

  const fileTypes = useMemo(() => {
    const types = new Set<string>();
    files.forEach((f) => types.add(f.file_type));
    return Array.from(types).sort();
  }, [files]);

  const handleSubmit = (e?: React.FormEvent) => {
    e?.preventDefault();
    const q = input.trim();
    if (!q || isStreaming) return;
    const filters: ChatFilter = {
      subfolder: subfolder || undefined,
      file_types: fileTypeFilter ? [fileTypeFilter] : [],
      file_paths: selectedFilePaths,
    };
    setInput('');
    onSendMessage(q, filters);
    setTimeout(() => bottomRef.current?.scrollIntoView({ behavior: 'smooth' }), 50);
  };

  return (
    <main className="flex-1 flex flex-col min-w-0 h-full bg-white dark:bg-zinc-950">
      {/* Chat Scope Filter Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-5 py-2.5 border-b border-zinc-200 dark:border-zinc-800 bg-zinc-50/50 dark:bg-zinc-900/30">
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="inline-flex items-center gap-1 text-zinc-500 font-medium">
            <Filter className="w-3.5 h-3.5" />
            Scope:
          </span>

          <select
            value={subfolder}
            onChange={(e) => setSubfolder(e.target.value)}
            className="rounded-md border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 px-2 py-1 text-xs text-zinc-700 dark:text-zinc-300"
          >
            <option value="">All folders</option>
            {subfolders.map((dir) => (
              <option key={dir} value={dir}>
                {dir}/
              </option>
            ))}
          </select>

          <select
            value={fileTypeFilter}
            onChange={(e) => setFileTypeFilter(e.target.value)}
            className="rounded-md border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 px-2 py-1 text-xs text-zinc-700 dark:text-zinc-300"
          >
            <option value="">All file types</option>
            {fileTypes.map((ft) => (
              <option key={ft} value={ft}>
                {ft}
              </option>
            ))}
          </select>

          {selectedFilePaths.length > 0 && (
            <span className="inline-flex items-center gap-1 rounded-md bg-indigo-500/15 text-indigo-600 dark:text-indigo-300 px-2 py-1 text-[11px] font-medium">
              <FileCheck2 className="w-3 h-3" />
              {selectedFilePaths.length} selected file(s)
            </span>
          )}
        </div>

        {turns.length > 0 && (
          <button
            onClick={onClearChat}
            className="inline-flex items-center gap-1 text-xs text-zinc-500 hover:text-zinc-900 dark:hover:text-zinc-200"
          >
            <Trash2 className="w-3.5 h-3.5" />
            Clear chat
          </button>
        )}
      </div>

      {/* Messages Area */}
      <div className="flex-1 overflow-y-auto px-6 py-6 space-y-6">
        {turns.length === 0 ? (
          <div className="max-w-2xl mx-auto mt-12 text-center space-y-4">
            <div className="w-12 h-12 rounded-2xl bg-indigo-600/15 border border-indigo-500/25 flex items-center justify-center mx-auto text-indigo-500">
              <Bot className="w-6 h-6" />
            </div>
            <h1 className="text-xl font-semibold text-zinc-900 dark:text-zinc-100">
              Ask anything about your local folder
            </h1>
            <p className="text-sm text-zinc-500 dark:text-zinc-400">
              FolderBraino searches across PDFs, images, spreadsheets, docs, code, and transcripts
              with hybrid vector + BM25 retrieval, local reranking, and strict inline citations.
            </p>
            <div className="grid sm:grid-cols-2 gap-2.5 text-left pt-4">
              {[
                'Summarize the main findings across all documents and charts.',
                'Compare any metrics in the CSV/spreadsheets against the PDF report.',
                'What text or numbers appear in the images in this folder?',
                'Are there any conflicting figures or discrepancies across files?',
              ].map((suggestion) => (
                <button
                  key={suggestion}
                  onClick={() => setInput(suggestion)}
                  className="rounded-xl border border-zinc-200 dark:border-zinc-800 p-3 text-xs text-zinc-700 dark:text-zinc-300 hover:border-indigo-500/50 hover:bg-indigo-500/5 transition-colors"
                >
                  {suggestion}
                </button>
              ))}
            </div>
          </div>
        ) : (
          turns.map((turn) => (
            <div
              key={turn.id}
              className={`max-w-3xl mx-auto flex gap-3.5 ${
                turn.role === 'user' ? 'justify-end' : 'justify-start'
              }`}
            >
              {turn.role === 'assistant' && (
                <div className="w-7 h-7 rounded-lg bg-indigo-600/15 border border-indigo-500/25 flex items-center justify-center text-indigo-500 shrink-0 mt-0.5">
                  <Bot className="w-4 h-4" />
                </div>
              )}

              <div
                className={`rounded-2xl px-4 py-3 text-sm leading-relaxed max-w-[85%] ${
                  turn.role === 'user'
                    ? 'bg-indigo-600 text-white'
                    : 'bg-zinc-100/80 dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800 text-zinc-900 dark:text-zinc-100'
                }`}
              >
                {turn.role === 'user' ? (
                  <p className="whitespace-pre-wrap">{turn.content}</p>
                ) : (
                  <div className="space-y-3">
                    {turn.error && (
                      <div className="rounded-lg bg-rose-500/10 border border-rose-500/30 px-3 py-2 text-xs text-rose-500">
                        {turn.error}
                      </div>
                    )}

                    <div className="prose prose-sm dark:prose-invert max-w-none prose-table:border-collapse prose-th:border prose-th:border-zinc-300 dark:prose-th:border-zinc-700 prose-th:px-2.5 prose-th:py-1.5 prose-td:border prose-td:border-zinc-300 dark:prose-td:border-zinc-700 prose-td:px-2.5 prose-td:py-1.5 prose-pre:bg-zinc-950 prose-pre:border prose-pre:border-zinc-800">
                      <ReactMarkdown
                        remarkPlugins={[remarkGfm]}
                        components={{
                          p: ({ children }) => (
                            <p className="mb-2 last:mb-0">
                              {Array.isArray(children)
                                ? children.map((child, i) =>
                                    typeof child === 'string' ? (
                                      <CitationAwareText
                                        key={i}
                                        text={child}
                                        sources={turn.sources || []}
                                        onCitationClick={onCitationClick}
                                      />
                                    ) : (
                                      child
                                    )
                                  )
                                : typeof children === 'string' ? (
                                    <CitationAwareText
                                      text={children}
                                      sources={turn.sources || []}
                                      onCitationClick={onCitationClick}
                                    />
                                  ) : (
                                    children
                                  )}
                            </p>
                          ),
                          li: ({ children }) => (
                            <li>
                              {Array.isArray(children)
                                ? children.map((child, i) =>
                                    typeof child === 'string' ? (
                                      <CitationAwareText
                                        key={i}
                                        text={child}
                                        sources={turn.sources || []}
                                        onCitationClick={onCitationClick}
                                      />
                                    ) : (
                                      child
                                    )
                                  )
                                : typeof children === 'string' ? (
                                    <CitationAwareText
                                      text={children}
                                      sources={turn.sources || []}
                                      onCitationClick={onCitationClick}
                                    />
                                  ) : (
                                    children
                                  )}
                            </li>
                          ),
                        }}
                      >
                        {turn.content ||
                          (turn.isStreaming
                            ? turn.statusText || 'Thinking...'
                            : '')}
                      </ReactMarkdown>
                    </div>

                    {turn.isStreaming && !turn.content && (
                      <div className="text-[11px] text-indigo-400 animate-pulse">
                        Local CPU inference may take ~30–90s for initial prompt processing. Retrieved sources appear in Evidence immediately.
                      </div>
                    )}

                    {turn.attachedImages && turn.attachedImages.length > 0 && (
                      <div className="flex flex-wrap items-center gap-1.5 pt-1 text-[11px] text-emerald-600 dark:text-emerald-400">
                        <ImageIcon className="w-3.5 h-3.5" />
                        <span>Multimodal images inspected: {turn.attachedImages.join(', ')}</span>
                      </div>
                    )}

                    {turn.sources && turn.sources.length > 0 && (
                      <div className="flex flex-wrap gap-1.5 pt-2 border-t border-zinc-200/80 dark:border-zinc-800">
                        {turn.sources.map((src) => (
                          <button
                            key={src.chunk_id}
                            onClick={() => onCitationClick(src, turn.sources || [])}
                            className="inline-flex items-center gap-1 rounded-md bg-white dark:bg-zinc-950 border border-zinc-200 dark:border-zinc-800 hover:border-indigo-500/60 px-2 py-0.5 text-[11px] text-zinc-700 dark:text-zinc-300 transition-colors"
                          >
                            <span className="font-medium">{src.filename}</span>
                            <span className="text-zinc-400">· {src.location}</span>
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </div>

              {turn.role === 'user' && (
                <div className="w-7 h-7 rounded-lg bg-zinc-200 dark:bg-zinc-800 flex items-center justify-center text-zinc-600 dark:text-zinc-300 shrink-0 mt-0.5">
                  <User className="w-4 h-4" />
                </div>
              )}
            </div>
          ))
        )}
        <div ref={bottomRef} />
      </div>

      {/* Input Composer */}
      <form
        onSubmit={handleSubmit}
        className="p-4 border-t border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-950"
      >
        <div className="max-w-3xl mx-auto flex items-end gap-2 rounded-2xl border border-zinc-300 dark:border-zinc-800 bg-zinc-50 dark:bg-zinc-900 px-3.5 py-2.5 focus-within:ring-2 focus-within:ring-indigo-500/40">
          <textarea
            rows={1}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                handleSubmit();
              }
            }}
            placeholder="Ask a question grounded in your indexed folder..."
            className="flex-1 resize-none bg-transparent text-sm text-zinc-900 dark:text-zinc-100 placeholder:text-zinc-400 focus:outline-none max-h-36"
          />
          {isStreaming ? (
            <button
              type="button"
              onClick={onStopStreaming}
              className="p-2 rounded-xl bg-rose-600 hover:bg-rose-500 text-white transition-colors"
              title="Stop generation"
            >
              <Square className="w-4 h-4" />
            </button>
          ) : (
            <button
              type="submit"
              disabled={!input.trim()}
              className="p-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-white transition-colors"
              title="Send message"
            >
              <Send className="w-4 h-4" />
            </button>
          )}
        </div>
      </form>
    </main>
  );
}
