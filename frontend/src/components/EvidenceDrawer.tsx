import { useState } from 'react';
import {
  ChevronRight,
  FileText,
  Image as ImageIcon,
  Maximize2,
  PanelRightClose,
  Sparkles,
  X,
} from 'lucide-react';
import type { RetrievedChunk } from '../types';

interface EvidenceDrawerProps {
  open: boolean;
  onToggle: () => void;
  sources: RetrievedChunk[];
  highlightedChunkId: string | null;
  onClearHighlight: () => void;
}

export function EvidenceDrawer({
  open,
  onToggle,
  sources,
  highlightedChunkId,
  onClearHighlight,
}: EvidenceDrawerProps) {
  const [previewImage, setPreviewImage] = useState<{ url: string; title: string } | null>(
    null
  );

  if (!open) {
    return (
      <button
        onClick={onToggle}
        className="border-l border-zinc-200 dark:border-zinc-800 bg-zinc-50 dark:bg-zinc-900/50 px-2 py-4 flex flex-col items-center gap-2 text-xs text-zinc-500 hover:text-zinc-900 dark:hover:text-zinc-100 transition-colors"
        title="Open Retrieved Evidence Drawer"
      >
        <ChevronRight className="w-4 h-4 rotate-180" />
        <span className="[writing-mode:vertical-rl] tracking-wide font-medium">
          Evidence ({sources.length})
        </span>
      </button>
    );
  }

  return (
    <>
      <aside className="w-80 xl:w-96 shrink-0 border-l border-zinc-200 dark:border-zinc-800 bg-zinc-50/70 dark:bg-zinc-900/40 flex flex-col h-full">
        <div className="flex items-center justify-between px-4 py-3 border-b border-zinc-200 dark:border-zinc-800">
          <div className="flex items-center gap-2">
            <Sparkles className="w-4 h-4 text-indigo-500" />
            <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-700 dark:text-zinc-200">
              Retrieved Evidence ({sources.length})
            </h2>
          </div>
          <button
            onClick={onToggle}
            className="p-1 rounded-md text-zinc-500 hover:bg-zinc-200/60 dark:hover:bg-zinc-800"
            title="Collapse drawer"
          >
            <PanelRightClose className="w-4 h-4" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-3 space-y-3">
          {sources.length === 0 ? (
            <div className="p-8 text-center text-xs text-zinc-500">
              Ask a question to inspect the exact retrieved chunks, relevance scores, and visual thumbnails here.
            </div>
          ) : (
            sources.map((src, idx) => {
              const isHighlighted = highlightedChunkId === src.chunk_id;
              return (
                <div
                  key={src.chunk_id}
                  id={`evidence-${src.chunk_id}`}
                  onClick={onClearHighlight}
                  className={`rounded-xl border p-3 space-y-2 transition-all ${
                    isHighlighted
                      ? 'border-indigo-500 bg-indigo-500/10 ring-2 ring-indigo-500/30'
                      : 'border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-950/70'
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="flex items-center gap-1.5 text-xs font-semibold text-zinc-900 dark:text-zinc-100">
                        <span className="inline-flex items-center justify-center w-4 h-4 rounded bg-indigo-600/15 text-indigo-600 dark:text-indigo-400 text-[10px] font-bold shrink-0">
                          {idx + 1}
                        </span>
                        {src.image_url ? (
                          <ImageIcon className="w-3.5 h-3.5 text-emerald-500 shrink-0" />
                        ) : (
                          <FileText className="w-3.5 h-3.5 text-indigo-400 shrink-0" />
                        )}
                        <span className="truncate" title={src.rel_path}>
                          {src.filename}
                        </span>
                      </div>
                      <div className="text-[11px] text-zinc-500 truncate mt-0.5">
                        {src.rel_path} · {src.location}
                      </div>
                    </div>

                    <div className="flex flex-col items-end shrink-0">
                      <span className="rounded-md bg-indigo-500/10 px-1.5 py-0.5 text-[10px] font-mono font-semibold text-indigo-600 dark:text-indigo-300">
                        {Math.round(src.score * 100)}%
                      </span>
                      <span className="text-[9px] text-zinc-400 mt-0.5">
                        {src.dense_rank ? `V#${src.dense_rank}` : ''}
                        {src.dense_rank && src.bm25_rank ? ' · ' : ''}
                        {src.bm25_rank ? `B#${src.bm25_rank}` : ''}
                      </span>
                    </div>
                  </div>

                  {src.image_url && (
                    <div className="relative group rounded-lg overflow-hidden border border-zinc-200 dark:border-zinc-800 bg-zinc-100 dark:bg-zinc-900">
                      <img
                        src={src.image_url}
                        alt={src.filename}
                        className="w-full max-h-40 object-contain cursor-pointer"
                        onClick={() =>
                          setPreviewImage({
                            url: src.image_url!,
                            title: `${src.filename} (${src.location})`,
                          })
                        }
                      />
                      <button
                        onClick={() =>
                          setPreviewImage({
                            url: src.image_url!,
                            title: `${src.filename} (${src.location})`,
                          })
                        }
                        className="absolute top-1.5 right-1.5 p-1 rounded-md bg-black/60 text-white opacity-0 group-hover:opacity-100 transition-opacity"
                        title="Expand image"
                      >
                        <Maximize2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  )}

                  <p className="text-xs leading-relaxed text-zinc-700 dark:text-zinc-300 whitespace-pre-wrap break-words max-h-44 overflow-y-auto">
                    {src.content.replace(src.breadcrumb, '').trim()}
                  </p>
                </div>
              );
            })
          )}
        </div>
      </aside>

      {/* Lightbox Image Modal */}
      {previewImage && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-6"
          onClick={() => setPreviewImage(null)}
        >
          <div
            className="relative max-w-4xl max-h-full rounded-xl overflow-hidden bg-zinc-950 border border-zinc-800 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between px-4 py-2.5 border-b border-zinc-800 text-xs text-zinc-200">
              <span className="font-medium truncate">{previewImage.title}</span>
              <button
                onClick={() => setPreviewImage(null)}
                className="p-1 rounded hover:bg-zinc-800"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <img
              src={previewImage.url}
              alt={previewImage.title}
              className="max-h-[80vh] w-auto object-contain mx-auto"
            />
          </div>
        </div>
      )}
    </>
  );
}
