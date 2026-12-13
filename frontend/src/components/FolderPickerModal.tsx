import { useEffect, useState } from 'react';
import {
  ChevronRight,
  Folder,
  FolderOpen,
  ArrowUp,
  X,
} from 'lucide-react';
import { browseFolders } from '../api/client';
import type { BrowseResponse } from '../types';

interface FolderPickerModalProps {
  open: boolean;
  initialPath?: string;
  onSelect: (path: string) => void;
  onClose: () => void;
}

export function FolderPickerModal({
  open,
  initialPath,
  onSelect,
  onClose,
}: FolderPickerModalProps) {
  const [data, setData] = useState<BrowseResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const loadPath = async (p?: string) => {
    setLoading(true);
    setError(null);
    try {
      const res = await browseFolders(p);
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to browse directory');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (open) {
      void loadPath(initialPath || undefined);
    }
  }, [open, initialPath]);

  if (!open) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-xs p-4">
      <div className="w-full max-w-lg rounded-xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 shadow-2xl overflow-hidden">
        <div className="flex items-center justify-between px-4 py-3 border-b border-zinc-200 dark:border-zinc-800">
          <div className="flex items-center gap-2 font-semibold text-sm text-zinc-900 dark:text-zinc-100">
            <FolderOpen className="w-4 h-4 text-indigo-500" />
            Choose Local Folder
          </div>
          <button
            onClick={onClose}
            className="p-1 rounded-md text-zinc-500 hover:bg-zinc-100 dark:hover:bg-zinc-800"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-4 space-y-3">
          {data && (
            <div className="flex items-center gap-2">
              <button
                disabled={!data.parent || loading}
                onClick={() => data.parent && void loadPath(data.parent)}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-medium border border-zinc-200 dark:border-zinc-700 hover:bg-zinc-100 dark:hover:bg-zinc-800 disabled:opacity-40"
              >
                <ArrowUp className="w-3.5 h-3.5" />
                Up
              </button>
              <div className="flex-1 truncate rounded-lg bg-zinc-100 dark:bg-zinc-950 px-3 py-1.5 text-xs font-mono text-zinc-700 dark:text-zinc-300 border border-zinc-200 dark:border-zinc-800">
                {data.current}
              </div>
            </div>
          )}

          {error && (
            <div className="rounded-lg bg-red-500/10 border border-red-500/30 px-3 py-2 text-xs text-red-500">
              {error}
            </div>
          )}

          <div className="h-64 overflow-y-auto rounded-lg border border-zinc-200 dark:border-zinc-800 divide-y divide-zinc-100 dark:divide-zinc-800/60">
            {loading ? (
              <div className="p-6 text-center text-xs text-zinc-500">Loading folders...</div>
            ) : data?.directories.length ? (
              data.directories.map((dir) => (
                <button
                  key={dir.path}
                  onClick={() => void loadPath(dir.path)}
                  className="w-full flex items-center justify-between px-3 py-2 text-left text-xs hover:bg-zinc-100 dark:hover:bg-zinc-800/70 transition-colors"
                >
                  <span className="flex items-center gap-2 truncate text-zinc-800 dark:text-zinc-200">
                    <Folder className="w-4 h-4 text-amber-500 shrink-0" />
                    <span className="truncate">{dir.name}</span>
                  </span>
                  <ChevronRight className="w-3.5 h-3.5 text-zinc-400 shrink-0" />
                </button>
              ))
            ) : (
              <div className="p-6 text-center text-xs text-zinc-500">No subdirectories found</div>
            )}
          </div>
        </div>

        <div className="flex items-center justify-end gap-2 px-4 py-3 border-t border-zinc-200 dark:border-zinc-800 bg-zinc-50 dark:bg-zinc-950/60">
          <button
            onClick={onClose}
            className="px-3 py-1.5 rounded-lg text-xs font-medium text-zinc-600 dark:text-zinc-400 hover:bg-zinc-200/60 dark:hover:bg-zinc-800"
          >
            Cancel
          </button>
          <button
            disabled={!data?.current}
            onClick={() => {
              if (data?.current) {
                onSelect(data.current);
                onClose();
              }
            }}
            className="px-3.5 py-1.5 rounded-lg text-xs font-medium bg-indigo-600 hover:bg-indigo-500 text-white disabled:opacity-50"
          >
            Select This Folder
          </button>
        </div>
      </div>
    </div>
  );
}
