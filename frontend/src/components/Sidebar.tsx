import { useMemo, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  CheckSquare,
  ChevronDown,
  ChevronRight,
  Clock,
  Eye,
  FileCode2,
  FileSpreadsheet,
  FileText,
  Film,
  Folder,
  FolderOpen,
  FolderSearch,
  Image as ImageIcon,
  Loader2,
  MinusCircle,
  RefreshCw,
  Search,
  Square,
  Trash2,
  Wrench,
} from 'lucide-react';
import type { FileRecord, FileStatus, SyncProgressState } from '../types';
import { FolderPickerModal } from './FolderPickerModal';

interface SidebarProps {
  open: boolean;
  syncState: SyncProgressState;
  files: FileRecord[];
  selectedFilePaths: string[];
  onToggleFileSelect: (filePath: string) => void;
  onClearSelectedFiles: () => void;
  onDeleteFiles: (filePaths: string[], deleteAll?: boolean) => Promise<void>;
  onScanFolder: (folderPath: string, forceReindex?: boolean) => Promise<void>;
  onToggleWatcher: (enabled: boolean) => Promise<void>;
  onOpenSettings: () => void;
  scanError: string | null;
}

interface TreeNode {
  name: string;
  path: string;
  children: Map<string, TreeNode>;
  file?: FileRecord;
}

function buildFileTree(files: FileRecord[]): TreeNode {
  const root: TreeNode = { name: '', path: '', children: new Map() };
  for (const file of files) {
    const parts = file.rel_path.split('/').filter(Boolean);
    let current = root;
    parts.forEach((part, idx) => {
      const isLeaf = idx === parts.length - 1;
      const nodePath = parts.slice(0, idx + 1).join('/');
      if (!current.children.has(part)) {
        current.children.set(part, {
          name: part,
          path: nodePath,
          children: new Map(),
          file: isLeaf ? file : undefined,
        });
      }
      const next = current.children.get(part)!;
      if (isLeaf) next.file = file;
      current = next;
    });
  }
  return root;
}

function fileIcon(category: string) {
  switch (category) {
    case 'image':
      return <ImageIcon className="w-3.5 h-3.5 text-emerald-500 shrink-0" />;
    case 'spreadsheet':
      return <FileSpreadsheet className="w-3.5 h-3.5 text-teal-500 shrink-0" />;
    case 'code':
      return <FileCode2 className="w-3.5 h-3.5 text-sky-500 shrink-0" />;
    case 'media':
      return <Film className="w-3.5 h-3.5 text-purple-500 shrink-0" />;
    default:
      return <FileText className="w-3.5 h-3.5 text-indigo-400 shrink-0" />;
  }
}

function statusBadge(status: FileStatus, error?: string | null) {
  const title = error || status;
  switch (status) {
    case 'indexed':
      return (
        <span title={title} className="inline-flex items-center text-emerald-500">
          <CheckCircle2 className="w-3.5 h-3.5" />
        </span>
      );
    case 'indexing':
      return (
        <span title="Indexing..." className="inline-flex items-center text-indigo-500">
          <Loader2 className="w-3.5 h-3.5 animate-spin" />
        </span>
      );
    case 'pending':
      return (
        <span title="Pending" className="inline-flex items-center text-amber-500">
          <Clock className="w-3.5 h-3.5" />
        </span>
      );
    case 'failed':
      return (
        <span title={title} className="inline-flex items-center text-rose-500">
          <AlertCircle className="w-3.5 h-3.5" />
        </span>
      );
    case 'skipped':
      return (
        <span title={title} className="inline-flex items-center text-zinc-400">
          <MinusCircle className="w-3.5 h-3.5" />
        </span>
      );
  }
}

export function Sidebar({
  open,
  syncState,
  files,
  selectedFilePaths,
  onToggleFileSelect,
  onClearSelectedFiles,
  onDeleteFiles,
  onScanFolder,
  onToggleWatcher,
  onOpenSettings,
  scanError,
}: SidebarProps) {
  const [folderInput, setFolderInput] = useState(syncState.active_folder || '');
  const [searchQuery, setSearchQuery] = useState('');
  const [typeFilter, setTypeFilter] = useState<string>('all');
  const [statusFilter, setStatusFilter] = useState<string>('all');
  const [collapsedDirs, setCollapsedDirs] = useState<Set<string>>(new Set());
  const [expandedErrorPath, setExpandedErrorPath] = useState<string | null>(null);
  const [pickerOpen, setPickerOpen] = useState(false);
  const [scanning, setScanning] = useState(false);
  const [confirmClearAll, setConfirmClearAll] = useState(false);

  const displayFolder = folderInput || syncState.active_folder || '';

  const availableTypes = useMemo(() => {
    const s = new Set<string>();
    files.forEach((f) => s.add(f.file_type));
    return Array.from(s).sort();
  }, [files]);

  const firstFailure = useMemo(
    () => files.find((f) => f.status === 'failed' && f.error_message),
    [files]
  );

  const filteredFiles = useMemo(() => {
    return files.filter((f) => {
      if (typeFilter !== 'all' && f.file_type !== typeFilter) return false;
      if (statusFilter !== 'all' && f.status !== statusFilter) return false;
      if (
        searchQuery.trim() &&
        !f.rel_path.toLowerCase().includes(searchQuery.trim().toLowerCase())
      ) {
        return false;
      }
      return true;
    });
  }, [files, typeFilter, statusFilter, searchQuery]);

  const treeRoot = useMemo(() => buildFileTree(filteredFiles), [filteredFiles]);

  if (!open) return null;

  const toggleDir = (path: string) => {
    setCollapsedDirs((prev) => {
      const next = new Set(prev);
      if (next.has(path)) next.delete(path);
      else next.add(path);
      return next;
    });
  };

  const handleScan = async (force = false) => {
    const target = displayFolder.trim();
    if (!target) return;
    setScanning(true);
    try {
      await onScanFolder(target, force);
    } finally {
      setScanning(false);
    }
  };

  const progressPct =
    syncState.total_files > 0
      ? Math.round((syncState.processed_files / syncState.total_files) * 100)
      : 0;

  const renderNode = (node: TreeNode, depth: number) => {
    const entries = Array.from(node.children.values()).sort((a, b) => {
      const aDir = !a.file;
      const bDir = !b.file;
      if (aDir !== bDir) return aDir ? -1 : 1;
      return a.name.localeCompare(b.name);
    });

    return entries.map((child) => {
      if (!child.file) {
        const isCollapsed = collapsedDirs.has(child.path);
        return (
          <div key={`dir:${child.path}`}>
            <button
              onClick={() => toggleDir(child.path)}
              style={{ paddingLeft: `${depth * 12 + 8}px` }}
              className="w-full flex items-center gap-1.5 py-1 pr-2 text-xs font-medium text-zinc-700 dark:text-zinc-300 hover:bg-zinc-100 dark:hover:bg-zinc-800/60 rounded-md"
            >
              {isCollapsed ? (
                <ChevronRight className="w-3.5 h-3.5 text-zinc-400 shrink-0" />
              ) : (
                <ChevronDown className="w-3.5 h-3.5 text-zinc-400 shrink-0" />
              )}
              {isCollapsed ? (
                <Folder className="w-3.5 h-3.5 text-amber-500 shrink-0" />
              ) : (
                <FolderOpen className="w-3.5 h-3.5 text-amber-500 shrink-0" />
              )}
              <span className="truncate">{child.name}</span>
            </button>
            {!isCollapsed && <div>{renderNode(child, depth + 1)}</div>}
          </div>
        );
      }

      const file = child.file;
      const isSelected = selectedFilePaths.includes(file.file_path);
      const showErr = expandedErrorPath === file.file_path && file.error_message;

      return (
        <div key={file.file_path}>
          <div
            style={{ paddingLeft: `${depth * 12 + 10}px` }}
            className={`group flex items-center justify-between gap-1.5 py-1 pr-2 rounded-md text-xs transition-colors ${
              isSelected
                ? 'bg-indigo-500/15 text-indigo-700 dark:text-indigo-300'
                : 'text-zinc-700 dark:text-zinc-300 hover:bg-zinc-100 dark:hover:bg-zinc-800/60'
            }`}
            title={file.error_message || `${file.rel_path} (${file.chunk_count} chunks)`}
          >
            <button
              onClick={() => onToggleFileSelect(file.file_path)}
              className="flex items-center gap-1.5 min-w-0 flex-1 text-left"
            >
              {isSelected ? (
                <CheckSquare className="w-3.5 h-3.5 text-indigo-500 shrink-0" />
              ) : (
                <Square className="w-3.5 h-3.5 text-zinc-400 opacity-0 group-hover:opacity-100 shrink-0" />
              )}
              {fileIcon(file.file_category)}
              <span className="truncate">{child.name}</span>
            </button>
            <div className="flex items-center gap-1 shrink-0">
              {file.chunk_count > 0 && (
                <span className="text-[10px] text-zinc-400 tabular-nums">
                  {file.chunk_count}c
                </span>
              )}
              <button
                type="button"
                onClick={() =>
                  setExpandedErrorPath((prev) =>
                    prev === file.file_path ? null : file.file_path
                  )
                }
                className="inline-flex items-center"
              >
                {statusBadge(file.status, file.error_message)}
              </button>
              <button
                type="button"
                title={`Remove ${child.name} from index (keeps file on disk)`}
                onClick={(e) => {
                  e.stopPropagation();
                  void onDeleteFiles([file.file_path], false);
                }}
                className="p-0.5 rounded text-zinc-400 opacity-60 group-hover:opacity-100 hover:text-rose-500 hover:bg-rose-500/10 transition-colors"
              >
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
          {showErr && (
            <div className="mx-2 my-1 rounded-md bg-rose-500/10 border border-rose-500/30 px-2 py-1 text-[10px] text-rose-500 break-words">
              {file.error_message}
            </div>
          )}
        </div>
      );
    });
  };

  return (
    <aside className="w-72 shrink-0 border-r border-zinc-200 dark:border-zinc-800 bg-zinc-50/70 dark:bg-zinc-900/50 flex flex-col h-full">
      {/* Folder Selector */}
      <div className="p-3.5 border-b border-zinc-200 dark:border-zinc-800 space-y-2.5">
        <div className="flex items-center justify-between">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-500 dark:text-zinc-400">
            Target Folder
          </span>
          <button
            onClick={() => setPickerOpen(true)}
            className="inline-flex items-center gap-1 text-[11px] font-medium text-indigo-600 dark:text-indigo-400 hover:underline"
          >
            <FolderSearch className="w-3.5 h-3.5" />
            Browse
          </button>
        </div>

        <input
          type="text"
          value={displayFolder}
          onChange={(e) => setFolderInput(e.target.value)}
          placeholder="C:\path\to\your\folder"
          className="w-full rounded-lg border border-zinc-300 dark:border-zinc-700 bg-white dark:bg-zinc-950 px-2.5 py-1.5 text-xs font-mono text-zinc-900 dark:text-zinc-100 focus:outline-none focus:ring-2 focus:ring-indigo-500/40"
        />

        <div className="flex items-center gap-2">
          <button
            disabled={!displayFolder.trim() || scanning}
            onClick={() => void handleScan(false)}
            className="flex-1 inline-flex items-center justify-center gap-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white text-xs font-medium py-1.5 px-3 transition-colors"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${syncState.is_syncing || scanning ? 'animate-spin' : ''}`} />
            {syncState.is_syncing ? 'Syncing...' : 'Scan / Re-sync'}
          </button>

          <button
            title="Force full re-index of all files in this folder"
            disabled={!displayFolder.trim() || scanning || syncState.is_syncing}
            onClick={() => void handleScan(true)}
            className="inline-flex items-center justify-center rounded-lg border border-zinc-300 dark:border-zinc-700 px-2 py-1.5 text-[11px] font-medium text-zinc-600 dark:text-zinc-300 hover:bg-zinc-100 dark:hover:bg-zinc-800 disabled:opacity-40"
          >
            Rebuild
          </button>

          <button
            title={syncState.watcher_enabled ? 'Live watcher active (click to pause)' : 'Enable live folder watcher'}
            disabled={!syncState.active_folder}
            onClick={() => void onToggleWatcher(!syncState.watcher_enabled)}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition-colors disabled:opacity-40 ${
              syncState.watcher_enabled
                ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-600 dark:text-emerald-400'
                : 'border-zinc-300 dark:border-zinc-700 text-zinc-600 dark:text-zinc-400 hover:bg-zinc-100 dark:hover:bg-zinc-800'
            }`}
          >
            <Eye className="w-3.5 h-3.5" />
            Watch
          </button>
        </div>

        {scanError && (
          <div className="rounded-lg bg-rose-500/10 border border-rose-500/30 px-2.5 py-1.5 text-[11px] text-rose-500">
            {scanError}
          </div>
        )}

        {/* Live Indexing Progress */}
        {syncState.total_files > 0 && (
          <div className="space-y-1.5 pt-1">
            <div className="flex items-center justify-between text-[11px] text-zinc-600 dark:text-zinc-400">
              <span>
                {syncState.processed_files} / {syncState.total_files} files processed
              </span>
              <span className="tabular-nums font-medium">{progressPct}%</span>
            </div>
            <div className="h-1.5 w-full rounded-full bg-zinc-200 dark:bg-zinc-800 overflow-hidden">
              <div
                className={`h-full rounded-full transition-all duration-300 ${
                  syncState.is_syncing
                    ? 'bg-indigo-500'
                    : syncState.failed_files > 0 && syncState.indexed_files === 0
                    ? 'bg-rose-500'
                    : 'bg-emerald-500'
                }`}
                style={{ width: `${progressPct}%` }}
              />
            </div>
            <div className="flex items-center justify-between text-[10px] text-zinc-500">
              <span>
                {syncState.indexed_files} indexed · {syncState.skipped_files} skipped ·{' '}
                {syncState.failed_files} failed
              </span>
            </div>
            {syncState.current_file && syncState.is_syncing && (
              <div className="truncate text-[10px] font-mono text-indigo-500">
                Indexing: {syncState.current_file}
              </div>
            )}
          </div>
        )}

        {/* Clear Inline Failure Reason + Action */}
        {firstFailure && !syncState.is_syncing && (
          <div className="rounded-lg bg-rose-500/10 border border-rose-500/30 p-2.5 space-y-2 text-[11px]">
            <div className="font-medium text-rose-500 flex items-center gap-1.5">
              <AlertCircle className="w-3.5 h-3.5 shrink-0" />
              <span>{syncState.failed_files} file(s) failed to index</span>
            </div>
            <p className="text-[10px] text-rose-400/90 break-words leading-snug">
              {firstFailure.error_message}
            </p>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={onOpenSettings}
                className="inline-flex items-center gap-1 rounded-md bg-rose-500/20 hover:bg-rose-500/30 text-rose-400 px-2 py-1 text-[10px] font-medium"
              >
                <Wrench className="w-3 h-3" />
                Analyze Models
              </button>
              <button
                type="button"
                onClick={() => void handleScan(false)}
                className="inline-flex items-center gap-1 rounded-md border border-rose-500/30 hover:bg-rose-500/15 text-rose-400 px-2 py-1 text-[10px] font-medium"
              >
                <RefreshCw className="w-3 h-3" />
                Retry
              </button>
            </div>
          </div>
        )}
      </div>

      {/* File Search & Filters */}
      <div className="p-3 border-b border-zinc-200 dark:border-zinc-800 space-y-2">
        <div className="relative">
          <Search className="w-3.5 h-3.5 text-zinc-400 absolute left-2.5 top-2" />
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Filter files..."
            className="w-full rounded-lg border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-950 pl-8 pr-2.5 py-1 text-xs text-zinc-900 dark:text-zinc-100 focus:outline-none focus:ring-1 focus:ring-indigo-500/40"
          />
        </div>

        <div className="flex items-center gap-1.5">
          <select
            value={typeFilter}
            onChange={(e) => setTypeFilter(e.target.value)}
            className="flex-1 rounded-md border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-950 px-2 py-1 text-[11px] text-zinc-700 dark:text-zinc-300"
          >
            <option value="all">All types ({files.length})</option>
            {availableTypes.map((t) => (
              <option key={t} value={t}>
                {t}
              </option>
            ))}
          </select>

          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            className="rounded-md border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-950 px-2 py-1 text-[11px] text-zinc-700 dark:text-zinc-300"
          >
            <option value="all">All status</option>
            <option value="indexed">Indexed</option>
            <option value="failed">Failed</option>
            <option value="skipped">Skipped</option>
            <option value="pending">Pending</option>
          </select>
        </div>

        {selectedFilePaths.length > 0 && (
          <div className="flex items-center justify-between gap-2 rounded-md bg-indigo-500/10 px-2 py-1 text-[11px] text-indigo-600 dark:text-indigo-400">
            <span>{selectedFilePaths.length} file(s) scoped</span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => void onDeleteFiles(selectedFilePaths, false)}
                className="inline-flex items-center gap-1 text-rose-500 hover:underline font-medium"
                title="Remove selected files from index (keeps files on disk)"
              >
                <Trash2 className="w-3 h-3" />
                Delete
              </button>
              <button onClick={onClearSelectedFiles} className="hover:underline font-medium">
                Clear
              </button>
            </div>
          </div>
        )}

        {files.length > 0 && (
          <div className="flex items-center justify-between text-[11px] text-zinc-500">
            <span>{filteredFiles.length} shown</span>
            {confirmClearAll ? (
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => {
                    setConfirmClearAll(false);
                    void onDeleteFiles([], true);
                  }}
                  className="text-rose-500 font-semibold hover:underline"
                >
                  Confirm clear index
                </button>
                <span>·</span>
                <button
                  type="button"
                  onClick={() => setConfirmClearAll(false)}
                  className="hover:underline"
                >
                  Cancel
                </button>
              </div>
            ) : (
              <button
                type="button"
                onClick={() => setConfirmClearAll(true)}
                className="inline-flex items-center gap-1 text-zinc-500 hover:text-rose-500 transition-colors"
                title="Remove all indexed files from FolderBraino index (keeps files on disk)"
              >
                <Trash2 className="w-3 h-3" />
                Delete all
              </button>
            )}
          </div>
        )}
      </div>

      {/* File Tree */}
      <div className="flex-1 overflow-y-auto p-2 space-y-0.5">
        {filteredFiles.length === 0 ? (
          <div className="p-6 text-center text-xs text-zinc-500">
            {files.length === 0
              ? 'Select a folder and click Scan / Re-sync to index your files.'
              : 'No files match the current filter.'}
          </div>
        ) : (
          renderNode(treeRoot, 0)
        )}
      </div>

      <FolderPickerModal
        open={pickerOpen}
        initialPath={displayFolder || undefined}
        onSelect={(selected) => {
          setFolderInput(selected);
          void onScanFolder(selected, false);
        }}
        onClose={() => setPickerOpen(false)}
      />
    </aside>
  );
}
