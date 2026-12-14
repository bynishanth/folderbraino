import { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  BrainCircuit,
  Cloud,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  Settings as SettingsIcon,
  ShieldCheck,
  Sun,
  Wand2,
} from 'lucide-react';
import {
  analyzeModels,
  autoConfigureModels,
  deleteFilesFromIndex,
  getFiles,
  getSettings,
  getSyncStatus,
  scanFolder,
  streamChat,
  toggleWatcher,
} from './api/client';
import { ChatPanel } from './components/ChatPanel';
import { EvidenceDrawer } from './components/EvidenceDrawer';
import { SettingsModal } from './components/SettingsModal';
import { Sidebar } from './components/Sidebar';
import type {
  ChatFilter,
  ChatTurn,
  FileRecord,
  ModelAnalysisResponse,
  RetrievedChunk,
  SettingsPublic,
  SyncProgressState,
} from './types';

const INITIAL_SYNC: SyncProgressState = {
  active_folder: null,
  watcher_enabled: false,
  is_syncing: false,
  total_files: 0,
  processed_files: 0,
  indexed_files: 0,
  failed_files: 0,
  skipped_files: 0,
  pending_files: 0,
  current_file: null,
  last_event: null,
};

export function App() {
  const [darkMode, setDarkMode] = useState(true);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [syncState, setSyncState] = useState<SyncProgressState>(INITIAL_SYNC);
  const [files, setFiles] = useState<FileRecord[]>([]);
  const [settings, setSettings] = useState<SettingsPublic | null>(null);
  const [analysis, setAnalysis] = useState<ModelAnalysisResponse | null>(null);
  const [selectedFilePaths, setSelectedFilePaths] = useState<string[]>([]);
  const [scanError, setScanError] = useState<string | null>(null);

  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const [evidenceOpen, setEvidenceOpen] = useState(false);
  const [activeSources, setActiveSources] = useState<RetrievedChunk[]>([]);
  const [highlightedChunkId, setHighlightedChunkId] = useState<string | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);

  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    const root = document.documentElement;
    if (darkMode) root.classList.add('dark');
    else root.classList.remove('dark');
  }, [darkMode]);

  const refreshFiles = useCallback(async () => {
    try {
      const list = await getFiles();
      setFiles(list);
    } catch {
      // ignore transient startup errors
    }
  }, []);

  const refreshAnalysis = useCallback(async () => {
    try {
      const an = await analyzeModels();
      setAnalysis(an);
    } catch {
      // ignore
    }
  }, []);

  useEffect(() => {
    void Promise.all([
      getSyncStatus(),
      getSettings(),
      refreshFiles(),
      refreshAnalysis(),
    ]).then(([st, cfg]) => {
      setSyncState(st);
      setSettings(cfg);
    });

    const es = new EventSource('/api/sync/events');
    const handleEvent = (ev: MessageEvent) => {
      try {
        const parsed = JSON.parse(ev.data);
        if (parsed.state) {
          setSyncState(parsed.state as SyncProgressState);
        }
        void refreshFiles();
      } catch {
        // ignore
      }
    };

    for (const evtName of [
      'snapshot',
      'scan_started',
      'file_queued',
      'file_started',
      'file_completed',
      'file_deleted',
      'scan_completed',
      'watcher_toggled',
    ]) {
      es.addEventListener(evtName, handleEvent);
    }

    return () => {
      es.close();
    };
  }, [refreshFiles, refreshAnalysis]);

  const handleScanFolder = async (folderPath: string, forceReindex = false) => {
    setScanError(null);
    try {
      const st = await scanFolder(folderPath, forceReindex);
      setSyncState(st);
      setSelectedFilePaths([]);
      await refreshFiles();
    } catch (err) {
      setScanError(err instanceof Error ? err.message : 'Scan failed');
    }
  };

  const handleToggleWatcher = async (enabled: boolean) => {
    setScanError(null);
    try {
      const st = await toggleWatcher(enabled, syncState.active_folder);
      setSyncState(st);
    } catch (err) {
      setScanError(err instanceof Error ? err.message : 'Watcher toggle failed');
    }
  };

  const handleToggleFileSelect = (filePath: string) => {
    setSelectedFilePaths((prev) =>
      prev.includes(filePath)
        ? prev.filter((p) => p !== filePath)
        : [...prev, filePath]
    );
  };

  const handleDeleteFiles = async (filePaths: string[], deleteAll = false) => {
    setScanError(null);
    try {
      const st = await deleteFilesFromIndex(filePaths, deleteAll);
      setSyncState(st);
      if (deleteAll) {
        setSelectedFilePaths([]);
      } else {
        const deletedSet = new Set(filePaths);
        setSelectedFilePaths((prev) => prev.filter((p) => !deletedSet.has(p)));
      }
      await refreshFiles();
    } catch (err) {
      setScanError(err instanceof Error ? err.message : 'Delete failed');
    }
  };

  const handleQuickAutoConfigure = async () => {
    try {
      const updated = await autoConfigureModels();
      setSettings(updated);
      await refreshAnalysis();
    } catch {
      setSettingsOpen(true);
    }
  };

  const handleSendMessage = async (query: string, filters: ChatFilter) => {
    const userTurn: ChatTurn = {
      id: `u-${Date.now()}`,
      role: 'user',
      content: query,
    };
    const assistantId = `a-${Date.now()}`;
    const assistantTurn: ChatTurn = {
      id: assistantId,
      role: 'assistant',
      content: '',
      isStreaming: true,
    };

    const history = turns.map((t) => ({ role: t.role, content: t.content }));
    setTurns((prev) => [...prev, userTurn, assistantTurn]);
    setIsStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await streamChat(
        {
          query,
          history,
          filters,
          top_k: settings?.final_top_k,
        },
        {
          onStatus: (status) => {
            setTurns((prev) =>
              prev.map((t) =>
                t.id === assistantId ? { ...t, statusText: status } : t
              )
            );
          },
          onToken: (token) => {
            setTurns((prev) =>
              prev.map((t) =>
                t.id === assistantId ? { ...t, content: t.content + token } : t
              )
            );
          },
          onSources: (sources, attachedImages) => {
            setActiveSources(sources);
            if (sources.length > 0 && window.innerWidth >= 1200) {
              setEvidenceOpen(true);
            }
            setTurns((prev) =>
              prev.map((t) =>
                t.id === assistantId
                  ? { ...t, sources, attachedImages }
                  : t
              )
            );
          },
          onError: (message) => {
            setTurns((prev) =>
              prev.map((t) =>
                t.id === assistantId ? { ...t, error: message } : t
              )
            );
          },
          onDone: () => {
            setTurns((prev) =>
              prev.map((t) =>
                t.id === assistantId ? { ...t, isStreaming: false } : t
              )
            );
          },
        },
        controller.signal
      );
    } catch (err) {
      if ((err as Error).name !== 'AbortError') {
        const msg = err instanceof Error ? err.message : 'Streaming failed';
        setTurns((prev) =>
          prev.map((t) =>
            t.id === assistantId ? { ...t, error: msg, isStreaming: false } : t
          )
        );
      }
    } finally {
      setTurns((prev) =>
        prev.map((t) =>
          t.id === assistantId ? { ...t, isStreaming: false } : t
        )
      );
      setIsStreaming(false);
      abortRef.current = null;
    }
  };

  const handleStopStreaming = () => {
    abortRef.current?.abort();
    setIsStreaming(false);
  };

  const handleCitationClick = (
    chunk: RetrievedChunk,
    allSources: RetrievedChunk[]
  ) => {
    setActiveSources(allSources);
    setEvidenceOpen(true);
    setHighlightedChunkId(chunk.chunk_id);
    setTimeout(() => {
      document
        .getElementById(`evidence-${chunk.chunk_id}`)
        ?.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }, 80);
  };

  const modelWarning =
    analysis && (!analysis.embedding_ready || !analysis.chat_ready);

  return (
    <div className="h-screen w-screen flex flex-col overflow-hidden bg-white dark:bg-zinc-950 text-zinc-900 dark:text-zinc-100">
      {/* Top Navbar */}
      <header className="h-12 shrink-0 border-b border-zinc-200 dark:border-zinc-800 px-3 sm:px-4 flex items-center justify-between bg-white dark:bg-zinc-950">
        <div className="flex items-center gap-2">
          <button
            onClick={() => setSidebarOpen((o) => !o)}
            className="p-1.5 rounded-lg border border-zinc-200 dark:border-zinc-800 text-zinc-600 dark:text-zinc-300 hover:bg-zinc-100 dark:hover:bg-zinc-800"
            title={sidebarOpen ? 'Hide sidebar' : 'Show sidebar'}
          >
            {sidebarOpen ? (
              <PanelLeftClose className="w-4 h-4" />
            ) : (
              <PanelLeftOpen className="w-4 h-4" />
            )}
          </button>

          <div className="w-7 h-7 rounded-lg bg-indigo-600 flex items-center justify-center text-white shadow-xs">
            <BrainCircuit className="w-4 h-4" />
          </div>
          <span className="font-semibold text-sm tracking-tight">FolderBraino</span>
          <span className="hidden lg:inline-block text-[11px] text-zinc-400 border-l border-zinc-200 dark:border-zinc-800 pl-2.5">
            Universal Localhost Folder RAG
          </span>
        </div>

        <div className="flex items-center gap-2">
          {settings && (
            <button
              onClick={() => setSettingsOpen(true)}
              className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[11px] font-medium border transition-colors ${
                modelWarning
                  ? 'border-amber-500/40 bg-amber-500/10 text-amber-600 dark:text-amber-400'
                  : settings.provider_mode === 'ollama'
                  ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-600 dark:text-emerald-400'
                  : 'border-sky-500/30 bg-sky-500/10 text-sky-600 dark:text-sky-400'
              }`}
            >
              {settings.provider_mode === 'ollama' ? (
                <>
                  <ShieldCheck className="w-3.5 h-3.5" />
                  Local · {settings.ollama_chat_model}
                </>
              ) : (
                <>
                  <Cloud className="w-3.5 h-3.5" />
                  Gemini · {settings.gemini_chat_model}
                </>
              )}
            </button>
          )}

          <button
            onClick={() => setDarkMode((d) => !d)}
            className="p-1.5 rounded-lg border border-zinc-200 dark:border-zinc-800 text-zinc-600 dark:text-zinc-300 hover:bg-zinc-100 dark:hover:bg-zinc-800"
            title="Toggle light/dark theme"
          >
            {darkMode ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
          </button>

          <button
            onClick={() => setSettingsOpen(true)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-200 dark:border-zinc-800 px-2.5 py-1.5 text-xs font-medium text-zinc-700 dark:text-zinc-200 hover:bg-zinc-100 dark:hover:bg-zinc-800"
          >
            <SettingsIcon className="w-3.5 h-3.5" />
            Settings
          </button>
        </div>
      </header>

      {/* Model Readiness Alert Strip */}
      {modelWarning && analysis && (
        <div className="shrink-0 bg-amber-500/10 border-b border-amber-500/25 px-4 py-1.5 flex flex-wrap items-center justify-between gap-2 text-xs text-amber-700 dark:text-amber-300">
          <div className="flex items-center gap-2 min-w-0">
            <AlertTriangle className="w-4 h-4 shrink-0 text-amber-500" />
            <span className="truncate">
              {analysis.issues[0] || 'Configured AI model is not ready.'}
            </span>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            {analysis.provider_mode === 'ollama' && analysis.installed_models.length > 0 && (
              <button
                onClick={() => void handleQuickAutoConfigure()}
                className="inline-flex items-center gap-1 rounded-md bg-amber-500 hover:bg-amber-400 text-zinc-950 font-medium px-2.5 py-0.5 text-[11px]"
              >
                <Wand2 className="w-3 h-3" />
                Use Best Available
              </button>
            )}
            <button
              onClick={() => setSettingsOpen(true)}
              className="rounded-md border border-amber-500/40 hover:bg-amber-500/15 px-2.5 py-0.5 text-[11px] font-medium"
            >
              Inspect Models
            </button>
          </div>
        </div>
      )}

      {/* Main 3-Pane Workspace */}
      <div className="flex-1 flex min-h-0">
        <Sidebar
          open={sidebarOpen}
          syncState={syncState}
          files={files}
          selectedFilePaths={selectedFilePaths}
          onToggleFileSelect={handleToggleFileSelect}
          onClearSelectedFiles={() => setSelectedFilePaths([])}
          onDeleteFiles={handleDeleteFiles}
          onScanFolder={handleScanFolder}
          onToggleWatcher={handleToggleWatcher}
          onOpenSettings={() => setSettingsOpen(true)}
          scanError={scanError}
        />

        <ChatPanel
          turns={turns}
          isStreaming={isStreaming}
          files={files}
          selectedFilePaths={selectedFilePaths}
          onSendMessage={handleSendMessage}
          onStopStreaming={handleStopStreaming}
          onClearChat={() => {
            setTurns([]);
            setActiveSources([]);
            setHighlightedChunkId(null);
          }}
          onCitationClick={handleCitationClick}
        />

        <EvidenceDrawer
          open={evidenceOpen}
          onToggle={() => setEvidenceOpen((o) => !o)}
          sources={activeSources}
          highlightedChunkId={highlightedChunkId}
          onClearHighlight={() => setHighlightedChunkId(null)}
        />
      </div>

      <SettingsModal
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        onSettingsSaved={(s) => {
          setSettings(s);
          void refreshAnalysis();
        }}
      />
    </div>
  );
}

export default App;
