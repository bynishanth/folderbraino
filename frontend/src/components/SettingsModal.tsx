import { useCallback, useEffect, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Cloud,
  Cpu,
  Database,
  Download,
  HardDrive,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Wand2,
  X,
} from 'lucide-react';
import {
  analyzeModels,
  autoConfigureModels,
  checkProviderHealth,
  getSettings,
  getStats,
  pullOllamaModel,
  updateSettings,
} from '../api/client';
import type {
  IndexStats,
  ModelAnalysisResponse,
  ProviderHealth,
  ProviderMode,
  SettingsPublic,
} from '../types';

interface SettingsModalProps {
  open: boolean;
  onClose: () => void;
  onSettingsSaved: (s: SettingsPublic) => void;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

export function SettingsModal({
  open,
  onClose,
  onSettingsSaved,
}: SettingsModalProps) {
  const [settings, setSettings] = useState<SettingsPublic | null>(null);
  const [stats, setStats] = useState<IndexStats | null>(null);
  const [analysis, setAnalysis] = useState<ModelAnalysisResponse | null>(null);
  const [health, setHealth] = useState<ProviderHealth | null>(null);
  const [geminiKeyInput, setGeminiKeyInput] = useState('');
  const [saving, setSaving] = useState(false);
  const [testing, setTesting] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [pullingModel, setPullingModel] = useState<string | null>(null);
  const [pullStatus, setPullStatus] = useState<{ status: string; percent: number | null } | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    setLoadError(null);
    const [s, st, an] = await Promise.all([
      getSettings(),
      getStats(),
      analyzeModels().catch(() => null),
    ]);
    setSettings(s);
    setStats(st);
    setAnalysis(an);
  }, []);

  useEffect(() => {
    if (!open) return;
    setMessage(null);
    setHealth(null);
    setGeminiKeyInput('');
    void loadAll().catch((err) => {
      setLoadError(err instanceof Error ? err.message : 'Failed to load settings');
    });
  }, [open, loadAll]);

  if (!open) return null;
  if (!settings) {
    return (
      <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-xs p-4">
        <div className="w-full max-w-md rounded-2xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 p-5 space-y-3 text-xs">
          <div className="flex items-center justify-between">
            <span className="font-semibold text-sm">Settings</span>
            <button
              onClick={onClose}
              className="p-1 rounded-md text-zinc-500 hover:bg-zinc-100 dark:hover:bg-zinc-800"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
          {loadError ? (
            <div className="rounded-lg bg-rose-500/10 border border-rose-500/30 px-3 py-2 text-rose-500">
              {loadError}
            </div>
          ) : (
            <div className="text-zinc-500 py-4 text-center">Loading settings & analyzing models...</div>
          )}
        </div>
      </div>
    );
  }

  const setField = <K extends keyof SettingsPublic>(key: K, val: SettingsPublic[K]) => {
    setSettings((prev) => (prev ? { ...prev, [key]: val } : prev));
  };

  const handleSave = async () => {
    setSaving(true);
    setMessage(null);
    try {
      const payload: Record<string, unknown> = {
        provider_mode: settings.provider_mode,
        ollama_base_url: settings.ollama_base_url,
        ollama_embed_model: settings.ollama_embed_model,
        ollama_chat_model: settings.ollama_chat_model,
        ollama_vision_model: settings.ollama_vision_model,
        gemini_embed_model: settings.gemini_embed_model,
        gemini_chat_model: settings.gemini_chat_model,
        gemini_vision_model: settings.gemini_vision_model,
        dense_top_k: settings.dense_top_k,
        bm25_top_k: settings.bm25_top_k,
        rerank_top_n: settings.rerank_top_n,
        final_top_k: settings.final_top_k,
        max_multimodal_images: settings.max_multimodal_images,
        enable_reranker: settings.enable_reranker,
      };
      if (geminiKeyInput.trim()) {
        payload.gemini_api_key = geminiKeyInput.trim();
      }
      const updated = await updateSettings(payload);
      setSettings(updated);
      onSettingsSaved(updated);
      const [st, an] = await Promise.all([getStats(), analyzeModels().catch(() => null)]);
      setStats(st);
      setAnalysis(an);
      setGeminiKeyInput('');
      setMessage('Settings saved.');
    } catch (err) {
      setMessage(err instanceof Error ? err.message : 'Failed to save settings');
    } finally {
      setSaving(false);
    }
  };

  const handleAutoConfigure = async () => {
    setSaving(true);
    setMessage(null);
    try {
      const updated = await autoConfigureModels();
      setSettings(updated);
      onSettingsSaved(updated);
      const an = await analyzeModels();
      setAnalysis(an);
      setMessage('Applied best available installed models.');
    } catch (err) {
      setMessage(err instanceof Error ? err.message : 'Auto-configure failed');
    } finally {
      setSaving(false);
    }
  };

  const handleRefreshAnalysis = async () => {
    setAnalyzing(true);
    try {
      const an = await analyzeModels();
      setAnalysis(an);
    } finally {
      setAnalyzing(false);
    }
  };

  const handlePull = async (modelName: string) => {
    setPullingModel(modelName);
    setPullStatus({ status: 'starting...', percent: 0 });
    setMessage(null);
    try {
      await pullOllamaModel(modelName, (info) => setPullStatus(info));
      setMessage(`Successfully pulled '${modelName}'.`);
      await handleRefreshAnalysis();
    } catch (err) {
      setMessage(err instanceof Error ? err.message : `Failed to pull ${modelName}`);
    } finally {
      setPullingModel(null);
      setPullStatus(null);
    }
  };

  const handleTest = async () => {
    setTesting(true);
    try {
      const res = await checkProviderHealth();
      setHealth(res);
    } finally {
      setTesting(false);
    }
  };

  const installedNames = (analysis?.installed_models || []).map((m) => m.name);

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-xs p-4">
      <div className="w-full max-w-3xl max-h-[92vh] flex flex-col rounded-2xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 shadow-2xl overflow-hidden">
        <div className="flex items-center justify-between px-5 py-3.5 border-b border-zinc-200 dark:border-zinc-800">
          <div className="flex items-center gap-2">
            <Cpu className="w-4 h-4 text-indigo-500" />
            <h2 className="text-sm font-semibold text-zinc-900 dark:text-zinc-100">
              FolderBraino Settings, Model Analyzer & Diagnostics
            </h2>
          </div>
          <button
            onClick={onClose}
            className="p-1 rounded-md text-zinc-500 hover:bg-zinc-100 dark:hover:bg-zinc-800"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-5 space-y-6 text-xs">
          {/* Model Readiness & Analyzer */}
          {analysis && (
            <section className="rounded-xl border border-zinc-200 dark:border-zinc-800 bg-zinc-50/70 dark:bg-zinc-950/60 p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 font-semibold text-zinc-900 dark:text-zinc-100">
                  <Sparkles className="w-4 h-4 text-indigo-500" />
                  Live Model Analysis ({analysis.provider_mode === 'ollama' ? 'Local Ollama' : 'Gemini Cloud'})
                </div>
                <div className="flex items-center gap-2">
                  {analysis.provider_mode === 'ollama' && analysis.installed_models.length > 0 && (
                    <button
                      type="button"
                      onClick={() => void handleAutoConfigure()}
                      disabled={saving}
                      className="inline-flex items-center gap-1 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white px-2.5 py-1 text-[11px] font-medium"
                    >
                      <Wand2 className="w-3 h-3" />
                      Use Best Available
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => void handleRefreshAnalysis()}
                    disabled={analyzing}
                    className="inline-flex items-center gap-1 rounded-lg border border-zinc-200 dark:border-zinc-700 px-2.5 py-1 text-[11px] hover:bg-zinc-100 dark:hover:bg-zinc-800"
                  >
                    <RefreshCw className={`w-3 h-3 ${analyzing ? 'animate-spin' : ''}`} />
                    Re-analyze
                  </button>
                </div>
              </div>

              {/* Readiness Pills */}
              <div className="flex flex-wrap gap-2">
                {[
                  { label: 'Embeddings (Indexing)', ok: analysis.embedding_ready },
                  { label: 'Chat LLM (Q&A)', ok: analysis.chat_ready },
                  { label: 'Vision (OCR / Figures)', ok: analysis.vision_ready },
                ].map((pill) => (
                  <span
                    key={pill.label}
                    className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[11px] font-medium border ${
                      pill.ok
                        ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-600 dark:text-emerald-400'
                        : 'border-amber-500/30 bg-amber-500/10 text-amber-600 dark:text-amber-400'
                    }`}
                  >
                    {pill.ok ? (
                      <CheckCircle2 className="w-3.5 h-3.5" />
                    ) : (
                      <AlertTriangle className="w-3.5 h-3.5" />
                    )}
                    {pill.label}: {pill.ok ? 'Ready' : 'Missing'}
                  </span>
                ))}
              </div>

              {analysis.issues.length > 0 && (
                <div className="rounded-lg bg-amber-500/10 border border-amber-500/30 p-3 space-y-1 text-[11px] text-amber-700 dark:text-amber-300">
                  {analysis.issues.map((iss, idx) => (
                    <div key={idx}>• {iss}</div>
                  ))}
                </div>
              )}

              {/* Installed Models */}
              {analysis.installed_models.length > 0 && (
                <div className="space-y-1.5">
                  <div className="text-[11px] font-medium text-zinc-500">
                    Installed Models Detected ({analysis.installed_models.length}):
                  </div>
                  <div className="grid sm:grid-cols-2 gap-2 max-h-36 overflow-y-auto">
                    {analysis.installed_models.map((m) => (
                      <div
                        key={m.name}
                        className="flex items-center justify-between gap-2 rounded-lg border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 px-2.5 py-1.5"
                      >
                        <div className="min-w-0">
                          <div className="font-mono font-medium truncate text-zinc-900 dark:text-zinc-100">
                            {m.name}
                          </div>
                          <div className="text-[10px] text-zinc-500">
                            {[
                              m.size_bytes ? formatBytes(m.size_bytes) : '',
                              m.parameter_size,
                              m.quantization,
                            ]
                              .filter(Boolean)
                              .join(' · ')}
                          </div>
                        </div>
                        <div className="flex flex-wrap gap-1 shrink-0">
                          {m.supports_embedding && (
                            <span className="rounded bg-teal-500/15 text-teal-600 dark:text-teal-300 px-1.5 py-0.5 text-[9px] font-semibold">
                              EMBED
                            </span>
                          )}
                          {m.supports_vision && (
                            <span className="rounded bg-purple-500/15 text-purple-600 dark:text-purple-300 px-1.5 py-0.5 text-[9px] font-semibold">
                              VISION
                            </span>
                          )}
                          {m.supports_chat && (
                            <span className="rounded bg-indigo-500/15 text-indigo-600 dark:text-indigo-300 px-1.5 py-0.5 text-[9px] font-semibold">
                              CHAT
                            </span>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Recommended Ollama Models with 1-Click Pull */}
              {analysis.provider_mode === 'ollama' && analysis.ollama_running && (
                <div className="space-y-1.5 pt-1">
                  <div className="text-[11px] font-medium text-zinc-500">
                    Recommended Local Models:
                  </div>
                  <div className="grid sm:grid-cols-2 gap-2">
                    {analysis.recommended_models.map((rec) => {
                      const isPulling = pullingModel === rec.name;
                      return (
                        <div
                          key={rec.name}
                          className="flex items-center justify-between gap-2 rounded-lg border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 px-2.5 py-2"
                        >
                          <div className="min-w-0">
                            <div className="flex items-center gap-1.5">
                              <span className="font-mono font-medium text-zinc-900 dark:text-zinc-100">
                                {rec.name}
                              </span>
                              <span className="text-[10px] text-zinc-400">({rec.size_hint})</span>
                            </div>
                            <div className="text-[10px] text-zinc-500 truncate" title={rec.reason}>
                              {rec.reason}
                            </div>
                          </div>
                          {rec.installed ? (
                            <span className="inline-flex items-center gap-1 text-[10px] font-medium text-emerald-500 shrink-0">
                              <CheckCircle2 className="w-3.5 h-3.5" />
                              Installed
                            </span>
                          ) : (
                            <button
                              type="button"
                              disabled={Boolean(pullingModel)}
                              onClick={() => void handlePull(rec.name)}
                              className="inline-flex items-center gap-1 rounded-md bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white px-2 py-1 text-[10px] font-medium shrink-0"
                            >
                              <Download className="w-3 h-3" />
                              {isPulling
                                ? `${pullStatus?.percent ?? 0}%`
                                : 'Pull'}
                            </button>
                          )}
                        </div>
                      );
                    })}
                  </div>
                  {pullingModel && pullStatus && (
                    <div className="space-y-1 pt-1">
                      <div className="flex justify-between text-[11px] text-indigo-500">
                        <span>Pulling {pullingModel}: {pullStatus.status}</span>
                        <span>{pullStatus.percent !== null ? `${pullStatus.percent}%` : ''}</span>
                      </div>
                      <div className="h-1.5 w-full rounded-full bg-zinc-200 dark:bg-zinc-800 overflow-hidden">
                        <div
                          className="h-full bg-indigo-500 transition-all"
                          style={{ width: `${pullStatus.percent ?? 15}%` }}
                        />
                      </div>
                    </div>
                  )}
                </div>
              )}
            </section>
          )}

          {/* AI Provider Switch */}
          <section className="space-y-3">
            <h3 className="font-semibold uppercase tracking-wider text-zinc-500 text-[11px]">
              AI Provider Mode
            </h3>
            <div className="grid grid-cols-2 gap-3">
              {(
                [
                  {
                    id: 'ollama',
                    title: 'Local Mode (Ollama)',
                    desc: '100% private on localhost. No files leave your machine.',
                    icon: ShieldCheck,
                  },
                  {
                    id: 'gemini',
                    title: 'Cloud API (Google Gemini)',
                    desc: 'Fast multimodal ingestion without a local GPU.',
                    icon: Cloud,
                  },
                ] as { id: ProviderMode; title: string; desc: string; icon: typeof ShieldCheck }[]
              ).map((opt) => {
                const Icon = opt.icon;
                const active = settings.provider_mode === opt.id;
                return (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => setField('provider_mode', opt.id)}
                    className={`rounded-xl border p-3 text-left transition-all ${
                      active
                        ? 'border-indigo-500 bg-indigo-500/10 ring-1 ring-indigo-500/40'
                        : 'border-zinc-200 dark:border-zinc-800 hover:bg-zinc-50 dark:hover:bg-zinc-800/50'
                    }`}
                  >
                    <div className="flex items-center gap-2 font-semibold text-zinc-900 dark:text-zinc-100">
                      <Icon className={`w-4 h-4 ${active ? 'text-indigo-500' : 'text-zinc-400'}`} />
                      {opt.title}
                    </div>
                    <p className="text-[11px] text-zinc-500 mt-1">{opt.desc}</p>
                  </button>
                );
              })}
            </div>

            {settings.provider_mode === 'ollama' ? (
              <div className="grid sm:grid-cols-2 gap-3 pt-1">
                <label className="space-y-1">
                  <span className="text-zinc-500">Ollama Base URL</span>
                  <input
                    value={settings.ollama_base_url}
                    onChange={(e) => setField('ollama_base_url', e.target.value)}
                    className="w-full rounded-lg border border-zinc-200 dark:border-zinc-700 bg-white dark:bg-zinc-950 px-2.5 py-1.5 font-mono"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-zinc-500">Embedding Model</span>
                  <input
                    list="ollama-installed-list"
                    value={settings.ollama_embed_model}
                    onChange={(e) => setField('ollama_embed_model', e.target.value)}
                    className="w-full rounded-lg border border-zinc-200 dark:border-zinc-700 bg-white dark:bg-zinc-950 px-2.5 py-1.5 font-mono"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-zinc-500">Chat LLM Model</span>
                  <input
                    list="ollama-installed-list"
                    value={settings.ollama_chat_model}
                    onChange={(e) => setField('ollama_chat_model', e.target.value)}
                    className="w-full rounded-lg border border-zinc-200 dark:border-zinc-700 bg-white dark:bg-zinc-950 px-2.5 py-1.5 font-mono"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-zinc-500">Vision Model</span>
                  <input
                    list="ollama-installed-list"
                    value={settings.ollama_vision_model}
                    onChange={(e) => setField('ollama_vision_model', e.target.value)}
                    className="w-full rounded-lg border border-zinc-200 dark:border-zinc-700 bg-white dark:bg-zinc-950 px-2.5 py-1.5 font-mono"
                  />
                </label>
                <datalist id="ollama-installed-list">
                  {installedNames.map((n) => (
                    <option key={n} value={n} />
                  ))}
                </datalist>
              </div>
            ) : (
              <div className="grid sm:grid-cols-2 gap-3 pt-1">
                <label className="space-y-1 sm:col-span-2">
                  <span className="text-zinc-500">
                    Gemini API Key{' '}
                    {settings.gemini_api_key_set && (
                      <span className="text-emerald-500">
                        (Saved: {settings.gemini_api_key_masked})
                      </span>
                    )}
                  </span>
                  <input
                    type="password"
                    value={geminiKeyInput}
                    onChange={(e) => setGeminiKeyInput(e.target.value)}
                    placeholder={
                      settings.gemini_api_key_set
                        ? 'Leave blank to keep existing key'
                        : 'Enter Google AI Studio / Gemini API key'
                    }
                    className="w-full rounded-lg border border-zinc-200 dark:border-zinc-700 bg-white dark:bg-zinc-950 px-2.5 py-1.5 font-mono"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-zinc-500">Gemini Embedding Model</span>
                  <input
                    value={settings.gemini_embed_model}
                    onChange={(e) => setField('gemini_embed_model', e.target.value)}
                    className="w-full rounded-lg border border-zinc-200 dark:border-zinc-700 bg-white dark:bg-zinc-950 px-2.5 py-1.5 font-mono"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-zinc-500">Gemini Chat & Vision Model</span>
                  <input
                    value={settings.gemini_chat_model}
                    onChange={(e) => {
                      setField('gemini_chat_model', e.target.value);
                      setField('gemini_vision_model', e.target.value);
                    }}
                    className="w-full rounded-lg border border-zinc-200 dark:border-zinc-700 bg-white dark:bg-zinc-950 px-2.5 py-1.5 font-mono"
                  />
                </label>
              </div>
            )}

            <div className="flex items-center gap-3">
              <button
                type="button"
                onClick={() => void handleTest()}
                disabled={testing}
                className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-200 dark:border-zinc-700 px-3 py-1.5 font-medium hover:bg-zinc-100 dark:hover:bg-zinc-800"
              >
                <RefreshCw className={`w-3.5 h-3.5 ${testing ? 'animate-spin' : ''}`} />
                Test Active Provider
              </button>
              {health && (
                <span
                  className={`inline-flex items-center gap-1.5 text-xs ${
                    health.ok ? 'text-emerald-500' : 'text-rose-500'
                  }`}
                >
                  <CheckCircle2 className="w-3.5 h-3.5" />
                  {health.details}
                </span>
              )}
            </div>
          </section>

          {/* Retrieval Settings */}
          <section className="space-y-3 border-t border-zinc-200 dark:border-zinc-800 pt-4">
            <h3 className="font-semibold uppercase tracking-wider text-zinc-500 text-[11px]">
              Hybrid Retrieval & Reranking
            </h3>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              <label className="space-y-1">
                <span className="text-zinc-500">Dense Top-K</span>
                <input
                  type="number"
                  min={5}
                  max={100}
                  value={settings.dense_top_k}
                  onChange={(e) => setField('dense_top_k', Number(e.target.value))}
                  className="w-full rounded-lg border border-zinc-200 dark:border-zinc-700 bg-white dark:bg-zinc-950 px-2.5 py-1.5"
                />
              </label>
              <label className="space-y-1">
                <span className="text-zinc-500">BM25 Top-K</span>
                <input
                  type="number"
                  min={5}
                  max={100}
                  value={settings.bm25_top_k}
                  onChange={(e) => setField('bm25_top_k', Number(e.target.value))}
                  className="w-full rounded-lg border border-zinc-200 dark:border-zinc-700 bg-white dark:bg-zinc-950 px-2.5 py-1.5"
                />
              </label>
              <label className="space-y-1">
                <span className="text-zinc-500">Final Chunks</span>
                <input
                  type="number"
                  min={1}
                  max={20}
                  value={settings.final_top_k}
                  onChange={(e) => setField('final_top_k', Number(e.target.value))}
                  className="w-full rounded-lg border border-zinc-200 dark:border-zinc-700 bg-white dark:bg-zinc-950 px-2.5 py-1.5"
                />
              </label>
              <label className="space-y-1">
                <span className="text-zinc-500">Max Images</span>
                <input
                  type="number"
                  min={0}
                  max={6}
                  value={settings.max_multimodal_images}
                  onChange={(e) => setField('max_multimodal_images', Number(e.target.value))}
                  className="w-full rounded-lg border border-zinc-200 dark:border-zinc-700 bg-white dark:bg-zinc-950 px-2.5 py-1.5"
                />
              </label>
            </div>

            <label className="inline-flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={settings.enable_reranker}
                onChange={(e) => setField('enable_reranker', e.target.checked)}
                className="rounded border-zinc-300 dark:border-zinc-700"
              />
              <span className="text-zinc-700 dark:text-zinc-300">
                Enable local FlashRank cross-encoder reranking
              </span>
            </label>
          </section>

          {/* Index Stats */}
          {stats && (
            <section className="space-y-3 border-t border-zinc-200 dark:border-zinc-800 pt-4">
              <h3 className="font-semibold uppercase tracking-wider text-zinc-500 text-[11px]">
                Local Index Statistics
              </h3>
              {stats.reindex_recommended && (
                <div className="flex items-center gap-2 rounded-lg bg-amber-500/10 border border-amber-500/30 px-3 py-2 text-amber-500">
                  <AlertTriangle className="w-4 h-4 shrink-0" />
                  <span>
                    Embedding model changed. Re-sync your folder to rebuild vectors with{' '}
                    <code>{stats.embedding_model}</code>.
                  </span>
                </div>
              )}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                <div className="rounded-xl border border-zinc-200 dark:border-zinc-800 p-3">
                  <div className="text-zinc-500 flex items-center gap-1">
                    <Database className="w-3.5 h-3.5" /> Files
                  </div>
                  <div className="text-base font-semibold mt-1 text-zinc-900 dark:text-zinc-100">
                    {stats.indexed_files} / {stats.total_files}
                  </div>
                </div>
                <div className="rounded-xl border border-zinc-200 dark:border-zinc-800 p-3">
                  <div className="text-zinc-500">Total Chunks</div>
                  <div className="text-base font-semibold mt-1 text-zinc-900 dark:text-zinc-100">
                    {stats.total_chunks}
                  </div>
                </div>
                <div className="rounded-xl border border-zinc-200 dark:border-zinc-800 p-3">
                  <div className="text-zinc-500 flex items-center gap-1">
                    <HardDrive className="w-3.5 h-3.5" /> Storage
                  </div>
                  <div className="text-base font-semibold mt-1 text-zinc-900 dark:text-zinc-100">
                    {formatBytes(stats.total_storage_bytes)}
                  </div>
                </div>
                <div className="rounded-xl border border-zinc-200 dark:border-zinc-800 p-3">
                  <div className="text-zinc-500">Vector Dim</div>
                  <div className="text-base font-semibold mt-1 text-zinc-900 dark:text-zinc-100">
                    {stats.embedding_dimension ?? '—'}
                  </div>
                </div>
              </div>
            </section>
          )}
        </div>

        <div className="flex items-center justify-between px-5 py-3.5 border-t border-zinc-200 dark:border-zinc-800 bg-zinc-50 dark:bg-zinc-950/60">
          <span className="text-xs text-emerald-500">{message}</span>
          <div className="flex items-center gap-2">
            <button
              onClick={onClose}
              className="px-3 py-1.5 rounded-lg text-xs font-medium text-zinc-600 dark:text-zinc-400 hover:bg-zinc-200/60 dark:hover:bg-zinc-800"
            >
              Close
            </button>
            <button
              onClick={() => void handleSave()}
              disabled={saving}
              className="px-4 py-1.5 rounded-lg text-xs font-medium bg-indigo-600 hover:bg-indigo-500 text-white disabled:opacity-50"
            >
              {saving ? 'Saving...' : 'Save Settings'}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
