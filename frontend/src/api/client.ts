import type {
  BrowseResponse,
  ChatFilter,
  FileRecord,
  IndexStats,
  ModelAnalysisResponse,
  ProviderHealth,
  RetrievedChunk,
  SettingsPublic,
  SyncProgressState,
} from '../types';

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      detail = body.detail || detail;
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export async function browseFolders(path?: string): Promise<BrowseResponse> {
  const qs = path ? `?path=${encodeURIComponent(path)}` : '';
  return jsonFetch<BrowseResponse>(`/api/folders/browse${qs}`);
}

export async function scanFolder(
  folder_path: string,
  force_reindex = false,
  enable_watcher?: boolean
): Promise<SyncProgressState> {
  return jsonFetch<SyncProgressState>('/api/sync/scan', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ folder_path, force_reindex, enable_watcher }),
  });
}

export async function toggleWatcher(
  enabled: boolean,
  folder_path?: string | null
): Promise<SyncProgressState> {
  return jsonFetch<SyncProgressState>('/api/sync/watcher', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ enabled, folder_path }),
  });
}

export async function getSyncStatus(): Promise<SyncProgressState> {
  return jsonFetch<SyncProgressState>('/api/sync/status');
}

export async function getFiles(params?: {
  status?: string;
  file_type?: string;
  search?: string;
}): Promise<FileRecord[]> {
  const qs = new URLSearchParams();
  if (params?.status) qs.set('status', params.status);
  if (params?.file_type) qs.set('file_type', params.file_type);
  if (params?.search) qs.set('search', params.search);
  const queryStr = qs.toString();
  return jsonFetch<FileRecord[]>(`/api/files${queryStr ? `?${queryStr}` : ''}`);
}

export async function deleteFilesFromIndex(
  file_paths: string[],
  delete_all = false
): Promise<SyncProgressState> {
  return jsonFetch<SyncProgressState>('/api/files/delete', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ file_paths, delete_all }),
  });
}

export async function getSettings(): Promise<SettingsPublic> {
  return jsonFetch<SettingsPublic>('/api/settings');
}

export async function updateSettings(
  payload: Record<string, unknown>
): Promise<SettingsPublic> {
  return jsonFetch<SettingsPublic>('/api/settings', {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export async function checkProviderHealth(): Promise<ProviderHealth> {
  return jsonFetch<ProviderHealth>('/api/settings/health');
}

export async function getStats(): Promise<IndexStats> {
  return jsonFetch<IndexStats>('/api/stats');
}

export async function analyzeModels(): Promise<ModelAnalysisResponse> {
  return jsonFetch<ModelAnalysisResponse>('/api/models/analyze');
}

export async function autoConfigureModels(): Promise<SettingsPublic> {
  return jsonFetch<SettingsPublic>('/api/models/auto-configure', {
    method: 'POST',
  });
}

export async function pullOllamaModel(
  model: string,
  onProgress: (info: { status: string; percent: number | null }) => void
): Promise<void> {
  const res = await fetch('/api/ollama/pull', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model }),
  });
  if (!res.ok || !res.body) {
    throw new Error(`Failed to start pull for ${model} (HTTP ${res.status})`);
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  const processBlock = (block: string) => {
    const lines = block.split(/\r?\n/);
    let eventName = 'message';
    const dataLines: string[] = [];
    for (const line of lines) {
      if (line.startsWith('event:')) eventName = line.slice(6).trim();
      else if (line.startsWith('data:')) dataLines.push(line.slice(5).trim());
    }
    if (!dataLines.length) return;
    const parsed = JSON.parse(dataLines.join('\n'));
    if (eventName === 'error') {
      throw new Error(parsed.message || 'Pull failed');
    }
    if (eventName === 'progress') {
      onProgress({ status: parsed.status || 'pulling', percent: parsed.percent ?? null });
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split(/\r?\n\r?\n/);
    buffer = parts.pop() || '';
    for (const part of parts) {
      if (part.trim()) processBlock(part);
    }
  }
}

export interface StreamChatHandlers {
  onStatus?: (status: string) => void;
  onToken: (token: string) => void;
  onSources: (sources: RetrievedChunk[], attachedImages: string[]) => void;
  onError: (message: string) => void;
  onDone: () => void;
}

export async function streamChat(
  params: {
    query: string;
    history: { role: 'user' | 'assistant'; content: string }[];
    filters?: ChatFilter;
    top_k?: number;
  },
  handlers: StreamChatHandlers,
  signal?: AbortSignal
): Promise<void> {
  const res = await fetch('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
    signal,
  });

  if (!res.ok || !res.body) {
    throw new Error(`Chat request failed (HTTP ${res.status})`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  const processBlock = (block: string) => {
    const lines = block.split(/\r?\n/);
    let eventName = 'message';
    const dataLines: string[] = [];
    for (const line of lines) {
      if (line.startsWith('event:')) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (!dataLines.length) return;
    const rawData = dataLines.join('\n');
    try {
      const parsed = JSON.parse(rawData);
      if (eventName === 'status' && typeof parsed.status === 'string') {
        handlers.onStatus?.(parsed.status);
      } else if (eventName === 'token' && typeof parsed.token === 'string') {
        handlers.onToken(parsed.token);
      } else if (eventName === 'sources') {
        handlers.onSources(parsed.sources || [], parsed.attached_images || []);
      } else if (eventName === 'error') {
        handlers.onError(parsed.message || 'Unknown streaming error');
      } else if (eventName === 'done') {
        handlers.onDone();
      }
    } catch {
      // Ignore malformed chunks
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split(/\r?\n\r?\n/);
    buffer = parts.pop() || '';
    for (const part of parts) {
      if (part.trim()) processBlock(part);
    }
  }
  if (buffer.trim()) {
    processBlock(buffer);
  }
}
