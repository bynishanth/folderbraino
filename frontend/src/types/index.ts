export type FileStatus = 'pending' | 'indexing' | 'indexed' | 'failed' | 'skipped';
export type ProviderMode = 'ollama' | 'gemini';

export interface FileRecord {
  file_path: string;
  rel_path: string;
  file_hash: string;
  file_type: string;
  file_category: string;
  file_size: number;
  last_modified: number;
  chunk_count: number;
  status: FileStatus;
  error_message: string | null;
  indexed_at: string | null;
}

export interface RetrievedChunk {
  chunk_id: string;
  file_path: string;
  rel_path: string;
  filename: string;
  file_type: string;
  file_category: string;
  location: string;
  breadcrumb: string;
  content: string;
  snippet: string;
  score: number;
  dense_rank: number | null;
  bm25_rank: number | null;
  rrf_score: number;
  rerank_score: number | null;
  image_path: string | null;
  image_url: string | null;
}

export interface SyncProgressState {
  active_folder: string | null;
  watcher_enabled: boolean;
  is_syncing: boolean;
  total_files: number;
  processed_files: number;
  indexed_files: number;
  failed_files: number;
  skipped_files: number;
  pending_files: number;
  current_file: string | null;
  last_event: string | null;
}

export interface ChatFilter {
  subfolder?: string | null;
  file_types?: string[];
  file_paths?: string[];
}

export interface ChatTurn {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  sources?: RetrievedChunk[];
  attachedImages?: string[];
  statusText?: string;
  isStreaming?: boolean;
  error?: string;
}

export interface SettingsPublic {
  provider_mode: ProviderMode;
  ollama_base_url: string;
  ollama_embed_model: string;
  ollama_chat_model: string;
  ollama_vision_model: string;
  gemini_api_key_set: boolean;
  gemini_api_key_masked: string;
  gemini_embed_model: string;
  gemini_chat_model: string;
  gemini_vision_model: string;
  dense_top_k: number;
  bm25_top_k: number;
  rerank_top_n: number;
  final_top_k: number;
  max_multimodal_images: number;
  enable_reranker: boolean;
  index_concurrency: number;
  active_folder: string | null;
  watcher_enabled: boolean;
}

export interface IndexStats {
  active_folder: string | null;
  total_files: number;
  indexed_files: number;
  failed_files: number;
  skipped_files: number;
  pending_files: number;
  total_chunks: number;
  sqlite_size_bytes: number;
  qdrant_size_bytes: number;
  cache_size_bytes: number;
  total_storage_bytes: number;
  embedding_model: string;
  embedding_dimension: number | null;
  provider_mode: ProviderMode;
  reindex_recommended: boolean;
}

export interface ProviderHealth {
  ok: boolean;
  provider_mode: ProviderMode;
  details: string;
  models_available: string[];
}

export interface BrowseResponse {
  current: string;
  parent: string | null;
  directories: { name: string; path: string }[];
}

export interface AnalyzedModel {
  name: string;
  size_bytes: number;
  family: string;
  parameter_size: string;
  quantization: string;
  capabilities: string[];
  supports_embedding: boolean;
  supports_vision: boolean;
  supports_chat: boolean;
}

export interface RecommendedModel {
  name: string;
  role: 'embedding' | 'vision' | 'chat';
  size_hint: string;
  reason: string;
  installed: boolean;
}

export interface ModelAnalysisResponse {
  provider_mode: ProviderMode;
  ollama_running: boolean;
  ollama_base_url: string;
  gemini_api_key_set: boolean;
  installed_models: AnalyzedModel[];
  recommended_models: RecommendedModel[];
  embedding_ready: boolean;
  chat_ready: boolean;
  vision_ready: boolean;
  issues: string[];
  suggestions: string[];
  best_available_config: Record<string, string>;
}
