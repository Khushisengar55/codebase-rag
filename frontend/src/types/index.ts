export type NavTab = 'dashboard' | 'analyzer' | 'chat' | 'explorer';

export interface IngestionSummary {
  repo_id: string;
  repo_url: string;
  total_files_discovered: number;
  supported_files: number;
  ignored_files: number;
  files_processed: number;
  language_counts: Record<string, number>;
  status: string;
  ingestion_status: string;
  indexing_status: string;
  total_chunks: number;
  indexed_chunks: number;
  indexing_error?: string | null;
  error?: string | null;
}

export interface IngestRequest {
  repo_url: string;
}

export type IngestionStage =
  | 'queued'
  | 'cloning'
  | 'scanning'
  | 'parsing'
  | 'embedding'
  | 'indexing'
  | 'completed'
  | 'failed';

export interface IngestionStatusResponse {
  repo_id: string;
  repo_url: string;
  current_stage: IngestionStage;
  status: 'queued' | 'running' | 'completed' | 'failed';
  progress_percentage: number;
  processed_files: number;
  total_files: number;
  processed_chunks: number;
  total_chunks: number;
  indexed_chunks: number;
  error_message?: string | null;
  started_at?: string | null;
  completed_at?: string | null;
  summary?: IngestionSummary | null;
}

export interface Citation {
  citation_id: number;
  file_path: string;
  start_line: number;
  end_line: number;
  symbol_name: string | null;
  symbol_type: string;
  chunk_id: string;
  snippet: string;
}

export interface ChatRequest {
  repo_id: string;
  question: string;
  top_k?: number;
}

export interface ChatResponse {
  answer: string;
  citations: Citation[];
  retrieved_chunks_count: number;
  repo_id: string;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  timestamp: string;
  citations?: Citation[];
  retrievedCount?: number;
  isError?: boolean;
}
