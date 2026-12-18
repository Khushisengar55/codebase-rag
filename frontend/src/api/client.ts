import {
  IngestRequest,
  IngestionStatusResponse,
  IngestionSummary,
  ChatRequest,
  ChatResponse,
  SearchMode,
  RepoAnalyticsResponse,
  RepoGraphResponse,
  ImpactAnalysisRequest,
  ImpactAnalysisResponse,
  EvalTelemetryMetricsResponse,
  EvalRunRequest,
  EvalRunResponse,
  CodeReviewRequest,
  CodeReviewResponse,
  HealthResponse,
} from '../types';

export class ApiError extends Error {
  public statusCode?: number;
  public detail?: string;

  constructor(message: string, statusCode?: number, detail?: string) {
    super(message);
    this.name = 'ApiError';
    this.statusCode = statusCode;
    this.detail = detail;
  }
}

/**
 * Normalize an optional backend base URL (e.g. from VITE_API_BASE_URL)
 * by trimming whitespace and stripping trailing slashes.
 * Returns empty string for local dev so Vite proxies (/api, /health) are used.
 */
export function normalizeApiBaseUrl(rawUrl?: string): string {
  if (!rawUrl || typeof rawUrl !== 'string') {
    return '';
  }
  const trimmed = rawUrl.trim();
  if (!trimmed) {
    return '';
  }
  return trimmed.replace(/\/+$/, '');
}

/**
 * Reusable, type-safe API client for Codebase RAG Assistant backend.
 * Uses Vite proxy (/api) by default when baseUrl is empty, or an explicitly configured URL.
 */
export class ApiClient {
  private baseUrl: string;

  constructor(baseUrl: string = '') {
    this.baseUrl = normalizeApiBaseUrl(baseUrl);
  }

  private async request<T>(endpoint: string, options: RequestInit): Promise<T> {
    const url = `${this.baseUrl}${endpoint}`;
    let response: Response;

    try {
      response = await fetch(url, {
        ...options,
        headers: {
          'Content-Type': 'application/json',
          ...options.headers,
        },
      });
    } catch (networkError: any) {
      throw new ApiError(
        'Unable to connect to backend server. Please verify the FastAPI service is running.',
        0,
        networkError?.message
      );
    }

    if (!response.ok) {
      let errorDetail = `Request failed with HTTP status ${response.status}`;
      try {
        const errorJson = await response.json();
        if (errorJson.detail) {
          if (typeof errorJson.detail === 'string') {
            errorDetail = errorJson.detail;
          } else if (Array.isArray(errorJson.detail)) {
            // Validation errors from FastAPI/Pydantic
            errorDetail = errorJson.detail
              .map((err: any) => `${err.loc?.join('.') || 'param'}: ${err.msg}`)
              .join('; ');
          }
        }
      } catch {
        // Fallback to text status
      }
      throw new ApiError(errorDetail, response.status, errorDetail);
    }

    if (response.status === 204) {
      return undefined as T;
    }

    const rawText = await response.text();
    if (!rawText.trim()) {
      throw new ApiError(
        'Received an empty response from the backend server.',
        response.status,
        'Empty response body'
      );
    }

    try {
      return JSON.parse(rawText) as T;
    } catch {
      throw new ApiError(
        'Received invalid JSON from the backend server.',
        response.status,
        rawText.slice(0, 200)
      );
    }
  }

  /**
   * Ingest and index a public GitHub HTTPS repository.
   */
  public async ingestRepository(repoUrl: string): Promise<IngestionSummary> {
    const payload: IngestRequest = { repo_url: repoUrl.trim() };
    return this.request<IngestionSummary>('/api/ingest', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  }

  /**
   * Poll real-time progress for a scheduled background ingestion job.
   */
  public async getIngestionStatus(repoId: string): Promise<IngestionStatusResponse> {
    return this.request<IngestionStatusResponse>(
      `/api/ingest/${encodeURIComponent(repoId)}/status`,
      { method: 'GET' }
    );
  }

  /**
   * Submit a natural-language question for GroqCloud RAG codebase retrieval and response.
   */
  public async sendChatMessage(
    repoId: string,
    question: string,
    topK: number = 5,
    searchMode?: SearchMode
  ): Promise<ChatResponse> {
    const payload: ChatRequest = {
      repo_id: repoId.trim(),
      question: question.trim(),
      top_k: topK,
      ...(searchMode ? { search_mode: searchMode } : {}),
    };
    return this.request<ChatResponse>('/api/chat', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  }

  /**
   * Fetch structural repository analytics for an indexed repository.
   */
  public async getRepoAnalytics(repoId: string): Promise<RepoAnalyticsResponse> {
    return this.request<RepoAnalyticsResponse>(
      `/api/repos/${encodeURIComponent(repoId.trim())}/analytics`,
      { method: 'GET' }
    );
  }

  /**
   * Fetch the static file-level dependency graph for an indexed repository.
   */
  public async getRepoGraph(repoId: string): Promise<RepoGraphResponse> {
    return this.request<RepoGraphResponse>(
      `/api/repos/${encodeURIComponent(repoId.trim())}/graph`,
      { method: 'GET' }
    );
  }

  /**
   * Analyze direct and indirect downstream change impact for modified files/symbols.
   */
  public async analyzeChangeImpact(
    payload: ImpactAnalysisRequest
  ): Promise<ImpactAnalysisResponse> {
    return this.request<ImpactAnalysisResponse>('/api/analyze/impact', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  }

  /**
   * Fetch aggregated RAG runtime telemetry metrics (optionally filtered by repo_id).
   */
  public async getEvalMetrics(repoId?: string): Promise<EvalTelemetryMetricsResponse> {
    const query = repoId && repoId.trim() ? `?repo_id=${encodeURIComponent(repoId.trim())}` : '';
    return this.request<EvalTelemetryMetricsResponse>(`/api/eval/metrics${query}`, {
      method: 'GET',
    });
  }

  /**
   * Execute retrieval evaluation (Precision@K, Recall@K, MRR) on a labeled dataset.
   */
  public async runRetrievalEvaluation(payload: EvalRunRequest): Promise<EvalRunResponse> {
    return this.request<EvalRunResponse>('/api/eval/run', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  }

  /**
   * Run an evidence-backed AI code review over an indexed repository or file.
   */
  public async runCodeReview(payload: CodeReviewRequest): Promise<CodeReviewResponse> {
    return this.request<CodeReviewResponse>('/api/analyze/review', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  }

  /**
   * Check backend service health.
   */
  public async getHealth(): Promise<HealthResponse> {
    return this.request<HealthResponse>('/health', { method: 'GET' });
  }
}

export const apiClient = new ApiClient(import.meta.env.VITE_API_BASE_URL);
