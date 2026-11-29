import {
  IngestRequest,
  IngestionStatusResponse,
  IngestionSummary,
  ChatRequest,
  ChatResponse,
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
 * Reusable, type-safe API client for Codebase RAG Assistant backend.
 * Uses Vite proxy (/api) by default, or an explicitly configured BASE_URL.
 */
class ApiClient {
  private baseUrl: string;

  constructor(baseUrl: string = '') {
    this.baseUrl = baseUrl;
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

    return (await response.json()) as T;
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
    topK: number = 5
  ): Promise<ChatResponse> {
    const payload: ChatRequest = {
      repo_id: repoId.trim(),
      question: question.trim(),
      top_k: topK,
    };
    return this.request<ChatResponse>('/api/chat', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  }
}

export const apiClient = new ApiClient();
