import {
  IngestRequest,
  IngestionStatusResponse,
  IngestionSummary,
  LocalUploadFileItem,
  UploadBatchResponse,
  UploadSessionCreateRequest,
  UploadSessionFinalizeRequest,
  UploadSessionResponse,
  ChatRequest,
  ChatResponse,
  SearchMode,
  RepoAnalyticsResponse,
  RepoGraphResponse,
  ProjectOverviewResponse,
  ImpactAnalysisRequest,
  ImpactAnalysisResponse,
  EvalTelemetryMetricsResponse,
  EvalRunRequest,
  EvalRunResponse,
  CodeReviewRequest,
  CodeReviewResponse,
  HealthResponse,
  UserProfile,
  AuthTokenResponse,
  SignupPayload,
  LoginPayload,
  ForgotPasswordPayload,
  ResetPasswordPayload,
  MessageResponse,
  LegacyRepoClaimPayload,
  LegacyRepoClaimResponse,
  SavedProject,
  SavedProjectListResponse,
  ProjectDeleteResponse,
  ChatSession,
  ChatSessionListResponse,
  ChatSessionDetailResponse,
  ChatSessionDeleteResponse,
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

export function isAbortError(err: unknown): boolean {
  if (!err || typeof err !== 'object') {
    return false;
  }
  return (err as { name?: unknown }).name === 'AbortError';
}

export function createAbortError(message: string = 'Request cancelled.'): Error {
  const err = new Error(message);
  err.name = 'AbortError';
  return err;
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

const PUBLIC_AUTH_ENDPOINTS = new Set([
  '/api/auth/login',
  '/api/auth/signup',
  '/api/auth/forgot-password',
  '/api/auth/reset-password',
]);

function normalizeHeadersRecord(headersInit?: HeadersInit): Record<string, string> {
  const out: Record<string, string> = {};
  if (!headersInit) return out;
  if (typeof Headers !== 'undefined' && headersInit instanceof Headers) {
    headersInit.forEach((value, key) => {
      out[key] = value;
    });
    return out;
  }
  if (Array.isArray(headersInit)) {
    for (const [key, value] of headersInit) {
      out[key] = value;
    }
    return out;
  }
  return { ...(headersInit as Record<string, string>) };
}

function hasHeaderCaseInsensitive(headers: Record<string, string>, name: string): boolean {
  const lower = name.toLowerCase();
  return Object.keys(headers).some((k) => k.toLowerCase() === lower);
}

/**
 * Reusable, type-safe API client for Codebase RAG Assistant backend.
 * Uses Vite proxy (/api) by default when baseUrl is empty, or an explicitly configured URL.
 */
export class ApiClient {
  private baseUrl: string;
  private authToken: string | null = null;
  private unauthorizedHandler: ((error: ApiError, endpoint: string) => void) | null = null;

  constructor(baseUrl: string = '') {
    this.baseUrl = normalizeApiBaseUrl(baseUrl);
  }

  public setAuthToken(token: string | null): void {
    const cleaned = token?.trim() || '';
    this.authToken = cleaned || null;
  }

  public getAuthToken(): string | null {
    return this.authToken;
  }

  public setUnauthorizedHandler(
    handler: ((error: ApiError, endpoint: string) => void) | null
  ): void {
    this.unauthorizedHandler = handler;
  }

  private async request<T>(endpoint: string, options: RequestInit): Promise<T> {
    const url = `${this.baseUrl}${endpoint}`;
    let response: Response;
    const isFormData = typeof FormData !== 'undefined' && options.body instanceof FormData;
    const mergedHeaders = normalizeHeadersRecord(options.headers);
    if (!isFormData && !hasHeaderCaseInsensitive(mergedHeaders, 'Content-Type')) {
      mergedHeaders['Content-Type'] = 'application/json';
    }

    const isPublicAuthRoute = PUBLIC_AUTH_ENDPOINTS.has(endpoint);
    const attachedUserBearer =
      Boolean(this.authToken) &&
      endpoint.startsWith('/api/') &&
      !isPublicAuthRoute &&
      !hasHeaderCaseInsensitive(mergedHeaders, 'Authorization');

    if (attachedUserBearer && this.authToken) {
      mergedHeaders['Authorization'] = `Bearer ${this.authToken}`;
    }

    const headers: HeadersInit | undefined =
      Object.keys(mergedHeaders).length > 0 ? mergedHeaders : undefined;

    try {
      response = await fetch(url, {
        ...options,
        ...(headers ? { headers } : {}),
      });
    } catch (networkError: any) {
      if (options.signal?.aborted || isAbortError(networkError)) {
        throw isAbortError(networkError) ? networkError : createAbortError();
      }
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
      } catch (parseErr) {
        if (options.signal?.aborted || isAbortError(parseErr)) {
          throw isAbortError(parseErr) ? parseErr : createAbortError();
        }
        // Fallback to text status
      }
      if (options.signal?.aborted) {
        throw createAbortError();
      }
      const apiError = new ApiError(errorDetail, response.status, errorDetail);
      // Do not treat an operator X-API-Key rejection as a user JWT expiration.
      if (
        response.status === 401 &&
        !isPublicAuthRoute &&
        attachedUserBearer &&
        !errorDetail.includes('X-API-Key')
      ) {
        this.unauthorizedHandler?.(apiError, endpoint);
      }
      throw apiError;
    }

    if (response.status === 204) {
      return undefined as T;
    }

    let rawText: string;
    try {
      rawText = await response.text();
    } catch (readErr) {
      if (options.signal?.aborted || isAbortError(readErr)) {
        throw isAbortError(readErr) ? readErr : createAbortError();
      }
      throw new ApiError(
        'Unable to read response body from the backend server.',
        response.status,
        readErr instanceof Error ? readErr.message : String(readErr)
      );
    }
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
  public async ingestRepository(repoUrl: string, signal?: AbortSignal): Promise<IngestionSummary> {
    const payload: IngestRequest = { repo_url: repoUrl.trim() };
    return this.request<IngestionSummary>('/api/ingest', {
      method: 'POST',
      body: JSON.stringify(payload),
      ...(signal ? { signal } : {}),
    });
  }

  /**
   * Upload a local project folder (preserving relative paths) for background indexing.
   */
  public async ingestLocalFolder(
    items: Array<{ file: File; relativePath: string }>,
    folderName?: string,
    signal?: AbortSignal
  ): Promise<IngestionSummary> {
    const formData = new FormData();
    const cleanFolder = folderName?.trim();
    if (cleanFolder) {
      formData.append('folder_name', cleanFolder);
    }
    for (const item of items) {
      formData.append('files', item.file, item.relativePath);
      formData.append('relative_paths', item.relativePath);
    }
    return this.request<IngestionSummary>('/api/ingest/upload', {
      method: 'POST',
      body: formData,
      ...(signal ? { signal } : {}),
    });
  }

  /**
   * Allocate a resumable batched upload session for large local folders.
   */
  public async createUploadSession(
    payload: UploadSessionCreateRequest,
    signal?: AbortSignal
  ): Promise<UploadSessionResponse> {
    return this.request<UploadSessionResponse>('/api/ingest/upload/sessions', {
      method: 'POST',
      body: JSON.stringify(payload),
      ...(signal ? { signal } : {}),
    });
  }

  /**
   * Upload a validated batch of files (with relative paths) into an active upload session.
   */
  public async uploadFolderBatch(
    sessionId: string,
    batchIndex: number,
    items: LocalUploadFileItem[],
    signal?: AbortSignal
  ): Promise<UploadBatchResponse> {
    const formData = new FormData();
    formData.append('session_id', sessionId);
    formData.append('batch_index', String(batchIndex));
    for (const item of items) {
      formData.append('files', item.file, item.relativePath);
      formData.append('relative_paths', item.relativePath);
    }
    return this.request<UploadBatchResponse>('/api/ingest/upload/batch', {
      method: 'POST',
      body: formData,
      ...(signal ? { signal } : {}),
    });
  }

  /**
   * Finalize an upload session and start background ingestion & indexing.
   */
  public async finalizeUploadSession(
    sessionId: string,
    signal?: AbortSignal
  ): Promise<IngestionSummary> {
    const payload: UploadSessionFinalizeRequest = { session_id: sessionId };
    return this.request<IngestionSummary>('/api/ingest/upload/finalize', {
      method: 'POST',
      body: JSON.stringify(payload),
      ...(signal ? { signal } : {}),
    });
  }

  /**
   * Cancel an active upload session and clean up staged files.
   */
  public async cancelUploadSession(sessionId: string): Promise<{ cancelled: boolean }> {
    return this.request<{ cancelled: boolean }>(
      `/api/ingest/upload/sessions/${encodeURIComponent(sessionId)}`,
      { method: 'DELETE' }
    );
  }

  /**
   * Cancel an active queued or running background ingestion job.
   */
  public async cancelIngestion(repoId: string): Promise<{ cancelled: boolean }> {
    return this.request<{ cancelled: boolean }>(
      `/api/ingest/${encodeURIComponent(repoId)}/cancel`,
      { method: 'POST' }
    );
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
   * When topK is omitted, the backend applies dynamic context sizing (default 20, max 50).
   */
  public async sendChatMessage(
    repoId: string,
    question: string,
    topK?: number,
    searchMode?: SearchMode,
    sessionId?: string,
    signal?: AbortSignal
  ): Promise<ChatResponse> {
    const payload: ChatRequest = {
      repo_id: repoId.trim(),
      question: question.trim(),
      ...(typeof topK === 'number' ? { top_k: topK } : {}),
      ...(searchMode ? { search_mode: searchMode } : {}),
      ...(sessionId && sessionId.trim() ? { session_id: sessionId.trim() } : {}),
    };
    return this.request<ChatResponse>('/api/chat', {
      method: 'POST',
      body: JSON.stringify(payload),
      ...(signal ? { signal } : {}),
    });
  }

  /**
   * Fetch hierarchical project inventory and overview for an indexed repository.
   */
  public async getProjectOverview(
    repoId: string,
    refresh: boolean = false
  ): Promise<ProjectOverviewResponse> {
    const suffix = refresh ? '?refresh=true' : '';
    return this.request<ProjectOverviewResponse>(
      `/api/repos/${encodeURIComponent(repoId.trim())}/overview${suffix}`,
      { method: 'GET' }
    );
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

  /**
   * Register a new user account and receive a signed JWT access token.
   */
  public async signup(payload: SignupPayload): Promise<AuthTokenResponse> {
    return this.request<AuthTokenResponse>('/api/auth/signup', {
      method: 'POST',
      body: JSON.stringify({
        email: payload.email.trim(),
        password: payload.password,
        full_name: payload.full_name.trim(),
      }),
    });
  }

  /**
   * Authenticate an existing user and receive a signed JWT access token.
   */
  public async login(payload: LoginPayload): Promise<AuthTokenResponse> {
    return this.request<AuthTokenResponse>('/api/auth/login', {
      method: 'POST',
      body: JSON.stringify({
        email: payload.email.trim(),
        password: payload.password,
      }),
    });
  }

  /**
   * Fetch the currently authenticated user profile using the stored Bearer JWT.
   */
  public async getMe(): Promise<UserProfile> {
    return this.request<UserProfile>('/api/auth/me', { method: 'GET' });
  }

  /**
   * Initiate a password reset email / single-use reset token request.
   */
  public async forgotPassword(payload: ForgotPasswordPayload): Promise<MessageResponse> {
    return this.request<MessageResponse>('/api/auth/forgot-password', {
      method: 'POST',
      body: JSON.stringify({ email: payload.email.trim() }),
    });
  }

  /**
   * Complete a password reset using a single-use reset token.
   */
  public async resetPassword(payload: ResetPasswordPayload): Promise<MessageResponse> {
    return this.request<MessageResponse>('/api/auth/reset-password', {
      method: 'POST',
      body: JSON.stringify({
        token: payload.token.trim(),
        new_password: payload.new_password,
      }),
    });
  }

  /**
   * Securely claim ownership of an unowned legacy repository indexed in ChromaDB.
   */
  public async claimLegacyRepository(
    repoId: string,
    payload: LegacyRepoClaimPayload = {}
  ): Promise<LegacyRepoClaimResponse> {
    return this.request<LegacyRepoClaimResponse>(
      `/api/repos/${encodeURIComponent(repoId.trim())}/claim`,
      {
        method: 'POST',
        body: JSON.stringify({
          display_name: payload.display_name ?? null,
          repo_url: payload.repo_url ?? null,
        }),
      }
    );
  }

  /**
   * List all saved repository projects owned by the authenticated user.
   */
  public async listSavedProjects(): Promise<SavedProjectListResponse> {
    return this.request<SavedProjectListResponse>('/api/projects', { method: 'GET' });
  }

  /**
   * Retrieve metadata and status for a single owned saved repository.
   */
  public async getSavedProject(repoId: string): Promise<SavedProject> {
    return this.request<SavedProject>(
      `/api/projects/${encodeURIComponent(repoId.trim())}`,
      { method: 'GET' }
    );
  }

  /**
   * Permanently delete an owned saved project (ChromaDB vectors + PostgreSQL metadata + chat history).
   */
  public async deleteSavedProject(repoId: string): Promise<ProjectDeleteResponse> {
    return this.request<ProjectDeleteResponse>(
      `/api/projects/${encodeURIComponent(repoId.trim())}`,
      { method: 'DELETE' }
    );
  }

  /**
   * List persistent chat sessions belonging to an owned repository.
   */
  public async listChatSessions(repoId: string): Promise<ChatSessionListResponse> {
    return this.request<ChatSessionListResponse>(
      `/api/repos/${encodeURIComponent(repoId.trim())}/chat/sessions`,
      { method: 'GET' }
    );
  }

  /**
   * Create a new persistent chat session for an owned repository.
   */
  public async createChatSession(repoId: string, title?: string): Promise<ChatSession> {
    const cleanTitle = title?.trim();
    return this.request<ChatSession>(
      `/api/repos/${encodeURIComponent(repoId.trim())}/chat/sessions`,
      {
        method: 'POST',
        body: JSON.stringify(cleanTitle ? { title: cleanTitle } : {}),
      }
    );
  }

  /**
   * Retrieve a persisted chat session and its complete ordered message history.
   */
  public async getChatSession(sessionId: string): Promise<ChatSessionDetailResponse> {
    return this.request<ChatSessionDetailResponse>(
      `/api/chat/sessions/${encodeURIComponent(sessionId.trim())}`,
      { method: 'GET' }
    );
  }

  /**
   * Rename an owned persistent chat session.
   */
  public async renameChatSession(sessionId: string, title: string): Promise<ChatSession> {
    return this.request<ChatSession>(
      `/api/chat/sessions/${encodeURIComponent(sessionId.trim())}`,
      {
        method: 'PATCH',
        body: JSON.stringify({ title: title.trim() }),
      }
    );
  }

  /**
   * Delete an owned persistent chat session and its messages.
   */
  public async deleteChatSession(sessionId: string): Promise<ChatSessionDeleteResponse> {
    return this.request<ChatSessionDeleteResponse>(
      `/api/chat/sessions/${encodeURIComponent(sessionId.trim())}`,
      { method: 'DELETE' }
    );
  }
}

export const apiClient = new ApiClient(import.meta.env.VITE_API_BASE_URL);
