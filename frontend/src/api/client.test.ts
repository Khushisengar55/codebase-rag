import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiClient, apiClient, isAbortError, normalizeApiBaseUrl } from './client';
import { findCitationForMarker } from '../components/MarkdownRenderer';
import { mapNavToExplorerFocusSection, shouldScrollToPageTopOnNav } from '../App';
import { scrollExplorerSectionIntoView } from '../views/ExplorerView';
import {
  cancelScheduledIngestionJob,
  clearPersistedIngestionJob,
  executeLocalFolderUpload,
  formatFileSize,
  handleScheduledIngestionOutcome,
  partitionUploadBatches,
  prepareSelectedFolderFiles,
  readPersistedIngestionJob,
  savePersistedIngestionJob,
  type ResumableUploadState,
} from '../views/AnalyzerView';
import {
  executePasswordResetAndInvalidateSession,
  parseAuthRouteFromUrl,
  validateEmailAddress,
  validatePasswordValue,
} from '../views/AuthView';
import {
  ACTIVE_INGEST_STORAGE_KEY,
  AUTH_TOKEN_STORAGE_KEY,
  clearIncompatibleActiveIngestion,
  clearStoredActiveIngestion,
  readStoredAuthToken,
  writeStoredAuthToken,
} from '../context/AuthContext';
import type { Citation, SavedProject } from '../types';
import {
  chatSessionMessageToChatMessage,
  formatSavedProjectLabel,
  savedProjectToIngestionSummary,
} from '../utils/workspace';

const fetchMock = vi.fn<
  (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>
>();

function jsonResponse(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

beforeEach(() => {
  fetchMock.mockReset();
  vi.stubGlobal('fetch', fetchMock);
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('ApiClient', () => {
  it('checks backend health', async () => {
    const payload = { status: 'healthy' };
    fetchMock.mockResolvedValueOnce(jsonResponse(payload));

    await expect(apiClient.getHealth()).resolves.toEqual(payload);

    expect(fetchMock).toHaveBeenCalledWith(
      '/health',
      expect.objectContaining({ method: 'GET' })
    );
  });

  it('trims repository URL before ingestion', async () => {
    fetchMock.mockResolvedValueOnce(jsonResponse({ repo_id: 'repo-123' }));

    await apiClient.ingestRepository(
      '  https://github.com/example/project  '
    );

    expect(fetchMock).toHaveBeenCalledWith(
      '/api/ingest',
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({
          repo_url: 'https://github.com/example/project',
        }),
      })
    );
  });

  it('encodes repository ID in ingestion status URL', async () => {
    fetchMock.mockResolvedValueOnce(jsonResponse({ status: 'completed' }));

    await apiClient.getIngestionStatus('repo/one two');

    expect(fetchMock).toHaveBeenCalledWith(
      '/api/ingest/repo%2Fone%20two/status',
      expect.objectContaining({ method: 'GET' })
    );
  });

  it('sends trimmed chat question with selected search mode', async () => {
    fetchMock.mockResolvedValueOnce(jsonResponse({ answer: 'Test answer' }));

    await apiClient.sendChatMessage(
      ' repo-123 ',
      '  Explain this code  ',
      7,
      'hybrid'
    );

    expect(fetchMock).toHaveBeenCalledWith(
      '/api/chat',
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({
          repo_id: 'repo-123',
          question: 'Explain this code',
          top_k: 7,
          search_mode: 'hybrid',
        }),
      })
    );
  });

  it('forwards optional session_id and AbortSignal in sendChatMessage', async () => {
    const controller = new AbortController();
    fetchMock.mockResolvedValueOnce(
      jsonResponse({
        answer: 'Session response',
        citations: [],
        retrieved_chunks_count: 1,
        repo_id: 'repo-123',
        session_id: 'sess-a',
      })
    );

    await apiClient.sendChatMessage(
      'repo-123',
      'Explain session state',
      undefined,
      'semantic',
      'sess-a',
      controller.signal
    );

    expect(fetchMock).toHaveBeenCalledWith(
      '/api/chat',
      expect.objectContaining({
        method: 'POST',
        signal: controller.signal,
        body: JSON.stringify({
          repo_id: 'repo-123',
          question: 'Explain session state',
          search_mode: 'semantic',
          session_id: 'sess-a',
        }),
      })
    );
  });

  it('encodes repository filter in evaluation metrics URL', async () => {
    fetchMock.mockResolvedValueOnce(jsonResponse({}));

    await apiClient.getEvalMetrics('repo/one two');

    expect(fetchMock).toHaveBeenCalledWith(
      '/api/eval/metrics?repo_id=repo%2Fone%20two',
      expect.objectContaining({ method: 'GET' })
    );
  });

  it('extracts string error detail from backend response', async () => {
    fetchMock.mockResolvedValueOnce(
      jsonResponse({ detail: 'Repository not found' }, 404)
    );

    await expect(apiClient.getRepoAnalytics('missing')).rejects.toMatchObject({
      name: 'ApiError',
      statusCode: 404,
      detail: 'Repository not found',
    });
  });

  it('formats FastAPI validation errors', async () => {
    fetchMock.mockResolvedValueOnce(
      jsonResponse(
        {
          detail: [
            {
              loc: ['body', 'repo_url'],
              msg: 'Field required',
            },
          ],
        },
        422
      )
    );

    await expect(apiClient.ingestRepository('')).rejects.toMatchObject({
      statusCode: 422,
      detail: 'body.repo_url: Field required',
    });
  });

  it('converts network failures into ApiError', async () => {
    fetchMock.mockRejectedValueOnce(new Error('Connection refused'));

    await expect(apiClient.getHealth()).rejects.toMatchObject({
      name: 'ApiError',
      statusCode: 0,
      detail: 'Connection refused',
    });
  });

  it('handles empty successful responses', async () => {
    fetchMock.mockResolvedValueOnce(new Response(null, { status: 200 }));

    await expect(apiClient.getHealth()).rejects.toMatchObject({
      name: 'ApiError',
      statusCode: 200,
      detail: 'Empty response body',
    });
  });

  it('handles invalid JSON responses', async () => {
    fetchMock.mockResolvedValueOnce(
      new Response('not-valid-json', { status: 200 })
    );

    await expect(apiClient.getHealth()).rejects.toMatchObject({
      name: 'ApiError',
      statusCode: 200,
      detail: 'not-valid-json',
    });
  });

  it('handles HTTP 204 responses without parsing a body', async () => {
    fetchMock.mockResolvedValueOnce(new Response(null, { status: 204 }));

    await expect(apiClient.getHealth()).resolves.toBeUndefined();
  });

  it('normalizes optional production API base URL and strips trailing slashes', async () => {
    expect(normalizeApiBaseUrl(undefined)).toBe('');
    expect(normalizeApiBaseUrl('   ')).toBe('');
    expect(normalizeApiBaseUrl('https://rag-api.up.railway.app///')).toBe(
      'https://rag-api.up.railway.app'
    );

    const prodClient = new ApiClient('  https://rag-api.up.railway.app/  ');
    fetchMock.mockResolvedValueOnce(jsonResponse({ status: 'ok' }));

    await expect(prodClient.getHealth()).resolves.toEqual({ status: 'ok' });
    expect(fetchMock).toHaveBeenCalledWith(
      'https://rag-api.up.railway.app/health',
      expect.objectContaining({ method: 'GET' })
    );
  });
});

describe('findCitationForMarker', () => {
  it('matches citations strictly by citation_id without falling back to wrong positions', () => {
    const sparseCitations: Citation[] = [
      {
        citation_id: 2,
        file_path: 'backend/app/main.py',
        start_line: 10,
        end_line: 25,
        symbol_name: 'create_app',
        symbol_type: 'function',
        chunk_id: 'c2',
        snippet: 'def create_app(): pass',
      },
      {
        citation_id: 1,
        file_path: 'backend/requirements.txt',
        start_line: 1,
        end_line: 4,
        symbol_name: null,
        symbol_type: 'block',
        chunk_id: 'c1',
        snippet: 'fastapi==0.165.0',
      },
    ];

    const c1 = findCitationForMarker(1, sparseCitations);
    expect(c1?.file_path).toBe('backend/requirements.txt');
    expect(c1?.start_line).toBe(1);
    expect(c1?.end_line).toBe(4);

    const c2 = findCitationForMarker(2, sparseCitations);
    expect(c2?.file_path).toBe('backend/app/main.py');
    expect(c2?.start_line).toBe(10);
    expect(c2?.end_line).toBe(25);

    expect(findCitationForMarker(3, sparseCitations)).toBeUndefined();
  });
});

describe('ApiClient local folder upload', () => {
  it('submits FormData with relative_paths and folder_name without forcing JSON Content-Type', async () => {
    fetchMock.mockResolvedValueOnce(
      jsonResponse({
        repo_id: 'ab12cd34ef56',
        repo_url: 'local://my-app',
        status: 'queued',
        ingestion_status: 'queued',
        indexing_status: 'pending',
      })
    );

    const pyFile = new File(['def hello():\n    return 1\n'], 'utils.py', {
      type: 'text/x-python',
    });
    const mdFile = new File(['# App\n'], 'README.md', {
      type: 'text/markdown',
    });

    const summary = await apiClient.ingestLocalFolder(
      [
        { file: pyFile, relativePath: 'src/utils.py' },
        { file: mdFile, relativePath: 'README.md' },
      ],
      'my-app'
    );

    expect(summary.repo_id).toBe('ab12cd34ef56');
    expect(summary.repo_url).toBe('local://my-app');

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe('/api/ingest/upload');
    expect(init?.method).toBe('POST');
    expect(init?.body).toBeInstanceOf(FormData);

    const headers = init?.headers as Record<string, string> | undefined;
    expect(headers?.['Content-Type']).toBeUndefined();

    const body = init?.body as FormData;
    expect(body.get('folder_name')).toBe('my-app');
    expect(body.getAll('relative_paths')).toEqual(['src/utils.py', 'README.md']);
    expect(body.getAll('files')).toHaveLength(2);
  });
});

describe('prepareSelectedFolderFiles and formatFileSize', () => {
  it('strips only the browser wrapper folder while keeping nested hierarchy and filtering junk files', () => {
    const makeBrowserFile = (content: string, name: string, webkitRelativePath: string) => {
      const f = new File([content], name, { type: 'text/plain' });
      Object.defineProperty(f, 'webkitRelativePath', {
        value: webkitRelativePath,
        configurable: true,
      });
      return f;
    };

    const selected = prepareSelectedFolderFiles([
      makeBrowserFile('def f(): pass', 'utils.py', 'MyProject/src/utils.py'),
      makeBrowserFile('import app', 'main.py', 'MyProject/backend/app/main.py'),
      makeBrowserFile('# Title', 'README.md', 'MyProject/README.md'),
      makeBrowserFile('SECRET=1', '.env', 'MyProject/.env'),
      makeBrowserFile('[core]', 'config', 'MyProject/.git/config'),
      makeBrowserFile('export const x = 1;', 'index.js', 'MyProject/node_modules/pkg/index.js'),
      makeBrowserFile('zipbytes', 'bundle.zip', 'MyProject/bundle.zip'),
      makeBrowserFile('lnkbytes', 'app.lnk', 'MyProject/app.lnk'),
    ]);

    expect(selected.folderName).toBe('MyProject');
    expect(selected.rawFileCount).toBe(8);
    expect(selected.skippedCount).toBe(5);
    expect(selected.items.map((item) => item.relativePath)).toEqual([
      'src/utils.py',
      'backend/app/main.py',
      'README.md',
    ]);
    expect(selected.totalBytes).toBe('def f(): pass'.length + 'import app'.length + '# Title'.length);
  });

  it('preserves relative paths when files do not share a single browser root wrapper', () => {
    const f1 = new File(['x = 1'], 'a.py', { type: 'text/x-python' });
    Object.defineProperty(f1, 'webkitRelativePath', { value: 'src/a.py', configurable: true });
    const f2 = new File(['# doc'], 'README.md', { type: 'text/markdown' });
    Object.defineProperty(f2, 'webkitRelativePath', { value: 'docs/README.md', configurable: true });

    const selected = prepareSelectedFolderFiles([f1, f2]);
    expect(selected.folderName).toBe('local-folder');
    expect(selected.items.map((item) => item.relativePath)).toEqual(['src/a.py', 'docs/README.md']);
  });

  it('formats byte sizes across B, KB, and MB thresholds', () => {
    expect(formatFileSize(0)).toBe('0 B');
    expect(formatFileSize(512)).toBe('512 B');
    expect(formatFileSize(2048)).toBe('2.0 KB');
    expect(formatFileSize(1_572_864)).toBe('1.50 MB');
  });

  it('partitions large uploads cleanly by both file count and byte budget', () => {
    const items = [
      { file: new File([new Uint8Array(600)], 'a.py'), relativePath: 'a.py' },
      { file: new File([new Uint8Array(600)], 'b.py'), relativePath: 'b.py' },
      { file: new File([new Uint8Array(600)], 'c.py'), relativePath: 'c.py' },
      { file: new File([new Uint8Array(600)], 'd.py'), relativePath: 'd.py' },
    ];
    const byCount = partitionUploadBatches(items, 2, 100_000);
    expect(byCount).toHaveLength(2);
    expect(byCount.map((b) => b.length)).toEqual([2, 2]);

    const byBytes = partitionUploadBatches(items, 10, 1200);
    expect(byBytes).toHaveLength(2);
    expect(byBytes.map((b) => b.length)).toEqual([2, 2]);
  });
});

describe('Resumable upload sessions, dynamic chat, cancellation, and overview API', () => {
  it('executes createUploadSession, uploadFolderBatch, finalizeUploadSession, and surfaces batch errors', async () => {
    fetchMock
      .mockResolvedValueOnce(
        jsonResponse({
          session_id: 'sess999',
          folder_name: 'HugeRepo',
          status: 'open',
          expected_total_files: 2,
          expected_total_bytes: 20,
          uploaded_files_count: 0,
          staged_files_count: 0,
          ignored_files_count: 0,
          uploaded_bytes: 0,
          completed_batches: [],
          max_batch_files: 100,
          max_batch_bytes: 26214400,
          max_total_files: 20000,
          max_total_bytes: 536870912,
          created_at: '2026-01-01T00:00:00Z',
          expires_at: '2026-01-01T01:00:00Z',
        })
      )
      .mockResolvedValueOnce(
        jsonResponse({
          session_id: 'sess999',
          batch_index: 0,
          batch_files_received: 2,
          batch_files_staged: 2,
          batch_files_ignored: 0,
          batch_bytes_received: 20,
          uploaded_files_count: 2,
          staged_files_count: 2,
          ignored_files_count: 0,
          uploaded_bytes: 20,
          already_committed: false,
        })
      )
      .mockResolvedValueOnce(
        jsonResponse({
          repo_id: 'final123456',
          repo_url: 'local://HugeRepo',
          status: 'queued',
          ingestion_status: 'queued',
          indexing_status: 'pending',
        })
      );

    const session = await apiClient.createUploadSession({
      folder_name: 'HugeRepo',
      total_files: 2,
      total_bytes: 20,
    });
    expect(session.session_id).toBe('sess999');

    const batchRes = await apiClient.uploadFolderBatch('sess999', 0, [
      { file: new File(['print(1)'], 'a.py'), relativePath: 'src/a.py' },
      { file: new File(['# hi'], 'README.md'), relativePath: 'README.md' },
    ]);
    expect(batchRes.batch_files_staged).toBe(2);
    const batchBody = fetchMock.mock.calls[1][1]?.body as FormData;
    expect(batchBody.get('session_id')).toBe('sess999');
    expect(batchBody.get('batch_index')).toBe('0');
    expect(batchBody.getAll('relative_paths')).toEqual(['src/a.py', 'README.md']);

    const fin = await apiClient.finalizeUploadSession('sess999');
    expect(fin.repo_id).toBe('final123456');

    fetchMock.mockResolvedValueOnce(
      jsonResponse({ detail: 'Batch size exceeds per-batch limit.' }, 400)
    );
    await expect(
      apiClient.uploadFolderBatch('sess999', 1, [
        { file: new File(['big'], 'big.py'), relativePath: 'big.py' },
      ])
    ).rejects.toMatchObject({ statusCode: 400, detail: 'Batch size exceeds per-batch limit.' });
  });

  it('omits top_k for dynamic chat context when undefined and calls overview/cancel endpoints', async () => {
    fetchMock.mockResolvedValueOnce(
      jsonResponse({
        answer: 'Overview summary [Source 1]',
        citations: [],
        retrieved_chunks_count: 18,
        distinct_files_count: 6,
        evidence_scope: 'project_level',
        query_intent: 'architecture',
        retrieval_passes: 2,
        repo_id: 'r1',
      })
    );
    const chatRes = await apiClient.sendChatMessage('r1', 'Explain the architecture', undefined, 'hybrid');
    expect(chatRes.distinct_files_count).toBe(6);
    expect(chatRes.evidence_scope).toBe('project_level');
    expect(JSON.parse(fetchMock.mock.calls[0][1]?.body as string)).toEqual({
      repo_id: 'r1',
      question: 'Explain the architecture',
      search_mode: 'hybrid',
    });

    fetchMock.mockResolvedValueOnce(jsonResponse({ cancelled: true }));
    await expect(apiClient.cancelUploadSession('s1')).resolves.toEqual({ cancelled: true });

    fetchMock.mockResolvedValueOnce(jsonResponse({ cancelled: true }));
    await expect(apiClient.cancelIngestion('r1')).resolves.toEqual({ cancelled: true });

    fetchMock.mockResolvedValueOnce(
      jsonResponse({
        repository_id: 'r1',
        summarization_mode: 'hierarchical_structural',
        project_purpose: 'Test app',
        architecture_overview: 'Modular app',
        inventory: { total_eligible_files: 4 },
      })
    );
    const overview = await apiClient.getProjectOverview('r1', true);
    expect(overview.repository_id).toBe('r1');
    expect(fetchMock.mock.calls[3][0]).toBe('/api/repos/r1/overview?refresh=true');
  });
});

describe('ApiClient authentication and session handling', () => {
  it('calls signup, login, getMe, forgotPassword, and resetPassword endpoints', async () => {
    const client = new ApiClient('');
    const authPayload = {
      access_token: 'jwt.token.value',
      token_type: 'bearer',
      expires_in: 3600,
      user: {
        id: 'u1',
        email: 'alice@example.com',
        full_name: 'Alice Dev',
        bio: '',
        is_active: true,
        created_at: '2026-12-27T00:00:00Z',
        updated_at: '2026-12-27T00:00:00Z',
      },
    };

    fetchMock
      .mockResolvedValueOnce(jsonResponse(authPayload, 201))
      .mockResolvedValueOnce(jsonResponse(authPayload, 200))
      .mockResolvedValueOnce(jsonResponse(authPayload.user, 200))
      .mockResolvedValueOnce(jsonResponse({ message: 'Neutral confirmation' }, 200))
      .mockResolvedValueOnce(jsonResponse({ message: 'Reset done' }, 200));

    const signedUp = await client.signup({
      email: ' alice@example.com ',
      password: 'StrongPassword!123',
      full_name: ' Alice Dev ',
    });
    expect(signedUp.access_token).toBe('jwt.token.value');
    expect(fetchMock.mock.calls[0][0]).toBe('/api/auth/signup');

    const loggedIn = await client.login({
      email: 'alice@example.com',
      password: 'StrongPassword!123',
    });
    expect(loggedIn.user.id).toBe('u1');
    expect(fetchMock.mock.calls[1][0]).toBe('/api/auth/login');

    client.setAuthToken(loggedIn.access_token);
    const me = await client.getMe();
    expect(me.email).toBe('alice@example.com');
    const getMeHeaders = fetchMock.mock.calls[2][1]?.headers as Record<string, string>;
    expect(getMeHeaders.Authorization).toBe('Bearer jwt.token.value');

    await client.forgotPassword({ email: 'alice@example.com' });
    const forgotHeaders = fetchMock.mock.calls[3][1]?.headers as Record<string, string>;
    expect(forgotHeaders.Authorization).toBeUndefined();

    await client.resetPassword({ token: 'reset-tok-123', new_password: 'NewPassword!456' });
    expect(fetchMock.mock.calls[4][0]).toBe('/api/auth/reset-password');
  });

  it('preserves explicit operator X-API-Key / Authorization headers and isolates 401 handling', async () => {
    const client = new ApiClient('');
    const onUnauthorized = vi.fn();
    client.setUnauthorizedHandler(onUnauthorized);
    client.setAuthToken('user.jwt.token');

    // Operator token rejected without user logout when backend demands X-API-Key
    fetchMock.mockResolvedValueOnce(
      jsonResponse(
        { detail: 'Authentication required. Provide a valid X-API-Key or Bearer token.' },
        401
      )
    );
    await expect(client.getEvalMetrics()).rejects.toMatchObject({ statusCode: 401 });
    expect(onUnauthorized).not.toHaveBeenCalled();

    // User JWT expiry triggers unauthorized handler cleanly
    fetchMock.mockResolvedValueOnce(jsonResponse({ detail: 'Access token has expired.' }, 401));
    await expect(client.getMe()).rejects.toMatchObject({ statusCode: 401 });
    expect(onUnauthorized).toHaveBeenCalledTimes(1);

    // Explicit Authorization header is never overwritten by stored user JWT
    fetchMock.mockResolvedValueOnce(jsonResponse({ total_queries: 0 }));
    await (client as unknown as {
      request: (endpoint: string, options: RequestInit) => Promise<unknown>;
    }).request('/api/eval/metrics', {
      method: 'GET',
      headers: {
        'X-API-Key': 'operator-key',
        Authorization: 'Bearer operator-override',
      },
    });
    const customHeaders = fetchMock.mock.calls[2][1]?.headers as Record<string, string>;
    expect(customHeaders['X-API-Key']).toBe('operator-key');
    expect(customHeaders.Authorization).toBe('Bearer operator-override');
  });
});

describe('Auth route URL parsing, validation, and token storage', () => {
  it('parses reset-password and mode query parameters safely', () => {
    expect(parseAuthRouteFromUrl('?mode=reset-password&token=abc123token', '/')).toEqual({
      mode: 'reset-password',
      token: 'abc123token',
    });
    expect(parseAuthRouteFromUrl('?token=direct_tok', '/reset-password')).toEqual({
      mode: 'reset-password',
      token: 'direct_tok',
    });
    expect(parseAuthRouteFromUrl('?mode=signup', '/')).toEqual({
      mode: 'signup',
      token: '',
    });
    expect(parseAuthRouteFromUrl('?mode=unknown', '/dashboard')).toEqual({
      mode: null,
      token: '',
    });
  });

  it('validates email format and password rules cleanly', () => {
    expect(validateEmailAddress('')).toBeTruthy();
    expect(validateEmailAddress('bad-email')).toBeTruthy();
    expect(validateEmailAddress('dev@example.com')).toBeNull();

    expect(validatePasswordValue('   ')).toBeTruthy();
    expect(validatePasswordValue('short')).toBeTruthy();
    expect(validatePasswordValue('StrongPass!123')).toBeNull();
  });

  it('reads, writes, and clears auth token in localStorage', () => {
    const store = new Map<string, string>();
    vi.stubGlobal('window', {
      localStorage: {
        getItem: (k: string) => store.get(k) ?? null,
        setItem: (k: string, v: string) => {
          store.set(k, v);
        },
        removeItem: (k: string) => {
          store.delete(k);
        },
      },
    });

    expect(readStoredAuthToken()).toBeNull();
    writeStoredAuthToken('  jwt.abc.def  ');
    expect(store.get(AUTH_TOKEN_STORAGE_KEY)).toBe('jwt.abc.def');
    expect(readStoredAuthToken()).toBe('jwt.abc.def');
    writeStoredAuthToken(null);
    expect(readStoredAuthToken()).toBeNull();
  });

  it('calls POST /api/repos/{repo_id}/claim with trimmed repo ID and metadata', async () => {
    const client = new ApiClient();
    client.setAuthToken('jwt-claim-token');
    fetchMock.mockResolvedValueOnce(
      jsonResponse({
        repo_id: 'legacy_01',
        repo_url: 'legacy://legacy_01',
        source_mode: 'legacy',
        display_name: 'Legacy Repo',
        files_processed: 5,
        total_chunks: 12,
        indexed_chunks: 12,
        language_counts: { Python: 5 },
        indexing_status: 'completed',
        claimed_at: '2026-12-28T00:00:00Z',
      })
    );

    const res = await client.claimLegacyRepository(' legacy_01 ', {
      display_name: 'Legacy Repo',
    });
    expect(res.repo_id).toBe('legacy_01');
    expect(fetchMock).toHaveBeenCalledWith(
      '/api/repos/legacy_01/claim',
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({ display_name: 'Legacy Repo', repo_url: null }),
      })
    );
  });

  it('clears persisted active ingestion state on logout and prevents cross-user restoration', () => {
    const localMap = new Map<string, string>();
    const sessionMap = new Map<string, string>();
    vi.stubGlobal('window', {
      localStorage: {
        getItem: (k: string) => localMap.get(k) ?? null,
        setItem: (k: string, v: string) => {
          localMap.set(k, v);
        },
        removeItem: (k: string) => {
          localMap.delete(k);
        },
      },
      sessionStorage: {
        getItem: (k: string) => sessionMap.get(k) ?? null,
        setItem: (k: string, v: string) => {
          sessionMap.set(k, v);
        },
        removeItem: (k: string) => {
          sessionMap.delete(k);
        },
      },
    });

    // User A starts an ingestion -> saved with user_id = 'user_alice'
    savePersistedIngestionJob({
      repo_id: 'repo_alice_1',
      repo_url: 'https://github.com/org/alice.git',
      user_id: 'user_alice',
    });
    expect(readPersistedIngestionJob('user_alice')).toEqual({
      repo_id: 'repo_alice_1',
      repo_url: 'https://github.com/org/alice.git',
      user_id: 'user_alice',
    });

    // User B cannot restore User A's job even if logout was bypassed; mismatched entry is purged
    expect(readPersistedIngestionJob('user_bob')).toBeNull();
    expect(sessionMap.has(ACTIVE_INGEST_STORAGE_KEY)).toBe(false);

    // Legacy untagged entry without user_id is also rejected & removed when expectedUserId is set
    savePersistedIngestionJob({
      repo_id: 'repo_legacy_unowned',
      repo_url: 'https://github.com/org/unowned.git',
    });
    expect(readPersistedIngestionJob('user_bob')).toBeNull();
    expect(sessionMap.has(ACTIVE_INGEST_STORAGE_KEY)).toBe(false);

    // clearIncompatibleActiveIngestion also purges foreign entries on login switch
    savePersistedIngestionJob({
      repo_id: 'repo_alice_2',
      repo_url: 'https://github.com/org/alice2.git',
      user_id: 'user_alice',
    });
    clearIncompatibleActiveIngestion('user_bob');
    expect(sessionMap.has(ACTIVE_INGEST_STORAGE_KEY)).toBe(false);

    // Logout removes persisted active ingestion state cleanly
    savePersistedIngestionJob({
      repo_id: 'repo_bob_1',
      repo_url: 'https://github.com/org/bob.git',
      user_id: 'user_bob',
    });
    clearPersistedIngestionJob();
    expect(sessionMap.has(ACTIVE_INGEST_STORAGE_KEY)).toBe(false);
    clearStoredActiveIngestion();
    expect(readPersistedIngestionJob('user_bob')).toBeNull();
  });

  it('invalidates active auth & ingestion sessions when password reset completes', async () => {
    const localMap = new Map<string, string>([[AUTH_TOKEN_STORAGE_KEY, 'old-jwt-token']]);
    const sessionMap = new Map<string, string>([
      [
        ACTIVE_INGEST_STORAGE_KEY,
        JSON.stringify({ repo_id: 'repo_a', repo_url: 'https://github.com/org/a.git', user_id: 'u1' }),
      ],
    ]);
    vi.stubGlobal('window', {
      localStorage: {
        getItem: (k: string) => localMap.get(k) ?? null,
        setItem: (k: string, v: string) => {
          localMap.set(k, v);
        },
        removeItem: (k: string) => {
          localMap.delete(k);
        },
      },
      sessionStorage: {
        getItem: (k: string) => sessionMap.get(k) ?? null,
        setItem: (k: string, v: string) => {
          sessionMap.set(k, v);
        },
        removeItem: (k: string) => {
          sessionMap.delete(k);
        },
      },
    });

    const resetCalls: Array<{ token: string; new_password: string }> = [];
    const notices: Array<string | undefined> = [];
    let urlCleared = false;
    let resetCompletedCount = 0;
    const modes: string[] = [];

    await executePasswordResetAndInvalidateSession({
      token: '  reset_tok_123  ',
      newPassword: 'BrandNewPassword!123',
      resetPasswordFn: async (payload) => {
        resetCalls.push(payload);
        return { message: 'Password reset done. Sign in with your new password.' };
      },
      invalidateSession: (notice) => {
        notices.push(notice);
        writeStoredAuthToken(null);
        clearStoredActiveIngestion();
      },
      clearUrlParams: () => {
        urlCleared = true;
      },
      onResetCompleted: () => {
        resetCompletedCount += 1;
      },
      onModeChange: (nextMode) => {
        modes.push(nextMode);
      },
    });

    expect(resetCalls).toEqual([{ token: 'reset_tok_123', new_password: 'BrandNewPassword!123' }]);
    expect(urlCleared).toBe(true);
    expect(notices).toEqual(['Password reset done. Sign in with your new password.']);
    expect(resetCompletedCount).toBe(1);
    expect(modes).toEqual(['login']);
    expect(localMap.has(AUTH_TOKEN_STORAGE_KEY)).toBe(false);
    expect(sessionMap.has(ACTIVE_INGEST_STORAGE_KEY)).toBe(false);
  });
});

describe('Saved Projects & Persistent Chat History (Phase 3)', () => {
  it('calls saved projects CRUD endpoints accurately', async () => {
    const client = new ApiClient('');
    client.setAuthToken('jwt_phase3_tok');

    fetchMock.mockResolvedValueOnce(jsonResponse({ projects: [], total: 0 }));
    await expect(client.listSavedProjects()).resolves.toEqual({ projects: [], total: 0 });
    expect(fetchMock).toHaveBeenLastCalledWith(
      '/api/projects',
      expect.objectContaining({
        method: 'GET',
        headers: expect.objectContaining({ Authorization: 'Bearer jwt_phase3_tok' }),
      })
    );

    const projectPayload = {
      id: 'proj_1',
      repo_id: 'repo_demo',
      repo_url: 'https://github.com/org/demo.git',
      source_mode: 'github',
      display_name: 'org/demo',
      total_files_discovered: 12,
      supported_files: 10,
      ignored_files: 2,
      files_processed: 10,
      total_chunks: 24,
      indexed_chunks: 24,
      language_counts: { Python: 10 },
      indexing_status: 'completed',
      chat_sessions_count: 2,
      created_at: '2026-12-28T00:00:00+00:00',
      updated_at: '2026-12-28T00:05:00+00:00',
    };
    fetchMock.mockResolvedValueOnce(jsonResponse(projectPayload));
    await expect(client.getSavedProject(' repo_demo ')).resolves.toEqual(projectPayload);
    expect(fetchMock).toHaveBeenLastCalledWith(
      '/api/projects/repo_demo',
      expect.objectContaining({ method: 'GET' })
    );

    const deletePayload = {
      deleted: true,
      repo_id: 'repo_demo',
      deleted_vectors: 24,
      deleted_chat_sessions: 2,
      message: "Project 'repo_demo' deleted cleanly.",
    };
    fetchMock.mockResolvedValueOnce(jsonResponse(deletePayload));
    await expect(client.deleteSavedProject('repo_demo')).resolves.toEqual(deletePayload);
    expect(fetchMock).toHaveBeenLastCalledWith(
      '/api/projects/repo_demo',
      expect.objectContaining({ method: 'DELETE' })
    );
  });

  it('calls chat session CRUD endpoints and passes optional session_id on sendChatMessage', async () => {
    const client = new ApiClient('');
    client.setAuthToken('jwt_chat_tok');

    fetchMock.mockResolvedValueOnce(jsonResponse({ sessions: [], total: 0 }));
    await client.listChatSessions('repo_1');
    expect(fetchMock).toHaveBeenLastCalledWith(
      '/api/repos/repo_1/chat/sessions',
      expect.objectContaining({ method: 'GET' })
    );

    fetchMock.mockResolvedValueOnce(
      jsonResponse({
        id: 'sess_1',
        repo_id: 'repo_1',
        title: 'Routing review',
        message_count: 0,
        last_message_preview: null,
        created_at: '2026-12-28T00:00:00Z',
        updated_at: '2026-12-28T00:00:00Z',
      })
    );
    await client.createChatSession('repo_1', '  Routing review  ');
    expect(fetchMock).toHaveBeenLastCalledWith(
      '/api/repos/repo_1/chat/sessions',
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({ title: 'Routing review' }),
      })
    );

    fetchMock.mockResolvedValueOnce(
      jsonResponse({
        answer: 'Routed via main.py',
        citations: [],
        retrieved_chunks_count: 1,
        repo_id: 'repo_1',
        session_id: 'sess_1',
      })
    );
    const chatRes = await client.sendChatMessage('repo_1', 'Where are routes?', 10, 'hybrid', ' sess_1 ');
    expect(chatRes.session_id).toBe('sess_1');
    expect(fetchMock).toHaveBeenLastCalledWith(
      '/api/chat',
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({
          repo_id: 'repo_1',
          question: 'Where are routes?',
          top_k: 10,
          search_mode: 'hybrid',
          session_id: 'sess_1',
        }),
      })
    );

    fetchMock.mockResolvedValueOnce(jsonResponse({ session: { id: 'sess_1' }, messages: [] }));
    await client.getChatSession('sess_1');
    expect(fetchMock).toHaveBeenLastCalledWith(
      '/api/chat/sessions/sess_1',
      expect.objectContaining({ method: 'GET' })
    );

    fetchMock.mockResolvedValueOnce(jsonResponse({ id: 'sess_1', title: 'Updated' }));
    await client.renameChatSession('sess_1', '  Updated  ');
    expect(fetchMock).toHaveBeenLastCalledWith(
      '/api/chat/sessions/sess_1',
      expect.objectContaining({
        method: 'PATCH',
        body: JSON.stringify({ title: 'Updated' }),
      })
    );

    fetchMock.mockResolvedValueOnce(jsonResponse({ deleted: true, session_id: 'sess_1' }));
    await client.deleteChatSession('sess_1');
    expect(fetchMock).toHaveBeenLastCalledWith(
      '/api/chat/sessions/sess_1',
      expect.objectContaining({ method: 'DELETE' })
    );
  });

  it('maps SavedProject and ChatSessionMessage records into active workspace structures', () => {
    const saved: SavedProject = {
      id: 'id_1',
      repo_id: 'repo_map_1',
      repo_url: 'https://github.com/acme/code-rag.git',
      source_mode: 'github',
      display_name: '',
      total_files_discovered: 20,
      supported_files: 15,
      ignored_files: 5,
      files_processed: 15,
      total_chunks: 40,
      indexed_chunks: 40,
      language_counts: { Python: 10, TypeScript: 5 },
      indexing_status: 'completed',
      chat_sessions_count: 3,
      created_at: '2026-12-28T01:00:00Z',
      updated_at: '2026-12-28T02:00:00Z',
    };

    const summary = savedProjectToIngestionSummary(saved);
    expect(summary.repo_id).toBe('repo_map_1');
    expect(summary.indexing_status).toBe('completed');
    expect(summary.indexed_chunks).toBe(40);
    expect(summary.language_counts).toEqual({ Python: 10, TypeScript: 5 });
    expect(formatSavedProjectLabel(saved)).toBe('acme/code-rag');

    const restoredMsg = chatSessionMessageToChatMessage({
      id: 'msg_99',
      session_id: 'sess_1',
      role: 'assistant',
      content: 'Auth logic lives in [Source 1].',
      citations: [
        {
          citation_id: 1,
          file_path: 'backend/app/services/auth.py',
          start_line: 1,
          end_line: 20,
          symbol_name: 'get_current_user',
          symbol_type: 'function',
          chunk_id: 'c1',
          snippet: 'def get_current_user(): ...',
        },
      ],
      search_mode: 'hybrid',
      retrieved_chunks_count: 3,
      distinct_files_count: 2,
      retrieval_passes: 2,
      evidence_scope: 'partial',
      query_intent: 'auth',
      is_error: false,
      created_at: '2026-12-28T02:15:00Z',
    });

    expect(restoredMsg.id).toBe('msg_99');
    expect(restoredMsg.citations).toHaveLength(1);
    expect(restoredMsg.retrievedCount).toBe(3);
    expect(restoredMsg.distinctFilesCount).toBe(2);
    expect(restoredMsg.retrievalPasses).toBe(2);
    expect(restoredMsg.evidenceScope).toBe('partial');
    expect(restoredMsg.queryIntent).toBe('auth');
    expect(restoredMsg.searchMode).toBe('hybrid');
  });
});

describe('Upload Cancellation Race & Explorer Section Navigation Regression Tests', () => {
  it('propagates AbortError via AbortSignal instead of wrapping as network error in ApiClient', async () => {
    const client = new ApiClient('');
    client.setAuthToken('jwt_abort_test');
    const controller = new AbortController();

    fetchMock.mockImplementationOnce((_input, init) => {
      return new Promise<Response>((_resolve, reject) => {
        expect(init?.signal).toBe(controller.signal);
        controller.signal.addEventListener(
          'abort',
          () => {
            const err = new Error('The user aborted a request.');
            err.name = 'AbortError';
            reject(err);
          },
          { once: true }
        );
      });
    });

    const uploadPromise = client.ingestLocalFolder(
      [{ file: new File(['print(1)'], 'app.py'), relativePath: 'app.py' }],
      'demo-app',
      controller.signal
    );
    controller.abort();

    try {
      await uploadPromise;
      expect.unreachable('Expected aborted upload promise to reject');
    } catch (err) {
      expect(isAbortError(err)).toBe(true);
    }
  });

  it('aborts single-request local folder upload and cancels allocated repo_id without polling or persisting', async () => {
    const controller = new AbortController();
    let cancelRequested = false;
    let resolveUpload!: (summary: any) => void;

    const cancelledRepos: string[] = [];
    const trackedJobs: string[] = [];
    const syncedRepos: string[] = [];
    const polledRepos: string[] = [];

    const runPromise = executeLocalFolderUpload({
      folderName: 'small-proj',
      items: [{ file: new File(['x = 1'], 'main.py'), relativePath: 'main.py' }],
      totalBytes: 5,
      existingResumeState: null,
      signal: controller.signal,
      isCancelled: () => cancelRequested,
      ingestLocalFolder: (_items, _folderName, sig) => {
        expect(sig).toBe(controller.signal);
        return new Promise((resolve) => {
          resolveUpload = resolve;
        });
      },
      createUploadSession: vi.fn(),
      uploadBatchWithRetry: vi.fn(),
      finalizeUploadSession: vi.fn(),
      cancelUploadSession: vi.fn(async () => ({ cancelled: true })),
      cancelIngestion: async (repoId) => {
        cancelledRepos.push(repoId);
        return { cancelled: true };
      },
      onResumeStateChange: vi.fn(),
      onHasResumableChange: vi.fn(),
      onBatchProgress: vi.fn(),
      onUploadingDone: vi.fn(),
      onTrackJob: (repoId) => trackedJobs.push(repoId),
      onSyncCompleted: (summary) => syncedRepos.push(summary.repo_id),
      onStartPolling: async (repoId) => {
        polledRepos.push(repoId);
      },
    });

    // User clicks Cancel while POST /api/ingest/upload is still awaiting response
    cancelRequested = true;
    controller.abort();

    // Server had just finished allocating repo_id before abort took effect
    resolveUpload({
      repo_id: 'repo_single_race',
      repo_url: 'local://small-proj',
      total_files_discovered: 1,
      supported_files: 1,
      ignored_files: 0,
      files_processed: 1,
      language_counts: { Python: 1 },
      status: 'queued',
      ingestion_status: 'queued',
      indexing_status: 'pending',
      total_chunks: 0,
      indexed_chunks: 0,
    });

    const outcome = await runPromise;
    expect(outcome).toBe('cancelled');
    expect(cancelledRepos).toEqual(['repo_single_race']);
    expect(trackedJobs).toEqual([]);
    expect(syncedRepos).toEqual([]);
    expect(polledRepos).toEqual([]);
  });

  it('aborts and prevents polling when user clicks Cancel while batch finalization is awaiting response', async () => {
    const controller = new AbortController();
    let cancelRequested = false;
    let resolveFinalize!: (summary: any) => void;

    const cancelledRepos: string[] = [];
    const cancelledSessions: string[] = [];
    const trackedJobs: string[] = [];
    const polledRepos: string[] = [];

    const batchItem = { file: new File(['print(42)'], 'index.py'), relativePath: 'index.py' };
    const existingResume: ResumableUploadState = {
      sessionId: 'up_sess_batch_1',
      folderKey: 'large-proj:1:9',
      batches: [[batchItem]],
      nextBatchIndex: 1, // All batches already uploaded; entering finalizeUploadSession directly
      uploadedFiles: 1,
      uploadedBytes: 9,
      totalFiles: 1,
      totalBytes: 9,
    };

    const runPromise = executeLocalFolderUpload({
      folderName: 'large-proj',
      items: [batchItem],
      totalBytes: 9,
      existingResumeState: existingResume,
      signal: controller.signal,
      isCancelled: () => cancelRequested,
      ingestLocalFolder: vi.fn(),
      createUploadSession: vi.fn(),
      uploadBatchWithRetry: vi.fn(),
      finalizeUploadSession: (sessionId, sig) => {
        expect(sessionId).toBe('up_sess_batch_1');
        expect(sig).toBe(controller.signal);
        return new Promise((resolve) => {
          resolveFinalize = resolve;
        });
      },
      cancelUploadSession: async (sessionId) => {
        cancelledSessions.push(sessionId);
        return { cancelled: true };
      },
      cancelIngestion: async (repoId) => {
        cancelledRepos.push(repoId);
        return { cancelled: true };
      },
      onResumeStateChange: vi.fn(),
      onHasResumableChange: vi.fn(),
      onBatchProgress: vi.fn(),
      onUploadingDone: vi.fn(),
      onTrackJob: (repoId) => trackedJobs.push(repoId),
      onSyncCompleted: vi.fn(),
      onStartPolling: async (repoId) => {
        polledRepos.push(repoId);
      },
    });

    // User clicks Cancel while POST /api/ingest/upload/finalize is still in flight
    cancelRequested = true;
    controller.abort();

    // Server finalization response resolves with an allocated repo_id
    resolveFinalize({
      repo_id: 'repo_batch_race',
      repo_url: 'local://large-proj',
      total_files_discovered: 1,
      supported_files: 1,
      ignored_files: 0,
      files_processed: 1,
      language_counts: { Python: 1 },
      status: 'queued',
      ingestion_status: 'queued',
      indexing_status: 'pending',
      total_chunks: 0,
      indexed_chunks: 0,
    });

    const outcome = await runPromise;
    expect(outcome).toBe('cancelled');
    expect(cancelledRepos).toEqual(['repo_batch_race']);
    expect(trackedJobs).toEqual([]);
    expect(polledRepos).toEqual([]);
    expect(cancelledSessions).toEqual([]);
  });

  it('never starts polling or saves job when handleScheduledIngestionOutcome sees cancellation', async () => {
    const cancelledRepos: string[] = [];
    const trackedJobs: string[] = [];
    const polledRepos: string[] = [];

    const outcome = await handleScheduledIngestionOutcome({
      scheduled: {
        repo_id: 'repo_never_poll',
        repo_url: 'https://github.com/org/repo.git',
        total_files_discovered: 0,
        supported_files: 0,
        ignored_files: 0,
        files_processed: 0,
        language_counts: {},
        status: 'queued',
        ingestion_status: 'queued',
        indexing_status: 'pending',
        total_chunks: 0,
        indexed_chunks: 0,
      },
      fallbackRepoUrl: 'https://github.com/org/repo.git',
      isCancelled: () => true,
      cancelIngestion: async (repoId) => {
        cancelledRepos.push(repoId);
      },
      onTrackJob: (repoId) => trackedJobs.push(repoId),
      onSyncCompleted: vi.fn(),
      onStartPolling: async (repoId) => {
        polledRepos.push(repoId);
      },
    });

    expect(outcome).toBe('cancelled');
    expect(cancelledRepos).toEqual(['repo_never_poll']);
    expect(trackedJobs).toEqual([]);
    expect(polledRepos).toEqual([]);
  });

  it('maps sidebar intelligence items and scrolls all ExplorerView target sections cleanly', () => {
    expect(mapNavToExplorerFocusSection('explorer')).toBe('explorer');
    expect(mapNavToExplorerFocusSection('graph')).toBe('graph');
    expect(mapNavToExplorerFocusSection('impact')).toBe('impact');
    expect(mapNavToExplorerFocusSection('review')).toBe('review');

    // Dedicated section links must not jump back to top of window before section scroll
    expect(shouldScrollToPageTopOnNav('graph')).toBe(false);
    expect(shouldScrollToPageTopOnNav('impact')).toBe(false);
    expect(shouldScrollToPageTopOnNav('review')).toBe(false);
    expect(shouldScrollToPageTopOnNav('evaluation')).toBe(false);
    expect(shouldScrollToPageTopOnNav('explorer')).toBe(true);
    expect(shouldScrollToPageTopOnNav('dashboard')).toBe(true);

    const makeSectionSpy = () => ({ scrollIntoView: vi.fn() }) as unknown as HTMLElement & {
      scrollIntoView: ReturnType<typeof vi.fn>;
    };

    const sourceEl = makeSectionSpy();
    const graphEl = makeSectionSpy();
    const impactEl = makeSectionSpy();
    const reviewEl = makeSectionSpy();
    const refs = { source: sourceEl, graph: graphEl, impact: impactEl, review: reviewEl };

    const focusedGraph = scrollExplorerSectionIntoView('graph', refs);
    expect(focusedGraph).toBe(graphEl);
    expect(graphEl.scrollIntoView).toHaveBeenCalledWith({ behavior: 'smooth', block: 'start' });
    expect(impactEl.scrollIntoView).not.toHaveBeenCalled();
    expect(reviewEl.scrollIntoView).not.toHaveBeenCalled();

    const focusedImpact = scrollExplorerSectionIntoView('impact', refs);
    expect(focusedImpact).toBe(impactEl);
    expect(impactEl.scrollIntoView).toHaveBeenCalledWith({ behavior: 'smooth', block: 'start' });

    const focusedReview = scrollExplorerSectionIntoView('review', refs);
    expect(focusedReview).toBe(reviewEl);
    expect(reviewEl.scrollIntoView).toHaveBeenCalledWith({ behavior: 'smooth', block: 'start' });

    const focusedSource = scrollExplorerSectionIntoView('explorer', refs);
    expect(focusedSource).toBe(sourceEl);
    expect(sourceEl.scrollIntoView).toHaveBeenCalledWith({ behavior: 'smooth', block: 'start' });
  });

  it('prevents duplicate POST /cancel requests and triggers immediate status polling', async () => {
    let cancellingRepoId: string | null = null;
    let resolveCancel!: () => void;
    const cancelCalls: string[] = [];
    const pollCalls: string[] = [];
    const markedCancelling: string[] = [];
    const timerClears: number[] = [];

    const firstAttempt = cancelScheduledIngestionJob({
      repoId: 'repo_mid_embed',
      getCancellingRepoId: () => cancellingRepoId,
      setCancellingRepoId: (id) => {
        cancellingRepoId = id;
      },
      clearPollTimer: () => {
        timerClears.push(1);
      },
      onMarkCancelling: (id) => {
        markedCancelling.push(id);
      },
      cancelIngestion: (repoId) => {
        cancelCalls.push(repoId);
        return new Promise<void>((resolve) => {
          resolveCancel = resolve;
        });
      },
      pollStatus: async (repoId) => {
        pollCalls.push(repoId);
      },
    });

    // Repeated Cancel click while cancellation is already in progress must be a no-op
    const duplicateAttempt = await cancelScheduledIngestionJob({
      repoId: 'repo_mid_embed',
      getCancellingRepoId: () => cancellingRepoId,
      setCancellingRepoId: (id) => {
        cancellingRepoId = id;
      },
      clearPollTimer: () => {
        timerClears.push(2);
      },
      onMarkCancelling: (id) => {
        markedCancelling.push(id);
      },
      cancelIngestion: async (repoId) => {
        cancelCalls.push(repoId);
      },
      pollStatus: async (repoId) => {
        pollCalls.push(repoId);
      },
    });

    expect(duplicateAttempt).toBe(false);
    expect(cancelCalls).toEqual(['repo_mid_embed']);
    expect(markedCancelling).toEqual(['repo_mid_embed']);
    expect(pollCalls).toEqual([]);

    resolveCancel();
    const firstResult = await firstAttempt;
    expect(firstResult).toBe(true);
    expect(pollCalls).toEqual(['repo_mid_embed']);
    expect(timerClears.length).toBeGreaterThanOrEqual(2);
  });

  it('reconciles state via immediate poll when POST /cancel returns 404 or schedules quick poll if GET /status is in flight', async () => {
    let cancellingA: string | null = null;
    const pollCallsA: string[] = [];

    const okAfter404 = await cancelScheduledIngestionJob({
      repoId: 'repo_already_done',
      getCancellingRepoId: () => cancellingA,
      setCancellingRepoId: (id) => {
        cancellingA = id;
      },
      clearPollTimer: vi.fn(),
      onMarkCancelling: vi.fn(),
      cancelIngestion: async () => {
        throw new Error('HTTP 404: No active ingestion job found');
      },
      pollStatus: async (repoId) => {
        pollCallsA.push(repoId);
      },
    });

    expect(okAfter404).toBe(true);
    expect(pollCallsA).toEqual(['repo_already_done']);

    let cancellingB: string | null = null;
    const directPollsB: string[] = [];
    const quickPollsB: string[] = [];

    const scheduledQuick = await cancelScheduledIngestionJob({
      repoId: 'repo_poll_in_flight',
      getCancellingRepoId: () => cancellingB,
      setCancellingRepoId: (id) => {
        cancellingB = id;
      },
      clearPollTimer: vi.fn(),
      onMarkCancelling: vi.fn(),
      cancelIngestion: async () => ({ status: 'cancelled' }),
      pollStatus: async (repoId) => {
        directPollsB.push(repoId);
      },
      isPollingInFlight: () => true,
      onScheduleQuickPoll: (repoId) => {
        quickPollsB.push(repoId);
      },
    });

    expect(scheduledQuick).toBe(true);
    expect(directPollsB).toEqual([]);
    expect(quickPollsB).toEqual(['repo_poll_in_flight']);
  });

  it('surfaces backend HTTP 413 error details cleanly during runCodeReview', async () => {
    const client = new ApiClient('http://127.0.0.1:8001');
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({
          detail:
            'Code review prompt exceeded the AI provider payload or token limit. Try narrowing to a specific file.',
        }),
        {
          status: 413,
          headers: { 'Content-Type': 'application/json' },
        }
      )
    );
    vi.stubGlobal('fetch', fetchMock);

    try {
      await expect(
        client.runCodeReview({ repo_id: 'repo_87', max_findings: 10 })
      ).rejects.toMatchObject({
        name: 'ApiError',
        statusCode: 413,
        message:
          'Code review prompt exceeded the AI provider payload or token limit. Try narrowing to a specific file.',
      });
    } finally {
      vi.unstubAllGlobals();
    }
  });
});
