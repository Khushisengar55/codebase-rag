import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiClient, apiClient, normalizeApiBaseUrl } from './client';
import { findCitationForMarker } from '../components/MarkdownRenderer';
import { formatFileSize, partitionUploadBatches, prepareSelectedFolderFiles } from '../views/AnalyzerView';
import {
  parseAuthRouteFromUrl,
  validateEmailAddress,
  validatePasswordValue,
} from '../views/AuthView';
import {
  AUTH_TOKEN_STORAGE_KEY,
  readStoredAuthToken,
  writeStoredAuthToken,
} from '../context/AuthContext';
import type { Citation } from '../types';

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
});
