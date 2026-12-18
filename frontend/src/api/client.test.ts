import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiClient, apiClient, normalizeApiBaseUrl } from './client';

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
