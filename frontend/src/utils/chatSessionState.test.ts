import { describe, expect, it, vi } from 'vitest';
import { createAbortError } from '../api/client';
import type { ChatMessage, ChatResponse, Citation } from '../types';
import {
  cancelIsolatedChatRequest,
  dropKeysForRepo,
  dropSingleKey,
  executeIsolatedChatRequest,
  hasInFlightSessionForRepo,
  isSessionKeyForRepo,
  makeChatSessionKey,
  mergeRestoredSessionMessages,
  promoteDraftSessionMessages,
  type ChatCancelReason,
} from './chatSessionState';

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function makeCitation(filePath: string, symbol: string): Citation {
  return {
    citation_id: 1,
    file_path: filePath,
    start_line: 10,
    end_line: 25,
    symbol_name: symbol,
    symbol_type: 'function',
    chunk_id: `chunk-${symbol}`,
    snippet: `def ${symbol}(): pass`,
  };
}

function createHarness(initialSessionId: string | null = 'sess-a') {
  const repoId = 'repo-1';
  const activeSessionByRepo: Record<string, string | null> = { [repoId]: initialSessionId };
  let chatHistoryBySession: Record<string, ChatMessage[]> = {};
  const loadingBySession: Record<string, boolean> = {};
  const inFlightKeys = new Set<string>();
  const abortControllers = new Map<string, AbortController>();
  const cancelReasons = new WeakMap<AbortController, ChatCancelReason>();
  const sessionVersions = new Map<string, number>();
  const deletedRepos = new Set<string>();
  let mounted = true;
  let currentUserId: string | null = 'user-1';
  let seq = 1000;

  const isCurrentSessionLoading = (rid = repoId): boolean => {
    const key = makeChatSessionKey(rid, activeSessionByRepo[rid] ?? null);
    return Boolean(key && loadingBySession[key]);
  };

  const getCurrentMessages = (rid = repoId): ChatMessage[] => {
    const key = makeChatSessionKey(rid, activeSessionByRepo[rid] ?? null);
    return key ? chatHistoryBySession[key] || [] : [];
  };

  const send = (
    params: {
      repoId?: string;
      sessionId?: string | null;
      question: string;
      searchMode?: 'hybrid' | 'semantic';
      sendChatRequest: (args: {
        repoId: string;
        question: string;
        searchMode: 'hybrid' | 'semantic';
        sessionId?: string;
        signal: AbortSignal;
      }) => Promise<ChatResponse>;
      onRefreshSessions?: (rid: string) => void;
    }
  ) => {
    const rid = params.repoId ?? repoId;
    const sid = params.sessionId !== undefined ? params.sessionId : activeSessionByRepo[rid] ?? null;
    return executeIsolatedChatRequest({
      repoId: rid,
      sessionId: sid,
      question: params.question,
      searchMode: params.searchMode ?? 'hybrid',
      requestUserId: 'user-1',
      inFlightKeys,
      abortControllers,
      cancelReasons,
      sessionVersions,
      isMounted: () => mounted,
      getCurrentUserId: () => currentUserId,
      isRepoValid: (id) => !deletedRepos.has(id),
      getActiveSessionId: (id) => activeSessionByRepo[id] ?? null,
      setActiveSessionId: (id, nextSid) => {
        activeSessionByRepo[id] = nextSid;
      },
      setSessionLoading: (key, loading) => {
        loadingBySession[key] = loading;
      },
      updateSessionMessages: (key, updater) => {
        chatHistoryBySession = {
          ...chatHistoryBySession,
          [key]: updater(chatHistoryBySession[key] || []),
        };
      },
      moveDraftMessagesToSession: (draftKey, resolvedKey, pendingUserMsgId, finalizedUserMsg, botMsg) => {
        chatHistoryBySession = promoteDraftSessionMessages(
          chatHistoryBySession,
          draftKey,
          resolvedKey,
          pendingUserMsgId,
          finalizedUserMsg,
          botMsg
        );
      },
      sendChatRequest: params.sendChatRequest,
      onRefreshSessions: params.onRefreshSessions,
      now: () => {
        seq += 10;
        return seq;
      },
      formatTimestamp: () => '10:30 AM',
    });
  };

  return {
    repoId,
    activeSessionByRepo,
    getHistoryMap: () => chatHistoryBySession,
    setHistoryMap: (next: Record<string, ChatMessage[]>) => {
      chatHistoryBySession = next;
    },
    loadingBySession,
    inFlightKeys,
    abortControllers,
    cancelReasons,
    sessionVersions,
    deletedRepos,
    setMounted: (val: boolean) => {
      mounted = val;
    },
    setCurrentUserId: (uid: string | null) => {
      currentUserId = uid;
    },
    isCurrentSessionLoading,
    getCurrentMessages,
    send,
  };
}

describe('chatSessionState isolation', () => {
  it('builds collision-free composite keys and repo filters', () => {
    const kNew = makeChatSessionKey('repo-1', null);
    const kA = makeChatSessionKey('repo-1', 'sess-a');
    const kB = makeChatSessionKey('repo-1', 'sess-b');
    const kOtherRepo = makeChatSessionKey('repo-2', 'sess-a');

    expect(kNew).toBe('repo-1::__new__');
    expect(kA).toBe('repo-1::sess-a');
    expect(new Set([kNew, kA, kB, kOtherRepo]).size).toBe(4);

    const active = new Set([kA]);
    expect(hasInFlightSessionForRepo(active, 'repo-1')).toBe(true);
    expect(hasInFlightSessionForRepo(active, 'repo-2')).toBe(false);
    expect(isSessionKeyForRepo(kA, 'repo-1')).toBe(true);
    expect(isSessionKeyForRepo(kOtherRepo, 'repo-1')).toBe(false);

    const dropped = dropKeysForRepo({ [kA]: true, [kB]: false, [kOtherRepo]: true }, 'repo-1');
    expect(dropped).toEqual({ [kOtherRepo]: true });
    expect(dropSingleKey({ [kA]: 1, [kB]: 2 }, kA)).toEqual({ [kB]: 2 });
  });

  it('isolates loading indicator and response when switching from Session A to Session B and back', async () => {
    const h = createHarness('sess-a');
    const keyA = makeChatSessionKey('repo-1', 'sess-a');
    const keyB = makeChatSessionKey('repo-1', 'sess-b');
    const existingBMsg: ChatMessage = {
      id: 'b-0',
      role: 'assistant',
      content: 'Session B earlier answer',
      timestamp: '10:00 AM',
    };
    h.setHistoryMap({ [keyB]: [existingBMsg] });

    const reqA = deferred<ChatResponse>();
    const refreshSpy = vi.fn();

    const pA = h.send({
      question: 'How does auth work?',
      sendChatRequest: () => reqA.promise,
      onRefreshSessions: refreshSpy,
    });

    // Session A shows loading while request is active
    expect(h.loadingBySession[keyA]).toBe(true);
    expect(h.isCurrentSessionLoading()).toBe(true);
    expect(h.getCurrentMessages().map((m) => m.content)).toEqual(['How does auth work?']);

    // Switch to Session B before Session A finishes: Session B must NOT show loading
    h.activeSessionByRepo['repo-1'] = 'sess-b';
    expect(h.loadingBySession[keyB]).toBeFalsy();
    expect(h.isCurrentSessionLoading()).toBe(false);
    expect(h.getCurrentMessages()).toEqual([existingBMsg]);

    // Session A finishes while user is still viewing Session B
    const citA = makeCitation('app/auth.py', 'verify_jwt');
    reqA.resolve({
      answer: 'JWTs are verified via verify_jwt.',
      citations: [citA],
      retrieved_chunks_count: 2,
      repo_id: 'repo-1',
      session_id: 'sess-a',
    });
    await pA;

    // Session B stays untouched while Session A stores its response & citations and clears loading
    expect(h.activeSessionByRepo['repo-1']).toBe('sess-b');
    expect(h.getCurrentMessages()).toEqual([existingBMsg]);
    expect(h.loadingBySession[keyA]).toBe(false);
    expect(h.loadingBySession[keyB]).toBeFalsy();
    expect(h.inFlightKeys.size).toBe(0);
    expect(refreshSpy).toHaveBeenCalledWith('repo-1');

    // Switch back to Session A: completed message + citation are immediately present
    h.activeSessionByRepo['repo-1'] = 'sess-a';
    expect(h.isCurrentSessionLoading()).toBe(false);
    const msgsA = h.getCurrentMessages();
    expect(msgsA).toHaveLength(2);
    expect(msgsA[0].content).toBe('How does auth work?');
    expect(msgsA[1].content).toBe('JWTs are verified via verify_jwt.');
    expect(msgsA[1].citations).toEqual([citA]);
  });

  it('supports simultaneous independent requests across two sessions in the same repository', async () => {
    const h = createHarness('sess-a');
    const keyA = makeChatSessionKey('repo-1', 'sess-a');
    const keyB = makeChatSessionKey('repo-1', 'sess-b');
    const reqA = deferred<ChatResponse>();
    const reqB = deferred<ChatResponse>();
    const reqADup = vi.fn();

    const pA = h.send({
      question: 'Question A',
      sendChatRequest: () => reqA.promise,
    });

    // Duplicate concurrent submit inside Session A itself is blocked
    await h.send({
      question: 'Duplicate Question A',
      sendChatRequest: reqADup,
    });
    expect(reqADup).not.toHaveBeenCalled();

    // Switch to Session B and start simultaneous request B
    h.activeSessionByRepo['repo-1'] = 'sess-b';
    expect(h.isCurrentSessionLoading()).toBe(false);

    const pB = h.send({
      question: 'Question B',
      sendChatRequest: () => reqB.promise,
    });

    expect(h.loadingBySession[keyA]).toBe(true);
    expect(h.loadingBySession[keyB]).toBe(true);
    expect(h.isCurrentSessionLoading()).toBe(true);

    // Finish Session B first -> ONLY Session B clears loading
    reqB.resolve({
      answer: 'Answer B',
      citations: [makeCitation('app/b.py', 'fn_b')],
      retrieved_chunks_count: 1,
      repo_id: 'repo-1',
      session_id: 'sess-b',
    });
    await pB;

    expect(h.loadingBySession[keyB]).toBe(false);
    expect(h.isCurrentSessionLoading()).toBe(false);
    expect(h.loadingBySession[keyA]).toBe(true);
    expect(h.getHistoryMap()[keyB].map((m) => m.content)).toEqual(['Question B', 'Answer B']);
    expect(h.getHistoryMap()[keyA].map((m) => m.content)).toEqual(['Question A']);

    // Finish Session A second -> Session A gets Answer A without touching Session B
    reqA.resolve({
      answer: 'Answer A',
      citations: [makeCitation('app/a.py', 'fn_a')],
      retrieved_chunks_count: 1,
      repo_id: 'repo-1',
      session_id: 'sess-a',
    });
    await pA;

    expect(h.loadingBySession[keyA]).toBe(false);
    expect(h.getHistoryMap()[keyA].map((m) => m.content)).toEqual(['Question A', 'Answer A']);
    expect(h.getHistoryMap()[keyB].map((m) => m.content)).toEqual(['Question B', 'Answer B']);
  });

  it('cleans up loading state cleanly on error, explicit cancellation, and unmount without leaking across sessions', async () => {
    const h = createHarness('sess-a');
    const keyA = makeChatSessionKey('repo-1', 'sess-a');
    const keyB = makeChatSessionKey('repo-1', 'sess-b');

    // 1. Error in Session A while viewing Session B
    const reqErr = deferred<ChatResponse>();
    const pErr = h.send({
      question: 'Failing prompt',
      searchMode: 'semantic',
      sendChatRequest: () => reqErr.promise,
    });
    h.activeSessionByRepo['repo-1'] = 'sess-b';
    reqErr.reject(new Error('Provider timeout'));
    await pErr;

    expect(h.loadingBySession[keyA]).toBe(false);
    expect(h.inFlightKeys.has(keyA)).toBe(false);
    expect(h.getCurrentMessages()).toEqual([]);
    const historyA = h.getHistoryMap()[keyA];
    expect(historyA[1].isError).toBe(true);
    expect(historyA[1].content).toContain('Provider timeout');
    expect(historyA[1].failedQuestion).toBe('Failing prompt');
    expect(historyA[1].searchMode).toBe('semantic');

    // 2. Explicit user cancellation of Session A while Session B stays running
    h.activeSessionByRepo['repo-1'] = 'sess-a';
    const signals: AbortSignal[] = [];
    const reqCancelA = deferred<ChatResponse>();
    const reqRunB = deferred<ChatResponse>();

    const pCancelA = h.send({
      question: 'Cancel me',
      sendChatRequest: ({ signal }) => {
        signals.push(signal);
        signal.addEventListener('abort', () => reqCancelA.reject(createAbortError('Request cancelled.')));
        return reqCancelA.promise;
      },
    });
    const pRunB = h.send({
      sessionId: 'sess-b',
      question: 'Keep running in B',
      sendChatRequest: () => reqRunB.promise,
    });

    const cancelled = cancelIsolatedChatRequest({
      sessionKey: keyA,
      reason: 'user',
      inFlightKeys: h.inFlightKeys,
      abortControllers: h.abortControllers,
      cancelReasons: h.cancelReasons,
      setSessionLoading: (k, loading) => {
        h.loadingBySession[k] = loading;
      },
    });
    expect(cancelled).toBe(true);
    expect(signals[0].aborted).toBe(true);
    await pCancelA;

    expect(h.loadingBySession[keyA]).toBe(false);
    expect(h.loadingBySession[keyB]).toBe(true);
    const historyAfterCancel = h.getHistoryMap()[keyA];
    expect(historyAfterCancel[historyAfterCancel.length - 1]?.content).toContain('Cancelled');

    // 3. System abort on unmount cleans up remaining in-flight Session B safely without mutating messages
    const messagesBCountBeforeUnmount = h.getHistoryMap()[keyB].length;
    cancelIsolatedChatRequest({
      sessionKey: keyB,
      reason: 'system',
      inFlightKeys: h.inFlightKeys,
      abortControllers: h.abortControllers,
      cancelReasons: h.cancelReasons,
      setSessionLoading: (k, loading) => {
        h.loadingBySession[k] = loading;
      },
    });
    h.setMounted(false);
    reqRunB.reject(createAbortError('Unmounted'));
    await pRunB;

    expect(h.loadingBySession[keyB]).toBe(false);
    expect(h.inFlightKeys.size).toBe(0);
    expect(h.abortControllers.size).toBe(0);
    expect(h.getHistoryMap()[keyB]).toHaveLength(messagesBCountBeforeUnmount);
  });

  it('handles new chat drafts where sessionId starts as null without colliding or hijacking another session', async () => {
    // Scenario 1: Stay on null draft until completion -> promotes draft and sets activeSessionId
    const hStay = createHarness(null);
    const draftKey = makeChatSessionKey('repo-1', null);
    const pStay = hStay.send({
      question: 'Initial draft question',
      sendChatRequest: async () => ({
        answer: 'Created session answer',
        citations: [makeCitation('app/main.py', 'app')],
        retrieved_chunks_count: 1,
        repo_id: 'repo-1',
        session_id: 'sess-created-1',
      }),
    });
    expect(hStay.loadingBySession[draftKey]).toBe(true);
    await pStay;

    const createdKey = makeChatSessionKey('repo-1', 'sess-created-1');
    expect(hStay.activeSessionByRepo['repo-1']).toBe('sess-created-1');
    expect(hStay.loadingBySession[draftKey]).toBe(false);
    expect(hStay.getHistoryMap()[draftKey]).toBeUndefined();
    expect(hStay.getHistoryMap()[createdKey].map((m) => m.content)).toEqual([
      'Initial draft question',
      'Created session answer',
    ]);

    // Scenario 2: Send on null draft, switch to Session B before it completes -> does not hijack B
    const hSwitch = createHarness(null);
    const draftDeferred = deferred<ChatResponse>();
    const pDraft = hSwitch.send({
      question: 'Draft while switching',
      sendChatRequest: () => draftDeferred.promise,
    });

    hSwitch.activeSessionByRepo['repo-1'] = 'sess-existing-b';
    expect(hSwitch.isCurrentSessionLoading()).toBe(false);
    expect(hSwitch.getCurrentMessages()).toEqual([]);

    draftDeferred.resolve({
      answer: 'New backend session answer',
      citations: [],
      retrieved_chunks_count: 1,
      repo_id: 'repo-1',
      session_id: 'sess-created-2',
    });
    await pDraft;

    // User stays undisturbed on sess-existing-b while sess-created-2 receives the completed draft
    expect(hSwitch.activeSessionByRepo['repo-1']).toBe('sess-existing-b');
    expect(hSwitch.isCurrentSessionLoading()).toBe(false);
    expect(hSwitch.getHistoryMap()[makeChatSessionKey('repo-1', 'sess-created-2')].map((m) => m.content)).toEqual([
      'Draft while switching',
      'New backend session answer',
    ]);
  });

  it('preserves pending and error messages when merging restored session history', () => {
    const serverMsgs: ChatMessage[] = [
      { id: 'srv-1', role: 'user', content: 'Old Q', timestamp: '10:00 AM' },
      { id: 'srv-2', role: 'assistant', content: 'Old A', timestamp: '10:00 AM' },
    ];
    const localWithPending: ChatMessage[] = [
      {
        id: 'pending-3',
        role: 'user',
        content: 'In-flight Q',
        timestamp: '10:05 AM',
        localState: 'pending',
      },
    ];
    const localWithError: ChatMessage[] = [
      {
        id: 'err-4',
        role: 'assistant',
        content: 'Error: failed',
        timestamp: '10:06 AM',
        isError: true,
        localState: 'error',
      },
    ];

    expect(
      mergeRestoredSessionMessages(serverMsgs, localWithPending, true).map((m) => m.id)
    ).toEqual(['srv-1', 'srv-2', 'pending-3']);

    // Once no longer in-flight, stale pending placeholder is dropped while error stays retryable
    expect(
      mergeRestoredSessionMessages(serverMsgs, localWithPending, false).map((m) => m.id)
    ).toEqual(['srv-1', 'srv-2']);
    expect(
      mergeRestoredSessionMessages(serverMsgs, localWithError, false).map((m) => m.id)
    ).toEqual(['srv-1', 'srv-2', 'err-4']);
  });
});
