import { ApiError, isAbortError } from '../api/client';
import { ChatMessage, ChatResponse, SearchMode } from '../types';

export const NEW_CHAT_SESSION_TOKEN = '__new__';

export type ChatCancelReason = 'user' | 'system';

/**
 * Build a collision-free composite state key for a (repoId, sessionId) pair.
 * Draft conversations without a backend sessionId map to a stable per-repo draft key.
 */
export function makeChatSessionKey(repoId: string, sessionId?: string | null): string {
  const cleanRepo = repoId.trim();
  if (!cleanRepo) {
    return '';
  }
  const cleanSession = sessionId?.trim() || '';
  const sessionPart = cleanSession
    ? encodeURIComponent(cleanSession)
    : NEW_CHAT_SESSION_TOKEN;
  return `${encodeURIComponent(cleanRepo)}::${sessionPart}`;
}

export function isSessionKeyForRepo(sessionKey: string, repoId: string): boolean {
  const cleanRepo = repoId.trim();
  if (!cleanRepo) {
    return false;
  }
  return sessionKey.startsWith(`${encodeURIComponent(cleanRepo)}::`);
}

export function hasInFlightSessionForRepo(
  inFlightKeys: ReadonlySet<string>,
  repoId: string
): boolean {
  for (const key of inFlightKeys) {
    if (isSessionKeyForRepo(key, repoId)) {
      return true;
    }
  }
  return false;
}

export function dropKeysForRepo<T>(
  record: Record<string, T>,
  repoId: string
): Record<string, T> {
  const next: Record<string, T> = {};
  for (const [key, value] of Object.entries(record)) {
    if (!isSessionKeyForRepo(key, repoId)) {
      next[key] = value;
    }
  }
  return next;
}

export function dropSingleKey<T>(record: Record<string, T>, key: string): Record<string, T> {
  if (!(key in record)) {
    return record;
  }
  const next = { ...record };
  delete next[key];
  return next;
}

export function promoteDraftSessionMessages(
  record: Record<string, ChatMessage[]>,
  draftKey: string,
  resolvedKey: string,
  pendingUserMsgId: string,
  finalizedUserMsg: ChatMessage,
  botMsg: ChatMessage
): Record<string, ChatMessage[]> {
  const priorDraft = (record[draftKey] || [])
    .filter((msg) => msg.id !== pendingUserMsgId)
    .map((msg) =>
      msg.localState === 'pending' || msg.localState === 'error'
        ? { ...msg, localState: undefined }
        : msg
    );
  const next = { ...record };
  delete next[draftKey];
  next[resolvedKey] = [...(next[resolvedKey] || []), ...priorDraft, finalizedUserMsg, botMsg];
  return next;
}

/**
 * Merge server-persisted session history with any unsaved client pending or error messages
 * so switching back to an active or failed session never discards local state.
 */
export function mergeRestoredSessionMessages(
  restoredMessages: ChatMessage[],
  existingMessages: ChatMessage[],
  isRequestInFlight: boolean
): ChatMessage[] {
  const preservedTail = existingMessages.filter((msg) => {
    if (msg.localState === 'error') {
      return true;
    }
    return isRequestInFlight && msg.localState === 'pending';
  });
  if (preservedTail.length === 0) {
    return restoredMessages;
  }
  const existingIds = new Set(restoredMessages.map((msg) => msg.id));
  const extra = preservedTail.filter((msg) => !existingIds.has(msg.id));
  return extra.length > 0 ? [...restoredMessages, ...extra] : restoredMessages;
}

export function buildAssistantMessageFromResponse(
  data: ChatResponse,
  searchMode: SearchMode,
  id: string,
  timestamp: string
): ChatMessage {
  return {
    id,
    role: 'assistant',
    content: data.answer,
    timestamp,
    citations: data.citations || [],
    retrievedCount: data.retrieved_chunks_count,
    distinctFilesCount:
      typeof data.distinct_files_count === 'number'
        ? data.distinct_files_count
        : new Set((data.citations || []).map((c) => c.file_path)).size,
    evidenceScope: data.evidence_scope,
    queryIntent: data.query_intent,
    retrievalPasses: data.retrieval_passes,
    searchMode,
  };
}

export interface IsolatedChatRequestDeps {
  repoId: string;
  sessionId: string | null;
  question: string;
  searchMode: SearchMode;
  requestUserId: string;
  inFlightKeys: Set<string>;
  abortControllers: Map<string, AbortController>;
  cancelReasons: WeakMap<AbortController, ChatCancelReason>;
  sessionVersions: Map<string, number>;
  isMounted: () => boolean;
  getCurrentUserId: () => string | null;
  isRepoValid: (repoId: string) => boolean;
  getActiveSessionId: (repoId: string) => string | null;
  setActiveSessionId: (repoId: string, sessionId: string) => void;
  setSessionLoading: (sessionKey: string, loading: boolean) => void;
  updateSessionMessages: (
    sessionKey: string,
    updater: (prev: ChatMessage[]) => ChatMessage[]
  ) => void;
  moveDraftMessagesToSession: (
    draftKey: string,
    resolvedKey: string,
    pendingUserMsgId: string,
    finalizedUserMsg: ChatMessage,
    botMsg: ChatMessage
  ) => void;
  sendChatRequest: (params: {
    repoId: string;
    question: string;
    searchMode: SearchMode;
    sessionId?: string;
    signal: AbortSignal;
  }) => Promise<ChatResponse>;
  onRefreshSessions?: (repoId: string) => void;
  onRefreshProjects?: () => void;
  now?: () => number;
  formatTimestamp?: () => string;
}

function bumpVersion(versions: Map<string, number>, key: string): void {
  versions.set(key, (versions.get(key) ?? 0) + 1);
}

/**
 * Execute one /api/chat exchange strictly scoped to its originating (repoId, sessionId) key.
 * Responses, errors, cancellations, and loading indicators cannot bleed into another active session.
 */
export async function executeIsolatedChatRequest(
  deps: IsolatedChatRequestDeps
): Promise<void> {
  const {
    repoId,
    sessionId: startingSessionId,
    question,
    searchMode,
    requestUserId,
    inFlightKeys,
    abortControllers,
    cancelReasons,
    sessionVersions,
    isMounted,
    getCurrentUserId,
    isRepoValid,
    getActiveSessionId,
    setActiveSessionId,
    setSessionLoading,
    updateSessionMessages,
    moveDraftMessagesToSession,
    sendChatRequest,
    onRefreshSessions,
    onRefreshProjects,
    now = () => Date.now(),
    formatTimestamp = () =>
      new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
  } = deps;

  const targetSessionKey = makeChatSessionKey(repoId, startingSessionId);
  if (!requestUserId || !targetSessionKey || inFlightKeys.has(targetSessionKey)) {
    return;
  }

  const controller = new AbortController();
  inFlightKeys.add(targetSessionKey);
  abortControllers.set(targetSessionKey, controller);
  setSessionLoading(targetSessionKey, true);

  const userMsgId = `${now()}-${Math.random().toString(36).slice(2, 8)}`;
  const userMsg: ChatMessage = {
    id: userMsgId,
    role: 'user',
    content: question,
    timestamp: formatTimestamp(),
    localState: 'pending',
  };

  bumpVersion(sessionVersions, targetSessionKey);
  updateSessionMessages(targetSessionKey, (prev) => [...prev, userMsg]);

  const isContextActive = (): boolean =>
    isMounted() && getCurrentUserId() === requestUserId && isRepoValid(repoId);

  try {
    const data = await sendChatRequest({
      repoId,
      question,
      searchMode,
      sessionId: startingSessionId ?? undefined,
      signal: controller.signal,
    });

    if (controller.signal.aborted || !isContextActive()) {
      return;
    }

    const botMsg = buildAssistantMessageFromResponse(
      data,
      searchMode,
      `${now() + 1}-${Math.random().toString(36).slice(2, 8)}`,
      formatTimestamp()
    );

    const returnedSessionId = data.session_id?.trim() || null;
    if (startingSessionId === null && returnedSessionId) {
      const resolvedKey = makeChatSessionKey(repoId, returnedSessionId);
      bumpVersion(sessionVersions, targetSessionKey);
      bumpVersion(sessionVersions, resolvedKey);

      const finalizedUserMsg: ChatMessage = { ...userMsg, localState: undefined };
      moveDraftMessagesToSession(
        targetSessionKey,
        resolvedKey,
        userMsgId,
        finalizedUserMsg,
        botMsg
      );

      // Only switch UI selection to the newly created session if user is still on that draft.
      if (getActiveSessionId(repoId) === null) {
        setActiveSessionId(repoId, returnedSessionId);
      }
    } else {
      bumpVersion(sessionVersions, targetSessionKey);
      updateSessionMessages(targetSessionKey, (prev) => {
        const cleaned = prev.map((m) =>
          m.id === userMsgId || m.localState === 'error' ? { ...m, localState: undefined } : m
        );
        return [...cleaned, botMsg];
      });
    }

    onRefreshSessions?.(repoId);
    onRefreshProjects?.();
  } catch (err: unknown) {
    if (!isContextActive()) {
      return;
    }

    if (isAbortError(err) || controller.signal.aborted) {
      if (cancelReasons.get(controller) !== 'user') {
        return;
      }

      const cancelMsg: ChatMessage = {
        id: `${now() + 1}-${Math.random().toString(36).slice(2, 8)}`,
        role: 'assistant',
        content: 'Cancelled: Request was cancelled before completion.',
        timestamp: formatTimestamp(),
        searchMode,
        failedQuestion: question,
        isError: true,
        localState: 'error',
      };
      bumpVersion(sessionVersions, targetSessionKey);
      updateSessionMessages(targetSessionKey, (prev) => [
        ...prev.map((m) => (m.id === userMsgId ? { ...m, localState: 'error' as const } : m)),
        cancelMsg,
      ]);
      return;
    }

    let errorMessage = 'Failed to generate answer from GroqCloud.';
    if (err instanceof ApiError) {
      errorMessage = err.message;
    } else if (err instanceof Error && err.message) {
      errorMessage = err.message;
    }

    const errorMsg: ChatMessage = {
      id: `${now() + 1}-${Math.random().toString(36).slice(2, 8)}`,
      role: 'assistant',
      content: `Error: ${errorMessage}`,
      timestamp: formatTimestamp(),
      searchMode,
      failedQuestion: question,
      isError: true,
      localState: 'error',
    };

    bumpVersion(sessionVersions, targetSessionKey);
    updateSessionMessages(targetSessionKey, (prev) => [
      ...prev.map((m) => (m.id === userMsgId ? { ...m, localState: 'error' as const } : m)),
      errorMsg,
    ]);
  } finally {
    if (abortControllers.get(targetSessionKey) === controller) {
      abortControllers.delete(targetSessionKey);
    }
    inFlightKeys.delete(targetSessionKey);
    if (isMounted()) {
      setSessionLoading(targetSessionKey, false);
    }
  }
}

/**
 * Abort a single session's in-flight request (if active) and clear its tracking state.
 */
export function cancelIsolatedChatRequest(params: {
  sessionKey: string;
  reason: ChatCancelReason;
  inFlightKeys: Set<string>;
  abortControllers: Map<string, AbortController>;
  cancelReasons: WeakMap<AbortController, ChatCancelReason>;
  setSessionLoading?: (sessionKey: string, loading: boolean) => void;
}): boolean {
  const {
    sessionKey,
    reason,
    inFlightKeys,
    abortControllers,
    cancelReasons,
    setSessionLoading,
  } = params;
  const controller = abortControllers.get(sessionKey);
  if (!controller) {
    inFlightKeys.delete(sessionKey);
    setSessionLoading?.(sessionKey, false);
    return false;
  }
  cancelReasons.set(controller, reason);
  controller.abort();
  abortControllers.delete(sessionKey);
  inFlightKeys.delete(sessionKey);
  setSessionLoading?.(sessionKey, false);
  return true;
}
