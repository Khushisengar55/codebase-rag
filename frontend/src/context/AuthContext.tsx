import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
} from 'react';
import { apiClient, ApiError } from '../api/client';
import { AuthTokenResponse, LoginPayload, SignupPayload, UserProfile } from '../types';
import {
  clearIncompatibleSelectedProject,
  clearStoredSelectedProject,
} from '../utils/workspace';

export const AUTH_TOKEN_STORAGE_KEY = 'codebase-rag-auth-token';
export const ACTIVE_INGEST_STORAGE_KEY = 'codebase-rag-active-ingestion';

export function clearStoredActiveIngestion(): void {
  try {
    if (typeof window === 'undefined' || !window.sessionStorage) {
      return;
    }
    window.sessionStorage.removeItem(ACTIVE_INGEST_STORAGE_KEY);
  } catch {
    // Safe fallback when storage is unavailable
  }
}

export function clearIncompatibleActiveIngestion(expectedUserId?: string | null): void {
  try {
    if (typeof window === 'undefined' || !window.sessionStorage) {
      return;
    }
    const raw = window.sessionStorage.getItem(ACTIVE_INGEST_STORAGE_KEY);
    if (!raw) {
      return;
    }
    const cleanExpected = expectedUserId?.trim() || '';
    if (!cleanExpected) {
      window.sessionStorage.removeItem(ACTIVE_INGEST_STORAGE_KEY);
      return;
    }
    const parsed = JSON.parse(raw) as { user_id?: unknown };
    const storedUserId = typeof parsed?.user_id === 'string' ? parsed.user_id.trim() : '';
    if (!storedUserId || storedUserId !== cleanExpected) {
      window.sessionStorage.removeItem(ACTIVE_INGEST_STORAGE_KEY);
    }
  } catch {
    clearStoredActiveIngestion();
  }
}

export function readStoredAuthToken(): string | null {
  try {
    if (typeof window === 'undefined' || !window.localStorage) {
      return null;
    }
    const raw = window.localStorage.getItem(AUTH_TOKEN_STORAGE_KEY);
    const cleaned = raw?.trim() || '';
    return cleaned || null;
  } catch {
    return null;
  }
}

export function writeStoredAuthToken(token: string | null): void {
  try {
    if (typeof window === 'undefined' || !window.localStorage) {
      return;
    }
    if (token && token.trim()) {
      window.localStorage.setItem(AUTH_TOKEN_STORAGE_KEY, token.trim());
    } else {
      window.localStorage.removeItem(AUTH_TOKEN_STORAGE_KEY);
    }
  } catch {
    // Safe fallback when storage is unavailable
  }
}

interface AuthContextValue {
  user: UserProfile | null;
  token: string | null;
  isAuthenticated: boolean;
  isCheckingSession: boolean;
  sessionError: string | null;
  sessionNotice: string | null;
  login: (payload: LoginPayload) => Promise<UserProfile>;
  signup: (payload: SignupPayload) => Promise<UserProfile>;
  logout: (notice?: string) => void;
  retrySessionVerification: () => Promise<void>;
  clearSessionNotice: () => void;
  setSessionNotice: (notice: string | null) => void;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export const AuthProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [token, setToken] = useState<string | null>(() => {
    const initial = readStoredAuthToken();
    apiClient.setAuthToken(initial);
    return initial;
  });
  const [user, setUser] = useState<UserProfile | null>(null);
  const [isCheckingSession, setIsCheckingSession] = useState<boolean>(() => Boolean(readStoredAuthToken()));
  const [sessionError, setSessionError] = useState<string | null>(null);
  const [sessionNotice, setSessionNotice] = useState<string | null>(null);
  const isMountedRef = useRef(true);
  const activeVerifyIdRef = useRef(0);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
    };
  }, []);

  const clearSessionState = useCallback((notice?: string) => {
    activeVerifyIdRef.current += 1;
    apiClient.setAuthToken(null);
    writeStoredAuthToken(null);
    clearStoredActiveIngestion();
    clearStoredSelectedProject();
    if (!isMountedRef.current) return;
    setToken(null);
    setUser(null);
    setSessionError(null);
    setIsCheckingSession(false);
    setSessionNotice(notice ?? null);
  }, []);

  const applyAuthSuccess = useCallback((authRes: AuthTokenResponse): UserProfile => {
    activeVerifyIdRef.current += 1;
    const nextToken = authRes.access_token.trim();
    clearIncompatibleActiveIngestion(authRes.user.id);
    clearIncompatibleSelectedProject(authRes.user.id);
    apiClient.setAuthToken(nextToken);
    writeStoredAuthToken(nextToken);
    if (isMountedRef.current) {
      setToken(nextToken);
      setUser(authRes.user);
      setSessionError(null);
      setSessionNotice(null);
      setIsCheckingSession(false);
    }
    return authRes.user;
  }, []);

  const verifyCurrentSession = useCallback(
    async (candidateToken: string | null) => {
      if (!candidateToken) {
        if (isMountedRef.current) {
          setIsCheckingSession(false);
          setSessionError(null);
        }
        return;
      }

      const verifyId = ++activeVerifyIdRef.current;
      apiClient.setAuthToken(candidateToken);
      if (isMountedRef.current) {
        setIsCheckingSession(true);
        setSessionError(null);
      }

      try {
        const profile = await apiClient.getMe();
        if (!isMountedRef.current || activeVerifyIdRef.current !== verifyId) return;
        setUser(profile);
        setToken(candidateToken);
        setSessionError(null);
      } catch (err: unknown) {
        if (!isMountedRef.current || activeVerifyIdRef.current !== verifyId) return;
        if (err instanceof ApiError && err.statusCode === 401) {
          clearSessionState('Your session has expired or is invalid. Please sign in again.');
          return;
        }
        const msg =
          err instanceof ApiError
            ? err.message
            : 'Unable to verify your saved session with the backend server.';
        setSessionError(msg);
        setUser(null);
      } finally {
        if (isMountedRef.current && activeVerifyIdRef.current === verifyId) {
          setIsCheckingSession(false);
        }
      }
    },
    [clearSessionState]
  );

  useEffect(() => {
    apiClient.setUnauthorizedHandler((err) => {
      clearSessionState(err.message || 'Your session has expired. Please sign in again.');
    });
    return () => {
      apiClient.setUnauthorizedHandler(null);
    };
  }, [clearSessionState]);

  useEffect(() => {
    const initialToken = readStoredAuthToken();
    void verifyCurrentSession(initialToken);
  }, [verifyCurrentSession]);

  const login = useCallback(
    async (payload: LoginPayload): Promise<UserProfile> => {
      const authRes = await apiClient.login(payload);
      return applyAuthSuccess(authRes);
    },
    [applyAuthSuccess]
  );

  const signup = useCallback(
    async (payload: SignupPayload): Promise<UserProfile> => {
      const authRes = await apiClient.signup(payload);
      return applyAuthSuccess(authRes);
    },
    [applyAuthSuccess]
  );

  const logout = useCallback(
    (notice?: string) => {
      clearSessionState(notice);
    },
    [clearSessionState]
  );

  const retrySessionVerification = useCallback(async () => {
    const stored = readStoredAuthToken() || token;
    await verifyCurrentSession(stored);
  }, [token, verifyCurrentSession]);

  const clearSessionNotice = useCallback(() => {
    setSessionNotice(null);
  }, []);

  return (
    <AuthContext.Provider
      value={{
        user,
        token,
        isAuthenticated: Boolean(user && token),
        isCheckingSession,
        sessionError,
        sessionNotice,
        login,
        signup,
        logout,
        retrySessionVerification,
        clearSessionNotice,
        setSessionNotice,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
};

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error('useAuth must be used inside AuthProvider.');
  }
  return ctx;
}
