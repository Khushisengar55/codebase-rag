import React, { useEffect, useState } from 'react';
import {
  Terminal,
  LogIn,
  UserPlus,
  KeyRound,
  ShieldCheck,
  Eye,
  EyeOff,
  Loader2,
  AlertCircle,
  CheckCircle2,
  Info,
  ArrowLeft,
  RefreshCw,
  Moon,
  Sun,
  Mail,
  Sparkles,
} from 'lucide-react';
import { apiClient, ApiError } from '../api/client';
import { useAuth } from '../context/AuthContext';
import { AuthViewMode } from '../types';
import { ThemeMode } from '../components/Header';
import { NeuralBackdrop } from '../components/NeuralBackdrop';

const EMAIL_REGEX = /^[^@\s]+@[^@\s]+\.[^@\s]+$/;

export interface ParsedAuthRoute {
  mode: AuthViewMode | null;
  token: string;
}

/**
 * Parse auth view mode and optional password reset token from browser URL query/path.
 * Matches backend reset email links (`/?mode=reset-password&token=...`) and clean subpaths.
 */
export function parseAuthRouteFromUrl(search: string, pathname: string = '/'): ParsedAuthRoute {
  const params = new URLSearchParams(search || '');
  const rawMode = (params.get('mode') || '').trim().toLowerCase();
  const rawToken = (params.get('token') || '').trim();
  const normalizedPath = (pathname || '/').replace(/\/+$/, '').toLowerCase();

  let mode: AuthViewMode | null = null;
  if (
    rawMode === 'login' ||
    rawMode === 'signup' ||
    rawMode === 'forgot-password' ||
    rawMode === 'reset-password'
  ) {
    mode = rawMode;
  } else if (normalizedPath.endsWith('/reset-password')) {
    mode = 'reset-password';
  } else if (normalizedPath.endsWith('/forgot-password')) {
    mode = 'forgot-password';
  } else if (normalizedPath.endsWith('/signup')) {
    mode = 'signup';
  } else if (normalizedPath.endsWith('/login')) {
    mode = 'login';
  } else if (rawToken) {
    mode = 'reset-password';
  }

  return { mode, token: rawToken };
}

export async function executePasswordResetAndInvalidateSession(params: {
  token: string;
  newPassword: string;
  resetPasswordFn: (payload: { token: string; new_password: string }) => Promise<{ message: string }>;
  invalidateSession: (notice?: string) => void;
  clearUrlParams?: () => void;
  onResetCompleted?: () => void;
  onModeChange: (nextMode: AuthViewMode) => void;
}): Promise<void> {
  const res = await params.resetPasswordFn({
    token: params.token.trim(),
    new_password: params.newPassword,
  });
  params.clearUrlParams?.();
  params.invalidateSession(
    res.message || 'Your password has been reset successfully. Please sign in with your new password.'
  );
  params.onResetCompleted?.();
  params.onModeChange('login');
}

export function clearAuthQueryParamsFromUrl(): void {
  if (typeof window === 'undefined' || !window.history?.replaceState) return;
  const cleanPath =
    window.location.pathname.toLowerCase().endsWith('/reset-password') ||
      window.location.pathname.toLowerCase().endsWith('/forgot-password') ||
      window.location.pathname.toLowerCase().endsWith('/signup') ||
      window.location.pathname.toLowerCase().endsWith('/login')
      ? '/'
      : window.location.pathname;
  window.history.replaceState({}, document.title, cleanPath);
}

export function validateEmailAddress(email: string): string | null {
  const cleaned = email.trim().toLowerCase();
  if (!cleaned) return 'Email address is required.';
  if (cleaned.length > 254 || !EMAIL_REGEX.test(cleaned)) {
    return 'Please enter a valid email address.';
  }
  return null;
}

export function validatePasswordValue(password: string, label: string = 'Password'): string | null {
  if (!password || !password.trim()) {
    return `${label} is required and cannot be blank.`;
  }
  if (password.length < 8) {
    return `${label} must be at least 8 characters long.`;
  }
  if (password.length > 128) {
    return `${label} must be 128 characters or fewer.`;
  }
  return null;
}

interface PasswordFieldProps {
  id: string;
  label: string;
  value: string;
  onChange: (value: string) => void;
  placeholder?: string;
  disabled?: boolean;
  error?: string | null;
  autoComplete?: string;
  labelAction?: React.ReactNode;
  hint?: string;
}

const PasswordField: React.FC<PasswordFieldProps> = ({
  id,
  label,
  value,
  onChange,
  placeholder = '••••••••',
  disabled = false,
  error = null,
  autoComplete,
  labelAction,
  hint,
}) => {
  const [visible, setVisible] = useState(false);

  return (
    <div className="form-group">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px' }}>
        <label className="input-label" htmlFor={id}>
          {label}
        </label>
        {labelAction}
      </div>
      <div className="auth-password-wrapper">
        <input
          id={id}
          type={visible ? 'text' : 'password'}
          className={`input-field ${error ? 'error' : ''}`}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          placeholder={placeholder}
          disabled={disabled}
          autoComplete={autoComplete}
        />
        <button
          type="button"
          className="auth-password-toggle"
          onClick={() => setVisible((prev) => !prev)}
          disabled={disabled}
          aria-label={visible ? `Hide ${label.toLowerCase()}` : `Show ${label.toLowerCase()}`}
          title={visible ? 'Hide password' : 'Show password'}
        >
          {visible ? <EyeOff size={16} /> : <Eye size={16} />}
        </button>
      </div>
      {error && <span className="form-error">{error}</span>}
      {hint && !error && <span className="form-hint">{hint}</span>}
    </div>
  );
};

interface AuthViewProps {
  mode: AuthViewMode;
  onModeChange: (nextMode: AuthViewMode) => void;
  initialResetToken?: string;
  theme: ThemeMode;
  onToggleTheme: () => void;
  backendHealthy: boolean | null;
  onResetCompleted?: () => void;
}

export const AuthView: React.FC<AuthViewProps> = ({
  mode,
  onModeChange,
  initialResetToken = '',
  theme,
  onToggleTheme,
  backendHealthy,
  onResetCompleted,
}) => {
  const {
    login,
    signup,
    logout,
    isCheckingSession,
    sessionError,
    sessionNotice,
    retrySessionVerification,
    clearSessionNotice,
  } = useAuth();

  // Shared prefill email across auth views (e.g., duplicate signup -> login)
  const [sharedEmail, setSharedEmail] = useState('');

  // Login form state
  const [loginEmail, setLoginEmail] = useState('');
  const [loginPassword, setLoginPassword] = useState('');
  const [loginErrors, setLoginErrors] = useState<{ email?: string; password?: string }>({});
  const [loginApiError, setLoginApiError] = useState<string | null>(null);
  const [isSubmittingLogin, setIsSubmittingLogin] = useState(false);

  // Signup form state
  const [signupName, setSignupName] = useState('');
  const [signupEmail, setSignupEmail] = useState('');
  const [signupPassword, setSignupPassword] = useState('');
  const [signupConfirm, setSignupConfirm] = useState('');
  const [signupErrors, setSignupErrors] = useState<{
    fullName?: string;
    email?: string;
    password?: string;
    confirm?: string;
  }>({});
  const [signupApiError, setSignupApiError] = useState<{ message: string; isDuplicate?: boolean } | null>(null);
  const [isSubmittingSignup, setIsSubmittingSignup] = useState(false);

  // Forgot Password form state
  const [forgotEmail, setForgotEmail] = useState('');
  const [forgotFieldError, setForgotFieldError] = useState<string | null>(null);
  const [forgotApiError, setForgotApiError] = useState<string | null>(null);
  const [forgotSuccessMessage, setForgotSuccessMessage] = useState<string | null>(null);
  const [isSubmittingForgot, setIsSubmittingForgot] = useState(false);

  // Reset Password form state
  const [resetToken, setResetToken] = useState(initialResetToken);
  const [editingResetToken, setEditingResetToken] = useState(!initialResetToken);
  const [resetPassword, setResetPassword] = useState('');
  const [resetConfirm, setResetConfirm] = useState('');
  const [resetErrors, setResetErrors] = useState<{
    token?: string;
    password?: string;
    confirm?: string;
  }>({});
  const [resetApiError, setResetApiError] = useState<string | null>(null);
  const [isSubmittingReset, setIsSubmittingReset] = useState(false);

  useEffect(() => {
    if (initialResetToken) {
      setResetToken(initialResetToken);
      setEditingResetToken(false);
    }
  }, [initialResetToken]);

  const switchMode = (nextMode: AuthViewMode, prefillEmail?: string) => {
    if (prefillEmail !== undefined) {
      setSharedEmail(prefillEmail);
      setLoginEmail(prefillEmail);
      setForgotEmail(prefillEmail);
    } else if (sharedEmail) {
      if (nextMode === 'login' && !loginEmail) setLoginEmail(sharedEmail);
      if (nextMode === 'forgot-password' && !forgotEmail) setForgotEmail(sharedEmail);
    }
    setLoginApiError(null);
    setLoginErrors({});
    setSignupApiError(null);
    setSignupErrors({});
    setForgotApiError(null);
    setForgotFieldError(null);
    setForgotSuccessMessage(null);
    setResetApiError(null);
    setResetErrors({});
    if (nextMode !== 'login') {
      clearSessionNotice();
    }
    onModeChange(nextMode);
  };

  const handleLoginSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (isSubmittingLogin) return;

    const emailErr = validateEmailAddress(loginEmail);
    const pwErr = !loginPassword ? 'Password is required.' : null;
    if (emailErr || pwErr) {
      setLoginErrors({ email: emailErr ?? undefined, password: pwErr ?? undefined });
      return;
    }

    setLoginErrors({});
    setLoginApiError(null);
    clearSessionNotice();
    setIsSubmittingLogin(true);

    try {
      await login({ email: loginEmail.trim(), password: loginPassword });
    } catch (err: unknown) {
      const msg =
        err instanceof ApiError
          ? err.message
          : 'Unable to sign in right now. Please try again.';
      setLoginApiError(msg);
    } finally {
      setIsSubmittingLogin(false);
    }
  };

  const handleSignupSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (isSubmittingSignup) return;

    const nextErrors: typeof signupErrors = {};
    if (!signupName.trim()) {
      nextErrors.fullName = 'Full name is required.';
    } else if (signupName.trim().length > 120) {
      nextErrors.fullName = 'Full name must be 120 characters or fewer.';
    }
    const emailErr = validateEmailAddress(signupEmail);
    if (emailErr) nextErrors.email = emailErr;

    const pwErr = validatePasswordValue(signupPassword, 'Password');
    if (pwErr) nextErrors.password = pwErr;

    if (!signupConfirm) {
      nextErrors.confirm = 'Please confirm your password.';
    } else if (signupConfirm !== signupPassword) {
      nextErrors.confirm = 'Passwords do not match.';
    }

    if (Object.keys(nextErrors).length > 0) {
      setSignupErrors(nextErrors);
      return;
    }

    setSignupErrors({});
    setSignupApiError(null);
    setIsSubmittingSignup(true);

    try {
      await signup({
        full_name: signupName.trim(),
        email: signupEmail.trim(),
        password: signupPassword,
      });
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setSignupApiError({
          message: err.message,
          isDuplicate: err.statusCode === 409,
        });
      } else {
        setSignupApiError({
          message: 'Unable to create your account right now. Please try again.',
        });
      }
    } finally {
      setIsSubmittingSignup(false);
    }
  };

  const handleForgotSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (isSubmittingForgot) return;

    const emailErr = validateEmailAddress(forgotEmail);
    if (emailErr) {
      setForgotFieldError(emailErr);
      return;
    }

    setForgotFieldError(null);
    setForgotApiError(null);
    setForgotSuccessMessage(null);
    setIsSubmittingForgot(true);

    try {
      const res = await apiClient.forgotPassword({ email: forgotEmail.trim() });
      setSharedEmail(forgotEmail.trim());
      setForgotSuccessMessage(res.message);
    } catch (err: unknown) {
      setForgotApiError(
        err instanceof ApiError
          ? err.message
          : 'Unable to submit reset request right now. Please try again.'
      );
    } finally {
      setIsSubmittingForgot(false);
    }
  };

  const handleResetSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (isSubmittingReset) return;

    const nextErrors: typeof resetErrors = {};
    if (!resetToken.trim()) {
      nextErrors.token = 'A password reset token is required.';
    }
    const pwErr = validatePasswordValue(resetPassword, 'New password');
    if (pwErr) nextErrors.password = pwErr;
    if (!resetConfirm) {
      nextErrors.confirm = 'Please confirm your new password.';
    } else if (resetConfirm !== resetPassword) {
      nextErrors.confirm = 'Passwords do not match.';
    }

    if (Object.keys(nextErrors).length > 0) {
      setResetErrors(nextErrors);
      if (nextErrors.token) setEditingResetToken(true);
      return;
    }

    setResetErrors({});
    setResetApiError(null);
    setIsSubmittingReset(true);

    try {
      await executePasswordResetAndInvalidateSession({
        token: resetToken,
        newPassword: resetPassword,
        resetPasswordFn: (payload) => apiClient.resetPassword(payload),
        invalidateSession: logout,
        clearUrlParams: clearAuthQueryParamsFromUrl,
        onResetCompleted,
        onModeChange,
      });
      setResetPassword('');
      setResetConfirm('');
      setResetToken('');
    } catch (err: unknown) {
      setResetApiError(
        err instanceof ApiError
          ? err.message
          : 'Failed to reset password. Please request a new reset link.'
      );
    } finally {
      setIsSubmittingReset(false);
    }
  };

  return (
    <div className="auth-page">
      <NeuralBackdrop variant="auth" />
      {/* Compact Brand + Theme Topbar */}
      <header className="auth-topbar">
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
          <div className="logo-badge" style={{ width: '34px', height: '34px' }}>
            <Terminal size={17} color="#ffffff" />
          </div>
          <div>
            <div style={{ fontSize: '0.9375rem', fontWeight: 700, letterSpacing: '-0.02em', color: 'var(--text-primary)' }}>
              Codebase<span style={{ color: 'var(--accent-cyan)' }}>RAG</span>
            </div>
            <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)', letterSpacing: '0.03em' }}>
              Codebase Intelligence Workspace
            </div>
          </div>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
          <div className="header-stack-pill header-stack-chip">
            <Sparkles size={13} color="var(--accent-violet)" />
            <span>
              API:{' '}
              <strong
                style={{
                  color:
                    backendHealthy === true
                      ? 'var(--accent-emerald)'
                      : backendHealthy === false
                        ? 'var(--accent-rose)'
                        : 'var(--text-primary)',
                }}
              >
                {backendHealthy === true ? 'Online' : backendHealthy === false ? 'Offline' : 'Checking'}
              </strong>
            </span>
          </div>

          <button
            type="button"
            onClick={onToggleTheme}
            className="header-action-btn"
            aria-label={theme === 'dark' ? 'Switch to Light Mode' : 'Switch to Dark Mode'}
            title={theme === 'dark' ? 'Switch to Light Mode (Premium Arctic)' : 'Switch to Dark Mode (Midnight Graphite)'}
          >
            {theme === 'dark' ? (
              <>
                <Moon size={14} color="var(--accent-violet)" />
                <span>Dark</span>
              </>
            ) : (
              <>
                <Sun size={14} color="var(--accent-amber)" />
                <span>Light</span>
              </>
            )}
          </button>
        </div>
      </header>

      <main className="auth-main">
        <div className="auth-container">
          {/* Session Verification State (while validating saved token via /api/auth/me) */}
          {isCheckingSession && mode !== 'reset-password' ? (
            <div className="glass-card" style={{ textAlign: 'center', padding: '40px 28px' }}>
              <Loader2 size={28} className="animate-spin" color="var(--accent-cyan)" style={{ margin: '0 auto 14px' }} />
              <h1 style={{ fontSize: '1.15rem', fontWeight: 700, color: 'var(--text-primary)' }}>
                Verifying Your Session
              </h1>
              <p style={{ fontSize: '0.84rem', color: 'var(--text-secondary)', marginTop: '6px' }}>
                Confirming your credentials with the CodebaseRAG backend...
              </p>
            </div>
          ) : sessionError && mode !== 'reset-password' ? (
            <div className="glass-card" style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                <AlertCircle size={20} color="var(--accent-rose)" />
                <h1 style={{ fontSize: '1.15rem', fontWeight: 700, color: 'var(--text-primary)' }}>
                  Session Check Interrupted
                </h1>
              </div>
              <div className="alert-banner error">
                <span>{sessionError}</span>
              </div>
              <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap' }}>
                <button
                  type="button"
                  className="btn btn-primary"
                  style={{ flex: 1 }}
                  onClick={() => void retrySessionVerification()}
                >
                  <RefreshCw size={15} />
                  Retry Session Check
                </button>
                <button
                  type="button"
                  className="btn btn-secondary"
                  style={{ flex: 1 }}
                  onClick={() => logout()}
                >
                  Sign In Instead
                </button>
              </div>
            </div>
          ) : (
            <div
              className="glass-card"
              style={{
                borderColor: 'var(--border-violet)',
                display: 'flex',
                flexDirection: 'column',
                gap: '20px',
              }}
            >
              {/* LOGIN PAGE */}
              {mode === 'login' && (
                <>
                  <div>
                    <span className="status-badge violet" style={{ marginBottom: '8px' }}>
                      <ShieldCheck size={12} />
                      Workspace Sign In
                    </span>
                    <h1 style={{ fontSize: '1.35rem', fontWeight: 700, color: 'var(--text-primary)', letterSpacing: '-0.02em' }}>
                      Welcome back
                    </h1>
                    <p style={{ fontSize: '0.84rem', color: 'var(--text-secondary)', marginTop: '4px' }}>
                      Sign in to access your repository analytics, dependency graphs, and AI chat workspace.
                    </p>
                  </div>

                  {sessionNotice && (
                    <div className="alert-banner info" role="status">
                      <div style={{ display: 'flex', alignItems: 'flex-start', gap: '8px' }}>
                        <Info size={16} style={{ flexShrink: 0, marginTop: '2px' }} />
                        <span>{sessionNotice}</span>
                      </div>
                    </div>
                  )}

                  {loginApiError && (
                    <div className="alert-banner error" role="alert">
                      <div style={{ display: 'flex', alignItems: 'flex-start', gap: '8px' }}>
                        <AlertCircle size={16} style={{ flexShrink: 0, marginTop: '2px' }} />
                        <span>{loginApiError}</span>
                      </div>
                    </div>
                  )}

                  <form onSubmit={handleLoginSubmit} style={{ display: 'flex', flexDirection: 'column', gap: '16px' }} noValidate>
                    <div className="form-group">
                      <label className="input-label" htmlFor="login-email">
                        Email Address
                      </label>
                      <input
                        id="login-email"
                        type="email"
                        className={`input-field ${loginErrors.email ? 'error' : ''}`}
                        placeholder="developer@example.com"
                        value={loginEmail}
                        onChange={(e) => {
                          setLoginEmail(e.target.value);
                          setSharedEmail(e.target.value);
                          if (loginErrors.email) setLoginErrors((prev) => ({ ...prev, email: undefined }));
                        }}
                        disabled={isSubmittingLogin}
                        autoComplete="email"
                      />
                      {loginErrors.email && <span className="form-error">{loginErrors.email}</span>}
                    </div>

                    <PasswordField
                      id="login-password"
                      label="Password"
                      value={loginPassword}
                      onChange={(val) => {
                        setLoginPassword(val);
                        if (loginErrors.password) setLoginErrors((prev) => ({ ...prev, password: undefined }));
                      }}
                      disabled={isSubmittingLogin}
                      error={loginErrors.password}
                      autoComplete="current-password"
                      labelAction={
                        <button
                          type="button"
                          className="auth-link-btn"
                          style={{ fontSize: '0.75rem' }}
                          onClick={() => switchMode('forgot-password', loginEmail)}
                          disabled={isSubmittingLogin}
                        >
                          Forgot password?
                        </button>
                      }
                    />

                    <button
                      type="submit"
                      className="btn btn-primary"
                      style={{ width: '100%', marginTop: '4px' }}
                      disabled={isSubmittingLogin}
                    >
                      {isSubmittingLogin ? (
                        <>
                          <Loader2 size={16} className="animate-spin" />
                          Signing in...
                        </>
                      ) : (
                        <>
                          <LogIn size={16} />
                          Sign In
                        </>
                      )}
                    </button>
                  </form>

                  <div
                    style={{
                      borderTop: '1px solid var(--border-subtle)',
                      paddingTop: '16px',
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      flexWrap: 'wrap',
                      gap: '8px',
                      fontSize: '0.8125rem',
                      color: 'var(--text-secondary)',
                    }}
                  >
                    <span>New to CodebaseRAG?</span>
                    <button
                      type="button"
                      className="auth-link-btn"
                      onClick={() => switchMode('signup', loginEmail)}
                      disabled={isSubmittingLogin}
                    >
                      Create an account
                    </button>
                  </div>
                </>
              )}

              {/* SIGNUP PAGE */}
              {mode === 'signup' && (
                <>
                  <div>
                    <span className="status-badge cyan" style={{ marginBottom: '8px' }}>
                      <UserPlus size={12} />
                      Create Account
                    </span>
                    <h1 style={{ fontSize: '1.35rem', fontWeight: 700, color: 'var(--text-primary)', letterSpacing: '-0.02em' }}>
                      Create your workspace account
                    </h1>
                    <p style={{ fontSize: '0.84rem', color: 'var(--text-secondary)', marginTop: '4px' }}>
                      Register to start indexing GitHub repositories and local folders with grounded citations.
                    </p>
                  </div>

                  {signupApiError && (
                    <div className="alert-banner error" role="alert">
                      <div style={{ display: 'flex', alignItems: 'flex-start', gap: '8px', flex: 1 }}>
                        <AlertCircle size={16} style={{ flexShrink: 0, marginTop: '2px' }} />
                        <span>{signupApiError.message}</span>
                      </div>
                      {signupApiError.isDuplicate && (
                        <button
                          type="button"
                          className="btn btn-secondary"
                          style={{ padding: '5px 10px', fontSize: '0.75rem' }}
                          onClick={() => switchMode('login', signupEmail)}
                        >
                          Sign in instead
                        </button>
                      )}
                    </div>
                  )}

                  <form onSubmit={handleSignupSubmit} style={{ display: 'flex', flexDirection: 'column', gap: '14px' }} noValidate>
                    <div className="form-group">
                      <label className="input-label" htmlFor="signup-name">
                        Full Name
                      </label>
                      <input
                        id="signup-name"
                        type="text"
                        className={`input-field ${signupErrors.fullName ? 'error' : ''}`}
                        placeholder="Alice Developer"
                        value={signupName}
                        onChange={(e) => {
                          setSignupName(e.target.value);
                          if (signupErrors.fullName) setSignupErrors((prev) => ({ ...prev, fullName: undefined }));
                        }}
                        disabled={isSubmittingSignup}
                        autoComplete="name"
                      />
                      {signupErrors.fullName && <span className="form-error">{signupErrors.fullName}</span>}
                    </div>

                    <div className="form-group">
                      <label className="input-label" htmlFor="signup-email">
                        Email Address
                      </label>
                      <input
                        id="signup-email"
                        type="email"
                        className={`input-field ${signupErrors.email ? 'error' : ''}`}
                        placeholder="developer@example.com"
                        value={signupEmail}
                        onChange={(e) => {
                          setSignupEmail(e.target.value);
                          setSharedEmail(e.target.value);
                          if (signupErrors.email) setSignupErrors((prev) => ({ ...prev, email: undefined }));
                        }}
                        disabled={isSubmittingSignup}
                        autoComplete="email"
                      />
                      {signupErrors.email && <span className="form-error">{signupErrors.email}</span>}
                    </div>

                    <PasswordField
                      id="signup-password"
                      label="Password"
                      value={signupPassword}
                      onChange={(val) => {
                        setSignupPassword(val);
                        if (signupErrors.password) setSignupErrors((prev) => ({ ...prev, password: undefined }));
                      }}
                      disabled={isSubmittingSignup}
                      error={signupErrors.password}
                      autoComplete="new-password"
                      hint="Use at least 8 characters."
                    />

                    <PasswordField
                      id="signup-confirm"
                      label="Confirm Password"
                      value={signupConfirm}
                      onChange={(val) => {
                        setSignupConfirm(val);
                        if (signupErrors.confirm) setSignupErrors((prev) => ({ ...prev, confirm: undefined }));
                      }}
                      disabled={isSubmittingSignup}
                      error={signupErrors.confirm}
                      autoComplete="new-password"
                    />

                    <button
                      type="submit"
                      className="btn btn-primary"
                      style={{ width: '100%', marginTop: '4px' }}
                      disabled={isSubmittingSignup}
                    >
                      {isSubmittingSignup ? (
                        <>
                          <Loader2 size={16} className="animate-spin" />
                          Creating account...
                        </>
                      ) : (
                        <>
                          <UserPlus size={16} />
                          Create Account
                        </>
                      )}
                    </button>
                  </form>

                  <div
                    style={{
                      borderTop: '1px solid var(--border-subtle)',
                      paddingTop: '16px',
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      flexWrap: 'wrap',
                      gap: '8px',
                      fontSize: '0.8125rem',
                      color: 'var(--text-secondary)',
                    }}
                  >
                    <span>Already have an account?</span>
                    <button
                      type="button"
                      className="auth-link-btn"
                      onClick={() => switchMode('login', signupEmail)}
                      disabled={isSubmittingSignup}
                    >
                      Sign in
                    </button>
                  </div>
                </>
              )}

              {/* FORGOT PASSWORD PAGE */}
              {mode === 'forgot-password' && (
                <>
                  <div>
                    <span className="status-badge violet" style={{ marginBottom: '8px' }}>
                      <Mail size={12} />
                      Account Recovery
                    </span>
                    <h1 style={{ fontSize: '1.35rem', fontWeight: 700, color: 'var(--text-primary)', letterSpacing: '-0.02em' }}>
                      Reset your password
                    </h1>
                    <p style={{ fontSize: '0.84rem', color: 'var(--text-secondary)', marginTop: '4px' }}>
                      Enter your registered email address and we will send password reset instructions via configured SMTP delivery.
                    </p>
                  </div>

                  {forgotSuccessMessage && (
                    <div className="alert-banner info" role="status">
                      <div style={{ display: 'flex', alignItems: 'flex-start', gap: '8px' }}>
                        <CheckCircle2 size={16} style={{ flexShrink: 0, marginTop: '2px' }} />
                        <span>{forgotSuccessMessage}</span>
                      </div>
                    </div>
                  )}

                  {forgotApiError && (
                    <div className="alert-banner error" role="alert">
                      <div style={{ display: 'flex', alignItems: 'flex-start', gap: '8px' }}>
                        <AlertCircle size={16} style={{ flexShrink: 0, marginTop: '2px' }} />
                        <span>{forgotApiError}</span>
                      </div>
                    </div>
                  )}

                  <form onSubmit={handleForgotSubmit} style={{ display: 'flex', flexDirection: 'column', gap: '16px' }} noValidate>
                    <div className="form-group">
                      <label className="input-label" htmlFor="forgot-email">
                        Email Address
                      </label>
                      <input
                        id="forgot-email"
                        type="email"
                        className={`input-field ${forgotFieldError ? 'error' : ''}`}
                        placeholder="developer@example.com"
                        value={forgotEmail}
                        onChange={(e) => {
                          setForgotEmail(e.target.value);
                          setSharedEmail(e.target.value);
                          if (forgotFieldError) setForgotFieldError(null);
                        }}
                        disabled={isSubmittingForgot}
                        autoComplete="email"
                      />
                      {forgotFieldError && <span className="form-error">{forgotFieldError}</span>}
                    </div>

                    <button
                      type="submit"
                      className="btn btn-primary"
                      style={{ width: '100%' }}
                      disabled={isSubmittingForgot}
                    >
                      {isSubmittingForgot ? (
                        <>
                          <Loader2 size={16} className="animate-spin" />
                          Sending request...
                        </>
                      ) : (
                        <>
                          <Mail size={16} />
                          Send Reset Instructions
                        </>
                      )}
                    </button>
                  </form>

                  <div
                    style={{
                      borderTop: '1px solid var(--border-subtle)',
                      paddingTop: '16px',
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      flexWrap: 'wrap',
                      gap: '10px',
                    }}
                  >
                    <button
                      type="button"
                      className="auth-link-btn"
                      onClick={() => switchMode('login', forgotEmail)}
                      disabled={isSubmittingForgot}
                    >
                      <ArrowLeft size={14} />
                      Back to Sign In
                    </button>
                    <button
                      type="button"
                      className="auth-link-btn"
                      onClick={() => switchMode('reset-password')}
                      disabled={isSubmittingForgot}
                    >
                      Have a reset token?
                    </button>
                  </div>
                </>
              )}

              {/* RESET PASSWORD PAGE */}
              {mode === 'reset-password' && (
                <>
                  <div>
                    <span className="status-badge cyan" style={{ marginBottom: '8px' }}>
                      <KeyRound size={12} />
                      Set New Password
                    </span>
                    <h1 style={{ fontSize: '1.35rem', fontWeight: 700, color: 'var(--text-primary)', letterSpacing: '-0.02em' }}>
                      Choose a new password
                    </h1>
                    <p style={{ fontSize: '0.84rem', color: 'var(--text-secondary)', marginTop: '4px' }}>
                      Enter your single-use reset token and choose a new password for your account.
                    </p>
                  </div>

                  {!resetToken.trim() && !resetApiError && (
                    <div className="alert-banner warning">
                      <div style={{ display: 'flex', alignItems: 'flex-start', gap: '8px' }}>
                        <AlertCircle size={16} style={{ flexShrink: 0, marginTop: '2px' }} />
                        <span>
                          No reset token was found in the URL. Open the reset link from your email or paste the token below.
                        </span>
                      </div>
                    </div>
                  )}

                  {resetApiError && (
                    <div className="alert-banner error" role="alert">
                      <div style={{ display: 'flex', alignItems: 'flex-start', gap: '8px', flex: 1 }}>
                        <AlertCircle size={16} style={{ flexShrink: 0, marginTop: '2px' }} />
                        <span>{resetApiError}</span>
                      </div>
                      <button
                        type="button"
                        className="btn btn-secondary"
                        style={{ padding: '5px 10px', fontSize: '0.75rem' }}
                        onClick={() => {
                          clearAuthQueryParamsFromUrl();
                          onResetCompleted?.();
                          switchMode('forgot-password');
                        }}
                      >
                        Request New Link
                      </button>
                    </div>
                  )}

                  <form onSubmit={handleResetSubmit} style={{ display: 'flex', flexDirection: 'column', gap: '14px' }} noValidate>
                    <div className="form-group">
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px' }}>
                        <label className="input-label" htmlFor="reset-token">
                          Reset Token
                        </label>
                        {!editingResetToken && resetToken.trim() && (
                          <button
                            type="button"
                            className="auth-link-btn"
                            style={{ fontSize: '0.75rem' }}
                            onClick={() => setEditingResetToken(true)}
                            disabled={isSubmittingReset}
                          >
                            Edit token
                          </button>
                        )}
                      </div>
                      {!editingResetToken && resetToken.trim() ? (
                        <div
                          className="sub-panel"
                          style={{
                            padding: '10px 12px',
                            display: 'flex',
                            alignItems: 'center',
                            gap: '8px',
                            fontSize: '0.8rem',
                            borderColor: 'var(--border-cyan)',
                          }}
                        >
                          <CheckCircle2 size={15} color="var(--accent-emerald)" style={{ flexShrink: 0 }} />
                          <span style={{ color: 'var(--text-primary)', fontFamily: 'var(--font-mono)', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                            Token loaded from reset link ({resetToken.slice(0, 6)}••••)
                          </span>
                        </div>
                      ) : (
                        <input
                          id="reset-token"
                          type="text"
                          className={`input-field ${resetErrors.token ? 'error' : ''}`}
                          placeholder="Paste your single-use reset token"
                          value={resetToken}
                          onChange={(e) => {
                            setResetToken(e.target.value);
                            if (resetErrors.token) setResetErrors((prev) => ({ ...prev, token: undefined }));
                          }}
                          disabled={isSubmittingReset}
                          autoComplete="off"
                        />
                      )}
                      {resetErrors.token && <span className="form-error">{resetErrors.token}</span>}
                    </div>

                    <PasswordField
                      id="reset-password"
                      label="New Password"
                      value={resetPassword}
                      onChange={(val) => {
                        setResetPassword(val);
                        if (resetErrors.password) setResetErrors((prev) => ({ ...prev, password: undefined }));
                      }}
                      disabled={isSubmittingReset}
                      error={resetErrors.password}
                      autoComplete="new-password"
                      hint="Use at least 8 characters."
                    />

                    <PasswordField
                      id="reset-confirm"
                      label="Confirm New Password"
                      value={resetConfirm}
                      onChange={(val) => {
                        setResetConfirm(val);
                        if (resetErrors.confirm) setResetErrors((prev) => ({ ...prev, confirm: undefined }));
                      }}
                      disabled={isSubmittingReset}
                      error={resetErrors.confirm}
                      autoComplete="new-password"
                    />

                    <button
                      type="submit"
                      className="btn btn-primary"
                      style={{ width: '100%', marginTop: '4px' }}
                      disabled={isSubmittingReset}
                    >
                      {isSubmittingReset ? (
                        <>
                          <Loader2 size={16} className="animate-spin" />
                          Updating password...
                        </>
                      ) : (
                        <>
                          <KeyRound size={16} />
                          Update Password
                        </>
                      )}
                    </button>
                  </form>

                  <div
                    style={{
                      borderTop: '1px solid var(--border-subtle)',
                      paddingTop: '16px',
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      flexWrap: 'wrap',
                      gap: '10px',
                    }}
                  >
                    <button
                      type="button"
                      className="auth-link-btn"
                      onClick={() => {
                        clearAuthQueryParamsFromUrl();
                        onResetCompleted?.();
                        switchMode('login');
                      }}
                      disabled={isSubmittingReset}
                    >
                      <ArrowLeft size={14} />
                      Back to Sign In
                    </button>
                    <button
                      type="button"
                      className="auth-link-btn"
                      onClick={() => {
                        clearAuthQueryParamsFromUrl();
                        onResetCompleted?.();
                        switchMode('forgot-password');
                      }}
                      disabled={isSubmittingReset}
                    >
                      Request a reset link
                    </button>
                  </div>
                </>
              )}
            </div>
          )}

          <div
            style={{
              textAlign: 'center',
              fontSize: '0.74rem',
              color: 'var(--text-muted)',
              lineHeight: 1.5,
            }}
          >
            Local Sentence Transformers (all-MiniLM-L6-v2) • GroqCloud • ChromaDB
          </div>
        </div>
      </main>
    </div>
  );
};
