import { useState } from 'react';
import { useAuth } from '../context/AuthContext';

export function LoginPage() {
    const { login } = useAuth();
    const [email, setEmail] = useState('');
    const [password, setPassword] = useState('');
    const [isLoggingIn, setIsLoggingIn] = useState(false);
    const [formError, setFormError] = useState<string | null>(null);

    const handleSubmit = async (e: React.FormEvent) => {
        e.preventDefault();
        setFormError(null);
        setIsLoggingIn(true);
        try {
            await login(email, password);
        } catch (err) {
            setFormError(err instanceof Error ? err.message : 'Connection failed');
        } finally {
            setIsLoggingIn(false);
        }
    };

    const centered: React.CSSProperties = {
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
    };

    return (
        <div style={{
            ...centered,
            minHeight: '100vh',
            width: '100%',
            backgroundColor: 'var(--color-bg-primary)',
            fontFamily: 'var(--font-family)',
        }}>
            <div style={{
                width: '100%',
                maxWidth: 420,
                padding: 'var(--space-8)',
                background: 'var(--color-bg-glass)',
                backdropFilter: 'blur(20px)',
                border: '1px solid var(--color-border)',
                borderRadius: 'var(--radius-xl)',
                boxShadow: 'var(--shadow-xl), 0 0 60px rgba(0,0,0,0.5)',
                animation: 'fadeIn 0.3s ease-out',
            }}>
                <div style={{
                    textAlign: 'center',
                    marginBottom: 'var(--space-8)',
                }}>
                    <h1 style={{
                        fontSize: 'var(--text-2xl)',
                        fontWeight: 700,
                        background: 'var(--color-accent-gradient)',
                        WebkitBackgroundClip: 'text',
                        WebkitTextFillColor: 'transparent',
                        backgroundClip: 'text',
                        marginBottom: 'var(--space-2)',
                    }}>
                        Triple-Hybrid-RAG
                    </h1>
                    <p style={{
                        fontSize: 'var(--text-sm)',
                        color: 'var(--color-text-tertiary)',
                    }}>
                        Dashboard
                    </p>
                </div>

                {formError && (
                    <div className="error-message" style={{
                        display: 'flex',
                        alignItems: 'center',
                        gap: 'var(--space-3)',
                        padding: 'var(--space-4)',
                        marginBottom: 'var(--space-6)',
                        background: 'rgba(239, 68, 68, 0.1)',
                        border: '1px solid rgba(239, 68, 68, 0.3)',
                        borderRadius: 'var(--radius-lg)',
                        color: 'var(--color-error)',
                        fontSize: 'var(--text-sm)',
                    }}>
                        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" style={{ flexShrink: 0 }} aria-hidden="true">
                            <title>Error</title>
                            <circle cx="12" cy="12" r="10" />
                            <line x1="15" y1="9" x2="9" y2="15" />
                            <line x1="9" y1="9" x2="15" y2="15" />
                        </svg>
                        <span>{formError}</span>
                    </div>
                )}

                <form className="login-form" onSubmit={handleSubmit}>
                    <div style={{ marginBottom: 'var(--space-5)' }}>
                        <label
                            htmlFor="email"
                            style={{
                                display: 'block',
                                fontSize: 'var(--text-sm)',
                                fontWeight: 500,
                                color: 'var(--color-text-secondary)',
                                marginBottom: 'var(--space-2)',
                            }}
                        >
                            Email
                        </label>
                        <input
                            id="email"
                            name="email"
                            type="email"
                            autoComplete="email"
                            required
                            value={email}
                            onChange={(e) => setEmail(e.target.value)}
                            placeholder="you@example.com"
                            style={{
                                width: '100%',
                                padding: 'var(--space-3) var(--space-4)',
                                background: 'var(--color-bg-tertiary)',
                                border: '1px solid var(--color-border)',
                                borderRadius: 'var(--radius-md)',
                                color: 'var(--color-text-primary)',
                                fontSize: 'var(--text-base)',
                                fontFamily: 'var(--font-family)',
                                outline: 'none',
                                transition: 'border-color 150ms ease, box-shadow 150ms ease',
                                boxSizing: 'border-box',
                            }}
                            onFocus={(e) => {
                                e.target.style.borderColor = 'var(--color-accent-primary)';
                                e.target.style.boxShadow = '0 0 0 3px rgba(99, 102, 241, 0.2)';
                            }}
                            onBlur={(e) => {
                                e.target.style.borderColor = 'var(--color-border)';
                                e.target.style.boxShadow = 'none';
                            }}
                        />
                    </div>

                    <div style={{ marginBottom: 'var(--space-6)' }}>
                        <label
                            htmlFor="password"
                            style={{
                                display: 'block',
                                fontSize: 'var(--text-sm)',
                                fontWeight: 500,
                                color: 'var(--color-text-secondary)',
                                marginBottom: 'var(--space-2)',
                            }}
                        >
                            Password
                        </label>
                        <input
                            id="password"
                            name="password"
                            type="password"
                            autoComplete="current-password"
                            required
                            value={password}
                            onChange={(e) => setPassword(e.target.value)}
                            placeholder="Enter your password"
                            style={{
                                width: '100%',
                                padding: 'var(--space-3) var(--space-4)',
                                background: 'var(--color-bg-tertiary)',
                                border: '1px solid var(--color-border)',
                                borderRadius: 'var(--radius-md)',
                                color: 'var(--color-text-primary)',
                                fontSize: 'var(--text-base)',
                                fontFamily: 'var(--font-family)',
                                outline: 'none',
                                transition: 'border-color 150ms ease, box-shadow 150ms ease',
                                boxSizing: 'border-box',
                            }}
                            onFocus={(e) => {
                                e.target.style.borderColor = 'var(--color-accent-primary)';
                                e.target.style.boxShadow = '0 0 0 3px rgba(99, 102, 241, 0.2)';
                            }}
                            onBlur={(e) => {
                                e.target.style.borderColor = 'var(--color-border)';
                                e.target.style.boxShadow = 'none';
                            }}
                        />
                    </div>

                    <button
                        type="submit"
                        disabled={isLoggingIn}
                        style={{
                            width: '100%',
                            display: 'inline-flex',
                            alignItems: 'center',
                            justifyContent: 'center',
                            gap: 'var(--space-2)',
                            padding: 'var(--space-3) var(--space-5)',
                            fontSize: 'var(--text-sm)',
                            fontWeight: 600,
                            borderRadius: 'var(--radius-lg)',
                            border: 'none',
                            cursor: isLoggingIn ? 'not-allowed' : 'pointer',
                            background: isLoggingIn
                                ? 'var(--color-bg-elevated)'
                                : 'var(--color-accent-gradient)',
                            color: isLoggingIn ? 'var(--color-text-muted)' : 'white',
                            boxShadow: isLoggingIn ? 'none' : 'var(--shadow-md)',
                            transition: 'all 150ms ease',
                            opacity: isLoggingIn ? 0.7 : 1,
                        }}
                    >
                        {isLoggingIn ? (
                            <>
                                <span
                                    style={{
                                        width: 18,
                                        height: 18,
                                        border: '2px solid var(--color-bg-tertiary)',
                                        borderTopColor: 'var(--color-text-muted)',
                                        borderRadius: 'var(--radius-full)',
                                        display: 'inline-block',
                                        animation: 'spin 0.8s linear infinite',
                                    }}
                                />
                                Signing in...
                            </>
                        ) : (
                            'Sign In'
                        )}
                    </button>
                </form>
            </div>
        </div>
    );
}
