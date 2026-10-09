import { FormEvent, useState } from 'react';
import { Navigate, useLocation, useNavigate } from 'react-router-dom';
import { Lock, Mail, ShieldCheck } from 'lucide-react';
import { useAuth } from '../../contexts/AuthContext';
import { ApiError } from '../../api/client';
import { Button } from '../../components/ui/button';
import { Input } from '../../components/ui/input';
import { Label } from '../../components/ui/label';
import './auth.css';

const Login = () => {
  const navigate = useNavigate();
  const location = useLocation();
  const { login, isAuthenticated } = useAuth();
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);

  const from = (location.state as { from?: { pathname?: string } } | null)?.from?.pathname || '/dashboard';

  if (isAuthenticated) {
    return <Navigate to={from} replace />;
  }

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setError(null);
    setIsSubmitting(true);

    try {
      await login(email, password);
      navigate(from, { replace: true });
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        setError('Invalid email or password.');
      } else {
        setError('Unable to sign in. Check the API connection and try again.');
      }
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <div className="auth-shell">
      <div className="auth-grid">
        <aside className="auth-visual">
          <div className="auth-visual__overlay">
            <div className="auth-visual__brand">
              <span className="auth-logo">Pulse</span>
              <span className="auth-tag">AI Telephony Platform</span>
            </div>
            <div className="auth-visual__headline">
              <h2>Voice operations control plane</h2>
              <p>
                Sign in to view establishments, agents, calls, transcripts, and
                call-engine status from the control-plane API.
              </p>
            </div>
            <ul className="auth-visual__highlights">
              <li>
                <ShieldCheck size={18} />
                Access is protected by control-plane bearer tokens
              </li>
            </ul>
          </div>
        </aside>
        <section className="auth-panel">
          <header className="auth-panel__header">
            <h1>Welcome back</h1>
            <p>Log in with a control-plane account.</p>
          </header>
          <form className="auth-form" autoComplete="on" onSubmit={handleSubmit}>
            <Label className="input-field">
              <Mail size={18} />
              <Input
                placeholder="Work email"
                type="email"
                value={email}
                onChange={(event) => setEmail(event.target.value)}
                required
              />
            </Label>
            <Label className="input-field">
              <Lock size={18} />
              <Input
                placeholder="Password"
                type="password"
                value={password}
                onChange={(event) => setPassword(event.target.value)}
                required
                minLength={8}
              />
            </Label>
            {error && (
              <div role="alert" style={{ color: 'var(--error)', fontSize: 14 }}>
                {error}
              </div>
            )}
            <Button type="submit" disabled={isSubmitting}>
              {isSubmitting ? 'Signing in...' : 'Sign in'}
            </Button>
          </form>
          <footer className="auth-panel__footer">
            <p>Having issues? Contact your control-plane administrator.</p>
          </footer>
        </section>
      </div>
    </div>
  );
};

export default Login;
