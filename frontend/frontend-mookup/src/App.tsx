import { Component, Suspense, lazy } from 'react';
import type { ErrorInfo, ReactNode } from 'react';
import { Navigate, Route, Routes, useLocation } from 'react-router-dom';
import Layout from './components/Layout';
import { useAuth } from './contexts/AuthContext';
import Login from './pages/auth/Login';

const Dashboard = lazy(() => import('./pages/dashboard/Dashboard'));
const EstablishmentsList = lazy(() => import('./pages/establishments/EstablishmentsList'));
const EstablishmentNew = lazy(() => import('./pages/establishments/EstablishmentNew'));
const EstablishmentDetails = lazy(() => import('./pages/establishments/EstablishmentDetails'));
const EstablishmentMembers = lazy(() => import('./pages/establishments/EstablishmentMembers'));
const AgentsList = lazy(() => import('./pages/agents/AgentsList'));
const AgentCreate = lazy(() => import('./pages/agents/AgentCreate'));
const AgentConfig = lazy(() => import('./pages/agents/AgentConfig'));
const AgentTools = lazy(() => import('./pages/agents/AgentTools'));
const AgentKnowledge = lazy(() => import('./pages/agents/AgentKnowledge'));
const AgentTest = lazy(() => import('./pages/agents/AgentTest'));
const CallsActive = lazy(() => import('./pages/calls/CallsActive'));
const CallsHistory = lazy(() => import('./pages/calls/CallsHistory'));
const CallDetails = lazy(() => import('./pages/calls/CallDetails'));
const CampaignsList = lazy(() => import('./pages/campaigns/CampaignsList'));
const CampaignNew = lazy(() => import('./pages/campaigns/CampaignNew'));
const CampaignDetails = lazy(() => import('./pages/campaigns/CampaignDetails'));
const LeadsQueue = lazy(() => import('./pages/leads/LeadsQueue'));
const LeadsImport = lazy(() => import('./pages/leads/LeadsImport'));
const HandoffsQueue = lazy(() => import('./pages/handoffs/HandoffsQueue'));
const SettingsProfile = lazy(() => import('./pages/settings/SettingsProfile'));
const SettingsIntegrations = lazy(() => import('./pages/settings/SettingsIntegrations'));
const SettingsApiKeys = lazy(() => import('./pages/settings/SettingsApiKeys'));
const ReportsAnalytics = lazy(() => import('./pages/reports/ReportsAnalytics'));
const ReportsExport = lazy(() => import('./pages/reports/ReportsExport'));

type RouteContentBoundaryProps = {
  children: ReactNode;
  resetKey: string;
};

type RouteContentBoundaryState = {
  error: Error | null;
};

class RouteContentBoundary extends Component<RouteContentBoundaryProps, RouteContentBoundaryState> {
  state: RouteContentBoundaryState = { error: null };

  static getDerivedStateFromError(error: Error): RouteContentBoundaryState {
    return { error };
  }

  componentDidCatch(error: Error, errorInfo: ErrorInfo) {
    console.error('Route content failed to load', error, errorInfo);
  }

  componentDidUpdate(previousProps: RouteContentBoundaryProps) {
    if (previousProps.resetKey !== this.props.resetKey && this.state.error) {
      this.setState({ error: null });
    }
  }

  render() {
    if (this.state.error) {
      return (
        <div className="section">
          <div className="card" role="alert" style={{ color: 'var(--error)' }}>
            <div style={{ marginBottom: 12 }}>Page failed to load.</div>
            <button className="ui-button ui-button--secondary" type="button" onClick={() => window.location.reload()}>
              Try again
            </button>
          </div>
        </div>
      );
    }

    return this.props.children;
  }
}

const RouteLoadingFallback = () => (
  <div className="section">
    <div className="card" role="status" aria-live="polite" style={{ color: 'var(--muted)' }}>
      Loading page...
    </div>
  </div>
);

const RouteContent = ({ children }: { children: ReactNode }) => {
  const location = useLocation();

  return (
    <RouteContentBoundary resetKey={location.pathname}>
      <Suspense fallback={<RouteLoadingFallback />}>{children}</Suspense>
    </RouteContentBoundary>
  );
};

const lazyRoute = (children: ReactNode) => <RouteContent>{children}</RouteContent>;

const ProtectedLayout = () => {
  const location = useLocation();
  const { isAuthenticated, isLoading, workspaceRevision } = useAuth();

  if (isLoading) {
    return (
      <div className="auth-shell">
        <div className="auth-panel" style={{ margin: 'auto' }}>
          Loading session...
        </div>
      </div>
    );
  }

  if (!isAuthenticated) {
    return <Navigate to="/login" replace state={{ from: location }} />;
  }

  return <Layout key={workspaceRevision} />;
};

const UnavailableRoute = ({ label }: { label: string }) => (
  <div className="section">
    <div className="card" style={{ color: 'var(--muted)' }}>
      {label} is not available in the current production contract.
    </div>
  </div>
);

const App = () => {
  return (
    <Routes>
      <Route path="/login" element={<Login />} />
      <Route element={<ProtectedLayout />}>
        <Route path="/" element={<Navigate to="/dashboard" replace />} />
        <Route path="/dashboard" element={lazyRoute(<Dashboard />)} />

        <Route path="/establishments">
          <Route index element={lazyRoute(<EstablishmentsList />)} />
          <Route path="new" element={lazyRoute(<EstablishmentNew />)} />
          <Route path=":id" element={lazyRoute(<EstablishmentDetails />)} />
          <Route path=":id/members" element={lazyRoute(<EstablishmentMembers />)} />
          <Route path=":id/billing" element={<UnavailableRoute label="Establishment billing" />} />
          <Route path=":id/settings" element={lazyRoute(<EstablishmentDetails />)} />
        </Route>

        <Route path="/agents">
          <Route index element={lazyRoute(<AgentsList />)} />
          <Route path="new" element={lazyRoute(<AgentCreate />)} />
          <Route path=":id" element={lazyRoute(<AgentConfig />)} />
          <Route path=":id/config" element={lazyRoute(<AgentConfig />)} />
          <Route path=":id/tools" element={lazyRoute(<AgentTools />)} />
          <Route path=":id/knowledge" element={lazyRoute(<AgentKnowledge />)} />
          <Route path=":id/test" element={lazyRoute(<AgentTest />)} />
        </Route>

        <Route path="/calls">
          <Route index element={lazyRoute(<CallsActive />)} />
          <Route path="history" element={lazyRoute(<CallsHistory />)} />
          <Route path=":id" element={lazyRoute(<CallDetails />)} />
        </Route>

        <Route path="/leads">
          <Route index element={lazyRoute(<LeadsQueue />)} />
          <Route path="import" element={lazyRoute(<LeadsImport />)} />
        </Route>

        <Route path="/campaigns">
          <Route index element={lazyRoute(<CampaignsList />)} />
          <Route path="new" element={lazyRoute(<CampaignNew />)} />
          <Route path=":id" element={lazyRoute(<CampaignDetails />)} />
        </Route>

        <Route path="/handoffs">
          <Route index element={lazyRoute(<HandoffsQueue />)} />
          <Route path=":id" element={lazyRoute(<HandoffsQueue />)} />
        </Route>

        <Route path="/settings">
          <Route index element={lazyRoute(<SettingsProfile />)} />
          <Route path="profile" element={lazyRoute(<SettingsProfile />)} />
          <Route path="integrations" element={lazyRoute(<SettingsIntegrations />)} />
          <Route path="api-keys" element={lazyRoute(<SettingsApiKeys />)} />
        </Route>

        <Route path="/reports">
          <Route index element={lazyRoute(<ReportsAnalytics />)} />
          <Route path="analytics" element={lazyRoute(<ReportsAnalytics />)} />
          <Route path="export" element={lazyRoute(<ReportsExport />)} />
        </Route>

        <Route path="/help/*" element={<Navigate to="/dashboard" replace />} />
      </Route>
      <Route path="*" element={<Navigate to="/dashboard" replace />} />
    </Routes>
  );
};

export default App;
