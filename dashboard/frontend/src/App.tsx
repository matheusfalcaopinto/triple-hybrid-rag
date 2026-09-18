import { lazy, Suspense, useState, useEffect, useCallback } from 'react';
import './index.css';
import { TenantProvider } from './context/TenantContext';
import { useTenant } from './context/useTenant';
import { useAuth } from './context/AuthContext';
import { LoginPage } from './components/LoginPage';
import { Sidebar } from './components/Sidebar';
import { ErrorBoundary } from './components/ErrorBoundary';
import type { Page } from './types';
import type { MetricsResponse } from './hooks/useApi';
import { useMetrics } from './hooks/useApi';

interface ReplayRequest {
  query: string;
  sequence: number;
}

const ConfigPanel = lazy(async () => ({ default: (await import('./components/ConfigPanel')).ConfigPanel }));
const FileUpload = lazy(async () => ({ default: (await import('./components/FileUpload')).FileUpload }));
const QueryInterface = lazy(async () => ({ default: (await import('./components/QueryInterface')).QueryInterface }));
const MetricsDashboard = lazy(async () => ({ default: (await import('./components/MetricsDashboard')).MetricsDashboard }));
const GraphViewer = lazy(async () => ({ default: (await import('./components/GraphViewer')).GraphViewer }));
const DatabaseBrowser = lazy(async () => ({ default: (await import('./components/DatabaseBrowser')).DatabaseBrowser }));
const RagStudio = lazy(async () => ({ default: (await import('./components/RagStudio')).RagStudio }));
const AnalyticsPanel = lazy(async () => ({ default: (await import('./components/AnalyticsPanel')).AnalyticsPanel }));
const BidirectionalChat = lazy(async () => ({ default: (await import('./components/BidirectionalChat')).BidirectionalChat }));
const MemoryPage = lazy(async () => ({ default: (await import('./components/MemoryPage')).MemoryPage }));
const PipelineFlowEditor = lazy(async () => ({ default: (await import('./components/PipelineFlowEditor')).PipelineFlowEditor }));
const WizardFlow = lazy(async () => ({ default: (await import('./components/WizardFlow')).WizardFlow }));
const GPUTelemetry = lazy(async () => ({ default: (await import('./components/GPUTelemetry')).GPUTelemetry }));
const HistoryPanel = lazy(async () => ({ default: (await import('./components/HistoryPanel')).HistoryPanel }));
const ReviewQueue = lazy(async () => ({ default: (await import('./components/ReviewQueue')).ReviewQueue }));
const AdminModelSetup = lazy(async () => ({ default: (await import('./components/AdminModelSetup')).AdminModelSetup }));
const ProvidersPage = lazy(async () => ({ default: (await import('./components/ProvidersPage')).ProvidersPage }));
const ClaimEvidencePage = lazy(async () => ({ default: (await import('./components/ClaimEvidencePage')).ClaimEvidencePage }));
const AdminUsersPage = lazy(async () => ({ default: (await import('./components/AdminUsersPage')).AdminUsersPage }));
const TenantManager = lazy(async () => ({ default: (await import('./components/TenantManager')).TenantManager }));
const ObsidianVaultManager = lazy(async () => ({ default: (await import('./components/ObsidianVaultManager')).ObsidianVaultManager }));
const OntologyReview = lazy(async () => ({ default: (await import('./components/OntologyReview')).default }));
const HTMXDashboard = lazy(async () => ({ default: (await import('./components/HTMXDashboard')).default }));
const OperationsGovernancePage = lazy(async () => ({ default: (await import('./components/OperationsGovernancePage')).OperationsGovernancePage }));

function PageLoading({ page }: { page: Page }) {
  return (
    <div className="page-loading" role="status" aria-live="polite">
      Loading {page.replaceAll('-', ' ')}...
    </div>
  );
}

function PageLoadError() {
  return (
    <div className="page-loading page-loading-error" role="alert">
      <p>Failed to load this page.</p>
      <button type="button" onClick={() => window.location.reload()}>
        Reload page
      </button>
    </div>
  );
}

function AppShell() {
  const [currentPage, setCurrentPage] = useState<Page>('dashboard');
  const [replayRequest, setReplayRequest] = useState<ReplayRequest | null>(null);
  const { tenantId, isReady: isTenantReady } = useTenant();
  const metricsTenantId = isTenantReady && tenantId ? tenantId : null;
  const { data: metrics, fetchMetrics } = useMetrics(metricsTenantId);

  const loadMetrics = useCallback(() => {
    if (!metricsTenantId) return;
    fetchMetrics();
  }, [fetchMetrics, metricsTenantId]);

  useEffect(() => {
    if (!metricsTenantId) return undefined;
    loadMetrics();
    const interval = setInterval(loadMetrics, 30000);
    return () => clearInterval(interval);
  }, [loadMetrics, metricsTenantId]);

  const handleHistoryReplay = useCallback((query: string) => {
    setReplayRequest((previous) => ({
      query,
      sequence: (previous?.sequence ?? 0) + 1,
    }));
    setCurrentPage('retrieval');
  }, []);

  const renderPage = () => {
    switch (currentPage) {
      case 'dashboard':
        return <MetricsDashboard metrics={metrics as MetricsResponse | null} onRefresh={loadMetrics} />;
      case 'config':
        return <ConfigPanel />;
      case 'ingestion':
        return <FileUpload />;
      case 'retrieval':
        return <QueryInterface replayRequest={replayRequest} />;
      case 'rag-studio':
        return <RagStudio />;
      case 'database':
        return <DatabaseBrowser />;
      case 'graph':
        return <GraphViewer />;
      case 'analytics':
        return <AnalyticsPanel />;
      case 'pipeline':
        return <PipelineFlowEditor />;
      case 'chat':
        return <BidirectionalChat />;
      case 'memory':
        return <MemoryPage />;
      case 'history':
        return <HistoryPanel onReplay={handleHistoryReplay} />;
      case 'review':
        return <ReviewQueue />;
      case 'gpu':
        return <GPUTelemetry />;
      case 'wizard':
        return <WizardFlow />;
      case 'admin-models':
        return <AdminModelSetup />;
      case 'providers':
        return <ProvidersPage />;
      case 'claim-evidence':
        return <ClaimEvidencePage />;
      case 'admin-users':
        return <AdminUsersPage />;
      case 'tenants':
        return <TenantManager />;
      case 'obsidian-vault':
        return <ObsidianVaultManager />;
      case 'ontology-review':
        return <OntologyReview />;
      case 'htmx':
        return <HTMXDashboard />;
      case 'operations':
        return <OperationsGovernancePage />;
      default:
        return <MetricsDashboard metrics={metrics as MetricsResponse | null} onRefresh={loadMetrics} />;
    }
  };

  return (
      <div className="app-layout">
        <Sidebar currentPage={currentPage} onNavigate={setCurrentPage} />
        <main className="main-content">
          <ErrorBoundary
            key={currentPage}
            fallback={<PageLoadError />}
          >
            <Suspense fallback={<PageLoading page={currentPage} />}>
              {renderPage()}
            </Suspense>
          </ErrorBoundary>
        </main>
      </div>
  );
}

export default function App() {
  const { user, isLoading } = useAuth();

  if (isLoading) {
    return <div className="app-loading">Loading...</div>;
  }

  if (!user) {
    return <LoginPage />;
  }

  return (
    <TenantProvider>
      <AppShell />
    </TenantProvider>
  );
}
