import { useState, useEffect, useCallback } from 'react';
import './index.css';
import { TenantProvider } from './context/TenantContext';
import { useTenant } from './context/useTenant';
import { useAuth } from './context/AuthContext';
import { LoginPage } from './components/LoginPage';
import { Sidebar } from './components/Sidebar';
import { ConfigPanel } from './components/ConfigPanel';
import { FileUpload } from './components/FileUpload';
import { QueryInterface } from './components/QueryInterface';
import { MetricsDashboard } from './components/MetricsDashboard';
import { GraphViewer } from './components/GraphViewer';
import { DatabaseBrowser } from './components/DatabaseBrowser';
import { RagStudio } from './components/RagStudio';
import { AnalyticsPanel } from './components/AnalyticsPanel';
import { BidirectionalChat } from './components/BidirectionalChat';
import { PipelineFlowEditor } from './components/PipelineFlowEditor';
import { WizardFlow } from './components/WizardFlow';
import { GPUTelemetry } from './components/GPUTelemetry';
import { HistoryPanel } from './components/HistoryPanel';
import { ReviewQueue } from './components/ReviewQueue';
import { AdminModelSetup } from './components/AdminModelSetup';
import { ProvidersPage } from './components/ProvidersPage';
import { ClaimEvidencePage } from './components/ClaimEvidencePage';
import type { Page } from './types';
import type { MetricsResponse } from './hooks/useApi';
import { useMetrics } from './hooks/useApi';

interface ReplayRequest {
  query: string;
  sequence: number;
}

function AppContent() {
  const { user, isLoading } = useAuth();
  const [currentPage, setCurrentPage] = useState<Page>('dashboard');
  const [replayRequest, setReplayRequest] = useState<ReplayRequest | null>(null);
  const { tenantId } = useTenant();
  const { data: metrics, fetchMetrics } = useMetrics(tenantId);

  const loadMetrics = useCallback(() => {
    fetchMetrics();
  }, [fetchMetrics]);

  useEffect(() => {
    if (!user) return;
    loadMetrics();
    const interval = setInterval(loadMetrics, 30000);
    return () => clearInterval(interval);
  }, [loadMetrics, user]);

  const handleHistoryReplay = useCallback((query: string) => {
    setReplayRequest((previous) => ({
      query,
      sequence: (previous?.sequence ?? 0) + 1,
    }));
    setCurrentPage('retrieval');
  }, []);

  if (isLoading) {
    return <div className="app-loading">Loading...</div>;
  }

  if (!user) {
    return <LoginPage />;
  }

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
      default:
        return <MetricsDashboard metrics={metrics as MetricsResponse | null} onRefresh={loadMetrics} />;
    }
  };

  return (
      <div className="app-layout">
        <Sidebar currentPage={currentPage} onNavigate={setCurrentPage} />
        <main className="main-content">
          {renderPage()}
        </main>
      </div>
  );
}

export default function App() {
  return (
    <TenantProvider>
      <AppContent />
    </TenantProvider>
  );
}
