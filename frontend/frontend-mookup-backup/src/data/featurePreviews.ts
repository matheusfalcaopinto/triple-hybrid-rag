export interface FeaturePreviewSection {
  title: string;
  items: string[];
}

export interface FeaturePreview {
  title: string;
  subtitle: string;
  description: string;
  highlights: string[];
  sections: FeaturePreviewSection[];
  ctaLabel?: string;
}

const createPreview = (title: string, subtitle = 'Mock interaction blueprint'): FeaturePreview => ({
  title,
  subtitle,
  description:
    'This preview shows the intended workflow and user-facing states for the backup mockup surface.',
  highlights: ['Uses local mock content only', 'Preserves the backup control-center flow', 'Ready for later API integration'],
  sections: [
    {
      title: 'Primary flow',
      items: ['Open the action from the current page', 'Review the staged inputs', 'Confirm the resulting state'],
    },
    {
      title: 'Implementation notes',
      items: ['Keep the UI behind the control-plane boundary', 'Replace mock values when live endpoints exist'],
    },
  ],
  ctaLabel: 'Close preview',
});

export const featurePreviews: Record<string, FeaturePreview> = {
  default: createPreview('Feature preview'),
  'notifications-center': createPreview('Notifications center', 'Live alert triage'),
  'auth-login': createPreview('Authentication flow', 'Secure operator sign-in'),
  'auth-reset': createPreview('Password recovery', 'Reset link delivery'),
  'dashboard-activity-range': createPreview('Dashboard activity range', 'Compare call volume windows'),
  'dashboard-agent-monitor': createPreview('Agent monitor', 'Live agent health view'),
  'alerts-snooze': createPreview('Alert snooze', 'Temporary alert suppression'),
  'dashboard-recent-calls': createPreview('Recent calls', 'Call list drilldown'),
  'establishment-create': createPreview('Create establishment', 'Account onboarding'),
  'establishment-filters': createPreview('Establishment filters', 'Search and segment accounts'),
  'establishment-bulk': createPreview('Bulk establishment actions', 'Batch account operations'),
  'establishment-manage': createPreview('Manage establishment', 'Operational account controls'),
  'establishment-activation-pdf': createPreview('Activation PDF', 'Launch checklist export'),
  'establishment-tab-overview': createPreview('Establishment overview', 'Account summary tab'),
  'establishment-tab-agents': createPreview('Establishment agents', 'Assigned agent inventory'),
  'establishment-tab-billing': createPreview('Establishment billing', 'Usage and invoice summary'),
  'establishment-tab-settings': createPreview('Establishment settings', 'Account configuration'),
  'establishment-add-agent': createPreview('Add agent', 'Assign a voice agent'),
  'establishment-billing-download': createPreview('Billing download', 'Invoice export'),
  'establishment-budget-config': createPreview('Budget configuration', 'Spend guardrails'),
  'agents-new': createPreview('New agent', 'Agent setup wizard'),
  'agents-filters': createPreview('Agent filters', 'Segment voice agents'),
  'agents-configure': createPreview('Agent configuration', 'Tune behavior and routing'),
  'knowledge-levels': createPreview('Knowledge levels', 'Content priority controls'),
  'knowledge-upload': createPreview('Knowledge upload', 'Document ingestion staging'),
  'agent-integration-add': createPreview('Add integration', 'Connect a tool provider'),
  'agent-integration-configure': createPreview('Configure integration', 'Tool settings'),
  'agent-mcp-builder': createPreview('MCP builder', 'Custom command blueprint'),
  'agent-test-download': createPreview('Download agent test', 'Export test transcript'),
  'calls-intervene': createPreview('Live call intervention', 'Supervisor assist mode'),
  'calls-export': createPreview('Calls export', 'Filtered call history download'),
  'call-download-audio': createPreview('Download call audio', 'Recording export'),
  'leads-import-csv': createPreview('Lead CSV import', 'Batch lead upload'),
  'leads-download-report': createPreview('Lead import report', 'Import result export'),
  'reports-view-invoices': createPreview('Invoices', 'Cost report support files'),
  'reports-create-template': createPreview('Create report template', 'Reusable report setup'),
  'reports-schedule-export': createPreview('Schedule export', 'Automated delivery'),
  'reports-configure-destinations': createPreview('Configure destinations', 'Report delivery targets'),
  'reports-download-now': createPreview('Download report', 'Immediate export'),
  'reports-select-metrics': createPreview('Select metrics', 'Report field picker'),
  'settings-save-profile': createPreview('Save profile', 'Operator preferences'),
  'settings-connect-integration': createPreview('Connect integration', 'Workspace connection flow'),
  'settings-manage-integration': createPreview('Manage integration', 'Connection maintenance'),
  'settings-generate-key': createPreview('Generate API key', 'Scoped credential creation'),
  'settings-open-terminal': createPreview('Open terminal', 'MCP diagnostics console'),
  'help-docs-category': createPreview('Help category', 'Documentation navigation'),
  'help-submit-ticket': createPreview('Submit support ticket', 'Support request flow'),
};
