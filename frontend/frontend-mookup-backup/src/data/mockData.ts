type AgentStatus = 'online' | 'offline' | 'calling' | 'error' | 'paused';

export const kpis = [
  { label: 'Total calls', value: '1,248', trend: '+12%', trendLabel: 'vs last week' },
  { label: 'Resolution rate', value: '87%', trend: '+4%', trendLabel: 'vs target' },
  { label: 'Avg. call cost', value: '$0.42', trend: '-8%', trendLabel: 'vs last month' },
  { label: 'Agents online', value: '14', trend: '+3', trendLabel: 'active now' },
];

export const agentStatuses: Array<{ name: string; status: AgentStatus; calls: number }> = [
  { name: 'Hera', status: 'calling', calls: 82 },
  { name: 'Atlas', status: 'online', calls: 64 },
  { name: 'Morpheus', status: 'paused', calls: 41 },
  { name: 'Echo', status: 'online', calls: 37 },
];

export const recentCalls = [
  {
    id: 'call-001',
    establishment: 'Acme Dental Group',
    agent: 'Hera',
    number: '+1 (555) 010-4421',
    duration: '4m 12s',
    status: 'Completed',
    tier: 'Premium',
  },
  {
    id: 'call-002',
    establishment: 'Nova Health Clinic',
    agent: 'Atlas',
    number: '+1 (555) 019-2044',
    duration: '2m 48s',
    status: 'Completed',
    tier: 'Standard',
  },
  {
    id: 'call-003',
    establishment: 'Urban Eats',
    agent: 'Echo',
    number: '+1 (555) 013-9920',
    duration: '6m 05s',
    status: 'Completed',
    tier: 'Premium',
  },
];

export const establishments = [
  {
    id: 'est-acme-dental',
    name: 'Acme Dental Group',
    cnpj: '12.345.678/0001-90',
    status: 'Active',
    agents: 5,
    cost: '$4,820',
  },
  {
    id: 'est-nova-health',
    name: 'Nova Health Clinic',
    cnpj: '23.456.789/0001-01',
    status: 'Active',
    agents: 3,
    cost: '$3,140',
  },
  {
    id: 'est-urban-eats',
    name: 'Urban Eats',
    cnpj: '34.567.890/0001-12',
    status: 'Review',
    agents: 2,
    cost: '$1,780',
  },
];

export const integrations = [
  {
    name: 'Google Calendar',
    description: 'Schedule visits, callbacks, and reminders directly from call outcomes.',
  },
  {
    name: 'HubSpot CRM',
    description: 'Sync leads, contacts, and pipeline events after every qualified call.',
  },
  {
    name: 'Twilio Voice',
    description: 'Provision numbers and route live call events through the control plane.',
  },
];

export const leadsColumns = [
  { title: 'New', count: 12 },
  { title: 'Qualified', count: 8 },
  { title: 'Scheduled', count: 5 },
  { title: 'Closed', count: 3 },
];
