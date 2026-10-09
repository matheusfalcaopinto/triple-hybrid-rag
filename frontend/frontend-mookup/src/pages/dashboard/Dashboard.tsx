import { Loader2, PhoneCall } from 'lucide-react';
import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Area, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { useCalls } from '../../api/hooks/useCalls';
import { useCallVolume, useKPIs } from '../../api/hooks/useDashboard';
import { useSSE } from '../../api/hooks/useSSE';
import { StatusBadge, type StatusKey } from '../../components/StatusBadge';
import { Badge } from '../../components/ui/badge';
import { Button } from '../../components/ui/button';
import { Card, CardContent, CardHeader, CardTitle } from '../../components/ui/card';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '../../components/ui/table';
import { config } from '../../config';
import { useEstablishmentId } from '../../contexts';
import { agentStatuses as mockAgentStatuses, kpis as mockKpis, recentCalls as mockRecentCalls } from '../../data/mockData';

// Fallback activity data for mock mode
const mockActivityData = [
  { name: '00h', calls: 12 },
  { name: '04h', calls: 28 },
  { name: '08h', calls: 66 },
  { name: '12h', calls: 102 },
  { name: '16h', calls: 96 },
  { name: '20h', calls: 58 },
  { name: '24h', calls: 44 },
];

const Dashboard = () => {
  const navigate = useNavigate();
  const [chartRange, setChartRange] = useState<'24h' | '7d' | '30d'>('24h');
  const [chartWidth, setChartWidth] = useState(0);
  
  const useMock = config.enableMockData;
  const establishmentId = useEstablishmentId();

  // API hooks stay mounted, but they do not fetch while the mockup is in local mock mode.
  const { data: kpisData, isLoading: kpisLoading, error: kpisError } = useKPIs(!useMock);
  const { data: recentCallsData, error: recentCallsError } = useCalls({ page_size: 10 }, !useMock);
  const { data: volumeData, isLoading: volumeLoading, error: volumeError, refetch: refetchVolume } = useCallVolume(chartRange, !useMock);

  // Real-time updates via SSE
  useSSE({ channels: ['dashboard', 'calls'], enabled: !useMock });
  const kpis = useMock ? mockKpis : (kpisData || []);
  const agentStatuses = useMock ? mockAgentStatuses : [];
  const recentCalls = useMock 
    ? mockRecentCalls.map((call) => ({
        id: call.id,
        date: '-',
        agent: call.agent,
        number: call.number,
        duration: call.duration,
        status: call.status,
      }))
    : (recentCallsData?.items.map(c => ({
        id: c.id,
        date: c.started_at ? new Date(c.started_at).toLocaleString() : '-',
        agent: c.agent_name || c.agent_id || '-',
        number: c.from_number,
        duration: c.duration_seconds != null ? `${Math.floor(c.duration_seconds / 60)}m ${c.duration_seconds % 60}s` : '-',
        status: c.status === 'completed' ? 'Completed' : c.status,
      })) || []);
  const activityData = useMock
    ? mockActivityData
    : (volumeData?.map((point) => ({
        name: new Date(point.timestamp).toLocaleString('en-US', chartRange === '24h'
          ? { hour: '2-digit', hour12: false, timeZone: 'UTC' }
          : { month: 'short', day: 'numeric', timeZone: 'UTC' }),
        calls: point.value,
      })) || []);
  const chartDescription = `Call volume: ${activityData.reduce((sum, point) => sum + point.calls, 0)} calls in ${activityData.length} UTC ${chartRange === '24h' ? 'hour' : 'day'} buckets`;
  const realModeBlocked = !useMock && !establishmentId;

  return (
    <div className="dashboard-page">
      <div className="dashboard-grid">
        {realModeBlocked ? (
          <Card className="dashboard-card">
            <CardContent className="flex items-center justify-center h-24">
              No establishment selected
            </CardContent>
          </Card>
        ) : kpisError && !useMock ? (
          <Card className="dashboard-card">
            <CardContent className="flex items-center justify-center h-24">
              Failed to load dashboard KPIs
            </CardContent>
          </Card>
        ) : kpisLoading && !useMock ? (
          <Card className="dashboard-card">
            <CardContent className="flex items-center justify-center h-24">
              <Loader2 className="animate-spin" />
            </CardContent>
          </Card>
        ) : kpis.length === 0 ? (
          <Card className="dashboard-card">
            <CardContent className="flex items-center justify-center h-24">
              No KPI data available
            </CardContent>
          </Card>
        ) : (
          kpis.map((item) => (
            <Card key={item.label} className="dashboard-card">
              <CardHeader className="dashboard-card__header">
                <CardTitle>{item.label}</CardTitle>
                <Badge variant="info">Live</Badge>
              </CardHeader>
              <CardContent className="dashboard-card__content">
                <div className="dashboard-card__value">{item.value}</div>
                <span className="kpi-trend">
                  {item.trend} · {item.trend_label}
                </span>
              </CardContent>
            </Card>
          ))
        )}
      </div>

      <Card className="dashboard-chart">
        <CardHeader className="dashboard-card__header">
          <div>
            <CardTitle>Activity ({chartRange})</CardTitle>
            <small>UTC buckets · includes current {chartRange === '24h' ? 'hour' : 'day'}</small>
          </div>
          <div className="dashboard-range">
            {(['24h', '7d', '30d'] as const).map((range) => (
              <Button
                key={range}
                variant={range === chartRange ? 'secondary' : 'ghost'}
                size="sm"
                type="button"
                aria-pressed={range === chartRange}
                onClick={() => setChartRange(range)}
              >
                {range}
              </Button>
            ))}
          </div>
        </CardHeader>
        <CardContent className="dashboard-chart__canvas">
          {realModeBlocked ? (
            <p>No establishment selected</p>
          ) : volumeError && !useMock ? (
            <div role="alert">
              <p>Failed to load call activity</p>
              <Button variant="outline" onClick={() => refetchVolume()}>Retry activity</Button>
            </div>
          ) : volumeLoading && !useMock ? (
            <p role="status">Loading call activity...</p>
          ) : (
          <ResponsiveContainer
            width="100%"
            height="100%"
            onResize={(width) => setChartWidth(Math.round(width))}
          >
            {/* Recharts 2 preserves stale tooltip coordinates across resize. */}
            <LineChart key={`${chartWidth}-${chartRange}`} data={activityData} role="img" aria-label={chartDescription}>
              <defs>
                <linearGradient id="colorCalls" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#6366f1" stopOpacity={0.8} />
                  <stop offset="95%" stopColor="#6366f1" stopOpacity={0} />
                </linearGradient>
              </defs>
              <XAxis dataKey="name" stroke="rgba(148,163,184,0.5)" />
              <YAxis stroke="rgba(148,163,184,0.5)" allowDecimals={false} />
              <Tooltip cursor={{ stroke: 'rgba(99,102,241,0.4)' }} />
              <Area type="monotone" dataKey="calls" stroke="#6366f1" fill="url(#colorCalls)" />
              <Line type="monotone" dataKey="calls" stroke="#818cf8" strokeWidth={2} dot={false} />
            </LineChart>
          </ResponsiveContainer>
          )}
        </CardContent>
      </Card>

      <div className="dashboard-columns">
        <Card className="dashboard-panel">
          <CardHeader className="dashboard-card__header">
            <CardTitle>Agent status</CardTitle>
          </CardHeader>
          <CardContent className="dashboard-agent-list">
            {agentStatuses.length === 0 ? (
              <div className="timeline-item">
                <strong>No agent utilization feed</strong>
                <p>The current backend does not expose agent utilization for this dashboard.</p>
              </div>
            ) : agentStatuses.map((agent) => (
              <div key={agent.name} className="dashboard-agent">
                <div className="dashboard-agent__meta">
                  <div className="dashboard-agent__avatar" />
                  <div>
                    <strong>{agent.name}</strong>
                    <div>{agent.calls} calls today</div>
                  </div>
                </div>
                <StatusBadge status={agent.status as StatusKey} />
              </div>
            ))}
          </CardContent>
        </Card>

        <Card className="dashboard-panel">
          <CardHeader className="dashboard-card__header">
            <CardTitle>Alerts</CardTitle>
          </CardHeader>
          <CardContent className="dashboard-alerts">
            {useMock ? (
              <>
                <div className="timeline-item">
                  <strong>Budget alert</strong>
                  <p>Premium tier usage trending +18% vs forecast.</p>
                </div>
                <div className="timeline-item">
                  <strong>Training suggestion</strong>
                  <p>Agent Hera is experiencing higher dispute rates.</p>
                </div>
                <div className="timeline-item">
                  <strong>Incident</strong>
                  <p>Twilio latency recovered at 04:22 UTC.</p>
                </div>
              </>
            ) : (
              <div className="timeline-item">
                <strong>No alert feed configured</strong>
                <p>Alerts are not part of the current production dashboard contract.</p>
              </div>
            )}
          </CardContent>
        </Card>
      </div>

      <Card className="dashboard-table">
        <CardHeader className="dashboard-card__header">
          <CardTitle>Recent calls</CardTitle>
          <Button variant="ghost" size="sm" onClick={() => navigate('/calls/history')}>
            <PhoneCall size={14} /> View all
          </Button>
        </CardHeader>
        <CardContent className="table-scroll">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Date</TableHead>
                <TableHead>Agent</TableHead>
                <TableHead>Number</TableHead>
                <TableHead>Duration</TableHead>
                <TableHead>Status</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {recentCallsError && !useMock ? (
                <TableRow>
                  <TableCell colSpan={5}>Failed to load recent calls</TableCell>
                </TableRow>
              ) : recentCalls.length === 0 ? (
                <TableRow>
                  <TableCell colSpan={5}>No recent calls found</TableCell>
                </TableRow>
              ) : recentCalls.map((call) => (
                <TableRow key={call.id}>
                  <TableCell>{call.date}</TableCell>
                  <TableCell>{call.agent}</TableCell>
                  <TableCell>{call.number}</TableCell>
                  <TableCell>{call.duration}</TableCell>
                  <TableCell>
                    <Badge variant="success">{call.status}</Badge>
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </CardContent>
      </Card>
    </div>
  );
};

export default Dashboard;
