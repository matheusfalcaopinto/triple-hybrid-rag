import { useEffect, useMemo, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { useLeads, useUpdateLead } from '../../api/hooks/useLeads';
import { Button } from '../../components/ui/button';
import { Input } from '../../components/ui/input';
import { Loader2, AlertCircle, Search, Users, Phone } from 'lucide-react';
import type { LeadStatus, Lead } from '../../api/types';
import { useEstablishmentId } from '../../contexts/AuthContext';

const statusColumns: { status: LeadStatus; title: string; color: string }[] = [
  { status: 'new', title: 'New', color: 'var(--primary)' },
  { status: 'contacted', title: 'Contacted', color: 'var(--info)' },
  { status: 'qualified', title: 'Qualified', color: 'var(--success)' },
  { status: 'converted', title: 'Converted', color: 'var(--success)' },
  { status: 'not_interested', title: 'Not interested', color: 'var(--warning)' },
  { status: 'invalid', title: 'Invalid', color: 'var(--danger)' },
  { status: 'do_not_call', title: 'Do not call', color: 'var(--danger)' },
];

const PAGE_SIZE = 100;

type LeadsPageData = {
  items: Lead[];
  total?: number | null;
  limit?: number | null;
  offset?: number | null;
};

const LeadsQueue = () => {
  const navigate = useNavigate();
  const establishmentId = useEstablishmentId();
  const [searchQuery, setSearchQuery] = useState('');
  const [selectedLeadId, setSelectedLeadId] = useState<string | null>(null);
  const [page, setPage] = useState(0);

  const offset = page * PAGE_SIZE;

  const { data, isLoading, error, refetch } = useLeads({
    limit: PAGE_SIZE,
    offset,
  });

  const updateLead = useUpdateLead();

  useEffect(() => {
    setPage(0);
    setSelectedLeadId(null);
  }, [establishmentId]);

  const pageData = data as LeadsPageData | undefined;
  const leads = pageData?.items ?? [];
  const totalLeads = pageData?.total ?? leads.length;
  const serverLimit = pageData?.limit ?? PAGE_SIZE;
  const serverOffset = pageData?.offset ?? offset;
  const showingStart = totalLeads === 0 ? 0 : serverOffset + 1;
  const showingEnd = Math.min(serverOffset + leads.length, totalLeads);
  const canGoPrevious = serverOffset > 0;
  const canGoNext = serverOffset + serverLimit < totalLeads;
  const selectedLead = useMemo(
    () => leads.find((lead) => lead.id === selectedLeadId) ?? null,
    [leads, selectedLeadId]
  );

  const leadsByStatus = useMemo(() => {
    const grouped: Record<LeadStatus, Lead[]> = {
      new: [],
      contacted: [],
      qualified: [],
      converted: [],
      not_interested: [],
      invalid: [],
      do_not_call: [],
    };

    leads.forEach((lead) => {
      if (grouped[lead.status]) {
        // Apply search filter
        if (searchQuery) {
          const query = searchQuery.toLowerCase();
          const matchesName = lead.name?.toLowerCase().includes(query);
          const matchesPhone = lead.phone_e164.toLowerCase().includes(query);
          const matchesEmail = lead.email?.toLowerCase().includes(query);
          if (!matchesName && !matchesPhone && !matchesEmail) {
            return;
          }
        }
        grouped[lead.status].push(lead);
      }
    });

    return grouped;
  }, [leads, searchQuery]);

  const handleStatusChange = (lead: Lead, newStatus: LeadStatus) => {
    updateLead.mutate(
      { id: lead.id, data: { status: newStatus } },
      { onSuccess: () => refetch() }
    );
  };

  if (isLoading) {
    return (
      <div className="section">
        <div className="card" style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', padding: '48px' }}>
          <Loader2 className="animate-spin" size={32} style={{ color: 'var(--primary)' }} />
          <span style={{ marginLeft: 12 }}>Loading leads...</span>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="section">
        <div className="card" style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', padding: '48px', flexDirection: 'column', gap: 16 }}>
          <AlertCircle size={32} style={{ color: 'var(--danger)' }} />
          <span>Failed to load leads</span>
          <Button onClick={() => refetch()}>Retry</Button>
        </div>
      </div>
    );
  }

  return (
    <div className="section">
      <div className="section-title">
        <h2>
          <Users size={20} style={{ marginRight: 8 }} />
          Leads pipeline
        </h2>
        <div className="leads-toolbar">
          <div className="leads-search">
            <Search size={16} style={{ position: 'absolute', left: 10, top: '50%', transform: 'translateY(-50%)', color: 'var(--muted)' }} />
            <Input
              placeholder="Search current page..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              style={{ paddingLeft: 32 }}
              aria-label="Search current page leads"
            />
            <div style={{ color: 'var(--muted)', fontSize: 11, marginTop: 4 }}>
              Search filters current page only.
            </div>
          </div>
          <div className="leads-pager">
            <Button
              variant="secondary"
              size="sm"
              disabled={!canGoPrevious}
              onClick={() => {
                setPage((currentPage) => Math.max(0, currentPage - 1));
                setSelectedLeadId(null);
              }}
            >
              Previous
            </Button>
            <span className="leads-range">
              {showingStart}-{showingEnd} of {totalLeads}
            </span>
            <Button
              variant="secondary"
              size="sm"
              disabled={!canGoNext}
              onClick={() => {
                setPage((currentPage) => currentPage + 1);
                setSelectedLeadId(null);
              }}
            >
              Next
            </Button>
          </div>
          <Button variant="secondary" size="sm" onClick={() => navigate('/leads/import')}>
            Import CSV
          </Button>
        </div>
      </div>

      <div className="kanban leads-kanban">
        {statusColumns.map((column) => (
          <div key={column.status} className="kanban-column">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
              <strong style={{ color: column.color }}>{column.title}</strong>
              <span className="tag">{leadsByStatus[column.status]?.length || 0}</span>
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              {leadsByStatus[column.status]?.map((lead) => (
                <button
                  type="button"
                  key={lead.id}
                  className="card lead-card"
                  style={{
                    borderRadius: 12,
                    padding: 12,
                    cursor: 'pointer',
                    border: selectedLeadId === lead.id ? '2px solid var(--primary)' : undefined,
                  }}
                  onClick={() => setSelectedLeadId(lead.id)}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start' }}>
                    <div>
                      <strong style={{ fontSize: 14 }}>
                        {lead.name || 'Unknown'}
                      </strong>
                      <div style={{ color: 'var(--muted)', fontSize: 12, marginTop: 4 }}>
                        <Phone size={10} style={{ marginRight: 4 }} />
                        {lead.phone_e164}
                      </div>
                    </div>
                  </div>
                  {lead.source && (
                    <span className="tag" style={{ marginTop: 8, fontSize: 10 }}>
                      {lead.source}
                    </span>
                  )}
                </button>
              ))}
              {(!leadsByStatus[column.status] || leadsByStatus[column.status].length === 0) && (
                <div style={{ padding: 16, textAlign: 'center', color: 'var(--muted)', fontSize: 12 }}>
                  No leads
                </div>
              )}
            </div>
          </div>
        ))}
      </div>

      {/* Lead details sidebar */}
      {selectedLead && (
        <div className="card" style={{ marginTop: 24 }}>
          <div className="section-title">
            <h3>Lead Details: {selectedLead.name || selectedLead.phone_e164}</h3>
            <Button variant="ghost" size="sm" onClick={() => setSelectedLeadId(null)}>
              Close
            </Button>
          </div>
          <div className="lead-details-grid">
            <div>
              <label style={{ fontSize: 12, color: 'var(--muted)' }}>Phone</label>
              <p>{selectedLead.phone_e164}</p>
            </div>
            <div>
              <label style={{ fontSize: 12, color: 'var(--muted)' }}>Email</label>
              <p>{selectedLead.email || '-'}</p>
            </div>
            <div>
              <label style={{ fontSize: 12, color: 'var(--muted)' }}>Status</label>
              <select
                value={selectedLead.status}
                onChange={(e) => handleStatusChange(selectedLead, e.target.value as LeadStatus)}
                style={{
                  width: '100%',
                  padding: '8px 12px',
                  borderRadius: 8,
                  border: '1px solid var(--border)',
                  background: 'var(--surface)',
                  color: 'var(--foreground)',
                }}
              >
                {statusColumns.map((col) => (
                  <option key={col.status} value={col.status}>{col.title}</option>
                ))}
              </select>
            </div>
            <div>
              <label style={{ fontSize: 12, color: 'var(--muted)' }}>Source</label>
              <p>{selectedLead.source || '-'}</p>
            </div>
            <div>
              <label style={{ fontSize: 12, color: 'var(--muted)' }}>Total Calls</label>
              <p>{selectedLead.total_calls || 0}</p>
            </div>
            <div>
              <label style={{ fontSize: 12, color: 'var(--muted)' }}>Last Contacted</label>
              <p>{selectedLead.last_contacted_at ? new Date(selectedLead.last_contacted_at).toLocaleString() : '-'}</p>
            </div>
          </div>
          {selectedLead.notes && (
            <div style={{ marginTop: 16 }}>
              <label style={{ fontSize: 12, color: 'var(--muted)' }}>Notes</label>
              <p>{selectedLead.notes}</p>
            </div>
          )}
        </div>
      )}
    </div>
  );
};

export default LeadsQueue;
