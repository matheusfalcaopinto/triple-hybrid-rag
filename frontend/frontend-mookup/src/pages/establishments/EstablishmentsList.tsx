import { useState } from 'react';
import { Plus, Search, Loader2 } from 'lucide-react';
import { useNavigate } from 'react-router-dom';
import { establishments as mockEstablishments } from '../../data/mockData';
import { useEstablishments } from '../../api/hooks/useEstablishments';
import { config } from '../../config';
import { Button } from '../../components/ui/button';
import { Input } from '../../components/ui/input';
import { Label } from '../../components/ui/label';

const EstablishmentsList = () => {
  const navigate = useNavigate();
  const [searchTerm, setSearchTerm] = useState('');
  
  // API hook
  const { data: establishmentsData, isLoading, isError } = useEstablishments();
  
  const useMock = config.enableMockData;
  const establishments = useMock 
    ? mockEstablishments 
    : (establishmentsData?.map(e => ({
        id: e.id,
        name: e.name,
        status: e.is_active ? 'Active' : 'Inactive',
        timezone: e.timezone,
        billing: e.billing_status || e.billing_plan || 'Not configured',
      })) || []);
  
  // Filter by search term
  const filteredEstablishments = establishments.filter(e => 
    e.name.toLowerCase().includes(searchTerm.toLowerCase())
  );

  return (
    <div className="section">
      <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
        <div className="section-title">
          <h2>Establishments</h2>
          <div style={{ display: 'flex', gap: 12 }}>
            <Button onClick={() => navigate('/establishments/new')}>
              <Plus size={14} /> New
            </Button>
          </div>
        </div>
        <div style={{ display: 'flex', gap: 12 }}>
          <Label className="input-field" style={{ flex: 1 }}>
            <Search size={16} />
            <Input 
              placeholder="Search establishment" 
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
            />
          </Label>
        </div>
        {isLoading && !useMock ? (
          <div style={{ display: 'flex', justifyContent: 'center', padding: 40 }}>
            <Loader2 className="animate-spin" size={32} />
          </div>
        ) : isError && !useMock ? (
          <div style={{ padding: 24, color: 'var(--error)' }}>
            Unable to load establishments from the control-plane API.
          </div>
        ) : filteredEstablishments.length === 0 ? (
          <div style={{ padding: 24, color: 'var(--muted)' }}>
            No establishments match the current filter.
          </div>
        ) : (
          <div className="table-scroll">
            <table className="table">
              <thead>
                <tr>
                  <th>Name</th>
                  <th>Status</th>
                  <th>{useMock ? 'CNPJ' : 'Timezone'}</th>
                  <th>{useMock ? 'Agents' : 'Billing'}</th>
                  <th></th>
                </tr>
              </thead>
              <tbody>
                {filteredEstablishments.map((establishment) => (
                  <tr key={establishment.name}>
                    <td>{establishment.name}</td>
                    <td>{establishment.status}</td>
                    <td>{'timezone' in establishment ? establishment.timezone : establishment.cnpj}</td>
                    <td>{'billing' in establishment ? establishment.billing : establishment.agents}</td>
                    <td>
                      <Button 
                        variant="ghost" 
                        size="sm" 
                        onClick={() => navigate(`/establishments/${establishment.id}`)}
                      >
                        Manage
                      </Button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};

export default EstablishmentsList;
