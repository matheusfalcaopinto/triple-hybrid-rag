import { FormEvent, useEffect, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { useCreateEstablishment } from '../../api/hooks/useEstablishments';
import { useAuth } from '../../contexts/AuthContext';
import { Button } from '../../components/ui/button';
import { Input } from '../../components/ui/input';
import { Label } from '../../components/ui/label';

const slugify = (value: string) =>
  value
    .trim()
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '');

const EstablishmentNew = () => {
  const navigate = useNavigate();
  const createEstablishment = useCreateEstablishment();
  const { refreshUser } = useAuth();
  const mounted = useRef(false);
  const submitting = useRef(false);
  const [createdId, setCreatedId] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [form, setForm] = useState({
    name: '',
    slug: '',
    timezone: 'America/Sao_Paulo',
  });

  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);

  const finishCreation = async (id: string) => {
    setRefreshing(true);
    setError(null);
    try {
      await refreshUser();
      if (mounted.current) navigate(`/establishments/${id}`);
    } catch {
      if (mounted.current) {
        setError('Establishment created, but access refresh failed. Retry Refresh access; no new establishment will be created.');
      }
    } finally {
      if (mounted.current) setRefreshing(false);
    }
  };

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const name = form.name.trim();
    if (!name || submitting.current || createdId) return;
    submitting.current = true;
    setError(null);
    try {
      const establishment = await createEstablishment.mutateAsync({
        name,
        slug: form.slug.trim() || slugify(name),
        timezone: form.timezone,
      });
      if (!mounted.current) return;
      setCreatedId(establishment.id);
      await finishCreation(establishment.id);
    } catch (caught) {
      if (mounted.current) {
        setError(caught instanceof Error ? caught.message : 'Failed to create establishment.');
      }
    } finally {
      submitting.current = false;
    }
  };

  return (
    <div className="section">
      <form className="card" onSubmit={handleSubmit}>
        <div className="section-title">
          <h2>Create establishment</h2>
          <span className="tag">API-backed</span>
        </div>
        <p style={{ color: 'var(--muted)', margin: '8px 0 24px' }}>
          Creates a tenant in the control-plane. Billing, legal verification and external provider
          provisioning are intentionally outside this first-launch screen.
        </p>

        <div style={{ display: 'grid', gap: 16, maxWidth: 560 }}>
          <div>
            <Label htmlFor="establishment-name">Name</Label>
            <Input
              id="establishment-name"
              disabled={!!createdId || createEstablishment.isPending}
              value={form.name}
              onChange={(event) => setForm({ ...form, name: event.target.value })}
              placeholder="Acme Energia"
              required
            />
          </div>
          <div>
            <Label htmlFor="establishment-slug">Slug</Label>
            <Input
              id="establishment-slug"
              disabled={!!createdId || createEstablishment.isPending}
              value={form.slug}
              onChange={(event) => setForm({ ...form, slug: event.target.value })}
              placeholder="acme-energia"
            />
            <p style={{ color: 'var(--muted)', fontSize: 13 }}>
              If left blank, the frontend derives a deterministic slug from the name.
            </p>
          </div>
          <div>
            <Label htmlFor="establishment-timezone">Timezone</Label>
            <Input
              id="establishment-timezone"
              disabled={!!createdId || createEstablishment.isPending}
              value={form.timezone}
              onChange={(event) => setForm({ ...form, timezone: event.target.value })}
              required
            />
          </div>
        </div>

        {error && (
          <div role="alert" className="card" style={{ color: 'var(--error)', marginTop: 16, borderRadius: 12 }}>
            {error}
          </div>
        )}

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12, marginTop: 24 }}>
          {createdId ? (
            <Button type="button" disabled={refreshing} onClick={() => void finishCreation(createdId)}>
              {refreshing ? 'Refreshing access...' : 'Refresh access'}
            </Button>
          ) : (
            <Button type="submit" disabled={createEstablishment.isPending || !form.name.trim()}>
              {createEstablishment.isPending ? 'Creating...' : 'Create establishment'}
            </Button>
          )}
          <Button type="button" variant="outline" onClick={() => navigate('/establishments')}>
            Cancel
          </Button>
        </div>
      </form>
    </div>
  );
};

export default EstablishmentNew;
