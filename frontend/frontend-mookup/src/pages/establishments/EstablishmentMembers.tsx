import { useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { useIsMutating } from '@tanstack/react-query';
import { Link, useParams } from 'react-router-dom';
import {
  useEstablishment, useEstablishmentMembers, useInviteMember, useRemoveMember, useUpdateMemberRole,
} from '../../api/hooks/useEstablishments';
import type { EstablishmentMember, MemberRole } from '../../api/services/establishments';
import { useAuth } from '../../contexts/AuthContext';
import { Button } from '../../components/ui/button';
import { Input } from '../../components/ui/input';
import { Label } from '../../components/ui/label';

const roleOptions = <>
  <option value="viewer">Viewer</option>
  <option value="operator">Operator</option>
  <option value="admin">Admin</option>
</>;

function MemberCard({ member, canManage, disabled, onSave, onRemove }: {
  member: EstablishmentMember;
  canManage: boolean;
  disabled: boolean;
  onSave: (member: EstablishmentMember, role: MemberRole) => void;
  onRemove: (member: EstablishmentMember) => void;
}) {
  const [role, setRole] = useState(member.role);
  return (
    <section className="card" aria-label={`Member ${member.email}`}>
      <div className="section-title" style={{ flexWrap: 'wrap', gap: 8 }}>
        <h3 style={{ overflowWrap: 'anywhere', margin: 0 }}>{member.display_name || member.email}</h3>
        <span className="tag">{member.role}</span>
      </div>
      <p style={{ color: 'var(--muted)', overflowWrap: 'anywhere' }}>{member.email}</p>
      {!member.is_active && <p>Account inactive — this member cannot sign in.</p>}
      {canManage && (
        <form onSubmit={(event) => { event.preventDefault(); onSave(member, role); }}
          style={{ display: 'flex', alignItems: 'end', flexWrap: 'wrap', gap: 12 }}>
          <div style={{ flex: '1 1 180px', minWidth: 0 }}>
            <Label htmlFor={`member-role-${member.id}`}>Role for {member.email}</Label>
            <select id={`member-role-${member.id}`} className="ui-input" value={role}
              disabled={disabled} onChange={(event) => setRole(event.target.value as MemberRole)}>
              {roleOptions}
            </select>
          </div>
          <Button type="submit" variant="secondary" disabled={disabled || role === member.role}>Save role</Button>
          <Button type="button" variant="ghost" disabled={disabled} onClick={() => onRemove(member)}>
            Remove member
          </Button>
        </form>
      )}
    </section>
  );
}

function MembersWorkspace({ establishmentId, globalTenantName }: {
  establishmentId: string; globalTenantName?: string;
}) {
  const { user, currentEstablishment, refreshUser, isRefreshingAccess } = useAuth();
  const members = useEstablishmentMembers(establishmentId);
  const invite = useInviteMember();
  const updateRole = useUpdateMemberRole();
  const remove = useRemoveMember();
  const pendingMutations = useIsMutating();
  const mounted = useRef(false);
  const submitting = useRef(false);
  const [email, setEmail] = useState('');
  const [role, setRole] = useState<MemberRole>('viewer');
  const [notice, setNotice] = useState('');
  const [error, setError] = useState('');
  const [needsAccessRefresh, setNeedsAccessRefresh] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const canManage = !!user?.is_superuser || currentEstablishment?.role === 'admin';
  const disabled = pendingMutations > 0 || needsAccessRefresh || refreshing || isRefreshingAccess;

  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);

  const refreshAccess = async () => {
    if (mounted.current) setRefreshing(true);
    try {
      await refreshUser();
      if (mounted.current) {
        setNeedsAccessRefresh(false);
        setError('');
      }
    } catch {
      if (mounted.current) {
        setNeedsAccessRefresh(true);
        setError('Your membership changed, but access refresh failed. Member writes are paused. Retry Refresh access; the change will not be submitted again.');
      }
    } finally {
      if (mounted.current) setRefreshing(false);
    }
  };

  const runChange = async (operation: () => Promise<string>, ownAccess = false) => {
    if (!canManage || disabled || submitting.current) return;
    submitting.current = true;
    setError('');
    setNotice('');
    try {
      const message = await operation();
      if (mounted.current) setNotice(message);
      // Auth must be reconciled even if the page was left while the write completed.
      if (ownAccess) await refreshAccess();
    } catch (caught) {
      if (mounted.current) setError(caught instanceof Error ? caught.message : 'Membership change failed.');
    } finally {
      submitting.current = false;
    }
  };

  const addMember = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const address = email.trim();
    if (!address) return;
    void runChange(async () => {
      const result = await invite.mutateAsync({ establishmentId, email: address, role });
      if (mounted.current) setEmail('');
      return result.status === 'added'
        ? `${address} added to this establishment.`
        : `Pending invitation recorded for ${address}. No email was sent; invitation acceptance is unavailable.`;
    });
  };

  const saveRole = (member: EstablishmentMember, nextRole: MemberRole) => {
    if (nextRole === member.role || disabled || !canManage) return;
    const ownAccess = member.id === user?.id;
    if (ownAccess && nextRole !== 'admin'
      && !window.confirm(user?.is_superuser
        ? 'Change your own tenant role? Your global administrator access will remain.'
        : 'Change your own role? You will lose administrator access to this establishment.')) return;
    void runChange(async () => {
      await updateRole.mutateAsync({ establishmentId, userId: member.id, role: nextRole });
      return `Role updated for ${member.email}.`;
    }, ownAccess);
  };

  const removeMember = (member: EstablishmentMember) => {
    if (disabled || !canManage) return;
    const selfConsequence = member.id !== user?.id ? '' : user.is_superuser
      ? ' Your global administrator access will remain.' : ' You will lose access to this establishment.';
    if (!window.confirm(`Remove ${member.email} from this establishment? Their account and other memberships are preserved.${selfConsequence}`)) return;
    void runChange(async () => {
      await remove.mutateAsync({ establishmentId, userId: member.id });
      return `${member.email} removed from this establishment. Their account was not deleted.`;
    }, member.id === user?.id);
  };

  return (
    <div className="section">
      <div className="card">
        <div className="section-title" style={{ flexWrap: 'wrap', gap: 12 }}>
          <h2>Members</h2>
          <Button asChild variant="secondary"><Link to={`/establishments/${establishmentId}`}>Establishment overview</Link></Button>
        </div>
        <p style={{ color: 'var(--muted)', overflowWrap: 'anywhere' }}>
          {globalTenantName ?? currentEstablishment?.establishment_name ?? establishmentId} · Tenant membership and roles
        </p>
        {globalTenantName !== undefined && <p role="status">
          Global administration · Changes apply to this establishment, not the selected workspace.
          Your workspace has not been switched.
        </p>}
        {!canManage && <p>Read-only access. Only establishment admins can manage members.</p>}
      </div>
      {notice && <div className="card" role="status" style={{ overflowWrap: 'anywhere' }}>{notice}</div>}
      {error && <div className="card" role="alert" style={{ color: 'var(--error)', overflowWrap: 'anywhere' }}>
        <p>{error}</p>
        {needsAccessRefresh && <Button type="button" variant="secondary"
          disabled={refreshing || isRefreshingAccess || pendingMutations > 0}
          onClick={() => { void refreshAccess(); }}>Refresh access</Button>}
      </div>}
      {members.isPending ? <div className="card" role="status">Loading members...</div>
        : members.isError ? <div className="card" role="alert">
          <p>Unable to load members: {members.error.message}</p>
          <Button type="button" variant="secondary" disabled={members.isFetching}
            onClick={() => { void members.refetch(); }}>Retry members</Button>
        </div>
          : <>
            {canManage && <form className="card" onSubmit={addMember}>
              <h3>Add member</h3>
              <p style={{ color: 'var(--muted)' }}>
                Existing accounts receive access immediately. Unknown emails create pending records only:
                no email is sent and invitation acceptance is unavailable.
              </p>
              <div style={{ display: 'flex', alignItems: 'end', flexWrap: 'wrap', gap: 12 }}>
                <div style={{ flex: '2 1 220px', minWidth: 0 }}>
                  <Label htmlFor="member-email">Email</Label>
                  <Input id="member-email" type="email" required value={email} disabled={disabled}
                    onChange={(event) => setEmail(event.target.value)} />
                </div>
                <div style={{ flex: '1 1 140px', minWidth: 0 }}>
                  <Label htmlFor="member-initial-role">Initial role</Label>
                  <select id="member-initial-role" className="ui-input" value={role} disabled={disabled}
                    onChange={(event) => setRole(event.target.value as MemberRole)}>{roleOptions}</select>
                </div>
                <Button type="submit" disabled={disabled}>Add member</Button>
              </div>
            </form>}
            {!members.data?.length && <div className="card">No account memberships found.</div>}
            {members.data?.map((member) => <MemberCard key={`${member.id}:${member.role}`}
              member={member} canManage={canManage} disabled={disabled} onSave={saveRole} onRemove={removeMember} />)}
          </>}
    </div>
  );
}

function GlobalMembersWorkspace({ establishmentId }: { establishmentId: string }) {
  const establishment = useEstablishment(establishmentId);
  if (establishment.isPending) {
    return <div className="section"><div className="card" role="status">Loading establishment...</div></div>;
  }
  if (establishment.isError || !establishment.data) {
    return <div className="section"><div className="card" role="alert">
      <p>Unable to load establishment for global administration.</p>
      <Button type="button" variant="secondary" disabled={establishment.isFetching}
        onClick={() => { void establishment.refetch(); }}>Retry establishment</Button>
    </div></div>;
  }
  return <MembersWorkspace establishmentId={establishmentId} globalTenantName={establishment.data.name} />;
}

export default function EstablishmentMembers() {
  const { id = '' } = useParams();
  const { currentEstablishment, user } = useAuth();
  if (!id || currentEstablishment?.establishment_id !== id) {
    if (id && user?.is_superuser) return <GlobalMembersWorkspace key={id} establishmentId={id} />;
    return <div className="section"><div className="card" role="status">
      <h2>Members</h2>
      <p>Select this establishment in the header before viewing or managing its members.</p>
      <Link to="/establishments">Back to establishments</Link>
    </div></div>;
  }
  return <MembersWorkspace key={id} establishmentId={id} />;
}
