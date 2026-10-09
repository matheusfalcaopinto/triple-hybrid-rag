import { Loader2, Shield, User } from 'lucide-react';
import { useCurrentUser } from '../../api/hooks';
import { Badge } from '../../components/ui/badge';

const SettingsProfile = () => {
  const { data: user, isLoading, error } = useCurrentUser();

  if (isLoading) {
    return (
      <div className="section">
        <div className="card" style={{ display: 'flex', justifyContent: 'center', padding: 40 }}>
          <Loader2 className="animate-spin" size={32} />
        </div>
      </div>
    );
  }

  if (error || !user) {
    return (
      <div className="section">
        <div className="card" style={{ color: 'var(--error)', padding: 20 }}>
          Unable to load the signed-in profile.
        </div>
      </div>
    );
  }

  const displayName = user.display_name || user.full_name || user.email;

  return (
    <div className="section">
      <div className="card" style={{ display: 'grid', gap: 16 }}>
        <div className="section-title">
          <h2>Profile</h2>
          <Badge variant="outline">{user.is_active ? 'Active' : 'Inactive'}</Badge>
        </div>

        <div className="card" style={{ borderRadius: 12 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 16 }}>
            <User size={20} />
            <h3 style={{ margin: 0 }}>Signed-in user</h3>
          </div>
          <div style={{ display: 'grid', gap: 8, color: 'var(--muted)' }}>
            <div>
              <strong style={{ color: 'var(--foreground)' }}>Name: </strong>
              {displayName}
            </div>
            <div>
              <strong style={{ color: 'var(--foreground)' }}>Email: </strong>
              {user.email}
            </div>
            <div>
              <strong style={{ color: 'var(--foreground)' }}>User ID: </strong>
              {user.id}
            </div>
          </div>
        </div>

        <div className="card" style={{ borderRadius: 12 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 16 }}>
            <Shield size={20} />
            <h3 style={{ margin: 0 }}>Establishment access</h3>
          </div>
          {user.establishments.length === 0 ? (
            <div style={{ color: 'var(--muted)' }}>No establishment memberships returned.</div>
          ) : (
            <div style={{ display: 'grid', gap: 10 }}>
              {user.establishments.map((membership) => (
                <div
                  key={membership.establishment_id}
                  style={{ display: 'flex', justifyContent: 'space-between', gap: 12 }}
                >
                  <span>{membership.establishment_name || membership.establishment_id}</span>
                  <Badge variant="outline">{membership.role}</Badge>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default SettingsProfile;
