import { useTenant } from '../context/useTenant';
import { useAuth } from '../context/AuthContext';

export function TenantSelector() {
    const { tenantId, loading, error, setTenantId } = useTenant();
    const { tenants } = useAuth();

    const handleChange = (e: React.ChangeEvent<HTMLSelectElement>) => {
        const newTenantId = e.target.value;
        if (newTenantId !== tenantId) {
            void setTenantId(newTenantId);
        }
    };

    return (
        <div className="tenant-selector">
            {error && (
                <span className="tenant-selector-error" title={error}>
                    ⚠
                </span>
            )}
            <select
                className="tenant-selector-dropdown"
                value={tenantId}
                onChange={handleChange}
                disabled={loading}
            >
                {tenants.length === 0 ? (
                    <option value={tenantId}>{tenantId}</option>
                ) : (
                    tenants.map((tenant) => (
                        <option key={tenant.id} value={tenant.id}>
                            {tenant.display_name} ({tenant.role})
                        </option>
                    ))
                )}
            </select>
            {loading && <span className="tenant-selector-spinner" />}
        </div>
    );
}
