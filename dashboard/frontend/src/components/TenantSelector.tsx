import { useTenant } from '../context/useTenant';

export function TenantSelector() {
    const { tenantId, loading, error, setTenantId } = useTenant();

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
                <option value="default">Default Tenant</option>
                <option value="rare-earth-markets">Rare Earth — Critical Minerals</option>
                <option value="tenant-a">Tenant A — Research</option>
                <option value="tenant-b">Tenant B — Legal</option>
                <option value="tenant-c">Tenant C — Engineering</option>
            </select>
            {loading && <span className="tenant-selector-spinner" />}
        </div>
    );
}
