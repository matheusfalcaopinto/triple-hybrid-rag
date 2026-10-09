import { FormEvent, useEffect, useRef, useState } from 'react';
import { Download, FileSpreadsheet } from 'lucide-react';
import { reportsApi } from '../../api/services/reports';
import { useEstablishmentId } from '../../contexts/AuthContext';
import { Card, CardHeader, CardTitle, CardContent } from '../../components/ui/card';
import { Button } from '../../components/ui/button';
import { Badge } from '../../components/ui/badge';
import { Input } from '../../components/ui/input';
import { Label } from '../../components/ui/label';

const ReportsExport = () => {
  const establishmentId = useEstablishmentId();
  const [days, setDays] = useState(7);
  const [limit, setLimit] = useState(1000);
  const [status, setStatus] = useState<'idle' | 'downloading' | 'error'>('idle');
  const downloadGeneration = useRef(0);

  useEffect(() => {
    downloadGeneration.current += 1;
    return () => { downloadGeneration.current += 1; };
  }, [establishmentId]);

  const handleExport = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!establishmentId) return;
    const generation = downloadGeneration.current;
    setStatus('downloading');
    try {
      const blob = await reportsApi.exportCallsCsv({ establishment_id: establishmentId, days, limit });
      if (generation !== downloadGeneration.current) return;
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = `calls-${establishmentId.slice(0, 12)}-${days}d.csv`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
      setStatus('idle');
    } catch {
      if (generation === downloadGeneration.current) setStatus('error');
    }
  };

  return (
    <div className="section">
      <Card className="report-card">
        <CardHeader className="section-title">
          <CardTitle style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <FileSpreadsheet size={20} />
            CSV export
          </CardTitle>
          <Badge variant="outline">Manual</Badge>
        </CardHeader>
        <CardContent>
          <p style={{ color: 'var(--muted)', marginTop: 0 }}>
            Exports bounded tenant-scoped calls through `/reports/calls.csv`.
          </p>
          <form onSubmit={handleExport} style={{ display: 'flex', gap: 12, flexWrap: 'wrap', alignItems: 'end' }}>
            <div>
              <Label htmlFor="report-days">Days</Label>
              <Input
                id="report-days"
                type="number"
                min={1}
                max={90}
                value={days}
                onChange={(event) => setDays(Number(event.target.value))}
                required
              />
            </div>
            <div>
              <Label htmlFor="report-limit">Limit</Label>
              <Input
                id="report-limit"
                type="number"
                min={1}
                max={5000}
                value={limit}
                onChange={(event) => setLimit(Number(event.target.value))}
                required
              />
            </div>
            <Button type="submit" disabled={!establishmentId || status === 'downloading'}>
              <Download size={14} />
              {status === 'downloading' ? 'Downloading...' : 'Download calls CSV'}
            </Button>
          </form>
          {status === 'error' && (
            <div className="card" style={{ color: 'var(--error)', marginTop: 16, borderRadius: 12 }}>
              Export failed. The frontend did not generate a fake report.
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  );
};

export default ReportsExport;
