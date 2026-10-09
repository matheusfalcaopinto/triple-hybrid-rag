import { useState, useCallback } from 'react';
import { useNavigate } from 'react-router-dom';
import { useImportLeads } from '../../api/hooks/useLeads';
import { Button } from '../../components/ui/button';
import { Upload, FileSpreadsheet, CheckCircle, AlertCircle, Loader2 } from 'lucide-react';
import { parseCsv, serializeCsv } from '../../utils/csv';

const steps = ['Upload', 'Map fields', 'Review', 'Confirm'];

interface FieldMapping {
  sourceField: string;
  targetField: string;
}

const LeadsImport = () => {
  const navigate = useNavigate();
  const importLeads = useImportLeads();

  const [currentStep, setCurrentStep] = useState(0);
  const [file, setFile] = useState<File | null>(null);
  const [fileError, setFileError] = useState<string | null>(null);
  const [csvData, setCsvData] = useState<string[][]>([]);
  const [headers, setHeaders] = useState<string[]>([]);
  const [fieldMappings, setFieldMappings] = useState<FieldMapping[]>([]);
  const [validationResult, setValidationResult] = useState<{
    total: number;
    invalid: number;
    valid: number;
  } | null>(null);

  const targetFields = [
    { value: 'name', label: 'Name' },
    { value: 'phone_e164', label: 'Phone Number' },
    { value: 'email', label: 'Email' },
    { value: 'source', label: 'Source' },
    { value: 'notes', label: 'Notes' },
    { value: 'skip', label: '-- Skip --' },
  ];

  const handleFileUpload = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    const uploadedFile = e.target.files?.[0];
    if (!uploadedFile) return;

    setFileError(null);
    setValidationResult(null);
    setFile(uploadedFile);

    const reader = new FileReader();
    reader.onload = (event) => {
      try {
        const parsed = parseCsv(String(event.target?.result ?? ''));
        if (parsed.length < 2) throw new Error('CSV must contain headers and at least one data row.');
        const parsedHeaders = parsed[0].map((header) => header.trim());
        if (parsedHeaders.some((header) => !header)
          || new Set(parsedHeaders).size !== parsedHeaders.length) {
          throw new Error('CSV column headers must be non-empty and unique.');
        }
        if (parsed.slice(1).some((row) => row.length !== parsedHeaders.length)) {
          throw new Error('Every CSV row must have the same number of columns as the header.');
        }
        setHeaders(parsedHeaders);
        setCsvData(parsed.slice(1));
        
        // Auto-map common field names
        const autoMappings: FieldMapping[] = parsedHeaders.map((header) => {
          const lowerHeader = header.toLowerCase();
          let targetField = 'skip';
          if (lowerHeader.includes('name')) targetField = 'name';
          else if (lowerHeader.includes('phone') || lowerHeader.includes('mobile')) targetField = 'phone_e164';
          else if (lowerHeader.includes('email')) targetField = 'email';
          else if (lowerHeader.includes('source') || lowerHeader.includes('origin')) targetField = 'source';
          else if (lowerHeader.includes('note')) targetField = 'notes';
          
          return { sourceField: header, targetField };
        });
        setFieldMappings(autoMappings);
        setCurrentStep(1);
      } catch (error) {
        setFileError(error instanceof Error ? error.message : 'Unable to parse CSV.');
        setFile(null);
      }
    };
    reader.onerror = () => setFileError('Unable to read the selected file.');
    reader.readAsText(uploadedFile);
  }, []);

  const mappedTargets = fieldMappings.map((mapping) => mapping.targetField)
    .filter((target) => target !== 'skip');
  const mappingError = !mappedTargets.includes('phone_e164')
    ? 'Map one column to Phone Number before continuing.'
    : new Set(mappedTargets).size !== mappedTargets.length
      ? 'Each target field can be mapped only once.'
      : null;

  const getMappedRows = useCallback(() => {
    const mappedHeaders = fieldMappings.map((mapping) => mapping.targetField);
    return csvData.map((row) => {
      const mapped: Record<string, string> = {};
      row.forEach((value, index) => {
        const targetField = mappedHeaders[index];
        if (!targetField || targetField === 'skip') return;
        mapped[targetField] = value;
      });
      return mapped;
    });
  }, [csvData, fieldMappings]);

  const handleValidate = useCallback(() => {
    const mappedRows = getMappedRows();
    const total = csvData.length;
    const invalid = mappedRows.filter((row) => !row.phone_e164?.trim()).length;
    const valid = total - invalid;
    
    setValidationResult({ total, invalid, valid });
    setCurrentStep(3);
  }, [csvData, getMappedRows]);

  const handleImport = useCallback(async () => {
    if (!file) return;

    const mappedRows = getMappedRows().filter((row) => row.phone_e164?.trim());
    const outputHeaders = ['phone_e164', 'name', 'email', 'source', 'notes'];
    const csv = serializeCsv([
      outputHeaders,
      ...mappedRows.map((row) => outputHeaders.map((header) => row[header] ?? '')),
    ]);
    const normalizedFile = new File([csv], file.name, { type: 'text/csv' });

    importLeads.mutate(normalizedFile, {
      onSuccess: () => {
        navigate('/leads');
      },
    });
  }, [file, getMappedRows, importLeads, navigate]);

  return (
    <div className="section">
      <div className="card">
        <div className="section-title">
          <h2>Import leads</h2>
          <span className="tag">4-step wizard</span>
        </div>
        {(fileError || importLeads.isError) && (
          <p role="alert" style={{ color: 'var(--danger)' }}>
            {fileError || (importLeads.error instanceof Error
              ? importLeads.error.message : 'Lead import failed. Please retry.')}
          </p>
        )}
        
        {/* Progress steps */}
        <div className="wizard-steps" style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 16, marginBottom: 24 }}>
          {steps.map((step, index) => (
            <div
              key={step}
              className="wizard-step"
              style={{
                padding: 16,
                borderRadius: 12,
                background: index === currentStep ? 'var(--primary-light)' : index < currentStep ? 'var(--success-light)' : 'var(--card)',
                border: index === currentStep ? '2px solid var(--primary)' : '1px solid var(--border)',
                opacity: index > currentStep ? 0.5 : 1,
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 8 }}>
                {index < currentStep ? (
                  <CheckCircle size={16} style={{ color: 'var(--success)' }} />
                ) : (
                  <span style={{ 
                    width: 20, 
                    height: 20, 
                    borderRadius: '50%', 
                    background: index === currentStep ? 'var(--primary)' : 'var(--muted)', 
                    color: 'white', 
                    display: 'flex', 
                    alignItems: 'center', 
                    justifyContent: 'center', 
                    fontSize: 12 
                  }}>
                    {index + 1}
                  </span>
                )}
                <h4 style={{ margin: 0 }}>{step}</h4>
              </div>
              <p style={{ color: 'var(--muted)', fontSize: 13, margin: 0 }}>
                {index === 0 && 'Upload a CSV file'}
                {index === 1 && 'Match source columns to platform fields'}
                {index === 2 && 'Review records with phone numbers'}
                {index === 3 && 'Import the normalized CSV'}
              </p>
            </div>
          ))}
        </div>

        {/* Step content */}
        {currentStep === 0 && (
          <div style={{ textAlign: 'center', padding: 48, border: '2px dashed var(--border)', borderRadius: 12 }}>
            <FileSpreadsheet size={48} style={{ color: 'var(--muted)', marginBottom: 16 }} />
            <p style={{ marginBottom: 16 }}>Drag and drop a CSV file or click to browse</p>
            <input
              type="file"
              accept=".csv"
              onChange={handleFileUpload}
              style={{ display: 'none' }}
              id="csv-upload"
            />
              <Button variant="default" style={{ cursor: 'pointer' }}
                onClick={() => document.getElementById('csv-upload')?.click()}>
                <Upload size={16} style={{ marginRight: 8 }} />
                Choose File
              </Button>
          </div>
        )}

        {currentStep === 1 && (
          <div>
            <h3 style={{ marginBottom: 16 }}>Map fields from: {file?.name}</h3>
            <table className="table">
              <thead>
                <tr>
                  <th>Source Column</th>
                  <th>Sample Data</th>
                  <th>Map To</th>
                </tr>
              </thead>
              <tbody>
                {headers.map((header, index) => (
                  <tr key={header}>
                    <td><strong>{header}</strong></td>
                    <td style={{ color: 'var(--muted)' }}>{csvData[0]?.[index] || '-'}</td>
                    <td>
                      <select
                        value={fieldMappings[index]?.targetField || 'skip'}
                        onChange={(e) => {
                          const newMappings = [...fieldMappings];
                          newMappings[index] = { sourceField: header, targetField: e.target.value };
                          setFieldMappings(newMappings);
                        }}
                        style={{
                          padding: '8px 12px',
                          borderRadius: 8,
                          border: '1px solid var(--border)',
                          background: 'var(--bg)',
                          color: 'var(--text)',
                        }}
                      >
                        {targetFields.map((field) => (
                          <option key={field.value} value={field.value}>{field.label}</option>
                        ))}
                      </select>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            {mappingError && <p role="alert" style={{ color: 'var(--danger)' }}>{mappingError}</p>}
            <div style={{ marginTop: 16, display: 'flex', justifyContent: 'flex-end' }}>
              <Button onClick={() => setCurrentStep(2)} disabled={!!mappingError}>Continue</Button>
            </div>
          </div>
        )}

        {currentStep === 2 && (
          <div>
            <h3 style={{ marginBottom: 16 }}>Review import readiness</h3>
            <div style={{ display: 'grid', gap: 16 }}>
              <p style={{ color: 'var(--muted)', margin: 0 }}>
                Rows without a mapped phone number will be skipped before sending the CSV to the API.
              </p>
            </div>
            <div style={{ marginTop: 24, display: 'flex', justifyContent: 'space-between' }}>
              <Button variant="secondary" onClick={() => setCurrentStep(1)}>Back</Button>
              <Button onClick={handleValidate}>Validate & Continue</Button>
            </div>
          </div>
        )}

        {currentStep === 3 && validationResult && (
          <div>
            <h3 style={{ marginBottom: 16 }}>Validation summary</h3>
            <div className="card" style={{ marginBottom: 24 }}>
              <ul style={{ listStyle: 'none', padding: 0, margin: 0, display: 'grid', gap: 12 }}>
                <li style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <CheckCircle size={16} style={{ color: 'var(--success)' }} />
                  <span><strong>{validationResult.total}</strong> leads detected</span>
                </li>
                <li style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <AlertCircle size={16} style={{ color: 'var(--warning)' }} />
                  <span><strong>{validationResult.invalid}</strong> rows without phone numbers skipped</span>
                </li>
                <li style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <CheckCircle size={16} style={{ color: 'var(--success)' }} />
                  <span><strong>{validationResult.valid}</strong> valid leads ready to import</span>
                </li>
              </ul>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <Button variant="secondary" onClick={() => setCurrentStep(2)} disabled={importLeads.isPending}>Back</Button>
              <div style={{ display: 'flex', gap: 8 }}>
                <Button onClick={handleImport} disabled={importLeads.isPending || validationResult.valid === 0}>
                  {importLeads.isPending ? (
                    <>
                      <Loader2 className="animate-spin" size={16} style={{ marginRight: 8 }} />
                      Importing...
                    </>
                  ) : (
                    `Import ${validationResult.valid} leads`
                  )}
                </Button>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

export default LeadsImport;
