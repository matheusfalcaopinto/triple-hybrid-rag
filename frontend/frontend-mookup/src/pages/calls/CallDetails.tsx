import { useEffect, useRef, useState } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import { useCall, useCallRecording, useCallTranscript } from '../../api/hooks/useCalls';
import { callsApi } from '../../api/services/calls';
import { useEstablishmentId } from '../../contexts/AuthContext';
import { Button } from '../../components/ui/button';
import { Loader2, AlertCircle, ArrowLeft, Phone, Clock, User, Bot, Download } from 'lucide-react';

const CallDetails = () => {
  const { id } = useParams<{ id: string }>();
  const navigate = useNavigate();
  const establishmentId = useEstablishmentId();
  const [downloadError, setDownloadError] = useState<string | null>(null);
  const [isDownloading, setIsDownloading] = useState(false);
  const downloadGeneration = useRef(0);

  useEffect(() => {
    downloadGeneration.current += 1;
    setDownloadError(null);
    setIsDownloading(false);
    return () => { downloadGeneration.current += 1; };
  }, [id, establishmentId]);

  const { data: call, isLoading, error } = useCall(id!);
  const { data: transcriptData, isLoading: transcriptLoading } = useCallTranscript(id!);
  const {
    data: recording,
    isLoading: recordingLoading,
    error: recordingError,
  } = useCallRecording(id!, Boolean(call));

  const transcript = transcriptData ?? [];
  const recordingStatus = call?.artifacts?.recording ?? 'pending';
  const transcriptStatus = call?.artifacts?.transcript ?? 'pending';
  const postCallStatus = call?.artifacts?.post_call ?? 'pending';
  const sentimentLabel = call?.sentiment_label;

  const formatDuration = (seconds?: number) => {
    if (!seconds) return '-';
    const mins = Math.floor(seconds / 60);
    const secs = seconds % 60;
    return `${mins}:${secs.toString().padStart(2, '0')}`;
  };

  const formatDate = (dateStr?: string) => {
    if (!dateStr) return '-';
    return new Date(dateStr).toLocaleString('en-US', {
      year: 'numeric',
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    });
  };

  const downloadRecording = async () => {
    if (!id) return;
    const generation = downloadGeneration.current;
    setDownloadError(null);
    setIsDownloading(true);
    try {
      const blob = await callsApi.getRecordingContent(id);
      if (generation !== downloadGeneration.current) return;
      const objectUrl = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = objectUrl;
      link.download = `call-${id}-recording`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(objectUrl);
    } catch {
      if (generation === downloadGeneration.current) setDownloadError('Recording download is unavailable for this call.');
    } finally {
      if (generation === downloadGeneration.current) setIsDownloading(false);
    }
  };

  if (isLoading) {
    return (
      <div className="section">
        <div className="card" style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', padding: '48px' }}>
          <Loader2 className="animate-spin" size={32} style={{ color: 'var(--primary)' }} />
          <span style={{ marginLeft: 12 }}>Loading call details...</span>
        </div>
      </div>
    );
  }

  if (error || !call) {
    return (
      <div className="section">
        <div className="card" style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', padding: '48px', flexDirection: 'column', gap: 16 }}>
          <AlertCircle size={32} style={{ color: 'var(--danger)' }} />
          <span>Failed to load call details</span>
          <Button onClick={() => navigate('/calls/history')}>Back to History</Button>
        </div>
      </div>
    );
  }

  return (
    <div className="section">
      {/* Header */}
      <div className="call-details__header">
        <Button variant="ghost" size="sm" onClick={() => navigate(-1)}>
          <ArrowLeft size={16} />
          Back
        </Button>
        <h1>Call Details</h1>
        <span className={`tag ${
          call.status === 'completed' ? 'tag-success' :
          call.status === 'failed' ? 'tag-danger' :
          call.status === 'in_progress' ? 'tag-warning' : ''
        }`}>
          {call.status}
        </span>
      </div>

      <div className="call-details__layout">
        {/* Metadata sidebar */}
        <div className="card">
          <h2>Call metadata</h2>
          <div style={{ display: 'grid', gap: 12, marginTop: 16 }}>
            <div className="call-details__metadata-item">
              <Clock size={14} />
              <span>Started: {formatDate(call.started_at)}</span>
            </div>
            <div className="call-details__metadata-item">
              <Clock size={14} />
              <span>Duration: {formatDuration(call.duration_seconds)}</span>
            </div>
            <div className="call-details__metadata-item">
              <Phone size={14} />
              <span>Direction: {call.direction}</span>
            </div>
            <div className="call-details__metadata-item">
              <Phone size={14} />
              <span>From: {call.from_number}</span>
            </div>
            <div className="call-details__metadata-item">
              <Phone size={14} />
              <span>To: {call.to_number}</span>
            </div>
            {call.agent_name && (
              <div className="call-details__metadata-item">
                <Bot size={14} />
                <span>Agent: {call.agent_name}</span>
              </div>
            )}
            <div style={{ display: 'grid', gap: 4, marginTop: 8, color: 'var(--muted)', fontSize: 12 }}>
              <span>Transcript: {transcriptStatus}</span>
              <span>Recording: {recordingStatus}</span>
              <span>Post-call: {postCallStatus}</span>
            </div>
          </div>

          {/* Sentiment */}
          {sentimentLabel && (
            <div style={{ marginTop: 24 }}>
              <h3 style={{ fontSize: 14, marginBottom: 8 }}>Sentiment</h3>
              <span className={`tag ${
                sentimentLabel === 'positive' ? 'tag-success' :
                sentimentLabel === 'negative' ? 'tag-danger' : ''
              }`}>
                {sentimentLabel}
              </span>
              {typeof call.sentiment_score === 'number' && (
                <div style={{ marginTop: 8, fontSize: 12, color: 'var(--muted)' }}>
                  Confidence: {call.sentiment_score.toFixed(2)}
                </div>
              )}
            </div>
          )}

          {/* Summary */}
          {call.summary && (
            <div style={{ marginTop: 24 }}>
              <h3 style={{ fontSize: 14, marginBottom: 8 }}>Summary</h3>
              <p style={{ fontSize: 13, color: 'var(--muted)', lineHeight: 1.5 }}>
                {call.summary}
              </p>
            </div>
          )}

          {/* Outcome */}
          {call.outcome && (
            <div style={{ marginTop: 24 }}>
              <h3 style={{ fontSize: 14, marginBottom: 8 }}>Outcome</h3>
              <span className="tag">{call.outcome}</span>
            </div>
          )}
        </div>

        {/* Transcript panel */}
        <div className="card call-details__transcript-panel">
          <div className="section-title">
            <h2>Transcript</h2>
            <div className="call-details__actions">
              {recording?.status === 'available' && recording.recording_url && (
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={downloadRecording}
                  disabled={isDownloading}
                >
                  {isDownloading ? (
                    <Loader2 className="animate-spin" size={14} />
                  ) : (
                    <Download size={14} />
                  )}
                  Download audio
                </Button>
              )}
            </div>
          </div>

          {transcriptLoading ? (
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', padding: 32 }}>
              <Loader2 className="animate-spin" size={24} style={{ color: 'var(--primary)' }} />
              <span style={{ marginLeft: 12, color: 'var(--muted)' }}>Loading transcript...</span>
            </div>
          ) : transcript.length === 0 ? (
            <div style={{ textAlign: 'center', padding: 32, color: 'var(--muted)' }}>
              <p>Transcript status: {transcriptStatus}</p>
            </div>
          ) : (
            <div className="transcript" style={{ maxHeight: 500, overflowY: 'auto' }}>
              {transcript.map((segment) => (
                <div key={segment.id} style={{ marginBottom: 16 }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 4 }}>
                    {segment.speaker === 'agent' ? (
                      <Bot size={14} style={{ color: 'var(--primary)' }} />
                    ) : (
                      <User size={14} style={{ color: 'var(--muted)' }} />
                    )}
                    <strong style={{ fontSize: 12, color: 'var(--muted)' }}>
                      {segment.speaker === 'agent' ? 'Agent' : 'Caller'}
                    </strong>
                    <span style={{ fontSize: 11, color: 'var(--muted)' }}>
                      {segment.start_time.toFixed(1)}s
                    </span>
                  </div>
                  <p style={{ margin: 0, paddingLeft: 22 }}>{segment.text}</p>
                </div>
              ))}
            </div>
          )}

          {/* Authenticated recording metadata. Storage URIs stay server-side. */}
          {recordingLoading ? (
            <div style={{ marginTop: 16, color: 'var(--muted)', fontSize: 13 }}>
              Loading recording metadata...
            </div>
          ) : recording ? (
            <div style={{ marginTop: 16 }}>
              <h3 style={{ fontSize: 14, marginBottom: 8 }}>Recording</h3>
              <div style={{ fontSize: 13, color: 'var(--muted)', lineHeight: 1.6 }}>
                <div>Content type: {recording.content_type || recording.format}</div>
                <div>Duration: {formatDuration(recording.duration_seconds)}</div>
                <div>Status: {recording.status}</div>
                {downloadError && (
                  <div style={{ color: 'var(--error)' }}>{downloadError}</div>
                )}
              </div>
            </div>
          ) : recordingError ? (
            <div style={{ marginTop: 16, color: 'var(--muted)', fontSize: 13 }}>
              No recording metadata available for this call.
            </div>
          ) : (
            <div style={{ marginTop: 16, color: 'var(--muted)', fontSize: 13 }}>
              Recording status: {recordingStatus}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default CallDetails;
