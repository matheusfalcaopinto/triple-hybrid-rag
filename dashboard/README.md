# Triple-Hybrid-RAG Dashboard

A modern React + FastAPI dashboard for managing the Triple-Hybrid-RAG pipeline with multimodal support.

## Features

- **File Ingestion**: Upload PDF, DOCX, XLSX, CSV, images with OCR support
- **Triple-Hybrid Retrieval**: Query using lexical, semantic, and graph search
- **Configuration Management**: Adjust 60+ RAG parameters in real-time
- **Database Browser**: View documents, chunks, and entities
- **Metrics Dashboard**: Monitor pipeline status and statistics

## Quick Start

### Prerequisites

- Python 3.11+
- Node.js 18+
- PostgreSQL with pgvector extension
- SSL certificates (auto-generated or custom)

### 1. Generate SSL Certificates (First Time Only)

SSL certificates are required for HTTPS access from other machines on your network.

```bash
# Create certificates directory and generate self-signed certificates
mkdir -p dashboard/certs
cd dashboard/certs
openssl req -x509 -newkey rsa:4096 -keyout key.pem -out cert.pem -days 365 -nodes \
  -subj "/C=US/ST=Local/L=Local/O=Dev/CN=localhost" \
  -addext "subjectAltName=DNS:localhost,IP:127.0.0.1,IP:0.0.0.0"
cd ../..
```

### 2. Start the Backend

```bash
# From project root (HTTPS with SSL certificates)
uv run python -m uvicorn dashboard.backend.main:app --reload --host 0.0.0.0 --port 8009 \
  --ssl-keyfile dashboard/certs/key.pem --ssl-certfile dashboard/certs/cert.pem

# OR using main.py directly (auto-detects SSL certs)
uv run python dashboard/backend/main.py
```

The backend will start on `https://0.0.0.0:8009`.

### 3. Start the Frontend

```bash
# From project root
cd dashboard/frontend
npm install  # First time only
npm run dev
```

The frontend will start on `https://0.0.0.0:5173`.

## Accessing the Dashboard

### Local Access (Host Machine)

- **Frontend**: https://localhost:5173
- **Backend API**: https://localhost:8009/api
- **API Docs**: https://localhost:8009/docs

### Network Access (Other Machines)

Replace `<HOST_IP>` with your machine's IP address (e.g., `192.168.1.100`):

- **Frontend**: https://<HOST_IP>:5173
- **Backend API**: https://<HOST_IP>:8009/api

**Note**: Both frontend and backend use HTTPS. You'll need to accept the self-signed certificate warning for both ports (5173 and 8009) in your browser.

To find your IP address:
```bash
# Linux
ip addr show | grep "inet " | grep -v 127.0.0.1

# macOS
ifconfig | grep "inet " | grep -v 127.0.0.1

# Windows
ipconfig | findstr /i "IPv4"
```

### Accepting Self-Signed Certificates

When accessing via HTTPS with self-signed certificates, browsers will show a security warning:

1. **Chrome**: Click "Advanced" → "Proceed to <host> (unsafe)"
2. **Firefox**: Click "Advanced" → "Accept the Risk and Continue"
3. **Safari**: Click "Show Details" → "visit this website"

**Important**: You need to accept the certificate for both:
- Frontend: `https://localhost:5173` (or `https://<IP>:5173`)
- Backend: `https://localhost:8009` (or `https://<IP>:8009`)

The Vite dev server proxies API requests through `/api`, but for direct API access or when the proxy can't reach the backend, you'll need to accept the backend certificate as well.

## Architecture

```
dashboard/
├── backend/
│   ├── main.py          # FastAPI application with HTTPS support
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── App.tsx      # Main application
│   │   ├── components/  # React components
│   │   └── hooks/       # API hooks with dynamic URL
│   └── vite.config.ts   # Vite config with HTTPS & proxy
└── certs/
    ├── cert.pem         # SSL certificate
    └── key.pem          # SSL private key
```

## Configuration

### Environment Variables

The backend reads configuration from the project root `.env` file:

```env
# Database
DATABASE_URL=postgresql://user:pass@localhost:5432/ragdb

# RAG Settings
RAG_ENABLED=true
RAG_LEXICAL_ENABLED=true
RAG_SEMANTIC_ENABLED=true
RAG_GRAPH_ENABLED=true

# OCR Settings
RAG_OCR_ENABLED=true
RAG_OCR_MODE=auto
```

### CORS Configuration

The backend allows all origins by default for local network access. For production, restrict origins in `main.py`:

```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://your-domain.com"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
```

## Route Namespace

The dashboard backend exposes two route namespaces:

### Canonical `/v1/*` (stable contract for new clients)

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/v1/query` | POST | Triple-hybrid retrieval query |
| `/v1/history` | GET | Query history with replay support |
| `/v1/llm-profiles` | GET | List LLM profiles |
| `/v1/providers` | GET | List configured providers |
| `/v1/providers/config` | GET | Provider configuration snapshot |
| `/v1/providers/readiness` | POST | Provider readiness check |
| `/v1/traces/{trace_id}` | GET | Redacted trace detail |
| `/v1/admin/models` | GET | Admin model registry |
| `/v1/review/queue` | GET | Governance review queue |
| `/v1/review/decide` | POST | Governance review decision |
| `/v1/analytics/{engine}` | POST | Analytics engine (9 engines) |
| `/v1/pipelines/export` | POST | Pipeline artifact export |
| `/v1/wizard/deploy` | POST | Setup wizard deploy |
| `/v1/chat/stream` | GET | SSE chat streaming |
| `/htmx/search` | GET | HTMX server-rendered search |

### Compatibility `/api/*` (legacy dashboard support only)

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/health` | GET | Health check |
| `/api/retrieve` | POST | Retrieval query (forwards to `/v1/query`) |
| `/api/database/stats` | GET | Database statistics |

New client work should prefer canonical `/v1/*`. Compatibility `/api/*` routes remain for existing dashboard support and should not become new client contracts.

## Degraded Mode

When external API keys (`OPENAI_API_KEY`, `JINA_API_KEY`) are absent, the backend returns honest degraded responses rather than HTTP 500 errors. Routes that depend on external providers return structured JSON with `status: "degraded"` or `status: "not_ready"` and a `warnings` array describing what is unavailable.

Example degraded response:

```json
{
  "status": "degraded",
  "warnings": ["OPENAI_API_KEY not configured", "JINA_API_KEY not configured"],
  "data": { ... }
}
```

No route throws an unhandled HTTP 500 due to a missing external key. Provider readiness endpoints return `connection_attempted: false` with `ready: false` when keys are absent.

Provider readiness is intentionally conservative. Conditions are reported as
`Configured`, `PolicyAllowed`, `EndpointSafe`, `Reachable`, `Authenticated`,
`ModelCompatible`, `DimensionsCompatible`, and `Ready`. Fake and test-only
providers must not appear as production-ready runtime options; live provider tests
are opt in, and a green response shape is not live provider evidence. The dashboard
redacts secrets, avoids raw absolute paths in telemetry, and uses tenant-scoped
read-only transactions for governance reporting.

Governance routes and CLI-backed summaries are a read-only reporting surface by
default. They require no live external API keys, no OpenAI/Jina credentials, and
don't fix issues. Deferred mutations include gc, repair, reindex, push, sync,
auto-fix, provider config mutation, ingestion mutation, graph mutation, and review
queue mutation. Wiki export is the controlled export exception: without `--output`,
it prints a dry-run summary to stdout; Feature D `WikiExportService` refuses
existing targets.

## Troubleshooting

### Cannot Access from Other Machines

1. **Firewall**: Ensure ports 5173 and 8009 are open
   ```bash
   # Linux (ufw)
   sudo ufw allow 5173/tcp
   sudo ufw allow 8009/tcp
   
   # Linux (firewalld)
   sudo firewall-cmd --add-port=5173/tcp --permanent
   sudo firewall-cmd --add-port=8009/tcp --permanent
   sudo firewall-cmd --reload
   ```

2. **Certificate Issues**: Accept certificates on both ports in your browser

3. **Network**: Ensure both machines are on the same network

### SSL Certificate Errors

If you see certificate errors, regenerate certificates with the correct IP:

```bash
cd dashboard/certs
openssl req -x509 -newkey rsa:4096 -keyout key.pem -out cert.pem -days 365 -nodes \
  -subj "/C=US/ST=Local/L=Local/O=Dev/CN=localhost" \
  -addext "subjectAltName=DNS:localhost,IP:127.0.0.1,IP:<YOUR_IP>"
```

### Backend Not Starting with HTTPS

Ensure certificates exist at `dashboard/certs/key.pem` and `dashboard/certs/cert.pem`. The backend will fall back to HTTP if certificates are not found.

## Development

### Running in HTTP Mode (No Certificates)

If you don't need network access, you can run without HTTPS:

1. Delete or rename the `dashboard/certs` directory
2. Update `useApi.ts` to use `http://localhost:8009/api` directly
3. Start backend and frontend normally

### Custom Ports

To change ports, update:
- Backend: `uvicorn.run(..., port=NEW_PORT)` in `main.py`
- Frontend: `server.port` in `vite.config.ts`
- Proxy target in `vite.config.ts`
