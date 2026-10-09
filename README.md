# Voice Agent Pipecat

Voice-product workspace with a Pipecat/Twilio runtime, a separate control-plane,
and a governed catalog of CRM, knowledge, calendar, and communication tools.

The product path is the React application → control-plane → separate
Hermes/OpenCall engine. The root Pipecat runtime described below is a compatibility
path, not the canonical product deployment. Both remain local candidates until
their supported paths are qualified. Start with the
[project guide](docs/project_master_guide.md),
[verification commands](docs/development/PROJECT_VERIFICATION.md) and
[readiness matrix](docs/certification/p1-readiness-matrix.md).

## Quick Start

These commands start the root compatibility runtime. For reproducible installs,
use the locked environments documented in the verification guide.

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -e .

# For WhatsApp Calling (WebRTC), also install:
pip install -e ".[webrtc]"

# Copy and configure environment
cp .env.example .env
# Edit .env with your API keys

# Run the chat interface
./scripts/run_chat.sh
```

## Features

### Core Pipeline

- **Pipecat Framework**: Modern async pipeline architecture
- **Governed tool catalog**: production, candidate, mock, and disabled tiers with
  tenant/agent allowlists, timeouts, rate limits, and redacted audit
- **Cartesia TTS/STT**: High-quality Portuguese voice
- **Silero VAD**: Voice activity detection
- **Twilio Integration**: WebSocket media streaming

### 📼 Call Recording

Record both sides of the conversation for quality assurance and training.

```bash
RECORDING_ENABLED=true
RECORDING_PATH=data/recordings
```

### ⏱️ Smart Turn Detection

Handle user inactivity with configurable warnings and graceful call termination.

```bash
USER_IDLE_WARNING_SECONDS=8.0   # Warn after silence
USER_IDLE_MAX_WARNINGS=2        # End after N warnings
```

### 📞 Voicemail Detection

Detect voicemail/answering machines on outbound calls using Twilio AMD.

```bash
VOICEMAIL_DETECTION_ENABLED=true
TWILIO_ACCOUNT_SID=your-sid
TWILIO_AUTH_TOKEN=your-token
```

**API Endpoint:**

```bash
curl -X POST https://your-domain/api/outbound-call \
  -H "Authorization: Bearer $RUNTIME_SERVICE_BEARER_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"to_number": "+1234567890"}'
```

### 💬 WhatsApp Business Calling (experimental/P2)

Receive voice calls via WhatsApp using Meta's Business Calling API.

```bash
WHATSAPP_CALLING_ENABLED=true
META_ACCESS_TOKEN=your-token
WHATSAPP_PHONE_NUMBER_ID=your-id
```

> **Note:** This path is not part of the certified P0/P1 launch. It remains an
> experimental adapter until WebRTC media and provider callbacks pass live
> conformance tests.

## Directory Structure

```
src/voice_agent/
├── app.py              # FastAPI server with Twilio webhooks
├── bot.py              # Pipecat pipeline builder
├── config.py           # Settings from .env
├── context.py          # Customer prefetch & prompts
├── tools/              # Governed tool catalog; only a bounded subset is exposed
├── services/           # WhatsApp, Evolution, Outbound, Meta Calling
├── processors/         # Idle handler, custom processors
├── communication/      # Event storage
├── transports/         # Twilio WebSocket, WhatsApp WebRTC
└── utils/              # Database client
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/incoming-call` | POST | Twilio incoming call webhook |
| `/media-stream` | WS | Twilio media stream WebSocket |
| `/api/outbound-call` | POST | Initiate outbound call |
| `/amd-callback` | POST | Twilio AMD result webhook |
| `/call-status` | POST | Call status updates |
| `/whatsapp/call/webhook` | GET/POST | Meta WhatsApp calling webhook |

## Tools Available

| Category | Tools |
|----------|-------|
| Production default | Read-only CRM/customer lookup, textual knowledge, call termination, time and calculations |
| Candidate | CRM mutations, tasks, calendar, email and the selected WhatsApp backend; requires an explicit allowlist |
| Mock | Weather; development/test only |
| Disabled | System information and the duplicate WhatsApp registry |

These are legacy tool-policy tiers, not production certification. The legacy
CRM handlers and automatic customer prefetch are not organization-scoped; do not
enable them against shared-tenant data. The canonical control-plane tool gateway
derives organization scope from the persisted call and CRM binding. See the
[current review](docs/certification/repository-closeout-review-2026-09-07.md).

## Environment Variables

See `.env.example` for all configuration options. Key sections:

| Section | Variables |
|---------|-----------|
| OpenAI LLM | Model, key and endpoint |
| Cartesia TTS/STT | Key, voice and model settings |
| Supabase | URL and service key |
| Tool governance | Environment, allow/deny lists, timeout and rate limit |
| Twilio/runtime security | Provider credentials, service bearer and callback signature policy |
| Optional adapters | Recording, WhatsApp Calling and local speech profiles |

## Scripts

| Script | Description |
|--------|-------------|
| `scripts/run_chat.sh` | Interactive terminal chat |
| `scripts/run_local.py` | Start local server |
| `scripts/pipecat_chat.py` | Chat without voice |

## Testing

```bash
# Run root compatibility-runtime tests (not the whole product)
PYTHONPATH=src python -m pytest tests/ -v

# Product gates; use their separate documented environments
bash scripts/verify_p0_p1.sh backend
bash scripts/verify_p0_p1.sh frontend
bash scripts/verify_p0_p1.sh static
```

## Database

The agent uses Supabase for CRM data. See `database/schema.sql` for the fresh baseline schema.

```bash
cd database
docker-compose up -d
```

## Knowledge Search

In-repo RAG was intentionally removed from this baseline. The external RAG service is future work and is not integrated here yet.

The `search_knowledge_base` tool remains as a non-RAG compatibility seam. Today it can read simple textual `knowledge_base` records when Supabase is configured, or return a clear unconfigured response when no provider is available.

## Known Follow-ups

- The backend and active frontend implement operational workflows; invitation
  delivery/acceptance, password recovery and live certification remain open.
- Frontend package tooling, Python locks, contracts and migrations exist in the
  working tree but still require an intentional tracked release snapshot and CI.
- Producer handoff continuity, enabled legacy boundaries, shared-ticket topology
  and uncertain external-write outcomes remain tracked correctness/release work.
- Real provider approval, browser/Coturn media, scoped CRM and operational
  restore/rollback/soak evidence must be collected for the supported deployment.

See the [remaining backlog](docs/remaining-backlog.md) for explicit unavailable
scope. Local tests and a successful build do not promote a capability to production.

## License

Proprietary
