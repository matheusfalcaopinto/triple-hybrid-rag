# Build context: the sibling hermes-call-engine repository, including uv.lock.
FROM python:3.12-slim@sha256:a7f36d5d08e435e7be1f29af824a8863912ffffef0e89b2523404f8e50515be7 AS builder
COPY --from=ghcr.io/astral-sh/uv:0.8.3@sha256:ef11ed817e6a5385c02cd49fdcc99c23d02426088252a8eace6b6e6a2a511f36 /uv /usr/local/bin/uv

ENV UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1
WORKDIR /app

# A stale lock must fail; do not resolve or add development dependencies here.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-default-groups --no-editable --no-install-project \
    --extra pipecat --extra ngrok --extra webrtc
COPY src/ ./src/
RUN uv sync --locked --no-default-groups --no-editable \
    --extra pipecat --extra ngrok --extra webrtc

FROM python:3.12-slim@sha256:a7f36d5d08e435e7be1f29af824a8863912ffffef0e89b2523404f8e50515be7 AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"
WORKDIR /app

# CPU media/ONNX dependencies; no CUDA runtime or GPU is required.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ffmpeg libgomp1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --shell /usr/sbin/nologin appuser \
    && mkdir -p /app/data/recordings /home/appuser/.cache \
    && chown -R appuser:appuser /app /home/appuser/.cache

COPY --from=builder /opt/venv /opt/venv
COPY --chown=appuser:appuser pyproject.toml uv.lock README.md alembic.ini ./
COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser profiles/ ./profiles/
COPY --chown=appuser:appuser alembic/ ./alembic/

USER appuser

# Pipecat 1.7.0 carries silero_vad.onnx inside its installed package. Initialize
# the same analyzer used by the original engine image, with the runtime user.
RUN python -c "from pipecat.audio.vad.silero import SileroVADAnalyzer; SileroVADAnalyzer(); print('Packaged Silero VAD model initialized on CPU')"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://127.0.0.1:${HTTP_PORT:-8000}/healthz || exit 1

CMD ["uvicorn", "--app-dir", "/app/src", "opencall_engine.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
