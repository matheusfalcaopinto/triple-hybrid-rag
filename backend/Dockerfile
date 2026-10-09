# Build stage
FROM python:3.12-slim@sha256:a7f36d5d08e435e7be1f29af824a8863912ffffef0e89b2523404f8e50515be7 AS builder
COPY --from=ghcr.io/astral-sh/uv:0.8.3@sha256:ef11ed817e6a5385c02cd49fdcc99c23d02426088252a8eace6b6e6a2a511f36 /uv /usr/local/bin/uv

ENV UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1
WORKDIR /app

# Lock validation is mandatory; stale locks must fail rather than re-resolve.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-default-groups --no-editable --no-install-project
COPY src/ ./src/
RUN uv sync --locked --no-default-groups --no-editable

# Runtime stage
FROM python:3.12-slim@sha256:a7f36d5d08e435e7be1f29af824a8863912ffffef0e89b2523404f8e50515be7 AS runtime

WORKDIR /app

# Create non-root user
RUN useradd --create-home --shell /bin/bash appuser

# Copy installed packages from builder
COPY --from=builder /opt/venv /opt/venv

# Copy application code
COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser alembic.ini ./

# Switch to non-root user
USER appuser

# Set Python path
ENV PYTHONPATH=/app/src
ENV PYTHONUNBUFFERED=1
ENV PATH="/opt/venv/bin:$PATH"

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz')" || exit 1

# Default command
CMD ["uvicorn", "control_plane.app:app", "--host", "0.0.0.0", "--port", "8000"]
