#!/usr/bin/env bash
# Run on Server .124 after copying the current infrastructure/server directory.
# Creates one fake call; restarts the seven core containers, without deleting data.
# Requires the migrated demo fixtures. Does not test OS boot or real providers.
set -euo pipefail
umask 077
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVIDENCE_ROOT="${VOICE_AGENT_MIGRATION_EVIDENCE:-/srv/voice-agent/evidence}"
RUN_DIR="$EVIDENCE_ROOT/restart-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$RUN_DIR"
chmod 700 "$RUN_DIR"
MANAGE=(bash "$HERE/manage.sh")
printf 'Evidence: %s\n' "$RUN_DIR"
"${MANAGE[@]}" ps --format json > "$RUN_DIR/containers-before.json"
"${MANAGE[@]}" exec -T control-plane python - before \
    < "$HERE/verify-persistence.py" > "$RUN_DIR/before.json" 2> "$RUN_DIR/before.stderr"
"${MANAGE[@]}" restart > "$RUN_DIR/restart.log" 2>&1
"${MANAGE[@]}" up -d --wait --wait-timeout 180 >> "$RUN_DIR/restart.log" 2>&1
"${MANAGE[@]}" exec -T control-plane python - after "$(cat "$RUN_DIR/before.json")" \
    < "$HERE/verify-persistence.py" > "$RUN_DIR/after.json" 2> "$RUN_DIR/after.stderr"
"${MANAGE[@]}" exec -T engine-db psql -U hermes -d hermes_call_engine -Atc \
    'SELECT version_num FROM alembic_version' > "$RUN_DIR/engine-head.txt"
test "$(cat "$RUN_DIR/engine-head.txt")" = '20260604_0011'
"${MANAGE[@]}" ps --format json > "$RUN_DIR/containers-after.json"
printf 'Core persistence passed. Reports: %s\n' "$RUN_DIR"
