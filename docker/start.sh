#!/bin/bash
set -eu
/opt/mcp/bin/python -m apps.mcp_server.main &
mcp=$!
python -m uvicorn apps.web_player.backend.main:app --host 0.0.0.0 --port 8765 --no-proxy-headers &
web=$!

stop() {
    trap - TERM INT
    kill -TERM "$web" "$mcp" 2>/dev/null || true
    wait "$web" "$mcp" 2>/dev/null || true
}
trap 'stop; exit 0' TERM INT
# A container with only one surviving service cannot process jobs reliably.
wait -n "$web" "$mcp" || true
stop
exit 1
