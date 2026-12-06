#!/usr/bin/env bash
# Start upstream Strata's OpenAI-style server (terminal/serve/server.py) with a Qwen4 config.
#
#   tools/qwen4/start.sh CONFIG [PORT]        (default port 8095, the server's own default; it listens on 127.0.0.1 only)
#
#   CONFIG   your copy of one of configs/qwen4/*.example.json, with /home/YOU and <SP> filled in (see QWEN4.md)
#   PYTHON   the Python that has terminal/requirements.txt installed (default: .venv/bin/python of this repository if
#            it exists, else python3)
#
# The server runs from the repository root and starts the engine named in the config's "exe".  The script also puts the
# config's "lib_dirs" on LD_LIBRARY_PATH, as in our measured runs (the server itself sets them for the engine too).
# Stop it with Ctrl+C.  Then: http://127.0.0.1:PORT/v1 (OpenAI API), /health, /v1/models.
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "usage: tools/qwen4/start.sh CONFIG [PORT]" >&2
    exit 2
fi
CONFIG=$(realpath "$1")
PORT=${2:-8095}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

if [ ! -f "$CONFIG" ]; then
    echo "start.sh: no such config: $CONFIG" >&2
    exit 1
fi
if grep -q -e '/home/YOU' -e '<SP>' "$CONFIG"; then
    echo "start.sh: $CONFIG still has the placeholders /home/YOU or <SP>; fill them in first (QWEN4.md, step 7)." >&2
    exit 1
fi

PY=${PYTHON:-}
if [ -z "$PY" ]; then
    if [ -x "$REPO/.venv/bin/python" ]; then PY="$REPO/.venv/bin/python"; else PY=python3; fi
fi

LIBS=$(python3 -c 'import json, sys; print(":".join(json.load(open(sys.argv[1])).get("lib_dirs") or []))' "$CONFIG")
if [ -n "$LIBS" ]; then
    export LD_LIBRARY_PATH="$LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

cd "$REPO"
echo "starting: $PY terminal/serve/server.py --engine strata --config $CONFIG --port $PORT"
exec "$PY" terminal/serve/server.py --engine strata --config "$CONFIG" --port "$PORT"
