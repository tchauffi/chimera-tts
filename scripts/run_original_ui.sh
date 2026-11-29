#!/usr/bin/env bash
# Start the original CHIMERA web UI (with the Fit mode) and the torch fit server it talks to.
#
# One-time setup (see README): clone the chimera-tts branch of github.com/tchauffi/chimera-vocal-synth into
# third_party/chimera-vocal-synth (or apply patches/*.patch to upstream), build the wasm
# engine (cargo build -p chimera-wasm --release --target wasm32-unknown-unknown, copy the .wasm to
# src/wasm/chimera.wasm), then `npm install` there.
set -euo pipefail
cd "$(dirname "$0")/.."
UI_PORT="${UI_PORT:-5174}"
FIT_PORT="${FIT_PORT:-8791}"
source .venv/bin/activate
python -m diff_chimera.app --port "$FIT_PORT" > data/fit_server.log 2>&1 &
FIT_PID=$!
trap 'kill $FIT_PID 2>/dev/null' EXIT
cd third_party/chimera-vocal-synth
echo "Fit server: http://127.0.0.1:$FIT_PORT   (log: data/fit_server.log)"
echo "Original UI with the Fit and Neural modes: http://127.0.0.1:$UI_PORT/   (the last two tabs)"
npx vite --host 127.0.0.1 --port "$UI_PORT"
