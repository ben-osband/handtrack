#!/usr/bin/env bash
# Start the hand-tracking demo on the Jetson alone: no network, no development
# computer (Requirement 8). Extra arguments go to the app (handtrack/app.py), e.g.
#   ./run_demo.sh --task manipulation
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

source "$HOME/miniconda3/bin/activate" handtrack
export DISPLAY="${DISPLAY:-:0}"
export YOLO_OFFLINE=1

# Keep the screen on during the demo (X session setting, no sudo needed)
xset s off -dpms 2>/dev/null || true

# Max clocks give the steadiest 30 FPS; only possible if sudo needs no password here
if sudo -n jetson_clocks 2>/dev/null; then
    echo "jetson_clocks: on"
else
    echo "jetson_clocks: skipped (run 'sudo jetson_clocks' once for steadier FPS)"
fi

exec python -m handtrack.app --fullscreen "$@"
