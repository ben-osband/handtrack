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
# xscreensaver ignores xset, so dismiss it once a minute until the demo exits
# ($$ stays the demo's PID through the exec below)
if command -v xscreensaver-command >/dev/null; then
    ( while kill -0 $$ 2>/dev/null; do
          xscreensaver-command -deactivate >/dev/null 2>&1 || true
          sleep 60
      done ) &
fi

# Max clocks give the steadiest 30 FPS. deploy/jetson-clocks.service sets them at
# boot; otherwise try here (only works if sudo needs no password)
if systemctl is-active --quiet jetson-clocks.service; then
    echo "jetson_clocks: on (boot service)"
elif sudo -n jetson_clocks 2>/dev/null; then
    echo "jetson_clocks: on"
else
    echo "jetson_clocks: off (install deploy/jetson-clocks.service, see README)"
fi

exec python -m handtrack.app --fullscreen "$@"
