"""Requirement 8 pre-check: standalone operation.

The real test is physical: unplug the network and the development computer,
start the demo with ./run_demo.sh (or the desktop icon), and complete the
assembly. This script checks the software side beforehand:

  1. everything the app loads is on local disk (model weights / engine)
  2. network state right now (informational)
  3. runs the application and logs every network attempt made from Python
     (socket connect / DNS lookup audit events). Expected: none.

Run it inside a network namespace to also prove the app works with NO
network at all (no sudo needed):

    unshare -rn python verification/req8_standalone_check.py -- --max-seconds 30

Arguments after "--" go to the app (handtrack/app.py). Output: results/req8_<time>.json
"""

import json
import os
import runpy
import socket
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # repo root
sys.path.insert(0, str(ROOT))                  # for `import handtrack` (only when the app starts)
net_events: list[dict] = []


def audit(event, args):
    if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto", "http.client.connect",
                 "urllib.Request"):
        net_events.append({"t": round(time.monotonic() - T0, 2), "event": event, "args": repr(args)[:200]})


def network_reachable() -> bool:
    try:
        socket.create_connection(("8.8.8.8", 53), timeout=1.5).close()
        return True
    except OSError:
        return False


def main():
    argv = sys.argv[1:]
    app_args = argv[argv.index("--") + 1:] if "--" in argv else ["--max-seconds", "30"]

    weights = ROOT / "models" / "hand_v2" / "weights"   # same as hand_pose.MODEL_DIR (not imported: audit must start first)
    files = {"best.engine": (weights / "best.engine").exists(), "best.pt": (weights / "best.pt").exists()}
    online = network_reachable()
    ifaces = sorted(os.listdir("/sys/class/net"))
    print(f"local model files: {files}")
    print(f"network reachable now: {online}   interfaces: {ifaces}")

    sys.addaudithook(audit)
    sys.argv = [str(ROOT / "handtrack" / "app.py")] + app_args
    t_start = time.monotonic()
    ok, err = True, None
    try:
        runpy.run_module("handtrack.app", run_name="__main__", alter_sys=True)
    except SystemExit:
        pass
    except Exception as e:          # report rather than crash: a failure here is a finding
        ok, err = False, f"{type(e).__name__}: {e}"
    ran_s = time.monotonic() - t_start

    results = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model_files": files,
        "network_reachable": online,
        "network_interfaces": ifaces,
        "app_args": app_args,
        "app_ran_ok": ok, "app_error": err, "app_seconds": round(ran_s, 1),
        "python_network_attempts": len(net_events),
        "network_events": net_events[:50],
        "pass": bool(ok and (files["best.engine"] or files["best.pt"]) and not net_events),
    }
    print("\n===== Requirement 8 pre-check =====")
    for k in ("model_files", "network_reachable", "app_ran_ok", "app_error", "app_seconds",
              "python_network_attempts", "pass"):
        print(f"{k:24s} {results[k]}")
    for e in net_events[:10]:
        print("  ", e)
    out = ROOT / "results" / f"req8_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"Saved {out}")


T0 = time.monotonic()
if __name__ == "__main__":
    main()
