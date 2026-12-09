"""Collect the newest result of each requirement test into one table.

    python verification/results_summary.py          # prints Markdown, writes results/SUMMARY.md

Simulation runs (req6_sim_*, req7_sim_*) are ignored: they test the app
logic, not the system.
"""

import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def latest(req: str):
    files = sorted(p for p in RESULTS.glob(f"{req}_*.json") if "_sim_" not in p.name)
    if not files:
        return None, None
    return files[-1].name, json.loads(files[-1].read_text())


def fmt_pass(ok):
    return "—" if ok is None else ("PASS" if ok else "FAIL")


def rows():
    out = []

    name, r = latest("req1")
    if r:
        out.append(("1 RGB-D acquisition", f"{r['avg_fps_host']} FPS, dropped color/depth "
                    f"{r['dropped_color']}/{r['dropped_depth']}, {r['duration_s']:.0f} s",
                    "records FPS + drops", fmt_pass(r["dropped_color"] == 0 and r["dropped_depth"] == 0), name))

    name, r = latest("req2")
    if r:
        out.append(("2 GPU hand keypoints", f"{r['avg_fps']} FPS over {r['duration_s']:.0f} s "
                    f"({'TensorRT' if r['tensorrt'] else 'PyTorch'}, model alone {r['model_only_fps']} FPS); "
                    f"hand in {r['hand_detected_frac'] * 100:.0f} % of frames",
                    ">= 15 FPS", fmt_pass(r["avg_fps"] >= 15), name))

    name, r = latest("req3")
    if r:
        out.append(("3 3D reconstruction", f"mean |Z error| {r['mean_abs_error_mm']} mm "
                    f"({r['mean_abs_error_pct']} %), max {r['max_abs_error_mm']} mm over "
                    f"{len(r['rows'])} distances ({r['mode']})",
                    "measured vs known Z", "see value", name))

    name, r = latest("req4")
    if r:
        p = r["points"]
        out.append(("4 Stable position", f"filtered p-p (max axis): palm {p['palm']['filtered']['pp_max_mm']} mm, "
                    f"index tip {p['index_tip']['filtered']['pp_max_mm']} mm "
                    f"(raw {p['palm']['raw']['pp_max_mm']} / {p['index_tip']['raw']['pp_max_mm']}); "
                    f"{r['filter']} {r['filter_params']}",
                    "10 s p-p variation", "see value", name))

    name, r = latest("req5")
    if r:
        out.append(("5 Pinch detection", f"{r['trials_correct']}/{r['trials']} trials "
                    f"({r['trial_accuracy'] * 100:.0f} %), {r['state_changes']} state changes "
                    f"(ideal {r['ideal_state_changes']}); thresholds {r['enter_mm']}/{r['exit_mm']} mm",
                    ">= 90 %", fmt_pass(r["pass"]), name))

    name, r = latest("req6")
    if r:
        rate = r.get("success_rate")
        out.append(("6 3D manipulation", f"{r['successes']}/{r['trials_run']} grab→move XYZ→place trials, "
                    f"mean {r.get('mean_time_s_success')} s, {r['avg_fps']} FPS",
                    "grab, move X/Y/Z, release", fmt_pass(None if rate is None else rate > 0 and
                                                          r["all_axes_moved_in_successes"]), name))

    name, r = latest("req7")
    if r:
        out.append(("7 Assembly demo", f"{r['targets_registered']}/{r['targets_total']} targets, "
                    f"{r['total_time_s']} s, {r['grabs']} grabs, {r['releases_off_target']} off-target releases",
                    "all 3 targets register", fmt_pass(r["completed"]), name))

    name, r = latest("req8")
    if r:
        out.append(("8 Standalone", f"network reachable: {r['network_reachable']}; app ran: {r['app_ran_ok']}; "
                    f"network attempts from Python: {r['python_network_attempts']}",
                    "runs with no network / dev PC", fmt_pass(r["pass"]), name))
    return out


def main():
    lines = ["| Requirement | Measured | Criterion | Result | File |", "|---|---|---|---|---|"]
    lines += [f"| {a} | {b} | {c} | {d} | `{e}` |" for a, b, c, d, e in rows()]
    text = "# Requirement results (newest run of each)\n\n" + "\n".join(lines) + "\n"
    print(text)
    (RESULTS / "SUMMARY.md").write_text(text)


if __name__ == "__main__":
    main()
