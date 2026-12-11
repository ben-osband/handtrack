"""3D hand-interaction application.

    python -m handtrack.app                         # Requirement 7: three-cube assembly demonstration
    python -m handtrack.app --task manipulation     # Requirement 6: grab, move in X/Y/Z, release (repeated trials)
    python -m handtrack.app --fullscreen            # final demo look

Pinch (thumb + index) on a cube to grab it, move the hand to move it, open
the fingers to release. A cube released inside its matching wireframe target
snaps in place.

Hand -> scene: hand right/left/up/down move the same way on screen (the
camera view is mirrored); pushing the hand toward the camera/screen moves
deeper into the scene (--invert-z flips this).

Keys (setup only; the task itself is hand-only):
  C    recentre: the current palm position becomes the workspace centre
  R    restart the task
  ESC  quit

The app stays open after the task is finished (ESC to quit; --sim quits by
itself). Results are saved when a task is finished, and on quit if the task in
progress was not saved yet.

--sim runs without the camera: a scripted virtual hand performs the task,
which tests the application logic and rendering on their own.

Results: results/req6_<time>.json or req7_<time>.json (+ screenshots with --screenshots DIR).
"""

import argparse
import json
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import glfw
import numpy as np

from handtrack import RESULTS_DIR, hud
from handtrack.hand_pose import draw_hand     # light: the model itself loads lazily
from handtrack.interaction import Bounds, HandMapping, Interaction, Obj
from handtrack.renderer import Renderer

RED, GREEN, BLUE = (0.9, 0.25, 0.2), (0.25, 0.8, 0.3), (0.25, 0.45, 0.95)
PLACE_TOL = np.array([0.12, 0.12, 0.15])     # per-axis placement tolerance; depth is hardest


# ---------------------------------------------------------------------- tasks
class ManipulationTask:
    """Requirement 6: one cube, a target offset in X, Y and Z; repeated trials."""

    name, req = "manipulation", "req6"
    START = np.array([0.0, 0.5, 0.0])

    def __init__(self, trials=5, time_limit=45.0, seed=None):
        self.trials, self.time_limit = trials, time_limit
        self.rng = np.random.default_rng(seed)
        self.cube = Obj("cube", RED, self.START.copy())
        self.objects = [self.cube]
        self.records = []
        self.reset(time.monotonic())

    def reset(self, t):
        self.records.clear()
        self.trial = 0
        self.pause_until = None
        self.done = False
        self._new_trial(t)

    def _new_trial(self, t):
        r = self.rng
        sx, sz = r.choice([-1, 1], 2)
        ty = r.uniform(0.85, 1.15) if r.random() < 0.5 else r.uniform(0.15, 0.2)
        self.cube.pos = self.START.copy()
        self.cube.placed = False
        self.cube.target = np.array([sx * r.uniform(0.5, 0.9), ty, sz * r.uniform(0.5, 0.9)])
        self.t_start = t
        self.grabs = self.releases = 0
        self.max_disp = np.zeros(3)
        self.msg = None

    def on_frame(self, t, it: Interaction, events):
        if self.done or (self.pause_until and t < self.pause_until):
            return
        if self.pause_until:
            self.pause_until = None
            it.grabbed = None       # a cube grabbed during the pause must not jump when it is reset
            self._new_trial(t)
            return
        for kind, _ in events:
            self.grabs += kind == "grab"
            self.releases += kind == "release"
        self.max_disp = np.maximum(self.max_disp, np.abs(self.cube.pos - self.START))
        success = any(k == "place" for k, _ in events)
        timeout = t - self.t_start > self.time_limit
        if success or timeout:
            if it.grabbed is not None:            # time ran out mid-grab
                it.grabbed = None
            rec = {"trial": self.trial + 1, "success": success, "time_s": round(t - self.t_start, 2),
                   "grabs": self.grabs, "releases": self.releases,
                   "target_offset": [round(float(v), 2) for v in self.cube.target - self.START],
                   "max_displacement_xyz": [round(float(v), 2) for v in self.max_disp],
                   "moved_all_axes": bool(np.all(self.max_disp >= 0.3))}
            self.records.append(rec)
            self.msg = f"Trial {self.trial + 1}: " + (f"placed in {rec['time_s']:.1f} s" if success else "timed out")
            self.trial += 1
            if self.trial >= self.trials:
                self.done = True
            else:
                self.pause_until = t + 2.0

    # --- what the HUD shows
    title, subtitle, list_title = "Move the cube", "Carry the red cube into its outline", "Trials"

    def stats(self, t):
        el = 0.0 if self.done or self.pause_until else t - self.t_start
        return [("Trial", f"{min(self.trial + 1, self.trials)}/{self.trials}"),
                ("Time", f"{el:4.1f}/{self.time_limit:.0f}s")]

    def checklist(self):
        items = []
        for i in range(self.trials):
            if i < len(self.records):
                r = self.records[i]
                items.append((None, f"Trial {i + 1}", f"{r['time_s']:.1f} s" if r["success"] else "timed out",
                              "done" if r["success"] else "fail"))
            else:
                items.append((None, f"Trial {i + 1}", "", "active" if i == self.trial and not self.done else "todo"))
        return items

    def banner(self, t):
        """(text, subtext, big) or None."""
        if self.done:
            ok = sum(r["success"] for r in self.records)
            return f"{ok} of {self.trials} trials successful", "R to run again, Esc to quit", True
        return (self.msg, None, False) if self.pause_until else None

    def results(self):
        ok = sum(r["success"] for r in self.records)
        return {"task": self.name, "trials_run": len(self.records), "successes": ok,
                "success_rate": round(ok / len(self.records), 3) if self.records else None,
                "all_axes_moved_in_successes": all(r["moved_all_axes"] for r in self.records if r["success"]),
                "mean_time_s_success": round(float(np.mean([r["time_s"] for r in self.records if r["success"]])), 2)
                if ok else None,
                "trials": self.records}


class AssemblyTask:
    """Requirement 7: place three cubes into their outlines, which form a small structure
    (two blocks side by side, the third bridging on top). Every placement needs X, Y and Z motion."""

    name, req = "assembly", "req7"
    LAYOUT = [  # name, color, start, target
        ("blue", BLUE, (-1.0, 0.6, 0.5), (0.45, 0.125, -0.5)),
        ("green", GREEN, (-0.45, 0.95, 0.85), (0.75, 0.125, -0.5)),
        ("red", RED, (-0.8, 0.125, 0.1), (0.6, 0.375, -0.5)),
    ]

    def __init__(self):
        self.objects = [Obj(n, c, np.array(s, float), target=np.array(t, float)) for n, c, s, t in self.LAYOUT]
        self.reset(time.monotonic())

    def reset(self, t):
        for o, (_, _, start, _) in zip(self.objects, self.LAYOUT):
            o.pos, o.placed = np.array(start, float), False
        self.t_start = t
        self.t_first_move = None
        self.placed_at = {}
        self.grabs = self.releases = 0
        self.done = False
        self.t_done = None

    def on_frame(self, t, it: Interaction, events):
        if self.done:
            return
        for kind, name in events:
            if kind == "grab":
                self.grabs += 1
                self.t_first_move = self.t_first_move or t
            elif kind == "release":
                self.releases += 1
            elif kind == "place":
                self.placed_at[name] = round(t - self.t_first_move, 2)
            elif kind == "complete":
                self.done, self.t_done = True, t

    # --- what the HUD shows
    title, subtitle, list_title = "Build the structure", "Put each cube into its matching outline", "Cubes"

    def stats(self, t):
        # the clock starts at the first grab, so camera and model start-up do not count
        el = (self.t_done or t) - self.t_first_move if self.t_first_move else 0.0
        return [("Placed", f"{sum(o.placed for o in self.objects)}/{len(self.objects)}"), ("Time", f"{el:5.1f}s")]

    def checklist(self):
        return [(o.color, f"{o.name.capitalize()} cube",
                 f"{self.placed_at[o.name]:.1f} s" if o.name in self.placed_at else "",
                 "done" if o.placed else "active") for o in self.objects]

    def banner(self, t):
        """(text, subtext, big) or None."""
        if self.done:
            return ("Structure complete!", f"{self.t_done - self.t_first_move:.1f} seconds   ·   "
                    "R to play again, Esc to quit", True)
        if self.t_first_move is None:      # the clock waits for this first grab
            return "Pinch a cube to grab it and start the clock", None, False
        return None

    def results(self):
        return {"task": self.name, "completed": self.done,
                "targets_registered": sum(o.placed for o in self.objects), "targets_total": len(self.objects),
                "total_time_s": round(self.t_done - self.t_first_move, 2) if self.done else None,  # from first grab
                "time_from_task_start_s": round(self.t_done - self.t_start, 2) if self.done else None,
                "placed_at_s": self.placed_at, "grabs": self.grabs, "releases": self.releases,
                "releases_off_target": self.releases - len(self.placed_at)}


TASKS = {"manipulation": ManipulationTask, "assembly": AssemblyTask}


# ------------------------------------------------------------------ autopilot
class Autopilot:
    """Scripted virtual hand for --sim: reaches each object, pinches, carries it to its target.

    Moves at a fixed speed with a little noise, like a (very steady) user."""

    def __init__(self, task, it: Interaction, speed=1.2, noise=0.004, seed=0):
        self.task, self.it = task, it
        self.speed, self.noise = speed, noise
        self.rng = np.random.default_rng(seed)
        self.hand = np.array([0.0, 0.8, 0.6])
        self.pinched = False
        self.wait = 0

    def step(self, dt):
        if self.wait > 0:
            self.wait -= 1
            return True, self.pinched, self.hand + self.rng.normal(0, self.noise, 3)
        todo = [o for o in self.task.objects if not o.placed and o.target is not None]
        if todo and not getattr(self.task, "pause_until", None):
            o = self.it.grabbed or todo[0]
            if self.it.grabbed is None:
                goal = o.pos + np.array([0.03, 0.02, 0.0])
                if np.linalg.norm(goal - self.hand) < 0.04:
                    if self.pinched:            # opened after the last drop; now close
                        self.pinched = False
                    else:
                        self.pinched = True
                    self.wait = 5
                else:
                    self.pinched = False
            else:
                goal = self.hand + (o.target - o.pos)
                if np.linalg.norm(o.target - o.pos) < 0.03:
                    self.pinched = False
                    self.wait = 8
            d = goal - self.hand
            n = np.linalg.norm(d)
            if n > 1e-6 and self.wait == 0:
                self.hand = self.hand + d / n * min(n, self.speed * dt)
        return True, self.pinched, self.hand + self.rng.normal(0, self.noise, 3)


# ------------------------------------------------------------- vision thread
class VisionThread(threading.Thread):
    """Camera + hand tracking in the background; the main thread renders the newest result.

    Rendering frame N then overlaps inference on frame N+1, which keeps the
    whole application at the camera's 30 FPS (single-threaded it was ~23)."""

    def __init__(self, cam, tracker):
        super().__init__(daemon=True)
        self.cam, self.tracker = cam, tracker
        self.cond = threading.Condition()
        self.item = None            # (seq, color image, HandState)
        self.seq = 0
        self.running = True
        self.error = None

    def run(self):
        try:
            while self.running:
                f = self.cam.read()
                if f is None:
                    continue
                st = self.tracker.update(f)
                with self.cond:
                    self.seq += 1
                    self.item = (self.seq, f.color, st)
                    self.cond.notify_all()
        except Exception as e:          # surface camera/model errors in the main thread
            self.error = e
            with self.cond:
                self.cond.notify_all()

    def get(self, last_seq, timeout=1.0):
        """Newest result once it differs from last_seq (or None after timeout)."""
        with self.cond:
            self.cond.wait_for(lambda: self.seq != last_seq or self.error is not None, timeout)
            if self.error is not None:
                raise self.error
            return self.item if self.seq != last_seq else None

    def stop(self):
        self.running = False
        self.join(timeout=2)


# ------------------------------------------------------------------------ HUD
TOP_BAR_H = 128


def build_overlays(ren: Renderer, task, it: Interaction, cam_img, fps: int, now: float):
    """Everything drawn over the 3D scene, as (image, x, y_top) in window pixels."""
    pw, W, H = ren.panel_w, ren.width, ren.height
    vw = W - pw
    out = []
    ch = 0
    if cam_img is not None:                      # camera view in the very top-left corner
        cam = hud.camera_view(cam_img, pw)
        out.append((cam, 0, 0))
        ch = cam.shape[0]
    held = it.grabbed.name if it.grabbed is not None else None
    out.append((hud.side_panel(pw, H - ch, it.state, held, task.list_title, tuple(task.checklist()), fps), 0, ch))
    out.append((hud.top_bar(vw, TOP_BAR_H, task.title, task.subtitle), pw, 0))
    stats = hud.stats_box(TOP_BAR_H, tuple(task.stats(now)))
    out.append((stats, W - stats.shape[1], 0))
    b = task.banner(now)
    o = it.grabbed
    if b is not None:
        text, sub, big = b
        img = hud.banner(text, big, sub)
        y = TOP_BAR_H + 40 if big else H - img.shape[0] - 40    # results card up high, clear of the scene
        out.append((img, pw + (vw - img.shape[1]) // 2, y))
    elif o is not None and o.target is not None and not o.placed:
        img = hud.guide_card(o.name, o.color, o.target - o.pos, PLACE_TOL)
        out.append((img, W - img.shape[1] - 32, H - img.shape[0] - 32))
    return out


# ----------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=list(TASKS), default=list(TASKS)[-1])
    ap.add_argument("--trials", type=int, default=5, help="manipulation trials")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--size", type=int, nargs=2, default=[1600, 900], metavar=("W", "H"))
    ap.add_argument("--invert-z", action="store_true", help="hand toward camera = toward viewer")
    ap.add_argument("--filter", choices=["ema", "one_euro"], default="ema",
                    help="position smoothing: ema (proposal) or one_euro (less lag while moving)")
    ap.add_argument("--alpha", type=float, default=0.4, help="EMA filter alpha")
    ap.add_argument("--min-cutoff", type=float, default=0.5, help="One-Euro: smoothing at rest (Hz; lower = steadier)")
    ap.add_argument("--beta", type=float, default=0.01, help="One-Euro: speed response (higher = less lag while moving)")
    ap.add_argument("--enter", type=float, default=None, help="pinch enter threshold, mm")
    ap.add_argument("--exit", type=float, default=None, help="pinch exit threshold, mm")
    ap.add_argument("--rotation", action="store_true",
                    help="optional feature: a grabbed cube also turns with the palm")
    ap.add_argument("--sim", action="store_true", help="no camera: scripted virtual hand")
    ap.add_argument("--screenshots", type=Path, default=None, help="save PNGs here (every 2 s + events)")
    ap.add_argument("--max-seconds", type=float, default=None, help="quit after this long")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    t0 = time.monotonic()
    task = TASKS[args.task](**({"trials": args.trials, "seed": args.seed} if args.task == "manipulation" else {}))
    bounds = Bounds()
    it = Interaction(task.objects, bounds, place_tol=PLACE_TOL, rotate=args.rotation)
    mapping = HandMapping(invert_z=args.invert_z)

    cam = vision = pilot = None
    if args.sim:
        pilot = Autopilot(task, it, seed=args.seed or 0)
    else:
        from handtrack.camera import RGBDCamera
        from handtrack.gestures import PinchDetector
        from handtrack.hand_pose import HandPoseModel
        from handtrack.tracker import HandTracker
        model = HandPoseModel()
        model.warmup()
        cam = RGBDCamera()
        cam.start()
        pk = {k: v for k, v in (("enter_mm", args.enter), ("exit_mm", args.exit)) if v is not None}
        tracker = HandTracker(cam.intrinsics, cam.depth_scale, model, args.filter, filter_params(args),
                              pinch=PinchDetector(**pk))
        vision = VisionThread(cam, tracker)
        vision.start()

    ren = Renderer(*args.size, fullscreen=args.fullscreen, title=f"handtrack - {task.name}", top_inset=TOP_BAR_H)
    if args.screenshots:
        args.screenshots.mkdir(parents=True, exist_ok=True)
    next_shot, n_shot = 0.0, 0
    frame_times = []
    done_at = None                  # --sim only: quit a few seconds after finishing
    saved = False                   # results of the current task already written
    fps, fps_shown_at = 0, 0.0
    log_events = []
    last_seq, st = 0, None
    seqs = []
    try:
        while not ren.should_close():
            now = time.monotonic()
            for k in ren.poll_keys():
                if k == glfw.KEY_ESCAPE:
                    raise KeyboardInterrupt
                if k == glfw.KEY_R:
                    task.reset(now)
                    saved = False
                    it.grabbed = it.hovered = None
                if k == glfw.KEY_C and st is not None and st.tracking:
                    mapping.recenter(st.palm)

            cam_img, hand_r = None, None
            if pilot is not None:
                dt = (now - frame_times[-1]) if frame_times else 1 / 30
                tracking, pinched, hand_w = pilot.step(min(dt, 0.1))
                cam_img = np.zeros((240, 320, 3), np.uint8)
                cv2.putText(cam_img, "SIMULATION", (60, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, (200, 200, 200), 2)
                cv2.putText(cam_img, "scripted hand, no camera", (40, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (160, 160, 160), 1)
                if frame_times:                         # pace to ~30 FPS like the camera would
                    time.sleep(max(0.0, 1 / 30 - (now - frame_times[-1])))
                    now = time.monotonic()
            else:
                item = vision.get(last_seq)
                if item is None:
                    continue
                last_seq, cam_img, st = item
                seqs.append(last_seq)
                now = time.monotonic()
                tracking, pinched = st.tracking, st.pinched
                hand_w = mapping.to_world(st.palm) if st.tracking else None
                r = st.palm_rotation if args.rotation else None
                hand_r = mapping.rotation_to_world(r) if r is not None else None
                if st.hand is not None:
                    draw_hand(cam_img, st.hand, label=False)
                cam_img = cv2.flip(cam_img, 1)          # mirror, so the inset moves like the scene

            events = it.update(tracking, pinched, hand_w, hand_r)
            task.on_frame(now, it, events)
            for e in events:
                log_events.append({"t": round(now - t0, 2), "event": e[0], "object": e[1]})
            frame_times.append(now)
            if len(frame_times) > 31 and now >= fps_shown_at + 1.0:      # FPS over the last 30 frames,
                fps = round(30 / (frame_times[-1] - frame_times[-31]))     # shown once a second
                fps_shown_at = now

            ren.draw(task.objects, it, bounds, build_overlays(ren, task, it, cam_img, fps, now), swap=False)
            if args.screenshots and (now - t0 >= next_shot or events):
                cv2.imwrite(str(args.screenshots / f"{task.req}_{n_shot:04d}.png"), ren.screenshot())
                n_shot += 1
                next_shot = now - t0 + 2.0
            glfw.swap_buffers(ren.win)

            if task.done and not saved:
                save_results(args, task, it, frame_times, seqs, log_events)
                saved = True
            if args.sim and task.done and done_at is None:
                done_at = now
            if done_at is not None and now - done_at > 4.0:
                break
            if args.max_seconds and now - t0 > args.max_seconds:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if vision is not None:
            vision.stop()
        if cam is not None:
            cam.stop()
        ren.close()

    if not saved:
        save_results(args, task, it, frame_times, seqs, log_events)


def filter_params(args) -> dict:
    return {"alpha": args.alpha} if args.filter == "ema" else {"min_cutoff": args.min_cutoff, "beta": args.beta}


def save_results(args, task, it: Interaction, frame_times, seqs, log_events):
    """Write results/<req>_<time>.json for the session so far and print a summary."""
    ft = np.array(frame_times)
    res = {"timestamp": datetime.now().isoformat(timespec="seconds"), "sim": args.sim, "rotation": args.rotation,
           "invert_z": args.invert_z, "filter": args.filter, "filter_params": filter_params(args),
           "avg_fps": round((len(ft) - 1) / (ft[-1] - ft[0]), 1) if len(ft) > 1 else None,
           "duration_s": round(float(ft[-1] - ft[0]), 1) if len(ft) > 1 else 0,
           "frame_interval_ms_p95": round(float(np.percentile(np.diff(ft), 95) * 1e3), 1) if len(ft) > 2 else None,
           "camera_frames_not_rendered": int((np.diff(seqs) - 1).sum()) if len(seqs) > 1 else None,
           **task.results(), "counts": it.counts, "events": log_events}
    out_dir = RESULTS_DIR
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"{task.req}_{'sim_' if args.sim else ''}{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k not in ("events", "trials", "objects")}, indent=2))
    print("Saved", out)


if __name__ == "__main__":
    main()
