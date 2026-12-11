# Overnight report: Requirements 2–8 (Dec 8–9, updated Dec 9)

**Short version.** Requirements 2–8 are built and committed, each on its own branch,
plus the optional rotation feature. Since the first version of this report:

- **Hand-pose model v2** replaced the first model. It's trained with FreiHAND and HaGRID
  added, and it now follows single bent fingers and pinches. You checked it live with req2.
- req2 now shows **up to two hands**.
- The repository was **reorganized** into folders (see *Repository layout*).

The checks that need a real hand for Requirements 3–8 are still yours to do, using the
checklist below. Nothing was pushed or merged into `main`.

## Status by requirement

| # | Requirement | Built | Verified so far | Still needed from you |
|---|---|---|---|---|
| 2 | GPU hand keypoints | `handtrack/hand_pose.py`, `verification/req2_keypoints.py`, TensorRT engine, model v2 | **30 FPS for 60 s, 0 dropped frames** (camera-limited; the v2 engine takes ≈ 20 ms per frame on its own). Proposal minimum is 15 FPS. **Your visual check: v2 tracks bent fingers.** | Done. Optionally, an official 60 s run with your hand for the results table |
| 3 | 3D reconstruction | `handtrack/geometry.py`, `verification/req3_depth_accuracy.py` | Unit tests; depth noise σ ≈ 1.5 mm at 1 m | Tape-measure run |
| 4 | Stable position | `handtrack/filtering.py`, `handtrack/tracker.py`, `verification/req4_stationary.py` | Unit tests; traces from a real (moving) hand look right | 10 s still-hand run |
| 5 | Pinch ≥ 90 % | `handtrack/gestures.py`, `verification/req5_pinch_trials.py` | Unit tests for hysteresis and scoring | 20 prompted trials (~2 min). This matters most with v2, since pinches now track |
| 6 | Grab / move XYZ / release | `handtrack/interaction.py`, `handtrack/renderer.py`, `handtrack/app.py --task manipulation` | Scripted virtual hand places every trial with real XYZ motion | 5 trials with your hand |
| 7 | Assembly demo | `handtrack/app.py` (default task) | Scripted hand completes all 3 targets in 16 s | Do the assembly |
| 8 | Standalone | `run_demo.sh`, `verification/req8_standalone_check.py`, desktop icon | **Passed:** 0 network calls, and the full app runs with no network at all. Rechecked after the reorganization: the app ran 30 s with the v2 model and made 0 network attempts | Unplug the network, close the dev session, run `./run_demo.sh` |
| opt | Hand rotation | `handtrack/app.py --rotation` | Unit tests; a rotated cube renders correctly | Try it if you want it in the demo |

What the app looks like with a simulated hand and no camera:
`docs/img/assembly_start_sim.png`, `assembly_carry_sim.png`, `assembly_complete_sim.png`,
`manipulation_trial_sim.png`.

## How the system works

Each camera frame goes through this pipeline:

```
Gemini 2 ─► camera ─► hand_pose (GPU) ─► geometry ─► filtering ─► gestures ─► interaction ─► renderer
 RGB+depth   frames    21 keypoints       3D in mm    smoothing    pinch?      grab/move/    3D scene
                       per hand                                                release
            └──────────────── tracker runs these four steps ─────────────────┘
```

`app.py` runs the camera and tracker on a background thread and draws on the main thread.
Inference for the next frame therefore overlaps with drawing the current one.

## What each piece does

### `handtrack/`: the library and the app

- **`camera.py`**: opens the Gemini 2 at 640×480 color and depth, 30 fps.
  - The camera aligns depth to the color image in hardware, so `depth[v, u]` is the depth
    at color pixel (u, v). The rest of the code never has to match the two images up.
  - Color and depth in each frame are captured together (frame sync).
  - Per-frame work is kept minimal. Depth stays as raw 16-bit values and is converted to mm
    only at the few pixels later stages ask for.
  - It also reads the color camera's intrinsics (focal length and centre), which 3D
    reconstruction needs.
- **`hand_pose.py`**: finds hands and their 21 keypoints on the GPU.
  - The model is YOLOv8n-pose, fine-tuned for hands (`models/hand_v2`). It runs as a
    TensorRT FP16 engine sized to the camera's 480×640 frame, so no time is spent on padding.
  - It falls back to the PyTorch weights if the engine hasn't been built.
  - `detect()` returns the most confident hand; the interaction uses one hand.
    `detect_all()` returns every hand, which req2 uses to draw both.
  - `draw_hand()` draws the skeleton, coloured by finger. Every joint is a white dot with a
    dark outline, and the six key points are larger.
  - `python -m handtrack.hand_pose --export` rebuilds the engine in about 8 min.
  - It sets `YOLO_OFFLINE=1`, so Ultralytics never contacts the internet.
- **`geometry.py`**: turns keypoints into 3D points in mm with the pinhole model:
  X = (u − cx)·Z/fx, Y = (v − cy)·Z/fy.
  - Depth at a single pixel is unreliable at a fingertip: often missing, or it hits the
    background beside the finger. So each keypoint samples a small window and uses a
    "foreground" median, meaning only the pixels near the nearest surface.
  - If a keypoint's depth is still missing, or more than 120 mm from the palm's, it takes the
    palm depth. This is the proposal's fallback.
  - `palm_frame()` gives the palm's orientation, for the optional rotation feature.
- **`filtering.py`**: smooths the 3D points over time.
  - `OneEuroFilter` is **the default** (min-cutoff 0.5 Hz, beta 0.01). It is an exponential
    average whose strength depends on speed: heavy smoothing while the hand is still, light
    smoothing while it moves. So it doesn't trade jitter against lag the way a fixed average
    does.
  - `ExpFilter` is the proposal's exponential moving average: P_f = a·P + (1 − a)·P_f.
    Smaller `a` means steadier but slower. Use it with `--filter ema`.
  - The app, req4 and req5 share the same options: `--filter`, `--alpha`, `--min-cutoff`
    and `--beta`.
  - Both hold the last value through a missing frame and reset when the hand is lost, so a new
    hand doesn't slide in from the old position.
- **`gestures.py`**: `PinchDetector` decides pinched or released from the 3D distance between
  the thumb and index fingertips.
  - It uses two thresholds: pinch below 30 mm, release above 50 mm. This hysteresis stops
    noise near a single threshold from flickering the state.
  - `run_detector()` replays a recorded distance trace, so req5 can try other thresholds
    offline.
- **`tracker.py`**: `HandTracker` runs one frame through hand_pose → geometry → filtering →
  gestures and returns a `HandState`. That holds the palm centre, the pinch point, the pinch
  distance, whether the hand is pinched, and optionally the palm rotation.
  - The **palm centre** (mean of the wrist and three knuckles) is the hand position. It's the
    steadiest point, and it doesn't move when you pinch.
  - Short detection dropouts (a few frames) keep the last state instead of losing the hand.
- **`interaction.py`**: the interaction logic, with no graphics.
  - `HandMapping` converts the palm position in mm to scene coordinates. It mirrors left and
    right so the scene moves the way your hand does, and sets the gain (150 mm of hand motion
    per scene unit in X, 130 mm in Y and Z).
  - **C** recentres the workspace on your current hand position.
  - `Interaction` is the state machine: no hand → open hand → hovering over a cube → grabbed
    (pinch *started* while hovering) → released.
  - A grabbed cube moves by however much your hand has moved since the grab. On release, a
    cube within tolerance of its target snaps onto it and locks.
- **`renderer.py`**: draws the scene with OpenGL: lit cubes, wireframe targets, a floor and
  a back wall.
  - Depth is hard to judge on a flat screen, so every cube and the hand cursor have a floor
    shadow and a drop line.
  - A side panel shows the camera image with the skeleton, plus status text.
  - If fullscreen isn't possible (X reports no monitor), it falls back to a borderless window
    the size of the screen.
- **`app.py`**: the application.
  - `AssemblyTask` (default, Requirement 7): place three cubes into outlines that form a
    small structure.
  - `ManipulationTask` (`--task manipulation`, Requirement 6): repeated trials of one cube
    with a target offset in X, Y and Z.
  - `VisionThread` runs the camera and tracker in the background.
  - `--sim` replaces the camera with `Autopilot`, a scripted hand that does the task, to
    test the logic and graphics alone.
  - Other flags: `--rotation` (turn a grabbed cube with your palm), `--invert-z`,
    `--filter`/`--min-cutoff`/`--beta`/`--alpha`, `--enter`/`--exit`, `--fullscreen`.
  - Keys: **C** recentre, **R** restart, **ESC** quit.
  - Results are saved to `results/req6_*.json` or `results/req7_*.json`.
- **`viz.py`**: a small helper that draws the text panels on camera images.

### `verification/`: one test per requirement

Each script measures its requirement's success criterion from the proposal. It prints the
result and saves it as JSON in `results/`.

- **`req1_acquisition.py`**: acquisition frame rate and dropped frames, from the camera's
  hardware frame counter.
- **`req2_keypoints.py`**: live skeleton (up to two hands) for 60 s. It reports loop FPS
  (needs ≥ 15), model timing, how often a hand was detected, and how often two were.
- **`req3_depth_accuracy.py`**: live XYZ of the landmarks. Hold your fingertip at
  tape-measured distances and press SPACE. It compares measured Z with the true distance and
  saves a plot. `--mode center` measures a flat surface instead, to separate camera error from
  fingertip error.
- **`req4_stationary.py`**: hold your hand still for 10 s. It reports the peak-to-peak
  movement of the filtered position per axis. It then replays the raw data through other
  filter strengths, to show stability against lag.
- **`req5_pinch_trials.py`**: prompts you to PINCH or RELEASE in random order and scores
  detection accuracy (needs ≥ 90 %). It then replays the recorded distances against other
  threshold pairs and prints the best pair.
- **`req8_standalone_check.py`**: checks that the model files are local, then runs the app
  while logging every network attempt Python makes. The expected count is zero. Run it under
  `unshare -rn` to prove the app works with no network at all.
- **`results_summary.py`**: collects the newest result of each test into one table,
  `results/SUMMARY.md`, for the final presentation.

Requirements 6 and 7 are tested with the app itself (see the checklist).

### `training/`: the hand-pose model (runs on the Pitt CRC)

- **`train_hand_pose.py`**: fine-tunes YOLOv8n-pose.
  - `--v2` is the current model's recipe: three datasets, 50 epochs, stronger scale
    augmentation (hands resized 0.25–1.75×) and ±30° rotation, so small hands and tilted
    hands keep their finger detail.
  - `--resume` continues an interrupted run.
- **`prepare_freihand.py`**: converts FreiHAND (32,560 close-up hand poses with many grasps
  and curled fingers) into the YOLO label format. It works straight from the downloaded zip,
  and every 20th pose goes to validation. Its keypoint order matches our model's, which I
  checked visually.
- **`prepare_hagrid.py`**: adds HaGRIDv2, webcam frames of 34 gestures in which hands are
  the same size as in our camera image.
  - The full dataset is a 128 GB zip, so the script reads only the files it needs over HTTP
    (1,000 training and 60 validation images per gesture). That makes the download about
    36k images instead of 128 GB.
  - It resumes if interrupted.
- **`train_v2.sbatch`**: the Slurm job that trained v2.
- Both prepare scripts write `datasets/hand-v2.yaml`, listing every dataset that's present.

### Other

- **`run_demo.sh`**: the standalone launcher (Requirement 8). It starts the demo fullscreen
  and offline, keeps the screen on, and tries `jetson_clocks`.
  `deploy/handtrack-demo.desktop` is a desktop icon for it.
- **`tests/`**: 51 unit tests (`python -m pytest`), none of which need the camera. They cover
  geometry, filters, the pinch detector, the tracker, the interaction state machine, rotation,
  the app's task logic, req5 scoring and the FreiHAND conversion.

## Repository layout

```
handtrack/      library + app        verification/   requirement tests
training/       model training       models/         hand_v2 (in use), hand_v8n (v1)
results/        test results (JSON)  tests/          unit tests
deploy/         desktop icon         docs/           this report, screenshots, proposal
run_demo.sh     standalone launcher  README.md       setup and usage
```

Run everything from the repository root. The command forms changed:

| Before | Now |
|---|---|
| `python app.py …` | `python -m handtrack.app …` |
| `python req2_keypoints.py` (and other req scripts) | `python verification/req2_keypoints.py` |
| `python hand_pose.py --export` | `python -m handtrack.hand_pose --export` |
| `python train_hand_pose.py …` (CRC) | `python training/train_hand_pose.py …` |

On the CRC, keep the `training/` folder inside `~/workspace/handtrack/`. The scripts put
`datasets/` and `runs/` one level up from it, where they already are.

## Branches

Each branch starts from the previous one, so they form a single line:

```
main (req1) ← req2-hand-keypoints ← req3-3d-reconstruction ← req4-filtering ← req5-pinch
  ← req6-object-manipulation ← req7-assembly-demo ← req8-standalone ← results-summary
  ← optional-rotation ← hand-pose-v2 ← model-v2 ← repo-reorg
```

- **`hand-pose-v2`**: dataset preparation and the training recipe.
- **`model-v2`**: switches to the trained v2 model, fixes the joint dots, and adds two-hand
  display.
- **`repo-reorg`**: the folder layout. It's checked out and includes everything.

Nothing has been pushed. Once you're happy, merge with one fast-forward:
`git checkout main && git merge --ff-only repo-reorg`, then push.

History note: I found a bug in Req 6 after building Req 7 and 8. I fixed it on
`req6-object-manipulation` and rebased the branches above it. The bug: a cube grabbed in the
pause after a timed-out trial jumped when the next trial reset it.

## Checklist (remaining, in order)

```bash
cd ~/workspace/handtrack && conda activate handtrack
sudo jetson_clocks                     # once per boot: steadier 30 FPS (see Findings)
```

1. **Req 2**: done visually. For the results table, run `python verification/req2_keypoints.py`
   (60 s) with one hand 30–80 cm from the camera.
2. **Req 3**: `python verification/req3_depth_accuracy.py --distances 300 400 500 600 700`.
   - Hold your index fingertip at each distance, measured from the camera's **front glass**,
     and press SPACE.
   - *Check:* the live XYZ panel and the PNG plot. Landmarks marked `*` used the palm-depth
     fallback.
3. **Req 4**: `python verification/req4_stationary.py`. Rest your elbow and keep your hand still.
   *Check:* the PNG traces, and the sweep table at the end.
4. **Req 5**: `python verification/req5_pinch_trials.py` (~1 m 45 s). Follow the prompts.
   If accuracy is under 90 %, it prints `best_thresholds`. Rerun with `--enter X --exit Y`,
   then make those the defaults in `handtrack/gestures.py`.
5. **Req 6**: `python -m handtrack.app --task manipulation`.
   - First hold your hand at a comfortable centre and press **C**.
   - *Check the directions:* hand right → cursor right; up → up; hand pushed toward the
     screen → deeper into the scene. If depth feels backwards, add `--invert-z`.
6. **Req 7**: `python -m handtrack.app` (press C first). Place all three cubes.
7. **Req 8**: disconnect Ethernet/Wi-Fi and the development computer, then run `./run_demo.sh`
   (ESC quits) and complete the assembly. To add the icon:
   `cp deploy/handtrack-demo.desktop ~/Desktop/`.
8. `python verification/results_summary.py`, then commit the new `results/` files.

## Findings and decisions

- **Filter: One-Euro instead of the proposal's exponential average (Dec 10).**
  - A fixed exponential average has to trade jitter at rest against lag while moving.
  - You tried One-Euro live with the default constants (min-cutoff 0.5 Hz, beta 0.01) and
    chose it.
  - At rest it smooths about 6 times harder than the exponential average with α = 0.4.
    Above roughly 300 mm/s it responds about as fast.
  - It is still a first-order exponential filter, the proposal's filter with an adaptive
    α, so the Requirement 4 criterion (stable position) is measured the same way.
  - The proposal's filter remains available with `--filter ema`.
- **Model v2.**
  - The first model left a bent finger straight, because its training set is almost all open
    palms, sideways hands and thumbs up/down.
  - I measured it by pasting held-out hands with curled fingers into a camera frame: at a
    typical hand size (~128 px), 44 % of curled fingertips were clearly wrong.
  - v2 adds FreiHAND and HaGRID (about 115k training images in total) and stronger scale
    augmentation. It's the same network size, so speed is unchanged.
  - Its CRC validation numbers (pose mAP50-95 0.63) are lower than v1's (0.77), but the
    validation set now includes FreiHAND and HaGRID, which are much harder. The two numbers
    aren't comparable; your live check is the real comparison.
  - v1 is kept in `models/hand_v8n` (compare with `--weights models/hand_v8n/weights/best.pt`).
- **Two-stage alternative (not used).** Re-running the model on a crop around the detected
  hand also helped curled fingers. You preferred to keep a single full-frame model, so it is
  only the fallback if v2 falls short in testing.
- **TensorRT FP16 engine** (480×640 input):
  - The model itself takes ≈ 9 ms; about 20 ms per frame including pre- and post-processing.
    For v1, the engine was 15 ms against 26 ms for PyTorch.
  - Its keypoints match PyTorch to a median of 0.16 px.
  - It's built for this Jetson only, so it isn't committed.
- **Hand size limit.** Detection is reliable when the hand is about 100 px or larger
  (≤ 90 cm from the camera); that was measured on v1. The planned 30–80 cm region is fine.
- **Fingertip depth.** A plain window median returns the background behind a fingertip, so
  `geometry.py` uses the foreground median with a palm-depth fallback (see above).
- **Ultralytics telemetry.** By default Ultralytics made a DNS check and sent an analytics
  event at startup. It's now off (`YOLO_OFFLINE=1`), and the audit hook confirms 0 network
  attempts.
- **Frame rate.**
  - The app measures 24–30 FPS, varying from run to run; single-threaded it was about 23.
  - The variation comes from the Jetson's dynamic GPU clock. `sudo jetson_clocks` pins it.
    `run_demo.sh` tries this, but it needs your password.
- **Fullscreen.** X reported the DisplayPort monitor as *disconnected* at night, and GLFW
  crashed going fullscreen. The app now falls back to a borderless window. Please check that
  `./run_demo.sh` fills the screen with the monitor awake.
- **Default gains and tolerances.**
  - Gain: 150/130/130 mm of hand motion per scene unit in X/Y/Z, so side to side needs about
    ±195 mm of travel.
  - Placement tolerance: ±0.12 units in X/Y and ±0.15 in Z.

## Settings to tune

| What | Where | Default |
|---|---|---|
| Filter | `--filter` on the app / req4 / req5 | `one_euro` |
| One-Euro smoothing at rest / speed response | `--min-cutoff` / `--beta` | 0.5 Hz / 0.01 |
| EMA strength (with `--filter ema`) | `--alpha` | 0.4 (≈ 67 ms lag) |
| Pinch thresholds | `--enter/--exit`, or `handtrack/gestures.py` | 30 / 50 mm |
| Hand→scene gain and centre | `HandMapping` in `handtrack/interaction.py`; **C** key | 150/130/130 mm per unit |
| Placement tolerance / grab radius | `PLACE_TOL` in `handtrack/app.py`, `Interaction(grab_radius=)` | 0.12/0.12/0.15, 0.3 |
| Depth window | `geometry.sample_depth(radius, band_mm)` | 4 px, 25 mm |
| Model in use | `MODEL_DIR` in `handtrack/hand_pose.py` | `models/hand_v2` |

## Changes to the environment (outside the repo)

- Linked JetPack's TensorRT 10.3 into the conda env, since it's the same Python 3.10
  (`tensorrt*` symlinks in site-packages).
- Installed `onnx`, `onnxslim`, `PyOpenGL`, `glfw` and `pytest`, pinned so NumPy stays below 2.
  The README setup section lists all of this.
- Built `models/hand_v8n/weights/best.engine` and `models/hand_v2/weights/best.engine`
  (gitignored).

## Notes

- The committed `results/req2_*` files from the night are from unattended runs, so their
  detection fraction means nothing. Your own req2 runs from this morning are in `results/`
  but not committed; commit them if you want them in the summary.
- Your proposal PDF moved to `docs/`, still uncommitted. Commit it if you want it in the repo.
- Everything not yet verified depends on a real hand: depth accuracy, jitter, pinch
  reliability, and how the controls feel. The checklist is ordered so each step tunes the next.
