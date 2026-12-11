"""Temporal filtering of 3D landmarks (Requirement 4).

ExpFilter is the filter in the proposal, an exponential moving average
(first-order IIR low-pass):

    P_f(t) = a * P(t) + (1 - a) * P_f(t-1)

Small a: steadier but laggier. At 30 FPS a step input reaches 63 % of its
final value after ln(0.37) / ln(1 - a) frames (lag_frames()).

OneEuroFilter (Casiez et al., CHI 2012) is the same EMA but with a cutoff
that rises with speed: heavy smoothing while the hand is still, little lag
while it moves. It is the default (DEFAULT_FILTER): in live use the EMA
had to trade jitter at rest against lag while moving, and One-Euro at
min_cutoff 0.5 Hz, beta 0.01 felt better on both. The EMA from the proposal
stays available (--filter ema).

add_filter_args() / filter_from_args() give every entry point (app, req4,
req5) the same --filter / --alpha / --min-cutoff / --beta options.

Both filters take arrays of points of any shape (..., 3), treat NaN as
"no measurement this frame" (the previous output is held), and reset() when
the hand is lost so a new hand does not slide in from the old position.
"""

import math

import numpy as np


def lag_frames(alpha: float) -> float:
    """Frames for an EMA to cover 63 % of a step (its time constant)."""
    if alpha >= 1.0:
        return 0.0
    return math.log(1 - 0.632) / math.log(1 - alpha)


class ExpFilter:
    def __init__(self, alpha: float = 0.3, dead_zone_mm: float = 0.0):
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self.dead_zone_mm = dead_zone_mm
        self.state: np.ndarray | None = None     # EMA state
        self.out: np.ndarray | None = None       # output (differs from state only with a dead zone)

    def reset(self):
        self.state = None
        self.out = None

    def __call__(self, p: np.ndarray, t: float | None = None) -> np.ndarray:
        p = np.asarray(p, np.float64)
        if self.state is None:
            self.state = p.copy()
        else:
            have_new, have_old = np.isfinite(p), np.isfinite(self.state)
            blended = self.alpha * p + (1 - self.alpha) * self.state
            self.state = np.where(have_new & have_old, blended, np.where(have_new, p, self.state))
        self.out = _apply_dead_zone(self.state, self.out, self.dead_zone_mm)
        return self.out.copy()


class OneEuroFilter:
    """min_cutoff (Hz): smoothing at rest; beta: how fast the cutoff rises with speed (per mm/s)."""

    def __init__(self, min_cutoff: float = 0.5, beta: float = 0.01, d_cutoff: float = 1.0,
                 dead_zone_mm: float = 0.0, default_dt: float = 1 / 30):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.dead_zone_mm = dead_zone_mm
        self.default_dt = default_dt
        self.reset()

    def reset(self):
        self.x = None
        self.dx = None
        self.t = None
        self.out = None

    @staticmethod
    def _alpha(cutoff, dt):
        r = 2 * math.pi * cutoff * dt
        return r / (r + 1)

    def __call__(self, p: np.ndarray, t: float | None = None) -> np.ndarray:
        p = np.asarray(p, np.float64)
        if self.x is None:
            self.x, self.dx, self.t = p.copy(), np.zeros_like(p), t
            self.out = _apply_dead_zone(self.x, None, self.dead_zone_mm)
            return self.out.copy()
        dt = (t - self.t) if (t is not None and self.t is not None and t > self.t) else self.default_dt
        self.t = t
        have_new, have_old = np.isfinite(p), np.isfinite(self.x)
        both = have_new & have_old
        raw_dx = np.where(both, (p - self.x) / dt, 0.0)
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * raw_dx + (1 - a_d) * self.dx
        # cutoff from the speed of each point (norm over xyz), shared by its 3 coordinates
        speed = np.linalg.norm(self.dx, axis=-1, keepdims=True)
        cutoff = self.min_cutoff + self.beta * speed
        r = 2 * math.pi * cutoff * dt
        a = r / (r + 1)
        self.x = np.where(both, a * p + (1 - a) * self.x, np.where(have_new, p, self.x))
        self.out = _apply_dead_zone(self.x, self.out, self.dead_zone_mm)
        return self.out.copy()


def _apply_dead_zone(new, prev_out, dz):
    """Hold each point's previous output until it has moved more than dz (mm)."""
    if dz <= 0 or prev_out is None:
        return new.copy()
    moved = np.linalg.norm(new - prev_out, axis=-1, keepdims=True)
    hold = (moved < dz) & np.isfinite(prev_out).all(-1, keepdims=True)
    return np.where(hold, prev_out, new)


DEFAULT_FILTER = "one_euro"
ONE_EURO_MIN_CUTOFF = 0.5   # Hz: smoothing at rest
ONE_EURO_BETA = 0.01        # per mm/s: how fast the cutoff rises with speed
EMA_ALPHA = 0.4


def add_filter_args(ap):
    """Add --filter / --alpha / --min-cutoff / --beta to an argparse parser."""
    ap.add_argument("--filter", choices=["one_euro", "ema"], default=DEFAULT_FILTER,
                    help="position smoothing: one_euro (default) or ema (the proposal's EMA)")
    ap.add_argument("--alpha", type=float, default=EMA_ALPHA, help="EMA alpha (with --filter ema)")
    ap.add_argument("--min-cutoff", type=float, default=ONE_EURO_MIN_CUTOFF,
                    help="One-Euro smoothing at rest, Hz (lower = steadier)")
    ap.add_argument("--beta", type=float, default=ONE_EURO_BETA,
                    help="One-Euro speed response (higher = less lag while moving)")


def filter_from_args(args) -> tuple[str, dict]:
    """(kind, params) for make_filter / HandTracker from add_filter_args() options."""
    if args.filter == "ema":
        return "ema", {"alpha": args.alpha}
    return "one_euro", {"min_cutoff": args.min_cutoff, "beta": args.beta}


def describe_filter(kind: str, params: dict) -> str:
    if kind == "ema":
        return f"ema a={params.get('alpha')}"
    return f"one_euro {params.get('min_cutoff')} Hz, beta {params.get('beta')}"


def make_filter(kind: str = DEFAULT_FILTER, **kw):
    if kind == "ema":
        return ExpFilter(**kw)
    if kind == "one_euro":
        return OneEuroFilter(**kw)
    raise ValueError(f"unknown filter {kind!r}")


def peak_to_peak(trace: np.ndarray) -> np.ndarray:
    """Per-axis peak-to-peak (max - min) of a (T, 3) trace, ignoring NaN."""
    return np.nanmax(trace, axis=0) - np.nanmin(trace, axis=0)
