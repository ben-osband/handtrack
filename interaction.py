"""Hand -> virtual-object interaction logic (Requirements 6 and 7). No graphics here.

World frame (what the renderer draws): +X right, +Y up, +Z toward the viewer,
floor at Y = 0. Units are arbitrary "world units" (a cube is 0.25 wide).

Hand -> world mapping (HandMapping). The camera sits on the monitor facing
the user, so its view is mirrored relative to the user's:
    user's hand right   -> camera X decreases -> world +X (mirrored)
    hand up             -> camera Y decreases -> world +Y
    hand pushed toward the screen/camera -> camera Z decreases -> world -Z
                           (into the scene, "reaching in"); invert_z flips it
`mm_per_unit` sets the gain: how many mm of hand motion move one world unit.

The hand position used everywhere is the filtered palm centre. It is the
steadiest point on the hand (large surfaces, good depth) and, unlike the
fingertip midpoint, it does not move when the fingers close to pinch.

State machine (Interaction.update), per frame:

    NO_HAND ──hand seen──► OPEN ──cursor near an object──► HOVER
       ▲                    ▲  ◄──moved away──────────────┘ │
       │                    │                     pinch starts (rising edge)
       │                    └──pinch released── GRABBED ◄───┘
       └──────────hand lost (releases too)─────────┘

While GRABBED the object follows the hand by the change in hand position
since the grab began: obj = obj_at_grab + (hand_now - hand_at_grab).
On release, an object within `place_tol` of its own target (on every axis)
snaps onto it and is locked: "placed".

A pinch must START while hovering to grab; a hand that is already pinched
and sweeps through an object does not pick it up.
"""

from dataclasses import dataclass, field

import numpy as np

NO_HAND, OPEN, HOVER, GRABBED = "no hand", "open", "hover", "grabbed"


@dataclass
class HandMapping:
    center_mm: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 550.0]))   # camera frame
    center_world: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.6, 0.0]))
    mm_per_unit: np.ndarray = field(default_factory=lambda: np.array([150.0, 130.0, 130.0]))
    invert_z: bool = False

    def to_world(self, p_mm: np.ndarray) -> np.ndarray:
        d = (np.asarray(p_mm, float) - self.center_mm) / self.mm_per_unit
        sz = -1.0 if self.invert_z else 1.0
        return self.center_world + np.array([-d[0], -d[1], sz * d[2]])

    @property
    def axes(self) -> np.ndarray:
        """Linear part of the camera -> world map (a diagonal of +-1 per axis)."""
        return np.diag([-1.0, -1.0, -1.0 if self.invert_z else 1.0])

    def rotation_to_world(self, r_cam: np.ndarray) -> np.ndarray:
        """Express a rotation measured in the camera frame in the world frame."""
        m = self.axes
        return m @ r_cam @ m

    def recenter(self, palm_mm: np.ndarray):
        """Make the current palm position map to the centre of the workspace."""
        self.center_mm = np.asarray(palm_mm, float).copy()


@dataclass
class Obj:
    name: str
    color: tuple                       # RGB 0..1
    pos: np.ndarray
    size: float = 0.25
    target: np.ndarray | None = None
    placed: bool = False
    rot: np.ndarray = field(default_factory=lambda: np.eye(3))   # orientation (optional rotation feature)

    def target_error(self) -> np.ndarray | None:
        return None if self.target is None else self.pos - self.target


@dataclass
class Bounds:
    lo: np.ndarray = field(default_factory=lambda: np.array([-1.3, 0.0, -1.3]))
    hi: np.ndarray = field(default_factory=lambda: np.array([1.3, 1.5, 1.3]))

    def clamp(self, p: np.ndarray, half: float = 0.0) -> np.ndarray:
        lo = self.lo + np.array([0, half, 0])      # objects rest on the floor, not in it
        return np.clip(p, lo, self.hi)


class Interaction:
    def __init__(self, objects: list[Obj], bounds: Bounds | None = None, grab_radius: float = 0.3,
                 z_weight: float = 0.6, place_tol: float = 0.12, hover_grace: int = 5,
                 rotate: bool = False):
        """grab_radius: cursor-object distance to hover (world units). z_weight < 1 makes the
        hover region longer in depth, the axis hardest to judge on a 2D screen.
        place_tol: max |error| on each axis for a release to count as placed.
        hover_grace: frames an object stays hovered after the cursor leaves it (a pinch
        often moves the hand slightly as it closes)."""
        self.objects = objects
        self.bounds = bounds or Bounds()
        self.grab_radius = grab_radius
        self.z_weight = z_weight
        self.place_tol = place_tol
        self.hover_grace = hover_grace
        self.rotate = rotate

        self.state = NO_HAND
        self.cursor: np.ndarray | None = None
        self.hovered: Obj | None = None
        self.grabbed: Obj | None = None
        self._hover_age = 0
        self._was_pinched = False
        self._grab_hand0 = None
        self._grab_obj0 = None
        self._grab_rot_hand0 = None
        self._grab_rot_obj0 = None
        self.counts = {"grabs": 0, "releases": 0, "placements": 0}

    # ------------------------------------------------------------------ helpers
    def _nearest(self, cursor):
        best, best_d = None, np.inf
        for o in self.objects:
            if o.placed:
                continue
            d = (cursor - o.pos) * np.array([1.0, 1.0, self.z_weight])
            dist = float(np.linalg.norm(d))
            if dist < best_d:
                best, best_d = o, dist
        return (best, best_d) if best is not None and best_d <= self.grab_radius else (None, best_d)

    def _release(self, events):
        o = self.grabbed
        self.grabbed = None
        self.counts["releases"] += 1
        events.append(("release", o.name))
        err = o.target_error()
        if err is not None and np.all(np.abs(err) <= self.place_tol):
            o.pos = o.target.copy()
            o.rot = np.eye(3)                    # placement snaps orientation too
            o.placed = True
            self.counts["placements"] += 1
            events.append(("place", o.name))
            if all(x.placed for x in self.objects if x.target is not None):
                events.append(("complete", None))

    # --------------------------------------------------------------------- step
    def update(self, tracking: bool, pinched: bool, hand_world: np.ndarray | None,
               hand_rot: np.ndarray | None = None) -> list[tuple]:
        """Advance one frame. Returns events: ("grab"|"release"|"place", name), ("complete", None).

        hand_rot: palm orientation in the world frame (3x3), used only when rotate=True."""
        events = []
        if not tracking or hand_world is None or not np.isfinite(hand_world).all():
            if self.grabbed is not None:
                self._release(events)
            self.state, self.cursor, self.hovered = NO_HAND, None, None
            self._was_pinched = False
            return events

        self.cursor = self.bounds.clamp(np.asarray(hand_world, float))
        rising = pinched and not self._was_pinched
        self._was_pinched = pinched

        if self.grabbed is not None:
            if pinched:
                o = self.grabbed
                o.pos = self.bounds.clamp(self._grab_obj0 + (hand_world - self._grab_hand0), o.size / 2)
                if self.rotate and hand_rot is not None:
                    if self._grab_rot_hand0 is None:      # orientation became available mid-grab
                        self._grab_rot_hand0, self._grab_rot_obj0 = hand_rot, o.rot.copy()
                    o.rot = hand_rot @ self._grab_rot_hand0.T @ self._grab_rot_obj0
                self.state = GRABBED
                return events
            self._release(events)

        near, _ = self._nearest(self.cursor)
        if near is not None:
            self.hovered, self._hover_age = near, 0
        elif self.hovered is not None:
            self._hover_age += 1
            if self._hover_age > self.hover_grace or self.hovered.placed:
                self.hovered = None

        if rising and self.hovered is not None:
            self.grabbed = self.hovered
            self._grab_hand0 = np.asarray(hand_world, float).copy()
            self._grab_obj0 = self.grabbed.pos.copy()
            self._grab_rot_hand0 = hand_rot if self.rotate else None
            self._grab_rot_obj0 = self.grabbed.rot.copy()
            self.counts["grabs"] += 1
            events.append(("grab", self.grabbed.name))
            self.state = GRABBED
            return events

        self.state = HOVER if self.hovered is not None else OPEN
        return events
