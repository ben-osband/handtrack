"""Heads-up display for the demo app: the side panel and the overlays on the 3D view.

Drawn with Pillow (TrueType text, rounded shapes) and returned as numpy images
(BGR for the opaque side panel, BGRA for overlays) that the renderer blits over
the scene. Colours below are RGB; task colours come in as RGB 0..1 floats.

Rendering text with Pillow costs milliseconds, so everything that does not
change every frame is cached (lru_cache on hashable arguments) and only the
parts that do (camera image, guide markers) are drawn per frame. Cached images
are shared: callers must not modify them.
"""

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from handtrack.interaction import GRABBED, HOVER, NO_HAND

PANEL_BG = (22, 25, 32)
CARD = (34, 38, 49)
LINE = (52, 58, 72)
TEXT = (236, 239, 245)
DIM = (138, 146, 164)
GOOD = (72, 208, 112)
WARN = (255, 204, 64)
BAD = (236, 92, 80)
ACCENT = (96, 160, 255)

_FONT_FILES = {"regular": ("ubuntu/Ubuntu-R.ttf", "dejavu/DejaVuSans.ttf"),
               "medium": ("ubuntu/Ubuntu-M.ttf", "dejavu/DejaVuSans-Bold.ttf"),
               "bold": ("ubuntu/Ubuntu-B.ttf", "dejavu/DejaVuSans-Bold.ttf"),
               "mono": ("ubuntu/UbuntuMono-B.ttf", "dejavu/DejaVuSansMono-Bold.ttf")}


@lru_cache(maxsize=None)
def font(size: int, weight: str = "regular") -> ImageFont.FreeTypeFont:
    for f in _FONT_FILES[weight]:
        try:
            return ImageFont.truetype("/usr/share/fonts/truetype/" + f, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def rgb(c) -> tuple:
    """Task colour (RGB 0..1) -> RGB 0..255."""
    return tuple(int(round(255 * v)) for v in c)


def _to_bgr(img: Image.Image) -> np.ndarray:
    a = np.asarray(img)
    return np.ascontiguousarray(a[..., [2, 1, 0, 3]] if a.shape[2] == 4 else a[..., ::-1])


def _check(d: ImageDraw.ImageDraw, x, y, s, color, width=3):
    """Check mark in an s x s box with top-left (x, y)."""
    d.line([(x + 0.1 * s, y + 0.55 * s), (x + 0.4 * s, y + 0.85 * s), (x + 0.92 * s, y + 0.2 * s)],
           fill=color, width=width, joint="curve")


def _cross(d, x, y, s, color, width=3):
    d.line([(x + 0.2 * s, y + 0.2 * s), (x + 0.8 * s, y + 0.8 * s)], fill=color, width=width)
    d.line([(x + 0.8 * s, y + 0.2 * s), (x + 0.2 * s, y + 0.8 * s)], fill=color, width=width)


def cube_name(name: str) -> str:
    """'red' -> 'red cube'; the manipulation task's single cube is just 'cube'."""
    return name if name == "cube" else f"{name} cube"


def _caps(d, xy, text, color=DIM, size=15):
    d.text(xy, text.upper(), font=font(size, "medium"), fill=color)


# ------------------------------------------------------------------ side panel
HAND_STATUS = {  # state -> (dot colour, headline, hint)
    NO_HAND: (BAD, "No hand detected", "Raise your hand in front of the camera"),
    "open": (TEXT, "Hand tracked", "Move the ball onto a cube"),
    HOVER: (WARN, "Ready to grab", "Pinch thumb and index finger together"),
    GRABBED: (GOOD, "Holding {name}", "Open your fingers to let go"),
}


def camera_view(cam_bgr: np.ndarray, w: int) -> np.ndarray:
    """The camera image scaled to the panel width (it goes in the top-left corner)."""
    h = int(round(w * cam_bgr.shape[0] / cam_bgr.shape[1]))
    return cv2.resize(cam_bgr, (w, h), interpolation=cv2.INTER_AREA)


@lru_cache(maxsize=16)
def side_panel(w: int, h: int, hand_state: str, held: str | None, list_title: str,
               items: tuple, fps: int) -> np.ndarray:
    """Opaque left panel below the camera view: hand status, the task's checklist and
    the key hints. items: (rgb01 colour or None, label, right text, state) with state
    one of 'done', 'fail', 'active', 'todo'."""
    img = Image.new("RGB", (w, h), PANEL_BG)
    d = ImageDraw.Draw(img)
    y = 0
    pad = 22

    # hand status card
    y += 22
    _caps(d, (pad, y), "Your hand")
    y += 26
    dot, head, hint = HAND_STATUS.get(hand_state, HAND_STATUS["open"])
    head = head.format(name="the " + cube_name(held or "cube"))
    d.rounded_rectangle((pad, y, w - pad, y + 84), 12, fill=CARD)
    d.rectangle((pad, y + 12, pad + 4, y + 72), fill=dot)
    d.ellipse((pad + 20, y + 20, pad + 36, y + 36), fill=dot)
    d.text((pad + 48, y + 14), head, font=font(24, "bold"), fill=TEXT)
    d.text((pad + 20, y + 50), hint, font=font(18), fill=DIM)
    y += 84

    # checklist
    y += 30
    _caps(d, (pad, y), list_title)
    y += 28
    for color, label, right, state in items:
        d.rounded_rectangle((pad, y, w - pad, y + 50), 10, fill=CARD if state != "todo" else PANEL_BG,
                            outline=None if state != "todo" else LINE, width=2)
        sw = (pad + 14, y + 13, pad + 38, y + 37)
        if color is not None:
            c = rgb(color)
            if state == "done":
                d.rounded_rectangle(sw, 5, fill=c)
                _check(d, sw[0] + 3, sw[1] + 3, 18, (255, 255, 255), 3)
            else:
                d.rounded_rectangle(sw, 5, outline=c, width=3)
        else:
            fill = {"done": GOOD, "fail": BAD, "active": ACCENT}.get(state, LINE)
            d.ellipse(sw, fill=fill)
            if state == "done":
                _check(d, sw[0] + 3, sw[1] + 3, 18, (255, 255, 255), 3)
            elif state == "fail":
                _cross(d, sw[0] + 2, sw[1] + 2, 20, (255, 255, 255), 3)
        d.text((pad + 54, y + 12), label, font=font(21, "medium"), fill=TEXT if state != "todo" else DIM)
        if right:
            col = {"done": GOOD, "fail": BAD}.get(state, DIM)
            d.text((w - pad - 14, y + 13), right, font=font(20, "medium"), fill=col, anchor="ra")
        y += 58

    # key hints and frame rate along the bottom
    yb = h - 48
    d.line((pad, yb - 16, w - pad, yb - 16), fill=LINE, width=1)
    x = pad
    for key, what in (("R", "restart"), ("C", "recenter"), ("Esc", "quit")):
        kw = int(d.textlength(key, font=font(16, "bold"))) + 16
        d.rounded_rectangle((x, yb, x + kw, yb + 26), 6, outline=DIM, width=2)
        d.text((x + kw / 2, yb + 13), key, font=font(16, "bold"), fill=TEXT, anchor="mm")
        x += kw + 8
        d.text((x, yb + 13), what, font=font(17), fill=DIM, anchor="lm")
        x += int(d.textlength(what, font=font(17))) + 18
    d.text((w - pad, yb + 13), f"{fps:.0f} FPS", font=font(16), fill=DIM, anchor="rm")
    return _to_bgr(img)


# --------------------------------------------------------------------- top bar
STAT_W = 210      # fixed column per stat, so values do not shift as digits change


@lru_cache(maxsize=4)
def top_bar(w: int, h: int, title: str, subtitle: str) -> np.ndarray:
    """The task, prominent across the top of the 3D view (stats go on top, see stats_box)."""
    img = Image.new("RGBA", (w, h), (*PANEL_BG, 235))
    d = ImageDraw.Draw(img)
    d.rectangle((0, h - 3, w, h), fill=(*ACCENT, 255))
    d.text((36, h * 0.47), title, font=font(46, "bold"), fill=TEXT, anchor="ls")
    d.text((38, h * 0.47 + 14), subtitle, font=font(24), fill=DIM, anchor="lt")
    return _to_bgr(img)


@lru_cache(maxsize=64)
def stats_box(h: int, stats: tuple) -> np.ndarray:
    """(label, value) pairs, right-aligned in fixed columns; drawn over the right end of the top bar."""
    w = STAT_W * len(stats) + 36
    img = Image.new("RGBA", (w, h - 3), (*PANEL_BG, 235))
    d = ImageDraw.Draw(img)
    for i, (label, value) in enumerate(stats):
        x = STAT_W * (i + 1)
        d.text((x, h * 0.32), label.upper(), font=font(15, "medium"), fill=DIM, anchor="rs")
        d.text((x, h * 0.32 + 52), value, font=font(48, "mono"), fill=TEXT, anchor="rs")
    return _to_bgr(img)


# ---------------------------------------------------------------- guide card
AXES = [("left", "right"), ("down", "up"), ("farther", "closer")]   # world -/+ X, Y, Z


GUIDE_W, GUIDE_H = 620, 228
_TX0, _TX1 = 128, GUIDE_W - 150          # meter track ends


def _row_y(i):
    return 86 + i * 50


@lru_cache(maxsize=64)
def _guide_static(name: str, color: tuple, tol: tuple, ok: tuple, toward: tuple) -> np.ndarray:
    img = Image.new("RGBA", (GUIDE_W, GUIDE_H), (*PANEL_BG, 225))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((22, 22, 46, 46), 5, fill=rgb(color))
    if all(ok):
        d.text((60, 34), "Let go to drop it in place", font=font(26, "bold"), fill=GOOD, anchor="lm")
    else:
        d.text((60, 34), f"Move the {cube_name(name)} to its outline", font=font(26, "bold"), fill=TEXT,
               anchor="lm")
    mid = (_TX0 + _TX1) / 2
    for i, ((neg, pos), t, good, side) in enumerate(zip(AXES, tol, ok, toward)):
        y = _row_y(i)
        # the side to move toward is bright; the other is dim
        d.text((_TX0 - 14, y), neg, font=font(19, "medium" if side < 0 and not good else "regular"),
               fill=WARN if side < 0 and not good else DIM, anchor="rm")
        d.text((_TX1 + 14, y), pos, font=font(19, "medium" if side > 0 and not good else "regular"),
               fill=WARN if side > 0 and not good else DIM, anchor="lm")
        d.rounded_rectangle((_TX0, y - 4, _TX1, y + 4), 4, fill=LINE)
        zone = t / GUIDE_SPAN * (_TX1 - _TX0) / 2
        d.rounded_rectangle((mid - zone, y - 7, mid + zone, y + 7), 5, fill=(*GOOD, 200 if good else 90))
        if good:
            _check(d, GUIDE_W - 60, y - 12, 24, GOOD, 4)
    return _to_bgr(img)


GUIDE_SPAN = 1.0      # world units from the centre of a meter to its end


def guide_card(name: str, color, to_target: np.ndarray, tol: np.ndarray) -> np.ndarray:
    """While a cube is held: one meter per axis showing which way to move it.
    to_target = target - position (world units); the dot sits on the side to move toward,
    and the green zone in the middle is the placement tolerance."""
    ok = tuple(bool(v) for v in np.abs(to_target) <= tol)
    toward = tuple(int(np.sign(v)) for v in to_target)
    img = _guide_static(name, tuple(color), tuple(float(v) for v in tol), ok, toward).copy()
    mid = (_TX0 + _TX1) / 2
    for i, (e, good) in enumerate(zip(to_target, ok)):
        mx = int(round(mid + float(np.clip(e / GUIDE_SPAN, -1, 1)) * (_TX1 - _TX0) / 2))
        col = GOOD if good else WARN
        cv2.circle(img, (mx, _row_y(i)), 13, (*PANEL_BG[::-1], 255), -1, cv2.LINE_AA)
        cv2.circle(img, (mx, _row_y(i)), 11, (*col[::-1], 255), -1, cv2.LINE_AA)
    return img


# ------------------------------------------------------------------- banners
@lru_cache(maxsize=16)
def banner(text: str, big: bool = False, sub: str | None = None) -> np.ndarray:
    """A message pill (or, big=True, a centred results card)."""
    f = font(60 if big else 32, "bold")
    fs = font(28)
    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    tw = probe.textlength(text, font=f)
    sw = probe.textlength(sub, font=fs) if sub else 0
    W = int(max(tw, sw)) + (120 if big else 72)
    H = (190 if sub else 130) if big else 72
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, W - 1, H - 1), 24 if big else H // 2, fill=(*PANEL_BG, 235),
                        outline=(*(GOOD if big else ACCENT), 255), width=3)
    ty = H * (0.38 if sub else 0.5)
    d.text((W / 2, ty), text, font=f, fill=TEXT, anchor="mm")
    if sub:
        d.text((W / 2, H * 0.74), sub, font=fs, fill=DIM, anchor="mm")
    return _to_bgr(img)
