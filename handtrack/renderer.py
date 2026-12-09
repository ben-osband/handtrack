"""OpenGL rendering of the interaction scene (PyOpenGL + GLFW).

Deliberately simple (proposal: the application only exercises the vision
system): fixed-function OpenGL, lit cubes, wireframe targets, a floor and a
back-wall grid. Depth on a flat screen is the hard axis to judge, so every
object and the hand cursor get a shadow on the floor and a drop line to it.

Window layout: a side panel on the left (camera image with skeleton + text,
drawn with OpenCV and blitted as pixels), the 3D view on the right.
"""

import cv2
import glfw
import numpy as np
from OpenGL.GL import *   # noqa: F401,F403  (GL constants/functions)
from OpenGL.GLU import gluLookAt, gluNewQuadric, gluPerspective, gluSphere

from handtrack.interaction import GRABBED, HOVER, Bounds, Interaction, Obj

BG = (0.11, 0.12, 0.15)
CURSOR_COLORS = {"open": (0.95, 0.95, 0.95), HOVER: (1.0, 0.85, 0.1), GRABBED: (0.2, 1.0, 0.3)}

# Unit cube faces: normal, 4 corners
_FACES = [((1, 0, 0), [(1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)]),
          ((-1, 0, 0), [(-1, -1, 1), (-1, 1, 1), (-1, 1, -1), (-1, -1, -1)]),
          ((0, 1, 0), [(-1, 1, -1), (-1, 1, 1), (1, 1, 1), (1, 1, -1)]),
          ((0, -1, 0), [(-1, -1, 1), (-1, -1, -1), (1, -1, -1), (1, -1, 1)]),
          ((0, 0, 1), [(-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]),
          ((0, 0, -1), [(1, -1, -1), (-1, -1, -1), (-1, 1, -1), (1, 1, -1)])]
_EDGES = [(0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
_CORNERS = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]


class Renderer:
    def __init__(self, width=1600, height=900, fullscreen=False, panel_w=420, title="handtrack",
                 visible=True):
        if not glfw.init():
            raise RuntimeError("GLFW init failed (is DISPLAY set?)")
        glfw.window_hint(glfw.SAMPLES, 4)
        if not visible:
            glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        monitor = None
        if fullscreen:
            monitor = glfw.get_primary_monitor()
            if monitor:
                mode = glfw.get_video_mode(monitor)
                width, height = mode.size.width, mode.size.height
            else:
                # X is running but reports no connected monitor (e.g. a DisplayPort screen
                # that is asleep): GLFW cannot go fullscreen, so cover the screen instead.
                monitor = None
                width, height = _x_screen_size() or (width, height)
                glfw.window_hint(glfw.DECORATED, glfw.FALSE)
                print(f"No monitor reported by X; using a borderless {width}x{height} window")
        self.win = glfw.create_window(width, height, title, monitor, None)
        if self.win and fullscreen and monitor is None:
            glfw.set_window_pos(self.win, 0, 0)
        if not self.win:
            glfw.terminate()
            raise RuntimeError("Could not create window")
        glfw.make_context_current(self.win)
        glfw.swap_interval(0)          # the camera paces the loop; don't also wait for vsync
        self.width, self.height = glfw.get_framebuffer_size(self.win)
        self.panel_w = panel_w
        self.keys: list[int] = []
        glfw.set_key_callback(self.win, self._on_key)
        self.quadric = gluNewQuadric()

        glEnable(GL_DEPTH_TEST)
        glEnable(GL_MULTISAMPLE)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glEnable(GL_LIGHT0)
        glLightfv(GL_LIGHT0, GL_POSITION, (1.5, 4.0, 3.0, 0.0))
        glLightfv(GL_LIGHT0, GL_DIFFUSE, (0.85, 0.85, 0.85, 1))
        glLightfv(GL_LIGHT0, GL_AMBIENT, (0.35, 0.35, 0.35, 1))
        glEnable(GL_COLOR_MATERIAL)
        glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)
        glEnable(GL_NORMALIZE)
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
        glPixelStorei(GL_PACK_ALIGNMENT, 1)

    # ----------------------------------------------------------------- window
    def _on_key(self, win, key, scancode, action, mods):
        if action == glfw.PRESS:
            self.keys.append(key)

    def poll_keys(self) -> list[int]:
        glfw.poll_events()
        k, self.keys = self.keys, []
        return k

    def should_close(self) -> bool:
        return glfw.window_should_close(self.win)

    def close(self):
        glfw.terminate()

    def screenshot(self) -> np.ndarray:
        """Current back buffer as a BGR image (call after draw, before the next frame)."""
        data = glReadPixels(0, 0, self.width, self.height, GL_BGR, GL_UNSIGNED_BYTE)
        return np.frombuffer(data, np.uint8).reshape(self.height, self.width, 3)[::-1].copy()

    # ------------------------------------------------------------------ scene
    def draw(self, objects: list[Obj], it: Interaction, bounds: Bounds, panel: np.ndarray | None,
             banner: str | None = None, show_targets_for: Obj | None = None, swap: bool = True):
        glClearColor(*BG, 1)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        vx, vw = self.panel_w, self.width - self.panel_w
        glViewport(vx, 0, vw, self.height)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(45, vw / self.height, 0.1, 50)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        gluLookAt(0, 1.7, 3.3, 0, 0.5, -0.4, 0, 1, 0)

        self._grid(bounds)
        for o in objects:                              # targets (behind everything else visually)
            if o.target is not None and not o.placed:
                near = it.grabbed is o and np.all(np.abs(o.target_error()) <= it.place_tol)
                self._target(o.target, o.size, o.color, highlight=near)
        for o in objects:
            self._shadow(o.pos, o.size)
        if it.cursor is not None:
            self._shadow(it.cursor, 0.12)
        for o in objects:
            state = "grabbed" if it.grabbed is o else ("hover" if it.hovered is o else "")
            self._cube(o.pos, o.size, o.color, state, o.placed, o.rot)
        if it.cursor is not None:
            self._cursor(it.cursor, it.state)

        # 2D overlays in window pixel coordinates
        glViewport(0, 0, self.width, self.height)
        if panel is not None:
            self._blit(panel, 0, 0)
        if banner:
            img = _text_image(banner, scale=1.6)
            self._blit(img, vx + (vw - img.shape[1]) // 2, (self.height - img.shape[0]) // 2 + self.height // 3)
        if swap:
            glfw.swap_buffers(self.win)

    def _grid(self, b: Bounds):
        glDisable(GL_LIGHTING)
        glLineWidth(1)
        glBegin(GL_LINES)
        steps = np.linspace(-1.25, 1.25, 11)
        glColor4f(0.45, 0.5, 0.6, 0.55)
        for s in steps:                                 # floor
            glVertex3f(s, 0, b.lo[2]); glVertex3f(s, 0, b.hi[2])
            glVertex3f(b.lo[0], 0, s); glVertex3f(b.hi[0], 0, s)
        glColor4f(0.45, 0.5, 0.6, 0.3)
        for s in steps:                                 # back wall
            glVertex3f(s, 0, b.lo[2]); glVertex3f(s, b.hi[1], b.lo[2])
        for y in np.linspace(0, b.hi[1], 7):
            glVertex3f(b.lo[0], y, b.lo[2]); glVertex3f(b.hi[0], y, b.lo[2])
        glEnd()

    def _shadow(self, p, size):
        glDisable(GL_LIGHTING)
        glDepthMask(GL_FALSE)
        h = max(p[1], 0)
        r = size * 0.6 * (1 + 0.25 * h)
        glColor4f(0, 0, 0, max(0.15, 0.45 - 0.15 * h))
        glBegin(GL_TRIANGLE_FAN)
        glVertex3f(p[0], 0.002, p[2])
        for a in np.linspace(0, 2 * np.pi, 25):
            glVertex3f(p[0] + r * np.cos(a), 0.002, p[2] + r * np.sin(a))
        glEnd()
        glColor4f(0.8, 0.8, 0.8, 0.35)                  # drop line
        glBegin(GL_LINES)
        glVertex3f(p[0], 0, p[2]); glVertex3f(p[0], p[1], p[2])
        glEnd()
        glDepthMask(GL_TRUE)

    def _cube(self, p, size, color, state, placed, rot=None):
        h = size / 2
        glPushMatrix()
        glTranslatef(*p)
        if rot is not None:
            m = np.eye(4)
            m[:3, :3] = rot
            glMultMatrixd(m.T.ravel())          # OpenGL expects column-major
        glScalef(h, h, h)
        glEnable(GL_LIGHTING)
        c = np.array(color) * (0.75 if placed else 1.0)
        if state == "hover":
            c = np.minimum(c * 0.6 + 0.45, 1)
        glColor3f(*c)
        glBegin(GL_QUADS)
        for n, quad in _FACES:
            glNormal3f(*n)
            for v in quad:
                glVertex3f(*v)
        glEnd()
        glDisable(GL_LIGHTING)
        if state or placed:
            glLineWidth(3 if state else 2)
            oc = {"grabbed": (0.2, 1, 0.3), "hover": (1, 0.85, 0.1)}.get(state, (1, 1, 1))
            glColor3f(*oc)
            self._edges(1.02)
        glPopMatrix()

    def _target(self, p, size, color, highlight):
        h = size / 2
        glPushMatrix()
        glTranslatef(*p)
        glScalef(h, h, h)
        glDisable(GL_LIGHTING)
        glDepthMask(GL_FALSE)
        glColor4f(*color, 0.35 if highlight else 0.12)
        glBegin(GL_QUADS)
        for _, quad in _FACES:
            for v in quad:
                glVertex3f(*v)
        glEnd()
        glDepthMask(GL_TRUE)
        glLineWidth(3 if highlight else 1.5)
        glColor4f(*(np.minimum(np.array(color) + 0.3, 1)), 1)
        self._edges(1.0)
        glPopMatrix()
        # pedestal line to the floor so the target's height reads clearly
        glColor4f(*color, 0.5)
        glLineWidth(1)
        glBegin(GL_LINES)
        glVertex3f(p[0], 0, p[2]); glVertex3f(p[0], p[1] - h, p[2])
        glEnd()
        glColor4f(*color, 0.25)
        glBegin(GL_LINE_LOOP)
        for x, z in ((-h, -h), (h, -h), (h, h), (-h, h)):
            glVertex3f(p[0] + x, 0.003, p[2] + z)
        glEnd()

    @staticmethod
    def _edges(s):
        glBegin(GL_LINES)
        for a, b in _EDGES:
            glVertex3f(*(np.array(_CORNERS[a]) * s)); glVertex3f(*(np.array(_CORNERS[b]) * s))
        glEnd()

    def _cursor(self, p, state):
        glEnable(GL_LIGHTING)
        glColor3f(*CURSOR_COLORS.get(state, CURSOR_COLORS["open"]))
        glPushMatrix()
        glTranslatef(*p)
        gluSphere(self.quadric, 0.06, 20, 14)
        glPopMatrix()
        glDisable(GL_LIGHTING)

    def _blit(self, img_bgr: np.ndarray, x: int, y_top: int):
        """Draw a BGR (or BGRA) image with its top-left at window pixel (x, y_top)."""
        h, w = img_bgr.shape[:2]
        glDisable(GL_DEPTH_TEST)
        glWindowPos2i(x, self.height - y_top - h)
        fmt = GL_BGRA if img_bgr.shape[2] == 4 else GL_BGR
        glDrawPixels(w, h, fmt, GL_UNSIGNED_BYTE, np.ascontiguousarray(img_bgr[::-1]))
        glEnable(GL_DEPTH_TEST)


def _text_image(text: str, scale=1.2, thickness=3) -> np.ndarray:
    """Centered banner text on a translucent dark box, as BGRA."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), base = cv2.getTextSize(text, font, scale, thickness)
    img = np.zeros((th + base + 30, tw + 40, 4), np.uint8)
    img[..., 3] = 170
    cv2.putText(img, text, (20, th + 15), font, scale, (255, 255, 255, 255), thickness, cv2.LINE_AA)
    return img


def _x_screen_size() -> tuple[int, int] | None:
    """Size of the X screen from xdpyinfo, or None."""
    import re
    import subprocess
    try:
        out = subprocess.run(["xdpyinfo"], capture_output=True, text=True, timeout=3).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(r"dimensions:\s+(\d+)x(\d+) pixels", out)
    return (int(m.group(1)), int(m.group(2))) if m else None
