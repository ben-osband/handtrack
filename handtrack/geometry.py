"""Keypoints -> 3D camera coordinates (Requirement 3).

The depth image is hardware-aligned to the color image (see camera.py), so
depth[v, u] is the depth seen at color pixel (u, v) and one set of color
intrinsics deprojects both:

    X = (u - cx) * Z / fx
    Y = (v - cy) * Z / fy
    Z = Z

Camera frame: +X right, +Y down, +Z away from the camera (millimetres), as
seen from the camera.

Depth sampling. A single depth pixel at a keypoint is unreliable: stereo
depth is often missing (0) or wrong right at a finger's edge, and a fingertip
keypoint sits close to that edge. Each keypoint therefore uses a small
window around it. A plain median of the window fails when more than half of
it is background behind a thin finger, so the default "foreground" estimator
first finds the nearest surface in the window (a low percentile) and takes
the median of only the pixels within `band_mm` of it. The hand is always the
nearest thing to the camera in the interaction region, so this picks the
finger and ignores what is behind it.

Fallback (proposal, "Depth errors near fingers"): a keypoint whose depth is
missing, or disagrees with the palm depth by more than `max_dev_mm`, takes
the palm's depth instead, keeping its own (u, v).
"""

import numpy as np

from handtrack.camera import Intrinsics
from handtrack.hand_pose import INDEX_MCP, MIDDLE_MCP, PINKY_MCP, WRIST

PALM = (WRIST, INDEX_MCP, MIDDLE_MCP, PINKY_MCP)


def deproject(u, v, z, intr: Intrinsics) -> np.ndarray:
    """Pixel(s) + depth (mm) -> (..., 3) points in mm. Accepts scalars or arrays."""
    u, v, z = np.asarray(u, np.float64), np.asarray(v, np.float64), np.asarray(z, np.float64)
    return np.stack([(u - intr.cx) * z / intr.fx, (v - intr.cy) * z / intr.fy, z], axis=-1)


def project(p: np.ndarray, intr: Intrinsics) -> np.ndarray:
    """(..., 3) points in mm -> (..., 2) pixels. Inverse of deproject."""
    p = np.asarray(p, np.float64)
    return np.stack([p[..., 0] * intr.fx / p[..., 2] + intr.cx,
                     p[..., 1] * intr.fy / p[..., 2] + intr.cy], axis=-1)


def sample_depth(depth: np.ndarray, u: float, v: float, depth_scale: float = 1.0,
                 radius: int = 4, method: str = "foreground", band_mm: float = 25.0,
                 min_valid: int = 5) -> float:
    """Robust depth (mm) in a (2r+1)^2 window centred on (u, v); NaN if too few valid pixels.

    method: "foreground" (default, see module docstring), "median", or "pixel".
    """
    h, w = depth.shape
    ui, vi = int(round(u)), int(round(v))
    if not (0 <= ui < w and 0 <= vi < h):
        return float("nan")
    if method == "pixel":
        d = depth[vi, ui]
        return float(d) * depth_scale if d > 0 else float("nan")

    win = depth[max(vi - radius, 0):vi + radius + 1, max(ui - radius, 0):ui + radius + 1]
    vals = win[win > 0]
    if vals.size < min_valid:
        return float("nan")
    vals = vals.astype(np.float32) * depth_scale
    if method == "median":
        return float(np.median(vals))
    if method == "foreground":
        near = np.percentile(vals, 10)
        return float(np.median(vals[vals <= near + band_mm]))
    raise ValueError(f"unknown method {method!r}")


def keypoints_to_3d(xy: np.ndarray, depth: np.ndarray, intr: Intrinsics, depth_scale: float = 1.0,
                    radius: int = 4, method: str = "foreground", palm_fallback: bool = True,
                    max_dev_mm: float = 120.0, indices=None) -> tuple[np.ndarray, np.ndarray]:
    """Deproject hand keypoints.

    xy: (21, 2) pixel coordinates. indices: only these keypoints (others NaN);
    default all 21.

    Returns (points (21, 3) mm with NaN where unknown, measured (21,) bool:
    True where the keypoint's own depth was used rather than the palm's).
    """
    n = len(xy)
    idx = range(n) if indices is None else indices
    z = np.full(n, np.nan)
    for i in set(idx) | (set(PALM) if palm_fallback else set()):
        z[i] = sample_depth(depth, xy[i, 0], xy[i, 1], depth_scale, radius, method)

    measured = np.isfinite(z)
    if palm_fallback:
        palm_z = np.nanmedian(z[list(PALM)]) if np.isfinite(z[list(PALM)]).any() else np.nan
        if np.isfinite(palm_z):
            bad = ~np.isfinite(z) | (np.abs(z - palm_z) > max_dev_mm)
            measured &= ~bad
            z[bad] = palm_z

    keep = np.zeros(n, bool)
    keep[list(idx)] = True
    z[~keep] = np.nan
    measured &= keep
    return deproject(xy[:, 0], xy[:, 1], z, intr), measured


def palm_frame(pts: np.ndarray) -> np.ndarray | None:
    """Orientation of the palm as a rotation matrix (columns = axes, camera frame), or None.

    Built from the 3D wrist and index/middle/pinky MCP joints (proposal,
    "Optional hand orientation"):
        across = pinky MCP -> index MCP
        along  = wrist -> middle MCP
        normal = across x along          (out of the palm)
    then made orthonormal (along is re-derived so the three axes are exactly
    perpendicular).
    """
    p = np.asarray(pts, float)
    if not np.isfinite(p[[WRIST, INDEX_MCP, MIDDLE_MCP, PINKY_MCP]]).all():
        return None
    across = p[INDEX_MCP] - p[PINKY_MCP]
    along = p[MIDDLE_MCP] - p[WRIST]
    normal = np.cross(across, along)
    n_a, n_n = np.linalg.norm(across), np.linalg.norm(normal)
    if n_a < 1e-6 or n_n < 1e-6:
        return None
    x = across / n_a
    z = normal / n_n
    y = np.cross(z, x)
    return np.column_stack([x, y, z])
