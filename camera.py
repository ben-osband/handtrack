"""RGB-D acquisition from the Orbbec Gemini 2.

Configuration (chosen from the probe of the camera's supported profiles):
  * Color: 640x480 @ 30 fps, raw RGB (no MJPG decoding on the Jetson)
  * Depth: 640x400 @ 30 fps, Y16 (raw 16-bit, no RLE decompression)
  * Hardware D2C alignment: the camera reprojects depth into the color
    camera's viewpoint, so depth[v, u] is the depth at color pixel (u, v)
  * Frame sync on: color and depth in a frameset were captured together

Per-frame cost is kept to the minimum:
  * Everything that is constant for a session (image sizes, intrinsics,
    depth scale) is read once in start(), not on every frame.
  * The SDK's get_data() already memcpy's the frame into a fresh buffer we
    own; reshaping that buffer is a zero-copy view.
  * Color RGB->BGR is done in place (no extra image allocated).
  * Depth stays as raw uint16. It is NOT converted to float millimetres for
    the whole image; later stages only need depth at a few keypoints, so they
    multiply those few samples by `depth_scale`.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from pyorbbecsdk import (
    Config,
    OBAlignMode,
    OBFormat,
    OBFrameAggregateOutputMode,
    OBSensorType,
    Pipeline,
)


@dataclass(frozen=True)
class Intrinsics:
    """Pinhole intrinsics of the color camera (depth is aligned to it)."""
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int


@dataclass
class RGBDFrame:
    color: np.ndarray     # (H, W, 3) uint8, BGR (what OpenCV and Ultralytics expect)
    depth: np.ndarray     # (H, W) uint16 raw; millimetres = depth * camera.depth_scale; 0 = invalid
    color_index: int      # camera frame counters, used to detect dropped frames
    depth_index: int
    color_ts_us: int      # device timestamps, microseconds
    depth_ts_us: int


class RGBDCamera:
    def __init__(self, color_size=(640, 480), depth_size=(640, 400), fps=30):
        self.color_size = color_size
        self.depth_size = depth_size
        self.fps = fps
        self.pipeline = Pipeline()
        # Set once in start():
        self.intrinsics: Intrinsics | None = None
        self.depth_scale: float = 1.0
        self.device_info: dict = {}

    # ------------------------------------------------------------------ setup
    def start(self):
        cw, ch = self.color_size
        dw, dh = self.depth_size

        color_profiles = self.pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
        color_profile = color_profiles.get_video_stream_profile(cw, ch, OBFormat.RGB, self.fps)

        # Only depth profiles that support hardware D2C with this color mode.
        d2c_list = self.pipeline.get_d2c_depth_profile_list(color_profile, OBAlignMode.HW_MODE)
        depth_profile = None
        for i in range(len(d2c_list)):
            p = d2c_list[i].as_video_stream_profile()
            if (p.get_width(), p.get_height(), p.get_fps(), p.get_format()) == (dw, dh, self.fps, OBFormat.Y16):
                depth_profile = p
                break
        if depth_profile is None:
            raise RuntimeError(f"No HW-D2C depth profile {dw}x{dh}@{self.fps} Y16 for color {cw}x{ch}")

        config = Config()
        config.enable_stream(color_profile)
        config.enable_stream(depth_profile)
        config.set_align_mode(OBAlignMode.HW_MODE)
        config.set_frame_aggregate_output_mode(OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)

        self.pipeline.enable_frame_sync()
        self.pipeline.start(config)

        intr = color_profile.as_video_stream_profile().get_intrinsic()
        self.intrinsics = Intrinsics(intr.fx, intr.fy, intr.cx, intr.cy, cw, ch)

        info = self.pipeline.get_device().get_device_info()
        self.device_info = {
            "name": info.get_name(),
            "serial": info.get_serial_number(),
            "firmware": info.get_firmware_version(),
            "connection": info.get_connection_type(),
        }

        # One frame to read the depth scale and confirm the aligned depth
        # really comes out at color resolution, so read() can assume it.
        for _ in range(10):
            frames = self.pipeline.wait_for_frames(2000)
            if frames and frames.get_depth_frame() and frames.get_color_frame():
                d = frames.get_depth_frame()
                self.depth_scale = d.get_depth_scale()
                if (d.get_width(), d.get_height()) != (cw, ch):
                    self.stop()
                    raise RuntimeError(f"Aligned depth is {d.get_width()}x{d.get_height()}, "
                                       f"expected {cw}x{ch}; HW D2C not applied")
                return
        self.stop()
        raise RuntimeError("Camera started but produced no frames")

    def stop(self):
        self.pipeline.stop()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()

    # --------------------------------------------------------------- capture
    def read(self, timeout_ms: int = 1000) -> RGBDFrame | None:
        """Block until the next synchronized color+depth pair, or None on timeout."""
        frames = self.pipeline.wait_for_frames(timeout_ms)
        if frames is None:
            return None
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        if color_frame is None or depth_frame is None:
            return None

        w, h = self.color_size
        color = color_frame.get_data().reshape(h, w, 3)          # owned buffer, view only
        cv2.cvtColor(color, cv2.COLOR_RGB2BGR, dst=color)         # in place
        depth = depth_frame.get_data().view(np.uint16).reshape(h, w)

        return RGBDFrame(
            color=color,
            depth=depth,
            color_index=color_frame.get_index(),
            depth_index=depth_frame.get_index(),
            color_ts_us=color_frame.get_timestamp_us(),
            depth_ts_us=depth_frame.get_timestamp_us(),
        )


def colorize_depth(depth: np.ndarray, depth_scale: float, near_mm=200.0, far_mm=1500.0) -> np.ndarray:
    """Fixed-range colormap of raw depth, for viewing only (black = no data).

    Uses a fixed range (not per-frame normalization) so a given distance
    is always the same color.
    """
    lo, hi = near_mm / depth_scale, far_mm / depth_scale
    clipped = np.clip(depth, lo, hi)   # else convertScaleAbs's abs() wraps out-of-range values
    scaled = cv2.convertScaleAbs(clipped, alpha=-255.0 / (hi - lo), beta=255.0 * hi / (hi - lo))
    img = cv2.applyColorMap(scaled, cv2.COLORMAP_JET)
    img[depth == 0] = 0
    return img
