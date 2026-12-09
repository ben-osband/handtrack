"""Small OpenCV drawing helpers shared by the test scripts and the app."""

import cv2
import numpy as np


def draw_panel(img: np.ndarray, lines: list[str], org=(8, 8), scale: float = 0.5,
               color=(255, 255, 255), alpha: float = 0.55):
    """Monospace-ish text block on a translucent dark background, in place."""
    if not lines:
        return
    font = cv2.FONT_HERSHEY_SIMPLEX
    lh = int(22 * scale / 0.5)
    w = max(cv2.getTextSize(s, font, scale, 1)[0][0] for s in lines) + 12
    h = lh * len(lines) + 8
    x, y = org
    x2, y2 = min(x + w, img.shape[1]), min(y + h, img.shape[0])
    if alpha > 0:
        roi = img[y:y2, x:x2]
        roi[:] = (roi * (1 - alpha)).astype(img.dtype)
    for i, s in enumerate(lines):
        cv2.putText(img, s, (x + 6, y + lh * (i + 1) - 4), font, scale, color, 1, cv2.LINE_AA)
