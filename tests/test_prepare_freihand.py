import numpy as np

from training.prepare_freihand import project, yolo_label

K = np.array([[500.0, 0, 112], [0, 500, 112], [0, 0, 1]])


def test_project():
    np.testing.assert_allclose(project(np.array([[0, 0, 0.5], [0.05, -0.02, 0.5]]), K), [[112, 112], [162, 92]])


def test_label_format_box_and_visibility():
    uv = np.tile([[100.0, 100.0]], (21, 1))
    uv[1:] += np.linspace(0, 40, 20)[:, None]          # extent 40 px in x and y
    uv[20] = [250, 100]                                   # outside the 224 image
    v = np.array(yolo_label(uv, 224, 224).split(), float)
    assert v[0] == 0 and len(v) == 5 + 63
    k = v[5:].reshape(21, 3)
    assert k[20, 2] == 0 and (k[:20, 2] == 2).all()
    np.testing.assert_allclose(k[0, :2], [100 / 224, 100 / 224], atol=1e-6)   # 6 decimals in file
    cx, cy, w, h = v[1:5] * 224
    assert -1e-3 <= cx - w / 2 and cx + w / 2 <= 224 + 1e-3   # box clipped to the image
