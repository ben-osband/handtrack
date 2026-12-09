"""Convert FreiHAND to YOLO pose format and write the combined hand-v2 dataset YAML.

Why: the first model was trained only on Ultralytics' hand-keypoints set,
which is mostly open palms, sideways hands and thumbs up/down. It puts curled
fingers where an open finger would be, which breaks pinch detection.
FreiHAND (Zimmermann et al., ICCV 2019; research use only) has 32,560 hand
poses with many articulations (grasps, pinches, curled fingers), each shown
in 4 versions = 130,240 images of 224x224, labelled with 3D keypoints and
camera intrinsics. Version 0 is the original green-screen photo, versions
1-3 paste the hand onto real backgrounds with different colour processing.
By default versions 0 and 1 are used (65,120 images): the hand's true
appearance plus a realistic background, at half the training time of all 4.

Conversion:
  * 2D keypoints = K @ xyz (perspective division); same 21-point order as
    the hand-keypoints set (wrist, thumb, index, middle, ring, pinky; base
    to tip), so the two sets combine directly.
  * box = keypoint extent x 1.25, centred, clipped to the image (the median
    ratio in hand-keypoints is 1.27 x 1.20).
  * every keypoint is labelled visible (FreiHAND has no occlusion flags);
    any outside the image gets visibility 0.
  * validation = poses with id % 20 == 0 (5 %), in every version used, so
    the same pose never appears in both train and val.

Images are read straight from the zip (no extract step). Output:
  <out>/freihand/images/{train,val}/fh_XXXXXXXX.jpg
  <out>/freihand/labels/{train,val}/fh_XXXXXXXX.txt
  <out>/hand-v2.yaml   every prepared dataset (hand-keypoints, freihand, hagrid)

Usage (CRC login node; the datasets dir is the Ultralytics datasets_dir):
  wget https://lmb.informatik.uni-freiburg.de/data/freihand/FreiHAND_pub_v2.zip -P ~/scratch
  python training/prepare_freihand.py --zip ~/scratch/FreiHAND_pub_v2.zip --out datasets
  python training/prepare_freihand.py --zip ... --out ... --check 12   # also writes a contact sheet to verify
"""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np

N_POSES = 32560
BOX_SCALE = 1.25
VAL_EVERY = 20


def project(xyz: np.ndarray, k: np.ndarray) -> np.ndarray:
    uvw = xyz @ np.asarray(k).T
    return uvw[:, :2] / uvw[:, 2:3]


def yolo_label(uv: np.ndarray, w: int, h: int) -> str:
    lo, hi = uv.min(0), uv.max(0)
    c = (lo + hi) / 2
    half = (hi - lo) * BOX_SCALE / 2
    x1, y1 = np.maximum(c - half, 0)
    x2, y2 = np.minimum(c + half, [w, h])
    box = [(x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h]
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    kp = []
    for (u, v), ok in zip(uv, inside):
        kp += [u / w, v / h, 2] if ok else [0.0, 0.0, 0]
    return "0 " + " ".join(f"{x:.6f}" if isinstance(x, float) else str(x) for x in box + kp) + "\n"


def find(z: zipfile.ZipFile, suffix: str) -> str:
    hits = [n for n in z.namelist() if n.endswith(suffix)]
    if not hits:
        raise FileNotFoundError(f"{suffix} not in zip")
    return min(hits, key=len)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, required=True, help="FreiHAND_pub_v2.zip")
    ap.add_argument("--out", type=Path, required=True, help="datasets dir (contains hand-keypoints/)")
    ap.add_argument("--versions", default="0,1", help="which of the 4 versions to use (default 0,1)")
    ap.add_argument("--check", type=int, default=0, help="also save a contact sheet of N labelled samples")
    args = ap.parse_args()
    out = args.out.resolve()
    root = out / "freihand"

    with zipfile.ZipFile(args.zip) as z:
        ks = json.loads(z.read(find(z, "training_K.json")))
        xyzs = json.loads(z.read(find(z, "training_xyz.json")))
        assert len(ks) == len(xyzs) == N_POSES, (len(ks), len(xyzs))
        rgb_dir = find(z, "training/rgb/00000000.jpg").rsplit("/", 1)[0]
        versions = {int(v) for v in args.versions.split(",")}
        names = sorted(n for n in z.namelist() if n.startswith(rgb_dir + "/") and n.endswith(".jpg")
                       and int(Path(n).stem) // N_POSES in versions)
        print(f"{len(names)} training images (versions {sorted(versions)}), {N_POSES} poses")
        for split in ("train", "val"):
            (root / "images" / split).mkdir(parents=True, exist_ok=True)
            (root / "labels" / split).mkdir(parents=True, exist_ok=True)

        counts = {"train": 0, "val": 0}
        for j, name in enumerate(names):
            img_id = int(Path(name).stem)
            pose = img_id % N_POSES
            split = "val" if pose % VAL_EVERY == 0 else "train"
            uv = project(np.array(xyzs[pose]), ks[pose])
            stem = f"fh_{img_id:08d}"
            (root / "images" / split / f"{stem}.jpg").write_bytes(z.read(name))
            (root / "labels" / split / f"{stem}.txt").write_text(yolo_label(uv, 224, 224))
            counts[split] += 1
            if j % 10000 == 0 and j:
                print(f"  {j}/{len(names)}")
    print("FreiHAND converted:", counts)

    write_dataset_yaml(out)

    if args.check:
        contact_sheet(root, args.check, out / "freihand_check.jpg")


SOURCES = ["hand-keypoints", "freihand", "hagrid"]


def write_dataset_yaml(out: Path) -> Path:
    """Write <out>/hand-v2.yaml listing every prepared dataset (also called by prepare_hagrid.py)."""
    present = [d for d in SOURCES if (out / d / "images" / "train").exists()]
    if "hand-keypoints" not in present:
        print(f"WARNING: {out / 'hand-keypoints'} not found (download it as for the first model)")
    lst = lambda split: "".join(f"  - {d}/images/{split}\n" for d in present)
    text = (f"# hand-v2: {' + '.join(present)} (written by prepare_freihand.py / prepare_hagrid.py)\n"
            f"path: {out}\ntrain:\n{lst('train')}val:\n{lst('val')}\n"
            "kpt_shape: [21, 3]\n"
            "flip_idx: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]\n"
            "names:\n  0: hand\n")
    path = out / "hand-v2.yaml"
    path.write_text(text)
    print(f"Wrote {path}: {', '.join(present)}")
    return path


def contact_sheet(root: Path, n: int, path: Path):
    """Draw labels on a few images (thumb orange, index green, ...) to verify the keypoint order."""
    import cv2
    colors = [(0, 128, 255), (0, 220, 0), (255, 160, 0), (255, 0, 200), (0, 0, 255)]
    labels = sorted((root / "labels" / "train").glob("*.txt"))
    rng = np.random.default_rng(0)
    tiles = []
    for lp in rng.choice(labels, n, replace=False):
        img = cv2.imread(str(root / "images" / "train" / (lp.stem + ".jpg")))
        v = np.array(lp.read_text().split(), float)
        cx, cy, bw, bh = v[1:5] * 224
        cv2.rectangle(img, (int(cx - bw / 2), int(cy - bh / 2)), (int(cx + bw / 2), int(cy + bh / 2)), (0, 255, 255), 1)
        k = v[5:].reshape(21, 3)[:, :2] * 224
        for f in range(5):
            chain = [0] + list(range(1 + 4 * f, 5 + 4 * f))
            for a, b in zip(chain[:-1], chain[1:]):
                cv2.line(img, tuple(k[a].astype(int)), tuple(k[b].astype(int)), colors[f], 2)
        cv2.circle(img, tuple(k[0].astype(int)), 4, (255, 255, 255), -1)
        tiles.append(img)
    rows = [np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles) - len(tiles) % 6, 6)]
    cv2.imwrite(str(path), np.vstack(rows))
    print("Contact sheet:", path)


if __name__ == "__main__":
    main()
