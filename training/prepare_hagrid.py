"""Download a subset of HaGRIDv2 and convert it to YOLO pose format.

Why: FreiHAND and hand-keypoints are 224 px hand crops. HaGRIDv2 (Kapitanov
et al., 2024; github.com/hukenovs/hagrid; licence: a variant of CC BY-SA
4.0) has full-HD photos of ~66k people making 33 gestures (ok, fist, point,
grabbing, thumb_index, ...) plus no_gesture, in real rooms. Scaled to
640 px wide, the median hand is ~134 px, about the size of a hand in our
640x480 camera frame, so it teaches finger detail at the size we need it.
Its 21 hand landmarks were produced automatically with MediaPipe (noisier
than hand labels), in the same order as our keypoints.

The full dataset is 1.5 TB, so this fetches only chosen images from the
"512 px" release (one 128 GB zip, images with a 512 px short side, ~120 KB
each; larger than the 640 px long side we store, so nothing is lost): it
reads the zip's directory over HTTP once (~80 s, 1.09M entries) and then
each image with one range request, in parallel. Measured from Pittsburgh:
~20 images/s (bandwidth-bound), so the default ~36k images take ~30 min.
Images are resized to 640 px on the long side (training is at 640).

Selection: per gesture, --per-class images from the train split and
--val-per-class from the val split (HaGRID splits by person), seed 0, only
images in which every hand has 21 landmarks (98 % of hands do), so no hand
is left unlabelled. Box = keypoint extent x 1.25 (the convention used for
hand-keypoints and FreiHAND), clipped to the image.

Output:
  <out>/hagrid/images/{train,val}/hg_<gesture>_<id>.jpg
  <out>/hagrid/labels/{train,val}/hg_<gesture>_<id>.txt
  <out>/hand-v2.yaml   rewritten to include every prepared dataset

Re-running skips images already downloaded, so an interrupted run resumes.

Usage (CRC login node; takes a while, run it inside tmux or screen):
  python training/prepare_hagrid.py --out datasets                      # 1000 + 60 per gesture
  python training/prepare_hagrid.py --out datasets --per-class 300 --classes ok fist   # quick test
"""

import argparse
import io
import json
import random
import struct
import sys
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

from prepare_freihand import BOX_SCALE, write_dataset_yaml

HOST = "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets"
ANNOTATIONS_URL = f"{HOST}/hagrid_v2/annotations_with_landmarks/annotations.zip"
IMAGES_URL = f"{HOST}/hagrid_v2/hagridv2_512.zip"      # members: HaGRIDv2_dataset_512/<gesture>/<id>.jpg
LONG_SIDE = 640


# ------------------------------------------------------------------ HTTP access
def http_range(url: str, start: int, end: int, tries: int = 5) -> bytes:
    """Bytes [start, end] (inclusive) of url, with retries."""
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            if len(data) == end - start + 1:
                return data
        except OSError:
            pass
        time.sleep(2 ** attempt)
    raise OSError(f"range {start}-{end} of {url} failed after {tries} tries")


def http_size(url: str) -> int | None:
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as r:
            return int(r.headers["Content-Length"]) if r.status == 200 else None
    except OSError:
        return None


class HttpFile(io.RawIOBase):
    """Read-only seekable file over HTTP range requests (enough for zipfile to read a directory)."""

    def __init__(self, url: str, size: int):
        self.url, self.size, self.pos = url, size, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        b[:n] = http_range(self.url, self.pos, self.pos + n - 1)
        self.pos += n
        return n


class RemoteZipIndex:
    """Directory of a remote zip; read_member() fetches one member with a single request (thread safe)."""

    def __init__(self, url: str, size: int, keep=None):
        """keep: optional set of member stems to remember (saves memory on a 1M-entry zip)."""
        self.url, self.size = url, size
        f = io.BufferedReader(HttpFile(url, size), buffer_size=4 << 20)
        self.infos = {Path(i.filename).stem: i for i in zipfile.ZipFile(f).infolist()
                      if i.filename.endswith(".jpg") and (keep is None or Path(i.filename).stem in keep)}

    def read_member(self, info: zipfile.ZipInfo) -> bytes:
        # local header (30 bytes) + name + extra field, then the data; fetch generously in one go
        start = info.header_offset
        blob = http_range(self.url, start, min(start + 30 + 1024 + info.compress_size, self.size) - 1)
        name_len, extra_len = struct.unpack("<HH", blob[26:30])
        a = 30 + name_len + extra_len
        if a + info.compress_size > len(blob):          # unusually long local header: fetch exactly
            blob = http_range(self.url, start, start + a + info.compress_size - 1)
        data = blob[a: a + info.compress_size]
        if info.compress_type == zipfile.ZIP_STORED:
            return data
        if info.compress_type == zipfile.ZIP_DEFLATED:
            return zlib.decompress(data, -15)
        raise ValueError(f"unsupported compression {info.compress_type}")


# ------------------------------------------------------------------- conversion
def label_text(hand_landmarks: list) -> str:
    """YOLO pose lines for all hands of one image (normalized coords survive the resize)."""
    lines = []
    for lm in hand_landmarks:
        k = np.asarray(lm, float)
        lo, hi = k.min(0), k.max(0)
        c, half = (lo + hi) / 2, (hi - lo) * BOX_SCALE / 2
        x1, y1 = np.clip(c - half, 0, 1)
        x2, y2 = np.clip(c + half, 0, 1)
        box = [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]
        kp = []
        for x, y in k:
            kp += [x, y, 2] if (0 <= x <= 1 and 0 <= y <= 1) else [0.0, 0.0, 0]
        lines.append("0 " + " ".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in box + kp))
    return "\n".join(lines) + "\n"


def usable(entry: dict) -> bool:
    lms = entry.get("hand_landmarks") or []
    return (len(entry["bboxes"]) > 0 and len(lms) == len(entry["bboxes"])
            and all(len(lm) == 21 for lm in lms))


def resize_jpeg(data: bytes) -> bytes:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("undecodable image")
    h, w = img.shape[:2]
    s = LONG_SIDE / max(h, w)
    if s < 1:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return enc.tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True, help="datasets dir")
    ap.add_argument("--per-class", type=int, default=1000, help="train images per gesture")
    ap.add_argument("--val-per-class", type=int, default=60)
    ap.add_argument("--classes", nargs="*", default=None, help="default: all 34 (33 gestures + no_gesture)")
    ap.add_argument("--workers", type=int, default=32, help="parallel downloads")
    args = ap.parse_args()
    out = args.out.resolve()
    root = out / "hagrid"
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    ann_zip = raw / "annotations.zip"
    if not ann_zip.exists():
        print("Downloading annotations (719 MB) ...")
        tmp = ann_zip.with_suffix(".part")
        urllib.request.urlretrieve(ANNOTATIONS_URL, tmp)
        tmp.rename(ann_zip)
    az = zipfile.ZipFile(ann_zip)
    ann_files = {(Path(n).parent.name, Path(n).stem): n for n in az.namelist()
                 if n.endswith(".json") and "checkpoint" not in n}
    gestures = args.classes or sorted({g for s, g in ann_files if s == "train"})
    print(f"{len(gestures)} gestures: {' '.join(gestures)}")
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Choose the images first, then read the image zip's directory once
    plan = {}
    for g in gestures:
        picks = []
        for split, n in (("train", args.per_class), ("val", args.val_per_class)):
            d = json.loads(az.read(ann_files[(split, g)]))
            ids = sorted(k for k, v in d.items() if usable(v))
            random.Random(0).shuffle(ids)
            picks += [(split, k, d[k]["hand_landmarks"]) for k in ids[:n]]
        plan[g] = [(s_, k, lm) for s_, k, lm in picks
                   if not (root / "labels" / s_ / f"hg_{g}_{k}.txt").exists()]
    n_todo = sum(map(len, plan.values()))
    print(f"{n_todo} images to download")
    if n_todo:
        print("Reading the image zip's directory (~80 s) ...")
        size = http_size(IMAGES_URL)
        if not size:
            raise OSError(f"cannot reach {IMAGES_URL}")
        zi = RemoteZipIndex(IMAGES_URL, size, keep={k for items in plan.values() for _, k, _ in items})

    def work(g, item):
        split, k, landmarks = item
        info = zi.infos.get(k)
        if info is None:
            raise KeyError(f"{k} not in the image zip")
        img = resize_jpeg(zi.read_member(info))
        stem = f"hg_{g}_{k}"
        (root / "images" / split / f"{stem}.jpg").write_bytes(img)
        # label last: its presence marks the image as complete (resume check)
        (root / "labels" / split / f"{stem}.txt").write_text(label_text(landmarks))
        return split

    totals = {"train": 0, "val": 0, "failed": 0}
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        for gi, g in enumerate(gestures):
            if not plan[g]:
                print(f"[{gi + 1}/{len(gestures)}] {g}: already done")
                continue
            done = {"train": 0, "val": 0, "failed": 0}
            for fut in as_completed([ex.submit(work, g, it) for it in plan[g]]):
                try:
                    done[fut.result()] += 1
                except Exception as e:      # one bad image should not stop the run
                    done["failed"] += 1
                    if done["failed"] <= 3:
                        print(f"   {g}: {type(e).__name__}: {e}", file=sys.stderr)
            for k in totals:
                totals[k] += done[k]
            el = time.time() - t0
            print(f"[{gi + 1}/{len(gestures)}] {g}: +{done['train']} train +{done['val']} val "
                  f"({done['failed']} failed)  {el / 60:.1f} min elapsed", flush=True)

    print("HaGRID done:", totals)
    write_dataset_yaml(out)


if __name__ == "__main__":
    main()
