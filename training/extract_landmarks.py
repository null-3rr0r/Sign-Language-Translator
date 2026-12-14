"""Turn image datasets (folders of labeled hand images) into a landmark CSV.

Run from the project root, one or more datasets in one go:

  python training/extract_landmarks.py ^
      --dataset KAGGLE="datasets/asl_alphabet_train/asl_alphabet_train" ^
      --dataset ASLHG="datasets/ASL/ASL-HG American Sign Language Hand Gesture Image D/asl_processed/train"

(On macOS/Linux use a backslash line continuation, or put it all on one line.)

Each --dataset is TAG=PATH, where PATH holds one sub-folder per class (a/, b/, ... or A/, B/, ...).
TAG is a short name without underscores; it is used to hold out a whole dataset when training.

Folders that are not a single letter (nothing, space, del) are skipped, as are
digits and J/Z by default (digits clash with letters, J/Z need motion).

Output: datasets/landmarks.csv  (label, session, 63 features)
"""
import argparse
import csv
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.hand_landmarks import make_hands, read_hand  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
PAD_FRAC = 0.25  # black border added to tightly cropped images; helps hand detection


def class_dirs(root, include_digits, include_jz):
    out = {}
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        name = d.name.strip()
        if len(name) != 1 or not name.isalnum():
            continue
        if name.isdigit() and not include_digits:
            continue
        if name.lower() in ("j", "z") and not include_jz:
            continue
        out[d] = name.upper()
    return out


def session_id(tag, path):
    """Group images so train/val splits don't share near-duplicate frames.

    - filenames with a participant id (e.g. P10_A_902.jpg)  -> one session per person
    - otherwise sequential names (A1.jpg ... A3000.jpg)      -> chunks of 300 frames
    """
    m = re.search(r"(P\d+)", path.name, re.IGNORECASE)
    if m:
        return f"{tag}_{m.group(1).upper()}"
    n = re.search(r"(\d+)\.[^.]+$", path.name)
    if n:
        return f"{tag}_chunk{int(n.group(1)) // 300}"
    return f"{tag}_all"


def load_image(path):
    # np.fromfile + imdecode also works for paths with non-ASCII characters on Windows
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def pad(img):
    p = int(max(img.shape[:2]) * PAD_FRAC)
    return cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_CONSTANT, value=(0, 0, 0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", action="append", required=True, metavar="TAG=PATH")
    ap.add_argument("--out", default=str(ROOT / "datasets" / "landmarks.csv"))
    ap.add_argument("--max-per-class", type=int, default=600,
                    help="images sampled per class per dataset, evenly spaced (default 600)")
    ap.add_argument("--include-digits", action="store_true")
    ap.add_argument("--include-jz", action="store_true")
    ap.add_argument("--append", action="store_true", help="add to an existing CSV instead of replacing it")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    append = args.append and out_path.exists()
    out = open(out_path, "a" if append else "w", newline="")
    writer = csv.writer(out)
    if not append:
        writer.writerow(["label", "session"] + [f"f{i}" for i in range(63)])

    hands = make_hands(static=True)
    t0 = time.time()
    total_ok = total_seen = 0

    for spec in args.dataset:
        if "=" not in spec:
            sys.exit(f"--dataset must look like TAG=PATH, got: {spec}")
        tag, path = spec.split("=", 1)
        if "_" in tag:
            sys.exit(f"TAG must not contain underscores: {tag}")
        root = Path(path.strip('"'))
        if not root.is_dir():
            sys.exit(f"Dataset folder not found: {root}")
        classes = class_dirs(root, args.include_digits, args.include_jz)
        if not classes:
            subdirs = [d.name for d in root.iterdir() if d.is_dir()][:10]
            sys.exit(f"No class folders (a-z) found in {root}. Sub-folders seen: {subdirs}. "
                     "If the class folders are one level deeper, point --dataset there.")

        print(f"\n== {tag}: {len(classes)} classes from {root}")
        for d, label in classes.items():
            files = sorted(p for p in d.rglob("*") if p.suffix.lower() in IMG_EXT)
            if len(files) > args.max_per_class:
                idx = np.linspace(0, len(files) - 1, args.max_per_class).astype(int)
                files = [files[i] for i in idx]
            ok = 0
            for f in files:
                img = load_image(f)
                if img is None:
                    continue
                feats, _ = read_hand(hands, pad(img))
                if feats is None:
                    feats, _ = read_hand(hands, img)
                if feats is None:
                    continue
                writer.writerow([label, session_id(tag, f)] + [f"{v:.5f}" for v in feats])
                ok += 1
            total_ok += ok
            total_seen += len(files)
            rate = ok / max(1, len(files))
            flag = "   <-- low detection" if rate < 0.5 else ""
            print(f"  {label}: {ok}/{len(files)} hands found ({rate:.0%}){flag}")
        out.flush()

    out.close()
    hands.close()
    mins = (time.time() - t0) / 60
    print(f"\nSaved {total_ok} samples ({total_ok / max(1, total_seen):.0%} detection rate) "
          f"to {out_path} in {mins:.1f} min")


if __name__ == "__main__":
    main()
