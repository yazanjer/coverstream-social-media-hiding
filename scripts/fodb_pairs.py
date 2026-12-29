"""Build (original, shared) pairs from an extracted Forchheim Image Database (FODB) tree.

  python scripts/fodb_pairs.py --root <extracted FODB dir> --out pairs.json [--per-platform 120] [--seed 0]

FODB (Hadwiger and Riess, 2021) holds, per device and scene, the camera original and its versions
after upload to Facebook, Instagram, Telegram, Twitter and WhatsApp. The script does not assume one
exact folder layout: each JPEG is assigned a platform from the first platform keyword found in its
path (``orig``/``original`` for the camera file) and a key from the device id (``D01``..``D27``) and
the last number in its file name (the scene index). Keys that have both an original and a shared
version form pairs. A summary of what was matched is printed so a layout mismatch is visible at once.

Output: {"<platform>": [[original_path, shared_path], ...]}, the input of scripts/calibrate_fodb.py.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import defaultdict

PLATFORMS = ["facebook", "instagram", "telegram", "twitter", "whatsapp"]
ORIG_WORDS = ["original", "orig", "native", "camera"]
DEVICE = re.compile(r"(?<![A-Za-z0-9])D(\d{2})(?![0-9])", re.I)
NUMBER = re.compile(r"(\d+)")


def classify(path: str):
    low = path.lower()
    parts = re.split(r"[\\/_\-. ]+", low)
    for p in PLATFORMS:
        if p in parts or p in low:
            return p
    if any(w in parts for w in ORIG_WORDS):
        return "orig"
    return None


def key_of(path: str):
    dev = DEVICE.search(path)
    nums = NUMBER.findall(os.path.splitext(os.path.basename(path))[0])
    if not dev or not nums:
        return None
    return f"D{dev.group(1)}-{int(nums[-1])}"


def build(root: str):
    table = defaultdict(dict)
    unclassified = 0
    for d, _, files in os.walk(root):
        for f in files:
            if not f.lower().endswith((".jpg", ".jpeg")):
                continue
            path = os.path.join(d, f)
            plat, key = classify(os.path.relpath(path, root)), key_of(os.path.relpath(path, root))
            if plat is None or key is None:
                unclassified += 1
                continue
            table[key][plat] = path
    pairs = {p: [] for p in PLATFORMS}
    for key in sorted(table):
        row = table[key]
        if "orig" not in row:
            continue
        for p in PLATFORMS:
            if p in row:
                pairs[p].append([row["orig"], row[p]])
    return pairs, len(table), unclassified


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-platform", type=int, default=0, help="random subset per platform (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    pairs, n_keys, unclassified = build(a.root)
    rng = random.Random(a.seed)
    for p, rows in pairs.items():
        if a.per_platform and len(rows) > a.per_platform:
            pairs[p] = sorted(rng.sample(rows, a.per_platform))
    print(f"[fodb_pairs] keys {n_keys}, unclassified jpegs {unclassified}, pairs "
          + ", ".join(f"{p} {len(r)}" for p, r in pairs.items()))
    if not any(pairs.values()):
        raise SystemExit("[fodb_pairs] no pairs found: check the FODB layout under --root")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(pairs, fh, indent=1)


if __name__ == "__main__":
    main()
