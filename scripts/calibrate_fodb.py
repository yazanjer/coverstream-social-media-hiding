"""Calibrate platform channel profiles from (original, shared) image pairs.

  python scripts/calibrate_fodb.py --pairs pairs.json --out calib_out [--per-platform 120]

pairs.json: {"<platform>": [[original_path, shared_path], ...], ...}  (built from FODB by
scripts/fodb_pairs.py, or from real round trips).

Per pair: the shared JPEG's size, quantisation tables (natural order) and chroma subsampling are
read from the file; the original (EXIF orientation applied, centre-square-cropped when the shared
image is square and the original is not) is resized to the shared size with each of Pillow's
BICUBIC / BILINEAR / LANCZOS / BOX filters; a per-channel tone curve y = g * x^gamma is fitted by
least squares in the log domain on mid-tones; an unsharp-mask amount and
sigma in {0.5, 1, 2} by grid search over the amount with the JPEG in the loop; then the full emulation (resize -> tone -> sharpen -> libjpeg
with the shared file's own tables and subsampling) is compared with the shared image (PSNR), next to
a naive emulation (resize + IJG JPEG at the estimated quality, no tone, no sharpening).

Output: <out>/platforms.json (profiles used by coverstream.simulator) and <out>/fit_rows.json
(per-pair fits and fidelity), <out>/fit_summary.json.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import sys
from collections import Counter
from multiprocessing import Pool
from typing import Dict, List

import numpy as np
from PIL import Image, ImageOps, JpegImagePlugin

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from coverstream.simulator import gaussian_blur, ijg_quality_estimate  # noqa: E402

FILTERS = {"BICUBIC": Image.BICUBIC, "BILINEAR": Image.BILINEAR, "LANCZOS": Image.LANCZOS, "BOX": Image.BOX}
SAMPLING = {0: "444", 1: "422", 2: "420"}


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float(10 * np.log10(255.0 ** 2 / max(mse, 1e-10)))


def jpeg_with(arr: np.ndarray, tables, sub: int) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", qtables=tables, subsampling=sub)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"))


def jpeg_q(arr: np.ndarray, q: int, sub: int) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=int(q), subsampling=sub)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"))


def blur(arr: np.ndarray, sigma: float) -> np.ndarray:
    import torch

    t = torch.from_numpy(arr.transpose(2, 0, 1).copy()).float().unsqueeze(0)
    return gaussian_blur(t, sigma)[0].numpy().transpose(1, 2, 0)


def _fit_tone_sharpen(base: np.ndarray, shared: np.ndarray, tables, sub: int, max_side_fit: int) -> Dict:
    x = base.astype(np.float32) / 255.0
    y = shared.astype(np.float32) / 255.0
    h, w = x.shape[:2]
    c = min(max_side_fit, h, w)
    sl = (slice((h - c) // 2, (h - c) // 2 + c), slice((w - c) // 2, (w - c) // 2 + c))
    gains, gammas = [], []
    for ch in range(3):
        xs, ys = x[sl][..., ch].ravel(), y[sl][..., ch].ravel()
        m = (xs > 0.05) & (xs < 0.95) & (ys > 0.02) & (ys < 0.98)
        if m.sum() < 1000:
            gains.append(1.0)
            gammas.append(1.0)
            continue
        A = np.stack([np.ones(m.sum()), np.log(xs[m])], 1)
        coef, *_ = np.linalg.lstsq(A, np.log(ys[m]), rcond=None)
        gains.append(float(np.exp(coef[0])))
        gammas.append(float(coef[1]))
    t = np.clip(np.array(gains) * np.clip(x, 1e-4, 1) ** np.array(gammas), 0, 1)
    # sharpening: grid search with the JPEG in the loop on a centre crop (quantisation removes
    # most of the fine detail a closed-form high-pass fit would rely on)
    cc = min(512, c)
    sl2 = (slice((h - cc) // 2 // 16 * 16, (h - cc) // 2 // 16 * 16 + cc),
           slice((w - cc) // 2 // 16 * 16, (w - cc) // 2 // 16 * 16 + cc))
    tc, yc = t[sl2], shared[sl2]
    best = (0.0, 1.0, -1.0)
    for sg in (0.5, 1.0, 2.0):
        bl = blur(tc, sg)
        for a in (0.0, 0.15, 0.3, 0.5, 0.75, 1.0, 1.5):
            z = np.clip(tc + a * (tc - bl), 0, 1)
            p = psnr(jpeg_with((z * 255 + 0.5).astype(np.uint8), tables, max(sub, 0)), yc)
            if p > best[2] + 1e-6:
                best = (a, sg, p)
    full = t
    if best[0] > 1e-3:
        full = np.clip(t + best[0] * (t - blur(t, best[1])), 0, 1)
    emu = jpeg_with((full * 255 + 0.5).astype(np.uint8), tables, max(sub, 0))
    return {"tone_gain": gains, "tone_gamma": gammas, "sharpen_amount": best[0], "sharpen_sigma": best[1],
            "psnr_full_emulation": psnr(emu, shared)}


def fit_pair(orig_path: str, shared_path: str, max_side_fit: int = 1024) -> Dict:
    with Image.open(shared_path) as s_im:
        tables = [list(map(int, s_im.quantization[k])) for k in sorted(s_im.quantization)][:2]
        sub = JpegImagePlugin.get_sampling(s_im)
        shared = np.asarray(s_im.convert("RGB"))
    with Image.open(orig_path) as o_im:
        o = ImageOps.exif_transpose(o_im).convert("RGB")
    sh, sw = shared.shape[:2]
    ow, oh = o.size
    crop = False
    if abs(sw / sh - 1) < 0.02 and abs(ow / oh - 1) > 0.05:
        s = min(ow, oh)
        o = o.crop(((ow - s) // 2, (oh - s) // 2, (ow - s) // 2 + s, (oh - s) // 2 + s))
        crop = True
    if (o.size[0] > o.size[1]) != (sw > sh) and abs(sw / sh - 1) > 0.05:
        o = o.rotate(90, expand=True)
    ratio = max(sw, sh) / max(o.size)
    row: Dict = {"orig": os.path.basename(orig_path), "shared": os.path.basename(shared_path),
                 "orig_size": list(o.size), "shared_size": [sw, sh], "ratio": ratio, "crop": crop,
                 "subsampling": SAMPLING.get(sub, str(sub)), "tables": tables,
                 "ijg_quality": ijg_quality_estimate(tables[0])}
    # every resampler is fitted in full (tone + sharpening) and the best full emulation is kept,
    # because resampler sharpness and platform sharpening are confounded
    best_row = None
    for name, f in FILTERS.items():
        r = np.asarray(o.resize((sw, sh), f, reducing_gap=None))
        fit = _fit_tone_sharpen(r, shared, tables, sub, max_side_fit)
        row[f"psnr_full_{name}"] = fit["psnr_full_emulation"]
        if best_row is None or fit["psnr_full_emulation"] > best_row["psnr_full_emulation"]:
            best_row = dict(fit, resize_method=name)
    row.update(best_row)
    naive = jpeg_q(np.asarray(o.resize((sw, sh), Image.BICUBIC, reducing_gap=None)), row["ijg_quality"], 2)
    row["psnr_naive_emulation"] = psnr(naive, shared)
    return row


def profile_from(rows: List[Dict]) -> Dict:
    def pct(v, lo=25, hi=75):
        return [float(np.percentile(v, lo)), float(np.percentile(v, hi))]

    long_sides = [max(r["shared_size"]) for r in rows]
    resized = [r for r in rows if r["ratio"] < 0.98]
    prof: Dict = {}
    if resized:
        prof["resize"] = {"max_side": int(np.max(long_sides)),
                          "method": Counter(r["resize_method"] for r in rows).most_common(1)[0][0]}
    if np.mean([r["crop"] for r in rows]) > 0.5:
        prof["crop"] = "center_square"
    gains = np.array([r["tone_gain"] for r in rows])
    gammas = np.array([r["tone_gamma"] for r in rows])
    if np.abs(np.median(gains, 0) - 1).max() > 0.01 or np.abs(np.median(gammas, 0) - 1).max() > 0.01:
        prof["tone"] = {"gain": [pct(gains[:, c]) for c in range(3)], "gamma": [pct(gammas[:, c]) for c in range(3)]}
    amts = [r["sharpen_amount"] for r in rows]
    if np.median(amts) > 0.02:
        prof["sharpen"] = {"amount": pct(amts), "sigma": float(np.median([r["sharpen_sigma"] for r in rows]))}
    tabs = Counter(json.dumps(r["tables"]) for r in rows)
    prof["jpeg"] = {"tables": [json.loads(k) for k, _ in tabs.most_common(12)],
                    "table_share_top12": float(sum(n for _, n in tabs.most_common(12)) / len(rows)),
                    "subsampling": Counter(r["subsampling"] for r in rows).most_common(1)[0][0],
                    "quality": [int(min(r["ijg_quality"] for r in rows)), int(max(r["ijg_quality"] for r in rows))]}
    prof["n_pairs"] = len(rows)
    prof["fidelity_psnr_full"] = float(np.mean([r["psnr_full_emulation"] for r in rows]))
    prof["fidelity_psnr_naive"] = float(np.mean([r["psnr_naive_emulation"] for r in rows]))
    return prof


def _fit_safe(pair):
    o, s = pair
    try:
        return fit_pair(o, s)
    except Exception as err:  # unreadable or mismatched pair: recorded, skipped
        return {"orig": o, "shared": s, "error": f"{type(err).__name__}: {err}"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-platform", type=int, default=120)
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()
    pairs = json.load(open(a.pairs))
    os.makedirs(a.out, exist_ok=True)
    rows_all, profiles = {}, {}
    for plat, lst in pairs.items():
        lst = sorted(lst)
        random.Random(a.seed).shuffle(lst)
        rows = []
        with Pool(a.workers) as pool:
            for row in pool.imap(_fit_safe, lst[: a.per_platform]):
                rows.append(row)
                if len(rows) % 20 == 0:
                    print(f"[calib] {plat} {len(rows)}/{min(len(lst), a.per_platform)}", flush=True)
        good = [r for r in rows if "error" not in r]
        rows_all[plat] = rows
        profiles[plat] = profile_from(good)
        print(f"[calib] {plat}: {len(good)} pairs, fidelity full {profiles[plat]['fidelity_psnr_full']:.2f} dB "
              f"naive {profiles[plat]['fidelity_psnr_naive']:.2f} dB", flush=True)
    with open(os.path.join(a.out, "platforms.json"), "w") as fh:
        json.dump({"source": "FODB (Hadwiger and Riess 2021) pairs; scripts/calibrate_fodb.py", "platforms": profiles},
                  fh, indent=1)
    with open(os.path.join(a.out, "fit_rows.json"), "w") as fh:
        json.dump(rows_all, fh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
