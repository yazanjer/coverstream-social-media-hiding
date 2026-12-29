"""Social-media channel simulators.

Two implementations of the same pipeline, both driven by one platform profile (a dict,
normally loaded from ``calib/platforms.json`` produced by ``scripts/calibrate_fodb.py``):

* ``DiffChannel`` (torch, differentiable; training): upload scale -> platform resize ->
  tone curve -> unsharp mask -> JPEG with the platform's quantisation tables and chroma
  subsampling -> receiver resize back to the network resolution.
* ``real_channel`` (Pillow/numpy, non-differentiable; evaluation): the same steps with
  libjpeg and Pillow's resamplers, operating on 8-bit images at their true resolution.

Profile fields (all optional; missing fields switch the component off):
  resize   : {"max_side": int or None, "ratio": [lo, hi]}  # ratio used when max_side is None
  crop     : "center_square" or None
  tone     : {"gain": [r, g, b], "gamma": [r, g, b]}
  sharpen  : {"amount": float, "sigma": float}
  jpeg     : {"tables": [[luma64, chroma64], ...], "subsampling": "420" | "444" | "422",
              "quality": [lo, hi]}                    # IJG qualities if no tables are given
The generic pool (training stage 1) samples every component from wide ranges.
"""
from __future__ import annotations

import io
import json
import math
import random
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

from transxfuse.channels.diffjpeg import _D, _round, quality_tables, rgb_to_ycbcr, ycbcr_to_rgb

COMPONENTS = ("resize", "tone", "sharpen", "jpeg", "chroma")
PLATFORMS = ("instagram", "twitter", "whatsapp", "facebook", "telegram")

# Wide ranges for the generic pool (stage 1) and for components missing from a profile.
GENERIC = {
    "resize": {"max_side": None, "ratio": [0.5, 1.0]},
    "tone": {"gain": [0.94, 1.06], "gamma": [0.9, 1.1]},
    "sharpen": {"amount": [0.0, 0.6], "sigma": [0.6, 1.6]},
    "jpeg": {"quality": [50, 95], "subsampling": ["420", "444"]},
}


def load_profiles(path: str) -> Dict[str, Dict]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)["platforms"]


# --------------------------------------------------------------------------- #
# Differentiable JPEG with arbitrary tables and subsampling
# --------------------------------------------------------------------------- #
def _blocks(p: torch.Tensor):
    b, h, w = p.shape
    return p.reshape(b, h // 8, 8, w // 8, 8).permute(0, 1, 3, 2, 4).reshape(b, -1, 8, 8), h, w


def _unblocks(x: torch.Tensor, h: int, w: int) -> torch.Tensor:
    b = x.shape[0]
    return x.reshape(b, h // 8, w // 8, 8, 8).permute(0, 1, 3, 2, 4).reshape(b, h, w)


def _plane(p: torch.Tensor, table: torch.Tensor, mode: str) -> torch.Tensor:
    d = _D.to(p.device, p.dtype)
    blk, h, w = _blocks(p)
    coef = d @ blk @ d.t()
    t = table.to(p.dtype).unsqueeze(1)
    coef = _round(coef / t, mode) * t
    return _unblocks(d.t() @ coef @ d, h, w)


def _pad_to(x: torch.Tensor, m: int) -> tuple[torch.Tensor, int, int]:
    h, w = x.shape[-2:]
    ph, pw = (-h) % m, (-w) % m
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="replicate")
    return x, h, w


def diff_jpeg_tables(x: torch.Tensor, luma: torch.Tensor, chroma: torch.Tensor,
                     subsampling: Sequence[str], mode: str = "cubic") -> torch.Tensor:
    """x (B,3,H,W) in [0,1]; luma/chroma (B,8,8) quantisation tables in natural (row-major)
    order; subsampling per sample, '420' / '422' / '444'. Any H, W (edge-replicated to MCUs)."""
    x, h, w = _pad_to(x.float(), 16)
    ycc = rgb_to_ycbcr(x.clamp(0, 1) * 255.0) - 128.0
    y = _plane(ycc[:, 0], luma, mode)
    out_c = torch.empty_like(ycc[:, 1:])
    subs = list(subsampling)
    for kind in set(subs):
        idx = torch.tensor([i for i, s in enumerate(subs) if s == kind], device=x.device)
        c = ycc[idx, 1:]
        if kind == "420":
            c = F.avg_pool2d(c, 2)
        elif kind == "422":
            c = F.avg_pool2d(c, (1, 2))
        ct = chroma[idx]
        c = torch.stack([_plane(c[:, 0], ct, mode), _plane(c[:, 1], ct, mode)], 1)
        if kind != "444":
            c = F.interpolate(c, size=ycc.shape[-2:], mode="bilinear", align_corners=False)
        out_c[idx] = c
    out = ycbcr_to_rgb(torch.cat([y.unsqueeze(1), out_c], 1) + 128.0) / 255.0
    return out[..., :h, :w].clamp(0, 1)


def _gauss_kernel(sigma: float, device) -> torch.Tensor:
    r = max(1, int(math.ceil(3 * sigma)))
    t = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    g = torch.exp(-t ** 2 / (2 * sigma ** 2))
    return g / g.sum()


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    k = _gauss_kernel(sigma, x.device)
    c, r = x.shape[1], k.numel() // 2
    x = F.pad(x, (r, r, r, r), mode="replicate")
    x = F.conv2d(x, k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return F.conv2d(x, k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)


# --------------------------------------------------------------------------- #
# Differentiable channel
# --------------------------------------------------------------------------- #
def _u(rng: random.Random, lohi) -> float:
    if isinstance(lohi, (list, tuple)):
        return rng.uniform(float(lohi[0]), float(lohi[1]))
    return float(lohi)


class DiffChannel:
    """Callable channel for training. ``profile=None`` is the generic pool.

    ``disabled`` removes components (simulator ablation): 'resize', 'tone', 'sharpen',
    'jpeg' (the image is only 8-bit quantised), 'chroma' (4:4:4 instead of the profile's
    subsampling), 'tables' (the profile's tables replaced by IJG tables of the nearest quality).
    ``upload_scales``: the stego image (network resolution) is treated as an upload of
    ``s`` times that size, so the platform's JPEG operates at the upload resolution.
    """

    def __init__(self, profile: Optional[Dict] = None, disabled: Sequence[str] = (),
                 upload_scales: Sequence[int] = (1, 2, 4), round_mode: str = "cubic", seed: int = 0):
        self.p = profile
        self.disabled = set(disabled)
        self.scales = list(upload_scales)
        self.mode = round_mode
        self.rng = random.Random(seed)

    def _get(self, key):
        if key in self.disabled:
            return None
        if self.p is None:
            return GENERIC.get(key)
        return self.p.get(key)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        s = self.rng.choice(self.scales)
        y = x
        if s > 1:
            y = F.interpolate(y, scale_factor=s, mode="bicubic", align_corners=False).clamp(0, 1)
        up = (h * s, w * s)
        rz = self._get("resize")
        if rz:
            if rz.get("max_side"):
                # platforms see real uploads; one simulated upload side is drawn per batch
                side = self.rng.choice([1024, 1600, 2048, 3000, 4000])
                ratio = min(1.0, rz["max_side"] / side)
            else:
                ratio = _u(self.rng, rz.get("ratio", [1.0, 1.0]))
            if ratio < 0.999:
                size = (max(16, int(round(up[0] * ratio))), max(16, int(round(up[1] * ratio))))
                y = F.interpolate(y, size=size, mode="bilinear", align_corners=False, antialias=True)
        tn = self._get("tone")
        if tn:
            gain = torch.tensor([_u(self.rng, g) for g in _triplet(tn.get("gain", 1.0))], device=x.device)
            gam = torch.tensor([_u(self.rng, g) for g in _triplet(tn.get("gamma", 1.0))], device=x.device)
            y = (gain.view(1, 3, 1, 1) * y.clamp(1e-4, 1).pow(gam.view(1, 3, 1, 1))).clamp(0, 1)
        sh = self._get("sharpen")
        if sh:
            a, sig = _u(self.rng, sh.get("amount", 0.0)), _u(self.rng, sh.get("sigma", 1.0))
            if a > 1e-3:
                y = (y + a * (y - gaussian_blur(y, sig))).clamp(0, 1)
        jp = self._get("jpeg")
        if jp:
            y = self._jpeg(y, jp)
        else:
            y = y + (torch.round(y.clamp(0, 1) * 255) / 255 - y).detach()
        if y.shape[-2:] != (h, w):
            y = F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False, antialias=True)
        return y.clamp(0, 1)

    def _jpeg(self, y: torch.Tensor, jp: Dict) -> torch.Tensor:
        b = y.shape[0]
        tabs = jp.get("tables") if "tables" not in self.disabled else None
        if tabs:
            picks = [self.rng.choice(tabs) for _ in range(b)]
            luma = torch.tensor([p[0] for p in picks], dtype=torch.float32, device=y.device).view(b, 8, 8)
            chroma = torch.tensor([p[1] for p in picks], dtype=torch.float32, device=y.device).view(b, 8, 8)
        else:
            qr = jp.get("quality") or [jp.get("ijg_quality", 85)] * 2
            q = torch.tensor([int(round(_u(self.rng, qr))) for _ in range(b)], device=y.device)
            luma, chroma = quality_tables(q)
        sub = jp.get("subsampling", "420")
        if "chroma" in self.disabled:
            subs = ["444"] * b
        elif isinstance(sub, (list, tuple)):
            subs = [self.rng.choice(list(sub)) for _ in range(b)]
        else:
            subs = [sub] * b
        return diff_jpeg_tables(y, luma, chroma, subs, self.mode)


def _triplet(v):
    if isinstance(v, (list, tuple)) and len(v) == 3:
        return list(v)
    return [v, v, v]


# --------------------------------------------------------------------------- #
# Non-differentiable channel (evaluation, simulator fidelity check)
# --------------------------------------------------------------------------- #
_SAMPLING = {"444": 0, "422": 1, "420": 2}


def real_channel(img: np.ndarray, profile: Dict, rng: Optional[random.Random] = None,
                 disabled: Sequence[str] = ()) -> np.ndarray:
    """img (H, W, 3) uint8 at true upload resolution -> what the platform would serve."""
    rng = rng or random.Random(0)
    off = set(disabled)
    im = Image.fromarray(img)
    if profile.get("crop") == "center_square" and "resize" not in off:
        w, h = im.size
        s = min(w, h)
        im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    rz = profile.get("resize")
    if rz and "resize" not in off:
        w, h = im.size
        if rz.get("max_side"):
            r = min(1.0, rz["max_side"] / max(w, h))
        else:
            r = _u(rng, rz.get("ratio", [1.0, 1.0]))
        if r < 0.999:
            im = im.resize((max(1, round(w * r)), max(1, round(h * r))),
                           getattr(Image, rz.get("method", "BICUBIC").upper()), reducing_gap=None)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    tn = profile.get("tone")
    if tn and "tone" not in off:
        gain = np.array([_u(rng, g) for g in _triplet(tn.get("gain", 1.0))], dtype=np.float32)
        gam = np.array([_u(rng, g) for g in _triplet(tn.get("gamma", 1.0))], dtype=np.float32)
        arr = np.clip(gain * np.clip(arr, 1e-4, 1) ** gam, 0, 1)
    sh = profile.get("sharpen")
    if sh and "sharpen" not in off:
        a, sig = _u(rng, sh.get("amount", 0.0)), _u(rng, sh.get("sigma", 1.0))
        if a > 1e-3:
            t = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)
            blur = gaussian_blur(t, sig)[0].numpy().transpose(1, 2, 0)
            arr = np.clip(arr + a * (arr - blur), 0, 1)
    out = Image.fromarray((arr * 255.0 + 0.5).astype(np.uint8))
    jp = profile.get("jpeg")
    if jp and "jpeg" not in off:
        buf = io.BytesIO()
        sub = jp.get("subsampling", "420")
        if isinstance(sub, (list, tuple)):
            sub = rng.choice(list(sub))
        if "chroma" in off:
            sub = "444"
        tabs = jp.get("tables") if "tables" not in off else None
        if tabs:
            lu, ch = rng.choice(tabs)
            out.save(buf, format="JPEG", qtables=[list(map(int, lu)), list(map(int, ch))], subsampling=_SAMPLING[sub])
        else:
            qr = jp.get("quality") or [jp.get("ijg_quality", 85)] * 2
            out.save(buf, format="JPEG", quality=int(round(_u(rng, qr))), subsampling=_SAMPLING[sub])
        buf.seek(0)
        with Image.open(buf) as j:
            return np.asarray(j.convert("RGB"), dtype=np.uint8)
    return np.asarray(out, dtype=np.uint8)


# Pillow (>= 8.3) reads ``Image.quantization`` and writes ``qtables`` in natural (row-major)
# order, the same order the profiles and the DCT code use (checked in tests/test_coverstream.py).


def ijg_quality_estimate(luma_natural: Sequence[int]) -> int:
    """IJG quality whose scaled standard luminance table is closest (L1) to the given one."""
    from transxfuse.channels.diffjpeg import _LUMA

    t = np.asarray(luma_natural, dtype=np.float64).reshape(8, 8)
    best, bq = 1e18, 75
    for q in range(1, 101):
        s = 5000.0 / q if q < 50 else 200.0 - 2.0 * q
        ref = np.clip(np.floor((_LUMA.numpy() * s + 50.0) / 100.0), 1, 255)
        d = np.abs(ref - t).sum()
        if d < best:
            best, bq = d, q
    return bq


class MixChannel:
    """One platform drawn per call (shared-adapter ablation)."""

    def __init__(self, channels: Sequence[DiffChannel], seed: int = 0):
        self.channels = list(channels)
        self.rng = random.Random(seed)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.rng.choice(self.channels)(x)
