"""Evaluation of a trained CoverStream run (once per run, after training).

  python -m coverstream.evaluate <config> seed=<k> [mode=channels|pareto|detect]

channels (default): test sets COCO (first ``eval.coco_images`` of COCO val2017, 256 px, embedded
  directly) and DIV2K-HR (DIV2K valid, centre square resized to ``eval.hr_size`` px, embedded with
  ``embed_highres``); channels = 8-bit PNG, JPEG 90/75/50 (libjpeg 4:2:0) and every calibrated
  platform profile (libjpeg/Pillow). The payload is a real AES-256-GCM ciphertext with
  Reed-Solomon parity (PayloadCodec), one random plaintext per image. Per-image rows: stego PSNR,
  SSIM, LPIPS; per channel: bit accuracy and message success (authenticated plaintext recovered)
  for RS parity nsym in ``eval.nsym``.
pareto: preference grid on ``eval.pareto_images`` COCO images: stego PSNR / LPIPS and bit accuracy
  under JPEG 75 and every platform.
detect: fresh SRNet trained on (cover, stego) pairs of ``detect.train_images`` training-pool covers,
  tested on the COCO test covers; options ``detect.w`` (preference) and ``detect.payload``
  (``aes`` = ciphertext bits, ``text`` = unencrypted text bits, the +/-AES ablation).
Adapter runs load the seed-matched backbone and then the adapter weights.
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time
from typing import Dict, List

import numpy as np
import torch
from PIL import Image

from transxfuse.data import EvalSet, load_rgb, read_split
from transxfuse.metrics import LPIPSMetric, psnr, ssim
from transxfuse.utils import load_config, log, push_dir, save_json

from .model import add_lora, load_adapter
from .payload import PayloadCodec, random_bits, text_bits
from .simulator import real_channel
from .steganalysis import fresh_detector_auc
from .train import CENTRE, build_model, profiles_for

PARETO_GRID = [(1 / 3, 1 / 3, 1 / 3), (0.8, 0.1, 0.1), (0.6, 0.3, 0.1), (0.4, 0.5, 0.1), (0.2, 0.7, 0.1),
               (0.6, 0.1, 0.3), (0.4, 0.1, 0.5), (0.2, 0.2, 0.6), (0.1, 0.8, 0.1)]


def load_run(cfg: Dict, seed: int, tag: str, device):
    work = os.environ.get("WORK", "/workspace")
    ck = os.environ.get("CKPT_DIR", os.path.join(work, "ckpt"))
    run = f"{cfg['run']}-s{seed}"
    model = build_model(cfg)
    if cfg.get("stage", "backbone") == "backbone":
        st = torch.load(os.path.join(ck, run, f"{tag}.pt"), map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
    else:
        bb = cfg["init"]["backbone_run"].format(seed=seed)
        st_b = torch.load(os.path.join(ck, bb, "best.pt"), map_location="cpu", weights_only=False)
        model.load_state_dict(st_b["model"])
        add_lora(model, cfg["adapter"].get("rank", 8), cfg["adapter"].get("alpha", 8.0))
        st = torch.load(os.path.join(ck, run, f"{tag}.pt"), map_location="cpu", weights_only=False)
        load_adapter(model, st["model"])
    return model.to(device).eval(), st.get("step")


def hr_images(data_dir: str, size: int) -> np.ndarray:
    out = []
    for f in read_split(data_dir, "div2k"):
        im = load_rgb(f)
        w, h = im.size
        s = min(w, h)
        im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
        out.append(np.asarray(im.resize((size, size), Image.BICUBIC, reducing_gap=None), dtype=np.uint8))
    return np.stack(out)


def _t(a: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(a.transpose(0, 3, 1, 2).copy()).to(device).float().div_(255)


def _u8(x: torch.Tensor) -> np.ndarray:
    return (x.detach().float().clamp(0, 1).cpu().numpy().transpose(0, 2, 3, 1) * 255 + 0.5).astype(np.uint8)


def channel_set(cfg: Dict, profiles: Dict) -> Dict[str, Dict]:
    out = {"png": None}
    for q in cfg.get("eval", {}).get("jpeg", [90, 75, 50]):
        out[f"jpeg{q}"] = {"jpeg": {"quality": [q, q], "subsampling": "420"}}
    for name in profiles:
        out[name] = profiles[name]
    keep = cfg.get("eval", {}).get("channels")
    if keep:
        out = {k: v for k, v in out.items() if k in keep}
    return out


@torch.no_grad()
def run_channels(model, images: np.ndarray, setname: str, chans: Dict, device, ev: Dict, lpm, seed: int,
                 highres: bool) -> List[Dict]:
    nsyms = ev.get("nsym", [32, 64, 96])
    codecs = {n: PayloadCodec(n_bits=model.n_bits, nsym=n, key=bytes(range(32))) for n in nsyms}
    rng = np.random.default_rng(seed + 99)
    w = torch.tensor([CENTRE], device=device)
    rows: List[Dict] = []
    bs = 8 if highres else 16
    for s in range(0, len(images), bs):
        cov = _t(images[s:s + bs], device)
        b = cov.shape[0]
        # one random plaintext per image and codec; each codec gets its own embedding
        msgs = {n: [rng.bytes(c.plaintext_bytes) for _ in range(b)] for n, c in codecs.items()}
        enc = {n: np.stack([codecs[n].encode(m, nonce=rng.bytes(12)) for m in msgs[n]]) for n in nsyms}
        for n in nsyms:
            bits = torch.from_numpy(enc[n]).float().to(device)
            stego = model.embed_highres(cov, bits, w.expand(b, 3)) if highres else model.hide(cov, bits, w.expand(b, 3))[0]
            st8 = _u8(stego)
            stq = _t(st8, device)
            if n == nsyms[len(nsyms) // 2]:
                ps, ss, lp = psnr(stq, cov).tolist(), ssim(stq, cov).tolist(), lpm(stq, cov).tolist()
                linf = (stq - cov).abs().flatten(1).amax(1).mul(255).tolist()
            for cname, prof in chans.items():
                if prof is None:
                    recv = stq
                else:
                    r = random.Random(seed * 7 + s)
                    outs = [real_channel(a, prof, r) for a in st8]
                    outs = [o if o.shape[:2] == st8.shape[1:3] else
                            np.asarray(Image.fromarray(o).resize(st8.shape[1:3][::-1], Image.BICUBIC)) for o in outs]
                    recv = _t(np.stack(outs), device)
                logits = model.reveal(recv).float().cpu().numpy()
                hard = (logits > 0).astype(np.uint8)
                for i in range(b):
                    acc = float((hard[i] == enc[n][i]).mean())
                    pt, info = codecs[n].decode(hard[i])
                    ok = pt is not None and pt == msgs[n][i]
                    rows.append({"set": setname, "idx": s + i, "channel": cname, "nsym": n, "bitacc": acc,
                                 "msg_ok": bool(ok), "byte_errors": info.get("byte_errors")})
        for i in range(b):
            rows.append({"set": setname, "idx": s + i, "channel": "_fidelity", "stego_psnr": ps[i],
                         "stego_ssim": ss[i], "stego_lpips": lp[i], "stego_linf": linf[i]})
    return rows


def summarise(rows: List[Dict]) -> Dict:
    out: Dict = {}
    sets = sorted({r["set"] for r in rows})
    for st in sets:
        fid = [r for r in rows if r["set"] == st and r["channel"] == "_fidelity"]
        out[f"{st}|fidelity"] = {k: float(np.mean([r[k] for r in fid])) for k in
                                 ("stego_psnr", "stego_ssim", "stego_lpips", "stego_linf")}
        out[f"{st}|fidelity"]["n"] = len(fid)
        for ch in sorted({r["channel"] for r in rows if r["set"] == st and r["channel"] != "_fidelity"}):
            for n in sorted({r["nsym"] for r in rows if r["set"] == st and r["channel"] == ch}):
                sel = [r for r in rows if r["set"] == st and r["channel"] == ch and r["nsym"] == n]
                out[f"{st}|{ch}|rs{n}"] = {"bitacc": float(np.mean([r["bitacc"] for r in sel])),
                                           "msg_success": float(np.mean([r["msg_ok"] for r in sel])),
                                           "n": len(sel)}
    return out


@torch.no_grad()
def make_stego(model, covers: np.ndarray, device, w, payload: str, seed: int, batch: int = 32) -> np.ndarray:
    g = torch.Generator().manual_seed(seed)
    out = []
    for s in range(0, len(covers), batch):
        cov = _t(covers[s:s + batch], device)
        b = cov.shape[0]
        bits = (random_bits(b, model.n_bits, g) if payload == "aes" else text_bits(b, model.n_bits, seed + s)).to(device)
        stego, _ = model.hide(cov, bits, torch.tensor([w], device=device).expand(b, 3))
        out.append(_u8(stego))
    return np.concatenate(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args(argv)
    ov = [o for o in a.overrides if not o.startswith("mode=")]
    mode = next((o.split("=", 1)[1] for o in a.overrides if o.startswith("mode=")), "channels")
    cfg = load_config(a.config, ov)
    seed = int(cfg.get("seed", 0))
    run = f"{cfg['run']}-s{seed}"
    work = os.environ.get("WORK", "/workspace")
    data_dir = os.environ.get("DATA_DIR", os.path.join(work, "data"))
    out_dir = os.path.join(os.environ.get("OUT_DIR", os.path.join(work, "out")), run, "eval")
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ev = cfg.get("eval", {})
    size = cfg["train"]["size"]
    profiles = profiles_for(cfg)
    torch.manual_seed(seed)
    model, step = load_run(cfg, seed, ev.get("checkpoint", "best"), device)
    coco = EvalSet("coco", read_split(data_dir, "coco")[: ev.get("coco_images", 1000)], size, None,
                   os.path.join(data_dir, "cache")).images
    t0 = time.time()
    if mode == "channels":
        lpm = LPIPSMetric(device, cfg.get("lpips_pretrained", True))
        chans = channel_set(cfg, profiles)
        rows = run_channels(model, coco, "coco", chans, device, ev, lpm, seed, highres=False)
        hr = hr_images(data_dir, ev.get("hr_size", 1024))[: ev.get("hr_images", 100)]
        rows += run_channels(model, hr, "div2k_hr", chans, device, ev, lpm, seed, highres=True)
        save_json(os.path.join(out_dir, "rows_channels.json"), rows)
        summ = summarise(rows)
        save_json(os.path.join(out_dir, "summary_channels.json"), {"run": run, "step": step, "summary": summ,
                                                                   "hours": (time.time() - t0) / 3600})
        for k, v in summ.items():
            if "|rs64" in k or "fidelity" in k:
                log(f"{run} {k} {v}")
    elif mode == "pareto":
        chans = {k: v for k, v in channel_set(cfg, profiles).items() if k != "png" and k not in ("jpeg90", "jpeg50")}
        lpm = LPIPSMetric(device, cfg.get("lpips_pretrained", True))
        imgs = coco[: ev.get("pareto_images", 200)]
        res = []
        for w in PARETO_GRID:
            g = torch.Generator().manual_seed(seed + 5)
            acc = {k: [] for k in ["psnr", "lpips"] + list(chans)}
            for s in range(0, len(imgs), 16):
                cov = _t(imgs[s:s + 16], device)
                b = cov.shape[0]
                bits = random_bits(b, model.n_bits, g).to(device)
                with torch.no_grad():
                    stego, _ = model.hide(cov, bits, torch.tensor([w], device=device).expand(b, 3))
                st8 = _u8(stego)
                stq = _t(st8, device)
                acc["psnr"] += psnr(stq, cov).tolist()
                acc["lpips"] += lpm(stq, cov).tolist()
                for cname, prof in chans.items():
                    r = random.Random(seed * 7 + s)
                    outs = [real_channel(x, prof, r) for x in st8]
                    outs = [o if o.shape[:2] == st8.shape[1:3] else
                            np.asarray(Image.fromarray(o).resize(st8.shape[1:3][::-1], Image.BICUBIC)) for o in outs]
                    with torch.no_grad():
                        lg = model.reveal(_t(np.stack(outs), device))
                    acc[cname] += ((lg > 0).float() == bits).float().mean(1).tolist()
            res.append({"w": list(w), **{k: float(np.mean(v)) for k, v in acc.items()}})
            log(f"{run} pareto w={tuple(round(x, 2) for x in w)} " + " ".join(f"{k} {np.mean(v):.4f}" for k, v in acc.items()))
        save_json(os.path.join(out_dir, "pareto.json"), {"run": run, "step": step, "grid": res})
    elif mode == "detect":
        dt = cfg.get("detect", {})
        w = tuple(dt.get("w", CENTRE))
        payload = dt.get("payload", "aes")
        n_tr = int(dt.get("train_images", 4000))
        tr_files = read_split(data_dir, "train")[-n_tr:]  # last files of the pool; fixed list
        tr_cov = EvalSet("detect_train", tr_files, size, None, os.path.join(data_dir, "cache")).images
        tr_st = make_stego(model, tr_cov, device, w, payload, seed + 1)
        te_st = make_stego(model, coco, device, w, payload, seed + 2)
        res = fresh_detector_auc(tr_cov, tr_st, coco, te_st, device, epochs=int(dt.get("epochs", 20)),
                                 seed=seed, log=log)
        tag = dt.get("tag") or f"w{'-'.join(f'{x:.2f}' for x in w)}_{payload}"
        res.update({"run": run, "step": step, "w": list(w), "payload": payload, "hours": (time.time() - t0) / 3600})
        save_json(os.path.join(out_dir, f"detect_{tag}.json"), res)
        log(f"{run} detect {tag}: AUC {res['test_auc']:.4f} P_E {res['p_e']:.4f}")
    else:
        raise SystemExit(f"unknown mode {mode}")
    # own branch per evaluation mode: r/<run> holds the training record and must not be overwritten
    suffix = mode if mode != "detect" else f"detect-{tag}"
    push_dir(f"r/{run}-eval-{suffix}", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
