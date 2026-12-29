"""Training for CoverStream (two stages).

stage: backbone  TransXFuse (paper-1 weights, seed-matched) + message encoder + bit head (+ Pareto
                 FiLM head) trained end-to-end through the generic channel pool.
stage: adapter   backbone frozen; one LoRA adapter trained through one platform's calibrated
                 differentiable channel.

Objective per sample b with preference w_b = (alpha, beta, gamma) (Dirichlet(1,1,1) when
``pareto.sample`` is true, fixed otherwise), scaled by 3 so the fixed centre point gives the
plain weights:
    L_b = 3 * [ alpha * lam_bits * BCE_b + beta * lam_q * Q_b + gamma * lam_det * DET_b ]
    BCE_b : bit cross-entropy, mean of the clean (8-bit) path and the channel path
    Q_b   : MSE(stego, cover) * mse_scale + LPIPS(stego, cover)
    DET_b : softplus(-D(stego)) -- non-saturating loss against a jointly trained light
            steganalyser D (D sees cover = 0, stego = 1); off until the curriculum ends.
Curriculum (as paper 1): ``hold`` steps on the float stego without channel, then the channel
path is switched on with probability rising linearly over ``ramp`` steps.

Checkpoint rule (pre-registered): validation every ``val.every`` steps at w = centre;
    S = 100 * mean bit accuracy over the validation channels + 0.5 * min(stego PSNR, 40)
Highest S -> best.pt; final.pt always kept. Kill rules as paper 1 (non-finite loss,
20 consecutive non-finite gradient norms, patience).

Usage: python -m coverstream.train configs/cs_bb.yaml [seed=1] [train.steps=200]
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
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from transxfuse.data import EvalSet, RandomCropDataset, read_split
from transxfuse.metrics import psnr
from transxfuse.train import EpochBatchSampler, lr_at
from transxfuse.utils import (atomic_torch_save, config_hash, env_info, load_config, log, push_dir,
                              save_json, seed_everything)

from .model import CoverStream, add_lora, lora_parameters, lora_state
from .payload import random_bits
from .simulator import DiffChannel, MixChannel, load_profiles, real_channel
from .steganalysis import LightSteganalyser

CENTRE = (1 / 3, 1 / 3, 1 / 3)


def build_model(cfg: Dict) -> CoverStream:
    m = cfg["model"]
    return CoverStream(n_bits=m.get("n_bits", 1024), size=cfg["train"]["size"], pareto=m.get("pareto", True),
                       txf=m.get("txf"), residual_bound=m.get("residual_bound", 0.0))


def profiles_for(cfg: Dict) -> Dict[str, Dict]:
    path = cfg.get("profiles") or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))), "calib", "platforms.json")
    return load_profiles(path)


def val_channels(cfg: Dict, profiles: Dict[str, Dict]):
    """Name -> uint8 batch function for validation (libjpeg / Pillow, non-differentiable)."""
    out = {}
    for name in cfg["val"].get("channels", []):
        if name.startswith("jpeg"):
            q = int(name[4:])
            prof = {"jpeg": {"quality": [q, q], "subsampling": "420"}}
        else:
            prof = profiles[name]
        out[name] = prof
    return out


def apply_real(x: torch.Tensor, prof: Dict, seed: int) -> torch.Tensor:
    rng = random.Random(seed)
    arr = (x.detach().float().clamp(0, 1).cpu().numpy().transpose(0, 2, 3, 1) * 255 + 0.5).astype(np.uint8)
    outs = []
    for a in arr:
        y = real_channel(a, prof, rng)
        if y.shape[:2] != a.shape[:2]:
            from PIL import Image

            y = np.asarray(Image.fromarray(y).resize((a.shape[1], a.shape[0]), Image.BICUBIC), dtype=np.uint8)
        outs.append(y)
    t = torch.from_numpy(np.stack(outs).transpose(0, 3, 1, 2).copy()).float().div_(255)
    return t.to(x.device)


@torch.no_grad()
def validate(model: CoverStream, images: np.ndarray, chans: Dict[str, Dict], device, n_bits: int,
             batch: int = 16) -> Dict[str, float]:
    model.eval()
    g = torch.Generator().manual_seed(4321)
    acc: Dict[str, List[float]] = {k: [] for k in ["stego_psnr", "bitacc_png"] + [f"bitacc_{c}" for c in chans]}
    w = torch.tensor([CENTRE], device=device)
    for s in range(0, len(images), batch):
        cov = torch.from_numpy(images[s:s + batch].transpose(0, 3, 1, 2).copy()).to(device).float().div_(255)
        bits = random_bits(cov.shape[0], n_bits, g).to(device)
        stego, _ = model.hide(cov, bits, w.expand(cov.shape[0], 3))
        stego = stego.float()
        acc["stego_psnr"] += psnr(stego, cov).tolist()
        q8 = torch.round(stego.clamp(0, 1) * 255) / 255
        acc["bitacc_png"] += ((model.reveal(q8) > 0).float() == bits).float().mean(1).tolist()
        for name, prof in chans.items():
            y = apply_real(stego, prof, seed=s)
            acc[f"bitacc_{name}"] += ((model.reveal(y) > 0).float() == bits).float().mean(1).tolist()
    model.train()
    return {k: float(np.mean(v)) for k, v in acc.items()}


def score(vm: Dict[str, float], chans) -> float:
    ch = [vm[f"bitacc_{c}"] for c in chans] or [vm["bitacc_png"]]
    return 100.0 * float(np.mean(ch)) + 0.5 * min(vm["stego_psnr"], 40.0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    seed = int(cfg.get("seed", 0))
    run = f"{cfg.get('run') or os.path.splitext(os.path.basename(args.config))[0]}-s{seed}"
    work = os.environ.get("WORK", "/workspace")
    data_dir = os.environ.get("DATA_DIR", os.path.join(work, "data"))
    out_dir = os.path.join(os.environ.get("OUT_DIR", os.path.join(work, "out")), run)
    ckpt_dir = os.path.join(os.environ.get("CKPT_DIR", os.path.join(work, "ckpt")), run)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    seed_everything(seed, cfg.get("deterministic", False), cfg.get("cudnn_benchmark", True))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t, v, stage = cfg["train"], cfg["val"], cfg.get("stage", "backbone")
    n_bits = cfg["model"].get("n_bits", 1024)
    chash = config_hash(cfg)
    profiles = profiles_for(cfg)

    model = build_model(cfg).to(device)
    init_info: Dict = {}
    if stage == "backbone":
        p1 = cfg.get("init", {}).get("p1_weights")
        if p1:
            path = p1.format(seed=seed, ckpt=os.environ.get("CKPT_DIR", os.path.join(work, "ckpt")))
            st = torch.load(path, map_location="cpu", weights_only=False)
            init_info = model.load_backbone(st["model"])
            init_info["from"] = path
            log(f"backbone init from {path}: missing {len(init_info['missing'])}, "
                f"unexpected {len(init_info['unexpected'])}")
        params = [p for p in model.parameters()]
    else:
        src = cfg["init"]["backbone_run"].format(seed=seed)
        path = os.path.join(os.environ.get("CKPT_DIR", os.path.join(work, "ckpt")), src, "best.pt")
        st = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        init_info = {"from": path, "backbone_step": st.get("step")}
        for p in model.parameters():
            p.requires_grad_(False)
        n_wrapped = add_lora(model, cfg["adapter"].get("rank", 8), cfg["adapter"].get("alpha", 8.0))
        model = model.to(device)
        params = lora_parameters(model)
        for p in params:
            p.requires_grad_(True)
        init_info["lora_layers"] = n_wrapped
    n_train = sum(p.numel() for p in params)

    import lpips

    lp = lpips.LPIPS(net="alex", pretrained=cfg.get("lpips_pretrained", True),
                     pnet_rand=not cfg.get("lpips_pretrained", True), verbose=False).to(device).eval()
    for p in lp.parameters():
        p.requires_grad_(False)
    lw = cfg["loss"]
    use_det = lw.get("det", 0.0) > 0
    disc = LightSteganalyser().to(device) if use_det else None
    opt_d = torch.optim.AdamW(disc.parameters(), lr=cfg.get("disc_lr", 1e-4), weight_decay=1e-4) if use_det else None
    opt = torch.optim.AdamW(params, lr=t["lr"], betas=tuple(t.get("betas", (0.9, 0.999))),
                            weight_decay=t.get("weight_decay", 1e-4))

    chan_cfg = cfg.get("channel", {})
    plat = chan_cfg.get("platform", "generic")
    kw = dict(disabled=chan_cfg.get("disabled", []), upload_scales=chan_cfg.get("upload_scales", [1, 2, 4]))
    if isinstance(plat, (list, tuple)):
        channel = MixChannel([DiffChannel(profiles[p], seed=seed * 13 + i, **kw) for i, p in enumerate(plat)],
                             seed=seed * 17 + 2)
    else:
        channel = DiffChannel(None if plat == "generic" else profiles[plat], seed=seed * 13 + 1, **kw)
    vchans = val_channels(cfg, profiles)

    start, best, since, history, resume_rng = 0, -1e9, 0, [], None
    last, final = os.path.join(ckpt_dir, "last.pt"), os.path.join(ckpt_dir, "final.pt")
    if os.path.exists(final) and torch.load(final, map_location="cpu", weights_only=False).get("config_hash") == chash:
        log(f"{run} already complete")
        return 0
    if os.path.exists(last):
        st = torch.load(last, map_location=device, weights_only=False)
        if st.get("config_hash") != chash:
            log(f"refusing to resume {run}: config hash differs")
            return 2
        model.load_state_dict(st["model"], strict=False)
        opt.load_state_dict(st["opt"])
        if use_det and st.get("disc"):
            disc.load_state_dict(st["disc"])
            opt_d.load_state_dict(st["opt_d"])
        start, best, since, history = st["step"], st["best"], st["since_best"], st["history"]
        resume_rng = st["torch_rng"]
        log(f"resumed {run} at step {start}")

    files = read_split(data_dir, "train")
    if t.get("train_images"):
        files = files[: int(t["train_images"])]
    ds = RandomCropDataset(files, t["size"], seed)
    workers = t.get("workers", 8)
    loader = DataLoader(ds, batch_sampler=EpochBatchSampler(len(ds), t["batch"], seed, start), num_workers=workers,
                        pin_memory=device.type == "cuda", persistent_workers=workers > 0,
                        prefetch_factor=4 if workers > 0 else None, generator=torch.Generator().manual_seed(seed))
    vset = EvalSet("val", read_split(data_dir, "val"), t["size"], None, os.path.join(data_dir, "cache"))
    vimg = vset.images[: v.get("images", 256)]
    bgen = torch.Generator().manual_seed(seed * 101 + 3)
    wgen = np.random.default_rng(seed * 977 + 5)
    amp = device.type == "cuda" and cfg.get("precision", "bf16") == "bf16"
    meta = {"run": run, "stage": stage, "config": cfg, "config_hash": chash, "env": env_info(),
            "trainable_params": n_train, "total_params": sum(p.numel() for p in model.parameters()),
            "init": init_info, "train_images": len(files), "val_images": len(vimg)}
    save_json(os.path.join(out_dir, "meta.json"), meta)
    log(f"{run}: stage {stage}, {n_train / 1e6:.3f} M trainable of {meta['total_params'] / 1e6:.2f} M")

    if resume_rng is not None:
        torch.random.set_rng_state(resume_rng.to("cpu", torch.uint8))
    it = iter(loader)
    hold, ramp = int(t.get("curriculum", {}).get("hold", 0)), int(t.get("curriculum", {}).get("ramp", 0))
    status, bad_gn, t0, s0 = "running", 0, time.time(), start
    step = start
    model.train()
    while step < t["steps"]:
        for gp in opt.param_groups:
            gp["lr"] = lr_at(step, t)
        cover = next(it).to(device, non_blocking=True).float().div_(255)
        b = cover.shape[0]
        bits = random_bits(b, n_bits, bgen).to(device)
        if cfg.get("pareto", {}).get("sample", False):
            w = torch.from_numpy(wgen.dirichlet([1.0, 1.0, 1.0], size=b)).float().to(device)
        else:
            w = torch.tensor([cfg.get("pareto", {}).get("fixed", CENTRE)], device=device).expand(b, 3)
        a = 0.0 if step < hold else (min(1.0, (step - hold + 1) / ramp) if ramp > 0 else 1.0)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            stego, _ = model.hide(cover, bits, w)
        stego = stego.float()
        q8 = stego + (torch.round(stego.clamp(0, 1) * 255) / 255 - stego).detach()
        if a == 0.0:
            inputs = [stego]
        else:
            use = torch.rand(b, generator=bgen).to(device) < a
            ch = channel(stego)
            inputs = [q8, torch.where(use.view(-1, 1, 1, 1), ch, q8)]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            logits = model.reveal(torch.cat(inputs, 0)).float()
        bce = torch.stack([F.binary_cross_entropy_with_logits(lg, bits, reduction="none").mean(1)
                           for lg in logits.chunk(len(inputs))]).mean(0)
        mse = (stego - cover).pow(2).flatten(1).mean(1)
        lpv = lp(stego * 2 - 1, cover * 2 - 1).flatten()
        qual = mse * lw.get("mse_scale", 100.0) + lw.get("lpips", 1.0) * lpv
        det_on = use_det and step >= hold + ramp
        if det_on:
            det = F.softplus(-disc(stego)).flatten()
        else:
            det = torch.zeros_like(mse)
        per = 3 * (w[:, 0] * lw.get("bits", 1.0) * bce + w[:, 1] * lw.get("quality", 1.0) * qual
                   + w[:, 2] * lw.get("det", 0.0) * det)
        loss = per.mean()
        if not torch.isfinite(loss):
            status = "killed_nan"
            log(f"{run}: non-finite loss at step {step}")
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, t.get("clip", 1.0))
        bad_gn = bad_gn + 1 if not torch.isfinite(gn) else 0
        if bad_gn >= 20:
            status = "killed_diverged"
            break
        opt.step()
        if det_on:  # steganalyser step: cover -> 0, stego -> 1
            opt_d.zero_grad(set_to_none=True)
            d_in = torch.cat([cover, stego.detach()], 0)
            lab = torch.cat([torch.zeros(b), torch.ones(b)]).to(device)
            ld = F.binary_cross_entropy_with_logits(disc(d_in).flatten(), lab)
            ld.backward()
            opt_d.step()
        step += 1
        if step % t.get("log_every", 100) == 0:
            rate = (step - s0) / max(1e-6, time.time() - t0)
            log(f"{run} step {step}/{t['steps']} loss {loss.item():.4f} bce {bce.mean().item():.4f} "
                f"mse {mse.mean().item():.2e} lpips {lpv.mean().item():.4f} gn {float(gn):.2f} {rate:.2f} it/s"
                + (f" mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if device.type == "cuda" else ""))
        if step % v["every"] == 0 or step == t["steps"]:
            vm = validate(model, vimg, vchans, device, n_bits, v.get("batch", 16))
            sc = score(vm, vchans)
            improved = sc > best
            state = lora_state(model) if stage == "adapter" else model.state_dict()
            if improved:
                best, since = sc, 0
                atomic_torch_save(os.path.join(ckpt_dir, "best.pt"), {"model": state, "step": step, "score": sc,
                                                                      "config_hash": chash, "stage": stage})
            else:
                since += 1
            history.append({"step": step, "time": time.time(), "score": sc, "best": best, "improved": improved,
                            "lr": opt.param_groups[0]["lr"], "loss": float(loss.item()),
                            "bce": float(bce.mean().item()), **vm})
            atomic_torch_save(last, {"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                                     "best": best, "since_best": since, "history": history,
                                     "disc": disc.state_dict() if use_det else None,
                                     "opt_d": opt_d.state_dict() if use_det else None,
                                     "torch_rng": torch.random.get_rng_state(), "config_hash": chash})
            save_json(os.path.join(out_dir, "history.json"), history)
            rate = (step - s0) / max(1e-6, time.time() - t0)
            save_json(os.path.join(out_dir, "status.json"), {
                "run": run, "status": status, "step": step, "steps": t["steps"], "it_per_s": rate,
                "eta_h": (t["steps"] - step) / max(rate, 1e-6) / 3600, "val": vm, "score": sc, "best": best,
                "max_mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else None,
                "time": time.time()})
            log(f"{run} VAL {step}: " + " ".join(f"{k} {val:.4f}" for k, val in vm.items()) + f" S {sc:.3f}")
            push_dir(f"r/{run}", out_dir)
            if since >= v.get("patience_evals", 10 ** 9):
                status = "stopped_patience"
                break
    if status == "running":
        status = "finished"
    state = lora_state(model) if stage == "adapter" else model.state_dict()
    atomic_torch_save(final, {"model": state, "step": step, "config_hash": chash, "status": status, "stage": stage})
    if not os.path.exists(os.path.join(ckpt_dir, "best.pt")):
        atomic_torch_save(os.path.join(ckpt_dir, "best.pt"), {"model": state, "step": step, "score": None,
                                                              "config_hash": chash, "stage": stage})
    save_json(os.path.join(out_dir, "status.json"), {"run": run, "status": status, "step": step, "steps": t["steps"],
                                                     "best": best, "time": time.time(),
                })
    push_dir(f"r/{run}", out_dir)
    return 3 if status.startswith("killed") else 0


if __name__ == "__main__":
    sys.exit(main())
