"""Latency and compression of the CoverStream decoder (and encoder latency).

  python -m coverstream.latency <config> seed=<k>

* Encoder latency: ``embed_highres`` on a 512 x 512 cover (network at 256 px, residual upsampled),
  GPU FP32 and BF16 autocast, batch 1, median of ``reps`` timed runs after warm-up, CUDA-synchronised.
* Decoder (receiver): ``reveal`` on a 512 x 512 received image.
  - FP32 / BF16 on the GPU;
  - channel pruning: structured L1 pruning (torch-pruning DepGraph) of ``prune_ratio`` of the
    channels of the reveal U-Net and bit head, then ``finetune_steps`` of bit-loss fine-tuning
    through the generic channel to recover accuracy;
  - INT8: PyTorch FX post-training static quantisation (x86 backend) of the pruned decoder,
    calibrated on ``calib_images`` validation images; measured on the CPU (GPU INT8 needs
    TensorRT, which is outside this study's toolchain; reported as such).
  Bit accuracy of every decoder variant under JPEG 75 and every platform on ``eval.coco_images``.
"""
from __future__ import annotations

import argparse
import copy
import os
import random
import statistics
import sys
import time
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from transxfuse.data import EvalSet, read_split
from transxfuse.utils import load_config, log, push_dir, save_json

from .evaluate import _t, _u8, load_run
from .payload import random_bits
from .simulator import DiffChannel, real_channel
from .train import CENTRE, profiles_for


class Decoder(nn.Module):
    """reveal_net + bit head as one module operating at the network resolution."""

    def __init__(self, model):
        super().__init__()
        self.reveal_net = copy.deepcopy(model.txf.reveal_net)
        self.head = copy.deepcopy(model.head)

    def forward(self, x):
        return self.head(self.reveal_net(x))


def _time(fn, reps: int, cuda: bool) -> float:
    for _ in range(5):
        fn()
    ts = []
    for _ in range(reps):
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    return float(statistics.median(ts))


@torch.no_grad()
def bit_accuracy(model, dec: nn.Module, imgs: np.ndarray, chans: Dict, device, seed: int, dec_device=None) -> Dict:
    dec_device = dec_device or device
    g = torch.Generator().manual_seed(seed)
    res = {k: [] for k in chans}
    for s in range(0, len(imgs), 16):
        cov = _t(imgs[s:s + 16], device)
        b = cov.shape[0]
        bits = random_bits(b, model.n_bits, g)
        stego, _ = model.hide(cov, bits.to(device), torch.tensor([CENTRE], device=device).expand(b, 3))
        st8 = _u8(stego)
        for name, prof in chans.items():
            r = random.Random(seed + s)
            outs = np.stack([real_channel(a, prof, r) if prof else a for a in st8])
            x = _t(outs, dec_device)
            if x.shape[-1] != model.size:
                x = F.interpolate(x, size=(model.size, model.size), mode="bilinear", antialias=True)
            lg = dec(x).float().cpu()
            res[name] += ((lg > 0).float() == bits).float().mean(1).tolist()
    return {k: float(np.mean(v)) for k, v in res.items()}


def prune_decoder(dec: Decoder, ratio: float, size: int) -> Decoder:
    import torch_pruning as tp

    ex = torch.rand(1, 3, size, size)
    imp = tp.importance.MagnitudeImportance(p=1)
    ignored = [dec.head.net[-1], dec.reveal_net.decoder.out]  # keep output widths
    pr = tp.pruner.MagnitudePruner(dec, ex, importance=imp, pruning_ratio=ratio, ignored_layers=ignored)
    pr.step()
    return dec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.overrides)
    seed = int(cfg.get("seed", 0))
    run = f"{cfg['run']}-s{seed}"
    work = os.environ.get("WORK", "/workspace")
    data_dir = os.environ.get("DATA_DIR", os.path.join(work, "data"))
    out_dir = os.path.join(os.environ.get("OUT_DIR", os.path.join(work, "out")), run, "eval")
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cuda = device.type == "cuda"
    lt = cfg.get("latency", {})
    reps, hr = int(lt.get("reps", 50)), int(lt.get("size", 512))
    model, step = load_run(cfg, seed, "best", device)
    size = model.size
    res: Dict = {"run": run, "step": step, "gpu": torch.cuda.get_device_name(0) if cuda else None, "size": hr}
    cov = torch.rand(1, 3, hr, hr, device=device)
    bits = torch.randint(0, 2, (1, model.n_bits), device=device).float()
    w = torch.tensor([CENTRE], device=device)
    with torch.no_grad():
        res["enc_fp32_ms"] = _time(lambda: model.embed_highres(cov, bits, w), reps, cuda)
        if cuda:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                res["enc_bf16_ms"] = _time(lambda: model.embed_highres(cov, bits, w), reps, cuda)
        res["dec_fp32_ms"] = _time(lambda: model.reveal(cov), reps, cuda)
        if cuda:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                res["dec_bf16_ms"] = _time(lambda: model.reveal(cov), reps, cuda)

    profiles = profiles_for(cfg)
    chans = {"jpeg75": {"jpeg": {"quality": [75, 75], "subsampling": "420"}}, **profiles}
    imgs = EvalSet("coco", read_split(data_dir, "coco")[: lt.get("images", 500)], size, None,
                   os.path.join(data_dir, "cache")).images
    base = Decoder(model.cpu()).eval()
    model.to(device)
    res["params_dec_fp32"] = sum(p.numel() for p in base.parameters())
    res["acc_fp32"] = bit_accuracy(model, base.to(device), imgs, chans, device, seed)

    pruned = prune_decoder(Decoder(model.cpu()).train(), float(lt.get("prune_ratio", 0.3)), size)
    model.to(device)
    pruned = pruned.to(device)
    steps = int(lt.get("finetune_steps", 1000))
    if steps:
        files = read_split(data_dir, "train")[: 20000]
        pool = EvalSet("latency_ft", files[: lt.get("finetune_images", 4000)], size, None,
                       os.path.join(data_dir, "cache")).images
        opt = torch.optim.AdamW(pruned.parameters(), lr=1e-4)
        ch = DiffChannel(None, upload_scales=[1, 2], seed=seed)
        g = torch.Generator().manual_seed(seed + 77)
        rng = np.random.default_rng(seed)
        for it in range(steps):
            idx = rng.integers(0, len(pool), 16)
            c = _t(pool[idx], device)
            bb = random_bits(16, model.n_bits, g).to(device)
            with torch.no_grad():
                st, _ = model.hide(c, bb, w.expand(16, 3))
                x = ch(st.float())
            loss = F.binary_cross_entropy_with_logits(pruned(x).float(), bb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if (it + 1) % 200 == 0:
                log(f"[prune-ft] {it + 1}/{steps} loss {loss.item():.4f}")
    pruned.eval()
    res["params_dec_pruned"] = sum(p.numel() for p in pruned.parameters())
    res["acc_pruned"] = bit_accuracy(model, pruned, imgs, chans, device, seed)
    xin = torch.rand(1, 3, size, size, device=device)
    with torch.no_grad():
        res["dec_pruned_fp32_ms"] = _time(lambda: pruned(xin), reps, cuda)

    # INT8 (CPU, FX static PTQ)
    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx

    torch.backends.quantized.engine = "x86" if "x86" in torch.backends.quantized.supported_engines else "fbgemm"
    cpu_dec = copy.deepcopy(pruned).cpu().eval()
    ex = (torch.rand(1, 3, size, size),)
    qm = get_default_qconfig_mapping(torch.backends.quantized.engine)
    prep = prepare_fx(cpu_dec, qm, ex)
    with torch.no_grad():
        for s in range(0, min(len(imgs), int(lt.get("calib_images", 128))), 16):
            prep(_t(imgs[s:s + 16], "cpu"))
    q = convert_fx(prep)
    torch.set_num_threads(int(lt.get("cpu_threads", 8)))
    xcpu = torch.rand(1, 3, size, size)
    with torch.no_grad():
        res["dec_pruned_fp32_cpu_ms"] = _time(lambda: cpu_dec(xcpu), max(10, reps // 5), False)
        res["dec_pruned_int8_cpu_ms"] = _time(lambda: q(xcpu), max(10, reps // 5), False)
    res["acc_pruned_int8"] = bit_accuracy(model, q, imgs[: lt.get("int8_images", 200)], chans, device, seed,
                                          dec_device="cpu")
    res["cpu_threads"] = torch.get_num_threads()
    save_json(os.path.join(out_dir, "latency.json"), res)
    log(f"{run} latency {res}")
    push_dir(f"r/{run}-eval-latency", out_dir)  # keep r/<run> (training record) intact
    return 0


if __name__ == "__main__":
    sys.exit(main())
