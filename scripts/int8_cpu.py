"""CPU follow-up to coverstream.latency: why the INT8 decoder failed, and a mixed-precision fix.

  WORK=... CKPT_DIR=<dir with cs_bb-s0/best.pt> PYTHONPATH=src python scripts/int8_cpu.py <div2k_dir> <out.json>

Unpruned decoder (reveal_net + bit head) of cs_bb seed 0. Test set: 8 crops per DIV2K valid image
found in <div2k_dir> (resized to 256 px), random 1,024-bit payloads, stego at w = centre.
FX static PTQ (x86 backend, default qconfig mapping), calibrated on 64 PNG stego images,
with selected sub-modules left in fp32. Bit accuracy on PNG, JPEG75 and every calibrated platform;
CPU latency at batch 1 (median of 10 after 3 warm-up runs).
"""
import copy, glob, json, random, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.ao.quantization import get_default_qconfig_mapping
from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
from transxfuse.utils import load_config
from coverstream.evaluate import _t, _u8, load_run
from coverstream.latency import Decoder
from coverstream.payload import random_bits
from coverstream.simulator import real_channel
from coverstream.train import CENTRE, profiles_for

VARIANTS = {"fp32": None, "int8_all": [], "int8_fp32_decoder": ["reveal_net.decoder"],
            "int8_fp32_encoder": ["reveal_net.enc"], "int8_fp32_reveal_net": ["reveal_net"]}


def main(div2k, out):
    torch.manual_seed(0)
    cfg = load_config("configs/cs_bb.yaml", ["profiles=calib/platforms.json"])
    model, step = load_run(cfg, 0, "best", "cpu")
    S = model.size
    imgs = []
    for f in sorted(glob.glob(f"{div2k}/*.png")):
        im = Image.open(f).convert("RGB"); w, h = im.size; s = min(w // 4, h // 2)
        for i in range(4):
            for j in range(2):
                imgs.append(np.asarray(im.crop((i * w // 4, j * h // 2, i * w // 4 + s, j * h // 2 + s)).resize((S, S), Image.BICUBIC)))
    imgs = np.stack(imgs)
    g = torch.Generator().manual_seed(0)
    bits = random_bits(len(imgs), model.n_bits, g)
    st8 = []
    with torch.no_grad():
        for k in range(0, len(imgs), 8):
            stego, _ = model.hide(_t(imgs[k:k + 8], "cpu"), bits[k:k + 8], torch.tensor([CENTRE]).expand(len(imgs[k:k + 8]), 3))
            st8.append(_u8(stego))
    st8 = np.concatenate(st8)
    chans = {"png": None, "jpeg75": {"jpeg": {"quality": [75, 75], "subsampling": "420"}}, **profiles_for(cfg)}
    xin = {}
    for name, prof in chans.items():
        r = random.Random(0)
        x = _t(np.stack([real_channel(a, prof, r) if prof else a for a in st8]), "cpu")
        xin[name] = F.interpolate(x, size=(S, S), mode="bilinear", antialias=True) if x.shape[-1] != S else x
    dec = Decoder(model).eval()
    torch.backends.quantized.engine = "x86"
    torch.set_num_threads(4)
    res = {"run": "cs_bb-s0", "step": step, "n_images": len(imgs), "cpu_threads": torch.get_num_threads(), "variants": {}}
    for tag, skip in VARIANTS.items():
        if skip is None:
            d = dec
        else:
            qm = get_default_qconfig_mapping("x86")
            for m in skip:
                qm = qm.set_module_name(m, None)
            p = prepare_fx(copy.deepcopy(dec), qm, (xin["png"][:1],))
            with torch.no_grad():
                for k in range(0, 64, 16):
                    p(xin["png"][k:k + 16])
            d = convert_fx(p)
        acc = {}
        with torch.no_grad():
            for name, x in xin.items():
                lg = torch.cat([d(x[k:k + 16]).float() for k in range(0, len(x), 16)])
                acc[name] = float(((lg > 0).float() == bits).float().mean())
            x1 = xin["png"][:1]
            for _ in range(3):
                d(x1)
            ts = []
            for _ in range(10):
                t = time.perf_counter(); d(x1); ts.append((time.perf_counter() - t) * 1000)
        res["variants"][tag] = {"fp32_modules": skip, "bitacc": acc, "cpu_ms": float(np.median(ts))}
        print(tag, json.dumps(res["variants"][tag]), flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
