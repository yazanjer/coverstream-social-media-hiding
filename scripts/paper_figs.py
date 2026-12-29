"""Qualitative figures for the CoverStream manuscript (real model outputs, cs_bb seed 0, best checkpoint).

  WORK=... CKPT_DIR=<dir with cs_bb-s0/best.pt> PYTHONPATH=src python scripts/paper_figs.py <div2k_valid_dir> <out_dir>

Covers: the DIV2K validation images found in <div2k_valid_dir>, centre-cropped and resized to 256 px (not selected
on outcome). Each carries a real payload: the UTF-8 text "CoverStream sample <i>" encrypted with AES-256-GCM
(fixed demo key) and protected by RS(128,64). Stego at w = centre, then passed through the lossless PNG channel,
JPEG 50 and every calibrated platform profile (Pillow/libjpeg, seed 0). Writes per-image tiles and stats.json.
"""
import glob, json, os, random, sys
import numpy as np
import torch
from PIL import Image
from transxfuse.utils import load_config
from coverstream.evaluate import _t, _u8, load_run
from coverstream.payload import PayloadCodec
from coverstream.simulator import real_channel
from coverstream.train import CENTRE, profiles_for


def psnr(a, b):
    m = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float(10 * np.log10(255 ** 2 / m))


def main(div2k, out):
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(0)
    cfg = load_config("configs/cs_bb.yaml", ["profiles=calib/platforms.json"])
    model, step = load_run(cfg, 0, "best", "cpu")
    S = model.size
    files = sorted(glob.glob(f"{div2k}/*.png"))
    covers = []
    for f in files:
        im = Image.open(f).convert("RGB"); w, h = im.size; s = min(w, h)
        im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
        covers.append(np.asarray(im.resize((S, S), Image.BICUBIC)))
    covers = np.stack(covers)
    codec = PayloadCodec(1024, 64, key=bytes(range(32)))
    msgs = [f"CoverStream sample {i}".encode() for i in range(len(covers))]
    bits = torch.tensor(np.stack([codec.encode(m, nonce=bytes(12 - len(str(i))) + str(i).encode()) for i, m in enumerate(msgs)])).float()
    with torch.no_grad():
        st = np.concatenate([_u8(model.hide(_t(covers[k:k + 8], "cpu"), bits[k:k + 8],
                                            torch.tensor([CENTRE]).expand(len(covers[k:k + 8]), 3))[0])
                             for k in range(0, len(covers), 8)])
    chans = {"png": None, "jpeg50": {"jpeg": {"quality": [50, 50], "subsampling": "420"}}, **profiles_for(cfg)}
    stats = {"run": "cs_bb-s0", "step": step, "files": [os.path.basename(f) for f in files], "images": []}
    for i in range(len(covers)):
        Image.fromarray(covers[i]).save(f"{out}/{i}_cover.png"); Image.fromarray(st[i]).save(f"{out}/{i}_stego.png")
        rec = {"file": os.path.basename(files[i]), "psnr": psnr(covers[i], st[i]), "channels": {}}
        for name, prof in chans.items():
            x = real_channel(st[i], prof, random.Random(0)) if prof else st[i]
            Image.fromarray(x).save(f"{out}/{i}_{name}.png")
            with torch.no_grad():
                lg = model.reveal(_t(x[None], "cpu"))[0]
            b = (lg > 0).float().numpy()
            err = (b != bits[i].numpy()).astype(np.uint8)
            np.save(f"{out}/{i}_{name}_err.npy", err)
            pt, info = codec.decode(b)
            rec["channels"][name] = {"ba": float(1 - err.mean()), "bit_errors": int(err.sum()), "shape": list(x.shape),
                                     "decoded": pt.rstrip(b"\0").decode() if pt else None, **info}
        stats["images"].append(rec)
    json.dump(stats, open(f"{out}/stats.json", "w"), indent=1)
    for r in stats["images"]:
        print(r["file"], round(r["psnr"], 2), {k: (round(v["ba"], 4), v["rs_ok"], v["auth_ok"]) for k, v in r["channels"].items()})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
