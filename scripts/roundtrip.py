"""Real social-media round trips: build the upload sets, then decode what comes back.

The code never uploads anything. A person uploads each platform folder by hand, downloads the
received images, and puts them in <received>/<platform>/. File names may change on the platform:
each received file is matched to its cover by a 32 x 32 grey thumbnail and to its model by the decoded bits.

  # 1) build: per platform, N DIV2K covers (disjoint across platforms), each hidden by every model
  python scripts/roundtrip.py make --images <DIV2K HR dir> --n 200 --out <dir> \
      --model shared=cs_ad_shared@0 --model backbone=cs_bb@0
  # 2) decode after the manual round trip
  python scripts/roundtrip.py decode --set <dir> --received <dir2> --out results.json

<dir>/upload/<platform>/<platform>_<NNNN>.png   files to upload (models shuffled, names carry no model)
<dir>/manifest.json   file -> cover, model, plaintext, channel bits (hex); no key
<dir>/secret_key.hex  AES-256 key of this experiment (keep with the decoder; not for uploaders)
Covers: centre square of each DIV2K HR image resized to --size (1,024) px, as in the test protocol.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random

import numpy as np
import torch
from PIL import Image

from transxfuse.utils import load_config

from coverstream.evaluate import _t, _u8, load_run
from coverstream.payload import PayloadCodec, bits_to_bytes, bytes_to_bits
from coverstream.train import CENTRE

PLATFORMS = ["instagram", "twitter", "whatsapp", "telegram"]


def cover(path: str, size: int) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return np.asarray(im.resize((size, size), Image.BICUBIC, reducing_gap=None), dtype=np.uint8)


def model_for(spec: str, platform: str, device):
    cfg_name, seed = spec.split("@")
    cfg_name = cfg_name.replace("{platform}", platform).replace("PLAT", platform)
    cfg = load_config(f"configs/{cfg_name}.yaml", ["profiles=calib/platforms.json"])
    model, step = load_run(cfg, int(seed), "best", device)
    return model, f"{cfg['run']}-s{seed}", step


def make(a):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    files = sorted(glob.glob(os.path.join(a.images, "*.png")))
    need = a.n * len(a.platforms)
    if len(files) < need:
        raise SystemExit(f"need {need} covers, found {len(files)}")
    os.makedirs(a.out, exist_ok=True)
    key_path = os.path.join(a.out, "secret_key.hex")
    if os.path.exists(key_path):
        key = bytes.fromhex(open(key_path).read().strip())
    else:
        key = os.urandom(32)
        with open(key_path, "w") as f:
            f.write(key.hex())
        os.chmod(key_path, 0o600)
    codec = PayloadCodec(n_bits=1024, nsym=a.nsym, key=key)
    models = dict(m.split("=", 1) for m in a.model)
    rng = random.Random(a.seed)
    manifest = {"size": a.size, "nsym": a.nsym, "w": list(CENTRE), "models": {}, "files": {}}
    for pi, plat in enumerate(a.platforms):
        covers = files[pi * a.n:(pi + 1) * a.n]
        jobs = [(lab, c) for lab in models for c in covers]
        rng.shuffle(jobs)
        names = {j: f"{plat}_{i + 1:04d}.png" for i, j in enumerate(jobs)}
        od = os.path.join(a.out, "upload", plat)
        os.makedirs(od, exist_ok=True)
        for lab, spec in models.items():
            model, run, step = model_for(spec, plat, device)
            manifest["models"][f"{plat}/{lab}"] = {"spec": spec, "run": run, "step": step}
            for s in range(0, len(covers), a.batch):
                chunk = covers[s:s + a.batch]
                cov = _t(np.stack([cover(f, a.size) for f in chunk]), device)
                rows = []
                for f in chunk:
                    pt = f"CS|{plat}|{lab}|{os.path.basename(f)}".encode()[:codec.plaintext_bytes]
                    rows.append((pt, codec.encode(pt)))
                bits = torch.tensor(np.stack([r[1] for r in rows]), dtype=torch.float32, device=device)
                with torch.no_grad():
                    st = model.embed_highres(cov, bits, torch.tensor([CENTRE], device=device).expand(len(chunk), 3))
                st = st[0] if isinstance(st, tuple) else st
                for f, (pt, cw), img in zip(chunk, rows, _u8(st)):
                    name = names[(lab, f)]
                    Image.fromarray(img).save(os.path.join(od, name), optimize=False)
                    manifest["files"][f"{plat}/{name}"] = {
                        "platform": plat, "model": lab, "cover": os.path.basename(f), "plaintext": pt.decode(),
                        "bits_hex": bits_to_bytes(cw).hex()}
            print(f"[make] {plat}/{lab}: {len(covers)} images", flush=True)
            del model
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)


def _thumb(path: str) -> np.ndarray:
    im = Image.open(path).convert("L").resize((32, 32), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32).ravel()


def decode(a):
    """Each received file is assigned to the cover whose upload thumbnail is nearest (32 x 32 grey), then
    to the model (among that cover's uploads) whose expected bits it matches best; each upload is used once."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    man = json.load(open(os.path.join(a.set, "manifest.json")))
    key = bytes.fromhex(open(os.path.join(a.set, "secret_key.hex")).read().strip())
    codec = PayloadCodec(n_bits=1024, nsym=man["nsym"], key=key)
    models = {}

    def logits(plat, lab, im):
        mk = f"{plat}/{lab}"
        if mk not in models:
            models[mk] = model_for(man["models"][mk]["spec"], plat, device)[0]
        x = _t(np.asarray(im, dtype=np.uint8)[None], device)
        with torch.no_grad():
            return models[mk].reveal(x).float().cpu().numpy()[0]

    rows, taken = [], set()
    for plat in sorted({v["platform"] for v in man["files"].values()}):
        ups = sorted(k for k in man["files"] if k.startswith(plat + "/"))
        covers = sorted({man["files"][u]["cover"] for u in ups})
        cthumb = {c: _thumb(os.path.join(a.set, "upload", next(u for u in ups if man["files"][u]["cover"] == c)))
                  for c in covers}
        C = np.stack([cthumb[c] for c in covers])
        recv = sorted(f for f in glob.glob(os.path.join(a.received, plat, "*"))
                      if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
        for f in recv:
            c = covers[int(((C - _thumb(f)) ** 2).mean(1).argmin())]
            im = Image.open(f).convert("RGB")
            best = None
            for u in ups:
                info = man["files"][u]
                if info["cover"] != c or u in taken:
                    continue
                est = (logits(plat, info["model"], im) > 0).astype(np.uint8)
                truth = bytes_to_bits(bytes.fromhex(info["bits_hex"]))
                ba = float((est == truth).mean())
                if best is None or ba > best[0]:
                    best = (ba, u, est)
            if best is None:
                rows.append({"received_file": os.path.basename(f), "platform": plat, "matched": None})
                continue
            ba, u, est = best
            taken.add(u)
            info = man["files"][u]
            pt, dinfo = codec.decode(est)
            rows.append({"received_file": os.path.basename(f), "file": u, "platform": plat, "model": info["model"],
                         "received_size": list(im.size), "bitacc": ba,
                         "msg_ok": pt is not None and pt.rstrip(b"\0").decode(errors="replace") == info["plaintext"], **dinfo})
    summ = {}
    for u, info in man["files"].items():
        summ.setdefault(f"{info['platform']}|{info['model']}", {"n": 0, "received": 0, "bitacc": [], "msg_ok": 0})["n"] += 1
    for r in rows:
        if r.get("file"):
            s = summ[f"{r['platform']}|{r['model']}"]
            s["received"] += 1
            s["bitacc"].append(r["bitacc"])
            s["msg_ok"] += int(r["msg_ok"])
    for s in summ.values():
        s["bitacc"] = float(np.mean(s["bitacc"])) if s["bitacc"] else None
        s["msg_success"] = s["msg_ok"] / s["received"] if s["received"] else None
    json.dump({"summary": summ, "rows": rows}, open(a.out, "w"), indent=1)
    print(json.dumps(summ, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("make")
    m.add_argument("--images", required=True)
    m.add_argument("--n", type=int, default=200)
    m.add_argument("--size", type=int, default=1024)
    m.add_argument("--nsym", type=int, default=64)
    m.add_argument("--batch", type=int, default=8)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--platforms", nargs="+", default=PLATFORMS)
    m.add_argument("--model", action="append", required=True,
                   help="label=config@seed; PLAT (or {platform}) in config is replaced by the platform, e.g. ded=cs_ad_PLAT@0")
    m.add_argument("--out", required=True)
    d = sp.add_parser("decode")
    d.add_argument("--set", required=True)
    d.add_argument("--received", required=True)
    d.add_argument("--out", required=True)
    a = ap.parse_args()
    make(a) if a.cmd == "make" else decode(a)


if __name__ == "__main__":
    main()
