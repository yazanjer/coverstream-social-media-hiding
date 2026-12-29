import io
import json
import os
import random

import numpy as np
import pytest
import torch
from PIL import Image

from conftest import CONFIGS, smooth_image

from coverstream import train as cs_train
from coverstream.model import CoverStream, add_lora, lora_parameters, lora_state
from coverstream.payload import PayloadCodec
from coverstream.simulator import DiffChannel, diff_jpeg_tables, ijg_quality_estimate, real_channel
from transxfuse.channels.diffjpeg import diff_jpeg, quality_tables

ROOT = os.path.dirname(CONFIGS)
PROV = os.path.join(ROOT, "calib", "platforms_provisional.json")
TINY_TXF = ["model.txf={channels: [16,32,64,128], reveal_channels: [16,32,64,128], head_dim: 16}"]
TINY = ["train.size=64", "train.batch=2", "train.workers=0", "train.warmup=2", "train.log_every=1",
        "val.every=2", "val.images=4", "val.batch=4", "lpips_pretrained=false", "model.n_bits=64",
        f"profiles={PROV}", "channel.upload_scales=[1,2]"]


def test_payload_roundtrip_and_failure():
    c = PayloadCodec(n_bits=1024, nsym=64, key=bytes(range(32)))
    bits = c.encode(b"meet at nine")
    rng = np.random.default_rng(1)
    noisy = bits.copy()
    noisy[rng.choice(1024, 20, replace=False)] ^= 1
    pt, info = c.decode(noisy)
    assert pt.rstrip(b"\0") == b"meet at nine" and info["auth_ok"]
    other = PayloadCodec(n_bits=1024, nsym=64, key=bytes(32))
    assert other.decode(bits)[0] is None  # wrong key fails closed


def test_custom_table_jpeg_matches_ijg_and_libjpeg():
    rng = np.random.default_rng(0)
    img = smooth_image(rng, 64, 64)
    x = torch.from_numpy(img.transpose(2, 0, 1)).float().unsqueeze(0) / 255
    q = torch.tensor([75])
    lu, ch = quality_tables(q)
    a = diff_jpeg_tables(x, lu, ch, ["420"], "hard")
    b = diff_jpeg(x, q, "hard")
    assert (a - b).abs().max() < 1e-4
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "JPEG", qtables=[lu[0].int().flatten().tolist(), ch[0].int().flatten().tolist()],
                              subsampling=2)
    buf.seek(0)
    lib = np.asarray(Image.open(buf).convert("RGB")).astype(np.float32) / 255
    mse = ((a[0].numpy().transpose(1, 2, 0) - lib) ** 2).mean()
    assert 10 * np.log10(1 / mse) > 36
    assert ijg_quality_estimate(lu[0].flatten().tolist()) == 75
    # Pillow reads tables back in natural order
    assert list(Image.open(buf).quantization[0]) == lu[0].int().flatten().tolist()


def test_channels_shapes_and_gradients():
    prof = json.load(open(PROV))["platforms"]
    x = torch.rand(3, 3, 64, 64, requires_grad=True)
    for name, p in prof.items():
        ch = DiffChannel(p, upload_scales=[1, 2], seed=1)
        y = ch(x)
        assert y.shape == x.shape
        y.mean().backward()
        assert torch.isfinite(x.grad).all()
        img = (np.random.default_rng(0).random((300, 400, 3)) * 255).astype(np.uint8)
        out = real_channel(img, p, random.Random(0))
        assert out.dtype == np.uint8 and out.ndim == 3
    for comp in ("resize", "tone", "sharpen", "jpeg", "chroma", "tables"):
        assert DiffChannel(None, disabled=[comp], upload_scales=[1])(x).shape == x.shape


def test_model_backbone_load_and_lora():
    m = CoverStream(n_bits=64, size=64, pareto=True,
                    txf={"channels": [16, 32, 64, 128], "reveal_channels": [16, 32, 64, 128], "head_dim": 16})
    from transxfuse.models.transxfuse import TransXFuse, TransXFuseConfig

    p1 = TransXFuse(TransXFuseConfig(n_secrets=1, channels=(16, 32, 64, 128), reveal_channels=(16, 32, 64, 128),
                                     head_dim=16))
    info = m.load_backbone(p1.state_dict())
    assert info["unexpected"] == [] and all("film" in k for k in info["missing"])
    cover, bits = torch.rand(2, 3, 64, 64), torch.randint(0, 2, (2, 64)).float()
    w = torch.full((2, 3), 1 / 3)
    stego, _ = m.hide(cover, bits, w)
    assert stego.shape == cover.shape and m.reveal(stego).shape == (2, 64)
    before = m.reveal(stego).detach()
    for p in m.parameters():
        p.requires_grad_(False)
    n = add_lora(m, r=4, alpha=4)
    assert n > 10
    ps = lora_parameters(m)
    assert all(p.requires_grad for p in ps)
    assert torch.allclose(m.reveal(stego), before, atol=1e-5)  # zero-initialised B: identity at start
    st = lora_state(m)
    assert any(k.endswith(".a") for k in st) and any(k.endswith(".a.weight") for k in st)
    assert len(st) == 2 * n
    from coverstream.model import load_adapter

    load_adapter(m, st)
    hr = m.embed_highres(torch.rand(1, 3, 256, 256), bits[:1], w[:1])
    assert hr.shape == (1, 3, 256, 256)


def test_backbone_then_adapter_training(run_env):
    ov = ["train.steps=4", "seed=0", "init.p1_weights=null"] + TINY + TINY_TXF
    assert cs_train.main([os.path.join(CONFIGS, "cs_bb.yaml"), "train.curriculum={hold: 1, ramp: 2}"] + ov) == 0
    hist = json.load(open(run_env / "out" / "cs_bb-s0" / "history.json"))
    assert [h["step"] for h in hist] == [2, 4] and "bitacc_whatsapp" in hist[-1]
    assert (run_env / "ckpt" / "cs_bb-s0" / "best.pt").exists()
    ov2 = ["train.steps=4", "seed=0"] + TINY + TINY_TXF
    assert cs_train.main([os.path.join(CONFIGS, "cs_ad_whatsapp.yaml")] + ov2) == 0
    st = torch.load(run_env / "ckpt" / "cs_ad_whatsapp-s0" / "final.pt", weights_only=False)
    assert st["stage"] == "adapter" and any(k.endswith(".a") for k in st["model"])
    assert cs_train.main([os.path.join(CONFIGS, "cs_ad_shared.yaml")] + ov2) == 0
    assert cs_train.main([os.path.join(CONFIGS, "cs_bb_fixed.yaml"), "train.curriculum={hold: 1, ramp: 2}"] + ov) == 0


def test_evaluate_modes(run_env):
    from coverstream import evaluate as cs_eval

    ov = ["train.steps=2", "seed=0", "init.p1_weights=null", "train.curriculum={hold: 1, ramp: 1}",
          "loss.det=0.1"] + TINY + TINY_TXF
    assert cs_train.main([os.path.join(CONFIGS, "cs_bb.yaml")] + ov) == 0
    ev = ["eval.coco_images=4", "eval.hr_images=2", "eval.hr_size=128", "eval.nsym=[2]", "eval.pareto_images=4",
          "detect.train_images=8", "detect.epochs=1"]
    # 64 bits = 8 bytes: too small for a GCM payload, so the codec test uses the 1024-bit model below
    with pytest.raises(ValueError):
        cs_eval.main([os.path.join(CONFIGS, "cs_bb.yaml")] + ov + ev)
    assert cs_eval.main([os.path.join(CONFIGS, "cs_bb.yaml"), "mode=pareto"] + ov + ev) == 0
    assert cs_eval.main([os.path.join(CONFIGS, "cs_bb.yaml"), "mode=detect"] + ov + ev) == 0
    out = run_env / "out" / "cs_bb-s0" / "eval"
    assert (out / "pareto.json").exists() and list(out.glob("detect_*.json"))


def test_evaluate_channels_full_payload(run_env):
    from coverstream import evaluate as cs_eval

    ov = ["train.steps=2", "seed=0", "init.p1_weights=null", "train.curriculum={hold: 1, ramp: 1}"] + TINY + TINY_TXF
    ov = [o for o in ov if not o.startswith("model.n_bits") and not o.startswith("train.size")]
    ov += ["model.n_bits=1024", "train.size=64"]
    assert cs_train.main([os.path.join(CONFIGS, "cs_bb.yaml")] + ov) == 0
    ev = ["eval.coco_images=4", "eval.hr_images=2", "eval.hr_size=128", "eval.nsym=[32,64]"]
    assert cs_eval.main([os.path.join(CONFIGS, "cs_bb.yaml")] + ov + ev) == 0
    summ = json.load(open(run_env / "out" / "cs_bb-s0" / "eval" / "summary_channels.json"))["summary"]
    assert "coco|whatsapp|rs64" in summ and "div2k_hr|jpeg75|rs32" in summ and summ["coco|fidelity"]["n"] == 4


def test_latency_prune_int8(run_env):
    from coverstream import latency

    ov = ["train.steps=2", "seed=0", "init.p1_weights=null", "train.curriculum={hold: 1, ramp: 1}"] + TINY + TINY_TXF
    assert cs_train.main([os.path.join(CONFIGS, "cs_bb.yaml")] + ov) == 0
    lt = ["latency.reps=2", "latency.size=128", "latency.images=4", "latency.finetune_steps=2",
          "latency.finetune_images=4", "latency.calib_images=4", "latency.int8_images=4", "latency.cpu_threads=2"]
    assert latency.main([os.path.join(CONFIGS, "cs_bb.yaml")] + ov + lt) == 0
    r = json.load(open(run_env / "out" / "cs_bb-s0" / "eval" / "latency.json"))
    assert r["params_dec_pruned"] < r["params_dec_fp32"] and "whatsapp" in r["acc_pruned_int8"]


def test_calibration_recovers_synthetic_platform(tmp_path):
    import subprocess
    import sys

    rng = np.random.default_rng(3)
    pairs = []
    for i in range(6):
        o = smooth_image(rng, 600, 800)
        Image.fromarray(o).save(tmp_path / f"o{i}.png")
        pairs.append([str(tmp_path / f"o{i}.png"), str(tmp_path / f"s{i}.jpg")])
        arr = np.asarray(Image.fromarray(o).resize((400, 300), Image.BICUBIC, reducing_gap=None)).astype(np.float32) / 255
        arr = np.clip(arr ** 0.9, 0, 1)
        t = torch.from_numpy(arr.transpose(2, 0, 1).copy()).unsqueeze(0)
        from coverstream.simulator import gaussian_blur

        arr = np.clip(arr + 0.5 * (arr - gaussian_blur(t, 1.0)[0].numpy().transpose(1, 2, 0)), 0, 1)
        Image.fromarray((arr * 255 + 0.5).astype(np.uint8)).save(tmp_path / f"s{i}.jpg", quality=85, subsampling=2)
    json.dump({"testplat": pairs}, open(tmp_path / "pairs.json", "w"))
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "calibrate_fodb.py"), "--pairs",
                        str(tmp_path / "pairs.json"), "--out", str(tmp_path / "cal")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    p = json.load(open(tmp_path / "cal" / "platforms.json"))["platforms"]["testplat"]
    assert p["resize"]["max_side"] == 400 and p["jpeg"]["quality"] == [85, 85]
    assert 0.85 < np.mean(p["tone"]["gamma"]) < 0.95
    assert 0.3 < np.mean(p["sharpen"]["amount"]) < 0.7
    assert p["fidelity_psnr_full"] > p["fidelity_psnr_naive"]
