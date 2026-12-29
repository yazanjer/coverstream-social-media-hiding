"""Figures of the IJIES manuscript (manuscript/ijies/fig, 300 dpi PNG).

  python scripts/make_paper_figs.py <qual_dir from paper_figs.py>

fig_arch: system architecture (drawn). fig_samples / fig_qual: real DIV2K covers and real cs_bb-s0 outputs from
scripts/paper_figs.py (dataset images; kept out of git). fig_pareto: Table 4 of docs/RESULTS.md.
"""
import json, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "font.size": 8})
OUT = "manuscript/ijies/fig"
Q = sys.argv[1]


def arch():
    fig, ax = plt.subplots(figsize=(7.1, 3.3)); ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")
    def box(x, y, w, h, t, fc="#eef2f7"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3", fc=fc, ec="#33475b", lw=0.8))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=7)
    def arr(x0, y0, x1, y1, t=None):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#33475b"))
        if t: ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 1.0, t, ha="center", fontsize=6, style="italic")
    ax.text(1, 44, "(a) Sender", fontsize=8, weight="bold"); ax.text(1, 21, "(b) Receiver", fontsize=8, weight="bold")
    box(1, 34, 11, 6, "Plaintext\n(≤ 36 bytes)")
    box(15, 34, 13, 6, "AES-256-GCM\nnonce‖ct‖tag", "#fbeee6")
    box(31, 34, 12, 6, "RS(128,64)\nGF(256)", "#fbeee6")
    box(46, 34, 14, 6, "Message encoder\n1,024 bits → 256²")
    box(46, 24, 14, 6, "Cover image\n(any size)")
    box(63, 29, 17, 9, "TransXFuse hide net\n+ FiLM preference w\n+ LoRA (rank 8)", "#e8f3ea")
    box(83, 29, 15, 9, "Stego image\n(embed_highres:\nresidual upsampled)")
    arr(12.3, 37, 14.7, 37); arr(28.3, 37, 30.7, 37); arr(43.3, 37, 45.7, 37); arr(60.3, 37, 62.7, 35)
    arr(60.3, 27, 62.7, 31); arr(80.3, 33.5, 82.7, 33.5)
    box(83, 13, 15, 9, "Social platform\nresize, tone, sharpen,\nJPEG tables, 4:2:0", "#f6f1dc")
    arr(90.5, 28.7, 90.5, 22.3, "upload / download")
    box(63, 3, 17, 9, "Reveal net\n+ bit head (LoRA)\n→ 1,024 logits", "#e8f3ea")
    box(46, 3, 14, 9, "RS decode\n(≤ 32 byte\nerrors)", "#fbeee6")
    box(28, 3, 14, 9, "GCM tag check\n→ plaintext or\nreject", "#fbeee6")
    box(10, 3, 14, 9, "Message success\n(authenticated)")
    arr(83, 15, 80.3, 9); arr(62.7, 7.5, 60.3, 7.5); arr(45.7, 7.5, 42.3, 7.5); arr(27.7, 7.5, 24.3, 7.5)
    ax.text(40, 16.5, "Training only: the platform is replaced by a differentiable channel (generic pool, then FODB-calibrated profile);\n"
            "loss = λbits·BCE + λq·(100·MSE + LPIPS) + λdet·steganalyser, w ~ Dir(1, 1, 1)", fontsize=6, ha="center",
            color="#555555")
    fig.savefig(f"{OUT}/fig_arch.png", dpi=300, bbox_inches="tight"); plt.close(fig)


def samples(stats):
    ims = [0, 3, 6, 9, 12, 15]
    fig, axs = plt.subplots(2, 6, figsize=(7.1, 2.95))
    for a, i in zip(axs[0], ims):
        a.imshow(Image.open(f"{Q}/{i}_cover.png")); a.set_title(stats["files"][i], fontsize=7); a.axis("off")
    i = 12; ch = ["png", "facebook", "instagram", "telegram", "twitter", "whatsapp"]
    for a, c in zip(axs[1], ch):
        x = np.asarray(Image.open(f"{Q}/{i}_{c}.png"))[150:214, 20:84]
        a.imshow(x, interpolation="nearest"); a.axis("off")
        a.set_title({"png": "stego (PNG)", "whatsapp": "WhatsApp"}.get(c, c.capitalize()) + f"\nBA {stats['images'][i]['channels'][c]['ba'] * 100:.1f} %", fontsize=7)
    fig.tight_layout(pad=0.4, h_pad=1.2); fig.savefig(f"{OUT}/fig_samples.png", dpi=300); plt.close(fig)


def qual(stats, rows):
    fig, axs = plt.subplots(len(rows), 5, figsize=(7.1, 1.78 * len(rows)))
    for r, (i, ch) in enumerate(rows):
        s = stats["images"][i]; c = s["channels"][ch]
        cov = np.asarray(Image.open(f"{Q}/{i}_cover.png")).astype(float); st = np.asarray(Image.open(f"{Q}/{i}_stego.png")).astype(float)
        rec = Image.open(f"{Q}/{i}_{ch}.png"); err = np.load(f"{Q}/{i}_{ch}_err.npy").reshape(32, 32)
        emap = np.ones((32, 32, 3)); emap[err == 1] = [0.8, 0.1, 0.1]
        ok = c["auth_ok"]
        res = (f"decoded \"{c['decoded']}\" ({c['byte_errors']} byte errors corrected)" if ok else ("RS decoding failed: message rejected" if not c["rs_ok"] else "GCM tag failed: rejected"))
        panels = [(cov / 255, f"cover {s['file']}"), (st / 255, f"stego, PSNR {s['psnr']:.2f} dB"),
                  (np.clip(np.abs(st - cov).mean(2) * 30 / 255, 0, 1), "|stego − cover| × 30"),
                  (rec, f"after {ch.capitalize()} (sim.)"), (emap, f"{c['bit_errors']} bit errors (BA {c['ba'] * 100:.1f} %)")]
        for k, (a, (im, t)) in enumerate(zip(axs[r], panels)):
            a.imshow(im, cmap="gray" if k == 2 else None, interpolation="nearest" if k == 4 else None, vmin=0, vmax=1)
            a.set_title(t, fontsize=6.5); a.set_xticks([]); a.set_yticks([])
        axs[r][2].set_xlabel(res, fontsize=7, color="#1a6b2a" if ok else "#b00020")
    fig.tight_layout(pad=0.3); fig.savefig(f"{OUT}/fig_qual.png", dpi=300); plt.close(fig)


def pareto():
    t = open("docs/RESULTS.md").read().split("## Table 4")[1].split("## Table 5")[0]
    pts = []
    for l in t.splitlines():
        m = re.match(r"\| ([\d.]+), ([\d.]+), ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|", l)
        if m: pts.append([float(v) for v in m.groups()])
    pts = np.array(pts)
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for col, name, mk in [(5, "JPEG 75", "s"), (7, "Instagram", "o")]:
        o = np.argsort(pts[:, 3]); ax.plot(pts[o, 3], pts[o, col], mk + "-", ms=3.5, lw=0.8, label=name)
    for p in pts:
        if p[2] > 0.15 and p[0] < 0.3: continue
        ax.annotate(f"({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})", (p[3], p[7]), fontsize=5, xytext=(3, 2), textcoords="offset points")
    ax.set_xlabel("Stego PSNR (dB)"); ax.set_ylabel("Bit accuracy (%)"); ax.grid(alpha=0.3, lw=0.4); ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_pareto.png", dpi=300); plt.close(fig)


if __name__ == "__main__":
    st = json.load(open(f"{Q}/stats.json"))
    arch(); samples(st); pareto()
    # fixed choice: the two images that decode on every platform and the hardest image (lowest PNG-to-Instagram BA)
    qual(st, [(9, "instagram"), (12, "instagram"), (8, "instagram")])
