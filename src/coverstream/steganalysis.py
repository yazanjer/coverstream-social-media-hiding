"""Steganalysers.

* ``LightSteganalyser``: small CNN with a fixed high-pass (SRM-style) front end, trained jointly
  with the hiding network as the detectability term of the Pareto objective.
* ``SRNet``: Boroumand, Chen and Fridrich (2019), IEEE TIFS 14(5):1181-1193, layer plan
  T1 x2, T2 x5, T3 x4, T4 x1, adapted to RGB input. Used only after training, trained from
  scratch on the final stego images of each evaluated configuration (fresh-detector test).

``fresh_detector_auc`` trains SRNet on (cover, stego) pairs of a training pool and reports
the test AUC on disjoint test covers, with a validation split for early stopping.
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _srm_kernels() -> torch.Tensor:
    k1 = torch.tensor([[0, 0, 0, 0, 0], [0, -1, 2, -1, 0], [0, 2, -4, 2, 0], [0, -1, 2, -1, 0], [0, 0, 0, 0, 0]]) / 4
    k2 = torch.tensor([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2], [2, -6, 8, -6, 2],
                       [-1, 2, -2, 2, -1]]) / 12
    k3 = torch.tensor([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 1, -2, 1, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]) / 2
    return torch.stack([k1, k2, k3]).float()


class LightSteganalyser(nn.Module):
    def __init__(self, ch: int = 32):
        super().__init__()
        k = _srm_kernels()  # (3, 5, 5) applied to each colour channel -> 9 maps
        self.register_buffer("hp", k.repeat(3, 1, 1).unsqueeze(1))
        self.net = nn.Sequential(
            nn.Conv2d(9, ch, 3, 1, 1), nn.BatchNorm2d(ch), nn.ReLU(),
            nn.Conv2d(ch, ch, 3, 2, 1), nn.BatchNorm2d(ch), nn.ReLU(),
            nn.Conv2d(ch, 2 * ch, 3, 2, 1), nn.BatchNorm2d(2 * ch), nn.ReLU(),
            nn.Conv2d(2 * ch, 4 * ch, 3, 2, 1), nn.BatchNorm2d(4 * ch), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4 * ch, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = F.conv2d(x.float() * 255.0, self.hp, padding=2, groups=3)
        return self.net(r.clamp(-3, 3))


class _T1(nn.Sequential):
    def __init__(self, cin, c):
        super().__init__(nn.Conv2d(cin, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU())


class _T2(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.b = nn.Sequential(_T1(c, c), nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return x + self.b(x)


class _T3(nn.Module):
    def __init__(self, cin, c):
        super().__init__()
        self.b = nn.Sequential(_T1(cin, c), nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c),
                               nn.AvgPool2d(3, 2, 1))
        self.s = nn.Sequential(nn.Conv2d(cin, c, 1, 2, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return self.b(x) + self.s(x)


class SRNet(nn.Module):
    def __init__(self, cin: int = 3):
        super().__init__()
        self.f = nn.Sequential(
            _T1(cin, 64), _T1(64, 16),
            *[_T2(16) for _ in range(5)],
            _T3(16, 16), _T3(16, 64), _T3(64, 128), _T3(128, 256),
            nn.Conv2d(256, 512, 3, 1, 1, bias=False), nn.BatchNorm2d(512), nn.ReLU(),
            nn.Conv2d(512, 512, 3, 1, 1, bias=False), nn.BatchNorm2d(512),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.fc = nn.Linear(512, 1)

    def forward(self, x):
        return self.fc(self.f(x.float() * 2 - 1))


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann-Whitney AUC with tie correction."""
    from scipy.stats import rankdata

    r = rankdata(scores)
    pos = labels == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fresh_detector_auc(train_cover: np.ndarray, train_stego: np.ndarray, test_cover: np.ndarray,
                       test_stego: np.ndarray, device, epochs: int = 20, batch: int = 32, lr: float = 1e-3,
                       seed: int = 0, val_frac: float = 0.1, log=print) -> Dict[str, float]:
    """uint8 arrays (N, H, W, 3). Pairs are kept together in mini-batches (cover and its stego),
    the standard practice for steganalyser training. Returns test AUC at the best-validation epoch,
    the detection accuracy P_E-style error and the curve."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    n = len(train_cover)
    perm = torch.randperm(n, generator=g).numpy()
    nv = max(1, int(val_frac * n))
    vi, ti = perm[:nv], perm[nv:]
    net = SRNet().to(device)
    opt = torch.optim.Adamax(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)

    def t(a):
        return torch.from_numpy(a.transpose(0, 3, 1, 2).copy()).to(device).float().div_(255)

    @torch.no_grad()
    def scores(cov, ste):
        net.eval()
        out = []
        for arr in (cov, ste):
            s = []
            for i in range(0, len(arr), 64):
                s.append(net(t(arr[i:i + 64])).flatten().float().cpu())
            out.append(torch.cat(s).numpy())
        net.train()
        return np.concatenate(out), np.concatenate([np.zeros(len(cov)), np.ones(len(ste))])

    best, best_state, curve = -1.0, None, []
    half = max(1, min(batch // 2, len(ti)))
    loss = torch.zeros(())
    for ep in range(epochs):
        order = ti[torch.randperm(len(ti), generator=g).numpy()]
        for i in range(0, len(order) - half + 1, half):
            idx = order[i:i + half]
            x = torch.cat([t(train_cover[idx]), t(train_stego[idx])])
            if torch.rand(1, generator=g).item() < 0.5:
                x = x.flip(-1)
            k = int(torch.randint(0, 4, (1,), generator=g))
            x = torch.rot90(x, k, (-2, -1))
            y = torch.cat([torch.zeros(len(idx)), torch.ones(len(idx))]).to(device)
            loss = F.binary_cross_entropy_with_logits(net(x).flatten(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        s, l = scores(train_cover[vi], train_stego[vi])
        va = auc(s, l)
        curve.append({"epoch": ep + 1, "val_auc": va, "loss": float(loss.item())})
        log(f"[srnet] epoch {ep + 1}/{epochs} val AUC {va:.4f}")
        if va > best:
            best, best_state = va, {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    s, l = scores(test_cover, test_stego)
    a = auc(s, l)
    pe = 0.5 * min(((s[l == 0] > th).mean() + (s[l == 1] <= th).mean()) for th in np.unique(s))
    return {"test_auc": a, "test_auc_sym": max(a, 1 - a), "p_e": float(pe), "val_auc_best": best, "curve": curve,
            "n_train_pairs": int(len(ti)), "n_test_pairs": int(len(test_cover))}
