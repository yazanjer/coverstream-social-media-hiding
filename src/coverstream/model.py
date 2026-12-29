"""CoverStream model: bit payload on the TransXFuse hiding network.

    bits (B, L) --MessageEncoder--> message image m (B, 3, H, W)
    stego = TransXFuse.hide(cover, m)                 (cover + bounded residual)
    channel(stego) --TransXFuse.reveal--> m_hat --BitHead--> bit logits (B, L)

* ``MessageEncoder``: bits laid out on a sqrt(L) x sqrt(L) grid, convolved and upsampled to
  the cover resolution (spatial redundancy, survives resizing).
* ``BitHead``: strided convolutions from the revealed message image back to the grid.
* Pareto head: a preference vector w = (alpha, beta, gamma) on the simplex is mapped by an
  MLP to per-stage FiLM parameters applied after every gated injection of the hiding net,
  so one network covers the payload / quality / detectability trade-off.
* Adapters: LoRA (rank r) on every Linear and Conv2d of the hiding and reveal networks and
  of the bit head, one set per platform; the backbone is frozen while an adapter trains.
* High-resolution use: ``embed_highres`` hides at the network resolution in a downscaled
  cover and adds the upsampled residual to the full-resolution cover; the receiver
  downscales before decoding.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from transxfuse.models.transxfuse import TransXFuse, TransXFuseConfig


class MessageEncoder(nn.Module):
    def __init__(self, n_bits: int, size: int, ch: int = 64):
        super().__init__()
        g = int(round(math.sqrt(n_bits)))
        if g * g != n_bits:
            raise ValueError("n_bits must be a perfect square")
        self.g, self.size = g, size
        ups = int(round(math.log2(size / g)))
        if g * 2 ** ups != size:
            raise ValueError("size / sqrt(n_bits) must be a power of two")
        layers: List[nn.Module] = [nn.Conv2d(1, ch, 3, 1, 1), nn.GELU()]
        for _ in range(ups):
            layers += [nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(ch, ch, 3, 1, 1), nn.GELU()]
        layers += [nn.Conv2d(ch, 3, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, bits: torch.Tensor) -> torch.Tensor:
        x = (bits * 2 - 1).view(-1, 1, self.g, self.g)
        return torch.sigmoid(self.net(x))


class BitHead(nn.Module):
    def __init__(self, n_bits: int, size: int, ch: int = 64):
        super().__init__()
        g = int(round(math.sqrt(n_bits)))
        downs = int(round(math.log2(size / g)))
        layers: List[nn.Module] = [nn.Conv2d(3, ch, 3, 1, 1), nn.GELU()]
        for _ in range(downs):
            layers += [nn.Conv2d(ch, ch, 3, 2, 1), nn.GroupNorm(8, ch), nn.GELU()]
        layers += [nn.Conv2d(ch, ch, 3, 1, 1), nn.GELU(), nn.Conv2d(ch, 1, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, m: torch.Tensor) -> torch.Tensor:
        return self.net(m * 2 - 1).flatten(1)


class FiLMInjection(nn.Module):
    """Wraps a GatedInjection: f <- inj(f, p) * (1 + s(w)) + t(w), w from ``ctx['w']``."""

    def __init__(self, inj: nn.Module, c: int, ctx: Dict):
        super().__init__()
        self.inj, self.ctx = inj, ctx
        self.film = nn.Sequential(nn.Linear(3, 64), nn.GELU(), nn.Linear(64, 2 * c))
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

    def forward(self, f, p):
        out = self.inj(f, p)
        w = self.ctx.get("w")
        if w is None:
            return out
        s, t = self.film(w.to(out.dtype)).chunk(2, dim=1)
        return out * (1 + s[..., None, None]) + t[..., None, None]


class CoverStream(nn.Module):
    def __init__(self, n_bits: int = 1024, size: int = 256, pareto: bool = True,
                 txf: Optional[Dict] = None, residual_bound: float = 0.0):
        super().__init__()
        cfg = TransXFuseConfig(n_secrets=1, residual_bound=residual_bound, **(txf or {}))
        self.txf = TransXFuse(cfg)
        self.n_bits, self.size, self.pareto = n_bits, size, pareto
        self.msg = MessageEncoder(n_bits, size)
        self.head = BitHead(n_bits, size)
        self.ctx: Dict = {}
        if pareto:
            inj = self.txf.hide_net.inject
            for i, c in enumerate(cfg.channels):
                inj[i] = FiLMInjection(inj[i], c, self.ctx)

    # TransXFuse weights from paper 1 (keys of TransXFuse.state_dict()).
    def load_backbone(self, state: Dict[str, torch.Tensor]) -> Dict[str, List[str]]:
        mapped = {}
        for k, v in state.items():
            k2 = k
            if self.pareto and k.startswith("hide_net.inject."):
                parts = k.split(".")  # hide_net.inject.<i>.<rest>
                k2 = ".".join(parts[:3] + ["inj"] + parts[3:])
            mapped[k2] = v
        res = self.txf.load_state_dict(mapped, strict=False)
        return {"missing": list(res.missing_keys), "unexpected": list(res.unexpected_keys)}

    def hide(self, cover: torch.Tensor, bits: torch.Tensor, w: Optional[torch.Tensor] = None):
        self.ctx["w"] = w if self.pareto else None
        m = self.msg(bits)
        stego, aux = self.txf.hide(cover, m)
        aux["message"] = m
        return stego, aux

    def reveal(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != (self.size, self.size):
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False, antialias=True)
        return self.head(self.txf.reveal(x))

    @torch.no_grad()
    def embed_highres(self, cover_hr: torch.Tensor, bits: torch.Tensor, w: Optional[torch.Tensor] = None):
        small = F.interpolate(cover_hr, size=(self.size, self.size), mode="bicubic", align_corners=False,
                              antialias=True).clamp(0, 1)
        stego_s, _ = self.hide(small, bits, w)
        r = F.interpolate(stego_s - small, size=cover_hr.shape[-2:], mode="bicubic", align_corners=False)
        return (cover_hr + r).clamp(0, 1)


# --------------------------------------------------------------------------- #
# LoRA adapters
# --------------------------------------------------------------------------- #
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r
        self.enabled = True

    def forward(self, x):
        y = self.base(x)
        if self.enabled:
            y = y + F.linear(F.linear(x, self.a), self.b) * self.scale
        return y


class LoRAConv(nn.Module):
    """Low-rank update of a Conv2d: conv(k x k, cin -> r) followed by 1x1 (r -> cout)."""

    def __init__(self, base: nn.Conv2d, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.a = nn.Conv2d(base.in_channels, r, base.kernel_size, base.stride, base.padding,
                           base.dilation, groups=1, bias=False)
        self.b = nn.Conv2d(r, base.out_channels, 1, bias=False)
        nn.init.kaiming_uniform_(self.a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.b.weight)
        self.scale = alpha / r
        self.enabled = True

    def forward(self, x):
        y = self.base(x)
        if self.enabled:
            y = y + self.b(self.a(x)) * self.scale
        return y


def add_lora(root: nn.Module, r: int = 8, alpha: float = 8.0, targets: Iterable[str] = ("txf", "head")) -> int:
    """Replaces Linear/Conv2d layers under ``root.<target>`` with LoRA wrappers (grouped
    convolutions and FiLM layers are left alone). Returns the number of wrapped layers."""
    n = 0
    for t in targets:
        mod = getattr(root, t)
        for name, child in list(mod.named_modules()):
            for cname, c in list(child.named_children()):
                if isinstance(c, (LoRALinear, LoRAConv)) or "film" in f"{name}.{cname}":
                    continue
                if isinstance(c, nn.Linear) and min(c.in_features, c.out_features) > r:
                    setattr(child, cname, LoRALinear(c, r, alpha))
                    n += 1
                elif isinstance(c, nn.Conv2d) and c.groups == 1 and min(c.in_channels, c.out_channels) > r:
                    setattr(child, cname, LoRAConv(c, r, alpha))
                    n += 1
    return n


def lora_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Only the adapter tensors (LoRA A and B of every wrapped layer), keyed as in state_dict()."""
    out: Dict[str, torch.Tensor] = {}
    for name, m in model.named_modules():
        if isinstance(m, LoRALinear):
            out[f"{name}.a"], out[f"{name}.b"] = m.a.detach().cpu(), m.b.detach().cpu()
        elif isinstance(m, LoRAConv):
            out[f"{name}.a.weight"] = m.a.weight.detach().cpu()
            out[f"{name}.b.weight"] = m.b.weight.detach().cpu()
    return out


def load_adapter(model: nn.Module, state: Dict[str, torch.Tensor]) -> None:
    res = model.load_state_dict(state, strict=False)
    if res.unexpected_keys:
        raise KeyError(f"adapter keys not in model: {res.unexpected_keys[:5]}")
    missing = [k for k in lora_state(model) if k not in state]
    if missing:
        raise KeyError(f"adapter state lacks {len(missing)} LoRA tensors, e.g. {missing[:3]}")


def lora_parameters(model: nn.Module) -> List[nn.Parameter]:
    ps: List[nn.Parameter] = []
    for m in model.modules():
        if isinstance(m, LoRALinear):
            ps += [m.a, m.b]
        elif isinstance(m, LoRAConv):
            ps += list(m.a.parameters()) + list(m.b.parameters())
    return ps


def set_lora(model: nn.Module, enabled: bool) -> None:
    for m in model.modules():
        if isinstance(m, (LoRALinear, LoRAConv)):
            m.enabled = enabled
