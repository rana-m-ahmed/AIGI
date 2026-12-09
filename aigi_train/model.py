"""Detector = frozen timm ViT + LoRA adapters + token-attention head.

fp16 safety on T4 (no bf16). DINOv3-class models can push the residual stream past fp16 range.
`set_fp32_level` patches each block's forward (state-dict keys unchanged):
  0  plain autocast
  1  residual stream kept in fp32; sub-layers still run in fp16
  2  level 1 + the MLP of the last third of blocks in fp32
  3  whole blocks in fp32 (slow; last resort)
Levels 0-2 can add `fp32_extra`: individual blocks whose MLP the audit found near the fp16 limit
(the DINOv3 outlier blocks) run in fp32, so the rest stays fp16 (about 3x faster than level 3).
The NB-8 audit picks the lowest level with no non-finite activations; training escalates one
level automatically if non-finite losses keep recurring."""
from __future__ import annotations

import math
from types import MethodType

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelCfg


# ------------------------------------------------------------------ LoRA

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r, self.scale = r, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    @property
    def weight(self):          # some timm code reads .weight / .bias of qkv
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        d = F.linear(F.linear(self.drop(x), self.A.to(x.dtype)), self.B.to(x.dtype))
        return y + d * self.scale


def inject_lora(model: nn.Module, cfg: ModelCfg, upto: int | None = None) -> list[str]:
    """upto: index of the deepest block that runs. Blocks after it never execute (the head reads
    intermediates only), so adapters there would get no gradient and make DDP fail on unused
    parameters."""
    blocks = list(model.blocks)[: (upto + 1) if upto is not None else None]
    if cfg.lora_last_n > 0:
        blocks = blocks[-cfg.lora_last_n:]
    names = set(cfg.lora_targets) | ({"fc1", "fc2"} if cfg.lora_mlp else set())
    done = []
    for blk in blocks:
        for parent in (getattr(blk, "attn", None), getattr(blk, "mlp", None)):
            if parent is None:
                continue
            # EvaAttention with separate q/v biases may call F.linear(x, qkv.weight) directly,
            # which would bypass the adapter: force the module-call path
            if getattr(parent, "q_bias", None) is not None and hasattr(parent, "qkv_bias_separate"):
                parent.qkv_bias_separate = True
            for n, mod in list(parent.named_children()):
                if n in names and isinstance(mod, nn.Linear):
                    setattr(parent, n, LoRALinear(mod, cfg.lora_rank, cfg.lora_alpha, cfg.lora_dropout))
                    done.append(n)
    if not done:
        raise RuntimeError(f"no LoRA targets {sorted(names)} found in {type(model).__name__}")
    return done


# ------------------------------------------------------------------ fp32 residual patch

def _sub(blk, x, *a, **kw):
    """Returns (attn branch, mlp-branch fn) for timm Block (ls1/ls2) and EvaBlock (gamma_1/2)."""
    if hasattr(blk, "ls1"):
        att = blk.drop_path1(blk.ls1(blk.attn(blk.norm1(x), *a, **kw)))
        return att, lambda z: blk.drop_path2(blk.ls2(blk.mlp(blk.norm2(z))))
    att = blk.attn(blk.norm1(x), *a, **kw)
    if getattr(blk, "gamma_1", None) is not None:
        att = blk.gamma_1 * att
    att = blk.drop_path1(att)

    def mlp(z):
        m = blk.mlp(blk.norm2(z))
        if getattr(blk, "gamma_2", None) is not None:
            m = blk.gamma_2 * m
        return blk.drop_path2(m)
    return att, mlp


def _fwd_l1(self, x, *a, **kw):
    x = x.float()
    att, mlp = _sub(self, x, *a, **kw)
    x = x + att.float()
    return x + mlp(x).float()


def _fwd_l2(self, x, *a, **kw):
    x = x.float()
    att, mlp = _sub(self, x, *a, **kw)
    x = x + att.float()
    with torch.autocast(device_type=x.device.type, enabled=False):
        return x + mlp(x).float()


def _fwd_l3(self, x, *a, **kw):
    with torch.autocast(device_type=x.device.type, enabled=False):
        return self._orig_forward(x.float(), *a, **kw)


def set_fp32_level(model: nn.Module, level: int, extra=None) -> None:
    """`extra` (default: model._fp32_extra) = block indices that also get an fp32 MLP below level 3."""
    if extra is None:
        extra = getattr(model, "_fp32_extra", ())
    extra = {int(i) for i in extra}
    model._fp32_extra = tuple(sorted(extra))
    supported = all(hasattr(b, "norm1") and hasattr(b, "mlp") for b in model.blocks)
    n = len(model.blocks)
    for i, blk in enumerate(model.blocks):
        if not hasattr(blk, "_orig_forward"):
            blk._orig_forward = blk.forward
        if level == 3 or (level > 0 and not supported):
            blk.forward = MethodType(_fwd_l3, blk)
        elif supported and i in extra or (level == 2 and i >= n - max(1, n // 3)):
            blk.forward = MethodType(_fwd_l2, blk)
        elif level <= 0:
            blk.forward = blk._orig_forward
        else:
            blk.forward = MethodType(_fwd_l1, blk)
    model._fp32_level = level


# ------------------------------------------------------------------ head

class TokenAttentionHead(nn.Module):
    """Per selected layer: LayerNorm -> projection -> one learned query attends over all tokens
    (prefix + patch). Layer summaries are concatenated -> MLP -> one logit. The attention map
    over patches is returned for evidence maps."""

    def __init__(self, dim: int, n_layers: int, hid: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.norms = nn.ModuleList(nn.LayerNorm(dim) for _ in range(n_layers))
        self.proj = nn.ModuleList(nn.Linear(dim, hid) for _ in range(n_layers))
        self.q = nn.Parameter(torch.randn(n_layers, 1, hid) * 0.02)
        self.attn = nn.ModuleList(nn.MultiheadAttention(hid, heads, batch_first=True) for _ in range(n_layers))
        self.mlp = nn.Sequential(nn.LayerNorm(hid * n_layers), nn.Dropout(dropout),
                                 nn.Linear(hid * n_layers, hid), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hid, 1))

    def forward(self, toks: list[torch.Tensor], return_attn: bool = False):
        outs, maps = [], []
        for i, t in enumerate(toks):
            z = self.proj[i](self.norms[i](t.float()))
            q = self.q[i].expand(z.shape[0], -1, -1)
            o, w = self.attn[i](q, z, z, need_weights=return_attn)
            outs.append(o[:, 0])
            if return_attn:
                maps.append(w[:, 0])
        logit = self.mlp(torch.cat(outs, -1)).squeeze(-1)
        return (logit, maps) if return_attn else logit


# ------------------------------------------------------------------ detector

class Detector(nn.Module):
    def __init__(self, cfg: ModelCfg) -> None:
        super().__init__()
        import timm
        self.cfg = cfg
        self.backbone = timm.create_model(cfg.backbone, pretrained=cfg.pretrained, num_classes=0,
                                          img_size=cfg.img_size)
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        n = len(self.backbone.blocks)
        self.layers = sorted({(i if i >= 0 else n + i) for i in cfg.head_layers})
        if not self.layers or self.layers[0] < 0 or self.layers[-1] >= n:
            raise ValueError(f"head_layers {cfg.head_layers} out of range for {n} blocks")
        if cfg.lora_rank > 0:
            inject_lora(self.backbone, cfg, upto=self.layers[-1])
        self.head = TokenAttentionHead(self.backbone.embed_dim, len(self.layers), cfg.head_dim,
                                       cfg.head_heads, cfg.head_dropout)
        pc = self.backbone.pretrained_cfg
        self.register_buffer("mean", torch.tensor(pc.get("mean", (0.5,) * 3)).view(1, 3, 1, 1) * 255, False)
        self.register_buffer("std", torch.tensor(pc.get("std", (0.5,) * 3)).view(1, 3, 1, 1) * 255, False)
        if cfg.grad_checkpointing:
            try:                     # non-reentrant: frozen-input blocks still backprop into LoRA, and
                from timm.layers import set_reentrant_ckpt   # Eva's rope kwargs are accepted
                set_reentrant_ckpt(False)
            except ImportError:      # older timm: tokens() makes the input require grad instead
                pass
            self.backbone.set_grad_checkpointing(True)
        self.backbone._fp32_extra = tuple(cfg.fp32_extra)
        set_fp32_level(self.backbone, max(0, cfg.fp32_level))

    def tokens(self, x_uint8: torch.Tensor) -> list[torch.Tensor]:
        x = (x_uint8.float() - self.mean) / self.std
        if self.training and self.cfg.grad_checkpointing and torch.is_grad_enabled():
            # with reentrant checkpointing (older timm/torch defaults) a block whose inputs do not
            # require grad is never re-run in backward, silently giving LoRA zero gradients
            x.requires_grad_(True)
        inter = self.backbone.forward_intermediates(x, indices=self.layers, return_prefix_tokens=True,
                                                    norm=True, output_fmt="NLC", intermediates_only=True)
        return [torch.cat([pre, pat], 1) for pat, pre in inter]

    def forward(self, x_uint8: torch.Tensor, return_attn: bool = False):
        return self.head(self.tokens(x_uint8), return_attn=return_attn)

    # ---- trainable state only (LoRA + head): checkpoints stay a few MB
    def trainable_names(self) -> list[str]:
        return [n for n, p in self.named_parameters() if p.requires_grad]

    def trainable_state(self) -> dict:
        names = set(self.trainable_names())
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items() if k in names}

    def load_trainable(self, sd: dict) -> None:
        missing = set(self.trainable_names()) - set(sd)
        if missing:
            raise KeyError(f"checkpoint lacks {len(missing)} trainable tensors, e.g. {sorted(missing)[:3]}")
        self.load_state_dict(sd, strict=False)

    def param_groups(self, lr: float, head_mult: float, wd: float) -> list[dict]:
        lora_w, head_w, nd = [], [], []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim < 2 or n.startswith("head.q") or "norm" in n:
                nd.append(p)
            elif n.startswith("head."):
                head_w.append(p)
            else:
                lora_w.append(p)
        return [{"params": lora_w, "lr": lr, "weight_decay": wd, "base_lr": lr},
                {"params": head_w, "lr": lr * head_mult, "weight_decay": wd, "base_lr": lr * head_mult},
                {"params": nd, "lr": lr * head_mult, "weight_decay": 0.0, "base_lr": lr * head_mult}]


class EMA:
    """EMA of trainable parameters only (fp32 copies)."""

    def __init__(self, model: Detector, decay: float, warmup: int = 10) -> None:
        self.decay, self.warmup = decay, warmup
        self.shadow = {n: p.detach().float().clone() for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model: Detector, step: int) -> None:
        d = min(self.decay, (1 + step) / (self.warmup + step))
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.shadow[n].mul_(d).add_(p.detach().float(), alpha=1 - d)

    def state_dict(self) -> dict:
        return {k: v.cpu() for k, v in self.shadow.items()}

    def load_state_dict(self, sd: dict, device) -> None:
        self.shadow = {k: v.to(device).float() for k, v in sd.items()}

    def as_trainable_state(self) -> dict:
        return {k: v.cpu().clone() for k, v in self.shadow.items()}
