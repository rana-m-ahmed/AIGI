"""Stand-ins used ONLY in fixture mode (AIGI_FIXTURES) and tests: a tiny random-init backbone and
a VAE-like autoencoder stub, so Parts 2-3 run end to end on a CPU without downloads."""
from __future__ import annotations

TINY_MODEL = {"backbone": "vit_tiny_patch16_dinov3_qkvb", "pretrained": False, "lora_rank": 4,
              "head_layers": [-1, 6], "head_dim": 32, "head_heads": 2, "grad_checkpointing": False}

TINY_OVERRIDES = {"model": TINY_MODEL,
                  "optim": {"total_images": 96, "global_batch": 16, "micro_batch": 4},
                  "data": {"val_frac": 0.15},
                  "run": {"flags_every": 2, "log_every": 2, "ckpt_every_min": 0.0, "eval_every_images": 48}}


def vae_stub(name: str, dev):
    """Encode = 8x average pool (a 'latent'), decode = bilinear upsampling: smooth like a VAE."""
    import torch.nn.functional as F

    def run(x):
        return F.interpolate(F.avg_pool2d(x, 8), scale_factor=8, mode="bilinear", align_corners=False)
    return run
