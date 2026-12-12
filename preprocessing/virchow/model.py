"""Frozen Virchow2 encoder (paige-ai/Virchow2) and its patch-embedding recipe.

Model card recipe:
    model = timm.create_model("hf-hub:paige-ai/Virchow2", pretrained=True,
                              mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU)
    out = model(x)                     # (B, 261, 1280): [CLS] + 4 register tokens + 256 patch tokens
    emb = cat(out[:, 0], out[:, 5:].mean(1))   # (B, 2560)
"""
import os
import re

import torch
import timm
from timm.layers import SwiGLUPacked

N_REGISTER = 4


def load_hf_token(env_file):
    """Read HF_TOKEN from a .env written as HF_TOKEN=... or $env:HF_TOKEN="..."."""
    m = re.search(r'HF_TOKEN\s*=\s*"?([^"\s]+)', open(env_file).read())
    if not m:
        raise RuntimeError(f"HF_TOKEN not found in {env_file}")
    return m.group(1)


def load_virchow2(hf_id, env_file, cache_dir, device, precision="fp16"):
    os.environ["HF_TOKEN"] = load_hf_token(env_file)
    os.environ["HF_HOME"] = cache_dir
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    model = timm.create_model(hf_id, pretrained=True, mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    dtype = torch.float16 if (precision == "fp16" and device.type == "cuda") else torch.float32
    model = model.to(device=device, dtype=dtype)
    cfg = model.pretrained_cfg
    mean = torch.tensor(cfg["mean"], device=device).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"], device=device).view(1, 3, 1, 1)
    return model, dtype, mean, std


@torch.inference_mode()
def embed(model, x_uint8, mean, std, dtype):
    """x_uint8: (B, 224, 224, 3) uint8 tensor on the model's device -> (B, 2560) float32 embeddings."""
    x = x_uint8.permute(0, 3, 1, 2).float().div_(255).sub_(mean).div_(std).to(dtype)
    with torch.autocast(device_type=x.device.type, dtype=dtype, enabled=dtype == torch.float16):
        out = model(x)
    cls = out[:, 0]
    patch = out[:, 1 + N_REGISTER:]
    return torch.cat([cls, patch.mean(1)], dim=-1).float()
