"""
explainability.py — Grad-CAM & ViT Attention Map generators

Grad-CAM targets:
  - ResNet-50       → model.layer4
  - MobileNet-V3    → model.features[-1]
  - EfficientNet-B0 → model.features[-1]

ViT Attention Map:
  - Hooks the last transformer block's self-attention
  - Averages over heads, reshapes 14×14 → upsampled overlay

All outputs are returned as base64-encoded PNG strings (no disk I/O).
"""

import base64
import io
import logging
from typing import Optional, Dict

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image

logger = logging.getLogger(__name__)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _pil_to_tensor(image: Image.Image) -> torch.Tensor:
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return transform(image).unsqueeze(0).to(DEVICE)


def _overlay_heatmap(image: Image.Image, cam: np.ndarray, alpha: float = 0.50) -> str:
    """Blend a 2-D float32 cam [0,1] over an RGB PIL image → base64 PNG."""
    img_np = np.array(image.resize((224, 224))).astype(np.uint8)
    cam_resized = cv2.resize(cam, (224, 224))
    cam_uint8 = np.uint8(255 * cam_resized)
    heatmap = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    blended = (alpha * heatmap_rgb + (1 - alpha) * img_np).astype(np.uint8)
    pil_out = Image.fromarray(blended)
    buf = io.BytesIO()
    pil_out.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# ─── Grad-CAM ────────────────────────────────────────────────────────────────

def _get_gradcam_target_layer(model: nn.Module, model_name: str) -> Optional[nn.Module]:
    """Return the target conv layer for Grad-CAM based on architecture."""
    if model_name == "resnet50":
        return model.layer4
    elif model_name == "mobilenet_v3_large":
        return model.features[-1]
    elif model_name == "efficientnet_b0":
        return model.features[-1]
    elif model_name == "vit_b_16":
        # Grad-CAM is not natural for ViT — use attention map instead
        return None
    return None


def generate_gradcam(
    model: nn.Module,
    image: Image.Image,
    model_name: str,
    class_idx: Optional[int] = None,
) -> Optional[str]:
    """
    Computes Grad-CAM for CNN-based classifiers.
    Returns base64 PNG overlay, or None for ViT (use attention map instead).
    """
    target_layer = _get_gradcam_target_layer(model, model_name)
    if target_layer is None:
        logger.info(f"No Grad-CAM target for {model_name}, skipping.")
        return None

    activations: list = []
    gradients: list = []

    def fwd_hook(module, inp, out):
        activations.append(out.detach())

    def bwd_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    tensor = _pil_to_tensor(image)
    model.zero_grad()
    logits = model(tensor)

    target = class_idx if class_idx is not None else logits.argmax(dim=1).item()
    score = logits[0, target]
    score.backward()

    h1.remove()
    h2.remove()

    act = activations[0].squeeze(0)   # [C, H, W]
    grad = gradients[0].squeeze(0)    # [C, H, W]

    weights = grad.mean(dim=(1, 2))   # [C]
    cam = torch.relu((weights[:, None, None] * act).sum(dim=0))  # [H, W]
    cam = cam.cpu().numpy()

    # Normalize
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    return _overlay_heatmap(image, cam)


# ─── ViT Attention Map ───────────────────────────────────────────────────────

def generate_vit_attention(
    model: nn.Module,
    image: Image.Image,
) -> Optional[str]:
    """
    Extracts the last transformer encoder block's self-attention weights.
    Averages over heads, uses CLS→patch attention, reshapes 14×14 → overlay.
    """
    attn_weights: list = []

    def attn_hook(module, inp, out):
        # out is (B, seq_len, embed_dim) for nn.MultiheadAttention it's different
        # We need to hook the raw attention — monkey-patch forward temporarily
        pass

    # torchvision ViT stores encoder blocks in model.encoder.layers
    # Each block has a self_attention (nn.MultiheadAttention)
    last_block = model.encoder.layers[-1]
    raw_attn: list = []

    original_forward = last_block.self_attention.forward

    def patched_attn_forward(query, key, value, **kwargs):
        kwargs["need_weights"] = True
        kwargs["average_attn_weights"] = False   # keep all heads
        out, weights = original_forward(query, key, value, **kwargs)
        raw_attn.append(weights.detach())        # [B, heads, seq, seq]
        return out, weights

    last_block.self_attention.forward = patched_attn_forward

    tensor = _pil_to_tensor(image)
    with torch.no_grad():
        _ = model(tensor)

    last_block.self_attention.forward = original_forward  # restore

    if not raw_attn:
        return None

    attn = raw_attn[0][0]           # [heads, seq, seq]  (B=1 dropped)
    # CLS token (index 0) attends to patches (indices 1:)
    cls_attn = attn[:, 0, 1:]       # [heads, 196]
    avg_attn = cls_attn.mean(dim=0) # [196]

    side = int(avg_attn.shape[0] ** 0.5)   # 14
    cam = avg_attn.reshape(side, side).cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    return _overlay_heatmap(image, cam)


# ─── Unified entry point ─────────────────────────────────────────────────────

def generate_explainability(
    model: nn.Module,
    image: Image.Image,
    model_name: str,
    class_idx: Optional[int] = None,
) -> Dict[str, Optional[str]]:
    """
    Returns:
        {
            "gradcam":   base64 PNG | None,
            "attention": base64 PNG | None,
        }
    """
    result = {"gradcam": None, "attention": None}

    try:
        if model_name == "vit_b_16":
            result["attention"] = generate_vit_attention(model, image)
        else:
            result["gradcam"] = generate_gradcam(model, image, model_name, class_idx)
    except Exception as e:
        logger.error(f"Explainability error [{model_name}]: {e}", exc_info=True)

    return result
