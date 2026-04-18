"""
segmentor.py — Segmentation model loader & inference

Currently active:
  ✅  Mask R-CNN  → checkpoints/best_maskrcnn.pth

Commented-out / TODO when weights become available:
  🔲  U-Net       → checkpoints/best_unet.pth
  🔲  DeepLabV3+  → checkpoints/best_deeplabv3plus.pth
"""

import os
import io
import base64
import logging
from typing import Optional, Dict, Tuple

import cv2
import numpy as np
import torch
import torchvision.models.detection as det_models
import torchvision.transforms.functional as TF
from PIL import Image

logger = logging.getLogger(__name__)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINTS_DIR = os.path.join(os.path.dirname(__file__), "..", "checkpoints")

# ─── Model cache ─────────────────────────────────────────────────────────────
_seg_cache: Dict[str, object] = {}


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _img_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _colorize_mask(mask_np: np.ndarray) -> np.ndarray:
    """Map a uint8 binary/instance mask to an RGBA color overlay."""
    h, w = mask_np.shape[:2]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[mask_np > 0] = [0, 200, 80, 160]   # semi-transparent green
    return rgba


def _overlay_mask_on_image(image: Image.Image, mask_np: np.ndarray) -> Image.Image:
    """Blend a binary mask as a green overlay on the original image."""
    img_rgba = image.convert("RGBA").resize((mask_np.shape[1], mask_np.shape[0]))
    overlay_np = _colorize_mask(mask_np)
    overlay = Image.fromarray(overlay_np, mode="RGBA")
    blended = Image.alpha_composite(img_rgba, overlay)
    return blended.convert("RGB")


# ─── Mask R-CNN ──────────────────────────────────────────────────────────────

def _load_maskrcnn() -> Optional[object]:
    ckpt_path = os.path.join(CHECKPOINTS_DIR, "best_maskrcnn.pth")
    if not os.path.isfile(ckpt_path):
        logger.warning("Mask R-CNN checkpoint not found: %s", ckpt_path)
        return None

    if "maskrcnn" in _seg_cache:
        return _seg_cache["maskrcnn"]

    # Build model — adjust num_classes to match your trained checkpoint
    # The number of classes includes background (e.g. 2 = background + 1 disease class)
    num_classes = 2  # TODO: update if your checkpoint has more classes

    model = det_models.maskrcnn_resnet50_fpn(weights=None, num_classes=num_classes)
    state = torch.load(ckpt_path, map_location=DEVICE)

    # Handle wrapped state dicts
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    elif isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    model.load_state_dict(state, strict=False)
    model.to(DEVICE)
    model.eval()

    _seg_cache["maskrcnn"] = model
    logger.info("Loaded Mask R-CNN on %s", DEVICE)
    return model


def _run_maskrcnn(model, image: Image.Image, score_thresh: float = 0.5) -> Dict:
    """
    Runs Mask R-CNN inference.
    Returns combined binary mask + overlay image as base64 strings.
    """
    img_tensor = TF.to_tensor(image).to(DEVICE)

    with torch.no_grad():
        outputs = model([img_tensor])[0]

    masks  = outputs["masks"]   # [N, 1, H, W] — float32 probabilities
    scores = outputs["scores"]  # [N]
    boxes  = outputs["boxes"]   # [N, 4]

    keep = scores >= score_thresh
    masks  = masks[keep]
    scores = scores[keep]
    boxes  = boxes[keep]

    h, w = img_tensor.shape[1], img_tensor.shape[2]
    combined_mask = np.zeros((h, w), dtype=np.uint8)

    for m in masks:
        binary = (m[0].cpu().numpy() > 0.5).astype(np.uint8)
        combined_mask = np.maximum(combined_mask, binary)

    # Colorized pure-mask image
    mask_colored = np.zeros((h, w, 3), dtype=np.uint8)
    mask_colored[combined_mask > 0] = [0, 200, 80]
    mask_img = Image.fromarray(mask_colored)

    # Overlay on original
    overlay_img = _overlay_mask_on_image(image.resize((w, h)), combined_mask)

    num_instances = int(keep.sum().item())

    return {
        "model":         "Mask R-CNN",
        "num_instances": num_instances,
        "mask_b64":      _img_to_b64(mask_img),
        "overlay_b64":   _img_to_b64(overlay_img),
    }


# ─── U-Net (TODO — add checkpoint file when ready) ───────────────────────────

# def _load_unet() -> Optional[object]:
#     """
#     TODO: Load U-Net from checkpoints/best_unet.pth
#     Steps to activate:
#       1. Place best_unet.pth in the checkpoints/ directory
#       2. Define/import your UNet architecture class (e.g. from models.unet_arch import UNet)
#       3. Uncomment this function and wire it into load_segmentor() below
#     """
#     ckpt_path = os.path.join(CHECKPOINTS_DIR, "best_unet.pth")
#     if not os.path.isfile(ckpt_path):
#         return None
#     from models.unet_arch import UNet          # <-- create this module
#     model = UNet(in_channels=3, num_classes=2)
#     state = torch.load(ckpt_path, map_location=DEVICE)
#     model.load_state_dict(state, strict=False)
#     model.to(DEVICE).eval()
#     _seg_cache["unet"] = model
#     return model


# def _run_unet(model, image: Image.Image) -> Dict:
#     """
#     TODO: Run U-Net inference.
#     Expected output: per-pixel class mask → colorized + overlay
#     """
#     # img_tensor = TF.to_tensor(image.resize((512, 512))).unsqueeze(0).to(DEVICE)
#     # with torch.no_grad():
#     #     pred = model(img_tensor)          # [1, C, H, W]
#     # mask = pred.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
#     # ... colorize and overlay ...
#     pass


# ─── DeepLabV3+ (TODO — add checkpoint file when ready) ──────────────────────

# def _load_deeplabv3plus() -> Optional[object]:
#     """
#     TODO: Load DeepLabV3+ from checkpoints/best_deeplabv3plus.pth
#     Steps to activate:
#       1. Place best_deeplabv3plus.pth in the checkpoints/ directory
#       2. Uncomment this function and wire it into load_segmentor() below
#       3. Update num_classes to match your checkpoint
#     """
#     ckpt_path = os.path.join(CHECKPOINTS_DIR, "best_deeplabv3plus.pth")
#     if not os.path.isfile(ckpt_path):
#         return None
#     import torchvision.models.segmentation as seg_models
#     model = seg_models.deeplabv3_resnet101(weights=None)
#     num_classes = 2  # TODO: update to match checkpoint
#     model.classifier[4] = torch.nn.Conv2d(256, num_classes, kernel_size=1)
#     state = torch.load(ckpt_path, map_location=DEVICE)
#     model.load_state_dict(state, strict=False)
#     model.to(DEVICE).eval()
#     _seg_cache["deeplabv3plus"] = model
#     return model


# def _run_deeplabv3plus(model, image: Image.Image) -> Dict:
#     """
#     TODO: Run DeepLabV3+ inference.
#     """
#     # import torchvision.transforms as T
#     # transform = T.Compose([T.Resize((512, 512)), T.ToTensor(),
#     #                        T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
#     # tensor = transform(image).unsqueeze(0).to(DEVICE)
#     # with torch.no_grad():
#     #     out = model(tensor)["out"]          # [1, C, H, W]
#     # mask = out.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
#     # ... colorize and overlay ...
#     pass


# ─── Public API ──────────────────────────────────────────────────────────────

# Registry of available segmentation models.
# To add a new model:
#   1. Implement _load_<name>() and _run_<name>() above
#   2. Add an entry here: "your_model_key": (_load_fn, _run_fn)
_SEG_REGISTRY = {
    "maskrcnn":      (_load_maskrcnn,      _run_maskrcnn),
    # "unet":        (_load_unet,          _run_unet),        # TODO: uncomment when ready
    # "deeplabv3plus":(_load_deeplabv3plus, _run_deeplabv3plus), # TODO: uncomment when ready
}


def available_segmentation_models() -> list[str]:
    """Returns names of segmentation models whose checkpoint files exist."""
    available = []
    for name, (loader, _) in _SEG_REGISTRY.items():
        model = loader()
        if model is not None:
            available.append(name)
    return available


def run_segmentation(model_name: str, image: Image.Image) -> Optional[Dict]:
    """
    Loads (cached) and runs the requested segmentation model.
    Returns None if the model or checkpoint is unavailable.
    """
    entry = _SEG_REGISTRY.get(model_name)
    if entry is None:
        logger.warning("Unknown segmentation model: %s", model_name)
        return None

    loader, runner = entry
    model = loader()
    if model is None:
        return None

    try:
        return runner(model, image)
    except Exception as e:
        logger.error("Segmentation error [%s]: %s", model_name, e, exc_info=True)
        return None
