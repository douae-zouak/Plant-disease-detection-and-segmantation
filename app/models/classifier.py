"""
classifier.py — Classification model loader & inference
Supported: mobilenet_v3_large | efficientnet_b0 | resnet50 | vit_b_16 | final_model

Phase-based models have two checkpoint variants:
  - phase2_pv  → trained on PlantVillage (38 classes)
  - phase3_pd  → trained on PlantDoc    (27 classes)

final_model is phase-agnostic — loads from checkpoints/final_model.pth
and auto-detects num_classes from the checkpoint's classifier head.
"""

import os
import io
import base64
import logging
from functools import lru_cache
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn
import torchvision.models as tv_models
import torchvision.transforms as T
from PIL import Image

logger = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHECKPOINTS_DIR = os.path.join(os.path.dirname(__file__), "..", "checkpoints")

# ─── Disease class labels ────────────────────────────────────────────────────

# PlantVillage 38-class labels (phase2_pv)
PV_CLASSES = [
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy",
    "Blueberry___healthy", "Cherry_(including_sour)___Powdery_mildew", "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight", "Corn_(maize)___healthy", "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)", "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)", "Peach___Bacterial_spot", "Peach___healthy",
    "Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy", "Potato___Early_blight",
    "Potato___Late_blight", "Potato___healthy", "Raspberry___healthy", "Soybean___healthy",
    "Squash___Powdery_mildew", "Strawberry___Leaf_scorch", "Strawberry___healthy",
    "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight",
    "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite", "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus", "Tomato___healthy",
]

# PlantDoc 27-class labels (phase3_pd)
PD_CLASSES = [
    "Apple Scab Leaf", "Apple leaf", "Apple rust leaf", "Bell_pepper leaf",
    "Bell_pepper leaf spot", "Blueberry leaf", "Cherry leaf", "Corn Gray leaf spot",
    "Corn leaf blight", "Corn rust leaf", "Grape leaf", "Grape leaf black rot",
    "Peach leaf", "Potato leaf", "Potato leaf early blight", "Potato leaf late blight",
    "Raspberry leaf", "Soybean leaf", "Squash Powdery mildew leaf", "Strawberry leaf",
    "Tomato Early blight leaf", "Tomato Septoria leaf spot", "Tomato leaf",
    "Tomato leaf bacterial spot", "Tomato leaf late blight", "Tomato leaf mosaic virus",
    "Tomato leaf yellow virus",
]

PHASE_CLASSES = {
    "phase2_pv": PV_CLASSES,
    "phase3_pd": PD_CLASSES,
}

# ─── Phase-agnostic models ────────────────────────────────────────────────────
# Models that use a fixed checkpoint (no phase suffix).
# Map: model_name → (checkpoint_filename, class_list or None for auto-detect)
PHASE_AGNOSTIC_MODELS = {
    "final_model": ("final_model.pth", None),  # num_classes auto-detected from checkpoint
    # TODO: add more phase-agnostic models here as: "key": ("filename.pth", class_list_or_None)
}

# ─── Transform ───────────────────────────────────────────────────────────────

INFERENCE_TRANSFORM = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# ─── Model builders ──────────────────────────────────────────────────────────

def _build_mobilenet(num_classes: int) -> nn.Module:
    model = tv_models.mobilenet_v3_large(weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def _build_efficientnet(num_classes: int) -> nn.Module:
    model = tv_models.efficientnet_b0(weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def _build_resnet50(num_classes: int) -> nn.Module:
    model = tv_models.resnet50(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def _build_vit(num_classes: int) -> nn.Module:
    model = tv_models.vit_b_16(weights=None)
    in_features = model.heads.head.in_features
    model.heads.head = nn.Linear(in_features, num_classes)
    return model


def _build_final_model(num_classes: int) -> nn.Module:
    """
    final_model uses an EfficientNet-B0 backbone (24 MB ≈ EfficientNet size).
    If the architecture differs, swap the backbone here.
    """
    model = tv_models.efficientnet_b0(weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


_BUILDERS = {
    "mobilenet_v3_large": _build_mobilenet,
    "efficientnet_b0":     _build_efficientnet,
    "resnet50":            _build_resnet50,
    "vit_b_16":            _build_vit,
    "final_model":         _build_final_model,
}

# Simple in-process cache: (model_name, phase) → model
_model_cache: Dict[Tuple[str, str], nn.Module] = {}


def _auto_num_classes(state: dict, builder_fn) -> int:
    """
    Infer num_classes from the last linear layer of the state dict.
    Falls back to 38 (PlantVillage) if detection fails.
    """
    last_bias = None
    for k, v in state.items():
        if k.endswith(".bias") and v.dim() == 1:
            last_bias = v
    if last_bias is not None:
        return last_bias.shape[0]
    logger.warning("Could not auto-detect num_classes; defaulting to 38.")
    return 38


def load_classifier(model_name: str, phase: str) -> Optional[nn.Module]:
    """
    Loads (and caches) a classification model from checkpoints/.
    - Phase-based models: uses  checkpoints/<model>_<phase>.pth
    - Phase-agnostic models: uses checkpoints/<filename>.pth (no phase suffix)
    Returns None if the checkpoint file doesn't exist.
    """
    key = (model_name, phase)
    if key in _model_cache:
        return _model_cache[key]

    # ── Phase-agnostic path ──────────────────────────────────────────────────
    if model_name in PHASE_AGNOSTIC_MODELS:
        ckpt_file, fixed_classes = PHASE_AGNOSTIC_MODELS[model_name]
        ckpt_path = os.path.join(CHECKPOINTS_DIR, ckpt_file)
        if not os.path.isfile(ckpt_path):
            logger.warning(f"Checkpoint not found: {ckpt_path}")
            return None

        state = torch.load(ckpt_path, map_location=DEVICE)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        elif isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]

        builder = _BUILDERS[model_name]
        num_classes = len(fixed_classes) if fixed_classes else _auto_num_classes(state, builder)

        # Store inferred classes so run_classifier can use them
        if fixed_classes is None:
            PHASE_AGNOSTIC_MODELS[model_name] = (ckpt_file, [f"Class_{i}" for i in range(num_classes)])

        model = builder(num_classes)
        model.load_state_dict(state, strict=False)
        model.to(DEVICE)
        model.eval()
        _model_cache[key] = model
        logger.info(f"Loaded phase-agnostic classifier: {model_name} ({num_classes} classes) on {DEVICE}")
        return model

    # ── Phase-based path ─────────────────────────────────────────────────────
    ckpt_path = os.path.join(CHECKPOINTS_DIR, f"{model_name}_{phase}.pth")
    if not os.path.isfile(ckpt_path):
        logger.warning(f"Checkpoint not found: {ckpt_path}")
        return None

    num_classes = len(PHASE_CLASSES[phase])
    builder = _BUILDERS.get(model_name)
    if builder is None:
        raise ValueError(f"Unknown classifier: {model_name}")

    model = builder(num_classes)
    state = torch.load(ckpt_path, map_location=DEVICE)

    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    elif isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    model.load_state_dict(state, strict=False)
    model.to(DEVICE)
    model.eval()
    _model_cache[key] = model
    logger.info(f"Loaded classifier: {model_name} [{phase}] on {DEVICE}")
    return model


def get_classes_for_model(model_name: str, phase: str) -> list:
    """Return the class list for a given model and phase."""
    if model_name in PHASE_AGNOSTIC_MODELS:
        _, fixed_classes = PHASE_AGNOSTIC_MODELS[model_name]
        return fixed_classes or []
    return PHASE_CLASSES.get(phase, PV_CLASSES)


def run_classifier(
    model: nn.Module,
    image: Image.Image,
    model_name: str,
    phase: str,
    top_k: int = 5,
) -> Dict:
    """
    Runs inference and returns:
        {
            "top_class": str,
            "top_confidence": float,
            "top5": [ {"label": str, "confidence": float}, ... ]
        }
    """
    classes = get_classes_for_model(model_name, phase)
    tensor = INFERENCE_TRANSFORM(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]

    top_probs, top_ids = probs.topk(min(top_k, len(classes)))
    top5 = [
        {"label": classes[i], "confidence": round(p.item() * 100, 2)}
        for p, i in zip(top_probs, top_ids)
    ]
    return {
        "top_class": top5[0]["label"],
        "top_confidence": top5[0]["confidence"],
        "top5": top5,
    }
