"""
main.py — FastAPI application for Leaf Disease Detection & Segmentation

Endpoints:
  GET  /            → Serve index.html (Jinja2)
  GET  /models      → List available models and their checkpoint status
  POST /predict     → Single-model classification + explainability + (optional) segmentation
  POST /benchmark   → Run ALL classifiers, return comparison results + (optional) segmentation
"""

import os
import io
import logging
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.requests import Request
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from models.classifier import (
    load_classifier,
    run_classifier,
    PHASE_CLASSES,
    PHASE_AGNOSTIC_MODELS,
    get_classes_for_model,
)
from models.explainability import generate_explainability
from models.segmentor import run_segmentation, available_segmentation_models

# ─── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(levelname)s │ %(name)s │ %(message)s")
logger = logging.getLogger(__name__)

# ─── App & paths ─────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
CHECKPOINTS_DIR = BASE_DIR / "checkpoints"

app = FastAPI(title="LeafScan AI", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")

# ─── Supported classifiers ───────────────────────────────────────────────────
CLASSIFIERS = ["mobilenet_v3_large", "efficientnet_b0", "resnet50", "vit_b_16", "final_model"]
PHASES      = ["phase2_pv", "phase3_pd"]

# Human-readable labels for each classifier
CLASSIFIER_LABELS = {
    "mobilenet_v3_large": "MobileNet-V3",
    "efficientnet_b0":    "EfficientNet-B0",
    "resnet50":           "ResNet-50",
    "vit_b_16":          "ViT-B/16",
    "final_model":        "Final Model",
}

# ViT-based models produce Attention Maps; all others use Grad-CAM
VIT_MODELS = {"vit_b_16"}

# Segmentation models exposed to the UI.
SEGMENTATION_MODELS = {
    "maskrcnn":       "Mask R-CNN",
    # "unet":         "U-Net",          # TODO: uncomment when checkpoint is available
    # "deeplabv3plus":"DeepLabV3+",     # TODO: uncomment when checkpoint is available
}


# ─── Routes ──────────────────────────────────────────────────────────────────

@app.get("/")
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/models")
async def list_models():
    """
    Returns which classifier and segmentation checkpoints are present on disk.
    The UI uses this to grey-out unavailable options.
    """
    classifiers = {}
    for model in CLASSIFIERS:
        if model in PHASE_AGNOSTIC_MODELS:
            ckpt_file, _ = PHASE_AGNOSTIC_MODELS[model]
            ckpt = CHECKPOINTS_DIR / ckpt_file
            classifiers[model] = {"phase_agnostic": True, "available": ckpt.is_file()}
        else:
            classifiers[model] = {}
            for phase in PHASES:
                ckpt = CHECKPOINTS_DIR / f"{model}_{phase}.pth"
                classifiers[model][phase] = ckpt.is_file()

    segmenters = {}
    for key, label in SEGMENTATION_MODELS.items():
        ckpt_map = {
            "maskrcnn": "best_maskrcnn.pth",
        }
        ckpt_file = ckpt_map.get(key, f"best_{key}.pth")
        segmenters[key] = {
            "label":     label,
            "available": (CHECKPOINTS_DIR / ckpt_file).is_file(),
        }

    return JSONResponse({"classifiers": classifiers, "segmenters": segmenters})


# ─── Benchmark endpoint ───────────────────────────────────────────────────────

@app.post("/benchmark")
async def benchmark(
    image:     UploadFile = File(...),
    phase:     str        = Form(...),
    seg_model: str        = Form("none"),
):
    """
    Runs ALL available classifiers on the uploaded image and returns a
    side-by-side benchmark result including Grad-CAM / Attention Map for each.
    Optionally runs a segmentation model.
    """
    if phase not in PHASES:
        raise HTTPException(400, f"Unknown phase: {phase}")

    # ── Load image ───────────────────────────────────────────────────────────
    try:
        raw = await image.read()
        pil_image = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Invalid image file.")

    # ── Run all classifiers ──────────────────────────────────────────────────
    model_results = []

    for clf_name in CLASSIFIERS:
        try:
            model = load_classifier(clf_name, phase)
            if model is None:
                # Checkpoint not available — skip silently
                logger.info(f"Skipping {clf_name}: checkpoint not available for phase={phase}")
                continue

            clf_result = run_classifier(model, pil_image, clf_name, phase)

            # Locate predicted class index for XAI targeting
            classes   = get_classes_for_model(clf_name, phase)
            class_idx = next(
                (i for i, c in enumerate(classes) if c == clf_result["top_class"]),
                None,
            )

            # Explainability
            xai      = generate_explainability(model, pil_image, clf_name, class_idx)
            is_vit   = clf_name in VIT_MODELS
            xai_b64  = xai.get("attention") if is_vit else xai.get("gradcam")
            xai_type = "attention" if is_vit else "gradcam"

            model_results.append({
                "model_name":     clf_name,
                "label":          CLASSIFIER_LABELS.get(clf_name, clf_name),
                "top_class":      clf_result["top_class"],
                "top_confidence": clf_result["top_confidence"],
                "top5":           clf_result["top5"],
                "xai_b64":        xai_b64,
                "xai_type":       xai_type,
            })

        except Exception as e:
            logger.error(f"Benchmark error [{clf_name}]: {e}", exc_info=True)
            model_results.append({
                "model_name": clf_name,
                "label":      CLASSIFIER_LABELS.get(clf_name, clf_name),
                "error":      str(e),
            })

    response: dict = {"models": model_results}

    # ── Segmentation ─────────────────────────────────────────────────────────
    if seg_model and seg_model != "none":
        if seg_model not in SEGMENTATION_MODELS:
            response["seg_error"] = f"Unknown segmentation model: {seg_model}"
        else:
            seg_result = run_segmentation(seg_model, pil_image)
            if seg_result is None:
                response["seg_error"] = (
                    f"{SEGMENTATION_MODELS[seg_model]} checkpoint not available. "
                    "Please add the .pth file to checkpoints/."
                )
            else:
                response["seg_model"]     = seg_result.get("model")
                response["num_instances"] = seg_result.get("num_instances")
                response["mask_b64"]      = seg_result.get("mask_b64")
                response["overlay_b64"]   = seg_result.get("overlay_b64")

    return JSONResponse(response)


# ─── Legacy single-model predict endpoint (kept for compatibility) ─────────────

@app.post("/predict")
async def predict(
    image:           UploadFile = File(...),
    classifier_name: str        = Form(...),
    phase:           str        = Form(...),
    seg_model:       str        = Form("none"),
):
    if classifier_name not in CLASSIFIERS:
        raise HTTPException(400, f"Unknown classifier: {classifier_name}")
    if classifier_name not in PHASE_AGNOSTIC_MODELS and phase not in PHASES:
        raise HTTPException(400, f"Unknown phase: {phase}")

    try:
        raw = await image.read()
        pil_image = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Invalid image file.")

    response: dict = {}

    model = load_classifier(classifier_name, phase)
    if model is None:
        raise HTTPException(503, f"Checkpoint not found for {classifier_name} [{phase}].")

    clf_result = run_classifier(model, pil_image, classifier_name, phase)
    response.update(clf_result)

    classes   = get_classes_for_model(classifier_name, phase)
    class_idx = next(
        (i for i, c in enumerate(classes) if c == clf_result["top_class"]),
        None,
    )

    xai = generate_explainability(model, pil_image, classifier_name, class_idx)
    response["gradcam_b64"]   = xai.get("gradcam")
    response["attention_b64"] = xai.get("attention")

    if seg_model and seg_model != "none":
        if seg_model not in SEGMENTATION_MODELS:
            response["seg_error"] = f"Unknown segmentation model: {seg_model}"
        else:
            seg_result = run_segmentation(seg_model, pil_image)
            if seg_result is None:
                response["seg_error"] = (
                    f"{SEGMENTATION_MODELS[seg_model]} checkpoint not available. "
                    "Please add the .pth file to checkpoints/."
                )
            else:
                response["seg_model"]     = seg_result.get("model")
                response["num_instances"] = seg_result.get("num_instances")
                response["mask_b64"]      = seg_result.get("mask_b64")
                response["overlay_b64"]   = seg_result.get("overlay_b64")

    return JSONResponse(response)
