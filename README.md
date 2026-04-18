# 🌿 Plant Disease Detection & Segmentation

A production-ready **computer vision pipeline** for plant disease detection combining:

- **Multi-model classification** (MobileNet, EfficientNet, ResNet, ViT)
- **Explainability** (Grad-CAM, Attention Maps)
- **Instance segmentation** (Mask R-CNN, U-Net, DeepLabV3+)
- **Interactive web interface** (FastAPI + modern UI)

---

## Project Structure

```
plant_disease/
│
├── app/                                  # FastAPI web application (LeafScan AI)
│   ├── main.py                           # API entrypoints: /, /models, /predict, /benchmark
│   ├── requirements.txt                  # Python dependencies
│   ├── checkpoints/                      # Trained model weights (.pth files)
│   ├── models/
│   │   ├── classifier.py                 # Classification model loader & inference
│   │   ├── explainability.py             # Grad-CAM & Attention Map generation
│   │   └── segmentor.py                  # Segmentation model loader & inference
│   ├── static/                           # CSS, JS, assets
│   └── templates/
│       └── index.html                    # Single-page benchmark UI
│
├── disease_classification_notebooks/     # Classification training & experiments
│   ├── benchmark_4_models.ipynb          # Full benchmark: MobileNet, EfficientNet, ResNet, ViT
│   ├── efficientnetv2b0.ipynb            # EfficientNet-V2-B0 fine-tuning
│   └── DinoV2.ipynb                      # DINOv2 self-supervised experiments
│
├── disease_segmentation_notebooks/       # Segmentation training & experiments
│   └── benchmark_seg_3_models.ipynb      # U-Net · DeepLabV3+ · Mask R-CNN pipeline
│
└── README.md                             # This file
```

---

## Models

### Classification

| Model | Architecture | XAI Method | Dataset |
|-------|-------------|------------|---------|
| MobileNet-V3 | MobileNetV3-Large | Grad-CAM | PlantVillage / PlantDoc |
| EfficientNet-B0 | EfficientNet-B0 | Grad-CAM | PlantVillage / PlantDoc |
| ResNet-50 | ResNet-50 | Grad-CAM | PlantVillage / PlantDoc |
| ViT-B/16 | Vision Transformer | Attention Maps | PlantVillage / PlantDoc |
| Final Model | Ensemble / Best | Grad-CAM | PlantVillage / PlantDoc |

**Training phases:**
- `phase2_pv` — PlantVillage (controlled lab conditions)
- `phase3_pd` — PlantDoc (real-world field conditions)

### Segmentation

| Model | Type | Backbone | Notes |
|-------|------|----------|-------|
| **Mask R-CNN** | Instance segmentation | ResNet-50-FPN v2 | Per-lesion masks + bounding boxes + confidence |
| **U-Net** | Semantic segmentation | EfficientNet-B4 / ResNet | Binary mask (disease vs. background) |
| **DeepLabV3+** | Semantic segmentation | ResNet / Xception | High-resolution semantic masks |

---

## Running the Web App

### 1. Install dependencies

```bash
cd app
pip install -r requirements.txt
```

### 2. Add model checkpoints

Place your trained `.pth` files inside `app/checkpoints/`:

```
checkpoints/
├── mobilenet_v3_large_phase2_pv.pth
├── mobilenet_v3_large_phase3_pd.pth
├── efficientnet_b0_phase2_pv.pth
├── efficientnet_b0_phase3_pd.pth
├── resnet50_phase2_pv.pth
├── resnet50_phase3_pd.pth
├── vit_b_16_phase2_pv.pth
├── vit_b_16_phase3_pd.pth
├── final_model.pth                  # phase-agnostic ensemble
└── best_maskrcnn.pth                # Mask R-CNN segmentation
```

### 3. Start the server

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Then open **http://localhost:8000** in your browser.

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET`  | `/` | Serve the benchmark UI |
| `GET`  | `/models` | List available models & checkpoint status |
| `POST` | `/benchmark` | Run **all** classifiers in parallel + optional segmentation |
| `POST` | `/predict` | Run a **single** classifier + optional segmentation (legacy) |

### `POST /benchmark` — Request

| Field | Type | Description |
|-------|------|-------------|
| `image` | file | Leaf image (JPG/PNG) |
| `phase` | string | `phase2_pv` or `phase3_pd` |
| `seg_model` | string | `maskrcnn`, `unet`, `deeplabv3plus`, or `none` |

### `POST /benchmark` — Response

```json
{
  "models": [
    {
      "model_name": "resnet50",
      "label": "ResNet-50",
      "top_class": "Tomato___Late_blight",
      "top_confidence": 0.94,
      "top5": [...],
      "xai_b64": "<base64 Grad-CAM image>",
      "xai_type": "gradcam"
    }
  ],
  "seg_model": "Mask R-CNN",
  "num_instances": 3,
  "mask_b64": "<base64 mask image>",
  "overlay_b64": "<base64 overlay image>"
}
```

---

## Notebooks

### `disease_classification_notebooks/benchmark_4_models.ipynb`
End-to-end classification benchmark:
- Data loading & augmentation
- Transfer learning fine-tuning for 4 architectures
- Grad-CAM & Attention Map visualization
- Cross-model accuracy comparison

### `disease_classification_notebooks/efficientnetv2b0.ipynb`
Dedicated EfficientNet-V2-B0 fine-tuning with learning rate scheduling and early stopping.

### `disease_classification_notebooks/DinoV2.ipynb`
Experiments with DINOv2 self-supervised pre-trained features as a classification backbone.

### `disease_segmentation_notebooks/benchmark_seg_3_models.ipynb`
Three complete segmentation pipelines in a single notebook:

| Section | Algorithm | Key features |
|---------|-----------|-------------|
| Sections 1–17 | **U-Net** (EfficientNet-B4 encoder) | Semantic segmentation, Dice+BCE loss, architecture sweep |
| Sections M-1–M-18 | **Mask R-CNN** (ResNet-50-FPN v2) | Instance segmentation, AP50 metric, checkpoint/resume |

---

## Training Tips

### Mask R-CNN
- `BATCH_SIZE = 2` is the default; reduce to `1` if you get OOM errors on GPU.
- Enable `MIXED_PREC = True` for ~2× speedup on T4/V100 GPUs.
- Set `RESUME_CKPT` to a checkpoint path (or leave `None`) to auto-resume from the latest `resume_epoch_*.pth` file.
- Use `MODEL_VERSION = "v2"` (default) for the improved 2022 variant.

### U-Net / smp models
- Swap `CFG.ARCHITECTURE` between `Unet`, `UnetPlusPlus`, `DeepLabV3Plus`, `FPN` with zero code changes.
- Swap `CFG.ENCODER` for different backbones (`resnet34`, `efficientnet-b4`, `resnet50`, etc.).

---

## Key Dependencies

| Package | Purpose |
|---------|---------|
| `torch >= 2.0` | Deep learning framework |
| `torchvision >= 0.15` | Mask R-CNN, pretrained models |
| `segmentation-models-pytorch` | U-Net / DeepLabV3+ with pretrained encoders |
| `fastapi 0.111` | REST API backend |
| `uvicorn` | ASGI server |
| `opencv-python` | Image processing & connected components |
| `Pillow` | Image I/O |
| `scikit-learn` | Train/val/test splits |

---

## Scientific References

- **Ronneberger et al. (2015)** — *U-Net: Convolutional Networks for Biomedical Image Segmentation*
- **He et al. (2017)** — *Mask R-CNN* (ICCV 2017)
- **Lin et al. (2017)** — *Feature Pyramid Networks for Object Detection*
- **Mohanty et al. (2016)** — *Using Deep Learning for Image-Based Plant Disease Detection* (Frontiers in Plant Science)
- **Dosovitskiy et al. (2020)** — *An Image is Worth 16×16 Words: Transformers for Image Recognition at Scale*
- **Selvaraju et al. (2017)** — *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*
- **Buslaev et al. (2020)** — *Albumentations: Fast and Flexible Image Augmentations*

---

## Authors

ZOUAK Douae,
OUALI Yassine,
SQUALLI EL HOUSSAINI Hachem
