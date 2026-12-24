# ============================================================
# color_classifier.py
# Vehicle Color Classification - EfficientNet-B4
# Optimized for inference speed while retaining the current
# model and real probability output.
# ============================================================

import os
import time

import cv2
import yaml
import timm
import torch
import numpy as np

import albumentations as A
from albumentations.pytorch import ToTensorV2


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, "config.yaml")
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pth")
DEBUG_DIR = os.path.join(BASE_DIR, "debug_color_crops")


# ============================================================
# DEBUG
# ============================================================

DEBUG_SAVE_CROPS = False
DEBUG_MAX_SAVES = 100
_debug_save_count = 0


def set_color_debug(enabled=True, save_dir=None):
    global DEBUG_SAVE_CROPS
    global DEBUG_DIR

    DEBUG_SAVE_CROPS = bool(enabled)

    if save_dir is not None:
        DEBUG_DIR = save_dir

    if DEBUG_SAVE_CROPS:
        os.makedirs(DEBUG_DIR, exist_ok=True)
        print(
            f"Color crop debugging enabled: {DEBUG_DIR}"
        )


def _save_debug_image(image, name):
    global _debug_save_count

    if not DEBUG_SAVE_CROPS:
        return

    if not isinstance(image, np.ndarray) or image.size == 0:
        return

    if _debug_save_count >= DEBUG_MAX_SAVES:
        return

    try:
        os.makedirs(DEBUG_DIR, exist_ok=True)
        filename = (
            f"{_debug_save_count:04d}_"
            f"{int(time.time() * 1000)}_"
            f"{name}.jpg"
        )
        cv2.imwrite(
            os.path.join(DEBUG_DIR, filename),
            image
        )
        _debug_save_count += 1
    except Exception as exc:
        print("Debug crop save error:", exc)


# ============================================================
# CONFIG / DEVICE
# ============================================================

if not os.path.exists(CONFIG_PATH):
    raise FileNotFoundError(
        f"Config file not found:\n{CONFIG_PATH}"
    )

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    cfg = yaml.safe_load(file)


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Color classifier running on:", device)

if device.type == "cuda":
    try:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass


# ============================================================
# MODEL CONFIGURATION
# ============================================================

MODEL_NAME = cfg.get("model_name", "efficientnet_b4")
NUM_CLASSES = int(cfg.get("num_classes", 14))
DROP_RATE = float(cfg.get("drop_rate", 0.4))


# ============================================================
# MODEL
# ============================================================

print("Loading vehicle color model...")

model = timm.create_model(
    MODEL_NAME,
    pretrained=False,
    num_classes=NUM_CLASSES,
    drop_rate=DROP_RATE,
)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Vehicle color model not found:\n{MODEL_PATH}"
    )

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=False,
)

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    state_dict = checkpoint["model_state_dict"]
else:
    state_dict = checkpoint

try:
    model.load_state_dict(
        state_dict,
        strict=True
    )
except RuntimeError as exc:
    raise RuntimeError(
        "Unable to load the vehicle color model.\n"
        f"Model: {MODEL_NAME}\n"
        f"Checkpoint: {MODEL_PATH}\n\n"
        f"{exc}"
    ) from exc

model = model.to(device)
model.eval()

USE_FP16 = device.type == "cuda"

if USE_FP16:
    try:
        model = model.half()
        print("Color classifier FP16 inference enabled.")
    except Exception:
        USE_FP16 = False


# ============================================================
# CLASSES
# ============================================================

COLOR_CLASSES = [
    "beige",
    "black",
    "blue",
    "brown",
    "gold",
    "green",
    "grey",
    "orange",
    "pink",
    "purple",
    "red",
    "silver",
    "white",
    "yellow",
]

if len(COLOR_CLASSES) != NUM_CLASSES:
    raise ValueError(
        "Color class count does not match model configuration. "
        f"Model expects {NUM_CLASSES}, "
        f"but COLOR_CLASSES contains {len(COLOR_CLASSES)}."
    )


# ============================================================
# PREPROCESSING
# ============================================================

transform = A.Compose([
    A.Resize(
        380,
        380,
        interpolation=cv2.INTER_AREA
    ),
    A.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    ),
    ToTensorV2(),
])


# ============================================================
# SETTINGS
# ============================================================

UNKNOWN_COLOR = "Unknown"
MIN_CROP_SIZE = 32

# The first crop is not allowed to end prediction early.
# The body view is important for blue/grey confusion.

MODEL_FULL_WEIGHT = 0.30
MODEL_BODY_WEIGHT = 0.70


# ============================================================
# CONFIDENCE
# ============================================================

def get_confidence_level(confidence):
    confidence = float(confidence)

    if confidence >= 0.75:
        return "HIGH"
    if confidence >= 0.50:
        return "MEDIUM"
    if confidence >= 0.30:
        return "LOW"
    return "VERY LOW"


# ============================================================
# CROPPING
# ============================================================

def trim_vehicle_crop(image):
    if image is None or not isinstance(image, np.ndarray):
        return image

    if image.size == 0:
        return image

    height, width = image.shape[:2]

    if height < MIN_CROP_SIZE or width < MIN_CROP_SIZE:
        return image

    left = int(width * 0.04)
    right = int(width * 0.04)
    top = int(height * 0.03)
    bottom = int(height * 0.03)

    trimmed = image[
        top:height - bottom,
        left:width - right
    ]

    return trimmed if trimmed.size else image


def improve_dark_regions(image):
    if image is None or not isinstance(image, np.ndarray):
        return image

    if image.size == 0:
        return image

    try:
        hsv = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2HSV
        )

        h, s, v = cv2.split(hsv)
        mean_value = float(np.mean(v))

        if mean_value < 75:
            v = cv2.convertScaleAbs(
                v,
                alpha=1.15,
                beta=12
            )

            return cv2.cvtColor(
                cv2.merge((h, s, v)),
                cv2.COLOR_HSV2BGR
            )

        return image

    except Exception:
        return image


def create_color_crops(vehicle_crop):
    if vehicle_crop is None:
        return []

    if not isinstance(vehicle_crop, np.ndarray):
        return []

    if vehicle_crop.size == 0:
        return []

    vehicle_crop = trim_vehicle_crop(vehicle_crop)
    height, width = vehicle_crop.shape[:2]

    if width < MIN_CROP_SIZE or height < MIN_CROP_SIZE:
        return [vehicle_crop]

    # Full view for general classification.
    full = vehicle_crop

    # Main painted body view. This is deliberately lower than the
    # previous center-only crop so windows have less influence.
    x1 = int(width * 0.10)
    x2 = int(width * 0.90)
    y1 = int(height * 0.25)
    y2 = int(height * 0.92)

    body = vehicle_crop[
        y1:y2,
        x1:x2
    ]

    crops = [full]

    if (
        body.size != 0
        and body.shape[0] >= MIN_CROP_SIZE
        and body.shape[1] >= MIN_CROP_SIZE
    ):
        crops.append(body)

    if DEBUG_SAVE_CROPS:
        for index, crop in enumerate(crops):
            _save_debug_image(crop, f"crop_{index}")

    return crops


# ============================================================
# TENSOR PREPARATION
# ============================================================

def prepare_tensor(image):
    if image is None or not isinstance(image, np.ndarray):
        return None

    if image.size == 0:
        return None

    try:
        processed = improve_dark_regions(image)
        if processed is None or processed.size == 0:
            return None

        rgb = cv2.cvtColor(
            processed,
            cv2.COLOR_BGR2RGB
        )

        tensor = transform(image=rgb)["image"]
        if not isinstance(tensor, torch.Tensor):
            return None

        tensor = tensor.unsqueeze(0).to(
            device,
            non_blocking=True
        )

        if USE_FP16:
            tensor = tensor.half()

        return tensor

    except Exception as exc:
        print("Color preprocessing error:", exc)
        return None


# ============================================================
# MODEL PREDICTION
# ============================================================

@torch.inference_mode()
def predict_tensor(tensor):
    if tensor is None:
        return None

    try:
        logits = model(tensor)
        return torch.softmax(
            logits.float(),
            dim=1
        )
    except Exception as exc:
        print("Color inference error:", exc)
        return None


# ============================================================
# HSV SUPPORT - WEAK SIGNAL ONLY
# ============================================================

def get_hsv_support(vehicle_crop):
    """
    Weak visual support only. It does not replace the model
    and does not artificially set confidence.
    """
    support = np.zeros(
        NUM_CLASSES,
        dtype=np.float32
    )

    if (
        vehicle_crop is None
        or not isinstance(vehicle_crop, np.ndarray)
        or vehicle_crop.size == 0
    ):
        return support

    try:
        h, w = vehicle_crop.shape[:2]

        x1 = int(w * 0.10)
        x2 = int(w * 0.90)
        y1 = int(h * 0.25)
        y2 = int(h * 0.95)

        body = vehicle_crop[y1:y2, x1:x2]
        if body.size == 0:
            body = vehicle_crop

        hsv = cv2.cvtColor(
            body,
            cv2.COLOR_BGR2HSV
        )

        hue = hsv[:, :, 0]
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]

        chromatic = (
            (sat >= 60)
            &
            (val >= 45)
        )

        if np.count_nonzero(chromatic) < 100:
            return support

        hue_values = hue[chromatic]

        ratios = {
            "red": float(np.mean((hue_values <= 10) | (hue_values >= 170))),
            "orange": float(np.mean((hue_values > 10) & (hue_values <= 22))),
            "yellow": float(np.mean((hue_values > 22) & (hue_values <= 38))),
            "green": float(np.mean((hue_values > 38) & (hue_values <= 88))),
            "blue": float(np.mean((hue_values > 88) & (hue_values <= 135))),
            "purple": float(np.mean((hue_values > 135) & (hue_values <= 155))),
            "pink": float(np.mean((hue_values > 155) & (hue_values < 170))),
        }

        for color_name, ratio in ratios.items():
            support[COLOR_CLASSES.index(color_name)] = ratio

        total = float(support.sum())
        if total > 0:
            support /= total

    except Exception:
        pass

    return support


# ============================================================
# REFINED COLOR PROBABILITIES
# ============================================================

@torch.inference_mode()
def get_refined_color_probabilities(vehicle_crop):
    if vehicle_crop is None:
        return None, False

    if not isinstance(vehicle_crop, np.ndarray):
        return None, False

    if vehicle_crop.size == 0:
        return None, False

    crops = create_color_crops(vehicle_crop)
    if not crops:
        return None, False

    probability_vectors = []

    # Only two views are normally generated, which is much faster
    # than the previous four-view pipeline.
    for crop in crops:
        tensor = prepare_tensor(crop)
        probabilities = predict_tensor(tensor)
        if probabilities is not None:
            probability_vectors.append(probabilities[0])

    if not probability_vectors:
        return None, False

    if len(probability_vectors) == 1:
        fused = probability_vectors[0].unsqueeze(0)
        return fused, False

    # Full + body fusion.
    fused = (
        probability_vectors[0] * MODEL_FULL_WEIGHT
        +
        probability_vectors[1] * MODEL_BODY_WEIGHT
    )

    # Weak HSV support only when the body contains a clear chromatic signal.
    hsv_support = get_hsv_support(vehicle_crop)
    strongest_hsv = float(hsv_support.max())

    if strongest_hsv >= 0.30:
        fused_np = fused.detach().cpu().numpy().astype(np.float32)
        fused_np += hsv_support * 0.08
        fused_np /= max(float(fused_np.sum()), 1e-8)
        fused = torch.from_numpy(fused_np).to(device).unsqueeze(0)
    else:
        fused = fused.unsqueeze(0)
        fused = fused / fused.sum(dim=1, keepdim=True)

    return fused, True


# ============================================================
# TOP-1
# ============================================================

@torch.inference_mode()
def predict_color_with_refinement(vehicle_crop):
    probabilities, used_refinement = (
        get_refined_color_probabilities(vehicle_crop)
    )

    if probabilities is None:
        return {
            "color": UNKNOWN_COLOR,
            "confidence": 0.0,
            "confidence_level": "VERY LOW",
            "used_refinement": False,
        }

    confidence, prediction = torch.max(
        probabilities,
        dim=1
    )

    confidence_value = float(confidence.item())
    predicted_index = int(prediction.item())

    if predicted_index < 0 or predicted_index >= len(COLOR_CLASSES):
        return {
            "color": UNKNOWN_COLOR,
            "confidence": 0.0,
            "confidence_level": "VERY LOW",
            "used_refinement": used_refinement,
        }

    return {
        "color": COLOR_CLASSES[predicted_index],
        "confidence": confidence_value,
        "confidence_level": get_confidence_level(confidence_value),
        "used_refinement": used_refinement,
    }


# ============================================================
# PUBLIC API
# ============================================================

def detect_vehicle_color(vehicle_crop):
    return predict_color_with_refinement(
        vehicle_crop
    )["color"]


def detect_vehicle_color_with_confidence(vehicle_crop):
    result = predict_color_with_refinement(
        vehicle_crop
    )

    return {
        "color": result["color"],
        "confidence": round(
            float(result["confidence"]),
            4
        ),
        "confidence_level": result["confidence_level"],
        "used_refinement": result["used_refinement"],
    }


def get_top5_color_predictions(vehicle_crop):
    probabilities, _ = (
        get_refined_color_probabilities(vehicle_crop)
    )

    if probabilities is None:
        return []

    values, indices = torch.topk(
        probabilities[0],
        k=min(5, len(COLOR_CLASSES))
    )

    results = []

    for value, index in zip(values.tolist(), indices.tolist()):
        class_index = int(index)

        if class_index < 0 or class_index >= len(COLOR_CLASSES):
            continue

        results.append({
            "color": COLOR_CLASSES[class_index],
            "confidence": round(float(value), 4),
        })

    return results


def test_color_classifier():
    dummy_image = np.zeros(
        (380, 380, 3),
        dtype=np.uint8
    )

    return detect_vehicle_color_with_confidence(
        dummy_image
    )


print("============================================================")
print("Vehicle Color Model Loaded")
print(f"Model: {MODEL_NAME}")
print(f"Color classes: {len(COLOR_CLASSES)}")
print("Fast full + body color inference enabled")
print("Body-focused fusion helps blue/grey confusion")
print("Real model probabilities preserved")
print("============================================================")