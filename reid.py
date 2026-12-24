# ============================================================
# reid.py
# Vehicle Re-ID Feature Extraction
# ResNet18 -> 512-D normalized appearance embedding
#
# Compatible with the existing detect.py.
#
# Important:
#   - Invalid extraction returns None, not a zero vector.
#   - Similarity is cosine similarity in [-1, 1].
#   - Valid embeddings are L2-normalized.
# ============================================================

import cv2
import numpy as np
import torch
from torchvision import models, transforms


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Re-ID running on:", device)

if device.type == "cuda":
    try:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass


# ============================================================
# MODEL
# ============================================================

print("Loading Re-ID model...")

try:
    weights = models.ResNet18_Weights.DEFAULT
    base_model = models.resnet18(weights=weights)
except Exception as exc:
    raise RuntimeError(
        "Unable to load pretrained ResNet18 Re-ID model. "
        f"Original error: {exc}"
    ) from exc

# Remove ImageNet classifier.
model = torch.nn.Sequential(
    *list(base_model.children())[:-1]
)

model = model.to(device)
model.eval()

FEATURE_SIZE = 512

print(
    f"Re-ID model loaded: ResNet18, {FEATURE_SIZE}-D embedding"
)


# ============================================================
# PREPROCESSING
# ============================================================

transform = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


# ============================================================
# FEATURE VALIDATION
# ============================================================

def is_valid_feature(feature):
    if feature is None:
        return False

    try:
        arr = np.asarray(
            feature,
            dtype=np.float32
        ).reshape(-1)
    except Exception:
        return False

    if arr.size != FEATURE_SIZE:
        return False

    if not np.all(np.isfinite(arr)):
        return False

    return float(np.linalg.norm(arr)) > 1e-8


def normalize_feature(feature):
    """
    Return a valid 512-D unit vector.

    Returns None for invalid/empty/zero vectors.
    """
    if feature is None:
        return None

    try:
        arr = np.asarray(
            feature,
            dtype=np.float32
        ).reshape(-1)
    except Exception:
        return None

    if arr.size != FEATURE_SIZE:
        return None

    if not np.all(np.isfinite(arr)):
        return None

    norm = float(np.linalg.norm(arr))

    if norm <= 1e-8:
        return None

    return (
        arr / norm
    ).astype(
        np.float32,
        copy=False
    )


def empty_feature():
    """
    Backward-compatible helper.

    A failed Re-ID extraction is represented by None.
    A zero vector must never be used as a real embedding.
    """
    return None


# ============================================================
# PREPROCESSING
# ============================================================

def preprocess_vehicle(vehicle_crop):
    if vehicle_crop is None:
        return None

    if not isinstance(vehicle_crop, np.ndarray):
        return None

    if vehicle_crop.size == 0:
        return None

    if vehicle_crop.ndim != 3:
        return None

    if vehicle_crop.shape[2] != 3:
        return None

    try:
        rgb = cv2.cvtColor(
            vehicle_crop,
            cv2.COLOR_BGR2RGB
        )

        rgb = cv2.resize(
            rgb,
            (224, 224),
            interpolation=cv2.INTER_LINEAR
        )

        rgb = np.ascontiguousarray(rgb)

        tensor = transform(rgb)

        if not isinstance(
            tensor,
            torch.Tensor
        ):
            return None

        tensor = tensor.unsqueeze(0).to(
            device,
            non_blocking=True
        )

        if device.type == "cuda":
            try:
                tensor = tensor.contiguous(
                    memory_format=torch.channels_last
                )
            except Exception:
                tensor = tensor.contiguous()

        return tensor

    except Exception as exc:
        print(
            "Re-ID preprocessing error:",
            exc
        )
        return None


# ============================================================
# MODEL INFERENCE
# ============================================================

@torch.inference_mode()
def _extract_from_tensor(tensor):
    if tensor is None:
        return None

    try:
        feature = model(tensor)
        feature = feature.flatten(1)

        feature = (
            feature[0]
            .detach()
            .float()
            .cpu()
            .numpy()
        )

        return normalize_feature(feature)

    except Exception as exc:
        print(
            "Re-ID inference error:",
            exc
        )
        return None


# ============================================================
# FEATURE EXTRACTION
# ============================================================

@torch.inference_mode()
def extract_features(vehicle_crop):
    """
    Extract a normalized 512-D appearance feature.

    Original + horizontal flip are averaged. This keeps the
    public API unchanged while making the representation a
    little less sensitive to small viewpoint differences.
    """
    if vehicle_crop is None:
        return None

    if not isinstance(vehicle_crop, np.ndarray):
        return None

    if vehicle_crop.size == 0:
        return None

    try:
        tensor = preprocess_vehicle(
            vehicle_crop
        )

        feature_original = _extract_from_tensor(
            tensor
        )

        if feature_original is None:
            return None

        # Test a horizontally flipped view as a second
        # appearance sample.
        flipped = cv2.flip(
            vehicle_crop,
            1
        )

        flipped_tensor = preprocess_vehicle(
            flipped
        )

        feature_flipped = _extract_from_tensor(
            flipped_tensor
        )

        if feature_flipped is None:
            return feature_original

        combined = (
            feature_original +
            feature_flipped
        ) * 0.5

        return normalize_feature(
            combined
        )

    except Exception as exc:
        print(
            "Re-ID Error:",
            exc
        )
        return None


# ============================================================
# SIMILARITY
# ============================================================

def feature_similarity(feature1, feature2):
    """
    Cosine similarity between two valid normalized features.

    Returns 0.0 when either feature is unavailable.
    """
    f1 = normalize_feature(feature1)
    f2 = normalize_feature(feature2)

    if f1 is None or f2 is None:
        return 0.0

    try:
        similarity = float(
            np.dot(f1, f2)
        )

        if not np.isfinite(similarity):
            return 0.0

        return float(
            np.clip(
                similarity,
                -1.0,
                1.0
            )
        )

    except Exception:
        return 0.0


def get_feature_dimension():
    return FEATURE_SIZE


# ============================================================
# TEST
# ============================================================

def test_reid():
    dummy = np.full(
        (224, 224, 3),
        128,
        dtype=np.uint8
    )

    feature = extract_features(
        dummy
    )

    if feature is None:
        return {
            "device": str(device),
            "feature_dimension": 0,
            "feature_norm": 0.0,
            "valid": False,
        }

    return {
        "device": str(device),
        "feature_dimension": int(
            feature.shape[0]
        ),
        "feature_norm": float(
            np.linalg.norm(feature)
        ),
        "valid": True,
    }


print(
    f"✅ Re-ID ready "
    f"(ResNet18, {FEATURE_SIZE}-D embedding)"
)
