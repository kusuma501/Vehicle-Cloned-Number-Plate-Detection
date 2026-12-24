# ============================================================
# ocr.py
# General License Plate OCR
# Optimized PaddleOCR wrapper
# ============================================================

import os
import re
import json

import cv2
import numpy as np

from paddleocr import PaddleOCR


# ============================================================
# Paddle Configuration
# ============================================================

os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "0")

OCR_DEVICE = "cpu"
RECOGNITION_MODEL = "latin_PP-OCRv5_mobile_rec"


# ============================================================
# OCR MODEL
# ============================================================

print("Loading PaddleOCR...")

try:
    ocr = PaddleOCR(
        text_detection_model_name="PP-OCRv5_mobile_det",
        text_recognition_model_name=RECOGNITION_MODEL,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        device=OCR_DEVICE,
        enable_mkldnn=False,
        cpu_threads=max(
            1,
            min(8, os.cpu_count() or 4)
        ),
    )
except Exception as exc:
    raise RuntimeError(
        f"Unable to initialize PaddleOCR: {exc}"
    ) from exc

print("PaddleOCR loaded successfully.")


# ============================================================
# TEXT CLEANING
# ============================================================

def clean_text(text):
    if text is None:
        return ""

    text = str(text).upper().strip()
    text = text.replace("-", " ")
    text = text.replace("_", " ")
    text = text.replace("|", " ")
    text = re.sub(r"[^A-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_plate(text):
    text = clean_text(text)
    if not text:
        return ""
    return re.sub(r"\s+", "", text)


def valid_plate(text):
    if not text:
        return False

    text = normalize_plate(text)
    text = text.replace("INDIA", "")
    text = text.replace("IND", "")

    if len(text) < 4:
        return False

    if text.isdigit():
        return False

    return bool(
        re.search(r"[A-Z]", text)
        and
        re.search(r"[0-9]", text)
    )


# ============================================================
# PREPROCESSING
# ============================================================

def preprocess_plate(image):
    if image is None or not isinstance(image, np.ndarray):
        return None

    if image.size == 0:
        return None

    try:
        if len(image.shape) == 2:
            processed = cv2.cvtColor(
                image,
                cv2.COLOR_GRAY2BGR
            )
        elif len(image.shape) == 3:
            if image.shape[2] == 1:
                processed = cv2.cvtColor(
                    image,
                    cv2.COLOR_GRAY2BGR
                )
            elif image.shape[2] >= 3:
                processed = image
            else:
                return None
        else:
            return None

        height, width = processed.shape[:2]

        if width < 180:
            scale = 180.0 / float(max(width, 1))
            processed = cv2.resize(
                processed,
                (
                    int(width * scale),
                    int(height * scale)
                ),
                interpolation=cv2.INTER_CUBIC
            )

        # A single mild blur is sufficient for the current OCR pipeline.
        processed = cv2.GaussianBlur(
            processed,
            (3, 3),
            0
        )

        return processed

    except Exception as exc:
        print(
            "Plate preprocessing error:",
            exc
        )
        return image


# ============================================================
# RESULT PARSING
# ============================================================

def extract_candidates(result):
    candidates = []
    if result is None:
        return candidates

    # PaddleOCR 3.x JSON path.
    try:
        result_data = None

        if hasattr(result, "json"):
            result_data = result.json
            if callable(result_data):
                result_data = result_data()

        if isinstance(result_data, str):
            result_data = json.loads(result_data)

        if isinstance(result_data, dict):
            inner = result_data.get("res")
            if isinstance(inner, dict):
                result_data = inner

        if isinstance(result_data, dict):
            texts = result_data.get("rec_texts") or []
            scores = result_data.get("rec_scores") or []

            for index, text in enumerate(texts):
                try:
                    confidence = float(scores[index]) if index < len(scores) else 0.0
                except Exception:
                    confidence = 0.0

                candidates.append({
                    "text": str(text),
                    "confidence": confidence,
                })

            if candidates:
                return candidates

    except Exception as exc:
        print(
            "PaddleOCR result parsing warning:",
            exc
        )

    # Attribute fallback.
    try:
        texts = getattr(result, "rec_texts", None)
        scores = getattr(result, "rec_scores", None)

        if texts is not None:
            scores = scores or []

            for index, text in enumerate(texts):
                try:
                    confidence = float(scores[index]) if index < len(scores) else 0.0
                except Exception:
                    confidence = 0.0

                candidates.append({
                    "text": str(text),
                    "confidence": confidence,
                })

    except Exception:
        pass

    return candidates


# ============================================================
# OCR INFERENCE
# ============================================================

def run_ocr(image):
    if image is None or not isinstance(image, np.ndarray):
        return []
    if image.size == 0:
        return []

    try:
        results = ocr.predict(image)
    except Exception as exc:
        print(
            "PaddleOCR inference error:",
            exc
        )
        return []

    candidates = []

    try:
        for result in results:
            candidates.extend(
                extract_candidates(result)
            )
    except Exception as exc:
        print(
            "PaddleOCR result handling error:",
            exc
        )
        return []

    return candidates


# ============================================================
# QUALITY
# ============================================================

def candidate_quality(text, confidence):
    normalized = normalize_plate(text)
    if not normalized:
        return -1.0

    score = float(confidence)

    if 5 <= len(normalized) <= 12:
        score += 0.10

    if valid_plate(normalized):
        score += 0.50

    if re.search(r"[A-Z]", normalized):
        score += 0.05

    if re.search(r"[0-9]", normalized):
        score += 0.05

    return score


# ============================================================
# MULTI-LINE COMBINATION
# ============================================================

def combine_plate_candidates(candidates):
    if not candidates:
        return ""

    cleaned = []

    for candidate in candidates:
        text = clean_text(candidate.get("text", ""))
        confidence = float(candidate.get("confidence", 0.0))
        if not text:
            continue

        normalized = normalize_plate(text)
        if len(normalized) < 2:
            continue

        if normalized in ("IND", "INDIA"):
            continue

        cleaned.append({
            "text": text,
            "normalized": normalized,
            "confidence": confidence,
        })

    if not cleaned:
        return ""

    ordered = [
        item for item in cleaned
        if item["confidence"] >= 0.20
    ]

    if len(ordered) >= 2:
        combined = "".join(
            item["normalized"]
            for item in ordered
        )

        combined = combined.replace("INDIA", "")
        combined = combined.replace("IND", "")

        if (
            4 <= len(combined) <= 14
            and not combined.isdigit()
            and re.search(r"[A-Z]", combined)
            and re.search(r"[0-9]", combined)
        ):
            return combined

    return ""


# ============================================================
# MAIN OCR
# ============================================================

def read_number_plate(plate_img):
    if plate_img is None or not isinstance(plate_img, np.ndarray):
        return "Unknown"

    if plate_img.size == 0:
        return "Unknown"

    height, width = plate_img.shape[:2]
    if width < 30 or height < 10:
        return "Unknown"

    processed = preprocess_plate(plate_img)
    if processed is None:
        return "Unknown"

    candidates = run_ocr(processed)
    if not candidates:
        return "Unknown"

    useful = []

    for candidate in candidates:
        text = clean_text(candidate.get("text", ""))
        confidence = float(candidate.get("confidence", 0.0))

        normalized = normalize_plate(text)
        if len(normalized) < 2:
            continue

        useful.append({
            "text": text,
            "normalized": normalized,
            "confidence": confidence,
            "score": candidate_quality(
                normalized,
                confidence
            ),
        })

    if not useful:
        return "Unknown"

    # Preserve OCR reading order for multiline combination.
    combined = combine_plate_candidates(useful)
    if combined:
        return combined

    best = max(
        useful,
        key=lambda item: item["score"]
    )

    if best["confidence"] < 0.20:
        return "Unknown"

    return best["normalized"]


# ============================================================
# OCR + CONFIDENCE
# ============================================================

def read_number_plate_with_confidence(plate_img):
    if plate_img is None or not isinstance(plate_img, np.ndarray):
        return {"plate": "", "confidence": 0.0}

    if plate_img.size == 0:
        return {"plate": "", "confidence": 0.0}

    processed = preprocess_plate(plate_img)
    if processed is None:
        return {"plate": "", "confidence": 0.0}

    candidates = run_ocr(processed)
    if not candidates:
        return {"plate": "", "confidence": 0.0}

    best = None

    for candidate in candidates:
        text = normalize_plate(
            candidate.get("text", "")
        )
        confidence = float(
            candidate.get("confidence", 0.0)
        )

        if len(text) < 2:
            continue

        score = candidate_quality(
            text,
            confidence
        )

        if best is None or score > best["score"]:
            best = {
                "plate": text,
                "confidence": confidence,
                "score": score,
            }

    if best is None:
        return {"plate": "", "confidence": 0.0}

    return {
        "plate": best["plate"],
        "confidence": round(best["confidence"], 4),
    }


def test_ocr():
    return (
        "✅ General PaddleOCR license plate OCR "
        "is initialized and ready."
    )


print(
    "✅ OCR module ready: General Latin license plate recognition"
)