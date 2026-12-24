# ============================================================
# detect.py
# Optimized Vehicle Detection + Plate Detection + OCR
# Camera 1 -> Camera 2 clone detection
#
# Preserves the existing public API while reducing:
#   - unnecessary frame copies
#   - processed-frame storage
#   - repeated color inference
#   - repeated Re-ID inference
#   - OCR frequency
#   - vehicle-image memory usage
# ============================================================

import re
import cv2
import csv
import os
import numpy as np

from collections import Counter, defaultdict
from difflib import SequenceMatcher

from ultralytics import YOLO
from sklearn.metrics.pairwise import cosine_similarity

from database import insert_vehicle, get_registered_vehicle
from color_classifier import detect_vehicle_color
from ocr import read_number_plate
from reid import extract_features
import clone_detector


# ============================================================
# MODEL CONFIG
# ============================================================

VEHICLE_MODEL_PATH = "models/yolo11s.pt"
PLATE_MODEL_PATH = "models/license_plate_detector.pt"

VEHICLE_CONFIDENCE = 0.20
VEHICLE_IOU = 0.60
VEHICLE_IMAGE_SIZE = 640

PLATE_CONFIDENCE = 0.05
PLATE_IOU = 0.45
PLATE_IMAGE_SIZE = 1280
SECOND_PASS_CONFIDENCE = 0.03
SECOND_PASS_IMAGE_SIZE = 1536

PLATE_PADDING = 5
MIN_PLATE_WIDTH = 8
MIN_PLATE_HEIGHT = 4
MAX_PLATE_FRAME_AREA_RATIO = 0.20
ASSOCIATION_PADDING = 60

# OCR is the most expensive step after the detectors.
# It runs every N processed frames instead of every processed frame.
OCR_FRAME_INTERVAL = 2

# Color is cached per ByteTrack ID and refreshed only occasionally.
COLOR_UPDATE_INTERVAL = 5

# Re-ID is extracted once per track.
REID_MIN_CROP_SIZE = 48

PLATE_CLUSTER_SIMILARITY = 0.72
MIN_PLATE_OBSERVATIONS = 2
MIN_NUMERIC_OBSERVATIONS = 3

VEHICLE_CLASSES = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Auto",
}


# ============================================================
# INDIAN PLATE FORMAT
# ============================================================

INDIAN_STATE_CODES = {
    "AP", "AR", "AS", "BR", "CG", "GA", "GJ", "HR", "HP",
    "JH", "KA", "KL", "MP", "MH", "MN", "ML", "MZ", "NL",
    "OD", "PB", "RJ", "SK", "TN", "TS", "TR", "UP", "UK",
    "WB", "DL", "JK", "LA", "PY", "CH", "AN", "DN", "LD",
}

INDIAN_PLATE_PATTERN = re.compile(
    r"^[A-Z]{2}[0-9]{1,2}[A-Z]{1,2}[0-9]{4}$"
)

NON_PLATE_WORDS = {
    "GOLDPALACE", "GOLDPALAC", "GOLDPAL", "PETER", "PETE",
    "SCORPIO", "TOYOTA", "HONDA", "SUZUKI", "HYUNDAI",
    "MAHINDRA", "TATA", "FORD", "BMW", "AUDI", "VOLKSWAGEN",
    "NISSAN", "RENAULT", "KIA", "VOLVO", "LEXUS", "JEEP",
    "TESLA", "SKODA", "MERCEDES", "BENZ", "TRUCK", "BUS",
    "CAR", "MOTORCYCLE",
}


# ============================================================
# PLATE CLEANING
# ============================================================

def clean_plate_text(text):
    if text is None:
        return ""

    text = "".join(
        c for c in str(text).upper().strip() if c.isalnum()
    )
    text = text.replace("INDIA", "")
    text = text.replace("IND", "")

    if not text:
        return ""

    for state_code in INDIAN_STATE_CODES:
        position = text.find(state_code)
        if position == -1:
            continue
        if position == 0:
            break

        before = text[:position]
        after = text[position + len(state_code):]
        match = re.match(r"^(\d{1,2})([A-Z]{0,2})(.*)$", after)
        if not match:
            continue

        district = match.group(1)
        letters_after = match.group(2)
        remaining_after = match.group(3)

        before_match = re.match(r"^([A-Z]{0,2})(\d{4})$", before)
        if not before_match:
            continue

        prefix_letters = before_match.group(1)
        vehicle_number = before_match.group(2)

        text = (
            state_code
            + district
            + letters_after
            + prefix_letters
            + vehicle_number
            + remaining_after
        )
        break

    if len(text) >= 4:
        possible_state = (
            text[:2]
            .replace("0", "O")
            .replace("1", "I")
            .replace("5", "S")
            .replace("8", "B")
        )
        if possible_state in INDIAN_STATE_CODES:
            text = possible_state + text[2:]

    if len(text) >= 4 and text[:2] in INDIAN_STATE_CODES:
        district_part = text[2:4]
        district_part = (
            district_part
            .replace("O", "0")
            .replace("Q", "0")
            .replace("I", "1")
            .replace("L", "1")
            .replace("Z", "2")
            .replace("S", "5")
            .replace("B", "8")
        )
        text = text[:2] + district_part + text[4:]

    if len(text) >= 4:
        last_four = text[-4:]
        normalized_digits = (
            last_four
            .replace("O", "0")
            .replace("Q", "0")
            .replace("D", "0")
            .replace("I", "1")
            .replace("L", "1")
            .replace("Z", "2")
            .replace("S", "5")
            .replace("G", "6")
            .replace("T", "7")
            .replace("B", "8")
        )
        if normalized_digits.isdigit():
            text = text[:-4] + normalized_digits

    return text


def remove_ind_marker(text):
    text = clean_plate_text(text)
    return text.replace("INDIA", "").replace("IND", "")


# ============================================================
# PLATE VALIDATION
# ============================================================

def is_reliable_plate(text):
    """
    Accept only plate-like values that contain BOTH
    letters and numbers.

    Numeric-only OCR results such as:
        75862
        775862
        432189123

    are rejected and will never appear in the
    final Streamlit detected-vehicle list.
    """

    text = clean_plate_text(text)

    if not text:
        return False

    if len(text) < 4:
        return False

    if len(text) > 14:
        return False

    if text in NON_PLATE_WORDS:
        return False

    # --------------------------------------------------------
    # A valid plate must contain BOTH letters and digits.
    # --------------------------------------------------------

    has_letter = any(
        c.isalpha()
        for c in text
    )

    has_digit = any(
        c.isdigit()
        for c in text
    )

    if not has_letter or not has_digit:
        return False

    # --------------------------------------------------------
    # Indian plate
    # --------------------------------------------------------

    looks_indian = (
        len(text) >= 2
        and text[:2] in INDIAN_STATE_CODES
    )

    if looks_indian:

        return bool(
            INDIAN_PLATE_PATTERN.fullmatch(
                text
            )
        )

    # --------------------------------------------------------
    # Non-Indian/general plate
    #
    # Must still contain letters + digits.
    # --------------------------------------------------------

    return True


# ============================================================
# PLATE SIMILARITY
# ============================================================

def get_digit_sequences(text):
    text = clean_plate_text(text)
    return re.findall(r"\d+", text) if text else []


def get_longest_digit_sequence(text):
    sequences = get_digit_sequences(text)
    return max(sequences, key=len) if sequences else ""


def longest_common_substring_length(a, b):
    a = clean_plate_text(a)
    b = clean_plate_text(b)
    if not a or not b:
        return 0

    previous = [0] * (len(b) + 1)
    longest = 0

    for char_a in a:
        current = [0] * (len(b) + 1)
        for j, char_b in enumerate(b, start=1):
            if char_a == char_b:
                current[j] = previous[j - 1] + 1
                longest = max(longest, current[j])
        previous = current

    return longest


def plate_similarity(a, b):
    a = clean_plate_text(a)
    b = clean_plate_text(b)

    if not a or not b:
        return 0.0
    if a == b:
        return 1.0

    if a in b or b in a:
        shorter = min(len(a), len(b))
        longer = max(len(a), len(b))
        if shorter >= 5:
            return max(0.90, shorter / float(longer))

    sequence_score = SequenceMatcher(None, a, b).ratio()

    lcs = longest_common_substring_length(a, b)
    shortest = min(len(a), len(b))
    lcs_score = lcs / float(shortest) if shortest else 0.0

    digits_a = get_longest_digit_sequence(a)
    digits_b = get_longest_digit_sequence(b)
    numeric_score = 0.0

    if len(digits_a) >= 5 and len(digits_b) >= 5:
        if digits_a in digits_b or digits_b in digits_a:
            numeric_score = 0.92
        else:
            numeric_ratio = SequenceMatcher(
                None,
                digits_a,
                digits_b
            ).ratio()
            if numeric_ratio >= 0.80:
                numeric_score = numeric_ratio

    return float(min(1.0, max(sequence_score, lcs_score, numeric_score)))


def plates_should_merge(a, b):
    a = clean_plate_text(a)
    b = clean_plate_text(b)

    if not a or not b:
        return False
    if a == b:
        return True

    if len(a) >= 5 and len(b) >= 5 and (a in b or b in a):
        return True

    digits_a = get_longest_digit_sequence(a)
    digits_b = get_longest_digit_sequence(b)

    if len(digits_a) >= 5 and len(digits_b) >= 5:
        if digits_a in digits_b or digits_b in digits_a:
            return True

        if SequenceMatcher(None, digits_a, digits_b).ratio() >= 0.88:
            return True

    return plate_similarity(a, b) >= PLATE_CLUSTER_SIMILARITY


# ============================================================
# MODEL LOAD
# ============================================================

print("Loading vehicle model...")
vehicle_model = YOLO(VEHICLE_MODEL_PATH)
print("Vehicle model loaded")

print("Loading license plate model...")
plate_model = YOLO(PLATE_MODEL_PATH)
print("Plate model loaded")


# ============================================================
# GLOBAL STATE
# ============================================================

tracked_vehicles = {}
vehicle_features = {}
vehicle_color_cache = {}
vehicle_color_history = defaultdict(list)
vehicle_color_last_frame = {}
registered_vehicle_cache = {}
database_saved_plate = {}
track_frame_counter = defaultdict(int)
active_track_ids = set()
plate_clusters = []
final_plate_features = {}
_global_frame_counter = 0
last_clone_results = []

total_plate_candidates = 0
total_ocr_attempts = 0
total_ocr_recognized = 0
total_plate_associated = 0


# ============================================================
# BASIC HELPERS
# ============================================================

def get_vehicle_crop(frame, x1, y1, x2, y2, padding=10):
    if frame is None or frame.size == 0:
        return None

    height, width = frame.shape[:2]
    x1 = max(0, int(x1) - padding)
    y1 = max(0, int(y1) - padding)
    x2 = min(width, int(x2) + padding)
    y2 = min(height, int(y2) + padding)

    if x2 <= x1 or y2 <= y1:
        return None

    crop = frame[y1:y2, x1:x2]
    return crop if crop.size else None


def plate_center(plate):
    return (
        (plate["x1"] + plate["x2"]) / 2.0,
        (plate["y1"] + plate["y2"]) / 2.0,
    )


def vehicle_center(vehicle):
    return (
        (vehicle["x1"] + vehicle["x2"]) / 2.0,
        (vehicle["y1"] + vehicle["y2"]) / 2.0,
    )


def crop_plate(frame, plate):
    if frame is None or plate is None:
        return None

    h, w = frame.shape[:2]
    x1 = max(0, int(plate["x1"]) - PLATE_PADDING)
    y1 = max(0, int(plate["y1"]) - PLATE_PADDING)
    x2 = min(w, int(plate["x2"]) + PLATE_PADDING)
    y2 = min(h, int(plate["y2"]) + PLATE_PADDING)

    if x2 <= x1 or y2 <= y1:
        return None

    crop = frame[y1:y2, x1:x2]
    return crop if crop.size else None


def score_plate_box(confidence, x1, y1, x2, y2, frame_width, frame_height):
    width = x2 - x1
    height = y2 - y1

    if width < MIN_PLATE_WIDTH or height < MIN_PLATE_HEIGHT:
        return -1.0

    frame_area = frame_width * frame_height
    if frame_area <= 0:
        return -1.0

    area_ratio = (width * height) / float(frame_area)
    if area_ratio > MAX_PLATE_FRAME_AREA_RATIO:
        return -1.0

    return (
        confidence * 100.0
        + (2.0 if width >= 20 else 0.0)
        + (2.0 if height >= 6 else 0.0)
    )


# ============================================================
# PLATE DETECTION
# ============================================================

def _parse_plate_results(results, w, h, min_conf):
    detections = []

    for result in results:
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            continue

        for box in boxes:
            try:
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
            except Exception:
                continue

            if conf < min_conf:
                continue

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)

            score = score_plate_box(
                conf,
                x1,
                y1,
                x2,
                y2,
                w,
                h,
            )

            if score < 0:
                continue

            detections.append({
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "confidence": conf,
                "score": score,
            })

    return detections


def detect_all_plates(frame):
    if frame is None or frame.size == 0:
        return []

    h, w = frame.shape[:2]

    try:
        results = plate_model(
            frame,
            imgsz=PLATE_IMAGE_SIZE,
            conf=PLATE_CONFIDENCE,
            iou=PLATE_IOU,
            verbose=False,
        )
    except Exception as exc:
        print(f"Plate detector error: {exc}")
        return []

    detections = _parse_plate_results(
        results,
        w,
        h,
        PLATE_CONFIDENCE
    )

    # Only use the expensive large-image fallback when absolutely necessary.
    if not detections:
        try:
            results = plate_model(
                frame,
                imgsz=SECOND_PASS_IMAGE_SIZE,
                conf=SECOND_PASS_CONFIDENCE,
                iou=PLATE_IOU,
                verbose=False,
            )
            detections = _parse_plate_results(
                results,
                w,
                h,
                SECOND_PASS_CONFIDENCE
            )
        except Exception:
            detections = []

    detections.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return detections


# ============================================================
# PLATE -> VEHICLE ASSOCIATION
# ============================================================

def plate_vehicle_score(plate, vehicle):
    px, py = plate_center(plate)

    vx1 = vehicle["x1"]
    vy1 = vehicle["y1"]
    vx2 = vehicle["x2"]
    vy2 = vehicle["y2"]

    vw = max(1, vx2 - vx1)
    vh = max(1, vy2 - vy1)

    inside = (
        vx1 - ASSOCIATION_PADDING <= px <= vx2 + ASSOCIATION_PADDING
        and
        vy1 - ASSOCIATION_PADDING <= py <= vy2 + ASSOCIATION_PADDING
    )

    vcx, vcy = vehicle_center(vehicle)

    horizontal_score = max(
        0.0,
        1.0 - min(abs(px - vcx) / float(vw), 1.0)
    )

    relative_y = (py - vy1) / float(vh)

    if 0.15 <= relative_y <= 1.20:
        vertical_score = 1.0
    elif 0.05 <= relative_y < 0.15:
        vertical_score = 0.65
    elif 1.20 < relative_y <= 1.45:
        vertical_score = 0.60
    else:
        vertical_score = 0.15

    diagonal = np.sqrt(vw ** 2 + vh ** 2)
    distance = np.sqrt(
        (px - vcx) ** 2
        + (py - vcy) ** 2
    )

    distance_score = max(
        0.0,
        1.0 - min(
            distance / float(max(diagonal, 1.0)),
            1.0
        )
    )

    return float(
        (50.0 if inside else 5.0)
        + horizontal_score * 25.0
        + vertical_score * 15.0
        + distance_score * 10.0
        + plate["confidence"] * 5.0
    )


def find_best_vehicle(plate, vehicles):
    if not vehicles:
        return None, -1, -1.0

    best_vehicle = None
    best_index = -1
    best_score = -1.0

    for i, vehicle in enumerate(vehicles):
        score = plate_vehicle_score(plate, vehicle)
        if score > best_score:
            best_vehicle = vehicle
            best_index = i
            best_score = score

    return best_vehicle, best_index, best_score


# ============================================================
# OCR
# ============================================================

def process_all_plate_ocr(frame, frame_number, vehicles):
    global total_plate_candidates
    global total_ocr_attempts
    global total_ocr_recognized

    results = []
    candidates = detect_all_plates(frame)
    total_plate_candidates += len(candidates)

    for plate_index, plate in enumerate(candidates):
        vehicle, vehicle_index, association_score = find_best_vehicle(
            plate,
            vehicles
        )

        if vehicle is None or association_score < 20.0:
            continue

        crop = crop_plate(frame, plate)
        if crop is None:
            continue

        total_ocr_attempts += 1

        try:
            raw = read_number_plate(crop)
        except Exception as exc:
            print(f"OCR error frame {frame_number}: {exc}")
            raw = ""

        cleaned = clean_plate_text(raw)

        if is_reliable_plate(cleaned):
            total_ocr_recognized += 1
        else:
            cleaned = ""

        record = dict(plate)
        record["plate"] = cleaned
        record["vehicle_index"] = vehicle_index
        record["vehicle"] = vehicle
        record["association_score"] = association_score

        results.append(record)

        if cleaned:
            print(
                f"Frame {frame_number:04d} | "
                f"Plate {plate_index + 1} | "
                f"Detector {plate['confidence']:.3f} | "
                f"OCR: {cleaned}"
            )

    return results


# ============================================================
# COLOR
# ============================================================

def get_vehicle_color(track_id, vehicle_crop, frame_number=None):
    cached = vehicle_color_cache.get(track_id)

    if vehicle_crop is None:
        return cached or "Unknown"

    if frame_number is not None:
        last_frame = vehicle_color_last_frame.get(track_id, -10_000)
        if cached and frame_number - last_frame < COLOR_UPDATE_INTERVAL:
            return cached

    try:
        color = detect_vehicle_color(vehicle_crop)
    except Exception as exc:
        print(
            f"Color detection error for track {track_id}: {exc}"
        )
        return cached or "Unknown"

    color = str(color or "Unknown").strip()

    if not color or color.lower() == "unknown":
        return cached or "Unknown"

    vehicle_color_cache[track_id] = color
    if frame_number is not None:
        vehicle_color_last_frame[track_id] = frame_number

    # Keep the history only for the final cluster majority vote.
    history = vehicle_color_history[track_id]
    if not history or history[-1] != color:
        history.append(color)

    if len(history) > 6:
        del history[:-6]

    return color


# ============================================================
# RE-ID
# ============================================================

def get_vehicle_feature(track_id, vehicle_crop):
    if track_id in vehicle_features:
        return vehicle_features[track_id]

    if vehicle_crop is None or vehicle_crop.size == 0:
        return None

    h, w = vehicle_crop.shape[:2]
    if h < REID_MIN_CROP_SIZE or w < REID_MIN_CROP_SIZE:
        return None

    try:
        feature = extract_features(vehicle_crop)
    except Exception as exc:
        print(f"Re-ID extraction error: {exc}")
        return None

    if feature is None:
        return None

    try:
        feature = np.asarray(
            feature,
            dtype=np.float32
        ).reshape(-1)
    except Exception:
        return None

    if feature.size == 0:
        return None

    vehicle_features[track_id] = feature
    return feature


# ============================================================
# REGISTRATION
# ============================================================

def get_registered_vehicle_cached(track_id, plate):
    plate = clean_plate_text(plate)
    if not plate:
        return None

    cached = registered_vehicle_cache.get(track_id)
    if cached and cached.get("plate") == plate:
        return cached.get("data")

    try:
        registered = get_registered_vehicle(plate)
    except Exception as exc:
        print(f"Registered vehicle lookup error: {exc}")
        registered = None

    registered_vehicle_cache[track_id] = {
        "plate": plate,
        "data": registered,
    }
    return registered


def build_vehicle_data(
    track_id,
    vehicle_type,
    confidence,
    plate_text,
    vehicle_color,
    bbox,
    latitude,
    longitude,
    timestamp
):
    plate_text = clean_plate_text(plate_text)
    registered = (
        get_registered_vehicle_cached(track_id, plate_text)
        if plate_text
        else None
    )

    return {
        
        "track_id": track_id,
        "vehicle_type": vehicle_type,
        "confidence": round(float(confidence), 3),
        "vehicle_confidence": round(float(confidence), 3),
        "plate": plate_text,
        "color": vehicle_color,
        "bbox": bbox,
        "latitude": latitude,
        "longitude": longitude,
        "timestamp": timestamp,
        "registered_owner": (
            registered.get("owner_name", "Not Registered")
            if registered else "Not Registered"
        ),
        "registered_manufacturer": (
            registered.get("manufacturer", "Unknown")
            if registered else "Unknown"
        ),
        "registered_model": (
            registered.get("model", "Unknown")
            if registered else "Unknown"
        ),
        "registered_vehicle_type": (
            registered.get("vehicle_type", "Unknown")
            if registered else "Unknown"
        ),
        "registered_color": (
            registered.get("color", "Unknown")
            if registered else "Unknown"
        ),
        "registered_fuel": (
            registered.get("fuel_type", "Unknown")
            if registered else "Unknown"
        ),
        "registration_status": (
            registered.get("registration_status", "Not Registered")
            if registered else "Not Registered"
        ),
    }


# ============================================================
# VEHICLE DETECTION
# ============================================================

def detect_vehicles(frame, latitude=None, longitude=None, timestamp=None, frame_number=0):
    # Keep the original public return shape for compatibility.
    # No frame copy or drawing is performed.
    output = frame
    vehicles = []

    try:
        results = vehicle_model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=VEHICLE_IMAGE_SIZE,
            conf=VEHICLE_CONFIDENCE,
            iou=VEHICLE_IOU,
            classes=list(VEHICLE_CLASSES.keys()),
            verbose=False,
        )
    except Exception as exc:
        print(f"Vehicle detector error: {exc}")
        return output, vehicles

    for result in results:
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            continue

        for box in boxes:
            try:
                cls = int(box.cls[0])
                confidence = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
            except Exception:
                continue

            if cls not in VEHICLE_CLASSES or confidence < VEHICLE_CONFIDENCE:
                continue

            try:
                track_id = int(box.id[0]) if box.id is not None else -1
            except Exception:
                track_id = -1

            if track_id == -1:
                continue

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(frame.shape[1], x2)
            y2 = min(frame.shape[0], y2)

            if x2 <= x1 or y2 <= y1:
                continue

            vehicle = {
                "track_id": track_id,
                "vehicle_type": VEHICLE_CLASSES[cls],
                "confidence": confidence,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
            }

            vehicles.append(vehicle)
            active_track_ids.add(track_id)
            track_frame_counter[track_id] += 1

    return output, vehicles


# ============================================================
# DRAWING HELPERS - RETAINED FOR COMPATIBILITY
# ============================================================

def draw_vehicle(output, vehicle, color):
    if output is None:
        return

    x1, y1 = vehicle["x1"], vehicle["y1"]
    x2, y2 = vehicle["x2"], vehicle["y2"]

    cv2.rectangle(
        output,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    label = (
        f"ID:{vehicle['track_id']} "
        f"{vehicle['vehicle_type']} "
        f"{color} "
        f"{vehicle['confidence']:.2f}"
    )

    cv2.putText(
        output,
        label,
        (x1, max(20, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )


def draw_plate(output, plate):
    if output is None:
        return

    x1 = int(plate["x1"])
    y1 = int(plate["y1"])
    x2 = int(plate["x2"])
    y2 = int(plate["y2"])

    text = clean_plate_text(plate.get("plate", ""))
    if not text:
        return

    cv2.rectangle(
        output,
        (x1, y1),
        (x2, y2),
        (255, 0, 0),
        2
    )

    cv2.putText(
        output,
        f"{text} {float(plate.get('confidence', 0.0)):.2f}",
        (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255, 0, 0),
        2,
        cv2.LINE_AA,
    )


# ============================================================
# PLATE CLUSTERS
# ============================================================

def get_cluster_best_plate(cluster):
    votes = cluster.get("votes", Counter())
    if not votes:
        return ""

    ranked = sorted(
        votes.items(),
        key=lambda item: (item[1], len(item[0])),
        reverse=True,
    )
    return ranked[0][0]


def update_cluster_representative(cluster):
    best_plate = get_cluster_best_plate(cluster)
    if best_plate:
        cluster["representative_plate"] = best_plate


def find_matching_cluster(plate_text):
    best_cluster = None
    best_score = -1.0

    for cluster in plate_clusters:
        candidates = set()

        representative = cluster.get(
            "representative_plate",
            ""
        )
        if representative:
            candidates.add(representative)

        candidates.update(
            cluster.get("votes", Counter()).keys()
        )

        for candidate in candidates:
            if plates_should_merge(candidate, plate_text):
                score = plate_similarity(candidate, plate_text)
                if score > best_score:
                    best_score = score
                    best_cluster = cluster

    return best_cluster


def add_plate_observation(
    plate_text,
    vehicle,
    vehicle_color,
    vehicle_feature,
    vehicle_crop,
    frame_number,
    latitude,
    longitude,
    timestamp
):
    global total_plate_associated

    plate_text = clean_plate_text(plate_text)
    if not is_reliable_plate(plate_text):
        return

    best_cluster = find_matching_cluster(plate_text)

    if best_cluster is None:
        best_cluster = {
            "representative_plate": plate_text,
            "votes": Counter(),
            "observations": 0,
            "vehicle_types": Counter(),
            "colors": Counter(),
            "track_ids": Counter(),
            "latest_bbox": vehicle.get("bbox", []),
            "latest_timestamp": timestamp,
            "latitude": latitude,
            "longitude": longitude,
            "feature": None,
        }
        plate_clusters.append(best_cluster)

    best_cluster["votes"][plate_text] += 1
    best_cluster["observations"] += 1
    best_cluster["vehicle_types"][
        vehicle.get("vehicle_type", "Unknown")
    ] += 1

    if vehicle_color and vehicle_color != "Unknown":
        best_cluster["colors"][vehicle_color] += 1

    best_cluster["track_ids"][
        vehicle.get("track_id", -1)
    ] += 1

    best_cluster["latest_bbox"] = vehicle.get("bbox", [])
    best_cluster["latest_timestamp"] = timestamp
    best_cluster["latitude"] = latitude
    best_cluster["longitude"] = longitude

    if vehicle_feature is not None:
        best_cluster["feature"] = vehicle_feature

    update_cluster_representative(best_cluster)
    total_plate_associated += 1


def finalize_plate_clusters():
    global final_plate_features

    final_vehicles = []
    final_features = []
    final_plate_features.clear()

    for cluster in plate_clusters:

        observations = cluster.get("observations", 0)
        if observations < MIN_PLATE_OBSERVATIONS:
            continue

        votes = cluster.get("votes", Counter())
        if not votes:
            continue

        final_plate = get_cluster_best_plate(cluster)
        if not is_reliable_plate(final_plate):
            continue

        if final_plate.isdigit() and observations < MIN_NUMERIC_OBSERVATIONS:
            continue

        vehicle_types = cluster.get("vehicle_types", Counter())
        colors = cluster.get("colors", Counter())
        track_ids = cluster.get("track_ids", Counter())

        vehicle_type = (
            vehicle_types.most_common(1)[0][0]
            if vehicle_types else "Unknown"
        )

        color = (
            colors.most_common(1)[0][0]
            if colors else "Unknown"
        )

        track_id = (
            track_ids.most_common(1)[0][0]
            if track_ids else -1
        )

        try:
            registered = get_registered_vehicle(final_plate)
        except Exception:
            registered = None

        feature = cluster.get("feature")

        if feature is not None:
            final_plate_features[final_plate] = feature

        # IMPORTANT: no vehicle image is kept in the final data.
        final_vehicle = {
            "track_id": track_id,
            "vehicle_type": vehicle_type,
            "confidence": 0.0,
            "plate": final_plate,
            "color": color,
            "bbox": cluster.get("latest_bbox", []),
            "latitude": cluster.get("latitude"),
            "longitude": cluster.get("longitude"),
            "timestamp": cluster.get("latest_timestamp"),
            "registered_owner": (
                registered.get("owner_name", "Not Registered")
                if registered else "Not Registered"
            ),
            "registered_manufacturer": (
                registered.get("manufacturer", "Unknown")
                if registered else "Unknown"
            ),
            "registered_model": (
                registered.get("model", "Unknown")
                if registered else "Unknown"
            ),
            "registered_vehicle_type": (
                registered.get("vehicle_type", "Unknown")
                if registered else "Unknown"
            ),
            "registered_color": (
                registered.get("color", "Unknown")
                if registered else "Unknown"
            ),
            "registered_fuel": (
                registered.get("fuel_type", "Unknown")
                if registered else "Unknown"
            ),
            "registration_status": (
                registered.get("registration_status", "Not Registered")
                if registered else "Not Registered"
            ),
        }

        final_vehicles.append(final_vehicle)
        final_features.append(feature)

    return final_vehicles, final_features


# ============================================================
# TRACK MEMORY
# ============================================================

def update_tracked_vehicle(vehicle_data):
    track_id = vehicle_data.get("track_id", -1)
    if track_id == -1:
        return

    if track_id not in tracked_vehicles:
        tracked_vehicles[track_id] = dict(vehicle_data)
        return

    existing = tracked_vehicles[track_id]

    plate = clean_plate_text(
        vehicle_data.get("plate", "")
    )

    if is_reliable_plate(plate):
        existing["plate"] = plate

    color = vehicle_data.get("color", "Unknown")
    if color and color != "Unknown":
        existing["color"] = color

    for key in (
        "vehicle_type",
        "confidence",
        "bbox",
        "latitude",
        "longitude",
        "timestamp",
        "registered_owner",
        "registered_manufacturer",
        "registered_model",
        "registered_vehicle_type",
        "registered_color",
        "registered_fuel",
        "registration_status",
    ):
        if key in vehicle_data:
            existing[key] = vehicle_data[key]


# ============================================================
# DATABASE
# ============================================================

def save_detection_to_database(
    vehicle,
    camera_number,
    location,
    latitude,
    longitude,
    timestamp
):
    plate = clean_plate_text(vehicle.get("plate", ""))
    if not is_reliable_plate(plate):
        return

    db_key = f"{camera_number}:{plate}"
    if database_saved_plate.get(db_key) == plate:
        return

    try:
        insert_vehicle(
            camera=camera_number,
            track_id=vehicle.get("track_id", -1),
            plate=plate,
            vehicle_type=vehicle.get("vehicle_type", "Unknown"),
            color=vehicle.get("color", "Unknown"),
            location=location,
            latitude=latitude,
            longitude=longitude,
            timestamp=timestamp,
        )
        database_saved_plate[db_key] = plate
    except Exception as exc:
        print(f"Database insert error: {exc}")


# ============================================================
# SAVE AI PREDICTIONS FOR EVALUATION
# ============================================================

def save_evaluation_predictions(
    vehicles,
    camera_number
):
    """
    Save final AI predictions to CSV.

    This file will later be compared automatically
    with ground_truth.csv by evaluate_model.py.
    """

    os.makedirs("evaluation", exist_ok=True)

    file_path = (
        f"evaluation/predictions_camera{camera_number}.csv"
    )

    fieldnames = [
        "track_id",
        "plate",
        "vehicle_type",
        "color",
        "vehicle_confidence",
        "timestamp",
        "latitude",
        "longitude",
    ]

    try:
        with open(
            file_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames
            )

            writer.writeheader()

            for vehicle in vehicles:

                writer.writerow({
                    "track_id": vehicle.get(
                        "track_id",
                        -1
                    ),

                    "plate": clean_plate_text(
                        vehicle.get(
                            "plate",
                            ""
                        )
                    ),

                    "vehicle_type": vehicle.get(
                        "vehicle_type",
                        "Unknown"
                    ),

                    "color": vehicle.get(
                        "color",
                        "Unknown"
                    ),

                    "vehicle_confidence": vehicle.get(
                        "vehicle_confidence",
                        vehicle.get(
                            "confidence",
                            0.0
                        )
                    ),

                    "timestamp": vehicle.get(
                        "timestamp",
                        ""
                    ),

                    "latitude": vehicle.get(
                        "latitude",
                        ""
                    ),

                    "longitude": vehicle.get(
                        "longitude",
                        ""
                    ),
                })

        print(
            f"Evaluation predictions saved: "
            f"{file_path}"
        )

    except Exception as exc:

        print(
            f"Could not save evaluation predictions: "
            f"{exc}"
        )


# ============================================================
# VIDEO PROCESSING
# ============================================================

def process_video(
    video_path,
    camera_number,
    location,
    latitude,
    longitude,
    timestamp,
    frame_skip=2,
    progress_callback=None
):
    global _global_frame_counter
    global last_clone_results

    reset_tracking()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Could not open video: {video_path}")
        return [], []

    frame_number = 0
    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    ) or 1

    try:
        frame_skip = max(1, int(frame_skip))
    except Exception:
        frame_skip = 3

    if progress_callback:
        try:
            progress_callback(0.0)
        except Exception:
            pass

    while True:

        ret, frame = cap.read()
        if not ret:
            break

        frame_number += 1

        if progress_callback and (
            frame_number == 1
            or frame_number % 10 == 0
            or frame_number == total_frames
        ):
            try:
                progress_callback(
                    frame_number / float(total_frames)
                )
            except Exception:
                pass

        if frame_number % frame_skip != 0:
            continue

        _global_frame_counter = frame_number

        # No output copy and no processed-frame storage.
        _, vehicles = detect_vehicles(
            frame,
            latitude,
            longitude,
            timestamp,
            frame_number,
        )

        if not vehicles:
            continue

        processed_index = frame_number // frame_skip

        # ----------------------------------------------------
        # Color is refreshed occasionally and cached between updates.
        # ----------------------------------------------------
        frame_vehicle_info = {}

        for vehicle in vehicles:

            track_id = vehicle["track_id"]
            color = vehicle_color_cache.get(
                track_id,
                "Unknown"
            )

            last_color_frame = vehicle_color_last_frame.get(
                track_id,
                -10_000
            )

            if (
                color == "Unknown"
                or
                frame_number - last_color_frame >= COLOR_UPDATE_INTERVAL
            ):
                crop = get_vehicle_crop(
                    frame,
                    vehicle["x1"],
                    vehicle["y1"],
                    vehicle["x2"],
                    vehicle["y2"],
                )
                color = get_vehicle_color(
                    track_id,
                    crop,
                    frame_number
                )
            else:
                crop = None

            frame_vehicle_info[track_id] = {
                "crop": crop,
                "color": color,
            }

        # ----------------------------------------------------
        # OCR/plate detection runs every N processed frames.
        # ----------------------------------------------------
        if processed_index % OCR_FRAME_INTERVAL != 0:
            continue

        plate_results = process_all_plate_ocr(
            frame,
            frame_number,
            vehicles,
        )

        for plate in plate_results:

            plate_text = clean_plate_text(
                plate.get("plate", "")
            )

            if not is_reliable_plate(plate_text):
                continue

            vehicle = plate.get("vehicle")
            if vehicle is None:
                continue

            track_id = vehicle.get("track_id", -1)
            cached_info = frame_vehicle_info.get(track_id, {})
            vehicle_crop = cached_info.get("crop")
            color = cached_info.get(
                "color",
                vehicle_color_cache.get(
                    track_id,
                    "Unknown"
                )
            )

            # If a plate is detected but this frame did not refresh
            # color, only create the crop now when Re-ID is still needed.
            if track_id not in vehicle_features:
                if vehicle_crop is None:
                    vehicle_crop = get_vehicle_crop(
                        frame,
                        vehicle["x1"],
                        vehicle["y1"],
                        vehicle["x2"],
                        vehicle["y2"],
                    )

                feature = get_vehicle_feature(
                    track_id,
                    vehicle_crop
                )
            else:
                feature = vehicle_features.get(track_id)

            bbox = [
                vehicle["x1"],
                vehicle["y1"],
                vehicle["x2"],
                vehicle["y2"],
            ]

            vehicle_data = build_vehicle_data(
                track_id=track_id,
                vehicle_type=vehicle["vehicle_type"],
                confidence=vehicle["confidence"],
                plate_text=plate_text,
                vehicle_color=color,
                bbox=bbox,
                latitude=latitude,
                longitude=longitude,
                timestamp=timestamp,
            )

            update_tracked_vehicle(vehicle_data)

            # No vehicle crop/image is stored in clusters.
            add_plate_observation(
                plate_text=plate_text,
                vehicle=vehicle_data,
                vehicle_color=color,
                vehicle_feature=feature,
                vehicle_crop=None,
                frame_number=frame_number,
                latitude=latitude,
                longitude=longitude,
                timestamp=timestamp,
            )

            save_detection_to_database(
                vehicle_data,
                camera_number,
                location,
                latitude,
                longitude,
                timestamp,
            )

    cap.release()

    final_vehicles, final_features = finalize_plate_clusters()
    save_evaluation_predictions(
    final_vehicles,
    camera_number
    )

    if camera_number == 1:

        clone_detector.store_camera1_vehicles(
            final_vehicles,
            final_features,
        )

        print(
            "Camera 1 stored:",
            len(final_vehicles),
            "recognized vehicles",
        )

    elif camera_number == 2:

        try:
            last_clone_results = (
                clone_detector.compare_camera2_vehicles(
                    final_vehicles,
                    final_features,
                )
            )

            print(
                "Camera 2 comparison completed:",
                len(last_clone_results),
                "results",
            )

        except Exception as exc:
            print(f"Clone comparison error: {exc}")
            last_clone_results = []

    if progress_callback:
        try:
            progress_callback(1.0)
        except Exception:
            pass

    print()
    print("==============================================")
    print(f"CAMERA {camera_number} OCR SUMMARY")
    print("==============================================")
    print(f"Plate candidates     : {total_plate_candidates}")
    print(f"OCR attempts         : {total_ocr_attempts}")
    print(f"OCR recognized       : {total_ocr_recognized}")
    print(f"Plate observations   : {total_plate_associated}")
    print(f"Final recognized     : {len(final_vehicles)}")

    if total_ocr_attempts:
        print(
            "OCR success rate     : "
            f"{(total_ocr_recognized / total_ocr_attempts) * 100:.2f}%"
        )

    print("==============================================")

    # The Streamlit app does not need processed video frames.
    return [], final_vehicles


# ============================================================
# PUBLIC API
# ============================================================

def get_tracked_vehicles():
    final_vehicles, _ = finalize_plate_clusters()
    return final_vehicles


def get_vehicle_features():
    return final_plate_features


def get_last_clone_results():
    return last_clone_results


def get_best_plate(detections):
    if not detections:
        return ""

    plates = [
        clean_plate_text(d.get("plate", ""))
        for d in detections
        if is_reliable_plate(d.get("plate", ""))
    ]

    if not plates:
        return ""

    return Counter(plates).most_common(1)[0][0]


def summarize_detections(detections):
    summary = {}
    if not detections:
        return summary

    for detection in detections:
        plate = clean_plate_text(
            detection.get("plate", "")
        )

        if not is_reliable_plate(plate):
            continue

        if plate not in summary:
            summary[plate] = {
                "vehicle": detection.get("vehicle_type", "Unknown"),
                "color": detection.get("color", "Unknown"),
                "count": 1,
                "confidence": detection.get("confidence", 0.0),
            }
        else:
            summary[plate]["count"] += 1

    return summary


def compare_vehicle_features(feature1, feature2):
    if feature1 is None or feature2 is None:
        return 0.0

    try:
        feature1 = np.asarray(
            feature1,
            dtype=np.float32
        ).reshape(1, -1)

        feature2 = np.asarray(
            feature2,
            dtype=np.float32
        ).reshape(1, -1)

        return float(
            cosine_similarity(feature1, feature2)[0][0]
        )
    except Exception:
        return 0.0


def test_reid_similarity():
    ids = list(vehicle_features.keys())

    if len(ids) < 2:
        print("Need at least 2 vehicles for Re-ID test.")
        return None

    similarity = compare_vehicle_features(
        vehicle_features.get(ids[0]),
        vehicle_features.get(ids[1]),
    )

    print(
        f"Vehicle {ids[0]} vs {ids[1]}: {similarity:.3f}"
    )

    return similarity


# ============================================================
# RESET
# ============================================================

def reset_tracking():
    global _global_frame_counter
    global last_clone_results
    global total_plate_candidates
    global total_ocr_attempts
    global total_ocr_recognized
    global total_plate_associated

    tracked_vehicles.clear()
    vehicle_features.clear()
    vehicle_color_cache.clear()
    vehicle_color_history.clear()
    vehicle_color_last_frame.clear()
    registered_vehicle_cache.clear()
    database_saved_plate.clear()
    track_frame_counter.clear()
    active_track_ids.clear()
    plate_clusters.clear()
    final_plate_features.clear()

    _global_frame_counter = 0
    last_clone_results = []
    total_plate_candidates = 0
    total_ocr_attempts = 0
    total_ocr_recognized = 0
    total_plate_associated = 0