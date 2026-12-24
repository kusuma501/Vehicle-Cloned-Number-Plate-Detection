# ============================================================
# evaluate_model.py
# Vehicle Clone Detection - Model Evaluation
# ============================================================

from pathlib import Path
import pandas as pd


# Resolve paths relative to this file so the evaluator works even
# when Streamlit is launched from a different current directory.
PROJECT_DIR = Path(__file__).resolve().parent
EVALUATION_DIR = PROJECT_DIR / "evaluation"
GROUND_TRUTH_DIR = EVALUATION_DIR / "ground_truth"

GROUND_TRUTH_OPTIONS = {
    "Video 1": GROUND_TRUTH_DIR / "video1.csv",
    "Video 2": GROUND_TRUTH_DIR / "video2.csv",
    "Video 3": GROUND_TRUTH_DIR / "video3.csv",
    "Video 4": GROUND_TRUTH_DIR / "video4.csv",
}

PREDICTION_FILES = {
    1: EVALUATION_DIR / "predictions_camera1.csv",
    2: EVALUATION_DIR / "predictions_camera2.csv",
}

PREDICTION_COLUMNS = [
    "track_id", "plate", "vehicle_type", "color", "vehicle_confidence",
    "timestamp", "latitude", "longitude",
]


# ============================================================
# NORMALIZATION
# ============================================================
def normalize_text(value):
    if pd.isna(value):
        return ""
    return str(value).strip().upper()


def normalize_plate(value):
    value = normalize_text(value)
    return value.replace(" ", "").replace("-", "")


def normalize_type(value):
    value = normalize_text(value)
    aliases = {
        "BIKE": "MOTORCYCLE",
        "MOTORBIKE": "MOTORCYCLE",
        "TRUCK": "TRUCK",
        "LORRY": "TRUCK",
        "VAN": "VAN",
    }
    return aliases.get(value, value)


def normalize_color(value):
    value = normalize_text(value)
    aliases = {
        "GREY": "GRAY",
        "DARK GREY": "DARK GRAY",
        "LIGHT GREY": "LIGHT GRAY",
        "SILVER/GREY": "SILVER/GRAY",
        "WHITE AND BLUE": "WHITE AND BLUE",
    }
    return aliases.get(value, value)


def _required_columns(df, required, file_path, description):
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(
            f"{description} file '{file_path}' is missing required column(s): "
            + ", ".join(missing)
        )


# ============================================================
# LOAD GROUND TRUTH / PREDICTIONS
# ============================================================
def load_ground_truth(file_path):
    file_path = Path(file_path)
    if not file_path.is_absolute():
        file_path = PROJECT_DIR / file_path
    if not file_path.exists():
        raise FileNotFoundError(
            f"Ground-truth file not found: {file_path}. "
            "Create/copy the relevant video CSV into evaluation/ground_truth/."
        )

    df = pd.read_csv(file_path).fillna("")
    _required_columns(df, ["plate", "vehicle_type", "color"], file_path, "Ground-truth")

    df["plate"] = df["plate"].apply(normalize_plate)
    df["vehicle_type"] = df["vehicle_type"].apply(normalize_type)
    df["color"] = df["color"].apply(normalize_color)
    df = df[df["plate"] != ""].copy()

    if df.empty:
        raise ValueError(f"No valid plate values found in ground-truth file: {file_path}")

    # A plate is treated as one vehicle record per video. If a video contains
    # two physically different vehicles using the same plate, the CSV needs a
    # separate vehicle_id column and identity-based matching to evaluate them.
    df = df.drop_duplicates(subset=["plate"], keep="first").reset_index(drop=True)
    return df


def load_prediction_file(file_path):
    file_path = Path(file_path)
    if not file_path.is_absolute():
        file_path = PROJECT_DIR / file_path

    if not file_path.exists():
        return pd.DataFrame(columns=PREDICTION_COLUMNS)

    df = pd.read_csv(file_path).fillna("")
    if "plate" not in df.columns:
        raise ValueError(f"Prediction file '{file_path}' must contain a 'plate' column.")

    for col in ("vehicle_type", "color", "track_id", "vehicle_confidence", "timestamp", "latitude", "longitude"):
        if col not in df.columns:
            df[col] = ""

    df["plate"] = df["plate"].apply(normalize_plate)
    df["vehicle_type"] = df["vehicle_type"].apply(normalize_type)
    df["color"] = df["color"].apply(normalize_color)

    # Treat empty/placeholder OCR values as unreadable plates. Ground-truth
    # vehicles that are not recognized will consequently appear as missed.
    placeholders = {"UNKNOWN", "N/A", "NA", "NONE", "NULL", "NO PLATE", "UNREADABLE"}
    df.loc[df["plate"].isin(placeholders), "plate"] = ""
    df = df[df["plate"] != ""].copy()

    df["vehicle_confidence"] = pd.to_numeric(df["vehicle_confidence"], errors="coerce").fillna(0)
    if not df.empty:
        df = df.sort_values("vehicle_confidence", ascending=False)
        # The tracker normally returns one row per track. This also avoids
        # repeatedly scoring the same OCR plate if a CSV contains duplicates.
        df = df.drop_duplicates(subset=["plate"], keep="first")

    return df.reset_index(drop=True)


def save_predictions(data, camera_number, timestamp="", latitude=None, longitude=None):
    """Save actual process_video() output to the prediction CSV for evaluation."""
    if camera_number not in PREDICTION_FILES:
        raise ValueError("camera_number must be 1 or 2")

    if isinstance(data, pd.DataFrame):
        records = data.to_dict(orient="records")
    elif isinstance(data, list):
        records = [item for item in data if isinstance(item, dict)]
    else:
        records = []

    normalized_records = []
    for index, item in enumerate(records, start=1):
        normalized_records.append({
            "track_id": item.get("track_id", item.get("vehicle_id", index)),
            "plate": item.get("plate", ""),
            "vehicle_type": item.get("vehicle_type", ""),
            "color": item.get("color", ""),
            "vehicle_confidence": item.get("vehicle_confidence", item.get("confidence", 0)),
            "timestamp": item.get("timestamp", timestamp),
            "latitude": item.get("latitude", latitude if latitude is not None else ""),
            "longitude": item.get("longitude", longitude if longitude is not None else ""),
        })

    output = pd.DataFrame(normalized_records, columns=PREDICTION_COLUMNS)
    output_path = PREDICTION_FILES[camera_number]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    return output_path


# ============================================================
# ONE-VIDEO EVALUATION
# ============================================================
def evaluate_prediction_file(ground_truth, predictions, camera_label):
    gt_by_plate = {
        row["plate"]: row
        for _, row in ground_truth.iterrows()
    }
    gt_plates = set(gt_by_plate.keys())
    pred_plates = set(predictions["plate"].tolist()) if not predictions.empty else set()

    true_positives = len(gt_plates & pred_plates)
    false_positives = len(pred_plates - gt_plates)
    false_negatives = len(gt_plates - pred_plates)

    comparison_rows = []
    correct_type_count = 0
    correct_color_count = 0

    # Include every prediction, including wrong/unknown plates, in the table.
    for _, pred in predictions.iterrows():
        plate = pred["plate"]
        gt = gt_by_plate.get(plate)
        plate_correct = gt is not None
        type_correct = bool(plate_correct and pred["vehicle_type"] == gt["vehicle_type"])
        color_correct = bool(plate_correct and pred["color"] == gt["color"])

        if type_correct:
            correct_type_count += 1
        if color_correct:
            correct_color_count += 1

        comparison_rows.append({
            "camera": camera_label,
            "ground_truth_plate": gt["plate"] if gt is not None else "",
            "predicted_plate": plate,
            "ground_truth_type": gt["vehicle_type"] if gt is not None else "",
            "predicted_type": pred["vehicle_type"],
            "ground_truth_color": gt["color"] if gt is not None else "",
            "predicted_color": pred["color"],
            "plate_correct": plate_correct,
            "type_correct": type_correct if plate_correct else "Not assessable (plate mismatch)",
            "color_correct": color_correct if plate_correct else "Not assessable (plate mismatch)",
            "record_status": "MATCH" if plate_correct else "FALSE POSITIVE / WRONG PLATE",
        })

    # Add ground-truth vehicles that were not recognized.
    for plate in sorted(gt_plates - pred_plates):
        gt = gt_by_plate[plate]
        comparison_rows.append({
            "camera": camera_label,
            "ground_truth_plate": gt["plate"],
            "predicted_plate": "",
            "ground_truth_type": gt["vehicle_type"],
            "predicted_type": "",
            "ground_truth_color": gt["color"],
            "predicted_color": "",
            "plate_correct": False,
            "type_correct": "Not assessable (missed vehicle)",
            "color_correct": "Not assessable (missed vehicle)",
            "record_status": "MISSED VEHICLE",
        })

    prediction_count = len(pred_plates)
    ground_truth_count = len(gt_plates)
    precision = (true_positives / prediction_count * 100) if prediction_count else 0.0
    recall = (true_positives / ground_truth_count * 100) if ground_truth_count else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    # Detection-set exact-match score. There are no meaningful true-negative
    # samples in these CSVs, so conventional classification accuracy is not
    # available. This score penalizes both missed GT plates and extra/wrong plates.
    plate_accuracy = (
        true_positives / max(ground_truth_count, prediction_count) * 100
        if max(ground_truth_count, prediction_count) else 0.0
    )
    type_accuracy = (correct_type_count / true_positives * 100) if true_positives else 0.0
    color_accuracy = (correct_color_count / true_positives * 100) if true_positives else 0.0
    overall_accuracy = (plate_accuracy + type_accuracy + color_accuracy) / 3

    return {
        "ground_truth_count": ground_truth_count,
        "prediction_count": prediction_count,
        "matched_count": true_positives,
        "correct_plates": true_positives,
        "correct_type_count": correct_type_count,
        "correct_color_count": correct_color_count,
        "false_positives": false_positives,
        "missed_vehicles": false_negatives,
        "plate_accuracy": plate_accuracy,
        "plate_precision": precision,
        "plate_recall": recall,
        "plate_f1": f1,
        "vehicle_type_accuracy": type_accuracy,
        "color_accuracy": color_accuracy,
        "overall_accuracy": overall_accuracy,
        "unknown_predictions": sorted(pred_plates - gt_plates),
        "matched_data": pd.DataFrame(comparison_rows),
    }


# ============================================================
# CLONE-DECISION EVALUATION (PAIR-LEVEL GROUND TRUTH)
# ============================================================
def _video_key(value):
    """Normalize labels like 'Video 3' and 'video3.mp4' to the same key."""
    text = Path(str(value or "")).stem.upper()
    return "".join(character for character in text if character.isalnum())


def _expected_clone_status(value):
    value = normalize_text(value)
    if value in {"CLONE", "CLONED", "CLONED VEHICLE"}:
        return "CLONED"
    if value in {"NORMAL", "GENUINE", "ORIGINAL", "NON-CLONE", "NON CLONE"}:
        return "GENUINE"
    return value


def evaluate_clone_results(clone_results, video_label_1, video_label_2):
    """Compare current Camera 1/2 clone decisions to pair-level verified labels.

    Returns None if matching pair-level ground truth or current clone results are missing.
    """
    if not clone_results:
        return None

    candidates = [
        EVALUATION_DIR / "clone_ground_truth.csv",
        EVALUATION_DIR / "clone_ground_truth_video3_vs_video4.csv",
    ]
    key1 = _video_key(video_label_1)
    key2 = _video_key(video_label_2)
    gt = None
    gt_path = None

    # Continue to the next candidate if a generic template exists but does not
    # contain labels for the selected video pair.
    for candidate in candidates:
        if not candidate.exists():
            continue
        candidate_df = pd.read_csv(candidate).fillna("")
        required = ["video1", "video2", "plate", "expected_status"]
        _required_columns(candidate_df, required, candidate, "Clone ground-truth")
        key_a = candidate_df["video1"].apply(_video_key)
        key_b = candidate_df["video2"].apply(_video_key)
        pair_mask = ((key_a == key1) & (key_b == key2)) | ((key_a == key2) & (key_b == key1))
        candidate_df = candidate_df[pair_mask].copy()
        if not candidate_df.empty:
            gt = candidate_df
            gt_path = candidate
            break

    if gt is None or gt.empty:
        return None

    gt["plate"] = gt["plate"].apply(normalize_plate)
    gt["expected_status"] = gt["expected_status"].apply(_expected_clone_status)
    gt = gt[(gt["plate"] != "") & gt["expected_status"].isin(["CLONED", "GENUINE"])]
    if gt.empty:
        return None

    # Index decisions by recognized plate from either camera. The detector result
    # uses camera1_plate/camera2_plate and a status such as CLONED/GENUINE/SUSPICIOUS.
    predicted_by_plate = {}
    for item in clone_results:
        if not isinstance(item, dict):
            continue
        raw_status = normalize_text(item.get("status", ""))
        status = _expected_clone_status(raw_status)
        if raw_status == "SUSPICIOUS":
            status = "SUSPICIOUS"
        for column in ("camera1_plate", "camera2_plate", "plate"):
            plate = normalize_plate(item.get(column, ""))
            if plate:
                predicted_by_plate[plate] = status

    gt_plates = set(gt["plate"].tolist())
    rows = []
    tp = fp = fn = tn = exact_correct = 0
    for _, item in gt.iterrows():
        plate = item["plate"]
        expected = item["expected_status"]
        predicted = predicted_by_plate.get(plate, "MISSED")
        correct = predicted == expected
        if correct:
            exact_correct += 1
        if expected == "CLONED" and predicted == "CLONED":
            tp += 1
        elif expected == "CLONED":
            fn += 1
        elif expected == "GENUINE" and predicted in {"CLONED", "SUSPICIOUS"}:
            # A clone alert on a genuinely normal vehicle is a false positive.
            fp += 1
        elif expected == "GENUINE" and predicted == "GENUINE":
            tn += 1
        rows.append({
            "plate": plate,
            "expected_status": expected,
            "predicted_status": predicted,
            "correct": correct,
        })

    # Extra cloned predictions not represented in the selected pair's GT are false positives.
    for plate, status in predicted_by_plate.items():
        if plate not in gt_plates and status == "CLONED":
            fp += 1
            rows.append({
                "plate": plate,
                "expected_status": "NOT IN GROUND TRUTH",
                "predicted_status": status,
                "correct": False,
            })

    extra_count = sum(1 for row in rows if row["expected_status"] == "NOT IN GROUND TRUTH")
    count = len(gt) + extra_count
    accuracy = exact_correct / count * 100 if count else 0.0
    precision = tp / (tp + fp) * 100 if (tp + fp) else 0.0
    recall = tp / (tp + fn) * 100 if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "ground_truth_file": str(gt_path),
        "count": count,
        "correct_count": exact_correct,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "comparison_data": pd.DataFrame(rows),
    }


# ============================================================
# COMBINED EVALUATION - TWO VIDEOS AT A TIME
# ============================================================
def run_evaluation(ground_truth_file_1=None, ground_truth_file_2=None):
    """Evaluate prediction CSVs for Camera 1 and Camera 2 against chosen video GT files."""
    if ground_truth_file_1 is None:
        ground_truth_file_1 = GROUND_TRUTH_OPTIONS["Video 1"]
    if ground_truth_file_2 is None:
        ground_truth_file_2 = GROUND_TRUTH_OPTIONS["Video 2"]

    gt1 = load_ground_truth(ground_truth_file_1)
    gt2 = load_ground_truth(ground_truth_file_2)
    pred1 = load_prediction_file(PREDICTION_FILES[1])
    pred2 = load_prediction_file(PREDICTION_FILES[2])

    label1 = f"Camera 1 ({Path(ground_truth_file_1).stem})"
    label2 = f"Camera 2 ({Path(ground_truth_file_2).stem})"
    result1 = evaluate_prediction_file(gt1, pred1, label1)
    result2 = evaluate_prediction_file(gt2, pred2, label2)

    gt_total = result1["ground_truth_count"] + result2["ground_truth_count"]
    pred_total = result1["prediction_count"] + result2["prediction_count"]
    tp_total = result1["correct_plates"] + result2["correct_plates"]
    fp_total = result1["false_positives"] + result2["false_positives"]
    fn_total = result1["missed_vehicles"] + result2["missed_vehicles"]

    precision = (tp_total / pred_total * 100) if pred_total else 0.0
    recall = (tp_total / gt_total * 100) if gt_total else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    plate_accuracy = (tp_total / max(gt_total, pred_total) * 100) if max(gt_total, pred_total) else 0.0
    type_correct = result1["correct_type_count"] + result2["correct_type_count"]
    color_correct = result1["correct_color_count"] + result2["correct_color_count"]
    type_accuracy = (type_correct / tp_total * 100) if tp_total else 0.0
    color_accuracy = (color_correct / tp_total * 100) if tp_total else 0.0
    overall_accuracy = (plate_accuracy + type_accuracy + color_accuracy) / 3

    matched_data = pd.concat(
        [result1["matched_data"], result2["matched_data"]],
        ignore_index=True,
    )

    summary = {
        "ground_truth_count": gt_total,
        "prediction_count": pred_total,
        "matched_count": tp_total,
        "correct_plates": tp_total,
        "false_positives": fp_total,
        "missed_vehicles": fn_total,
        "plate_accuracy": plate_accuracy,
        "plate_precision": precision,
        "plate_recall": recall,
        "plate_f1": f1,
        "vehicle_type_accuracy": type_accuracy,
        "color_accuracy": color_accuracy,
        "overall_accuracy": overall_accuracy,
        "unknown_predictions": result1["unknown_predictions"] + result2["unknown_predictions"],
        "matched_data": matched_data,
        "prediction_1": result1,
        "prediction_2": result2,
    }

    # Export transparent per-camera and combined scores for later use/reporting.
    results_path = EVALUATION_DIR / "evaluation_results.csv"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    result_rows = []
    for label, gt_path, result in [
        (label1, ground_truth_file_1, result1),
        (label2, ground_truth_file_2, result2),
        ("Combined", "", summary),
    ]:
        result_rows.append({
            "camera": label,
            "ground_truth_file": str(gt_path),
            "ground_truth_count": result["ground_truth_count"],
            "prediction_count": result["prediction_count"],
            "matched_count": result["matched_count"],
            "plate_accuracy": round(result["plate_accuracy"], 2),
            "plate_precision": round(result["plate_precision"], 2),
            "plate_recall": round(result["plate_recall"], 2),
            "plate_f1": round(result["plate_f1"], 2),
            "vehicle_type_accuracy": round(result["vehicle_type_accuracy"], 2),
            "color_accuracy": round(result["color_accuracy"], 2),
            "overall_accuracy": round(result["overall_accuracy"], 2),
            "false_positives": result["false_positives"],
            "missed_vehicles": result["missed_vehicles"],
        })
    pd.DataFrame(result_rows).to_csv(results_path, index=False)
    return summary


if __name__ == "__main__":
    result = run_evaluation()
    print("\nEVALUATION SUMMARY")
    for key in [
        "ground_truth_count", "prediction_count", "matched_count", "missed_vehicles",
        "plate_accuracy", "plate_precision", "plate_recall", "plate_f1",
        "vehicle_type_accuracy", "color_accuracy", "overall_accuracy",
    ]:
        print(f"{key}: {result[key]}")