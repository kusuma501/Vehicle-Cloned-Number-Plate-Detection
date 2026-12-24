# ============================================================
# clone_detector.py
# Project1 - Vehicle Clone Detection
#
# Camera 1 <-> Camera 2 Comparison Engine
#
# FINAL DECISION DEPENDS ONLY ON:
#   - Camera 1 detected plate
#   - Camera 2 detected plate
#   - Camera 1 detected vehicle type
#   - Camera 2 detected vehicle type
#   - Camera 1 detected color
#   - Camera 2 detected color
#   - Re-ID similarity
#   - Camera location
#   - Camera timestamp
#   - Travel speed
#
# REGISTERED VEHICLES / RTO DATABASE:
#   Used ONLY for display information.
#   NEVER used to decide:
#       CLONED
#       SUSPICIOUS
#       GENUINE
#
# SCORE MEANINGS:
#
#   plate_score:
#       0 - 100
#       OCR plate similarity
#
#   vehicle_type_score:
#       100 = same
#       0   = different
#       None = unavailable
#
#   color_score:
#       100 = same
#       0   = different
#       None = unavailable
#
#   reid_score:
#       0 - 100
#       cosine similarity converted to percentage-like scale
#       This is NOT probability or accuracy.
#
#   speed_score:
#       100 = feasible travel
#       0   = impossible travel
#       None = cannot calculate
#
#   clone_score:
#       0 - 100
#       physical inconsistency / anomaly evidence
#       This is NOT probability.
# ============================================================

from datetime import datetime
from difflib import SequenceMatcher

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from database import (
    get_registered_vehicle,
    clear_clone_results,
    save_clone_results,
)

from utils import (
    haversine_distance,
    calculate_speed,
    impossible_speed,
)


# ============================================================
# CAMERA 1 MEMORY
# ============================================================

camera1_database = []


# ============================================================
# CONFIGURATION / THRESHOLDS
# ============================================================

# ------------------------------------------------------------
# PLATE MATCHING
# ------------------------------------------------------------

# Minimum similarity required to create a cross-camera pair.
PLATE_MATCH_THRESHOLD = 0.85

# Strong plate match.
# Attribute mismatch with this level of plate match
# can produce CLONED.
PLATE_STRONG_THRESHOLD = 0.95


# ------------------------------------------------------------
# RE-ID
# ------------------------------------------------------------

# Initial operating thresholds.
# These are NOT universal benchmarks.
REID_STRONG_THRESHOLD = 0.80
REID_MEDIUM_THRESHOLD = 0.60


# ------------------------------------------------------------
# LOCATION / TIME
# ------------------------------------------------------------

# Same plate observed at different locations within this
# amount of time is considered near-simultaneous.
SIMULTANEOUS_TIME_MINUTES = 5.0

# Distance at or above this value is treated as a
# different camera location.
DIFFERENT_LOCATION_KM = 0.5


# ============================================================
# TEXT HELPERS
# ============================================================

def clean_text(value):
    """
    Safely convert a value to uppercase text.
    """

    if value is None:
        return ""

    return str(value).strip().upper()


def normalize_plate(plate):
    """
    Normalize license plate text.

    Example:
        KA 01 AB 1234
        KA-01-AB-1234
        ka01ab1234

    become:
        KA01AB1234
    """

    if plate is None:
        return ""

    text = str(plate).upper().strip()

    return "".join(
        character
        for character in text
        if character.isalnum()
    )


def value_available(value):
    """
    Return True when a detected attribute is actually usable.
    """

    text = clean_text(value)

    return text not in (
        "",
        "UNKNOWN",
        "N/A",
        "-",
        "NONE",
        "NULL",
    )


# ============================================================
# PLATE SIMILARITY
# ============================================================

def plate_similarity(
    plate1,
    plate2
):
    """
    Return plate similarity.

    0.0 = completely different
    1.0 = exact match
    """

    plate1 = normalize_plate(plate1)
    plate2 = normalize_plate(plate2)

    if not plate1 or not plate2:
        return 0.0

    if plate1 == plate2:
        return 1.0

    return float(
        SequenceMatcher(
            None,
            plate1,
            plate2
        ).ratio()
    )


# ============================================================
# RE-ID SIMILARITY
# ============================================================

def feature_similarity(
    feature1,
    feature2
):
    """
    Calculate cosine similarity between two Re-ID features.

    Returns:
        0.0 -> unavailable / invalid / no similarity
        1.0 -> highly similar feature direction

    NOTE:
    This is a similarity score, NOT an accuracy percentage
    and NOT a probability.
    """

    if feature1 is None or feature2 is None:
        return 0.0

    try:

        f1 = np.asarray(
            feature1,
            dtype=np.float32
        ).reshape(1, -1)

        f2 = np.asarray(
            feature2,
            dtype=np.float32
        ).reshape(1, -1)

        if f1.size == 0 or f2.size == 0:
            return 0.0

        if f1.shape[1] != f2.shape[1]:
            return 0.0

        similarity = cosine_similarity(
            f1,
            f2
        )[0][0]

        if not np.isfinite(similarity):
            return 0.0

        return float(similarity)

    except Exception:
        return 0.0


# ============================================================
# FEATURE ACCESS
# ============================================================

def _get_feature(
    features,
    index,
    vehicle
):
    """
    Support both dictionary and list/tuple feature storage.
    """

    if features is None:
        return None

    track_id = vehicle.get(
        "track_id"
    )

    # --------------------------------------------------------
    # Dictionary
    # --------------------------------------------------------

    if isinstance(features, dict):

        if track_id in features:
            return features.get(track_id)

        if str(track_id) in features:
            return features.get(str(track_id))

        return None

    # --------------------------------------------------------
    # List / tuple
    # --------------------------------------------------------

    try:

        if index < len(features):
            return features[index]

    except Exception:
        pass

    return None


# ============================================================
# STORE CAMERA 1
# ============================================================

def store_camera1_vehicles(
    vehicles,
    features
):
    """
    Store finalized Camera 1 vehicles and their Re-ID features.

    Called by detect.py.
    """

    global camera1_database

    camera1_database.clear()

    if vehicles is None:
        vehicles = []

    if features is None:
        features = []

    for index, vehicle in enumerate(
        vehicles
    ):

        if vehicle is None:
            continue

        vehicle_copy = dict(
            vehicle
        )

        feature = None

        track_id = vehicle_copy.get(
            "track_id",
            -1
        )

        # ----------------------------------------------------
        # Feature lookup
        # ----------------------------------------------------

        if isinstance(
            features,
            dict
        ):

            feature = features.get(
                track_id
            )

            if feature is None:
                feature = features.get(
                    str(track_id)
                )

        else:

            try:

                if index < len(features):
                    feature = features[index]

            except Exception:
                feature = None

        # ----------------------------------------------------
        # Normalize fields
        # ----------------------------------------------------

        vehicle_copy["plate"] = normalize_plate(
            vehicle_copy.get(
                "plate",
                ""
            )
        )

        vehicle_copy["vehicle_type"] = clean_text(
            vehicle_copy.get(
                "vehicle_type",
                "Unknown"
            )
        )

        vehicle_copy["color"] = clean_text(
            vehicle_copy.get(
                "color",
                "Unknown"
            )
        )

        camera1_database.append(
            {
                "vehicle": vehicle_copy,
                "feature": feature
            }
        )

    print(
        "Camera 1 vehicles stored:",
        len(camera1_database)
    )


# ============================================================
# CAMERA 1 DATABASE ACCESS
# ============================================================

def get_camera1_database():
    return camera1_database


def get_camera1_count():
    return len(camera1_database)


def clear_camera1_database():
    global camera1_database
    camera1_database.clear()


# ============================================================
# TIMESTAMP PARSING
# ============================================================

def parse_timestamp(value):
    """
    Convert supported timestamp formats into datetime.
    """

    if value is None:
        return None

    if isinstance(
        value,
        datetime
    ):
        return value

    text = str(value).strip()

    if not text:
        return None

    formats = [

        "%Y-%m-%d %H:%M:%S",

        "%Y-%m-%d %H:%M",

        "%Y/%m/%d %H:%M:%S",

        "%Y/%m/%d %H:%M",

        "%d-%m-%Y %H:%M:%S",

        "%d-%m-%Y %H:%M",

    ]

    for fmt in formats:

        try:

            return datetime.strptime(
                text,
                fmt
            )

        except ValueError:
            continue

    try:

        return datetime.fromisoformat(
            text
        )

    except Exception:
        return None


# ============================================================
# TIME DIFFERENCE
# ============================================================

def get_time_difference_minutes(
    timestamp1,
    timestamp2
):
    """
    Return absolute timestamp difference in minutes.

    None means the time difference cannot be calculated.
    """

    dt1 = parse_timestamp(
        timestamp1
    )

    dt2 = parse_timestamp(
        timestamp2
    )

    if dt1 is None or dt2 is None:
        return None

    seconds = abs(
        (
            dt2 - dt1
        ).total_seconds()
    )

    return seconds / 60.0


# ============================================================
# ATTRIBUTE COMPARISON
# ============================================================

def compare_vehicle_attributes(
    vehicle1,
    vehicle2
):
    """
    Compare ONLY detected Camera 1 and Camera 2 attributes.

    RTO information is completely ignored here.
    """

    type1 = clean_text(
        vehicle1.get(
            "vehicle_type",
            ""
        )
    )

    type2 = clean_text(
        vehicle2.get(
            "vehicle_type",
            ""
        )
    )

    color1 = clean_text(
        vehicle1.get(
            "color",
            ""
        )
    )

    color2 = clean_text(
        vehicle2.get(
            "color",
            ""
        )
    )

    type_available = (
        value_available(type1)
        and
        value_available(type2)
    )

    color_available = (
        value_available(color1)
        and
        value_available(color2)
    )

    type_match = (
        type_available
        and
        type1 == type2
    )

    color_match = (
        color_available
        and
        color1 == color2
    )

    type_mismatch = (
        type_available
        and
        type1 != type2
    )

    color_mismatch = (
        color_available
        and
        color1 != color2
    )

    return {

        "vehicle_type_match":
            type_match,

        "color_match":
            color_match,

        "vehicle_type_mismatch":
            type_mismatch,

        "color_mismatch":
            color_mismatch,

        "vehicle_type_available":
            type_available,

        "color_available":
            color_available,
    }


# ============================================================
# LOCATION + TIME ANALYSIS
# ============================================================

def analyze_location_time(
    vehicle1,
    vehicle2
):
    """
    Calculate:

        distance
        time difference
        speed
        impossible speed
        different location
        near-simultaneous observation
    """

    result = {

        # None instead of "N/A" keeps numeric columns
        # compatible with Pandas / PyArrow.
        "distance_km":
            None,

        "time_difference_minutes":
            None,

        "speed_kmph":
            None,

        "simultaneous":
            False,

        "different_location":
            False,

        "impossible_speed":
            False,
    }

    # ========================================================
    # COORDINATES
    # ========================================================

    try:

        lat1 = vehicle1.get(
            "latitude"
        )

        lon1 = vehicle1.get(
            "longitude"
        )

        lat2 = vehicle2.get(
            "latitude"
        )

        lon2 = vehicle2.get(
            "longitude"
        )

        coordinates_available = all(
            value is not None
            for value in (
                lat1,
                lon1,
                lat2,
                lon2
            )
        )

        if coordinates_available:

            distance = haversine_distance(
                lat1,
                lon1,
                lat2,
                lon2
            )

            distance = float(
                distance
            )

            if np.isfinite(distance):

                result[
                    "distance_km"
                ] = round(
                    distance,
                    3
                )

                result[
                    "different_location"
                ] = (
                    distance
                    >=
                    DIFFERENT_LOCATION_KM
                )

    except Exception as exc:

        print(
            "Distance calculation error:",
            exc
        )

    # ========================================================
    # TIME
    # ========================================================

    timestamp1 = vehicle1.get(
        "timestamp"
    )

    timestamp2 = vehicle2.get(
        "timestamp"
    )

    time_difference = (
        get_time_difference_minutes(
            timestamp1,
            timestamp2
        )
    )

    if time_difference is not None:

        result[
            "time_difference_minutes"
        ] = round(
            time_difference,
            2
        )

        result[
            "simultaneous"
        ] = (
            time_difference
            <=
            SIMULTANEOUS_TIME_MINUTES
        )

    # ========================================================
    # SPEED
    # ========================================================

    if (
        result["distance_km"] is not None
        and
        time_difference is not None
        and
        time_difference > 0
    ):

        try:

            speed = calculate_speed(
                result["distance_km"],
                timestamp1,
                timestamp2
            )

            speed = float(
                speed
            )

            if np.isfinite(speed):

                result[
                    "speed_kmph"
                ] = round(
                    speed,
                    2
                )

                result[
                    "impossible_speed"
                ] = bool(
                    impossible_speed(
                        speed
                    )
                )

        except Exception as exc:

            print(
                "Speed calculation error:",
                exc
            )

    return result


# ============================================================
# CLONE / ANOMALY SCORE
# ============================================================

def calculate_clone_score(
    vehicle_type_score,
    color_score,
    reid_score,
    speed_score,
    simultaneous_cross_location
):
    """
    Calculate physical inconsistency/anomaly evidence.

    Maximum:
        100

    IMPORTANT:
        This is NOT probability.
        This is NOT accuracy.

    Higher score = stronger physical inconsistency.
    """

    score = 0

    reasons = []

    # ========================================================
    # VEHICLE TYPE
    # ========================================================

    if vehicle_type_score == 0:

        score += 30

        reasons.append(
            "Vehicle Type Mismatch"
        )

    elif vehicle_type_score == 100:

        reasons.append(
            "Vehicle Type Match"
        )

    else:

        reasons.append(
            "Vehicle Type Unavailable"
        )

    # ========================================================
    # COLOR
    # ========================================================

    if color_score == 0:

        score += 30

        reasons.append(
            "Color Mismatch"
        )

    elif color_score == 100:

        reasons.append(
            "Color Match"
        )

    else:

        reasons.append(
            "Color Unavailable"
        )

    # ========================================================
    # RE-ID
    # ========================================================

    if reid_score is None:

        reasons.append(
            "Re-ID Not Available"
        )

    elif reid_score >= (
        REID_STRONG_THRESHOLD * 100
    ):

        reasons.append(
            f"Strong Re-ID ({reid_score:.2f})"
        )

    elif reid_score >= (
        REID_MEDIUM_THRESHOLD * 100
    ):

        # Moderate Re-ID is not itself a clone indicator.
        reasons.append(
            f"Moderate Re-ID ({reid_score:.2f})"
        )

    else:

        # Weak Re-ID is supporting inconsistency.
        score += 10

        reasons.append(
            f"Weak Re-ID ({reid_score:.2f})"
        )

    # ========================================================
    # SPEED
    # ========================================================

    if speed_score == 0:

        score += 30

        reasons.append(
            "Impossible Travel Speed"
        )

    elif speed_score == 100:

        reasons.append(
            "Travel Speed Feasible"
        )

    else:

        reasons.append(
            "Speed Unavailable"
        )

    # ========================================================
    # SIMULTANEOUS CROSS-LOCATION
    # ========================================================

    if simultaneous_cross_location:

        score += 40

        reasons.append(
            "Same plate at different locations "
            "within a short time"
        )

    # ========================================================
    # CAP
    # ========================================================

    score = min(
        100,
        score
    )

    return (
        score,
        reasons
    )


# ============================================================
# RTO LOOKUP
# ============================================================

def get_rto_details(
    plate1,
    plate2
):
    """
    RTO information is DISPLAY ONLY.

    It must NEVER affect:

        CLONED
        SUSPICIOUS
        GENUINE
    """

    registered = None

    # --------------------------------------------------------
    # Camera 2 preferred
    # --------------------------------------------------------

    if plate2:

        try:

            registered = (
                get_registered_vehicle(
                    plate2
                )
            )

        except Exception:
            registered = None

    # --------------------------------------------------------
    # Camera 1 fallback
    # --------------------------------------------------------

    if (
        registered is None
        and
        plate1
    ):

        try:

            registered = (
                get_registered_vehicle(
                    plate1
                )
            )

        except Exception:
            registered = None

    if registered is None:

        return {

            "owner":
                "Not Registered",

            "model":
                "Unknown",

            "vehicle_type":
                "Unknown",

            "color":
                "Unknown"
        }

    return {

        "owner":
            registered.get(
                "owner_name",
                "Not Registered"
            ),

        "model":
            registered.get(
                "model",
                "Unknown"
            ),

        "vehicle_type":
            registered.get(
                "vehicle_type",
                "Unknown"
            ),

        "color":
            registered.get(
                "color",
                "Unknown"
            )
    }


# ============================================================
# CREATE MATCHED RESULT
# ============================================================

def create_matched_result(
    vehicle1,
    feature1,
    vehicle2,
    feature2
):
    """
    Create one Camera 1 <-> Camera 2 comparison result.

    FINAL DECISION:
        Camera 1 vs Camera 2 ONLY.
    """

    # ========================================================
    # PLATES
    # ========================================================

    plate1 = normalize_plate(
        vehicle1.get(
            "plate",
            ""
        )
    )

    plate2 = normalize_plate(
        vehicle2.get(
            "plate",
            ""
        )
    )

    plate_score = (
        plate_similarity(
            plate1,
            plate2
        )
        * 100.0
    )

    plate_score = round(
        plate_score,
        2
    )

    # ========================================================
    # ATTRIBUTE COMPARISON
    # ========================================================

    attributes = compare_vehicle_attributes(
        vehicle1,
        vehicle2
    )

    type_match = attributes[
        "vehicle_type_match"
    ]

    color_match = attributes[
        "color_match"
    ]

    type_mismatch = attributes[
        "vehicle_type_mismatch"
    ]

    color_mismatch = attributes[
        "color_mismatch"
    ]

    # ========================================================
    # VEHICLE TYPE SCORE
    #
    # 100 = match
    # 0   = actual mismatch
    # None = unavailable
    # ========================================================

    if type_match:

        vehicle_type_score = 100

    elif type_mismatch:

        vehicle_type_score = 0

    else:

        vehicle_type_score = None

    # ========================================================
    # COLOR SCORE
    #
    # 100 = match
    # 0   = actual mismatch
    # None = unavailable
    # ========================================================

    if color_match:

        color_score = 100

    elif color_mismatch:

        color_score = 0

    else:

        color_score = None

    # ========================================================
    # RE-ID
    # ========================================================

    if (
        feature1 is None
        or
        feature2 is None
    ):

        reid_score = None

    else:

        reid_similarity = feature_similarity(
            feature1,
            feature2
        )

        reid_score = round(
            max(
                0.0,
                min(
                    1.0,
                    reid_similarity
                )
            )
            * 100.0,
            2
        )

    # ========================================================
    # LOCATION + TIME + SPEED
    # ========================================================

    travel = analyze_location_time(
        vehicle1,
        vehicle2
    )

    # ========================================================
    # SPEED SCORE
    #
    # 100 = travel feasible
    # 0   = impossible speed
    # None = speed unavailable
    # ========================================================

    if travel[
        "speed_kmph"
    ] is None:

        speed_score = None

    elif travel[
        "impossible_speed"
    ]:

        speed_score = 0

    else:

        speed_score = 100

    # ========================================================
    # SAME PLATE / CROSS-LOCATION
    # ========================================================

    same_strong_plate = (
        plate_score
        >=
        (
            PLATE_STRONG_THRESHOLD
            * 100.0
        )
    )

    same_partial_plate = (
        plate_score
        >=
        (
            PLATE_MATCH_THRESHOLD
            * 100.0
        )
    )

    simultaneous_cross_location = (

        same_strong_plate

        and

        travel[
            "different_location"
        ]

        and

        travel[
            "simultaneous"
        ]
    )

    impossible_travel = (
        travel[
            "impossible_speed"
        ]
    )

    detected_attribute_mismatch = (
        type_mismatch
        or
        color_mismatch
    )

    # ========================================================
    # CLONE SCORE
    # ========================================================

    clone_score, score_reasons = (
        calculate_clone_score(
            vehicle_type_score,
            color_score,
            reid_score,
            speed_score,
            simultaneous_cross_location
        )
    )

    # ========================================================
    # RTO DISPLAY INFORMATION ONLY
    # ========================================================

    rto = get_rto_details(
        plate1,
        plate2
    )

    # ========================================================
    # REASONS
    # ========================================================

    reasons = []

    # --------------------------------------------------------
    # Plate
    # --------------------------------------------------------

    if plate_score >= 95:

        reasons.append(
            "Exact/Strong Plate Match"
        )

    elif plate_score >= 85:

        reasons.append(
            "Strong Partial Plate Match"
        )

    else:

        reasons.append(
            "Plate Similarity"
        )

    # --------------------------------------------------------
    # Vehicle Type
    # --------------------------------------------------------

    if type_match:

        reasons.append(
            "Vehicle Type Match"
        )

    elif type_mismatch:

        reasons.append(
            "Vehicle Type Mismatch"
        )

    else:

        reasons.append(
            "Vehicle Type Unavailable"
        )

    # --------------------------------------------------------
    # Color
    # --------------------------------------------------------

    if color_match:

        reasons.append(
            "Color Match"
        )

    elif color_mismatch:

        reasons.append(
            "Color Mismatch"
        )

    else:

        reasons.append(
            "Color Unavailable"
        )

    # --------------------------------------------------------
    # Re-ID
    # --------------------------------------------------------

    if reid_score is None:

        reasons.append(
            "Re-ID Not Available"
        )

    elif reid_score >= (
        REID_STRONG_THRESHOLD * 100
    ):

        reasons.append(
            "Strong Re-ID"
        )

    elif reid_score >= (
        REID_MEDIUM_THRESHOLD * 100
    ):

        reasons.append(
            "Moderate Re-ID"
        )

    else:

        reasons.append(
            "Weak Re-ID"
        )

    # --------------------------------------------------------
    # Speed
    # --------------------------------------------------------

    if speed_score == 100:

        reasons.append(
            "Travel Speed Feasible"
        )

    elif speed_score == 0:

        reasons.append(
            "Impossible Travel Speed"
        )

    # ========================================================
    # FINAL STATUS
    #
    # PRIORITY:
    #
    # 1. Strong plate + physical mismatch
    #       -> CLONED
    #
    # 2. Strong plate + distant cameras + near same time
    #       -> SUSPICIOUS
    #
    # 3. Strong plate + impossible speed
    #       -> SUSPICIOUS
    #
    # 4. Partial plate + supporting evidence
    #       -> SUSPICIOUS
    #
    # 5. Strong plate + consistent information
    #       -> GENUINE
    #
    # 6. Otherwise
    #       -> GENUINE
    #
    # RTO IS NEVER USED HERE.
    # ========================================================

    # --------------------------------------------------------
    # RULE 1 - CLONED
    # --------------------------------------------------------

    if (
        same_strong_plate
        and
        detected_attribute_mismatch
    ):

        status = "CLONED"

        if type_mismatch:

            reasons.append(
                "Same number plate but different "
                "vehicle type between Camera 1 and Camera 2"
            )

        if color_mismatch:

            reasons.append(
                "Same number plate but different "
                "vehicle color between Camera 1 and Camera 2"
            )

        reasons.append(
            "Possible cloned number plate"
        )

    # --------------------------------------------------------
    # RULE 2 - SUSPICIOUS CROSS-CAMERA LOCATION/TIME
    # --------------------------------------------------------

    elif simultaneous_cross_location:

        status = "SUSPICIOUS"

        reasons.append(
            "Same plate detected at different "
            "camera locations within a short time"
        )

        reasons.append(
            "Possible cloned number plate"
        )

    # --------------------------------------------------------
    # RULE 3 - SUSPICIOUS IMPOSSIBLE TRAVEL
    # --------------------------------------------------------

    elif (
        same_strong_plate
        and
        impossible_travel
    ):

        status = "SUSPICIOUS"

        reasons.append(
            "Impossible travel speed between cameras"
        )

        reasons.append(
            "Possible cloned number plate"
        )

    # --------------------------------------------------------
    # RULE 4 - PARTIAL PLATE + SUPPORTING EVIDENCE
    # --------------------------------------------------------

    elif same_partial_plate:

        supporting_evidence = (

            (
                reid_score is not None
                and
                reid_score >= 80
            )

            or

            (
                type_match
                and
                color_match
            )
        )

        if supporting_evidence:

            status = "SUSPICIOUS"

            reasons.append(
                "Partial plate match supported by "
                "additional vehicle evidence"
            )

        else:

            status = "GENUINE"

            reasons.append(
                "Partial plate similarity without "
                "sufficient supporting evidence"
            )

    # --------------------------------------------------------
    # RULE 5 - STRONG PLATE + CONSISTENT INFORMATION
    # --------------------------------------------------------

    elif same_strong_plate:

        status = "GENUINE"

        reasons.append(
            "Same plate and consistent detected "
            "vehicle information"
        )

    # --------------------------------------------------------
    # RULE 6 - OTHER IMPOSSIBLE SPEED
    # --------------------------------------------------------

    elif impossible_travel:

        status = "SUSPICIOUS"

        reasons.append(
            "Impossible travel speed detected"
        )

    # --------------------------------------------------------
    # RULE 7 - NO STRONG EVIDENCE
    # --------------------------------------------------------

    else:

        status = "GENUINE"

        reasons.append(
            "No sufficient cross-camera clone evidence"
        )

    # ========================================================
    # FINAL RESULT DICTIONARY
    # ========================================================

    return {

        # ----------------------------------------------------
        # Plates
        # ----------------------------------------------------

        "camera1_plate":
            plate1,

        "camera2_plate":
            plate2,

        # ----------------------------------------------------
        # RTO - DISPLAY ONLY
        # ----------------------------------------------------

        "registered_owner":
            rto[
                "owner"
            ],

        "registered_model":
            rto[
                "model"
            ],

        "registered_vehicle_type":
            rto[
                "vehicle_type"
            ],

        # ----------------------------------------------------
        # Detected vehicle type
        # ----------------------------------------------------

        "camera1_vehicle_type":
            clean_text(
                vehicle1.get(
                    "vehicle_type",
                    "Unknown"
                )
            ),

        "camera2_vehicle_type":
            clean_text(
                vehicle2.get(
                    "vehicle_type",
                    "Unknown"
                )
            ),

        # ----------------------------------------------------
        # RTO color - display only
        # ----------------------------------------------------

        "registered_color":
            rto[
                "color"
            ],

        # ----------------------------------------------------
        # Detected colors
        # ----------------------------------------------------

        "camera1_color":
            clean_text(
                vehicle1.get(
                    "color",
                    "Unknown"
                )
            ),

        "camera2_color":
            clean_text(
                vehicle2.get(
                    "color",
                    "Unknown"
                )
            ),

        # ----------------------------------------------------
        # SCORES
        # ----------------------------------------------------

        "plate_score":
            plate_score,

        "vehicle_type_score":
            vehicle_type_score,

        "color_score":
            color_score,

        "reid_score":
            reid_score,

        "speed_score":
            speed_score,

        "clone_score":
            round(
                float(
                    clone_score
                ),
                2
            ),

        # ----------------------------------------------------
        # Travel
        # ----------------------------------------------------

        "distance_km":
            travel[
                "distance_km"
            ],

        "time_difference_minutes":
            travel[
                "time_difference_minutes"
            ],

        "speed_kmph":
            travel[
                "speed_kmph"
            ],

        # ----------------------------------------------------
        # Final
        # ----------------------------------------------------

        "status":
            status,

        "reasons":
            ", ".join(reasons)
    }


# ============================================================
# CREATE UNMATCHED RESULT
# ============================================================

def create_unmatched_result(
    vehicle,
    camera_number
):
    """
    Create a row for a vehicle appearing in only one camera.

    IMPORTANT:
        RTO information is DISPLAY ONLY.

    Since no cross-camera comparison exists:
        scores = None
        travel values = None
        status = GENUINE

    This avoids falsely implying that a score of 0 means
    an actual mismatch.
    """

    if vehicle is None:
        return None

    plate = normalize_plate(
        vehicle.get(
            "plate",
            ""
        )
    )

    if not plate:
        return None

    # --------------------------------------------------------
    # RTO display information only
    # --------------------------------------------------------

    rto = get_rto_details(
        plate,
        plate
    )

    detected_type = clean_text(
        vehicle.get(
            "vehicle_type",
            "Unknown"
        )
    )

    detected_color = clean_text(
        vehicle.get(
            "color",
            "Unknown"
        )
    )

    # --------------------------------------------------------
    # No cross-camera evidence
    # --------------------------------------------------------

    status = "GENUINE"

    reason = (
        "Vehicle detected in only one camera; "
        "no cross-camera match found"
    )

    # ========================================================
    # CAMERA 1 ONLY
    # ========================================================

    if camera_number == 1:

        return {

            "camera1_plate":
                plate,

            "camera2_plate":
                "-",

            "registered_owner":
                rto[
                    "owner"
                ],

            "registered_model":
                rto[
                    "model"
                ],

            "registered_vehicle_type":
                rto[
                    "vehicle_type"
                ],

            "camera1_vehicle_type":
                detected_type,

            "camera2_vehicle_type":
                "-",

            "registered_color":
                rto[
                    "color"
                ],

            "camera1_color":
                detected_color,

            "camera2_color":
                "-",

            # No comparison performed
            "plate_score":
                None,

            "vehicle_type_score":
                None,

            "color_score":
                None,

            "reid_score":
                None,

            "speed_score":
                None,

            "clone_score":
                None,

            "distance_km":
                None,

            "time_difference_minutes":
                None,

            "speed_kmph":
                None,

            "status":
                status,

            "reasons":
                reason
        }

    # ========================================================
    # CAMERA 2 ONLY
    # ========================================================

    return {

        "camera1_plate":
            "-",

        "camera2_plate":
            plate,

        "registered_owner":
            rto[
                "owner"
            ],

        "registered_model":
            rto[
                "model"
            ],

        "registered_vehicle_type":
            rto[
                "vehicle_type"
            ],

        "camera1_vehicle_type":
            "-",

        "camera2_vehicle_type":
            detected_type,

        "registered_color":
            rto[
                "color"
            ],

        "camera1_color":
            "-",

        "camera2_color":
            detected_color,

        # No comparison performed
        "plate_score":
            None,

        "vehicle_type_score":
            None,

        "color_score":
            None,

        "reid_score":
            None,

        "speed_score":
            None,

        "clone_score":
            None,

        "distance_km":
            None,

        "time_difference_minutes":
            None,

        "speed_kmph":
            None,

        "status":
            status,

        "reasons":
            reason
    }


# ============================================================
# MAIN CAMERA 1 <-> CAMERA 2 COMPARISON
# ============================================================

def compare_camera2_vehicles(
    camera2_vehicles,
    camera2_features
):
    """
    Compare finalized Camera 2 vehicles against Camera 1.

    PROCESS:

        1. Build all possible Camera 1/Camera 2 pairs
        2. Calculate plate similarity
        3. Calculate type/color similarity
        4. Calculate Re-ID similarity
        5. Select strongest one-to-one plate matches
        6. Apply final decision rules
        7. Add unmatched vehicles
        8. Sort CLONED -> SUSPICIOUS -> GENUINE
        9. Save to database
    """

    results = []

    if camera2_vehicles is None:
        camera2_vehicles = []

    # ========================================================
    # CLEAR PREVIOUS CLONE RESULTS
    # ========================================================

    try:

        clear_clone_results()

    except Exception as exc:

        print(
            "Warning: unable to clear previous clone results:",
            exc
        )

    # ========================================================
    # CAMERA 1 EMPTY
    # ========================================================

    if not camera1_database:

        for vehicle2 in camera2_vehicles:

            result = create_unmatched_result(
                vehicle2,
                camera_number=2
            )

            if result is not None:
                results.append(result)

        if results:

            try:

                save_clone_results(
                    results
                )

            except Exception as exc:

                print(
                    "Clone result database save error:",
                    exc
                )

        return results

    # ========================================================
    # BUILD ALL CANDIDATES
    # ========================================================

    candidates = []

    for camera2_index, original_vehicle2 in enumerate(
        camera2_vehicles
    ):

        if original_vehicle2 is None:
            continue

        vehicle2 = dict(
            original_vehicle2
        )

        plate2 = normalize_plate(
            vehicle2.get(
                "plate",
                ""
            )
        )

        if not plate2:
            continue

        feature2 = _get_feature(
            camera2_features,
            camera2_index,
            vehicle2
        )

        # ----------------------------------------------------
        # Compare Camera 2 vehicle with every Camera 1 vehicle
        # ----------------------------------------------------

        for camera1_index, item in enumerate(
            camera1_database
        ):

            vehicle1 = item.get(
                "vehicle",
                {}
            )

            if not vehicle1:
                continue

            plate1 = normalize_plate(
                vehicle1.get(
                    "plate",
                    ""
                )
            )

            if not plate1:
                continue

            feature1 = item.get(
                "feature"
            )

            # ------------------------------------------------
            # Plate
            # ------------------------------------------------

            pscore = plate_similarity(
                plate1,
                plate2
            )

            # ------------------------------------------------
            # Type/color
            # ------------------------------------------------

            attributes = compare_vehicle_attributes(
                vehicle1,
                vehicle2
            )

            type_match = attributes[
                "vehicle_type_match"
            ]

            color_match = attributes[
                "color_match"
            ]

            # ------------------------------------------------
            # Re-ID
            # ------------------------------------------------

            reid = feature_similarity(
                feature1,
                feature2
            )

            # ------------------------------------------------
            # Candidate score
            #
            # IMPORTANT:
            # This is ONLY used for pair selection.
            #
            # It is NOT displayed as Clone Score.
            # ------------------------------------------------

            candidate_score = (

                pscore * 0.60

                +

                (
                    1.0
                    if type_match
                    else 0.0
                ) * 0.15

                +

                (
                    1.0
                    if color_match
                    else 0.0
                ) * 0.10

                +

                reid * 0.15
            )

            candidates.append(
                {

                    "camera1_index":
                        camera1_index,

                    "camera2_index":
                        camera2_index,

                    "vehicle1":
                        vehicle1,

                    "vehicle2":
                        vehicle2,

                    "feature1":
                        feature1,

                    "feature2":
                        feature2,

                    "plate_score":
                        pscore,

                    "candidate_score":
                        candidate_score
                }
            )

    # ========================================================
    # SORT BEST CANDIDATES
    # ========================================================

    candidates.sort(
        key=lambda item: (
            item[
                "plate_score"
            ],
            item[
                "candidate_score"
            ]
        ),
        reverse=True
    )

    matched_camera1 = set()
    matched_camera2 = set()

    # ========================================================
    # ONE-TO-ONE MATCHING
    # ========================================================

    for candidate in candidates:

        camera1_index = candidate[
            "camera1_index"
        ]

        camera2_index = candidate[
            "camera2_index"
        ]

        plate_score = candidate[
            "plate_score"
        ]

        # ----------------------------------------------------
        # Prevent duplicate use
        # ----------------------------------------------------

        if camera1_index in matched_camera1:
            continue

        if camera2_index in matched_camera2:
            continue

        # ----------------------------------------------------
        # Weak plate = no cross-camera match
        # ----------------------------------------------------

        if plate_score < PLATE_MATCH_THRESHOLD:
            continue

        # ----------------------------------------------------
        # Create actual result
        # ----------------------------------------------------

        result = create_matched_result(
            candidate[
                "vehicle1"
            ],

            candidate[
                "feature1"
            ],

            candidate[
                "vehicle2"
            ],

            candidate[
                "feature2"
            ]
        )

        results.append(
            result
        )

        matched_camera1.add(
            camera1_index
        )

        matched_camera2.add(
            camera2_index
        )

    # ========================================================
    # CAMERA 1 ONLY
    # ========================================================

    for camera1_index, item in enumerate(
        camera1_database
    ):

        if camera1_index in matched_camera1:
            continue

        vehicle1 = item.get(
            "vehicle"
        )

        if vehicle1 is None:
            continue

        result = create_unmatched_result(
            vehicle1,
            camera_number=1
        )

        if result is not None:
            results.append(
                result
            )

    # ========================================================
    # CAMERA 2 ONLY
    # ========================================================

    for camera2_index, vehicle2 in enumerate(
        camera2_vehicles
    ):

        if camera2_index in matched_camera2:
            continue

        if vehicle2 is None:
            continue

        result = create_unmatched_result(
            vehicle2,
            camera_number=2
        )

        if result is not None:
            results.append(
                result
            )

    # ========================================================
    # SORT FINAL RESULTS
    #
    # CLONED -> SUSPICIOUS -> GENUINE
    # ========================================================

    status_priority = {

        "CLONED":
            0,

        "SUSPICIOUS":
            1,

        "GENUINE":
            2
    }

    results.sort(
        key=lambda row:
            status_priority.get(
                row.get(
                    "status",
                    "GENUINE"
                ),
                3
            )
    )

    # ========================================================
    # SAVE TO DATABASE
    # ========================================================

    if results:

        try:

            saved_count = save_clone_results(
                results
            )

            print(
                "Clone results saved to database:",
                saved_count
            )

        except Exception as exc:

            print(
                "Clone result database save error:",
                exc
            )

    # ========================================================
    # DEBUG
    # ========================================================

    print(
        "Clone comparison completed:",
        len(results),
        "rows"
    )

    return results


# ============================================================
# SINGLE VEHICLE TEST
# ============================================================

def compare_single_vehicle(
    camera1_vehicle,
    camera1_feature,
    camera2_vehicle,
    camera2_feature=None
):
    """
    Compare one Camera 1 vehicle against one Camera 2 vehicle.
    """

    global camera1_database

    old_database = camera1_database

    try:

        camera1_database = [
            {
                "vehicle":
                    dict(
                        camera1_vehicle
                    ),

                "feature":
                    camera1_feature
            }
        ]

        results = compare_camera2_vehicles(
            [camera2_vehicle],
            [camera2_feature]
        )

        if results:
            return results[0]

        return None

    finally:

        camera1_database = old_database


# ============================================================
# DEBUG CAMERA 1 DATABASE
# ============================================================

def print_camera1_database():

    print()
    print(
        "=============================================="
    )

    print(
        "CAMERA 1 CLONE DATABASE"
    )

    print(
        "=============================================="
    )

    for index, item in enumerate(
        camera1_database,
        start=1
    ):

        vehicle = item.get(
            "vehicle",
            {}
        )

        feature = item.get(
            "feature"
        )

        print(
            f"{index}. "
            f"Plate={vehicle.get('plate', '')} | "
            f"Type={vehicle.get('vehicle_type', '')} | "
            f"Color={vehicle.get('color', '')} | "
            f"Track={vehicle.get('track_id', -1)} | "
            f"ReID={'YES' if feature is not None else 'NO'}"
        )

    print(
        "=============================================="
    )


# ============================================================
# RESET
# ============================================================

def reset_clone_detector():

    global camera1_database

    camera1_database.clear()