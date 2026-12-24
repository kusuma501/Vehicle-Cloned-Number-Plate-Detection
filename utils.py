# ============================================================
# utils.py
# Project1 - Vehicle Clone Detection
#
# Utility functions for:
#   1. GPS distance calculation
#   2. Camera-to-camera travel time
#   3. Vehicle speed estimation
#   4. Impossible travel detection
#
# IMPORTANT:
# - No changes to detect.py
# - No changes to OCR
# - No changes to color detection
# - No changes to Re-ID
# ============================================================

import math
from datetime import datetime


# ============================================================
# CONFIGURATION
# ============================================================

# Earth radius in kilometers.
EARTH_RADIUS_KM = 6371.0

# Maximum physically reasonable vehicle speed used by
# the current Project1 clone-detection pipeline.
#
# If estimated speed is above this value, the travel is
# considered impossible/suspicious.
MAX_VEHICLE_SPEED_KMPH = 150.0


# ============================================================
# SAFE FLOAT CONVERSION
# ============================================================

def _to_float(value):
    """
    Safely convert a value to float.

    Returns None when conversion fails.
    """

    if value is None:
        return None

    try:
        number = float(value)

    except (TypeError, ValueError):
        return None

    if not math.isfinite(number):
        return None

    return number


# ============================================================
# GPS COORDINATE VALIDATION
# ============================================================

def _valid_latitude(latitude):
    """
    Validate latitude.
    """

    value = _to_float(latitude)

    if value is None:
        return False

    return -90.0 <= value <= 90.0


def _valid_longitude(longitude):
    """
    Validate longitude.
    """

    value = _to_float(longitude)

    if value is None:
        return False

    return -180.0 <= value <= 180.0


# ============================================================
# HAVERSINE DISTANCE
# ============================================================

def haversine_distance(
    lat1,
    lon1,
    lat2,
    lon2
):
    """
    Calculate geographical distance between two GPS points.

    Returns:
        Distance in kilometers rounded to 3 decimals.

    Returns 0.0 when coordinates are invalid.
    """

    # --------------------------------------------------------
    # Convert once
    # --------------------------------------------------------

    lat1_value = _to_float(lat1)
    lon1_value = _to_float(lon1)
    lat2_value = _to_float(lat2)
    lon2_value = _to_float(lon2)

    # --------------------------------------------------------
    # Validate converted values
    # --------------------------------------------------------

    if lat1_value is None:
        return 0.0

    if lon1_value is None:
        return 0.0

    if lat2_value is None:
        return 0.0

    if lon2_value is None:
        return 0.0

    if not (
        -90.0 <= lat1_value <= 90.0
    ):
        return 0.0

    if not (
        -180.0 <= lon1_value <= 180.0
    ):
        return 0.0

    if not (
        -90.0 <= lat2_value <= 90.0
    ):
        return 0.0

    if not (
        -180.0 <= lon2_value <= 180.0
    ):
        return 0.0

    # --------------------------------------------------------
    # Now Pylance knows all values are floats
    # --------------------------------------------------------

    lat1_rad = math.radians(
        lat1_value
    )

    lon1_rad = math.radians(
        lon1_value
    )

    lat2_rad = math.radians(
        lat2_value
    )

    lon2_rad = math.radians(
        lon2_value
    )

    # --------------------------------------------------------
    # Difference
    # --------------------------------------------------------

    dlat = (
        lat2_rad - lat1_rad
    )

    dlon = (
        lon2_rad - lon1_rad
    )

    # --------------------------------------------------------
    # Haversine
    # --------------------------------------------------------

    a = (
        math.sin(dlat / 2.0) ** 2
        +
        math.cos(lat1_rad)
        *
        math.cos(lat2_rad)
        *
        math.sin(dlon / 2.0) ** 2
    )

    # Numerical safety
    a = max(
        0.0,
        min(
            1.0,
            a
        )
    )

    c = (
        2.0
        *
        math.atan2(
            math.sqrt(a),
            math.sqrt(1.0 - a)
        )
    )

    distance = (
        EARTH_RADIUS_KM * c
    )

    if not math.isfinite(
        distance
    ):
        return 0.0

    return round(
        distance,
        3
    )


# ============================================================
# TIMESTAMP PARSING
# ============================================================

def parse_timestamp(value):
    """
    Convert a timestamp into a datetime object.

    Supports the timestamp format currently used by your
    Project1 app:

        YYYY-MM-DD HH:MM:SS

    Additional common formats are accepted for robustness.

    Returns:
        datetime object or None.
    """

    if value is None:
        return None

    if isinstance(
        value,
        datetime
    ):
        return value

    text = str(
        value
    ).strip()

    if not text:
        return None

    supported_formats = [

        "%Y-%m-%d %H:%M:%S",

        "%Y-%m-%d %H:%M",

        "%Y/%m/%d %H:%M:%S",

        "%Y/%m/%d %H:%M",

        "%d-%m-%Y %H:%M:%S",

        "%d-%m-%Y %H:%M"

    ]

    for fmt in supported_formats:

        try:

            return datetime.strptime(
                text,
                fmt
            )

        except ValueError:
            continue

    # --------------------------------------------------------
    # ISO fallback
    # --------------------------------------------------------

    try:

        return datetime.fromisoformat(
            text
        )

    except (TypeError, ValueError):
        return None


# ============================================================
# TIME DIFFERENCE
# ============================================================

def calculate_time_difference(
    time1,
    time2
):
    """
    Calculate time difference in seconds.

    Returns:
        Positive/negative seconds depending on timestamp order.

    Returns None when timestamps cannot be parsed.
    """

    t1 = parse_timestamp(
        time1
    )

    t2 = parse_timestamp(
        time2
    )

    if t1 is None or t2 is None:
        return None

    return (
        t2 - t1
    ).total_seconds()


# ============================================================
# ABSOLUTE TIME DIFFERENCE
# ============================================================

def absolute_time_difference_seconds(
    time1,
    time2
):
    """
    Return absolute time difference in seconds.
    """

    difference = calculate_time_difference(
        time1,
        time2
    )

    if difference is None:
        return None

    return abs(
        difference
    )


# ============================================================
# TIME DIFFERENCE IN MINUTES
# ============================================================

def time_difference_minutes(
    time1,
    time2
):
    """
    Return absolute time difference in minutes.
    """

    seconds = absolute_time_difference_seconds(
        time1,
        time2
    )

    if seconds is None:
        return None

    return round(
        seconds / 60.0,
        2
    )


# ============================================================
# CALCULATE VEHICLE SPEED
# ============================================================

def calculate_speed(
    distance_km,
    time1,
    time2
):
    """
    Calculate average vehicle speed between two cameras.

    Formula:

        speed = distance / time

    distance:
        kilometers

    time:
        hours

    Returns:
        speed in km/h rounded to 2 decimals.

    Returns 0.0 when:
        - timestamps are invalid
        - timestamps are equal
        - Camera 2 timestamp is not later
        - distance is invalid
    """

    # --------------------------------------------------------
    # Validate distance
    # --------------------------------------------------------

    distance = _to_float(
        distance_km
    )

    if distance is None:
        return 0.0

    if distance < 0:
        return 0.0

    # --------------------------------------------------------
    # Parse timestamps
    # --------------------------------------------------------

    t1 = parse_timestamp(
        time1
    )

    t2 = parse_timestamp(
        time2
    )

    if t1 is None or t2 is None:
        return 0.0

    # --------------------------------------------------------
    # Calculate elapsed time
    # --------------------------------------------------------

    seconds = (
        t2 - t1
    ).total_seconds()

    # Camera 2 should occur after Camera 1.
    #
    # Equal/negative time cannot be used for normal
    # travel-speed calculation.
    # --------------------------------------------------------

    if seconds <= 0:
        return 0.0

    hours = (
        seconds / 3600.0
    )

    if hours <= 0:
        return 0.0

    # --------------------------------------------------------
    # Speed
    # --------------------------------------------------------

    speed = (
        distance / hours
    )

    if not math.isfinite(speed):
        return 0.0

    return round(
        speed,
        2
    )


# ============================================================
# IMPOSSIBLE SPEED
# ============================================================

def impossible_speed(
    speed
):
    """
    Determine whether the estimated travel speed is
    physically implausible for the Project1 scenario.

    Returns:
        True  -> speed exceeds 150 km/h
        False -> otherwise
    """

    value = _to_float(
        speed
    )

    if value is None:
        return False

    if value < 0:
        return False

    return (
        value >
        MAX_VEHICLE_SPEED_KMPH
    )


# ============================================================
# SPEED STATUS
# ============================================================

def get_speed_status(
    speed
):
    """
    Return a readable speed classification.

    Possible values:

        "NORMAL"
        "IMPOSSIBLE"
        "UNKNOWN"
    """

    value = _to_float(
        speed
    )

    if value is None:
        return "UNKNOWN"

    if impossible_speed(
        value
    ):
        return "IMPOSSIBLE"

    return "NORMAL"


# ============================================================
# CAMERA TRAVEL ANALYSIS
# ============================================================

def analyze_travel(
    lat1,
    lon1,
    lat2,
    lon2,
    time1,
    time2
):
    """
    Convenience function for clone detection.

    Returns:

        distance_km
        time_difference_minutes
        speed_kmph
        impossible_speed
    """

    distance = haversine_distance(
        lat1,
        lon1,
        lat2,
        lon2
    )

    minutes = time_difference_minutes(
        time1,
        time2
    )

    speed = calculate_speed(
        distance,
        time1,
        time2
    )

    impossible = impossible_speed(
        speed
    )

    return {
        "distance_km": distance,

        "time_difference_minutes":
            minutes
            if minutes is not None
            else "N/A",

        "speed_kmph":
            speed
            if (
                minutes is not None
                and minutes > 0
            )
            else "N/A",

        "impossible_speed":
            impossible
    }


# ============================================================
# TEST FUNCTION
# ============================================================

def test_utils():
    """
    Basic self-test for the Project1 travel utilities.
    """

    # --------------------------------------------------------
    # Same coordinates
    # --------------------------------------------------------

    distance_same = haversine_distance(
        13.1734,
        77.5632,
        13.1734,
        77.5632
    )

    # --------------------------------------------------------
    # Rajanukunte -> Yelahanka test coordinates
    # --------------------------------------------------------

    distance = haversine_distance(
        13.1734,
        77.5632,
        13.1000,
        77.5963
    )

    # --------------------------------------------------------
    # Two-minute travel
    # --------------------------------------------------------

    speed = calculate_speed(
        distance,
        "2026-08-23 10:00:00",
        "2026-08-23 10:02:00"
    )

    return {
        "same_location_distance_km":
            distance_same,

        "camera_distance_km":
            distance,

        "two_minute_speed_kmph":
            speed,

        "impossible":
            impossible_speed(
                speed
            ),

        "time_difference_minutes":
            time_difference_minutes(
                "2026-08-23 10:00:00",
                "2026-08-23 10:02:00"
            )
    }


# ============================================================
# MODULE TEST
# ============================================================

if __name__ == "__main__":

    print(
        "Project1 utils.py test"
    )

    print(
        test_utils()
    )