# ============================================================
# registration.py
# Project1 - Vehicle Registration Database Helper
#
# IMPORTANT:
# - No body_type
# - Uses the same registered_vehicles schema as database.py
# - Keeps save_registration() and get_registered_vehicle()
#   available to the rest of Project1
# ============================================================

import sqlite3


# ============================================================
# DATABASE
# ============================================================

DATABASE = "vehicle_clone_detection.db"


# ============================================================
# NORMALIZE PLATE
# ============================================================

def normalize_plate(plate_number):
    """
    Normalize a registration number plate.

    Example:
        ka 01 ab 1234
        KA01AB1234

    become:
        KA01AB1234
    """

    if plate_number is None:
        return ""

    return "".join(
        str(plate_number)
        .upper()
        .strip()
        .split()
    )


# ============================================================
# SAVE / UPDATE REGISTRATION
# ============================================================

def save_registration(
    plate_number,
    owner_name,
    model,
    color,
    vehicle_type,
    fuel_type,
    registration_year
):
    """
    Save or update one registered vehicle.

    Database fields used:

        plate
        owner_name
        manufacturer
        model
        vehicle_type
        color
        fuel_type
        registration_year
        engine_number
        chassis_number
        registration_status

    This function only receives the fields currently used
    by the registration form.

    No body_type is used.
    """

    plate = normalize_plate(
        plate_number
    )

    if not plate:
        raise ValueError(
            "Plate number cannot be empty."
        )

    conn = sqlite3.connect(
        DATABASE
    )

    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO registered_vehicles(

            plate,

            owner_name,

            manufacturer,

            model,

            vehicle_type,

            color,

            fuel_type,

            registration_year,

            engine_number,

            chassis_number,

            registration_status

        )

        VALUES(

            ?,
            ?,
            ?,
            ?,
            ?,
            ?,
            ?,
            ?,
            ?,
            ?,
            ?

        )

        ON CONFLICT(plate)
        DO UPDATE SET

            owner_name =
                excluded.owner_name,

            model =
                excluded.model,

            vehicle_type =
                excluded.vehicle_type,

            color =
                excluded.color,

            fuel_type =
                excluded.fuel_type,

            registration_year =
                excluded.registration_year

        """,
        (
            plate,

            owner_name,

            "",

            model,

            vehicle_type,

            color,

            fuel_type,

            registration_year,

            "",

            "",

            "ACTIVE"
        )
    )

    conn.commit()

    conn.close()


# ============================================================
# GET REGISTERED VEHICLE
# ============================================================

def get_registered_vehicle(
    plate_number
):
    """
    Return one registered vehicle for the supplied plate.

    Returns:
        sqlite3.Row
        or
        None
    """

    plate = normalize_plate(
        plate_number
    )

    if not plate:
        return None

    conn = sqlite3.connect(
        DATABASE
    )

    conn.row_factory = sqlite3.Row

    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *

        FROM registered_vehicles

        WHERE plate = ?

        """,
        (
            plate,
        )
    )

    vehicle = cursor.fetchone()

    conn.close()

    return vehicle


# ============================================================
# GET ALL REGISTERED VEHICLES
# ============================================================

def get_all_registered_vehicles():
    """
    Return all registered vehicles.
    """

    conn = sqlite3.connect(
        DATABASE
    )

    conn.row_factory = sqlite3.Row

    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *

        FROM registered_vehicles

        ORDER BY plate
        """
    )

    rows = cursor.fetchall()

    conn.close()

    return rows


# ============================================================
# DELETE REGISTERED VEHICLE
# ============================================================

def delete_registration(
    plate_number
):
    """
    Delete one registered vehicle.
    """

    plate = normalize_plate(
        plate_number
    )

    if not plate:
        return

    conn = sqlite3.connect(
        DATABASE
    )

    cursor = conn.cursor()

    cursor.execute(
        """
        DELETE FROM registered_vehicles

        WHERE plate = ?

        """,
        (
            plate,
        )
    )

    conn.commit()

    conn.close()


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print(
        "registration.py loaded successfully."
    )