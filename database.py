# ============================================================
# database.py
# Vehicle Clone Detection - Project1 Database
#
# Purpose:
#   1. Store Camera 1 and Camera 2 vehicle detections
#   2. Store simulated RTO / registered vehicle information
#   3. Store clone comparison results
#
# IMPORTANT:
#   body_type is intentionally NOT used anywhere in this file.
# ============================================================

import sqlite3


# ============================================================
# CONFIGURATION
# ============================================================

DATABASE_NAME = "vehicle_clone_detection.db"


# ============================================================
# DATABASE CONNECTION
# ============================================================

def get_connection():
    """
    Create and return a SQLite database connection.
    """

    conn = sqlite3.connect(
        DATABASE_NAME
    )

    conn.row_factory = sqlite3.Row

    return conn


# ============================================================
# TABLE MIGRATION HELPER
# ============================================================

def _table_columns(
    cursor,
    table_name
):
    """
    Return the existing column names of a table.
    """

    rows = cursor.execute(
        f"PRAGMA table_info({table_name})"
    ).fetchall()

    return [
        row[1]
        for row in rows
    ]


# ============================================================
# REMOVE BODY_TYPE FROM VEHICLES TABLE
# ============================================================

def _migrate_vehicles_without_body_type(
    cursor
):
    """
    If an older database contains body_type in the vehicles
    table, rebuild the table without it.

    Existing vehicle records are preserved.
    """

    columns = _table_columns(
        cursor,
        "vehicles"
    )

    if not columns:
        return

    if "body_type" not in columns:
        return

    cursor.execute(
        """
        ALTER TABLE vehicles
        RENAME TO vehicles_old_body_type
        """
    )

    cursor.execute(
        """
        CREATE TABLE vehicles(

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            camera INTEGER,

            track_id INTEGER,

            plate TEXT,

            vehicle_type TEXT,

            color TEXT,

            location TEXT,

            latitude REAL,

            longitude REAL,

            timestamp TEXT

        )
        """
    )

    cursor.execute(
        """
        INSERT INTO vehicles(

            id,
            camera,
            track_id,
            plate,
            vehicle_type,
            color,
            location,
            latitude,
            longitude,
            timestamp

        )

        SELECT

            id,
            camera,
            track_id,
            plate,
            vehicle_type,
            color,
            location,
            latitude,
            longitude,
            timestamp

        FROM vehicles_old_body_type
        """
    )

    cursor.execute(
        """
        DROP TABLE vehicles_old_body_type
        """
    )


# ============================================================
# REMOVE BODY_TYPE FROM REGISTERED VEHICLES TABLE
# ============================================================

def _migrate_registered_vehicles_without_body_type(
    cursor
):
    """
    If an older database contains body_type in the
    registered_vehicles table, rebuild it without body_type.

    Existing RTO records are preserved.
    """

    columns = _table_columns(
        cursor,
        "registered_vehicles"
    )

    if not columns:
        return

    if "body_type" not in columns:
        return

    cursor.execute(
        """
        ALTER TABLE registered_vehicles
        RENAME TO registered_vehicles_old_body_type
        """
    )

    cursor.execute(
        """
        CREATE TABLE registered_vehicles(

            plate TEXT PRIMARY KEY,

            owner_name TEXT,

            manufacturer TEXT,

            model TEXT,

            vehicle_type TEXT,

            color TEXT,

            fuel_type TEXT,

            registration_year INTEGER,

            engine_number TEXT,

            chassis_number TEXT,

            registration_status TEXT

        )
        """
    )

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

        SELECT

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

        FROM registered_vehicles_old_body_type
        """
    )

    cursor.execute(
        """
        DROP TABLE registered_vehicles_old_body_type
        """
    )


# ============================================================
# CREATE TABLES
# ============================================================

def create_tables():
    """
    Create and migrate Project1 database tables.

    body_type is removed from the database schema.
    Existing non-body-type data is preserved.
    """

    conn = get_connection()

    cursor = conn.cursor()

    # ========================================================
    # VEHICLES TABLE
    # ========================================================

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS vehicles(

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            camera INTEGER,

            track_id INTEGER,

            plate TEXT,

            vehicle_type TEXT,

            color TEXT,

            location TEXT,

            latitude REAL,

            longitude REAL,

            timestamp TEXT

        )
        """
    )

    # ========================================================
    # REGISTERED VEHICLES / SIMULATED RTO
    # ========================================================

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS registered_vehicles(

            plate TEXT PRIMARY KEY,

            owner_name TEXT,

            manufacturer TEXT,

            model TEXT,

            vehicle_type TEXT,

            color TEXT,

            fuel_type TEXT,

            registration_year INTEGER,

            engine_number TEXT,

            chassis_number TEXT,

            registration_status TEXT

        )
        """
    )

    conn.commit()

    # ========================================================
    # MIGRATION
    # ========================================================

    _migrate_vehicles_without_body_type(
        cursor
    )

    _migrate_registered_vehicles_without_body_type(
        cursor
    )

    # ========================================================
    # CLONE RESULTS
    # ========================================================

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS clone_results(

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            camera1_plate TEXT,

            camera2_plate TEXT,

            registered_owner TEXT,

            registered_model TEXT,

            registered_vehicle_type TEXT,

            camera1_vehicle_type TEXT,

            camera2_vehicle_type TEXT,

            registered_color TEXT,

            camera1_color TEXT,

            camera2_color TEXT,

            plate_score REAL DEFAULT 0,

            vehicle_type_score REAL DEFAULT 0,

            color_score REAL DEFAULT 0,

            reid_score REAL DEFAULT 0,

            clone_score REAL DEFAULT 0,

            distance_km REAL,

            time_difference_minutes REAL,

            speed_kmph REAL,

            status TEXT,

            reasons TEXT,

            created_at TEXT DEFAULT CURRENT_TIMESTAMP

        )
        """
    )

    # ========================================================
    # INDEXES
    # ========================================================

    cursor.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_vehicles_plate
        ON vehicles(plate)
        """
    )

    cursor.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_vehicles_camera
        ON vehicles(camera)
        """
    )

    cursor.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_vehicles_camera_plate
        ON vehicles(camera, plate)
        """
    )

    cursor.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_vehicles_track
        ON vehicles(camera, track_id)
        """
    )

    cursor.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_clone_results_status
        ON clone_results(status)
        """
    )

    cursor.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_clone_results_plate1
        ON clone_results(camera1_plate)
        """
    )

    cursor.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_clone_results_plate2
        ON clone_results(camera2_plate)
        """
    )

    conn.commit()

    conn.close()


# ============================================================
# CLEAR VEHICLE DETECTIONS
# ============================================================

def clear_database():
    """
    Delete detected Camera 1/Camera 2 vehicles.

    Registered vehicles and clone results are preserved.
    """

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute(
        "DELETE FROM vehicles"
    )

    conn.commit()

    conn.close()


# ============================================================
# CLEAR CLONE RESULTS
# ============================================================

def clear_clone_results():
    """
    Delete previous clone comparison results.
    """

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute(
        "DELETE FROM clone_results"
    )

    conn.commit()

    conn.close()


# ============================================================
# CLEAR CURRENT DETECTION SESSION
# ============================================================

def clear_detection_session():
    """
    Clear current detection and clone comparison results.

    RTO registration data is preserved.
    """

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute(
        "DELETE FROM vehicles"
    )

    cursor.execute(
        "DELETE FROM clone_results"
    )

    conn.commit()

    conn.close()


# ============================================================
# INSERT DETECTED VEHICLE
# ============================================================

def insert_vehicle(
    camera,
    track_id,
    plate,
    vehicle_type,
    color,
    location,
    latitude,
    longitude,
    timestamp
):
    """
    Store one detected vehicle.

    This signature matches the current detect.py.

    body_type is intentionally removed.
    """

    if camera is None:
        camera = 0

    if track_id is None:
        track_id = -1

    if plate is None:
        plate = ""

    if vehicle_type is None:
        vehicle_type = "Unknown"

    if color is None:
        color = "Unknown"

    # ========================================================
    # DATABASE INSERT
    # ========================================================

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO vehicles(

            camera,

            track_id,

            plate,

            vehicle_type,

            color,

            location,

            latitude,

            longitude,

            timestamp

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
            ?

        )
        """,
        (
            camera,
            track_id,
            plate,
            vehicle_type,
            color,
            location,
            latitude,
            longitude,
            timestamp
        )
    )

    conn.commit()

    conn.close()


# ============================================================
# GET VEHICLES FROM SPECIFIC CAMERA
# ============================================================

def get_camera_vehicles(
    camera
):
    """
    Return all detected vehicles from one camera.
    """

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *
        FROM vehicles
        WHERE camera = ?
        ORDER BY id
        """,
        (
            camera,
        )
    )

    rows = cursor.fetchall()

    conn.close()

    return [
        dict(row)
        for row in rows
    ]


# ============================================================
# GET CAMERA 1 VEHICLES
# ============================================================

def get_camera1_vehicles():

    return get_camera_vehicles(
        1
    )


# ============================================================
# GET CAMERA 2 VEHICLES
# ============================================================

def get_camera2_vehicles():

    return get_camera_vehicles(
        2
    )


# ============================================================
# GET VEHICLE BY PLATE
# ============================================================

def get_vehicle_by_plate(
    plate
):
    """
    Return all detections having the specified plate.
    """

    if plate is None:
        plate = ""

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *
        FROM vehicles
        WHERE plate = ?
        ORDER BY camera, id
        """,
        (
            plate,
        )
    )

    rows = cursor.fetchall()

    conn.close()

    return [
        dict(row)
        for row in rows
    ]


# ============================================================
# GET ALL DETECTED VEHICLES
# ============================================================

def get_all_vehicles():

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *
        FROM vehicles
        ORDER BY id
        """
    )

    rows = cursor.fetchall()

    conn.close()

    return [
        dict(row)
        for row in rows
    ]


# ============================================================
# REGISTER VEHICLE
# ============================================================

def register_vehicle(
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
    registration_status="ACTIVE"
):
    """
    Insert or update one RTO / registered vehicle.

    body_type is intentionally removed.
    """

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT OR REPLACE INTO registered_vehicles(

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
        """,
        (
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
    )

    conn.commit()

    conn.close()


# ============================================================
# GET REGISTERED VEHICLE
# ============================================================

def get_registered_vehicle(
    plate
):
    """
    Return the RTO record for a plate.
    """

    if not plate:
        return None

    conn = get_connection()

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

    row = cursor.fetchone()

    conn.close()

    if row:
        return dict(row)

    return None


# ============================================================
# GET ALL REGISTERED VEHICLES
# ============================================================

def get_registered_vehicles():

    conn = get_connection()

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

    return [
        dict(row)
        for row in rows
    ]


# ============================================================
# UPDATE REGISTERED VEHICLE
# ============================================================

def update_registered_vehicle(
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
):
    """
    Update one existing RTO vehicle.

    body_type is intentionally removed.
    """

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute(
        """
        UPDATE registered_vehicles

        SET

            owner_name = ?,

            manufacturer = ?,

            model = ?,

            vehicle_type = ?,

            color = ?,

            fuel_type = ?,

            registration_year = ?,

            engine_number = ?,

            chassis_number = ?,

            registration_status = ?

        WHERE plate = ?

        """,
        (
            owner_name,
            manufacturer,
            model,
            vehicle_type,
            color,
            fuel_type,
            registration_year,
            engine_number,
            chassis_number,
            registration_status,
            plate
        )
    )

    conn.commit()

    conn.close()


# ============================================================
# DELETE REGISTERED VEHICLE
# ============================================================

def delete_registered_vehicle(
    plate
):

    conn = get_connection()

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
# SAVE ONE CLONE RESULT
# ============================================================

def save_clone_result(
    result
):
    """
    Save one Camera 1 <-> Camera 2 comparison row.
    """

    if not isinstance(
        result,
        dict
    ):
        raise TypeError(
            "clone result must be a dictionary"
        )

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO clone_results(

            camera1_plate,

            camera2_plate,

            registered_owner,

            registered_model,

            registered_vehicle_type,

            camera1_vehicle_type,

            camera2_vehicle_type,

            registered_color,

            camera1_color,

            camera2_color,

            plate_score,

            vehicle_type_score,

            color_score,

            reid_score,

            clone_score,

            distance_km,

            time_difference_minutes,

            speed_kmph,

            status,

            reasons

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
        """,
        (
            result.get(
                "camera1_plate",
                ""
            ),

            result.get(
                "camera2_plate",
                ""
            ),

            result.get(
                "registered_owner",
                "Not Registered"
            ),

            result.get(
                "registered_model",
                "Unknown"
            ),

            result.get(
                "registered_vehicle_type",
                "Unknown"
            ),

            result.get(
                "camera1_vehicle_type",
                ""
            ),

            result.get(
                "camera2_vehicle_type",
                ""
            ),

            result.get(
                "registered_color",
                "Unknown"
            ),

            result.get(
                "camera1_color",
                ""
            ),

            result.get(
                "camera2_color",
                ""
            ),

            result.get(
                "plate_score",
                0
            ),

            result.get(
                "vehicle_type_score",
                0
            ),

            result.get(
                "color_score",
                0
            ),

            result.get(
                "reid_score",
                0
            ),

            result.get(
                "clone_score",
                0
            ),

            result.get(
                "distance_km"
            ),

            result.get(
                "time_difference_minutes"
            ),

            result.get(
                "speed_kmph"
            ),

            result.get(
                "status",
                "UNKNOWN"
            ),

            result.get(
                "reasons",
                ""
            )
        )
    )

    conn.commit()

    result_id = cursor.lastrowid

    conn.close()

    return result_id


# ============================================================
# SAVE MULTIPLE CLONE RESULTS
# ============================================================

def save_clone_results(
    results
):
    """
    Save multiple Camera 1 <-> Camera 2 comparison rows.
    """

    if not results:
        return 0

    conn = get_connection()

    cursor = conn.cursor()

    count = 0

    for result in results:

        if not isinstance(
            result,
            dict
        ):
            continue

        cursor.execute(
            """
            INSERT INTO clone_results(

                camera1_plate,

                camera2_plate,

                registered_owner,

                registered_model,

                registered_vehicle_type,

                camera1_vehicle_type,

                camera2_vehicle_type,

                registered_color,

                camera1_color,

                camera2_color,

                plate_score,

                vehicle_type_score,

                color_score,

                reid_score,

                clone_score,

                distance_km,

                time_difference_minutes,

                speed_kmph,

                status,

                reasons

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
            """,
            (
                result.get(
                    "camera1_plate",
                    ""
                ),

                result.get(
                    "camera2_plate",
                    ""
                ),

                result.get(
                    "registered_owner",
                    "Not Registered"
                ),

                result.get(
                    "registered_model",
                    "Unknown"
                ),

                result.get(
                    "registered_vehicle_type",
                    "Unknown"
                ),

                result.get(
                    "camera1_vehicle_type",
                    ""
                ),

                result.get(
                    "camera2_vehicle_type",
                    ""
                ),

                result.get(
                    "registered_color",
                    "Unknown"
                ),

                result.get(
                    "camera1_color",
                    ""
                ),

                result.get(
                    "camera2_color",
                    ""
                ),

                result.get(
                    "plate_score",
                    0
                ),

                result.get(
                    "vehicle_type_score",
                    0
                ),

                result.get(
                    "color_score",
                    0
                ),

                result.get(
                    "reid_score",
                    0
                ),

                result.get(
                    "clone_score",
                    0
                ),

                result.get(
                    "distance_km"
                ),

                result.get(
                    "time_difference_minutes"
                ),

                result.get(
                    "speed_kmph"
                ),

                result.get(
                    "status",
                    "UNKNOWN"
                ),

                result.get(
                    "reasons",
                    ""
                )
            )
        )

        count += 1

    conn.commit()

    conn.close()

    return count


# ============================================================
# GET ALL CLONE RESULTS
# ============================================================

def get_clone_results():

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *
        FROM clone_results
        ORDER BY id
        """
    )

    rows = cursor.fetchall()

    conn.close()

    return [
        dict(row)
        for row in rows
    ]


# ============================================================
# GET CLONED RESULTS
# ============================================================

def get_cloned_results():

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *
        FROM clone_results

        WHERE UPPER(status) = 'CLONED'

        ORDER BY id
        """
    )

    rows = cursor.fetchall()

    conn.close()

    return [
        dict(row)
        for row in rows
    ]


# ============================================================
# GET SUSPICIOUS RESULTS
# ============================================================

def get_suspicious_results():

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *
        FROM clone_results

        WHERE UPPER(status) = 'SUSPICIOUS'

        ORDER BY id
        """
    )

    rows = cursor.fetchall()

    conn.close()

    return [
        dict(row)
        for row in rows
    ]


# ============================================================
# GET GENUINE RESULTS
# ============================================================

def get_genuine_results():

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *
        FROM clone_results

        WHERE UPPER(status) = 'GENUINE'

        ORDER BY id
        """
    )

    rows = cursor.fetchall()

    conn.close()

    return [
        dict(row)
        for row in rows
    ]


# ============================================================
# GET CLONE RESULTS BY PLATE
# ============================================================

def get_clone_results_by_plate(
    plate
):

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *
        FROM clone_results

        WHERE

            camera1_plate = ?

            OR

            camera2_plate = ?

        ORDER BY id
        """,
        (
            plate,
            plate
        )
    )

    rows = cursor.fetchall()

    conn.close()

    return [
        dict(row)
        for row in rows
    ]


# ============================================================
# INITIALIZE DATABASE
# ============================================================

create_tables()


# ============================================================
# DIRECT EXECUTION
# ============================================================

if __name__ == "__main__":

    print(
        "Project1 database initialized successfully."
    )

    print(
        f"Database: {DATABASE_NAME}"
    )

    conn = get_connection()

    cursor = conn.cursor()

    tables = cursor.execute(
        """
        SELECT name
        FROM sqlite_master
        WHERE type = 'table'
        ORDER BY name
        """
    ).fetchall()

    print(
        "Tables:"
    )

    for row in tables:

        print(
            f"- {row[0]}"
        )

    conn.close()