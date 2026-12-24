# ============================================================
# registered_vehicles.py
# Project1 - Vehicle Registration / RTO Database UI
#
# IMPORTANT:
# - No body_type
# - Uses database.py as the single database interface
# - Compatible with the current body-type-free schema
# ============================================================

import streamlit as st

from database import (
    register_vehicle,
    get_registered_vehicle,
    get_registered_vehicles,
    update_registered_vehicle,
    delete_registered_vehicle
)


# ============================================================
# NORMALIZE NUMBER PLATE
# ============================================================

def normalize_plate(plate):
    """
    Normalize a vehicle number plate.

    Example:
        KA 01 AB 1234
        KA01AB1234

    become:
        KA01AB1234
    """

    if plate is None:
        return ""

    return "".join(
        str(plate)
        .upper()
        .strip()
        .split()
    )


# ============================================================
# VEHICLE REGISTRATION PAGE
# ============================================================

def vehicle_registration_page():

    st.title(
        "🚗 Vehicle Registration Database"
    )

    # ========================================================
    # ADD NEW VEHICLE
    # ========================================================

    st.header(
        "➕ Register New Vehicle"
    )

    with st.form(
        "register_vehicle_form"
    ):

        plate = st.text_input(
            "Number Plate"
        )

        owner_name = st.text_input(
            "Owner Name"
        )

        manufacturer = st.text_input(
            "Manufacturer"
        )

        model = st.text_input(
            "Model"
        )

        vehicle_type = st.selectbox(
            "Vehicle Type",
            [
                "Car",
                "Motorcycle",
                "Bus",
                "Auto"
            ]
        )

        color = st.text_input(
            "Color"
        )

        fuel_type = st.selectbox(
            "Fuel Type",
            [
                "Petrol",
                "Diesel",
                "Electric",
                "CNG",
                "Hybrid",
                "Other"
            ]
        )

        registration_year = st.number_input(
            "Registration Year",
            min_value=1900,
            max_value=2100,
            value=2024,
            step=1
        )

        engine_number = st.text_input(
            "Engine Number"
        )

        chassis_number = st.text_input(
            "Chassis Number"
        )

        registration_status = st.selectbox(
            "Registration Status",
            [
                "ACTIVE",
                "INACTIVE",
                "SUSPENDED"
            ]
        )

        submitted = st.form_submit_button(
            "Register Vehicle"
        )

        # ====================================================
        # SAVE
        # ====================================================

        if submitted:

            plate = normalize_plate(
                plate
            )

            if not plate:

                st.warning(
                    "Please enter the vehicle number plate."
                )

            elif len(plate) < 4:

                st.warning(
                    "Please enter a valid vehicle number plate."
                )

            else:

                existing_vehicle = (
                    get_registered_vehicle(
                        plate
                    )
                )

                try:

                    register_vehicle(

                        plate,

                        owner_name.strip(),

                        manufacturer.strip(),

                        model.strip(),

                        vehicle_type,

                        color.strip(),

                        fuel_type,

                        int(
                            registration_year
                        ),

                        engine_number.strip(),

                        chassis_number.strip(),

                        registration_status
                    )

                    if existing_vehicle:

                        st.success(
                            f"Vehicle {plate} "
                            "already existed and was "
                            "updated successfully!"
                        )

                    else:

                        st.success(
                            f"Vehicle {plate} "
                            "registered successfully!"
                        )

                    st.rerun()

                except Exception as exc:

                    st.error(
                        f"Registration failed: {exc}"
                    )

    # ========================================================
    # REGISTERED VEHICLES
    # ========================================================

    st.divider()

    st.header(
        "📋 Registered Vehicles"
    )

    vehicles = (
        get_registered_vehicles()
    )

    if not vehicles:

        st.info(
            "No registered vehicles found."
        )

        return

    # ========================================================
    # SELECT VEHICLE
    # ========================================================

    plates = [

        vehicle.get(
            "plate",
            ""
        )

        for vehicle in vehicles

        if vehicle.get(
            "plate",
            ""
        )
    ]

    if not plates:

        st.info(
            "No valid registered vehicle plates found."
        )

        return

    selected_plate = st.selectbox(
        "Select Vehicle Number Plate",
        plates
    )

    vehicle = (
        get_registered_vehicle(
            selected_plate
        )
    )

    if vehicle is None:

        st.warning(
            "Vehicle not found."
        )

        return

    # ========================================================
    # VEHICLE DETAILS
    # ========================================================

    st.subheader(
        "Vehicle Details"
    )

    col1, col2 = st.columns(
        2
    )

    # ========================================================
    # LEFT COLUMN
    # ========================================================

    with col1:

        st.write(
            f"**Number Plate:** "
            f"{vehicle.get('plate') or '-'}"
        )

        st.write(
            f"**Owner Name:** "
            f"{vehicle.get('owner_name') or '-'}"
        )

        st.write(
            f"**Manufacturer:** "
            f"{vehicle.get('manufacturer') or '-'}"
        )

        st.write(
            f"**Model:** "
            f"{vehicle.get('model') or '-'}"
        )

        st.write(
            f"**Vehicle Type:** "
            f"{vehicle.get('vehicle_type') or '-'}"
        )

        st.write(
            f"**Color:** "
            f"{vehicle.get('color') or '-'}"
        )

    # ========================================================
    # RIGHT COLUMN
    # ========================================================

    with col2:

        st.write(
            f"**Fuel Type:** "
            f"{vehicle.get('fuel_type') or '-'}"
        )

        st.write(
            f"**Registration Year:** "
            f"{vehicle.get('registration_year') or '-'}"
        )

        st.write(
            f"**Engine Number:** "
            f"{vehicle.get('engine_number') or '-'}"
        )

        st.write(
            f"**Chassis Number:** "
            f"{vehicle.get('chassis_number') or '-'}"
        )

        st.write(
            f"**Registration Status:** "
            f"{vehicle.get('registration_status') or '-'}"
        )

    # ========================================================
    # EDIT VEHICLE
    # ========================================================

    st.divider()

    st.header(
        "✏️ Edit Registered Vehicle"
    )

    with st.form(
        "edit_registered_vehicle_form"
    ):

        owner_name = st.text_input(

            "Owner Name",

            value=
            vehicle.get(
                "owner_name",
                ""
            )
            or
            ""
        )

        manufacturer = st.text_input(

            "Manufacturer",

            value=
            vehicle.get(
                "manufacturer",
                ""
            )
            or
            ""
        )

        model = st.text_input(

            "Model",

            value=
            vehicle.get(
                "model",
                ""
            )
            or
            ""
        )

        # ====================================================
        # VEHICLE TYPE
        # ====================================================

        vehicle_types = [
            "Car",
            "Motorcycle",
            "Bus",
            "AUTO"
        ]

        current_vehicle_type = (
            vehicle.get(
                "vehicle_type"
            )
            or
            "Car"
        )

        if (
            current_vehicle_type
            not in
            vehicle_types
        ):

            vehicle_types.insert(
                0,
                current_vehicle_type
            )

        vehicle_type = st.selectbox(

            "Vehicle Type",

            vehicle_types,

            index=
            vehicle_types.index(
                current_vehicle_type
            )
        )

        # ====================================================
        # COLOR
        # ====================================================

        color = st.text_input(

            "Color",

            value=
            vehicle.get(
                "color",
                ""
            )
            or
            ""
        )

        # ====================================================
        # FUEL
        # ====================================================

        fuel_types = [

            "Petrol",

            "Diesel",

            "Electric",

            "CNG",

            "Hybrid",

            "Other"
        ]

        current_fuel_type = (
            vehicle.get(
                "fuel_type"
            )
            or
            "Petrol"
        )

        if (
            current_fuel_type
            not in
            fuel_types
        ):

            fuel_types.insert(
                0,
                current_fuel_type
            )

        fuel_type = st.selectbox(

            "Fuel Type",

            fuel_types,

            index=
            fuel_types.index(
                current_fuel_type
            )
        )

        # ====================================================
        # REGISTRATION YEAR
        # ====================================================

        current_year_value = (
            vehicle.get(
                "registration_year"
            )
        )

        if current_year_value is None:

            current_year = 2024

        else:

            try:

                current_year = int(
                    current_year_value
                )

            except (
                TypeError,
                ValueError
            ):

                current_year = 2024

        current_year = max(
            1900,
            min(
                2100,
                current_year
            )
        )

        registration_year = st.number_input(

            "Registration Year",

            min_value=1900,

            max_value=2100,

            value=current_year,

            step=1
        )

        # ====================================================
        # ENGINE
        # ====================================================

        engine_number = st.text_input(

            "Engine Number",

            value=
            vehicle.get(
                "engine_number",
                ""
            )
            or
            ""
        )

        # ====================================================
        # CHASSIS
        # ====================================================

        chassis_number = st.text_input(

            "Chassis Number",

            value=
            vehicle.get(
                "chassis_number",
                ""
            )
            or
            ""
        )

        # ====================================================
        # STATUS
        # ====================================================

        statuses = [

            "ACTIVE",

            "INACTIVE",

            "SUSPENDED"
        ]

        current_status = (
            vehicle.get(
                "registration_status"
            )
            or
            "ACTIVE"
        )

        if (
            current_status
            not in
            statuses
        ):

            statuses.insert(
                0,
                current_status
            )

        registration_status = st.selectbox(

            "Registration Status",

            statuses,

            index=
            statuses.index(
                current_status
            )
        )

        # ====================================================
        # UPDATE
        # ====================================================

        update_submitted = (
            st.form_submit_button(
                "Update Vehicle"
            )
        )

        if update_submitted:

            try:

                update_registered_vehicle(

                    selected_plate,

                    owner_name.strip(),

                    manufacturer.strip(),

                    model.strip(),

                    vehicle_type,

                    color.strip(),

                    fuel_type,

                    int(
                        registration_year
                    ),

                    engine_number.strip(),

                    chassis_number.strip(),

                    registration_status
                )

                st.success(
                    "Vehicle updated successfully!"
                )

                st.rerun()

            except Exception as exc:

                st.error(
                    f"Vehicle update failed: {exc}"
                )

    # ========================================================
    # DELETE VEHICLE
    # ========================================================

    st.divider()

    st.header(
        "🗑️ Delete Vehicle"
    )

    confirm_delete = st.checkbox(
        f"I confirm deletion of {selected_plate}"
    )

    if st.button(
        "Delete Vehicle",
        type="secondary"
    ):

        if confirm_delete:

            try:

                delete_registered_vehicle(
                    selected_plate
                )

                st.success(
                    f"Vehicle {selected_plate} "
                    "deleted successfully!"
                )

                st.rerun()

            except Exception as exc:

                st.error(
                    f"Vehicle deletion failed: {exc}"
                )

        else:

            st.warning(
                "Please confirm deletion first."
            )