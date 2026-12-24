# ============================================================
# app.py
# Vehicle Clone Detection Streamlit Application
#
# Project1
#
# UI responsibilities:
#   - Upload Camera 1 / Camera 2 videos
#   - Provide camera location and time
#   - Run the existing detection pipeline
#   - Display detected vehicles
#   - Display Camera 1 <-> Camera 2 clone comparison
#   - Download PDF / CSV reports
#
# IMPORTANT:
# The actual vehicle detection, OCR, color classification,
# Re-ID extraction and clone comparison remain in their
# respective modules.
# ============================================================


import os
import io
import tempfile
from pathlib import Path
from datetime import datetime

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from evaluate_model import (
    run_evaluation, GROUND_TRUTH_OPTIONS, save_predictions, evaluate_clone_results
)

from database import create_tables
from registered_vehicles import vehicle_registration_page
from report_generator import generate_pdf

from detect import (
    process_video,
    get_last_clone_results
)


# ============================================================
# REPORTABLE EVALUATION CHARTS
# ============================================================
def show_downloadable_chart(fig, filename, key):
    """Show a Matplotlib chart and provide a PNG suitable for the project report."""
    chart_dir = Path(__file__).resolve().parent / "evaluation" / "report_graphs"
    chart_dir.mkdir(parents=True, exist_ok=True)
    chart_path = chart_dir / filename

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=220, bbox_inches="tight")
    image_bytes = buffer.getvalue()
    chart_path.write_bytes(image_bytes)

    st.pyplot(fig, clear_figure=False)
    st.download_button(
        label=f"Download {filename}",
        data=image_bytes,
        file_name=filename,
        mime="image/png",
        key=key,
    )
    plt.close(fig)


def add_bar_value_labels(ax, bars, suffix=""):
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:.1f}{suffix}",
            (bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Vehicle Clone Detection",
    layout="wide"
)


# ============================================================
# DATABASE
# ============================================================

create_tables()


# ============================================================
# SIDEBAR
# ============================================================

page = st.sidebar.selectbox(
    "Menu",
    [
        "Vehicle Detection",
        "Evaluation",
        "Vehicle Registration"
    ]
)


# ============================================================
# SESSION STATE
# ============================================================

DEFAULT_STATE = {

    "processed": False,

    "data1": None,

    "data2": None,

    "results": None,

    "display_df": None,

    "videos_processed": False,

    "video1_bytes": None,

    "video1_name": None,

    "video2_bytes": None,

    "video2_name": None,

    "processing": False,

    # Evaluation runs only after the user clicks Run Evaluation.
    "evaluation_cache": None,
    "evaluation_error": None,
}


for key, value in DEFAULT_STATE.items():

    if key not in st.session_state:

        st.session_state[key] = value


# ============================================================
# VIDEO TEMP FILES
# ============================================================

def save_uploaded_video(
    video_bytes,
    video_name
):
    """
    Save uploaded video bytes into a temporary file.
    """

    if video_bytes is None:
        return None

    extension = (
        os.path.splitext(
            video_name or ""
        )[1]
        or
        ".mp4"
    )

    temp_file = tempfile.NamedTemporaryFile(
        delete=False,
        suffix=extension
    )

    temp_file.write(
        video_bytes
    )

    temp_file.close()

    return temp_file.name


def remove_temp_file(path):

    if not path:
        return

    try:

        if os.path.exists(path):

            os.unlink(path)

    except Exception:

        pass


# ============================================================
# VEHICLE CARD - TEXT ONLY
# ============================================================

def display_vehicle_card(
    vehicle,
    index
):

    with st.container(
        border=True
    ):

        st.markdown(
            f"### Vehicle {index}"
        )

        plate = vehicle.get(
            "plate",
            ""
        )

        st.write(
            "**Number Plate:**",
            plate
            if plate
            else
            "UNKNOWN"
        )

        st.write(
            "**Vehicle Type:**",
            vehicle.get(
                "vehicle_type",
                "-"
            )
        )

        st.write(
            "**Color:**",
            vehicle.get(
                "color",
                "-"
            )
        )


# ============================================================
# CLONE RESULT STATUS MESSAGE
# ============================================================

def display_overall_result_message(
    results
):
    """
    Display a summary message above the clone table.
    """

    if not results:

        st.info(
            "ℹ️ No vehicles were available for cross-camera comparison."
        )

        return

    statuses = [

        str(
            result.get(
                "status",
                ""
            )
        ).upper()

        for result in results
    ]

    cloned_count = statuses.count(
        "CLONED"
    )

    suspicious_count = statuses.count(
        "SUSPICIOUS"
    )

    genuine_count = statuses.count(
        "GENUINE"
    )

    # --------------------------------------------------------
    # CLONED
    # --------------------------------------------------------

    if cloned_count > 0:

        st.error(
            "🚨 Possible Cloned Vehicle Detected! "
            f"{cloned_count} cloned result(s)."
        )

        if suspicious_count > 0:

            st.warning(
                f"⚠️ {suspicious_count} suspicious result(s) also found."
            )

        return

    # --------------------------------------------------------
    # SUSPICIOUS
    # --------------------------------------------------------

    if suspicious_count > 0:

        st.warning(
            "⚠️ Suspicious Vehicle Found — "
            f"{suspicious_count} suspicious result(s)."
        )

        if genuine_count > 0:

            st.info(
                f"{genuine_count} genuine result(s) found."
            )

        return

    # --------------------------------------------------------
    # ALL GENUINE
    # --------------------------------------------------------

    if genuine_count > 0:

        st.success(
            "✅ All available vehicle comparisons appear genuine."
        )


# ============================================================
# CLONE RESULT TABLE
# ============================================================

def display_clone_results(
    results
):
    """
    Display the new Camera 1 <-> Camera 2 comparison table.

    The table is based on the result dictionary produced by
    clone_detector.py.
    """

    if not results:

        st.info(
            "ℹ️ No clone comparison rows were generated."
        )

        return

    # --------------------------------------------------------
    # DataFrame
    # --------------------------------------------------------

    df = pd.DataFrame(
        results
    )
    if "Distance (km)" in df.columns:
        df["Distance (km)"] = pd.to_numeric(
        df["Distance (km)"],
        errors="coerce"
    )
    # --------------------------------------------------------
    # PDF REPORT
    # --------------------------------------------------------

    try:

        generate_pdf(
            df,
            "clone_detection_report.pdf"
        )

        with open(
            "clone_detection_report.pdf",
            "rb"
        ) as pdf_file:

            st.download_button(

                "📄 Download PDF Report",

                data=pdf_file,

                file_name=
                "clone_detection_report.pdf",

                mime=
                "application/pdf",

                key=
                "download_pdf"
            )

    except Exception as exc:

        st.warning(
            f"PDF generation failed: {exc}"
        )

    # --------------------------------------------------------
    # CSV REPORT
    # --------------------------------------------------------

    csv_data = (
        df
        .to_csv(
            index=False
        )
        .encode(
            "utf-8"
        )
    )

    st.download_button(

        "📥 Download CSV Report",

        data=csv_data,

        file_name=
        "clone_detection_report.csv",

        mime=
        "text/csv",

        key=
        "download_csv"
    )

    # ========================================================
    # REQUIRED DISPLAY COLUMNS
    # ========================================================

    display_columns = [

        # ----------------------------------------------------
        # Camera plates
        # ----------------------------------------------------

        "camera1_plate",

        "camera2_plate",

        # ----------------------------------------------------
        # RTO
        # ----------------------------------------------------

        "registered_owner",

        "registered_model",

        "registered_vehicle_type",

        # ----------------------------------------------------
        # Camera detected vehicle types
        # ----------------------------------------------------

        "camera1_vehicle_type",

        "camera2_vehicle_type",

        # ----------------------------------------------------
        # Colors
        # ----------------------------------------------------

        "registered_color",

        "camera1_color",

        "camera2_color",

        # ----------------------------------------------------
        # Scores
        # ----------------------------------------------------

        "plate_score",

        "vehicle_type_score",

        "color_score",

        "reid_score",

        "clone_score",

        # ----------------------------------------------------
        # Travel information
        # ----------------------------------------------------

        "distance_km",

        "time_difference_minutes",

        "speed_kmph",

        # ----------------------------------------------------
        # Final decision
        # ----------------------------------------------------

        "status",

        "reasons"
    ]

    # --------------------------------------------------------
    # Keep only fields returned by clone_detector.py
    # --------------------------------------------------------

    available_columns = [

        column

        for column in display_columns

        if column in df.columns
    ]

    display_df = (
        df[
            available_columns
        ]
        .copy()
    )

    # ========================================================
    # FRIENDLY COLUMN NAMES
    # ========================================================

    display_df.rename(

        columns={

            "camera1_plate":
                "Camera 1 Plate",

            "camera2_plate":
                "Camera 2 Plate",

            "registered_owner":
                "Owner Name",

            "registered_model":
                "RTO Model",

            "registered_vehicle_type":
                "RTO Vehicle Type",

            "camera1_vehicle_type":
                "Camera 1 Detected Vehicle Type",

            "camera2_vehicle_type":
                "Camera 2 Detected Vehicle Type",

            "registered_color":
                "RTO Color",

            "camera1_color":
                "Camera 1 Detected Color",

            "camera2_color":
                "Camera 2 Detected Color",

            "plate_score":
                "Plate Score",

            "vehicle_type_score":
                "Vehicle Type Score",

            "color_score":
                "Color Score",

            "reid_score":
                "Re-ID Score",

            "clone_score":
                "Clone Score",

            "distance_km":
                "Distance (km)",

            "time_difference_minutes":
                "Time Difference (min)",

            "speed_kmph":
                "Speed (km/h)",

            "status":
                "Result",

            "reasons":
                "Reason"
        },

        inplace=True
    )

    # ========================================================
    # STORE FOR SESSION
    # ========================================================

    st.session_state.display_df = (
        display_df
    )

    # ========================================================
    # OVERALL STATUS
    # ========================================================

    display_overall_result_message(
        results
    )

    # ========================================================
    # TABLE STYLING
    # ========================================================

    def highlight_status(row):

        status = str(
            row.get(
                "Result",
                ""
            )
        ).upper()

        # ----------------------------------------------------
        # CLONED = RED
        # ----------------------------------------------------

        if status == "CLONED":

            return [
                "background-color:#ffcccc"
            ] * len(row)

        # ----------------------------------------------------
        # SUSPICIOUS = ORANGE
        # ----------------------------------------------------

        if status == "SUSPICIOUS":

            return [
                "background-color:#f4b183"
            ] * len(row)

        # ----------------------------------------------------
        # GENUINE = GREEN
        # ----------------------------------------------------

        if status == "GENUINE":

            return [
                "background-color:#d4edda"
            ] * len(row)

        return [
            ""
        ] * len(row)

    # --------------------------------------------------------
    # Show dataframe
    # --------------------------------------------------------

    try:

        styled_df = (
            display_df
            .style
            .apply(
                highlight_status,
                axis=1
            )
        )

        st.dataframe(
            styled_df,
            width="stretch",
            hide_index=True
        )

    except Exception as exc:

        # Fallback without styling if Streamlit/Pandas styling
        # encounters an issue.

        st.warning(
            f"Table styling failed: {exc}"
        )

        st.dataframe(
            display_df,
            width="stretch",
            hide_index=True
        )


# ============================================================
# VEHICLE DETECTION PAGE
# ============================================================

if page == "Vehicle Detection":

    st.title(
        "🚗 Vehicle Cloned Number Plate Identification using AI and ML"
    )

    st.write(
        """
        Upload two CCTV videos captured from different cameras.

        The system will:

        - Detect vehicles
        - Track vehicles using ByteTrack
        - Detect number plates
        - Read plates using OCR
        - Merge repeated/partial OCR readings
        - Extract Re-ID features when needed
        - Compare Camera 1 and Camera 2
        - Detect possible cloned number plates
        """
    )

    # ========================================================
    # VIDEO UPLOAD
    # ========================================================

    st.header(
        "🎥 Upload CCTV Videos"
    )

    col1, col2 = st.columns(
        2
    )

    # ========================================================
    # CAMERA 1 UPLOAD
    # ========================================================

    with col1:

        video1 = st.file_uploader(
            "Upload Camera 1 Video",
            type=[
                "mp4",
                "avi",
                "mov",
                "mkv"
            ],
            key="video1"
        )

        if video1 is not None:

            video1_bytes = (
                video1.getvalue()
            )

            changed = (

                st.session_state.video1_name
                !=
                video1.name

                or

                st.session_state.video1_bytes
                !=
                video1_bytes
            )

            if changed:

                st.session_state.video1_bytes = (
                    video1_bytes
                )

                st.session_state.video1_name = (
                    video1.name
                )

                st.session_state.processed = False

                st.session_state.videos_processed = False

                st.session_state.data1 = None

                st.session_state.data2 = None

                st.session_state.results = None

                st.session_state.display_df = None
                st.session_state.evaluation_cache = None
                st.session_state.evaluation_error = None

        if (
            st.session_state.video1_bytes
            is not None
        ):

            st.success(
                f"✅ Camera 1: "
                f"{st.session_state.video1_name}"
            )

            st.video(
                st.session_state.video1_bytes
            )

    # ========================================================
    # CAMERA 2 UPLOAD
    # ========================================================

    with col2:

        video2 = st.file_uploader(
            "Upload Camera 2 Video",
            type=[
                "mp4",
                "avi",
                "mov",
                "mkv"
            ],
            key="video2"
        )

        if video2 is not None:

            video2_bytes = (
                video2.getvalue()
            )

            changed = (

                st.session_state.video2_name
                !=
                video2.name

                or

                st.session_state.video2_bytes
                !=
                video2_bytes
            )

            if changed:

                st.session_state.video2_bytes = (
                    video2_bytes
                )

                st.session_state.video2_name = (
                    video2.name
                )

                st.session_state.processed = False

                st.session_state.videos_processed = False

                st.session_state.data1 = None

                st.session_state.data2 = None

                st.session_state.results = None

                st.session_state.display_df = None
                st.session_state.evaluation_cache = None
                st.session_state.evaluation_error = None

        if (
            st.session_state.video2_bytes
            is not None
        ):

            st.success(
                f"✅ Camera 2: "
                f"{st.session_state.video2_name}"
            )

            st.video(
                st.session_state.video2_bytes
            )

    # ========================================================
    # CAMERA INFORMATION
    # ========================================================

    st.header(
        "📍 Camera Information"
    )

    col1, col2 = st.columns(
        2
    )

    # ========================================================
    # CAMERA 1 INFORMATION
    # ========================================================

    with col1:

        st.subheader(
            "Camera 1"
        )

        camera1_location = st.text_input(
            "Location",
            value="rajanukunte",
            key="camera1_location"
        )

        camera1_latitude = st.number_input(
            "Latitude",
            value=13.1734,
            format="%.6f",
            key="cam1_lat"
        )

        camera1_longitude = st.number_input(
            "Longitude",
            value=77.5632,
            format="%.6f",
            key="cam1_lon"
        )

        camera1_time = (
            datetime.now()
            .strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        )

        st.write(
            "Time:",
            camera1_time
        )

    # ========================================================
    # CAMERA 2 INFORMATION
    # ========================================================

    with col2:

        st.subheader(
            "Camera 2"
        )

        camera2_location = st.text_input(
            "Location",
            value="Yelahanka",
            key="camera2_location"
        )

        camera2_latitude = st.number_input(
            "Latitude",
            value=13.1000,
            format="%.6f",
            key="cam2_lat"
        )

        camera2_longitude = st.number_input(
            "Longitude",
            value=77.5963,
            format="%.6f",
            key="cam2_lon"
        )

        camera2_time = (
            datetime.now()
            .strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        )

        st.write(
            "Time:",
            camera2_time
        )

    # ========================================================
    # PROCESSING SETTINGS
    # ========================================================

    st.header(
        "⚙️ Processing Settings"
    )

    frame_skip = st.slider(

        "Frame Skip",

        min_value=1,

        max_value=10,

        value=3,

        step=1,

        help=(
            "1 = highest accuracy, slowest. "
            "3 = recommended balance. "
            "Higher values are faster but may reduce OCR stability."
        )
    )

    if frame_skip == 1:

        st.info(
            "Frame Skip 1: highest accuracy, "
            "highest processing time."
        )

    elif frame_skip == 3:

        st.success(
            "Frame Skip 3: recommended balance "
            "of speed and accuracy."
        )

    else:

        st.info(
            f"Frame Skip {frame_skip}: "
            "faster processing with fewer frames."
        )

    # ========================================================
    # START DETECTION
    # ========================================================

    start_detection = st.button(

        "▶️ Start Detection",

        type="primary",

        use_container_width=True
    )

    if start_detection:

        # ----------------------------------------------------
        # Validate videos
        # ----------------------------------------------------

        if (
            st.session_state.video1_bytes
            is None
        ):

            st.warning(
                "Please upload Camera 1 video."
            )

            st.stop()

        if (
            st.session_state.video2_bytes
            is None
        ):

            st.warning(
                "Please upload Camera 2 video."
            )

            st.stop()

        if st.session_state.processing:

            st.warning(
                "Detection is already running."
            )

            st.stop()

        st.session_state.processing = True
        st.session_state.evaluation_cache = None
        st.session_state.evaluation_error = None

        temp1_path = None
        temp2_path = None

        try:

            # ------------------------------------------------
            # Create temporary files
            # ------------------------------------------------

            temp1_path = save_uploaded_video(

                st.session_state.video1_bytes,

                st.session_state.video1_name
            )

            temp2_path = save_uploaded_video(

                st.session_state.video2_bytes,

                st.session_state.video2_name
            )

            overall_progress = st.progress(
                0.0
            )

            status_text = st.empty()

            camera_progress = st.empty()

            # =================================================
            # CAMERA 1 PROGRESS
            # =================================================

            def update_camera1_progress(
                value
            ):

                overall_progress.progress(

                    min(
                        1.0,
                        max(
                            0.0,
                            value * 0.50
                        )
                    )
                )

                camera_progress.info(

                    "🎥 Camera 1: "
                    f"{value * 100:.1f}%"
                )

            status_text.info(
                "🎥 Processing Camera 1..."
            )

            # =================================================
            # CAMERA 1 PROCESSING
            # =================================================

            _, data1 = process_video(

                temp1_path,

                camera_number=1,

                location=camera1_location,

                latitude=camera1_latitude,

                longitude=camera1_longitude,

                timestamp=camera1_time,

                frame_skip=frame_skip,

                progress_callback=
                update_camera1_progress
            )

            overall_progress.progress(
                0.50
            )

            camera_progress.success(
                "✅ Camera 1 completed."
            )

            # =================================================
            # CAMERA 2 PROGRESS
            # =================================================

            def update_camera2_progress(
                value
            ):

                overall_progress.progress(

                    min(
                        1.0,
                        max(
                            0.0,
                            0.50
                            +
                            value * 0.50
                        )
                    )
                )

                camera_progress.info(

                    "🎥 Camera 2: "
                    f"{value * 100:.1f}%"
                )

            status_text.info(
                "🎥 Processing Camera 2..."
            )

            # =================================================
            # CAMERA 2 PROCESSING
            # =================================================

            _, data2 = process_video(

                temp2_path,

                camera_number=2,

                location=camera2_location,

                latitude=camera2_latitude,

                longitude=camera2_longitude,

                timestamp=camera2_time,

                frame_skip=frame_skip,

                progress_callback=
                update_camera2_progress
            )

            # =================================================
            # GET CLONE RESULTS
            # =================================================

            clone_results = (
                get_last_clone_results()
            )

            # Save actual detections for the Evaluation page.
            save_predictions(
                data1,
                camera_number=1,
                timestamp=camera1_time,
                latitude=camera1_latitude,
                longitude=camera1_longitude,
            )
            save_predictions(
                data2,
                camera_number=2,
                timestamp=camera2_time,
                latitude=camera2_latitude,
                longitude=camera2_longitude,
            )

            # ------------------------------------------------
            # Session state
            # ------------------------------------------------

            st.session_state.data1 = (
                data1
            )

            st.session_state.data2 = (
                data2
            )

            st.session_state.results = (
                clone_results
            )

            st.session_state.display_df = (
                None
            )

            st.session_state.processed = (
                True
            )

            st.session_state.videos_processed = (
                True
            )

            overall_progress.progress(
                1.0
            )

            camera_progress.success(
                "✅ Camera 1 and Camera 2 completed."
            )

            status_text.success(
                "✅ Processing Completed!"
            )

        except Exception as exc:

            st.error(
                f"Detection failed:\n{exc}"
            )

            st.exception(
                exc
            )

        finally:

            st.session_state.processing = (
                False
            )

            remove_temp_file(
                temp1_path
            )

            remove_temp_file(
                temp2_path
            )

        st.rerun()

    # ========================================================
    # DISPLAY RESULTS
    # ========================================================

    if (

        st.session_state.videos_processed

        and

        st.session_state.data1 is not None

        and

        st.session_state.data2 is not None

    ):

        data1 = (
            st.session_state.data1
        )

        data2 = (
            st.session_state.data2
        )

        results = (
            st.session_state.results
        )

        # ====================================================
        # DETECTED VEHICLES
        # ====================================================

        st.header(
            "🚗 Detected Vehicles"
        )

        col1, col2 = st.columns(
            2
        )

        # ----------------------------------------------------
        # Camera 1
        # ----------------------------------------------------

        with col1:

            st.subheader(
                "Camera 1"
            )

            if data1:

                for index, vehicle in enumerate(
                    data1,
                    start=1
                ):

                    display_vehicle_card(
                        vehicle,
                        index
                    )

            else:

                st.info(
                    "No vehicles detected."
                )

        # ----------------------------------------------------
        # Camera 2
        # ----------------------------------------------------

        with col2:

            st.subheader(
                "Camera 2"
            )

            if data2:

                for index, vehicle in enumerate(
                    data2,
                    start=1
                ):

                    display_vehicle_card(
                        vehicle,
                        index
                    )

            else:

                st.info(
                    "No vehicles detected."
                )

        # ====================================================
        # CLONE DETECTION
        # ====================================================

        st.header(
            "🔍 Clone Detection"
        )

        if not results:

            st.info(
                "ℹ️ No clone comparison results were generated."
            )

        else:

            display_clone_results(
                results
            )

# ============================================================
# Evaluation PAGE
# ============================================================
elif page == "Evaluation":

    st.title("📊 Model Evaluation")

    st.write(
        "The evaluation compares the ground-truth vehicles "
        "with the vehicles detected by the AI system."
    )

    # Evaluation is an explicit, separate action. Selecting files alone does not run it.
    st.caption(
        "Choose the ground-truth file for each video, then click Run Evaluation. "
        "Detection and evaluation are separate operations. Run Vehicle Detection first "
        "to refresh the prediction CSVs for the current pair."
    )

    available_ground_truth = {
        label: path
        for label, path in GROUND_TRUTH_OPTIONS.items()
        if path.exists()
    }

    if not available_ground_truth:
        st.error(
            "No per-video ground-truth files were found. Copy video1.csv, video2.csv, "
            "video3.csv, and video4.csv into evaluation/ground_truth/."
        )
        st.stop()

    gt_labels = list(available_ground_truth.keys())
    with st.form("evaluation_selection_form"):
        gt_col1, gt_col2 = st.columns(2)
        with gt_col1:
            gt_label_1 = st.selectbox(
                "Ground truth for Camera 1",
                options=gt_labels,
                index=0,
                key="evaluation_gt_camera1",
            )
        with gt_col2:
            default_index_2 = 1 if len(gt_labels) > 1 else 0
            gt_label_2 = st.selectbox(
                "Ground truth for Camera 2",
                options=gt_labels,
                index=default_index_2,
                key="evaluation_gt_camera2",
            )
        run_evaluation_clicked = st.form_submit_button(
            "▶ Run Evaluation",
            type="primary",
            use_container_width=True,
        )

    if run_evaluation_clicked:
        try:
            # This is the only place where evaluation calculations are triggered.
            evaluation = run_evaluation(
                ground_truth_file_1=available_ground_truth[gt_label_1],
                ground_truth_file_2=available_ground_truth[gt_label_2],
            )
            clone_evaluation = evaluate_clone_results(
                st.session_state.get("results"),
                gt_label_1,
                gt_label_2,
            )
            st.session_state.evaluation_cache = {
                "ground_truth_label_1": gt_label_1,
                "ground_truth_label_2": gt_label_2,
                "evaluation": evaluation,
                "clone_evaluation": clone_evaluation,
            }
            st.session_state.evaluation_error = None
        except Exception as exc:
            st.session_state.evaluation_cache = None
            st.session_state.evaluation_error = str(exc)

    if st.session_state.get("evaluation_error"):
        st.error(f"Evaluation error: {st.session_state.evaluation_error}")

    cached_evaluation = st.session_state.get("evaluation_cache")
    if cached_evaluation is None:
        st.info(
            "Evaluation has not run yet. Select the correct ground-truth files above "
            "and click **Run Evaluation**. This will not rerun vehicle detection."
        )
    else:
        evaluation = cached_evaluation["evaluation"]
        clone_evaluation = cached_evaluation["clone_evaluation"]
        gt_label_1 = cached_evaluation["ground_truth_label_1"]
        gt_label_2 = cached_evaluation["ground_truth_label_2"]
        st.info(
            f"Showing the saved evaluation for Camera 1: **{gt_label_1}** and "
            f"Camera 2: **{gt_label_2}**. To refresh the scores, click Run Evaluation again."
        )

        # Explain zero-match evaluations instead of making all zero values
        # look like a display/percentage-formatting problem.
        if evaluation.get("matched_count", 0) == 0:
            st.warning(
                "No exact number-plate matches were found. Precision, recall and F1 are "
                "therefore 0.00% for this evaluation. Before interpreting this as model "
                "performance, verify that the selected ground-truth CSVs belong to the "
                "same videos used to create predictions_camera1.csv and "
                "predictions_camera2.csv. The evaluator currently uses exact normalized "
                "plate matching, not fuzzy/OCR-similarity matching."
            )
            with st.expander("Debug: compare ground-truth and predicted plate values"):
                for camera_title, camera_result in (
                    (f"Camera 1 — {gt_label_1}", evaluation.get("prediction_1", {})),
                    (f"Camera 2 — {gt_label_2}", evaluation.get("prediction_2", {})),
                ):
                    st.markdown(f"**{camera_title}**")
                    comparison = camera_result.get("matched_data", pd.DataFrame())
                    if comparison.empty:
                        st.write("No comparison rows were produced.")
                        continue

                    gt_values = sorted({
                        str(value).strip()
                        for value in comparison.get("ground_truth_plate", pd.Series(dtype=str)).tolist()
                        if str(value).strip() and str(value).strip().upper() != "NAN"
                    })
                    pred_values = sorted({
                        str(value).strip()
                        for value in comparison.get("predicted_plate", pd.Series(dtype=str)).tolist()
                        if str(value).strip() and str(value).strip().upper() != "NAN"
                    })
                    camera_matches = int(camera_result.get("matched_count", 0))
                    st.write(f"Exact matches: **{camera_matches}**")
                    st.write("Ground-truth plates (first 20):", gt_values[:20] or "None found")
                    st.write("Predicted plates (first 20):", pred_values[:20] or "None found")
                    if gt_values and pred_values:
                        st.caption(
                            "If these lists describe different videos, select the correct CSVs. "
                            "If they describe the same video, inspect OCR errors and the CSV labels."
                        )

        # ==========================================
        # OVERALL EVALUATION
        # ==========================================

        st.subheader("📈 Number Plate Evaluation")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "Plate Match Score",
                f"{evaluation['plate_accuracy']:.2f}%"
            )

        with col2:
            st.metric(
                "Precision",
                f"{evaluation['plate_precision']:.2f}%"
            )

        with col3:
            st.metric(
                "Recall",
                f"{evaluation['plate_recall']:.2f}%"
            )

        with col4:
            st.metric(
                "F1 Score",
                f"{evaluation['plate_f1']:.2f}%"
            )

        # ==========================================
        # VEHICLE CLASSIFICATION
        # ==========================================

        st.subheader("🚗 Vehicle Classification")

        col1, col2, col3 = st.columns(3)

        # These two classifier metrics are only assessable in this evaluator
        # for plates that matched exactly. Show N/A rather than implying that
        # the classifiers were measured and scored 0% when there are no matches.
        has_plate_matches = evaluation.get("matched_count", 0) > 0
        with col1:
            st.metric(
                "Vehicle Type Accuracy",
                f"{evaluation['vehicle_type_accuracy']:.2f}%" if has_plate_matches else "N/A"
            )

        with col2:
            st.metric(
                "Color Accuracy",
                f"{evaluation['color_accuracy']:.2f}%" if has_plate_matches else "N/A"
            )

        with col3:
            st.metric(
                "Overall Accuracy",
                f"{evaluation['overall_accuracy']:.2f}%" if has_plate_matches else "N/A"
            )
        if not has_plate_matches:
            st.caption(
                "Vehicle-type, color, and combined accuracy are shown as N/A because no "
                "exact plate matches were available to associate predictions with their labels."
            )

        # ==========================================
        # EVALUATION SUMMARY
        # ==========================================

        st.subheader("📋 Evaluation Summary")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "Ground Truth",
                evaluation["ground_truth_count"]
            )

        with col2:
            st.metric(
                "Predicted",
                evaluation["prediction_count"]
            )

        with col3:
            st.metric(
                "Correct Plate Matches",
                evaluation["matched_count"]
            )

        with col4:
            st.metric(
                "Missed Vehicles",
                evaluation["missed_vehicles"]
            )

        # ==========================================
        # VEHICLE COMPARISON
        # ==========================================

        st.subheader("🔍 Vehicle-by-Vehicle Comparison")

        matched_data = evaluation["matched_data"].copy()

        if not matched_data.empty:

            matched_data = matched_data.rename(
                columns={
                    "camera": "Camera",
                    "ground_truth_plate": "Ground Truth Plate",
                    "predicted_plate": "Predicted Plate",
                    "ground_truth_type": "GT Vehicle Type",
                    "predicted_type": "Predicted Vehicle Type",
                    "ground_truth_color": "GT Color",
                    "predicted_color": "Predicted Color",
                }
            )

            st.dataframe(
                matched_data,
                use_container_width=True,
                hide_index=True,
            )

        else:

            st.warning("No matched vehicles found.")

        # ==========================================
        # REPORT GRAPHS - RECOGNITION AND CLASSIFICATION
        # ==========================================
        st.subheader("📊 Evaluation Graphs for Project Report")
        st.caption(
            "These charts use the currently selected ground-truth files and the most recent saved predictions. "
            "Download each PNG to insert it into your report."
        )

        # Graph 1: number-plate recognition metrics.
        plate_metric_names = ["Plate Match Score", "Precision", "Recall", "F1 Score"]
        plate_metric_values = [
            evaluation["plate_accuracy"], evaluation["plate_precision"],
            evaluation["plate_recall"], evaluation["plate_f1"],
        ]
        fig, ax = plt.subplots(figsize=(8.5, 4.4))
        bars = ax.bar(plate_metric_names, plate_metric_values)
        ax.set_title("Number Plate Recognition Metrics")
        ax.set_ylabel("Score (%)")
        ax.set_ylim(0, 110)
        ax.grid(axis="y", linestyle="--", alpha=0.25)
        add_bar_value_labels(ax, bars, "%")
        plt.xticks(rotation=10, ha="right")
        fig.tight_layout()
        show_downloadable_chart(fig, "plate_recognition_metrics.png", "download_plate_metrics_png")

        # Graph 2: only chart classification metrics when plate matches make
        # the classification labels assessable. Do not plot undefined values as 0%.
        if has_plate_matches:
            class_names = ["Vehicle Type", "Color", "Combined (custom)"]
            class_values = [
                evaluation["vehicle_type_accuracy"], evaluation["color_accuracy"],
                evaluation["overall_accuracy"],
            ]
            fig, ax = plt.subplots(figsize=(7.5, 4.2))
            bars = ax.bar(class_names, class_values)
            ax.set_title("Vehicle Classification / Combined Scores")
            ax.set_ylabel("Score (%)")
            ax.set_ylim(0, 110)
            ax.grid(axis="y", linestyle="--", alpha=0.25)
            add_bar_value_labels(ax, bars, "%")
            fig.tight_layout()
            show_downloadable_chart(fig, "vehicle_classification_accuracy.png", "download_classification_png")
        else:
            st.info(
                "Vehicle classification graph is not shown because no exact plate matches "
                "were found. Vehicle-type and color accuracy cannot be assessed by the "
                "current plate-linked evaluator until valid matches exist."
            )

        # Graph 3: ground-truth detections compared with prediction results.
        count_names = ["Ground Truth", "Predicted", "Correct Matches", "False Positives", "Missed Vehicles"]
        count_values = [
            evaluation["ground_truth_count"], evaluation["prediction_count"],
            evaluation["matched_count"], evaluation["false_positives"],
            evaluation["missed_vehicles"],
        ]
        fig, ax = plt.subplots(figsize=(8.5, 4.4))
        bars = ax.bar(count_names, count_values)
        ax.set_title("Ground Truth vs Prediction Counts")
        ax.set_ylabel("Number of vehicles / plate records")
        ax.grid(axis="y", linestyle="--", alpha=0.25)
        add_bar_value_labels(ax, bars)
        plt.xticks(rotation=12, ha="right")
        fig.tight_layout()
        show_downloadable_chart(fig, "ground_truth_vs_predictions.png", "download_count_graph_png")

        # ==========================================
        # CLONE-DECISION EVALUATION
        # ==========================================
        st.subheader("🚨 Clone-Detection Evaluation")

        if clone_evaluation is None:
            st.info(
                "Clone accuracy is not available for this pair yet. Run detection for the selected "
                "video pair and add verified pair-level labels to "
                "evaluation/clone_ground_truth.csv or "
                "evaluation/clone_ground_truth_video3_vs_video4.csv."
            )
        else:
            st.warning(
                "Use clone metrics only after verifying the expected_status labels against your "
                "known test scenario. A repeated plate alone does not prove cloning."
            )
            clone_col1, clone_col2, clone_col3, clone_col4 = st.columns(4)
            with clone_col1:
                st.metric("Clone Decision Accuracy", f"{clone_evaluation['accuracy']:.2f}%")
            with clone_col2:
                st.metric("Clone Precision", f"{clone_evaluation['precision']:.2f}%")
            with clone_col3:
                st.metric("Clone Recall", f"{clone_evaluation['recall']:.2f}%")
            with clone_col4:
                st.metric("Clone F1 Score", f"{clone_evaluation['f1']:.2f}%")

            st.dataframe(
                clone_evaluation["comparison_data"],
                use_container_width=True,
                hide_index=True,
            )

            # Graph 4A: clone confusion matrix, based on verified pair-level labels.
            fig, ax = plt.subplots(figsize=(5.5, 4.7))
            matrix = [
                [clone_evaluation["true_negatives"], clone_evaluation["false_positives"]],
                [clone_evaluation["false_negatives"], clone_evaluation["true_positives"]],
            ]
            image = ax.imshow(matrix, cmap="Blues")
            ax.set_title("Clone Detection Confusion Matrix")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_xticks([0, 1], labels=["Genuine", "Cloned"])
            ax.set_yticks([0, 1], labels=["Genuine", "Cloned"])
            for row_index in range(2):
                for col_index in range(2):
                    ax.text(col_index, row_index, str(matrix[row_index][col_index]),
                            ha="center", va="center", color="black", fontsize=12)
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
            fig.tight_layout()
            show_downloadable_chart(fig, "clone_detection_confusion_matrix.png", "download_clone_matrix_png")

        # Show the detector's clone_score even when pair-level ground truth has not
        # been added yet. A model score is not the same thing as measured accuracy.
        current_clone_results = st.session_state.get("results") or []
        score_rows = []
        for index, item in enumerate(current_clone_results, start=1):
            if not isinstance(item, dict):
                continue
            raw_score = item.get("clone_score", None)
            try:
                score = float(raw_score)
            except (TypeError, ValueError):
                continue
            if pd.isna(score):
                continue
            plate_a = str(item.get("camera1_plate", "") or "UNKNOWN")
            plate_b = str(item.get("camera2_plate", "") or "UNKNOWN")
            score_rows.append({
                "comparison": f"{plate_a} / {plate_b}",
                "clone_score_raw": score,
                "status": str(item.get("status", "UNKNOWN")),
            })

        if score_rows:
            scores_df = pd.DataFrame(score_rows)
            # Detector score formats vary; display as percentage if all values are in [0, 1].
            score_max = scores_df["clone_score_raw"].max()
            score_min = scores_df["clone_score_raw"].min()
            if score_min >= 0 and score_max <= 1:
                scores_df["clone_score_display"] = scores_df["clone_score_raw"] * 100
                score_axis_label = "Clone score (%) — detector score, not accuracy"
            else:
                scores_df["clone_score_display"] = scores_df["clone_score_raw"]
                score_axis_label = "Clone score (detector's reported scale; not accuracy)"

            st.subheader("📈 Detector Clone Score by Comparison")
            st.caption(
                "This is the clone_score produced by your detector. It describes the model's score; "
                "it is not clone-detection accuracy. Accuracy is shown only when verified Normal/Clone labels are available."
            )
            mean_score = scores_df["clone_score_display"].mean()
            score_metric_label = "Mean Detector Clone Score (%)" if score_axis_label.startswith("Clone score (%)") else "Mean Detector Clone Score"
            with st.container(border=True):
                st.metric(score_metric_label, f"{mean_score:.2f}{'%' if score_axis_label.startswith('Clone score (%)') else ''}")

            fig, ax = plt.subplots(figsize=(max(8, len(scores_df) * 0.85), 4.5))
            bars = ax.bar(scores_df["comparison"], scores_df["clone_score_display"])
            ax.set_title("Detector Clone Score by Vehicle Pair")
            ax.set_ylabel(score_axis_label)
            ax.grid(axis="y", linestyle="--", alpha=0.25)
            add_bar_value_labels(ax, bars, "%" if score_axis_label.startswith("Clone score (%)") else "")
            plt.xticks(rotation=35, ha="right")
            fig.tight_layout()
            show_downloadable_chart(fig, "detector_clone_scores.png", "download_detector_clone_scores_png")
            st.dataframe(
                scores_df[["comparison", "clone_score_display", "status"]].rename(
                    columns={"comparison": "Vehicle Pair", "clone_score_display": "Detector Clone Score", "status": "Detector Decision"}
                ),
                use_container_width=True,
                hide_index=True,
            )
        elif clone_evaluation is None:
            st.info(
                "No numeric clone_score values were found in the current detector results. "
                "The clone score is produced by the detection pipeline; check the clone_results dictionaries from detect.py / clone_detector.py."
            )


# ============================================================
# REGISTRATION PAGE
# ============================================================

elif page == "Vehicle Registration":

    st.write(
        "Vehicle Registration Page"
    )

    vehicle_registration_page()