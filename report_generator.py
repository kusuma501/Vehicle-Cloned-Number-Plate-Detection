from datetime import datetime

from reportlab.platypus import (
    SimpleDocTemplate,
    Table,
    TableStyle,
    Paragraph
)

from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet


# =====================================================
# GENERATE PDF REPORT
# =====================================================

def generate_pdf(df, filename):

    # Create PDF document
    doc = SimpleDocTemplate(filename)

    # Load default styles
    styles = getSampleStyleSheet()

    # Store all PDF elements
    elements = []


    # =================================================
    # TITLE
    # =================================================

    elements.append(
        Paragraph(
            "<b>Vehicle Cloned Number Plate Detection Report</b>",
            styles["Title"]
        )
    )

    elements.append(
        Paragraph(
            f"Generated On : "
            f"{datetime.now().strftime('%d-%m-%Y %H:%M:%S')}",
            styles["Normal"]
        )
    )

    elements.append(
        Paragraph(
            "<br/>",
            styles["Normal"]
        )
    )


    # =================================================
    # SUMMARY
    # =================================================

    total = len(df)

    cloned = len(
        df[df["status"] == "CLONED"]
    )

    suspicious = len(
        df[df["status"] == "SUSPICIOUS"]
    )

    genuine = len(
        df[df["status"] == "GENUINE"]
    )


    summary = f"""

    <b>Total Matches :</b> {total}<br/>

    <b>Cloned Vehicles :</b> {cloned}<br/>

    <b>Suspicious Vehicles :</b> {suspicious}<br/>

    <b>Genuine Vehicles :</b> {genuine}<br/>

    """


    elements.append(
        Paragraph(
            summary,
            styles["BodyText"]
        )
    )

    elements.append(
        Paragraph(
            "<br/>",
            styles["Normal"]
        )
    )


    # =================================================
    # REPORT TABLE COLUMNS
    # =================================================

    columns = [

        "camera1_plate",

        "camera2_plate",

        "registered_owner",

        "registered_model",

        "registered_vehicle_type",

        "registered_color",

        "vehicle_type",

        "color",

        "clone_score",

        "status",

        "reasons"

    ]


    # Keep only columns available in DataFrame
    available_columns = [

        column
        for column in columns
        if column in df.columns

    ]


    # =================================================
    # CREATE TABLE DATA
    # =================================================

    table_data = [

        available_columns

    ]


    for _, row in df.iterrows():

        table_row = []

        for column in available_columns:

            value = str(
                row[column]
            )

            table_row.append(

                Paragraph(
                    value,
                    styles["BodyText"]
                )

            )

        table_data.append(
            table_row
        )


    # =================================================
    # CREATE PDF TABLE
    # =================================================

    table = Table(

        table_data,

        repeatRows=1

    )


    # =================================================
    # TABLE STYLE
    # =================================================

    table.setStyle(

        TableStyle([

            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                colors.darkblue
            ),

            (
                "TEXTCOLOR",
                (0, 0),
                (-1, 0),
                colors.white
            ),

            (
                "FONTNAME",
                (0, 0),
                (-1, 0),
                "Helvetica-Bold"
            ),

            (
                "FONTSIZE",
                (0, 0),
                (-1, -1),
                8
            ),

            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.5,
                colors.black
            ),

            (
                "BACKGROUND",
                (0, 1),
                (-1, -1),
                colors.beige
            ),

            (
                "VALIGN",
                (0, 0),
                (-1, -1),
                "TOP"
            ),

            (
                "BOTTOMPADDING",
                (0, 0),
                (-1, 0),
                8
            ),

            (
                "LEFTPADDING",
                (0, 0),
                (-1, -1),
                4
            ),

            (
                "RIGHTPADDING",
                (0, 0),
                (-1, -1),
                4
            )

        ])

    )


    # =================================================
    # ADD TABLE
    # =================================================

    elements.append(
        table
    )


    # =================================================
    # BUILD PDF
    # =================================================

    doc.build(
        elements
    )