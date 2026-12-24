# =====================================================
# VEHICLE BODY-TYPE CLASSIFIER REMOVED
# =====================================================

"""
This project previously used an EfficientNetV2 model to classify
vehicle body types such as:

SUV
VAN
STATION_WAGON
MICRO
AUTO
SEDAN
HATCHBACK
PICKUP

The body-type classification module has been removed.

Vehicle type detection is now handled by the main YOLO detector,
which detects:

Car
Motorcycle
Bus
Truck
"""

# No model is loaded here.
# No EfficientNet model is required.
# No body-type classification is performed.


def detect_vehicle_type(vehicle_crop):
    """
    Deprecated compatibility function.

    Body-type detection has been removed from the project.
    """

    return "Unknown"


if __name__ == "__main__":
    print("Vehicle body-type classifier has been removed from this project.")