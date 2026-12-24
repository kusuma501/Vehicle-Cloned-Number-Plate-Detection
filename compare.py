from compare import save_detection, compare_videos

from collections import defaultdict

# Store detections from each camera
camera1_data = defaultdict(list)
camera2_data = defaultdict(list)


def save_detection(camera_id, plate_text, vehicle_type, color):

    if plate_text == "":
        return

    data = {
        "vehicle": vehicle_type,
        "color": color
    }

    if camera_id == 1:
        camera1_data[plate_text].append(data)

    elif camera_id == 2:
        camera2_data[plate_text].append(data)


def compare_videos():

    print("\n==============================")
    print("Comparing Camera 1 and Camera 2")
    print("==============================")

    for plate in camera1_data:

        if plate not in camera2_data:
            continue

        for car1 in camera1_data[plate]:
            for car2 in camera2_data[plate]:

                if (
                    car1["vehicle"] != car2["vehicle"]
                    or
                    car1["color"] != car2["color"]
                ):

                    print("\n🚨 POSSIBLE CLONED NUMBER PLATE")

                    print("Plate :", plate)

                    print(
                        f"Camera1 -> {car1['vehicle']} | {car1['color']}"
                    )

                    print(
                        f"Camera2 -> {car2['vehicle']} | {car2['color']}"
                    )

                else:

                    print(f"\nPlate {plate} appears genuine.")