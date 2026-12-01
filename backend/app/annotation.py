
import cv2
import numpy as np


def annotate_image(image, detections, lane_mask=None):
    """
    Draw object detection boxes and lane segmentation overlay.

    Lane markings are displayed only as a green mask.
    Object and pothole detections are displayed with bounding boxes.
    """

    annotated = image.copy()

    # -------------------------------------------------
    # 1. Draw lane segmentation as a green overlay only
    # -------------------------------------------------

    if lane_mask is not None:

        if lane_mask.shape[:2] != image.shape[:2]:
            lane_mask = cv2.resize(
                lane_mask,
                (image.shape[1], image.shape[0]),
                interpolation=cv2.INTER_NEAREST
            )

        mask = lane_mask > 0

        overlay = annotated.copy()

        overlay[mask] = (0, 255, 0)

        annotated = cv2.addWeighted(
            annotated,
            0.75,
            overlay,
            0.25,
            0
        )

    # -------------------------------------------------
    # 2. Define colors for object detections
    # -------------------------------------------------

    colors = {
        "dynamic_obstacle": (0, 165, 255),
        "static_obstacle": (255, 0, 0),
        "pothole": (0, 0, 255),
    }

    # -------------------------------------------------
    # 3. Draw bounding boxes for objects and potholes
    # -------------------------------------------------

    for detection in detections:

        detection_type = detection.get("type", "object")

        # Skip lane detections.
        # Lane markings are already displayed using the green mask.
        if detection_type == "lane":
            continue

        bbox = detection.get("bbox")

        if not bbox or len(bbox) != 4:
            continue

        x1, y1, x2, y2 = map(int, bbox)

        # Keep bounding boxes inside image boundaries.
        x1 = max(0, min(x1, annotated.shape[1] - 1))
        y1 = max(0, min(y1, annotated.shape[0] - 1))
        x2 = max(0, min(x2, annotated.shape[1] - 1))
        y2 = max(0, min(y2, annotated.shape[0] - 1))

        if x2 <= x1 or y2 <= y1:
            continue

        label = detection.get("label", "Object")

        confidence = detection.get("confidence", 0)

        color = colors.get(
            detection_type,
            (255, 255, 0)
        )

        text = f"{label} {confidence * 100:.1f}%"

        # Draw object bounding box.
        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        # Draw detection label.
        text_y = max(20, y1 - 8)

        cv2.putText(
            annotated,
            text,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA
        )

    return annotated
