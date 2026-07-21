"""Robust pure-colour object detection for MaixCAM2.

Set TARGET_COLOR to one of: red, yellow, blue, green, black, light_blue.
The detector deliberately ignores specular (nearly white) pixels when deciding
an object's colour, so a pale yellow object is not changed into white by glare.
"""

import cv2
import numpy as np


# ---------------------------- User parameters ----------------------------
TARGET_COLOR = "yellow"
CAM_WIDTH = 640
CAM_HEIGHT = 480
DISPLAY_INTERVAL = 1

# Reject tiny noise and very large background regions.
MIN_OBJECT_AREA = 600
MAX_OBJECT_AREA_RATIO = 0.75
MORPH_KERNEL_SIZE = 7

# OpenCV hue is 0..179.  S and V are 0..255.
# Blue/light-blue intentionally share a hue range; their separation happens
# later using brightness, saturation and Lab colour distance.
HSV_RANGES = {
    "red": (((0, 65, 35), (12, 255, 255)), ((168, 65, 35), (179, 255, 255))),
    "yellow": (((16, 32, 55), (40, 255, 255)),),
    "green": (((36, 45, 30), (92, 255, 255)),),
    "blue": (((92, 45, 25), (137, 255, 255)),),
    "light_blue": (((88, 22, 70), (137, 255, 255)),),
    "black": (((0, 0, 0), (179, 255, 72)),),
}

# Reference colours in CIE Lab (OpenCV encoding).  They are only used for the
# difficult blue/light-blue decision.  Tune these two BGR samples from real
# material photographs if the supplied plastics differ substantially.
BLUE_REFERENCE_BGR = (185, 85, 25)
LIGHT_BLUE_REFERENCE_BGR = (235, 190, 105)
BLUE_LAB_MARGIN = 8.0

VALID_COLORS = tuple(HSV_RANGES)
DRAW_COLORS = {
    "red": (0, 0, 255),
    "yellow": (0, 255, 255),
    "blue": (255, 80, 0),
    "green": (0, 220, 0),
    "black": (80, 80, 80),
    "light_blue": (255, 220, 100),
}


def _lab_of_bgr(bgr):
    pixel = np.uint8([[bgr]])
    return cv2.cvtColor(pixel, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)


BLUE_LAB = _lab_of_bgr(BLUE_REFERENCE_BGR)
LIGHT_BLUE_LAB = _lab_of_bgr(LIGHT_BLUE_REFERENCE_BGR)


def validate_config():
    if TARGET_COLOR not in VALID_COLORS:
        raise ValueError("TARGET_COLOR must be one of: %s" % (VALID_COLORS,))
    if MORPH_KERNEL_SIZE < 3 or MORPH_KERNEL_SIZE % 2 == 0:
        raise ValueError("MORPH_KERNEL_SIZE must be an odd number >= 3")


def make_candidate_mask(hsv, target_color):
    """Build a permissive mask; strict colour checks are applied per object."""
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lower, upper in HSV_RANGES[target_color]:
        part = cv2.inRange(hsv, np.array(lower, np.uint8), np.array(upper, np.uint8))
        mask = cv2.bitwise_or(mask, part)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE)
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    # Two close passes reconnect an object split by a white specular highlight.
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def robust_colour_stats(bgr, contour):
    """Measure the object while excluding edge pixels, shadows and highlights."""
    object_mask = np.zeros(bgr.shape[:2], dtype=np.uint8)
    cv2.drawContours(object_mask, [contour], -1, 255, -1)
    object_mask = cv2.erode(object_mask, np.ones((5, 5), np.uint8), iterations=1)

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    valid = object_mask > 0
    # Specular pixels have high V but very little chroma.  Excluding them is
    # what prevents illuminated pale yellow from being measured as white.
    valid &= ~((hsv[:, :, 2] > 238) & (hsv[:, :, 1] < 38))
    valid &= hsv[:, :, 2] > 18

    if np.count_nonzero(valid) < 25:
        valid = object_mask > 0
    if np.count_nonzero(valid) == 0:
        return None

    return {
        "hsv": np.median(hsv[valid], axis=0).astype(np.float32),
        "lab": np.median(lab[valid], axis=0).astype(np.float32),
        "bgr": np.median(bgr[valid], axis=0).astype(np.float32),
    }


def _hue_in(hue, low, high):
    return low <= hue <= high


def classify_stats(stats):
    """Return one competition colour, or None when confidence is insufficient."""
    h, s, v = stats["hsv"]
    b, g, r = stats["bgr"]
    lab = stats["lab"]

    if v <= 70 and max(b, g, r) - min(b, g, r) <= 55:
        return "black"
    if (_hue_in(h, 0, 12) or _hue_in(h, 168, 179)) and s >= 65:
        return "red"
    # Both hue and actual channel separation are required.  White has R~=G~=B,
    # whereas even pale yellow retains R/G above B after glare is discarded.
    if _hue_in(h, 16, 40) and s >= 28 and min(r, g) - b >= 16:
        return "yellow"
    if _hue_in(h, 36, 92) and s >= 42:
        return "green"
    if _hue_in(h, 88, 137) and s >= 22:
        blue_distance = float(np.linalg.norm(lab - BLUE_LAB))
        light_distance = float(np.linalg.norm(lab - LIGHT_BLUE_LAB))
        # The margin creates an uncertainty band instead of confidently giving
        # a borderline sample the wrong blue label.
        if blue_distance + BLUE_LAB_MARGIN < light_distance:
            return "blue"
        if light_distance + BLUE_LAB_MARGIN < blue_distance:
            return "light_blue"
    return None


def detect_color_objects(frame_bgr, target_color):
    """Return accepted target objects and the intermediate candidate mask."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = make_candidate_mask(hsv, target_color)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    frame_area = frame_bgr.shape[0] * frame_bgr.shape[1]
    detections = []

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < MIN_OBJECT_AREA or area > frame_area * MAX_OBJECT_AREA_RATIO:
            continue
        stats = robust_colour_stats(frame_bgr, contour)
        if stats is None or classify_stats(stats) != target_color:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        moments = cv2.moments(contour)
        if moments["m00"] <= 0:
            continue
        center = (
            int(round(moments["m10"] / moments["m00"])),
            int(round(moments["m01"] / moments["m00"])),
        )
        detections.append(
            {"contour": contour, "box": (x, y, width, height), "center": center,
             "area": area, "stats": stats}
        )
    detections.sort(key=lambda item: item["area"], reverse=True)
    return detections, mask


def draw_detections(frame_bgr, detections, target_color):
    output = frame_bgr.copy()
    colour = DRAW_COLORS[target_color]
    for item in detections:
        x, y, width, height = item["box"]
        cv2.rectangle(output, (x, y), (x + width, y + height), colour, 2)
        cv2.drawMarker(output, item["center"], colour, cv2.MARKER_CROSS, 14, 2)
        h, s, v = item["stats"]["hsv"]
        cv2.putText(output, "%s H%d S%d V%d" % (target_color, h, s, v),
                    (x, max(18, y - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2)
    cv2.putText(output, "TARGET:%s COUNT:%d" % (target_color, len(detections)),
                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, colour, 2)
    return output


def main():
    from maix import app, camera, display, image

    validate_config()
    cam = camera.Camera(CAM_WIDTH, CAM_HEIGHT)
    disp = display.Display()
    frame_count = 0
    while not app.need_exit():
        maix_img = cam.read()
        # MaixPy ignores ensure_bgr when copy=False.  The camera normally
        # supplies RGB888, so copying is required to obtain real BGR data for
        # OpenCV; otherwise both display colours and HSV/Lab recognition have
        # red/blue channels reversed.
        frame_bgr = image.image2cv(maix_img, ensure_bgr=True, copy=True)
        detections, _ = detect_color_objects(frame_bgr, TARGET_COLOR)
        if frame_count % DISPLAY_INTERVAL == 0:
            output = draw_detections(frame_bgr, detections, TARGET_COLOR)
            disp.show(image.cv2image(output, bgr=True, copy=True))
        if detections:
            print({"color": TARGET_COLOR, "count": len(detections),
                   "centers": [item["center"] for item in detections]})
        frame_count += 1


if __name__ == "__main__":
    main()
