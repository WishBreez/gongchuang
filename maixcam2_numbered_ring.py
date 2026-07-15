"""Locate the ring that contains a configured digit on MaixCAM2.

Change TARGET_NUMBER to "1", "2", or "3", then run this file with MaixPy.
This stage intentionally has no UART/control-board integration.
"""

from maix import app, camera, display, image, nn

import cv2
import math
import numpy as np
import time


# ---------------------------- User parameters ----------------------------
TARGET_NUMBER = "3"

CAM_WIDTH = 640
CAM_HEIGHT = 480

OCR_MODEL = "/root/models/pp_ocr.mud"

GAUSSIAN_KERNEL = (5, 5)
THRESHOLD_MODE = "adaptive"  # "otsu" or "adaptive"
ADAPTIVE_BLOCK_SIZE = 31  # Must be odd and greater than 1.
ADAPTIVE_C = 6
MORPH_KERNEL_SIZE = 3

# Contour dimensions are measured relative to the OCR digit height.
MIN_RING_TO_DIGIT_RATIO = 1.20
MAX_RING_TO_DIGIT_RATIO = 4.50
MIN_CIRCULARITY = 0.30
MIN_ASPECT_RATIO = 0.45
MAX_ASPECT_RATIO = 2.20

MIN_ROI_HALF_SIZE = 80

OCR_ROTATIONS = (0, 180, 90, 270)

TRACK_ROI_DIAMETER_RATIO = 2.8
TRACK_MIN_DIAMETER_RATIO = 0.65
TRACK_MAX_DIAMETER_RATIO = 1.45
TRACK_LOST_FRAMES = 3
DEBUG_PRINT_INTERVAL = 30
SHOW_BINARY_PREVIEW = True

SEARCH_OCR = 0
TRACK_RING = 1


def _validate_config():
    if TARGET_NUMBER not in ("1", "2", "3"):
        raise ValueError('TARGET_NUMBER must be "1", "2", or "3"')
    if THRESHOLD_MODE not in ("otsu", "adaptive"):
        raise ValueError('THRESHOLD_MODE must be "otsu" or "adaptive"')
    if GAUSSIAN_KERNEL[0] % 2 == 0 or GAUSSIAN_KERNEL[1] % 2 == 0:
        raise ValueError("GAUSSIAN_KERNEL dimensions must be odd")
    if ADAPTIVE_BLOCK_SIZE <= 1 or ADAPTIVE_BLOCK_SIZE % 2 == 0:
        raise ValueError("ADAPTIVE_BLOCK_SIZE must be odd and greater than 1")
    if TRACK_ROI_DIAMETER_RATIO <= 1.0:
        raise ValueError("TRACK_ROI_DIAMETER_RATIO must be greater than 1")
    if not 0 < TRACK_MIN_DIAMETER_RATIO < TRACK_MAX_DIAMETER_RATIO:
        raise ValueError("Invalid tracking diameter ratio range")
    if TRACK_LOST_FRAMES < 1:
        raise ValueError("TRACK_LOST_FRAMES must be at least 1")


def _rotate_cv(img, angle):
    if angle == 0:
        return img
    if angle == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError("Unsupported rotation: %s" % angle)


def _point_to_original(x, y, angle, original_width, original_height):
    """Map a point from a rotated image back to the original image."""
    if angle == 0:
        return x, y
    if angle == 90:
        return y, original_height - 1 - x
    if angle == 180:
        return original_width - 1 - x, original_height - 1 - y
    if angle == 270:
        return original_width - 1 - y, x
    raise ValueError("Unsupported rotation: %s" % angle)


def _box_points(box):
    """Normalize PP_OCR's box representation to four (x, y) pairs."""
    raw = box.to_list()
    arr = np.asarray(raw, dtype=np.float32)
    if arr.size < 8:
        return None
    return arr.reshape(-1, 2)[:4]


def _normalized_digit(text):
    text = str(text).strip().replace(" ", "")
    return text if text in ("1", "2", "3") else None


def detect_digits_at_rotation(frame_bgr, ocr, angle):
    """Run exactly one OCR orientation and map boxes to original coordinates."""
    original_height, original_width = frame_bgr.shape[:2]
    input_width = ocr.input_width()
    input_height = ocr.input_height()
    detections = []

    rotated = _rotate_cv(frame_bgr, angle)
    rotated_height, rotated_width = rotated.shape[:2]
    resized = cv2.resize(
        rotated, (input_width, input_height), interpolation=cv2.INTER_LINEAR
    )
    ocr_img = image.cv2image(resized)

    # This is the only OCR inference in a SEARCH_OCR frame.
    for obj in ocr.detect(ocr_img):
        digit = _normalized_digit(obj.char_str())
        if digit is None:
            continue

        points = _box_points(obj.box)
        if points is None:
            continue

        points[:, 0] *= float(rotated_width) / input_width
        points[:, 1] *= float(rotated_height) / input_height
        original_points = []
        for x, y in points:
            ox, oy = _point_to_original(
                float(x), float(y), angle, original_width, original_height
            )
            original_points.append((ox, oy))

        polygon = np.asarray(original_points, dtype=np.float32)
        center = tuple(np.mean(polygon, axis=0))
        edge_lengths = [
            np.linalg.norm(polygon[(i + 1) % 4] - polygon[i]) for i in range(4)
        ]
        digit_height = max(1.0, (edge_lengths[1] + edge_lengths[3]) * 0.5)

        detections.append(
            {
                "digit": digit,
                "points": polygon,
                "center": center,
                "height": float(digit_height),
                "rotation": angle,
            }
        )

    return detections


def choose_target(detections, target_number):
    matches = [item for item in detections if item["digit"] == target_number]
    if not matches:
        return None
    # Larger OCR boxes generally contain more useful pixels and are more stable.
    return max(matches, key=lambda item: item["height"])


def build_dynamic_roi(target, detections, frame_width, frame_height):
    """Expand toward image edges, stopping at midlines to recognised neighbours."""
    cx, cy = target["center"]
    # Start with the entire image. A recognised neighbour only clips the side
    # facing that neighbour, so the target retains the largest safe ROI.
    x0 = 0.0
    x1 = float(frame_width)
    y0 = 0.0
    y1 = float(frame_height)

    neighbours = [item for item in detections if item is not target]
    for neighbour in neighbours:
        nx, ny = neighbour["center"]
        dx, dy = nx - cx, ny - cy
        if abs(dx) >= abs(dy):
            boundary = (cx + nx) * 0.5
            if dx < 0:
                x0 = max(x0, boundary)
            elif dx > 0:
                x1 = min(x1, boundary)
        else:
            boundary = (cy + ny) * 0.5
            if dy < 0:
                y0 = max(y0, boundary)
            elif dy > 0:
                y1 = min(y1, boundary)

    # Guarantee enough room even if an OCR false positive is unusually close.
    minimum_half = max(MIN_ROI_HALF_SIZE * 0.5, target["height"] * 1.15)
    x0 = min(x0, cx - minimum_half)
    x1 = max(x1, cx + minimum_half)
    y0 = min(y0, cy - minimum_half)
    y1 = max(y1, cy + minimum_half)

    return (
        max(0, int(math.floor(x0))),
        max(0, int(math.floor(y0))),
        min(frame_width, int(math.ceil(x1))),
        min(frame_height, int(math.ceil(y1))),
    )


def build_tracking_roi(center, diameter, frame_width, frame_height):
    """Create a local ROI centred on the last valid ring position."""
    half_size = max(
        MIN_ROI_HALF_SIZE,
        0.5 * diameter * TRACK_ROI_DIAMETER_RATIO,
    )
    cx, cy = center
    return (
        max(0, int(math.floor(cx - half_size))),
        max(0, int(math.floor(cy - half_size))),
        min(frame_width, int(math.ceil(cx + half_size))),
        min(frame_height, int(math.ceil(cy + half_size))),
    )


def preprocess_roi(roi_bgr):
    """Required order: grayscale -> Gaussian blur -> binary -> close."""
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, GAUSSIAN_KERNEL, 0)

    if THRESHOLD_MODE == "otsu":
        _, binary = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
    else:
        binary = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            ADAPTIVE_BLOCK_SIZE,
            ADAPTIVE_C,
        )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE)
    )
    processed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
    return gray, blurred, binary, processed


def find_ring_contour(
    processed,
    target_local,
    digit_height=None,
    reference_diameter=None,
):
    contours, _ = cv2.findContours(
        processed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None, None, None, 0.0

    roi_height, roi_width = processed.shape[:2]
    best = None
    best_area = float("inf")
    best_circularity = 0.0
    best_center_error = 1.0
    tx, ty = target_local

    for contour in contours:
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        if area <= 0 or perimeter <= 0:
            continue
        if cv2.pointPolygonTest(contour, (float(tx), float(ty)), False) < 0:
            continue

        x, y, width, height = cv2.boundingRect(contour)
        diameter = 0.5 * (width + height)
        if digit_height is not None:
            ratio = diameter / max(1.0, digit_height)
            if ratio < MIN_RING_TO_DIGIT_RATIO or ratio > MAX_RING_TO_DIGIT_RATIO:
                continue
        if reference_diameter is not None:
            diameter_ratio = diameter / max(1.0, reference_diameter)
            if (
                diameter_ratio < TRACK_MIN_DIAMETER_RATIO
                or diameter_ratio > TRACK_MAX_DIAMETER_RATIO
            ):
                continue

        aspect = float(width) / max(1, height)
        if aspect < MIN_ASPECT_RATIO or aspect > MAX_ASPECT_RATIO:
            continue

        # A contour touching the crop edge is normally a panel/background edge.
        if x <= 1 or y <= 1 or x + width >= roi_width - 1 or y + height >= roi_height - 1:
            continue

        circularity = 4.0 * math.pi * area / (perimeter * perimeter)
        if circularity < MIN_CIRCULARITY:
            continue

        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            continue
        center = (
            moments["m10"] / moments["m00"],
            moments["m01"] / moments["m00"],
        )
        center_error = math.hypot(center[0] - tx, center[1] - ty) / max(diameter, 1.0)
        # All checks above define whether a contour is qualified. Among the
        # qualified contours that contain the target digit, always select the
        # smallest area instead of preferring a configured/expected diameter.
        if area < best_area:
            best_area = area
            best = contour
            best_center = center
            best_diameter = diameter
            best_circularity = circularity
            best_center_error = center_error

    if best is None:
        return None, None, None, 0.0
    confidence = max(
        0.0,
        min(1.0, best_circularity * max(0.0, 1.0 - best_center_error)),
    )
    return best, best_center, best_diameter, confidence


def draw_binary_preview(canvas, processed):
    compact = canvas.shape[1] <= 400
    max_width = 112 if compact else 180
    max_height = 82 if compact else 130
    scale = min(
        float(max_width) / processed.shape[1],
        float(max_height) / processed.shape[0],
    )
    preview_width = max(1, int(round(processed.shape[1] * scale)))
    preview_height = max(1, int(round(processed.shape[0] * scale)))
    preview = cv2.resize(
        processed,
        (preview_width, preview_height),
        interpolation=cv2.INTER_NEAREST,
    )
    preview = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR)
    margin = 4 if compact else 8
    x0 = max(0, canvas.shape[1] - preview_width - margin)
    y0 = margin
    canvas[y0 : y0 + preview_height, x0 : x0 + preview_width] = preview
    cv2.rectangle(canvas, (x0, y0), (x0 + preview_width, y0 + preview_height), (0, 255, 255), 1)
    cv2.putText(
        canvas,
        "processed ROI",
        (x0, y0 + preview_height + (12 if compact else 16)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.35 if compact else 0.45,
        (0, 255, 255),
        1,
    )


def draw_digit_boxes(canvas, detections, target):
    for item in detections:
        points = np.round(item["points"]).astype(np.int32)
        color = (0, 255, 255) if item is target else (255, 160, 0)
        cv2.polylines(canvas, [points], True, color, 2)
        label_at = tuple(points[0])
        cv2.putText(
            canvas,
            "%s/%d" % (item["digit"], item["rotation"]),
            label_at,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )


class RingTrackingState:
    def __init__(self):
        self.reset()

    def reset(self):
        self.mode = SEARCH_OCR
        self.ocr_rotation_index = 0
        self.ocr_rotation = OCR_ROTATIONS[0]
        self.center = None
        self.digit_offset = None
        self.locked_diameter = None
        self.current_diameter = None
        self.digit_height = None
        self.lost_frames = 0

    def next_ocr_rotation(self):
        angle = OCR_ROTATIONS[self.ocr_rotation_index]
        self.ocr_rotation_index = (self.ocr_rotation_index + 1) % len(OCR_ROTATIONS)
        self.ocr_rotation = angle
        return angle

    def lock(self, center, diameter, digit_center, digit_height, rotation):
        self.mode = TRACK_RING
        self.center = (float(center[0]), float(center[1]))
        self.digit_offset = (
            float(digit_center[0]) - self.center[0],
            float(digit_center[1]) - self.center[1],
        )
        self.locked_diameter = float(diameter)
        self.current_diameter = float(diameter)
        self.digit_height = float(digit_height)
        self.ocr_rotation = rotation
        self.lost_frames = 0


def _state_name(mode):
    return "track_ring" if mode == TRACK_RING else "search_ocr"


def _draw_header(output, tracker, fps):
    if output.shape[1] <= 400:
        state = "TRK" if tracker.mode == TRACK_RING else "OCR"
        cv2.putText(
            output,
            "T:%s %s %.1fFPS" % (TARGET_NUMBER, state, fps),
            (5, 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 0),
            1,
        )
        cv2.putText(
            output,
            "R:%d LOST:%d" % (tracker.ocr_rotation, tracker.lost_frames),
            (5, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 0),
            1,
        )
        return

    cv2.putText(
        output,
        "TARGET:%s STATE:%s FPS:%.1f" % (
            TARGET_NUMBER,
            _state_name(tracker.mode),
            fps,
        ),
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255, 255, 0),
        2,
    )
    cv2.putText(
        output,
        "OCR:%d LOST:%d" % (tracker.ocr_rotation, tracker.lost_frames),
        (10, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 0),
        1,
    )


def _result(found, tracker, fps, **extra):
    result = {
        "state": _state_name(tracker.mode),
        "found": found,
        "center": None,
        "offset": None,
        "fps": fps,
    }
    result.update(extra)
    return result


def _draw_found(output, contour_global, center, confidence, frame_width, frame_height):
    center_x = int(round(center[0]))
    center_y = int(round(center[1]))
    dx = center_x - frame_width // 2
    dy = center_y - frame_height // 2
    cv2.drawContours(output, [contour_global], -1, (0, 255, 0), 3)
    cv2.drawMarker(
        output, (center_x, center_y), (0, 0, 255), cv2.MARKER_CROSS, 22, 3
    )
    if frame_width <= 400:
        cv2.putText(
            output,
            "C:(%d,%d) D:(%+d,%+d)" % (center_x, center_y, dx, dy),
            (5, frame_height - 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (0, 255, 0),
            1,
        )
        cv2.putText(
            output,
            "CONF:%.2f" % confidence,
            (5, frame_height - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (0, 255, 0),
            1,
        )
    else:
        cv2.putText(
            output,
            "center=(%d,%d) offset=(%+d,%+d) conf=%.2f"
            % (center_x, center_y, dx, dy, confidence),
            (10, frame_height - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
        )
    return (center_x, center_y), (dx, dy)


def process_search_frame(frame_bgr, ocr, tracker, fps):
    output = frame_bgr.copy()
    frame_height, frame_width = frame_bgr.shape[:2]
    angle = tracker.next_ocr_rotation()
    detections = detect_digits_at_rotation(frame_bgr, ocr, angle)
    target = choose_target(detections, TARGET_NUMBER)
    draw_digit_boxes(output, detections, target)

    if target is None:
        _draw_header(output, tracker, fps)
        cv2.putText(
            output,
            "OCR_NOT_FOUND",
            (10, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2,
        )
        return output, _result(
            False, tracker, fps, reason="ocr_not_found", ocr_rotation=angle
        )

    x0, y0, x1, y1 = build_dynamic_roi(
        target, detections, frame_width, frame_height
    )
    roi = frame_bgr[y0:y1, x0:x1]
    _, _, _, processed = preprocess_roi(roi)
    target_local = (target["center"][0] - x0, target["center"][1] - y0)
    contour, local_center, diameter, confidence = find_ring_contour(
        processed,
        target_local,
        digit_height=target["height"],
    )

    cv2.rectangle(output, (x0, y0), (x1 - 1, y1 - 1), (255, 0, 255), 2)
    digit_center = (
        int(round(target["center"][0])),
        int(round(target["center"][1])),
    )
    cv2.drawMarker(
        output, digit_center, (0, 255, 255), cv2.MARKER_CROSS, 14, 2
    )
    if SHOW_BINARY_PREVIEW:
        draw_binary_preview(output, processed)

    if contour is None:
        _draw_header(output, tracker, fps)
        cv2.putText(
            output,
            "RING_NOT_FOUND",
            (10, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2,
        )
        return output, _result(
            False,
            tracker,
            fps,
            reason="ring_not_found",
            number=TARGET_NUMBER,
            digit_center=digit_center,
            ocr_rotation=angle,
        )

    center_global = (local_center[0] + x0, local_center[1] + y0)
    contour_global = contour + np.array([[[x0, y0]]], dtype=contour.dtype)
    tracker.lock(
        center_global,
        diameter,
        target["center"],
        target["height"],
        angle,
    )
    center, offset = _draw_found(
        output,
        contour_global,
        tracker.center,
        confidence,
        frame_width,
        frame_height,
    )
    _draw_header(output, tracker, fps)
    cv2.putText(
        output,
        "LOCKED",
        (10, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 0),
        2,
    )
    return output, _result(
        True,
        tracker,
        fps,
        center=center,
        offset=offset,
        number=TARGET_NUMBER,
        confidence=confidence,
        ocr_rotation=angle,
        event="locked",
    )


def process_tracking_frame(frame_bgr, tracker, fps):
    output = frame_bgr.copy()
    frame_height, frame_width = frame_bgr.shape[:2]
    x0, y0, x1, y1 = build_tracking_roi(
        tracker.center,
        tracker.current_diameter,
        frame_width,
        frame_height,
    )
    roi = frame_bgr[y0:y1, x0:x1]
    _, _, _, processed = preprocess_roi(roi)

    predicted_digit = (
        tracker.center[0] + tracker.digit_offset[0],
        tracker.center[1] + tracker.digit_offset[1],
    )
    predicted_local = (predicted_digit[0] - x0, predicted_digit[1] - y0)
    contour, local_center, diameter, confidence = find_ring_contour(
        processed,
        predicted_local,
        reference_diameter=tracker.locked_diameter,
    )

    cv2.rectangle(output, (x0, y0), (x1 - 1, y1 - 1), (255, 0, 255), 2)
    cv2.drawMarker(
        output,
        (int(round(predicted_digit[0])), int(round(predicted_digit[1]))),
        (0, 255, 255),
        cv2.MARKER_CROSS,
        14,
        2,
    )
    if SHOW_BINARY_PREVIEW:
        draw_binary_preview(output, processed)

    if contour is None:
        tracker.lost_frames += 1
        lost_count = tracker.lost_frames
        if lost_count >= TRACK_LOST_FRAMES:
            tracker.reset()
            event = "lost_reacquire"
            status = "LOST - RESTART OCR"
        else:
            event = None
            status = "TRACK_MISS %d/%d" % (lost_count, TRACK_LOST_FRAMES)

        _draw_header(output, tracker, fps)
        cv2.putText(
            output,
            status,
            (10, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2,
        )
        extra = {"reason": "ring_not_found", "lost_frames": lost_count}
        if event is not None:
            extra["event"] = event
        return output, _result(False, tracker, fps, **extra)

    tracker.lost_frames = 0
    tracker.center = (local_center[0] + x0, local_center[1] + y0)
    # Smooth ROI sizing only; the reported centre remains the current measurement.
    tracker.current_diameter = 0.8 * tracker.current_diameter + 0.2 * diameter
    contour_global = contour + np.array([[[x0, y0]]], dtype=contour.dtype)
    center, offset = _draw_found(
        output,
        contour_global,
        tracker.center,
        confidence,
        frame_width,
        frame_height,
    )
    _draw_header(output, tracker, fps)
    cv2.putText(
        output,
        "TRACKING",
        (10, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 0),
        2,
    )
    return output, _result(
        True,
        tracker,
        fps,
        center=center,
        offset=offset,
        number=TARGET_NUMBER,
        confidence=confidence,
        ocr_rotation=tracker.ocr_rotation,
    )


def process_frame(frame_bgr, ocr, tracker, fps):
    if tracker.mode == SEARCH_OCR:
        return process_search_frame(frame_bgr, ocr, tracker, fps)
    return process_tracking_frame(frame_bgr, tracker, fps)


def main():
    _validate_config()
    ocr = nn.PP_OCR(OCR_MODEL)
    cam = camera.Camera(CAM_WIDTH, CAM_HEIGHT)
    disp = display.Display()
    tracker = RingTrackingState()
    frame_count = 0
    fps = 0.0
    last_tick = time.monotonic()

    while not app.need_exit():
        maix_img = cam.read()
        now = time.monotonic()
        elapsed = max(1e-6, now - last_tick)
        last_tick = now
        instant_fps = 1.0 / elapsed
        fps = instant_fps if fps == 0.0 else 0.90 * fps + 0.10 * instant_fps

        frame_bgr = image.image2cv(maix_img, ensure_bgr=True, copy=False)
        debug_frame, result = process_frame(frame_bgr, ocr, tracker, fps)
        frame_count += 1
        if result.get("event") is not None or frame_count % DEBUG_PRINT_INTERVAL == 0:
            print(result)
        disp.show(image.cv2image(debug_frame))


if __name__ == "__main__":
    main()
