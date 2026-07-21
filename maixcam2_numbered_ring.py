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

YOLO_MODEL = "/root/models/best.mud"
YOLO_CONF_THRESHOLD = 0.85
# Use a lower inference threshold only so TARGET_LOW_CONFIDENCE can be
# distinguished from TARGET_NOT_FOUND. Acceptance is still strictly > 0.85.
YOLO_CANDIDATE_THRESHOLD = 0.10
YOLO_IOU_THRESHOLD = 0.45
YOLO_DUAL_BUFFER = False

GAUSSIAN_KERNEL = (5, 5)
THRESHOLD_MODE = "adaptive"  # "otsu" or "adaptive"
ADAPTIVE_BLOCK_SIZE = 31  # Must be odd and greater than 1.
ADAPTIVE_C = 6
MORPH_KERNEL_SIZE = 3

# Contour dimensions are measured relative to the YOLO digit-box height.
MIN_RING_TO_DIGIT_RATIO = 1.20
MAX_RING_TO_DIGIT_RATIO = 2.50
MIN_CIRCULARITY = 0.30
MIN_ASPECT_RATIO = 0.45
MAX_ASPECT_RATIO = 2.20

MIN_ROI_HALF_SIZE = 80

TRACK_ROI_DIAMETER_RATIO = 2.0
TRACK_MIN_DIAMETER_RATIO = 0.65
TRACK_MAX_DIAMETER_RATIO = 1.45
TRACK_MAX_PROCESSING_SIDE = 256  # Downscale only oversized tracking ROIs.
TRACK_LOST_FRAMES = 3
DEBUG_PRINT_INTERVAL = 100
DISPLAY_INTERVAL = 2  # Recognition runs every frame; display updates every N frames.
SHOW_BINARY_PREVIEW = False
SHOW_ROI_BOX = False

SEARCH_YOLO = 0
TRACK_RING = 1


def _validate_config():
    if TARGET_NUMBER not in ("1", "2", "3"):
        raise ValueError('TARGET_NUMBER must be "1", "2", or "3"')
    if not 0.0 < YOLO_CANDIDATE_THRESHOLD < YOLO_CONF_THRESHOLD < 1.0:
        raise ValueError(
            "Require 0 < YOLO_CANDIDATE_THRESHOLD < YOLO_CONF_THRESHOLD < 1"
        )
    if not 0.0 < YOLO_IOU_THRESHOLD < 1.0:
        raise ValueError("YOLO_IOU_THRESHOLD must be between 0 and 1")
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
    if TRACK_MAX_PROCESSING_SIDE < 32:
        raise ValueError("TRACK_MAX_PROCESSING_SIDE must be at least 32")
    if TRACK_LOST_FRAMES < 1:
        raise ValueError("TRACK_LOST_FRAMES must be at least 1")
    if DISPLAY_INTERVAL < 1:
        raise ValueError("DISPLAY_INTERVAL must be at least 1")


def detect_target_digits(maix_img, detector):
    """Run YOLO once and return only the configured digit's accepted boxes."""
    detections = []
    saw_low_confidence_target = False
    objects = detector.detect(
        maix_img,
        conf_th=YOLO_CANDIDATE_THRESHOLD,
        iou_th=YOLO_IOU_THRESHOLD,
    )

    for obj in objects:
        if obj.class_id < 0 or obj.class_id >= len(detector.labels):
            continue
        digit = str(detector.labels[obj.class_id]).strip()
        if digit != TARGET_NUMBER:
            continue

        score = float(obj.score)
        if score <= YOLO_CONF_THRESHOLD:
            saw_low_confidence_target = True
            continue

        x = float(obj.x)
        y = float(obj.y)
        width = float(obj.w)
        height = float(obj.h)
        points = np.asarray(
            [
                (x, y),
                (x + width, y),
                (x + width, y + height),
                (x, y + height),
            ],
            dtype=np.float32,
        )
        detections.append(
            {
                "digit": digit,
                "points": points,
                "center": (x + width * 0.5, y + height * 0.5),
                "height": max(1.0, height),
                "score": score,
            }
        )

    return detections, saw_low_confidence_target


def choose_target(detections, target_number):
    matches = [item for item in detections if item["digit"] == target_number]
    if not matches:
        return None
    return max(matches, key=lambda item: item["score"])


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

    # Guarantee enough room even if a YOLO candidate is unusually close.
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
    if canvas is None:
        return
    for item in detections:
        points = np.round(item["points"]).astype(np.int32)
        color = (0, 255, 255)
        cv2.polylines(canvas, [points], True, color, 2)
        label_at = tuple(points[0])
        cv2.putText(
            canvas,
            "%s %.2f" % (item["digit"], item["score"]),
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
        self.mode = SEARCH_YOLO
        self.center = None
        self.digit_offset = None
        self.locked_diameter = None
        self.current_diameter = None
        self.digit_height = None
        self.digit_score = 0.0
        self.lost_frames = 0

    def lock(self, center, diameter, digit_center, digit_height, digit_score):
        self.mode = TRACK_RING
        self.center = (float(center[0]), float(center[1]))
        self.digit_offset = (
            float(digit_center[0]) - self.center[0],
            float(digit_center[1]) - self.center[1],
        )
        self.locked_diameter = float(diameter)
        self.current_diameter = float(diameter)
        self.digit_height = float(digit_height)
        self.digit_score = float(digit_score)
        self.lost_frames = 0


def _state_name(mode):
    return "track_ring" if mode == TRACK_RING else "search_yolo"


def _draw_header(output, tracker, fps):
    if output is None:
        return
    if output.shape[1] <= 400:
        state = "TRK" if tracker.mode == TRACK_RING else "YOLO"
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
            "DET:%.2f LOST:%d" % (tracker.digit_score, tracker.lost_frames),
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
        "YOLO:%.2f LOST:%d" % (tracker.digit_score, tracker.lost_frames),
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
    if output is not None:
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


def process_search_frame(maix_img, frame_bgr, detector, tracker, fps, render):
    output = frame_bgr.copy() if render else None
    frame_height, frame_width = frame_bgr.shape[:2]
    detections, saw_low_confidence_target = detect_target_digits(
        maix_img, detector
    )
    target = choose_target(detections, TARGET_NUMBER)
    draw_digit_boxes(output, detections, target)

    if target is None:
        if saw_low_confidence_target:
            status = "TARGET_LOW_CONFIDENCE"
            reason = "target_low_confidence"
        else:
            status = "TARGET_NOT_FOUND"
            reason = "target_not_found"
        _draw_header(output, tracker, fps)
        if output is not None:
            cv2.putText(
                output,
                status,
                (10, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 255),
                2,
            )
        return output, _result(False, tracker, fps, reason=reason)

    x0, y0, x1, y1 = build_dynamic_roi(
        target, [target], frame_width, frame_height
    )
    roi = frame_bgr[y0:y1, x0:x1]
    _, _, _, processed = preprocess_roi(roi)
    target_local = (target["center"][0] - x0, target["center"][1] - y0)
    contour, local_center, diameter, confidence = find_ring_contour(
        processed,
        target_local,
        digit_height=target["height"],
    )

    if output is not None and SHOW_ROI_BOX:
        cv2.rectangle(output, (x0, y0), (x1 - 1, y1 - 1), (255, 0, 255), 2)
    digit_center = (
        int(round(target["center"][0])),
        int(round(target["center"][1])),
    )
    if output is not None:
        cv2.drawMarker(
            output, digit_center, (0, 255, 255), cv2.MARKER_CROSS, 14, 2
        )
    if output is not None and SHOW_BINARY_PREVIEW:
        draw_binary_preview(output, processed)

    if contour is None:
        _draw_header(output, tracker, fps)
        if output is not None:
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
            digit_score=target["score"],
        )

    center_global = (local_center[0] + x0, local_center[1] + y0)
    contour_global = contour + np.array([[[x0, y0]]], dtype=contour.dtype)
    tracker.lock(
        center_global,
        diameter,
        target["center"],
        target["height"],
        target["score"],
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
    if output is not None:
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
        digit_score=target["score"],
        event="locked",
    )


def process_tracking_frame(maix_img, frame_bgr, tracker, fps, render):
    output = frame_bgr.copy() if render else None
    frame_width = maix_img.width()
    frame_height = maix_img.height()
    x0, y0, x1, y1 = build_tracking_roi(
        tracker.center,
        tracker.current_diameter,
        frame_width,
        frame_height,
    )
    roi_img = maix_img.crop(x0, y0, x1 - x0, y1 - y0)
    roi_width = x1 - x0
    roi_height = y1 - y0
    processing_scale = min(
        1.0,
        float(TRACK_MAX_PROCESSING_SIDE) / max(roi_width, roi_height),
    )
    processing_width = max(1, int(round(roi_width * processing_scale)))
    processing_height = max(1, int(round(roi_height * processing_scale)))
    if processing_scale < 1.0:
        roi_img = roi_img.resize(processing_width, processing_height)

    # Use the actual rounded resize ratios for exact coordinate restoration.
    scale_x = float(processing_width) / roi_width
    scale_y = float(processing_height) / roi_height
    diameter_scale = 0.5 * (scale_x + scale_y)
    roi = image.image2cv(roi_img, ensure_bgr=True, copy=False)
    _, _, _, processed = preprocess_roi(roi)

    predicted_digit = (
        tracker.center[0] + tracker.digit_offset[0],
        tracker.center[1] + tracker.digit_offset[1],
    )
    predicted_local = (
        (predicted_digit[0] - x0) * scale_x,
        (predicted_digit[1] - y0) * scale_y,
    )
    contour, local_center, diameter, confidence = find_ring_contour(
        processed,
        predicted_local,
        reference_diameter=tracker.locked_diameter * diameter_scale,
    )

    if output is not None and SHOW_ROI_BOX:
        cv2.rectangle(output, (x0, y0), (x1 - 1, y1 - 1), (255, 0, 255), 2)
    if output is not None:
        cv2.drawMarker(
            output,
            (int(round(predicted_digit[0])), int(round(predicted_digit[1]))),
            (0, 255, 255),
            cv2.MARKER_CROSS,
            14,
            2,
        )
    if output is not None and SHOW_BINARY_PREVIEW:
        draw_binary_preview(output, processed)

    if contour is None:
        tracker.lost_frames += 1
        lost_count = tracker.lost_frames
        if lost_count >= TRACK_LOST_FRAMES:
            tracker.reset()
            event = "lost_reacquire"
            status = "LOST - RESTART YOLO"
        else:
            event = None
            status = "TRACK_MISS %d/%d" % (lost_count, TRACK_LOST_FRAMES)

        _draw_header(output, tracker, fps)
        if output is not None:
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
    local_center = (local_center[0] / scale_x, local_center[1] / scale_y)
    diameter /= diameter_scale
    contour = contour.astype(np.float32)
    contour[:, :, 0] /= scale_x
    contour[:, :, 1] /= scale_y
    contour = np.round(contour).astype(np.int32)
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
    if output is not None:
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
        digit_score=tracker.digit_score,
    )


def process_frame(maix_img, frame_bgr, detector, tracker, fps, render):
    if tracker.mode == SEARCH_YOLO:
        return process_search_frame(
            maix_img, frame_bgr, detector, tracker, fps, render
        )
    return process_tracking_frame(maix_img, frame_bgr, tracker, fps, render)


def main():
    _validate_config()
    detector = nn.YOLOv8(model=YOLO_MODEL, dual_buff=YOLO_DUAL_BUFFER)
    labels = {str(label).strip() for label in detector.labels}
    missing_labels = {"1", "2", "3"} - labels
    if missing_labels:
        raise ValueError(
            "YOLO model labels missing: %s" % sorted(missing_labels)
        )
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

        render = frame_count % DISPLAY_INTERVAL == 0
        need_full_frame = tracker.mode == SEARCH_YOLO or render
        frame_bgr = None
        if need_full_frame:
            frame_bgr = image.image2cv(
                maix_img, ensure_bgr=True, copy=False
            )
        debug_frame, result = process_frame(
            maix_img, frame_bgr, detector, tracker, fps, render
        )
        frame_count += 1
        if result.get("event") is not None or frame_count % DEBUG_PRINT_INTERVAL == 0:
            print(result)
        if render and debug_frame is not None:
            disp.show(image.cv2image(debug_frame))


if __name__ == "__main__":
    main()
