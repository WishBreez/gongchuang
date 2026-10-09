"""Locate rings from YOLO boxes, assigning numbers only to a full trio.

The running application ignores YOLO classes. ROI contours locate every
visible ring; a complete left-to-right trio receives numbers 1, 2, and 3.

This stage intentionally has no UART/control-board integration.
"""

import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, product

try:
    import cv2
except ImportError:  # Geometry helpers and their host tests do not need OpenCV.
    cv2 = None

try:
    import numpy as np
except ImportError:
    np = None


# ---------------------------- User parameters ----------------------------
TARGET_LABELS = ("1", "2", "3")
TARGET_COLORS = {
    "1": (0, 170, 0),
    "2": (0, 0, 220),
    "3": (180, 0, 180),
}
UNNUMBERED_RING_COLOR = (255, 120, 0)
TRIPLET_LINE_COLOR = (0, 140, 255)

CAM_WIDTH = 1280
CAM_HEIGHT = 720
USB_CAMERA_INDEX = 0
USB_CAMERA_FOURCC = "MJPG"
USB_CAMERA_FPS = 30  # Match the stable pure-YOLO USB camera mode.
DEFAULT_PROCESS_FPS = 30  # Only used when a caller does not supply measured dt.

YOLO_MODEL = "/root/models/model_9238.mud"
YOLO_MODEL_FILES = (
    YOLO_MODEL,
    "/root/models/model_9238_npu.axmodel",
    "/root/models/model_9238_vnpu.axmodel",
)
YOLO_CONF_THRESHOLD = 0.35
YOLO_IOU_THRESHOLD = 0.45
YOLO_DUAL_BUFFER = False
# Physical layout guarantee: labels 1, 2, and 3 never repeat in one frame.
# Keep a backup detection until ring and three-ring geometry have been checked.
MAX_CANDIDATES_PER_LABEL = 2
MAX_RING_ROIS = 6
RING_ROI_WORKERS = 1  # MaixCAM2 has two Linux A53 cores; set to 1 to compare.
RING_RECOVERY_MAX_MISSES = 2
RING_RECOVERY_MATCH_DIAMETER_RATIO = 0.70

RING_ROI_SCALE = 1.10
RING_PROCESS_SCALE = 0.50  # Resize only the cropped ROI for ring fitting.
RING_CANNY_LOW = 45
RING_CANNY_HIGH = 120
RING_MIN_CONTOUR_LENGTH_RATIO = 0.45
RING_MIN_MINOR_DIAMETER_RATIO = 0.30
RING_MAX_MAJOR_DIAMETER_RATIO = 1.25
RING_PREFILTER_MIN_AXIS_RATIO = 0.55
RING_MIN_AXIS_RATIO = 0.82
RING_MIN_ARC_COVERAGE = 0.55
RING_ARC_BINS = 36
RING_MAX_ELLIPSE_FITS = 5
RING_OUTER_EDGE_MIN_COVERAGE = 0.40
RING_OUTER_SEARCH_MAX_SCALE = 1.80
RING_OUTER_ANGLE_SAMPLES = 96
RING_CONCENTRIC_CENTER_RATIO = 0.08
RING_CONCENTRIC_RADIUS_MIN_RATIO = 0.55
RING_CONCENTRIC_RADIUS_MAX_RATIO = 0.90
RING_SINGLE_MIN_COVERAGE = 0.75
RING_SINGLE_MIN_YOLO_SCORE = 0.60
RING_SINGLE_STABLE_CENTER_RATIO = 0.20
RING_PREDICTION_FRAMES = 2
TRACK_ROI_RADIUS_SCALE = 1.35
TRACK_CENTER_GATE_RADIUS = 0.80
TRACK_FAST_MOTION_RADIUS = 0.18
TRACK_FAST_RING_VARIANCE = 0.5
RING_MEASUREMENT_VARIANCE = 36.0
TRACK_ELLIPSE_EMA_ALPHA = 0.20
TRACK_OUTLINE_RADIUS_TOLERANCE = 0.12
DISPLAY_OUTLINE_HOLD_FRAMES = 5

KALMAN_PROCESS_ACCEL_VARIANCE = 500.0
KALMAN_MEASUREMENT_VARIANCE = 9.0
KALMAN_INITIAL_VELOCITY_VARIANCE = 3600.0
KALMAN_MIN_DT = 1.0 / 120.0
KALMAN_MAX_DT = 0.25
MAX_LINE_ERROR_DIAMETER_RATIO = 0.15
MIN_ENDPOINT_DISTANCE_DIAMETER_RATIO = 0.50
MAX_TRIPLET_DIAMETER_RATIO = 1.50
MIN_MIDDLE_POSITION = 0.20
MAX_MIDDLE_POSITION = 0.80

DISPLAY_INTERVAL = 3
DEBUG_PRINT_INTERVAL = 100
DIAG_PRINT_MIN_INTERVAL_SECONDS = 1.0
FPS_WINDOW_SECONDS = 1.0

MODE_LINE_CORRECTED = "line_corrected"
MODE_RAW_2_FALLBACK = "raw_2_fallback"
MODE_PREDICTED_2 = "predicted_2"
MODE_MISSING_2 = "missing_2"
MODE_TENTATIVE_2 = "tentative_2"

if np is not None:
    _outer_angles = np.linspace(
        0.0, 2.0 * math.pi, RING_OUTER_ANGLE_SAMPLES, endpoint=False
    )
    _outer_cosines = np.cos(_outer_angles)
    _outer_sines = np.sin(_outer_angles)


def _validate_config():
    if tuple(TARGET_LABELS) != ("1", "2", "3"):
        raise ValueError('TARGET_LABELS must be ("1", "2", "3")')
    if not 0.0 < YOLO_CONF_THRESHOLD < 1.0:
        raise ValueError("YOLO_CONF_THRESHOLD must be in (0, 1)")
    if not 0.0 < YOLO_IOU_THRESHOLD < 1.0:
        raise ValueError("YOLO_IOU_THRESHOLD must be in (0, 1)")
    if MAX_CANDIDATES_PER_LABEL < 1:
        raise ValueError("MAX_CANDIDATES_PER_LABEL must be positive")
    if MAX_RING_ROIS < 3:
        raise ValueError("MAX_RING_ROIS must allow a three-ring group")
    if RING_ROI_SCALE < 1.0:
        raise ValueError("RING_ROI_SCALE must be at least 1")
    if not 0.0 < RING_PROCESS_SCALE <= 1.0:
        raise ValueError("RING_PROCESS_SCALE must be in (0, 1]")
    if not 0 < RING_CANNY_LOW < RING_CANNY_HIGH:
        raise ValueError("Invalid Canny thresholds")
    if not 0.0 < RING_PREFILTER_MIN_AXIS_RATIO <= RING_MIN_AXIS_RATIO <= 1.0:
        raise ValueError("Invalid ring axis-ratio thresholds")
    if not 0.0 < RING_MIN_ARC_COVERAGE <= 1.0:
        raise ValueError("RING_MIN_ARC_COVERAGE must be in (0, 1]")
    if not RING_MIN_ARC_COVERAGE <= RING_SINGLE_MIN_COVERAGE <= 1.0:
        raise ValueError("RING_SINGLE_MIN_COVERAGE must cover accepted contours")
    if not YOLO_CONF_THRESHOLD <= RING_SINGLE_MIN_YOLO_SCORE <= 1.0:
        raise ValueError("RING_SINGLE_MIN_YOLO_SCORE is outside the detector range")
    if RING_MAX_ELLIPSE_FITS < 1:
        raise ValueError("RING_MAX_ELLIPSE_FITS must be positive")
    if RING_ROI_WORKERS not in (1, 2):
        raise ValueError("RING_ROI_WORKERS must be 1 or 2")
    if not 0.0 < RING_OUTER_EDGE_MIN_COVERAGE <= 1.0:
        raise ValueError("RING_OUTER_EDGE_MIN_COVERAGE must be in (0, 1]")
    if RING_OUTER_SEARCH_MAX_SCALE <= 1.0:
        raise ValueError("RING_OUTER_SEARCH_MAX_SCALE must exceed 1")
    if RING_PREDICTION_FRAMES < 0:
        raise ValueError("RING_PREDICTION_FRAMES must be non-negative")
    if TRACK_ROI_RADIUS_SCALE <= 1.0:
        raise ValueError("TRACK_ROI_RADIUS_SCALE must exceed 1")
    if not 0.0 < TRACK_CENTER_GATE_RADIUS < 1.0:
        raise ValueError("TRACK_CENTER_GATE_RADIUS must be in (0, 1)")
    if not 0.0 < TRACK_FAST_MOTION_RADIUS < TRACK_CENTER_GATE_RADIUS:
        raise ValueError("Invalid fast-motion threshold")
    if not 0.0 < TRACK_ELLIPSE_EMA_ALPHA <= 1.0:
        raise ValueError("TRACK_ELLIPSE_EMA_ALPHA must be in (0, 1]")
    if not 0.0 < TRACK_OUTLINE_RADIUS_TOLERANCE < 1.0:
        raise ValueError("TRACK_OUTLINE_RADIUS_TOLERANCE must be in (0, 1)")
    if KALMAN_PROCESS_ACCEL_VARIANCE <= 0.0:
        raise ValueError("KALMAN_PROCESS_ACCEL_VARIANCE must be positive")
    if KALMAN_MEASUREMENT_VARIANCE <= 0.0:
        raise ValueError("KALMAN_MEASUREMENT_VARIANCE must be positive")
    if KALMAN_INITIAL_VELOCITY_VARIANCE <= 0.0:
        raise ValueError("KALMAN_INITIAL_VELOCITY_VARIANCE must be positive")
    if not 0.0 < KALMAN_MIN_DT <= KALMAN_MAX_DT:
        raise ValueError("Invalid Kalman dt limits")
    if MAX_LINE_ERROR_DIAMETER_RATIO <= 0.0:
        raise ValueError("MAX_LINE_ERROR_DIAMETER_RATIO must be positive")
    if not 0.0 < MIN_MIDDLE_POSITION < MAX_MIDDLE_POSITION < 1.0:
        raise ValueError("Invalid middle-ring position limits")
    if MAX_TRIPLET_DIAMETER_RATIO < 1.0:
        raise ValueError("MAX_TRIPLET_DIAMETER_RATIO must be at least 1")
    if MIN_ENDPOINT_DISTANCE_DIAMETER_RATIO <= 0.0:
        raise ValueError("MIN_ENDPOINT_DISTANCE_DIAMETER_RATIO must be positive")
    if DISPLAY_INTERVAL < 1:
        raise ValueError("DISPLAY_INTERVAL must be positive")
    if DEBUG_PRINT_INTERVAL < 1:
        raise ValueError("DEBUG_PRINT_INTERVAL must be positive")
    if FPS_WINDOW_SECONDS <= 0.0:
        raise ValueError("FPS_WINDOW_SECONDS must be positive")
    if USB_CAMERA_INDEX < 0:
        raise ValueError("USB_CAMERA_INDEX must be non-negative")
    if len(USB_CAMERA_FOURCC) != 4:
        raise ValueError("USB_CAMERA_FOURCC must contain four characters")
    if USB_CAMERA_FPS <= 0:
        raise ValueError("USB_CAMERA_FPS must be positive")


def _validate_model_bundle():
    missing = [path for path in YOLO_MODEL_FILES if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError(
            "Model bundle is incomplete; place these files together: %s"
            % ", ".join(missing)
        )


def make_detection(label, x, y, width, height, score):
    """Create the normalised detection record used by the geometry pipeline."""
    width = float(width)
    height = float(height)
    if width <= 0.0 or height <= 0.0:
        raise ValueError("Detection width and height must be positive")
    x = float(x)
    y = float(y)
    return {
        "label": str(label),
        "box": (x, y, width, height),
        "center": (x + width * 0.5, y + height * 0.5),
        "diameter": 0.5 * (width + height),
        "score": float(score),
    }


def detect_candidates(maix_img, detector, stats=None):
    """Run YOLO once and retain the strongest candidates for each label."""
    candidates = {label: [] for label in TARGET_LABELS}
    raw_by_label = {label: 0 for label in TARGET_LABELS}
    filtered_by_label = {label: [] for label in TARGET_LABELS}
    raw_detections = []
    objects = detector.detect(
        maix_img,
        conf_th=YOLO_CONF_THRESHOLD,
        iou_th=YOLO_IOU_THRESHOLD,
    )

    raw_count = 0
    for obj in objects:
        raw_count += 1
        if obj.class_id < 0 or obj.class_id >= len(detector.labels):
            continue
        label = str(detector.labels[obj.class_id]).strip()
        if label not in candidates:
            continue
        raw_by_label[label] += 1
        score = float(obj.score)
        try:
            detection = make_detection(
                label,
                obj.x,
                obj.y,
                obj.w,
                obj.h,
                score,
            )
        except ValueError:
            filtered_by_label[label].append("invalid_box")
            continue
        detection["raw_label"] = label
        candidates[label].append(detection)
        raw_detections.append(detection)

    for label in TARGET_LABELS:
        candidates[label].sort(key=lambda item: item["score"], reverse=True)
        del candidates[label][MAX_CANDIDATES_PER_LABEL:]
    if stats is not None:
        stats["raw_count"] = raw_count
        stats["raw_by_label"] = raw_by_label
        stats["filtered_by_label"] = filtered_by_label
        stats["raw_detections"] = raw_detections
    return candidates


def detect_ring_boxes(maix_img, detector):
    """Keep distinct YOLO boxes regardless of the predicted digit class."""
    raw_count = 0
    boxes = []
    for obj in detector.detect(
        maix_img, conf_th=YOLO_CONF_THRESHOLD, iou_th=YOLO_IOU_THRESHOLD
    ):
        raw_count += 1
        try:
            box = make_detection("ring", obj.x, obj.y, obj.w, obj.h, obj.score)
        except ValueError:
            continue
        boxes.append(box)
    distinct = []
    for box in sorted(boxes, key=lambda item: item["score"], reverse=True):
        if any(
            math.dist(box["center"], prior["center"])
            < 0.35 * max(box["diameter"], prior["diameter"])
            for prior in distinct
        ):
            continue
        distinct.append(box)
        if len(distinct) >= MAX_RING_ROIS:
            break
    return distinct, raw_count


def recover_layout_candidates(candidates, raw_detections):
    """Assign three distinct YOLO boxes by ring layout when classes collide."""
    distinct = []
    for item in sorted(raw_detections, key=lambda box: box["score"], reverse=True):
        if any(
            math.dist(item["center"], prior["center"])
            < 0.35 * max(item["diameter"], prior["diameter"])
            for prior in distinct
        ):
            continue
        distinct.append(item)
        if len(distinct) >= 6:
            break
    if len(distinct) < 3:
        return None

    best = None
    for group in combinations(distinct, 3):
        for middle in group:
            ends = [item for item in group if item is not middle]
            geometry = evaluate_triplet(ends[0], middle, ends[1])
            if geometry is None:
                continue
            score = (
                sum(item["score"] for item in group)
                - 2.0 * geometry["normalised_error"]
                - 0.6 * abs(geometry["position"] - 0.5)
                - 0.4 * (geometry["diameter_ratio"] - 1.0)
                + 0.3 * (middle["raw_label"] == "2")
            )
            if best is None or score > best[0]:
                best = (score, middle, ends)
    if best is None:
        return None

    _, middle, ends = best
    ends.sort(key=lambda item: item["center"][0])

    assigned = {label: [] for label in TARGET_LABELS}
    primary_boxes = (ends[0], middle, ends[1])
    for label, item in zip(TARGET_LABELS, primary_boxes):
        relabeled = dict(item)
        relabeled["label"] = label
        relabeled["geometry_assigned"] = item["raw_label"] != label
        assigned[label].append(relabeled)
        for backup in candidates[label]:
            if all(
                math.dist(backup["center"], primary["center"])
                >= 0.35 * max(backup["diameter"], primary["diameter"])
                for primary in primary_boxes
            ):
                assigned[label].append(backup)
                break
    return assigned


def build_ring_roi(detection, frame_width, frame_height):
    """Expand a YOLO box by 10 percent, then clip to the captured image."""
    center_x, center_y = detection["center"]
    _, _, width, height = detection["box"]
    half_width = width * RING_ROI_SCALE * 0.5
    half_height = height * RING_ROI_SCALE * 0.5
    return (
        max(0, min(frame_width, int(math.floor(center_x - half_width + 1e-9)))),
        max(0, min(frame_height, int(math.floor(center_y - half_height + 1e-9)))),
        max(0, min(frame_width, int(math.ceil(center_x + half_width - 1e-9)))),
        max(0, min(frame_height, int(math.ceil(center_y + half_height - 1e-9)))),
    )


def _ellipse_candidates(
    edges, roi_origin, detection, center_gate=None, radius_hint=None, stats=None
):
    """Use cheap contour geometry before fitting a bounded set of ellipses."""
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    box_width, box_height = detection["box"][2:]
    short_box_side = min(box_width, box_height)
    long_box_side = max(box_width, box_height)
    minimum_length = max(30, int(RING_MIN_CONTOUR_LENGTH_RATIO * short_box_side))
    minimum_minor = RING_MIN_MINOR_DIAMETER_RATIO * short_box_side
    maximum_major = RING_MAX_MAJOR_DIAMETER_RATIO * long_box_side
    gate = 0.25 * long_box_side if center_gate is None else center_gate
    ranked = []
    for contour in contours:
        if len(contour) < 5:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        minor = min(width, height)
        major = max(width, height)
        if (
            minor < minimum_minor
            or major > maximum_major
            or minor / max(major, 1) < RING_PREFILTER_MIN_AXIS_RATIO
        ):
            continue
        center_x, center_y = x + width * 0.5, y + height * 0.5
        distance = math.hypot(
            center_x - detection["center"][0],
            center_y - detection["center"][1],
        )
        if distance > gate:
            continue
        approximate_radius = 0.25 * (width + height)
        if radius_hint is not None and not 0.55 * radius_hint <= approximate_radius <= 1.70 * radius_hint:
            continue
        # A closed contour spanning `major` pixels has perimeter at least
        # 2 * (major - 1). For normal-sized rings this proves the length test
        # without another Python-to-OpenCV call.
        if (
            2 * (major - 1) < minimum_length
            and cv2.arcLength(contour, True) < minimum_length
        ):
            continue
        # Previous radius disambiguates neighboring concentric strokes. On a
        # new target, inspect the largest plausible outer contours first.
        priority = (
            abs(approximate_radius - radius_hint) if radius_hint is not None
            else -approximate_radius
        )
        ranked.append((priority, -width * height, approximate_radius, contour))
    ranked.sort(key=lambda item: (item[0], item[1]))

    # Thick strokes produce several nearly identical Canny contours. Fit
    # different radius bands first so a second physical ring is still sampled.
    diverse = []
    for item in ranked:
        radius = item[2]
        if any(abs(radius - previous[2]) < max(3.0, 0.05 * radius) for previous in diverse):
            continue
        diverse.append(item)
        if len(diverse) >= RING_MAX_ELLIPSE_FITS:
            break

    candidates = []
    fit_count = 0
    axis_ratio_rejections = 0
    for _, _, _, contour in diverse:
        sample = contour[::max(1, len(contour) // 192)]
        try:
            fit_count += 1
            (local_x, local_y), (axis_a, axis_b), angle = cv2.fitEllipse(sample)
        except cv2.error:
            continue
        minor_axis = min(axis_a, axis_b)
        major_axis = max(axis_a, axis_b)
        if not (
            minimum_minor <= minor_axis
            and major_axis <= maximum_major
        ):
            continue
        if minor_axis / major_axis < RING_MIN_AXIS_RATIO:
            axis_ratio_rejections += 1
            continue

        global_center = (local_x + roi_origin[0], local_y + roi_origin[1])
        if math.hypot(
            global_center[0] - detection["center"][0],
            global_center[1] - detection["center"][1],
        ) > gate:
            continue

        points = sample[:, 0, :].astype(np.float32)
        delta_x = points[:, 0] - local_x
        delta_y = points[:, 1] - local_y
        radians = math.radians(angle)
        cosine = math.cos(radians)
        sine = math.sin(radians)
        rotated_x = cosine * delta_x + sine * delta_y
        rotated_y = -sine * delta_x + cosine * delta_y
        unit_x = rotated_x / (0.5 * axis_a)
        unit_y = rotated_y / (0.5 * axis_b)
        radius = np.sqrt(unit_x * unit_x + unit_y * unit_y)
        residual_px = float(np.mean(np.abs(radius - 1.0))) * minor_axis * 0.5
        if residual_px > max(1.5, 0.02 * minor_axis):
            continue

        angles = np.arctan2(unit_y, unit_x)
        bins = np.floor(
            (angles + math.pi) * RING_ARC_BINS / (2.0 * math.pi)
        ).astype(np.int32) % RING_ARC_BINS
        coverage = np.count_nonzero(
            np.bincount(bins, minlength=RING_ARC_BINS)
        ) / float(RING_ARC_BINS)
        if coverage < RING_MIN_ARC_COVERAGE:
            continue

        model = {
            "center": global_center,
            "radius": 0.25 * (axis_a + axis_b),
            "residual_px": residual_px,
            "coverage": coverage,
            "ellipse": (global_center, (axis_a, axis_b), angle),
            "outline_ellipse": None,
            "outline_radius": None,
        }
        candidates.append(model)

    if candidates:
        largest = max(candidates, key=lambda item: item["radius"])
        outer = dict(largest)
        _extend_to_dashed_outer_edge(edges, outer, detection)
        if outer.get("outer_support", 0.0) >= RING_OUTER_EDGE_MIN_COVERAGE:
            largest["outline_ellipse"] = outer["ellipse"]
            largest["outline_radius"] = outer["radius"]
            largest["outer_support"] = outer["outer_support"]
        elif (
            largest["radius"] >= 0.90 * detection["diameter"] * 0.5
            and largest["coverage"] >= 0.80
        ):
            largest["outline_ellipse"] = largest["ellipse"]
            largest["outline_radius"] = largest["radius"]

    if stats is not None:
        stats["contours"] = len(contours)
        stats["prefiltered"] = len(ranked)
        stats["ellipse_fits"] = fit_count
        stats["axis_ratio_rejections"] = axis_ratio_rejections
    candidates.sort(
        key=lambda item: (
            item["outline_radius"] or 0.0,
            item["radius"], item["coverage"], -item["residual_px"]
        ),
        reverse=True,
    )
    return candidates


def _count_concentric_rings(model, candidates):
    """Count distinct nested contours, ignoring two Canny edges of one stroke."""
    outer_radius = model["radius"]
    radii = [outer_radius]
    for other in candidates:
        radius = other["radius"]
        if other is model or radius >= outer_radius:
            continue
        if math.dist(model["center"], other["center"]) > (
            RING_CONCENTRIC_CENTER_RATIO * outer_radius
        ):
            continue
        ratio = radius / outer_radius
        if not RING_CONCENTRIC_RADIUS_MIN_RATIO <= ratio <= RING_CONCENTRIC_RADIUS_MAX_RATIO:
            continue
        if outer_radius - radius < max(6.0, 0.10 * outer_radius):
            continue
        if any(abs(radius - existing) < max(6.0, 0.10 * outer_radius) for existing in radii):
            continue
        radii.append(radius)
    return len(radii)


def _extend_to_dashed_outer_edge(edges, model, detection):
    """Use the fitted concentric center to recover a broken outer stroke."""
    center, (axis_a, axis_b), angle = model["ellipse"]
    # A dark stroke produces two nearby Canny edges; do not call its opposite
    # edge a second, larger ring after the ROI has been downscaled.
    start_radius = model["radius"] + 5.0
    end_radius = min(
        model["radius"] * RING_OUTER_SEARCH_MAX_SCALE,
        detection["diameter"] * 0.56,
    )
    if end_radius <= start_radius:
        return
    radii = np.arange(start_radius, end_radius + 0.5, 1.0, dtype=np.float32)
    rotation = math.radians(angle)
    cosine, sine = math.cos(rotation), math.sin(rotation)
    base_x = 0.5 * axis_a * _outer_cosines
    base_y = 0.5 * axis_b * _outer_sines
    ray_x = cosine * base_x - sine * base_y
    ray_y = sine * base_x + cosine * base_y
    scale = (radii / model["radius"])[:, None]
    pixel_x = np.rint(center[0] + scale * ray_x).astype(np.int32)
    pixel_y = np.rint(center[1] + scale * ray_y).astype(np.int32)
    height, width = edges.shape[:2]
    inside = ((pixel_x >= 0) & (pixel_x < width) &
              (pixel_y >= 0) & (pixel_y < height))
    safe_x = np.clip(pixel_x, 0, width - 1)
    safe_y = np.clip(pixel_y, 0, height - 1)
    edge_hits = (edges[safe_y, safe_x] > 0) & inside
    visible = np.count_nonzero(inside, axis=1)
    support = np.count_nonzero(edge_hits, axis=1) / np.maximum(visible, 1)
    eligible = (visible >= 0.55 * RING_OUTER_ANGLE_SAMPLES) & (
        support >= RING_OUTER_EDGE_MIN_COVERAGE
    )
    for index in range(len(radii) - 1, -1, -1):
        if not eligible[index]:
            continue
        if index > 0 and support[index] < support[index - 1]:
            continue
        if index + 1 < len(radii) and support[index] < support[index + 1]:
            continue
        factor = float(radii[index] / model["radius"])
        model["radius"] = float(radii[index])
        model["ellipse"] = (center, (axis_a * factor, axis_b * factor), angle)
        model["outer_support"] = float(support[index])
        return


def fit_ring_center(
    frame_bgr,
    detection,
    roi_bounds=None,
    center_gate=None,
    radius_hint=None,
    stats=None,
):
    """Return a qualified ring center and any verified outer outline."""
    _require_cv2()
    frame_height, frame_width = frame_bgr.shape[:2]
    x0, y0, x1, y1 = (
        build_ring_roi(detection, frame_width, frame_height)
        if roi_bounds is None
        else roi_bounds
    )
    if x1 - x0 < 8 or y1 - y0 < 8:
        if stats is not None:
            stats["failure"] = "roi_empty"
        return None
    prep_started = time.monotonic()
    roi = frame_bgr[y0:y1, x0:x1]
    source_height, source_width = roi.shape[:2]
    if RING_PROCESS_SCALE < 1.0:
        roi = cv2.resize(
            roi,
            (
                max(8, int(round(source_width * RING_PROCESS_SCALE))),
                max(8, int(round(source_height * RING_PROCESS_SCALE))),
            ),
            interpolation=cv2.INTER_AREA,
        )
    scale_x = roi.shape[1] / float(source_width)
    scale_y = roi.shape[0] / float(source_height)
    mean_scale = 0.5 * (scale_x + scale_y)
    box_x, box_y, box_width, box_height = detection["box"]
    local_detection = make_detection(
        detection["label"],
        (box_x - x0) * scale_x,
        (box_y - y0) * scale_y,
        box_width * scale_x,
        box_height * scale_y,
        detection["score"],
    )
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, RING_CANNY_LOW, RING_CANNY_HIGH)
    if stats is not None:
        stats["preprocess_seconds"] = time.monotonic() - prep_started
    candidates_started = time.monotonic()
    candidates = _ellipse_candidates(
        edges,
        (0, 0),
        local_detection,
        None if center_gate is None else center_gate * mean_scale,
        None if radius_hint is None else radius_hint * mean_scale,
        stats,
    )
    if stats is not None:
        stats["candidates_seconds"] = time.monotonic() - candidates_started
    for candidate in candidates:
        local_x, local_y = candidate["center"]
        global_center = (x0 + local_x / scale_x, y0 + local_y / scale_y)
        candidate["center"] = global_center
        candidate["radius"] /= mean_scale
        candidate["residual_px"] /= mean_scale
        _, axes, angle = candidate["ellipse"]
        candidate["ellipse"] = (
            global_center,
            (axes[0] / mean_scale, axes[1] / mean_scale),
            angle,
        )
        if candidate["outline_ellipse"] is not None:
            _, outer_axes, outer_angle = candidate["outline_ellipse"]
            candidate["outline_ellipse"] = (
                global_center,
                (outer_axes[0] / mean_scale, outer_axes[1] / mean_scale),
                outer_angle,
            )
            candidate["outline_radius"] /= mean_scale
    candidates = [
        item for item in candidates
        if item["radius"] >= 0.45 * detection["diameter"] * 0.5
    ]
    if not candidates:
        if stats is not None:
            stats["failure"] = (
                "no_contours" if stats.get("contours", 0) == 0 else
                "contour_filter" if stats.get("prefiltered", 0) == 0 else
                "axis_ratio" if stats.get("axis_ratio_rejections", 0) > 0 else
                "ellipse_filter"
            )
        return None
    for candidate in candidates:
        candidate["num_rings"] = _count_concentric_rings(candidate, candidates)
    best = max(
        candidates,
        key=lambda item: (
            item["outline_radius"] or 0.0,
            item["radius"],
            item["num_rings"],
            item["coverage"],
            -item["residual_px"],
        ),
    )
    return {
        "center": best["center"],
        "num_rings": best["num_rings"],
        "residual_px": best["residual_px"],
        "model": best,
        "candidates": candidates,
        "roi": (x0, y0, x1, y1),
    }


def project_middle_to_endpoint_line(point_1, point_2, point_3):
    """Project point 2 onto the infinite line through points 1 and 3."""
    direction_x = float(point_3[0]) - float(point_1[0])
    direction_y = float(point_3[1]) - float(point_1[1])
    length_squared = direction_x * direction_x + direction_y * direction_y
    if length_squared <= 1e-12:
        return None

    relative_x = float(point_2[0]) - float(point_1[0])
    relative_y = float(point_2[1]) - float(point_1[1])
    position = (
        relative_x * direction_x + relative_y * direction_y
    ) / length_squared
    projected = (
        float(point_1[0]) + position * direction_x,
        float(point_1[1]) + position * direction_y,
    )
    line_error = abs(
        direction_x * relative_y - direction_y * relative_x
    ) / math.sqrt(length_squared)
    return {
        "center": projected,
        "position": position,
        "line_error_px": line_error,
        "endpoint_distance": math.sqrt(length_squared),
    }


def evaluate_triplet(detection_1, detection_2, detection_3, centers=None):
    """Return projection metrics when the three detections are plausible."""
    if centers is None:
        point_1 = detection_1["center"]
        point_2 = detection_2["center"]
        point_3 = detection_3["center"]
    else:
        point_1 = centers["1"]
        point_2 = centers["2"]
        point_3 = centers["3"]

    projection = project_middle_to_endpoint_line(point_1, point_2, point_3)
    if projection is None:
        return None

    diameters = sorted(float(item["diameter"]) for item in (
        detection_1, detection_2, detection_3
    ))
    mean_diameter = max(1.0, diameters[1])
    if (
        projection["endpoint_distance"]
        < mean_diameter * MIN_ENDPOINT_DISTANCE_DIAMETER_RATIO
    ):
        return None
    if not MIN_MIDDLE_POSITION <= projection["position"] <= MAX_MIDDLE_POSITION:
        return None
    if diameters[2] / max(diameters[0], 1.0) > MAX_TRIPLET_DIAMETER_RATIO:
        return None

    normalised_error = projection["line_error_px"] / mean_diameter
    if normalised_error > MAX_LINE_ERROR_DIAMETER_RATIO:
        return None

    result = dict(projection)
    result["normalised_error"] = normalised_error
    result["mean_diameter"] = mean_diameter
    result["diameter_ratio"] = diameters[2] / max(diameters[0], 1.0)
    return result


class _KalmanAxis:
    """Constant-velocity Kalman filter for one image coordinate."""

    def __init__(self, value, measurement_variance=KALMAN_MEASUREMENT_VARIANCE):
        self.position = float(value)
        self.velocity = 0.0
        self.p00 = float(measurement_variance)
        self.p01 = 0.0
        self.p10 = 0.0
        self.p11 = KALMAN_INITIAL_VELOCITY_VARIANCE

    def predict(self, dt):
        dt = max(KALMAN_MIN_DT, min(KALMAN_MAX_DT, float(dt)))
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        process_noise = KALMAN_PROCESS_ACCEL_VARIANCE

        position = self.position + self.velocity * dt
        p00 = (
            self.p00
            + dt * (self.p01 + self.p10)
            + dt2 * self.p11
            + 0.25 * dt4 * process_noise
        )
        p01 = self.p01 + dt * self.p11 + 0.5 * dt3 * process_noise
        p10 = self.p10 + dt * self.p11 + 0.5 * dt3 * process_noise
        p11 = self.p11 + dt2 * process_noise

        self.position = position
        self.p00 = p00
        self.p01 = p01
        self.p10 = p10
        self.p11 = p11
        return position

    def update(self, measurement, dt, measurement_variance=None):
        self.predict(dt)
        if measurement_variance is None:
            measurement_variance = KALMAN_MEASUREMENT_VARIANCE
        if measurement_variance <= 0.0:
            raise ValueError("measurement_variance must be positive")

        innovation = float(measurement) - self.position
        predicted_p00 = self.p00
        predicted_p01 = self.p01
        predicted_p10 = self.p10
        predicted_p11 = self.p11
        innovation_variance = predicted_p00 + measurement_variance
        gain_position = predicted_p00 / innovation_variance
        gain_velocity = predicted_p10 / innovation_variance

        self.position += gain_position * innovation
        self.velocity += gain_velocity * innovation
        self.p00 = (1.0 - gain_position) * predicted_p00
        self.p01 = (1.0 - gain_position) * predicted_p01
        self.p10 = predicted_p10 - gain_velocity * predicted_p00
        self.p11 = predicted_p11 - gain_velocity * predicted_p01
        return self.position


class CenterSmoother:
    """Independent 2D constant-velocity Kalman filters for ring centres."""

    def __init__(self):
        self.filters = {}

    def update(
        self,
        label,
        point,
        dt=1.0 / DEFAULT_PROCESS_FPS,
        measurement_variance=KALMAN_MEASUREMENT_VARIANCE,
        fast_motion=False,
    ):
        label = str(label)
        point = (float(point[0]), float(point[1]))
        axes = self.filters.get(label)
        if axes is None:
            axes = (
                _KalmanAxis(point[0], measurement_variance),
                _KalmanAxis(point[1], measurement_variance),
            )
            self.filters[label] = axes
            filtered = point
        else:
            filtered = (
                axes[0].update(point[0], dt, measurement_variance),
                axes[1].update(point[1], dt, measurement_variance),
            )
            if fast_motion:
                # A camera shake is a position step, not reliable velocity.
                axes[0].velocity = 0.0
                axes[1].velocity = 0.0
        return filtered

    def predict(self, label, dt):
        label = str(label)
        axes = self.filters.get(label)
        if axes is None:
            return None
        return (axes[0].predict(dt), axes[1].predict(dt))

    def preview(self, label, dt):
        """Predict a search centre without advancing the filter twice."""
        axes = self.filters.get(str(label))
        if axes is None:
            return None
        dt = max(KALMAN_MIN_DT, min(KALMAN_MAX_DT, float(dt)))
        return tuple(axis.position + axis.velocity * dt for axis in axes)

    def reset_label(self, label):
        self.filters.pop(str(label), None)


def _ring_measurement(model):
    return {
        "center": model["center"],
        "model": model,
        "num_rings": model.get("num_rings", 1),
        "residual_px": model["residual_px"],
        "measurement_variance": RING_MEASUREMENT_VARIANCE,
    }


def build_tracking_roi(
    center, outer_radius, frame_width, frame_height, scale=TRACK_ROI_RADIUS_SCALE
):
    half = scale * outer_radius
    return (
        max(0, int(math.floor(center[0] - half))),
        max(0, int(math.floor(center[1] - half))),
        min(frame_width, int(math.ceil(center[0] + half))),
        min(frame_height, int(math.ceil(center[1] + half))),
    )


class RingTrack:
    """Track a measured ring center and draw only verified outer outlines."""

    def __init__(self, label, model, box_diameter):
        self.label = label
        self.radius = model["radius"]
        self.outer_hint = model.get("outline_radius") or max(self.radius, 0.5 * box_diameter)
        outline = model.get("outline_ellipse")
        self.display_axes = None if outline is None else outline[1]
        self.display_angle = None if outline is None else outline[2]
        self.outline_this_frame = outline is not None
        self.center = None
        self.misses = 0

    def match(self, candidates, predicted_center):
        center_gate = max(8.0, TRACK_CENTER_GATE_RADIUS * self.outer_hint)
        nearby = [
            model for model in candidates
            if math.dist(model["center"], predicted_center) <= center_gate
        ]
        if not nearby:
            return None
        concentric = [model for model in nearby if model.get("num_rings", 1) >= 2]
        if concentric:
            return max(concentric, key=lambda model: (model["num_rings"], model["radius"]))
        outlined = [
            model for model in nearby
            if model.get("outline_ellipse") is not None
            and (
                self.display_axes is None
                or abs(model["outline_radius"] - self.outer_hint)
                <= TRACK_OUTLINE_RADIUS_TOLERANCE * self.outer_hint
            )
        ]
        if outlined:
            return min(
                outlined,
                key=lambda model: abs(model["outline_radius"] - self.outer_hint),
            )
        return min(nearby, key=lambda model: abs(model["radius"] - self.radius))

    def accept(self, model):
        self.radius = model["radius"]
        outline = model.get("outline_ellipse")
        if (
            outline is not None
            and self.display_axes is not None
            and abs(model["outline_radius"] - self.outer_hint)
            > TRACK_OUTLINE_RADIUS_TOLERANCE * self.outer_hint
        ):
            outline = None
        self.outline_this_frame = outline is not None
        if outline is None:
            return
        self.outer_hint = 0.9 * self.outer_hint + 0.1 * model["outline_radius"]
        alpha = TRACK_ELLIPSE_EMA_ALPHA
        axes = outline[1]
        if self.display_axes is None:
            self.display_axes = axes
            self.display_angle = outline[2]
            return
        self.display_axes = tuple(
            (1.0 - alpha) * old + alpha * new
            for old, new in zip(self.display_axes, axes)
        )
        angle = outline[2]
        delta = (angle - self.display_angle + 90.0) % 180.0 - 90.0
        self.display_angle = (self.display_angle + alpha * delta) % 180.0

    def display_ellipse(self, center):
        if not self.outline_this_frame:
            return None
        return (center, self.display_axes, self.display_angle)


class RingTracker:
    """Fit bounded YOLO candidates, validate their layout, then update tracks."""

    def __init__(self):
        self.tracks = {label: None for label in TARGET_LABELS}
        self.smoother = CenterSmoother()
        self.pending_2 = None

    def _fit_proposal(self, frame_bgr, label, detection, index, dt, stats):
        frame_height, frame_width = frame_bgr.shape[:2]
        track = self.tracks[label]
        predicted_center = (
            (self.smoother.preview(label, dt) or track.center)
            if track is not None else None
        )
        roi = None
        search_detection = detection
        search_center_gate = None
        search_yolo = True
        if (
            track is not None
            and predicted_center is not None
            and track.misses < RING_PREDICTION_FRAMES
        ):
            displacement = math.dist(detection["center"], predicted_center)
            if displacement <= 0.85 * track.outer_hint:
                box_width, box_height = detection["box"][2:]
                midpoint = (
                    0.5 * (detection["center"][0] + predicted_center[0]),
                    0.5 * (detection["center"][1] + predicted_center[1]),
                )
                search_detection = make_detection(
                    label,
                    midpoint[0] - 0.5 * box_width,
                    midpoint[1] - 0.5 * box_height,
                    box_width,
                    box_height,
                    detection["score"],
                )
                yolo_roi = build_ring_roi(detection, frame_width, frame_height)
                stable_box = make_detection(
                    label,
                    predicted_center[0] - 0.5 * box_width,
                    predicted_center[1] - 0.5 * box_height,
                    box_width,
                    box_height,
                    detection["score"],
                )
                stable_roi = build_ring_roi(stable_box, frame_width, frame_height)
                roi = (
                    min(yolo_roi[0], stable_roi[0]),
                    min(yolo_roi[1], stable_roi[1]),
                    max(yolo_roi[2], stable_roi[2]),
                    max(yolo_roi[3], stable_roi[3]),
                )
                search_center_gate = 0.25 * max(box_width, box_height) + 0.5 * displacement
            else:
                search_yolo = False
                roi = build_tracking_roi(
                    predicted_center, track.outer_hint, frame_width, frame_height
                )
                search_detection = make_detection(
                    label,
                    predicted_center[0] - track.outer_hint,
                    predicted_center[1] - track.outer_hint,
                    2.0 * track.outer_hint,
                    2.0 * track.outer_hint,
                    0.0,
                )

        fit = fit_ring_center(
            frame_bgr,
            search_detection,
            roi_bounds=roi,
            center_gate=search_center_gate,
            radius_hint=(
                track.outer_hint
                if track is not None and track.misses <= RING_PREDICTION_FRAMES
                else None
            ),
            stats=stats,
        )
        if fit is None:
            stats.setdefault("failure", "ellipse_filter")
            return None
        model = (
            fit["model"] if track is None or track.misses >= RING_PREDICTION_FRAMES
            else track.match(fit["candidates"], predicted_center)
        )
        if model is None:
            stats["failure"] = "track_gate"
            return None
        diameter = 2.0 * (model.get("outline_radius") or 0.5 * detection["diameter"])
        quality = (
            detection["score"]
            + model["coverage"]
            + 0.8 * (model.get("num_rings", 1) >= 2)
            - model["residual_px"] / max(model["radius"], 1.0)
        )
        return {
            "label": label,
            "index": index,
            "detection": detection,
            "model": model,
            "center": model["center"],
            "diameter": diameter,
            "score": quality,
            "selected_yolo": search_yolo,
        }

    @staticmethod
    def _best_triplet(proposals):
        if any(not proposals[label] for label in TARGET_LABELS):
            return None
        best = None
        for group in product(*(proposals[label] for label in TARGET_LABELS)):
            if any(
                math.dist(left["center"], right["center"])
                < 0.75 * max(left["diameter"], right["diameter"])
                for left, right in ((group[0], group[1]), (group[1], group[2]), (group[0], group[2]))
            ):
                continue
            geometry = evaluate_triplet(*group)
            if geometry is None:
                continue
            position = geometry["position"]
            score = (
                sum(item["score"] for item in group)
                - 2.0 * geometry["normalised_error"]
                - 0.6 * abs(position - 0.5)
                - 0.4 * (geometry["diameter_ratio"] - 1.0)
            )
            if best is None or score > best[0]:
                best = (score, dict(zip(TARGET_LABELS, group)))
        return None if best is None else best[1]

    def _single_2_candidate(self, proposals):
        if proposals["1"] and proposals["3"]:
            return None, "all_labels_present_geometry_failed"
        reason = "no_valid_2_roi"
        for proposal in sorted(proposals["2"], key=lambda item: item["score"], reverse=True):
            model = proposal["model"]
            enough_evidence = (
                model.get("num_rings", 1) >= 2
                or model["coverage"] >= RING_SINGLE_MIN_COVERAGE
                and proposal["detection"]["score"] >= RING_SINGLE_MIN_YOLO_SCORE
            )
            if not enough_evidence:
                reason = "weak_single_ring"
                continue
            if not proposal["selected_yolo"]:
                reason = "track_roi_without_yolo_match"
                continue
            if any(
                math.dist(proposal["center"], other["center"])
                < 0.75 * max(proposal["diameter"], other["diameter"])
                for label in ("1", "3") for other in proposals[label]
            ):
                reason = "overlaps_endpoint"
                continue
            return proposal, None
        return None, reason

    def step(self, frame_bgr, detector, image_factory, dt, timings=None):
        observations = {}
        predictions = {}
        selected = set()
        tentative_center = None
        confirmation = "missing"
        single_rejection = None
        ring_seconds = 0.0
        ring_preprocess_seconds = 0.0
        ring_candidates_seconds = 0.0
        fit_counts = {label: 0 for label in TARGET_LABELS}
        roi_failures = {label: [] for label in TARGET_LABELS}

        started = time.monotonic()
        maix_img = frame_bgr if image_factory is None else image_factory(frame_bgr)
        conversion_seconds = time.monotonic() - started
        started = time.monotonic()
        detector_stats = {}
        candidates = detect_candidates(maix_img, detector, detector_stats)
        if any(not candidates[label] for label in TARGET_LABELS):
            recovered = recover_layout_candidates(
                candidates, detector_stats["raw_detections"]
            )
            if recovered is not None:
                candidates = recovered
        elif all(len(candidates[label]) == 1 for label in TARGET_LABELS):
            coarse_geometry = evaluate_triplet(
                *(candidates[label][0] for label in TARGET_LABELS)
            )
            reversed_endpoints = (
                candidates["1"][0]["center"][0]
                >= candidates["3"][0]["center"][0]
            )
            if coarse_geometry is None or reversed_endpoints:
                recovered = recover_layout_candidates(
                    candidates, detector_stats["raw_detections"]
                )
                if recovered is not None:
                    candidates = recovered
        yolo_seconds = time.monotonic() - started
        proposals = {label: [] for label in TARGET_LABELS}
        attempted = set()

        def fit_pass(index, labels=TARGET_LABELS):
            nonlocal ring_seconds, ring_preprocess_seconds, ring_candidates_seconds
            for label in labels:
                if len(candidates[label]) <= index or (label, index) in attempted:
                    continue
                attempted.add((label, index))
                stats = {}
                started = time.monotonic()
                proposal = self._fit_proposal(
                    frame_bgr, label, candidates[label][index], index, dt, stats
                )
                ring_seconds += time.monotonic() - started
                ring_preprocess_seconds += stats.get("preprocess_seconds", 0.0)
                ring_candidates_seconds += stats.get("candidates_seconds", 0.0)
                fit_counts[label] += stats.get("ellipse_fits", 0)
                if proposal is not None:
                    proposals[label].append(proposal)
                else:
                    roi_failures[label].append(stats.get("failure", "roi_fit_failed"))

        fit_pass(0)
        chosen = self._best_triplet(proposals)
        if chosen is None:
            if all(candidates[label] for label in TARGET_LABELS):
                fit_pass(1, [label for label in TARGET_LABELS if not proposals[label]])
                chosen = self._best_triplet(proposals)
                if chosen is None and all(proposals[label] for label in TARGET_LABELS):
                    fit_pass(1)
                    chosen = self._best_triplet(proposals)
            else:
                backup_labels = [
                    label for label in ("1", "3")
                    if self.tracks[label] is not None and not proposals[label]
                ]
                primary_2 = proposals["2"][0] if proposals["2"] else None
                if primary_2 is None or (
                    primary_2["model"].get("num_rings", 1) < 2
                    and self._single_2_candidate(proposals)[0] is None
                ):
                    backup_labels.append("2")
                fit_pass(1, backup_labels)

        if chosen is not None:
            confirmation = "triplet"
            middle = chosen["2"]
            self.pending_2 = (middle["center"], middle["diameter"], 1)
        else:
            chosen = {}
            for label in ("1", "3"):
                track = self.tracks[label]
                if track is not None:
                    nearby = [
                        item for item in proposals[label]
                        if math.dist(item["center"], track.center)
                        <= TRACK_CENTER_GATE_RADIUS * track.outer_hint
                    ]
                    if nearby:
                        chosen[label] = max(nearby, key=lambda item: item["score"])
            single_2, single_rejection = self._single_2_candidate(proposals)
            if single_2 is None:
                self.pending_2 = None
            else:
                tentative_center = single_2["center"]
                prior = self.pending_2
                stable = (
                    prior is not None
                    and math.dist(prior[0], single_2["center"])
                    <= RING_SINGLE_STABLE_CENTER_RATIO * single_2["diameter"]
                    and max(prior[1], single_2["diameter"])
                    / max(min(prior[1], single_2["diameter"]), 1.0)
                    <= MAX_TRIPLET_DIAMETER_RATIO
                )
                count = prior[2] + 1 if stable else 1
                self.pending_2 = (single_2["center"], single_2["diameter"], count)
                if count >= 2:
                    chosen["2"] = single_2
                    confirmation = "single"
                    tentative_center = None

        for label in TARGET_LABELS:
            proposal = chosen.get(label)
            track = self.tracks[label]
            if proposal is None:
                if track is not None:
                    track.misses += 1
                    predicted = self.smoother.predict(label, dt)
                    if predicted is not None and track.misses <= RING_PREDICTION_FRAMES:
                        predictions[label] = predicted
                continue

            model = proposal["model"]
            predicted_center = (
                (self.smoother.preview(label, dt) or track.center)
                if track is not None else None
            )
            if track is None or track.misses >= RING_PREDICTION_FRAMES:
                track = RingTrack(label, model, proposal["diameter"])
                self.smoother.reset_label(label)
                predicted_center = None
            else:
                track.accept(model)
            measurement = _ring_measurement(model)
            fast_motion = (
                predicted_center is not None
                and math.dist(measurement["center"], predicted_center)
                > max(3.0, TRACK_FAST_MOTION_RADIUS * track.outer_hint)
            )
            if fast_motion:
                measurement["measurement_variance"] = min(
                    measurement["measurement_variance"], TRACK_FAST_RING_VARIANCE
                )
            measurement["center"] = self.smoother.update(
                label, measurement["center"], dt, measurement["measurement_variance"],
                fast_motion=fast_motion,
            )
            measurement["ellipse"] = track.display_ellipse(measurement["center"])
            measurement["diameter"] = 2.0 * track.outer_hint
            measurement["ellipse_fits"] = fit_counts[label]
            observations[label] = measurement
            track.center = measurement["center"]
            track.misses = 0
            self.tracks[label] = track
            if proposal["selected_yolo"]:
                selected.add((label, proposal["index"]))

        if timings is not None:
            timings["convert"] = conversion_seconds
            timings["yolo"] = yolo_seconds
            timings["rings"] = ring_seconds
            timings["ring_preprocess"] = ring_preprocess_seconds
            timings["ring_candidates"] = ring_candidates_seconds
        diagnostics = {}
        group_complete = all(proposals[label] for label in TARGET_LABELS)
        for label in TARGET_LABELS:
            proposal = chosen.get(label)
            if proposal is not None:
                stage = (
                    "confirmed_triplet" if confirmation == "triplet" else
                    "confirmed_single" if label == "2" else "tracked_only"
                )
            elif not candidates[label]:
                stage = (
                    "yolo_filtered" if detector_stats["raw_by_label"][label]
                    else "yolo_missing"
                )
            elif not proposals[label]:
                stage = "roi_fit_failed"
            elif label == "2" and tentative_center is not None:
                stage = "temporal_pending"
            else:
                stage = "geometry_rejected" if group_complete else "group_incomplete"
            diagnostics[label] = {
                "stage": stage,
                "yolo_candidates": len(candidates[label]),
                "raw_yolo_candidates": detector_stats["raw_by_label"][label],
                "raw_yolo_total": detector_stats["raw_count"],
                "yolo_filtered_reasons": detector_stats["filtered_by_label"][label],
                "roi_attempts": sum((label, index) in attempted for index in range(MAX_CANDIDATES_PER_LABEL)),
                "roi_valid": len(proposals[label]),
                "roi_failures": roi_failures[label],
                "selected_candidate": None if proposal is None else proposal["index"],
                "raw_label": None if proposal is None else proposal["detection"].get("raw_label"),
                "geometry_assigned": bool(
                    proposal is not None
                    and proposal["detection"].get("geometry_assigned")
                ),
                "reason": (
                    "awaiting_stable_frame" if label == "2" and tentative_center is not None
                    else single_rejection if label == "2" and proposal is None
                    else None
                ),
                "top_box": None if not candidates[label] else candidates[label][0]["box"],
                "top_score": None if not candidates[label] else candidates[label][0]["score"],
                "best_ring_count": max(
                    (item["model"].get("num_rings", 1) for item in proposals[label]),
                    default=0,
                ),
                "best_coverage": max(
                    (item["model"]["coverage"] for item in proposals[label]),
                    default=0.0,
                ),
            }
        return {
            "observations": observations,
            "predictions": predictions,
            "detections": candidates,
            "yolo_ran": True,
            "selected_labels": selected,
            "fit_counts": fit_counts,
            "confirmation": confirmation,
            "tentative_center": tentative_center,
            "diagnostics": diagnostics,
            "yolo_raw_counts": detector_stats["raw_by_label"],
        }


class RingLocator:
    """Fit every distinct ring box, then number only a complete trio."""

    def __init__(self, roi_workers=1):
        if roi_workers not in (1, 2):
            raise ValueError("roi_workers must be 1 or 2")
        self.last_trio = None
        self.trio_misses = 0
        self.display_outlines = {}
        self.roi_workers = roi_workers
        self._roi_pool = (
            ThreadPoolExecutor(max_workers=roi_workers)
            if roi_workers > 1 else None
        )

    def close(self):
        if self._roi_pool is not None:
            self._roi_pool.shutdown(wait=True)
            self._roi_pool = None

    def _update_display_outlines(self, numbered):
        """Smooth only the drawn outer shape; keep measured centers untouched."""
        if not numbered:
            self.display_outlines.clear()
            return 0
        holds = 0
        for label, ring in numbered.items():
            model = ring["model"]
            outline = model.get("outline_ellipse")
            previous = self.display_outlines.get(label)
            radius = model.get("outline_radius")
            if (
                previous is not None
                and previous["misses"] < DISPLAY_OUTLINE_HOLD_FRAMES
                and (
                    outline is None or abs(radius - previous["radius"])
                    > TRACK_OUTLINE_RADIUS_TOLERANCE * previous["radius"]
                )
            ):
                ring["display_ellipse"] = (
                    ring["center"], previous["axes"], previous["angle"]
                )
                ring["display_held"] = True
                self.display_outlines[label] = dict(
                    previous, misses=previous["misses"] + 1
                )
                holds += 1
                continue
            if outline is None:
                self.display_outlines.pop(label, None)
                continue
            axes = outline[1]
            if previous is not None and previous["misses"] == 0:
                alpha = TRACK_ELLIPSE_EMA_ALPHA
                axes = tuple(
                    (1.0 - alpha) * old + alpha * new
                    for old, new in zip(previous["axes"], axes)
                )
            ring["display_ellipse"] = (ring["center"], axes, outline[2])
            self.display_outlines[label] = {
                "axes": axes, "angle": outline[2],
                "radius": radius, "misses": 0,
            }
        return holds

    def step(self, frame_bgr, detector, image_factory, dt, timings=None):
        started = time.monotonic()
        maix_img = frame_bgr if image_factory is None else image_factory(frame_bgr)
        conversion_seconds = time.monotonic() - started
        started = time.monotonic()
        boxes, raw_count = detect_ring_boxes(maix_img, detector)
        yolo_seconds = time.monotonic() - started

        rings = []
        failures = []
        ellipse_fits = 0
        roi_started = time.monotonic()
        roi_work_seconds = 0.0
        preprocess_seconds = 0.0
        candidates_seconds = 0.0
        recovery_attempts = 0
        recovery_hits = 0

        def fit_box(box):
            stats = {}
            started = time.monotonic()
            fit = fit_ring_center(frame_bgr, box, stats=stats)
            return box, fit, stats, time.monotonic() - started

        def accept_fit(item, source):
            nonlocal ellipse_fits, roi_work_seconds, preprocess_seconds, candidates_seconds
            box, fit, stats, fit_seconds = item
            roi_work_seconds += fit_seconds
            preprocess_seconds += stats.get("preprocess_seconds", 0.0)
            candidates_seconds += stats.get("candidates_seconds", 0.0)
            ellipse_fits += stats.get("ellipse_fits", 0)
            if fit is None:
                failures.append(stats.get("failure", "ellipse_filter"))
                return False
            model = fit["model"]
            diameter = 2.0 * (model.get("outline_radius") or 0.5 * box["diameter"])
            proposal = {
                "center": model["center"],
                "diameter": diameter,
                "model": model,
                "box": box,
                "source": source,
                "score": (
                    box["score"] + model["coverage"]
                    + 0.8 * (model.get("num_rings", 1) >= 2)
                    - model["residual_px"] / max(model["radius"], 1.0)
                ),
            }
            if any(
                math.dist(proposal["center"], prior["center"])
                < 0.35 * max(proposal["diameter"], prior["diameter"])
                for prior in rings
            ):
                return False
            rings.append(proposal)
            return True

        if self._roi_pool is not None and len(boxes) > 1:
            fitted_boxes = self._roi_pool.map(fit_box, boxes)
        else:
            fitted_boxes = map(fit_box, boxes)
        for item in fitted_boxes:
            accept_fit(item, "yolo")

        # A missing YOLO box may still contain a visible ring. Search that
        # position in this frame, using the last confirmed trio only as a seed.
        if (
            len(rings) == 2 and self.last_trio is not None
            and self.trio_misses < RING_RECOVERY_MAX_MISSES
            and len(boxes) < MAX_RING_ROIS
        ):
            matches = {}
            for ring in rings:
                nearest = min(
                    range(3),
                    key=lambda index: math.dist(
                        ring["center"], self.last_trio[index]["center"]
                    ),
                )
                prior = self.last_trio[nearest]
                if (
                    nearest in matches or math.dist(ring["center"], prior["center"])
                    > RING_RECOVERY_MATCH_DIAMETER_RATIO * prior["diameter"]
                ):
                    matches = {}
                    break
                matches[nearest] = ring
            if len(matches) == 2:
                missing = next(index for index in range(3) if index not in matches)
                shift_x = sum(
                    ring["center"][0] - self.last_trio[index]["center"][0]
                    for index, ring in matches.items()
                ) / 2.0
                shift_y = sum(
                    ring["center"][1] - self.last_trio[index]["center"][1]
                    for index, ring in matches.items()
                ) / 2.0
                prior = self.last_trio[missing]
                width = prior["box"]["box"][2]
                height = prior["box"]["box"][3]
                center_x = prior["center"][0] + shift_x
                center_y = prior["center"][1] + shift_y
                seed = make_detection(
                    "ring", center_x - width / 2.0, center_y - height / 2.0,
                    width, height, prior["box"]["score"],
                )
                recovery_attempts = 1
                recovery_hits = int(accept_fit(fit_box(seed), "recovered"))

        ring_seconds = time.monotonic() - roi_started

        rings.sort(key=lambda item: item["center"][0])
        best = None
        for group in combinations(rings, 3):
            geometry = evaluate_triplet(*group)
            if geometry is None:
                continue
            score = (
                sum(item["score"] for item in group)
                - 2.0 * geometry["normalised_error"]
                - 0.6 * abs(geometry["position"] - 0.5)
                - 0.4 * (geometry["diameter_ratio"] - 1.0)
            )
            if best is None or score > best[0]:
                best = (score, group, geometry)
        numbered = {} if best is None else dict(zip(TARGET_LABELS, best[1]))
        display_holds = self._update_display_outlines(numbered)
        if numbered:
            self.last_trio = tuple(numbered[label] for label in TARGET_LABELS)
            self.trio_misses = 0
        else:
            self.trio_misses += 1
            if self.trio_misses > RING_RECOVERY_MAX_MISSES:
                self.last_trio = None
        if timings is not None:
            timings.update({
                "convert": conversion_seconds,
                "yolo": yolo_seconds,
                "rings": ring_seconds,
                "ring_work": roi_work_seconds,
                "ring_preprocess": preprocess_seconds,
                "ring_candidates": candidates_seconds,
            })
        return {
            "rings": rings,
            "numbered": numbered,
            "geometry": None if best is None else best[2],
            "boxes": boxes,
            "raw_count": raw_count,
            "roi_failures": failures,
            "ellipse_fits": ellipse_fits,
            "roi_attempts": len(boxes) + recovery_attempts,
            "recovery_attempts": recovery_attempts,
            "recovery_hits": recovery_hits,
            "display_holds": display_holds,
        }


class FrameRateMeter:
    """Count frames only after the full processing iteration has completed."""

    def __init__(self, window_seconds=FPS_WINDOW_SECONDS, start_time=None):
        if window_seconds <= 0.0:
            raise ValueError("window_seconds must be positive")
        self.window_seconds = float(window_seconds)
        self.window_start = (
            time.monotonic() if start_time is None else float(start_time)
        )
        self.frame_count = 0
        self.fps = None

    def tick(self, now=None):
        now = time.monotonic() if now is None else float(now)
        self.frame_count += 1
        elapsed = now - self.window_start
        if elapsed >= self.window_seconds:
            self.fps = self.frame_count / max(elapsed, 1e-6)
            self.frame_count = 0
            self.window_start = now
        return self.fps


def _rounded_point(point):
    if point is None:
        return None
    return (int(round(point[0])), int(round(point[1])))


def _serialise_detection(detection, selected):
    x, y, width, height = detection["box"]
    return {
        "box": (
            int(round(x)),
            int(round(y)),
            int(round(width)),
            int(round(height)),
        ),
        "center": _rounded_point(detection["center"]),
        "score": float(detection["score"]),
        "selected": bool(selected),
        "raw_label": detection.get("raw_label", detection["label"]),
        "geometry_assigned": bool(detection.get("geometry_assigned", False)),
    }


def build_locator_result(state, frame_width, frame_height, fps):
    numbered = state["numbered"]
    geometry = state["geometry"]
    middle = numbered.get("2")
    raw_center = None if middle is None else middle["center"]
    center = None if geometry is None else geometry["center"]
    rings = []
    for item in state["rings"]:
        model = item["model"]
        rings.append({
            "center": _rounded_point(item["center"]),
            "diameter": float(item["diameter"]),
            "coverage": float(model["coverage"]),
            "num_inlier_rings": int(model.get("num_rings", 1)),
            "residual_px": float(model["residual_px"]),
            "axis_ratio": (
                min(model["ellipse"][1]) / max(model["ellipse"][1])
            ),
            "outline_source": (
                "outer" if model.get("outline_ellipse") is not None
                else "inner" if model.get("ellipse") is not None else "none"
            ),
            "box": _serialise_detection(item["box"], True)["box"],
            "source": item.get("source", "yolo"),
            "display_outline_held": bool(
                item.get("display_held", False)
            ),
        })
    numbered_centers = {
        label: _rounded_point(numbered[label]["center"])
        for label in TARGET_LABELS if label in numbered
    }
    line_angle = None
    if numbered:
        left = numbered["1"]["center"]
        right = numbered["3"]["center"]
        line_angle = math.degrees(math.atan2(right[1] - left[1], right[0] - left[0]))
    return {
        "found": bool(rings),
        "confirmed": bool(numbered),
        "confirmation": "triplet" if numbered else "rings_only" if rings else "missing",
        "mode": "line_corrected" if numbered else "rings_only" if rings else "missing",
        "ring_count": len(rings),
        "rings": rings,
        "numbered_centers": numbered_centers,
        "center": _rounded_point(center),
        "raw_center": _rounded_point(raw_center),
        "line_angle_deg": line_angle,
        "yaw_deg": None,
        "line_error_px": None if geometry is None else geometry["line_error_px"],
        "offset": (
            None if center is None else
            (int(round(center[0])) - frame_width // 2,
             int(round(center[1])) - frame_height // 2)
        ),
        "frame_size": (frame_width, frame_height),
        "raw_yolo_boxes": state["raw_count"],
        "roi_attempts": state.get("roi_attempts", len(state["boxes"])),
        "recovery_attempts": state.get("recovery_attempts", 0),
        "recovery_hits": state.get("recovery_hits", 0),
        "display_holds": state.get("display_holds", 0),
        "roi_failures": state["roi_failures"],
        "ellipse_fits": state["ellipse_fits"],
        "yolo_ran": True,
        "fps": None if fps is None else float(fps),
    }


def build_result(state, frame_width, frame_height, fps):
    if "rings" in state:
        return build_locator_result(state, frame_width, frame_height, fps)
    observations = state["observations"]
    predictions = state["predictions"]
    confirmation = state["confirmation"]
    raw_point = observations.get("2", {}).get("center")
    final_point = raw_point
    line_error = None

    if confirmation == "triplet" and all(label in observations for label in TARGET_LABELS):
        reference = {
            label: make_detection(
                label,
                observations[label]["center"][0]
                - observations[label]["diameter"] * 0.5,
                observations[label]["center"][1]
                - observations[label]["diameter"] * 0.5,
                observations[label]["diameter"],
                observations[label]["diameter"],
                1.0,
            )
            for label in TARGET_LABELS
        }
        geometry = evaluate_triplet(
            reference["1"], reference["2"], reference["3"]
        )
        if geometry is not None:
            final_point = geometry["center"]
            line_error = geometry["line_error_px"]

    if raw_point is not None:
        mode = (
            MODE_LINE_CORRECTED if line_error is not None else MODE_RAW_2_FALLBACK
        )
    elif state["tentative_center"] is not None:
        mode = MODE_TENTATIVE_2
    elif "2" in predictions:
        mode = MODE_PREDICTED_2
    else:
        mode = MODE_MISSING_2

    center = _rounded_point(final_point)
    ring_fits = {}
    for label in TARGET_LABELS:
        observation = observations.get(label)
        if observation is not None:
            source = "one_ring"
        else:
            source = "prediction" if label in predictions else "missing"
        ring_fits[label] = {
            "source": source,
            "num_inlier_rings": 0 if observation is None else observation["num_rings"],
            "residual_px": None if observation is None else observation["residual_px"],
            "ellipse_fits": state["fit_counts"][label],
            "outer_outline": observation is not None and observation["ellipse"] is not None,
            "center": (
                _rounded_point(observation["center"])
                if observation is not None
                else None
            ),
        }

    return {
        "found": raw_point is not None,
        "confirmed": raw_point is not None and confirmation in ("triplet", "single"),
        "confirmation": (
            confirmation if raw_point is not None else
            "tentative" if state["tentative_center"] is not None else
            "predicted" if "2" in predictions else "missing"
        ),
        "mode": mode,
        "center": center,
        "predicted_center": _rounded_point(predictions.get("2")),
        "tentative_center": _rounded_point(state["tentative_center"]),
        "raw_center": _rounded_point(raw_point),
        "offset": (
            None
            if center is None
            else (center[0] - frame_width // 2, center[1] - frame_height // 2)
        ),
        "line_error_px": line_error,
        "frame_size": (frame_width, frame_height),
        "detections": {
            label: [
                _serialise_detection(item, (label, index) in state["selected_labels"])
                for index, item in enumerate(state["detections"][label])
            ]
            for label in TARGET_LABELS
        },
        "ring_fits": ring_fits,
        "diagnostics": state["diagnostics"],
        "yolo_raw_counts": state["yolo_raw_counts"],
        "yolo_ran": state["yolo_ran"],
        "fps": None if fps is None else float(fps),
    }


def _require_cv2():
    if cv2 is None or np is None:
        raise RuntimeError("OpenCV (cv2) and NumPy are required for ring fitting")


def prepare_processing_frame(captured_bgr):
    """Keep the camera's full wide frame and its native coordinate system."""
    source_height, source_width = captured_bgr.shape[:2]
    if (source_width, source_height) != (CAM_WIDTH, CAM_HEIGHT):
        raise RuntimeError(
            "USB camera returned %dx%d instead of %dx%d; check its UVC mode"
            % (source_width, source_height, CAM_WIDTH, CAM_HEIGHT)
        )
    return captured_bgr


def open_usb_camera():
    """Request the camera's full 16:9 view and verify the first returned frame."""
    cam = cv2.VideoCapture(USB_CAMERA_INDEX)
    if not cam.isOpened():
        cam.release()
        raise RuntimeError("Cannot open USB camera %d" % USB_CAMERA_INDEX)
    cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*USB_CAMERA_FOURCC))
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
    cam.set(cv2.CAP_PROP_FPS, USB_CAMERA_FPS)
    cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    for _ in range(3):
        read_started = time.monotonic()
        ok, frame = cam.read()
        read_seconds = time.monotonic() - read_started
        if ok and frame is not None:
            source_height, source_width = frame.shape[:2]
            if (source_width, source_height) == (CAM_WIDTH, CAM_HEIGHT):
                print(
                    "USB camera %d: %dx%d %.1f FPS %s"
                    % (USB_CAMERA_INDEX, source_width, source_height,
                       cam.get(cv2.CAP_PROP_FPS), USB_CAMERA_FOURCC)
                )
                return cam, frame, read_seconds
    cam.release()
    raise RuntimeError("USB camera did not provide %dx%d" % (CAM_WIDTH, CAM_HEIGHT))


class LatestFrameCapture:
    """Read USB frames in one thread and retain only the newest complete frame."""

    def __init__(self, camera, first_frame, first_read_seconds=0.0):
        self.camera = camera
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._frame = first_frame
        self._timestamp = time.monotonic()
        self._sequence = 1
        self._reads = 1
        self._read_seconds = first_read_seconds
        self._error = None
        self._closed = False
        self._thread = threading.Thread(target=self._capture, daemon=True)
        self._thread.start()

    def _capture(self):
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                ok, frame = self.camera.read()
            except Exception as exc:
                with self._condition:
                    self._error = "camera exception: %s" % exc
                    self._condition.notify_all()
                return
            finished = time.monotonic()
            with self._condition:
                self._reads += 1
                self._read_seconds += finished - started
                if self._stop.is_set():
                    return
                if not ok or frame is None:
                    self._error = "camera returned no frame"
                    self._condition.notify_all()
                    return
                self._frame = frame
                self._timestamp = finished
                self._sequence += 1
                self._condition.notify_all()

    def read_latest(self, after_sequence, timeout=0.1):
        """Return (sequence, frame, age, wait, skipped), or None on timeout."""
        started = time.monotonic()
        deadline = started + timeout
        with self._condition:
            while self._sequence <= after_sequence and self._error is None and not self._stop.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return None
                self._condition.wait(remaining)
            if self._sequence > after_sequence:
                sequence = self._sequence
                frame = self._frame
                timestamp = self._timestamp
            elif self._error is not None:
                raise RuntimeError(self._error)
            else:
                return None
        now = time.monotonic()
        return (
            sequence, frame, now - timestamp, now - started,
            max(0, sequence - after_sequence - 1),
        )

    def stats(self):
        with self._condition:
            return self._reads, self._read_seconds

    def close(self):
        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._stop.set()
            self._condition.notify_all()
        self._thread.join(timeout=0.5)
        self.camera.release()
        if self._thread.is_alive():
            self._thread.join(timeout=0.5)


def _draw_solution(output, state, result):
    if "rings" in state:
        if state["numbered"]:
            cv2.line(
                output, result["numbered_centers"]["1"],
                result["numbered_centers"]["3"], TRIPLET_LINE_COLOR, 2,
            )
        labels_by_ring = {
            id(ring): label for label, ring in state["numbered"].items()
        }
        for ring in state["rings"]:
            label = labels_by_ring.get(id(ring))
            color = TARGET_COLORS[label] if label else UNNUMBERED_RING_COLOR
            ellipse = ring.get("display_ellipse")
            if ellipse is None:
                ellipse = ring["model"].get("outline_ellipse")
            if ellipse is not None:
                cv2.ellipse(output, ellipse, color, 3)
            else:
                ellipse = ring["model"].get("ellipse")
                if ellipse is not None:
                    cv2.ellipse(output, ellipse, color, 2)
            cv2.drawMarker(
                output, _rounded_point(ring["center"]),
                color, cv2.MARKER_CROSS, 20, 2,
            )
            if label:
                cv2.putText(
                    output, label, (int(ring["center"][0]) + 10,
                                    int(ring["center"][1]) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2,
                )
        if state["numbered"]:
            cv2.drawMarker(
                output, result["center"], TARGET_COLORS["2"],
                cv2.MARKER_CROSS, 28, 2,
            )
        lines = ["PROCESS FPS:%s" % (
            "--" if result["fps"] is None else "%.1f" % result["fps"]
        ), "RINGS:%d" % result["ring_count"]]
        if result["center"] is not None:
            lines.append("2:(%d,%d)" % result["center"])
            lines.append("LINE:%.1f deg" % result["line_angle_deg"])
        for index, line in enumerate(lines):
            cv2.putText(
                output, line, (10, 23 * (index + 1)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2,
            )
        return
    observations = state["observations"]
    if all(label in observations for label in TARGET_LABELS):
        cv2.line(
            output,
            _rounded_point(observations["1"]["center"]),
            _rounded_point(observations["3"]["center"]),
            (255, 255, 255),
            2,
        )
    for label in TARGET_LABELS:
        color = TARGET_COLORS[label]
        observation = observations.get(label)
        if observation is not None:
            if observation["ellipse"] is not None:
                cv2.ellipse(output, observation["ellipse"], color, 2)
            point = (
                result["center"]
                if label == "2"
                else _rounded_point(observation["center"])
            )
            cv2.drawMarker(output, point, color, cv2.MARKER_CROSS, 24, 2)
        elif label == "2" and result["tentative_center"] is not None:
            pale = tuple(min(255, int(90 + channel * 0.4)) for channel in color)
            cv2.drawMarker(
                output, result["tentative_center"], pale, cv2.MARKER_CROSS, 20, 1
            )
        elif label in state["predictions"]:
            pale = tuple(min(255, int(90 + channel * 0.4)) for channel in color)
            cv2.drawMarker(
                output,
                _rounded_point(state["predictions"][label]),
                pale,
                cv2.MARKER_CROSS,
                20,
                1,
            )

    compact = output.shape[1] <= 400
    x = 5 if compact else 10
    font_scale = 0.40 if compact else 0.55
    thickness = 1 if compact else 2
    line_height = 17 if compact else 23
    fps_text = "--" if result["fps"] is None else "%.1f" % result["fps"]
    lines = ["PROCESS FPS:%s" % fps_text]
    if result["center"] is not None:
        lines.append("2:(%d,%d)" % result["center"])
    elif result["tentative_center"] is not None:
        lines.append("2:T(%d,%d)" % result["tentative_center"])
    elif result["predicted_center"] is not None:
        lines.append("2:P(%d,%d)" % result["predicted_center"])
    else:
        lines.append("2:--")

    for index, text in enumerate(lines):
        cv2.putText(
            output,
            text,
            (x, line_height * (index + 1)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 0),
            thickness,
        )


def process_frame(
    frame_bgr,
    detector,
    tracker,
    fps,
    render,
    dt=1.0 / DEFAULT_PROCESS_FPS,
    image_factory=None,
    timings=None,
):
    """Detect and fit all current rings, then return output plus result."""
    started = time.monotonic()
    state = tracker.step(frame_bgr, detector, image_factory, dt, timings)
    frame_height, frame_width = frame_bgr.shape[:2]
    result = build_result(state, frame_width, frame_height, fps)

    output = None
    if render:
        _require_cv2()
        output = frame_bgr
        _draw_solution(output, state, result)
    if timings is not None:
        timings["post"] = time.monotonic() - started - sum(
            timings[name] for name in ("convert", "yolo", "rings")
        )
    return output, result


def format_ring_diagnosis(result, frame_count):
    if "rings" in result:
        outline_counts = {
            source: sum(ring["outline_source"] == source for ring in result["rings"])
            for source in ("outer", "inner")
        }
        return (
            "ring diag frame=%d raw_boxes=%d roi=%d valid=%d status=%s "
            "outlines=outer:%d,inner:%d held=%d recovery=%d/%d fail=%s"
        ) % (
            frame_count, result["raw_yolo_boxes"], result["roi_attempts"],
            result["ring_count"], result["confirmation"],
            outline_counts["outer"], outline_counts["inner"],
            result.get("display_holds", 0),
            result.get("recovery_hits", 0), result.get("recovery_attempts", 0),
            ",".join(result["roi_failures"]) or "none",
        )
    parts = []
    for label in TARGET_LABELS:
        item = result["diagnostics"][label]
        details = []
        if item["top_box"] is not None:
            x, y, width, height = item["top_box"]
            details.append("box=%d/%d/%d/%d" % (x, y, width, height))
            details.append("score=%.2f" % item["top_score"])
        if item["stage"] in ("yolo_missing", "yolo_filtered"):
            details.append("raw=%d/%d" % (
                item["raw_yolo_candidates"], item["raw_yolo_total"]
            ))
            if item["yolo_filtered_reasons"]:
                details.append("filtered=" + ",".join(item["yolo_filtered_reasons"]))
        if item["roi_valid"]:
            details.append("rings=%d" % item["best_ring_count"])
            details.append("cov=%.2f" % item["best_coverage"])
        if item["geometry_assigned"]:
            details.append("raw_class=%s->%s" % (item["raw_label"], label))
        if item["roi_failures"]:
            details.append("fail=" + ",".join(item["roi_failures"]))
        if item["reason"]:
            details.append("reason=" + item["reason"])
        parts.append(
            "%s:%s(y=%d,roi=%d,valid=%d%s)" % (
                label, item["stage"], item["yolo_candidates"],
                item["roi_attempts"], item["roi_valid"],
                "," + ",".join(details) if details else "",
            )
        )
    raw_labels = ",".join(
        "%s:%d" % (label, result["yolo_raw_counts"][label])
        for label in TARGET_LABELS
    )
    return "ring diag frame=%d %s raw_labels=%s" % (
        frame_count, " ".join(parts), raw_labels
    )


def main():
    _require_cv2()
    _validate_config()
    _validate_model_bundle()

    from maix import app, display, image, nn

    detector = nn.YOLOv8(model=YOLO_MODEL, dual_buff=YOLO_DUAL_BUFFER)

    cam, first_frame, first_read_seconds = open_usb_camera()
    disp = display.Display()
    capture = LatestFrameCapture(cam, first_frame, first_read_seconds)
    tracker = RingLocator(roi_workers=RING_ROI_WORKERS)
    print("Ring ROI workers: %d" % RING_ROI_WORKERS)
    frame_count = 0
    last_sequence = 0
    skipped_total = 0
    frame_age_total = 0.0
    frame_age_max = 0.0
    previous_capture_reads, previous_capture_seconds = capture.stats()
    last_tick = time.monotonic()
    fps_meter = FrameRateMeter(start_time=last_tick)
    timing_totals = {
        name: 0.0
        for name in ("wait", "resize", "convert", "yolo", "rings", "post", "display")
    }
    ring_detail_totals = {
        "ring_work": 0.0, "ring_preprocess": 0.0, "ring_candidates": 0.0,
    }
    yolo_calls = 0
    box_total = 0
    roi_total = 0
    recovery_attempt_total = 0
    recovery_hit_total = 0
    display_hold_total = 0
    previous_numbered_centers = None
    center_step_max = {label: 0.0 for label in TARGET_LABELS}
    ring_total = 0
    triplet_total = 0
    fit_total = 0
    failure_totals = {}
    last_diagnostic = None
    last_diagnostic_print = 0.0

    def make_maix_image(frame_bgr):
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        return image.cv2image(frame_rgb, bgr=False, copy=False)

    try:
        while not app.need_exit():
            try:
                packet = capture.read_latest(last_sequence)
            except RuntimeError as exc:
                print("Failed to read a frame from the USB camera: %s" % exc)
                break
            if packet is None:
                continue
            last_sequence, frame_bgr, frame_age, wait_seconds, skipped = packet
            skipped_total += skipped
            frame_age_total += frame_age
            frame_age_max = max(frame_age_max, frame_age)

            if frame_count == 0:
                source_height, source_width = frame_bgr.shape[:2]
                print(
                    "USB frame: %dx%d (native processing)"
                    % (source_width, source_height)
                )
            resize_started = time.monotonic()
            frame_bgr = prepare_processing_frame(frame_bgr)
            resize_seconds = time.monotonic() - resize_started

            now = time.monotonic()
            elapsed = max(1e-6, now - last_tick)
            last_tick = now

            render = frame_count % DISPLAY_INTERVAL == 0
            timings = {}
            debug_frame, result = process_frame(
                frame_bgr,
                detector,
                tracker,
                fps_meter.fps,
                render,
                elapsed,
                image_factory=make_maix_image,
                timings=timings,
            )
            display_started = time.monotonic()
            if render and debug_frame is not None:
                disp.show(image.cv2image(debug_frame, bgr=True, copy=False))
            display_done = time.monotonic()

            frame_count += 1
            result["fps"] = fps_meter.tick(time.monotonic())
            timings["wait"] = wait_seconds
            timings["resize"] = resize_seconds
            timings["display"] = display_done - display_started
            yolo_calls += int(result["yolo_ran"])
            box_total += result["raw_yolo_boxes"]
            roi_total += result["roi_attempts"]
            recovery_attempt_total += result.get("recovery_attempts", 0)
            recovery_hit_total += result.get("recovery_hits", 0)
            display_hold_total += result.get("display_holds", 0)
            ring_total += result["ring_count"]
            triplet_total += result["confirmed"]
            fit_total += result["ellipse_fits"]
            if result["confirmed"]:
                centers = result["numbered_centers"]
                if previous_numbered_centers is not None:
                    for label in TARGET_LABELS:
                        center_step_max[label] = max(
                            center_step_max[label],
                            math.dist(centers[label], previous_numbered_centers[label]),
                        )
                previous_numbered_centers = centers
            else:
                previous_numbered_centers = None
            for reason in result["roi_failures"]:
                failure_totals[reason] = failure_totals.get(reason, 0) + 1
            for name in timing_totals:
                timing_totals[name] += timings[name]
            for name in ring_detail_totals:
                ring_detail_totals[name] += timings[name]

            signature = (
                result["confirmation"], result["ring_count"],
                tuple(ring["outline_source"] for ring in result["rings"]),
            )
            log_time = time.monotonic()
            if (
                signature != last_diagnostic
                and log_time - last_diagnostic_print >= DIAG_PRINT_MIN_INTERVAL_SECONDS
            ):
                print(format_ring_diagnosis(result, frame_count))
                last_diagnostic = signature
                last_diagnostic_print = log_time

            if frame_count % DEBUG_PRINT_INTERVAL == 0:
                print(
                    "frame=%d mode=%s rings=%s axis_ratios=%s numbered=%s center=%s "
                    "line_angle_deg=%s PROCESS FPS=%s"
                    % (
                        frame_count, result["mode"],
                        [ring["center"] for ring in result["rings"]],
                        [round(ring["axis_ratio"], 2) for ring in result["rings"]],
                        result["numbered_centers"], result["center"],
                        result["line_angle_deg"], result["fps"],
                    )
                )
                print(
                    "stage ms (YOLO calls=%d): " % yolo_calls
                    + " ".join(
                        "%s=%.1f" % (name, timing_totals[name] * 1000.0 / DEBUG_PRINT_INTERVAL)
                        for name in timing_totals
                    )
                )
                print(
                    "rings/100: raw_boxes=%d roi=%d valid=%d triplet_frames=%d "
                    "ellipse_fits=%d recovery=%d/%d display_holds=%d"
                    % (
                        box_total, roi_total, ring_total, triplet_total,
                        fit_total, recovery_hit_total, recovery_attempt_total,
                        display_hold_total,
                    )
                )
                print(
                    "center_step_max/100: " + " ".join(
                        "%s=%.1fpx" % (label, center_step_max[label])
                        for label in TARGET_LABELS
                    )
                )
                capture_reads, capture_seconds = capture.stats()
                completed_reads = capture_reads - previous_capture_reads
                print(
                    "capture/100: reads=%d read_ms=%.1f wait_ms=%.1f "
                    "skipped=%d frame_age_ms=%.1f max_age_ms=%.1f"
                    % (
                        completed_reads,
                        1000.0 * (capture_seconds - previous_capture_seconds)
                        / max(completed_reads, 1),
                        1000.0 * timing_totals["wait"] / DEBUG_PRINT_INTERVAL,
                        skipped_total,
                        1000.0 * frame_age_total / DEBUG_PRINT_INTERVAL,
                        1000.0 * frame_age_max,
                    )
                )
                previous_capture_reads = capture_reads
                previous_capture_seconds = capture_seconds
                print(
                    "ring work ms (sum across ROI workers): "
                    + " ".join(
                        "%s=%.1f" % (name, ring_detail_totals[name] * 1000.0 / DEBUG_PRINT_INTERVAL)
                        for name in ring_detail_totals
                    )
                )
                print(
                    "ROI failures/100: "
                    + (
                        ",".join(
                            "%s:%d" % (reason, count)
                            for reason, count in sorted(failure_totals.items())
                        ) or "none"
                    )
                )
                for name in timing_totals:
                    timing_totals[name] = 0.0
                for name in ring_detail_totals:
                    ring_detail_totals[name] = 0.0
                box_total = roi_total = ring_total = triplet_total = fit_total = 0
                recovery_attempt_total = recovery_hit_total = 0
                display_hold_total = 0
                center_step_max = {label: 0.0 for label in TARGET_LABELS}
                skipped_total = 0
                frame_age_total = 0.0
                frame_age_max = 0.0
                failure_totals.clear()
                yolo_calls = 0
    finally:
        try:
            tracker.close()
        finally:
            capture.close()


if __name__ == "__main__":
    main()
