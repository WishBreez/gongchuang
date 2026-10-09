"""Triggered white-turntable localisation for MaixCAM2.

The controller owns the alignment target and vehicle motion. This module only
performs one fresh measurement when requested::

    detector.request_measurement()
    event = detector.update(frame_bgr)

``event`` is ``None`` until the measurement finishes, then it is emitted once
as ``{"disk": (x, y)}`` or ``{"disk": None}``. A following request starts a
new measurement from new camera frames; an old centre is never returned as a
new result. In the material stage, the three ROIs are classified continuously
and a new ``{"materials": ...}`` snapshot is emitted whenever the stable
colour arrangement changes.

The standalone app uses the external USB camera. The first short press starts
disk alignment, the second enters the fixed material-ROI stage, and a long
press exits.
"""

from collections import Counter, deque
import math
import time

import cv2
import numpy as np


# ----------------------------- Camera/output -----------------------------
CAM_WIDTH = 640
CAM_HEIGHT = 480
USB_CAMERA_INDEX = 0
USB_CAMERA_FOURCC = "MJPG"
USB_CAMERA_FPS = 30
DISPLAY_INTERVAL = 3  # Recognition runs every frame; display updates every N frames.
PERF_STATS_ENABLED = False
PERF_REPORT_FRAMES = 1000

APP_STAGE_WAITING = "WAITING"
APP_STAGE_ALIGNING = "ALIGNING"
APP_STAGE_MATERIAL = "MATERIAL"

# Fixed 640x480 material regions after the vehicle reaches the workstation.
# Format: material number -> (x, y, width, height).
MATERIAL_ROIS = {
    1: (25, 0, 220, 190),
    2: (395, 0, 220, 190),
    3: (225, 285, 190, 195),
}
MATERIAL_ROI_COLOURS = {
    1: (0, 255, 255),    # yellow (BGR)
    2: (255, 0, 0),      # blue (BGR)
    3: (147, 20, 255),   # deep pink (BGR; RGB 255, 20, 147)
}
MATERIAL_ROI_THICKNESS = 2

# -------------------------- Material recognition -------------------------
MATERIAL_HISTORY_FRAMES = 5
MATERIAL_MIN_VOTES = 3
MATERIAL_SNAPSHOT_CONFIRM_FRAMES = 2
MATERIAL_MIN_CONFIDENCE = 0.60
MATERIAL_MIN_OBJECT_AREA = 600.0
MATERIAL_MAX_OBJECT_AREA_RATIO = 0.65
MATERIAL_MORPH_KERNEL_SIZE = 7
MATERIAL_CORE_ERODE_SIZE = 5

MATERIAL_WHITE_S_MAX = 35
MATERIAL_WHITE_V_MIN = 100
MATERIAL_WHITE_MIN_PIXELS = 500
MATERIAL_GAIN_MIN = 0.75
MATERIAL_GAIN_MAX = 1.33

MATERIAL_COLOUR_S_MIN = 22
MATERIAL_COLOUR_V_MIN = 25
MATERIAL_BLACK_V_MAX = 72
MATERIAL_BLACK_CHANNEL_SPREAD_MAX = 55
MATERIAL_BLACK_MIN_SOLIDITY = 0.60
MATERIAL_BLACK_MIN_FILL_RATIO = 0.25
MATERIAL_SPECULAR_V_MIN = 238
MATERIAL_SPECULAR_S_MAX = 38
MATERIAL_RED_HIGH_H_MIN = 160

MATERIAL_BLUE_REFERENCE_BGR = (185, 85, 25)
MATERIAL_LIGHT_BLUE_REFERENCE_BGR = (235, 190, 105)
MATERIAL_BLUE_LAB_MARGIN = 8.0
MATERIAL_BLUE_CHANNEL_MARGIN = 1
MATERIAL_LIGHT_BLUE_S_MAX = 170
MATERIAL_BLUE_S_MIN = 190
MERGE_LIGHT_BLUE_WITH_BLUE = True

# -------------------------- Measurement control --------------------------
STATE_IDLE = "IDLE"
STATE_ACQUIRE = "ACQUIRE"
STATE_VERIFY = "VERIFY"
STATE_REPORTED = "REPORTED"

MEASUREMENT_TIMEOUT_SECONDS = 0.50
CONFIRM_FRAMES = 3
MAX_CONFIRM_CENTER_SHIFT_RATIO = 0.035
MAX_CONFIRM_SIZE_CHANGE_RATIO = 0.055

# ----------------------------- Search geometry ---------------------------
COARSE_WIDTH = 320
# Optional full-resolution (x, y, width, height). None searches the full
# downscaled frame. Set this after final camera/workstation calibration.
STATION_ROI = None
PREVIOUS_ROI_RADIUS_SCALE = 1.45

MIN_DISK_RADIUS_RATIO = 0.22
MAX_DISK_RADIUS_RATIO = 0.78
MIN_COARSE_AXIS_RATIO = 0.70
MIN_FINAL_AXIS_RATIO = 0.82
MAX_COARSE_CANDIDATES = 4

CANNY_LOW = 28
CANNY_HIGH = 90
MIN_COARSE_CONTOUR_POINTS = 28
MIN_COARSE_ARC_COVERAGE = 0.24
COARSE_RANSAC_ITERATIONS = 36
COARSE_RANSAC_RESIDUAL_PX = 2.2
COARSE_EDGE_POINT_LIMIT = 520
RADIAL_FALLBACK_BINS = 96
RADIAL_FALLBACK_MIN_RADIUS_RATIO = 0.36
RADIAL_FALLBACK_GRADIENT = 6.0
RADIAL_FALLBACK_RANSAC_ITERATIONS = 96

# ---------------------------- Rim refinement -----------------------------
BOUNDARY_BINS = 96
MIN_BOUNDARY_GRADIENT = 7.0
MIN_BOUNDARY_ARC_BINS = 3
MIN_BOUNDARY_COVERAGE = 0.46
BOUNDARY_RESIDUAL_PX = 3.2
MAX_BOUNDARY_MEDIAN_RESIDUAL_PX = 2.2
MAX_BOUNDARY_P90_RESIDUAL_PX = 4.0
BOUNDARY_RANSAC_ITERATIONS = 32
ELLIPSE_MIN_IMPROVEMENT_PX = 0.35

DRAW_COLOUR = (0, 255, 0)

_BOUNDARY_ANGLES = np.linspace(
    0.0, 2.0 * math.pi, BOUNDARY_BINS, endpoint=False, dtype=np.float32
)
_BOUNDARY_COSINE = np.cos(_BOUNDARY_ANGLES)
_BOUNDARY_SINE = np.sin(_BOUNDARY_ANGLES)
_BOUNDARY_BIN_INDICES = np.arange(BOUNDARY_BINS, dtype=np.int32)
_INSIDE_PROFILE_OFFSETS = np.asarray((-3, -2, -1), dtype=np.int32)
_OUTSIDE_PROFILE_OFFSETS = np.asarray((1, 2, 3), dtype=np.int32)
_VISIBLE_BOUNDARY_ANGLES = np.linspace(
    0.0, 2.0 * math.pi, BOUNDARY_BINS, endpoint=False, dtype=np.float64
)
_VISIBLE_BOUNDARY_COSINE = np.cos(_VISIBLE_BOUNDARY_ANGLES)
_VISIBLE_BOUNDARY_SINE = np.sin(_VISIBLE_BOUNDARY_ANGLES)
_RADIAL_ANGLES = np.linspace(
    0.0, 2.0 * math.pi, RADIAL_FALLBACK_BINS,
    endpoint=False, dtype=np.float32,
)
_RADIAL_COSINE = np.cos(_RADIAL_ANGLES)
_RADIAL_SINE = np.sin(_RADIAL_ANGLES)

_BRIGHTNESS_ANGLES = np.linspace(
    0.0, 2.0 * math.pi, 24, endpoint=False, dtype=np.float64
)
_BRIGHTNESS_COSINE = np.cos(_BRIGHTNESS_ANGLES)
_BRIGHTNESS_SINE = np.sin(_BRIGHTNESS_ANGLES)
_BRIGHTNESS_RADIAL_SCALES = (0.30, 0.58, 0.78)


def validate_config():
    if not 0 < MIN_DISK_RADIUS_RATIO < MAX_DISK_RADIUS_RATIO:
        raise ValueError("invalid disk radius ratios")
    if not 0 < MIN_FINAL_AXIS_RATIO <= 1:
        raise ValueError("invalid final ellipse axis ratio")
    if CONFIRM_FRAMES < 1:
        raise ValueError("CONFIRM_FRAMES must be positive")
    if MEASUREMENT_TIMEOUT_SECONDS <= 0:
        raise ValueError("MEASUREMENT_TIMEOUT_SECONDS must be positive")
    if BOUNDARY_BINS < 24:
        raise ValueError("BOUNDARY_BINS is too small")
    if DISPLAY_INTERVAL < 1:
        raise ValueError("DISPLAY_INTERVAL must be at least 1")
    if PERF_REPORT_FRAMES < 1:
        raise ValueError("PERF_REPORT_FRAMES must be positive")
    if MATERIAL_HISTORY_FRAMES < 1:
        raise ValueError("MATERIAL_HISTORY_FRAMES must be positive")
    if not 1 <= MATERIAL_MIN_VOTES <= MATERIAL_HISTORY_FRAMES:
        raise ValueError("invalid material vote count")
    if MATERIAL_SNAPSHOT_CONFIRM_FRAMES < 1:
        raise ValueError("material snapshot confirmation must be positive")
    if not 0.0 < MATERIAL_MIN_CONFIDENCE <= 1.0:
        raise ValueError("invalid material confidence")
    if MATERIAL_MORPH_KERNEL_SIZE < 3 or MATERIAL_MORPH_KERNEL_SIZE % 2 == 0:
        raise ValueError("material morphology kernel must be odd and >= 3")
    if MATERIAL_CORE_ERODE_SIZE < 1 or MATERIAL_CORE_ERODE_SIZE % 2 == 0:
        raise ValueError("material erosion kernel must be odd and positive")
    if set(MATERIAL_ROIS) != {1, 2, 3}:
        raise ValueError("material ROI ids must be exactly 1, 2, and 3")
    for _, (x, y, width, height) in MATERIAL_ROIS.items():
        if width <= 0 or height <= 0:
            raise ValueError("material ROI dimensions must be positive")
        if x < 0 or y < 0 or x + width > CAM_WIDTH or y + height > CAM_HEIGHT:
            raise ValueError("material ROI must fit inside the camera frame")


class _PerformanceStats:
    """Low-overhead aggregate timing for on-device performance checks."""

    def __init__(self, report_frames):
        self.report_frames = int(report_frames)
        self.frame_count = 0
        self.phase_counts = {"idle": 0, "active": 0}
        self.samples = {}
        self.counters = {}

    def add_ms(self, name, started_ns):
        elapsed_ms = (time.perf_counter_ns() - started_ns) / 1_000_000.0
        self.samples.setdefault(name, []).append(elapsed_ms)

    def add_value(self, name, value):
        self.samples.setdefault(name, []).append(float(value))

    def increment(self, name, amount=1):
        self.counters[name] = self.counters.get(name, 0) + amount

    def finish_frame(self, active):
        self.frame_count += 1
        phase = "active" if active else "idle"
        self.phase_counts[phase] += 1
        if self.frame_count < self.report_frames:
            return

        timing_parts = []
        for name in sorted(self.samples):
            values = np.asarray(self.samples[name], dtype=np.float64)
            if len(values) == 0:
                continue
            timing_parts.append(
                "%s=%.2f/%.2fms" % (
                    name,
                    float(np.mean(values)),
                    float(np.percentile(values, 95)),
                )
            )
        counter_parts = [
            "%s=%d" % (name, self.counters[name])
            for name in sorted(self.counters)
        ]
        print(
            "PERF %d frames idle=%d active=%d avg/p95 %s counts %s"
            % (
                self.frame_count,
                self.phase_counts["idle"],
                self.phase_counts["active"],
                " ".join(timing_parts),
                " ".join(counter_parts),
            )
        )
        self.frame_count = 0
        self.phase_counts = {"idle": 0, "active": 0}
        self.samples.clear()
        self.counters.clear()


def _circle_model(cx, cy, radius):
    return {
        "kind": "circle",
        "center": (float(cx), float(cy)),
        "axes": (float(radius), float(radius)),
        "angle": 0.0,
    }


def _ellipse_model(center, axes, angle):
    return {
        "kind": "ellipse",
        "center": (float(center[0]), float(center[1])),
        "axes": (float(axes[0]), float(axes[1])),
        "angle": float(angle),
    }


def _model_radius(model):
    return 0.5 * (model["axes"][0] + model["axes"][1])


def _circle_from_three(points):
    (x1, y1), (x2, y2), (x3, y3) = points
    determinant = 2.0 * (
        x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2)
    )
    if abs(determinant) < 8.0:
        return None
    q1 = x1 * x1 + y1 * y1
    q2 = x2 * x2 + y2 * y2
    q3 = x3 * x3 + y3 * y3
    cx = (
        q1 * (y2 - y3) + q2 * (y3 - y1) + q3 * (y1 - y2)
    ) / determinant
    cy = (
        q1 * (x3 - x2) + q2 * (x1 - x3) + q3 * (x2 - x1)
    ) / determinant
    radius = math.hypot(x1 - cx, y1 - cy)
    if not np.isfinite(cx + cy + radius):
        return None
    return float(cx), float(cy), float(radius)


def _least_squares_circle(points):
    if len(points) < 3:
        return None
    points = np.asarray(points, dtype=np.float64)
    design = np.column_stack(
        (points[:, 0], points[:, 1], np.ones(len(points)))
    )
    target = -(points[:, 0] ** 2 + points[:, 1] ** 2)
    try:
        d, e, f = np.linalg.lstsq(design, target, rcond=None)[0]
    except np.linalg.LinAlgError:
        return None
    cx, cy = -0.5 * d, -0.5 * e
    radius_squared = cx * cx + cy * cy - f
    if radius_squared <= 0:
        return None
    return float(cx), float(cy), float(math.sqrt(radius_squared))


def _rotate_to_model(points, model):
    points = np.asarray(points, dtype=np.float32)
    dx = points[:, 0] - model["center"][0]
    dy = points[:, 1] - model["center"][1]
    angle = math.radians(model["angle"])
    cosine, sine = math.cos(angle), math.sin(angle)
    return cosine * dx + sine * dy, -sine * dx + cosine * dy


def _model_residuals(points, model):
    if len(points) == 0:
        return np.empty(0, dtype=np.float32)
    local_x, local_y = _rotate_to_model(points, model)
    axis_x = max(model["axes"][0], 1.0)
    axis_y = max(model["axes"][1], 1.0)
    normalized_radius = np.sqrt(
        (local_x / axis_x) ** 2 + (local_y / axis_y) ** 2
    )
    return np.abs(normalized_radius - 1.0) * _model_radius(model)


def _angle_bins(points, model, bin_count):
    local_x, local_y = _rotate_to_model(points, model)
    angles = np.arctan2(
        local_y / max(model["axes"][1], 1.0),
        local_x / max(model["axes"][0], 1.0),
    )
    return np.floor((angles + math.pi) * bin_count / (2.0 * math.pi)).astype(
        np.int32
    ) % bin_count


def _arc_coverage(points, model, bin_count=48):
    if len(points) == 0:
        return 0.0
    return len(np.unique(_angle_bins(points, model, bin_count))) / bin_count


def _visible_bin_count(model, image_shape, bin_count):
    height, width = image_shape[:2]
    if bin_count == BOUNDARY_BINS:
        cosine = _VISIBLE_BOUNDARY_COSINE
        sine = _VISIBLE_BOUNDARY_SINE
    else:
        angles = np.linspace(0.0, 2.0 * math.pi, bin_count, endpoint=False)
        cosine = np.cos(angles)
        sine = np.sin(angles)
    angle = math.radians(model["angle"])
    rotate_c, rotate_s = math.cos(angle), math.sin(angle)
    local_x = model["axes"][0] * cosine
    local_y = model["axes"][1] * sine
    xs = model["center"][0] + rotate_c * local_x - rotate_s * local_y
    ys = model["center"][1] + rotate_s * local_x + rotate_c * local_y
    visible = (xs >= 1) & (xs < width - 1) & (ys >= 1) & (ys < height - 1)
    return max(1, int(np.count_nonzero(visible)))


def _fit_ellipse(points):
    if len(points) < 5:
        return None
    contour = np.asarray(points, np.float32).reshape(-1, 1, 2)
    try:
        center, diameters, angle = cv2.fitEllipseAMS(contour)
    except cv2.error:
        return None
    axes = (0.5 * diameters[0], 0.5 * diameters[1])
    if min(axes) <= 1.0 or not np.isfinite(sum(center) + sum(axes) + angle):
        return None
    return _ellipse_model(center, axes, angle)


def _candidate_geometry_ok(model, image_shape, axis_ratio):
    height, width = image_shape[:2]
    short_side = min(height, width)
    radius = _model_radius(model)
    if not MIN_DISK_RADIUS_RATIO * short_side <= radius <= MAX_DISK_RADIUS_RATIO * short_side:
        return False
    if min(model["axes"]) / max(model["axes"]) < axis_ratio:
        return False
    cx, cy = model["center"]
    return 0 <= cx < width and 0 <= cy < height


def _brightness_score(gray, model):
    """Score a bright interior without allocating a full-frame mask."""
    height, width = gray.shape
    angle = math.radians(model["angle"])
    rotate_c, rotate_s = math.cos(angle), math.sin(angle)
    sample_x = [float(model["center"][0])]
    sample_y = [float(model["center"][1])]
    for radius_scale in _BRIGHTNESS_RADIAL_SCALES:
        local_x = model["axes"][0] * radius_scale * _BRIGHTNESS_COSINE
        local_y = model["axes"][1] * radius_scale * _BRIGHTNESS_SINE
        sample_x.extend(
            model["center"][0] + rotate_c * local_x - rotate_s * local_y
        )
        sample_y.extend(
            model["center"][1] + rotate_s * local_x + rotate_c * local_y
        )
    xs = np.rint(np.asarray(sample_x)).astype(np.int32)
    ys = np.rint(np.asarray(sample_y)).astype(np.int32)
    valid = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
    if not np.any(valid):
        return 0.0
    samples = gray[ys[valid], xs[valid]]
    return float(np.percentile(samples, 65)) / 255.0


def _clip_roi(roi, width, height):
    if roi is None:
        return 0, 0, width, height
    x, y, roi_width, roi_height = roi
    x0 = max(0, min(width - 1, int(round(x))))
    y0 = max(0, min(height - 1, int(round(y))))
    x1 = max(x0 + 1, min(width, int(round(x + roi_width))))
    y1 = max(y0 + 1, min(height, int(round(y + roi_height))))
    return x0, y0, x1, y1


def _normalise_material_white(roi_bgr):
    """Use the white disk as a bounded per-frame colour-balance reference."""
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    white = (
        (hsv[:, :, 1] <= MATERIAL_WHITE_S_MAX)
        & (hsv[:, :, 2] >= MATERIAL_WHITE_V_MIN)
    )
    if int(np.count_nonzero(white)) < MATERIAL_WHITE_MIN_PIXELS:
        return roi_bgr

    reference = np.median(roi_bgr[white], axis=0).astype(np.float32)
    if np.any(reference < 1.0):
        return roi_bgr
    neutral = float(np.mean(reference))
    gains = np.clip(
        neutral / reference, MATERIAL_GAIN_MIN, MATERIAL_GAIN_MAX
    )
    corrected = roi_bgr.astype(np.float32) * gains.reshape(1, 1, 3)
    return np.clip(corrected, 0, 255).astype(np.uint8)


def _clean_material_mask(mask):
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (MATERIAL_MORPH_KERNEL_SIZE, MATERIAL_MORPH_KERNEL_SIZE),
    )
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    return cv2.morphologyEx(
        cleaned, cv2.MORPH_CLOSE, kernel, iterations=2
    )


def _largest_material_contour(mask, require_black_shape=False):
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    roi_area = float(mask.shape[0] * mask.shape[1])
    maximum_area = roi_area * MATERIAL_MAX_OBJECT_AREA_RATIO
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        area = float(cv2.contourArea(contour))
        if area < MATERIAL_MIN_OBJECT_AREA or area > maximum_area:
            continue
        if require_black_shape:
            hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
            x, y, width, height = cv2.boundingRect(contour)
            box_area = float(width * height)
            solidity = area / hull_area if hull_area > 0.0 else 0.0
            fill_ratio = area / box_area if box_area > 0.0 else 0.0
            if (
                solidity < MATERIAL_BLACK_MIN_SOLIDITY
                or fill_ratio < MATERIAL_BLACK_MIN_FILL_RATIO
            ):
                continue
        return contour, area
    return None, 0.0


def _material_blue_family(bgr_median):
    median_pixel = np.asarray([[np.clip(
        np.rint(bgr_median), 0, 255
    )]], dtype=np.uint8)
    saturation = int(cv2.cvtColor(
        median_pixel, cv2.COLOR_BGR2HSV
    )[0, 0, 1])
    if saturation <= MATERIAL_LIGHT_BLUE_S_MAX:
        return "light_blue"
    if saturation >= MATERIAL_BLUE_S_MIN:
        return "blue"

    def normalised_chroma(bgr):
        bgr = np.asarray(bgr, dtype=np.float32)
        peak = max(1.0, float(np.max(bgr)))
        return np.clip(bgr * (200.0 / peak), 0, 255)

    samples = np.asarray(
        [[
            normalised_chroma(bgr_median),
            normalised_chroma(MATERIAL_BLUE_REFERENCE_BGR),
            normalised_chroma(MATERIAL_LIGHT_BLUE_REFERENCE_BGR),
        ]],
        dtype=np.uint8,
    )
    labs = cv2.cvtColor(samples, cv2.COLOR_BGR2LAB)[0].astype(np.float32)
    blue_distance = float(np.linalg.norm(labs[0] - labs[1]))
    light_distance = float(np.linalg.norm(labs[0] - labs[2]))
    if blue_distance + MATERIAL_BLUE_LAB_MARGIN < light_distance:
        return "blue"
    if light_distance + MATERIAL_BLUE_LAB_MARGIN < blue_distance:
        return "light_blue"
    return None


def _classify_material_median(hsv_median, bgr_median):
    h, s, v = hsv_median
    b, g, r = bgr_median
    channel_spread = max(b, g, r) - min(b, g, r)

    if (
        v <= MATERIAL_BLACK_V_MAX
        and channel_spread <= MATERIAL_BLACK_CHANNEL_SPREAD_MAX
    ):
        return "black"
    if (h <= 12 or h >= MATERIAL_RED_HIGH_H_MIN) and s >= 65 and v >= 35:
        return "red"
    if 16 <= h <= 40 and s >= 28 and v >= 55 and min(r, g) - b >= 16:
        return "yellow"
    if (
        88 <= h <= 137 and s >= 22 and v >= 25
        and b - g >= MATERIAL_BLUE_CHANNEL_MARGIN
    ):
        return _material_blue_family(bgr_median)
    if 36 <= h <= 92 and s >= 42 and v >= 30 and g >= b:
        return "green"
    return None


def _material_class_support(raw_colour, hsv_values, bgr_values):
    h = hsv_values[:, 0]
    s = hsv_values[:, 1]
    v = hsv_values[:, 2]
    b = bgr_values[:, 0]
    g = bgr_values[:, 1]
    r = bgr_values[:, 2]
    if raw_colour == "black":
        spread = np.max(bgr_values, axis=1) - np.min(bgr_values, axis=1)
        supported = (
            (v <= MATERIAL_BLACK_V_MAX)
            & (spread <= MATERIAL_BLACK_CHANNEL_SPREAD_MAX)
        )
    elif raw_colour == "red":
        supported = (
            ((h <= 12) | (h >= MATERIAL_RED_HIGH_H_MIN))
            & (s >= 65) & (v >= 35)
        )
    elif raw_colour == "yellow":
        supported = (
            (h >= 16) & (h <= 40) & (s >= 28) & (v >= 55)
            & (np.minimum(r, g) - b >= 16)
        )
    elif raw_colour == "green":
        supported = (
            (h >= 36) & (h <= 92) & (s >= 42) & (v >= 30) & (g >= b)
        )
    elif raw_colour in ("blue", "light_blue"):
        supported = (
            (h >= 88) & (h <= 137) & (s >= 22) & (v >= 25)
            & (b - g >= MATERIAL_BLUE_CHANNEL_MARGIN)
        )
    else:
        return 0.0
    return float(np.count_nonzero(supported)) / float(len(hsv_values))


def _best_material_support(hsv_values, bgr_values, bgr_median):
    support_by_colour = {
        colour: _material_class_support(colour, hsv_values, bgr_values)
        for colour in ("black", "red", "yellow", "green", "blue")
    }
    colour, confidence = max(
        support_by_colour.items(), key=lambda item: item[1]
    )
    if confidence < MATERIAL_MIN_CONFIDENCE:
        return None, float(confidence)
    if colour == "blue":
        colour = _material_blue_family(bgr_median)
    return colour, float(confidence)


def _measure_material_contour(corrected_bgr, hsv, contour):
    object_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    cv2.drawContours(object_mask, [contour], -1, 255, -1)
    erode_kernel = np.ones(
        (MATERIAL_CORE_ERODE_SIZE, MATERIAL_CORE_ERODE_SIZE), dtype=np.uint8
    )
    object_mask = cv2.erode(object_mask, erode_kernel, iterations=1)

    valid = object_mask > 0
    valid &= ~(
        (hsv[:, :, 2] > MATERIAL_SPECULAR_V_MIN)
        & (hsv[:, :, 1] < MATERIAL_SPECULAR_S_MAX)
    )
    valid &= hsv[:, :, 2] > 18
    if int(np.count_nonzero(valid)) < 25:
        valid = object_mask > 0
    if not np.any(valid):
        return {"color": "unknown", "raw_color": "unknown", "confidence": 0.0}

    hsv_values = hsv[valid].astype(np.float32)
    bgr_values = corrected_bgr[valid].astype(np.float32)
    hsv_median = np.median(hsv_values, axis=0)
    bgr_median = np.median(bgr_values, axis=0)
    raw_colour = _classify_material_median(hsv_median, bgr_median)
    confidence = (
        _material_class_support(raw_colour, hsv_values, bgr_values)
        if raw_colour is not None
        else 0.0
    )
    if confidence < MATERIAL_MIN_CONFIDENCE:
        raw_colour, confidence = _best_material_support(
            hsv_values, bgr_values, bgr_median
        )
    if raw_colour is None or confidence < MATERIAL_MIN_CONFIDENCE:
        return {"color": "unknown", "raw_color": "unknown", "confidence": 0.0}
    reported_colour = (
        "blue"
        if MERGE_LIGHT_BLUE_WITH_BLUE and raw_colour == "light_blue"
        else raw_colour
    )
    return {
        "color": reported_colour,
        "raw_color": raw_colour,
        "confidence": float(confidence),
    }


def _classify_material_roi(roi_bgr):
    corrected = _normalise_material_white(roi_bgr)
    hsv = cv2.cvtColor(corrected, cv2.COLOR_BGR2HSV)
    channel_spread = (
        corrected.max(axis=2).astype(np.int16)
        - corrected.min(axis=2).astype(np.int16)
    )
    black_pixels = (
        (hsv[:, :, 2] <= MATERIAL_BLACK_V_MAX)
        & (channel_spread <= MATERIAL_BLACK_CHANNEL_SPREAD_MAX)
    )
    colour_pixels = (
        (hsv[:, :, 1] >= MATERIAL_COLOUR_S_MIN)
        & (hsv[:, :, 2] >= MATERIAL_COLOUR_V_MIN)
        & ~black_pixels
    )
    colour_mask = _clean_material_mask(
        colour_pixels.astype(np.uint8) * 255
    )
    black_mask = _clean_material_mask(black_pixels.astype(np.uint8) * 255)

    colour_contour, colour_area = _largest_material_contour(colour_mask)
    black_contour, black_area = _largest_material_contour(
        black_mask, require_black_shape=True
    )
    candidates = []
    for contour, area, expected_black in (
        (colour_contour, colour_area, False),
        (black_contour, black_area, True),
    ):
        if contour is None:
            continue
        measured = _measure_material_contour(corrected, hsv, contour)
        is_black = measured["raw_color"] == "black"
        if is_black != expected_black:
            continue
        if measured["confidence"] >= MATERIAL_MIN_CONFIDENCE:
            candidates.append((measured["confidence"] * area, measured))

    if candidates:
        return max(candidates, key=lambda item: item[0])[1]
    if colour_contour is not None or black_contour is not None:
        return {"color": "unknown", "raw_color": "unknown", "confidence": 0.0}
    return {"color": "none", "raw_color": "none", "confidence": 1.0}


def _material_consensus(history):
    if len(history) < MATERIAL_HISTORY_FRAMES:
        return None
    eligible = [item for item in history if item["color"] != "unknown"]
    if not eligible:
        return None
    votes = Counter(item["color"] for item in eligible)
    colour, count = votes.most_common(1)[0]
    if count < MATERIAL_MIN_VOTES:
        return None
    winners = [item for item in eligible if item["color"] == colour]
    confidence = float(np.median([item["confidence"] for item in winners]))
    if confidence < MATERIAL_MIN_CONFIDENCE:
        return None
    raw_votes = Counter(item["raw_color"] for item in winners)
    raw_colour = raw_votes.most_common(1)[0][0]
    return {
        "color": colour,
        "raw_color": raw_colour,
        "confidence": confidence,
    }


def _deduplicate_candidates(candidates):
    kept = []
    for score, model in sorted(candidates, key=lambda item: item[0], reverse=True):
        radius = _model_radius(model)
        duplicate = False
        for _, existing in kept:
            center_distance = math.hypot(
                model["center"][0] - existing["center"][0],
                model["center"][1] - existing["center"][1],
            )
            radius_difference = abs(radius - _model_radius(existing))
            if center_distance < 0.12 * radius and radius_difference < 0.12 * radius:
                duplicate = True
                break
        if not duplicate:
            kept.append((score, model))
        if len(kept) >= MAX_COARSE_CANDIDATES:
            break
    return [model for _, model in kept]


def _ransac_circle(points, image_shape, rng, iterations, residual_px):
    points = np.asarray(points, dtype=np.float32)
    if len(points) < 24:
        return None
    best = None
    best_score = -1.0
    for _ in range(iterations):
        sample_indices = rng.choice(len(points), 3, replace=False)
        circle = _circle_from_three(points[sample_indices])
        if circle is None:
            continue
        model = _circle_model(*circle)
        if not _candidate_geometry_ok(model, image_shape, MIN_COARSE_AXIS_RATIO):
            continue
        residuals = _model_residuals(points, model)
        inliers = residuals <= residual_px
        inlier_count = int(np.count_nonzero(inliers))
        if inlier_count < 20:
            continue
        support_points = points[inliers]
        coverage = _arc_coverage(support_points, model)
        if coverage < MIN_COARSE_ARC_COVERAGE:
            continue
        score = inlier_count * (0.55 + coverage)
        if score > best_score:
            best_score = score
            best = support_points
    if best is None:
        return None
    refined = _least_squares_circle(best)
    if refined is None:
        return None
    model = _circle_model(*refined)
    if not _candidate_geometry_ok(model, image_shape, MIN_COARSE_AXIS_RATIO):
        return None
    return model


def _circular_runs(bin_indices, bin_count):
    present = np.zeros(bin_count, dtype=np.uint8)
    present[np.asarray(bin_indices, dtype=np.int32) % bin_count] = 1
    if not np.any(present):
        return []
    if np.all(present):
        return [list(range(bin_count))]
    start = int(np.flatnonzero(present == 0)[0])
    runs = []
    current = []
    for offset in range(1, bin_count + 1):
        index = (start + offset) % bin_count
        if present[index]:
            current.append(index)
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    return runs


class DiskStationDetector:
    """Controller one-shot measurement plus manual continuous tracking."""

    def __init__(self, performance_stats=None):
        validate_config()
        self.state = STATE_IDLE
        self._started_at = 0.0
        self._history = deque(maxlen=CONFIRM_FRAMES)
        self._previous_model = None
        self._display_model = None
        self._clear_display_next_update = False
        self._continuous_tracking = False
        self._continuous_reported = False
        self._rng = np.random.default_rng(20270915)
        self._performance_stats = performance_stats
        self._radial_offset_cache = {}
        self._app_stage = APP_STAGE_WAITING
        self._material_histories = {
            material_id: deque(maxlen=MATERIAL_HISTORY_FRAMES)
            for material_id in MATERIAL_ROIS
        }
        self._material_results = {}
        self._last_material_signature = None
        self._pending_material_signature = None
        self._pending_material_frames = 0

    @property
    def measuring(self):
        return self.state in (STATE_ACQUIRE, STATE_VERIFY)

    @property
    def app_stage(self):
        return self._app_stage

    @property
    def material_stage(self):
        return self._app_stage == APP_STAGE_MATERIAL

    @property
    def material_results(self):
        """Return copies of the stable per-ROI material results."""
        return {
            material_id: dict(result)
            for material_id, result in self._material_results.items()
        }

    def _reset_material_tracking(self):
        for history in self._material_histories.values():
            history.clear()
        self._material_results.clear()
        self._last_material_signature = None
        self._pending_material_signature = None
        self._pending_material_frames = 0

    def request_measurement(self):
        """Start one fresh measurement; return False if already active."""
        if self.measuring:
            return False
        self._continuous_tracking = False
        self._continuous_reported = False
        self._app_stage = APP_STAGE_ALIGNING
        self.state = STATE_ACQUIRE
        self._started_at = time.monotonic()
        self._history.clear()
        self._display_model = None
        self._clear_display_next_update = False
        self._reset_material_tracking()
        return True

    def start_continuous_tracking(self):
        """Start live disk tracking for the standalone button workflow."""
        if self._continuous_tracking:
            return False
        self._continuous_tracking = True
        self._continuous_reported = False
        self._app_stage = APP_STAGE_ALIGNING
        self.state = STATE_ACQUIRE
        self._started_at = time.monotonic()
        self._history.clear()
        self._display_model = None
        self._clear_display_next_update = False
        self._reset_material_tracking()
        return True

    def finish_alignment(self):
        """Leave turntable mode after the controller confirms alignment."""
        self._app_stage = APP_STAGE_WAITING
        self.state = STATE_IDLE
        self._history.clear()
        self._previous_model = None
        self._display_model = None
        self._clear_display_next_update = False
        self._continuous_tracking = False
        self._continuous_reported = False
        self._reset_material_tracking()

    def enter_material_stage(self):
        """Stop disk work and expose the three fixed material regions."""
        if self.material_stage:
            return False
        self.finish_alignment()
        self._app_stage = APP_STAGE_MATERIAL
        return True

    def material_rois(self, frame_bgr):
        """Return numbered ROI views for material colour recognition."""
        if not self.material_stage:
            return {}
        height, width = frame_bgr.shape[:2]
        regions = {}
        for material_id, roi in MATERIAL_ROIS.items():
            x0, y0, x1, y1 = _clip_roi(roi, width, height)
            regions[material_id] = frame_bgr[y0:y1, x0:x1]
        return regions

    def _update_materials(self, frame_bgr):
        stable_results = {}
        for material_id, roi_bgr in self.material_rois(frame_bgr).items():
            observation = _classify_material_roi(roi_bgr)
            history = self._material_histories[material_id]
            history.append(observation)
            stable = _material_consensus(history)
            if stable is not None:
                stable_results[material_id] = stable

        self._material_results = stable_results
        if len(stable_results) != len(MATERIAL_ROIS):
            self._pending_material_signature = None
            self._pending_material_frames = 0
            return None

        signature = tuple(
            stable_results[material_id]["color"]
            for material_id in sorted(MATERIAL_ROIS)
        )
        if signature == self._last_material_signature:
            self._pending_material_signature = None
            self._pending_material_frames = 0
            return None

        if signature != self._pending_material_signature:
            self._pending_material_signature = signature
            self._pending_material_frames = 1
        else:
            self._pending_material_frames += 1

        if self._pending_material_frames < MATERIAL_SNAPSHOT_CONFIRM_FRAMES:
            return None

        self._last_material_signature = signature
        self._pending_material_signature = None
        self._pending_material_frames = 0
        return {"materials": self.material_results}

    def _search_roi(self, scale, coarse_shape, use_previous=True):
        height, width = coarse_shape
        if use_previous and self._previous_model is not None:
            cx = self._previous_model["center"][0] * scale
            cy = self._previous_model["center"][1] * scale
            radius = max(self._previous_model["axes"]) * scale
            half_size = PREVIOUS_ROI_RADIUS_SCALE * radius
            return _clip_roi(
                (cx - half_size, cy - half_size, 2 * half_size, 2 * half_size),
                width,
                height,
            )
        if STATION_ROI is None:
            return 0, 0, width, height
        x, y, roi_width, roi_height = STATION_ROI
        return _clip_roi(
            (x * scale, y * scale, roi_width * scale, roi_height * scale),
            width,
            height,
        )

    def _contour_candidates(self, gray, edges, roi):
        x0, y0, x1, y1 = roi
        roi_edges = edges[y0:y1, x0:x1]
        contours, _ = cv2.findContours(
            roi_edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
        )
        candidates = []
        for contour in contours:
            if len(contour) < MIN_COARSE_CONTOUR_POINTS:
                continue
            points = contour[:, 0, :].astype(np.float32)
            points[:, 0] += x0
            points[:, 1] += y0
            model = _fit_ellipse(points)
            if model is None or not _candidate_geometry_ok(
                model, gray.shape, MIN_COARSE_AXIS_RATIO
            ):
                continue
            residuals = _model_residuals(points, model)
            coverage = _arc_coverage(points, model)
            if coverage < MIN_COARSE_ARC_COVERAGE:
                continue
            median_residual = float(np.median(residuals))
            if median_residual > 2.8:
                continue
            brightness = _brightness_score(gray, model)
            score = 1.9 * coverage + 0.65 * brightness - 0.08 * median_residual
            candidates.append((score, model))
        return candidates

    def _radial_fallback_candidate(self, gray, roi):
        """Find a heavily clipped bright disk without scanning every edge.

        This is only a coarse fallback. Rays start inside the expected disk and
        keep their outermost bright-to-dark transition. Material edges may add
        outliers, but the following small RANSAC sees mostly actual outer rim
        points instead of every Canny edge in the image.
        """
        height, width = gray.shape
        x0, y0, x1, y1 = roi
        origin_x = 0.5 * (x0 + x1 - 1)
        origin_y = 0.5 * (y0 + y1 - 1)
        cache_key = (height, width)
        radial_offsets = self._radial_offset_cache.get(cache_key)
        if radial_offsets is None:
            radii = np.arange(
                0, int(math.hypot(width, height)) + 1, dtype=np.float32
            )
            radial_offsets = (
                _RADIAL_COSINE[:, None] * radii,
                _RADIAL_SINE[:, None] * radii,
            )
            self._radial_offset_cache[cache_key] = radial_offsets
        offset_x, offset_y = radial_offsets
        xs = np.rint(origin_x + offset_x).astype(np.int32)
        ys = np.rint(origin_y + offset_y).astype(np.int32)
        inside = (xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1)
        safe_xs = np.clip(xs, 0, width - 1)
        safe_ys = np.clip(ys, 0, height - 1)
        profiles = gray[safe_ys, safe_xs].astype(np.float32)
        gradients = profiles[:, :-4] - profiles[:, 4:]
        valid = inside[:, :-4] & inside[:, 4:]
        minimum_radius = int(
            RADIAL_FALLBACK_MIN_RADIUS_RATIO * min(width, height)
        )
        valid[:, :minimum_radius] = False
        gradients[~valid] = -1.0

        transition_mask = gradients >= RADIAL_FALLBACK_GRADIENT
        valid_bins = np.any(transition_mask, axis=1)
        valid_bin_indices = np.flatnonzero(valid_bins)
        if len(valid_bin_indices) == 0:
            return None
        # The disk rim is outside any material edge on the same ray. Search
        # the boolean matrix in reverse so all rays are handled in one pass.
        reversed_indices = np.argmax(transition_mask[valid_bins, ::-1], axis=1)
        profile_indices = gradients.shape[1] - 1 - reversed_indices + 2
        points = np.column_stack(
            (
                safe_xs[valid_bin_indices, profile_indices],
                safe_ys[valid_bin_indices, profile_indices],
            )
        ).astype(np.float32)
        if len(points) < 24:
            return None

        model = _ransac_circle(
            points,
            gray.shape,
            self._rng,
            RADIAL_FALLBACK_RANSAC_ITERATIONS,
            COARSE_RANSAC_RESIDUAL_PX,
        )
        if model is None:
            return None
        residuals = _model_residuals(points, model)
        support = points[residuals <= COARSE_RANSAC_RESIDUAL_PX]
        coverage = _arc_coverage(support, model)
        score = 1.9 * coverage + 0.65 * _brightness_score(gray, model)
        return score, model

    def _prepare_coarse_frame(self, frame_bgr, use_previous=True):
        height, width = frame_bgr.shape[:2]
        scale = min(1.0, COARSE_WIDTH / float(width))
        coarse_width = max(1, int(round(width * scale)))
        coarse_height = max(1, int(round(height * scale)))
        if scale < 1.0:
            coarse = cv2.resize(
                frame_bgr,
                (coarse_width, coarse_height),
                interpolation=cv2.INTER_AREA,
            )
        else:
            coarse = frame_bgr
        gray = cv2.cvtColor(coarse, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(gray, CANNY_LOW, CANNY_HIGH, L2gradient=False)
        roi = self._search_roi(scale, gray.shape, use_previous)
        return gray, edges, roi, scale

    @staticmethod
    def _restore_coarse_scale(candidates, scale):
        models = _deduplicate_candidates(candidates)
        inverse_scale = 1.0 / scale
        for model in models:
            model["center"] = (
                model["center"][0] * inverse_scale,
                model["center"][1] * inverse_scale,
            )
            model["axes"] = tuple(axis * inverse_scale for axis in model["axes"])
        return models

    def _primary_coarse_candidates(self, coarse_context):
        gray, edges, roi, scale = coarse_context
        candidates = self._contour_candidates(gray, edges, roi)

        # Keep one centre-out radial proposal beside contour proposals. A
        # material can split the rim asymmetrically and bias fitEllipse even
        # when that contour still receives a good coarse score.
        radial = self._radial_fallback_candidate(gray, roi)
        if radial is not None:
            candidates.append(radial)
        # Sorting makes index zero the actual best candidate. The previous
        # implementation consulted the first findContours result, whose order
        # has no quality meaning, when deciding whether to run a fallback.
        candidates.sort(key=lambda item: item[0], reverse=True)
        return self._restore_coarse_scale(candidates, scale)

    def _edge_fallback_candidates(self, coarse_context):
        """Run all-edge RANSAC only after primary candidates fail refinement."""
        gray, edges, roi, scale = coarse_context
        x0, y0, x1, y1 = roi
        ys, xs = np.nonzero(edges[y0:y1, x0:x1])
        if len(xs) == 0:
            return []
        points = np.column_stack((xs + x0, ys + y0)).astype(np.float32)
        if len(points) > COARSE_EDGE_POINT_LIMIT:
            step = int(math.ceil(len(points) / COARSE_EDGE_POINT_LIMIT))
            points = points[::step]
        fallback = _ransac_circle(
            points,
            gray.shape,
            self._rng,
            COARSE_RANSAC_ITERATIONS,
            COARSE_RANSAC_RESIDUAL_PX,
        )
        if fallback is None:
            return []
        score = 1.55 * _arc_coverage(points, fallback)
        score += 0.65 * _brightness_score(gray, fallback)
        return self._restore_coarse_scale([(score, fallback)], scale)

    def _sample_boundary(self, gray, coarse_model, wide_scan=False):
        height, width = gray.shape
        cosine = _BOUNDARY_COSINE
        sine = _BOUNDARY_SINE
        axis_x, axis_y = coarse_model["axes"]
        angle = math.radians(coarse_model["angle"])
        rotate_c, rotate_s = math.cos(angle), math.sin(angle)

        local_x = axis_x * cosine
        local_y = axis_y * sine
        predicted_x = coarse_model["center"][0] + rotate_c * local_x - rotate_s * local_y
        predicted_y = coarse_model["center"][1] + rotate_s * local_x + rotate_c * local_y

        normal_local_x = cosine / max(axis_x, 1.0)
        normal_local_y = sine / max(axis_y, 1.0)
        normal_x = rotate_c * normal_local_x - rotate_s * normal_local_y
        normal_y = rotate_s * normal_local_x + rotate_c * normal_local_y
        normal_length = np.sqrt(normal_x ** 2 + normal_y ** 2)
        normal_x /= np.maximum(normal_length, 1e-6)
        normal_y /= np.maximum(normal_length, 1e-6)

        if wide_scan:
            # Fallback for a rim split into separate contours by materials.
            band = int(round(np.clip(0.22 * _model_radius(coarse_model), 14, 46)))
        else:
            band = int(round(np.clip(0.06 * _model_radius(coarse_model), 7, 14)))
        offsets = np.arange(-band, band + 1, dtype=np.float32)
        xs = np.rint(predicted_x[:, None] + normal_x[:, None] * offsets).astype(np.int32)
        ys = np.rint(predicted_y[:, None] + normal_y[:, None] * offsets).astype(np.int32)
        inside = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
        safe_xs = np.clip(xs, 0, width - 1)
        safe_ys = np.clip(ys, 0, height - 1)
        profiles = gray[safe_ys, safe_xs].astype(np.float32)

        # Offsets increase from disk interior to exterior. Prefer the expected
        # white-to-darker transition instead of taking an absolute gradient;
        # otherwise a stronger reversed edge can hide the true rim in a bin.
        gradients = profiles[:, :-4] - profiles[:, 4:]
        gradient_valid = inside[:, 4:] & inside[:, :-4]
        gradients[~gradient_valid] = -1.0
        best_gradient_index = np.argmax(gradients, axis=1)
        best_strength = gradients[np.arange(BOUNDARY_BINS), best_gradient_index]
        profile_index = best_gradient_index + 2

        valid_bins = (
            (best_strength >= MIN_BOUNDARY_GRADIENT)
            & (profile_index >= 3)
            & (profile_index < len(offsets) - 3)
        )
        candidate_bins = _BOUNDARY_BIN_INDICES[valid_bins]
        candidate_indices = profile_index[valid_bins]
        if len(candidate_bins) == 0:
            return None

        inside_level = np.mean(
            profiles[
                candidate_bins[:, None],
                candidate_indices[:, None] + _INSIDE_PROFILE_OFFSETS,
            ],
            axis=1,
        )
        outside_level = np.mean(
            profiles[
                candidate_bins[:, None],
                candidate_indices[:, None] + _OUTSIDE_PROFILE_OFFSETS,
            ],
            axis=1,
        )
        level_ok = inside_level - outside_level >= -10.0
        bins = candidate_bins[level_ok]
        selected_indices = candidate_indices[level_ok]
        if len(bins) == 0:
            return None
        points = np.column_stack(
            (
                safe_xs[bins, selected_indices],
                safe_ys[bins, selected_indices],
            )
        ).astype(np.float32)
        strengths = best_strength[bins].astype(np.float32, copy=False)
        runs = [
            run for run in _circular_runs(bins, BOUNDARY_BINS)
            if len(run) >= MIN_BOUNDARY_ARC_BINS
        ]
        if not runs:
            return None
        kept_bins = {bin_index for run in runs for bin_index in run}
        kept = [index for index, bin_index in enumerate(bins) if bin_index in kept_bins]
        points = points[kept]
        bins = bins[kept]
        strengths = strengths[kept]
        visible_bins = _visible_bin_count(coarse_model, gray.shape, BOUNDARY_BINS)
        coverage = min(1.0, len(np.unique(bins)) / visible_bins)
        if coverage < MIN_BOUNDARY_COVERAGE:
            return None
        return points, bins, strengths, runs, coverage

    def _model_close_to_coarse(self, model, coarse_model, image_shape):
        if not _candidate_geometry_ok(model, image_shape, MIN_FINAL_AXIS_RATIO):
            return False
        coarse_radius = _model_radius(coarse_model)
        center_shift = math.hypot(
            model["center"][0] - coarse_model["center"][0],
            model["center"][1] - coarse_model["center"][1],
        )
        if center_shift > max(8.0, 0.12 * coarse_radius):
            return False
        radius = _model_radius(model)
        return 0.78 * coarse_radius <= radius <= 1.24 * coarse_radius

    def _mandatory_arcs_fit(self, residuals, run_masks):
        for run_mask in run_masks:
            run_residuals = residuals[run_mask]
            if len(run_residuals) == 0:
                return False
            supported = float(np.mean(run_residuals <= BOUNDARY_RESIDUAL_PX))
            # A coherent exposed arc is mandatory evidence. Reject the model
            # instead of allowing a majority elsewhere to vote it away.
            if supported < 0.72 or float(np.median(run_residuals)) > BOUNDARY_RESIDUAL_PX:
                return False
        return True

    def _validate_final_model(
        self, model, points, run_masks, coarse_model, image_shape
    ):
        if model is None or not self._model_close_to_coarse(model, coarse_model, image_shape):
            return None
        residuals = _model_residuals(points, model)
        if float(np.median(residuals)) > MAX_BOUNDARY_MEDIAN_RESIDUAL_PX:
            return None
        if float(np.percentile(residuals, 90)) > MAX_BOUNDARY_P90_RESIDUAL_PX:
            return None
        if not self._mandatory_arcs_fit(residuals, run_masks):
            return None
        return residuals

    def _direct_boundary_models(self, points):
        models = []
        circle = _least_squares_circle(points)
        if circle is not None:
            models.append(_circle_model(*circle))
        ellipse = _fit_ellipse(points)
        if ellipse is not None:
            models.append(ellipse)
        return models

    def _ransac_boundary_models(
        self, points, run_masks, coarse_model, image_shape
    ):
        best_inliers = None
        best_score = -1.0
        for _ in range(BOUNDARY_RANSAC_ITERATIONS):
            indices = self._rng.choice(len(points), 3, replace=False)
            circle = _circle_from_three(points[indices])
            if circle is None:
                continue
            model = _circle_model(*circle)
            if not self._model_close_to_coarse(model, coarse_model, image_shape):
                continue
            residuals = _model_residuals(points, model)
            inliers = residuals <= BOUNDARY_RESIDUAL_PX
            if np.count_nonzero(inliers) < max(18, int(0.55 * len(points))):
                continue
            # Never accept a consensus that discards a complete exposed arc.
            if any(np.mean(inliers[run_mask]) < 0.60 for run_mask in run_masks):
                continue
            score = float(np.count_nonzero(inliers)) - 0.35 * float(
                np.median(residuals[inliers])
            )
            if score > best_score:
                best_score = score
                best_inliers = inliers
        if best_inliers is None:
            return []
        return self._direct_boundary_models(points[best_inliers])

    def _fit_sampled_boundary(self, sampled, coarse_model, image_shape):
        points, bins, _, runs, coverage = sampled
        run_masks = [np.isin(bins, run) for run in runs]
        accepted = []
        for model in self._direct_boundary_models(points):
            residuals = self._validate_final_model(
                model, points, run_masks, coarse_model, image_shape
            )
            if residuals is not None:
                accepted.append((model, residuals))

        if not accepted:
            for model in self._ransac_boundary_models(
                points, run_masks, coarse_model, image_shape
            ):
                residuals = self._validate_final_model(
                    model, points, run_masks, coarse_model, image_shape
                )
                if residuals is not None:
                    accepted.append((model, residuals))
        if not accepted:
            return None

        circle_options = [item for item in accepted if item[0]["kind"] == "circle"]
        ellipse_options = [item for item in accepted if item[0]["kind"] == "ellipse"]
        chosen_model, chosen_residuals = min(
            accepted, key=lambda item: float(np.median(item[1]))
        )
        if circle_options:
            circle_model, circle_residuals = min(
                circle_options, key=lambda item: float(np.median(item[1]))
            )
            if not ellipse_options:
                chosen_model, chosen_residuals = circle_model, circle_residuals
            else:
                ellipse_model, ellipse_residuals = min(
                    ellipse_options, key=lambda item: float(np.median(item[1]))
                )
                improvement = float(np.median(circle_residuals)) - float(
                    np.median(ellipse_residuals)
                )
                if improvement < ELLIPSE_MIN_IMPROVEMENT_PX:
                    chosen_model, chosen_residuals = circle_model, circle_residuals
                else:
                    chosen_model, chosen_residuals = ellipse_model, ellipse_residuals

        chosen_model["coverage"] = float(coverage)
        chosen_model["median_residual"] = float(np.median(chosen_residuals))
        chosen_model["boundary_points"] = points
        return chosen_model

    def _refine_candidate(self, gray, coarse_model):
        perf = self._performance_stats
        started_ns = time.perf_counter_ns() if perf is not None else 0
        sampled = self._sample_boundary(gray, coarse_model, wide_scan=False)
        if perf is not None:
            perf.add_ms("boundary_sample", started_ns)
        if sampled is not None:
            started_ns = time.perf_counter_ns() if perf is not None else 0
            model = self._fit_sampled_boundary(sampled, coarse_model, gray.shape)
            if perf is not None:
                perf.add_ms("boundary_fit", started_ns)
            if model is not None:
                if perf is not None:
                    perf.increment("narrow_refine_hit")
                return model
        if perf is not None:
            perf.increment("wide_refine")
        started_ns = time.perf_counter_ns() if perf is not None else 0
        sampled = self._sample_boundary(gray, coarse_model, wide_scan=True)
        if perf is not None:
            perf.add_ms("boundary_sample_wide", started_ns)
        if sampled is None:
            return None
        started_ns = time.perf_counter_ns() if perf is not None else 0
        model = self._fit_sampled_boundary(sampled, coarse_model, gray.shape)
        if perf is not None:
            perf.add_ms("boundary_fit_wide", started_ns)
        return model

    def _refine_candidates(self, gray, coarse_candidates):
        if not coarse_candidates:
            return []
        fitted = []
        for coarse_model in coarse_candidates:
            model = self._refine_candidate(gray, coarse_model)
            if model is not None:
                score = 2.0 * model["coverage"] - 0.12 * model["median_residual"]
                fitted.append((score, model))
        return fitted

    def _reacquire_frame(self, gray, frame_bgr, use_previous):
        """Try primary proposals first and reserve all-edge RANSAC for last."""
        perf = self._performance_stats
        started_ns = time.perf_counter_ns() if perf is not None else 0
        coarse_context = self._prepare_coarse_frame(frame_bgr, use_previous)
        if perf is not None:
            perf.add_ms("coarse_prepare", started_ns)

        started_ns = time.perf_counter_ns() if perf is not None else 0
        coarse_candidates = self._primary_coarse_candidates(coarse_context)
        if perf is not None:
            perf.add_ms("coarse_primary", started_ns)
            perf.increment("coarse_primary_pass")
        fitted = self._refine_candidates(gray, coarse_candidates)
        if fitted:
            return fitted

        if perf is not None:
            perf.increment("edge_fallback")
        started_ns = time.perf_counter_ns() if perf is not None else 0
        edge_candidates = self._edge_fallback_candidates(coarse_context)
        if perf is not None:
            perf.add_ms("coarse_edge_fallback", started_ns)
        return self._refine_candidates(gray, edge_candidates)

    def _detect_frame(self, frame_bgr):
        perf = self._performance_stats
        started_ns = time.perf_counter_ns() if perf is not None else 0
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        if perf is not None:
            perf.add_ms("gray_blur", started_ns)

        # A previous shape is only a search seed. The current frame must still
        # supply and validate all rim points before a coordinate is returned.
        seed_model = None
        if self._history:
            seed_model = self._history[-1]
        elif self._previous_model is not None:
            seed_model = self._previous_model
        if seed_model is not None:
            started_ns = time.perf_counter_ns() if perf is not None else 0
            tracked = self._refine_candidate(gray, seed_model)
            if perf is not None:
                perf.add_ms("seed_refine", started_ns)
            if tracked is not None:
                if perf is not None:
                    perf.increment("seed_hit")
                return tracked
            if perf is not None:
                perf.increment("seed_miss")

        fitted = self._reacquire_frame(gray, frame_bgr, use_previous=True)
        if not fitted and self._previous_model is not None:
            # Vehicle corrections are normally small. If they are not, abandon
            # the warm-start ROI and reacquire in the configured station ROI.
            if perf is not None:
                perf.increment("full_reacquire")
            fitted = self._reacquire_frame(
                gray, frame_bgr, use_previous=False
            )
        if not fitted:
            return None
        return max(fitted, key=lambda item: item[0])[1]

    def _compatible_with_history(self, model):
        if not self._history:
            return True
        previous = self._history[-1]
        previous_radius = _model_radius(previous)
        center_shift = math.hypot(
            model["center"][0] - previous["center"][0],
            model["center"][1] - previous["center"][1],
        )
        size_change = abs(_model_radius(model) - previous_radius)
        return (
            center_shift <= max(4.0, MAX_CONFIRM_CENTER_SHIFT_RATIO * previous_radius)
            and size_change <= max(3.0, MAX_CONFIRM_SIZE_CHANGE_RATIO * previous_radius)
        )

    def _stable_model(self):
        centers = np.asarray([model["center"] for model in self._history])
        axes = np.asarray([model["axes"] for model in self._history])
        latest = self._history[-1]
        stable = dict(latest)
        stable["center"] = tuple(np.median(centers, axis=0).tolist())
        stable["axes"] = tuple(np.median(axes, axis=0).tolist())
        stable.pop("boundary_points", None)
        return stable

    def update(self, frame_bgr):
        """Process one frame and emit at most one event per request."""
        if self.material_stage:
            return self._update_materials(frame_bgr)
        if self.state == STATE_REPORTED:
            if self._clear_display_next_update:
                self._display_model = None
                self._clear_display_next_update = False
            return None
        if self.state == STATE_IDLE:
            return None

        if (
            not self._continuous_tracking
            and time.monotonic() - self._started_at >= MEASUREMENT_TIMEOUT_SECONDS
        ):
            self.state = STATE_REPORTED
            self._history.clear()
            self._display_model = None
            return {"disk": None}

        model = self._detect_frame(frame_bgr)
        if model is None:
            self.state = STATE_ACQUIRE
            self._history.clear()
            self._display_model = None
            return None

        if not self._compatible_with_history(model):
            self._history.clear()
        self._history.append(model)
        self._display_model = model
        self.state = STATE_VERIFY
        if len(self._history) < CONFIRM_FRAMES:
            return None

        stable = self._stable_model()
        self._previous_model = stable
        self._display_model = stable
        center = tuple(int(round(value)) for value in stable["center"])
        if self._continuous_tracking:
            self.state = STATE_VERIFY
            if not self._continuous_reported:
                self._continuous_reported = True
                return {"disk": center}
            return None

        self._clear_display_next_update = True
        self.state = STATE_REPORTED
        return {"disk": center}

    def draw(self, frame_bgr):
        # The capture frame is discarded after display, so drawing in place
        # avoids copying roughly 0.9 MB for every 640x480 BGR frame.
        output = frame_bgr
        if self.material_stage:
            height, width = output.shape[:2]
            for material_id, roi in MATERIAL_ROIS.items():
                x0, y0, x1, y1 = _clip_roi(roi, width, height)
                roi_colour = MATERIAL_ROI_COLOURS[material_id]
                cv2.rectangle(
                    output,
                    (x0, y0),
                    (x1 - 1, y1 - 1),
                    roi_colour,
                    MATERIAL_ROI_THICKNESS,
                    cv2.LINE_AA,
                )
                result = self._material_results.get(material_id)
                if result is None:
                    label = "%d SCAN..." % material_id
                elif result["color"] == "none":
                    label = "%d NONE" % material_id
                else:
                    label = "%d %s %d%%" % (
                        material_id,
                        result["color"].upper(),
                        int(round(100.0 * result["confidence"])),
                    )
                label_y = min(y1 - 10, y0 + 30)
                cv2.putText(
                    output,
                    label,
                    (x0 + 8, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (0, 0, 0),
                    4,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    output,
                    label,
                    (x0 + 8, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
            return output

        model = self._display_model
        if model is not None:
            center = tuple(int(round(value)) for value in model["center"])
            axes = tuple(max(1, int(round(value))) for value in model["axes"])
            cv2.ellipse(
                output, center, axes, model["angle"], 0, 360,
                DRAW_COLOUR, 2, cv2.LINE_AA,
            )
            cv2.drawMarker(
                output, center, DRAW_COLOUR, cv2.MARKER_CROSS,
                20, 2, cv2.LINE_AA,
            )
        return output


def send_result(result, transport=None):
    """Reserved transport hook; this version opens no serial connection."""
    if transport is not None:
        transport(result)


def main():
    from maix import app, display, image, key

    validate_config()
    performance_stats = (
        _PerformanceStats(PERF_REPORT_FRAMES) if PERF_STATS_ENABLED else None
    )
    detector = DiskStationDetector(performance_stats=performance_stats)
    cam = cv2.VideoCapture(USB_CAMERA_INDEX)
    cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*USB_CAMERA_FOURCC))
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
    cam.set(cv2.CAP_PROP_FPS, USB_CAMERA_FPS)
    if not cam.isOpened():
        raise RuntimeError(
            "Cannot open USB camera %d; set USB mode to HOST and check the camera"
            % USB_CAMERA_INDEX
        )

    actual_width = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cam.get(cv2.CAP_PROP_FPS)
    actual_fourcc_value = int(cam.get(cv2.CAP_PROP_FOURCC))
    actual_fourcc = "".join(
        chr((actual_fourcc_value >> (8 * index)) & 0xFF)
        for index in range(4)
    )
    print(
        "USB camera %d: %dx%d %.1f FPS %s"
        % (USB_CAMERA_INDEX, actual_width, actual_height, actual_fps, actual_fourcc)
    )

    key_flags = {"short_press": False, "long_press": False}

    def on_key(key_id, state):
        if key_id != key.Keys.KEY_OK:
            return
        if state == key.State.KEY_LONG_PRESSED:
            key_flags["long_press"] = True
            app.set_exit_flag(True)
        elif state == key.State.KEY_RELEASED:
            if not key_flags["long_press"]:
                key_flags["short_press"] = True
            key_flags["long_press"] = False

    # Creating a listener removes MaixPy's default OK-to-exit handler, so the
    # long-press callback above explicitly keeps a safe exit path.
    key_listener = key.Key(on_key)
    _ = key_listener
    disp = display.Display()
    frame_count = 0
    loop_fps = 0.0
    last_tick = time.monotonic()

    try:
        while not app.need_exit():
            loop_started_ns = (
                time.perf_counter_ns() if performance_stats is not None else 0
            )
            capture_started_ns = (
                time.perf_counter_ns() if performance_stats is not None else 0
            )
            ok, frame_bgr = cam.read()
            capture_elapsed_ms = (
                (time.perf_counter_ns() - capture_started_ns) / 1_000_000.0
                if performance_stats is not None
                else 0.0
            )
            if not ok or frame_bgr is None:
                print("Failed to read a frame from the USB camera")
                break

            now = time.monotonic()
            elapsed = max(1e-6, now - last_tick)
            last_tick = now
            instant_fps = 1.0 / elapsed
            loop_fps = (
                instant_fps
                if loop_fps == 0.0
                else 0.90 * loop_fps + 0.10 * instant_fps
            )

            if key_flags["short_press"]:
                key_flags["short_press"] = False
                if detector.app_stage == APP_STAGE_WAITING:
                    detector.start_continuous_tracking()
                elif detector.app_stage == APP_STAGE_ALIGNING:
                    detector.enter_material_stage()

            active = detector.measuring
            phase = "active" if active else "idle"
            if performance_stats is not None:
                performance_stats.add_value(
                    "%s_capture" % phase, capture_elapsed_ms
                )
            detect_started_ns = (
                time.perf_counter_ns() if performance_stats is not None else 0
            )
            event = detector.update(frame_bgr)
            if performance_stats is not None:
                performance_stats.add_ms(
                    "%s_detector_update" % phase, detect_started_ns
                )
            if event is not None:
                if "disk" in event:
                    print(event["disk"])
                else:
                    print(event)
                send_result(event)

            render = frame_count % DISPLAY_INTERVAL == 0
            if render:
                display_started_ns = (
                    time.perf_counter_ns() if performance_stats is not None else 0
                )
                output = detector.draw(frame_bgr)
                cv2.putText(
                    output, "FPS: %.1f" % loop_fps, (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0),
                    2, cv2.LINE_AA,
                )
                disp.show(image.cv2image(output, bgr=True, copy=False))
                if performance_stats is not None:
                    performance_stats.add_ms(
                        "%s_display" % phase, display_started_ns
                    )

            frame_count += 1
            if performance_stats is not None:
                performance_stats.add_ms("%s_loop" % phase, loop_started_ns)
                performance_stats.finish_frame(active)
    finally:
        cam.release()


if __name__ == "__main__":
    main()
