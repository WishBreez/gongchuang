"""Measure black upright cylinders on a white floor with a MaixCAM2.

The script is intentionally independent from the colour detector.  Select one
of three modes below:

* collect: record one known floor position into a CSV file;
* fit:     fit and validate the pixel-to-floor regression model;
* measure: load the model and report all visible, separated cylinders.

Coordinates are millimetres relative to the point directly below the camera:
X is positive to the image/camera right and Y is positive forwards.
"""

import csv
import math
import os
import time

import cv2
import numpy as np


# ----------------------------- User settings -----------------------------
MODE = "measure"                 # "collect", "fit", or "measure"
ENABLE_DISPLAY = True            # False for the final headless deployment

CAM_WIDTH = 640
CAM_HEIGHT = 480

# Set these before every collect run.  They describe the cylinder base centre.
CALIBRATION_X_MM = 0.0
CALIBRATION_Y_MM = 1000.0
COLLECT_FRAME_COUNT = 30

# Black/white segmentation.  Increase BLACK_GRAY_MAX if the black surface is
# missed; decrease it if floor shadows become foreground.
BLACK_GRAY_MAX = 80
MORPH_KERNEL_SIZE = 5
MIN_CONTOUR_AREA = 120.0
MAX_CONTOUR_AREA_RATIO = 0.15
MIN_HEIGHT_WIDTH_RATIO = 0.75
MAX_HEIGHT_WIDTH_RATIO = 5.0
EDGE_MARGIN_PX = 2

# A valid cylinder should have a nearly straight projected centre axis.
MIN_AXIS_ROWS = 10
MAX_AXIS_RMSE_PX = 3.5

# Regression and extrapolation controls.
VALIDATION_RATIO = 0.20
RANDOM_SEED = 20260721
RIDGE_STRENGTH = 1e-3
FEATURE_RANGE_MARGIN = 0.10

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CALIBRATION_CSV = os.path.join(SCRIPT_DIR, "cylinder_calibration.csv")
MODEL_FILE = os.path.join(SCRIPT_DIR, "cylinder_position_model.npz")


def validate_config():
    if MODE not in ("collect", "fit", "measure"):
        raise ValueError("MODE must be collect, fit, or measure")
    if MORPH_KERNEL_SIZE < 3 or MORPH_KERNEL_SIZE % 2 == 0:
        raise ValueError("MORPH_KERNEL_SIZE must be an odd number >= 3")
    if COLLECT_FRAME_COUNT < 3:
        raise ValueError("COLLECT_FRAME_COUNT must be >= 3")
    if not 0.05 <= VALIDATION_RATIO <= 0.40:
        raise ValueError("VALIDATION_RATIO must be between 0.05 and 0.40")


def make_black_mask(frame_bgr):
    """Return a cleaned binary mask of dark regions."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    mask = cv2.inRange(gray, 0, BLACK_GRAY_MAX)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE)
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    return mask


def _robust_axis_fit(rows, centres):
    """Fit x = a*y + b, rejecting centre-row outliers with MAD."""
    rows = np.asarray(rows, dtype=np.float64)
    centres = np.asarray(centres, dtype=np.float64)
    keep = np.ones(rows.shape, dtype=bool)

    for _ in range(3):
        if np.count_nonzero(keep) < MIN_AXIS_ROWS:
            return None
        a, b = np.polyfit(rows[keep], centres[keep], 1)
        residuals = centres - (a * rows + b)
        median = np.median(residuals[keep])
        mad = np.median(np.abs(residuals[keep] - median))
        limit = max(1.5, 3.5 * 1.4826 * mad)
        new_keep = np.abs(residuals - median) <= limit
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep

    if np.count_nonzero(keep) < MIN_AXIS_ROWS:
        return None
    a, b = np.polyfit(rows[keep], centres[keep], 1)
    residuals = centres[keep] - (a * rows[keep] + b)
    rmse = float(np.sqrt(np.mean(residuals * residuals)))
    return float(a), float(b), rmse, int(np.count_nonzero(keep))


def contour_features(contour, image_shape):
    """Extract top/bottom axis points from an actual contour, not a box."""
    height, width = image_shape[:2]
    points = contour.reshape(-1, 2)
    xs = points[:, 0]
    ys = points[:, 1]

    if (xs.min() <= EDGE_MARGIN_PX or xs.max() >= width - 1 - EDGE_MARGIN_PX
            or ys.min() <= EDGE_MARGIN_PX
            or ys.max() >= height - 1 - EDGE_MARGIN_PX):
        return None, "touches_image_edge"

    object_width = float(xs.max() - xs.min() + 1)
    object_height = float(ys.max() - ys.min() + 1)
    ratio = object_height / max(object_width, 1.0)
    if ratio < MIN_HEIGHT_WIDTH_RATIO or ratio > MAX_HEIGHT_WIDTH_RATIO:
        return None, "unexpected_shape"

    # Each contour row normally contains the left and right silhouette points.
    # Their midpoint traces the projection of the cylinder's vertical axis.
    rows = []
    centres = []
    for row in range(int(ys.min()), int(ys.max()) + 1):
        row_xs = xs[ys == row]
        if row_xs.size >= 2:
            rows.append(float(row))
            centres.append(float(row_xs.min() + row_xs.max()) * 0.5)

    axis = _robust_axis_fit(rows, centres)
    if axis is None:
        return None, "insufficient_axis_rows"
    slope, intercept, axis_rmse, axis_rows = axis
    if axis_rmse > MAX_AXIS_RMSE_PX:
        return None, "axis_fit_unstable"

    top_v = float(np.percentile(ys, 2.0))
    bottom_v = float(np.percentile(ys, 98.0))
    top_u = slope * top_v + intercept
    bottom_u = slope * bottom_v + intercept
    pixel_height = math.hypot(bottom_u - top_u, bottom_v - top_v)
    if pixel_height < 5.0:
        return None, "too_small"

    return {
        "top": (top_u, top_v),
        "bottom": (bottom_u, bottom_v),
        "u_center": 0.5 * (top_u + bottom_u),
        "v_bottom": bottom_v,
        "pixel_height": pixel_height,
        "axis": (slope, intercept),
        "axis_rmse": axis_rmse,
        "axis_rows": axis_rows,
    }, ""


def detect_cylinders(frame_bgr):
    """Return candidate objects (including rejected shape candidates) and mask."""
    mask = make_black_mask(frame_bgr)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    frame_area = frame_bgr.shape[0] * frame_bgr.shape[1]
    candidates = []

    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < MIN_CONTOUR_AREA:
            continue
        if area > frame_area * MAX_CONTOUR_AREA_RATIO:
            continue
        features, reason = contour_features(contour, frame_bgr.shape)
        candidates.append({
            "contour": contour,
            "area": area,
            "features": features,
            "valid": features is not None,
            "reason": reason,
        })

    # Left-to-right IDs are deterministic within a frame; this is not tracking.
    candidates.sort(key=lambda item: float(np.mean(item["contour"][:, 0, 0])))
    return candidates, mask


def raw_feature_vector(features):
    return np.array([
        features["u_center"],
        features["v_bottom"],
        features["pixel_height"],
    ], dtype=np.float64)


def polynomial_features(normalized):
    """Second-order expansion of [u_center, v_bottom, pixel_height]."""
    z = np.atleast_2d(np.asarray(normalized, dtype=np.float64))
    u = z[:, 0]
    v = z[:, 1]
    h = z[:, 2]
    return np.column_stack((
        np.ones(z.shape[0]), u, v, h,
        u * u, u * v, u * h, v * v, v * h, h * h,
    ))


def _group_calibration_rows(rows):
    """Collapse repeated collection runs at one real position to one sample."""
    groups = {}
    for row in rows:
        key = (float(row["x_mm"]), float(row["y_mm"]))
        groups.setdefault(key, []).append([
            float(row["u_center"]),
            float(row["v_bottom"]),
            float(row["pixel_height"]),
        ])

    samples = []
    for (x_mm, y_mm), values in sorted(groups.items()):
        feature = np.median(np.asarray(values, dtype=np.float64), axis=0)
        samples.append((feature, np.array([x_mm, y_mm], dtype=np.float64)))
    return samples


def load_calibration_csv(path=CALIBRATION_CSV):
    if not os.path.exists(path):
        raise FileNotFoundError("calibration CSV not found: %s" % path)
    with open(path, "r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {"x_mm", "y_mm", "u_center", "v_bottom", "pixel_height"}
    if not rows:
        raise ValueError("calibration CSV is empty")
    if not required.issubset(rows[0]):
        raise ValueError("calibration CSV has missing columns")
    return rows


def append_calibration_sample(features, path=CALIBRATION_CSV):
    fields = [
        "timestamp", "x_mm", "y_mm", "u_center", "v_bottom",
        "pixel_height", "top_u", "top_v", "bottom_u", "bottom_v",
    ]
    exists = os.path.exists(path) and os.path.getsize(path) > 0
    top_u, top_v = features["top"]
    bottom_u, bottom_v = features["bottom"]
    row = {
        "timestamp": int(time.time()),
        "x_mm": CALIBRATION_X_MM,
        "y_mm": CALIBRATION_Y_MM,
        "u_center": features["u_center"],
        "v_bottom": features["v_bottom"],
        "pixel_height": features["pixel_height"],
        "top_u": top_u,
        "top_v": top_v,
        "bottom_u": bottom_u,
        "bottom_v": bottom_v,
    }
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def _fit_coefficients(phi, targets):
    penalty = np.eye(phi.shape[1], dtype=np.float64) * RIDGE_STRENGTH
    penalty[0, 0] = 0.0  # Do not regularize the intercept.
    return np.linalg.solve(phi.T @ phi + penalty, phi.T @ targets)


def fit_and_save_model(csv_path=CALIBRATION_CSV, model_path=MODEL_FILE):
    samples = _group_calibration_rows(load_calibration_csv(csv_path))
    if len(samples) < 15:
        raise ValueError(
            "need at least 15 distinct calibration positions; found %d" % len(samples)
        )

    features = np.asarray([sample[0] for sample in samples], dtype=np.float64)
    targets = np.asarray([sample[1] for sample in samples], dtype=np.float64)
    rng = np.random.RandomState(RANDOM_SEED)
    order = rng.permutation(len(samples))
    validation_count = max(3, int(round(len(samples) * VALIDATION_RATIO)))
    validation_indices = order[:validation_count]
    train_indices = order[validation_count:]
    if train_indices.size < 10:
        raise ValueError("not enough training positions for the quadratic model")

    train_features = features[train_indices]
    mean = np.mean(train_features, axis=0)
    scale = np.std(train_features, axis=0)
    if np.any(scale < 1e-6):
        raise ValueError("calibration positions do not vary enough in all features")

    train_phi = polynomial_features((train_features - mean) / scale)
    coefficients = _fit_coefficients(train_phi, targets[train_indices])

    validation_phi = polynomial_features((features[validation_indices] - mean) / scale)
    predictions = validation_phi @ coefficients
    errors = np.linalg.norm(predictions - targets[validation_indices], axis=1)

    # Bounds use every calibrated position so validation points remain measurable.
    feature_min = np.min(features, axis=0)
    feature_max = np.max(features, axis=0)
    np.savez(
        model_path,
        coefficients=coefficients,
        feature_mean=mean,
        feature_scale=scale,
        feature_min=feature_min,
        feature_max=feature_max,
        camera_width=np.int32(CAM_WIDTH),
        camera_height=np.int32(CAM_HEIGHT),
        range_margin=np.float64(FEATURE_RANGE_MARGIN),
        calibration_positions=np.int32(len(samples)),
    )

    metrics = {
        "positions": len(samples),
        "training_positions": int(train_indices.size),
        "validation_positions": int(validation_indices.size),
        "median_error_mm": float(np.median(errors)),
        "p95_error_mm": float(np.percentile(errors, 95.0)),
        "max_error_mm": float(np.max(errors)),
    }
    print("model saved:", model_path)
    print("validation:", metrics)
    if metrics["median_error_mm"] > 30.0 or metrics["p95_error_mm"] > 50.0:
        print("WARNING: validation does not yet meet the 30/50 mm target")
    return metrics


def load_model(path=MODEL_FILE):
    if not os.path.exists(path):
        raise FileNotFoundError("model not found; run MODE='fit' first: %s" % path)
    with np.load(path) as data:
        model = {key: np.array(data[key]) for key in data.files}
    if int(model["camera_width"]) != CAM_WIDTH or int(model["camera_height"]) != CAM_HEIGHT:
        raise ValueError("model camera resolution does not match current configuration")
    return model


def predict_position(features, model):
    raw = raw_feature_vector(features)
    feature_min = model["feature_min"].astype(np.float64)
    feature_max = model["feature_max"].astype(np.float64)
    span = np.maximum(feature_max - feature_min, 1e-6)
    margin = float(model["range_margin"]) * span
    if np.any(raw < feature_min - margin) or np.any(raw > feature_max + margin):
        return None, "outside_calibrated_range"

    normalized = (raw - model["feature_mean"]) / model["feature_scale"]
    xy = polynomial_features(normalized)[0] @ model["coefficients"]
    if not np.all(np.isfinite(xy)):
        return None, "non_finite_prediction"
    return (float(xy[0]), float(xy[1])), ""


def measure_candidates(candidates, model):
    results = []
    for object_id, candidate in enumerate(candidates):
        features = candidate["features"]
        result = {
            "id": object_id,
            "x_mm": None,
            "y_mm": None,
            "distance_mm": None,
            "top": None,
            "bottom": None,
            "pixel_height": None,
            "valid": False,
            "reason": candidate["reason"],
        }
        if features is not None:
            result["top"] = tuple(round(value, 2) for value in features["top"])
            result["bottom"] = tuple(round(value, 2) for value in features["bottom"])
            result["pixel_height"] = round(features["pixel_height"], 2)
            position, reason = predict_position(features, model)
            if position is not None:
                x_mm, y_mm = position
                result.update({
                    "x_mm": round(x_mm, 1),
                    "y_mm": round(y_mm, 1),
                    "distance_mm": round(math.hypot(x_mm, y_mm), 1),
                    "valid": True,
                    "reason": "",
                })
            else:
                result["reason"] = reason
        results.append(result)
    return results


def draw_debug(frame_bgr, candidates, results, collect_progress=None):
    output = frame_bgr.copy()
    for candidate, result in zip(candidates, results):
        if result["valid"]:
            colour = (0, 220, 0)
        elif result["reason"] == "collecting":
            colour = (0, 255, 255)
        else:
            colour = (0, 0, 255)
        cv2.drawContours(output, [candidate["contour"]], -1, colour, 2)
        features = candidate["features"]
        if features is None:
            anchor = tuple(candidate["contour"][0, 0].astype(int))
        else:
            top = tuple(int(round(value)) for value in features["top"])
            bottom = tuple(int(round(value)) for value in features["bottom"])
            cv2.line(output, top, bottom, (255, 180, 0), 2)
            cv2.drawMarker(output, top, (255, 0, 255), cv2.MARKER_CROSS, 10, 2)
            cv2.drawMarker(output, bottom, (0, 255, 255), cv2.MARKER_CROSS, 10, 2)
            anchor = top

        if result["valid"]:
            label = "#%d X%.0f Y%.0f" % (
                result["id"], result["x_mm"], result["y_mm"]
            )
        else:
            label = "#%d %s" % (result["id"], result["reason"])
        cv2.putText(output, label, (anchor[0], max(18, anchor[1] - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, colour, 2)

    if collect_progress is not None:
        text = "COLLECT X%.0f Y%.0f %d/%d" % (
            CALIBRATION_X_MM, CALIBRATION_Y_MM,
            collect_progress, COLLECT_FRAME_COUNT,
        )
        cv2.putText(output, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.58, (0, 255, 255), 2)
    return output


def _median_collected_features(collected):
    raw = np.asarray([raw_feature_vector(item) for item in collected])
    median_raw = np.median(raw, axis=0)
    tops = np.median(np.asarray([item["top"] for item in collected]), axis=0)
    bottoms = np.median(np.asarray([item["bottom"] for item in collected]), axis=0)
    return {
        "u_center": float(median_raw[0]),
        "v_bottom": float(median_raw[1]),
        "pixel_height": float(median_raw[2]),
        "top": (float(tops[0]), float(tops[1])),
        "bottom": (float(bottoms[0]), float(bottoms[1])),
    }


def run_camera_mode():
    from maix import app, camera, display, image

    model = load_model() if MODE == "measure" else None
    cam = camera.Camera(CAM_WIDTH, CAM_HEIGHT)
    disp = display.Display() if ENABLE_DISPLAY else None
    collected = []

    while not app.need_exit():
        maix_img = cam.read()
        frame_bgr = image.image2cv(maix_img, ensure_bgr=True, copy=True)
        candidates, _ = detect_cylinders(frame_bgr)

        if MODE == "collect":
            valid = [item for item in candidates if item["valid"]]
            results = []
            for object_id, candidate in enumerate(candidates):
                features = candidate["features"]
                results.append({
                    "id": object_id,
                    # A detected calibration object has no fitted X/Y yet.
                    "valid": False,
                    "reason": candidate["reason"] if features is None else "collecting",
                    "x_mm": None, "y_mm": None,
                })
            if len(valid) == 1:
                collected.append(valid[0]["features"])
            elif len(valid) > 1:
                print("collect waiting: more than one valid cylinder is visible")

            if len(collected) >= COLLECT_FRAME_COUNT:
                sample = _median_collected_features(collected)
                append_calibration_sample(sample)
                print("calibration sample saved:", {
                    "x_mm": CALIBRATION_X_MM,
                    "y_mm": CALIBRATION_Y_MM,
                    "u_center": round(sample["u_center"], 2),
                    "v_bottom": round(sample["v_bottom"], 2),
                    "pixel_height": round(sample["pixel_height"], 2),
                })
                return

            if disp is not None:
                output = draw_debug(frame_bgr, candidates, results, len(collected))
                disp.show(image.cv2image(output, bgr=True, copy=True))
            continue

        results = measure_candidates(candidates, model)
        if results:
            print(results)
        if disp is not None:
            output = draw_debug(frame_bgr, candidates, results)
            disp.show(image.cv2image(output, bgr=True, copy=True))


def main():
    validate_config()
    if MODE == "fit":
        fit_and_save_model()
    else:
        run_camera_mode()


if __name__ == "__main__":
    main()
