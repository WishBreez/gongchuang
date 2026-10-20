"""USB chessboard calibration for MaixCAM2; run this file in MaixVision.

Touch FIND with the whole board visible, then ADD at varied poses. After at
least 15 accepted views, touch CALIBRATE. VIEW cycles raw/corrected/side by side.
Results and source images are stored in /maixapp/share/camera_calibration/.
No physical square measurement is needed: object coordinates use square units.
"""
import json
import os
import queue
import threading
import time

import cv2
import numpy as np

CAMERA_INDEX = 0
CAMERA_SIZE = (1280, 720)
CAMERA_FPS = 30
BOARD_INNER_CORNERS = None  # Optional override, e.g. (9, 6); normally automatic.
OUTPUT_ROOT = "/maixapp/share/camera_calibration"
MIN_VIEWS = 15
MAX_VIEWS = 40
MAX_RMS_PX = 1.0


def object_points(pattern):
    points = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    points[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2)
    return points


def find_board(frame, pattern=None, cancelled=None):
    """Return (inner-corner columns/rows, full-resolution corners)."""
    if cancelled is None:
        cancelled = threading.Event()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if pattern is None and hasattr(cv2, "findChessboardCornersSBWithMeta"):
        scale = min(1.0, 960.0 / gray.shape[1])
        small = cv2.resize(gray, (round(gray.shape[1] * scale),
                                 round(gray.shape[0] * scale)))
        found, corners, meta = cv2.findChessboardCornersSBWithMeta(
            small, (3, 3), cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_LARGER)
        if found and meta is not None and corners is not None:
            rows, cols = meta.shape
            if corners.shape[0] == rows * cols and min(rows, cols) >= 3:
                pattern = (cols, rows)
                corners = corners.astype(np.float32).reshape(-1, 1, 2)
                corners[:, 0, 0] *= gray.shape[1] / small.shape[1]
                corners[:, 0, 1] *= gray.shape[0] / small.shape[0]
                corners = cv2.cornerSubPix(
                    gray, corners, (5, 5), (-1, -1),
                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001))
                return pattern, corners

    # Older OpenCV builds: scan likely full-board dimensions in a worker.
    # No size is locked until a complete pattern has been found.
    candidates = [pattern] if pattern else [
        (9, 6), (8, 6), (7, 6), (7, 7), (9, 7), (11, 8), (8, 5), (6, 5)]
    if pattern is None:
        candidates += [(cols, rows) for cols in range(12, 2, -1)
                       for rows in range(cols, 2, -1)
                       if (cols, rows) not in candidates]
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    for candidate in candidates:
        if cancelled.is_set():
            raise RuntimeError("Cancelled")
        found, corners = cv2.findChessboardCorners(
            gray, candidate, flags | cv2.CALIB_CB_FAST_CHECK)
        if found:
            corners = np.asarray(corners, np.float32).reshape(-1, 1, 2)
            corners = cv2.cornerSubPix(
                gray, corners, (5, 5), (-1, -1),
                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001))
            return candidate, corners
    raise ValueError("No complete board found. Show the whole board with a white border.")


def is_duplicate(corners, samples):
    # A 180-degree ordering reversal describes the same physical pose.
    for previous in samples:
        forward = np.mean(np.sum((corners - previous) ** 2, axis=2))
        reverse = np.mean(np.sum((corners[::-1] - previous) ** 2, axis=2))
        if min(forward, reverse) ** 0.5 < 12:
            return True
    return False


def calibrate(samples, pattern, size):
    if len(samples) < MIN_VIEWS:
        raise ValueError("Need at least %d different views" % MIN_VIEWS)
    points = object_points(pattern)
    rms, matrix, distortion, rotations, translations = cv2.calibrateCamera(
        [points.copy() for _ in samples], samples, size, None, None)
    if not (np.isfinite(rms) and np.all(np.isfinite(matrix))
            and np.all(np.isfinite(distortion))):
        raise ValueError("Non-finite result. Recapture clear, varied views.")
    fx, fy = matrix[0, 0], matrix[1, 1]
    cx, cy = matrix[0, 2], matrix[1, 2]
    if not (0 < fx < 10 * size[0] and 0 < fy < 10 * size[1]
            and 0 <= cx < size[0] and 0 <= cy < size[1]):
        raise ValueError("Unstable intrinsics. Add tilted views at different distances.")
    if rms > MAX_RMS_PX:
        raise ValueError("RMS %.3f px exceeds %.1f. Use clearer images / flatter board."
                         % (rms, MAX_RMS_PX))
    # Check the standard radial model across the image radius before saving.
    k1, k2, p1, p2, k3 = distortion.ravel()[:5]
    radius = max(np.hypot((x - cx) / fx, (y - cy) / fy)
                 for x in (0, size[0] - 1) for y in (0, size[1] - 1))
    r2 = np.linspace(0, radius, 100) ** 2
    if np.any(1 + 3 * k1 * r2 + 5 * k2 * r2 ** 2 + 7 * k3 * r2 ** 3 <= 0):
        raise ValueError("Unstable edge correction. Add views near all four edges.")
    errors = []
    for observed, rotation, translation in zip(samples, rotations, translations):
        projected, _ = cv2.projectPoints(points, rotation, translation, matrix, distortion)
        errors.append(float(np.sqrt(np.mean(np.sum(
            (observed - projected) ** 2, axis=2)))))
    return {
        "schema_version": 1,
        "camera_device": "/dev/video%d" % CAMERA_INDEX,
        "image_size": list(size),
        "board_inner_corners": list(pattern),
        "square_size": 1.0,
        "square_unit": "square",
        "distortion_model": "opencv_pinhole",
        "distortion_order": ["k1", "k2", "p1", "p2", "k3"],
        "camera_matrix": matrix.tolist(),
        "dist_coeffs": distortion.ravel().tolist(),
        # Keep the original pixel canvas; do not crop or change intrinsics.
        "new_camera_matrix": matrix.tolist(),
        "rms_px": float(rms),
        "per_view_rms_px": errors,
        "view_count": len(samples),
        "validation": "training reprojection checks passed; visually verify new views",
    }


def save_result(result, session):
    """Save JSON plus OpenCV FileStorage YAML for a future C++ consumer."""
    json_path = os.path.join(session, "calibration.json")
    with open(json_path + ".tmp", "w", encoding="utf-8") as output:
        json.dump(result, output, indent=2, ensure_ascii=False, allow_nan=False)
    os.replace(json_path + ".tmp", json_path)
    yaml_path = os.path.join(session, "calibration.yaml")
    storage = cv2.FileStorage(yaml_path + ".tmp", cv2.FILE_STORAGE_WRITE
                             | cv2.FILE_STORAGE_FORMAT_YAML)
    if not storage.isOpened():
        raise OSError("Cannot write " + yaml_path)
    try:
        storage.write("image_width", result["image_size"][0])
        storage.write("image_height", result["image_size"][1])
        storage.write("camera_matrix", np.array(result["camera_matrix"], np.float64))
        storage.write("dist_coeffs", np.array(result["dist_coeffs"], np.float64).reshape(1, -1))
        storage.write("new_camera_matrix", np.array(result["new_camera_matrix"], np.float64))
        storage.write("rms_px", result["rms_px"])
        storage.write("view_count", result["view_count"])
    finally:
        storage.release()
    os.replace(yaml_path + ".tmp", yaml_path)
    return json_path


def open_camera():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Cannot open USB camera; stop other camera apps and check HOST mode.")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_SIZE[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_SIZE[1])
    cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def show_screen(disp, image, frame, corrected, mode, pattern, count, status, busy):
    width, height = disp.width(), disp.height()
    header, footer = 72, 54
    canvas = np.zeros((height, width, 3), np.uint8)

    def place(source, x, pane_width):
        room = height - header - footer
        scale = min(pane_width / source.shape[1], room / source.shape[0])
        resized = cv2.resize(source, (max(1, round(source.shape[1] * scale)),
                                      max(1, round(source.shape[0] * scale))))
        left = x + (pane_width - resized.shape[1]) // 2
        top = header + (room - resized.shape[0]) // 2
        canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized

    if mode == 2 and corrected is not None:
        place(frame, 0, width // 2)
        place(corrected, width // 2, width - width // 2)
    else:
        place(corrected if mode == 1 and corrected is not None else frame, 0, width)
    shape = "%dx%d" % pattern if pattern else "AUTO"
    view = ("RAW", "CORRECTED", "RAW | CORRECTED")[mode]
    cv2.putText(canvas, "Board %s  Views %d/%d  %s" % (shape, count, MIN_VIEWS, view),
                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1)
    # Split status to keep messages readable on a 640-pixel-wide display.
    for row, part in enumerate((status[:76], status[76:152])):
        cv2.putText(canvas, part, (8, 42 + row * 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (240, 240, 240), 1)
    labels = ("FIND", "ADD", "CALIBRATE", "VIEW", "EXIT")
    for index, label in enumerate(labels):
        left, right = index * width // 5, (index + 1) * width // 5
        color = (45, 45, 150) if index == 4 else (
            (55, 55, 55) if busy else (65, 110, 45))
        cv2.rectangle(canvas, (left + 2, height - footer + 2),
                      (right - 2, height - 2), color, -1)
        cv2.putText(canvas, label, (left + 7, height - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1)
    disp.show(image.cv2image(canvas, bgr=True, copy=True))


def main():
    from maix import app, display, image, touchscreen

    cap = open_camera()
    cancelled = threading.Event()
    worker = None
    replies = queue.Queue()
    try:
        disp = display.Display()
        touch = touchscreen.TouchScreen()
        cv2.setNumThreads(1)
        # Exclusive creation keeps separate calibration sessions from overwriting.
        os.makedirs(OUTPUT_ROOT, exist_ok=True)
        session = os.path.join(OUTPUT_ROOT, time.strftime("%Y%m%d_%H%M%S"))
        suffix = 0
        while os.path.exists(session):
            suffix += 1
            session = os.path.join(OUTPUT_ROOT, time.strftime("%Y%m%d_%H%M%S")
                                   + "_%d" % suffix)
        os.mkdir(session)
        print("Calibration session: " + session, flush=True)
        pattern = BOARD_INNER_CORNERS
        samples = []
        maps = None
        mode = 0
        busy = False
        was_pressed = False
        last_touch = (0, 0)
        snapshot = None
        snapshot_until = 0
        status = "Show whole board. FIND, check marked grid, then ADD at different poses."
        size = None

        def start_job(action, function):
            nonlocal worker, busy
            busy = True

            def run():
                try:
                    replies.put((action, function(), None))
                except Exception as error:
                    replies.put((action, None, str(error)))
            worker = threading.Thread(target=run, daemon=True)
            worker.start()

        while not app.need_exit() and not cancelled.is_set():
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError("USB camera stopped returning frames")
            current_size = (frame.shape[1], frame.shape[0])
            if current_size != CAMERA_SIZE:
                raise RuntimeError("Expected %dx%d, received %dx%d"
                                   % (CAMERA_SIZE + current_size))
            if size is None:
                size = current_size
                print("USB frame: %dx%d" % size, flush=True)

            if not replies.empty():
                action, value, error = replies.get_nowait()
                busy = False
                if error:
                    status = error
                    print(status, flush=True)
                elif action in ("find", "add"):
                    captured, detected, corners = value
                    if action == "find":
                        pattern = detected
                        status = "Grid %dx%d found. Check all corners, then move board and ADD." % pattern
                        print("Detected inner corners: %dx%d" % pattern, flush=True)
                    elif is_duplicate(corners, samples):
                        status = "Pose too similar. Move / tilt board or change distance, then ADD."
                    else:
                        path = os.path.join(session, "view_%03d.png" % (len(samples) + 1))
                        if not cv2.imwrite(path, captured):
                            raise OSError("Cannot save calibration source image: " + path)
                        samples.append(corners.copy())
                        # Store observations too, so the calibration can be reproduced.
                        observations = {"image_size": list(size),
                                        "board_inner_corners": list(pattern),
                                        "corners": [sample.reshape(-1, 2).tolist()
                                                    for sample in samples]}
                        with open(os.path.join(session, "observations.json"), "w",
                                  encoding="utf-8") as output:
                            json.dump(observations, output)
                        status = "Added %d. Cover edges, vary tilt/distance. CALIBRATE after %d." % (
                            len(samples), MIN_VIEWS)
                    snapshot = captured.copy()
                    cv2.drawChessboardCorners(snapshot, detected, corners, True)
                    snapshot_until = time.monotonic() + 2
                else:
                    path = save_result(value, session)
                    matrix = np.array(value["camera_matrix"], np.float64)
                    distortion = np.array(value["dist_coeffs"], np.float64)
                    maps = cv2.initUndistortRectifyMap(
                        matrix, distortion, None, matrix, size, cv2.CV_16SC2)
                    mode = 2
                    status = "Saved. RMS %.3f px. VIEW compares a new board pose. See console for path." % value["rms_px"]
                    print("Saved: %s\nRMS: %.4f px\nPer-view RMS: %s" % (
                        path, value["rms_px"], value["per_view_rms_px"]), flush=True)

            x, y, pressed = touch.read()
            if pressed:
                last_touch = (x, y)
            released = was_pressed and not pressed
            was_pressed = pressed
            if released and last_touch[1] >= disp.height() - 54:
                button = min(4, max(0, last_touch[0] * 5 // disp.width()))
                if button == 4:
                    cancelled.set()
                    app.set_exit_flag(True)
                    break
                if busy:
                    status = "Working... EXIT is available."
                elif button == 0:
                    if samples:
                        status = "Board locked for this session. Exit and restart to use another board."
                    else:
                        raw = frame.copy()
                        status = "Finding grid... Keep whole board visible with a white border."
                        start_job("find", lambda: (raw, *find_board(
                            raw, BOARD_INNER_CORNERS, cancelled)))
                elif button == 1:
                    if pattern is None:
                        status = "Touch FIND first."
                    elif maps is not None:
                        status = "Calibration saved. Exit and restart for a new session."
                    elif len(samples) >= MAX_VIEWS:
                        status = "Maximum %d views reached. Touch CALIBRATE." % MAX_VIEWS
                    else:
                        raw, locked = frame.copy(), pattern
                        status = "Checking this view..."
                        start_job("add", lambda: (raw, *find_board(raw, locked, cancelled)))
                elif button == 2:
                    if len(samples) < MIN_VIEWS:
                        status = "Need %d more different views." % (MIN_VIEWS - len(samples))
                    else:
                        status = "Computing calibration... EXIT is available."
                        start_job("calibrate", lambda: calibrate(samples, pattern, size))
                elif button == 3:
                    if maps is None:
                        status = "Calibrate first to enable corrected preview."
                    else:
                        mode = (mode + 1) % 3

            preview = snapshot if snapshot is not None and time.monotonic() < snapshot_until else frame
            corrected = cv2.remap(preview, maps[0], maps[1], cv2.INTER_LINEAR) if maps else None
            show_screen(disp, image, preview, corrected, mode, pattern, len(samples), status, busy)
    finally:
        cancelled.set()
        cap.release()
        if worker is not None:
            worker.join(timeout=1)


if __name__ == "__main__":
    main()
