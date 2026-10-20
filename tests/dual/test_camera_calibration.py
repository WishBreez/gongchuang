"""Synthetic checks; requires numpy and OpenCV, no Maix hardware."""
import importlib.util
import json
import pathlib
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

SOURCE = pathlib.Path(__file__).resolve().parents[2] / "tools" / "calibrate_usb_camera.py"
spec = importlib.util.spec_from_file_location("usb_calibration", SOURCE)
calibration = importlib.util.module_from_spec(spec)
spec.loader.exec_module(calibration)
cv2.setNumThreads(1)


def board_image(cols=10, rows=7):
    image = np.full((720, 1280, 3), 220, np.uint8)
    cell = 56
    left, top = (1280 - cols * cell) // 2, (720 - rows * cell) // 2
    cv2.rectangle(image, (left - cell, top - cell),
                  (left + cols * cell + cell, top + rows * cell + cell), (255, 255, 255), -1)
    for y in range(rows):
        for x in range(cols):
            value = 0 if (x + y) % 2 == 0 else 255
            image[top + y * cell:top + (y + 1) * cell,
                  left + x * cell:left + (x + 1) * cell] = value
    return image


def projected_samples(noise=0.03):
    matrix = np.array([[920., 0., 640.], [0., 930., 360.], [0., 0., 1.]])
    distortion = np.array([-.08, .015, .001, -.0005, -.005])
    points = calibration.object_points((9, 6))
    rng = np.random.default_rng(123)
    samples = []
    for _ in range(24):
        rotation = rng.uniform(-.55, .55, 3)
        translation = np.array([rng.uniform(-6., 1.), rng.uniform(-4., 0.),
                                rng.uniform(13., 21.)])
        corners, _ = cv2.projectPoints(points, rotation, translation, matrix, distortion)
        corners += rng.normal(0, noise, corners.shape).astype(np.float32)
        samples.append(corners)
    return matrix, distortion, samples


class CalibrationChecks(unittest.TestCase):
    def test_auto_detect_full_boards_and_rotation(self):
        for cols, rows in ((10, 7), (8, 8), (13, 9)):
            frame = board_image(cols, rows)
            for rotated in (frame, cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)):
                with self.subTest(board=(cols, rows), size=rotated.shape):
                    pattern, corners = calibration.find_board(rotated)
                    self.assertEqual(sorted(pattern), sorted((cols - 1, rows - 1)))
                    self.assertEqual(len(corners), (cols - 1) * (rows - 1))

    def test_legacy_auto_detection(self):
        class LegacyCV:
            def __getattr__(self, name):
                if name == "findChessboardCornersSBWithMeta":
                    raise AttributeError(name)
                return getattr(cv2, name)
        with mock.patch.object(calibration, "cv2", LegacyCV()):
            pattern, corners = calibration.find_board(board_image())
        self.assertEqual(pattern, (9, 6))
        self.assertEqual(corners.shape, (54, 1, 2))

    def test_empty_frame_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "No complete board"):
            calibration.find_board(np.full((720, 1280, 3), 255, np.uint8))

    def test_manual_detection_at_perspective(self):
        original = board_image()
        src = np.float32([[0, 0], [1279, 0], [1279, 719], [0, 719]])
        dst = np.float32([[120, 65], [1120, 0], [1260, 660], [0, 719]])
        frame = cv2.warpPerspective(original, cv2.getPerspectiveTransform(src, dst),
                                    (1280, 720), borderValue=(220, 220, 220))
        pattern, corners = calibration.find_board(frame, (9, 6))
        self.assertEqual(pattern, (9, 6))
        self.assertEqual(len(corners), 54)

    def test_duplicate_pose_and_reversed_order(self):
        _, _, samples = projected_samples()
        self.assertTrue(calibration.is_duplicate(samples[0], [samples[0]]))
        self.assertTrue(calibration.is_duplicate(samples[0][::-1], [samples[0]]))
        self.assertFalse(calibration.is_duplicate(samples[0] + 30, [samples[0]]))

    def test_minimum_views(self):
        _, _, samples = projected_samples()
        with self.assertRaisesRegex(ValueError, "at least"):
            calibration.calibrate(samples[:3], (9, 6), (1280, 720))

    def test_recover_known_intrinsics_and_distortion(self):
        matrix, distortion, samples = projected_samples()
        result = calibration.calibrate(samples, (9, 6), (1280, 720))
        np.testing.assert_allclose(result["camera_matrix"], matrix, atol=1.5)
        np.testing.assert_allclose(result["dist_coeffs"], distortion, atol=.01)
        self.assertLess(result["rms_px"], .1)
        self.assertEqual(len(result["per_view_rms_px"]), 24)

    def test_reject_bad_observations(self):
        _, _, samples = projected_samples(noise=3.)
        with self.assertRaisesRegex(ValueError, "RMS|Unstable"):
            calibration.calibrate(samples, (9, 6), (1280, 720))

    def test_json_yaml_and_remap_roundtrip(self):
        _, _, samples = projected_samples()
        result = calibration.calibrate(samples, (9, 6), (1280, 720))
        with tempfile.TemporaryDirectory(dir=str(SOURCE.parents[1] / ".maixpy")) as folder:
            path = calibration.save_result(result, folder)
            with open(path, encoding="utf-8") as stream:
                restored = json.load(stream)
            storage = cv2.FileStorage(str(pathlib.Path(folder) / "calibration.yaml"),
                                      cv2.FILE_STORAGE_READ)
            try:
                np.testing.assert_allclose(storage.getNode("camera_matrix").mat(),
                                           restored["camera_matrix"])
                self.assertEqual(storage.getNode("image_width").real(), 1280)
            finally:
                storage.release()
            matrix = np.array(restored["camera_matrix"])
            maps = cv2.initUndistortRectifyMap(matrix, np.array(restored["dist_coeffs"]),
                                              None, matrix, (1280, 720), cv2.CV_16SC2)
            corrected = cv2.remap(board_image(), *maps, cv2.INTER_LINEAR)
            self.assertEqual(corrected.shape, (720, 1280, 3))


if __name__ == "__main__":
    unittest.main()
