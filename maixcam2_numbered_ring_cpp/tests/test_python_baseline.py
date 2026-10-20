import math
import queue
import statistics
import threading
import time
import unittest
from unittest.mock import patch

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "reference"))
import maixcam2_numbered_ring as rings


def detection(label, center, diameter=20.0, score=0.9):
    half = diameter * 0.5
    return rings.make_detection(
        label,
        center[0] - half,
        center[1] - half,
        diameter,
        diameter,
        score,
    )


class ProjectionTests(unittest.TestCase):
    def test_horizontal_collinear_point_is_unchanged(self):
        result = rings.project_middle_to_endpoint_line((0, 10), (35, 10), (100, 10))

        self.assertAlmostEqual(result["center"][0], 35.0)
        self.assertAlmostEqual(result["center"][1], 10.0)
        self.assertAlmostEqual(result["line_error_px"], 0.0)

    def test_horizontal_offset_is_projected(self):
        result = rings.project_middle_to_endpoint_line((0, 10), (35, 17), (100, 10))

        self.assertAlmostEqual(result["center"][0], 35.0)
        self.assertAlmostEqual(result["center"][1], 10.0)
        self.assertAlmostEqual(result["line_error_px"], 7.0)

    def test_vertical_offset_is_projected(self):
        result = rings.project_middle_to_endpoint_line((20, 0), (26, 40), (20, 100))

        self.assertAlmostEqual(result["center"][0], 20.0)
        self.assertAlmostEqual(result["center"][1], 40.0)
        self.assertAlmostEqual(result["line_error_px"], 6.0)

    def test_slanted_offset_is_projected(self):
        result = rings.project_middle_to_endpoint_line((0, 0), (40, 60), (100, 100))

        self.assertAlmostEqual(result["center"][0], 50.0)
        self.assertAlmostEqual(result["center"][1], 50.0)
        self.assertAlmostEqual(result["line_error_px"], math.sqrt(200.0))

    def test_coincident_endpoints_are_rejected(self):
        self.assertIsNone(
            rings.project_middle_to_endpoint_line((5, 5), (5, 8), (5, 5))
        )


class SelectionTests(unittest.TestCase):
    def test_detector_keeps_two_best_boxes_per_label(self):
        objects = [
            type(
                "Detection",
                (),
                {
                    "class_id": 1,
                    "x": 10,
                    "y": 10,
                    "w": 20,
                    "h": 20,
                    "score": 0.75,
                },
            )(),
            type(
                "Detection",
                (),
                {
                    "class_id": 1,
                    "x": 30,
                    "y": 30,
                    "w": 20,
                    "h": 20,
                    "score": 0.95,
                },
            )(),
        ]
        detector = type(
            "Detector",
            (),
            {
                "labels": ["1", "2", "3"],
                "detect": lambda self, image, conf_th, iou_th: objects,
            },
        )()

        result = rings.detect_candidates(None, detector)

        self.assertEqual(len(result["2"]), 2)
        self.assertEqual(result["2"][0]["score"], 0.95)
        self.assertEqual(result["2"][1]["score"], 0.75)

    def test_middle_outside_endpoint_segment_is_rejected(self):
        geometry = rings.evaluate_triplet(
            detection("1", (0, 0)),
            detection("2", (120, 0)),
            detection("3", (100, 0)),
        )

        self.assertIsNone(geometry)

    def test_middle_on_endpoint_is_rejected(self):
        geometry = rings.evaluate_triplet(
            detection("1", (0, 0)),
            detection("2", (0, 0)),
            detection("3", (100, 0)),
        )

        self.assertIsNone(geometry)

    def test_large_line_error_is_rejected(self):
        geometry = rings.evaluate_triplet(
            detection("1", (0, 0)),
            detection("2", (50, 10)),
            detection("3", (100, 0)),
        )

        self.assertIsNone(geometry)

    def test_unequal_ring_diameters_are_rejected(self):
        geometry = rings.evaluate_triplet(
            detection("1", (0, 0), diameter=20),
            detection("2", (50, 0), diameter=40),
            detection("3", (100, 0), diameter=20),
        )
        self.assertIsNone(geometry)

    def test_middle_too_close_to_endpoint_is_rejected(self):
        geometry = rings.evaluate_triplet(
            detection("1", (0, 0)),
            detection("2", (10, 0)),
            detection("3", (100, 0)),
        )
        self.assertIsNone(geometry)

    def test_concentric_count_ignores_stroke_edge_pair(self):
        outer = {"center": (100, 100), "radius": 50}
        stroke_edge = {"center": (100, 100), "radius": 48}
        inner = {"center": (101, 100), "radius": 34}
        unrelated = {"center": (130, 100), "radius": 30}
        self.assertEqual(
            rings._count_concentric_rings(outer, [outer, stroke_edge, inner, unrelated]),
            2,
        )

class ThreeRingPipelineTests(unittest.TestCase):
    centers = {"1": (100, 200), "2": (320, 200), "3": (540, 200)}

    @staticmethod
    def object(label, center, score=0.9, diameter=130):
        return type("Detection", (), {
            "class_id": int(label) - 1,
            "x": center[0] - diameter / 2,
            "y": center[1] - diameter / 2,
            "w": diameter,
            "h": diameter,
            "score": score,
        })()

    @staticmethod
    def fitted_ring(center, radius=55, num_rings=2, coverage=0.9):
        ellipse = (center, (2 * radius, 2 * radius), 0.0)
        model = {
            "center": center,
            "radius": radius,
            "residual_px": 0.3,
            "coverage": coverage,
            "ellipse": ellipse,
            "outline_ellipse": ellipse,
            "outline_radius": radius,
            "num_rings": num_rings,
        }
        return {"model": model, "candidates": [model]}

    def run_pipeline(self, objects, fit, tracker=None):
        detector = type("Detector", (), {
            "labels": ["1", "2", "3"],
            "detect": lambda self, image, conf_th, iou_th: objects,
        })()
        frame = type("Frame", (), {"shape": (400, 640, 3)})()
        tracker = tracker or rings.RingTracker()
        with patch.object(rings, "fit_ring_center", side_effect=fit) as called:
            _, result = rings.process_frame(
                frame, detector, tracker, None, False,
                image_factory=lambda source: source,
            )
        return result, tracker, called.call_count

    def test_failed_top_box_uses_second_candidate(self):
        objects = [
            self.object("1", self.centers["1"]),
            self.object("2", (320, 320), score=0.95),
            self.object("2", self.centers["2"], score=0.8),
            self.object("3", self.centers["3"]),
        ]

        def fit(frame, item, **kwargs):
            if item["center"] == (320, 320):
                return None
            return self.fitted_ring(item["center"])

        result, _, attempts = self.run_pipeline(objects, fit)
        self.assertEqual(attempts, 4)
        self.assertTrue(result["confirmed"])
        self.assertEqual(result["confirmation"], "triplet")
        self.assertEqual(result["center"], self.centers["2"])
        self.assertFalse(result["detections"]["2"][0]["selected"])
        self.assertTrue(result["detections"]["2"][1]["selected"])
        self.assertEqual(result["diagnostics"]["2"]["stage"], "confirmed_triplet")
        self.assertEqual(result["diagnostics"]["2"]["roi_attempts"], 2)

    def test_geometric_false_ring_uses_second_candidate(self):
        objects = [
            self.object("1", self.centers["1"]),
            self.object("2", (320, 320), score=0.95),
            self.object("2", self.centers["2"], score=0.8),
            self.object("3", self.centers["3"]),
        ]
        result, _, attempts = self.run_pipeline(
            objects, lambda frame, item, **kwargs: self.fitted_ring(item["center"])
        )
        self.assertEqual(attempts, 4)
        self.assertTrue(result["confirmed"])
        self.assertEqual(result["center"], self.centers["2"])

    def test_three_boxes_misclassified_as_2_use_middle_ring(self):
        objects = [
            self.object("2", self.centers["1"], score=0.95),
            self.object("2", self.centers["2"], score=0.85),
            self.object("2", self.centers["3"], score=0.75),
        ]
        result, _, attempts = self.run_pipeline(
            objects, lambda frame, item, **kwargs: self.fitted_ring(item["center"])
        )
        self.assertEqual(attempts, 3)
        self.assertTrue(result["confirmed"])
        self.assertEqual(result["confirmation"], "triplet")
        self.assertEqual(result["center"], self.centers["2"])
        self.assertEqual(result["yolo_raw_counts"], {"1": 0, "2": 3, "3": 0})
        self.assertEqual(result["detections"]["1"][0]["raw_label"], "2")
        self.assertTrue(result["diagnostics"]["1"]["geometry_assigned"])
        self.assertIn("raw_class=2->1", rings.format_ring_diagnosis(result, 1))

    def test_swapped_1_and_2_boxes_use_physical_order(self):
        objects = [
            self.object("2", self.centers["1"]),
            self.object("1", self.centers["2"]),
            self.object("3", self.centers["3"]),
        ]
        result, _, attempts = self.run_pipeline(
            objects, lambda frame, item, **kwargs: self.fitted_ring(item["center"])
        )
        self.assertEqual(attempts, 3)
        self.assertTrue(result["confirmed"])
        self.assertEqual(result["center"], self.centers["2"])
        self.assertEqual(result["detections"]["2"][0]["raw_label"], "1")
        self.assertTrue(result["diagnostics"]["2"]["geometry_assigned"])

    def test_swapped_endpoints_use_left_1_right_3(self):
        objects = [
            self.object("3", self.centers["1"]),
            self.object("2", self.centers["2"]),
            self.object("1", self.centers["3"]),
        ]
        result, _, attempts = self.run_pipeline(
            objects, lambda frame, item, **kwargs: self.fitted_ring(item["center"])
        )
        self.assertEqual(attempts, 3)
        self.assertTrue(result["confirmed"])
        self.assertEqual(result["detections"]["1"][0]["raw_label"], "3")
        self.assertEqual(result["detections"]["3"][0]["raw_label"], "1")

    def test_non_ring_inside_2_box_cannot_confirm(self):
        objects = [self.object(label, center) for label, center in self.centers.items()]

        def fit(frame, item, **kwargs):
            return None if item["label"] == "2" else self.fitted_ring(item["center"])

        result, tracker, attempts = self.run_pipeline(objects, fit)
        self.assertEqual(attempts, 3)
        self.assertFalse(result["found"])
        self.assertFalse(result["confirmed"])
        self.assertIsNone(tracker.tracks["2"])
        self.assertEqual(result["diagnostics"]["2"]["stage"], "roi_fit_failed")
        self.assertIn("ellipse_filter", result["diagnostics"]["2"]["roi_failures"])

    def test_invalid_triplet_does_not_update_target_track(self):
        objects = [
            self.object("1", self.centers["1"]),
            self.object("2", (320, 260)),
            self.object("3", self.centers["3"]),
        ]
        result, tracker, _ = self.run_pipeline(
            objects, lambda frame, item, **kwargs: self.fitted_ring(item["center"])
        )
        self.assertFalse(result["confirmed"])
        self.assertIsNone(tracker.tracks["2"])
        self.assertEqual(result["diagnostics"]["2"]["stage"], "geometry_rejected")

    def test_lone_2_is_tentative_then_confirmed(self):
        objects = [self.object("2", self.centers["2"])]
        tracker = rings.RingTracker()
        fit = lambda frame, item, **kwargs: self.fitted_ring(item["center"])
        first, tracker, _ = self.run_pipeline(objects, fit, tracker)
        self.assertEqual(first["confirmation"], "tentative")
        self.assertEqual(first["diagnostics"]["2"]["stage"], "temporal_pending")
        self.assertFalse(first["found"])
        self.assertEqual(first["tentative_center"], self.centers["2"])
        self.assertIsNone(tracker.tracks["2"])

        second, tracker, _ = self.run_pipeline(objects, fit, tracker)
        self.assertEqual(second["confirmation"], "single")
        self.assertTrue(second["confirmed"])
        self.assertEqual(second["center"], self.centers["2"])

    def test_weak_single_contour_never_updates_track(self):
        objects = [self.object("2", self.centers["2"])]
        tracker = rings.RingTracker()
        for _ in range(2):
            result, tracker, _ = self.run_pipeline(
                objects,
                lambda frame, item, **kwargs: self.fitted_ring(
                    item["center"], num_rings=1, coverage=0.6
                ),
                tracker,
            )
            self.assertFalse(result["found"])
            self.assertIsNone(tracker.tracks["2"])
            self.assertEqual(result["diagnostics"]["2"]["reason"], "weak_single_ring")

    def test_fallback_work_is_bounded_to_six_rois(self):
        objects = [
            self.object(label, (center[0], center[1] + shift), score=0.9 - shift / 1000)
            for label, center in self.centers.items()
            for shift in (0, 80)
        ]
        result, _, attempts = self.run_pipeline(
            objects,
            lambda frame, item, **kwargs: None,
        )
        self.assertEqual(attempts, 6)
        self.assertFalse(result["confirmed"])

    def test_valid_first_triplet_skips_backup_roi(self):
        objects = [
            self.object(label, center, score=0.95)
            for label, center in self.centers.items()
        ] + [self.object("2", (320, 320), score=0.5)]
        result, _, attempts = self.run_pipeline(
            objects, lambda frame, item, **kwargs: self.fitted_ring(item["center"])
        )
        self.assertEqual(attempts, 3)
        self.assertTrue(result["confirmed"])

    def test_missing_endpoints_do_not_refit_good_2_backup(self):
        objects = [
            self.object("2", self.centers["2"], score=0.95),
            self.object("2", (320, 320), score=0.6),
        ]
        result, _, attempts = self.run_pipeline(
            objects, lambda frame, item, **kwargs: self.fitted_ring(item["center"])
        )
        self.assertEqual(attempts, 1)
        self.assertEqual(result["confirmation"], "tentative")
        self.assertEqual(result["diagnostics"]["1"]["stage"], "yolo_missing")
        self.assertIn("1:yolo_missing(y=0,roi=0,valid=0,raw=0/2)", rings.format_ring_diagnosis(result, 7))

    def test_invalid_raw_box_is_reported_as_filtered(self):
        objects = [
            self.object("1", self.centers["1"], diameter=0),
            self.object("2", self.centers["2"]),
        ]
        result, _, _ = self.run_pipeline(
            objects, lambda frame, item, **kwargs: self.fitted_ring(item["center"])
        )
        diagnostic = result["diagnostics"]["1"]
        self.assertEqual(diagnostic["stage"], "yolo_filtered")
        self.assertEqual(diagnostic["raw_yolo_candidates"], 1)
        self.assertEqual(diagnostic["yolo_filtered_reasons"], ["invalid_box"])


class RingLocatorTests(unittest.TestCase):
    centers = ((100, 200), (320, 200), (540, 200))

    @staticmethod
    def object(center, class_id=1, score=0.9, diameter=130):
        return type("Detection", (), {
            "class_id": class_id,
            "x": center[0] - diameter / 2,
            "y": center[1] - diameter / 2,
            "w": diameter,
            "h": diameter,
            "score": score,
        })()

    def run_locator(self, objects, rejected=(), centers=None):
        detector = type("Detector", (), {
            "detect": lambda self, image, conf_th, iou_th: objects,
        })()
        frame = type("Frame", (), {"shape": (400, 640, 3)})()
        locator = rings.RingLocator()

        def fit(frame, box, **kwargs):
            if box["center"] in rejected:
                return None
            center = box["center"] if centers is None else centers[box["center"]]
            return ThreeRingPipelineTests.fitted_ring(center)

        with patch.object(rings, "fit_ring_center", side_effect=fit) as called:
            _, result = rings.process_frame(
                frame, detector, locator, None, False,
                image_factory=lambda source: source,
            )
        return result, called.call_count

    def test_single_ring_has_coordinates_without_number(self):
        result, attempts = self.run_locator([self.object(self.centers[1], class_id=42)])
        self.assertEqual(attempts, 1)
        self.assertTrue(result["found"])
        self.assertFalse(result["confirmed"])
        self.assertEqual(result["rings"][0]["center"], self.centers[1])
        self.assertEqual(result["numbered_centers"], {})
        self.assertIsNone(result["center"])

    def test_two_rings_remain_unnumbered(self):
        result, _ = self.run_locator([
            self.object(self.centers[2], class_id=0),
            self.object(self.centers[0], class_id=0),
        ])
        self.assertEqual([item["center"] for item in result["rings"]],
                         [self.centers[0], self.centers[2]])
        self.assertEqual(result["numbered_centers"], {})

    def test_three_boxes_with_same_yolo_class_get_left_to_right_numbers(self):
        result, attempts = self.run_locator([
            self.object(self.centers[2], class_id=1),
            self.object(self.centers[0], class_id=1),
            self.object(self.centers[1], class_id=1),
        ])
        self.assertEqual(attempts, 3)
        self.assertTrue(result["confirmed"])
        self.assertEqual(result["numbered_centers"], dict(zip(
            rings.TARGET_LABELS, self.centers
        )))
        self.assertEqual(result["center"], self.centers[1])
        self.assertAlmostEqual(result["line_angle_deg"], 0.0)

    def test_trio_projects_middle_onto_endpoint_line(self):
        objects = [self.object(center) for center in self.centers]
        fitted = dict(zip(self.centers, ((100, 180), (320, 205), (540, 220))))
        result, _ = self.run_locator(objects, centers=fitted)
        self.assertTrue(result["confirmed"])
        self.assertEqual(result["raw_center"], (320, 205))
        self.assertEqual(result["center"], (320, 200))
        self.assertAlmostEqual(result["line_angle_deg"],
                               math.degrees(math.atan2(40, 440)))
        self.assertIsNone(result["yaw_deg"])

    def test_bad_ring_box_does_not_count_toward_three(self):
        objects = [self.object(center) for center in self.centers]
        result, attempts = self.run_locator(objects, rejected=(self.centers[1],))
        self.assertEqual(attempts, 3)
        self.assertEqual(result["ring_count"], 2)
        self.assertEqual(result["numbered_centers"], {})

    def test_non_collinear_trio_remains_unnumbered(self):
        objects = [self.object(center) for center in self.centers]
        shifted = dict(zip(self.centers, self.centers))
        shifted[self.centers[1]] = (320, 260)
        result, _ = self.run_locator(objects, centers=shifted)
        self.assertEqual(result["ring_count"], 3)
        self.assertEqual(result["numbered_centers"], {})

    def test_duplicate_yolo_boxes_do_not_create_extra_rings(self):
        result, attempts = self.run_locator([
            self.object(self.centers[1], class_id=0, score=0.95),
            self.object((325, 200), class_id=2, score=0.85),
        ])
        self.assertEqual(attempts, 1)
        self.assertEqual(result["ring_count"], 1)

    def test_two_roi_workers_preserve_serial_selection_and_failures(self):
        objects = [self.object(center) for center in self.centers]
        objects.append(self.object((320, 330), score=0.8))
        detector = type("Detector", (), {
            "detect": lambda self, image, conf_th, iou_th: objects,
        })()
        frame = type("Frame", (), {"shape": (400, 640, 3)})()

        def fit(frame, box, **kwargs):
            if box["center"] == (320, 330):
                kwargs["stats"]["failure"] = "ellipse_filter"
                return None
            return ThreeRingPipelineTests.fitted_ring(box["center"])

        serial = rings.RingLocator(roi_workers=1)
        parallel = rings.RingLocator(roi_workers=2)
        try:
            with patch.object(rings, "fit_ring_center", side_effect=fit):
                serial_state = serial.step(frame, detector, None, 1 / 30)
                parallel_state = parallel.step(frame, detector, None, 1 / 30)
        finally:
            serial.close()
            parallel.close()

        for key in ("raw_count", "roi_attempts", "roi_failures", "ellipse_fits"):
            self.assertEqual(parallel_state[key], serial_state[key])
        self.assertEqual(
            [ring["center"] for ring in parallel_state["rings"]],
            [ring["center"] for ring in serial_state["rings"]],
        )
        self.assertEqual(
            [parallel_state["numbered"][label]["center"] for label in rings.TARGET_LABELS],
            [serial_state["numbered"][label]["center"] for label in rings.TARGET_LABELS],
        )
        self.assertIsNone(parallel._roi_pool)

    def test_two_roi_workers_run_independent_fits_concurrently(self):
        objects = [self.object(self.centers[0]), self.object(self.centers[2])]
        detector = type("Detector", (), {
            "detect": lambda self, image, conf_th, iou_th: objects,
        })()
        frame = type("Frame", (), {"shape": (400, 640, 3)})()
        rendezvous = threading.Barrier(2, timeout=2.0)

        def fit(frame, box, **kwargs):
            rendezvous.wait()
            return ThreeRingPipelineTests.fitted_ring(box["center"])

        locator = rings.RingLocator(roi_workers=2)
        try:
            with patch.object(rings, "fit_ring_center", side_effect=fit):
                state = locator.step(frame, detector, None, 1 / 30)
        finally:
            locator.close()

        self.assertEqual(len(state["rings"]), 2)

    def test_missing_yolo_box_is_recovered_from_current_frame(self):
        objects = [self.object(center) for center in self.centers]
        detector = type("Detector", (), {
            "detect": lambda self, image, conf_th, iou_th: objects,
        })()
        frame = type("Frame", (), {"shape": (400, 640, 3)})()
        locator = rings.RingLocator()
        observed = set(self.centers)

        def fit(frame, box, **kwargs):
            center = box["center"]
            if center not in observed:
                return None
            return ThreeRingPipelineTests.fitted_ring(center)

        with patch.object(rings, "fit_ring_center", side_effect=fit) as called:
            locator.step(frame, detector, None, 1 / 30)
            objects[:] = [self.object((110, 200)), self.object((550, 200))]
            observed = {(110, 200), (330, 200), (550, 200)}
            state = locator.step(frame, detector, None, 1 / 30)

        self.assertEqual(called.call_count, 6)
        self.assertEqual(state["roi_attempts"], 3)
        self.assertEqual(state["recovery_hits"], 1)
        self.assertEqual(state["numbered"]["2"]["center"], (330, 200))
        self.assertEqual(state["numbered"]["2"]["source"], "recovered")

    def test_recovery_does_not_reuse_old_center_without_new_ring_evidence(self):
        objects = [self.object(center) for center in self.centers]
        detector = type("Detector", (), {
            "detect": lambda self, image, conf_th, iou_th: objects,
        })()
        frame = type("Frame", (), {"shape": (400, 640, 3)})()
        locator = rings.RingLocator()
        missing = False

        def fit(frame, box, **kwargs):
            if missing and box["center"] == self.centers[1]:
                return None
            return ThreeRingPipelineTests.fitted_ring(box["center"])

        with patch.object(rings, "fit_ring_center", side_effect=fit) as called:
            locator.step(frame, detector, None, 1 / 30)
            objects[:] = [self.object(self.centers[0]), self.object(self.centers[2])]
            missing = True
            first = locator.step(frame, detector, None, 1 / 30)
            second = locator.step(frame, detector, None, 1 / 30)
            third = locator.step(frame, detector, None, 1 / 30)

        self.assertEqual(called.call_count, 11)
        self.assertEqual(first["recovery_attempts"], 1)
        self.assertEqual(second["recovery_attempts"], 1)
        self.assertEqual(third["recovery_attempts"], 0)
        self.assertEqual(third["numbered"], {})

    def test_display_holds_outer_outline_briefly_without_holding_center(self):
        objects = [self.object(center) for center in self.centers]
        detector = type("Detector", (), {
            "detect": lambda self, image, conf_th, iou_th: objects,
        })()
        frame = type("Frame", (), {"shape": (400, 640, 3)})()
        locator = rings.RingLocator()
        inner_only = False

        def fit(frame, box, **kwargs):
            model = ThreeRingPipelineTests.fitted_ring(box["center"])["model"]
            if inner_only and box["center"][0] == 324:
                model["outline_ellipse"] = None
                model["outline_radius"] = None
                model["radius"] = 40
                model["ellipse"] = (box["center"], (80, 80), 0.0)
            return {"model": model}

        with patch.object(rings, "fit_ring_center", side_effect=fit):
            locator.step(frame, detector, None, 1 / 30)
            objects[:] = [self.object((104, 200)), self.object((324, 200)),
                          self.object((544, 200))]
            inner_only = True
            held = [
                locator.step(frame, detector, None, 1 / 30)
                for _ in range(rings.DISPLAY_OUTLINE_HOLD_FRAMES)
            ]
            expired = locator.step(frame, detector, None, 1 / 30)

        self.assertEqual(held[0]["numbered"]["2"]["center"], (324, 200))
        self.assertEqual(held[0]["numbered"]["2"]["display_ellipse"],
                         ((324, 200), (110, 110), 0.0))
        self.assertTrue(all(state["display_holds"] == 1 for state in held))
        self.assertEqual(expired["display_holds"], 0)
        self.assertNotIn("display_ellipse", expired["numbered"]["2"])

    @unittest.skipUnless(rings.cv2 is not None and rings.np is not None, "OpenCV required")
    def test_inner_ring_is_drawn_when_outer_outline_is_unavailable(self):
        center = self.centers[1]
        model = ThreeRingPipelineTests.fitted_ring(center)["model"]
        model["outline_ellipse"] = None
        frame = rings.np.full((400, 640, 3), 255, dtype=rings.np.uint8)
        state = {"rings": [{"center": center, "model": model}], "numbered": {}}
        result = {"fps": None, "ring_count": 1, "center": None}

        rings._draw_solution(frame, state, result)

        region = frame[130:270, 240:400]
        colored = rings.np.all(
            region == rings.UNNUMBERED_RING_COLOR, axis=2
        )
        self.assertTrue(rings.np.any(colored))

    @unittest.skipUnless(rings.cv2 is not None and rings.np is not None, "OpenCV required")
    def test_triplet_line_and_ring_outlines_have_distinct_colors(self):
        frame = rings.np.full((400, 640, 3), 255, dtype=rings.np.uint8)
        items = []
        numbered = {}
        for label, center in zip(rings.TARGET_LABELS, self.centers):
            item = {
                "center": center,
                "model": ThreeRingPipelineTests.fitted_ring(center)["model"],
            }
            items.append(item)
            numbered[label] = item
        state = {"rings": items, "numbered": numbered}
        result = {
            "fps": None, "ring_count": 3,
            "numbered_centers": dict(zip(rings.TARGET_LABELS, self.centers)),
            "center": self.centers[1], "line_angle_deg": 0.0,
        }

        rings._draw_solution(frame, state, result)

        self.assertEqual(tuple(frame[200, 210]), rings.TRIPLET_LINE_COLOR)
        self.assertEqual(tuple(frame[145, 100]), rings.TARGET_COLORS["1"])


class KalmanTests(unittest.TestCase):
    def test_prediction_uses_full_slow_frame_interval(self):
        smoother = rings.CenterSmoother()
        smoother.update("2", (100, 100))
        smoother.filters["2"][0].velocity = 100.0

        self.assertAlmostEqual(smoother.preview("2", 0.2)[0], 120.0)

    def test_kalman_reduces_a_single_frame_jump(self):
        smoother = rings.CenterSmoother()
        first = smoother.update("2", (100, 100))
        second = smoother.update("2", (110, 90), dt=1.0 / 30.0)

        self.assertEqual(first, (100.0, 100.0))
        self.assertGreater(second[0], 100.0)
        self.assertLess(second[0], 110.0)
        self.assertGreater(second[1], 90.0)
        self.assertLess(second[1], 100.0)
        self.assertLess(abs(second[0] - first[0]), 10.0)
        self.assertLess(abs(second[1] - first[1]), 10.0)

    def test_kalman_reduces_static_measurement_jitter(self):
        raw_x = [100, 103, 98, 102, 97, 101, 99, 103, 98, 100] * 3
        smoother = rings.CenterSmoother()
        filtered_x = [
            smoother.update("2", (x, 100), dt=1.0 / 30.0)[0]
            for x in raw_x
        ]

        self.assertLess(
            statistics.pstdev(filtered_x[10:]),
            statistics.pstdev(raw_x[10:]) * 0.5,
        )

    def test_kalman_catches_up_to_steady_motion(self):
        smoother = rings.CenterSmoother()
        filtered_x = [
            smoother.update(
                "2", (100 + 10 * index, 100), measurement_variance=9.0
            )[0]
            for index in range(8)
        ]

        self.assertLess(abs(filtered_x[-1] - 170), 3.0)

    def test_low_variance_measurement_has_more_weight(self):
        precise = rings.CenterSmoother()
        fallback = rings.CenterSmoother()
        precise.update("2", (0, 0), measurement_variance=1.0)
        fallback.update("2", (0, 0), measurement_variance=1.0)

        precise_x = precise.update(
            "2", (10, 0), measurement_variance=1.0
        )[0]
        fallback_x = fallback.update(
            "2", (10, 0), measurement_variance=64.0
        )[0]

        self.assertGreater(precise_x, fallback_x)


@unittest.skipUnless(
    rings.cv2 is not None and rings.np is not None,
    "OpenCV and NumPy are required for image fitting tests",
)
class RingImageTests(unittest.TestCase):
    def test_camera_uses_native_720p(self):
        class FakeCamera:
            def __init__(self):
                self.settings = {}
                self.released = False

            def isOpened(self):
                return True

            def set(self, key, value):
                self.settings[key] = value

            def get(self, key):
                return self.settings.get(key, 0.0)

            def read(self):
                return True, rings.np.zeros((720, 1280, 3), dtype=rings.np.uint8)

            def release(self):
                self.released = True

        fake = FakeCamera()
        with patch.object(rings.cv2, "VideoCapture", return_value=fake) as capture:
            camera, first, _ = rings.open_usb_camera()

        capture.assert_called_once_with(rings.USB_CAMERA_INDEX)
        self.assertIs(camera, fake)
        self.assertEqual(first.shape, (720, 1280, 3))
        self.assertEqual(fake.settings[rings.cv2.CAP_PROP_FRAME_WIDTH], 1280)
        self.assertEqual(fake.settings[rings.cv2.CAP_PROP_FPS], 30)
        camera.release()

    def test_camera_rejects_unexpected_4_by_3_mode(self):
        class FakeCamera:
            def __init__(self, shape):
                self.shape = shape
                self.settings = {}
                self.released = False

            def isOpened(self):
                return True

            def set(self, key, value):
                self.settings[key] = value

            def get(self, key):
                return 30.0

            def read(self):
                return True, rings.np.zeros(self.shape, dtype=rings.np.uint8)

            def release(self):
                self.released = True

        cropped = FakeCamera((480, 640, 3))
        with patch.object(rings.cv2, "VideoCapture", return_value=cropped):
            with self.assertRaisesRegex(RuntimeError, "1280x720"):
                rings.open_usb_camera()
        self.assertTrue(cropped.released)

    def test_720p_frame_keeps_native_pixels_and_both_sides(self):
        captured = rings.np.zeros((720, 1280, 3), dtype=rings.np.uint8)
        captured[:, :80] = (10, 20, 30)
        captured[:, -80:] = (40, 50, 60)

        processed = rings.prepare_processing_frame(captured)

        self.assertIs(rings.prepare_processing_frame(captured), captured)
        self.assertEqual(processed.shape, (720, 1280, 3))
        self.assertEqual(tuple(processed[360, 10]), (10, 20, 30))
        self.assertEqual(tuple(processed[360, 1270]), (40, 50, 60))

    def test_camera_fallback_is_not_silently_upscaled(self):
        for height, width in ((480, 640), (360, 640)):
            with self.subTest(size=(width, height)):
                captured = rings.np.zeros((height, width, 3), dtype=rings.np.uint8)
                with self.assertRaisesRegex(RuntimeError, "1280x720"):
                    rings.prepare_processing_frame(captured)

    def test_720p_rings_fit_in_wide_view(self):
        frame = rings.np.full((720, 1280, 3), 245, dtype=rings.np.uint8)
        expected = {"1": (176, 332), "2": (600, 332), "3": (1024, 332)}
        for label, center in expected.items():
            for radius in (72, 86, 102, 118):
                rings.cv2.circle(frame, center, radius, (20, 20, 20), 3)
            rings.cv2.putText(
                frame,
                label,
                (center[0] - 32, center[1] + 36),
                rings.cv2.FONT_HERSHEY_SIMPLEX,
                3.0,
                (0, 0, 0),
                4,
            )

        for label, center in expected.items():
            item = detection(label, center, diameter=284)
            fit = rings.fit_ring_center(frame, item)
            self.assertIsNotNone(fit, label)
            self.assertGreaterEqual(fit["num_rings"], 2, label)
            self.assertGreater(fit["model"]["radius"], 110, label)
            self.assertLess(math.dist(fit["center"], center), 2.0, label)

    def test_largest_qualified_ellipse_sets_center(self):
        frame = rings.np.full((240, 240, 3), 245, dtype=rings.np.uint8)
        for radius in (35, 55):
            rings.cv2.circle(frame, (120, 120), radius, (20, 20, 20), 2)
        rings.cv2.putText(
            frame, "2", (105, 135), rings.cv2.FONT_HERSHEY_SIMPLEX,
            1.2, (0, 0, 0), 2,
        )

        fit = rings.fit_ring_center(frame, detection("2", (120, 120), diameter=130))

        self.assertIsNotNone(fit)
        self.assertEqual(fit["num_rings"], 2)
        self.assertIs(fit["model"], fit["candidates"][0])
        self.assertGreater(fit["model"]["radius"], 50)
        self.assertLess(math.dist(fit["center"], (120, 120)), 2.0)

    def test_one_drawn_circle_remains_one_ring(self):
        frame = rings.np.full((240, 240, 3), 245, dtype=rings.np.uint8)
        rings.cv2.circle(frame, (120, 120), 55, (20, 20, 20), 2)
        fit = rings.fit_ring_center(frame, detection("2", (120, 120), diameter=130))
        self.assertIsNotNone(fit)
        self.assertEqual(fit["num_rings"], 1)

    def test_nearly_round_ellipse_is_accepted_and_flat_ellipse_is_rejected(self):
        item = detection("2", (140, 140), diameter=220)
        round_frame = rings.np.full((280, 280, 3), 245, dtype=rings.np.uint8)
        flat_frame = round_frame.copy()
        rings.cv2.ellipse(round_frame, (140, 140), (78, 90), 0, 0, 360,
                          (20, 20, 20), 3)
        rings.cv2.ellipse(flat_frame, (140, 140), (60, 90), 0, 0, 360,
                          (20, 20, 20), 3)

        self.assertIsNotNone(rings.fit_ring_center(round_frame, item))
        stats = {}
        self.assertIsNone(rings.fit_ring_center(flat_frame, item, stats=stats))
        self.assertEqual(stats["failure"], "axis_ratio")

    def test_dashed_outer_edge_is_recovered_from_inner_ellipse(self):
        frame = rings.np.full((240, 240, 3), 245, dtype=rings.np.uint8)
        rings.cv2.circle(frame, (120, 120), 55, (20, 20, 20), 2)
        for start in range(0, 360, 30):
            rings.cv2.ellipse(
                frame, (120, 120), (65, 65), 0, start, start + 17,
                (20, 20, 20), 2,
            )

        stats = {}
        fit = rings.fit_ring_center(
            frame, detection("2", (120, 120), diameter=145), stats=stats
        )

        self.assertIsNotNone(fit)
        self.assertGreater(fit["model"]["outline_radius"], 62)
        self.assertLess(fit["model"]["radius"], 62)
        self.assertLess(math.dist(fit["center"], (120, 120)), 2.0)
        self.assertLessEqual(stats["ellipse_fits"], rings.RING_MAX_ELLIPSE_FITS)

    def test_widely_spaced_outer_edge_is_not_replaced_by_inner_ring(self):
        frame = rings.np.full((300, 300, 3), 245, dtype=rings.np.uint8)
        for radius in (35, 55):
            rings.cv2.circle(frame, (150, 150), radius, (20, 20, 20), 3)
        for start in range(0, 360, 30):
            rings.cv2.ellipse(
                frame, (150, 150), (90, 90), 0, start, start + 18,
                (20, 20, 20), 2,
            )

        fit = rings.fit_ring_center(
            frame, detection("2", (150, 150), diameter=240)
        )

        self.assertIsNotNone(fit)
        self.assertGreater(fit["model"]["outline_radius"], 85)
        self.assertLess(math.dist(fit["center"], (150, 150)), 2.0)

    def test_verified_outer_outline_wins_over_inner_ring_count(self):
        def model(radius, outlined):
            ellipse = ((66.0, 66.0), (2 * radius, 2 * radius), 0.0)
            return {
                "center": (66.0, 66.0), "radius": radius,
                "residual_px": 0.2, "coverage": 0.8,
                "ellipse": ellipse,
                "outline_ellipse": ellipse if outlined else None,
                "outline_radius": radius if outlined else None,
            }

        outer = model(50.0, True)
        inner = model(35.0, False)
        frame = rings.np.full((300, 300, 3), 245, dtype=rings.np.uint8)
        with patch.object(rings, "_ellipse_candidates", return_value=[outer, inner]):
            with patch.object(
                rings, "_count_concentric_rings",
                side_effect=lambda item, _: 1 if item is outer else 2,
            ):
                fit = rings.fit_ring_center(
                    frame, detection("2", (150, 150), diameter=240)
                )

        self.assertIs(fit["model"], outer)
        self.assertGreater(fit["model"]["outline_radius"], 95)

    def test_per_roi_ellipse_fit_count_is_bounded(self):
        frame = rings.np.full((240, 240, 3), 245, dtype=rings.np.uint8)
        for radius in (35, 45, 55):
            rings.cv2.circle(frame, (120, 120), radius, (20, 20, 20), 2)

        stats = {}
        with patch.object(rings.cv2, "fitEllipse", wraps=rings.cv2.fitEllipse) as fit:
            with patch.object(
                rings, "_extend_to_dashed_outer_edge",
                wraps=rings._extend_to_dashed_outer_edge,
            ) as outer_scan:
                result = rings.fit_ring_center(
                    frame, detection("2", (120, 120), diameter=130), stats=stats
                )

        self.assertIsNotNone(result)
        self.assertLessEqual(fit.call_count, rings.RING_MAX_ELLIPSE_FITS)
        self.assertLessEqual(outer_scan.call_count, 1)
        self.assertGreaterEqual(stats["preprocess_seconds"], 0.0)
        self.assertGreaterEqual(stats["candidates_seconds"], 0.0)

    def test_wrong_background_contour_is_rejected_before_fitting(self):
        contours = [
            rings.np.array(
                [
                    [[int(round(cx + radius * math.cos(angle))),
                      int(round(cy + radius * math.sin(angle)))]]
                    for angle in (2 * math.pi * index / 24 for index in range(24))
                ],
                dtype=rings.np.int32,
            )
            for cx, cy, radius in ((180, 180, 65), (100, 100, 55))
        ]
        with patch.object(rings.cv2, "findContours", return_value=(contours, None)):
            with patch.object(rings.cv2, "fitEllipse", wraps=rings.cv2.fitEllipse) as fit:
                models = rings._ellipse_candidates(
                    rings.np.zeros((200, 200), dtype=rings.np.uint8),
                    (0, 0),
                    detection("2", (100, 100), diameter=150),
                )

        self.assertEqual(fit.call_count, 1)
        self.assertTrue(models)
        self.assertLess(math.dist(models[0]["center"], (100, 100)), 1.0)

    def test_large_contour_needs_no_redundant_arc_length_call(self):
        noise = [
            rings.np.array(
                [[[x, 5]], [[x + 1, 5]], [[x + 2, 6]], [[x + 1, 7]], [[x, 7]]],
                dtype=rings.np.int32,
            )
            for x in range(50)
        ]
        circle = rings.np.array(
            [
                [[int(round(100 + 55 * math.cos(angle))),
                  int(round(100 + 55 * math.sin(angle)))]]
                for angle in (2 * math.pi * index / 48 for index in range(48))
            ],
            dtype=rings.np.int32,
        )
        with patch.object(rings.cv2, "findContours", return_value=(noise + [circle], None)):
            with patch.object(rings.cv2, "arcLength", wraps=rings.cv2.arcLength) as arc:
                models = rings._ellipse_candidates(
                    rings.np.zeros((200, 200), dtype=rings.np.uint8),
                    (0, 0), detection("2", (100, 100), diameter=130),
                )

        self.assertTrue(models)
        self.assertEqual(arc.call_count, 0)

    def test_small_contour_still_uses_arc_length_when_bounds_are_inconclusive(self):
        contour = rings.np.array(
            [
                [[int(round(30 + 5 * math.cos(angle))),
                  int(round(30 + 5 * math.sin(angle)))]]
                for angle in (2 * math.pi * index / 24 for index in range(24))
            ], dtype=rings.np.int32,
        )
        with patch.object(rings.cv2, "findContours", return_value=([contour], None)):
            with patch.object(rings.cv2, "arcLength", wraps=rings.cv2.arcLength) as arc:
                rings._ellipse_candidates(
                    rings.np.zeros((60, 60), dtype=rings.np.uint8),
                    (0, 0), detection("2", (30, 30), diameter=30),
                )
        self.assertEqual(arc.call_count, 1)

    def test_compressed_contour_uses_arc_length_not_point_count(self):
        item = detection("2", (100, 100), diameter=130)
        contour = rings.np.array(
            [
                [[int(round(100 + 50 * math.cos(angle))),
                  int(round(100 + 50 * math.sin(angle)))]]
                for angle in (2 * math.pi * index / 24 for index in range(24))
            ],
            dtype=rings.np.int32,
        )
        self.assertLess(len(contour), 0.45 * item["diameter"])
        self.assertGreater(rings.cv2.arcLength(contour, True), item["diameter"])

        with patch.object(rings.cv2, "findContours", return_value=([contour], None)):
            models = rings._ellipse_candidates(
                rings.np.zeros((200, 200), dtype=rings.np.uint8),
                (0, 0),
                item,
            )

        self.assertTrue(models)
        self.assertLess(math.dist(models[0]["center"], (100, 100)), 1.0)

    def test_roi_expands_ten_percent_and_clips_at_image_edge(self):
        item = rings.make_detection("1", 0, 100, 100, 180, 0.9)

        self.assertEqual(rings.build_ring_roi(item, 640, 480), (0, 91, 105, 289))

    def test_nearly_round_rings_with_digits_and_clipped_outer_rim(self):
        cv2 = rings.cv2
        np = rings.np
        image = np.full((400, 640, 3), 245, dtype=np.uint8)
        expected = {"1": (68, 200), "2": (320, 200), "3": (590, 200)}

        for label, center in expected.items():
            for axes in ((55, 65), (66, 78), (78, 92), (92, 108)):
                cv2.ellipse(image, center, axes, 4, 0, 360, (20, 20, 20), 2)
            cv2.putText(
                image,
                label,
                (center[0] - 18, center[1] + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.8,
                (0, 0, 0),
                3,
            )

        boxes = {
            "1": rings.make_detection("1", 0, 90, 150, 220, 0.9),
            "2": rings.make_detection("2", 242, 90, 156, 220, 0.9),
            "3": rings.make_detection("3", 510, 90, 130, 220, 0.9),
        }
        # Break one outer rim; the largest remaining qualified ellipse still locates it.
        cv2.ellipse(image, expected["2"], (92, 108), 4, 5, 55, (245, 245, 245), 5)

        for label, item in boxes.items():
            fit = rings.fit_ring_center(image, item)
            self.assertIsNotNone(fit, label)
            self.assertGreaterEqual(fit["num_rings"], 2, label)
            self.assertLess(math.dist(fit["center"], expected[label]), 3.0, label)

        original_scale = rings.RING_PROCESS_SCALE
        try:
            rings.RING_PROCESS_SCALE = 1.0
            full_size_center = rings.fit_ring_center(image, boxes["2"])["center"]
        finally:
            rings.RING_PROCESS_SCALE = original_scale
        half_size_center = rings.fit_ring_center(image, boxes["2"])["center"]
        self.assertLess(math.dist(full_size_center, half_size_center), 2.0)


class FakeDetector:
    labels = ["1", "2", "3"]

    def __init__(self, centers):
        self.centers = centers
        self.calls = 0

    def detect(self, image, conf_th, iou_th):
        self.calls += 1
        return [
            type(
                "Detection",
                (),
                {
                    "class_id": int(label) - 1,
                    "x": center[0] - 65,
                    "y": center[1] - 65,
                    "w": 130,
                    "h": 130,
                    "score": 0.9,
                },
            )()
            for label, center in self.centers.items()
        ]


class RingTrackTests(unittest.TestCase):
    @staticmethod
    def model(radius, outlined=True):
        ellipse = ((100.0, 100.0), (2.0 * radius, 2.0 * radius), 0.0)
        return {
            "center": (100.0, 100.0),
            "radius": radius,
            "residual_px": 0.3,
            "coverage": 0.9,
            "ellipse": ellipse,
            "outline_ellipse": ellipse if outlined else None,
            "outline_radius": radius if outlined else None,
        }

    def test_sticks_to_same_stroke_edge_and_smooths_outline(self):
        track = rings.RingTrack("2", self.model(100.0), box_diameter=220)
        chosen = track.match(
            [self.model(102.0), self.model(100.2), self.model(80.0)],
            (100.0, 100.0),
        )

        self.assertAlmostEqual(chosen["radius"], 100.2)
        track.accept(chosen)
        ellipse = track.display_ellipse((101.0, 100.0))
        self.assertEqual(ellipse[0], (101.0, 100.0))
        self.assertLess(ellipse[1][0], chosen["ellipse"][1][0])
        self.assertGreater(ellipse[1][0], 200.0)

    def test_switches_back_to_outer_when_it_reappears(self):
        track = rings.RingTrack("2", self.model(100.0), box_diameter=220)
        track.accept(self.model(80.0))

        chosen = track.match(
            [self.model(101.0), self.model(80.0)], (100.0, 100.0)
        )

        self.assertAlmostEqual(chosen["radius"], 101.0)

    def test_inner_ring_keeps_center_without_drawing_outer_outline(self):
        track = rings.RingTrack("2", self.model(100.0), box_diameter=220)
        inner = self.model(88.0, outlined=False)
        self.assertIs(track.match([inner], (100.0, 100.0)), inner)
        track.accept(inner)
        self.assertIsNone(track.display_ellipse((100.0, 100.0)))
        self.assertAlmostEqual(track.outer_hint, 100.0)

    def test_outlier_outline_is_not_drawn_or_used_for_radius_update(self):
        track = rings.RingTrack("2", self.model(100.0), box_diameter=220)
        outlier = self.model(124.0)

        track.accept(outlier)

        self.assertAlmostEqual(track.radius, 124.0)
        self.assertAlmostEqual(track.outer_hint, 100.0)
        self.assertIsNone(track.display_ellipse((100.0, 100.0)))

    def test_alternating_outer_edges_do_not_make_outline_breathe(self):
        track = rings.RingTrack("2", self.model(100.0), box_diameter=220)
        displayed = []
        raw_axes = []
        for radius in (100.0, 102.0) * 15:
            model = self.model(radius)
            raw_axes.append(model["ellipse"][1][0])
            track.accept(model)
            displayed.append(track.display_ellipse((100.0, 100.0))[1][0])

        self.assertLess(
            statistics.pstdev(displayed[10:]),
            statistics.pstdev(raw_axes[10:]) * 0.2,
        )


@unittest.skipUnless(
    rings.cv2 is not None and rings.np is not None,
    "OpenCV and NumPy are required for tracking tests",
)
class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.centers = {"1": (100, 200), "2": (320, 200), "3": (540, 200)}
        self.detector = FakeDetector(dict(self.centers))
        self.tracker = rings.RingTracker()

    def frame(self, visible=None, centers=None):
        visible = visible or {label: (35, 55) for label in self.centers}
        centers = centers or self.centers
        frame = rings.np.full((400, 640, 3), 245, dtype=rings.np.uint8)
        for label, radii in visible.items():
            for radius in radii:
                rings.cv2.circle(frame, centers[label], radius, (20, 20, 20), 2)
        return frame

    def run_frame(self, frame, render=False):
        return rings.process_frame(
            frame.copy(),
            self.detector,
            self.tracker,
            None,
            render,
            image_factory=lambda source: source,
        )

    def test_native_frame_outputs_native_coordinates(self):
        centers = {"1": (180, 360), "2": (640, 360), "3": (1100, 360)}
        detector = FakeDetector(centers)
        frame = rings.np.full((720, 1280, 3), 245, dtype=rings.np.uint8)
        for center in centers.values():
            rings.cv2.circle(frame, center, 55, (20, 20, 20), 2)

        _, result = rings.process_frame(
            frame, detector, rings.RingTracker(), None, False,
            image_factory=lambda source: source,
        )

        self.assertEqual(result["frame_size"], (1280, 720))
        self.assertLessEqual(math.dist(result["center"], (640, 360)), 2.0)
        self.assertEqual(result["offset"],
                         (result["center"][0] - 640, result["center"][1] - 360))

    def test_every_frame_runs_yolo_and_locates_outer_ring(self):
        frame = self.frame()
        _, first = self.run_frame(frame)
        _, second = self.run_frame(frame)

        self.assertEqual(self.detector.calls, 2)
        self.assertTrue(first["yolo_ran"])
        self.assertTrue(second["yolo_ran"])
        self.assertEqual(first["mode"], rings.MODE_LINE_CORRECTED)
        self.assertTrue(second["found"])
        self.assertTrue(
            all(first["ring_fits"][label]["source"] == "one_ring" for label in self.centers)
        )
        self.assertGreater(self.tracker.tracks["2"].radius, 50)

    def test_inner_only_keeps_center_without_outer_outline(self):
        single = self.frame({"1": (35, 55), "2": (35,), "3": (35, 55)})
        _, first = self.run_frame(single)
        _, second = self.run_frame(single)
        _, recovered = self.run_frame(self.frame())

        self.assertEqual(first["ring_fits"]["2"]["source"], "one_ring")
        self.assertFalse(first["ring_fits"]["2"]["outer_outline"])
        self.assertEqual(second["ring_fits"]["2"]["source"], "one_ring")
        self.assertFalse(second["ring_fits"]["2"]["outer_outline"])
        self.assertEqual(recovered["ring_fits"]["2"]["source"], "one_ring")
        self.assertGreater(self.tracker.tracks["2"].radius, 50)
        self.assertEqual(self.detector.calls, 3)

    def test_outer_ring_alone_stays_locked_until_inner_returns(self):
        self.run_frame(self.frame())
        outer_only = self.frame({"1": (35, 55), "2": (55,), "3": (35, 55)})
        _, surviving = self.run_frame(outer_only)
        _, recovered = self.run_frame(self.frame())

        self.assertTrue(surviving["found"])
        self.assertEqual(surviving["ring_fits"]["2"]["source"], "one_ring")
        self.assertEqual(recovered["ring_fits"]["2"]["source"], "one_ring")
        self.assertGreater(self.tracker.tracks["2"].radius, 50)
        self.assertEqual(self.detector.calls, 3)

    def test_two_frame_prediction_expires_while_yolo_continues(self):
        self.run_frame(self.frame())
        missing = self.frame({"1": (35, 55), "3": (35, 55)})
        _, first = self.run_frame(missing)
        _, second = self.run_frame(missing)
        _, third = self.run_frame(missing)
        _, fourth = self.run_frame(missing)

        self.assertEqual(self.detector.calls, 5)
        self.assertTrue(first["yolo_ran"])
        self.assertTrue(second["yolo_ran"])
        self.assertTrue(third["yolo_ran"])
        self.assertTrue(fourth["yolo_ran"])
        self.assertEqual(second["mode"], "predicted_2")
        self.assertFalse(second["found"])
        self.assertIsNone(second["center"])
        self.assertIsNotNone(second["predicted_center"])
        self.assertEqual(third["mode"], rings.MODE_MISSING_2)
        self.assertEqual(fourth["mode"], rings.MODE_MISSING_2)
        self.assertIsNone(fourth["predicted_center"])

    def test_reacquisition_resets_only_lost_class(self):
        self.run_frame(self.frame())
        track_1 = self.tracker.tracks["1"]
        track_3 = self.tracker.tracks["3"]
        missing = self.frame({"1": (35, 55), "3": (35, 55)})
        self.run_frame(missing)
        self.run_frame(missing)
        moved = dict(self.centers, **{"2": (400, 200)})
        self.detector.centers = moved
        _, result = self.run_frame(self.frame(centers=moved))

        self.assertTrue(result["yolo_ran"])
        self.assertEqual(self.detector.calls, 4)
        self.assertIs(self.tracker.tracks["1"], track_1)
        self.assertIs(self.tracker.tracks["3"], track_3)
        self.assertEqual(result["ring_fits"]["2"]["source"], "one_ring")
        self.assertLess(abs(result["center"][0] - 400), 3)
        self.assertTrue(result["detections"]["1"][0]["selected"])
        self.assertTrue(result["detections"]["2"][0]["selected"])

    def test_wrong_class_box_cannot_steal_a_healthy_track(self):
        self.run_frame(self.frame())
        missing = self.frame({"1": (35, 55), "3": (35, 55)})
        self.run_frame(missing)
        self.run_frame(missing)
        track_1 = self.tracker.tracks["1"]
        self.detector.centers["2"] = self.centers["1"]
        _, result = self.run_frame(missing)

        self.assertTrue(result["yolo_ran"])
        self.assertFalse(result["found"])
        self.assertFalse(result["detections"]["2"][0]["selected"])
        self.assertIs(self.tracker.tracks["1"], track_1)

    def test_slow_motion_follows_current_yolo_roi(self):
        self.run_frame(self.frame())
        result = None
        for shift in (4, 8, 12, 16, 20):
            moved = {label: (center[0] + shift, center[1]) for label, center in self.centers.items()}
            self.detector.centers = moved
            _, result = self.run_frame(self.frame(centers=moved))

        self.assertEqual(self.detector.calls, 6)
        self.assertTrue(result["found"])
        self.assertLess(abs(result["center"][0] - 340), 7)

    def test_yolo_box_jitter_does_not_drop_a_stationary_ring(self):
        frame = self.frame()
        self.run_frame(frame)
        self.detector.centers["2"] = (self.centers["2"][0] + 45, self.centers["2"][1])

        _, result = self.run_frame(frame)

        self.assertTrue(result["found"])
        self.assertEqual(result["ring_fits"]["2"]["source"], "one_ring")
        self.assertLess(abs(result["raw_center"][0] - self.centers["2"][0]), 3)

    def test_far_yolo_box_does_not_steal_visible_ring(self):
        frame = self.frame()
        self.run_frame(frame)
        self.detector.centers["2"] = (self.centers["2"][0] + 80, self.centers["2"][1])

        _, result = self.run_frame(frame)

        self.assertTrue(result["found"])
        self.assertEqual(result["ring_fits"]["2"]["source"], "one_ring")
        self.assertLess(abs(result["raw_center"][0] - self.centers["2"][0]), 3)
        self.assertFalse(result["detections"]["2"][0]["selected"])

    def test_real_45_pixel_motion_remains_measured(self):
        self.run_frame(self.frame())
        moved = {label: (center[0] + 45, center[1]) for label, center in self.centers.items()}
        self.detector.centers = moved

        _, result = self.run_frame(self.frame(centers=moved))

        self.assertTrue(result["found"])
        self.assertEqual(result["ring_fits"]["2"]["source"], "one_ring")
        self.assertLess(abs(result["raw_center"][0] - moved["2"][0]), 4)

    def test_camera_shake_keeps_all_tracks_and_catches_up_quickly(self):
        frame = self.frame()
        for _ in range(20):
            self.run_frame(frame)

        moved = {label: (center[0] + 30, center[1]) for label, center in self.centers.items()}
        self.detector.centers = moved
        _, first = self.run_frame(self.frame(centers=moved))
        _, second = self.run_frame(self.frame(centers=moved))
        _, third = self.run_frame(self.frame(centers=moved))

        self.assertEqual(self.detector.calls, 23)
        self.assertTrue(all(first["ring_fits"][label]["source"] == "one_ring" for label in self.centers))
        self.assertGreaterEqual(first["raw_center"][0], 342)
        self.assertLessEqual(abs(third["raw_center"][0] - 350), 3)
        self.assertLessEqual(second["raw_center"][0], third["raw_center"][0])

    def test_one_frame_small_center_error_does_not_snap_filter(self):
        frame = self.frame()
        for _ in range(20):
            self.run_frame(frame)
        shifted = dict(self.centers, **{"2": (328, 200)})
        self.detector.centers = shifted

        _, result = self.run_frame(self.frame(centers=shifted))

        self.assertTrue(result["found"])
        self.assertLess(result["raw_center"][0] - 320, 5)

    def test_small_stationary_jitter_remains_smoothed(self):
        shifts = [0, 3, -2, 2, -3, 1, -1, 3, -3, 0] * 3
        filtered = []
        for shift in shifts:
            centers = {
                label: (center[0] + shift, center[1])
                for label, center in self.centers.items()
            }
            self.detector.centers = centers
            _, result = self.run_frame(self.frame(centers=centers))
            filtered.append(result["raw_center"][0])

        self.assertEqual(self.detector.calls, len(shifts))
        self.assertLess(
            statistics.pstdev(filtered[10:]),
            statistics.pstdev(shifts[10:]) * 0.7,
        )

    def test_inner_only_motion_keeps_measured_center(self):
        visible = {"1": (35, 55), "2": (35,), "3": (35, 55)}
        for _ in range(20):
            self.run_frame(self.frame(visible))
        moved = {label: (center[0] + 30, center[1]) for label, center in self.centers.items()}
        self.detector.centers = moved
        _, first = self.run_frame(self.frame(visible, moved))
        _, second = self.run_frame(self.frame(visible, moved))

        self.assertEqual(self.detector.calls, 22)
        self.assertTrue(first["found"])
        self.assertTrue(second["found"])
        self.assertFalse(first["ring_fits"]["2"]["outer_outline"])

    def test_failed_fit_uses_only_one_roi_per_label(self):
        self.run_frame(self.frame())
        real_fit = rings.fit_ring_center
        calls = []

        def fit_with_one_miss(frame, item, **kwargs):
            calls.append(item["label"])
            if item["label"] == "2":
                return None
            return real_fit(frame, item, **kwargs)

        with patch.object(rings, "fit_ring_center", side_effect=fit_with_one_miss):
            _, result = self.run_frame(self.frame())

        self.assertEqual(calls, ["1", "2", "3"])
        self.assertEqual(result["ring_fits"]["2"]["source"], "prediction")
        self.assertTrue(result["yolo_ran"])

    def test_predicted_endpoint_never_corrects_middle(self):
        self.run_frame(self.frame())
        missing_1 = self.frame({"2": (35, 55), "3": (35, 55)})
        output, result = self.run_frame(missing_1, render=True)

        self.assertTrue(result["found"])
        self.assertEqual(result["mode"], rings.MODE_RAW_2_FALLBACK)
        self.assertEqual(result["ring_fits"]["1"]["source"], "prediction")
        self.assertEqual(tuple(output[200, 210]), (245, 245, 245))

    def test_collinearity_corrects_middle_only_with_three_measurements(self):
        moved = dict(self.centers, **{"2": (320, 207)})
        self.detector.centers = moved
        _, result = self.run_frame(self.frame(centers=moved))

        self.assertEqual(result["mode"], rings.MODE_LINE_CORRECTED)
        self.assertLessEqual(abs(result["center"][1] - 200), 1)
        self.assertAlmostEqual(result["line_error_px"], 7.0, delta=2.0)

    def test_predicted_target_draws_cross_but_no_line(self):
        output, result = self.run_frame(self.frame(), render=True)
        for label, center in self.centers.items():
            self.assertEqual(tuple(output[center[1], center[0]]), rings.TARGET_COLORS[label])
            color_pixels = rings.np.all(output == rings.TARGET_COLORS[label], axis=2)
            self.assertGreater(int(color_pixels.sum()), 100)
        self.assertEqual(tuple(output[200, 210]), (255, 255, 255))

        missing = self.frame({"1": (35, 55), "3": (35, 55)})
        output, result = self.run_frame(missing, render=True)
        self.assertEqual(result["mode"], "predicted_2")
        self.assertEqual(tuple(output[200, 210]), (245, 245, 245))
        self.assertNotEqual(tuple(output[200, 320]), rings.TARGET_COLORS["2"])


class LatestFrameCaptureTests(unittest.TestCase):
    class FakeCamera:
        def __init__(self):
            self.frames = queue.Queue()
            self.releases = 0

        def read(self):
            return self.frames.get(timeout=0.2)

        def release(self):
            self.releases += 1
            self.frames.put((False, None))

    def wait_for_reads(self, capture, count):
        deadline = time.monotonic() + 1.0
        while capture.stats()[0] < count and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertGreaterEqual(capture.stats()[0], count)

    def test_returns_latest_frame_and_counts_overwritten_frames(self):
        camera = self.FakeCamera()
        capture = rings.LatestFrameCapture(camera, "first")
        try:
            for frame in ("second", "third", "fourth"):
                camera.frames.put((True, frame))
            self.wait_for_reads(capture, 4)
            sequence, frame, age, wait, skipped = capture.read_latest(0)
            self.assertEqual((sequence, frame, skipped), (4, "fourth", 3))
            self.assertGreaterEqual(age, 0.0)
            self.assertGreaterEqual(wait, 0.0)
            self.assertIsNone(capture.read_latest(sequence, timeout=0.01))
        finally:
            capture.close()

    def test_read_failure_is_reported(self):
        camera = self.FakeCamera()
        capture = rings.LatestFrameCapture(camera, "first")
        try:
            camera.frames.put((False, None))
            self.wait_for_reads(capture, 2)
            with self.assertRaisesRegex(RuntimeError, "no frame"):
                capture.read_latest(1)
        finally:
            capture.close()

    def test_close_stops_reader_and_releases_camera_once(self):
        camera = self.FakeCamera()
        capture = rings.LatestFrameCapture(camera, "first")
        capture.close()
        capture.close()
        self.assertFalse(capture._thread.is_alive())
        self.assertEqual(camera.releases, 1)


class FrameRateTests(unittest.TestCase):
    def test_window_reports_completed_loop_rate(self):
        meter = rings.FrameRateMeter(window_seconds=1.0, start_time=0.0)

        for frame_index in range(1, 30):
            self.assertIsNone(meter.tick(frame_index / 30.0))
        fps = meter.tick(1.0)

        self.assertAlmostEqual(fps, 30.0)

    def test_only_completed_frames_count_with_every_third_frame_display(self):
        meter = rings.FrameRateMeter(window_seconds=1.0, start_time=0.0)
        completed = 0
        displayed = 0
        for attempt in range(36):
            if attempt % 6 == 0:  # Failed read or processing exception: no tick.
                continue
            if completed % rings.DISPLAY_INTERVAL == 0:
                displayed += 1
            completed += 1
            meter.tick((attempt + 1) / 36.0)

        self.assertEqual(completed, 30)
        self.assertEqual(displayed, 10)
        self.assertAlmostEqual(meter.fps, 30.0)


if __name__ == "__main__":
    unittest.main()
