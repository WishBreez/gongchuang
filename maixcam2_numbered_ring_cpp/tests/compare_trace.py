"""Compare native C++ ROI results to the original Python code on saved frames.

Runs on a PC with cv2 and numpy. The device application itself needs no Python.
"""

import argparse
import csv
import pathlib
import sys
from types import SimpleNamespace

import cv2

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "maixcam2_numbered_ring_cpp" / "tests" / "reference"))
import maixcam2_numbered_ring as baseline  # noqa: E402


class SavedDetector:
    def __init__(self):
        self.objects = []

    def detect(self, _frame, conf_th=None, iou_th=None):
        return self.objects


def close_float(a, b, tolerance=1.0):
    if a in (None, "") or b in (None, ""):
        return a in (None, "") and b in (None, "")
    return abs(float(a) - float(b)) <= tolerance


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("frames", type=pathlib.Path, help="--save-frames output directory")
    parser.add_argument("trace", type=pathlib.Path, help="--trace CSV path")
    args = parser.parse_args()

    by_frame = {}
    with (pathlib.Path(str(args.trace) + ".boxes.csv")).open(newline="") as file:
        for box in csv.DictReader(file):
            frame = int(box["frame"])
            by_frame.setdefault(frame, []).append(
                SimpleNamespace(
                    x=int(box["x"]), y=int(box["y"]),
                    w=int(box["w"]), h=int(box["h"]), score=float(box["score"]),
                )
            )

    detector = SavedDetector()
    locator = baseline.RingLocator(roi_workers=1)
    checked = 0
    failures = []
    try:
        with args.trace.open(newline="") as file:
            for row in csv.DictReader(file):
                frame_number = int(row["frame"])
                path = args.frames / f"frame_{frame_number:06d}.png"
                if not path.exists():
                    break
                image = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if image is None:
                    failures.append((frame_number, "image unreadable"))
                    continue
                detector.objects = by_frame.get(frame_number, [])
                state = locator.step(image, detector, None, 1.0 / 30.0)
                expected = baseline.build_locator_result(
                    state, image.shape[1], image.shape[0], None
                )
                checked += 1
                if int(row["valid_rings"]) != expected["ring_count"]:
                    failures.append((frame_number, "valid ring count"))
                if bool(int(row["confirmed"])) != expected["confirmed"]:
                    failures.append((frame_number, "confirmation"))
                # The native YOLO fallback intentionally has no Python ROI
                # equivalent. Compare fitted trio centers on those frames.
                if row.get("center_source") != "yolo":
                    point = expected["center"]
                    for name, actual in (
                        ("center_x", None if point is None else point[0]),
                        ("center_y", None if point is None else point[1]),
                    ):
                        if not close_float(row[name], actual):
                            failures.append((frame_number, name))
                for label, prefix in (("1", "left"), ("2", "middle"), ("3", "right")):
                    ring = state["numbered"].get(label)
                    for axis, value in (
                        ("x", None if ring is None else ring["center"][0]),
                        ("y", None if ring is None else ring["center"][1]),
                        ("outer", None if ring is None else ring["model"]["outline_radius"]),
                    ):
                        if not close_float(row[f"{prefix}_{axis}"], value):
                            failures.append((frame_number, f"{prefix}_{axis}"))
    finally:
        locator.close()

    print(f"frames checked: {checked}; mismatches: {len(failures)}")
    for frame, field in failures[:30]:
        print(f"frame {frame}: {field}")
    if checked == 0:
        raise SystemExit("No matching PNG frames; capture a short trace first")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
