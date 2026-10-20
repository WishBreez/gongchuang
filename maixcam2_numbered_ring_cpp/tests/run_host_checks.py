"""Build native ROI tests and compare their output with the Python baseline."""

import pathlib
import re
import shlex
import subprocess
import sys
import tempfile

import cv2

PROJECT = pathlib.Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent
sys.path.insert(0, str(PROJECT / "tests" / "reference"))
import maixcam2_numbered_ring as baseline  # noqa: E402


def pair(text):
    return tuple(float(value) for value in text.split(","))


def compare_center(actual, expected):
    if max(abs(a - b) for a, b in zip(actual, expected)) > 1.0:
        raise AssertionError(f"C++ {actual} versus Python {expected}")


def main():
    flags = shlex.split(
        subprocess.check_output(
            ["pkg-config", "--cflags", "--libs", "opencv4"], text=True
        )
    )
    with tempfile.TemporaryDirectory() as directory:
        directory = pathlib.Path(directory)
        executable = directory / "ring_locator_test"
        subprocess.run(
            [
                "g++", "-std=c++17", "-O1", "-Wno-maybe-uninitialized",
                "-I", str(PROJECT / "main" / "src"),
                str(PROJECT / "main" / "src" / "ring_locator.cpp"),
                str(PROJECT / "tests" / "ring_locator_test.cpp"),
                "-o", str(executable), *flags, "-pthread",
            ],
            check=True,
        )
        trio = directory / "trio.png"
        dashed = directory / "dashed.png"
        report = subprocess.check_output(
            [str(executable), str(trio), str(dashed)], text=True
        )
        print(report, end="")
        protocol_executable = directory / "telemetry_protocol_test"
        subprocess.run(
            [
                "g++", "-std=c++17", "-O1", "-Wno-maybe-uninitialized",
                "-I", str(PROJECT / "main" / "src"),
                str(PROJECT / "main" / "src" / "ring_locator.cpp"),
                str(PROJECT / "main" / "src" / "telemetry_protocol.cpp"),
                str(PROJECT / "tests" / "telemetry_protocol_test.cpp"),
                "-o", str(protocol_executable), *flags, "-pthread",
            ],
            check=True,
        )
        print(subprocess.check_output([str(protocol_executable)], text=True), end="")
        serial_executable = directory / "telemetry_serial_test"
        subprocess.run(
            [
                "g++", "-std=c++17", "-O2", "-I", str(PROJECT / "main" / "src"),
                str(PROJECT / "main" / "src" / "telemetry_serial.cpp"),
                str(PROJECT / "tests" / "telemetry_serial_test.cpp"),
                "-o", str(serial_executable), "-lutil",
            ],
            check=True,
        )
        print(subprocess.check_output([str(serial_executable)], text=True), end="")
        frame = cv2.imread(str(trio))
        for label, (x, y) in enumerate(((230, 330), (610, 337), (990, 342)), 1):
            match = re.search(rf"ring{label}=\[([^]]+)\] outer=([\d.]+)", report)
            if not match:
                raise AssertionError(f"missing ring{label} in native test output")
            native_center = pair(match.group(1))
            native_outer = float(match.group(2))
            detection = baseline.make_detection("ring", x - 50, y - 50, 100, 100, .92)
            fitted = baseline.fit_ring_center(frame, detection)
            if fitted is None:
                raise AssertionError(f"Python missed ring{label}")
            compare_center(native_center, fitted["center"])
            python_outer = fitted["model"]["outline_radius"]
            if (python_outer is None) != (native_outer == 0):
                raise AssertionError(f"ring{label} outline availability changed")
            if python_outer is not None and abs(native_outer - python_outer) > 1:
                raise AssertionError(f"ring{label} outline radius changed")
        match = re.search(
            r"dashed center=\[([^]]+)\] outer=([\d.]+) rings=(\d+)", report
        )
        if not match:
            raise AssertionError("missing dashed outer result")
        frame = cv2.imread(str(dashed))
        detection = baseline.make_detection("ring", 70, 70, 100, 100, .9)
        fitted = baseline.fit_ring_center(frame, detection)
        if fitted is None:
            raise AssertionError("Python missed dashed ring")
        compare_center(pair(match.group(1)), fitted["center"])
        if abs(float(match.group(2)) - fitted["model"]["outline_radius"]) > 1:
            raise AssertionError("dashed outer radius changed")
        if int(match.group(3)) != fitted["model"]["num_rings"]:
            raise AssertionError("concentric ring count changed")
        print("Native/Python synthetic ROI parity: OK")


if __name__ == "__main__":
    main()
