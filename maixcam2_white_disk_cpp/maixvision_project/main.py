"""MaixVision entry point for the native white-disk and material locator."""

import os
import stat
from pathlib import Path

CAMERA = "/dev/video0"
DISPLAY_INTERVAL = 3
SERIAL_PORT = ""  # Example: "/dev/ttyS1"; use the port wired to your controller.
SERIAL_BAUD = 115200
# Native 1280x720 USB camera coordinates; adjust after viewing saved frames.
DISK_ROI = (120, 0, 1040, 720)
RADIUS_MIN = 325
RADIUS_MAX = 700
# Leave empty for normal operation. Logging and PNG writes affect measured FPS.
TRACE_CSV = ""
SAVE_DIR = ""
SAVE_LIMIT = 30
# Standalone startup stage; runtime UART switching is handled by the dual launcher.
# material: immediately shows the three material ROIs.
START_STAGE = "aligning"

project = Path(__file__).resolve().parent
program = project / "white_disk_cpp"
libraries = project / "dl_lib"
if not program.is_file():
    raise FileNotFoundError("white_disk_cpp missing; run tools/prepare_maixvision.ps1 on PC")
if not libraries.is_dir():
    raise FileNotFoundError("dl_lib missing; run tools/prepare_maixvision.ps1 on PC")
program.chmod(program.stat().st_mode | stat.S_IXUSR)
environment = os.environ.copy()
environment["LD_LIBRARY_PATH"] = str(libraries) + ":" + environment.get("LD_LIBRARY_PATH", "")
command = [str(program), "--camera", CAMERA, "--display-interval", str(DISPLAY_INTERVAL),
           "--start-stage", START_STAGE,
           "--disk-roi", ",".join(map(str, DISK_ROI)),
           "--radius-min", str(RADIUS_MIN), "--radius-max", str(RADIUS_MAX)]
if TRACE_CSV:
    command += ["--trace", str(project / TRACE_CSV)]
if SAVE_DIR:
    command += ["--save-dir", str(project / SAVE_DIR), "--save-limit", str(SAVE_LIMIT)]
if SERIAL_PORT:
    command += ["--serial-port", SERIAL_PORT, "--serial-baud", str(SERIAL_BAUD)]
print("Starting native white-disk program:", " ".join(command), flush=True)
os.chdir(project)
os.execve(str(program), command, environment)
