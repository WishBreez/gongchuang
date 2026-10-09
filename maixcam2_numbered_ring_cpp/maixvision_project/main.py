"""MaixVision project entry point for the native numbered-ring program."""

import os
import stat
from pathlib import Path


CAMERA = "/dev/video0"
MODEL = "/root/models/model_9238.mud"
ROI_WORKERS = 1
DISPLAY_INTERVAL = 3
SERIAL_PORT = ""  # Example: "/dev/ttyS1"; leave empty until the port is chosen.
SERIAL_BAUD = 115200

project = Path(__file__).resolve().parent
program = project / "numbered_ring_cpp"
libraries = project / "dl_lib"
if not program.is_file():
    raise FileNotFoundError(
        "numbered_ring_cpp is missing; run tools/prepare_maixvision.ps1 on the PC"
    )
if not libraries.is_dir():
    raise FileNotFoundError(
        "dl_lib is missing; run tools/prepare_maixvision.ps1 on the PC"
    )

program.chmod(program.stat().st_mode | stat.S_IXUSR)
environment = os.environ.copy()
environment["LD_LIBRARY_PATH"] = str(libraries) + ":" + environment.get(
    "LD_LIBRARY_PATH", ""
)
command = [
    str(program),
    "--camera", CAMERA,
    "--model", MODEL,
    "--roi-workers", str(ROI_WORKERS),
    "--display-interval", str(DISPLAY_INTERVAL),
]
if SERIAL_PORT:
    command.extend(["--serial-port", SERIAL_PORT, "--serial-baud", str(SERIAL_BAUD)])
else:
    print("Telemetry disabled: set SERIAL_PORT in main.py", flush=True)
print("Starting native numbered-ring program:", " ".join(command), flush=True)
os.chdir(project)
os.execve(str(program), command, environment)
