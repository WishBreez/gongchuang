"""MaixCAM2 touch menu for rings, disk, stacking and home modes."""

import gc
import os
import signal
import socket
import struct
import binascii
import stat
import subprocess
import sys
import time
from pathlib import Path
from control_protocol import SerialControl, TARGETS


PROJECT = Path(__file__).resolve().parent
CAMERA = "/dev/video0"
MODEL = "/root/models/model_9238.mud"
SERIAL_PORT = "/dev/ttyS4"  # MaixCAM2 UART4: A21 TX, A22 RX.
SERIAL_BAUD = 115200
stop_requested = False


def command_for(choice, start_stage="aligning"):
    if choice in (1, 3):
        folder = PROJECT / "numbered_ring"
        command = [str(folder / "numbered_ring_cpp"), "--camera", CAMERA,
                   "--model", MODEL, "--roi-workers", "1",
                   "--display-interval", "3"]
        if choice == 3:
            command.extend(["--stacking", "--stack-radius-min", "24",
                            "--stack-radius-max", "220"])
    else:
        folder = PROJECT / "white_disk"
        command = [str(folder / "white_disk_cpp"), "--camera", CAMERA,
                   "--display-interval", "3", "--start-stage", start_stage,
                   "--disk-roi", "120,0,1040,720", "--radius-min", "325",
                   "--radius-max", "700"]
    if choice == 4:
        command = [str(folder / "white_disk_cpp"), "--home", "--camera", CAMERA,
                   "--display-interval", "3"]
    if SERIAL_PORT:
        command.extend(["--serial-port", SERIAL_PORT,
                        "--serial-baud", str(SERIAL_BAUD)])
    binary = Path(command[0])
    libraries = folder / "dl_lib"
    if not binary.is_file() or not libraries.is_dir():
        raise FileNotFoundError("Missing native files; run tools/prepare_maixvision.ps1")
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
    environment = os.environ.copy()
    environment["LD_LIBRARY_PATH"] = str(libraries) + ":" + environment.get("LD_LIBRARY_PATH", "")
    return command, environment


def show_menu(screen, image):
    width, height = screen.width(), screen.height()
    canvas = image.Image(width, height, image.Format.FMT_RGB888)
    white = image.Color.from_rgb(245, 245, 245)
    canvas.draw_rect(0, 0, width, height, image.Color.from_rgb(16, 23, 34), -1)
    margin = max(12, width // 28)
    top = max(24, height // 8)
    gap = max(12, width // 24)
    button_width = (width - 2 * margin - gap) // 2
    button_height = (height - top - margin - gap) // 2
    buttons = []
    for index, (number, label, color) in enumerate((
        (1, "RINGS", image.Color.from_rgb(27, 105, 190)),
        (2, "DISK", image.Color.from_rgb(25, 143, 119)),
        (3, "STACK", image.Color.from_rgb(156, 94, 35)),
        (4, "HOME", image.Color.from_rgb(66, 78, 180)),
    )):
        x = margin + (index % 2) * (button_width + gap)
        y = top + (index // 2) * (button_height + gap)
        canvas.draw_rect(x, y, button_width, button_height, color, -1)
        number_scale = max(4, min(width, height) // 65)
        canvas.draw_string(x + button_width // 3,
                           y + button_height // 4,
                           str(number), white, scale=number_scale)
        canvas.draw_string(x + 20, y + button_height - 30,
                           label, white, scale=1.5)
        buttons.append((x, y, button_width, button_height, number))
    screen.show(canvas)
    return buttons


def choose(control_fd=None):
    # This function runs only in the short-lived menu process. The supervisor
    # never imports MaixPy, so it cannot keep the VO display device open.
    from maix import app, display, image, touchscreen
    from maix.peripheral import key

    screen = display.Display()
    touch = touchscreen.TouchScreen()
    menu_key = key.Key(lambda button, state: app.set_exit_flag(True)
                       if button == key.Keys.KEY_OK and
                       state == key.State.KEY_LONG_PRESSED else None)
    try:
        buttons = show_menu(screen, image)
        was_pressed = False
        while not app.need_exit():
            if control_fd is not None:
                try:
                    if os.read(control_fd, 1):
                        return None
                except BlockingIOError:
                    pass
            x, y, pressed = touch.read()
            if pressed and not was_pressed:
                for bx, by, bw, bh, number in buttons:
                    if bx <= x < bx + bw and by <= y < by + bh:
                        return number
            was_pressed = pressed
            time.sleep(0.02)
        return None
    finally:
        touch.close()
        menu_key.close()
        screen.close()
        del touch, menu_key, screen
        gc.collect()


def request_stop(_signum, _frame):
    global stop_requested
    stop_requested = True


def configure_serial_pins():
    if SERIAL_PORT != "/dev/ttyS4":
        return
    # Configure in a short-lived process before opening UART and the menu.
    from maix import err
    from maix.peripheral import pinmap

    for pin, function in (("A21", "UART4_TX"), ("A22", "UART4_RX")):
        err.check_raise(pinmap.set_pin_function(pin, function),
                        "Failed to configure " + pin + " as " + function)


class MaterialControlError(Exception):
    def __init__(self, message, status):
        super().__init__(message)
        self.status = status


class Launcher:
    def __init__(self):
        self.child = None
        self.role = None
        self.target = None
        self.control_writer = None
        self.material_control = None
        self.last_control_snapshot = None

    def stop_child(self):
        if self.child is not None:
            if self.child.poll() is None:
                if self.role == "menu":
                    try:
                        os.write(self.control_writer, b"\x00")
                    except OSError:
                        self.child.terminate()
                else:
                    self.child.terminate()
            try:
                self.child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.child.kill()
                self.child.wait()
        if self.control_writer is not None:
            os.close(self.control_writer)
        if self.material_control is not None:
            self.material_control.close()
            self.material_control = None
        self.child = self.role = self.target = self.control_writer = None

    def start_menu(self):
        self.stop_child()
        reader, writer = os.pipe()
        os.set_blocking(reader, False)
        try:
            self.child = subprocess.Popen(
                [sys.executable, str(PROJECT / "main.py"), "--menu", "--control-fd", str(reader)],
                cwd=str(PROJECT), pass_fds=(reader,))
            self.role, self.control_writer = "menu", writer
            self.target = 0
        except Exception:
            os.close(writer)
            raise
        finally:
            os.close(reader)

    def select(self, target):
        if target not in TARGETS:
            raise ValueError("unsupported target")
        self.last_control_snapshot = None
        alive = self.child is not None and self.child.poll() is None
        if target in (4, 5):
            if not alive or self.target != 3 or self.material_control is None:
                raise MaterialControlError("material program is not running", 3)
            request = bytes((target,))
            try:
                self.material_control.sendall(request)
                response = bytearray()
                while len(response) < 39:
                    part = self.material_control.recv(39 - len(response))
                    if not part:
                        raise OSError("material control connection closed")
                    response.extend(part)
                snapshot = bytes(response[1:])
                expected_kind = 1 if target == 4 else 2
                if response[:1] != request or snapshot[:3] != b"\xA5\x5A\x03" or \
                        snapshot[12] != expected_kind or \
                        struct.unpack_from("<H", snapshot, 36)[0] != binascii.crc_hqx(snapshot[2:36], 0xFFFF):
                    raise OSError("invalid material control snapshot")
                if target == 4 and snapshot[11] != 2:
                    raise OSError("material program did not freeze")
                self.last_control_snapshot = snapshot
            except OSError as exc:
                # Stop on an uncertain control outcome; a late acknowledgment
                # must never be mistaken for a later freeze/resume operation.
                self.stop_child()
                raise MaterialControlError(str(exc), 2) from exc
            return
        if target == 0:
            if not alive or self.role != "menu":
                self.start_menu()
            return
        if alive and self.target == target:
            return
        self.stop_child()
        stage = "material" if target == 3 else "aligning"
        choice = 4 if target == 7 else (3 if target == 6 else (1 if target == 1 else 2))
        command, environment = command_for(choice, stage)
        child_control = None
        extra = {}
        try:
            if target == 3:
                self.material_control, child_control = socket.socketpair()
                self.material_control.settimeout(5)
                command.extend(["--material-control-fd", str(child_control.fileno())])
                extra["pass_fds"] = (child_control.fileno(),)
            self.child = subprocess.Popen(command, cwd=str(Path(command[0]).parent), env=environment, **extra)
        except Exception:
            self.stop_child()
            raise
        finally:
            if child_control is not None:
                child_control.close()
        self.role = "home" if target == 7 else ("stack" if target == 6 else ("rings" if target == 1 else "disk"))
        self.target = target
        print("Starting:", " ".join(command), flush=True)

    def poll_child(self):
        if self.child is None:
            self.start_menu()
            return True
        result = self.child.poll()
        if result is None:
            return True
        role = self.role
        self.stop_child()
        if role == "menu":
            if result in (11, 12, 13, 14):
                self.select({11: 1, 12: 2, 13: 6, 14: 7}[result])
                return True
            return False
        print("Program exited:", result, flush=True)
        self.start_menu()
        return True


def main():
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    launcher = Launcher()
    serial = None
    try:
        if SERIAL_PORT:
            subprocess.run([sys.executable, str(PROJECT / "main.py"), "--configure-serial"],
                           cwd=str(PROJECT), check=True)
            serial = SerialControl(SERIAL_PORT, SERIAL_BAUD)
        launcher.start_menu()
        while not stop_requested:
            if serial is not None:
                for target in serial.poll():
                    if target not in TARGETS:
                        serial.acknowledge(target, 1)
                        continue
                    try:
                        launcher.select(target)
                        serial.acknowledge(target, 0, launcher.last_control_snapshot)
                    except MaterialControlError as exc:
                        print("Material control failed:", exc, flush=True)
                        serial.acknowledge(target, exc.status)
                    except Exception as exc:
                        print("Mode command failed:", exc, flush=True)
                        serial.acknowledge(target, 2)
                        launcher.start_menu()
            try:
                if not launcher.poll_child():
                    break
            except Exception as exc:
                print("Program startup failed:", exc, flush=True)
                launcher.start_menu()
            time.sleep(0.02)
    finally:
        launcher.stop_child()
        if serial is not None:
            serial.close()


if __name__ == "__main__":
    if sys.argv[1:] == ["--configure-serial"]:
        configure_serial_pins()
    elif sys.argv[1:2] == ["--menu"]:
        control_fd = int(sys.argv[3]) if sys.argv[2:3] == ["--control-fd"] else None
        selected = choose(control_fd)
        sys.exit(10 + selected if selected else 0)
    else:
        main()
