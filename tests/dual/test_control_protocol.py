import binascii
import os
import struct
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "maixcam2_dual_launcher"))
from control_protocol import SerialControl, command_frame, ack_frame, take_commands
from main import Launcher, MaterialControlError

def snapshot_frame(phase=2, kind=1):
    flags = 2 if phase != 1 else 1
    payload = bytes((3, 0x87, 1, flags, 3, flags, 4, flags, 5, phase, kind, int(phase!=0)))
    payload += struct.pack("<QIHII", 123, 10, 4, 8, 50)
    return b"\xA5\x5A" + payload + struct.pack("<H", binascii.crc_hqx(payload, 0xFFFF))


class Commands(unittest.TestCase):
    def test_fragmentation_and_resync(self):
        buffer = bytearray(b"noise\xA5")
        self.assertEqual(take_commands(buffer), [])
        buffer.extend(command_frame(3)[1:4])
        self.assertEqual(take_commands(buffer), [])
        buffer.extend(command_frame(3)[4:])
        corrupt = bytearray(command_frame(2))
        corrupt[-1] ^= 1
        payload = bytes((0x10, 9))
        unsupported = b"\xA5\x5A" + payload + struct.pack("<H", binascii.crc_hqx(payload, 0xFFFF))
        buffer.extend(corrupt + command_frame(1) + unsupported)
        self.assertEqual(take_commands(buffer), [3, 1, 9])
        self.assertEqual(buffer, b"")

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux UART API")
    def test_bidirectional_uart(self):
        import pty
        import select
        master, slave = pty.openpty()
        control = SerialControl(os.ttyname(slave), 115200)
        native = os.open(os.ttyname(slave), os.O_WRONLY | os.O_NOCTTY)
        try:
            os.write(master, command_frame(3))
            self.assertTrue(select.select([control.fd], [], [], 1)[0])
            self.assertEqual(control.poll(), [3])
            telemetry = snapshot_frame(1, 0)
            os.write(native, telemetry)
            control.acknowledge(3, 0)
            expected = telemetry + ack_frame(3, 0)
            received = b""
            while len(received) < len(expected):
                self.assertTrue(select.select([master], [], [], 1)[0])
                received += os.read(master, 1024)
            self.assertEqual(received, expected)
            self.assertEqual(control.poll(), [])
        finally:
            control.close()
            for fd in (native, slave, master):
                os.close(fd)

    def test_restart_order_and_duplicate(self):
        events = []
        old = Mock()
        old.poll.return_value = None
        old.terminate.side_effect = lambda: events.append("terminate")
        old.wait.side_effect = lambda **kwargs: events.append("wait")
        new = Mock()
        new.poll.return_value = None
        launcher = Launcher()
        launcher.child, launcher.role, launcher.target = old, "disk", 2
        def build(choice, stage):
            events.append((choice, stage))
            return ["/fake/white_disk_cpp", "--start-stage", stage], {}
        def spawn(*args, **kwargs):
            events.append("spawn")
            return new
        with patch("main.command_for", side_effect=build), patch("main.subprocess.Popen", side_effect=spawn) as popen:
            launcher.select(3)
            self.assertEqual(events, ["terminate", "wait", (2, "material"), "spawn"])
            self.assertEqual(launcher.target, 3)
            launcher.select(3)
            self.assertEqual(popen.call_count, 1)
            launcher.select(1)
            self.assertEqual(launcher.target, 1)
            self.assertIn((1, "aligning"), events)

    def test_stacking_command_and_process(self):
        frame = command_frame(6)
        self.assertEqual(take_commands(bytearray(frame)), [6])
        process = Mock()
        process.poll.return_value = None
        launcher = Launcher()
        with patch("main.command_for", return_value=(["/fake/numbered_ring_cpp", "--stacking"], {})) as build, \
                patch("main.subprocess.Popen", return_value=process) as spawn:
            launcher.select(6)
            build.assert_called_once_with(3, "aligning")
            self.assertEqual((launcher.role, launcher.target), ("stack", 6))
            launcher.select(6)
            self.assertEqual(spawn.call_count, 1)
            with self.assertRaises(MaterialControlError):
                launcher.select(4)
        menu = Mock()
        menu.poll.return_value = 13
        launcher.child, launcher.role, launcher.target = menu, "menu", 0
        with patch.object(launcher, "stop_child"), patch.object(launcher, "select") as select:
            self.assertTrue(launcher.poll_child())
            select.assert_called_once_with(6)

    def test_stacking_display_interval(self):
        from main import command_for
        with patch("main.Path.is_file", return_value=True), \
                patch("main.Path.is_dir", return_value=True), \
                patch("main.Path.stat", return_value=Mock(st_mode=0)), \
                patch("main.Path.chmod"):
            command, _ = command_for(3)
        self.assertIn("--stacking", command)
        self.assertEqual(command[command.index("--display-interval") + 1], "3")

    def test_stacking_decoder(self):
        text = (ROOT / "docs" / "UPPER_COMPUTER_INTEGRATION.md").read_text(encoding="utf-8")
        code = next(part.split("\x60\x60\x60", 1)[0] for part in text.split("\x60\x60\x60python\n")[1:] if "FRAME_SIZES" in part)
        namespace = {}
        exec(code, namespace)
        payload = bytes((4, 0x83)) + struct.pack("<7h", 260, 345, 640, 350, 1020, 355, 75)
        frame = b"\xA5\x5A" + payload + struct.pack("<H", binascii.crc_hqx(payload, 0xFFFF))
        decoded = namespace["take_frames"](bytearray(frame))
        self.assertEqual(len(decoded), 1)
        self.assertEqual(decoded[0]["mode"], 4)
        self.assertEqual(decoded[0]["points"], [(260, 345), (640, 350), (1020, 355)])
        self.assertTrue(decoded[0]["confirmed"])

    def test_document_decoder(self):
        text = (ROOT / "docs" / "UPPER_COMPUTER_INTEGRATION.md").read_text(encoding="utf-8")
        snippets = [part.split("\x60\x60\x60", 1)[0] for part in text.split("\x60\x60\x60python\n")[1:]]
        namespace = {}
        exec(next(part for part in snippets if "FRAME_SIZES" in part), namespace)
        frames = bytearray(command_frame(3) + ack_frame(3, 0) +
            snapshot_frame(1, 0) +
            bytes.fromhex("A5 5A 02 81 0A 00 F6 FF FF 7F 32 D0"))
        result = namespace["take_frames"](frames)
        self.assertEqual([item["mode"] for item in result], [0x11, 3, 2])
        self.assertEqual(result[1]["confirmation_count"], 5)
        self.assertEqual([item["color"] for item in result[1]["materials"]], ["red", "blue", "green"])

    def test_competition_color_codes_in_live_and_frozen_frames(self):
        document = (ROOT / "docs" / "UPPER_COMPUTER_INTEGRATION.md").read_text(encoding="utf-8")
        scope = {}
        snippets = [part.split("```", 1)[0] for part in document.split("```python\n")[1:]]
        exec(next(part for part in snippets if "FRAME_SIZES" in part), scope)
        expected = {1: "red", 2: "yellow", 3: "blue", 4: "green", 5: "black", 6: "light_blue"}
        self.assertEqual({key: scope["COLOR_NAMES"][key] for key in expected}, expected)
        for ids in ((1, 2, 3), (4, 5, 6), (3, 5, 6)):
            for phase, kind in ((1, 0), (2, 1), (0, 2)):
                frame = bytearray(snapshot_frame(phase, kind))
                for offset, color in zip((4, 6, 8), ids):
                    frame[offset] = color
                frame[-2:] = struct.pack("<H", binascii.crc_hqx(frame[2:-2], 0xFFFF))
                packets = scope["take_frames"](bytearray(ack_frame(3, 0) + frame))
                self.assertEqual([packet["mode"] for packet in packets], [0x11, 3])
                self.assertEqual([item["color"] for item in packets[1]["materials"]],
                                 [expected[color] for color in ids])
                self.assertEqual([item["color_id"] for item in packets[1]["materials"]], list(ids))

    def test_material_controls_keep_process(self):
        import socket
        import threading
        parent, child = socket.socketpair()
        parent.settimeout(1)
        launcher = Launcher()
        process = Mock()
        process.poll.return_value = None
        launcher.child, launcher.role, launcher.target = process, "disk", 3
        launcher.material_control = parent
        received = []
        def native():
            for expected in (4, 5, 5):
                request = child.recv(1)
                received.append(request[0])
                child.sendall(request + snapshot_frame(2 if request[0]==4 else 0, 1 if request[0]==4 else 2))
        worker = threading.Thread(target=native, daemon=True)
        worker.start()
        try:
            with patch("main.subprocess.Popen") as spawn:
                for target in (4, 5, 5):
                    launcher.select(target)
                spawn.assert_not_called()
                process.terminate.assert_not_called()
                self.assertEqual(launcher.target, 3)
                self.assertIs(launcher.child, process)
            worker.join(timeout=1)
            self.assertFalse(worker.is_alive())
            self.assertEqual(received, [4, 5, 5])
            launcher.target = 2
            with self.assertRaises(MaterialControlError) as result:
                launcher.select(4)
            self.assertEqual(result.exception.status, 3)
            process.terminate.assert_not_called()
        finally:
            parent.close()
            child.close()

    def test_snapshot_parser_and_corrupt_stream(self):
        document = (ROOT / "docs" / "UPPER_COMPUTER_INTEGRATION.md").read_text(encoding="utf-8")
        code = next(part.split("\x60\x60\x60", 1)[0] for part in document.split("\x60\x60\x60python\n")[1:] if "FRAME_SIZES" in part)
        namespace = {}
        exec(code, namespace)
        proof = snapshot_frame()
        bad = bytearray(proof)
        bad[-1] ^= 1
        stream = bytearray(b"noise" + bad + ack_frame(4, 0) + proof)
        output = []
        for end in range(0, len(stream), 3):
            if end == 0:
                pending = bytearray()
            pending.extend(stream[end:end+3])
            output.extend(namespace["take_frames"](pending))
        self.assertEqual([frame["mode"] for frame in output], [0x11, 3])
        result = output[1]
        self.assertEqual((result["phase"], result["kind"], result["run_id"]), (2, 1, 123))
        self.assertTrue(result["reference_ready"])
        self.assertEqual(result["image_sequence"], 10)
        self.assertEqual(result["accepted_sequence"], 8)
        self.assertEqual(result["sample_age_ms"], 4)
        self.assertEqual(result["accepted_age_ms"], 50)
        candidate = namespace["decode_frame"](snapshot_frame(1, 0))
        matches = namespace["frozen_matches_candidate"]
        self.assertTrue(matches(candidate, result))
        self.assertFalse(matches(candidate, dict(result, confirmation_count=6)))
        self.assertFalse(matches(candidate, dict(result, run_id=124)))
        self.assertFalse(matches(candidate, dict(result, accepted_sequence=9)))
        self.assertFalse(matches(candidate, dict(result, reference_ready=False)))

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux UART locking")
    def test_concurrent_frames_and_ack_snapshot_are_indivisible(self):
        import pty
        import fcntl
        import threading
        import time
        master, slave = pty.openpty()
        control = SerialControl(os.ttyname(slave), 115200)
        native = os.open(os.ttyname(slave), os.O_WRONLY | os.O_NOCTTY)
        native_frame = snapshot_frame(1, 0)
        unit = ack_frame(4, 0) + snapshot_frame()
        received = bytearray()
        total = 20 * (len(native_frame) + len(unit))
        def read_all():
            while len(received) < total:
                received.extend(os.read(master, 4096))
        def send_native():
            for _ in range(20):
                fcntl.flock(native, fcntl.LOCK_EX)
                try:
                    for byte in native_frame:
                        os.write(native, bytes((byte,)))
                        time.sleep(0)
                finally:
                    fcntl.flock(native, fcntl.LOCK_UN)
        reader = threading.Thread(target=read_all, daemon=True)
        writer = threading.Thread(target=send_native, daemon=True)
        reader.start()
        writer.start()
        try:
            for _ in range(20):
                control.acknowledge(4, 0, snapshot_frame())
            writer.join(3)
            reader.join(3)
            self.assertFalse(writer.is_alive())
            self.assertFalse(reader.is_alive())
            count_native = count_ack = 0
            while received:
                if received.startswith(native_frame):
                    del received[:len(native_frame)]
                    count_native += 1
                else:
                    self.assertTrue(received.startswith(unit))
                    del received[:len(unit)]
                    count_ack += 1
            self.assertEqual((count_native, count_ack), (20, 20))
        finally:
            control.close()
            for fd in (native, slave, master):
                os.close(fd)


if __name__ == "__main__":
    unittest.main()
