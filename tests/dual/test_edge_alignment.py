import binascii
import struct
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "maixcam2_dual_launcher"))
import main
from control_protocol import command_frame, take_commands


class EdgeAlignment(unittest.TestCase):
    def test_uart_and_launch(self):
        self.assertEqual(take_commands(bytearray(command_frame(8))), [8])
        with patch("main.Path.is_file", return_value=True), patch("main.Path.is_dir", return_value=True), \
             patch("main.Path.stat", return_value=Mock(st_mode=0)), patch("main.Path.chmod"):
            edit, _ = main.command_for(6)
            run, _ = main.command_for(5)
        self.assertIn("--edge-calibrate", edit)
        self.assertIn("--edge-align", run)
        self.assertNotIn("--serial-port", edit)
        for command in (edit, run):
            self.assertEqual(command[command.index("--edge-config") + 1], main.EDGE_CONFIG)
        self.assertEqual(run[run.index("--serial-port") + 1], "/dev/ttyS4")

    def test_uart_select_and_duplicate(self):
        launcher = main.Launcher()
        process = Mock(); process.poll.return_value = None
        with patch("main.command_for", return_value=(["/fake/white_disk_cpp", "--edge-align"], {})) as build, \
             patch("main.subprocess.Popen", return_value=process) as spawn:
            launcher.select(8); launcher.select(8)
        build.assert_called_once_with(5, "aligning")
        self.assertEqual((launcher.role, launcher.target), ("edge", 8))
        self.assertEqual(spawn.call_count, 1)

    def test_menu_selection(self):
        launcher = main.Launcher()
        menu = Mock(); menu.poll.return_value = 16
        launcher.child, launcher.role = menu, "menu"
        with patch("main.command_for", return_value=(["/fake/white_disk_cpp"], {})) as build, \
             patch("main.subprocess.Popen", return_value=Mock()):
            self.assertTrue(launcher.poll_child())
        build.assert_called_once_with(6)
        self.assertEqual(launcher.role, "edge_tune")

    def test_independent_run_menu_selection(self):
        launcher = main.Launcher()
        menu = Mock(); menu.poll.return_value = 15
        launcher.child, launcher.role = menu, "menu"
        with patch.object(launcher, "select") as select:
            self.assertTrue(launcher.poll_child())
        select.assert_called_once_with(8)

    def test_decoder_and_corrupt_stream(self):
        document = (ROOT / "docs" / "UPPER_COMPUTER_INTEGRATION.md").read_text(encoding="utf-8")
        scope = {}
        snippets = [part.split("```", 1)[0] for part in document.split("```python\n")[1:]]
        exec(next(part for part in snippets if "FRAME_SIZES" in part), scope)
        def frame(state, values):
            payload = bytes((6, state)) + struct.pack("<4h", *values)
            return b"\xA5\x5A" + payload + struct.pack("<H", binascii.crc_hqx(payload, 0xFFFF))
        good = frame(0x81, (25, -125, 665, 360))
        decoded = scope["decode_frame"](good)
        self.assertEqual((decoded["normal_offset_px"], decoded["image_angle_deg"]), (25, -1.25))
        self.assertTrue(decoded["measurement_valid"])
        lost = frame(0, (-32768, 32767, -32768, -32768))
        self.assertFalse(scope["decode_frame"](lost)["measurement_valid"])
        horizontal = scope["decode_frame"](frame(0x81, (10, 9000, 640, 350)))
        self.assertEqual(horizontal["image_angle_deg"],90)
        with self.assertRaises(ValueError): scope["decode_frame"](frame(0x81, (10, 9001, 640, 350)))
        seen = frame(1, (-32768, 32767, 665, 360))
        self.assertIsNone(scope["decode_frame"](seen)["normal_offset_px"])
        corrupt = bytearray(good); corrupt[-1] ^= 1
        with self.assertRaises(ValueError): scope["decode_frame"](corrupt)
        self.assertEqual(len(scope["take_frames"](bytearray(corrupt + good + lost))), 2)


if __name__ == "__main__":
    unittest.main()
