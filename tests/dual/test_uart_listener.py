import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "maixcam2_dual_launcher"))
import main
from control_protocol import command_frame


class UartListener(unittest.TestCase):
    def fake_maix(self, events):
        module = types.ModuleType("maix")
        module.comm = Mock()
        module.comm.rm_default_comm_listener.side_effect = lambda: events.append("release")
        module.app = Mock()
        module.app.need_exit.return_value = True
        module.display = Mock()
        module.display.Display.side_effect = lambda: events.append("display") or Mock()
        module.image = Mock()
        module.touchscreen = Mock()
        module.err = Mock()
        peripheral = types.ModuleType("maix.peripheral")
        peripheral.key = Mock()
        peripheral.pinmap = Mock()
        peripheral.pinmap.set_pin_function.side_effect = lambda *args: events.append(args) or 0
        return {"maix": module, "maix.peripheral": peripheral}

    def test_supervisor_releases_preloaded_listener_before_opening_uart(self):
        events = []
        serial = Mock()
        with patch.dict(sys.modules, self.fake_maix(events)), \
                patch("main.subprocess.run", side_effect=lambda *a, **k: events.append("configure")), \
                patch("main.SerialControl", side_effect=lambda *a: events.append("uart") or serial), \
                patch("main.Launcher") as launcher, patch("main.stop_requested", False):
            launcher.return_value.poll_child.return_value = False
            serial.poll.return_value = []
            main.main()
        self.assertEqual(events, ["release", "configure", "uart"])
        serial.close.assert_called_once()

    def test_menu_releases_listener_before_display_initialization(self):
        events = []
        with patch.dict(sys.modules, self.fake_maix(events)), patch("main.show_menu", return_value=[]):
            self.assertIsNone(main.choose())
        self.assertEqual(events, ["release", "display"])

    def test_pin_configuration_releases_listener(self):
        events = []
        with patch.dict(sys.modules, self.fake_maix(events)):
            main.configure_serial_pins()
        self.assertEqual(events, ["release", ("A21", "UART4_TX"), ("A22", "UART4_RX")])

    def test_documented_command_bytes_match_encoder(self):
        document = (ROOT / "docs/UPPER_COMPUTER_INTEGRATION.md").read_text(encoding="utf-8")
        for target in range(9):
            self.assertIn("`" + command_frame(target).hex(" ").upper() + "`", document)


if __name__ == "__main__":
    unittest.main()
