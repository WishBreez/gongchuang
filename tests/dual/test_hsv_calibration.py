import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "maixcam2_dual_launcher"))
import main


class HsvCalibration(unittest.TestCase):
    def command(self, choice):
        with patch("main.Path.is_file", return_value=True), patch("main.Path.is_dir", return_value=True), \
             patch("main.Path.stat", return_value=Mock(st_mode=0)), patch("main.Path.chmod"):
            return main.command_for(choice)[0]

    def test_calibration_and_recognition_share_persistent_config(self):
        calibrate, recognize = self.command(7), self.command(2)
        self.assertIn("--hsv-calibrate", calibrate)
        self.assertNotIn("--serial-port", calibrate)
        for command in (calibrate, recognize):
            self.assertEqual(command[command.index("--material-hsv") + 1], main.MATERIAL_HSV)

    def test_calibration_menu_selection_and_return(self):
        launcher = main.Launcher()
        process = Mock()
        process.poll.return_value = 17
        launcher.child, launcher.role = process, "menu"
        calibration = Mock()
        calibration.poll.return_value = None
        with patch("main.command_for", return_value=(["/fake/white_disk_cpp", "--hsv-calibrate"], {})), \
             patch("main.subprocess.Popen", return_value=calibration):
            self.assertTrue(launcher.poll_child())
        self.assertEqual(launcher.role, "hsv")
        self.assertIsNone(launcher.target)
        calibration.poll.return_value = 0
        with patch.object(launcher, "start_menu") as menu:
            self.assertTrue(launcher.poll_child())
            menu.assert_called_once()


if __name__ == "__main__":
    unittest.main()
