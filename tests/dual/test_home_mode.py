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

class HomeMode(unittest.TestCase):
    def test_uart_command(self):
        self.assertEqual(take_commands(bytearray(command_frame(7))), [7])

    def test_launch_parameters(self):
        with patch('main.Path.is_file', return_value=True), patch('main.Path.is_dir', return_value=True), \
             patch('main.Path.stat', return_value=Mock(st_mode=0)), patch('main.Path.chmod'):
            command, _ = main.command_for(4)
        self.assertIn('--home', command)
        self.assertEqual(command[command.index('--serial-port') + 1], '/dev/ttyS4')
        self.assertEqual(command[command.index('--serial-baud') + 1], '115200')
        self.assertNotIn('--model', command)
        self.assertNotIn('--disk-roi', command)

    def test_mode_and_duplicate(self):
        launcher = main.Launcher()
        process = Mock()
        process.poll.return_value = None
        with patch('main.command_for', return_value=(['/fake/white_disk_cpp', '--home'], {})) as build, \
             patch('main.subprocess.Popen', return_value=process) as spawn:
            launcher.select(7)
            self.assertEqual((launcher.role, launcher.target), ('home', 7))
            build.assert_called_once_with(4, 'aligning')
            launcher.select(7)
            self.assertEqual(spawn.call_count, 1)
            with self.assertRaises(main.MaterialControlError):
                launcher.select(4)

    def test_mode_buttons_and_hsv_layout(self):
        screen, image = Mock(), Mock()
        screen.width.return_value = 640
        screen.height.return_value = 480
        buttons = main.show_menu(screen, image)
        self.assertEqual([p[-1] for p in buttons], [1, 2, 3, 4, 5, 7, 6])
        for x, y, w, h, _ in buttons:
            self.assertTrue(0 <= x < x+w <= 640)
            self.assertTrue(0 <= y < y+h <= 480)
        self.assertEqual(buttons[0][1], buttons[1][1])
        self.assertEqual(buttons[2][1], buttons[3][1])
        self.assertGreater(buttons[2][1], buttons[0][1]+buttons[0][3])
        self.assertLessEqual(buttons[5][1]+buttons[5][3], buttons[0][1])
        self.assertGreater(buttons[4][1],buttons[2][1]+buttons[2][3])

    def test_touch_selection(self):
        launcher = main.Launcher()
        process = Mock()
        process.poll.return_value = 14
        launcher.child, launcher.role = process, 'menu'
        with patch.object(launcher, 'stop_child'), patch.object(launcher, 'select') as select:
            self.assertTrue(launcher.poll_child())
            select.assert_called_once_with(7)

    def test_document_decoder_valid_missing_and_crc(self):
        document = (ROOT / 'docs' / 'UPPER_COMPUTER_INTEGRATION.md').read_text(encoding='utf-8')
        snippets = [part.split('```', 1)[0] for part in document.split('```python\n')[1:]]
        scope = {}
        exec(next(part for part in snippets if 'FRAME_SIZES' in part), scope)
        def frame(state, coordinates):
            payload = bytes((5, state)) + struct.pack('<4h', *coordinates)
            return b'\xA5\x5A' + payload + struct.pack('<H', binascii.crc_hqx(payload, 0xFFFF))
        good = frame(0x81, (230, 359, -410, -1))
        result = scope['decode_frame'](good)
        self.assertEqual((result['x'], result['y'], result['dx'], result['dy']), (230, 359, -410, -1))
        missing = scope['decode_frame'](frame(0, (-32768,)*4))
        self.assertIsNone(missing['x'])
        self.assertFalse(missing['confirmed'])
        corrupt = bytearray(good)
        corrupt[-1] ^= 1
        with self.assertRaises(ValueError):
            scope['decode_frame'](corrupt)
        with self.assertRaises(ValueError):
            scope['decode_frame'](frame(0x81, (230, 359, 0, 0)))
        decoded = scope['take_frames'](bytearray(good + frame(0, (-32768,)*4)))
        self.assertEqual([p['mode'] for p in decoded], [5, 5])

if __name__ == '__main__':
    unittest.main()
