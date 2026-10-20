import signal
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'maixcam2_dual_launcher'))
from main import Launcher


class ChildExit(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux native child exit signals')
    def test_all_native_modes_return_to_menu_with_exit_reason(self):
        for role, target in (('rings', 1), ('disk', 2), ('disk', 3), ('stack', 6), ('home', 7), ('edge', 8), ('edge_tune', None)):
            for result in (0, 255, -signal.SIGSEGV, -signal.SIGABRT, -signal.SIGKILL):
                with self.subTest(role=role, target=target, result=result):
                    launcher = Launcher()
                    launcher.child = Mock()
                    launcher.child.poll.return_value = result
                    launcher.role = role
                    launcher.target = target
                    events = []
                    with patch.object(launcher, 'stop_child', side_effect=lambda: events.append('reap')), \
                            patch.object(launcher, 'start_menu', side_effect=lambda: events.append('menu')), \
                            patch.object(launcher, 'select') as select, patch('builtins.print') as log:
                        self.assertTrue(launcher.poll_child())
                        self.assertEqual(events, ['reap', 'menu'])
                        select.assert_not_called()
                        self.assertEqual(log.call_args.args[:4], ('Program exited:', result, 'mode=', role))
                        self.assertIn('target=unknown' if target is None else 'target=0x%02X' % target, log.call_args.args)
                        self.assertTrue(log.call_args.args[-1])


if __name__ == '__main__':
    unittest.main()
