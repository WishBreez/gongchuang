import binascii
from pathlib import Path
import re
import struct
import unittest


ROOT = Path(__file__).resolve().parents[2]


class RingReceiver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        document = (ROOT / 'docs/UPPER_COMPUTER_INTEGRATION.md').read_text(encoding='utf-8')
        example = next(block for block in re.findall(r'```python\n(.*?)\n```', document, re.S)
                       if 'def decode_frame(' in block)
        cls.receiver = {}
        exec(compile(example, 'UPPER_COMPUTER_INTEGRATION.md', 'exec'), cls.receiver)

    def test_actual_stack_packets_keep_three_centers_without_confirmation(self):
        # Complete frames captured from the native encoder through a pseudo-terminal.
        for hex_frame, confirmed, points in (
            ('A5 5A 04 03 04 01 5E 01 80 02 D6 01 FC 03 5E 01 FF 7F B3 A7',
             False, [(260,350), (640,470), (1020,350)]),
            ('A5 5A 04 83 04 01 5E 01 80 02 5E 01 FC 03 5E 01 00 00 7D 9C',
             True, [(260,350), (640,350), (1020,350)]),
        ):
            stack = bytes.fromhex(hex_frame)
            ring_payload = bytes((1,)) + stack[3:-2]
            rings = b'\xA5\x5A' + ring_payload + struct.pack('<H', binascii.crc_hqx(ring_payload, 0xFFFF))
            results = [self.receiver['decode_frame'](packet) for packet in (rings, stack)]
            self.assertEqual([result['mode'] for result in results], [1,4])
            for result in results:
                self.assertEqual(result['ring_count'], 3)
                self.assertEqual(result['points'], points)
                self.assertEqual(result['confirmed'], confirmed)
                self.assertEqual(result['yaw_degrees'], 0 if confirmed else None)

    def test_fragmented_mixed_frames_do_not_hide_unconfirmed_centers(self):
        unconfirmed = bytes.fromhex('A5 5A 04 03 04 01 5E 01 80 02 D6 01 FC 03 5E 01 FF 7F B3 A7')
        partial = bytes.fromhex('A5 5A 04 02 04 01 5E 01 80 02 5E 01 00 80 00 80 FF 7F 42 67')
        confirmed = bytes.fromhex('A5 5A 04 83 04 01 5E 01 80 02 5E 01 FC 03 5E 01 00 00 7D 9C')
        acknowledgment = b'\x11\x06\x00'
        ack_frame = b'\xA5\x5A' + acknowledgment + struct.pack('<H', binascii.crc_hqx(acknowledgment, 0xFFFF))
        stream = unconfirmed + ack_frame + partial + confirmed
        for size in (1,2,7,20,64):
            with self.subTest(chunk_size=size):
                buffer = bytearray(b'noise')
                received = []
                for offset in range(0,len(stream),size):
                    buffer.extend(stream[offset:offset+size])
                    received.extend(self.receiver['take_frames'](buffer))
                self.assertEqual([item['mode'] for item in received], [4,17,4,4])
                self.assertEqual([item['ring_count'] for item in received if item['mode']==4], [3,2,3])
                self.assertEqual(received[0]['points'], [(260,350), (640,470), (1020,350)])
                self.assertFalse(received[0]['confirmed'])
                self.assertEqual(buffer, b'')


if __name__ == '__main__':
    unittest.main()
