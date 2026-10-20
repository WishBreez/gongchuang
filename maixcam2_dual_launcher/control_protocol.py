"""UART mode commands for the launcher; no Maix multimedia imports."""

import binascii
import os
import struct

HEADER = b"\xA5\x5A"
COMMAND_MODE = 0x10
ACK_MODE = 0x11
TARGETS = {0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08}


def command_frame(target):
    if target not in TARGETS:
        raise ValueError("unsupported target")
    payload = bytes((COMMAND_MODE, target))
    return HEADER + payload + struct.pack("<H", binascii.crc_hqx(payload, 0xFFFF))


def ack_frame(target, status):
    payload = bytes((ACK_MODE, target, status))
    return HEADER + payload + struct.pack("<H", binascii.crc_hqx(payload, 0xFFFF))


def take_commands(buffer):
    targets = []
    while True:
        start = buffer.find(HEADER)
        if start < 0:
            if buffer[-1:] == HEADER[:1]:
                del buffer[:-1]
            else:
                buffer.clear()
            break
        if start:
            del buffer[:start]
        if len(buffer) < 6:
            break
        frame = bytes(buffer[:6])
        if frame[2] != COMMAND_MODE or struct.unpack_from("<H", frame, 4)[0] != \
                binascii.crc_hqx(frame[2:4], 0xFFFF):
            del buffer[0]
            continue
        targets.append(frame[3])
        del buffer[:6]
    return targets


class SerialControl:
    def __init__(self, port, baud):
        import termios

        self.buffer = bytearray()
        self.fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK | os.O_CLOEXEC)
        try:
            settings = termios.tcgetattr(self.fd)
            settings[0] = settings[1] = settings[3] = 0
            settings[2] = termios.CLOCAL | termios.CREAD | termios.CS8
            speed = getattr(termios, "B" + str(baud))
            settings[4] = settings[5] = speed
            settings[6][termios.VMIN] = settings[6][termios.VTIME] = 0
            termios.tcsetattr(self.fd, termios.TCSANOW, settings)
        except Exception:
            self.close()
            raise

    def poll(self):
        while True:
            try:
                data = os.read(self.fd, 4096)
            except BlockingIOError:
                break
            if not data:
                break
            self.buffer.extend(data)
        return take_commands(self.buffer)

    def acknowledge(self, target, status, snapshot=None):
        import fcntl

        frame = ack_frame(target, status) + (snapshot or b"")
        fcntl.flock(self.fd, fcntl.LOCK_EX)
        try:
            self._write(frame)
        finally:
            fcntl.flock(self.fd, fcntl.LOCK_UN)

    def _write(self, frame):
        import select
        offset = 0
        while offset < len(frame):
            try:
                count = os.write(self.fd, frame[offset:])
                if count == 0:
                    raise OSError("UART acknowledgment write returned zero")
                offset += count
            except BlockingIOError:
                if not select.select([], [self.fd], [], 1)[1]:
                    raise TimeoutError("UART acknowledgment write timed out")

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
