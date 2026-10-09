#include "telemetry_serial.hpp"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>
#include <poll.h>
#include <pty.h>
#include <unistd.h>

int main() {
    int master = -1, slave = -1;
    char name[128]{};
    assert(openpty(&master, &slave, name, nullptr, nullptr) == 0);
    close(slave);
    const std::vector<uint8_t> frame{0xA5,0x5A,0x01,0x02,0xF4,0x01,0x22,0x01,0xBC,0x02,0x36,0x01,0x00,0x80,0x00,0x80,0xFF,0x7F,0x06,0x23};
    {
        TelemetrySerial output(name, 115200);
        output.send(frame);
        pollfd descriptor{master, POLLIN, 0};
        assert(poll(&descriptor, 1, 2000) == 1);
        std::vector<uint8_t> received(frame.size());
        assert(read(master, received.data(), received.size()) == static_cast<ssize_t>(frame.size()));
        assert(received == frame);
    }
    close(master);
    std::cout << "Telemetry serial pseudo-terminal test: OK\n";
}
