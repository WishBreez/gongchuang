#include "telemetry_serial.hpp"

#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <fcntl.h>
#include <termios.h>
#include <unistd.h>
#include <sys/file.h>

namespace {
speed_t baud_constant(int baud) {
    switch (baud) {
    case 9600: return B9600;
    case 19200: return B19200;
    case 38400: return B38400;
    case 57600: return B57600;
    case 115200: return B115200;
    case 230400: return B230400;
    case 460800: return B460800;
    case 921600: return B921600;
    default: throw std::runtime_error("unsupported telemetry baud rate");
    }
}
}

TelemetrySerial::TelemetrySerial(const std::string &port, int baud) {
    fd_ = open(port.c_str(), O_WRONLY | O_NOCTTY | O_CLOEXEC);
    if (fd_ < 0) throw std::runtime_error("open telemetry port " + port + ": " + std::strerror(errno));
    try {
        termios settings{};
        if (tcgetattr(fd_, &settings) != 0)
            throw std::runtime_error("tcgetattr telemetry port: " + std::string(std::strerror(errno)));
        cfmakeraw(&settings);
        const speed_t speed = baud_constant(baud);
        if (cfsetispeed(&settings, speed) != 0 || cfsetospeed(&settings, speed) != 0)
            throw std::runtime_error("set telemetry baud rate failed");
        settings.c_cflag |= CLOCAL | CREAD;
        settings.c_cflag &= ~CSTOPB;
        settings.c_cflag &= ~PARENB;
        settings.c_cflag &= ~CSIZE;
        settings.c_cflag |= CS8;
#ifdef CRTSCTS
        settings.c_cflag &= ~CRTSCTS;
#endif
        if (tcsetattr(fd_, TCSANOW, &settings) != 0)
            throw std::runtime_error("tcsetattr telemetry port: " + std::string(std::strerror(errno)));
    } catch (...) {
        close(fd_);
        fd_ = -1;
        throw;
    }
}

TelemetrySerial::~TelemetrySerial() {
    if (fd_ >= 0) close(fd_);
}

void TelemetrySerial::send(const std::vector<uint8_t> &frame) {
    while (flock(fd_, LOCK_EX) != 0) {
        if (errno != EINTR) throw std::runtime_error("lock telemetry port failed");
    }
    struct Unlock {
        int fd;
        ~Unlock() { flock(fd, LOCK_UN); }
    } unlock{fd_};
    size_t written = 0;
    while (written < frame.size()) {
        const ssize_t count = write(fd_, frame.data() + written, frame.size() - written);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) throw std::runtime_error("write telemetry port: " + std::string(std::strerror(errno)));
        written += static_cast<size_t>(count);
    }
}
