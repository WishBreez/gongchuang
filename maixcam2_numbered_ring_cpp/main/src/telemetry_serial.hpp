#pragma once

#include <cstdint>
#include <string>
#include <vector>

class TelemetrySerial {
public:
    TelemetrySerial(const std::string &port, int baud);
    ~TelemetrySerial();
    TelemetrySerial(const TelemetrySerial &) = delete;
    TelemetrySerial &operator=(const TelemetrySerial &) = delete;
    void send(const std::vector<uint8_t> &frame);

private:
    int fd_ = -1;
};
