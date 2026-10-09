#include "telemetry_protocol.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {
void append_u16(std::vector<uint8_t> &out, uint16_t value) {
    out.push_back(static_cast<uint8_t>(value));
    out.push_back(static_cast<uint8_t>(value >> 8));
}
int16_t coordinate(float value) {
    const double rounded = std::round(value);
    if (!std::isfinite(rounded) || rounded <= INT16_MIN || rounded > INT16_MAX)
        throw std::runtime_error("ring coordinate out of protocol range");
    return static_cast<int16_t>(rounded);
}
}

uint16_t telemetry_crc16(const uint8_t *data, size_t size) {
    uint16_t crc = 0xFFFF;
    for (size_t i = 0; i < size; ++i) {
        crc ^= static_cast<uint16_t>(data[i]) << 8;
        for (int bit = 0; bit < 8; ++bit)
            crc = (crc & 0x8000) ? static_cast<uint16_t>((crc << 1) ^ 0x1021)
                                 : static_cast<uint16_t>(crc << 1);
    }
    return crc;
}

std::vector<uint8_t> encode_ring_telemetry(const LocateResult &result, uint8_t mode) {
    if (mode != kModeNumberedRings && mode != kModeStackingRings)
        throw std::invalid_argument("unsupported ring telemetry mode");
    std::vector<uint8_t> out{0xA5, 0x5A, mode, 0};
    std::vector<const Ring *> selected;
    if (result.confirmed()) {
        out[3] = 0x83;
        for (const int index : result.numbered) {
            if (index < 0) throw std::runtime_error("invalid confirmed ring index");
            selected.push_back(&result.rings.at(static_cast<size_t>(index)));
        }
    } else {
        for (const auto &ring : result.rings) selected.push_back(&ring);
        std::stable_sort(selected.begin(), selected.end(), [](const Ring *a, const Ring *b) {
            return a->score > b->score;
        });
        if (selected.size() > 3) selected.resize(3);
        std::stable_sort(selected.begin(), selected.end(), [](const Ring *a, const Ring *b) {
            return a->center.x == b->center.x ? a->center.y < b->center.y
                                            : a->center.x < b->center.x;
        });
        out[3] = static_cast<uint8_t>(selected.size());
    }
    for (size_t slot = 0; slot < 3; ++slot) {
        const int16_t x = slot < selected.size() ? coordinate(selected[slot]->center.x)
                                               : kInvalidCoordinate;
        const int16_t y = slot < selected.size() ? coordinate(selected[slot]->center.y)
                                               : kInvalidCoordinate;
        append_u16(out, static_cast<uint16_t>(x));
        append_u16(out, static_cast<uint16_t>(y));
    }
    int16_t yaw = kInvalidYaw;
    if (result.confirmed()) {
        const long centidegrees = std::lround(result.line_angle_deg() * 100.0f);
        if (centidegrees < INT16_MIN || centidegrees >= kInvalidYaw)
            throw std::runtime_error("ring yaw out of protocol range");
        yaw = static_cast<int16_t>(centidegrees);
    }
    append_u16(out, static_cast<uint16_t>(yaw));
    const uint16_t crc = telemetry_crc16(out.data() + 2, out.size() - 2);
    append_u16(out, crc);
    if (out.size() != kTelemetryFrameSize) throw std::runtime_error("bad telemetry frame size");
    return out;
}
