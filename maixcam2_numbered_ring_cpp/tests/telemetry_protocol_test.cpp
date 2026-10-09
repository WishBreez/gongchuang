#include "telemetry_protocol.hpp"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
uint16_t u16(const std::vector<uint8_t> &data, size_t offset) {
    return static_cast<uint16_t>(data[offset] | (data[offset + 1] << 8));
}
int16_t i16(const std::vector<uint8_t> &data, size_t offset) {
    return static_cast<int16_t>(u16(data, offset));
}
void check_frame(const std::vector<uint8_t> &data, uint8_t state) {
    assert(data.size() == kTelemetryFrameSize);
    assert(data[0] == 0xA5 && data[1] == 0x5A);
    assert(data[2] == kModeNumberedRings && data[3] == state);
    assert(u16(data, 18) == telemetry_crc16(data.data() + 2, 16));
}
void check_point(const std::vector<uint8_t> &data, size_t slot, int16_t x, int16_t y) {
    assert(i16(data, 4 + slot * 4) == x && i16(data, 6 + slot * 4) == y);
}
Ring ring(float x, float y, float score = 1) {
    Ring out;
    out.center = {x, y};
    out.score = score;
    return out;
}
}

int main() {
    const uint8_t crc_reference[] = {'1','2','3','4','5','6','7','8','9'};
    assert(telemetry_crc16(crc_reference, sizeof(crc_reference)) == 0x29B1);

    LocateResult empty;
    auto frame = encode_ring_telemetry(empty);
    check_frame(frame, 0);
    for (size_t slot = 0; slot < 3; ++slot)
        check_point(frame, slot, kInvalidCoordinate, kInvalidCoordinate);
    assert(i16(frame, 16) == kInvalidYaw);
    assert((frame == std::vector<uint8_t>{0xA5,0x5A,0x01,0x00,0x00,0x80,0x00,0x80,0x00,0x80,0x00,0x80,0x00,0x80,0x00,0x80,0xFF,0x7F,0x62,0x7F}));

    LocateResult one;
    one.rings = {ring(650.4f, 350.6f)};
    frame = encode_ring_telemetry(one);
    check_frame(frame, 1);
    check_point(frame, 0, 650, 351);
    check_point(frame, 1, kInvalidCoordinate, kInvalidCoordinate);
    check_point(frame, 2, kInvalidCoordinate, kInvalidCoordinate);
    assert(i16(frame, 16) == kInvalidYaw);

    // Image coordinates remain absolute at the target and image boundaries.
    for (const cv::Point point : {cv::Point(640, 360), cv::Point(0, 0),
                                 cv::Point(1279, 719)}) {
        one.rings = {ring(point.x, point.y)};
        frame = encode_ring_telemetry(one);
        check_frame(frame, 1);
        check_point(frame, 0, point.x, point.y);
    }

    LocateResult two;
    two.rings = {ring(700, 310), ring(500, 290)};
    frame = encode_ring_telemetry(two);
    check_frame(frame, 2);
    check_point(frame, 0, 500, 290);
    check_point(frame, 1, 700, 310);
    check_point(frame, 2, kInvalidCoordinate, kInvalidCoordinate);
    assert(i16(frame, 16) == kInvalidYaw);
    assert((frame == std::vector<uint8_t>{0xA5,0x5A,0x01,0x02,0xF4,0x01,0x22,0x01,0xBC,0x02,0x36,0x01,0x00,0x80,0x00,0x80,0xFF,0x7F,0x06,0x23}));
    const auto two_frame = frame;
    two.middle_yolo_fallback = make_detection(900, 400, 100, 100, .9f);
    frame = encode_ring_telemetry(two);
    check_frame(frame, 2);
    assert(frame == two_frame); // YOLO fallback never invents a third measured center.

    LocateResult trio;
    trio.rings = {ring(100, 200), ring(200, 200), ring(300, 210)};
    frame = encode_ring_telemetry(trio);
    check_frame(frame, 3);
    check_point(frame, 0, 100, 200);
    check_point(frame, 1, 200, 200);
    check_point(frame, 2, 300, 210);
    assert(i16(frame, 16) == kInvalidYaw);

    trio.numbered = {{0, 1, 2}};
    trio.geometry = Geometry{};
    trio.geometry->center = {200, 205};
    frame = encode_ring_telemetry(trio);
    check_frame(frame, 0x83);
    check_point(frame, 0, 100, 200);
    check_point(frame, 1, 200, 200); // Actual fitted center, not geometry projection (200,205).
    check_point(frame, 2, 300, 210);
    assert(i16(frame, 16) == 286);
    assert((frame == std::vector<uint8_t>{0xA5,0x5A,0x01,0x83,0x64,0x00,0xC8,0x00,0xC8,0x00,0xC8,0x00,0x2C,0x01,0xD2,0x00,0x1E,0x01,0xE7,0x7A}));

    // Confirmed slots follow numbered indices, even if candidates are reordered.
    std::swap(trio.rings[0], trio.rings[2]);
    trio.numbered = {{2, 1, 0}};
    assert(encode_ring_telemetry(trio) == frame);
    std::swap(trio.rings[0], trio.rings[2]);
    trio.numbered = {{0, 1, 2}};

    trio.rings[2].center.y = 190;
    frame = encode_ring_telemetry(trio);
    check_frame(frame, 0x83);
    assert(i16(frame, 16) == -286);

    // Keep three strongest candidates, then send their independent centers left to right.
    trio.numbered = {{-1, -1, -1}};
    trio.geometry.reset();
    trio.rings.insert(trio.rings.begin(), ring(50, 600, .1f));
    frame = encode_ring_telemetry(trio);
    check_frame(frame, 3);
    check_point(frame, 0, 100, 200);
    check_point(frame, 1, 200, 200);
    check_point(frame, 2, 300, 190);

    for (const float invalid : {32768.f, -32768.f, std::numeric_limits<float>::quiet_NaN()}) {
        one.rings = {ring(invalid, 0)};
        bool rejected = false;
        try { encode_ring_telemetry(one); }
        catch (const std::runtime_error &) { rejected = true; }
        assert(rejected);
    }
    std::cout << "Telemetry protocol tests: OK\n";
}
