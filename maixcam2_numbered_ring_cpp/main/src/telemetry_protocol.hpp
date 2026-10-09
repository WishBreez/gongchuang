#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "ring_locator.hpp"

// Compact wire protocol. All multi-byte fields and the CRC are little-endian.
constexpr uint8_t kModeNumberedRings = 1;
constexpr uint8_t kModeStackingRings = 4;

constexpr size_t kTelemetryFrameSize = 20;
constexpr int16_t kInvalidCoordinate = INT16_MIN;
constexpr int16_t kInvalidYaw = 0x7FFF;

// Three raw image centers: confirmed order is 1/2/3; otherwise left to right.
// Unused center slots contain kInvalidCoordinate in both fields.
// Returns sync, mode, state, three (x, y) pairs, yaw, CRC16.
std::vector<uint8_t> encode_ring_telemetry(const LocateResult &result, uint8_t mode = kModeNumberedRings);

uint16_t telemetry_crc16(const uint8_t *data, size_t size);
