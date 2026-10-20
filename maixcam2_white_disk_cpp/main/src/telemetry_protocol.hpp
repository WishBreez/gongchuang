#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>
#include <opencv2/core.hpp>

#include "disk_locator.hpp"
#include "edge_alignment.hpp"

// Disk alignment uses mode 2; material results use mode 3.
constexpr uint8_t kModeWhiteDisk=2;
constexpr uint8_t kModeMaterials=3;
constexpr size_t kTelemetryFrameSize=12;
constexpr size_t kMaterialTelemetryFrameSize=38;
constexpr int16_t kInvalidOffset=INT16_MIN;
constexpr int16_t kInvalidYaw=INT16_MAX;

// state: 0x00 absent, 0x01 current-frame candidate, 0x81 confirmed.
std::vector<uint8_t> encode_disk_telemetry(std::optional<cv::Point> point,bool confirmed);
// One material result frame: color records, counter, state and timing.
struct MaterialFrameInfo {
    uint8_t phase=0,kind=0;
    bool reference_ready=false;
    uint64_t run_id=0;
    uint32_t image_sequence=0,accepted_sequence=0;
    uint16_t sample_age_ms=UINT16_MAX;
    uint32_t accepted_age_ms=UINT32_MAX;
};
std::vector<uint8_t> encode_material_telemetry(
    const std::array<std::optional<MaterialResult>,3> &materials,
    const std::array<bool,3> &fresh,uint8_t confirmation_count,
    const MaterialFrameInfo &info);
uint16_t telemetry_crc16(const uint8_t *data,size_t size);

// Home mode 05: state, absolute x/y, dx/dy, CRC; 14 bytes.
std::vector<uint8_t> encode_home_telemetry(std::optional<cv::Point2f> point);
// Edge mode 06: normal error px, image angle error in 0.01 degree, line x/y; 14 bytes.
std::vector<uint8_t> encode_edge_telemetry(const EdgeResult &result,bool running);
