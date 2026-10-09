#pragma once
#include "ring_locator.hpp"

struct StackingConfig {
    float min_radius = 24;  // Source-frame radius accepted for an arc correction.
    float max_radius = 220;
    float cv_budget_ms = 6; // Shared soft budget; an active OpenCV call may finish after it.
};

// Current YOLO centers with bounded current-image arc corrections.
class StackingLocator {
public:
    explicit StackingLocator(StackingConfig config = {});
    LocateResult step(const cv::Mat &frame, const std::vector<Detection> &boxes, int raw_count);
private:
    StackingConfig config_;
    size_t next_roi_ = 0;
    std::vector<Ring> previous_; // Current output centers and their YOLO boxes from the preceding frame.
};
