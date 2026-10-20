#pragma once
#include "ring_locator.hpp"

// Current-frame YOLO box centers with the shared station numbering rules.
class StackingLocator {
public:
    LocateResult step(const cv::Mat &frame, const std::vector<Detection> &boxes, int raw_count);
};
