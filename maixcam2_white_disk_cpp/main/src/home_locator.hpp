#pragma once
#include <optional>
#include <vector>
#include <opencv2/core.hpp>

// Current-frame intersection of the two blue/light floor boundaries.
// A corner touching the image boundary is never extrapolated into the image.
struct HomeResult {
    std::optional<cv::Point2f> point;
    std::vector<cv::Point2f> edges;
    double detect_ms=0;
};
class HomeLocator {
public:
    HomeResult detect(const cv::Mat &bgr);
private:
    cv::Mat small_,hsv_,mask_;
};
