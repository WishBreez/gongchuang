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
    double mask_ms=0,candidate_ms=0,refine_ms=0;
    bool local_search=false;
};
class HomeLocator {
public:
    HomeResult detect(const cv::Mat &bgr);
private:
    HomeResult scan(const cv::Mat &bgr,int longest_side);
    cv::Mat small_,mask_;
    std::optional<cv::Point2f> previous_;
    cv::Size previous_size_;
};
