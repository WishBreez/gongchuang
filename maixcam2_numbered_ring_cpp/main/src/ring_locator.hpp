#pragma once

#include <array>
#include <optional>
#include <string>
#include <vector>
#include <opencv2/core.hpp>

// The camera pipeline requires native 1280x720 frames.
constexpr int kTargetX = 640;
constexpr int kTargetY = 360;

struct Detection {
    cv::Rect2f box;
    cv::Point2f center;
    float diameter = 0;
    float score = 0;
};

struct RingModel {
    cv::Point2f center;
    float radius = 0;
    float residual_px = 0;
    float coverage = 0;
    cv::RotatedRect ellipse;
    std::optional<cv::RotatedRect> outline;
    float outline_radius = 0;
    float outer_support = 0;
    int num_rings = 1;
};

struct Ring {
    cv::Point2f center;
    float diameter = 0;
    RingModel model;
    Detection box;
    float score = 0;
    bool recovered = false;
    std::optional<cv::RotatedRect> display_ellipse;
    bool display_held = false;
};

struct FitStats {
    int contours = 0;
    int prefiltered = 0;
    int ellipse_fits = 0;
    int axis_ratio_rejections = 0;
    double preprocess_ms = 0;
    double candidates_ms = 0;
    double refine_ms = 0;
    std::string failure;
};

struct Geometry {
    cv::Point2f center;
    float position = 0;
    float line_error_px = 0;
    float normalised_error = 0;
    float endpoint_distance = 0;
    float diameter_ratio = 0;
};

struct LocateResult {
    std::vector<Ring> rings;
    std::array<int, 3> numbered{{-1, -1, -1}};
    std::optional<Geometry> geometry;
    std::optional<Detection> middle_yolo_fallback;
    int raw_boxes = 0;
    int roi_attempts = 0;
    int recovery_attempts = 0;
    int recovery_hits = 0;
    int display_holds = 0;
    int ellipse_fits = 0;
    std::vector<std::string> roi_failures;
    double ring_work_ms = 0;
    double preprocess_ms = 0;
    double candidates_ms = 0;
    double refine_ms = 0;
    std::string confirmation_reason;  // Stacking confirmation diagnostics.
    bool local_tracking = false;
    bool confirmed() const { return numbered[0] >= 0; }
    bool has_center() const { return confirmed() || middle_yolo_fallback.has_value(); }
    bool yolo_fallback() const { return middle_yolo_fallback.has_value(); }
    cv::Point center() const;
    std::optional<cv::Point> recognition_point() const;
    float line_angle_deg() const;
};

Detection make_detection(float x, float y, float w, float h, float score);
std::vector<Detection> distinct_boxes(std::vector<Detection> boxes, int max_rois = 6);
std::optional<Geometry> evaluate_triplet(const Ring &a, const Ring &b, const Ring &c);
std::optional<RingModel> fit_ring_center(const cv::Mat &frame, const Detection &box, FitStats &stats);

class RingLocator {
public:
    explicit RingLocator(int roi_workers = 1);
    LocateResult step(const cv::Mat &frame, const std::vector<Detection> &boxes, int raw_count);
    std::optional<LocateResult> track(const cv::Mat &frame);
private:
    void finish(LocateResult &result);
    struct Outline {
        cv::Size2f axes;
        float angle = 0;
        float radius = 0;
        int misses = 0;
    };
    int roi_workers_;
    std::optional<std::array<Ring, 3>> last_trio_;
    int trio_misses_ = 0;
    std::array<std::optional<Outline>, 3> display_outlines_;
};
