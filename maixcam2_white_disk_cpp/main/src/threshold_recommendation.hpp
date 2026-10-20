#pragma once
#include "material_hsv.hpp"
#include <optional>
#include <string>

struct LabRegionModel {
    cv::Vec3f target{},background{},sigma{2.f,1.f,1.f};
};
// Floating-point CIE Lab: L=0..100, a/b in their signed color coordinates.
cv::Mat edge_lab_image(const cv::Mat &bgr);
float lab_region_distance(cv::Vec3f value,cv::Vec3f center,cv::Vec3f sigma);
bool lab_region_matches(cv::Vec3f value,const LabRegionModel &model,int tolerance);
cv::Mat lab_region_mask(const cv::Mat &lab,const LabRegionModel &model,int tolerance);

struct ThresholdSuggestion {
    std::optional<HsvBounds> hsv;
    std::optional<LabRegionModel> lab;
    int tolerance=30;
    float foreground_coverage=0,background_leak=1;
    unsigned conflict_colors=0;
    cv::Mat selection,background;
    std::string message;
    bool valid=false;
};
ThresholdSuggestion recommend_material_hsv(const cv::Mat &corrected,cv::Point seed,
                                           int color,const MaterialHsvConfig &config);
ThresholdSuggestion recommend_edge_lab(const cv::Mat &bgr,cv::Point target,cv::Point background);
void overlay_threshold_selection(cv::Mat &bgr,const ThresholdSuggestion &selection);
