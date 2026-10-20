#pragma once
#include <array>
#include <string>
#include <opencv2/core.hpp>
#include "material_colors.hpp"

// H wraps around 179 -> 0 when the lower bound exceeds the upper bound.
struct HsvBounds {
    int h_low, h_high, s_low, s_high, v_low, v_high;
    bool contains(const cv::Vec3f &hsv) const;
};
struct MaterialHsvConfig {
    // Same order as the competition codes in kMaterialColors.
    std::array<HsvBounds,kMaterialColors.size()> colors{{
        {165,23,100,255,55,255}, {15,40,45,255,55,255},
        {85,125,171,255,35,255}, {43,94,65,255,45,255},
        {0,179,0,44,0,60}, {85,125,80,170,35,255}}};
};
// A missing file uses the built-in defaults; invalid files are rejected.
bool load_material_hsv(const std::string &path,MaterialHsvConfig &config,bool *migrated=nullptr);
void save_material_hsv(const std::string &path,const MaterialHsvConfig &config);
unsigned material_hsv_matches(const cv::Vec3f &hsv,const cv::Vec3f &bgr,const MaterialHsvConfig &config);
