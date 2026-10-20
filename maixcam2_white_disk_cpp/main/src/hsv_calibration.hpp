#pragma once
#include "disk_locator.hpp"
#include "threshold_recommendation.hpp"

// Device-independent UI coordinates: 640 x 480, scaled by the device runner.
class HsvCalibrationUi {
public:
    explicit HsvCalibrationUi(std::string path);
    bool touch(int x,int y,bool pressed); // true requests return to menu
    cv::Mat draw(const cv::Mat &frame);
    const MaterialHsvConfig &config() const { return config_; }
    bool preview_frozen() const { return frozen_; }
private:
    std::string path_,status_;
    MaterialHsvConfig config_;
    cv::Mat source_,frame_,sample_image_,mask_,proposed_mask_;
    std::optional<ThresholdSuggestion> suggestion_;
    std::optional<cv::Point> seed_;
    int color_=0,slider_=-1,channel_=0;
    unsigned mask_conflicts_=0;
    bool pressed_=false,dirty_=false,manual_=false,more_=false,frozen_=false;
};
int run_hsv_calibration(const std::string &camera,const std::string &config_path,bool no_key);
