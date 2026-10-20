#pragma once
#include <optional>
#include <string>
#include <vector>
#include <opencv2/core.hpp>
#include "threshold_recommendation.hpp"

struct EdgeLine {
    cv::Point2f point,normal,begin,end; // normal points into the selected region
    float length=0;
};
struct EdgeConfig {
    int tolerance=30,blur=1,close=1,min_length_percent=15,contrast=2;
    std::optional<LabRegionModel> model;
};
struct EdgeResult {
    cv::Mat mask;
    std::vector<EdgeLine> lines;
    std::optional<EdgeLine> line;
    std::optional<float> offset,angle; // signed normal distance from image center; line angle from vertical
};
bool load_edge_config(const std::string &path,EdgeConfig &config);
void save_edge_config(const std::string &path,const EdgeConfig &config);
cv::Mat segment_edge_region(const cv::Mat &frame,const EdgeConfig &config);
EdgeResult detect_alignment_edge(const cv::Mat &frame,const EdgeConfig &config,
                                 std::optional<cv::Point2f> pick=std::nullopt);

class EdgeAlignmentUi {
public:
    EdgeAlignmentUi(std::string path,bool running=false);
    void process(const cv::Mat &frame);
    cv::Mat draw() const;
    bool touch(int x,int y,bool pressed);
    const EdgeResult &result() const {return result_;}
    const EdgeConfig &config() const {return config_;}
    bool running() const {return running_;}
    bool preview_frozen() const {return selecting_;}
private:
    EdgeConfig config_;
    EdgeResult result_;
    cv::Mat frame_;
    std::string path_,status_;
    std::optional<cv::Point2f> pick_;
    std::optional<cv::Point> target_seed_;
    std::optional<ThresholdSuggestion> suggestion_;
    bool pressed_=false,dirty_=false,running_=false,selecting_=false,more_=false;
    int slider_=-1;
};
int run_edge_alignment(const std::string &camera,const std::string &config_path,
                       const std::string &serial_port,int baud,bool no_key,bool running);
