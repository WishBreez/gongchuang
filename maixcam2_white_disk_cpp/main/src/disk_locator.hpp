#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <deque>
#include <optional>
#include <string>
#include <opencv2/core.hpp>
#include "material_hsv.hpp"

constexpr int kTargetX=640, kTargetY=360;

struct DiskModel {
    cv::Point2f center{};
    cv::Size2f axes{}; // semi-axes in source-frame pixels
    float angle=0;
    bool ellipse=false;
    float coverage=0;
    float median_residual=0;
    float visible_arc_deg=0;
    float angular_span_deg=0;
    float rms_residual=0;
    float radius() const { return (axes.width+axes.height)*.5f; }
};

struct DiskSearchConfig {
    // Native 1280x720 coordinates. Keep these adjustable for the installed camera.
    cv::Rect roi{120,0,1040,720};
    float min_radius=325;
    float max_radius=700;
};

struct DiskDiagnostics {
    float center_x=0;
    float center_y=0;
    float radius=0;
    int coarse_candidates=0;
    int boundary_points=0;
    int missed_frames=0;
    float visible_arc_deg=0;
    float angular_span_deg=0;
    float rms_residual=0;
    float center_shift=0;
    float radius_shift=0;
    double coarse_ms=0;
    double refine_ms=0;
    bool confirmed=false;
    bool local_track=false;
};

struct MaterialResult {
    std::string color="unknown";
    std::string raw_color="unknown";
    float confidence=0;
    std::optional<cv::Point2f> center;
    std::vector<cv::Point> contour;
    bool shape_valid=false;
};

struct DiskEvent {
    enum class Kind { None, DiskFound, DiskMissing, Materials } kind=Kind::None;
    cv::Point center{};
    std::array<MaterialResult,3> materials{};
};

class DiskStationDetector {
public:
    enum class Stage { Waiting, Aligning, Material };
    explicit DiskStationDetector(DiskSearchConfig config={});
    bool request_measurement();
    bool start_continuous_tracking();
    void finish_alignment();
    bool enter_material_stage();
    void set_material_frozen(bool frozen);
    bool material_frozen() const { return material_frozen_; }
    uint8_t material_phase() const {
        return material_frozen_?2:(!material_confirmation_baseline_ || material_rebaseline_?0:1);
    }
    bool material_reference_ready() const {
        return material_confirmation_baseline_.has_value() && !material_rebaseline_;
    }
    DiskEvent update(const cv::Mat &bgr);
    void draw(cv::Mat &bgr) const;
    Stage stage() const { return stage_; }
    std::optional<cv::Point> recognition_point() const;
    const DiskDiagnostics &diagnostics() const { return diagnostics_; }
    const std::array<std::optional<MaterialResult>,3> &material_results() const { return material_results_; }
    const std::array<std::optional<MaterialResult>,3> &reported_material_results() const { return displayed_material_results_; }
    const std::array<bool,3> &material_fresh() const { return material_fresh_; }
    uint8_t material_confirmation_count() const { return material_confirmation_count_; }
    static std::array<cv::Rect,3> material_rois(cv::Size frame_size);
    void set_material_hsv(const MaterialHsvConfig &config) { material_hsv_=config;reset_materials(); }

private:
    enum class State { Idle, Acquire, Verify, Reported };
    Stage stage_=Stage::Waiting;
    State state_=State::Idle;
    bool continuous_=false, continuous_reported_=false, clear_display_=false;
    std::chrono::steady_clock::time_point started_at_{};
    std::deque<DiskModel> history_;
    std::optional<DiskModel> previous_, display_;
    DiskSearchConfig search_config_;
    MaterialHsvConfig material_hsv_;
    DiskDiagnostics diagnostics_;
    int missed_frames_=0;
    int tracking_frames_=0;
    std::array<std::deque<MaterialResult>,3> material_history_{};
    std::array<std::optional<MaterialResult>,3> material_results_{};
    std::array<std::optional<MaterialResult>,3> displayed_material_results_{};
    std::array<MaterialResult,3> material_observations_{};
    std::array<bool,3> material_fresh_{};
    std::optional<std::array<std::string,3>> last_signature_, pending_signature_;
    int pending_frames_=0;
    uint8_t material_confirmation_count_=0;
    bool material_frozen_=false, material_rebaseline_=false;
    std::optional<std::array<std::string,3>> material_confirmation_baseline_;

    void reset_materials();
    DiskEvent update_materials(const cv::Mat &bgr);
    void update_material_confirmation(const std::array<std::string,3> &signature);
    std::optional<DiskModel> detect(const cv::Mat &bgr);
};

struct MaterialPreview {
    cv::Mat corrected,mask;
    unsigned conflict_colors=0;
};
MaterialPreview preview_material_color(const cv::Mat &bgr,const MaterialHsvConfig &config,int color,
                                      double min_area=150,int morphology_size=3);
MaterialResult classify_material_roi(const cv::Mat &bgr,double min_area=600,int morphology_size=7,
                                    const MaterialHsvConfig &config={},
                                    MaterialPreview *preview=nullptr,int preview_family=0);
