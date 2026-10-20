#include "hsv_calibration.hpp"
#include "calibration_controls.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <opencv2/imgproc.hpp>

namespace {
const std::array<const char *,6> labels{{"H low","H high","S low","S high","V low","V high"}};
const cv::Scalar foreground{230,235,240},accent{80,200,255};
void text(cv::Mat &canvas,const std::string &label,int x,int y,double scale=.48) {
    cv::putText(canvas,label,{x,y},cv::FONT_HERSHEY_SIMPLEX,scale,foreground,1,cv::LINE_AA);
}
void button(cv::Mat &canvas,cv::Rect box,const std::string &label,bool selected=false,double scale=.48) {
    cv::rectangle(canvas,box,selected?cv::Scalar(125,85,25):cv::Scalar(65,52,42),cv::FILLED);
    text(canvas,label,box.x+8,box.y+box.height/2+5,scale);
}
std::array<int,6> values(const HsvBounds &b) {
    return {b.h_low,b.h_high,b.s_low,b.s_high,b.v_low,b.v_high};
}
MaterialPreview preview_frame(const cv::Mat &source,const MaterialHsvConfig &config,int color) {
    const float scale=std::min(1.f,320.f/std::max(source.cols,source.rows));
    cv::Mat small;cv::resize(source,small,{},scale,scale,cv::INTER_AREA);
    return preview_material_color(small,config,color);
}
std::string conflict_label(unsigned colors) {
    std::string label="OVERLAP:";
    for(size_t i=0;i<kMaterialColors.size();++i) if(colors&(1u<<i)) {
        if((colors&(colors-1))==0) return label+" "+kMaterialColors[i].label;
        label+=" "+std::to_string(kMaterialColors[i].code);
    }
    return label;
}
}
HsvCalibrationUi::HsvCalibrationUi(std::string path):path_(std::move(path)) {
    try {
        bool migrated=false;
        status_=load_material_hsv(path_,config_,&migrated)?"Loaded saved HSV":"Using built-in HSV";
        if(migrated) {status_="Old HSV loaded; tune BLUE / BLACK / L.BLUE, SAVE";dirty_=true;}
    } catch(const std::exception &) {
        // Let the user repair an invalid saved file by explicitly saving defaults.
        status_="Invalid file: defaults; SAVE to repair";
        dirty_=true;
    }
}
bool HsvCalibrationUi::touch(int x,int y,bool pressed) {
    using namespace calibration_controls;
    const bool down=pressed && !pressed_;pressed_=pressed;
    if(!pressed) {slider_=-1;return false;}
    const cv::Point point(x,y);
    const int action_y=manual_?408:394;
    if(down) {
        for(int i=0;i<int(kMaterialColors.size());++i)
            if(cv::Rect(130+i*84,8,80,36).contains(point)) {
                color_=i;frozen_=false;suggestion_.reset();seed_.reset();proposed_mask_.release();
                status_="Choose SMART to freeze and sample this color";
            }
        if(cv::Rect(490,action_y,140,48).contains(point)) return true;
        if(cv::Rect(340,action_y,140,48).contains(point)) {
            try {
                if(frozen_ && !(suggestion_ && suggestion_->valid && suggestion_->hsv))
                    status_="No recommended HSV: tap target or CANCEL";
                else {
                    auto saved=config_;
                    if(frozen_) saved.colors[color_]=*suggestion_->hsv;
                    save_material_hsv(path_,saved);
                    config_=saved;dirty_=false;frozen_=false;
                    suggestion_.reset();seed_.reset();proposed_mask_.release();
                    status_="Saved. Next MATERIAL uses this HSV";
                }
            }
            catch(const std::exception &) {status_="SAVE FAILED: check storage / permissions";}
            return false;
        }
        if(frozen_) {
            if(cv::Rect(490,262,140,50).contains(point)) {
                frozen_=false;suggestion_.reset();seed_.reset();proposed_mask_.release();status_="Live preview";
                return false;
            }
            if(cv::Rect(340,262,140,50).contains(point)) {
                if(suggestion_ && suggestion_->valid && suggestion_->hsv) {
                    config_.colors[color_]=*suggestion_->hsv;dirty_=true;frozen_=false;
                    suggestion_.reset();seed_.reset();proposed_mask_.release();status_="Applied. SAVE to keep thresholds";
                } else status_="Frozen: tap the target before USE";
                return false;
            }
        } else if(!manual_ && !more_) {
            if(cv::Rect(340,262,140,50).contains(point)) {
                if(!source_.empty()) {
                    source_=source_.clone();frozen_=true;suggestion_.reset();seed_.reset();proposed_mask_.release();
                    status_="Frozen: tap target in ORIGINAL";
                } else status_="Wait for a camera frame";
                return false;
            }
            if(cv::Rect(490,262,140,50).contains(point)) {manual_=true;return false;}
        }
        if(more_) {
            if(cv::Rect(340,120,290,52).contains(point)) {
                try {
                    bool migrated=false;load_material_hsv(path_,config_,&migrated);dirty_=migrated;
                    status_=migrated?"Old HSV loaded; tune BLUE / BLACK / L.BLUE":"Reloaded saved HSV";
                } catch(const std::exception &) {status_="LOAD FAILED: keeping current HSV";}
            }
            if(cv::Rect(340,188,290,52).contains(point)) {
                config_.colors[color_]=MaterialHsvConfig{}.colors[color_];dirty_=true;status_="Selected color reset; SAVE to keep";
            }
            if(cv::Rect(340,308,290,50).contains(point)) {more_=false;return false;}
        } else {
            const int controls_y=manual_?308:262;
            if(manual_ && cv::Rect(340,controls_y,140,50).contains(point)) {more_=true;return false;}
            if(manual_ && cv::Rect(490,controls_y,140,50).contains(point)) {manual_=false;slider_=-1;return false;}
            if(manual_) for(int i=0;i<3;++i)
                if(cv::Rect(340+i*98,68,94,40).contains(point)) {channel_=i;slider_=-1;}
        }
        if(cv::Rect(10,62,310,174).contains(point) && !sample_image_.empty()) {
            if(!frozen_) {status_="Choose SMART to freeze, then tap target";return false;}
            seed_=cv::Point((x-10)*sample_image_.cols/310,(y-62)*sample_image_.rows/174);
            suggestion_=recommend_material_hsv(sample_image_,*seed_,color_,config_);
            proposed_mask_.release();
            if(suggestion_->valid && suggestion_->hsv) {
                auto proposed=config_;proposed.colors[color_]=*suggestion_->hsv;
                proposed_mask_=preview_frame(source_,proposed,color_).mask;
                status_="Frozen: review mask; USE or APPLY+SAVE";
            } else status_="Frozen: "+suggestion_->message;
        }
    }
    if(manual_ && !more_ && !frozen_) {
        auto v=values(config_.colors[color_]);bool changed=false;
        for(int row=0;row<2;++row) {
            const int i=channel_*2+row,top=120+row*88,maximum=i<2?179:255;
            const int step=down?step_at(point,top):0;
            if(down && rail_box(top).contains(point)) slider_=i;
            if(step || slider_==i) {
                v[i]=step?std::clamp(v[i]+step,0,maximum):dragged_value(x,maximum);
                if(i>=2) {
                    if(i%2==0) v[i+1]=std::max(v[i],v[i+1]);
                    else v[i-1]=std::min(v[i],v[i-1]);
                }
                changed=true;
            }
        }
        if(changed) {
            config_.colors[color_]={v[0],v[1],v[2],v[3],v[4],v[5]};dirty_=true;
            status_="Changed; each - / + step = 1";
        }
    }
    return false;
}
cv::Mat HsvCalibrationUi::draw(const cv::Mat &frame) {
    if(!frozen_) {
        if(frame.empty()) {source_.release();frame_.release();sample_image_.release();mask_.release();mask_conflicts_=0;}
        else {
            source_=frame;
            const float scale=std::min(1.f,640.f/std::max(frame.cols,frame.rows));
            cv::resize(source_,frame_,{},scale,scale,cv::INTER_AREA);
            const auto preview=preview_frame(source_,config_,color_);
            sample_image_=preview.corrected;mask_=preview.mask;mask_conflicts_=preview.conflict_colors;
        }
    }
    cv::Mat canvas(480,640,CV_8UC3,cv::Scalar(28,22,18));
    text(canvas,"HSV TUNER",10,31,.59);
    for(int i=0;i<int(kMaterialColors.size());++i)
        button(canvas,{130+i*84,8,80,36},kMaterialColors[i].label,color_==i,.38);
    if(!frame_.empty()) {
        cv::Mat original=frame_.clone(),binary;
        if(frozen_ && suggestion_) {
            auto overlay=*suggestion_;
            overlay.valid=!overlay.selection.empty(); // Geometric selection is independent of HSV acceptance.
            if(!overlay.selection.empty()) cv::resize(overlay.selection,overlay.selection,original.size(),0,0,cv::INTER_NEAREST);
            if(!overlay.background.empty()) cv::resize(overlay.background,overlay.background,original.size(),0,0,cv::INTER_NEAREST);
            overlay_threshold_selection(original,overlay);
        }
        cv::resize(original,original,{310,174});
        if(frozen_ && suggestion_ && !suggestion_->selection.empty()) {
            cv::Mat selection;cv::resize(suggestion_->selection,selection,original.size(),0,0,cv::INTER_NEAREST);
            std::vector<std::vector<cv::Point>> outlines;
            cv::findContours(selection,outlines,cv::RETR_EXTERNAL,cv::CHAIN_APPROX_SIMPLE);
            cv::drawContours(original,outlines,-1,cv::Scalar(0,255,0),2,cv::LINE_AA);
        }
        if(frozen_ && seed_) cv::drawMarker(original,{seed_->x*310/sample_image_.cols,seed_->y*174/sample_image_.rows},
                                           {0,255,255},cv::MARKER_CROSS,12,1);
        original.copyTo(canvas(cv::Rect(10,62,310,174)));
        cv::cvtColor(frozen_ && !proposed_mask_.empty()?proposed_mask_:mask_,binary,cv::COLOR_GRAY2BGR);
        cv::resize(binary,binary,{310,174},0,0,cv::INTER_NEAREST);
        binary.copyTo(canvas(cv::Rect(10,267,310,174)));
    }
    const bool proposed=frozen_ && suggestion_ && suggestion_->valid;
    const unsigned conflicts=frozen_?(proposed?suggestion_->conflict_colors:0):mask_conflicts_;
    text(canvas,proposed?"FROZEN original / PROPOSED mask":frozen_?"FROZEN original / CURRENT mask":"ORIGINAL above / MASK below",10,255,.43);
    text(canvas,proposed?"Green=target / Blue=auto background":frozen_?"Tap target; CANCEL returns to live":"SMART: freeze, then tap target",10,463,.42);
    const auto bounds=values(frozen_ && suggestion_ && suggestion_->valid && suggestion_->hsv?*suggestion_->hsv:config_.colors[color_]);
    if(more_) {
        calibration_controls::button(canvas,{340,120,290,52},"LOAD SAVED");
        calibration_controls::button(canvas,{340,188,290,52},"RESET THIS COLOR");
        text(canvas,"RESET needs SAVE to keep",340,275,.48);
        calibration_controls::button(canvas,{340,308,290,50},"DONE");
    } else if(manual_) {
        const std::array<const char *,3> channels{{"H","S","V"}};
        for(int i=0;i<3;++i) calibration_controls::button(canvas,{340+i*98,68,94,40},channels[i],channel_==i);
        for(int row=0;row<2;++row) {
            const int i=channel_*2+row;
            calibration_controls::parameter(canvas,120+row*88,labels[i],bounds[i],i<2?179:255);
        }
        calibration_controls::button(canvas,{340,308,140,50},"MORE");
        calibration_controls::button(canvas,{490,308,140,50},"DONE");
        text(canvas,channel_==0?"H = hue / color":channel_==1?"S = color strength":"V = brightness",340,383,.48);
    } else {
        text(canvas,"H: "+std::to_string(bounds[0])+" .. "+std::to_string(bounds[1]),340,111,.65);
        text(canvas,"S: "+std::to_string(bounds[2])+" .. "+std::to_string(bounds[3]),340,153,.65);
        text(canvas,"V: "+std::to_string(bounds[4])+" .. "+std::to_string(bounds[5]),340,195,.65);
        text(canvas,conflicts?conflict_label(conflicts):proposed?"READY":frozen_?
             (suggestion_?"NO HSV - current mask":"SELECT TARGET"):"SINGLE COLOR MASK",340,233,.45);
        calibration_controls::button(canvas,{340,262,140,50},frozen_?"USE":"SMART");
        calibration_controls::button(canvas,{490,262,140,50},frozen_?"CANCEL":"MANUAL");
        text(canvas,conflicts?"Tune listed colors next":frozen_?"Review outline + mask":"SMART, then tap object",340,344,.46);
        text(canvas,conflicts?"Runtime compares coverage":frozen_?"USE applies / CANCEL discards":"SAVE to keep thresholds",340,373,.44);
    }
    const int action_y=manual_?408:394;
    calibration_controls::button(canvas,{340,action_y,140,48},proposed?"APPLY+SAVE":"SAVE");
    calibration_controls::button(canvas,{490,action_y,140,48},"BACK");
    text(canvas,dirty_?"UNSAVED | "+status_:status_,10,53,.38);
    return canvas;
}
