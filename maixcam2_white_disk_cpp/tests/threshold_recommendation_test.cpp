#include "threshold_recommendation.hpp"
#include <cassert>
#include <iostream>
#include <opencv2/imgproc.hpp>

int main() {
    cv::setNumThreads(1);
    MaterialHsvConfig config;
    const std::array<cv::Scalar,6> palette{{{20,20,210},{20,205,205},{190,70,30},
                                         {20,195,20},{35,35,35},{235,190,105}}};
    for(int color=0;color<6;++color) {
        cv::Mat image(98,85,CV_8UC3,cv::Scalar(230,230,230));
        cv::circle(image,{42,49},25,palette[color],cv::FILLED);
        const auto suggestion=recommend_material_hsv(image,{42,49},color,config);
        if(!suggestion.valid) std::cerr<<"color="<<color<<" "<<suggestion.message<<'\n';
        assert(suggestion.valid && suggestion.hsv && !suggestion.selection.empty());
        assert(suggestion.foreground_coverage>=.9f && suggestion.background_leak<=.1f);
        assert(suggestion.selection.at<uchar>(49,42) && !suggestion.selection.at<uchar>(0,0));
    }
    cv::Mat wrap(98,85,CV_8UC3,cv::Scalar(0,0,230)),bgr;
    auto overlapping=config;
    overlapping.colors[kBlue]=overlapping.colors[kLightBlue]={85,125,50,255,35,255};
    for(int color:{kBlue,kLightBlue}) {
        cv::Mat image(98,85,CV_8UC3,cv::Scalar(230,230,230));
        cv::circle(image,{42,49},25,palette[color],cv::FILLED);
        const auto suggestion=recommend_material_hsv(image,{42,49},color,overlapping);
        assert(suggestion.valid && suggestion.hsv && suggestion.foreground_coverage>=.9f);
        assert(suggestion.conflict_colors&(1u<<(color==kBlue?kLightBlue:kBlue)));
        assert(overlapping.colors[kBlue].s_low==50 && overlapping.colors[kLightBlue].s_low==50);
    }
    cv::circle(wrap,{42,49},25,{1,220,180},cv::FILLED);
    cv::ellipse(wrap,{42,49},{25,25},0,90,270,{179,220,180},cv::FILLED);
    cv::cvtColor(wrap,bgr,cv::COLOR_HSV2BGR);
    const auto red=recommend_material_hsv(bgr,{42,49},kRed,config);
    if(!red.valid) std::cerr<<"wrapped red "<<red.message<<'\n';
    assert(red.valid && red.hsv->h_low>red.hsv->h_high);
    assert(red.hsv->contains({1,220,180}) && red.hsv->contains({179,220,180}));
    cv::Mat uniform(98,85,CV_8UC3,cv::Scalar(210,210,210));
    assert(!recommend_material_hsv(uniform,{42,49},kRed,config).valid);
    assert(!recommend_edge_lab(uniform,{42,49},{10,10}).valid);
    assert(!recommend_edge_lab({}, {}, {}).valid);
    cv::Mat lab(180,320,CV_8UC3,cv::Scalar(200,128,130));
    lab.colRange(160,320).setTo(cv::Scalar(215,126,136));
    cv::cvtColor(lab,bgr,cv::COLOR_Lab2BGR);
    const auto edge=recommend_edge_lab(bgr,{250,90},{60,90});
    assert(edge.valid && edge.lab && edge.selection.at<uchar>(90,250) && !edge.selection.at<uchar>(90,50));
    assert(edge.foreground_coverage>=.9f && edge.background_leak<=.1f);
    assert(!recommend_edge_lab(bgr,{250,90},{260,90}).valid);
    assert(!recommend_edge_lab(bgr,{250,90},{250,90}).valid);
    cv::Mat field(180,320,CV_8UC3,cv::Scalar(190,128,146));
    cv::rectangle(field,{15,15,290,150},{200,128,130},cv::FILLED);
    cv::rectangle(field,{110,65,60,50},{215,126,136},cv::FILLED);
    cv::cvtColor(field,bgr,cv::COLOR_Lab2BGR);
    const auto block=recommend_edge_lab(bgr,{140,90},{70,90});
    assert(block.valid && cv::countNonZero(block.selection)<5000);
    assert(block.selection.at<uchar>(90,140) && !block.selection.at<uchar>(90,60));
    // Identical b can still be separated by L or a; all three channels are used.
    for(const auto &color:std::vector<cv::Scalar>{{240,128,130},{200,140,130}}) {
        lab.setTo(cv::Scalar(200,128,130));lab.colRange(160,320).setTo(color);
        cv::cvtColor(lab,bgr,cv::COLOR_Lab2BGR);
        const auto full=recommend_edge_lab(bgr,{250,90},{60,90});
        assert(full.valid && full.lab && full.selection.at<uchar>(90,250) && !full.selection.at<uchar>(90,50));
    }
    // Means that cannot be separated relative to the noise floor are refused.
    lab.setTo(cv::Scalar(200,128,130));lab.colRange(160,320).setTo(cv::Scalar(200,128,131));
    cv::cvtColor(lab,bgr,cv::COLOR_Lab2BGR);
    assert(!recommend_edge_lab(bgr,{250,90},{60,90}).valid);
    // Failed proposals must not tint an invalid region as a successful selection.
    ThresholdSuggestion failed;failed.selection=cv::Mat::ones(bgr.size(),CV_8U)*255;
    auto unchanged=bgr.clone();overlay_threshold_selection(unchanged,failed);
    assert(cv::norm(unchanged,bgr,cv::NORM_INF)==0);
    std::cout<<"point selection, six HSV colors, hue wrap, full Lab, two-point samples and refusal checks passed\n";
}
