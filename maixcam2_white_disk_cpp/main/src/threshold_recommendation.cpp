#include "threshold_recommendation.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <opencv2/imgproc.hpp>

namespace {
struct Region {cv::Mat bgr,lab,inside,outside,selection;};
float distance(const cv::Scalar &a,const cv::Scalar &b) {
    const float l=(a[0]-b[0])*.25f,x=a[1]-b[1],y=a[2]-b[2];
    return std::sqrt(l*l+x*x+y*y);
}
std::optional<Region> sample_region(const cv::Mat &source,cv::Point seed) {
    if(source.empty() || !cv::Rect({},source.size()).contains(seed) || source.rows<12 || source.cols<12) return {};
    const float scale=std::min(1.f,320.f/std::max(source.rows,source.cols));
    cv::Mat bgr,lab;cv::resize(source,bgr,{},scale,scale,cv::INTER_AREA);
    seed={std::clamp(int(seed.x*scale),0,bgr.cols-1),std::clamp(int(seed.y*scale),0,bgr.rows-1)};
    cv::cvtColor(bgr,lab,cv::COLOR_BGR2Lab);
    const auto patch=cv::Rect(seed.x-1,seed.y-1,3,3)&cv::Rect({},lab.size());
    const auto center=cv::mean(lab(patch));
    cv::Mat delta(lab.size(),CV_32F);
    for(int y=0;y<lab.rows;++y) for(int x=0;x<lab.cols;++x) {
        const auto p=lab.at<cv::Vec3b>(y,x);
        delta.at<float>(y,x)=distance(cv::Scalar(p[0],p[1],p[2]),center);
    }
    std::optional<Region> best;float best_score=0;
    const int minimum=std::max(20,int(lab.total()*.003));
    const int radius=std::clamp(std::min(lab.cols,lab.rows)/12,3,15);
    const auto kernel=cv::getStructuringElement(cv::MORPH_ELLIPSE,{2*radius+1,2*radius+1});
    int previous_area=0;
    for(int tolerance:{2,3,4,6,8,12,16,24,32,48}) {
        cv::Mat allowed=delta<=tolerance;
        if(!allowed.at<uchar>(seed)) continue;
        cv::Mat filled=allowed.clone();cv::floodFill(filled,seed,128);
        cv::Mat region=filled==128;
        const int area=cv::countNonZero(region);
        // A sudden growth jump indicates that the clicked block has merged into its surroundings.
        if(previous_area>=minimum && area>previous_area*3) break;
        if(area>=minimum) previous_area=area;
        if(area<minimum || area>int(lab.total()*.85)) continue;
        if(cv::countNonZero(region.row(0)) || cv::countNonZero(region.row(region.rows-1)) ||
            cv::countNonZero(region.col(0)) || cv::countNonZero(region.col(region.cols-1))) continue;
        cv::Mat inner,outer,guard,ring;
        cv::erode(region,inner,cv::Mat::ones(3,3,CV_8UC1));
        cv::dilate(region,outer,kernel);cv::dilate(region,guard,cv::Mat::ones(5,5,CV_8UC1));
        cv::bitwise_and(outer,~guard,ring);
        if(cv::countNonZero(inner)<minimum || cv::countNonZero(ring)<20) continue;
        cv::Scalar mean,stddev;cv::meanStdDev(lab,mean,stddev,inner);
        const auto background=cv::mean(lab,ring);
        const float separation=distance(mean,background);
        if(separation<3) continue;
        const float spread=std::sqrt(.0625f*stddev[0]*stddev[0]+stddev[1]*stddev[1]+stddev[2]*stddev[2]);
        const float score=separation*std::sqrt(float(area))/(1+spread*.05f);
        if(score>best_score) {best_score=score;best=Region{bgr,lab,inner,ring,region};}
    }
    return best;
}
int quantile(std::vector<int> data,float fraction) {
    const size_t index=std::min(data.size()-1,size_t(std::lround((data.size()-1)*fraction)));
    std::nth_element(data.begin(),data.begin()+index,data.end());return data[index];
}
std::vector<cv::Vec3b> pixels(const cv::Mat &image,const cv::Mat &mask) {
    std::vector<cv::Vec3b> out;out.reserve(cv::countNonZero(mask));
    for(int y=0;y<image.rows;++y) for(int x=0;x<image.cols;++x) if(mask.at<uchar>(y,x)) out.push_back(image.at<cv::Vec3b>(y,x));
    return out;
}
std::array<std::vector<int>,3> channels(const std::vector<cv::Vec3b> &data) {
    std::array<std::vector<int>,3> out;
    for(const auto &p:data) for(int i=0;i<3;++i) out[i].push_back(p[i]);
    return out;
}
std::pair<int,int> hue_arc(std::vector<int> hue) {
    std::sort(hue.begin(),hue.end());
    const int n=hue.size(),count=std::max(1,int(std::ceil(n*.98)));
    for(int i=0;i<n;++i) hue.push_back(hue[i]+180);
    int first=0,span=180;
    for(int i=0;i<n;++i) if(hue[i+count-1]-hue[i]<span) {span=hue[i+count-1]-hue[i];first=i;}
    return {hue[first],hue[first+count-1]};
}
}

ThresholdSuggestion recommend_material_hsv(const cv::Mat &corrected,cv::Point seed,int color,const MaterialHsvConfig &config) {
    ThresholdSuggestion result;
    if(color<0 || color>=int(kMaterialColors.size())) {result.message="Select a material color";return result;}
    auto region=sample_region(corrected,seed);
    if(!region) {result.message="Need a closed color block and nearby background";return result;}
    cv::resize(region->selection,result.selection,corrected.size(),0,0,cv::INTER_NEAREST);
    cv::resize(region->outside,result.background,corrected.size(),0,0,cv::INTER_NEAREST);
    cv::Mat hsv;cv::cvtColor(region->bgr,hsv,cv::COLOR_BGR2HSV);
    const auto inside=pixels(hsv,region->inside),outside=pixels(hsv,region->outside);
    const auto inside_bgr=pixels(region->bgr,region->inside),outside_bgr=pixels(region->bgr,region->outside);
    const auto c=channels(inside);const auto arc=hue_arc(c[0]);
    float best_score=-1;
    for(int padding:{0,2,5,10,15}) {
        HsvBounds bounds;
        if(color==kBlack || quantile(c[1],.5f)<25) {bounds.h_low=0;bounds.h_high=179;}
        else {bounds.h_low=(arc.first-2+180)%180;bounds.h_high=(arc.second+2)%180;}
        bounds.s_low=std::max(0,quantile(c[1],.01f)-padding);bounds.s_high=std::min(255,quantile(c[1],.99f)+padding);
        bounds.v_low=std::max(0,quantile(c[2],.01f)-padding);bounds.v_high=std::min(255,quantile(c[2],.99f)+padding);
        auto proposed=config;proposed.colors[color]=bounds;
        int retained=0,leaked=0;
        std::array<int,kMaterialColors.size()> conflicting{};
        for(size_t i=0;i<inside.size();++i) {
            const auto bits=material_hsv_matches(cv::Vec3f(inside[i]),cv::Vec3f(inside_bgr[i]),proposed);
            if(bits&(1u<<color)) {
                ++retained;
                for(size_t c=0;c<kMaterialColors.size();++c)
                    if(c!=size_t(color) && (bits&(1u<<c))) ++conflicting[c];
            }
        }
        for(size_t i=0;i<outside.size();++i)
            if(material_hsv_matches(cv::Vec3f(outside[i]),cv::Vec3f(outside_bgr[i]),proposed)&(1u<<color)) ++leaked;
        const float coverage=float(retained)/inside.size(),leak=float(leaked)/outside.size();
        const float score=coverage-leak+padding*.0001f;
        if(coverage>=.90f && leak<=.10f && score>best_score) {
            best_score=score;result.hsv=bounds;result.foreground_coverage=coverage;result.background_leak=leak;result.valid=true;
            result.conflict_colors=0;
            for(size_t c=0;c<conflicting.size();++c)
                if(conflicting[c]>int(inside.size()*.1f)) result.conflict_colors|=1u<<c;
        }
    }
    result.message=result.valid?(result.conflict_colors?"HSV ready; overlapping colors also need sampling":"Recommended HSV ready"):
        "Target and background need clearer separation";
    return result;
}

cv::Mat edge_lab_image(const cv::Mat &bgr) {
    if(bgr.empty()) return {};
    const float scale=std::min(1.f,640.f/std::max(bgr.cols,bgr.rows));
    cv::Mat small,normalized,lab;
    cv::resize(bgr,small,{},scale,scale,cv::INTER_AREA);
    small.convertTo(normalized,CV_32FC3,1./255.);
    cv::cvtColor(normalized,lab,cv::COLOR_BGR2Lab);
    return lab;
}
float lab_region_distance(cv::Vec3f value,cv::Vec3f center,cv::Vec3f sigma) {
    const auto d=value-center;
    return std::sqrt(d[0]*d[0]/(sigma[0]*sigma[0])+d[1]*d[1]/(sigma[1]*sigma[1])+d[2]*d[2]/(sigma[2]*sigma[2]));
}
bool lab_region_matches(cv::Vec3f value,const LabRegionModel &model,int tolerance) {
    const float foreground=lab_region_distance(value,model.target,model.sigma);
    return foreground<=tolerance*.1f && foreground+.25f<lab_region_distance(value,model.background,model.sigma);
}
cv::Mat lab_region_mask(const cv::Mat &lab,const LabRegionModel &model,int tolerance) {
    if(lab.empty()) return {};
    cv::Mat mask(lab.size(),CV_8U);
    for(int y=0;y<lab.rows;++y) for(int x=0;x<lab.cols;++x)
        mask.at<uchar>(y,x)=lab_region_matches(lab.at<cv::Vec3f>(y,x),model,tolerance)?255:0;
    return mask;
}
ThresholdSuggestion recommend_edge_lab(const cv::Mat &bgr,cv::Point target,cv::Point background) {
    ThresholdSuggestion result;
    if(bgr.empty() || !cv::Rect({},bgr.size()).contains(target) || !cv::Rect({},bgr.size()).contains(background)) {
        result.message="Need target and background samples";return result;
    }
    const auto lab=edge_lab_image(bgr);
    const int radius=std::clamp(std::min(lab.rows,lab.cols)/60,3,8);
    auto patch=[&](cv::Point p) {
        p={p.x*lab.cols/bgr.cols,p.y*lab.rows/bgr.rows};
        return cv::Rect(p.x-radius,p.y-radius,2*radius+1,2*radius+1)&cv::Rect({},lab.size());
    };
    const auto foreground_box=patch(target),background_box=patch(background);
    if((foreground_box&background_box).area()>0 || foreground_box.area()<25 || background_box.area()<25) {
        result.message="Samples too close; choose interiors";return result;
    }
    std::array<std::vector<float>,3> fg,bg;
    auto collect=[&](cv::Rect box,auto &channels) {
        for(int y=box.y;y<box.br().y;++y) for(int x=box.x;x<box.br().x;++x)
            for(int c=0;c<3;++c) channels[c].push_back(lab.at<cv::Vec3f>(y,x)[c]);
    };
    collect(foreground_box,fg);collect(background_box,bg);
    auto percentile=[](std::vector<float> data,float fraction) {
        const size_t n=std::min(data.size()-1,size_t(std::lround((data.size()-1)*fraction)));
        std::nth_element(data.begin(),data.begin()+n,data.end());return data[n];
    };
    LabRegionModel model;
    for(int c=0;c<3;++c) {
        model.target[c]=percentile(fg[c],.5f);model.background[c]=percentile(bg[c],.5f);
        std::vector<float> deviations;
        for(float value:fg[c]) deviations.push_back(std::abs(value-model.target[c]));
        for(float value:bg[c]) deviations.push_back(std::abs(value-model.background[c]));
        model.sigma[c]=std::max(c==0?2.f:1.f,percentile(deviations,.5f)*1.4826f);
    }
    if(lab_region_distance(model.target,model.background,model.sigma)<2.5f) {
        result.message="Lab samples overlap; choose clearer interiors";return result;
    }
    std::vector<float> distances;
    for(size_t i=0;i<fg[0].size();++i)
        distances.push_back(lab_region_distance({fg[0][i],fg[1][i],fg[2][i]},model.target,model.sigma));
    result.tolerance=std::clamp(int(std::ceil((percentile(distances,.98f)+.3f)*10)),20,100);
    int retained=0,leaked=0;
    for(size_t i=0;i<fg[0].size();++i)
        retained+=lab_region_matches({fg[0][i],fg[1][i],fg[2][i]},model,result.tolerance);
    for(size_t i=0;i<bg[0].size();++i)
        leaked+=lab_region_matches({bg[0][i],bg[1][i],bg[2][i]},model,result.tolerance);
    result.foreground_coverage=float(retained)/fg[0].size();result.background_leak=float(leaked)/bg[0].size();
    if(result.foreground_coverage<.9f || result.background_leak>.1f) {
        result.message="Mixed or noisy samples; choose clearer interiors";return result;
    }
    auto mask=lab_region_mask(lab,model,result.tolerance);
    const cv::Point seed(target.x*lab.cols/bgr.cols,target.y*lab.rows/bgr.rows);
    if(!mask.at<uchar>(seed)) {result.message="Target click is an outlier; retry";return result;}
    cv::floodFill(mask,seed,128);mask=mask==128;
    if(cv::countNonZero(mask)<25) {result.message="Target region too small";return result;}
    cv::resize(mask,result.selection,bgr.size(),0,0,cv::INTER_NEAREST);
    cv::Mat ring;cv::dilate(mask,ring,cv::getStructuringElement(cv::MORPH_ELLIPSE,{17,17}));
    ring.setTo(0,mask);
    for(int y=0;y<ring.rows;++y) for(int x=0;x<ring.cols;++x) if(ring.at<uchar>(y,x)) {
        const auto value=lab.at<cv::Vec3f>(y,x);
        if(lab_region_distance(value,model.background,model.sigma)>result.tolerance*.1f ||
           lab_region_distance(value,model.background,model.sigma)>=lab_region_distance(value,model.target,model.sigma)) ring.at<uchar>(y,x)=0;
    }
    ring(background_box).setTo(255);
    cv::resize(ring,result.background,bgr.size(),0,0,cv::INTER_NEAREST);
    result.lab=model;result.valid=true;result.message="Full Lab model ready: USE to apply";
    return result;
}

void overlay_threshold_selection(cv::Mat &bgr,const ThresholdSuggestion &selection) {
    if(!selection.valid || selection.selection.empty() || selection.selection.size()!=bgr.size()) return;
    auto tint=[&](const cv::Mat &mask,cv::Scalar color) {
        if(mask.empty()) return;
        cv::Mat layer(bgr.size(),bgr.type(),color),mixed;
        cv::addWeighted(bgr,.7,layer,.3,0,mixed);mixed.copyTo(bgr,mask);
    };
    tint(selection.background,{220,140,30});tint(selection.selection,{40,210,50});
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(selection.selection.clone(),contours,cv::RETR_EXTERNAL,cv::CHAIN_APPROX_SIMPLE);
    cv::drawContours(bgr,contours,-1,{0,255,0},1,cv::LINE_AA);
}
