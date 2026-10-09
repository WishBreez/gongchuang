#include "disk_locator.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <vector>
#include <opencv2/imgproc.hpp>

namespace {
constexpr int HISTORY=5, MIN_VOTES=3;
constexpr float MIN_CONF=.60f;

template<class T> float median(std::vector<T> values) {
    if (values.empty()) return 0;
    const auto middle=values.begin()+values.size()/2;
    std::nth_element(values.begin(),middle,values.end());
    float result=float(*middle);
    if (values.size()%2==0) {
        const auto lower=std::max_element(values.begin(),middle);
        result=(result+float(*lower))*.5f;
    }
    return result;
}

std::string blue_family(const cv::Vec3f &bgr) {
    cv::Mat pixel(1,1,CV_8UC3);
    for(int c=0;c<3;++c) pixel.at<cv::Vec3b>(0,0)[c]=cv::saturate_cast<uchar>(std::lround(bgr[c]));
    cv::Mat hsv;
    cv::cvtColor(pixel,hsv,cv::COLOR_BGR2HSV);
    int saturation=hsv.at<cv::Vec3b>(0,0)[1];
    if(saturation<=170) return "light_blue";
    if(saturation>=190) return "blue";
    cv::Mat samples(1,3,CV_8UC3);
    const std::array<cv::Vec3f,3> colors{{bgr,{185,85,25},{235,190,105}}};
    for(int i=0;i<3;++i) {
        float peak=std::max({1.f,colors[i][0],colors[i][1],colors[i][2]});
        for(int c=0;c<3;++c) samples.at<cv::Vec3b>(0,i)[c]=cv::saturate_cast<uchar>(colors[i][c]*200.f/peak);
    }
    cv::Mat lab;
    cv::cvtColor(samples,lab,cv::COLOR_BGR2Lab);
    auto p=lab.at<cv::Vec3b>(0,0), b=lab.at<cv::Vec3b>(0,1), l=lab.at<cv::Vec3b>(0,2);
    float db=cv::norm(cv::Vec3f(p)-cv::Vec3f(b));
    float dl=cv::norm(cv::Vec3f(p)-cv::Vec3f(l));
    if(db+8<dl) return "blue";
    if(dl+8<db) return "light_blue";
    return {};
}

unsigned chromatic_bits(const cv::Vec3f &hsv,const cv::Vec3f &bgr) {
    float h=hsv[0],s=hsv[1],v=hsv[2], b=bgr[0],g=bgr[1],r=bgr[2];
    if(s<45 || v<35) return 0;
    unsigned bits=0;
    if(h<=23 && s>=100 && v>=55) bits|=1;
    if(h>=15 && h<=40 && s>=45 && v>=55 && std::min(r,g)-b>=12) bits|=2;
    if(h>=43 && h<=94 && s>=65 && v>=45 && g>=b) bits|=4;
    if(h>=85 && h<=125 && s>=80 && b-g>=1) bits|=8;
    return bits;
}

std::string chromatic_color(const cv::Vec3f &hsv,const cv::Vec3f &bgr) {
    switch(chromatic_bits(hsv,bgr)) {
        case 1:return "red";
        case 2:return "yellow";
        case 4:return "green";
        case 8:return "blue";
        default:return {}; // Multiple matches are ambiguous.
    }
}

std::string classify_median(const cv::Vec3f &hsv,const cv::Vec3f &bgr) {
    auto color=chromatic_color(hsv,bgr);
    return color=="blue"?blue_family(bgr):color;
}

bool supports(const std::string &color,const cv::Vec3b &hsv,const cv::Vec3b &bgr) {
    auto matched=chromatic_color(cv::Vec3f(hsv),cv::Vec3f(bgr));
    return !matched.empty() && matched==(color=="light_blue"?"blue":color);
}

bool pale_yellow_pixel(const cv::Vec3b &hsv,const cv::Vec3b &bgr) {
    return hsv[0]>=15 && hsv[0]<=40 && hsv[1]>=25 && hsv[2]>=55 &&
        std::min(int(bgr[1]),int(bgr[2]))-int(bgr[0])>=8;
}

std::vector<std::vector<cv::Point>> candidate_contours(const cv::Mat &mask,double min_area) {
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask.clone(),contours,cv::RETR_EXTERNAL,cv::CHAIN_APPROX_SIMPLE);
    std::sort(contours.begin(),contours.end(),[](const auto &a,const auto &b){return cv::contourArea(a)>cv::contourArea(b);});
    contours.erase(std::remove_if(contours.begin(),contours.end(),[&](const auto &contour) {
        return cv::contourArea(contour)<min_area;
    }),contours.end());
    return contours;
}

void extend_yellow_outline(cv::Mat &seed_mask,const cv::Mat &pale_mask,double min_area) {
    if(cv::countNonZero(seed_mask)==0) return;
    cv::Mat labels;
    int count=cv::connectedComponents(pale_mask,labels,8,CV_32S);
    std::vector<int> seeds(count,0);
    for(int y=0;y<labels.rows;++y) for(int x=0;x<labels.cols;++x)
        if(seed_mask.at<uchar>(y,x)) ++seeds[labels.at<int>(y,x)];
    const int minimum_seeds=std::max(6,int(std::ceil(min_area*.05)));
    // Only grow components anchored in confirmed yellow; detached tinted
    // background and ambiguous red/yellow pixels cannot seed the outline.
    for(int y=0;y<labels.rows;++y) for(int x=0;x<labels.cols;++x) {
        int label=labels.at<int>(y,x);
        if(label>0 && seeds[label]>=minimum_seeds) seed_mask.at<uchar>(y,x)=255;
    }
}

std::vector<cv::Point> closed_outline(const std::vector<cv::Point> &contour) {
    std::vector<cv::Point> hull;
    cv::convexHull(contour,hull);
    std::vector<cv::Point> outline;
    cv::approxPolyDP(hull,outline,cv::arcLength(hull,true)*.005,true);
    return outline;
}

MaterialResult measure(const cv::Mat &bgr,const cv::Mat &hsv,const std::vector<cv::Point> &contour,
                       int erosion_size,double area_scale) {
    cv::Mat object_mask=cv::Mat::zeros(hsv.size(),CV_8UC1);
    cv::drawContours(object_mask,std::vector<std::vector<cv::Point>>{contour},-1,255,cv::FILLED);
    cv::erode(object_mask,object_mask,cv::Mat::ones(erosion_size,erosion_size,CV_8UC1));
    std::vector<cv::Vec3b> bgr_values,hsv_values;
    auto gather=[&](bool reject_glints) {
        bgr_values.clear(); hsv_values.clear();
        for(int y=0;y<hsv.rows;++y) for(int x=0;x<hsv.cols;++x) {
            if(!object_mask.at<uchar>(y,x)) continue;
            auto h=hsv.at<cv::Vec3b>(y,x);
            if(reject_glints && ((h[2]>238 && h[1]<38) || h[2]<=18)) continue;
            hsv_values.push_back(h); bgr_values.push_back(bgr.at<cv::Vec3b>(y,x));
        }
    };
    gather(true);
    if(hsv_values.size()<size_t(std::max(6,int(std::lround(25*area_scale))))) gather(false);
    if(hsv_values.empty()) return {};
    cv::Vec3f hm{},bm{};
    for(int c=0;c<3;++c) {
        std::vector<int> h,b;
        h.reserve(hsv_values.size()); b.reserve(bgr_values.size());
        for(size_t i=0;i<hsv_values.size();++i) {h.push_back(hsv_values[i][c]); b.push_back(bgr_values[i][c]);}
        hm[c]=median(h); bm[c]=median(b);
    }
    auto support=[&](const std::string &color) {
        if(color.empty()) return 0.f;
        int count=0;
        for(size_t i=0;i<hsv_values.size();++i) count+=supports(color,hsv_values[i],bgr_values[i]);
        return float(count)/float(hsv_values.size());
    };
    std::string raw=classify_median(hm,bm);
    float confidence=support(raw);
    if(confidence<MIN_CONF) {
        raw.clear(); confidence=0;
        for(const char *c:{"red","yellow","green","blue"}) {
            float candidate=support(c);
            if(candidate>confidence) {raw=c;confidence=candidate;}
        }
        if(raw=="blue") raw=blue_family(bm);
    }
    if(raw.empty() || confidence<MIN_CONF) return {};
    const auto moments=cv::moments(contour);
    if(moments.m00<=0) return {};
    return {raw,raw,confidence,
            cv::Point2f(float(moments.m10/moments.m00),float(moments.m01/moments.m00))};
}
}

MaterialResult classify_material_roi(const cv::Mat &roi_bgr,double min_area,int morphology_size) {
    if(roi_bgr.empty()) return {};
    double area_scale=min_area/600;
    cv::Mat hsv;
    cv::cvtColor(roi_bgr,hsv,cv::COLOR_BGR2HSV);
    std::array<std::vector<int>,3> reference;
    for(int y=0;y<roi_bgr.rows;++y) for(int x=0;x<roi_bgr.cols;++x) {
        auto h=hsv.at<cv::Vec3b>(y,x);
        auto pixel=roi_bgr.at<cv::Vec3b>(y,x);
        if(h[1]<=35 && h[2]>=100 && !pale_yellow_pixel(h,pixel)) {
            for(int c=0;c<3;++c) reference[c].push_back(pixel[c]);
        }
    }
    cv::Mat corrected=roi_bgr.clone();
    if(reference[0].size()>=size_t(std::max(125,int(std::lround(500*area_scale))))) {
        std::array<float,3> med{};
        for(int c=0;c<3;++c) med[c]=median(reference[c]);
        if(*std::min_element(med.begin(),med.end())>=1) {
            float neutral=(med[0]+med[1]+med[2])/3;
            std::array<float,3> gains{};
            for(int c=0;c<3;++c) gains[c]=std::clamp(neutral/med[c],.75f,1.33f);
            corrected.create(roi_bgr.size(),roi_bgr.type());
            for(int y=0;y<roi_bgr.rows;++y) for(int x=0;x<roi_bgr.cols;++x) {
                auto pixel=roi_bgr.at<cv::Vec3b>(y,x);
                auto &out=corrected.at<cv::Vec3b>(y,x);
                for(int c=0;c<3;++c) out[c]=cv::saturate_cast<uchar>(int(pixel[c]*gains[c]));
            }
            cv::cvtColor(corrected,hsv,cv::COLOR_BGR2HSV);
        }
    }
    // Separate color families so a tinted map or another color cannot join
    // the material silhouette through the former broad S>=22 mask.
    const std::array<const char *,5> families{{"red","yellow","green","blue","unknown"}};
    std::array<cv::Mat,5> masks;
    for(auto &mask:masks) mask=cv::Mat::zeros(roi_bgr.size(),CV_8UC1);
    cv::Mat pale_yellow=cv::Mat::zeros(roi_bgr.size(),CV_8UC1);
    cv::Mat yellow_barrier=cv::Mat::zeros(roi_bgr.size(),CV_8UC1);
    for(int y=0;y<roi_bgr.rows;++y) for(int x=0;x<roi_bgr.cols;++x) {
        auto h=hsv.at<cv::Vec3b>(y,x), b=corrected.at<cv::Vec3b>(y,x);
        unsigned bits=chromatic_bits(cv::Vec3f(h),cv::Vec3f(b));
        int match=bits==1?0:(bits==2?1:(bits==4?2:(bits==8?3:-1)));
        if(match>=0) masks[match].at<uchar>(y,x)=255;
        else if(bits || (h[1]>=100 && h[2]>=25))
            masks[4].at<uchar>(y,x)=255; // Ambiguous/unsupported colors are unknown, not empty.
        if(match==1 || (bits==0 && pale_yellow_pixel(h,b)))
            pale_yellow.at<uchar>(y,x)=255;
        else if(bits || (h[1]>=100 && h[2]>=25))
            yellow_barrier.at<uchar>(y,x)=255;
    }
    cv::Mat kernel=cv::getStructuringElement(cv::MORPH_ELLIPSE,{morphology_size,morphology_size});
    // Join small pale/glint gaps before opening can enlarge them into false dents.
    cv::morphologyEx(pale_yellow,pale_yellow,cv::MORPH_CLOSE,kernel,{-1,-1},morphology_size==3?3:2);
    pale_yellow.setTo(0,yellow_barrier);
    extend_yellow_outline(masks[1],pale_yellow,min_area);
    auto clean=[&](cv::Mat &mask) {
        cv::morphologyEx(mask,mask,cv::MORPH_OPEN,kernel);
        cv::morphologyEx(mask,mask,cv::MORPH_CLOSE,kernel,{-1,-1},2);
    };
    MaterialResult best;
    MaterialResult rejected;
    double best_score=-1;
    bool any_candidate=false;
    for(int i=0;i<int(masks.size());++i) {
        if(cv::countNonZero(masks[i])<min_area) continue;
        clean(masks[i]);
        const auto candidates=candidate_contours(masks[i],min_area);
        any_candidate=any_candidate || !candidates.empty();
        for(const auto &contour:candidates) {
            auto outline=closed_outline(contour);
            MaterialResult result=measure(corrected,hsv,contour,
                                          morphology_size==7?5:3,area_scale);
            result.contour=outline;result.shape_valid=true;
            const bool matches_family=result.raw_color==families[i] ||
                (i==3 && result.raw_color=="light_blue");
            if(i==4 || result.confidence<MIN_CONF || !matches_family) {
                result.color="unknown";result.raw_color="unknown";result.confidence=0;result.center.reset();
                if(rejected.contour.empty()) rejected=result;
                continue;
            }
            auto moments=cv::moments(outline);
            result.center=cv::Point2f(float(moments.m10/moments.m00),float(moments.m01/moments.m00));
            double score=result.confidence*cv::contourArea(contour);
            if(score>best_score) {best=result;best_score=score;}
        }
    }
    if(best_score>=0) return best;
    // A faint yellow silhouette is uncertain material, not an empty slot.
    // Without enough strict color support it must never become fresh yellow.
    // Near-uniform weak yellow across the ROI is background tint, not object evidence.
    int pale_pixels=cv::countNonZero(pale_yellow);
    if(pale_pixels>=min_area && pale_pixels<roi_bgr.total()*.90) {
        clean(pale_yellow);
        for(const auto &contour:candidate_contours(pale_yellow,min_area)) {
            auto outline=closed_outline(contour);
            MaterialResult uncertain;
            uncertain.contour=outline;uncertain.shape_valid=true;
            return uncertain;
        }
    }
    if(any_candidate) return rejected;
    return {"empty","empty",1.f};
}
