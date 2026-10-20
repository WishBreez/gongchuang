#include "disk_locator.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <stdexcept>
#include <vector>
#include <opencv2/imgproc.hpp>

namespace {
constexpr int HISTORY=5, MIN_VOTES=3;
constexpr float MIN_CONF=.60f;

unsigned chromatic_bits(const cv::Vec3f &hsv,const cv::Vec3f &bgr,const MaterialHsvConfig &config) {
    return material_hsv_matches(hsv,bgr,config);
}

bool pale_yellow_pixel(const cv::Vec3b &hsv,const cv::Vec3b &bgr,const MaterialHsvConfig &config) {
    auto bounds=config.colors[kYellow];
    bounds.s_low=std::max(0,bounds.s_low-20);
    return bounds.contains(cv::Vec3f(hsv)) &&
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
                       int erosion_size,double area_scale,const MaterialHsvConfig &config) {
    cv::Mat object_mask=cv::Mat::zeros(hsv.size(),CV_8UC1);
    cv::drawContours(object_mask,std::vector<std::vector<cv::Point>>{contour},-1,255,cv::FILLED);
    cv::erode(object_mask,object_mask,cv::Mat::ones(erosion_size,erosion_size,CV_8UC1));
    int sample_count=0;
    const cv::Rect bounds=cv::boundingRect(contour)&cv::Rect({},hsv.size());
    std::array<int,kMaterialColors.size()> support_counts{};
    auto gather=[&](bool reject_glints) {
        sample_count=0;support_counts.fill(0);
        for(int y=bounds.y;y<bounds.y+bounds.height;++y) {
            const auto *mask=object_mask.ptr<uchar>(y);
            const auto *hs=hsv.ptr<cv::Vec3b>(y),*bs=bgr.ptr<cv::Vec3b>(y);
            for(int x=bounds.x;x<bounds.x+bounds.width;++x) {
                if(!mask[x]) continue;
                const auto h=hs[x],b=bs[x];
                if(reject_glints && ((h[2]>238 && h[1]<38) || h[2]<=18)) continue;
                ++sample_count;
                const auto bits=chromatic_bits(cv::Vec3f(h),cv::Vec3f(b),config);
                // Each matching range gets a vote on the same object interior.
                for(size_t i=0;i<kMaterialColors.size();++i)
                    if(bits&(1u<<i)) ++support_counts[i];
            }
        }
    };
    gather(true);
    if(sample_count<std::max(6,int(std::lround(25*area_scale)))) gather(false);
    if(!sample_count) return {};
    int winner=0,runner_up=0;
    for(size_t i=1;i<support_counts.size();++i)
        if(support_counts[i]>support_counts[winner]) winner=int(i);
    for(size_t i=0;i<support_counts.size();++i)
        if(int(i)!=winner) runner_up=std::max(runner_up,support_counts[i]);
    const float confidence=float(support_counts[winner])/sample_count;
    if(support_counts[winner]<=runner_up || confidence<MIN_CONF) return {};
    const std::string raw=kMaterialColors[winner].name;
    const auto moments=cv::moments(contour);
    if(moments.m00<=0) return {};
    return {raw,raw,confidence,
            cv::Point2f(float(moments.m10/moments.m00),float(moments.m01/moments.m00))};
}
}

MaterialPreview preview_material_color(const cv::Mat &bgr,const MaterialHsvConfig &config,int color,
                                      double min_area,int morphology_size) {
    MaterialPreview preview;
    if(bgr.empty()) return preview;
    if(color<0 || color>=int(kMaterialColors.size())) throw std::invalid_argument("invalid preview color");
    preview.corrected=bgr.clone();preview.mask=cv::Mat::zeros(bgr.size(),CV_8U);
    cv::Mat hsv;cv::cvtColor(bgr,hsv,cv::COLOR_BGR2HSV);
    cv::Mat pale,barrier;
    if(color==kYellow) {pale=cv::Mat::zeros(bgr.size(),CV_8U);barrier=cv::Mat::zeros(bgr.size(),CV_8U);}
    const unsigned selected=1u<<color;
    std::array<int,kMaterialColors.size()> overlapping{};
    int selected_count=0;
    for(int y=0;y<bgr.rows;++y) for(int x=0;x<bgr.cols;++x) {
        const auto h=hsv.at<cv::Vec3b>(y,x),b=bgr.at<cv::Vec3b>(y,x);
        if(color!=kYellow && !config.colors[color].contains(cv::Vec3f(h))) continue;
        const unsigned bits=chromatic_bits(cv::Vec3f(h),cv::Vec3f(b),config);
        if(bits&selected) {
            ++selected_count;
            for(size_t c=0;c<kMaterialColors.size();++c)
                if(c!=size_t(color) && (bits&(1u<<c))) ++overlapping[c];
            preview.mask.at<uchar>(y,x)=255;
        }
        if(color==kYellow) {
            if((bits&selected) || (bits==0 && pale_yellow_pixel(h,b,config))) pale.at<uchar>(y,x)=255;
            else if(bits || (h[1]>=100 && h[2]>=25)) barrier.at<uchar>(y,x)=255;
        }
    }
    for(size_t c=0;c<overlapping.size();++c)
        if(overlapping[c]>std::max(5,int(selected_count*.1f))) preview.conflict_colors|=1u<<c;
    const auto kernel=cv::getStructuringElement(cv::MORPH_ELLIPSE,{morphology_size,morphology_size});
    if(color==kYellow) {
        cv::morphologyEx(pale,pale,cv::MORPH_CLOSE,kernel,{-1,-1},morphology_size==3?3:2);
        pale.setTo(0,barrier);extend_yellow_outline(preview.mask,pale,min_area);
    }
    if(cv::countNonZero(preview.mask)>=min_area) {
        cv::morphologyEx(preview.mask,preview.mask,cv::MORPH_OPEN,kernel);
        cv::morphologyEx(preview.mask,preview.mask,cv::MORPH_CLOSE,kernel,{-1,-1},2);
    }
    return preview;
}

MaterialResult classify_material_roi(const cv::Mat &roi_bgr,double min_area,int morphology_size,
                                    const MaterialHsvConfig &config,MaterialPreview *preview,int preview_family) {
    if(roi_bgr.empty()) return {};
    double area_scale=min_area/600;
    cv::Mat hsv;
    cv::cvtColor(roi_bgr,hsv,cv::COLOR_BGR2HSV);
    const cv::Mat &corrected=roi_bgr;
    // Separate color families so a tinted map or another color cannot join
    // the material silhouette through the former broad S>=22 mask.
    constexpr int unknown=kMaterialColors.size();
    std::array<cv::Mat,kMaterialColors.size()+1> masks;
    std::array<int,kMaterialColors.size()> groups;
    std::iota(groups.begin(),groups.end(),0);
    auto root=[&](int i) {while(groups[i]!=i) i=groups[i];return i;};
    for(auto &mask:masks) mask=cv::Mat::zeros(roi_bgr.size(),CV_8UC1);
    cv::Mat pale_yellow=cv::Mat::zeros(roi_bgr.size(),CV_8UC1);
    cv::Mat yellow_barrier=cv::Mat::zeros(roi_bgr.size(),CV_8UC1);
    for(int y=0;y<roi_bgr.rows;++y) for(int x=0;x<roi_bgr.cols;++x) {
        auto h=hsv.at<cv::Vec3b>(y,x), b=corrected.at<cv::Vec3b>(y,x);
        unsigned bits=chromatic_bits(cv::Vec3f(h),cv::Vec3f(b),config);
        int first=-1;
        for(size_t i=0;i<kMaterialColors.size();++i) if(bits&(1u<<i)) {
            masks[i].at<uchar>(y,x)=255;
            if(first<0) first=int(i);
            else groups[root(int(i))]=root(first);
        }
        if(!bits && h[1]>=100 && h[2]>=25)
            masks[unknown].at<uchar>(y,x)=255;
        if((bits&(1u<<kYellow)) || (bits==0 && pale_yellow_pixel(h,b,config)))
            pale_yellow.at<uchar>(y,x)=255;
        else if(bits || (h[1]>=100 && h[2]>=25))
            yellow_barrier.at<uchar>(y,x)=255;
    }
    cv::Mat kernel=cv::getStructuringElement(cv::MORPH_ELLIPSE,{morphology_size,morphology_size});
    // Join small pale/glint gaps before opening can enlarge them into false dents.
    cv::morphologyEx(pale_yellow,pale_yellow,cv::MORPH_CLOSE,kernel,{-1,-1},morphology_size==3?3:2);
    pale_yellow.setTo(0,yellow_barrier);
    extend_yellow_outline(masks[kYellow],pale_yellow,min_area);
    auto clean=[&](cv::Mat &mask) {
        cv::morphologyEx(mask,mask,cv::MORPH_OPEN,kernel);
        cv::morphologyEx(mask,mask,cv::MORPH_CLOSE,kernel,{-1,-1},2);
    };
    if(preview) {
        preview->corrected=corrected.clone();
        preview->mask=masks.at(preview_family).clone();
        if(cv::countNonZero(preview->mask)>=min_area) clean(preview->mask);
    }
    // Ranges sharing pixels describe the same possible object. Compare them
    // over one common silhouette, rather than accepting a smaller exclusive patch.
    for(size_t i=0;i<groups.size();++i) if(root(int(i))!=int(i))
        cv::bitwise_or(masks[root(int(i))],masks[i],masks[root(int(i))]);
    MaterialResult best;
    MaterialResult rejected;
    double best_score=-1;
    bool any_candidate=false;
    for(int i=0;i<int(masks.size());++i) {
        if(i!=unknown && root(i)!=i) continue;
        if(cv::countNonZero(masks[i])<min_area) continue;
        clean(masks[i]);
        const auto candidates=candidate_contours(masks[i],min_area);
        any_candidate=any_candidate || !candidates.empty();
        for(const auto &contour:candidates) {
            auto outline=closed_outline(contour);
            MaterialResult result=measure(corrected,hsv,contour,
                                          morphology_size==7?5:3,area_scale,config);
            result.contour=outline;result.shape_valid=true;
            bool matches_family=false;
            for(size_t c=0;c<kMaterialColors.size();++c)
                if(root(int(c))==i && result.raw_color==kMaterialColors[c].name) matches_family=true;
            if(i==unknown || result.confidence<MIN_CONF || !matches_family) {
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
