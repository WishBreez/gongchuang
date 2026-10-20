#include "home_locator.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <opencv2/imgproc.hpp>

namespace {
float cross(cv::Point2f a,cv::Point2f b) {return a.x*b.y-a.y*b.x;}
float gray(cv::Vec3b p) {return .114f*p[0]+.587f*p[1]+.299f*p[2];}
float blue_score(cv::Vec3b p) {
    const float b=p[0];
    return std::min({b-20.f,b-p[2]-std::max(6.f,b*.20f),
                     b-p[1]-std::max(3.f,b*.0625f)});
}
float sampled_gray(const cv::Mat &image,cv::Point2f p) {
    const int x=cvFloor(p.x),y=cvFloor(p.y);
    const int x1=std::min(x+1,image.cols-1),y1=std::min(y+1,image.rows-1);
    const float fx=p.x-x,fy=p.y-y;
    return (1-fy)*((1-fx)*gray(image.at<cv::Vec3b>(y,x))+fx*gray(image.at<cv::Vec3b>(y,x1)))+
           fy*((1-fx)*gray(image.at<cv::Vec3b>(y1,x))+fx*gray(image.at<cv::Vec3b>(y1,x1)));
}
bool inside(cv::Point2f p,const cv::Mat &image,int margin=0) {
    return p.x>=margin && p.y>=margin && p.x<=image.cols-1-margin && p.y<=image.rows-1-margin;
}
cv::Vec3b pixel(const cv::Mat &image,cv::Point2f p) {
    return image.at<cv::Vec3b>(cvRound(p.y),cvRound(p.x));
}
bool light_edge(const cv::Mat &bgr,const cv::Mat &mask,
                cv::Point2f corner,cv::Point2f ray,cv::Point2f normal,float length) {
    int count=0,good=0;
    const float end=std::min(40.f,length-2.f);
    for(int i=0;i<16;++i) {
        const auto p=corner+ray*(2.f+(end-2.f)*i/15.f);
        const auto a=p+normal*1.5f;
        if(!inside(a,bgr)) continue;
        bool observed=false,light=false;
        // Polygon vertices can be a few reduced pixels inside a printed edge.
        // Search outwards; stop at red so a narrow red border cannot be skipped.
        for(float distance:{1.f,2.f,3.f}) {
            const auto b=p-normal*distance;
            if(!inside(b,bgr)) continue;
            observed=true;
            const auto outside=pixel(bgr,b);
            const float peak=std::max({outside[0],outside[1],outside[2]});
            const float low=std::min({outside[0],outside[1],outside[2]});
            // A red border is not a floor edge, even when only partly visible.
            if(outside[2]>outside[0]*1.25f && outside[2]>outside[1]*1.25f) break;
            if(blue_score(outside)<0 && peak-low<=std::max(25.f,peak*.55f) &&
               gray(outside)>gray(pixel(bgr,a))+std::max(3.f,gray(outside)*.03f)) {
                light=true;break;
            }
        }
        if(!observed) continue;
        ++count;
        if(light && mask.at<uint8_t>(cvRound(a.y),cvRound(a.x))) ++good;
    }
    return count>=6 && good>=.65f*count;
}
bool straight_edge(const std::vector<cv::Point> &contour,cv::Point2f corner,
                   cv::Point2f ray,float length) {
    std::vector<cv::Point2f> points;
    for(const auto &p:contour) {
        const cv::Point2f delta=cv::Point2f(p)-corner;
        float t=delta.dot(ray);
        if(t>=1 && t<=std::min(40.f,length-1) && std::abs(cross(delta,ray))<=2.5f)
            points.push_back(p);
    }
    if(points.size()<5) return false;
    cv::Vec4f line;
    cv::fitLine(points,line,cv::DIST_L2,0,.01,.01);
    float squared=0;
    for(auto p:points) {float d=cross(p-cv::Point2f(line[2],line[3]),{line[0],line[1]});squared+=d*d;}
    return squared/points.size()<=1.8f;
}
std::optional<cv::Vec4f> refine(const cv::Mat &bgr,cv::Point2f corner,
                              cv::Point2f ray,cv::Point2f normal,float length,float scale) {
    std::vector<cv::Point2f> points;
    const float end=std::min(40.f*scale,length-scale);
    const int radius=cvCeil(3*scale);
    for(int i=0;i<28;++i) {
        auto p=corner+ray*(scale+(end-scale)*i/27.f);
        std::optional<cv::Point2f> best;
        float best_gain=0;
        for(int d=-radius;d<radius;++d) {
            const auto a=p+normal*float(d),b=a+normal;
            if(!inside(a,bgr) || !inside(b,bgr)) continue;
            const auto pa=pixel(bgr,a),pb=pixel(bgr,b);
            const float gradient=gray(pa)-gray(pb);
            if(gradient>2.f && blue_score(pb)>blue_score(pa)) {
                const float gain=gradient/(1.f+.04f*std::abs(d));
                if(gain>best_gain) {best=a+normal*.5f;best_gain=gain;}
            }
        }
        if(best) {
            float gradients[7]{};
            int peak=0;
            for(int k=0;k<7;++k) {
                const auto center=*best+normal*((k-3)*.5f);
                const auto a=center-normal*.5f,b=center+normal*.5f;
                if(inside(a,bgr) && inside(b,bgr))
                    gradients[k]=sampled_gray(bgr,a)-sampled_gray(bgr,b);
                if(gradients[k]>gradients[peak]) peak=k;
            }
            if(gradients[peak]<2.f) continue;
            float offset=(peak-3)*.5f;
            if(peak>0 && peak<6) {
                const float denominator=gradients[peak-1]-2*gradients[peak]+gradients[peak+1];
                if(denominator<-.01f)
                    offset+=std::clamp(.25f*(gradients[peak-1]-gradients[peak+1])/denominator,-.25f,.25f);
            }
            points.push_back(*best+normal*offset);
        }
    }
    if(points.size()<10) return {};
    cv::Vec4f line;
    cv::fitLine(points,line,cv::DIST_L2,0,.01,.01);
    std::vector<cv::Point2f> inliers;
    for(auto p:points)
        if(std::abs(cross(p-cv::Point2f(line[2],line[3]),{line[0],line[1]}))<=2.f) inliers.push_back(p);
    if(inliers.size()<10 || inliers.size()<points.size()*.65) return {};
    // A circular object's arc can look locally straight at low resolution.
    // Both halves of a printed floor edge must retain the same direction.
    const cv::Mat samples(inliers);
    const int half=int(inliers.size()/2);
    cv::Vec4f first,last;
    cv::fitLine(samples.rowRange(0,half),first,cv::DIST_L2,0,.01,.01);
    cv::fitLine(samples.rowRange(half,samples.rows),last,cv::DIST_L2,0,.01,.01);
    if(std::abs(cross({first[0],first[1]},{last[0],last[1]}))>.22f) return {};
    cv::fitLine(inliers,line,cv::DIST_L2,0,.01,.01);
    float low=1e9f,high=-1e9f;
    for(auto p:inliers) {float t=p.dot(ray);low=std::min(low,t);high=std::max(high,t);}
    if(high-low<std::max(8.f,4*scale)) return {};
    return line;
}
}

HomeResult HomeLocator::scan(const cv::Mat &bgr,int longest_side) {
    const auto start=std::chrono::steady_clock::now();
    HomeResult result;
    if(bgr.empty() || bgr.type()!=CV_8UC3) return result;
    const float reduction=std::max(1.f,float(std::max(bgr.cols,bgr.rows))/longest_side);
    cv::resize(bgr,small_,{std::max(1,cvRound(bgr.cols/reduction)),std::max(1,cvRound(bgr.rows/reduction))},0,0,cv::INTER_NEAREST);
    const float sx=float(bgr.cols)/small_.cols,sy=float(bgr.rows)/small_.rows;
    mask_.create(small_.size(),CV_8UC1);
    for(int y=0;y<small_.rows;++y) {
        const auto *pixels=small_.ptr<cv::Vec3b>(y);
        auto *mask=mask_.ptr<uint8_t>(y);
        for(int x=0;x<small_.cols;++x) mask[x]=blue_score(pixels[x])>=0?255:0;
    }
    static const cv::Mat kernel=cv::getStructuringElement(cv::MORPH_RECT,{3,3});
    cv::morphologyEx(mask_,mask_,cv::MORPH_CLOSE,kernel,{-1,-1},1,cv::BORDER_CONSTANT,0);
    const auto segmented=std::chrono::steady_clock::now();
    result.mask_ms=std::chrono::duration<double,std::milli>(segmented-start).count();
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask_,contours,cv::RETR_EXTERNAL,cv::CHAIN_APPROX_NONE);
    std::vector<cv::Point2f> candidates;
    for(const auto &contour:contours) {
        if(cv::contourArea(contour)<40) continue;
        std::vector<cv::Point> polygon;
        cv::approxPolyDP(contour,polygon,std::min(2.,std::max(1.,cv::arcLength(contour,true)*.006)),true);
        // Blur and print texture can split one physical corner into a short
        // chamfer. Merge it before testing the two long boundary directions.
        bool merged=true;
        while(merged && polygon.size()>3) {
            merged=false;
            for(size_t i=0;i<polygon.size();++i) {
                const size_t next=(i+1)%polygon.size();
                if(cv::norm(polygon[i]-polygon[next])>=6.f) continue;
                polygon[i]=(polygon[i]+polygon[next])/2;
                polygon.erase(polygon.begin()+next);
                merged=true;break;
            }
        }
        if(polygon.size()<3) continue;
        for(size_t i=0;i<polygon.size();++i) {
            const cv::Point2f p=polygon[i];
            cv::Point2f rays[2]={cv::Point2f(polygon[(i+polygon.size()-1)%polygon.size()])-p,
                                cv::Point2f(polygon[(i+1)%polygon.size()])-p};
            float lengths[2]={float(cv::norm(rays[0])),float(cv::norm(rays[1]))};
            if(std::min(lengths[0],lengths[1])<6) continue;
            for(int k=0;k<2;++k) rays[k]*=1.f/lengths[k];
            if(std::abs(rays[0].dot(rays[1]))>.65f) continue;
            // Only convex blue corners: not an occluder's concave notch.
            const cv::Point2f probe=p+(rays[0]+rays[1])*3.f;
            if(!inside(probe,small_) || !mask_.at<uint8_t>(cvRound(probe.y),cvRound(probe.x))) continue;
            cv::Point2f normals[2];
            bool valid=true;
            for(int k=0;k<2;++k) {
                normals[k]={-rays[k].y,rays[k].x};
                if(normals[k].dot(rays[1-k])<0) normals[k]*=-1;
                if(!light_edge(small_,mask_,p,rays[k],normals[k],lengths[k]) ||
                   !straight_edge(contour,p,rays[k],lengths[k])) {valid=false;break;}
            }
            if(!valid) continue;
            const cv::Point2f original((p.x+.5f)*sx-.5f,(p.y+.5f)*sy-.5f);
            const auto refine_start=std::chrono::steady_clock::now();
            std::optional<cv::Vec4f> lines[2];
            for(int k=0;k<2;++k) {
                cv::Point2f ray(rays[k].x*sx,rays[k].y*sy);
                const float gain=cv::norm(ray);ray*=1.f/gain;
                cv::Point2f normal(-ray.y,ray.x);
                if(normal.dot({normals[k].x*sx,normals[k].y*sy})<0) normal*=-1;
                lines[k]=refine(bgr,original,ray,normal,lengths[k]*gain,gain);
            }
            result.refine_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-refine_start).count();
            if(!lines[0] || !lines[1]) continue;
            const auto a=*lines[0],b=*lines[1];
            const cv::Point2f v(a[0],a[1]),w(b[0],b[1]),pa(a[2],a[3]),pb(b[2],b[3]);
            const float denominator=cross(v,w);
            if(std::abs(denominator)<.5f) continue;
            const auto intersection=pa+v*(cross(pb-pa,w)/denominator);
            if(!inside(intersection,bgr) || cv::norm(intersection-original)>4*reduction) continue;
            // Fragmented texture can produce duplicate proposals for one corner.
            bool duplicate=false;
            for(auto prior:candidates) if(cv::norm(prior-intersection)<6.f) duplicate=true;
            if(duplicate) continue;
            candidates.push_back(intersection);
            result.point=intersection;
            result.edges={intersection,intersection+cv::Point2f(rays[0].x*sx,rays[0].y*sy)*std::min(40.f,lengths[0]),
                          intersection+cv::Point2f(rays[1].x*sx,rays[1].y*sy)*std::min(40.f,lengths[1])};
        }
    }
    // Never choose arbitrarily between multiple equally plausible floor corners.
    if(candidates.size()!=1) {result.point.reset();result.edges.clear();}
    result.detect_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    result.candidate_ms=std::max(0.,result.detect_ms-result.mask_ms-result.refine_ms);
    return result;
}


HomeResult HomeLocator::detect(const cv::Mat &bgr) {
    const auto start=std::chrono::steady_clock::now();
    HomeResult prior_attempt;
    if(bgr.empty() || bgr.type()!=CV_8UC3) {previous_.reset();return {};}
    if(previous_ && previous_size_==bgr.size()) {
        const int x0=std::max(0,cvFloor(previous_->x)-144),y0=std::max(0,cvFloor(previous_->y)-144);
        const int x1=std::min(bgr.cols,cvCeil(previous_->x)+144),y1=std::min(bgr.rows,cvCeil(previous_->y)+144);
        const cv::Rect bounds(x0,y0,x1-x0,y1-y0);
        prior_attempt=scan(bgr(bounds),160);
        if(prior_attempt.point) {
            *prior_attempt.point+=cv::Point2f(bounds.tl());
            for(auto &edge:prior_attempt.edges) edge+=cv::Point2f(bounds.tl());
            if(cv::norm(*prior_attempt.point-*previous_)<96.f) {
                previous_=prior_attempt.point;
                prior_attempt.local_search=true;
                prior_attempt.detect_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
                return prior_attempt;
            }
        }
    }
    auto result=scan(bgr,320);
    result.mask_ms+=prior_attempt.mask_ms;result.refine_ms+=prior_attempt.refine_ms;
    result.candidate_ms+=prior_attempt.candidate_ms;
    result.detect_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    previous_=result.point;previous_size_=bgr.size();
    return result;
}
