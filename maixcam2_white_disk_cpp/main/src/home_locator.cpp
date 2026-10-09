#include "home_locator.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <opencv2/imgproc.hpp>

namespace {
float cross(cv::Point2f a,cv::Point2f b) {return a.x*b.y-a.y*b.x;}
float gray(cv::Vec3b p) {return .114f*p[0]+.587f*p[1]+.299f*p[2];}
float blue_score(cv::Vec3b p) {
    return std::min(float(p[0])-p[2]-20.f,float(p[0])-p[1]-8.f);
}
bool inside(cv::Point2f p,const cv::Mat &image,int margin=0) {
    return p.x>=margin && p.y>=margin && p.x<image.cols-margin && p.y<image.rows-margin;
}
cv::Vec3b pixel(const cv::Mat &image,cv::Point2f p) {
    return image.at<cv::Vec3b>(cvRound(p.y),cvRound(p.x));
}
bool light_edge(const cv::Mat &bgr,const cv::Mat &hsv,const cv::Mat &mask,
                cv::Point2f corner,cv::Point2f ray,cv::Point2f normal,float length) {
    int count=0,good=0;
    const float end=std::min(40.f,length-2.f);
    for(int i=0;i<16;++i) {
        const auto p=corner+ray*(2.f+(end-2.f)*i/15.f);
        const auto a=p+normal*1.5f;
        if(!inside(a,bgr,1)) continue;
        bool observed=false,light=false;
        // Polygon vertices can be a few reduced pixels inside a printed edge.
        // Search outwards; stop at red so a narrow red border cannot be skipped.
        for(float distance:{1.f,2.f,3.f}) {
            const auto b=p-normal*distance;
            if(!inside(b,bgr,1)) continue;
            observed=true;
            const auto outside=pixel(hsv,b);
            if((outside[0]<15 || outside[0]>165) && outside[1]>90) break;
            if(outside[1]<85 && outside[2]>=45 && gray(pixel(bgr,b))>gray(pixel(bgr,a))+8.f) {
                light=true;break;
            }
        }
        if(!observed) continue;
        ++count;
        if(light && mask.at<uint8_t>(cvRound(a.y),cvRound(a.x))) ++good;
    }
    return count>=8 && good>=.8f*count;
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
    return squared/points.size()<=.6f;
}
std::optional<cv::Vec4f> refine(const cv::Mat &bgr,cv::Point2f corner,
                              cv::Point2f ray,cv::Point2f normal,float length,float scale) {
    std::vector<cv::Point2f> points;
    const float end=std::min(40.f*scale,length-scale);
    const int radius=cvCeil(3*scale);
    for(int i=0;i<28;++i) {
        auto p=corner+ray*(scale+(end-scale)*i/27.f);
        for(int d=-radius;d<radius;++d) {
            const auto a=p+normal*float(d),b=a+normal;
            if(!inside(a,bgr,1) || !inside(b,bgr,1)) continue;
            const float s0=blue_score(pixel(bgr,a)),s1=blue_score(pixel(bgr,b));
            if(s0<0 && s1>=0) {points.push_back(a+normal*(-s0/(s1-s0)));break;}
        }
    }
    if(points.size()<10) return {};
    cv::Vec4f line;
    cv::fitLine(points,line,cv::DIST_HUBER,0,.01,.01);
    std::vector<cv::Point2f> inliers;
    for(auto p:points)
        if(std::abs(cross(p-cv::Point2f(line[2],line[3]),{line[0],line[1]}))<=1.5f) inliers.push_back(p);
    if(inliers.size()<10 || inliers.size()<points.size()*.7) return {};
    cv::fitLine(inliers,line,cv::DIST_L2,0,.01,.01);
    float low=1e9f,high=-1e9f;
    for(auto p:inliers) {float t=p.dot(ray);low=std::min(low,t);high=std::max(high,t);}
    if(high-low<6*scale) return {};
    return line;
}
}

HomeResult HomeLocator::detect(const cv::Mat &bgr) {
    const auto start=std::chrono::steady_clock::now();
    HomeResult result;
    if(bgr.empty() || bgr.type()!=CV_8UC3) return result;
    const float reduction=std::max(1.f,float(std::max(bgr.cols,bgr.rows))/320.f);
    cv::resize(bgr,small_,{cvRound(bgr.cols/reduction),cvRound(bgr.rows/reduction)},0,0,cv::INTER_AREA);
    const float sx=float(bgr.cols)/small_.cols,sy=float(bgr.rows)/small_.rows;
    cv::cvtColor(small_,hsv_,cv::COLOR_BGR2HSV);
    cv::inRange(hsv_,cv::Scalar(90,75,25),cv::Scalar(135,255,255),mask_);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask_,contours,cv::RETR_EXTERNAL,cv::CHAIN_APPROX_NONE);
    int candidates=0;
    for(const auto &contour:contours) {
        if(cv::contourArea(contour)<40) continue;
        std::vector<cv::Point> polygon;
        cv::approxPolyDP(contour,polygon,std::min(2.,std::max(1.,cv::arcLength(contour,true)*.006)),true);
        if(polygon.size()<3) continue;
        for(size_t i=0;i<polygon.size();++i) {
            const cv::Point2f p=polygon[i];
            cv::Point2f rays[2]={cv::Point2f(polygon[(i+polygon.size()-1)%polygon.size()])-p,
                                cv::Point2f(polygon[(i+1)%polygon.size()])-p};
            float lengths[2]={float(cv::norm(rays[0])),float(cv::norm(rays[1]))};
            if(std::min(lengths[0],lengths[1])<8) continue;
            for(int k=0;k<2;++k) rays[k]*=1.f/lengths[k];
            if(std::abs(rays[0].dot(rays[1]))>.65f) continue;
            // Only convex blue corners: not an occluder's concave notch.
            const cv::Point2f probe=p+(rays[0]+rays[1])*3.f;
            if(!inside(probe,small_,1) || !mask_.at<uint8_t>(cvRound(probe.y),cvRound(probe.x))) continue;
            cv::Point2f normals[2];
            bool valid=true;
            for(int k=0;k<2;++k) {
                normals[k]={-rays[k].y,rays[k].x};
                if(normals[k].dot(rays[1-k])<0) normals[k]*=-1;
                if(!light_edge(small_,hsv_,mask_,p,rays[k],normals[k],lengths[k]) ||
                   !straight_edge(contour,p,rays[k],lengths[k])) {valid=false;break;}
            }
            if(!valid) continue;
            const cv::Point2f original((p.x+.5f)*sx-.5f,(p.y+.5f)*sy-.5f);
            std::optional<cv::Vec4f> lines[2];
            for(int k=0;k<2;++k) {
                cv::Point2f ray(rays[k].x*sx,rays[k].y*sy);
                const float gain=cv::norm(ray);ray*=1.f/gain;
                cv::Point2f normal(-ray.y,ray.x);
                if(normal.dot({normals[k].x*sx,normals[k].y*sy})<0) normal*=-1;
                lines[k]=refine(bgr,original,ray,normal,lengths[k]*gain,gain);
            }
            if(!lines[0] || !lines[1]) continue;
            const auto a=*lines[0],b=*lines[1];
            const cv::Point2f v(a[0],a[1]),w(b[0],b[1]),pa(a[2],a[3]),pb(b[2],b[3]);
            const float denominator=cross(v,w);
            if(std::abs(denominator)<.5f) continue;
            const auto intersection=pa+v*(cross(pb-pa,w)/denominator);
            if(!inside(intersection,bgr,1) || cv::norm(intersection-original)>4*reduction) continue;
            ++candidates;
            result.point=intersection;
            result.edges={intersection,intersection+cv::Point2f(rays[0].x*sx,rays[0].y*sy)*std::min(40.f,lengths[0]),
                          intersection+cv::Point2f(rays[1].x*sx,rays[1].y*sy)*std::min(40.f,lengths[1])};
        }
    }
    // Never choose arbitrarily between multiple equally plausible floor corners.
    if(candidates!=1) {result.point.reset();result.edges.clear();}
    result.detect_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    return result;
}
