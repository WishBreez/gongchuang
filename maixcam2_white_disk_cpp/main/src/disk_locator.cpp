#include "disk_locator.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>
#include <opencv2/imgproc.hpp>

namespace {
constexpr float PI=3.14159265358979323846f;
constexpr int BINS=96;
constexpr float MIN_RADIUS_RATIO=.22f, MAX_RADIUS_RATIO=1.12f;
constexpr float COARSE_RESIDUAL=2.2f, BOUNDARY_RESIDUAL=6.4f;
constexpr float MAX_MEDIAN=4.4f, MAX_P90=8.f;
constexpr float MIN_ARC_DEG=65.f, MAX_RMS=6.f;
constexpr float MIN_ANGULAR_SPAN_DEG=150.f;
constexpr size_t STABLE_FRAMES=5;
using Clock=std::chrono::steady_clock;
double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
std::mt19937 rng(20270915);

template<class T> float percentile(std::vector<T> values,float fraction) {
    if(values.empty()) return std::numeric_limits<float>::infinity();
    float index=(values.size()-1)*fraction;
    size_t lo=size_t(index),hi=std::min(values.size()-1,lo+1);
    std::nth_element(values.begin(),values.begin()+lo,values.end());
    float low=float(values[lo]);
    if(lo==hi) return low;
    std::nth_element(values.begin(),values.begin()+hi,values.end());
    return low+(float(values[hi])-low)*(index-lo);
}
float distance(cv::Point2f a,cv::Point2f b) { return cv::norm(a-b); }
bool radius_allowed(const DiskModel &model,const DiskSearchConfig &config) {
    float radius=model.radius();
    return std::isfinite(radius) && radius>=config.min_radius && radius<=config.max_radius;
}
DiskModel circle_model(cv::Point2f center,float radius) {
    DiskModel m; m.center=center;m.axes={radius,radius};return m;
}
std::optional<DiskModel> circle_from_three(cv::Point2f a,cv::Point2f b,cv::Point2f c) {
    double det=2*(a.x*(b.y-c.y)+b.x*(c.y-a.y)+c.x*(a.y-b.y));
    if(std::abs(det)<8) return std::nullopt;
    double q1=a.dot(a),q2=b.dot(b),q3=c.dot(c);
    double x=(q1*(b.y-c.y)+q2*(c.y-a.y)+q3*(a.y-b.y))/det;
    double y=(q1*(c.x-b.x)+q2*(a.x-c.x)+q3*(b.x-a.x))/det;
    double radius=std::hypot(a.x-x,a.y-y);
    if(!std::isfinite(x+y+radius)) return std::nullopt;
    return circle_model({float(x),float(y)},float(radius));
}
std::optional<DiskModel> least_squares_circle(const std::vector<cv::Point2f> &points) {
    if(points.size()<3) return std::nullopt;
    cv::Mat design(int(points.size()),3,CV_64F),target(int(points.size()),1,CV_64F),solution;
    for(size_t i=0;i<points.size();++i) {
        double x=points[i].x,y=points[i].y;
        design.at<double>(int(i),0)=x;design.at<double>(int(i),1)=y;
        design.at<double>(int(i),2)=1;target.at<double>(int(i),0)=-(x*x+y*y);
    }
    if(!cv::solve(design,target,solution,cv::DECOMP_SVD)) return std::nullopt;
    double x=-.5*solution.at<double>(0),y=-.5*solution.at<double>(1);
    double r2=x*x+y*y-solution.at<double>(2);
    if(r2<=0 || !std::isfinite(r2)) return std::nullopt;
    return circle_model({float(x),float(y)},float(std::sqrt(r2)));
}
std::optional<DiskModel> fit_ellipse(const std::vector<cv::Point2f> &points) {
    if(points.size()<5) return std::nullopt;
    try {
        auto fit=cv::fitEllipseAMS(points);
        DiskModel m;
        m.center=fit.center; m.axes={fit.size.width*.5f,fit.size.height*.5f};
        m.angle=fit.angle;m.ellipse=true;
        if(std::min(m.axes.width,m.axes.height)<=1 || !std::isfinite(m.center.x+m.center.y+m.radius()+m.angle)) return std::nullopt;
        return m;
    } catch(const cv::Exception &) {return std::nullopt;}
}
bool geometry_ok(const DiskModel &m,cv::Size size,float axis_ratio) {
    float side=float(std::min(size.width,size.height));
    if(m.radius()<MIN_RADIUS_RATIO*side || m.radius()>MAX_RADIUS_RATIO*side) return false;
    if(std::min(m.axes.width,m.axes.height)/std::max(m.axes.width,m.axes.height)<axis_ratio) return false;
    return m.center.x>=0 && m.center.x<size.width && m.center.y>=0 && m.center.y<size.height;
}
float residual(cv::Point2f p,const DiskModel &m) {
    float angle=m.angle*PI/180, c=std::cos(angle),s=std::sin(angle);
    float dx=p.x-m.center.x,dy=p.y-m.center.y;
    float x=(c*dx+s*dy)/std::max(m.axes.width,1.f);
    float y=(-s*dx+c*dy)/std::max(m.axes.height,1.f);
    return std::abs(std::hypot(x,y)-1.f)*m.radius();
}
std::vector<float> residuals(const std::vector<cv::Point2f> &points,const DiskModel &m) {
    std::vector<float> r; r.reserve(points.size());
    for(auto p:points) r.push_back(residual(p,m));
    return r;
}
int angle_bin(cv::Point2f p,const DiskModel &m,int count=48) {
    float a=m.angle*PI/180,c=std::cos(a),s=std::sin(a),dx=p.x-m.center.x,dy=p.y-m.center.y;
    float x=(c*dx+s*dy)/std::max(m.axes.width,1.f);
    float y=(-s*dx+c*dy)/std::max(m.axes.height,1.f);
    int bin=int(std::floor((std::atan2(y,x)+PI)*count/(2*PI)));
    return (bin+count)%count;
}
float coverage(const std::vector<cv::Point2f> &points,const DiskModel &m,int count=48) {
    std::vector<bool> seen(count);
    for(auto p:points) seen[angle_bin(p,m,count)]=true;
    return float(std::count(seen.begin(),seen.end(),true))/count;
}
float brightness(const cv::Mat &gray,const DiskModel &m) {
    std::vector<int> values;
    auto collect=[&](float scale,float angle) {
        float ca=std::cos(m.angle*PI/180),sa=std::sin(m.angle*PI/180);
        float x=m.axes.width*scale*std::cos(angle),y=m.axes.height*scale*std::sin(angle);
        int px=std::lround(m.center.x+ca*x-sa*y),py=std::lround(m.center.y+sa*x+ca*y);
        if(px>=0 && px<gray.cols && py>=0 && py<gray.rows) values.push_back(gray.at<uchar>(py,px));
    };
    collect(0,0);
    for(float scale:{.30f,.58f,.78f}) for(int i=0;i<24;++i) collect(scale,2*PI*i/24);
    return values.empty()?0:percentile(values,.65f)/255.f;
}
std::optional<DiskModel> ransac_circle(const std::vector<cv::Point2f> &points,cv::Size size,int iterations,float threshold) {
    if(points.size()<24) return std::nullopt;
    std::uniform_int_distribution<size_t> choose(0,points.size()-1);
    std::vector<cv::Point2f> best;
    float best_score=-1;
    for(int n=0;n<iterations;++n) {
        size_t a=choose(rng),b=choose(rng),c=choose(rng);
        if(a==b || a==c || b==c) continue;
        auto m=circle_from_three(points[a],points[b],points[c]);
        if(!m || !geometry_ok(*m,size,.70f)) continue;
        std::vector<cv::Point2f> support;
        for(auto p:points) if(residual(p,*m)<=threshold) support.push_back(p);
        if(support.size()<20) continue;
        float arc=coverage(support,*m);
        if(arc<.24f) continue;
        float score=support.size()*(.55f+arc);
        if(score>best_score) {best_score=score;best=std::move(support);}
    }
    if(best.empty()) return std::nullopt;
    auto result=least_squares_circle(best);
    if(result && geometry_ok(*result,size,.70f)) return result;
    return std::nullopt;
}
struct Scored {float score;DiskModel model;};
std::vector<DiskModel> deduplicate(std::vector<Scored> input,float inverse_scale) {
    std::sort(input.begin(),input.end(),[](const auto &a,const auto &b){return a.score>b.score;});
    std::vector<DiskModel> kept;
    for(auto &item:input) {
        auto &m=item.model; bool duplicate=false;
        for(auto &old:kept) if(distance(m.center,old.center)<.12f*m.radius() &&
            std::abs(m.radius()-old.radius())<.12f*m.radius()) {duplicate=true;break;}
        if(duplicate) continue;
        kept.push_back(m);
        if(kept.size()==4) break;
    }
    for(auto &m:kept) {m.center*=inverse_scale;m.axes.width*=inverse_scale;m.axes.height*=inverse_scale;}
    return kept;
}
cv::Rect clipped(float x,float y,float w,float h,cv::Size size) {
    int x0=std::clamp(int(std::lround(x)),0,size.width-1),y0=std::clamp(int(std::lround(y)),0,size.height-1);
    int x1=std::clamp(int(std::lround(x+w)),x0+1,size.width),y1=std::clamp(int(std::lround(y+h)),y0+1,size.height);
    return {x0,y0,x1-x0,y1-y0};
}
struct Coarse {cv::Mat gray,edges;cv::Rect roi;float scale;};
Coarse coarse_frame(const cv::Mat &bgr,const std::optional<DiskModel> &previous,
                    bool use_previous,const DiskSearchConfig &config) {
    Coarse out;out.scale=std::min(1.f,320.f/bgr.cols);
    cv::resize(bgr,out.gray,{std::max(1,int(std::lround(bgr.cols*out.scale))),std::max(1,int(std::lround(bgr.rows*out.scale)))},0,0,cv::INTER_AREA);
    cv::cvtColor(out.gray,out.gray,cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(out.gray,out.gray,{5,5},0);
    cv::Canny(out.gray,out.edges,28,90);
    const cv::Rect frame_bounds(0,0,out.gray.cols,out.gray.rows);
    cv::Rect search=clipped(config.roi.x*out.scale,config.roi.y*out.scale,
                            config.roi.width*out.scale,config.roi.height*out.scale,out.gray.size());
    if(use_previous && previous) {
        float x=previous->center.x*out.scale,y=previous->center.y*out.scale;
        float half=1.45f*std::max(previous->axes.width,previous->axes.height)*out.scale;
        out.roi=clipped(x-half,y-half,2*half,2*half,out.gray.size()) & search;
    } else out.roi=search & frame_bounds;
    return out;
}
std::vector<Scored> contour_candidates(const Coarse &coarse) {
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(coarse.edges(coarse.roi).clone(),contours,cv::RETR_LIST,cv::CHAIN_APPROX_NONE);
    std::vector<Scored> output;
    for(const auto &contour:contours) {
        if(contour.size()<28) continue;
        std::vector<cv::Point2f> points;points.reserve(contour.size());
        for(auto p:contour) points.emplace_back(float(p.x+coarse.roi.x),float(p.y+coarse.roi.y));
        auto m=fit_ellipse(points);
        if(!m || !geometry_ok(*m,coarse.gray.size(),.70f)) continue;
        float arc=coverage(points,*m);
        if(arc<.24f) continue;
        float med=percentile(residuals(points,*m),.5f);
        if(med>2.8f) continue;
        output.push_back({1.9f*arc+.65f*brightness(coarse.gray,*m)-.08f*med,*m});
    }
    return output;
}
std::optional<Scored> radial_candidate(const Coarse &coarse) {
    float origin_x=coarse.roi.x+.5f*(coarse.roi.width-1),origin_y=coarse.roi.y+.5f*(coarse.roi.height-1);
    int max_radius=int(std::hypot(coarse.gray.cols,coarse.gray.rows));
    int min_radius=int(.36f*std::min(coarse.gray.cols,coarse.gray.rows));
    std::vector<cv::Point2f> points;
    for(int bin=0;bin<96;++bin) {
        float c=std::cos(2*PI*bin/96),s=std::sin(2*PI*bin/96);
        std::optional<cv::Point2f> last;
        for(int r=min_radius;r<max_radius-4;++r) {
            int x1=std::lround(origin_x+c*r),y1=std::lround(origin_y+s*r);
            int x2=std::lround(origin_x+c*(r+4)),y2=std::lround(origin_y+s*(r+4));
            if(!coarse.roi.contains(cv::Point(x1,y1)) || !coarse.roi.contains(cv::Point(x2,y2))) continue;
            if(int(coarse.gray.at<uchar>(y1,x1))-int(coarse.gray.at<uchar>(y2,x2))>=6)
                last=cv::Point2f(float(std::lround(origin_x+c*(r+2))),float(std::lround(origin_y+s*(r+2))));
        }
        if(last) points.push_back(*last);
    }
    auto m=ransac_circle(points,coarse.gray.size(),96,COARSE_RESIDUAL);
    if(!m) return std::nullopt;
    std::vector<cv::Point2f> support;
    for(auto p:points) if(residual(p,*m)<=COARSE_RESIDUAL) support.push_back(p);
    return Scored{1.9f*coverage(support,*m)+.65f*brightness(coarse.gray,*m),*m};
}
std::vector<DiskModel> primary_candidates(const Coarse &coarse) {
    return deduplicate(contour_candidates(coarse),1.f/coarse.scale);
}
std::vector<DiskModel> hough_candidates(const Coarse &coarse,const DiskSearchConfig &config) {
    std::vector<cv::Vec3f> circles;
    cv::HoughCircles(coarse.gray,circles,cv::HOUGH_GRADIENT,1.2,
                     40,48,24,
                     std::max(1,int(std::floor(config.min_radius*coarse.scale))),
                     int(std::ceil(config.max_radius*coarse.scale)));
    std::vector<Scored> candidates;
    for(size_t i=0;i<circles.size() && i<5;++i)
        candidates.push_back({float(5-i),circle_model({circles[i][0],circles[i][1]},circles[i][2])});
    return deduplicate(std::move(candidates),1.f/coarse.scale);
}
std::vector<DiskModel> edge_candidates(const Coarse &coarse) {
    std::vector<cv::Point2f> points;
    for(int y=coarse.roi.y;y<coarse.roi.br().y;++y) for(int x=coarse.roi.x;x<coarse.roi.br().x;++x)
        if(coarse.edges.at<uchar>(y,x)) points.emplace_back(float(x),float(y));
    if(points.empty()) return {};
    if(points.size()>520) {
        size_t step=(points.size()+519)/520;
        std::vector<cv::Point2f> sampled;
        for(size_t i=0;i<points.size();i+=step) sampled.push_back(points[i]);
        points=std::move(sampled);
    }
    auto m=ransac_circle(points,coarse.gray.size(),36,COARSE_RESIDUAL);
    if(!m) return {};
    float score=1.55f*coverage(points,*m)+.65f*brightness(coarse.gray,*m);
    return deduplicate({Scored{score,*m}},1.f/coarse.scale);
}

struct Sampled {
    std::vector<cv::Point2f> points;
    std::vector<int> bins;
    std::vector<std::vector<int>> runs;
    float coverage=0;
};
std::vector<std::vector<int>> circular_runs(const std::array<bool,BINS> &present) {
    std::vector<std::vector<int>> runs;
    if(std::all_of(present.begin(),present.end(),[](bool v){return v;})) {
        runs.emplace_back(); for(int i=0;i<BINS;++i) runs.back().push_back(i);
        return runs;
    }
    int start=0;
    while(start<BINS && present[start]) ++start;
    if(start==BINS) return runs;
    std::vector<int> run;
    for(int offset=1;offset<=BINS;++offset) {
        int bin=(start+offset)%BINS;
        if(present[bin]) run.push_back(bin);
        else if(!run.empty()) {runs.push_back(run);run.clear();}
    }
    if(!run.empty()) runs.push_back(run);
    return runs;
}
int visible_bin_count(const DiskModel &m,cv::Size size) {
    int count=0;
    float c=std::cos(m.angle*PI/180),s=std::sin(m.angle*PI/180);
    for(int bin=0;bin<BINS;++bin) {
        float a=2*PI*bin/BINS,x=m.axes.width*std::cos(a),y=m.axes.height*std::sin(a);
        float px=m.center.x+c*x-s*y,py=m.center.y+s*x+c*y;
        count+=px>=1 && px<size.width-1 && py>=1 && py<size.height-1;
    }
    return std::max(count,1);
}
std::optional<Sampled> sample_boundary(const cv::Mat &bgr,const DiskModel &coarse,bool wide) {
    Sampled out;
    int band=wide?std::clamp(int(std::lround(.22f*coarse.radius())),28,92):
                  std::clamp(int(std::lround(.06f*coarse.radius())),14,28);
    float rc=std::cos(coarse.angle*PI/180),rs=std::sin(coarse.angle*PI/180);
    std::array<bool,BINS> seen{};
    for(int bin=0;bin<BINS;++bin) {
        float a=2*PI*bin/BINS,c=std::cos(a),s=std::sin(a);
        float lx=coarse.axes.width*c,ly=coarse.axes.height*s;
        float px=coarse.center.x+rc*lx-rs*ly,py=coarse.center.y+rs*lx+rc*ly;
        float nx=rc*c/std::max(1.f,coarse.axes.width)-rs*s/std::max(1.f,coarse.axes.height);
        float ny=rs*c/std::max(1.f,coarse.axes.width)+rc*s/std::max(1.f,coarse.axes.height);
        float normal=std::hypot(nx,ny);nx/=normal;ny/=normal;
        std::array<cv::Vec3b,185> profile{};
        std::array<bool,185> inside{};
        for(int off=-band;off<=band;++off) {
            int idx=off+band,x=std::lround(px+nx*off),y=std::lround(py+ny*off);
            inside[idx]=x>=0 && x<bgr.cols && y>=0 && y<bgr.rows;
            x=std::clamp(x,0,bgr.cols-1);y=std::clamp(y,0,bgr.rows-1);
            profile[idx]=bgr.at<cv::Vec3b>(y,x);
        }
        int best=-1;float best_score=0;
        for(int j=0;j+4<2*band+1;++j) if(inside[j] && inside[j+4]) {
            const auto &a=profile[j],&b=profile[j+4];
            int maximum=std::max({int(a[0]),int(a[1]),int(a[2])});
            int minimum=std::min({int(a[0]),int(a[1]),int(a[2])});
            if(maximum<95 || (maximum-minimum)*255>80*std::max(maximum,1)) continue;
            int db=int(a[0])-b[0],dg=int(a[1])-b[1],dr=int(a[2])-b[2];
            float gradient=std::sqrt(float(db*db+dg*dg+dr*dr));
            float offset=float(j+2-band);
            float sigma=wide?32.f:14.f;
            float score=gradient*std::exp(-.5f*offset*offset/(sigma*sigma));
            if(score>best_score) {best_score=score;best=j;}
        }
        int idx=best+2;
        if(best_score<5 || idx<3 || idx>=2*band-2) continue;
        int x=std::lround(px+nx*(idx-band)),y=std::lround(py+ny*(idx-band));
        out.points.emplace_back(float(x),float(y));
        out.bins.push_back(bin);seen[bin]=true;
    }
    if(out.points.empty()) return std::nullopt;
    auto runs=circular_runs(seen);
    std::array<bool,BINS> keep{};
    for(auto &run:runs) if(run.size()>=3) {
        out.runs.push_back(run);
        for(int bin:run) keep[bin]=true;
    }
    if(out.runs.empty()) return std::nullopt;
    std::vector<cv::Point2f> filtered;
    std::vector<int> bins;
    for(size_t i=0;i<out.points.size();++i) if(keep[out.bins[i]]) {
        filtered.push_back(out.points[i]);bins.push_back(out.bins[i]);
    }
    out.points=std::move(filtered);out.bins=std::move(bins);
    out.coverage=std::min(1.f,float(out.bins.size())/visible_bin_count(coarse,bgr.size()));
    if(out.coverage<.32f) return std::nullopt;
    return out;
}
bool close_to_coarse(const DiskModel &m,const DiskModel &coarse,cv::Size size) {
    if(!geometry_ok(m,size,.82f)) return false;
    if(distance(m.center,coarse.center)>std::max(16.f,.12f*coarse.radius())) return false;
    return m.radius()>=.78f*coarse.radius() && m.radius()<=1.24f*coarse.radius();
}
struct Validation {float median=0,rms=0,arc=0,span=0,coverage=0;int inliers=0;};
std::optional<Validation> validate(const DiskModel &m,const Sampled &sample,
                                   const DiskModel &coarse,cv::Size size) {
    if(!close_to_coarse(m,coarse,size)) return std::nullopt;
    auto r=residuals(sample.points,m);
    std::array<bool,BINS> bins{};
    std::vector<float> inlier_residuals;
    float squared=0;
    for(size_t i=0;i<r.size();++i) if(r[i]<=BOUNDARY_RESIDUAL) {
        inlier_residuals.push_back(r[i]);
        bins[sample.bins[i]]=true;
        squared+=r[i]*r[i];
    }
    if(inlier_residuals.size()<20 || float(inlier_residuals.size())/r.size()<.60f) return std::nullopt;
    // Bridge one missing angular bin, but never join separate short arcs.
    auto joined=bins;
    for(int i=0;i<BINS;++i) if(bins[(i+BINS-1)%BINS] && bins[(i+1)%BINS]) joined[i]=true;
    int longest=0,current=0;
    for(int i=0;i<2*BINS;++i) {
        current=joined[i%BINS]?std::min(BINS,current+1):0;
        longest=std::max(longest,current);
    }
    int gap=0,longest_gap=0;
    for(int i=0;i<2*BINS;++i) {
        gap=joined[i%BINS]?0:std::min(BINS,gap+1);
        longest_gap=std::max(longest_gap,gap);
    }
    auto runs=circular_runs(joined);
    int supported_runs=0;
    for(const auto &run:runs) supported_runs+=run.size()>=5;
    Validation v;
    v.inliers=int(inlier_residuals.size());
    v.median=percentile(inlier_residuals,.5f);
    v.rms=std::sqrt(squared/inlier_residuals.size());
    v.arc=360.f*longest/BINS;
    v.span=360.f*(BINS-longest_gap)/BINS;
    v.coverage=std::min(1.f,float(v.inliers)/visible_bin_count(m,size));
    if(v.median>MAX_MEDIAN || percentile(inlier_residuals,.9f)>MAX_P90 ||
       v.rms>MAX_RMS || v.arc<MIN_ARC_DEG || v.span<MIN_ANGULAR_SPAN_DEG ||
       (v.arc<MIN_ANGULAR_SPAN_DEG && supported_runs<2)) return std::nullopt;
    return v;
}
std::vector<DiskModel> direct_models(const std::vector<cv::Point2f> &points) {
    std::vector<DiskModel> output;
    auto circle=least_squares_circle(points),ellipse=fit_ellipse(points);
    if(circle) output.push_back(*circle);
    if(ellipse) output.push_back(*ellipse);
    return output;
}
std::optional<DiskModel> fit_sampled(const Sampled &sample,const DiskModel &coarse,cv::Size size) {
    struct Accepted {DiskModel model;float med;};
    std::vector<Accepted> accepted;
    auto consider=[&](const DiskModel &m) {
        auto quality=validate(m,sample,coarse,size);
        if(quality) {
            DiskModel measured=m;
            measured.coverage=quality->coverage;
            measured.median_residual=quality->median;
            measured.visible_arc_deg=quality->arc;
            measured.angular_span_deg=quality->span;
            measured.rms_residual=quality->rms;
            accepted.push_back({measured,quality->median});
        }
    };
    for(auto &m:direct_models(sample.points)) consider(m);
    if(accepted.empty() && sample.points.size()>=3) {
        std::uniform_int_distribution<size_t> choose(0,sample.points.size()-1);
        int best_count=0;std::vector<cv::Point2f> best;
        for(int n=0;n<64;++n) {
            size_t a=choose(rng),b=choose(rng),c=choose(rng);
            if(a==b || a==c || b==c) continue;
            auto m=circle_from_three(sample.points[a],sample.points[b],sample.points[c]);
            if(!m || !close_to_coarse(*m,coarse,size)) continue;
            std::vector<cv::Point2f> inliers;
            std::array<int,BINS> total{},hit{};
            for(size_t i=0;i<sample.points.size();++i) {
                bool good=residual(sample.points[i],*m)<=BOUNDARY_RESIDUAL;
                total[sample.bins[i]]++;hit[sample.bins[i]]+=good;
                if(good) inliers.push_back(sample.points[i]);
            }
            if(inliers.size()<std::max(size_t(18),size_t(.55f*sample.points.size()))) continue;
            bool arcs_ok=true;
            for(const auto &run:sample.runs) {
                int count=0,support=0;
                for(int bin:run) {count+=total[bin];support+=hit[bin];}
                if(count==0 || float(support)/count<.60f) arcs_ok=false;
            }
            if(arcs_ok && int(inliers.size())>best_count) {best_count=int(inliers.size());best=std::move(inliers);}
        }
        for(auto &m:direct_models(best)) consider(m);
    }
    if(accepted.empty()) return std::nullopt;
    const Accepted *circle=nullptr,*ellipse=nullptr;
    for(auto &item:accepted) {
        if(item.model.ellipse) {if(!ellipse || item.med<ellipse->med) ellipse=&item;}
        else {if(!circle || item.med<circle->med) circle=&item;}
    }
    const Accepted *chosen=ellipse?ellipse:circle;
    // An ellipse fitted to a short visible arc has poorly constrained axes and center.
    if(circle && (!ellipse || ellipse->model.visible_arc_deg<130.f ||
                  circle->med-ellipse->med<.70f)) chosen=circle;
    DiskModel result=chosen->model;
    return result;
}
std::optional<DiskModel> refine(const cv::Mat &bgr,const DiskModel &coarse,int *point_count=nullptr) {
    auto sample=sample_boundary(bgr,coarse,false);
    if(sample) {
        if(point_count) *point_count=std::max(*point_count,int(sample->points.size()));
        auto m=fit_sampled(*sample,coarse,bgr.size());if(m) return m;
    }
    sample=sample_boundary(bgr,coarse,true);
    if(sample) {
        if(point_count) *point_count=std::max(*point_count,int(sample->points.size()));
        return fit_sampled(*sample,coarse,bgr.size());
    }
    return std::nullopt;
}
std::optional<DiskModel> best_refined(const cv::Mat &bgr,const std::vector<DiskModel> &coarse,
                                      int *point_count,const DiskSearchConfig &config) {
    float best=-1e9;std::optional<DiskModel> result;
    for(const auto &candidate:coarse) {
        int sampled=0;
        auto m=refine(bgr,candidate,&sampled);
        if(point_count) *point_count=std::max(*point_count,sampled);
        if(!m || !radius_allowed(*m,config)) continue;
        float score=.012f*m->visible_arc_deg-.10f*m->rms_residual;
        if(score>best) {best=score;result=*m;}
    }
    return result;
}
std::optional<DiskModel> reacquire(const cv::Mat &bgr,const std::optional<DiskModel> &previous,
                                  bool use_previous,const DiskSearchConfig &config,DiskDiagnostics &diag) {
    auto started=Clock::now();
    Coarse coarse=coarse_frame(bgr,previous,use_previous,config);
    auto eligible=[&](std::vector<DiskModel> models) {
        models.erase(std::remove_if(models.begin(),models.end(),[&](const DiskModel &m) {
            return !config.roi.contains(cv::Point(int(m.center.x),int(m.center.y))) ||
                   !radius_allowed(m,config);
        }),models.end());
        diag.coarse_candidates+=int(models.size());
        return models;
    };
    auto candidates=eligible(hough_candidates(coarse,config));
    diag.coarse_ms+=elapsed_ms(started);
    started=Clock::now();
    auto primary=best_refined(bgr,candidates,&diag.boundary_points,config);
    diag.refine_ms+=elapsed_ms(started);
    if(primary) return primary;
    started=Clock::now();
    candidates=eligible(primary_candidates(coarse));
    diag.coarse_ms+=elapsed_ms(started);
    started=Clock::now();
    primary=best_refined(bgr,candidates,&diag.boundary_points,config);
    diag.refine_ms+=elapsed_ms(started);
    if(primary) return primary;
    started=Clock::now();
    auto radial=radial_candidate(coarse);
    candidates.clear();
    if(radial) candidates=eligible(deduplicate({*radial},1.f/coarse.scale));
    diag.coarse_ms+=elapsed_ms(started);
    started=Clock::now();
    primary=best_refined(bgr,candidates,&diag.boundary_points,config);
    diag.refine_ms+=elapsed_ms(started);
    if(primary) return primary;
    started=Clock::now();
    candidates=eligible(edge_candidates(coarse));
    diag.coarse_ms+=elapsed_ms(started);
    started=Clock::now();
    auto result=best_refined(bgr,candidates,&diag.boundary_points,config);
    diag.refine_ms+=elapsed_ms(started);
    return result;
}
} // namespace

DiskStationDetector::DiskStationDetector(DiskSearchConfig config):search_config_(config) {
    if(config.roi.width<=0 || config.roi.height<=0 || config.min_radius<=0 ||
       config.max_radius<=config.min_radius)
        throw std::invalid_argument("invalid white disk search geometry");
}
void DiskStationDetector::reset_materials() {
    material_observations_={};
    for(auto &h:material_history_) h.clear();
    for(auto &r:material_results_) r.reset();
    for(auto &r:displayed_material_results_) r.reset();
    material_fresh_.fill(false);
    last_signature_.reset();pending_signature_.reset();pending_frames_=0;
    material_confirmation_count_=0;material_confirmation_baseline_.reset();
    material_frozen_=false;material_rebaseline_=false;
}
void DiskStationDetector::set_material_frozen(bool frozen) {
    if(stage_!=Stage::Material || material_frozen_==frozen) return;
    material_frozen_=frozen;
    material_observations_={};
    material_fresh_.fill(false);
    for(auto &history:material_history_) history.clear();
    for(auto &result:material_results_) result.reset();
    pending_signature_.reset();pending_frames_=0;
    if(!frozen) {
        // Preserve the accepted snapshot and counter until a fresh stable set
        // establishes the post-grasp baseline, including newly empty slots.
        material_rebaseline_=true;
        last_signature_.reset();
    }
}
void DiskStationDetector::update_material_confirmation(const std::array<std::string,3> &signature) {
    for(const auto &color:signature) if(color=="unknown") return;
    if(!material_confirmation_baseline_) {material_confirmation_baseline_=signature;return;}
    bool any=false;
    for(size_t i=0;i<3;++i) {
        if(signature[i]=="empty") continue;
        any=true;
        if(signature[i]==(*material_confirmation_baseline_)[i]) return;
    }
    if(!any) return;
    ++material_confirmation_count_;
    material_confirmation_baseline_=signature;
}
bool DiskStationDetector::request_measurement() {
    if(state_==State::Acquire || state_==State::Verify) return false;
    continuous_=false;continuous_reported_=false;stage_=Stage::Aligning;
    state_=State::Acquire;started_at_=std::chrono::steady_clock::now();
    history_.clear();display_.reset();clear_display_=false;missed_frames_=0;tracking_frames_=0;
    diagnostics_={};reset_materials();return true;
}
bool DiskStationDetector::start_continuous_tracking() {
    if(continuous_) return false;
    continuous_=true;continuous_reported_=false;stage_=Stage::Aligning;
    state_=State::Acquire;started_at_=std::chrono::steady_clock::now();
    history_.clear();display_.reset();clear_display_=false;missed_frames_=0;tracking_frames_=0;
    diagnostics_={};reset_materials();return true;
}
void DiskStationDetector::finish_alignment() {
    stage_=Stage::Waiting;state_=State::Idle;history_.clear();previous_.reset();display_.reset();
    clear_display_=false;continuous_=false;continuous_reported_=false;
    missed_frames_=0;tracking_frames_=0;diagnostics_={};reset_materials();
}
bool DiskStationDetector::enter_material_stage() {
    if(stage_==Stage::Material) return false;
    finish_alignment();stage_=Stage::Material;return true;
}
std::array<cv::Rect,3> DiskStationDetector::material_rois(cv::Size size) {
    // Calibrate these directly in native 1280x720 camera coordinates.
    constexpr std::array<std::array<int,4>,3> reference{{{{150,0,340,292}},{{790,0,340,292}},{{470,428,340,250}}}};
    std::array<cv::Rect,3> rois;
    float sx=float(size.width)/1280,sy=float(size.height)/720;
    for(size_t i=0;i<3;++i) {
        const auto &r=reference[i];
        rois[i]=clipped(r[0]*sx,r[1]*sy,r[2]*sx,r[3]*sy,size);
    }
    return rois;
}
DiskEvent DiskStationDetector::update_materials(const cv::Mat &bgr) {
    if(material_frozen_) return {};
    auto rois=material_rois(bgr.size());
    std::array<MaterialResult,3> observations;
    for(size_t i=0;i<3;++i) {
        cv::Mat canonical;
        cv::resize(bgr(rois[i]),canonical,{85,98},0,0,cv::INTER_AREA);
        auto observation=classify_material_roi(canonical,150,3);
        for(auto &point:observation.contour) {
            point.x=point.x==0?rois[i].x:(point.x==canonical.cols-1?rois[i].br().x-1:
                int(std::lround(rois[i].x+(point.x+.5f)*rois[i].width/canonical.cols-.5f)));
            point.y=point.y==0?rois[i].y:(point.y==canonical.rows-1?rois[i].br().y-1:
                int(std::lround(rois[i].y+(point.y+.5f)*rois[i].height/canonical.rows-.5f)));
        }
        if(observation.center) {
            const auto point=*observation.center;
            observation.center=cv::Point2f(
                rois[i].x+(point.x+.5f)*rois[i].width/canonical.cols-.5f,
                rois[i].y+(point.y+.5f)*rois[i].height/canonical.rows-.5f);
        }
        observations[i]=observation;
        material_observations_[i]=observation;
        auto &history=material_history_[i];
        history.push_back(observation);if(history.size()>5) history.pop_front();
        material_results_[i].reset();
        if(history.size()<5) continue;
        std::map<std::string,int> counts;
        for(auto &item:history) if(item.color!="unknown") counts[item.color]++;
        std::string winner;int votes=0;
        for(auto &item:history) if(counts[item.color]>votes && item.color!="unknown") {winner=item.color;votes=counts[item.color];}
        if(votes<3) continue;
        // Yellow may lose all strict pixels under a pale reflection. Require
        // five consecutive empty observations before replacing accepted yellow.
        if(winner=="empty" && displayed_material_results_[i] &&
           displayed_material_results_[i]->color=="yellow" &&
           !std::all_of(history.begin(),history.end(),[](const auto &item){return item.color=="empty";})) continue;
        std::vector<float> confidences,xs,ys;std::map<std::string,int> raw_counts;
        for(auto &item:history) if(item.color==winner) {
            confidences.push_back(item.confidence);raw_counts[item.raw_color]++;
            if(item.center) {xs.push_back(item.center->x);ys.push_back(item.center->y);}
        }
        float confidence=percentile(confidences,.5f);
        if(confidence<.60f) continue;
        std::string raw=std::max_element(raw_counts.begin(),raw_counts.end(),[](const auto &a,const auto &b){return a.second<b.second;})->first;
        material_results_[i]=MaterialResult{winner,raw,confidence};
        if(!xs.empty()) material_results_[i]->center=cv::Point2f(percentile(xs,.5f),percentile(ys,.5f));
    }
    auto proposed=displayed_material_results_;
    if(material_rebaseline_) {
        for(const auto &candidate:material_results_)
            if(!candidate || (!candidate->center && candidate->color!="empty")) {
                material_fresh_.fill(false);
                return {};
            }
        proposed=material_results_;
    }
    for(size_t i=0;i<3;++i) {
        const auto &candidate=material_results_[i];
        if(candidate && (candidate->center || candidate->color=="empty") && candidate->color!="unknown" &&
           (!proposed[i] || proposed[i]->color!=candidate->color)) proposed[i]=candidate;
    }
    std::array<std::string,3> signature;
    bool unique=true,any=false;
    for(size_t i=0;i<3;++i) {
        signature[i]=proposed[i]?proposed[i]->color:"unknown";
        if(!proposed[i]) continue;
        any=true;
        for(size_t j=0;j<i;++j)
            if(proposed[j] && proposed[i]->color!="empty" && proposed[j]->color==proposed[i]->color) unique=false;
    }
    DiskEvent event;
    if(!unique || !any || (last_signature_ && *last_signature_==signature)) {
        pending_signature_.reset();pending_frames_=0;
    } else {
        if(!pending_signature_ || *pending_signature_!=signature) {pending_signature_=signature;pending_frames_=1;}
        else ++pending_frames_;
        if(pending_frames_>=2) {
            displayed_material_results_=proposed;last_signature_=signature;
            if(material_rebaseline_) {
                material_confirmation_baseline_=signature;
                material_rebaseline_=false;
            } else update_material_confirmation(signature);
            pending_signature_.reset();pending_frames_=0;
            event.kind=DiskEvent::Kind::Materials;
        }
    }
    material_fresh_.fill(false);
    for(size_t i=0;i<3;++i) {
        auto &reported=displayed_material_results_[i];
        const auto &current=observations[i];
        if(reported && (current.center || current.color=="empty") && current.color==reported->color) {
            reported->center=current.center;reported->confidence=current.confidence;
            material_fresh_[i]=true;
        }
        if(event.kind==DiskEvent::Kind::Materials && reported) event.materials[i]=*reported;
    }
    return event;
}
std::optional<DiskModel> DiskStationDetector::detect(const cv::Mat &bgr) {
    std::optional<DiskModel> seed=history_.empty()?previous_:std::optional<DiskModel>(history_.back());
    if(seed && missed_frames_<=2) {
        auto started=Clock::now();
        auto tracked=refine(bgr,*seed,&diagnostics_.boundary_points);
        diagnostics_.refine_ms+=elapsed_ms(started);
        if(tracked && radius_allowed(*tracked,search_config_)) {
            diagnostics_.local_track=true;
            ++tracking_frames_;
            if((tracked->visible_arc_deg<70.f || tracked->rms_residual>4.5f) &&
               tracking_frames_%12==0) {
                auto check=reacquire(bgr,std::nullopt,false,search_config_,diagnostics_);
                if(check && check->visible_arc_deg-.5f*check->rms_residual>
                            tracked->visible_arc_deg-.5f*tracked->rms_residual) {
                    diagnostics_.local_track=false;
                    return check;
                }
            }
            return tracked;
        }
    }
    auto fitted=reacquire(bgr,previous_,previous_.has_value() && missed_frames_<=2,
                          search_config_,diagnostics_);
    if(!fitted && previous_ && missed_frames_<=2)
        fitted=reacquire(bgr,std::nullopt,false,search_config_,diagnostics_);
    return fitted;
}
DiskEvent DiskStationDetector::update(const cv::Mat &bgr) {
    if(stage_==Stage::Material) return update_materials(bgr);
    if(state_==State::Reported) {if(clear_display_) {display_.reset();clear_display_=false;}return {};}
    if(state_==State::Idle) return {};
    diagnostics_={};
    if(!continuous_ && std::chrono::duration<double>(std::chrono::steady_clock::now()-started_at_).count()>=.50) {
        state_=State::Reported;history_.clear();display_.reset();
        DiskEvent event;event.kind=DiskEvent::Kind::DiskMissing;return event;
    }
    auto model=detect(bgr);
    if(!model) {
        bool was_visible=display_.has_value();
        state_=State::Acquire;display_.reset();
        ++missed_frames_;diagnostics_.missed_frames=missed_frames_;
        continuous_reported_=false;
        if(missed_frames_>1) history_.clear();
        if(missed_frames_>2) {previous_.reset();tracking_frames_=0;}
        if(was_visible) {DiskEvent lost;lost.kind=DiskEvent::Kind::DiskMissing;return lost;}
        return {};
    }
    missed_frames_=0;
    diagnostics_.center_x=model->center.x;
    diagnostics_.center_y=model->center.y;
    diagnostics_.radius=model->radius();
    diagnostics_.visible_arc_deg=model->visible_arc_deg;
    diagnostics_.angular_span_deg=model->angular_span_deg;
    diagnostics_.rms_residual=model->rms_residual;
    const bool was_locked=continuous_ && continuous_reported_ && previous_.has_value();
    bool jumped=false;
    const DiskModel *reference=!history_.empty()?&history_.back():
                                 (previous_?&*previous_:nullptr);
    if(reference) {
        float shift=distance(model->center,reference->center);
        float size=std::abs(model->radius()-reference->radius());
        diagnostics_.center_shift=shift;diagnostics_.radius_shift=size;
        if(!history_.empty() &&
           (shift>std::max(18.f,.08f*reference->radius()) ||
            size>std::max(10.f,.08f*reference->radius()))) {
            history_.clear();
            jumped=true;
        }
    }
    history_.push_back(*model);if(history_.size()>STABLE_FRAMES) history_.pop_front();
    display_=*model;state_=State::Verify;
    if(was_locked && !jumped) {
        // A verified rim in this frame is enough to maintain the lock. The
        // five-frame stillness check below is only for initial acquisition.
        constexpr float alpha=.45f;
        DiskModel smooth=*model;
        smooth.center=previous_->center*(1.f-alpha)+model->center*alpha;
        smooth.axes.width=previous_->axes.width*(1.f-alpha)+model->axes.width*alpha;
        smooth.axes.height=previous_->axes.height*(1.f-alpha)+model->axes.height*alpha;
        previous_=smooth;display_=smooth;
        diagnostics_.confirmed=true;
        diagnostics_.center_x=smooth.center.x;
        diagnostics_.center_y=smooth.center.y;
        diagnostics_.radius=smooth.radius();
        return {};
    }
    if(history_.size()<STABLE_FRAMES) {
        if(continuous_reported_) {
            continuous_reported_=false;
            DiskEvent lost;lost.kind=DiskEvent::Kind::DiskMissing;return lost;
        }
        return {};
    }
    std::vector<float> xs,ys,ax,ay;
    for(auto &m:history_) {xs.push_back(m.center.x);ys.push_back(m.center.y);ax.push_back(m.axes.width);ay.push_back(m.axes.height);}
    DiskModel stable=history_.back();
    stable.center={percentile(xs,.5f),percentile(ys,.5f)};
    stable.axes={percentile(ax,.5f),percentile(ay,.5f)};
    float radius=stable.radius(),center_jitter=0,radius_jitter=0;
    for(const auto &sample:history_) {
        center_jitter=std::max(center_jitter,distance(sample.center,stable.center));
        radius_jitter=std::max(radius_jitter,std::abs(sample.radius()-radius));
    }
    if(center_jitter>10.f || radius_jitter>6.f) {
        if(continuous_reported_) {
            continuous_reported_=false;
            DiskEvent lost;lost.kind=DiskEvent::Kind::DiskMissing;return lost;
        }
        return {};
    }
    diagnostics_.confirmed=true;
    previous_=stable;display_=stable;
    diagnostics_.center_x=stable.center.x;
    diagnostics_.center_y=stable.center.y;
    diagnostics_.radius=stable.radius();
    DiskEvent event;event.center={int(std::lround(stable.center.x)),int(std::lround(stable.center.y))};
    if(continuous_) {
        state_=State::Verify;
        if(!continuous_reported_) {continuous_reported_=true;event.kind=DiskEvent::Kind::DiskFound;}
        return event;
    }
    clear_display_=true;state_=State::Reported;event.kind=DiskEvent::Kind::DiskFound;
    return event;
}
std::optional<cv::Point> DiskStationDetector::recognition_point() const {
    if(stage_!=Stage::Aligning || !display_) return std::nullopt;
    return cv::Point(int(std::lround(display_->center.x)),int(std::lround(display_->center.y)));
}
void DiskStationDetector::draw(cv::Mat &bgr) const {
    if(stage_==Stage::Material) {
        auto rois=material_rois(bgr.size());
        for(int i=0;i<3;++i) {
            const auto &shown=displayed_material_results_[i];
            const auto &observed=material_observations_[i];
            cv::Scalar color(190,190,190);
            if(shown) {
                if(shown->color=="red") color={0,0,255};
                else if(shown->color=="blue") color={255,0,0};
                else if(shown->color=="light_blue") color={235,190,105};
                else if(shown->color=="green") color={0,255,0};
                else if(shown->color=="yellow") color={0,255,255};
                else if(shown->color=="empty") color={255,255,255};
            }
            cv::rectangle(bgr,rois[i],{255,255,255},5,cv::LINE_AA);
            cv::rectangle(bgr,rois[i],color,2,cv::LINE_AA);
            if(!observed.contour.empty()) {
                const std::vector<std::vector<cv::Point>> contours{observed.contour};
                cv::Scalar outline_color=observed.color=="unknown"?cv::Scalar(150,150,150):cv::Scalar(0,255,0);
                cv::drawContours(bgr,contours,-1,{0,0,0},5,cv::LINE_AA);
                cv::drawContours(bgr,contours,-1,outline_color,2,cv::LINE_AA);
                auto box=cv::boundingRect(observed.contour)&rois[i];
                cv::rectangle(bgr,box,outline_color,1,cv::LINE_AA);
                std::string object_label=observed.color=="unknown"?
                    "HSV?":
                    observed.color+" "+std::to_string(int(std::lround(100*observed.confidence)))+"%";
                int text_y=box.y-7;
                if(text_y<rois[i].y+18) text_y=std::min(box.y+21,rois[i].br().y-7);
                cv::putText(bgr,object_label,{box.x+3,text_y},cv::FONT_HERSHEY_SIMPLEX,.55,{0,0,0},3,cv::LINE_AA);
                cv::putText(bgr,object_label,{box.x+3,text_y},cv::FONT_HERSHEY_SIMPLEX,.55,outline_color,1,cv::LINE_AA);
                if(observed.center) {
                    cv::drawMarker(bgr,*observed.center,{0,0,0},cv::MARKER_CROSS,18,4,cv::LINE_AA);
                    cv::drawMarker(bgr,*observed.center,outline_color,cv::MARKER_CROSS,18,2,cv::LINE_AA);
                }
            }
            std::string label=std::to_string(i+1)+" ";
            if(!shown) label+="SCAN...";
            else label+=shown->color+" "+std::to_string(int(std::lround(100*shown->confidence)))+"%";
            if(material_frozen_) label+=" FROZEN";
            else {
                if(observed.color=="unknown" && !observed.contour.empty()) label+=" HSV?";
                if(shown && !material_fresh_[i]) label+=" HOLD";
            }
            int y=std::min(rois[i].br().y-10,rois[i].y+30);
            cv::putText(bgr,label,{rois[i].x+8,y},cv::FONT_HERSHEY_SIMPLEX,.62,{0,0,0},4,cv::LINE_AA);
            cv::putText(bgr,label,{rois[i].x+8,y},cv::FONT_HERSHEY_SIMPLEX,.62,{255,255,255},2,cv::LINE_AA);
        }
    } else if(stage_==Stage::Aligning) {
        const cv::Point target(kTargetX,kTargetY);
        const auto point=recognition_point();
        const cv::Scalar disk_color=diagnostics_.confirmed?cv::Scalar(0,255,0):cv::Scalar(0,200,255);
        if(display_)
            cv::ellipse(bgr,display_->center,display_->axes,display_->angle,0,360,disk_color,2,cv::LINE_AA);
        if(point) cv::line(bgr,target,*point,{0,255,255},2,cv::LINE_AA);
        cv::drawMarker(bgr,target,{0,0,0},cv::MARKER_CROSS,30,5,cv::LINE_AA);
        cv::drawMarker(bgr,target,{255,255,0},cv::MARKER_CROSS,30,2,cv::LINE_AA);
        if(point) {
            // The disk center is also the recognition point. Nested crosses
            // show both without introducing a second position or stale data.
            cv::drawMarker(bgr,*point,{0,0,0},cv::MARKER_CROSS,36,5,cv::LINE_AA);
            cv::drawMarker(bgr,*point,{0,255,255},cv::MARKER_CROSS,36,2,cv::LINE_AA);
            cv::drawMarker(bgr,*point,disk_color,cv::MARKER_CROSS,18,2,cv::LINE_AA);
        }
    }
}
