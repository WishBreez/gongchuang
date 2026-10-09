#include "stacking_locator.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <opencv2/imgproc.hpp>

namespace {
using Clock = std::chrono::steady_clock;
constexpr int BINS = 48;
constexpr int MAX_ROI_SIDE = 128;
constexpr float PI = 3.14159265358979323846f;
struct Arc { cv::RotatedRect ellipse; float coverage = 0, rms = 0; };
float radius(const cv::RotatedRect &e) { return (e.size.width+e.size.height)*.25f; }
const std::array<cv::Point2f,BINS> &directions() {
    static const auto rays=[] {
        std::array<cv::Point2f,BINS> result;
        for(int i=0;i<BINS;++i) result[i]={std::cos(2*PI*i/BINS),std::sin(2*PI*i/BINS)};
        return result;
    }();
    return rays;
}
cv::Point2f ray(const cv::RotatedRect &e,cv::Point2f unit,float co,float si) {
    const float x=unit.x*e.size.width*.5f,y=unit.y*e.size.height*.5f;
    return {co*x-si*y,si*x+co*y};
}
cv::Mat printed_mask(const cv::Mat &small,cv::Mat &gray) {
    cv::Mat mask;
    cv::cvtColor(small,gray,cv::COLOR_BGR2GRAY);
    cv::adaptiveThreshold(gray,mask,255,cv::ADAPTIVE_THRESH_MEAN_C,cv::THRESH_BINARY_INV,15,10);
    for(int y=0;y<small.rows;++y) {
        const auto *src=small.ptr<cv::Vec3b>(y);
        auto *dst=mask.ptr<uint8_t>(y);
        for(int x=0;x<small.cols;++x) {
            if(!dst[x]) continue;
            const int hi=std::max({src[x][0],src[x][1],src[x][2]});
            const int lo=std::min({src[x][0],src[x][1],src[x][2]});
            if(hi>190 || (hi-lo)*255>hi*115) dst[x]=0;
        }
    }
    return mask;
}
std::vector<cv::Point2f> sample(const cv::Mat &mask,const cv::Mat &gray,const cv::RotatedRect &e,float band,bool outermost=false) {
    std::vector<cv::Point2f> points;
    points.reserve(BINS);
    const float co=std::cos(e.angle*PI/180),si=std::sin(e.angle*PI/180);
    const int half=int(std::ceil(band));
    for(auto unit:directions()) {
        const auto r=ray(e,unit,co,si),normal=r/float(cv::norm(r));
        const auto predicted=e.center+r;
        int count=0,start=-half-1;
        cv::Point last(-1,-1);
        cv::Point2f sum,chosen;
        float best=std::numeric_limits<float>::infinity();
        for(int off=-half;off<=half+1;++off) {
            const auto p=predicted+normal*float(off);
            const int x=int(std::lround(p.x)),y=int(std::lround(p.y));
            const bool inside=x>=0 && y>=0 && x<mask.cols && y<mask.rows;
            const bool hit=off<=half && inside && mask.at<uint8_t>(y,x);
            if(hit) {
                if(!count) { start=off;sum={0,0};last={-1,-1}; }
                if(last!=cv::Point(x,y)) { sum+=cv::Point2f(float(x),float(y));++count;last={x,y}; }
            } else if(count) {
                const float offset=(start+off-1)*.5f;
                const float distance=outermost?-offset:std::abs(offset);
                // Select a narrow printed stroke; broad filled material is ignored.
                if(inside && start>-half && off-start<=std::max(3,int(.07f*radius(e))) && distance<best) {
                    const auto mid=sum/float(count);
                    const auto before=mid-normal*3.f,after=mid+normal*3.f;
                    auto light=[&](cv::Point2f q) {
                        const int qx=int(std::lround(q.x)),qy=int(std::lround(q.y));
                        return qx>=0 && qy>=0 && qx<gray.cols && qy<gray.rows && gray.at<uint8_t>(qy,qx)>110;
                    };
                    if(light(before) && light(after)) {best=distance;chosen=mid;}
                }
                count=0;
            }
        }
        if(std::isfinite(best)) points.push_back(chosen);
    }
    return points;
}
bool geometry_ok(const cv::RotatedRect &e,const cv::RotatedRect &seed) {
    const float minor=std::min(e.size.width,e.size.height),major=std::max(e.size.width,e.size.height);
    return std::isfinite(e.center.x+e.center.y+major+e.angle) && minor>4 &&
        minor/major>=.70f && radius(e)>=.75f*radius(seed) && radius(e)<=1.25f*radius(seed) &&
        cv::norm(e.center-seed.center)<=.22f*radius(seed);
}
std::optional<Arc> validate(const std::vector<cv::Point2f> &points,const cv::RotatedRect &e) {
    const float co=std::cos(e.angle*PI/180),si=std::sin(e.angle*PI/180),r=radius(e);
    std::array<bool,BINS> seen{};
    float squared=0;int count=0;
    for(auto p:points) {
        const auto d=p-e.center;
        const float x=(co*d.x+si*d.y)*2/e.size.width,y=(-si*d.x+co*d.y)*2/e.size.height;
        const float error=std::abs(std::sqrt(x*x+y*y)-1)*r;
        if(error>1.25f) continue;
        int bin=int(std::floor((std::atan2(y,x)+PI)*BINS/(2*PI)))%BINS;
        seen[std::clamp(bin,0,BINS-1)]=true;squared+=error*error;++count;
    }
    int gap=0,max_gap=0;
    for(int i=0;i<2*BINS;++i) {gap=seen[i%BINS]?0:std::min(BINS,gap+1);max_gap=std::max(max_gap,gap);}
    const int bins=int(std::count(seen.begin(),seen.end(),true));
    const float rms=std::sqrt(squared/std::max(count,1));
    if(count<20 || bins<18 || BINS-max_gap<24 || rms>.85f) return {};
    return Arc{e,float(bins)/BINS,rms};
}
std::optional<Arc> fit_arc(const cv::Mat &mask,const cv::Mat &gray,cv::RotatedRect seed,int &fits,Clock::time_point deadline) {
    auto points=sample(mask,gray,seed,std::max(3.f,.22f*radius(seed)),true);
    if(points.size()<20) return {};
    auto model=seed;
    // Two current-image fits at most. All work shares the frame CV budget.
    for(int pass=0;pass<2;++pass) {
        if(Clock::now()>=deadline) return {};
        try { ++fits;model=cv::fitEllipse(points); }
        catch(const cv::Exception &) { return {}; }
        if(!geometry_ok(model,seed)) return {};
        points=sample(mask,gray,model,std::max(2.f,.05f*radius(model)));
        if(points.size()<20) return {};
    }
    return validate(points,model);
}
Ring box_ring(const Detection &box) {
    Ring ring;
    ring.center=box.center;ring.diameter=box.diameter;ring.box=box;ring.score=box.score;
    ring.model.center=box.center;ring.model.radius=box.diameter*.5f;
    ring.model.ellipse={box.center,{box.box.width,box.box.height},0};
    ring.model.num_rings=0; // Current YOLO center; ellipse is only a sampling seed.
    return ring;
}
std::optional<Geometry> select_trio(LocateResult &out) {
    float best=-1e9f;
    std::optional<std::array<int,3>> selected;
    std::optional<Geometry> geometry;
    for(int i=0;i<int(out.rings.size());++i)
        for(int j=i+1;j<int(out.rings.size());++j)
            for(int k=j+1;k<int(out.rings.size());++k) {
                auto g=evaluate_triplet(out.rings[i],out.rings[j],out.rings[k]);
                if(!g) continue;
                const float score=out.rings[i].score+out.rings[j].score+out.rings[k].score-
                    2*g->normalised_error-std::abs(g->position-.5f);
                if(score>best) {best=score;selected=std::array<int,3>{{i,j,k}};geometry=g;}
            }
    if(selected) {
        const std::array<Ring,3> trio{{out.rings[(*selected)[0]],out.rings[(*selected)[1]],out.rings[(*selected)[2]]}};
        out.rings.assign(trio.begin(),trio.end());
    }
    return geometry;
}
}

StackingLocator::StackingLocator(StackingConfig config):config_(config) {
    if(!std::isfinite(config.min_radius+config.max_radius+config.cv_budget_ms) || config.min_radius<12 ||
       config.max_radius<=config.min_radius || config.cv_budget_ms<0)
        throw std::invalid_argument("invalid stacking radius range or CV budget");
}
LocateResult StackingLocator::step(const cv::Mat &frame,const std::vector<Detection> &boxes,int raw_count) {
    if(frame.cols!=1280 || frame.rows!=720)
        throw std::invalid_argument("stacking requires native 1280x720 frames");
    const auto start=Clock::now();
    const auto deadline=start+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double,std::milli>(config_.cv_budget_ms));
    LocateResult out;out.raw_boxes=raw_count;
    for(const auto &box:distinct_boxes(boxes)) out.rings.push_back(box_ring(box));
    std::sort(out.rings.begin(),out.rings.end(),[](const auto &a,const auto &b){return a.center.x<b.center.x;});
    auto geometry=select_trio(out);
    if(!geometry && out.rings.size()>3) {
        std::stable_sort(out.rings.begin(),out.rings.end(),[](const auto &a,const auto &b){return a.score>b.score;});
        out.rings.resize(3);
        std::sort(out.rings.begin(),out.rings.end(),[](const auto &a,const auto &b){return a.center.x<b.center.x;});
    }
    const size_t count=out.rings.size();
    // Rotate the first region so a tight budget gives each station refinement opportunities.
    for(size_t n=0;n<count && Clock::now()<deadline;++n) {
        auto &ring=out.rings[(next_roi_+n)%count];
        const auto &box=ring.box;
        const int x0=std::clamp(int(std::floor(box.center.x-.55f*box.box.width)),0,frame.cols);
        const int y0=std::clamp(int(std::floor(box.center.y-.55f*box.box.height)),0,frame.rows);
        const int x1=std::clamp(int(std::ceil(box.center.x+.55f*box.box.width)),0,frame.cols);
        const int y1=std::clamp(int(std::ceil(box.center.y+.55f*box.box.height)),0,frame.rows);
        if(x1-x0<16 || y1-y0<16) continue;
        ++out.roi_attempts;
        const cv::Rect bounds(x0,y0,x1-x0,y1-y0);
        const float scale=std::min(1.f,MAX_ROI_SIDE/float(std::max(bounds.width,bounds.height)));
        const cv::Size size(std::max(16,int(std::lround(bounds.width*scale))),std::max(16,int(std::lround(bounds.height*scale))));
        const float sx=float(size.width)/bounds.width,sy=float(size.height)/bounds.height;
        const auto prep=Clock::now();
        cv::Mat small;
        // Crop first: linear interpolation costs depend on the small output region.
        cv::resize(frame(bounds),small,size,0,0,cv::INTER_LINEAR);
        cv::Mat gray;
        const auto mask=printed_mask(small,gray);
        out.preprocess_ms+=std::chrono::duration<double,std::milli>(Clock::now()-prep).count();
        if(Clock::now()>=deadline) break;
        const cv::RotatedRect seed({(box.center.x-x0+.5f)*sx-.5f,(box.center.y-y0+.5f)*sy-.5f},
                                  {box.box.width*sx,box.box.height*sy},0);
        auto arc=fit_arc(mask,gray,seed,out.ellipse_fits,deadline);
        if(!arc) continue;
        // Use uniform resize for display geometry; centers use exact x/y scales.
        auto e=arc->ellipse;
        e.center={(e.center.x+.5f)/sx-.5f+x0,(e.center.y+.5f)/sy-.5f+y0};
        e.size.width/=scale;e.size.height/=scale;
        const float source_radius=radius(e);
        if(source_radius<config_.min_radius || source_radius>config_.max_radius) continue;
        ring.center=e.center;
        ring.model.center=e.center;ring.model.radius=source_radius;
        ring.model.ellipse=e;ring.model.outline=e;ring.model.outline_radius=source_radius;
        ring.model.coverage=arc->coverage;ring.model.outer_support=arc->coverage;
        ring.model.residual_px=arc->rms/scale;ring.model.num_rings=1;
        // Diameter and confidence remain YOLO values for station grouping.
    }
    if(count) next_roi_=(next_roi_+1)%count;
    // Smooth the correction relative to each current box, preserving camera-motion response.
    // A source transition changes this correction by at most 2 source pixels per frame.
    for(auto &ring:out.rings) {
        const Ring *match=nullptr;
        float distance=std::numeric_limits<float>::infinity();
        for(const auto &prior:previous_) {
            const float d=float(cv::norm(prior.box.center-ring.box.center));
            if(d<distance && d<.45f*std::max(prior.box.diameter,ring.box.diameter)) {
                match=&prior;distance=d;
            }
        }
        if(!match) continue;
        const auto target=ring.center-ring.box.center;
        auto old=match->center-match->box.center;
        const auto delta=target-old;
        const float length=float(cv::norm(delta));
        const auto next=length<=.15f?target:old+delta*std::min(.35f,2.f/length);
        ring.center=ring.box.center+next;
    }
    if(geometry) {
        auto refined=evaluate_triplet(out.rings[0],out.rings[1],out.rings[2]);
        out.geometry=refined?refined:geometry;
        out.numbered={{0,1,2}};out.geometry->center=out.rings[1].center;
        out.confirmation_reason="confirmed";
    } else out.confirmation_reason=count<3?"missing_boxes":"geometry_filter";
    previous_.clear();
    for(const auto &ring:out.rings) previous_.push_back(ring);
    out.ring_work_ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    out.candidates_ms=out.ring_work_ms-out.preprocess_ms;
    return out;
}
