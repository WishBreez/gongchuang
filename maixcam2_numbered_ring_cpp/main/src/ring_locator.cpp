#include "ring_locator.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <future>
#include <limits>
#include <numeric>
#include <tuple>
#include <opencv2/imgproc.hpp>

namespace {
using Clock = std::chrono::steady_clock;
constexpr float kPi = 3.14159265358979323846f;
double elapsed_ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
float distance(cv::Point2f a, cv::Point2f b) { return cv::norm(a - b); }
float median3(float a, float b, float c) { return a + b + c - std::min({a,b,c}) - std::max({a,b,c}); }
bool valid_box(const Detection &box) {
    // Reject malformed geometry before sorting, cropping or drawing it.
    constexpr float limit=float(std::numeric_limits<int>::max()/4);
    for(float value:{box.box.x,box.box.y,box.box.width,box.box.height,
                     box.center.x,box.center.y,box.diameter})
        if(!std::isfinite(value) || std::abs(value)>limit) return false;
    return std::isfinite(box.score) && box.box.width>0 && box.box.height>0 && box.diameter>0;
}
cv::Rect ring_roi(const Detection &box, cv::Size size) {
    if(size.width<=0 || size.height<=0 || !valid_box(box)) return {};
    const float hw = box.box.width * 1.10f * .5f;
    const float hh = box.box.height * 1.10f * .5f;
    int x0 = int(std::floor(std::clamp(box.center.x - hw + 1e-9, 0., double(size.width))));
    int y0 = int(std::floor(std::clamp(box.center.y - hh + 1e-9, 0., double(size.height))));
    int x1 = int(std::ceil(std::clamp(box.center.x + hw - 1e-9, 0., double(size.width))));
    int y1 = int(std::ceil(std::clamp(box.center.y + hh - 1e-9, 0., double(size.height))));
    return {x0, y0, x1-x0, y1-y0};
}
struct RankedContour {
    float priority;
    int neg_area;
    float radius;
    const std::vector<cv::Point> *contour;
};
float outer_search(const cv::Mat &edges, const RingModel &model, const Detection &box,
                   cv::RotatedRect &outline) {
    const float start = model.radius + 5.f;
    const float end = std::min(model.radius * 1.80f, box.diameter * .56f);
    if (end <= start) return 0.f;
    constexpr int N = 96;
    static const std::array<float, N> cosines = [] {
        std::array<float, N> out{};
        for (int i=0;i<N;++i) out[i] = std::cos(2.f*kPi*i/N);
        return out;
    }();
    static const std::array<float, N> sines = [] {
        std::array<float, N> out{};
        for (int i=0;i<N;++i) out[i] = std::sin(2.f*kPi*i/N);
        return out;
    }();
    const float angle = model.ellipse.angle * kPi / 180.f;
    const float co = std::cos(angle), si = std::sin(angle);
    std::array<float, N> ray_x{}, ray_y{};
    for (int a=0;a<N;++a) {
        const float x = model.ellipse.size.width * .5f * cosines[a];
        const float y = model.ellipse.size.height * .5f * sines[a];
        ray_x[a] = co*x - si*y;
        ray_y[a] = si*x + co*y;
    }
    std::vector<float> radii, supports;
    std::vector<int> visible;
    for (float radius=start; radius<=end+.5f; radius+=1.f) {
        const float scale = radius / model.radius;
        int hits = 0, inside = 0;
        for (int a=0;a<N;++a) {
            const int x = static_cast<int>(std::nearbyint(model.center.x + scale*ray_x[a]));
            const int y = static_cast<int>(std::nearbyint(model.center.y + scale*ray_y[a]));
            if (x>=0 && y>=0 && x<edges.cols && y<edges.rows) {
                ++inside;
                hits += edges.at<uint8_t>(y,x) > 0;
            }
        }
        radii.push_back(radius);
        visible.push_back(inside);
        supports.push_back(float(hits) / std::max(inside, 1));
    }
    for (int i=int(radii.size())-1;i>=0;--i) {
        if (visible[i] < .55f*N || supports[i] < .40f) continue;
        if (i>0 && supports[i]<supports[i-1]) continue;
        if (i+1<int(radii.size()) && supports[i]<supports[i+1]) continue;
        const float factor = radii[i]/model.radius;
        outline = model.ellipse;
        outline.size.width *= factor;
        outline.size.height *= factor;
        return supports[i];
    }
    return 0.f;
}
std::vector<RingModel> ellipse_candidates(const cv::Mat &edges, const Detection &box, FitStats &stats) {
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(edges, contours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
    stats.contours = int(contours.size());
    const float short_side = std::min(box.box.width,box.box.height);
    const float long_side = std::max(box.box.width,box.box.height);
    const int minimum_length = std::max(30, int(.45f*short_side));
    const float minimum_minor = .30f*short_side;
    const float maximum_major = 1.25f*long_side;
    const float gate = .25f*long_side;
    std::vector<RankedContour> ranked;
    for (const auto &contour : contours) {
        if (contour.size()<5) continue;
        cv::Rect rect=cv::boundingRect(contour);
        const float minor=float(std::min(rect.width,rect.height));
        const float major=float(std::max(rect.width,rect.height));
        if (minor<minimum_minor || major>maximum_major || minor/std::max(major,1.f)<.55f) continue;
        const cv::Point2f center(rect.x+rect.width*.5f,rect.y+rect.height*.5f);
        if (distance(center,box.center)>gate) continue;
        const float radius=.25f*(rect.width+rect.height);
        if (2*(major-1)<minimum_length && cv::arcLength(contour,true)<minimum_length) continue;
        ranked.push_back({-radius,-rect.width*rect.height,radius,&contour});
    }
    stats.prefiltered=int(ranked.size());
    std::stable_sort(ranked.begin(),ranked.end(),[](const auto &a,const auto &b){
        return std::tie(a.priority,a.neg_area)<std::tie(b.priority,b.neg_area);
    });
    std::vector<RankedContour> diverse;
    for (const auto &item:ranked) {
        bool duplicate=false;
        for (const auto &prev:diverse)
            if (std::abs(item.radius-prev.radius)<std::max(3.f,.05f*item.radius)) { duplicate=true; break; }
        if (duplicate) continue;
        diverse.push_back(item);
        if (diverse.size()>=5) break;
    }
    std::vector<RingModel> candidates;
    for (const auto &item:diverse) {
        const auto &contour=*item.contour;
        const size_t step=std::max<size_t>(1,contour.size()/192);
        std::vector<cv::Point> sample;
        for (size_t i=0;i<contour.size();i+=step) sample.push_back(contour[i]);
        cv::RotatedRect ellipse;
        try { ++stats.ellipse_fits; ellipse=cv::fitEllipse(sample); }
        catch (const cv::Exception &) { continue; }
        const float minor=std::min(ellipse.size.width,ellipse.size.height);
        const float major=std::max(ellipse.size.width,ellipse.size.height);
        if (minor<minimum_minor || major>maximum_major) continue;
        if (minor/major<.82f) { ++stats.axis_ratio_rejections; continue; }
        if (distance(ellipse.center,box.center)>gate) continue;
        const float co=std::cos(ellipse.angle*kPi/180.f);
        const float si=std::sin(ellipse.angle*kPi/180.f);
        std::array<bool,36> bins{};
        float residual=0;
        for (const auto &point:sample) {
            const float dx=point.x-ellipse.center.x, dy=point.y-ellipse.center.y;
            const float ux=(co*dx+si*dy)/(ellipse.size.width*.5f);
            const float uy=(-si*dx+co*dy)/(ellipse.size.height*.5f);
            residual+=std::abs(std::hypot(ux,uy)-1.f);
            int bin=int(std::floor((std::atan2(uy,ux)+kPi)*36.f/(2.f*kPi)))%36;
            if (bin<0) bin+=36;
            bins[bin]=true;
        }
        residual=residual/sample.size()*minor*.5f;
        if (residual>std::max(1.5f,.02f*minor)) continue;
        const float coverage=std::count(bins.begin(),bins.end(),true)/36.f;
        if (coverage<.55f) continue;
        RingModel model;
        model.center=ellipse.center;
        model.radius=.25f*(ellipse.size.width+ellipse.size.height);
        model.residual_px=residual;
        model.coverage=coverage;
        model.ellipse=ellipse;
        candidates.push_back(model);
    }
    if (!candidates.empty()) {
        auto largest=std::max_element(candidates.begin(),candidates.end(),[](const auto &a,const auto &b){
            return a.radius<b.radius;
        });
        cv::RotatedRect outline;
        float support=outer_search(edges,*largest,box,outline);
        if (support>=.40f) {
            largest->outline=outline;
            largest->outline_radius=.25f*(outline.size.width+outline.size.height);
            largest->outer_support=support;
        } else if (largest->radius>=.90f*box.diameter*.5f && largest->coverage>=.80f) {
            largest->outline=largest->ellipse;
            largest->outline_radius=largest->radius;
        }
    }
    std::stable_sort(candidates.begin(),candidates.end(),[](const auto &a,const auto &b){
        return std::make_tuple(a.outline_radius,a.radius,a.coverage,-a.residual_px)>
               std::make_tuple(b.outline_radius,b.radius,b.coverage,-b.residual_px);
    });
    return candidates;
}
// Refine only an already verified ellipse, in its original-resolution ROI.
// Sampling a narrow normal band avoids a second contour search or global Hough.
void refine_center(const cv::Mat &roi,cv::Point origin,RingModel &model,FitStats &stats) {
    const auto start=Clock::now();
    cv::Mat gray;
    cv::cvtColor(roi,gray,cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(gray,gray,{3,3},.6);
    auto pixel=[&](cv::Point2f p) {
        int x=int(std::floor(p.x)),y=int(std::floor(p.y));
        if(x<0 || y<0 || x+1>=gray.cols || y+1>=gray.rows) return -1.f;
        const float fx=p.x-x,fy=p.y-y;
        return (1-fy)*((1-fx)*gray.at<uchar>(y,x)+fx*gray.at<uchar>(y,x+1))+
               fy*((1-fx)*gray.at<uchar>(y+1,x)+fx*gray.at<uchar>(y+1,x+1));
    };
    const auto coarse=model.ellipse;
    const cv::Point2f center=coarse.center-cv::Point2f(origin);
    const float a=coarse.size.width*.5f,b=coarse.size.height*.5f;
    const float angle=coarse.angle*kPi/180.f,co=std::cos(angle),si=std::sin(angle);
    std::vector<cv::Point2f> points;
    points.reserve(64);
    std::array<bool,8> sectors{};
    for(int i=0;i<64;++i) {
        const float t=2*kPi*i/64,c=std::cos(t),sn=std::sin(t);
        const cv::Point2f edge(center.x+co*a*c-si*b*sn,center.y+si*a*c+co*b*sn);
        cv::Point2f normal(co*c/a-si*sn/b,si*c/a+co*sn/b);
        normal*=1.f/cv::norm(normal);
        std::array<float,9> gradients{};
        int best=-1;float best_score=0;
        for(int k=0;k<9;++k) {
            const auto p=edge+normal*float(k-4);
            float low=pixel(p-normal),high=pixel(p+normal);
            if(low<0 || high<0) continue;
            gradients[k]=std::abs(high-low);
            float score=gradients[k]/(1.f+.25f*std::abs(k-4));
            if(gradients[k]>=16 && score>best_score){best=k;best_score=score;}
        }
        if(best<=0 || best>=8) continue;
        float offset=float(best-4);
        float denominator=gradients[best-1]-2*gradients[best]+gradients[best+1];
        if(denominator<-.01f)
            offset+=std::clamp(.5f*(gradients[best-1]-gradients[best+1])/denominator,-.5f,.5f);
        points.push_back(edge+normal*offset+cv::Point2f(origin));
        sectors[i/8]=true;
    }
    if(points.size()>=44 && std::count(sectors.begin(),sectors.end(),true)==8) {
        ++stats.ellipse_fits;
        const auto refined=cv::fitEllipse(points);
        const float old_min=std::min(coarse.size.width,coarse.size.height);
        const float old_max=std::max(coarse.size.width,coarse.size.height);
        const float new_min=std::min(refined.size.width,refined.size.height);
        const float new_max=std::max(refined.size.width,refined.size.height);
        if(distance(refined.center,coarse.center)<=2.f &&
           std::abs(new_min-old_min)<=6.f && std::abs(new_max-old_max)<=6.f &&
           new_min/new_max>=.82f) {
            model.center=refined.center;
            model.ellipse.center=refined.center;
            if(model.outline) model.outline->center=refined.center;
        }
    }
    stats.refine_ms=elapsed_ms(start,Clock::now());
}
int concentric_count(const RingModel &model,const std::vector<RingModel> &items) {
    std::vector<float> radii{model.radius};
    for (const auto &other:items) {
        if (&other==&model || other.radius>=model.radius) continue;
        if (distance(other.center,model.center)>.08f*model.radius) continue;
        float ratio=other.radius/model.radius;
        if (ratio<.55f || ratio>.90f) continue;
        if (model.radius-other.radius<std::max(6.f,.10f*model.radius)) continue;
        bool duplicate=false;
        for (float r:radii) if (std::abs(other.radius-r)<std::max(6.f,.10f*model.radius)) duplicate=true;
        if (!duplicate) radii.push_back(other.radius);
    }
    return int(radii.size());
}
}

Detection make_detection(float x,float y,float w,float h,float score) {
    Detection out;
    out.box={x,y,w,h};
    out.center={x+w*.5f,y+h*.5f};
    out.diameter=.5f*(w+h);
    out.score=score;
    return out;
}

std::vector<Detection> distinct_boxes(std::vector<Detection> boxes,int max_rois) {
    boxes.erase(std::remove_if(boxes.begin(),boxes.end(),[](const auto &box){return !valid_box(box);}),boxes.end());
    std::stable_sort(boxes.begin(),boxes.end(),[](const auto &a,const auto &b){return a.score>b.score;});
    std::vector<Detection> distinct;
    for (const auto &box:boxes) {
        bool duplicate=false;
        for (const auto &prior:distinct)
            if (distance(box.center,prior.center)<.35f*std::max(box.diameter,prior.diameter)) duplicate=true;
        if (duplicate) continue;
        distinct.push_back(box);
        if (int(distinct.size())>=max_rois) break;
    }
    return distinct;
}

std::optional<RingModel> fit_ring_center(const cv::Mat &frame,const Detection &box,FitStats &stats) {
    const cv::Rect bounds=ring_roi(box,frame.size());
    if (bounds.width<8 || bounds.height<8) {stats.failure="roi_empty";return {};}
    auto prep_start=Clock::now();
    cv::Mat roi=frame(bounds),small,gray,blurred,edges;
    cv::resize(roi,small,{std::max(8,int(std::nearbyint(bounds.width*.5))),
                          std::max(8,int(std::nearbyint(bounds.height*.5)))},0,0,cv::INTER_AREA);
    const float sx=float(small.cols)/bounds.width,sy=float(small.rows)/bounds.height;
    const float scale=.5f*(sx+sy);
    Detection local=make_detection((box.box.x-bounds.x)*sx,(box.box.y-bounds.y)*sy,
                                   box.box.width*sx,box.box.height*sy,box.score);
    cv::cvtColor(small,gray,cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(gray,blurred,{3,3},0);
    cv::Canny(blurred,edges,45,120);
    auto candidate_start=Clock::now();
    stats.preprocess_ms=elapsed_ms(prep_start,candidate_start);
    auto candidates=ellipse_candidates(edges,local,stats);
    stats.candidates_ms=elapsed_ms(candidate_start,Clock::now());
    for (auto &item:candidates) {
        const cv::Point2f global(bounds.x+(item.center.x+.5f)/sx-.5f,bounds.y+(item.center.y+.5f)/sy-.5f);
        item.center=global;
        item.radius/=scale;
        item.residual_px/=scale;
        item.ellipse.center=global;
        item.ellipse.size.width/=scale;
        item.ellipse.size.height/=scale;
        if (item.outline) {
            item.outline->center=global;
            item.outline->size.width/=scale;
            item.outline->size.height/=scale;
            item.outline_radius/=scale;
        }
    }
    candidates.erase(std::remove_if(candidates.begin(),candidates.end(),[&](const auto &item){
        return item.radius<.45f*box.diameter*.5f;
    }),candidates.end());
    if (candidates.empty()) {
        stats.failure=stats.contours==0?"no_contours":stats.prefiltered==0?"contour_filter":
            stats.axis_ratio_rejections>0?"axis_ratio":"ellipse_filter";
        return {};
    }
    for (auto &item:candidates) item.num_rings=concentric_count(item,candidates);
    auto best=std::max_element(candidates.begin(),candidates.end(),[](const auto &a,const auto &b){
        return std::make_tuple(a.outline_radius,a.radius,a.num_rings,a.coverage,-a.residual_px)<
               std::make_tuple(b.outline_radius,b.radius,b.num_rings,b.coverage,-b.residual_px);
    });
    refine_center(roi,bounds.tl(),*best,stats);
    return *best;
}

std::optional<Geometry> evaluate_triplet(const Ring &a,const Ring &b,const Ring &c) {
    const cv::Point2f direction=c.center-a.center,relative=b.center-a.center;
    const float length2=direction.dot(direction);
    if (length2<=1e-12f) return {};
    Geometry g;
    g.position=relative.dot(direction)/length2;
    g.center=a.center+g.position*direction;
    g.endpoint_distance=std::sqrt(length2);
    g.line_error_px=std::abs(direction.x*relative.y-direction.y*relative.x)/g.endpoint_distance;
    const float median=std::max(1.f,median3(a.diameter,b.diameter,c.diameter));
    g.diameter_ratio=std::max({a.diameter,b.diameter,c.diameter})/
                     std::max(1.f,std::min({a.diameter,b.diameter,c.diameter}));
    g.normalised_error=g.line_error_px/median;
    if (g.endpoint_distance<.50f*median || g.position<.20f || g.position>.80f ||
        g.diameter_ratio>1.50f || g.normalised_error>.15f) return {};
    return g;
}

cv::Point LocateResult::center() const {
    if (geometry)
        return {int(std::nearbyint(geometry->center.x)),int(std::nearbyint(geometry->center.y))};
    if (middle_yolo_fallback)
        return {int(std::nearbyint(middle_yolo_fallback->center.x)),
                int(std::nearbyint(middle_yolo_fallback->center.y))};
    return {-1,-1};
}
std::optional<cv::Point> LocateResult::recognition_point() const {
    if (confirmed()) return center();
    if (rings.empty()) return {};
    if (rings.size()==1)
        return cv::Point(int(std::lround(rings[0].center.x)),
                         int(std::lround(rings[0].center.y)));
    if (rings.size()==2) {
        const cv::Point2f midpoint=(rings[0].center+rings[1].center)*.5f;
        return cv::Point(int(std::lround(midpoint.x)),int(std::lround(midpoint.y)));
    }
    std::vector<const Ring *> selected;
    selected.reserve(rings.size());
    for (const auto &ring:rings) selected.push_back(&ring);
    std::stable_sort(selected.begin(),selected.end(),[](const Ring *a,const Ring *b){
        return a->score>b->score;
    });
    if (selected.size()>3) selected.resize(3);
    cv::Point2f sum{};
    for (const Ring *ring:selected) sum+=ring->center;
    const cv::Point2f average=sum*(1.f/selected.size());
    return cv::Point(int(std::lround(average.x)),int(std::lround(average.y)));
}
float LocateResult::line_angle_deg() const {
    if (!confirmed()) return 0;
    auto a=rings[numbered[0]].center,b=rings[numbered[2]].center;
    return std::atan2(b.y-a.y,b.x-a.x)*180.f/kPi;
}

RingLocator::RingLocator(int roi_workers):roi_workers_(roi_workers==2?2:1) {}

LocateResult RingLocator::step(const cv::Mat &frame,const std::vector<Detection> &boxes,int raw_count) {
    LocateResult result;
    result.raw_boxes=raw_count;
    struct Fitted { Detection box; std::optional<RingModel> model; FitStats stats; double elapsed=0; };
    auto fit=[&](Detection box) {
        Fitted item; item.box=box;
        auto start=Clock::now();
        item.model=fit_ring_center(frame,box,item.stats);
        item.elapsed=elapsed_ms(start,Clock::now());
        return item;
    };
    auto accept=[&](Fitted item,bool recovered) {
        result.ring_work_ms+=item.elapsed;
        result.preprocess_ms+=item.stats.preprocess_ms;
        result.candidates_ms+=item.stats.candidates_ms;
        result.refine_ms+=item.stats.refine_ms;
        result.ellipse_fits+=item.stats.ellipse_fits;
        ++result.roi_attempts;
        if (!item.model) {
            result.roi_failures.push_back(item.stats.failure.empty()?"ellipse_filter":item.stats.failure);
            return false;
        }
        Ring ring;
        ring.center=item.model->center;
        ring.diameter=2.f*(item.model->outline?item.model->outline_radius:.5f*item.box.diameter);
        ring.model=*item.model;
        ring.box=item.box;
        ring.recovered=recovered;
        ring.score=item.box.score+item.model->coverage+.8f*(item.model->num_rings>=2)-
                   item.model->residual_px/std::max(item.model->radius,1.f);
        for (const auto &prior:result.rings)
            if (distance(ring.center,prior.center)<.35f*std::max(ring.diameter,prior.diameter)) return false;
        result.rings.push_back(std::move(ring));
        return true;
    };
    if (roi_workers_==2 && boxes.size()>1) {
        // At most two ROI fits run at once. Capturing/decode is a separate persistent thread.
        for (size_t i=0;i<boxes.size();i+=2) {
            auto first=std::async(std::launch::async,fit,boxes[i]);
            if (i+1<boxes.size()) {
                auto second=fit(boxes[i+1]);
                accept(first.get(),false);
                accept(std::move(second),false);
            } else accept(first.get(),false);
        }
    } else for (const auto &box:boxes) accept(fit(box),false);

    if (result.rings.size()==2 && last_trio_ && trio_misses_<2 && boxes.size()<6) {
        std::array<int,2> nearest{};
        bool valid=true;
        for (int r=0;r<2;++r) {
            int best=0;
            for (int j=1;j<3;++j)
                if (distance(result.rings[r].center,(*last_trio_)[j].center)<
                    distance(result.rings[r].center,(*last_trio_)[best].center)) best=j;
            nearest[r]=best;
            if (distance(result.rings[r].center,(*last_trio_)[best].center)>
                .70f*(*last_trio_)[best].diameter) valid=false;
        }
        if (nearest[0]==nearest[1]) valid=false;
        if (valid) {
            int missing=3-nearest[0]-nearest[1];
            auto shift=(result.rings[0].center-(*last_trio_)[nearest[0]].center+
                        result.rings[1].center-(*last_trio_)[nearest[1]].center)*.5f;
            const Ring &prior=(*last_trio_)[missing];
            const auto center=prior.center+shift;
            Detection seed=make_detection(center.x-prior.box.box.width*.5f,
                                          center.y-prior.box.box.height*.5f,
                                          prior.box.box.width,prior.box.box.height,prior.box.score);
            ++result.recovery_attempts;
            result.recovery_hits+=accept(fit(seed),true);
        }
    }
    std::stable_sort(result.rings.begin(),result.rings.end(),[](const auto &a,const auto &b){
        return a.center.x<b.center.x;
    });
    float best_score=-1e9f;
    for (int i=0;i<int(result.rings.size());++i)
        for (int j=i+1;j<int(result.rings.size());++j)
            for (int k=j+1;k<int(result.rings.size());++k) {
                auto g=evaluate_triplet(result.rings[i],result.rings[j],result.rings[k]);
                if (!g) continue;
                float score=result.rings[i].score+result.rings[j].score+result.rings[k].score-
                    2.f*g->normalised_error-.6f*std::abs(g->position-.5f)-.4f*(g->diameter_ratio-1.f);
                if (score>best_score) {
                    best_score=score;
                    result.numbered={{i,j,k}};
                    result.geometry=g;
                }
            }
    if (!result.confirmed() && result.rings.size()==2) {
        // A verified left/right pair can identify a failed middle ROI. Only a
        // separate YOLO box between the pair is eligible as a center fallback.
        const Ring &left=result.rings[0],&right=result.rings[1];
        float best=-1e9f;
        for (const auto &box:boxes) {
            if (box.center.x<=left.center.x || box.center.x>=right.center.x) continue;
            if (distance(box.center,left.box.center)<.35f*std::max(box.diameter,left.box.diameter) ||
                distance(box.center,right.box.center)<.35f*std::max(box.diameter,right.box.diameter)) continue;
            Ring middle;
            middle.center=box.center;
            middle.diameter=box.diameter;
            auto geometry=evaluate_triplet(left,middle,right);
            if (!geometry) continue;
            const float score=box.score-2.f*geometry->normalised_error-
                              .6f*std::abs(geometry->position-.5f);
            if (score>best) {best=score;result.middle_yolo_fallback=box;}
        }
    }
    finish(result);
    return result;
}

void RingLocator::finish(LocateResult &result) {
    if (result.confirmed()) {
        for (int label=0;label<3;++label) {
            Ring &ring=result.rings[result.numbered[label]];
            const RingModel &model=ring.model;
            auto &prev=display_outlines_[label];
            if (prev && prev->misses<5 && (!model.outline ||
                std::abs(model.outline_radius-prev->radius)>.12f*prev->radius)) {
                ring.display_ellipse=cv::RotatedRect(ring.center,prev->axes,prev->angle);
                ring.display_held=true;
                ++prev->misses;
                ++result.display_holds;
                continue;
            }
            if (!model.outline) { prev.reset(); continue; }
            cv::Size2f axes=model.outline->size;
            if (prev && prev->misses==0) {
                axes.width=.8f*prev->axes.width+.2f*axes.width;
                axes.height=.8f*prev->axes.height+.2f*axes.height;
            }
            ring.display_ellipse=cv::RotatedRect(ring.center,axes,model.outline->angle);
            prev=Outline{axes,model.outline->angle,model.outline_radius,0};
        }
        std::array<Ring,3> trio;
        for (int j=0;j<3;++j) trio[j]=result.rings[result.numbered[j]];
        last_trio_=std::move(trio);
        trio_misses_=0;
    } else {
        for (auto &outline:display_outlines_) outline.reset();
        if (++trio_misses_>2) last_trio_.reset();
    }
}

std::optional<LocateResult> RingLocator::track(const cv::Mat &frame) {
    if(!last_trio_ || trio_misses_!=0 || frame.empty()) return {};
    LocateResult result;
    const auto start=Clock::now();
    std::array<cv::Point2f,3> shifts;
    for(int i=0;i<3;++i) {
        const auto &prior=(*last_trio_)[i];
        auto seed=make_detection(prior.center.x-prior.box.box.width*.5f,
                                 prior.center.y-prior.box.box.height*.5f,
                                 prior.box.box.width,prior.box.box.height,prior.box.score);
        FitStats stats;
        auto model=fit_ring_center(frame,seed,stats);
        // Every tracked coordinate must have current-frame contour evidence.
        if(!model || model->coverage<.65f ||
           distance(model->center,prior.center)>std::min(16.f,.16f*prior.diameter) ||
           std::abs(model->radius-prior.model.radius)>.10f*prior.model.radius) return {};
        Ring ring=prior;
        ring.center=model->center;ring.model=*model;ring.box=seed;
        ring.diameter=2.f*(model->outline?model->outline_radius:.5f*seed.diameter);
        ring.recovered=false;ring.display_held=false;ring.display_ellipse.reset();
        shifts[i]=ring.center-prior.center;
        result.rings.push_back(std::move(ring));
        result.preprocess_ms+=stats.preprocess_ms;
        result.candidates_ms+=stats.candidates_ms;
        result.refine_ms+=stats.refine_ms;
        result.ellipse_fits+=stats.ellipse_fits;
        ++result.roi_attempts;
    }
    auto geometry=evaluate_triplet(result.rings[0],result.rings[1],result.rings[2]);
    if(!geometry || geometry->normalised_error>.08f ||
       distance(shifts[0],shifts[1])>8.f || distance(shifts[1],shifts[2])>8.f) return {};
    result.geometry=geometry;result.numbered={{0,1,2}};result.local_tracking=true;
    result.ring_work_ms=elapsed_ms(start,Clock::now());
    finish(result);
    return result;
}
