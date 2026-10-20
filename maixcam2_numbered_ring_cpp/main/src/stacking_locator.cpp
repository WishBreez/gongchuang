#include "stacking_locator.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <stdexcept>

namespace {
using Clock = std::chrono::steady_clock;
Ring box_ring(const Detection &box) {
    Ring ring;
    ring.center=box.center;ring.diameter=box.diameter;ring.box=box;ring.score=box.score;
    ring.model.center=box.center;ring.model.radius=box.diameter*.5f;
    ring.model.ellipse={box.center,{box.box.width,box.box.height},0};
    ring.model.num_rings=0;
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

LocateResult StackingLocator::step(const cv::Mat &frame,const std::vector<Detection> &boxes,int raw_count) {
    if(frame.cols!=1280 || frame.rows!=720)
        throw std::invalid_argument("stacking requires native 1280x720 frames");
    const auto start=Clock::now();
    LocateResult out;out.raw_boxes=raw_count;
    for(const auto &box:distinct_boxes(boxes)) out.rings.push_back(box_ring(box));
    std::sort(out.rings.begin(),out.rings.end(),[](const auto &a,const auto &b){return a.center.x<b.center.x;});
    auto geometry=select_trio(out);
    if(!geometry && out.rings.size()>3) {
        std::stable_sort(out.rings.begin(),out.rings.end(),[](const auto &a,const auto &b){return a.score>b.score;});
        out.rings.resize(3);
        std::sort(out.rings.begin(),out.rings.end(),[](const auto &a,const auto &b){return a.center.x<b.center.x;});
    }
    if(geometry) {
        out.geometry=geometry;
        out.numbered={{0,1,2}};out.geometry->center=out.rings[1].center;
        out.confirmation_reason="confirmed";
    } else out.confirmation_reason=out.rings.size()<3?"missing_boxes":"geometry_filter";
    out.ring_work_ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    out.candidates_ms=out.ring_work_ms;
    return out;
}
