#include "stacking_locator.hpp"
#include "telemetry_protocol.hpp"
#include <algorithm>
#include <cassert>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

cv::Mat scene(bool black=false, bool ellipse=false, bool outer_occluded=false, bool dashed=false) {
    cv::Mat image(720,1280,CV_8UC3,cv::Scalar(240,240,240));
    const cv::Point centers[]={{260,345},{640,350},{1020,355}};
    const cv::Scalar colors[]={{30,30,180},{40,150,35},{170,65,30}};
    for(int i=0;i<3;++i) {
        for(int r:{68,75,84,95,108}) {
            if(dashed && r>=95) {
                for(int a=0;a<360;a+=35) cv::ellipse(image,centers[i],{r,ellipse?int(r*.85f):r},
                    ellipse?8:0,a,a+24,{25,25,25},3,cv::LINE_AA);
            } else if(ellipse) cv::ellipse(image,centers[i],{r,int(r*.85f)},8,0,360,{25,25,25},3,cv::LINE_AA);
            else cv::circle(image,centers[i],r,{25,25,25},3,cv::LINE_AA);
        }
        // Material top is displaced by parallax and hides the inner rings.
        cv::ellipse(image,centers[i]+cv::Point(i==0?-35:30,-12),{73,63},0,0,360,
                    black?cv::Scalar(25,25,25):colors[i],cv::FILLED,cv::LINE_AA);
        if(outer_occluded) cv::rectangle(image,{centers[i].x+55,centers[i].y-130,90,260},
            black?cv::Scalar(25,25,25):colors[i],cv::FILLED);
    }
    return image;
}
std::vector<Detection> approximate_boxes(bool ellipse=false) {
    std::vector<Detection> boxes;
    for(int i=0;i<3;++i) {
        const float cx=260+380*i+5,cy=345+5*i-6;
        const float w=236,h=ellipse?216:236;
        boxes.push_back(make_detection(cx-w*.5f,cy-h*.5f,w,h,.9f));
    }
    return boxes;
}

int16_t i16(const std::vector<uint8_t> &packet,size_t offset) {
    return int16_t(uint16_t(packet[offset])|(uint16_t(packet[offset+1])<<8));
}
void check_equivalent_returns(const LocateResult &result) {
    const auto rings=encode_ring_telemetry(result,kModeNumberedRings);
    const auto stack=encode_ring_telemetry(result,kModeStackingRings);
    assert(rings.size()==20 && stack.size()==20);
    assert(rings[2]==1 && stack[2]==4);
    // State, three centers and yaw use identical encoding; CRC includes each mode.
    assert(std::equal(rings.begin()+3,rings.end()-2,stack.begin()+3));
    assert(uint16_t(i16(rings,18))==telemetry_crc16(rings.data()+2,16));
    assert(uint16_t(i16(stack,18))==telemetry_crc16(stack.data()+2,16));
}
void check_refinement() {
    for(bool black:{false,true}) for(bool occluded:{false,true}) {
        StackingConfig config;config.cv_budget_ms=100;
        StackingLocator locator(config);
        auto image=scene(black,false,occluded);
        auto result=locator.step(image,approximate_boxes(),3);
        assert(result.confirmed() && result.rings.size()==3 && result.ellipse_fits<=6);
        int corrected=0;
        for(int i=0;i<3;++i) {
            const auto &ring=result.rings[i];
            const double error=cv::norm(ring.center-cv::Point2f(260+380*i,345+5*i));
            std::cout<<"refinement black="<<black<<" occluded="<<occluded<<" station="<<i
                     <<" corrected="<<(ring.model.num_rings>0)<<" error="<<error<<std::endl;
            if(ring.model.num_rings>0) {++corrected;assert(error<5);}
            else assert(ring.center==ring.box.center);
        }
        assert(corrected>=2);
    }
}
void check_current_fallback_and_wire() {
    cv::Mat blank(720,1280,CV_8UC3,cv::Scalar(240,240,240));
    StackingLocator locator;
    auto boxes=approximate_boxes();
    for(int frame=0;frame<12;++frame) {
        auto moved=boxes;
        for(auto &box:moved) {box=make_detection(box.box.x+frame*9,box.box.y+frame*3,
                                               box.box.width,box.box.height,box.score);}
        auto result=locator.step(blank,moved,3);
        assert(result.confirmed() && result.rings.size()==3 && result.ellipse_fits<=6);
        for(int i=0;i<3;++i) {assert(result.rings[i].center==moved[i].center);assert(result.rings[i].model.num_rings==0);}
        auto packet=encode_ring_telemetry(result,kModeStackingRings);
        assert(packet.size()==20 && packet[2]==kModeStackingRings && packet[3]==0x83);
        check_equivalent_returns(result);
        for(int i=0;i<3;++i) {
            assert(i16(packet,4+i*4)==std::lround(moved[i].center.x));
            assert(i16(packet,6+i*4)==std::lround(moved[i].center.y));
        }
        assert(i16(packet,16)!=kInvalidYaw);
        assert(uint16_t(i16(packet,18))==telemetry_crc16(packet.data()+2,16));
    }
    boxes.resize(2);
    auto two=locator.step(blank,boxes,2);
    assert(!two.confirmed() && two.rings.size()==2);
    auto packet=encode_ring_telemetry(two,kModeStackingRings);
    check_equivalent_returns(two);
    assert(packet[3]==2 && i16(packet,12)==kInvalidCoordinate && i16(packet,14)==kInvalidCoordinate);
    assert(i16(packet,16)==kInvalidYaw);
    auto empty=locator.step(blank,{},0);
    assert(empty.rings.empty() && !empty.confirmed());
    packet=encode_ring_telemetry(empty,kModeStackingRings);
    check_equivalent_returns(empty);
    assert(packet[3]==0 && i16(packet,4)==kInvalidCoordinate);
    auto restored=locator.step(blank,approximate_boxes(),3);
    assert(restored.confirmed());
}
void check_budget_and_selection() {
    StackingConfig config;config.cv_budget_ms=0;
    StackingLocator locator(config);
    auto boxes=approximate_boxes();
    boxes.push_back(make_detection(500,80,230,230,.8f)); // Distractor outside the station row.
    boxes.push_back(boxes[0]); // Duplicate cannot become an extra station.
    auto result=locator.step(scene(),boxes,5);
    assert(result.confirmed() && result.rings.size()==3);
    assert(result.ellipse_fits==0 && result.roi_attempts==0 && result.preprocess_ms==0);
    for(int i=0;i<3;++i) assert(result.rings[i].center==boxes[i].center);
    boxes=approximate_boxes();
    boxes[1]=make_detection(boxes[1].box.x,boxes[1].box.y+120,236,236,.9f);
    result=locator.step(scene(),boxes,3);
    assert(result.rings.size()==3 && !result.confirmed() && result.confirmation_reason=="geometry_filter");
    auto packet=encode_ring_telemetry(result,kModeStackingRings);
    check_equivalent_returns(result);
    assert(packet[3]==3 && i16(packet,16)==kInvalidYaw);
}
void check_occlusion_motion_and_work_limit() {
    StackingConfig config;config.cv_budget_ms=100;
    StackingLocator locator(config);
    auto original=scene(false,false,true,true);
    auto base=approximate_boxes();
    for(int f=0;f<18;++f) {
        const float dx=(f%7)*12-36,dy=(f%4)*8-12;
        cv::Mat image;
        const cv::Mat transform=(cv::Mat_<double>(2,3)<<1,0,dx,0,1,dy);
        cv::warpAffine(original,image,transform,original.size(),cv::INTER_LINEAR,
                       cv::BORDER_CONSTANT,cv::Scalar(240,240,240));
        auto boxes=base;
        for(auto &b:boxes) b=make_detection(b.box.x+dx,b.box.y+dy,b.box.width,b.box.height,b.score);
        if(f==8) image.setTo(cv::Scalar(240,240,240));
        auto result=locator.step(image,boxes,3);
        assert(result.confirmed() && result.rings.size()==3 && result.ellipse_fits<=6);
        for(int i=0;i<3;++i) {
            assert(cv::norm(result.rings[i].center-boxes[i].center)<20);
            if(f!=8 && result.rings[i].model.num_rings>0)
                assert(cv::norm(result.rings[i].center-cv::Point2f(260+380*i+dx,345+5*i+dy))<8);
        }
    }
}
void check_perspective_and_roi() {
    StackingConfig config;config.cv_budget_ms=100;
    for(bool perspective:{false,true}) {
        StackingLocator locator(config);
        auto image=scene(false,perspective,true);
        auto boxes=approximate_boxes(perspective);
        auto result=locator.step(image,boxes,3);
        assert(result.confirmed() && result.ellipse_fits<=6);
        int corrected=0;
        for(int i=0;i<3;++i) if(result.rings[i].model.num_rings>0) {
            ++corrected;
            assert(cv::norm(result.rings[i].center-cv::Point2f(260+380*i,345+5*i))<5);
        }
        assert(corrected>=2);
    }
    cv::Mat image(720,1280,CV_8UC3,cv::Scalar(240,240,240));
    std::vector<Detection> boxes;
    for(int i=0;i<3;++i) {
        const cv::Point c(260+380*i,345+5*i);
        cv::circle(image,c,108,{25,25,25},3,cv::LINE_AA);
        cv::circle(image,c,85,{30,30,180},cv::FILLED,cv::LINE_AA);
        boxes.push_back(make_detection(c.x-100,c.y-100,200,200,.9f));
    }
    StackingLocator locator(config);
    auto result=locator.step(image,boxes,3);
    assert(result.confirmed() && result.ellipse_fits<=6);
    for(int i=0;i<3;++i) {
        std::cout<<"expanded station="<<i<<" refined="<<result.rings[i].model.num_rings<<" radius="<<result.rings[i].model.radius<<" fits="<<result.ellipse_fits<<std::endl;
        assert(result.rings[i].model.num_rings==1);
        assert(cv::norm(result.rings[i].center-cv::Point2f(260+380*i,345+5*i))<5);
        assert(result.rings[i].model.radius>104);
    }
}
void check_lighting_and_material_edges() {
    StackingConfig config;config.cv_budget_ms=100;
    for(bool black:{false,true}) {
        auto image=scene(black,false,true);
        for(int y=0;y<image.rows;++y) for(int x=0;x<image.cols;++x) {
            auto &pixel=image.at<cv::Vec3b>(y,x);
            for(int c=0;c<3;++c) pixel[c]=cv::saturate_cast<uint8_t>(pixel[c]*(.65f+.25f*x/image.cols));
        }
        cv::GaussianBlur(image,image,{3,3},.7);
        StackingLocator locator(config);
        auto result=locator.step(image,approximate_boxes(),3);
        assert(result.confirmed() && result.ellipse_fits<=6);
        for(int i=0;i<3;++i) if(result.rings[i].model.num_rings>0)
            assert(cv::norm(result.rings[i].center-cv::Point2f(260+380*i,345+5*i))<5);
    }
    cv::Mat image(720,1280,CV_8UC3,cv::Scalar(240,240,240));
    for(int x:{260,640,1020}) cv::circle(image,{x,350},108,{20,20,20},cv::FILLED);
    StackingLocator locator(config);
    auto result=locator.step(image,approximate_boxes(),3);
    assert(result.confirmed());
    for(const auto &ring:result.rings) {assert(ring.model.num_rings==0);assert(ring.center==ring.box.center);}
}
void check_smooth_source_transitions() {
    StackingConfig config;config.cv_budget_ms=100;
    StackingLocator locator(config);
    auto image=scene();
    auto boxes=approximate_boxes();
    auto previous=locator.step(image,boxes,3);
    assert(previous.confirmed());
    cv::Mat blank(720,1280,CV_8UC3,cv::Scalar(240,240,240));
    for(int f=0;f<16;++f) {
        // A moving camera translates the current boxes 9/3 px each frame.
        auto moved=boxes;
        for(auto &b:moved) b=make_detection(b.box.x+(f+1)*9,b.box.y+(f+1)*3,b.box.width,b.box.height,b.score);
        auto current=locator.step(blank,moved,3);
        assert(current.confirmed());
        for(int i=0;i<3;++i) {
            assert(current.rings[i].model.num_rings==0);
            const auto before=previous.rings[i].center-previous.rings[i].box.center;
            const auto after=current.rings[i].center-current.rings[i].box.center;
            assert(cv::norm(after-before)<=2.01);
        }
        previous=current;
    }
    for(const auto &r:previous.rings) assert(cv::norm(r.center-r.box.center)<.16);
    // Re-acquisition is also blended; repeated frames converge to the fitted center.
    auto base=locator.step(blank,boxes,3);
    previous=base;
    for(int f=0;f<16;++f) {
        auto current=locator.step(image,boxes,3);
        for(int i=0;i<3;++i) {
            assert(cv::norm(current.rings[i].center-previous.rings[i].center)<=2.01);
            assert(current.rings[i].model.num_rings>0);
        }
        previous=current;
    }
    for(int i=0;i<3;++i) assert(cv::norm(previous.rings[i].center-cv::Point2f(260+380*i,345+5*i))<2);
    auto missing=locator.step(blank,{},0);
    assert(missing.rings.empty());
    auto fresh=locator.step(blank,boxes,3);
    for(int i=0;i<3;++i) assert(fresh.rings[i].center==boxes[i].center);
}
int main() {
    cv::setNumThreads(1);
    check_refinement();
    check_perspective_and_roi();
    check_lighting_and_material_edges();
    check_current_fallback_and_wire();
    check_smooth_source_transitions();
    check_budget_and_selection();
    check_occlusion_motion_and_work_limit();
    LocateResult empty;
    assert(encode_ring_telemetry(empty)[2]==1);
    check_equivalent_returns(empty);
    LocateResult one;
    Ring point;point.center={260,345};point.score=.9f;one.rings.push_back(point);
    check_equivalent_returns(one);
    std::cout<<"STACK bounded refinement / current YOLO fallback / motion / telemetry: OK"<<std::endl;
}
