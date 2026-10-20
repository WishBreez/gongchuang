#include "stacking_locator.hpp"
#include "telemetry_protocol.hpp"
#include <algorithm>
#include <cassert>
#include <iostream>
#include <limits>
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
void check_current_yolo_only() {
    StackingLocator locator;
    const auto boxes=approximate_boxes();
    for(bool black:{false,true}) for(bool ellipse:{false,true})
        for(bool occluded:{false,true}) for(bool dashed:{false,true}) {
            auto result=locator.step(scene(black,ellipse,occluded,dashed),boxes,3);
            assert(result.confirmed() && result.rings.size()==3);
            assert(result.roi_attempts==0 && result.ellipse_fits==0 && result.preprocess_ms==0);
            for(int i=0;i<3;++i) {
                assert(result.rings[i].center==boxes[i].center);
                assert(result.rings[i].model.center==boxes[i].center);
                assert(result.rings[i].model.num_rings==0 && !result.rings[i].model.outline);
            }
        }
}

void check_current_motion_and_wire() {
    StackingLocator locator;
    auto original=approximate_boxes();
    auto printed=scene();
    cv::Mat blank(720,1280,CV_8UC3,cv::Scalar(240,240,240));
    for(int f=0;f<24;++f) {
        auto moved=original;
        const float dx=(f%7)*17.25f,dy=(f%4)*9.75f;
        for(auto &box:moved)
            box=make_detection(box.box.x+dx,box.box.y+dy,box.box.width,box.box.height,box.score);
        auto result=locator.step(f%2?blank:printed,moved,3);
        assert(result.confirmed() && result.rings.size()==3);
        check_equivalent_returns(result);
        const auto packet=encode_ring_telemetry(result,kModeStackingRings);
        assert(packet[3]==0x83 && i16(packet,16)!=kInvalidYaw);
        for(int i=0;i<3;++i) {
            assert(result.rings[i].center==moved[i].center);
            assert(i16(packet,4+i*4)==std::lround(moved[i].center.x));
            assert(i16(packet,6+i*4)==std::lround(moved[i].center.y));
        }
    }
}

void check_missing_and_reacquisition() {
    StackingLocator locator;
    cv::Mat blank(720,1280,CV_8UC3,cv::Scalar(240,240,240));
    const auto original=approximate_boxes();
    for(int count:{3,2,1,0,3}) {
        auto boxes=original;boxes.resize(count);
        auto result=locator.step(blank,boxes,count);
        assert(result.rings.size()==size_t(count) && result.confirmed()==(count==3));
        check_equivalent_returns(result);
        const auto packet=encode_ring_telemetry(result,kModeStackingRings);
        assert(packet[3]==(count==3?0x83:count));
        for(int i=0;i<3;++i) {
            if(i<count) {
                assert(result.rings[i].center==boxes[i].center);
                assert(i16(packet,4+i*4)==std::lround(boxes[i].center.x));
                assert(i16(packet,6+i*4)==std::lround(boxes[i].center.y));
            } else {
                assert(i16(packet,4+i*4)==kInvalidCoordinate);
                assert(i16(packet,6+i*4)==kInvalidCoordinate);
            }
        }
        assert(count==3 || i16(packet,16)==kInvalidYaw);
    }
}

void check_station_selection() {
    StackingLocator locator;
    auto boxes=approximate_boxes();
    boxes.push_back(make_detection(500,80,230,230,.8f));
    boxes.push_back(boxes[0]);
    auto result=locator.step(scene(),boxes,5);
    assert(result.confirmed() && result.rings.size()==3 && result.raw_boxes==5);
    for(int i=0;i<3;++i) assert(result.rings[i].center==boxes[i].center);
    boxes=approximate_boxes();
    boxes[1]=make_detection(boxes[1].box.x,boxes[1].box.y+120,236,236,.9f);
    result=locator.step(scene(),boxes,3);
    assert(result.rings.size()==3 && !result.confirmed() && result.confirmation_reason=="geometry_filter");
    const auto packet=encode_ring_telemetry(result,kModeStackingRings);
    check_equivalent_returns(result);
    assert(packet[3]==3 && i16(packet,16)==kInvalidYaw);
    for(int i=0;i<3;++i) {
        assert(result.rings[i].center==boxes[i].center);
        assert(i16(packet,4+i*4)==std::lround(boxes[i].center.x));
        assert(i16(packet,6+i*4)==std::lround(boxes[i].center.y));
    }
}

void check_input_boundaries() {
    cv::Mat blank(720,1280,CV_8UC3,cv::Scalar(240,240,240));
    StackingLocator locator;
    for(float value:{std::numeric_limits<float>::quiet_NaN(),
                     std::numeric_limits<float>::infinity(),1e30f})
        assert(locator.step(blank,{make_detection(value,0,100,100,.9f)},1).rings.empty());
    for(float diameter:{40.f,236.f,50000.f}) {
        auto box=make_detection(-diameter*.5f,-diameter*.5f,diameter,diameter,.9f);
        auto result=locator.step(blank,{box},1);
        assert(result.rings.size()==1 && result.rings[0].center==cv::Point2f(0,0));
        assert(result.roi_attempts==0 && result.ellipse_fits==0);
        auto packet=encode_ring_telemetry(result,kModeStackingRings);
        assert(packet[3]==1 && i16(packet,4)==0 && i16(packet,6)==0);
    }
    bool rejected=false;
    try { locator.step(cv::Mat(1,1280,CV_8UC3),{},0); }
    catch(const std::invalid_argument &) { rejected=true; }
    assert(rejected);
}

int main() {
    cv::setNumThreads(1);
    check_current_yolo_only();
    check_current_motion_and_wire();
    check_missing_and_reacquisition();
    check_station_selection();
    check_input_boundaries();
    std::cout<<"STACK current YOLO centers / motion / missing / numbering / telemetry: OK"<<std::endl;
    return 0;
}
