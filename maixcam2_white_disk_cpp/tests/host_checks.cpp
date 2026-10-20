#include "disk_locator.hpp"
#include "telemetry_protocol.hpp"
#include "telemetry_serial.hpp"
#include <cassert>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <poll.h>
#include <pty.h>
#include <unistd.h>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>

int main(int argc,char **argv) {
    cv::setNumThreads(1);
    const uint8_t crc_reference[]={'1','2','3','4','5','6','7','8','9'};
    assert(telemetry_crc16(crc_reference,sizeof(crc_reference))==0x29B1);
    auto signed_field=[](const std::vector<uint8_t> &frame,size_t offset) {
        return static_cast<int16_t>(uint16_t(frame[offset])|(uint16_t(frame[offset+1])<<8));
    };
    auto check_packet=[&](const std::vector<uint8_t> &frame,uint8_t state,int dx,int dy) {
        assert(frame.size()==kTelemetryFrameSize);
        assert(frame[0]==0xA5 && frame[1]==0x5A);
        assert(frame[2]==kModeWhiteDisk && frame[3]==state);
        assert(signed_field(frame,4)==dx && signed_field(frame,6)==dy);
        assert(signed_field(frame,8)==kInvalidYaw);
        assert((uint16_t(frame[10])|(uint16_t(frame[11])<<8))==
               telemetry_crc16(frame.data()+2,8));
    };
    auto packet=encode_disk_telemetry(std::nullopt,false);
    check_packet(packet,0x00,kInvalidOffset,kInvalidOffset);
    assert((packet==std::vector<uint8_t>{0xA5,0x5A,0x02,0x00,0x00,0x80,
                                         0x00,0x80,0xFF,0x7F,0x95,0x2B}));
    packet=encode_disk_telemetry(cv::Point(630,380),false);
    check_packet(packet,0x01,-10,20);
    assert((packet==std::vector<uint8_t>{0xA5,0x5A,0x02,0x01,0xF6,0xFF,
                                         0x14,0x00,0xFF,0x7F,0xDA,0x1D}));
    packet=encode_disk_telemetry(cv::Point(650,350),true);
    check_packet(packet,0x81,10,-10);
    assert((packet==std::vector<uint8_t>{0xA5,0x5A,0x02,0x81,0x0A,0x00,
                                         0xF6,0xFF,0xFF,0x7F,0x32,0xD0}));
    auto encode_material=[](const std::array<std::optional<MaterialResult>,3> &items,
                            const std::array<bool,3> &current,uint8_t count=0) {
        MaterialFrameInfo info;info.run_id=123;
        return encode_material_telemetry(items,current,count,info);
    };
    std::array<std::optional<MaterialResult>,3> reported{};
    std::array<bool,3> fresh{};
    auto material_packet=encode_material(reported,fresh);
    assert(material_packet.size()==38);
    assert((std::vector<uint8_t>(material_packet.begin(),material_packet.begin()+11)==std::vector<uint8_t>{
        0xA5,0x5A,0x03,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00}));
    reported[0]=MaterialResult{"red","red",1.f,cv::Point2f(270,142)};
    reported[1]=MaterialResult{"blue","blue",1.f,cv::Point2f(1010,142)};
    reported[2]=MaterialResult{"green","green",1.f,cv::Point2f(640,574)};
    fresh.fill(true);
    material_packet=encode_material(reported,fresh);
    assert((std::vector<uint8_t>(material_packet.begin(),material_packet.begin()+11)==std::vector<uint8_t>{
        0xA5,0x5A,0x03,0x87,0x01,0x01,0x03,0x01,0x04,0x01,0x00}));
    // Competition colors 1..6; 7 is the vision protocol's empty-slot marker.
    const std::array<const char *,7> rule_colors{{"red","yellow","blue","green","black","light_blue","empty"}};
    const std::array<uint8_t,7> rule_codes{{1,2,3,4,5,6,7}};
    for(size_t i=0;i<rule_colors.size();++i) {
        std::array<std::optional<MaterialResult>,3> single{};
        single[0]=MaterialResult{rule_colors[i],rule_colors[i],1.f};
        const auto encoded=encode_material(single,fresh);
        assert(encoded[4]==rule_codes[i]);
    }
    for(const char *disabled:{"white","unknown"}) {
        std::array<std::optional<MaterialResult>,3> invalid{};
        invalid[0]=MaterialResult{disabled,disabled,1.f};
        bool rejected_color=false;
        try {encode_material(invalid,fresh);}
        catch(const std::invalid_argument &) {rejected_color=true;}
        assert(rejected_color);
    }
    for(auto &item:reported) item->center.reset();
    assert(encode_material(reported,fresh)==material_packet);
    fresh[0]=false;
    material_packet=encode_material(reported,fresh);
    assert(material_packet[5]==2 && material_packet[7]==1 && material_packet[9]==1);
    assert((uint16_t(material_packet[36])|(uint16_t(material_packet[37])<<8))==
           telemetry_crc16(material_packet.data()+2,34));
    // The serial writer must send the compact frame, including the held-state marker.
    int master=-1,slave=-1;
    char serial_name[128]{};
    assert(openpty(&master,&slave,serial_name,nullptr,nullptr)==0);
    close(slave);
    {
        TelemetrySerial output(serial_name,115200);
        output.send(material_packet);
        pollfd descriptor{master,POLLIN,0};
        assert(poll(&descriptor,1,2000)==1);
        std::vector<uint8_t> received(material_packet.size());
        assert(read(master,received.data(),received.size())==static_cast<ssize_t>(received.size()));
        assert(received==material_packet);
    }
    close(master);
    reported[1]->color="red";
    bool rejected=false;
    try { encode_material(reported,fresh); }
    catch(const std::invalid_argument &) { rejected=true; }
    assert(rejected);
    auto rois=DiskStationDetector::material_rois({1280,720});
    assert(rois[0]==cv::Rect(150,0,340,292));
    assert(rois[1]==cv::Rect(790,0,340,292));
    assert(rois[2]==cv::Rect(470,428,340,250));
    assert(rois[0].x+rois[0].width==1280-rois[1].x);

    cv::Mat empty(190,220,CV_8UC3,cv::Scalar(230,230,230));
    assert(classify_material_roi(empty).color=="empty");
    cv::Mat red=empty.clone();
    cv::circle(red,{110,95},54,{20,20,210},cv::FILLED);
    auto red_result=classify_material_roi(red);
    assert(red_result.color=="red" && red_result.confidence>=.60f);
    assert(red_result.center && cv::norm(*red_result.center-cv::Point2f(110,95))<1);
    cv::Mat fast_red,fast_empty;
    cv::resize(red,fast_red,{110,95},0,0,cv::INTER_AREA);
    cv::resize(empty,fast_empty,{110,95},0,0,cv::INTER_AREA);
    assert(classify_material_roi(fast_red,150,3).color==red_result.color);
    assert(classify_material_roi(fast_empty,150,3).color=="empty");
    cv::Mat light_blue=empty.clone();
    cv::circle(light_blue,{110,95},54,{235,190,105},cv::FILLED);
    assert(classify_material_roi(light_blue).color=="light_blue");
    assert(classify_material_roi(red).color=="red");
    cv::Mat light_small;
    cv::resize(light_blue,light_small,{110,95},0,0,cv::INTER_AREA);
    assert(classify_material_roi(light_small,150,3).color=="light_blue");
    auto classify_hsv=[&](int h,int s,int v) {
        cv::Mat pixel(1,1,CV_8UC3,cv::Scalar(h,s,v)),bgr;
        cv::cvtColor(pixel,bgr,cv::COLOR_HSV2BGR);
        auto p=bgr.at<cv::Vec3b>(0,0);
        cv::Mat roi=empty.clone();
        cv::circle(roi,{110,95},54,cv::Scalar(p[0],p[1],p[2]),cv::FILLED);
        return classify_material_roi(roi).color;
    };
    assert(classify_hsv(5,130,85)=="red");
    assert(classify_hsv(175,220,180)=="red"); // Red crosses HSV's 179/0 boundary.
    assert(classify_hsv(165,180,150)=="red");
    cv::Mat wrap_hsv(190,220,CV_8UC3,cv::Scalar(0,0,230)),wrap_bgr;
    cv::circle(wrap_hsv,{110,95},54,{1,220,180},cv::FILLED);
    cv::ellipse(wrap_hsv,{110,95},{54,54},0,90,270,{179,220,180},cv::FILLED);
    cv::cvtColor(wrap_hsv,wrap_bgr,cv::COLOR_HSV2BGR);
    auto wrap_result=classify_material_roi(wrap_bgr);
    assert(wrap_result.color=="red" && wrap_result.confidence>=.95f);
    assert(wrap_result.center && cv::norm(*wrap_result.center-cv::Point2f(110,95))<1);
    const auto original_wrap=wrap_bgr.clone();
    classify_material_roi(wrap_bgr,150,3);
    assert(cv::norm(wrap_bgr,original_wrap,cv::NORM_INF)==0); // Input remains read-only.

    assert(classify_hsv(30,75,100)=="yellow");
    assert(classify_hsv(38,75,130)=="yellow"); // Hue drift toward green.
    assert(classify_hsv(30,50,150)=="yellow"); // Pale yellow remains distinct from neutral background.
    assert(classify_hsv(30,100,60)=="yellow"); // Dim yellow.
    assert(classify_hsv(48,90,80)=="green");
    assert(classify_hsv(120,120,90)=="light_blue");
    assert(classify_hsv(20,160,150)=="unknown"); // Uniform red/yellow overlap gives equal coverage.
    assert(classify_hsv(140,200,180)=="unknown"); // Outside the configured ranges.
    // A pale patch must not carve a deep false dent into a yellow material.
    cv::Mat yellow_samples(1,2,CV_8UC3),yellow_bgr;
    yellow_samples.at<cv::Vec3b>(0,0)={30,90,180};
    yellow_samples.at<cv::Vec3b>(0,1)={30,30,180};
    cv::cvtColor(yellow_samples,yellow_bgr,cv::COLOR_HSV2BGR);
    auto yellow_pixel=yellow_bgr.at<cv::Vec3b>(0,0),pale_pixel=yellow_bgr.at<cv::Vec3b>(0,1);
    auto yellow_fill=cv::Scalar(yellow_pixel[0],yellow_pixel[1],yellow_pixel[2]);
    auto pale_fill=cv::Scalar(pale_pixel[0],pale_pixel[1],pale_pixel[2]);
    cv::Mat pale_patch=empty.clone();
    cv::circle(pale_patch,{110,95},54,yellow_fill,cv::FILLED);
    cv::Mat patch_mask=cv::Mat::zeros(empty.size(),CV_8UC1);
    cv::circle(patch_mask,{110,95},54,255,cv::FILLED);
    for(int y=72;y<=118;++y) for(int x=120;x<pale_patch.cols;++x)
        if(patch_mask.at<uchar>(y,x)) pale_patch.at<cv::Vec3b>(y,x)=pale_pixel;
    auto yellow_recovered=classify_material_roi(pale_patch);
    assert(yellow_recovered.color=="yellow" && yellow_recovered.shape_valid && yellow_recovered.center);
    assert(cv::norm(*yellow_recovered.center-cv::Point2f(110,95))<2);
    cv::Mat small_pale_patch;
    cv::resize(pale_patch,small_pale_patch,{110,95},0,0,cv::INTER_AREA);
    assert(classify_material_roi(small_pale_patch,150,3).color=="yellow");
    cv::Mat yellow_gap(98,85,CV_8UC3,cv::Scalar(230,230,230));
    cv::circle(yellow_gap,{42,49},24,{120,180,180},cv::FILLED);
    cv::rectangle(yellow_gap,{40,49},{44,80},{230,230,230},cv::FILLED);
    auto gap_repaired=classify_material_roi(yellow_gap,150,3);
    assert(gap_repaired.color=="yellow" && gap_repaired.shape_valid);
    cv::rectangle(yellow_gap,{35,49},{49,80},{230,230,230},cv::FILLED);
    auto large_dent=classify_material_roi(yellow_gap,150,3);
    assert(large_dent.color=="yellow" && large_dent.shape_valid);
    cv::Mat pale_background(empty.size(),CV_8UC3,pale_fill);
    assert(classify_material_roi(pale_background).color=="empty"); // No confirmed yellow seed.
    cv::Mat entirely_pale=empty.clone();
    cv::circle(entirely_pale,{110,95},54,pale_fill,cv::FILLED);
    auto uncertain_yellow=classify_material_roi(entirely_pale);
    assert(uncertain_yellow.color=="unknown" && uncertain_yellow.shape_valid);
    assert(!uncertain_yellow.contour.empty()); // A faint object is not evidence of an empty slot.
    cv::Mat fast_pale;
    cv::resize(entirely_pale,fast_pale,{110,95},0,0,cv::INTER_AREA);
    assert(classify_material_roi(fast_pale,150,3).color=="unknown");
    // A large pale material remains uncertain until it has enough yellow support.
    cv::Mat broad_pale=empty.clone();
    cv::rectangle(broad_pale,{10,30},{209,159},pale_fill,cv::FILLED);
    assert(classify_material_roi(broad_pale).color=="unknown");
    cv::Mat separate_pale=empty.clone();
    cv::circle(separate_pale,{80,95},40,yellow_fill,cv::FILLED);
    cv::rectangle(separate_pale,{150,0},{219,189},pale_fill,cv::FILLED);
    auto separate_result=classify_material_roi(separate_pale);
    assert(separate_result.color=="yellow" && separate_result.center);
    assert(cv::norm(*separate_result.center-cv::Point2f(80,95))<2);
    DiskStationDetector yellow_stability;
    yellow_stability.enter_material_stage();
    cv::Mat yellow_scene(720,1280,CV_8UC3,cv::Scalar(230,230,230));
    cv::Point yellow_scene_center(rois[0].x+rois[0].width/2,rois[0].y+rois[0].height/2);
    cv::circle(yellow_scene,yellow_scene_center,72,yellow_fill,cv::FILLED);
    for(int i=0;i<7;++i) yellow_stability.update(yellow_scene);
    assert(yellow_stability.reported_material_results()[0]->color=="yellow");
    cv::Mat faded_scene(720,1280,CV_8UC3,cv::Scalar(230,230,230));
    cv::circle(faded_scene,yellow_scene_center,72,pale_fill,cv::FILLED);
    cv::Mat empty_scene(720,1280,CV_8UC3,cv::Scalar(230,230,230));
    // Even a short total dropout must not clear an accepted yellow material.
    for(int i=0;i<3;++i) yellow_stability.update(empty_scene);
    for(int i=0;i<8;++i) yellow_stability.update(faded_scene);
    assert(yellow_stability.reported_material_results()[0]->color=="yellow");
    assert(!yellow_stability.material_fresh()[0]);
    assert(yellow_stability.material_confirmation_count()==0);
    for(int cycle=0;cycle<3;++cycle) {
        for(int i=0;i<7;++i) yellow_stability.update(yellow_scene);
        assert(yellow_stability.material_fresh()[0]);
        for(int i=0;i<7;++i) yellow_stability.update(faded_scene);
        assert(yellow_stability.reported_material_results()[0]->color=="yellow");
        assert(!yellow_stability.material_fresh()[0]);
        assert(yellow_stability.material_confirmation_count()==0);
    }
    for(int i=0;i<7;++i) yellow_stability.update(empty_scene);
    assert(yellow_stability.reported_material_results()[0]->color=="empty");
    assert(yellow_stability.material_fresh()[0]);
    assert(red_result.shape_valid && !red_result.contour.empty());
    assert(cv::isContourConvex(red_result.contour));
    cv::Mat ellipse=empty.clone();
    cv::ellipse(ellipse,{110,95},{62,36},25,0,360,{20,20,210},cv::FILLED);
    assert(classify_material_roi(ellipse).color=="red");
    cv::Mat concave=red.clone();
    cv::rectangle(concave,{135,82},{175,108},{230,230,230},cv::FILLED);
    auto concave_material=classify_material_roi(concave);
    assert(concave_material.color=="red" && concave_material.shape_valid);
    assert(!concave_material.contour.empty());
    cv::Mat slight_dent=red.clone();
    cv::rectangle(slight_dent,{160,90},{170,100},{230,230,230},cv::FILLED);
    auto repaired=classify_material_roi(slight_dent);
    assert(repaired.color=="red" && cv::isContourConvex(repaired.contour));
    cv::Mat thin=empty.clone();
    cv::rectangle(thin,{35,83},{185,103},{20,20,210},cv::FILLED);
    assert(classify_material_roi(thin).color=="red");
    cv::Mat filled_roi(empty.size(),CV_8UC3,yellow_fill);
    assert(classify_material_roi(filled_roi).color=="yellow"); // No upper area limit.
    cv::Mat clipped_object=empty.clone();
    cv::circle(clipped_object,{0,95},54,{20,20,210},cv::FILLED);
    auto partial_outline=classify_material_roi(clipped_object);
    assert(partial_outline.color=="red" && partial_outline.shape_valid && cv::isContourConvex(partial_outline.contour));
    assert(std::any_of(partial_outline.contour.begin(),partial_outline.contour.end(),[](const auto &p){return p.x==0;}));
    // With shape checks removed, choose the largest color-supported candidate.
    cv::Mat distractor(240,340,CV_8UC3,cv::Scalar(230,230,230));
    cv::rectangle(distractor,{10,15},{190,35},{20,20,210},cv::FILLED);
    cv::circle(distractor,{230,145},32,{20,20,210},cv::FILLED);
    auto valid_candidate=classify_material_roi(distractor);
    assert(valid_candidate.color=="red" && valid_candidate.center);
    assert(cv::norm(*valid_candidate.center-cv::Point2f(100,25))<1);
    // A darker, mildly tinted white map must not merge into a touching material.
    cv::Mat tinted_map=empty.clone();
    cv::rectangle(tinted_map,{0,0},{80,189},{185,170,155},cv::FILLED);
    assert(classify_material_roi(tinted_map).color=="empty");
    cv::circle(tinted_map,{110,95},54,{20,20,210},cv::FILLED);
    auto map_separated=classify_material_roi(tinted_map);
    assert(map_separated.color=="red" && map_separated.shape_valid && map_separated.center);
    assert(cv::norm(*map_separated.center-cv::Point2f(110,95))<2);
    assert(cv::boundingRect(map_separated.contour).x>45);
    cv::Mat dim_white(190,220,CV_8UC3,cv::Scalar(120,120,120));
    assert(classify_material_roi(dim_white).color=="empty");
    cv::Mat map_text=empty.clone();
    cv::putText(map_text,"MAP",{10,110},cv::FONT_HERSHEY_SIMPLEX,.7,{10,10,10},2);
    assert(classify_material_roi(map_text).color=="empty"); // Individual letters remain below the area gate.
    cv::circle(dim_white,{110,95},54,{35,35,35},cv::FILLED);
    assert(classify_material_roi(dim_white).color=="black");
    const cv::Scalar sample_colors[]={{20,20,210},{190,70,30},{20,195,20},
                                      {20,205,205},{35,35,35}};
    for(const auto &color:sample_colors) {
        cv::Mat full=empty.clone(),small;
        cv::circle(full,{110,95},54,color,cv::FILLED);
        cv::resize(full,small,{110,95},0,0,cv::INTER_AREA);
        auto reference=classify_material_roi(full);
        auto fast=classify_material_roi(small,150,3);
        assert(reference.color==fast.color);
    }
    auto benchmark=[&](bool fast) {
        auto begin=std::chrono::steady_clock::now();
        for(int i=0;i<15;++i)
            if(fast) classify_material_roi(fast_red,150,3);
            else classify_material_roi(red);
        return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count()/15;
    };
    double full_ms=benchmark(false),fast_ms=benchmark(true);
    std::cout<<"material ROI host benchmark full_ms="<<full_ms<<" fast_ms="<<fast_ms<<"\n";

    DiskStationDetector materials;
    assert(materials.enter_material_stage());
    cv::Mat scene(720,1280,CV_8UC3,cv::Scalar(230,230,230));
    const cv::Scalar colors[]={{20,20,210},{190,70,30},{20,195,20}};
    std::array<cv::Point,3> material_centers;
    for(int i=0;i<3;++i) material_centers[i]=
        {rois[i].x+rois[i].width/2+12,rois[i].y+rois[i].height/2-8};
    for(int i=0;i<3;++i) cv::circle(scene,
        material_centers[i],72,colors[i],cv::FILLED);
    DiskEvent event;
    for(int i=0;i<7;++i) {
        auto next=materials.update(scene);
        if(next.kind==DiskEvent::Kind::Materials) event=next;
    }
    assert(event.kind==DiskEvent::Kind::Materials);
    assert(event.materials[0].color=="red");
    assert(event.materials[1].color=="blue");
    assert(event.materials[2].color=="green");
    for(int i=0;i<3;++i) {
        assert(event.materials[i].center);
        assert(cv::norm(*event.materials[i].center-cv::Point2f(material_centers[i]))<4);
        assert(materials.material_fresh()[i]);
    }
    assert(materials.update(scene).kind==DiskEvent::Kind::None);
    if(const char *preview_path=std::getenv("MAIX_MATERIAL_PREVIEW")) {
        cv::Mat preview=scene.clone();
        materials.draw(preview);
        assert(cv::imwrite(preview_path,preview));
    }
    auto border_color=[&](int i) {
        cv::Mat preview=scene.clone();
        materials.draw(preview);
        return preview.at<cv::Vec3b>(rois[i].y+rois[i].height/2,rois[i].x);
    };
    auto red_border=border_color(0);
    assert(red_border[2]>180 && red_border[1]<80 && red_border[0]<80);
    auto blue_border=border_color(1);
    assert(blue_border[0]>180 && blue_border[1]<160 && blue_border[2]<80);
    auto green_border=border_color(2);
    assert(green_border[1]>160 && green_border[0]<80 && green_border[2]<80);
    cv::Mat no_first_material=scene.clone();
    cv::rectangle(no_first_material,rois[0],{230,230,230},cv::FILLED);
    materials.update(no_first_material);
    assert(materials.reported_material_results()[0]->color=="red");
    assert(!materials.material_fresh()[0]);
    for(int i=0;i<7;++i) materials.update(no_first_material);
    assert(materials.reported_material_results()[0]->color=="empty");
    assert(materials.material_fresh()[0]);
    assert(!materials.reported_material_results()[0]->center);
    cv::Mat changed=scene.clone();
    cv::rectangle(changed,rois[0],{230,230,230},cv::FILLED);
    cv::circle(changed,material_centers[0],72,{20,205,205},cv::FILLED);
    DiskEvent changed_event;
    for(int i=0;i<7;++i) {
        auto next=materials.update(changed);
        if(next.kind==DiskEvent::Kind::Materials) changed_event=next;
        if(changed_event.kind==DiskEvent::Kind::None) {
            red_border=border_color(0);
            assert(red_border[2]>180 && red_border[1]>180 && red_border[0]>180);
        }
    }
    assert(changed_event.kind==DiskEvent::Kind::Materials);
    assert(changed_event.materials[0].color=="yellow");
    auto yellow_border=border_color(0);
    assert(yellow_border[1]>160 && yellow_border[2]>160 && yellow_border[0]<80);

    // A duplicate candidate must not replace an accepted distinct triple.
    cv::Mat duplicate=scene.clone();
    cv::rectangle(duplicate,rois[1],{230,230,230},cv::FILLED);
    cv::circle(duplicate,material_centers[1],72,colors[2],cv::FILLED);
    for(int i=0;i<8;++i) materials.update(duplicate);
    assert(materials.reported_material_results()[0]->color=="yellow");
    assert(materials.reported_material_results()[1]->color=="blue");
    assert(materials.reported_material_results()[2]->color=="green");
    assert(!materials.material_fresh()[1]);

    DiskStationDetector duplicates_at_start;
    duplicates_at_start.enter_material_stage();
    for(int i=0;i<8;++i) duplicates_at_start.update(duplicate);
    for(const auto &item:duplicates_at_start.reported_material_results()) assert(!item);

    // Stable simultaneous permutations are committed as one distinct set.
    cv::Mat swapped=scene.clone();
    for(int i=0;i<2;++i) {
        cv::rectangle(swapped,rois[i],{230,230,230},cv::FILLED);
        cv::circle(swapped,material_centers[i],72,colors[1-i],cv::FILLED);
    }
    for(int i=0;i<8;++i) materials.update(swapped);
    assert(materials.reported_material_results()[0]->color=="blue");
    assert(materials.reported_material_results()[1]->color=="red");
    assert(materials.reported_material_results()[2]->color=="green");

    DiskStationDetector partial;
    partial.enter_material_stage();
    cv::Mat one_material(720,1280,CV_8UC3,cv::Scalar(230,230,230));
    cv::circle(one_material,material_centers[0],72,colors[0],cv::FILLED);
    for(int i=0;i<7;++i) partial.update(one_material);
    material_packet=encode_material(partial.reported_material_results(),partial.material_fresh());
    assert(material_packet[3]==0x87 && material_packet[4]==1 && material_packet[5]==1);
    assert(material_packet.size()==38);
    assert(material_packet[6]==7 && material_packet[7]==1);
    assert(material_packet[8]==7 && material_packet[9]==1);

    // Blue, black and light blue are independent competition task colors.
    DiskStationDetector blue_pair;
    blue_pair.enter_material_stage();
    cv::Mat blue_scene(720,1280,CV_8UC3,cv::Scalar(230,230,230));
    cv::circle(blue_scene,material_centers[0],72,{190,70,30},cv::FILLED);
    cv::circle(blue_scene,material_centers[1],72,{235,190,105},cv::FILLED);
    cv::circle(blue_scene,material_centers[2],72,{35,35,35},cv::FILLED);
    for(int i=0;i<8;++i) blue_pair.update(blue_scene);
    material_packet=encode_material(blue_pair.reported_material_results(),blue_pair.material_fresh());
    assert(material_packet[3]==0x87);
    assert(material_packet[4]==3 && material_packet[6]==6 && material_packet[8]==5);
    assert(material_packet[5]==1 && material_packet[7]==1 && material_packet[9]==1);
    cv::Mat blue_swapped=blue_scene.clone();
    for(int i=0;i<2;++i) cv::rectangle(blue_swapped,rois[i],{230,230,230},cv::FILLED);
    cv::circle(blue_swapped,material_centers[0],72,{235,190,105},cv::FILLED);
    cv::circle(blue_swapped,material_centers[1],72,{190,70,30},cv::FILLED);
    blue_pair.set_material_frozen(true);
    for(int i=0;i<8;++i) blue_pair.update(blue_swapped);
    material_packet=encode_material(blue_pair.reported_material_results(),blue_pair.material_fresh());
    assert(material_packet[4]==3 && material_packet[6]==6 && material_packet[8]==5);
    blue_pair.set_material_frozen(false);
    for(int i=0;i<8;++i) blue_pair.update(blue_swapped);
    material_packet=encode_material(blue_pair.reported_material_results(),blue_pair.material_fresh());
    assert(material_packet[4]==6 && material_packet[6]==3 && material_packet[8]==5);

    DiskStationDetector counting;
    counting.enter_material_stage();
    auto accept_colors=[&](std::array<int,3> ids) {
        cv::Mat sample(720,1280,CV_8UC3,cv::Scalar(230,230,230));
        const cv::Scalar palette[]={{230,230,230},{20,20,210},{20,205,205},{20,195,20}};
        for(int i=0;i<3;++i) if(ids[i])
            cv::circle(sample,material_centers[i],72,palette[ids[i]],cv::FILLED);
        for(int i=0;i<8;++i) counting.update(sample);
    };
    accept_colors({1,2,3});
    assert(counting.material_confirmation_count()==0);
    accept_colors({2,3,1});
    assert(counting.material_confirmation_count()==1);
    accept_colors({3,1,0});
    assert(counting.material_confirmation_count()==2);
    accept_colors({0,3,0});
    assert(counting.material_confirmation_count()==3);
    accept_colors({0,0,0});
    assert(counting.material_confirmation_count()==3);
    accept_colors({0,3,0});
    assert(counting.material_confirmation_count()==3);
    material_packet=encode_material(counting.reported_material_results(),
        counting.material_fresh(),counting.material_confirmation_count());
    assert(material_packet[10]==3 && material_packet.size()==38);
    const auto before_grasp=counting.reported_material_results();
    counting.set_material_frozen(true);
    accept_colors({1,2,3});
    accept_colors({2,3,1});
    assert(counting.material_frozen());
    assert(counting.material_confirmation_count()==3);
    for(int i=0;i<3;++i) {
        assert(counting.reported_material_results()[i]->color==before_grasp[i]->color);
        assert(counting.reported_material_results()[i]->center==before_grasp[i]->center);
        assert(!counting.material_fresh()[i]);
    }
    material_packet=encode_material(counting.reported_material_results(),
        counting.material_fresh(),counting.material_confirmation_count());
    assert(material_packet[5]==2 && material_packet[7]==2 && material_packet[9]==2);
    counting.set_material_frozen(false);
    // Resume keeps history out: a single frame cannot establish a new baseline.
    cv::Mat blank(720,1280,CV_8UC3,cv::Scalar(230,230,230));
    counting.update(blank);
    assert(counting.material_confirmation_count()==3);
    for(int i=0;i<3;++i) assert(!counting.material_fresh()[i]);
    accept_colors({1,2,3});
    assert(counting.material_confirmation_count()==3);
    counting.set_material_frozen(false); // Repeated resume does not rebase again.
    accept_colors({2,3,1});
    assert(counting.material_confirmation_count()==4);
    counting.start_continuous_tracking();
    counting.enter_material_stage();
    assert(counting.material_confirmation_count()==0);

    // Single remaining object can pass every slot repeatedly in either direction.
    DiskStationDetector single_rotation;
    single_rotation.enter_material_stage();
    auto single_at=[&](int slot) {
        cv::Mat sample(720,1280,CV_8UC3,cv::Scalar(230,230,230));
        if(slot>=0) cv::circle(sample,material_centers[slot],72,{190,70,30},cv::FILLED);
        for(int i=0;i<8;++i) single_rotation.update(sample);
    };
    single_at(2);
    assert(single_rotation.material_confirmation_count()==0);
    int expected=0,previous=2;
    for(int direction:{1,-1}) for(int step=0;step<9;++step) {
        previous=(previous+direction+3)%3;
        single_at(previous);
        assert(single_rotation.material_confirmation_count()==++expected);
        single_at(previous);
        assert(single_rotation.material_confirmation_count()==expected);
    }
    single_at(-1); // All empty never advances or replaces the counted baseline.
    assert(single_rotation.material_confirmation_count()==expected);
    single_at(previous); // Same color disappears then reappears in its old slot.
    assert(single_rotation.material_confirmation_count()==expected);
    for(int step=expected;step<258;++step) {
        previous=(previous+1)%3;
        single_at(previous);
        assert(single_rotation.material_confirmation_count()==static_cast<uint8_t>(step+1));
    }
    assert(single_rotation.material_phase()==1);
    single_rotation.set_material_frozen(true);
    assert(single_rotation.material_phase()==2);
    single_rotation.set_material_frozen(false);
    assert(single_rotation.material_phase()==0);
    single_at(previous);
    assert(single_rotation.material_phase()==1);
    assert(single_rotation.material_confirmation_count()==2);
    MaterialFrameInfo info;
    info.phase=2;info.kind=1;info.run_id=123;info.image_sequence=10;
    info.reference_ready=true;
    info.accepted_sequence=8;info.sample_age_ms=4;info.accepted_age_ms=50;
    std::array<bool,3> held{};
    auto details=encode_material_telemetry(single_rotation.reported_material_results(),held,2,info);
    assert(details.size()==38 && details[2]==3 && details[11]==2 && details[12]==1);
    assert(details[10]==2 && details[14]==123 && details[22]==10 && details[26]==4);
    assert(details[13]==1);
    assert(details[28]==8 && details[32]==50);
    assert((uint16_t(details[36])|(uint16_t(details[37])<<8))==telemetry_crc16(details.data()+2,34));

    // Fully visible white disk on a darker floor; current-frame rim evidence
    // must be measured five times before emitting the center.
    cv::Mat disk(720,1280,CV_8UC3,cv::Scalar(85,85,85));
    cv::circle(disk,{638,352},350,{225,225,225},cv::FILLED,cv::LINE_AA);
    DiskStationDetector detector;
    assert(detector.start_continuous_tracking());
    DiskEvent found;
    for(int i=0;i<5;++i) {
        found=detector.update(disk);
        const auto point=detector.recognition_point();
        assert(point);
        const auto frame=encode_disk_telemetry(point,detector.diagnostics().confirmed);
        check_packet(frame,i==4?0x81:0x01,point->x-kTargetX,point->y-kTargetY);
    }
    assert(found.kind==DiskEvent::Kind::DiskFound);
    assert(std::abs(found.center.x-638)<=2 && std::abs(found.center.y-352)<=2);
    assert(detector.update(disk).kind==DiskEvent::Kind::None);
    cv::Mat clipped_disk(720,1280,CV_8UC3,cv::Scalar(85,85,85));
    cv::circle(clipped_disk,{640,360},500,{225,225,225},cv::FILLED,cv::LINE_AA);
    DiskStationDetector clipped_detector;
    clipped_detector.start_continuous_tracking();
    DiskEvent clipped_found;
    for(int i=0;i<5;++i) clipped_found=clipped_detector.update(clipped_disk);
    assert(clipped_found.kind==DiskEvent::Kind::DiskFound);
    assert(std::abs(clipped_found.center.x-640)<=3 && std::abs(clipped_found.center.y-360)<=3);
    cv::Mat clipped_occupied=clipped_disk.clone();
    cv::circle(clipped_occupied,{615,105},48,{20,205,205},cv::FILLED);
    cv::circle(clipped_occupied,{575,605},48,{40,30,30},cv::FILLED);
    DiskStationDetector clipped_occupied_detector;
    clipped_occupied_detector.start_continuous_tracking();
    DiskEvent clipped_occupied_found;
    for(int i=0;i<5;++i) clipped_occupied_found=clipped_occupied_detector.update(clipped_occupied);
    assert(clipped_occupied_found.kind==DiskEvent::Kind::DiskFound);
    assert(std::abs(clipped_occupied_found.center.x-640)<=5 &&
           std::abs(clipped_occupied_found.center.y-360)<=5);
    cv::Mat occupied=disk.clone();
    cv::circle(occupied,{515,280},45,{20,20,210},cv::FILLED);
    cv::circle(occupied,{760,285},45,{190,70,30},cv::FILLED);
    cv::circle(occupied,{640,465},45,{20,195,20},cv::FILLED);
    cv::putText(occupied,"123",{570,340},cv::FONT_HERSHEY_SIMPLEX,1.8,{25,25,25},4);
    DiskStationDetector occupied_detector;
    occupied_detector.start_continuous_tracking();
    DiskEvent occupied_found;
    for(int i=0;i<5;++i) occupied_found=occupied_detector.update(occupied);
    assert(occupied_found.kind==DiskEvent::Kind::DiskFound);
    assert(std::abs(occupied_found.center.x-638)<=5 && std::abs(occupied_found.center.y-352)<=5);
    cv::Mat darker;
    disk.convertTo(darker,-1,.65,-10);
    DiskStationDetector darker_detector;
    darker_detector.start_continuous_tracking();
    DiskEvent darker_found;
    for(int i=0;i<5;++i) darker_found=darker_detector.update(darker);
    assert(darker_found.kind==DiskEvent::Kind::DiskFound);
    assert(std::abs(darker_found.center.x-638)<=5 && std::abs(darker_found.center.y-352)<=5);
    cv::Mat offscreen(720,1280,CV_8UC3,cv::Scalar(85,85,85));
    cv::circle(offscreen,{235,350},390,{225,225,225},cv::FILLED,cv::LINE_AA);
    DiskStationDetector offscreen_detector;
    offscreen_detector.start_continuous_tracking();
    DiskEvent offscreen_found;
    for(int i=0;i<5;++i) offscreen_found=offscreen_detector.update(offscreen);
    assert(offscreen_found.kind==DiskEvent::Kind::DiskFound);
    assert(std::abs(offscreen_found.center.x-235)<=5 && std::abs(offscreen_found.center.y-350)<=5);
    cv::Mat alignment_preview=offscreen.clone();
    offscreen_detector.draw(alignment_preview);
    const auto connector=alignment_preview.at<cv::Vec3b>(355,438);
    assert(connector[0]<80 && connector[1]>190 && connector[2]>190);
    cv::Mat no_disk(720,1280,CV_8UC3,cv::Scalar(225,225,225));
    cv::line(no_disk,{0,180},{1279,180},{10,10,10},4);
    cv::line(no_disk,{0,590},{1279,590},{10,10,10},4);
    DiskStationDetector absent;
    absent.start_continuous_tracking();
    for(int i=0;i<5;++i) {
        assert(absent.update(no_disk).kind!=DiskEvent::Kind::DiskFound);
        assert(!absent.diagnostics().confirmed);
    }
    cv::Mat isolated_arc(720,1280,CV_8UC3,cv::Scalar(230,230,230));
    cv::ellipse(isolated_arc,{638,352},{260,260},0,30,110,{85,85,85},12,cv::LINE_AA);
    DiskStationDetector arc_detector;
    arc_detector.start_continuous_tracking();
    for(int i=0;i<6;++i) {
        assert(arc_detector.update(isolated_arc).kind!=DiskEvent::Kind::DiskFound);
        assert(!arc_detector.diagnostics().confirmed);
    }
    cv::Mat shifted_disk(720,1280,CV_8UC3,cv::Scalar(85,85,85));
    cv::circle(shifted_disk,{900,352},350,{225,225,225},cv::FILLED,cv::LINE_AA);
    DiskStationDetector jump_detector;
    jump_detector.start_continuous_tracking();
    for(int i=0;i<5;++i) jump_detector.update(disk);
    jump_detector.update(shifted_disk);
    assert(!jump_detector.diagnostics().confirmed);
    DiskStationDetector moving_detector;
    moving_detector.start_continuous_tracking();
    for(int i=0;i<5;++i) moving_detector.update(disk);
    assert(moving_detector.diagnostics().confirmed);
    for(int i=1;i<=12;++i) {
        cv::Mat moving(720,1280,CV_8UC3,cv::Scalar(85,85,85));
        cv::circle(moving,{638+6*i,352},350,{225,225,225},cv::FILLED,cv::LINE_AA);
        moving_detector.update(moving);
        assert(moving_detector.diagnostics().confirmed);
        assert(std::abs(moving_detector.diagnostics().center_x-(638+6*i))<=10);
        assert(std::abs(moving_detector.diagnostics().center_y-352)<=10);
    }
    auto lost=detector.update(no_disk);
    assert(lost.kind==DiskEvent::Kind::DiskMissing);
    assert(!detector.diagnostics().confirmed);
    assert(!detector.recognition_point());
    check_packet(encode_disk_telemetry(detector.recognition_point(),false),0x00,
                 kInvalidOffset,kInvalidOffset);
    assert(detector.update(disk).kind==DiskEvent::Kind::DiskFound);
    assert(detector.diagnostics().confirmed);

    assert(DiskSearchConfig{}.min_radius==325);
    assert(DiskSearchConfig{}.max_radius==700);
    cv::Mat claw_circle(720,1280,CV_8UC3,cv::Scalar(85,85,85));
    cv::circle(claw_circle,{638,352},270,{225,225,225},cv::FILLED,cv::LINE_AA);
    DiskStationDetector small_rejected;
    small_rejected.start_continuous_tracking();
    for(int i=0;i<6;++i) {
        assert(small_rejected.update(claw_circle).kind!=DiskEvent::Kind::DiskFound);
        assert(!small_rejected.recognition_point());
    }
    // A local refinement must not retain a target below the configured minimum.
    cv::Mat shrunken_disk(720,1280,CV_8UC3,cv::Scalar(85,85,85));
    cv::circle(shrunken_disk,{638,352},310,{225,225,225},cv::FILLED,cv::LINE_AA);
    assert(detector.update(shrunken_disk).kind==DiskEvent::Kind::DiskMissing);
    assert(!detector.recognition_point() && !detector.diagnostics().confirmed);
    DiskSearchConfig narrow_radius;
    narrow_radius.max_radius=340;
    DiskStationDetector oversized_rejected(narrow_radius);
    oversized_rejected.start_continuous_tracking();
    for(int i=0;i<5;++i)
        assert(oversized_rejected.update(disk).kind!=DiskEvent::Kind::DiskFound);

    DiskSearchConfig excluded;
    excluded.roi={0,0,300,300};
    DiskStationDetector outside_roi(excluded);
    outside_roi.start_continuous_tracking();
    for(int i=0;i<6;++i)
        assert(outside_roi.update(disk).kind!=DiskEvent::Kind::DiskFound);
    std::cout<<"host checks passed; disk center="<<found.center.x<<","<<found.center.y<<"\n";
    for(int arg=1;arg<argc;++arg) {
        cv::Mat image=cv::imread(argv[arg]);
        if(image.empty()) continue;
        double target=1280.0/720.0,ratio=double(image.cols)/image.rows;
        cv::Rect crop;
        if(ratio>target) {int w=std::lround(image.rows*target);crop={(image.cols-w)/2,0,w,image.rows};}
        else {int h=std::lround(image.cols/target);crop={0,(image.rows-h)/2,image.cols,h};}
        cv::resize(image(crop),image,{1280,720});
        DiskStationDetector real;
        real.start_continuous_tracking();
        DiskEvent result;
        for(int i=0;i<5;++i) result=real.update(image);
        std::cout<<argv[arg]<<" cropped 16:9 result="
                 <<(result.kind==DiskEvent::Kind::DiskFound?"found":"missing")
                 <<" center="<<result.center.x<<","<<result.center.y<<"\n";
    }
}
