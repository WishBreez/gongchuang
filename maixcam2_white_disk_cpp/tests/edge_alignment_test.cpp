#include "edge_alignment.hpp"
#include "telemetry_protocol.hpp"
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <fstream>
#include <unistd.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

cv::Mat scene(float shift=0,float degrees=0,bool reverse=false) {
    cv::Mat lab(360,640,CV_8UC3),bgr;
    const float a=degrees*3.14159265f/180;
    for(int y=0;y<lab.rows;++y) for(int x=0;x<lab.cols;++x) {
        bool beige=(x-320)*std::cos(a)+(y-180)*std::sin(a)>shift;
        if(reverse) beige=!beige;
        lab.at<cv::Vec3b>(y,x)=beige?cv::Vec3b(215,126,136):cv::Vec3b(200,128,130);
    }
    cv::cvtColor(lab,bgr,cv::COLOR_Lab2BGR);return bgr;
}
int main() {
    cv::setNumThreads(1);
    EdgeConfig config;
    const auto trained=recommend_edge_lab(scene(),{500,180},{100,180});
    assert(trained.valid && trained.lab);
    config.model=trained.lab;config.tolerance=trained.tolerance;
    auto base=detect_alignment_edge(scene(),config);
    assert(base.line && base.offset && base.angle && std::abs(*base.offset)<2 && std::abs(*base.angle)<1);
    assert(std::abs(base.line->point.x-320)<2);
    assert(base.line->normal.x>.99f);
    auto translated=detect_alignment_edge(scene(25),config);
    assert(translated.line && translated.offset && translated.angle);
    assert(std::abs(*translated.offset-25)<2 && std::abs(*translated.angle)<1);
    auto tilted=detect_alignment_edge(scene(12,8),config);
    assert(tilted.offset && tilted.angle);
    assert(std::abs(*tilted.offset-12)<3 && std::abs(*tilted.angle-8)<2);
    const auto horizontal=detect_alignment_edge(scene(12,90),config);
    assert(horizontal.offset && horizontal.angle && std::abs(*horizontal.offset-12)<3);
    assert(std::abs(std::abs(*horizontal.angle)-90)<1);
    // Stationary geometry stays stable under independent camera-sized RGB noise.
    cv::RNG random(731);
    for(int i=0;i<30;++i) {
        auto current=scene(25,8);cv::Mat noise(current.size(),CV_16SC3),signed_frame;
        current.convertTo(signed_frame,CV_16SC3);
        random.fill(noise,cv::RNG::NORMAL,0,1.5);
        signed_frame+=noise;signed_frame.convertTo(current,CV_8UC3);
        const auto observed=detect_alignment_edge(current,config);
        assert(observed.offset && observed.angle && std::abs(*observed.offset-25)<3 && std::abs(*observed.angle-8)<2);
    }
    cv::Mat background(360,640,CV_8UC3,cv::Scalar(190,190,190));
    assert(!detect_alignment_edge(background,config).line);
    assert(!detect_alignment_edge({},config).line);
    // Only crop boundaries around an entirely beige frame are insufficient.
    cv::Mat all_beige=scene()(cv::Rect(400,0,200,360)).clone();
    assert(!detect_alignment_edge(all_beige,config).line);
    // Polarity is explicit: the normal always points into the beige region.
    auto reverse=detect_alignment_edge(scene(25,0,true),config);
    assert(reverse.line && reverse.line->normal.x<-.99f && std::abs(*reverse.offset+25)<2);
    cv::Mat larger;cv::resize(scene(25),larger,{1280,720});
    auto scaled=detect_alignment_edge(larger,config);
    assert(scaled.offset && std::abs(*scaled.offset-50)<4);
    cv::Mat two=background.clone();
    cv::Mat beige=scene()(cv::Rect(400,0,200,360)).clone();
    beige.copyTo(two(cv::Rect(220,0,200,360)));
    auto ambiguous=detect_alignment_edge(two,config);
    assert(ambiguous.lines.size()>=2 && !ambiguous.line);
    auto picked=detect_alignment_edge(two,config,cv::Point2f(220,180));
    assert(picked.line && std::abs(picked.line->point.x-220)<2);

    auto packet=encode_edge_telemetry(translated,true);
    assert(packet.size()==14 && packet[2]==6 && packet[3]==0x81);
    auto signed_field=[](const std::vector<uint8_t> &p,int i) {return static_cast<int16_t>(uint16_t(p[i])|(uint16_t(p[i+1])<<8));};
    assert(std::abs(signed_field(packet,4)-25)<=2 && signed_field(packet,6)==0);
    assert((uint16_t(packet[12])|(uint16_t(packet[13])<<8))==telemetry_crc16(packet.data()+2,10));
    const auto edit=encode_edge_telemetry(translated,false);
    assert(edit[3]==1 && signed_field(edit,4)==INT16_MIN && signed_field(edit,6)==INT16_MAX);
    const auto lost=encode_edge_telemetry({},true);
    assert(lost[3]==0 && signed_field(lost,8)==INT16_MIN && signed_field(lost,10)==INT16_MIN);

    const auto directory=std::filesystem::temp_directory_path()/("edge-test-"+std::to_string(getpid()));
    const auto path=(directory/"edge.json").string();
    save_edge_config(path,config);
    EdgeConfig loaded;assert(load_edge_config(path,loaded));
    assert(loaded.tolerance==config.tolerance && loaded.model && loaded.blur==config.blur);
    assert(cv::norm(loaded.model->target-config.model->target)<.001f);
    auto invalid=config;invalid.tolerance=0;
    bool rejected=false;try {save_edge_config(path,invalid);} catch(const std::exception &) {rejected=true;}
    assert(rejected && load_edge_config(path,loaded) && loaded.tolerance==config.tolerance);
    invalid=config;invalid.model->sigma[0]=0;
    rejected=false;try {save_edge_config(path,invalid);} catch(const std::exception &) {rejected=true;}
    assert(rejected && load_edge_config(path,loaded) && loaded.model->sigma[0]>0);

    EdgeAlignmentUi ui(path);
    ui.process(scene());
    auto tap=[&](int x,int y){bool exit=ui.touch(x,y,true);ui.touch(x,y,false);return exit;};
    ui.process(scene(25));
    assert(!ui.running() && !ui.result().line && !ui.result().offset && !ui.result().mask.empty());
    tap(400,350);tap(560,350); // Threshold screen has no run or reference actions.
    assert(!ui.running() && !ui.result().offset);
    ui.process({});assert(!ui.result().line && !ui.result().offset);
    ui.process(scene(25,8));
    const auto untrained=detect_alignment_edge(scene(),EdgeConfig{});
    assert(!untrained.line && cv::countNonZero(untrained.mask)==0);
    // A saved b-only configuration requires new Lab samples, preserving processing settings.
    const auto legacy=(directory/"legacy.json").string();
    std::ofstream(legacy)<<R"({"version":1,"low":127,"high":129,"blur":2,"close":1,"min_length_percent":15,"contrast":2})";
    EdgeConfig migrated;assert(load_edge_config(legacy,migrated) && !migrated.model && migrated.blur==2);
    bool needs_samples=false;try {save_edge_config(legacy,migrated);} catch(const std::exception &) {needs_samples=true;}
    assert(needs_samples);
    const auto canvas=ui.draw();assert(canvas.size()==cv::Size(640,480));
    if(const char *path=std::getenv("EDGE_PREVIEW_PATH")) cv::imwrite(path,canvas);
    tap(400,285); // AUTO freezes only the threshold preview.
    assert(!ui.running() && ui.preview_frozen());
    tap(265,150); // Beige side of the displayed edge.
    assert(ui.config().model && ui.preview_frozen());
    tap(60,150); // Background is always explicitly sampled.
    const auto selected=ui.draw();
    if(const char *path=std::getenv("EDGE_AUTO_PREVIEW_PATH")) cv::imwrite(path,selected);
    ui.process(background); // Selection remains attached to the displayed frame.
    assert(ui.preview_frozen());
    tap(400,285); // USE
    assert(!ui.preview_frozen() && ui.config().model);
    const int before_tolerance=ui.config().tolerance;
    ui.touch(606,130,true);ui.touch(606,130,true);ui.touch(606,130,false);
    assert(ui.config().tolerance==before_tolerance+1);
    tap(364,130);assert(ui.config().tolerance==before_tolerance);
    tap(570,130);tap(606,130);assert(ui.config().tolerance==100);
    tap(400,130);tap(364,130);assert(ui.config().tolerance==1);
    // Advanced filters are hidden until MORE; a single tap changes exactly one unit.
    const int before_blur=ui.config().blur;
    tap(550,285);tap(606,120);
    assert(ui.config().blur==before_blur+1);
    tap(400,419); // LOAD SAVED
    assert(ui.config().blur==config.blur && ui.config().tolerance==config.tolerance);
    tap(550,419); // DONE
    // A rejected selection is cancelable without changing settings.
    ui.process(background);tap(400,285);tap(160,150);
    assert(ui.preview_frozen());
    tap(550,285);assert(!ui.preview_frozen() && ui.config().tolerance==config.tolerance);
    cv::Mat full_lab(360,640,CV_8UC3,cv::Scalar(190,128,128)),full;
    full_lab.colRange(320,640).setTo(cv::Scalar(220,138,128));
    cv::cvtColor(full_lab,full,cv::COLOR_Lab2BGR);
    ui.process(full);tap(400,285);tap(265,150);
    assert(ui.preview_frozen() && ui.config().tolerance==config.tolerance);
    tap(60,150);
    const auto guided_canvas=ui.draw();
    if(const char *path=std::getenv("EDGE_GUIDED_PREVIEW_PATH")) cv::imwrite(path,guided_canvas);
    tap(400,285);
    assert(!ui.preview_frozen() && ui.config().model && ui.config().model->target[0]>ui.config().model->background[0]);
    tap(400,419); // Save the complete model for the independent run mode.
    EdgeConfig saved;assert(load_edge_config(path,saved) && saved.model);
    const auto full_result=detect_alignment_edge(full,saved);
    assert(full_result.line && std::abs(full_result.line->point.x-320)<3);
    save_edge_config(path,config); // Original scene for the remaining geometry checks.
    ui.process(background);assert(!ui.result().line);
    assert(tap(570,25));
    // Independent run mode loads the same saved thresholds and has no tuning controls.
    EdgeAlignmentUi alignment(path,true);
    alignment.process(scene(25,8));
    assert(alignment.running() && alignment.result().line && alignment.result().angle);
    assert(std::abs(*alignment.result().offset-25)<3 && std::abs(*alignment.result().angle-8)<2);
    const auto runtime_canvas=alignment.draw();
    if(const char *path=std::getenv("ALIGN_PREVIEW_PATH")) cv::imwrite(path,runtime_canvas);
    const int runtime_tolerance=alignment.config().tolerance;
    alignment.touch(606,130,true);alignment.touch(606,130,false);
    assert(alignment.running() && alignment.config().tolerance==runtime_tolerance && !alignment.preview_frozen());
    alignment.process({});assert(!alignment.result().line && !alignment.result().offset);
    assert(alignment.touch(570,25,true));
    std::filesystem::remove_all(directory);
    std::cout<<"threshold-only UI, independent ALIGN, image measurements, ambiguity, loss and telemetry checks passed\n";
}
