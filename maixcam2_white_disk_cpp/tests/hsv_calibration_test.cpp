#include "hsv_calibration.hpp"
#include <cassert>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <unistd.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

int main(int argc,char **argv) {
    cv::setNumThreads(1);
    const auto directory=std::filesystem::temp_directory_path()/
        ("hsv-calibration-test-"+std::to_string(getpid()));
    std::filesystem::create_directories(directory);
    const auto path=(directory/"colors.json").string();
    MaterialHsvConfig config;
    assert(!load_material_hsv(path,config));
    assert(config.colors[0].contains({179,200,200}));
    assert(config.colors[0].contains({0,100,55}));
    assert(!config.colors[0].contains({90,200,200}));
    save_material_hsv(path,config);
    config.colors[0]={0,1,0,1,0,1};
    assert(load_material_hsv(path,config));
    assert(config.colors[0].h_low==165 && config.colors[0].h_high==23);
    auto invalid=config;invalid.colors[1].s_low=256;
    bool rejected=false;
    try {save_material_hsv(path,invalid);} catch(const std::exception &) {rejected=true;}
    assert(rejected);
    MaterialHsvConfig still_saved;
    assert(load_material_hsv(path,still_saved));
    assert(still_saved.colors[1].s_low==45);

    cv::Mat roi(98,85,CV_8UC3,cv::Scalar(230,230,230));
    cv::circle(roi,{42,49},25,{20,20,210},cv::FILLED);
    MaterialPreview preview;
    auto result=classify_material_roi(roi,150,3,config,&preview,0);
    assert(result.color=="red" && result.confidence>=.6f);
    assert(cv::countNonZero(preview.mask)>1000);
    cv::Mat camera_color(98,85,CV_8UC3,cv::Scalar(225,230,235));
    cv::circle(camera_color,{42,49},25,{20,20,210},cv::FILLED);
    MaterialPreview raw_preview;
    classify_material_roi(camera_color,150,3,config,&raw_preview,0);
    assert(cv::norm(raw_preview.corrected,camera_color,cv::NORM_INF)==0);
    const auto quick_raw=preview_material_color(camera_color,config,0);
    assert(cv::norm(quick_raw.corrected,camera_color,cv::NORM_INF)==0);
    config.colors[0]={100,110,100,255,55,255};
    result=classify_material_roi(roi,150,3,config,&preview,0);
    assert(result.color=="unknown" && cv::countNonZero(preview.mask)==0);

    auto colored_roi=[&](int h,int s,int v) {
        cv::Mat pixel(1,1,CV_8UC3,cv::Scalar(h,s,v)),bgr;
        cv::cvtColor(pixel,bgr,cv::COLOR_HSV2BGR);
        auto p=bgr.at<cv::Vec3b>(0,0);
        cv::Mat sample(roi.size(),CV_8UC3,cv::Scalar(230,230,230));
        cv::circle(sample,{42,49},25,{double(p[0]),double(p[1]),double(p[2])},cv::FILLED);
        return sample;
    };
    config=MaterialHsvConfig{};
    const std::array<const char *,6> names{{"red","yellow","blue","green","black","light_blue"}};
    const std::array<cv::Vec3i,6> samples{{{0,220,200},{30,120,200},{110,220,200},
                                        {60,180,200},{0,0,30},{110,120,200}}};
    for(size_t i=0;i<samples.size();++i) {
        const auto &p=samples[i];
        auto sample=colored_roi(p[0],p[1],p[2]);
        const auto detected=classify_material_roi(sample,150,3,config,&preview,int(i));
        assert(detected.color==names[i] && detected.confidence>.9f);
        assert(cv::countNonZero(preview.mask)>1000);
        const auto fast=preview_material_color(sample,config,int(i));
        assert(cv::norm(fast.corrected,sample,cv::NORM_INF)==0);
        assert(cv::norm(fast.mask,preview.mask,cv::NORM_INF)==0);
        assert(kMaterialColors[i].code==i+1 && std::string(kMaterialColors[i].name)==names[i]);
    }
    // Independent HSV hue settings must work even at the same saturation.
    config.colors[kBlue]={95,105,80,255,80,255};
    config.colors[kLightBlue]={110,125,80,255,80,255};
    assert(classify_material_roi(colored_roi(100,220,200),150,3,config).color=="blue");
    assert(classify_material_roi(colored_roi(120,220,200),150,3,config).color=="light_blue");
    save_material_hsv(path,config);
    MaterialHsvConfig reloaded;
    bool migrated=true;
    assert(load_material_hsv(path,reloaded,&migrated) && !migrated);
    assert(reloaded.colors[kBlue].h_low==95 && reloaded.colors[kLightBlue].h_low==110);
    config.colors[kLightBlue]=config.colors[kBlue];
    assert(classify_material_roi(colored_roi(100,220,200),150,3,config,&preview,kBlue).color=="unknown");
    assert(cv::countNonZero(preview.mask)>1000); // Inclusive mask; an exact coverage tie is unknown.
    const auto overlapping_preview=preview_material_color(colored_roi(100,220,200),config,kBlue);
    assert(overlapping_preview.conflict_colors&(1u<<kLightBlue));
    assert(cv::countNonZero(overlapping_preview.mask)>1000);
    // Compare overlapping ranges on one common object, in both directions.
    config.colors[kBlue]={95,115,80,255,80,255};
    config.colors[kLightBlue]={105,125,80,255,80,255};
    for(bool blue_wins:{true,false}) {
        cv::Mat mixed(roi.size(),CV_8UC3,cv::Scalar(0,0,230)),mixed_bgr;
        for(int y=0;y<mixed.rows;++y) for(int x=0;x<mixed.cols;++x)
            if((x-42)*(x-42)+(y-49)*(y-49)<=25*25)
                mixed.at<cv::Vec3b>(y,x)={uchar(x<38?(blue_wins?100:120):x>59?(blue_wins?120:100):110),220,200};
        cv::cvtColor(mixed,mixed_bgr,cv::COLOR_HSV2BGR);
        const auto majority=classify_material_roi(mixed_bgr,150,3,config);
        assert(majority.color==(blue_wins?"blue":"light_blue") && majority.confidence>.8f);
    }
    assert(classify_material_roi(colored_roi(110,220,200),150,3,config).color=="unknown");
    config=MaterialHsvConfig{};
    save_material_hsv(path,config);

    HsvCalibrationUi ui(path);
    auto tap=[&](int x,int y) {bool exit=ui.touch(x,y,true);ui.touch(x,y,false);return exit;};
    tap(550,285); // MANUAL opens fine adjustment.
    tap(400,174); // H low -> 0
    ui.touch(400,262,true); // H high -> 0, then drag to max
    ui.touch(570,262,true);ui.touch(570,262,false);
    assert(ui.config().colors[0].h_low==0 && ui.config().colors[0].h_high==179);
    tap(480,88); // S tab
    tap(570,174); // S low raises S high too.
    assert(ui.config().colors[0].s_low==255 && ui.config().colors[0].s_high==255);
    tap(400,262); // S high lowers S low too.
    assert(ui.config().colors[0].s_low==0 && ui.config().colors[0].s_high==0);
    tap(400,330);tap(450,214);tap(450,330); // MORE, reset selected color, DONE.
    assert(ui.config().colors[0].s_low==100);
    tap(380,88);tap(400,174);tap(400,430); // H tab, save changed H low.
    assert(load_material_hsv(path,config) && config.colors[0].h_low==0);
    tap(400,330);tap(450,214);tap(450,145);tap(450,330); // MORE, reset, load, DONE.
    assert(ui.config().colors[0].h_low==0);
    // Selecting and editing either blue color must leave the other intact.
    tap(310,25); // 3 BLUE
    tap(500,174);
    const int blue_low=ui.config().colors[kBlue].h_low;
    assert(ui.config().colors[kLightBlue].h_low==85);
    tap(565,25); // 6 L.BLUE
    tap(570,174);
    const int light_low=ui.config().colors[kLightBlue].h_low;
    assert(ui.config().colors[kBlue].h_low==blue_low && blue_low!=light_low);
    tap(400,430); // Save both independent settings.
    assert(load_material_hsv(path,config));
    assert(config.colors[kBlue].h_low==blue_low && config.colors[kLightBlue].h_low==light_low);
    tap(400,330);tap(450,214);tap(450,330); // Reset only light blue for the preview.
    assert(ui.config().colors[kBlue].h_low==blue_low);
    // Fine adjustment changes one unit per press, ignores a held finger, and clamps endpoints.
    const int initial_low=ui.config().colors[kLightBlue].h_low;
    ui.touch(606,174,true);ui.touch(606,174,true);ui.touch(606,174,false);
    assert(ui.config().colors[kLightBlue].h_low==initial_low+1);
    tap(364,174);assert(ui.config().colors[kLightBlue].h_low==initial_low);
    tap(400,174);tap(364,174);assert(ui.config().colors[kLightBlue].h_low==0);
    tap(570,174);tap(606,174);assert(ui.config().colors[kLightBlue].h_low==179);
    tap(400,330);tap(450,214);tap(450,330);
    assert(tap(570,430));

    // Malformed loads cannot partially replace the current in-memory config.
    std::ofstream(path)<<"{\"version\":1,\"red\":[0,179,0,255,0,255]}";
    const auto before=config;
    rejected=false;
    try {load_material_hsv(path,config);} catch(const std::exception &) {rejected=true;}
    assert(rejected && config.colors[0].s_low==before.colors[0].s_low);

    // Existing four-group files preserve red/yellow/green and split their blue family.
    const std::string legacy=R"({"version":1,"red":[165,23,110,250,60,250],
        "yellow":[16,39,50,250,60,250],"green":[44,93,70,250,50,250],
        "blue_family":[90,120,90,240,40,245]})";
    std::ofstream(path)<<legacy;
    assert(load_material_hsv(path,config,&migrated) && migrated);
    assert(config.colors[kRed].s_low==110 && config.colors[kGreen].h_low==44);
    assert(config.colors[kBlue].h_low==90 && config.colors[kLightBlue].v_high==245);
    assert(config.colors[kBlue].s_low==171 && config.colors[kLightBlue].s_high==170);
    assert(config.colors[kBlack].v_high==60);
    save_material_hsv(path,config);
    assert(load_material_hsv(path,config,&migrated) && !migrated);

    // SMART freezes the exact displayed frame before point selection and review.
    config.colors[kLightBlue].h_low=120;config.colors[kLightBlue].h_high=125;
    save_material_hsv(path,config);
    HsvCalibrationUi direct(path);
    auto direct_tap=[&](int x,int y) {bool exit=direct.touch(x,y,true);direct.touch(x,y,false);return exit;};
    direct_tap(400,285);assert(!direct.preview_frozen()); // No frame yet.
    cv::Mat frame(720,1280,CV_8UC3,cv::Scalar(230,230,230));
    cv::circle(frame,{1100,550},85,{235,190,105},cv::FILLED);
    cv::circle(frame,{350,150},85,{210,60,20},cv::FILLED);
    direct_tap(565,25); // L.BLUE
    const auto canvas=direct.draw(frame);assert(canvas.size()==cv::Size(640,480));
    const auto original=direct.config().colors[kLightBlue];
    const auto before_blue=direct.config().colors[kBlue];
    direct_tap(276,195);assert(!direct.preview_frozen()); // Live tap requires SMART first.
    assert(direct.config().colors[kLightBlue].h_low==original.h_low);
    direct_tap(400,285);assert(direct.preview_frozen());
    const auto frozen_source=frame.clone();frame.setTo(cv::Scalar(20,20,20));
    cv::Mat changed(frame.size(),frame.type(),cv::Scalar(90,90,90));
    const auto paused=direct.draw(changed);
    assert(cv::norm(paused(cv::Rect(10,62,310,174)),canvas(cv::Rect(10,62,310,174)),cv::NORM_INF)==0);
    frozen_source.copyTo(frame);
    direct_tap(276,195); // Sample the frozen object even after new camera frames arrive.
    assert(direct.config().colors[kLightBlue].h_low==original.h_low);
    const auto selected=direct.draw(changed);
    assert(selected.at<cv::Vec3b>(400,276)[0]==255); // Proposed mask, not current saved bounds.
    assert(canvas.at<cv::Vec3b>(400,276)[0]==0);
    assert(cv::norm(selected(cv::Rect(10,62,310,174)),canvas(cv::Rect(10,62,310,174)),cv::NORM_INF)>0); // Outline overlay.
    if(const char *preview_path=std::getenv("HSV_AUTO_PREVIEW_PATH")) cv::imwrite(preview_path,selected);
    direct_tap(550,285); // CANCEL restores live view and preserves the current bounds.
    assert(!direct.preview_frozen() && direct.config().colors[kLightBlue].h_low==original.h_low);
    const auto live=direct.draw(changed);
    assert(cv::norm(live(cv::Rect(10,62,310,174)),canvas(cv::Rect(10,62,310,174)),cv::NORM_INF)>0);
    direct.draw(frame);direct_tap(400,285);direct_tap(276,195);
    direct_tap(400,285); // USE, then explicit SAVE.
    assert(!direct.preview_frozen() && direct.config().colors[kLightBlue].h_low!=original.h_low);
    assert(direct.config().colors[kBlue].h_low==before_blue.h_low);
    const auto accepted=direct.config().colors[kLightBlue];
    MaterialHsvConfig saved;
    load_material_hsv(path,saved);assert(saved.colors[kLightBlue].h_low==original.h_low);
    direct.draw(frame);direct_tap(400,285);direct_tap(50,180); // Invalid background click.
    direct_tap(400,285);assert(direct.preview_frozen()); // Invalid suggestion cannot be USEd.
    direct_tap(400,419);assert(direct.preview_frozen()); // Nor saved.
    assert(direct.config().colors[kLightBlue].h_low==accepted.h_low);
    direct_tap(550,285);direct_tap(400,419);load_material_hsv(path,saved);
    assert(saved.colors[kLightBlue].h_low==accepted.h_low);
    assert(direct_tap(560,419));
    // Reproduce mutually blocking BLUE/L.BLUE settings: each can be sampled and
    // directly saved even while the other's old range covers the clicked object.
    config=MaterialHsvConfig{};
    config.colors[kBlue]=config.colors[kLightBlue]={85,125,50,255,35,255};
    save_material_hsv(path,config);
    HsvCalibrationUi mutual(path);
    auto mutual_tap=[&](int x,int y) {mutual.touch(x,y,true);mutual.touch(x,y,false);};
    mutual_tap(310,25);mutual.draw(frame);mutual_tap(400,285);mutual_tap(95,98);
    const auto overlap_canvas=mutual.draw(frame);
    assert(overlap_canvas.at<cv::Vec3b>(303,95)[0]==255); // Recommendation stays visible.
    if(const char *p=std::getenv("HSV_OVERLAP_PREVIEW_PATH")) cv::imwrite(p,overlap_canvas);
    mutual_tap(400,419);assert(!mutual.preview_frozen()); // APPLY+SAVE.
    load_material_hsv(path,saved);
    assert(saved.colors[kBlue].s_low>200 && saved.colors[kLightBlue].s_low==50);
    // Runtime now selects L.BLUE where its coverage exceeds BLUE's.
    assert(classify_material_roi(colored_roi(110,120,200),150,3,saved).color=="light_blue");
    mutual_tap(565,25);mutual.draw(frame);mutual_tap(400,285);mutual_tap(276,195);mutual_tap(400,419);
    assert(!mutual.preview_frozen());load_material_hsv(path,saved);
    assert(saved.colors[kBlue].s_low>200 && saved.colors[kLightBlue].s_high<200);
    assert(classify_material_roi(colored_roi(114,231,210),150,3,saved).color=="blue");
    assert(classify_material_roi(colored_roi(100,140,235),150,3,saved).color=="light_blue");
    if(argc>1) cv::imwrite(argv[1],canvas);
    else if(const char *preview_path=std::getenv("HSV_PREVIEW_PATH")) cv::imwrite(preview_path,canvas);
    std::filesystem::remove_all(directory);
    std::cout<<"HSV independent SMART, overlap coverage voting, proposed mask, USE/CANCEL/APPLY+SAVE and persistence checks passed\n";
}
