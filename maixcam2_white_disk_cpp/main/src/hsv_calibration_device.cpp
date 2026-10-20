#include "hsv_calibration.hpp"
#include "usb_capture.hpp"
#include "maix_basic.hpp"
#include "maix_display.hpp"
#include "maix_image_cv.hpp"
#include "maix_key.hpp"
#include "maix_touchscreen.hpp"
#include <memory>
#include <stdexcept>
#include <chrono>
#include <iostream>
#include <opencv2/imgproc.hpp>

int run_hsv_calibration(const std::string &camera,const std::string &config_path,bool no_key) {
    cv::setNumThreads(1);
    HsvCalibrationUi ui(config_path);
    std::unique_ptr<maix::peripheral::key::Key> key;
    if(!no_key) key.reset(new maix::peripheral::key::Key([](int id,int state) {
        using namespace maix::peripheral::key;
        if(id==KEY_OK && state==KEY_LONG_PRESSED) maix::app::set_exit_flag(true);
    }));
    maix::display::Display display;
    maix::touchscreen::TouchScreen touch;
    UsbCapture capture(camera,1280,720,30);
    uint64_t sequence=0;
    cv::Mat frame;
    bool was_pressed=false;
    int last_x=0,last_y=0;
    auto profile_start=std::chrono::steady_clock::now();
    uint64_t shown=0,captured_before=0;
    double preview_ms=0,display_ms=0;
    while(!maix::app::need_exit()) {
        int x=0,y=0;bool pressed=false;
        bool changed=false;
        if(touch.read(x,y,pressed)==maix::err::ERR_NONE) {
            changed=pressed!=was_pressed || (pressed && (x!=last_x || y!=last_y));
            if(ui.touch(x*640/display.width(),y*480/display.height(),pressed)) break;
            was_pressed=pressed;last_x=x;last_y=y;
        }
        CapturePacket packet;
        const bool fresh=capture.latest(sequence,packet,30);
        if(fresh) {
            sequence=packet.sequence;frame=packet.bgr;
        } else if(!capture.error().empty()) throw std::runtime_error(capture.error());
        if((!fresh && !changed) || (ui.preview_frozen() && !changed)) continue;
        const auto drawing=std::chrono::steady_clock::now();
        auto canvas=ui.draw(frame);
        const auto drawn=std::chrono::steady_clock::now();
        cv::resize(canvas,canvas,{display.width(),display.height()});
        std::unique_ptr<maix::image::Image> image(maix::image::cv2image(canvas,true,false));
        if(image) display.show(*image);
        const auto displayed=std::chrono::steady_clock::now();
        preview_ms+=std::chrono::duration<double,std::milli>(drawn-drawing).count();
        display_ms+=std::chrono::duration<double,std::milli>(displayed-drawn).count();++shown;
        const double elapsed=std::chrono::duration<double>(displayed-profile_start).count();
        if(elapsed>=2) {
            const auto captured=capture.stats().frames;
            std::cout<<"HSV capture_fps="<<(captured-captured_before)/elapsed
                     <<" preview_ms="<<preview_ms/shown<<" display_ms="<<display_ms/shown<<std::endl;
            captured_before=captured;profile_start=displayed;shown=0;preview_ms=0;display_ms=0;
        }
    }
    return 0;
}
