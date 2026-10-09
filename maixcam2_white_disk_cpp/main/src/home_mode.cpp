#include "home_mode.hpp"
#include "home_locator.hpp"
#include "telemetry_serial.hpp"
#include "telemetry_protocol.hpp"
#include "usb_capture.hpp"
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include "maix_basic.hpp"
#include "maix_display.hpp"
#include "maix_image_cv.hpp"
#include "maix_key.hpp"

int run_home(const std::string &device,const std::string &port,int baud,
             int display_interval,bool no_display,bool no_key,
             const std::string &replay_dir,const std::string &trace_path) {
    using Clock=std::chrono::steady_clock;
    cv::setNumThreads(1);
    std::unique_ptr<maix::peripheral::key::Key> key;
    if(!no_key) key.reset(new maix::peripheral::key::Key([](int id,int state) {
        using namespace maix::peripheral::key;
        if(id==KEY_OK && state==KEY_LONG_PRESSED) maix::app::set_exit_flag(true);
    }));
    std::unique_ptr<UsbCapture> capture;
    if(replay_dir.empty()) capture.reset(new UsbCapture(device,1280,720,30));
    std::unique_ptr<maix::display::Display> display;
    if(!no_display) display.reset(new maix::display::Display());
    std::unique_ptr<TelemetrySerial> serial;
    if(!port.empty()) serial.reset(new TelemetrySerial(port,baud));
    std::ofstream trace;
    if(!trace_path.empty()) {
        trace.open(trace_path);
        if(!trace) throw std::runtime_error("cannot open home trace");
        trace<<"frame,sequence,valid,x,y,detect_ms,process_ms,age_ms,skipped\n";
    }
    HomeLocator locator;
    uint64_t sequence=0,frames=0;
    int window_frames=0;
    auto window_start=Clock::now();
    double fps=0,detect_total=0,process_total=0,age_total=0;
    std::cout<<"HOME current-frame corner, USB 1280x720 MJPG, UART mode=05 port="<<port<<std::endl;
    while(!maix::app::need_exit()) {
        CapturePacket packet;
        if(capture) {
            if(!capture->latest(sequence,packet)) {
                if(!capture->error().empty()) throw std::runtime_error(capture->error());
                // Keep the UART heartbeat fresh when the camera stops producing images.
                if(serial) serial->send(encode_home_telemetry({}));
                continue;
            }
        } else {
            char name[64];
            std::snprintf(name,sizeof(name),"frame_%06llu.png",static_cast<unsigned long long>(frames+1));
            packet.bgr=cv::imread((std::filesystem::path(replay_dir)/name).string());
            if(packet.bgr.empty()) break;
            packet.sequence=frames+1;packet.captured_at=Clock::now();
        }
        sequence=packet.sequence;
        if(packet.bgr.size()!=cv::Size(1280,720)) throw std::runtime_error("expected 1280x720 home camera frame");
        const auto start=Clock::now();
        const double age=std::chrono::duration<double,std::milli>(start-packet.captured_at).count();
        auto result=locator.detect(packet.bgr);
        if(serial) serial->send(encode_home_telemetry(result.point));
        if(display && frames%display_interval==0) {
            if(result.point) {
                const auto p=*result.point;
                cv::drawMarker(packet.bgr,p,{0,255,255},cv::MARKER_CROSS,28,2);
                for(size_t i=1;i<result.edges.size();++i) cv::line(packet.bgr,p,result.edges[i],{0,255,0},2);
            }
            char line[128];
            std::snprintf(line,sizeof(line),"HOME %s  FPS:%.1f CV:%.2fms",result.point?"FOUND":"SEARCHING",fps,result.detect_ms);
            cv::putText(packet.bgr,line,{10,30},cv::FONT_HERSHEY_SIMPLEX,.65,{0,255,255},2);
            if(result.point) std::snprintf(line,sizeof(line),"X:%d Y:%d DX:%+d DY:%+d",cvRound(result.point->x),cvRound(result.point->y),
                                          cvRound(result.point->x)-640,cvRound(result.point->y)-360);
            else std::snprintf(line,sizeof(line),"X:-- Y:--");
            cv::putText(packet.bgr,line,{10,60},cv::FONT_HERSHEY_SIMPLEX,.65,{0,255,255},2);
            std::unique_ptr<maix::image::Image> image(maix::image::cv2image(packet.bgr,true,false));
            if(image) display->show(*image,maix::image::FIT_CONTAIN);
        }
        const auto end=Clock::now();
        const double process_ms=std::chrono::duration<double,std::milli>(end-start).count();
        ++frames;++window_frames;
        detect_total+=result.detect_ms;process_total+=process_ms;age_total+=age;
        if(trace) trace<<frames<<','<<sequence<<','<<bool(result.point)<<','
                       <<(result.point?result.point->x:-1)<<','<<(result.point?result.point->y:-1)<<','
                       <<result.detect_ms<<','<<process_ms<<','<<age<<','<<packet.skipped<<'\n';
        const double elapsed=std::chrono::duration<double>(end-window_start).count();
        if(elapsed>=3) {
            fps=window_frames/elapsed;
            std::cout<<"HOME perf process_fps="<<fps<<" cv_ms="<<detect_total/window_frames
                     <<" process_ms="<<process_total/window_frames<<" age_ms="<<age_total/window_frames
                     <<" valid="<<bool(result.point)<<" skipped="<<packet.skipped;
            if(capture) {auto stats=capture->stats();std::cout<<" decode_failures="<<stats.decode_failures;}
            std::cout<<std::endl;
            window_start=end;window_frames=0;detect_total=process_total=age_total=0;
        }
    }
    return 0;
}
