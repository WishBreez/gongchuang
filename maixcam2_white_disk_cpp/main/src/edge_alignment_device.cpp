#include "edge_alignment.hpp"
#include "usb_capture.hpp"
#include "telemetry_protocol.hpp"
#include "telemetry_serial.hpp"
#include "maix_basic.hpp"
#include "maix_display.hpp"
#include "maix_image_cv.hpp"
#include "maix_key.hpp"
#include "maix_touchscreen.hpp"
#include <iostream>
#include <memory>
#include <stdexcept>
#include <opencv2/imgproc.hpp>

int run_edge_alignment(const std::string &camera,const std::string &config_path,
                       const std::string &serial_port,int baud,bool no_key,bool running) {
    cv::setNumThreads(1);
    EdgeAlignmentUi ui(config_path,running);
    std::unique_ptr<maix::peripheral::key::Key> key;
    if(!no_key) key.reset(new maix::peripheral::key::Key([](int id,int state) {
        using namespace maix::peripheral::key;
        if(id==KEY_OK && state==KEY_LONG_PRESSED) maix::app::set_exit_flag(true);
    }));
    maix::display::Display display;
    maix::touchscreen::TouchScreen touch;
    UsbCapture capture(camera,1280,720,30);
    std::unique_ptr<TelemetrySerial> serial;
    if(running && !serial_port.empty()) serial.reset(new TelemetrySerial(serial_port,baud));
    uint64_t sequence=0,frames=0;
    std::cout<<(running?"ALIGN mode=06 image-center normal distance + line angle":"EDGE threshold tuning")<<std::endl;
    try {
        while(!maix::app::need_exit()) {
            int x=0,y=0;bool pressed=false;
            if(touch.read(x,y,pressed)==maix::err::ERR_NONE &&
               ui.touch(x*640/display.width(),y*480/display.height(),pressed)) break;
            CapturePacket packet;
            if(capture.latest(sequence,packet,100)) {sequence=packet.sequence;ui.process(packet.bgr);++frames;}
            else {
                ui.process({}); // No image means no correction; never resend a stale line.
                if(!capture.error().empty()) throw std::runtime_error(capture.error());
            }
            if(serial) serial->send(encode_edge_telemetry(ui.preview_frozen()?EdgeResult{}:ui.result(),ui.running()));
            auto canvas=ui.draw();cv::resize(canvas,canvas,{display.width(),display.height()});
            std::unique_ptr<maix::image::Image> image(maix::image::cv2image(canvas,true,false));
            if(image) display.show(*image);
            if(frames && frames%60==0) {
                std::cout<<"EDGE frame="<<sequence<<" candidates="<<ui.result().lines.size()
                         <<" seen="<<bool(ui.result().line)<<" correction="
                         <<(ui.running() && bool(ui.result().offset) && bool(ui.result().angle))<<std::endl;
            }
        }
    } catch(...) {if(serial) serial->send(encode_edge_telemetry({},false));throw;}
    if(serial) serial->send(encode_edge_telemetry({},false));
    return 0;
}
