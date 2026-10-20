#include "disk_locator.hpp"
#include "home_mode.hpp"
#include "hsv_calibration.hpp"
#include "telemetry_protocol.hpp"
#include "telemetry_serial.hpp"
#include "usb_capture.hpp"
#include <cerrno>
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/random.h>
#include <algorithm>
#include <limits>
#include <unistd.h>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include "maix_basic.hpp"
#include "maix_display.hpp"
#include "maix_image_cv.hpp"
#include "maix_key.hpp"

namespace {
using Clock=std::chrono::steady_clock;
struct Options {
    std::string camera="/dev/video0",replay_dir,save_dir,trace,start_stage="aligning";
    std::string serial_port;
    std::string material_hsv="material_hsv.json";
    std::string edge_config="edge_alignment.json";
    DiskSearchConfig disk_search;
    int display_interval=3,save_limit=30,serial_baud=115200;
    int material_control_fd=-1;
    bool no_display=false,no_key=false,home=false,hsv_calibrate=false,edge=false,edge_running=false;
};
Options parse(int argc,char **argv) {
    Options o;
    for(int i=1;i<argc;++i) {
        std::string arg=argv[i];
        if(arg=="--help") {
            std::cout<<"--home --hsv-calibrate --material-hsv FILE --edge-calibrate --edge-align --edge-config FILE --camera DEVICE --display-interval N --start-stage waiting|aligning|material "
                        "--disk-roi X,Y,W,H --radius-min PX --radius-max PX "
                        "--replay-dir DIR --save-dir DIR --save-limit N --trace CSV "
                        "--serial-port DEVICE --serial-baud RATE --material-control-fd FD --no-display --no-key\n";
            std::exit(0);
        }
        if(arg=="--home") {o.home=true;continue;}
        if(arg=="--hsv-calibrate") {o.hsv_calibrate=true;continue;}
        if(arg=="--edge-calibrate" || arg=="--edge-align") {o.edge=true;o.edge_running=arg=="--edge-align";continue;}
        if(arg=="--no-display") {o.no_display=true;continue;}
        if(arg=="--no-key") {o.no_key=true;continue;}
        if(i+1>=argc) throw std::runtime_error("missing value for "+arg);
        std::string value=argv[++i];
        if(arg=="--camera") o.camera=value;
        else if(arg=="--material-hsv") o.material_hsv=value;
        else if(arg=="--edge-config") o.edge_config=value;
        else if(arg=="--display-interval") o.display_interval=std::stoi(value);
        else if(arg=="--replay-dir") o.replay_dir=value;
        else if(arg=="--save-dir") o.save_dir=value;
        else if(arg=="--save-limit") o.save_limit=std::stoi(value);
        else if(arg=="--trace") o.trace=value;
        else if(arg=="--serial-port") o.serial_port=value;
        else if(arg=="--serial-baud") o.serial_baud=std::stoi(value);
        else if(arg=="--material-control-fd") o.material_control_fd=std::stoi(value);
        else if(arg=="--disk-roi") {
            int x,y,w,h;
            if(std::sscanf(value.c_str(),"%d,%d,%d,%d",&x,&y,&w,&h)!=4)
                throw std::runtime_error("--disk-roi requires X,Y,W,H");
            o.disk_search.roi={x,y,w,h};
        }
        else if(arg=="--radius-min") o.disk_search.min_radius=std::stof(value);
        else if(arg=="--radius-max") o.disk_search.max_radius=std::stof(value);
        else if(arg=="--start-stage") o.start_stage=value;
        else throw std::runtime_error("unknown option "+arg);
    }
    if(o.display_interval<1 || o.save_limit<0 ||
       (o.start_stage!="waiting" && o.start_stage!="aligning" && o.start_stage!="material") ||
       o.disk_search.roi.x<0 || o.disk_search.roi.y<0 ||
       o.disk_search.roi.br().x>1280 || o.disk_search.roi.br().y>720 ||
       o.disk_search.roi.width<=0 || o.disk_search.roi.height<=0 ||
       o.disk_search.min_radius<=0 || o.disk_search.max_radius<=o.disk_search.min_radius)
       throw std::runtime_error("invalid option value");
    return o;
}
std::string stage_name(DiskStationDetector::Stage stage) {
    if(stage==DiskStationDetector::Stage::Waiting) return "WAITING";
    if(stage==DiskStationDetector::Stage::Aligning) return "ALIGNING";
    return "MATERIAL";
}
void log_event(const DiskEvent &event) {
    switch(event.kind) {
    case DiskEvent::Kind::None: break;
    case DiskEvent::Kind::DiskFound:
        std::cout<<"disk center=("<<event.center.x<<','<<event.center.y<<")"
                 <<" dx="<<event.center.x-kTargetX<<" dy="<<event.center.y-kTargetY<<'\n';break;
    case DiskEvent::Kind::DiskMissing:
        std::cout<<"disk center=none\n";break;
    case DiskEvent::Kind::Materials:
        std::cout<<"materials";
        for(int i=0;i<3;++i) std::cout<<" "<<i+1<<'='<<event.materials[i].color
                                   <<"("<<event.materials[i].confidence<<")";
        std::cout<<std::endl;break;
    }
}
}

int run(int argc,char **argv) {
    Options options=parse(argc,argv);
    if(options.edge) {
        if(options.no_display || options.home || options.hsv_calibrate || !options.replay_dir.empty())
            throw std::runtime_error("edge mode requires camera, display and exclusive mode");
        return run_edge_alignment(options.camera,options.edge_config,options.serial_port,
                                  options.serial_baud,options.no_key,options.edge_running);
    }
    if(options.hsv_calibrate) {
        if(options.no_display || options.home || !options.replay_dir.empty())
            throw std::runtime_error("HSV calibration requires camera and display");
        return run_hsv_calibration(options.camera,options.material_hsv,options.no_key);
    }
    if(options.home) return run_home(options.camera,options.serial_port,options.serial_baud,
                                     options.display_interval,options.no_display,options.no_key,
                                     options.replay_dir,options.trace);
    cv::setNumThreads(1);
    if(options.material_control_fd>=0) {
        int flags=fcntl(options.material_control_fd,F_GETFL);
        if(flags<0 || fcntl(options.material_control_fd,F_SETFL,flags|O_NONBLOCK)<0)
            throw std::runtime_error("cannot configure material control channel");
    }
    std::unique_ptr<maix::peripheral::key::Key> key;
    if(!options.no_key) {
        key.reset(new maix::peripheral::key::Key([&](int id,int state) {
            using namespace maix::peripheral::key;
            if(id==KEY_OK && state==KEY_LONG_PRESSED) maix::app::set_exit_flag(true);
        }));
    }
    std::unique_ptr<UsbCapture> capture;
    if(options.replay_dir.empty()) capture.reset(new UsbCapture(options.camera,1280,720,30));
    std::unique_ptr<maix::display::Display> display;
    if(!options.no_display) display.reset(new maix::display::Display());
    DiskStationDetector detector(options.disk_search);
    if(options.start_stage=="material") {
        MaterialHsvConfig material_hsv;
        const bool custom_hsv=load_material_hsv(options.material_hsv,material_hsv);
        detector.set_material_hsv(material_hsv);
        std::cout<<"Material HSV: "<<(custom_hsv?options.material_hsv:"built-in defaults")<<std::endl;
    }
    std::unique_ptr<TelemetrySerial> telemetry;
    if(!options.serial_port.empty()) {
        telemetry.reset(new TelemetrySerial(options.serial_port,options.serial_baud));
        std::cout<<"Telemetry mode=white_disk port="<<options.serial_port
                 <<" baud="<<options.serial_baud<<std::endl;
    }
    if(options.start_stage=="aligning") detector.start_continuous_tracking();
    if(options.start_stage=="material") detector.enter_material_stage();
    if(!options.save_dir.empty()) std::filesystem::create_directories(options.save_dir);
    std::ofstream trace;
    if(!options.trace.empty()) {
        trace.open(options.trace);
        if(!trace) throw std::runtime_error("cannot open trace file");
        trace<<"frame,sequence,confirmed,center_x,center_y,radius,point_x,point_y,dx,dy,"
                "local,coarse_candidates,boundary_points,"
                "arc_deg,span_deg,rms_px,center_shift_px,radius_shift_px,missed_frames,"
                "coarse_ms,refine_ms,detect_ms,display_ms,age_ms,skipped\n";
    }
    uint64_t frame_count=0,last_sequence=0;
    int saved_frames=0,stage_frames=0;
    auto active_stage=detector.stage();
    auto fps_start=Clock::now();
    double fps=0,age_total=0,process_total=0,detect_total=0,display_total=0;
    int fps_frames=0;
    MaterialFrameInfo snapshot_info;
    if(getrandom(&snapshot_info.run_id,sizeof(snapshot_info.run_id),0)!=sizeof(snapshot_info.run_id) ||
       snapshot_info.run_id==0) throw std::runtime_error("cannot create material run ID");
    std::optional<Clock::time_point> sample_time,accepted_time;
    auto snapshot=[&](uint8_t kind) {
        snapshot_info.phase=detector.material_phase();
        snapshot_info.reference_ready=detector.material_reference_ready();
        snapshot_info.kind=kind;
        auto now=Clock::now();
        snapshot_info.sample_age_ms=sample_time?static_cast<uint16_t>(std::min<int64_t>(65534,
            std::max<int64_t>(0,std::chrono::duration_cast<std::chrono::milliseconds>(now-*sample_time).count()))):UINT16_MAX;
        snapshot_info.accepted_age_ms=accepted_time?static_cast<uint32_t>(std::min<int64_t>(UINT32_MAX-1,
            std::max<int64_t>(0,std::chrono::duration_cast<std::chrono::milliseconds>(now-*accepted_time).count()))):UINT32_MAX;
        return encode_material_telemetry(detector.reported_material_results(),detector.material_fresh(),
            detector.material_confirmation_count(),snapshot_info);
    };
    std::cout<<"USB frame: 1280x720 native MJPG, stage="<<stage_name(detector.stage())<<std::endl;
    while(!maix::app::need_exit()) {
        // Apply control on the recognition thread, between frames. Echo only
        // after the detector is frozen/resumed, so UART ACK has real meaning.
        if(options.material_control_fd>=0) {
            unsigned char command=0;
            ssize_t received;
            while((received=read(options.material_control_fd,&command,1))>0) {
                if(detector.stage()!=DiskStationDetector::Stage::Material ||
                   (command!=4 && command!=5))
                    throw std::runtime_error("invalid material control");
                detector.set_material_frozen(command==4);
                auto response=snapshot(command==4?1:2);
                response.insert(response.begin(),command);
                if(send(options.material_control_fd,response.data(),response.size(),MSG_NOSIGNAL)!=
                   static_cast<ssize_t>(response.size()))
                    throw std::runtime_error("material control acknowledgment failed");
            }
            if(received==0) break;
            if(errno!=EAGAIN && errno!=EWOULDBLOCK && errno!=EINTR)
                throw std::runtime_error("material control read failed");
        }
        CapturePacket packet;
        if(capture) {
            if(!capture->latest(last_sequence,packet)) {
                if(!capture->error().empty()) throw std::runtime_error(capture->error());
                continue;
            }
        } else {
            char name[64];
            std::snprintf(name,sizeof(name),"frame_%06llu.png",static_cast<unsigned long long>(frame_count+1));
            packet.bgr=cv::imread((std::filesystem::path(options.replay_dir)/name).string());
            if(packet.bgr.empty()) break;
            packet.sequence=frame_count+1;packet.captured_at=Clock::now();
        }
        last_sequence=packet.sequence;
        if(packet.bgr.cols!=1280 || packet.bgr.rows!=720)
            throw std::runtime_error("expected 1280x720 camera frame");
        auto started=Clock::now();
        double age_ms=std::chrono::duration<double,std::milli>(started-packet.captured_at).count();
        if(detector.stage()!=active_stage) {
            active_stage=detector.stage();
            stage_frames=0;fps_frames=0;fps=0;fps_start=Clock::now();
            age_total=process_total=detect_total=display_total=0;
        }
        if(detector.stage()==DiskStationDetector::Stage::Aligning &&
           !options.save_dir.empty() && saved_frames<options.save_limit) {
            char name[64];
            std::snprintf(name,sizeof(name),"frame_%06d.png",saved_frames+1);
            cv::imwrite((std::filesystem::path(options.save_dir)/name).string(),packet.bgr);
            ++saved_frames;
        }
        auto detector_started=Clock::now();
        DiskEvent event=detector.update(packet.bgr);
        if(detector.stage()==DiskStationDetector::Stage::Material && !detector.material_frozen()) {
            snapshot_info.image_sequence=static_cast<uint32_t>(packet.sequence);
            sample_time=packet.captured_at; // Decode completion, not sensor exposure.
            if(event.kind==DiskEvent::Kind::Materials) {
                snapshot_info.accepted_sequence=snapshot_info.image_sequence;
                accepted_time=Clock::now();
            }
        }
        auto detected=Clock::now();
        log_event(event);
        if(telemetry && detector.stage()==DiskStationDetector::Stage::Aligning)
            telemetry->send(encode_disk_telemetry(detector.recognition_point(),
                                                  detector.diagnostics().confirmed));
        else if(telemetry && detector.stage()==DiskStationDetector::Stage::Material) {
            telemetry->send(snapshot(0));
        }
        bool render=display && frame_count%options.display_interval==0;
        if(render) {
            detector.draw(packet.bgr);
            char line[96];
            std::snprintf(line,sizeof(line),"PROCESS FPS: %.1f",fps);
            cv::putText(packet.bgr,line,{10,26},cv::FONT_HERSHEY_SIMPLEX,.65,{255,255,0},2,cv::LINE_AA);
            cv::putText(packet.bgr,detector.material_frozen()?"MATERIAL FROZEN":stage_name(detector.stage()),{10,53},cv::FONT_HERSHEY_SIMPLEX,.65,{255,255,0},2,cv::LINE_AA);
            if(detector.stage()==DiskStationDetector::Stage::Aligning) {
                auto &d=detector.diagnostics();
                std::snprintf(line,sizeof(line),"%s ARC:%.0f SPAN:%.0f RMS:%.1f",
                              d.confirmed?"LOCKED":"SEARCHING",d.visible_arc_deg,
                              d.angular_span_deg,d.rms_residual);
                cv::putText(packet.bgr,line,{10,80},cv::FONT_HERSHEY_SIMPLEX,.65,{255,255,0},2,cv::LINE_AA);
                if(const auto point=detector.recognition_point())
                    std::snprintf(line,sizeof(line),"TARGET:(0,0) DX:%+d DY:%+d",
                                  point->x-kTargetX,point->y-kTargetY);
                else std::snprintf(line,sizeof(line),"TARGET:(0,0) DX:-- DY:--");
                cv::putText(packet.bgr,line,{10,107},cv::FONT_HERSHEY_SIMPLEX,.65,{0,255,255},2,cv::LINE_AA);
            }
            std::unique_ptr<maix::image::Image> image(maix::image::cv2image(packet.bgr,true,false));
            if(image) display->show(*image,maix::image::FIT_CONTAIN);
        }
        auto ended=Clock::now();
        double detect_ms=std::chrono::duration<double,std::milli>(detected-detector_started).count();
        double display_ms=std::chrono::duration<double,std::milli>(ended-detected).count();
        if(trace && detector.stage()==DiskStationDetector::Stage::Aligning) {
            const auto &d=detector.diagnostics();
            trace<<frame_count+1<<','<<packet.sequence<<','<<d.confirmed<<',';
            if(d.confirmed) trace<<d.center_x<<','<<d.center_y<<','<<d.radius;
            else trace<<",,";
            if(const auto point=detector.recognition_point())
                trace<<','<<point->x<<','<<point->y<<','
                     <<point->x-kTargetX<<','<<point->y-kTargetY;
            else trace<<",,,,";
            trace<<','<<d.local_track<<','<<d.coarse_candidates<<','<<d.boundary_points<<','
                 <<d.visible_arc_deg<<','<<d.angular_span_deg<<','<<d.rms_residual<<','<<d.center_shift<<','
                 <<d.radius_shift<<','<<d.missed_frames<<','<<d.coarse_ms<<','
                 <<d.refine_ms<<','<<detect_ms<<','<<display_ms<<','<<age_ms<<','
                 <<packet.skipped<<'\n';
        }
        ++frame_count;++stage_frames;++fps_frames;
        process_total+=std::chrono::duration<double,std::milli>(ended-started).count();
        detect_total+=detect_ms;display_total+=display_ms;age_total+=age_ms;
        double window=std::chrono::duration<double>(ended-fps_start).count();
        if(window>=1) {fps=fps_frames/window;fps_frames=0;fps_start=ended;}
        if(stage_frames%50==0) {
            std::cout<<"frame="<<frame_count<<" stage="<<stage_name(detector.stage())
                     <<" fps="<<fps<<" process_ms="<<process_total/50
                     <<" detect_ms="<<detect_total/50<<" display_ms="<<display_total/50
                     <<" age_ms="<<age_total/50;
            if(detector.stage()==DiskStationDetector::Stage::Aligning) {
                const auto &d=detector.diagnostics();
                std::cout<<" coarse_ms="<<d.coarse_ms<<" refine_ms="<<d.refine_ms
                         <<" candidates="<<d.coarse_candidates<<" points="<<d.boundary_points
                         <<" arc_deg="<<d.visible_arc_deg<<" span_deg="<<d.angular_span_deg
                         <<" rms_px="<<d.rms_residual
                         <<" confirmed="<<d.confirmed;
                if(const auto point=detector.recognition_point())
                    std::cout<<" dx="<<point->x-kTargetX<<" dy="<<point->y-kTargetY;
            }
            if(capture) {
                auto stats=capture->stats();
                std::cout<<" capture_reads="<<stats.frames<<" skipped="<<packet.skipped
                         <<" decode_failures="<<stats.decode_failures;
            }
            std::cout<<std::endl;
            process_total=age_total=detect_total=display_total=0;
        }
    }
    return 0;
}
int main(int argc,char **argv) {
    using namespace maix;
    maix::sys::register_default_signal_handle();
    // SIGTERM is used by the launcher when switching any disk/material/home mode.
    const auto stop=[](int){maix::app::set_exit_flag(true);};
    std::signal(SIGINT,stop);
    std::signal(SIGTERM,stop);
    CATCH_EXCEPTION_RUN_RETURN(run,-1,argc,argv);
}
