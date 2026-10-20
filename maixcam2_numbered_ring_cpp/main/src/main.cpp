#include "usb_capture.hpp"
#include "ring_locator.hpp"
#include "stacking_locator.hpp"
#include "telemetry_protocol.hpp"
#include "telemetry_serial.hpp"

#include <array>
#include <algorithm>
#include <chrono>
#include <csignal>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include "maix_basic.hpp"
#include "maix_display.hpp"
#include "maix_image_cv.hpp"
#include "maix_nn_yolov8.hpp"
#include "maix_key.hpp"

namespace {
using Clock=std::chrono::steady_clock;
double ms(Clock::time_point a,Clock::time_point b) {
    return std::chrono::duration<double,std::milli>(b-a).count();
}
struct Options {
    std::string camera="/dev/video0";
    std::string model="/root/models/model_9238.mud";
    std::string trace;
    std::string save_frames;
    std::string replay_dir;
    std::string serial_port;
    int serial_baud=115200;
    int roi_workers=1;
    int display_interval=3;
    int yolo_interval=2;
    int save_limit=120;
    bool no_display=false;
    bool stacking=false;
};
Options parse(int argc,char **argv) {
    Options o;
    for (int i=1;i<argc;++i) {
        std::string arg=argv[i];
        if (arg=="--help") {
            std::cout<<"--camera /dev/video0 --model FILE --roi-workers 1|2 "
                        "--display-interval N --yolo-interval 1|2 --trace FILE --save-frames DIR "
                        "--save-limit N --replay-dir DIR --no-display "
                        "--serial-port DEVICE --serial-baud RATE "
                        "--stacking\n";
            std::exit(0);
        }
        if (arg=="--stacking") { o.stacking=true; continue; }
        if (arg=="--no-display") { o.no_display=true; continue; }
        if (i+1>=argc) throw std::runtime_error("missing value for "+arg);
        std::string value=argv[++i];
        if (arg=="--camera") o.camera=value;
        else if (arg=="--model") o.model=value;
        else if (arg=="--roi-workers") o.roi_workers=std::stoi(value);
        else if (arg=="--display-interval") o.display_interval=std::stoi(value);
        else if (arg=="--yolo-interval") o.yolo_interval=std::stoi(value);
        else if (arg=="--trace") o.trace=value;
        else if (arg=="--save-frames") o.save_frames=value;
        else if (arg=="--replay-dir") o.replay_dir=value;
        else if (arg=="--serial-port") o.serial_port=value;
        else if (arg=="--serial-baud") o.serial_baud=std::stoi(value);
        else if (arg=="--save-limit") o.save_limit=std::stoi(value);
        else throw std::runtime_error("unknown option "+arg);
    }
    if (o.roi_workers!=1 && o.roi_workers!=2) throw std::runtime_error("roi workers must be 1 or 2");
    if (o.yolo_interval<1 || o.yolo_interval>2) throw std::runtime_error("yolo interval must be 1 or 2");
    if (o.display_interval<1 || o.save_limit<0) throw std::runtime_error("invalid interval/limit");
    return o;
}
void draw(cv::Mat &frame,const LocateResult &result,double fps,bool stacking=false,
          const std::vector<uint8_t> &telemetry_frame={}) {
    static const std::array<cv::Scalar,3> colors{{{0,170,0},{0,0,220},{180,0,180}}};
    const cv::Point target(kTargetX,kTargetY);
    const auto point=result.recognition_point();
    if (result.confirmed() || result.yolo_fallback()) {
        const cv::Point2f left=result.confirmed()?result.rings[result.numbered[0]].center:result.rings[0].center;
        const cv::Point2f right=result.confirmed()?result.rings[result.numbered[2]].center:result.rings[1].center;
        cv::line(frame,left,right,{0,140,255},2);
    }
    for (const auto &ring:result.rings) {
        int label=-1;
        for (int i=0;i<3;++i)
            if (result.numbered[i]>=0 && &ring==&result.rings[result.numbered[i]]) label=i;
        if (result.yolo_fallback()) label=&ring==&result.rings[0]?0:2;
        cv::Scalar color=label>=0?colors[label]:cv::Scalar(255,120,0);
        if (stacking && ring.model.num_rings==0) cv::rectangle(frame,ring.box.box,color,2);
        else if (ring.display_ellipse) cv::ellipse(frame,*ring.display_ellipse,color,3);
        else if (ring.model.outline) cv::ellipse(frame,*ring.model.outline,color,3);
        else cv::ellipse(frame,ring.model.ellipse,color,2);
        cv::drawMarker(frame,ring.center,color,cv::MARKER_CROSS,20,2);
        if (label>=0) cv::putText(frame,std::to_string(label+1),
            cv::Point(int(ring.center.x)+10,int(ring.center.y)-10),
            cv::FONT_HERSHEY_SIMPLEX,.7,color,2);
    }
    if (result.confirmed()) cv::drawMarker(frame,result.center(),colors[1],cv::MARKER_CROSS,28,2);
    if (result.yolo_fallback())
        cv::drawMarker(frame,result.center(),{255,180,0},cv::MARKER_CROSS,28,2);
    if (point) cv::line(frame,target,*point,{0,255,255},2);
    cv::drawMarker(frame,target,{0,0,0},cv::MARKER_CROSS,30,5);
    cv::drawMarker(frame,target,{255,255,0},cv::MARKER_CROSS,30,2);
    if (point) {
        cv::drawMarker(frame,*point,{0,0,0},cv::MARKER_CROSS,30,5);
        cv::drawMarker(frame,*point,{0,255,255},cv::MARKER_CROSS,30,2);
    }
    char line[96];
    std::snprintf(line,sizeof(line),"PROCESS FPS:%.1f",fps);
    cv::putText(frame,line,{10,23},cv::FONT_HERSHEY_SIMPLEX,.55,{255,255,0},2);
    std::snprintf(line,sizeof(line),"RINGS:%d",int(result.rings.size()));
    cv::putText(frame,line,{10,46},cv::FONT_HERSHEY_SIMPLEX,.55,{255,255,0},2);
    if(stacking) {
        if(telemetry_frame.empty()) std::snprintf(line,sizeof(line),"STACK UART:OFF");
        else std::snprintf(line,sizeof(line),"TX:%02X STATE:%02X CENTERS:%d/3",
                           unsigned(telemetry_frame[2]),unsigned(telemetry_frame[3]),
                           int(telemetry_frame[3]&0x7F));
        cv::putText(frame,line,{10,138},cv::FONT_HERSHEY_SIMPLEX,.55,{0,255,255},2);
    }
    if (result.has_center()) {
        auto center=result.center();
        std::snprintf(line,sizeof(line),result.yolo_fallback()?"2 YOLO:(%d,%d)":"2:(%d,%d)",center.x,center.y);
        cv::putText(frame,line,{10,69},cv::FONT_HERSHEY_SIMPLEX,.55,{255,255,0},2);
    }
    if (result.confirmed()) {
        std::snprintf(line,sizeof(line),"LINE:%.1f deg",result.line_angle_deg());
        cv::putText(frame,line,{10,92},cv::FONT_HERSHEY_SIMPLEX,.55,{255,255,0},2);
    }
    if (point) {
        std::snprintf(line,sizeof(line),"DX:%+d DY:%+d",point->x-kTargetX,point->y-kTargetY);
        cv::putText(frame,line,{10,115},cv::FONT_HERSHEY_SIMPLEX,.55,{0,255,255},2);
    }
}
struct Totals {
    double wait=0,convert=0,yolo=0,rings=0,post=0,display=0,age=0;
    double ring_work=0,preprocess=0,candidates=0;
    uint64_t yolo_calls=0,tracked=0;
    uint64_t skipped=0,raw_boxes=0,rois=0,valid=0,triplets=0,fallbacks=0,fits=0,recovery=0,attempts=0,holds=0;
    std::array<uint64_t,5> failures{};
    void add_failure(const std::string &s) {
        if (s=="roi_empty") ++failures[0];
        else if (s=="no_contours") ++failures[1];
        else if (s=="contour_filter") ++failures[2];
        else if (s=="axis_ratio") ++failures[3];
        else ++failures[4];
    }
};
}

int run(int argc,char **argv) {
    Options options=parse(argc,argv);
    std::unique_ptr<maix::peripheral::key::Key> key(
        new maix::peripheral::key::Key([](int id,int state) {
            using namespace maix::peripheral::key;
            if (id==KEY_OK && state==KEY_LONG_PRESSED)
                maix::app::set_exit_flag(true);
        }));
    cv::setNumThreads(1);
    std::unique_ptr<maix::nn::YOLOv8> detector;
    detector.reset(new maix::nn::YOLOv8("",false));
    maix::err::check_raise(detector->load(options.model),"load model failed");
    std::unique_ptr<UsbCapture> capture;
    if (options.replay_dir.empty()) capture.reset(new UsbCapture(options.camera,1280,720,30));
    std::unique_ptr<maix::display::Display> display;
    if (!options.no_display) display.reset(new maix::display::Display());
    RingLocator locator(options.roi_workers);
    StackingLocator stacking_locator;
    std::unique_ptr<TelemetrySerial> telemetry;
    if (!options.serial_port.empty()) {
        telemetry.reset(new TelemetrySerial(options.serial_port,options.serial_baud));
        std::cout<<"Telemetry mode="<<(options.stacking?"stacking_rings":"numbered_rings")
                 <<" port="<<options.serial_port
                 <<" baud="<<options.serial_baud<<std::endl;
    }
    std::ofstream trace;
    std::ofstream boxes_trace;
    if (!options.trace.empty()) {
        trace.open(options.trace);
        if (!trace) throw std::runtime_error("cannot open trace file");
        boxes_trace.open(options.trace+".boxes.csv");
        if (!boxes_trace) throw std::runtime_error("cannot open YOLO boxes trace file");
        trace<<"frame,sequence,raw_boxes,valid_rings,confirmed,center_source,center_x,center_y,"
                "point_x,point_y,dx,dy,"
                "left_x,left_y,middle_x,middle_y,right_x,right_y,line_angle_deg,"
                "left_outer,middle_outer,right_outer,"
                "wait_ms,age_ms,convert_ms,yolo_ms,ring_ms,post_ms,display_ms,skipped,detector_source,tracking_ms,refine_ms\n";
        boxes_trace<<"frame,index,x,y,w,h,score\n";
    }
    if (!options.save_frames.empty()) std::filesystem::create_directories(options.save_frames);
    uint64_t frame_count=0,last_sequence=0;
    int since_yolo=options.yolo_interval;
    auto fps_start=Clock::now();
    int fps_frames=0;
    double fps=0;
    Totals total;
    auto stack_perf_start=Clock::now();
    int stack_perf_frames=0;
    double stack_center_ms=0,stack_yolo_ms=0,stack_display_ms=0;
    uint64_t stack_yolo_centers=0;
    std::array<uint64_t,4> stack_tx_counts{};
    uint64_t stack_tx_confirmed=0;
    CaptureStats capture_prior;
    int last_diag_rings=-1,last_diag_outer=-1;
    std::string last_diag_confirmation;
    bool last_diag_confirmed=false,last_diag_fallback=false;
    auto last_diag_time=Clock::now()-std::chrono::seconds(2);
    while (!maix::app::need_exit()) {
        CapturePacket packet;
        if (capture) {
            if (!capture->latest(last_sequence,packet)) continue;
        } else {
            char name[96];
            std::snprintf(name,sizeof(name),"/frame_%06llu.png",
                          static_cast<unsigned long long>(frame_count+1));
            packet.bgr=cv::imread(options.replay_dir+name,cv::IMREAD_COLOR);
            if (packet.bgr.empty()) break;
            packet.sequence=frame_count+1;
            packet.captured_at=Clock::now();
        }
        last_sequence=packet.sequence;
        if (packet.bgr.cols!=1280 || packet.bgr.rows!=720)
            throw std::runtime_error("camera frame resolution changed");
        auto started=Clock::now();
        double age=ms(packet.captured_at,started);
        if (!options.save_frames.empty() && frame_count<static_cast<uint64_t>(options.save_limit)) {
            char name[96];
            std::snprintf(name,sizeof(name),"/frame_%06llu.png",static_cast<unsigned long long>(frame_count+1));
            cv::imwrite(options.save_frames+name,packet.bgr);
        }
        int raw_count=0;
        std::optional<LocateResult> tracked;
        const auto tracking_start=Clock::now();
        if(!options.stacking && since_yolo<options.yolo_interval-1)
            tracked=locator.track(packet.bgr);
        const double tracking_ms=ms(tracking_start,Clock::now());
        auto converted=Clock::now(),detected=converted;
        LocateResult result;
        if(tracked) {
            result=std::move(*tracked);
            ++since_yolo;
            ++total.tracked;
        } else {
            cv::Mat rgb;
            cv::cvtColor(packet.bgr,rgb,cv::COLOR_BGR2RGB);
            converted=Clock::now();
            std::unique_ptr<maix::image::Image> input(maix::image::cv2image(rgb,false,false));
            if (!input) throw std::runtime_error("image conversion failed");
            std::unique_ptr<maix::nn::Objects> objects(detector->detect(*input,.35f,.45f));
            if (!objects) throw std::runtime_error("YOLO detect failed");
            detected=Clock::now();
            ++total.yolo_calls;
            since_yolo=0;
            std::vector<Detection> all_boxes;
            for (const auto &obj:*objects) {
                ++raw_count;
                if (obj->w>0 && obj->h>0) {
                    all_boxes.push_back(make_detection(obj->x,obj->y,obj->w,obj->h,obj->score));
                    if (boxes_trace)
                        boxes_trace<<(frame_count+1)<<','<<raw_count<<','<<obj->x<<','<<obj->y
                                   <<','<<obj->w<<','<<obj->h<<','<<std::setprecision(9)<<obj->score<<'\n';
                }
            }
            auto boxes=distinct_boxes(std::move(all_boxes));
            result=options.stacking?stacking_locator.step(packet.bgr,boxes,raw_count):
                                     locator.step(packet.bgr,boxes,raw_count);
        }
        auto located=Clock::now();
        std::vector<uint8_t> telemetry_frame;
        if (telemetry) {
            telemetry_frame=encode_ring_telemetry(result,options.stacking?kModeStackingRings:kModeNumberedRings);
            telemetry->send(telemetry_frame);
            if(options.stacking) {
                ++stack_tx_counts.at(telemetry_frame[3]&0x7F);
                stack_tx_confirmed+=telemetry_frame[3]==0x83;
            }
        }
        bool render=display && frame_count%options.display_interval==0;
        auto posted=Clock::now();
        if (render) {
            // OpenCV overlays are drawn only after all measurements are complete.
            draw(packet.bgr,result,fps,options.stacking,telemetry_frame);
            if (options.stacking) {
                char state[96];
                if(result.confirmed()) std::snprintf(state,sizeof(state),"STACK YOLO:%d",int(result.rings.size()));
                else std::snprintf(state,sizeof(state),"STACK / %s",result.confirmation_reason=="missing_boxes"?"BOX MISSING":"CHECK GEOMETRY");
                cv::putText(packet.bgr,state,{850,23},cv::FONT_HERSHEY_SIMPLEX,.55,{0,255,255},2);
            }
            std::unique_ptr<maix::image::Image> output(maix::image::cv2image(packet.bgr,true,false));
            if (output) display->show(*output);
        }
        auto displayed=Clock::now();
        ++frame_count;
        ++fps_frames;
        if (ms(fps_start,displayed)>=1000) {
            fps=fps_frames*1000./ms(fps_start,displayed);
            fps_frames=0;
            fps_start=displayed;
        }
        const double convert_ms=std::max(0.,ms(started,converted)-tracking_ms);
        const double yolo_ms=ms(converted,detected);
        const double rings_ms=ms(detected,located)+tracking_ms;
        const double post_ms=ms(located,posted);
        const double display_ms=ms(posted,displayed);
        if(options.stacking) {
            ++stack_perf_frames;
            stack_center_ms+=rings_ms;stack_yolo_ms+=yolo_ms;stack_display_ms+=display_ms;
            stack_yolo_centers+=result.rings.size();
            const double seconds=ms(stack_perf_start,displayed)/1000.;
            if(seconds>=3) {
                std::cout<<std::fixed<<std::setprecision(1)
                         <<"STACK perf: process_fps="<<stack_perf_frames/seconds
                         <<" yolo_ms="<<stack_yolo_ms/stack_perf_frames
                         <<" center_ms="<<stack_center_ms/stack_perf_frames
                         <<" display_ms="<<stack_display_ms/stack_perf_frames
                         <<" yolo_centers_per_frame="<<double(stack_yolo_centers)/stack_perf_frames
                         <<" tx_centers_0_1_2_3="<<stack_tx_counts[0]<<'/'<<stack_tx_counts[1]
                         <<'/'<<stack_tx_counts[2]<<'/'<<stack_tx_counts[3]
                         <<" tx_confirmed="<<stack_tx_confirmed<<std::endl;
                stack_perf_start=displayed;stack_perf_frames=0;
                stack_center_ms=stack_yolo_ms=stack_display_ms=0;stack_yolo_centers=0;
                stack_tx_counts.fill(0);stack_tx_confirmed=0;
            }
        }
        total.wait+=packet.wait_ms;
        total.age+=age;
        total.convert+=convert_ms;
        total.yolo+=yolo_ms;
        total.rings+=rings_ms;
        total.post+=post_ms;
        total.display+=display_ms;
        total.ring_work+=result.ring_work_ms;
        total.preprocess+=result.preprocess_ms;
        total.candidates+=result.candidates_ms;
        total.skipped+=packet.skipped;
        total.raw_boxes+=raw_count;
        total.rois+=result.roi_attempts;
        total.valid+=result.rings.size();
        total.triplets+=result.confirmed();
        total.fallbacks+=result.yolo_fallback();
        total.fits+=result.ellipse_fits;
        total.recovery+=result.recovery_hits;
        total.attempts+=result.recovery_attempts;
        total.holds+=result.display_holds;
        for (const auto &s:result.roi_failures) total.add_failure(s);
        int outer_count=0;
        for (const auto &ring:result.rings) outer_count+=ring.model.outline.has_value();
        if ((int(result.rings.size())!=last_diag_rings || outer_count!=last_diag_outer ||
             result.confirmed()!=last_diag_confirmed ||
             result.yolo_fallback()!=last_diag_fallback ||
             (options.stacking && result.confirmation_reason!=last_diag_confirmation)) &&
            ms(last_diag_time,displayed)>=1000) {
            std::cout<<"ring diag frame="<<frame_count<<" raw_boxes="<<raw_count
                     <<" roi="<<result.roi_attempts<<" valid="<<result.rings.size()
                     <<" status="<<(result.confirmed()?"triplet":result.yolo_fallback()?"yolo_2_fallback":
                                    result.rings.empty()?"missing":"rings_only")
                     <<(options.stacking?" centers=yolo:":" outlines=outer:")<<(options.stacking?result.rings.size():outer_count)
                     <<(options.stacking?",other:":",inner:")
                     <<(options.stacking?size_t(0):result.rings.size()-outer_count)<<" held="<<result.display_holds
                     <<" recovery="<<result.recovery_hits<<'/'<<result.recovery_attempts
                     <<" fail=";
            if (result.roi_failures.empty()) std::cout<<"none";
            else for (size_t i=0;i<result.roi_failures.size();++i)
                std::cout<<(i?",":"")<<result.roi_failures[i];
            if(options.stacking) std::cout<<" confirm="<<result.confirmation_reason
                <<" yolo_centers="<<result.rings.size();
            std::cout<<'\n';
            last_diag_confirmation=result.confirmation_reason;
            last_diag_rings=int(result.rings.size());
            last_diag_outer=outer_count;
            last_diag_confirmed=result.confirmed();
            last_diag_fallback=result.yolo_fallback();
            last_diag_time=displayed;
        }
        if (trace) {
            auto cell=[&](int index,int axis)->std::string {
                if (index<0) return "";
                cv::Point2f p=result.rings[index].center;
                return std::to_string(int(std::nearbyint(axis==0?p.x:p.y)));
            };
            auto center=result.center();
            trace<<frame_count<<','<<packet.sequence<<','<<raw_count<<','<<result.rings.size()<<','
                 <<result.confirmed()<<','
                 <<(options.stacking && result.confirmed()?
                    (result.rings[result.numbered[1]].model.num_rings>0?"stack_arc":"stack_yolo"):
                    result.confirmed()?"trio":result.yolo_fallback()?"yolo":"none")<<',';
            if (result.has_center()) trace<<center.x<<','<<center.y;
            else trace<<',';
            auto point=result.recognition_point();
            if (point) trace<<','<<point->x<<','<<point->y<<','
                            <<point->x-kTargetX<<','<<point->y-kTargetY;
            else trace<<",,,,";
            for (int i=0;i<3;++i) trace<<','<<cell(result.numbered[i],0)<<','<<cell(result.numbered[i],1);
            trace<<',';
            if (result.confirmed()) trace<<result.line_angle_deg();
            for (int i=0;i<3;++i) {
                trace<<',';
                if (result.numbered[i]>=0) {
                    const auto &model=result.rings[result.numbered[i]].model;
                    if (model.outline) trace<<model.outline_radius;
                }
            }
            trace<<','<<packet.wait_ms<<','<<age<<','<<convert_ms<<','<<yolo_ms<<','
                 <<rings_ms<<','<<post_ms<<','<<display_ms<<','<<packet.skipped<<','
                 <<(result.local_tracking?"roi":"yolo")<<','<<tracking_ms<<','<<result.refine_ms<<'\n';
        }
        if (frame_count%100==0) {
            CaptureStats now=capture?capture->stats():CaptureStats{};
            auto count=std::max<uint64_t>(1,now.frames-capture_prior.frames);
            std::cout<<std::fixed<<std::setprecision(1)
                     <<"frame="<<frame_count<<" PROCESS FPS="<<fps
                     <<" stage ms: wait="<<total.wait/100<<" convert="<<total.convert/100
                     <<" yolo="<<total.yolo/100<<" rings="<<total.rings/100
                     <<" post="<<total.post/100<<" display="<<total.display/100<<'\n'
                     <<"capture/100: frames="<<count<<" dequeue_ms="
                     <<(now.dequeue_ms-capture_prior.dequeue_ms)/count<<" decode_ms="
                     <<(now.decode_ms-capture_prior.decode_ms)/count<<" age_ms="<<total.age/100
                     <<" skipped="<<total.skipped<<" decode_fail="
                     <<(now.decode_failures-capture_prior.decode_failures)<<'\n'
                     <<"rings/100: raw_boxes="<<total.raw_boxes<<" roi="<<total.rois
                     <<" valid="<<total.valid<<" triplet="<<total.triplets
                     <<" yolo_calls="<<total.yolo_calls<<" tracked="<<total.tracked
                     <<" yolo_2_fallback="<<total.fallbacks
                     <<" fits="<<total.fits<<" recovery="<<total.recovery<<'/'<<total.attempts
                     <<" holds="<<total.holds<<" work_ms="<<total.ring_work/100
                     <<" prep_ms="<<total.preprocess/100<<" candidates_ms="<<total.candidates/100<<'\n'
                     <<"ROI failures/100: roi_empty="<<total.failures[0]
                     <<" no_contours="<<total.failures[1]<<" contour_filter="<<total.failures[2]
                     <<" axis_ratio="<<total.failures[3]<<" ellipse_filter="<<total.failures[4]<<'\n';
            total=Totals{};
            capture_prior=now;
        }
    }
    return 0;
}

int main(int argc,char **argv) {
    using namespace maix;
    maix::sys::register_default_signal_handle();
    // Finish the current frame before destroying camera, display and model.
    const auto stop=[](int){maix::app::set_exit_flag(true);};
    std::signal(SIGINT,stop);
    std::signal(SIGTERM,stop);
    CATCH_EXCEPTION_RUN_RETURN(run,-1,argc,argv);
}
