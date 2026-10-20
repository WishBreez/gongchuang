#include "home_locator.hpp"
#include "telemetry_protocol.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

void check(bool condition,const std::string &name) {
    if(!condition) throw std::runtime_error(name);
    std::cout<<"PASS "<<name<<'\n';
}
cv::Mat partial(int x=100,int y=100) {
    cv::Mat image(720,1280,CV_8UC3,cv::Scalar(185,182,180));
    cv::rectangle(image,{x,y},{1279,719},{160,70,45},-1);
    return image;
}
int main(int argc,char **argv) {
    cv::setNumThreads(1);
    std::cout<<std::unitbuf;
    HomeLocator locator;
    auto located=[&](const cv::Mat &image,cv::Point2f expected,const std::string &name,float tolerance=2) {
        const auto result=locator.detect(image);
        std::cout<<name<<" result="<<(result.point?*result.point:cv::Point2f(-1,-1))<<" ms="<<result.detect_ms<<'\n';
        check(result.point && cv::norm(*result.point-expected)<tolerance,name);
    };
    auto absent=[&](const cv::Mat &image,const std::string &name) {check(!locator.detect(image).point,name);};
    absent(cv::Mat(1,1280,CV_8UC3,cv::Scalar(185,182,180)),"one-row input has no floor corner");
    absent(cv::Mat(720,1,CV_8UC3,cv::Scalar(185,182,180)),"one-column input has no floor corner");
    located(partial(),{99.5f,99.5f},"partial blue area, no red lines");
    HomeLocator steady;
    cv::Point2f low(1e9f,1e9f),high(-1e9f,-1e9f);
    for(int i=0;i<40;++i) {
        const auto current=steady.detect(partial());
        check(bool(current.point),"steady current-frame detection");
        low.x=std::min(low.x,current.point->x);low.y=std::min(low.y,current.point->y);
        high.x=std::max(high.x,current.point->x);high.y=std::max(high.y,current.point->y);
    }
    check(cv::norm(high-low)<.3f,"coarse-grid phase does not shake the refined point");
    for(int d:{2,4,6,8,12,20,40}) located(partial(d,d),{d-.5f,d-.5f},"corner entering frame "+std::to_string(d));
    for(int visible:{36,40,48,64}) located(partial(1280-visible,720-visible),
        {1280-visible-.5f,720-visible-.5f},"small blue patch entering frame "+std::to_string(visible));
    for(double gain:{.45,.65,1.,1.25}) {
        cv::Mat image;partial().convertTo(image,-1,gain);
        located(image,{99.5f,99.5f},"brightness "+std::to_string(gain));
    }
    // Reflections desaturate blue; test actual current-image boundaries.
    for(double reflection:{.55,.60,.65}) {
        cv::Mat reflected=partial();
        cv::Scalar blue;
        const cv::Vec3f pigment(160,70,45),floor(185,182,180);
        for(int c=0;c<3;++c) blue[c]=cvRound(pigment[c]*(1-reflection)+floor[c]*reflection);
        cv::rectangle(reflected,{100,100},{1279,719},blue,-1);
        located(reflected,{99.5f,99.5f},"desaturated blue reflection "+std::to_string(reflection),3);
    }
    for(int angle:{-80,-40,0,40,80,120,160}) {
        cv::Mat source(720,1280,CV_8UC3,cv::Scalar(185,182,180));
        cv::rectangle(source,{480,260},{850,620},{160,70,45},-1);
        cv::line(source,{850,260},{850,620},{30,30,220},12);
        cv::line(source,{480,620},{850,620},{30,30,220},12);
        auto matrix=cv::getRotationMatrix2D({640,360},angle,1.);
        cv::Mat rotated;cv::warpAffine(source,rotated,matrix,source.size(),cv::INTER_LINEAR,cv::BORDER_CONSTANT,{185,182,180});
        cv::Point2f target(matrix.at<double>(0,0)*480+matrix.at<double>(0,1)*260+matrix.at<double>(0,2),
                           matrix.at<double>(1,0)*480+matrix.at<double>(1,1)*260+matrix.at<double>(1,2));
        located(rotated,target,"fixed floor corner at rotation "+std::to_string(angle),3);
    }
    cv::Mat image=partial();cv::GaussianBlur(image,image,{5,5},1.2);
    located(image,{99.5f,99.5f},"blur",3);
    image=partial();cv::rectangle(image,{150,150},{300,300},{20,20,20},-1);
    located(image,{99.5f,99.5f},"dark interior object");
    image=partial();cv::rectangle(image,{80,80},{135,135},{20,20,20},-1);
    absent(image,"corner occluded");
    absent(cv::Mat(720,1280,CV_8UC3,cv::Scalar(185,182,180)),"empty floor");
    absent(cv::Mat(720,1280,CV_8UC3,cv::Scalar(160,70,45)),"all blue, no boundary");
    image=partial(100,0);absent(image,"only one real boundary");
    image=partial(0,100);absent(image,"corner outside left edge");
    image=partial(-30,-30);absent(image,"corner outside frame");
    image=cv::Mat(720,1280,CV_8UC3,cv::Scalar(185,182,180));
    cv::circle(image,{640,360},160,{160,70,45},-1);absent(image,"blue circular material");
    for(int radius:{24,36,48,64}) {
        cv::Mat round_object(720,1280,CV_8UC3,cv::Scalar(185,182,180));
        cv::circle(round_object,{640,360},radius,{160,70,45},-1,cv::LINE_AA);
        absent(round_object,"small blue circular material "+std::to_string(radius));
    }
    image=cv::Mat(720,1280,CV_8UC3,cv::Scalar(185,182,180));
    cv::rectangle(image,{100,100},{500,500},{160,70,45},-1);absent(image,"unidentifiable four equivalent blue corners");
    const auto frame=encode_home_telemetry(cv::Point2f(231.2f,360.4f));
    check(frame.size()==14 && frame[2]==5 && frame[3]==0x81 && frame[4]==231 && frame[5]==0,"home valid frame");
    check(telemetry_crc16(frame.data()+2,10)==(frame[12]|frame[13]<<8),"home CRC");
    const auto missing=encode_home_telemetry({});
    check(missing.size()==14 && missing[3]==0 && missing[4]==0 && missing[5]==128,"home missing sentinel");
    located(partial(),{99.5f,99.5f},"reacquire without delay");
    absent(cv::Mat(720,1280,CV_8UC3,cv::Scalar(185,182,180)),"loss never retains previous point");
    for(int i=1;i<argc;++i) {
        const auto photo=cv::imread(argv[i]);
        check(!photo.empty(),"photo load");
        const auto result=locator.detect(photo);
        const cv::Point2f expected=i==1?cv::Point2f(231,359):cv::Point2f(913,521);
        located(photo,expected,"reference photo "+std::to_string(i),4);
        cv::Mat annotated=photo.clone();
        if(result.point) {cv::drawMarker(annotated,*result.point,{0,255,255},cv::MARKER_CROSS,48,3);
            for(size_t k=1;k<result.edges.size();++k) cv::line(annotated,*result.point,result.edges[k],{0,255,0},3);}
        cv::imwrite("/mnt/c/Users/breeze/Desktop/gongchuang/.maixpy/home_calibration/photo"+std::to_string(i)+"_result.jpg",annotated);
        // Crop away every red line and all distant blue corners.
        for(int margin:{8,16,32}) {
            const int width=400,height=300;
            const int left=i==1?int(expected.x)-margin:int(expected.x)-width+margin;
            const int top=int(expected.y)-margin;
            cv::Mat crop=photo(cv::Rect(left,top,width,height)).clone();
            located(crop,expected-cv::Point2f(left,top),"photo partial no red, margin "+std::to_string(margin),4);
            if(margin==8) {
                const auto local=locator.detect(crop);
                if(local.point) cv::drawMarker(crop,*local.point,{0,255,255},cv::MARKER_CROSS,20,1);
                cv::imwrite("/mnt/c/Users/breeze/Desktop/gongchuang/.maixpy/home_calibration/photo"+std::to_string(i)+"_partial.jpg",crop);
            }
        }

    }
    image=partial();std::vector<double> timings;
    for(int i=0;i<300;++i) timings.push_back(locator.detect(image).detect_ms);
    std::sort(timings.begin(),timings.end());
    std::cout<<"HOST CV benchmark 1280x720: median_ms="<<timings[150]<<" p95_ms="<<timings[285]<<" runs=300\n";
}
