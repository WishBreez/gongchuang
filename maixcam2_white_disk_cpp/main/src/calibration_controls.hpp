#pragma once
#include <algorithm>
#include <cmath>
#include <string>
#include <opencv2/imgproc.hpp>

namespace calibration_controls {
inline void text(cv::Mat &c,const std::string &s,int x,int y,double scale=.5) {
    cv::putText(c,s,{x,y},cv::FONT_HERSHEY_SIMPLEX,scale,{235,235,235},1,cv::LINE_AA);
}
inline void button(cv::Mat &c,cv::Rect box,const std::string &s,bool selected=false) {
    cv::rectangle(c,box,selected?cv::Scalar(125,85,25):cv::Scalar(75,58,40),cv::FILLED);
    const auto size=cv::getTextSize(s,cv::FONT_HERSHEY_SIMPLEX,.5,1,nullptr);
    text(c,s,box.x+(box.width-size.width)/2,box.y+(box.height+size.height)/2);
}
inline cv::Rect minus_box(int top) {return {340,top+30,48,48};}
inline cv::Rect plus_box(int top) {return {582,top+30,48,48};}
inline cv::Rect rail_box(int top) {return {394,top+30,182,48};}
inline int step_at(cv::Point p,int top) {
    return minus_box(top).contains(p)?-1:plus_box(top).contains(p)?1:0;
}
inline int dragged_value(int x,int maximum,int minimum=0) {
    return std::clamp(int(std::lround((x-400)*maximum/170.0)),minimum,maximum);
}
inline void parameter(cv::Mat &c,int top,const std::string &name,int value,int maximum) {
    text(c,name+": "+std::to_string(value),340,top+20,.56);
    button(c,minus_box(top),"-");button(c,plus_box(top),"+");
    const int x=400+int(std::lround(value*170.0/maximum)),y=top+54;
    cv::line(c,{400,y},{570,y},{90,83,74},6);
    cv::line(c,{400,y},{x,y},{80,200,255},6);
    cv::circle(c,{x,y},8,{80,200,255},cv::FILLED);
}
}
