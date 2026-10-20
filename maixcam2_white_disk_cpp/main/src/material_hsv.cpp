#include "material_hsv.hpp"
#include <algorithm>
#include <filesystem>
#include <stdexcept>
#include <opencv2/core/persistence.hpp>

namespace {
void validate(const MaterialHsvConfig &config) {
    for(const auto &b:config.colors)
        if(b.h_low<0 || b.h_low>179 || b.h_high<0 || b.h_high>179 ||
           b.s_low<0 || b.s_high>255 || b.s_low>b.s_high ||
           b.v_low<0 || b.v_high>255 || b.v_low>b.v_high)
            throw std::runtime_error("invalid material HSV bounds");
}
}
bool HsvBounds::contains(const cv::Vec3f &hsv) const {
    return (h_low<=h_high ? hsv[0]>=h_low && hsv[0]<=h_high :
                           hsv[0]>=h_low || hsv[0]<=h_high) &&
           hsv[1]>=s_low && hsv[1]<=s_high && hsv[2]>=v_low && hsv[2]<=v_high;
}
unsigned material_hsv_matches(const cv::Vec3f &hsv,const cv::Vec3f &bgr,const MaterialHsvConfig &config) {
    const float b=bgr[0],g=bgr[1],r=bgr[2];
    unsigned bits=0;
    for(size_t i=0;i<kMaterialColors.size();++i) {
        if(!config.colors[i].contains(hsv)) continue;
        if(i==kYellow && std::min(r,g)-b<12) continue;
        if(i==kGreen && g<b) continue;
        if((i==kBlue || i==kLightBlue) && b-g<1) continue;
        bits|=1u<<i;
    }
    return bits;
}
bool load_material_hsv(const std::string &path,MaterialHsvConfig &config,bool *migrated) {
    if(migrated) *migrated=false;
    if(!std::filesystem::exists(path)) {config=MaterialHsvConfig{};return false;}
    cv::FileStorage file(path,cv::FileStorage::READ);
    if(!file.isOpened() || !file["version"].isInt() ||
       (int(file["version"])!=1 && int(file["version"])!=2))
        throw std::runtime_error("invalid material HSV config version: "+path);
    MaterialHsvConfig next;
    const bool legacy=int(file["version"])==1;
    for(size_t i=0;i<kMaterialColors.size();++i) {
        if(legacy && (i==kBlack || i==kLightBlue)) continue;
        const char *name=legacy && i==kBlue?"blue_family":kMaterialColors[i].name;
        auto node=file[name];
        if(!node.isSeq() || node.size()!=6) throw std::runtime_error("invalid HSV color: "+std::string(name));
        std::array<int,6> values{};
        for(int j=0;j<6;++j) {
            if(!node[j].isInt()) throw std::runtime_error("HSV values must be integers");
            values[j]=int(node[j]);
        }
        next.colors[i]={values[0],values[1],values[2],values[3],values[4],values[5]};
    }
    // Validate the old family before splitting, without modifying the old file.
    validate(next);
    if(legacy) {
        const auto family=next.colors[kBlue];
        next.colors[kLightBlue]=family;
        if(family.s_low<family.s_high) {
            const int split=std::clamp(170,family.s_low,family.s_high-1);
            next.colors[kBlue].s_low=split+1;
            next.colors[kLightBlue].s_high=split;
        } else {
            // A single saturation value cannot be partitioned into two ranges.
            next.colors[kBlue].s_low=171;next.colors[kBlue].s_high=255;
            next.colors[kLightBlue].s_low=80;next.colors[kLightBlue].s_high=170;
        }
    }
    config=next;
    if(migrated) *migrated=legacy;
    return true;
}
void save_material_hsv(const std::string &path,const MaterialHsvConfig &config) {
    validate(config);
    const auto destination=std::filesystem::path(path);
    if(destination.has_parent_path()) std::filesystem::create_directories(destination.parent_path());
    const auto temporary=path+".tmp";
    try {
        cv::FileStorage file(temporary,cv::FileStorage::WRITE|cv::FileStorage::FORMAT_JSON);
        if(!file.isOpened()) throw std::runtime_error("cannot write HSV config");
        file<<"version"<<2;
        for(size_t i=0;i<kMaterialColors.size();++i) {
            const auto &b=config.colors[i];
            file<<kMaterialColors[i].name<<"["<<b.h_low<<b.h_high<<b.s_low<<b.s_high<<b.v_low<<b.v_high<<"]";
        }
        file.release();
        // Read back before replacing the previous working configuration.
        MaterialHsvConfig check;
        load_material_hsv(temporary,check);
        std::filesystem::rename(temporary,destination);
    } catch(...) {
        std::error_code error;
        std::filesystem::remove(temporary,error);
        throw;
    }
}
