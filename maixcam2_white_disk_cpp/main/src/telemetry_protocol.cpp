#include "telemetry_protocol.hpp"

#include <stdexcept>
#include <algorithm>
#include <cmath>

namespace {
void append_u16(std::vector<uint8_t> &out,uint16_t value) {
    out.push_back(static_cast<uint8_t>(value));
    out.push_back(static_cast<uint8_t>(value>>8));
}
uint8_t color_code(const std::string &color) {
    if(color=="empty") return 7;
    for(const auto &spec:kMaterialColors) if(color==spec.name) return spec.code;
    throw std::invalid_argument("unsupported material color");
}
}

uint16_t telemetry_crc16(const uint8_t *data,size_t size) {
    uint16_t crc=0xFFFF;
    for(size_t i=0;i<size;++i) {
        crc^=static_cast<uint16_t>(data[i])<<8;
        for(int bit=0;bit<8;++bit)
            crc=(crc&0x8000)?static_cast<uint16_t>((crc<<1)^0x1021)
                            :static_cast<uint16_t>(crc<<1);
    }
    return crc;
}

std::vector<uint8_t> encode_disk_telemetry(std::optional<cv::Point> point,bool confirmed) {
    if(confirmed && !point) throw std::invalid_argument("confirmed disk requires a point");
    std::vector<uint8_t> out{0xA5,0x5A,kModeWhiteDisk,
                             static_cast<uint8_t>(point?(confirmed?0x81:0x01):0x00)};
    int16_t dx=kInvalidOffset,dy=kInvalidOffset;
    if(point) {
        const cv::Point offset=*point-cv::Point(kTargetX,kTargetY);
        if(offset.x<=INT16_MIN || offset.x>INT16_MAX ||
           offset.y<=INT16_MIN || offset.y>INT16_MAX)
            throw std::runtime_error("disk offset out of protocol range");
        dx=static_cast<int16_t>(offset.x);
        dy=static_cast<int16_t>(offset.y);
    }
    append_u16(out,static_cast<uint16_t>(dx));
    append_u16(out,static_cast<uint16_t>(dy));
    append_u16(out,static_cast<uint16_t>(kInvalidYaw));
    append_u16(out,telemetry_crc16(out.data()+2,out.size()-2));
    if(out.size()!=kTelemetryFrameSize) throw std::runtime_error("bad telemetry frame size");
    return out;
}

std::vector<uint8_t> encode_material_telemetry(
    const std::array<std::optional<MaterialResult>,3> &materials,
    const std::array<bool,3> &fresh,uint8_t confirmation_count,
    const MaterialFrameInfo &info) {
    if(info.phase>2 || info.kind>2 || info.run_id==0)
        throw std::invalid_argument("invalid material frame metadata");
    std::vector<uint8_t> out{0xA5,0x5A,kModeMaterials,0};
    uint8_t valid=0,used_colors=0;
    for(size_t i=0;i<3;++i) {
        uint8_t color=0,flags=0;
        if(materials[i]) {
            color=color_code(materials[i]->color);
            const uint8_t bit=static_cast<uint8_t>(1u<<color);
            if(color!=7 && (used_colors&bit)) throw std::invalid_argument("duplicate material colors");
            if(color!=7) used_colors|=bit;
            valid|=static_cast<uint8_t>(1u<<i);
            flags=fresh[i]?0x01:0x02;
        }
        out.push_back(color);out.push_back(flags);
    }
    out[3]=static_cast<uint8_t>(valid|(valid==0x07?0x80:0));
    out.push_back(confirmation_count);
    out.push_back(info.phase);
    out.push_back(info.kind);
    out.push_back(info.reference_ready?1:0);
    auto append=[&](uint64_t value,int bytes) {
        for(int i=0;i<bytes;++i) {out.push_back(static_cast<uint8_t>(value));value>>=8;}
    };
    append(info.run_id,8);
    append(info.image_sequence,4);
    append(info.sample_age_ms,2);
    append(info.accepted_sequence,4);
    append(info.accepted_age_ms,4);
    append_u16(out,telemetry_crc16(out.data()+2,out.size()-2));
    if(out.size()!=kMaterialTelemetryFrameSize) throw std::runtime_error("bad material frame size");
    return out;
}

std::vector<uint8_t> encode_home_telemetry(std::optional<cv::Point2f> point) {
    std::vector<uint8_t> out{0xA5,0x5A,0x05,static_cast<uint8_t>(point?0x81:0)};
    int16_t x=kInvalidOffset,y=kInvalidOffset,dx=kInvalidOffset,dy=kInvalidOffset;
    if(point) {
        if(!std::isfinite(point->x) || !std::isfinite(point->y) || point->x<0 || point->x>=1280 || point->y<0 || point->y>=720)
            throw std::invalid_argument("home point outside camera frame");
        x=static_cast<int16_t>(std::min(1279,cvRound(point->x)));
        y=static_cast<int16_t>(std::min(719,cvRound(point->y)));
        dx=x-640;dy=y-360;
    }
    for(auto value:{x,y,dx,dy}) append_u16(out,static_cast<uint16_t>(value));
    append_u16(out,telemetry_crc16(out.data()+2,out.size()-2));
    return out;
}

std::vector<uint8_t> encode_edge_telemetry(const EdgeResult &result,bool running) {
    const bool valid=running && result.line && result.offset && result.angle;
    std::vector<uint8_t> out{0xA5,0x5A,0x06,static_cast<uint8_t>(valid?0x81:result.line?0x01:0)};
    auto field=[](float value) {
        if(!std::isfinite(value) || value<=INT16_MIN || value>INT16_MAX)
            throw std::invalid_argument("edge value outside protocol range");
        return static_cast<int16_t>(std::lround(value));
    };
    const int16_t offset=valid?field(*result.offset):kInvalidOffset;
    const int16_t turn=valid?field(*result.angle*100):kInvalidYaw;
    const int16_t x=result.line?field(result.line->point.x):kInvalidOffset;
    const int16_t y=result.line?field(result.line->point.y):kInvalidOffset;
    for(auto value:{offset,turn,x,y}) append_u16(out,static_cast<uint16_t>(value));
    append_u16(out,telemetry_crc16(out.data()+2,out.size()-2));
    return out;
}
