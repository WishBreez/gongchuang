#pragma once
#include <array>
#include <cstdint>

// 2027 intelligent transport task codes, PDF page 6.
enum MaterialColorIndex { kRed, kYellow, kBlue, kGreen, kBlack, kLightBlue };
struct MaterialColorSpec {
    const char *name;
    const char *label;
    uint8_t code;
    std::array<int,3> bgr;
};
inline constexpr std::array<MaterialColorSpec,6> kMaterialColors{{
    {"red","1 RED",1,{0,0,255}},
    {"yellow","2 YELLOW",2,{0,255,255}},
    {"blue","3 BLUE",3,{255,0,0}},
    {"green","4 GREEN",4,{0,255,0}},
    {"black","5 BLACK",5,{35,35,35}},
    {"light_blue","6 L.BLUE",6,{235,190,105}}
}};
