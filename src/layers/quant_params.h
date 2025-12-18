#pragma once
#include <cstdint>
#include <cstring>

struct QuantVals {    float si, sw, sb, so;    int32_t zi;};
inline QuantVals get_quant_params(const char* layer) {    
    if (!std::strcmp(layer, "conv2d")) return { 255.0000f, 419.3089f, 106923.7578f, 452.1744f, -113 };
    if (!std::strcmp(layer, "conv2d_1")) return { 678.7155f, 260.8992f, 177076.3125f, 404.15466f, -22 };
    if (!std::strcmp(layer, "conv2d_2")) return { 345.2230f, 183.4258f, 63322.7969f, 499.5417f, -18 };
    if (!std::strcmp(layer, "conv2d_3")) return { 522.2915f, 234.5132f, 122484.2734f, 367.7036f, -17 };
    if (!std::strcmp(layer, "conv2d_4")) return { 328.6888f, 236.6405f, 77781.0625f, 190.89911f, -22 };
    if (!std::strcmp(layer, "conv2d_5")) return { 203.5128f, 248.7001f, 50613.6562f, 140.0684f, -26 };
    if (!std::strcmp(layer, "dense")) return { 134.2333f, 227.7679f, 30574.0332f, 36.762466f, -22 };
    if (!std::strcmp(layer, "dense_1")) return { 41.9129f, 95.9128f, 4019.9812f, 0.0f, -24 };
    return {0,0,0,0,0};}