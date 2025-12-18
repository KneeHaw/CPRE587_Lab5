#include "Convolutional.h"

namespace ML {
// --- Begin Student Code ---

// Compute the convultion for the layer data
// We can view the input data vector as (H, W, C)
// We need to take the kernel sqare and move it right/down
// The input data vector is [[c1, c2, ..., cN] * cols] * rows
void ConvolutionalLayer::computeNaive(const LayerData& dataIn) const {
    std::size_t in_width = this->getInputParams().dims[1];
    std::size_t in_channels = this->getInputParams().dims[2];
    std::size_t out_height = this->getOutputParams().dims[0];
    std::size_t out_width = this->getOutputParams().dims[1];
    std::size_t out_channels = this->getOutputParams().dims[2];
    std::size_t kernel_size = this->getWeightParams().dims[0];

    fp32 si = this->getQuantParams().getInputScale();
    fp32 sw = this->getQuantParams().getWeightScale();
    fp32 so = this->getQuantParams().getOutputScale();

    for (std::size_t out_c = 0; out_c < out_channels; out_c++) {
        for (std::size_t out_h = 0; out_h < out_height; out_h++) {
            for (std::size_t out_w = 0; out_w < out_width; out_w++) {
                int32_t elem_sum = 0;
                for (std::size_t kh = 0; kh < kernel_size; kh++) {
                    for (std::size_t kw = 0; kw < kernel_size; kw++) {
                        for (std::size_t in_c = 0; in_c < in_channels; in_c++) {
                            qw_t w = this->getWeightData().get<qw_t>(
                                    idx4D(kh, kw, in_c, out_c, kernel_size, in_channels, out_channels)
                                );
                            qa_t val = 0;
                            if (this->isFirstLayer()) {
                                val = quantize(dataIn.get<fp32>(
                                    idx3D(out_h + kh, out_w + kw, in_c, in_width, in_channels)), si);
                                }
                            else {
                                val = dataIn.get<qa_t>(
                                    idx3D(out_h + kh, out_w + kw, in_c, in_width, in_channels));
                                }
                            elem_sum += static_cast<int32_t>(w) * static_cast<int32_t>(val);
                            }
                        }
                    }
                elem_sum += this->getBiasData().get<int32_t>(out_c);
                if (elem_sum < 0)
                { // Implement ReLU
                    elem_sum = 0;
                }

                fp32 dequant = dequantize(elem_sum, sw, si);
                qa_t requant = requantize(dequant, so);
                getOutputData().get<qa_t>(idx3D(out_h, out_w, out_c, out_width, out_channels)) = requant;
            }
        }
    }
}

// Compute the convolution using threads
void ConvolutionalLayer::computeThreaded(const LayerData& dataIn) const {
    // TODO: Your Code Here...
}

// Compute the convolution using a tiled approach
void ConvolutionalLayer::computeTiled(const LayerData& dataIn) const {
    // std::cout << "test";
    std::size_t in_width = this->getInputParams().dims[1];
    std::size_t in_channels = this->getInputParams().dims[2];
    std::size_t out_height = this->getOutputParams().dims[0];
    std::size_t out_width = this->getOutputParams().dims[1];
    std::size_t out_channels = this->getOutputParams().dims[2];
    std::size_t kernel_size = this->getWeightParams().dims[0];

    fp32 si = this->getQuantParams().getInputScale();
    fp32 sw = this->getQuantParams().getWeightScale();
    fp32 so = this->getQuantParams().getOutputScale();

    const qa_t* input_q  = dataIn.data_<qa_t>();
    const fp32* input_f  = dataIn.data_<fp32>();
    const qw_t* weight = this->getWeightData().data_<qw_t>();
    const int32_t* bias = this->getBiasData().data_<int32_t>();
    qa_t* output_q = this->getOutputData().data_<qa_t>();

    constexpr std::size_t OC_TILE = 2; // output channels
    // constexpr std::size_t OW_TILE = 4;   // output channels
    // constexpr std::size_t OH_TILE = 4;   // output height

    const bool first = this->isFirstLayer();

    // ---- Output tiling ----
    for (std::size_t oc0 = 0; oc0 < out_channels; oc0 += OC_TILE) {
        // for (std::size_t oh0 = 0; oh0 < out_height; oh0 += OH_TILE) {
            // for (std::size_t ow0 = 0; ow0 < out_width; ow0 += OW_TILE) {

                std::size_t oc_max = std::min(oc0 + OC_TILE, out_channels);
                // std::size_t oh_max = std::min(oh0 + OH_TILE, out_height);
                // std::size_t ow_max = std::min(ow0 + OW_TILE, out_width);
                for (std::size_t out_c = oc0; out_c < oc_max; ++out_c) {
                    // for (std::size_t out_h = oh0; out_h < oh_max; ++out_h) {
                    //     for (std::size_t out_w = ow0; out_w < ow_max; ++out_w) {
                    for (std::size_t out_h = 0; out_h < out_height; ++out_h) {
                        for (std::size_t out_w = 0; out_w < out_width; ++out_w) {
                            int32_t elem_sum = 0;
                            // ---- Compute tile ----
                        
                            for (std::size_t kh = 0; kh < kernel_size; ++kh) {
                                for (std::size_t kw = 0; kw < kernel_size; ++kw) {
                                    for (std::size_t in_c = 0; in_c < in_channels; ++in_c) {

                                        qw_t w = weight[idx4D(kh, kw, in_c, out_c,
                                                    kernel_size, in_channels, out_channels)];

                                        qa_t val;
                                        if (first) {
                                            val = quantize(input_f[idx3D(out_h + kh, out_w + kw,
                                                            in_c, in_width, in_channels)], si);
                                        }
                                        else {
                                            val = input_q[idx3D(out_h + kh, out_w + kw,
                                                            in_c, in_width, in_channels)];
                                        }

                                        elem_sum +=
                                            static_cast<int32_t>(w) *
                                            static_cast<int32_t>(val);
                                    }
                                }
                            }

                        
                            // Bias + ReLU
                            elem_sum += bias[out_c];
                            if (elem_sum < 0)
                                elem_sum = 0;

                            // Dequant + requant
                            fp32 dequant = dequantize(elem_sum, sw, si);
                            qa_t requant = requantize(dequant, so);

                            output_q[idx3D(out_h, out_w, out_c,
                                        out_width, out_channels)] = requant;
                            
                        // }
                    // }
                }
            }
        }
    }
}


// Compute the convolution using SIMD
void ConvolutionalLayer::computeSIMD(const LayerData& dataIn) const {
    // TODO: Your Code Here...
}
}  // namespace ML
