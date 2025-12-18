#include "MaxPooling.h"

namespace ML {

// Naive implementation of max pooling
void MaxPoolingLayer::computeNaive(const LayerData& dataIn) const {
    std::size_t in_height = this->getInputParams().dims[0];
    std::size_t in_width  = this->getInputParams().dims[1];
    std::size_t in_channels  = this->getInputParams().dims[2];
    std::size_t out_height = this->getOutputParams().dims[0];
    std::size_t out_width  = this->getOutputParams().dims[1];
    
    for (std::size_t in_c = 0; in_c < in_channels; in_c++) {
        for (std::size_t out_h = 0; out_h < out_height; out_h++) {
            for (std::size_t out_w = 0; out_w < out_width; out_w++) {
                qa_t max_val = 0;
                for (std::size_t kh = 0; kh < kernelSize; kh++) {
                    for (std::size_t kw = 0; kw < kernelSize; kw++) {
                        std::size_t in_h = out_h * stride + kh;
                        std::size_t in_w = out_w * stride + kw;

                        if (in_h < in_height && in_w < in_width) {
                            qa_t val = dataIn.get<qa_t>(
                                idx3D(in_h, in_w, in_c, in_width, in_channels)
                            );
                            if (val > max_val) {
                                max_val = val;
                            }
                        }
                    }
                }
                this->getOutputData().get<qa_t>(
                    idx3D(out_h, out_w, in_c, out_width, in_channels)
                ) = max_val;
            }
        }
    }
}

// TODO: implement parallel/tiled/SIMD versions later
void MaxPoolingLayer::computeThreaded(const LayerData& dataIn) const {
    computeNaive(dataIn);
}

void MaxPoolingLayer::computeTiled(const LayerData& dataIn) const {
    computeNaive(dataIn);
}

void MaxPoolingLayer::computeSIMD(const LayerData& dataIn) const {
    computeNaive(dataIn);
}

} // namespace ML
