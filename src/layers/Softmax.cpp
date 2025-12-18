#include "Softmax.h"

namespace ML {

// Naive implementation of max pooling
void SoftmaxLayer::computeNaive(const LayerData& dataIn) const {
    fp32 exp_sum = 0.0f;
    fp32 max_offset = 0.0f;

    if (this->offsetMax()) {
        for (std::size_t idx = 0; idx < this->getInputParams().flat_count(); idx++) {
            fp32 val = dataIn.get<fp32>(idx);
            max_offset = std::max(max_offset, val);
        }
    }
    // build sum(e^(g_l)) for all g_l in vector of size N
    for (std::size_t idx = 0; idx < this->getInputParams().flat_count(); idx++) {
        fp32 val = dataIn.get<fp32>(idx);
        exp_sum += exp(val - max_offset);
    }

    // calc softmax and place into output (e^val/sum)
    for (std::size_t idx = 0; idx < this->getInputParams().flat_count(); idx++) {
        fp32 val = dataIn.get<fp32>(idx);
        this->getOutputData().get<fp32>(idx) = exp(val - max_offset) / exp_sum;
    }
}

// TODO: implement parallel/tiled/SIMD versions later
void SoftmaxLayer::computeThreaded(const LayerData& dataIn) const {
    computeNaive(dataIn);
}

void SoftmaxLayer::computeTiled(const LayerData& dataIn) const {
    computeNaive(dataIn);
}

void SoftmaxLayer::computeSIMD(const LayerData& dataIn) const {
    computeNaive(dataIn);
}

} // namespace ML