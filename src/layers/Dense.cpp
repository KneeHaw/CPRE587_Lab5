#include "Dense.h"

namespace ML {
// --- Begin Student Code ---

// Compute the convultion for the layer data
void LinearLayer::computeNaive(const LayerData& dataIn) const {
    std::size_t in_size = this->getInputParams().flat_count();
    std::size_t out_size = this->getOutputParams().flat_count();

    fp32 si = this->getQuantParams().getInputScale();
    fp32 sw = this->getQuantParams().getWeightScale();
    fp32 so = this->getQuantParams().getOutputScale();

    for (std::size_t out_idx = 0; out_idx < out_size; out_idx++) {
        int32_t elem_sum = 0;
        for (std::size_t in_idx = 0; in_idx < in_size; in_idx++) {
            qw_t w = this->getWeightData().get<qw_t>(
                    idx2D(in_idx, out_idx, out_size)
                );
            qa_t val = dataIn.get<qa_t>(
                    idx1D(in_idx)
                );
            elem_sum += static_cast<int32_t>(w) * static_cast<int32_t>(val);
        }

        elem_sum += this->getBiasData().get<int32_t>(out_idx);

        if (this->useReLU()) {
            qa_t output = 0;
            if (elem_sum > 0)
            {
                output = requantize(dequantize(elem_sum, sw, si), so);
            }
            getOutputData().get<qa_t>(idx1D(out_idx)) = output;
        }
        else {
            getOutputData().get<fp32>(idx1D(out_idx)) = dequantize(elem_sum, sw, si);
        }
    }
}

// Compute the Linear using a threaded approach
void LinearLayer::computeThreaded(const LayerData& dataIn) const {
    // TODO: Your Code Here...
}

// Compute the Linear using a tiled approach
void LinearLayer::computeTiled(const LayerData& dataIn) const {
    std::size_t in_size  = this->getInputParams().flat_count();
    std::size_t out_size = this->getOutputParams().flat_count();

    fp32 si = this->getQuantParams().getInputScale();
    fp32 sw = this->getQuantParams().getWeightScale();
    fp32 so = this->getQuantParams().getOutputScale();

    constexpr std::size_t OUT_TILE = 132;
    constexpr std::size_t IN_TILE  = 132;    

    // ---- Raw pointers ----
    const qa_t* input  = dataIn.data_<qa_t>();
    const qw_t* weight = this->getWeightData().data_<qw_t>();
    const int32_t* bias = this->getBiasData().data_<int32_t>();
    qa_t* output_q = this->getOutputData().data_<qa_t>();
    fp32* output_f = this->getOutputData().data_<fp32>();

    const bool relu = this->useReLU();

    // ---- Output tiling ----
    for (std::size_t out0 = 0; out0 < out_size; out0 += OUT_TILE) {
        std::size_t out_max = std::min(out0 + OUT_TILE, out_size);

        // ---- Initialize accumulators for output tile ----
        std::vector<int32_t> acc(out_max - out0, 0);

        // ---- Input tiling ----
        for (std::size_t in0 = 0; in0 < in_size; in0 += IN_TILE) {
            std::size_t in_max = std::min(in0 + IN_TILE, in_size);

            for (std::size_t in_idx = in0; in_idx < in_max; ++in_idx) {
                qa_t val = input[idx1D(in_idx)];

                for (std::size_t out_idx = out0; out_idx < out_max; ++out_idx) {
                    qw_t w = weight[idx2D(in_idx, out_idx, out_size)];

                    acc[out_idx - out0] +=
                        static_cast<int32_t>(w) *
                        static_cast<int32_t>(val);
                }
            }
        }

        // ---- Finalize outputs ----
        for (std::size_t out_idx = out0; out_idx < out_max; ++out_idx) {
            int32_t elem_sum = acc[out_idx - out0] + bias[out_idx];

            if (relu) {
                qa_t output = 0;
                if (elem_sum > 0) {
                    fp32 deq = dequantize(elem_sum, sw, si);
                    output   = requantize(deq, so);
                }
                output_q[idx1D(out_idx)] = output;
            }
            else {
                output_f[idx1D(out_idx)] =
                    dequantize(elem_sum, sw, si);
            }
        }
    }
}


// Compute the Linear using SIMD
void LinearLayer::computeSIMD(const LayerData& dataIn) const {
    // TODO: Your Code Here...
}

}  // namespace ML
