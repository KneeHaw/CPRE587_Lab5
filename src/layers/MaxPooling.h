#pragma once

#include "../Types.h"
#include "../Utils.h"
#include "Layer.h"

namespace ML {

class MaxPoolingLayer : public Layer {
public:
    MaxPoolingLayer(const LayerParams inParams,
                    const LayerParams outParams,
                    std::size_t kernelSize,
                    std::size_t stride = 2)
        : Layer(inParams, outParams, LayerType::SOFTMAX),
          kernelSize(kernelSize),
          stride(stride) {}

    // Getter
    std::size_t getKernelSize() const { return kernelSize; }
    std::size_t getStride() const { return stride; }

    // Virtual functions
    virtual void computeNaive(const LayerData& dataIn) const override;
    virtual void computeThreaded(const LayerData& dataIn) const override;
    virtual void computeTiled(const LayerData& dataIn) const override;
    virtual void computeSIMD(const LayerData& dataIn) const override;

private:
    std::size_t kernelSize;
    std::size_t stride;
};

} // namespace ML
