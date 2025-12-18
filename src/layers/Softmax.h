#pragma once
#include <cmath> // for exp()
#include "../Types.h"
#include "../Utils.h"
#include "Layer.h"

namespace ML {

class SoftmaxLayer : public Layer {
public:
    SoftmaxLayer(const LayerParams inParams,
                 const LayerParams outParams,
                 bool offset_max)
        : Layer(inParams, outParams, LayerType::MAX_POOLING), 
          offset_max(offset_max) {}

    // Getter
    std::size_t offsetMax() const { return offset_max; }

    // Virtual functions
    virtual void computeNaive(const LayerData& dataIn) const override;
    virtual void computeThreaded(const LayerData& dataIn) const override;
    virtual void computeTiled(const LayerData& dataIn) const override;
    virtual void computeSIMD(const LayerData& dataIn) const override;

private:
    bool offset_max;
};

} // namespace ML
