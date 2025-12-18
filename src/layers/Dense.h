#pragma once

#include "../Types.h"
#include "../Utils.h"
#include "Layer.h"


namespace ML {

class LinearLayer : public Layer {
    public:
    LinearLayer(const LayerParams inParams, 
                const LayerParams outParams, 
                const LayerParams weightParams, 
                const LayerParams biasParams,
                const QuantParams QuantParams,
                bool use_relu)
        : Layer(inParams, outParams, LayerType::DENSE),
          weightParam(weightParams),
          weightData(weightParams),
          biasParam(biasParams),
          biasData(biasParams),
          Quant_Params(QuantParams),
          use_relu(use_relu) {}
    // Getters
    const LayerParams& getWeightParams() const { return weightParam; }
    const LayerParams& getBiasParams() const { return biasParam; }
    const LayerData& getWeightData() const { return weightData; }
    const LayerData& getBiasData() const { return biasData; }
    const QuantParams getQuantParams() const { return Quant_Params; }
    const bool useReLU() const { return use_relu; }

    // Allocate all resources needed for the layer & Load all of the required data for the layer
    virtual void allocLayer() override {
        Layer::allocLayer();
        weightData.loadData();
        biasData.loadData();
    }

    // Fre all resources allocated for the layer
    virtual void freeLayer() override {
        Layer::freeLayer();
        weightData.freeData();
        biasData.freeData();
    }

    // Virtual functions
    virtual void computeNaive(const LayerData& dataIn) const override;
    virtual void computeThreaded(const LayerData& dataIn) const override;
    virtual void computeTiled(const LayerData& dataIn) const override;
    virtual void computeSIMD(const LayerData& dataIn) const override;

   private:
    LayerParams weightParam;
    LayerData weightData;

    LayerParams biasParam;
    LayerData biasData;
    QuantParams Quant_Params;
    bool use_relu;
};

} // Namespace ML