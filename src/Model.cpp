#include "Model.h"

#include <cassert>

namespace ML {

// Run inference on the entire model using the inData and outputting the outData
// infType can be used to determine the inference function to call
const LayerData& Model::inference(const LayerData& inData, const Layer::InfType infType) const {
    assert(layers.size() > 0 && "There must be at least 1 layer to perform inference");
    std::cout << "Beginning inference, good luck! # Layers = " << layers.size() << "\n";

    std::cout << "Running inference, layer 0" << " || ";
    Timer timer("Layer inference");
    
    timer.start();
    inferenceLayer(inData, 0, infType);
    timer.stop();

    for (std::size_t i = 1; i < layers.size(); i++)
    {
        std::cout << "\n\nRunning inference, layer " << i << " || ";
        Timer timer("Layer inference");
        timer.start();
        inferenceLayer(layers[i - 1]->getOutputData(), i, infType);
        timer.stop();
    }

    return layers.back()->getOutputData();
}

// Run inference on a single layer of the model using the inData and outputting the outData
// infType can be used to determine the inference function to call
const LayerData& Model::inferenceLayer(const LayerData& inData, const int layerNum, const Layer::InfType infType) const {
    Layer& layer = *layers[layerNum];

    assert(layer.getInputParams().isCompatible(inData.getParams()) && "Input data is not compatible with layer");
    assert(layer.isOutputBufferAlloced() && "Output buffer must be allocated prior to inference");

    switch (infType) {
    case Layer::InfType::NAIVE:
        layer.computeNaive(inData);
        break;
    case Layer::InfType::THREADED:
        layer.computeThreaded(inData);
        break;
    case Layer::InfType::TILED:
        layer.computeTiled(inData);
        break;
    case Layer::InfType::SIMD:
        layer.computeSIMD(inData);
        break;
    default:
        assert(false && "Inference Type not implemented");
    }

    return layer.getOutputData();
}

}  // namespace ML
