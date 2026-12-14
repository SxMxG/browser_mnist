#pragma once
#include <vector>
#include <cstdint>
#include <fstream>
struct Layer {
    virtual ~Layer() = default;
    virtual uint32_t getType() const = 0; // Type identifier for the layer
    virtual std::vector<double> forward(const std::vector<double>& inputs) = 0;
    virtual std::vector<double> backward(const std::vector<double>& gradients, double learning_rate) = 0;
    virtual void save(std::ofstream& file) =0;
};