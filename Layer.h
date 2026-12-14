#pragma once
#include <vector>

struct Layer {
    virtual ~Layer() = default;
    virtual std::vector<double> forward(const std::vector<double>& inputs) = 0;
    virtual std::vector<double> backward(const std::vector<double>& gradients, double learning_rate) = 0;
};