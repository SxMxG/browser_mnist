#pragma once
#include "Layer.hpp"
#include <vector>
#include <fstream>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <algorithm>
struct ReLU : Layer{
    std::vector<double> prev_inputs;
    uint32_t getType() const override {
        return 3; // Type identifier for ReLU activation layer
    }
    void save(std::ofstream& file) override {
    }
    std::vector<double> forward(const std::vector<double>& inputs) override {
        prev_inputs = inputs;
        std::vector<double> outputs(inputs.size());
        for (size_t i = 0; i < inputs.size(); ++i) {
            outputs[i] = std::max(0.0, inputs[i]);
        }
        return outputs;
    }

    std::vector<double> backward(const std::vector<double>& gradients, double learning_rate) override {
        std::vector<double> input_gradients(gradients.size());
        for (size_t i = 0; i < gradients.size(); ++i) {
            input_gradients[i] = (prev_inputs[i] > 0) ? gradients[i] : 0.0;
        }
        return input_gradients;
    }
};

struct Sigmoid : Layer {
    std::vector<double> prev_outputs;
    uint32_t getType() const override {
        return 4; // Type identifier for Sigmoid activation layer
    }
    void save(std::ofstream& file) override {
    }
    std::vector<double> forward(const std::vector<double>& inputs) override {
        std::vector<double> outputs(inputs.size());
        for (size_t i = 0; i < inputs.size(); ++i) {
            outputs[i] = 1.0 / (1.0 + std::exp(-inputs[i]));
        }
        prev_outputs = outputs;
        return outputs;
    }

    std::vector<double> backward(const std::vector<double>& gradients, double learning_rate) override {
        std::vector<double> input_gradients(gradients.size());
        for (size_t i = 0; i < gradients.size(); ++i) {
            input_gradients[i] = gradients[i] * prev_outputs[i] * (1 - prev_outputs[i]);
        }
        return input_gradients;
    }
};
struct Softmax : Layer {
    uint32_t getType() const override {
        return 5; // Type identifier for Softmax activation layer
    }
    void save(std::ofstream& file) override {
    }
    std::vector<double> forward(const std::vector<double>& inputs) override {
        std::vector<double> outputs(inputs.size());
        double max_input = *std::max_element(inputs.begin(), inputs.end());
        double sum_exp = 0.0;
        for (size_t i = 0; i < inputs.size(); ++i) {
            outputs[i] = std::exp(inputs[i] - max_input);
            sum_exp += outputs[i];
        }
        for (size_t i = 0; i < outputs.size(); ++i) {
            outputs[i] /= sum_exp;
        }
        return outputs;
    }

    std::vector<double> backward(const std::vector<double>& gradients, double learning_rate) override {
        return gradients; 
    }
};