#pragma once
#include "Layer.hpp"
#include <vector>
#include <fstream>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
struct Dense : Layer {
    std::vector<double> weights;
    std::vector<double> biases;
    std::vector<double> prev_inputs; // Store previous inputs for use in backward pass
    int32_t n_in = 0;
    int32_t n_out = 0;
    uint32_t getType() const override {
        return 0; // Type identifier for Dense layer
    }
    Dense(int input_size, int output_size): n_in(input_size), n_out(output_size) {
        weights.resize(input_size * output_size);
        biases.resize(output_size);
        for (int i = 0; i < input_size * output_size; ++i) {
            weights[i] = ((double) rand() / (RAND_MAX) * 2.0 - 1.0) * std::sqrt(1.0 / input_size);
        }
        for (int i = 0; i < output_size; ++i) {
            biases[i] = 0.0;
        }
    }
    Dense(std::ifstream& file) {
        file.read(reinterpret_cast<char*>(&n_in), 4);
        file.read(reinterpret_cast<char*>(&n_out), 4);
        weights.resize(n_in * n_out);
        biases.resize(n_out);
        for (int i = 0; i < n_in * n_out; ++i) {
            float w_float;
            file.read(reinterpret_cast<char*>(&w_float), 4);
            weights[i] = static_cast<double>(w_float);
        }
        for (int i = 0; i < n_out; ++i) {
            float b_float;
            file.read(reinterpret_cast<char*>(&b_float), 4);
            biases[i] = static_cast<double>(b_float);
        }
    }
    std::vector<double> forward(const std::vector<double>& inputs) override {
        prev_inputs = inputs; // Store inputs for use in backward pass
        std::vector<double> outputs(biases.size(), 0.0);
        for (size_t i = 0; i < biases.size(); ++i) {
            outputs[i] = biases[i];
            for (size_t j = 0; j < inputs.size(); ++j) {
                outputs[i] += inputs[j] * weights[i * inputs.size() + j];
            }
        }
        return outputs;
    }
    std::vector<double> backward(const std::vector<double>& gradients, double learning_rate) override {
        std::vector<double> input_gradients(n_in, 0.0);
        for (size_t i = 0; i < biases.size(); ++i) {
            for (size_t j = 0; j < input_gradients.size(); ++j) {
                input_gradients[j] += gradients[i] * weights[i * input_gradients.size() + j];
                weights[i * input_gradients.size() + j] -= learning_rate * gradients[i] * prev_inputs[j];
            }
            biases[i] -= learning_rate * gradients[i];
        }
        return input_gradients;
    }
    void save(std::ofstream& file) override {
        int32_t sizes[2] = {n_in, n_out};
        file.write(reinterpret_cast<char*>(sizes), 8);
        for (double w : weights) {
            float w_float = static_cast<float>(w);
            file.write(reinterpret_cast<char*>(&w_float), 4);
        }
        for (double b : biases) {
            float b_float = static_cast<float>(b);
            file.write(reinterpret_cast<char*>(&b_float), 4);
        }
    }
};