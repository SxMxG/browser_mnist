#pragma once
#include "Layers.hpp"
#include <vector>
#include <fstream>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <iterator>
#include <iostream>
#include <algorithm>
#include <string>
#include <numeric>
#include <random>
struct Network{
    std::mt19937 rng{42};
    std::vector<Layer*> layers;
    Network(const Network&) = delete;
    Network& operator=(const Network&) = delete;
    void addLayer(Layer* layer) {
        std::cout<<"added layer num:" <<layer->getType()<<std::endl;
        layers.push_back(layer);
    }
    ~Network() {
        for (Layer* layer : layers) {
            delete layer;
        }
    }
    Network() = default;
    explicit Network(std::string filename) {
        std::cout<<"making network from file"<<std::endl;
        std::ifstream file(filename, std::ios::binary);
        if (!file) {
            std::cerr << "Error opening file for reading: " << filename << std::endl;
            return;
        }
        int32_t count;
        file.read(reinterpret_cast<char*>(&count), 4);
        for (int i = 0; i < count; ++i) {
            int32_t layer_type;
            file.read(reinterpret_cast<char*>(&layer_type), 4);
            switch(layer_type) {
                case 0: { // Dense layer
                    Dense* dense_layer = new Dense(file);
                    layers.push_back(dense_layer);
                    break;
                }
                case 1: { // Conv2D layer
                    Conv2D* conv_layer = new Conv2D(file);
                    layers.push_back(conv_layer);
                    break;
                }
                case 2: {
                    MaxPool* maxpool_layer = new MaxPool(file);
                    layers.push_back(maxpool_layer);
                    break;
                }
                case 3: { // ReLU activation layer
                    ReLU* relu_layer = new ReLU();
                    layers.push_back(relu_layer);
                    break;
                }
                case 4: { // Sigmoid activation layer
                    Sigmoid* sigmoid_layer = new Sigmoid();
                    layers.push_back(sigmoid_layer);
                    break;
                }
                case 5: { // Softmax activation layer
                    Softmax* softmax_layer = new Softmax();
                    layers.push_back(softmax_layer);
                    break;
                }
                default:
                    std::cerr << "Unknown layer type: " << layer_type << std::endl;
                    return;
            }
        }
        file.close();
    }
    void train(const std::vector<std::vector<double>>& data, const std::vector<std::vector<double>>& all_y_trues, int epochs = 3, double learning_rate = 0.01) {
        for (int i = 0; i < epochs; i++) {
            std::vector<size_t> order(data.size());
            std::iota(order.begin(),order.end(),0);
            
            std::shuffle(order.begin(),order.end(),rng);
            for (size_t n = 0; n < data.size(); n++) {
                size_t j = order[n];
                if ((n + 1) % 10000 == 0) std::cout << "  epoch " << i + 1 << ": " << (n + 1) << "/" << data.size() << "\n";
                const std::vector<double>& x = data[j];
                const std::vector<double>& y_true = all_y_trues[j];

                // Forward pass
                std::vector<double> output = x;
                for (Layer* layer : layers) {
                    output = layer->forward(output);
                }

                // Compute loss and gradients
                std::vector<double> gradients(output.size());
                for (size_t k = 0; k < output.size(); k++) {
                    gradients[k] = output[k] - y_true[k];
                }

                // Backward pass
                for (auto it = layers.rbegin(); it != layers.rend(); ++it) {
                    gradients = (*it)->backward(gradients, learning_rate);
                }
            }
        }
    }
    void predict(const std::vector<double>& input, std::vector<double>& output) {
        output = input;
        for (Layer* layer : layers) {
            output = layer->forward(output);
        }
    }
    double evaluate(const std::vector<std::vector<double>>& data, const std::vector<std::vector<double>>& Labels) {
        int correct = 0;
        std::vector<double> output;
        for (size_t i = 0; i < data.size(); i++) {
            predict(data[i], output);
            size_t guess = std::distance(output.begin(), std::max_element(output.begin(), output.end()));
            size_t actual = std::distance(Labels[i].begin(), std::max_element(Labels[i].begin(), Labels[i].end()));
            if (guess == actual) {
                correct++;
            }
        }
        return 100.0 *correct/data.size();
    }
    void exportWeightsAndBiases(const std::string& filename) {
        std::ofstream file(filename, std::ios::binary);
        if (!file) {
            std::cerr << "Error opening file for writing: " << filename << std::endl;
            return;
        }
        int32_t count = layers.size();
        file.write(reinterpret_cast<char*>(&count), 4);
        for (Layer* layer : layers) {
            uint32_t layer_type = layer->getType();
            file.write(reinterpret_cast<char*>(&layer_type), 4);
            layer->save(file);
        }
        file.close();
    }
};