#pragma once
#include "Layer.hpp"
#include <vector>
#include <fstream>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
struct Conv2D : Layer {
    std::vector<double> filters;
    std::vector<double> biases;
    int32_t in_c = 0, in_h = 0, in_w = 0;
    int32_t num_filters = 0, k = 0;
    std::vector<double> prev_inputs; 
    int32_t out_h = 0, out_w = 0;
    uint32_t getType() const override {
        return 1; // Type identifier for Conv2D layer
    }
    int IN(int c, int r, int s) const {return (c*in_h+r)*in_w + s;}
    int OUT(int f, int y, int x) const {return (f*out_h+y)*out_w + x;}
    int W (int f, int c, int i, int j) const {return ((f*in_c+c)*k+i)*k+j;}
    Conv2D(std::ifstream& file) {
        file.read(reinterpret_cast<char*>(&in_c), 4);
        file.read(reinterpret_cast<char*>(&in_h), 4);
        file.read(reinterpret_cast<char*>(&in_w), 4);
        file.read(reinterpret_cast<char*>(&k), 4);
        file.read(reinterpret_cast<char*>(&num_filters), 4);
        filters.resize(num_filters * in_c * k * k);
        biases.resize(num_filters);
        for (int i = 0; i < num_filters * in_c * k * k; ++i) {
            float f_float;
            file.read(reinterpret_cast<char*>(&f_float), 4);
            filters[i] = static_cast<double>(f_float);
        }
        for (int i = 0; i < num_filters; ++i) {
            float b_float;
            file.read(reinterpret_cast<char*>(&b_float), 4);
            biases[i] = static_cast<double>(b_float);
        }
        out_h = in_h - k + 1;
        out_w = in_w - k + 1;
    }
    Conv2D(int input_channels, int input_height, int input_width, int num_filters, int filter_size )
        : in_c(input_channels), in_h(input_height), in_w(input_width), num_filters(num_filters), k(filter_size) {
        filters.resize(num_filters * input_channels * filter_size * filter_size);
        biases.resize(num_filters);
        for (int i = 0; i < num_filters * input_channels * filter_size * filter_size; ++i) {
            filters[i] = ((double) rand()/ RAND_MAX* 2.0 -1.0) *sqrt(6.0/ (in_c * k * k));
        }
        for (int i = 0; i < num_filters; ++i) {
            biases[i] = 0.0;
        }
        out_h = in_h - k + 1;
        out_w = in_w - k + 1;
    }
    std::vector<double> forward(const std::vector<double>& inputs) override {
        prev_inputs = inputs; // Store inputs for use in backward pass
        if (inputs.size() != (size_t)(in_c * in_h * in_w)) {
            throw std::invalid_argument("Input size does not match expected dimensions.");
        }
        std::vector<double> outputs(num_filters * out_h * out_w, 0.0);
        for (int f = 0; f < num_filters; ++f) {
            for (int y = 0; y < out_h; ++y) {
                for (int x = 0; x < out_w; ++x) {
                    double sum = biases[f];
                    for (int c = 0; c < in_c; ++c) {
                        for (int i = 0; i < k; ++i) {
                            for (int j = 0; j < k; ++j) {
                                sum += inputs[IN(c, y + i, x + j)] * filters[W(f, c, i, j)];
                            }
                        }
                    }
                    outputs[OUT(f, y, x)] = sum;
                }
            }
        }
        return outputs;
    }
    std::vector<double> backward(const std::vector<double>& gradients, double learning_rate) override {
        std::vector<double> d_in(in_c * in_h * in_w, 0.0);
        std::vector<double> d_filters(filters.size(), 0.0);
        std::vector<double> d_biases(num_filters, 0.0);
        for (int f = 0; f < num_filters; ++f) {
            for (int y = 0; y < out_h; ++y) {
                for (int x = 0; x < out_w; ++x) {
                    double G = gradients[OUT(f,y,x)];
                    d_biases[f] += G;
                    for (int c = 0; c < in_c; ++c) {
                        for (int i = 0; i < k; ++i) {
                            for (int j = 0; j < k; ++j) {
                                d_filters[W(f,c,i,j)] += G * prev_inputs[IN(c,y+i,x+j)];
                                d_in[IN(c,y+i,x+j)] += G * filters[W(f,c,i,j)];
                            }
                        }
                    }
                }
            }
        }
        for(size_t n = 0; n < filters.size();n++) filters[n] -= learning_rate *d_filters[n];
        for(size_t f = 0; f < biases.size(); f++) biases[f] -= learning_rate * d_biases[f];
        return d_in;
    }
    void save(std::ofstream& file) override {
        int32_t sizes[5] = {in_c, in_h, in_w, k, num_filters};
        file.write(reinterpret_cast<char*>(sizes), 20);
        for (double f : filters) {
            float f_float = static_cast<float>(f);
            file.write(reinterpret_cast<char*>(&f_float), 4);
        }
        for (double b : biases) {
            float b_float = static_cast<float>(b);
            file.write(reinterpret_cast<char*>(&b_float), 4);
        }
    }
};