#pragma once
#include "Layer.hpp"
#include <vector>
#include <fstream>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

struct MaxPool : Layer {
    int32_t channels = 0, in_h = 0, in_w = 0, pool = 0;
    int32_t out_h = 0, out_w = 0;
    std::vector<int> argmax;
    int IN(int c, int r, int s) const {return (c*in_h+r)*in_w + s;}
    int OUT(int f, int y, int x) const {return (f*out_h+y)*out_w + x;}

    MaxPool(std::ifstream& file){
        file.read(reinterpret_cast<char*>(&channels),4);
        file.read(reinterpret_cast<char*>(&in_h),4);
        file.read(reinterpret_cast<char*>(&in_w),4);
        file.read(reinterpret_cast<char*>(&pool),4);
        out_h = in_h / pool;
        out_w = in_w / pool;
    }
    MaxPool(int channels, int in_h, int in_w, int pool = 2) 
    : channels(channels), in_h(in_h), in_w(in_w),pool(pool){

        if(in_h % pool != 0 || in_w % pool != 0){throw std::invalid_argument("Input size does not match expected dimensions."); return;}
        out_h = in_h / pool;
        out_w = in_w / pool;
        
    }
    uint32_t getType() const override {
        return 2; // Type identifier for MaxPool layer
    }
    void save(std::ofstream& file) override {
        int32_t sizes[4] = {channels,in_h,in_w,pool};
        file.write(reinterpret_cast<char*>(sizes),16);
    }
    std::vector<double> forward(const std::vector<double>& inputs) override {
        std::vector<double> outputs(channels*out_h*out_w);
        argmax.resize(channels*out_h*out_w);
        for (int f = 0; f < channels; ++f) {
            for (int y = 0; y < out_h; ++y) {
                for (int x = 0; x < out_w; ++x) {
                    int bidx = IN(f,y*pool,x*pool);
                    double best = inputs[bidx];
                    for(int a = 0; a < pool; a++){
                        for(int b = 0; b <pool; b++){
                            int idx = IN(f,y*pool+a,x*pool+b);
                            if(inputs[idx] > best) {best = inputs[idx]; bidx = idx;}
                        }
                    }
                    outputs[OUT(f,y,x)] = best;
                    argmax[OUT(f,y,x)] = bidx;
                }
            }
        }
        return outputs;
    }

    std::vector<double> backward(const std::vector<double>& gradients, double learning_rate) override {
        std::vector<double> d_in(channels*in_h*in_w);
        for(int i = 0; i<(channels*out_h*out_w);i++){
            d_in[argmax[i]]= gradients[i];
        }
        return d_in;
    }
};