#include <emscripten/emscripten.h>
#include "Network.hpp"

static Network* net = nullptr;
static std::vector<std::vector<double>> acts;
extern "C"{

    EMSCRIPTEN_KEEPALIVE int load_model(const char* path){
        delete net;
        net = new Network(std::string(path));
        return (int)net->layers.size();
    }

    EMSCRIPTEN_KEEPALIVE int predict(const double* pixels){
        std::vector<double> x(pixels,pixels+784);
        acts.clear();
        for(Layer* L : net->layers) {x = L->forward(x); acts.push_back(x);}
        return (int)(std::max_element(x.begin(),x.end())-x.begin());
    }

    EMSCRIPTEN_KEEPALIVE int    layer_size(int i)   { return (int)acts[i].size(); }
    EMSCRIPTEN_KEEPALIVE double* layer_output(int i) { return acts[i].data(); }
}
