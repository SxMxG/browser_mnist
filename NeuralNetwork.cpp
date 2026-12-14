// old version of NeuralNetwork.cpp
#include <vector>
#include <cmath>
#include <iostream>
#include <string>
#include <algorithm>
#include <iterator>
#include <iomanip>
#include <fstream>
#include "Neuron.h"
#include "ReadMnist.hpp"

double mse_loss(std::vector<double> y_pred, std::vector<double> y_true);
double dev_sigmoid(double x);
class NeuralNetwork{
    private:
        std::vector<double> inputs;
        std::vector<std::vector<Neuron*>> layers = {{}};
        std::vector<std::vector<double>> outputs = {{}};
        std::vector<std::vector<double>> outputs_sig = {{}};
        std::vector<double> biases = {0.0};
    public:
        // NeuralNetwork(std::vector<std::vector<double>> w, std::vector<double> b) {
        //     weights = w;
        //     biases = b;
        // }
        
        void exportWeightsAndBiases(const std::string& filename) {
            std::ofstream file(filename,std::ios::binary);
            file << std::setprecision(9);
            if (!file) {
                std::cerr << "Error opening file for writing: " << filename << std::endl;
                return;
            }
            int32_t count = layers.size() + 1;                    // input size + each layer
            file.write(reinterpret_cast<char*>(&count), 4);

            int32_t n_inputs = layers[0][0]->weights.size();      // 784
            file.write(reinterpret_cast<char*>(&n_inputs), 4);
            for (const auto& layer : layers) {
                int32_t n = layer.size();                         // 128, then 10
                file.write(reinterpret_cast<char*>(&n), 4);
            }
            for (const auto& layer : layers)
                for (const auto& neuron : layer) {
                    for (double w : neuron->weights) { float f = w; file.write(reinterpret_cast<char*>(&f), 4); }
                    float b = neuron->bias; file.write(reinterpret_cast<char*>(&b), 4);
                }

            file.close();
        }
        
        const std::vector<double>& Output() const { return outputs_sig.back(); }
        NeuralNetwork(std::string filename) {
            std::cout << "NeuralNetwork constructor" << std::endl;
            std::ifstream file(filename, std::ios::binary);
            if (!file) {
                std::cerr << "Error opening file for reading: " << filename << std::endl;
                return;
            }
            int32_t count;
            file.read(reinterpret_cast<char*>(&count), 4);
            int32_t n_inputs;
            file.read(reinterpret_cast<char*>(&n_inputs), 4);
            std::vector<int> numNeuronperlayer(count - 1);
            for (int i = 0; i < count - 1; ++i)
                file.read(reinterpret_cast<char*>(&numNeuronperlayer[i]), 4);
            layers.resize(numNeuronperlayer.size());
            for (size_t layer = 0; layer < numNeuronperlayer.size(); ++layer) {
                for (int i = 0; i < numNeuronperlayer[layer]; ++i) {
                    std::vector<double> weights(n_inputs);
                    for (int j = 0; j < n_inputs; ++j) {
                        float w;
                        file.read(reinterpret_cast<char*>(&w), 4);
                        weights[j] = static_cast<double>(w);
                    }
                    float b;
                    file.read(reinterpret_cast<char*>(&b), 4);
                    Neuron* n = new Neuron(weights, static_cast<double>(b));
                    layers[layer].push_back(n);
                }
                n_inputs = numNeuronperlayer[layer];
            }
        }
        NeuralNetwork(int num_inputs, std::vector<int> numNeuronperlayer, int num_outputs) {
            std::cout << "NeuralNetwork constructor" << std::endl;
            layers.resize(numNeuronperlayer.size() + 1);
            outputs.resize(numNeuronperlayer.size() + 1);
            for(int layer = 0; layer< numNeuronperlayer.size(); layer++){
                for(int i = 0; i < numNeuronperlayer[layer]; i++){
                    std::vector<double> weights = {};
                    double random_bias = 0.0;
                    int n_in = (layer == 0) ? num_inputs : numNeuronperlayer[layer-1];
                    for(int j = 0; j < n_in; j++){
                        double random_weight = ((double) rand() / (RAND_MAX) *2.0 - 1.0)* std::sqrt(1.0 / n_in);
                        weights.push_back(random_weight);   
                    }
                    Neuron *n = new Neuron(weights, random_bias);
                    layers[layer].push_back(n);
                }
            }
            for(int i = 0; i < num_outputs; i++){
                std::vector<double> weights = {};
                double random_bias = 0.0;
                for(int j = 0; j < numNeuronperlayer[numNeuronperlayer.size()-1]; j++){
                    double random_weight = ((double) rand() / (RAND_MAX) *2.0 - 1.0)* std::sqrt(1.0 / numNeuronperlayer[numNeuronperlayer.size()-1]);
                    weights.push_back(random_weight);   
                }
                Neuron *n = new Neuron(weights, random_bias);
                layers[layers.size()-1].push_back(n);
            }
            // PrintLayers();
            std::cout << "NeuralNetwork constructor end" << std::endl;
        }
        NeuralNetwork(int num_inputs, int num_neurons, int num_outputs) {
            std::cout << "NeuralNetwork constructor" << std::endl;
            layers.resize(2);
            for(int i = 0; i < num_neurons; i++){
                std::vector<double> weights = {};
                double random_bias = 0.0;
                for(int j = 0; j < num_inputs; j++){
                    double random_weight = ((double) rand() / (RAND_MAX) *2.0 - 1.0)* std::sqrt(1.0 / num_inputs);
                    weights.push_back(random_weight);   
                }
                Neuron *n = new Neuron(weights, random_bias);
                layers[0].push_back(n);
            }
            for(int i = 0; i < num_outputs; i++){
                std::vector<double> weights = {};
                double random_bias = 0.0;
                for(int j = 0; j < num_neurons; j++){
                    double random_weight = ((double) rand() / (RAND_MAX) *2.0 - 1.0)* std::sqrt(1.0 / num_neurons);
                    weights.push_back(random_weight);   
                }
                Neuron *n = new Neuron(weights, random_bias);
                layers[1].push_back(n);
            }
            // PrintLayers();
            std::cout << "NeuralNetwork constructor end" << std::endl;
        }
        // NeuralNetwork(){
        //     std::vector<double> weights = {0.0,1.0};
        //     double bias = 0.0;
        //     Neuron n(weights, bias);
        //     Neuron n2(weights, bias);
        //     Neuron o(weights, bias);
        //     layers[0].push_back(n);
        //     layers[0].push_back(n2);
        //     layers.push_back({o});
        // }
        void PrintLayers() {
            for (size_t i = 0; i < layers.size(); i++) {
                std::cout << "Layer " << i+1 << ": ";
                for (size_t j = 0; j < layers[i].size(); j++) {
                    std::cout << "Neuron " << j+1 << ": ";
                   for(size_t k = 0; k < layers[i][j]->weights.size(); k++){
                        std::cout << layers[i][j]->weights[k] << " ";
                    }
                    std::cout << "bias: " << layers[i][j]->bias << " ";
                }
                std::cout << std::endl;
            }
        }
        void FeedForward(const std::vector<double>& input) {
            inputs = input;
            outputs.resize(layers.size());
            outputs_sig.resize(layers.size());
            std::vector<double> x = input;
            for (size_t i = 0; i < layers.size(); i++) {
                outputs[i].clear();
                outputs_sig[i].clear();
                for (size_t j = 0; j < layers[i].size(); j++)
                    outputs[i].push_back(layers[i][j]->FeedForward(x));
                if (i == layers.size() - 1) {                 // output layer: softmax
                    double max_z = *std::max_element(outputs[i].begin(), outputs[i].end());
                    double sum = 0.0;
                    for (double z : outputs[i]) {
                        double e = std::exp(z - max_z);
                        outputs_sig[i].push_back(e);
                        sum += e;
                    }
                    for (double& p : outputs_sig[i]) p /= sum;
                } else {                                      // hidden layers: sigmoid
                    for (double z : outputs[i])
                        outputs_sig[i].push_back(sigmoid(z));
                }
                x = outputs_sig[i];
            }
        }
        void PrintOutputs() {
            std::cout << "Inputs: ";
            for (size_t i = 0; i < inputs.size(); i++) {
                std::cout << inputs[i] << " ";
            }
            std::cout << std::endl;
            for (size_t i = 0; i < outputs.size(); i++) {
                std::cout << "RAW" << i << ": ";
                for (size_t j = 0; j < outputs[i].size(); j++) {
                    std::cout <<outputs[i][j] << " ";
                }
                std::cout << std::endl;
                std::cout <<"sigmoid" << i << ": ";
                for(size_t j = 0; j < outputs_sig[i].size(); j++) {
                    std::cout <<outputs_sig[i][j] << " ";
                }
                std::cout << std::endl;
            }
        }
        void train(const std::vector<std::vector<double>> &data, const std::vector<std::vector<double>> &all_y_trues, int epochs = 1000, double learning_rate = 0.1) {
            std::vector<Neuron*> hidden = layers[0];
            std::vector<Neuron*> output = layers[1];
            for(int i = 0; i < epochs; i++){
                for(int j = 0; j < data.size(); j++){
                    FeedForward(data[j]);
                    const std::vector<double> x = data[j];
                    const std::vector<double> h = outputs_sig[0];
                    const std::vector<double> y = outputs_sig[1];
                    const std::vector<double> y_t = all_y_trues[j];
                    
                    std::vector<double> d_out(output.size());
                    for(size_t k = 0; k < output.size(); k++){
                        d_out[k] = (y[k] - y_t[k]);
                    }

                    std::vector<double> d_h(hidden.size());
                    for(size_t k = 0; k < hidden.size(); k++){
                        double sum = 0;
                        for(size_t l = 0; l < output.size(); l++){
                            sum += d_out[l] * output[l]->weights[k];
                        }
                        d_h[k] = sum * dev_sigmoid(outputs[0][k]);
                    }
                    for(size_t k = 0; k < output.size(); k++){
                        for(size_t l = 0; l < hidden.size(); l++){
                            output[k]->weights[l] -= learning_rate * d_out[k] * h[l];
                        }
                        output[k]->bias -= learning_rate * d_out[k];
                    }
                    for(size_t k = 0; k < hidden.size(); k++){
                        for(size_t l = 0; l < x.size(); l++){
                            hidden[k]->weights[l] -= learning_rate * d_h[k] * x[l];
                        }
                        hidden[k]->bias -= learning_rate * d_h[k];
                    }
                }
                double loss = 0;
                for(size_t j = 0; j < data.size(); j++){
                    FeedForward(data[j]);
                    loss += mse_loss(outputs_sig[1], all_y_trues[j]);
                }
                std::cout << "Epoch " << i << ", Loss: " << loss / data.size() << std::endl;
                
            }
        }
};
double mse_loss(std::vector<double> y_pred, std::vector<double> y_true) {
    double sum = 0;
    for (int i = 0; i < y_pred.size(); i++) {
        sum += pow(y_pred[i] - y_true[i], 2);
    }
    return sum / y_pred.size();
}
double dev_sigmoid(double x) {
    return sigmoid(x) * (1 - sigmoid(x));
}

int main(int argc, char** argv) {
    // NeuralNetwork nn2(2, 2, 1);
    // std::vector<std::vector<double>> data = {{-2, -1}, {25, 6}, {17, 4}, {-7, -8}};
    // std::vector<std::vector<double>> all_y_trues = {{1}, {0}, {0}, {1}};
    // std::cout << "train start nn2" << std::endl;
    // nn2.train(data, all_y_trues);
    // std::cout << "train end" << std::endl;

    // std::vector<double> emily = {-7, -3};
    // nn2.FeedForward(emily);
    // nn2.PrintOutputs();
    // std::vector<double> frank = {20, 2};
    // nn2.FeedForward(frank);
    // nn2.PrintOutputs();
    // return 0;
    double learning_rate = argc > 1 ? std::stod(argv[1]) : 0.1;
    const std::vector<std::vector<double>> & data = load_images("train-images.idx3-ubyte");
    std::vector<std::vector<double>> labels = load_labels("train-labels.idx1-ubyte");
    NeuralNetwork nn(784, 128, 10);
    nn.train(data, labels, 10, learning_rate);
    // NeuralNetwork nn("weights_and_biases.bin");
    std::vector<std::vector<double>> test_data = load_images("t10k-images.idx3-ubyte");
    std::vector<std::vector<double>> test_labels = load_labels("t10k-labels.idx1-ubyte");
    int correct = 0;
    for(int i = 0; i < test_data.size(); i++){
        nn.FeedForward(test_data[i]);
        int predicted_label = std::distance(nn.Output().begin(), std::max_element(nn.Output().begin(), nn.Output().end()));
        int true_label = std::distance(test_labels[i].begin(), std::max_element(test_labels[i].begin(), test_labels[i].end()));
        if(predicted_label == true_label){
            correct++;
        }
    }
    std::cout << "Correct predictions: " << correct << " out of " << test_data.size() << std::endl;
    nn.exportWeightsAndBiases("weights_and_biases.bin");
}