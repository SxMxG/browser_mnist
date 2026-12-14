#ifndef NEURON_H
#define NEURON_H

#ifndef RECCHECK
#include <vector>
#include <cmath>
#include <iostream>
#endif
class Neuron {
    private:
        
    public: 
        std::vector<double> weights = {};
        double bias = 0;
        Neuron(std::vector<double> w, double b);
        double FeedForward(std::vector<double> x);
};
inline double sigmoid(double x) {
    return (1 / (1 + exp(-1*x)));
}
inline Neuron::Neuron(std::vector<double> w, double b) {
    weights = w;
    bias = b;
}
inline double Neuron::FeedForward(std::vector<double> x) {
    double sum = 0;
    for (int i = 0; i < x.size(); i++) {
        sum += x[i] * weights[i];
    }
    sum += bias;
    return sum;
}

#endif