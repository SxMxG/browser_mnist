# Neural Network by scratch trained on the mnist dataset for interactive browser display
99.03% test accuracy on MNIST. CNN written from scratch in C++ (no ML libraries): Conv 8×5×5 → ReLU → MaxPool → Conv 16×3×3 → ReLU → MaxPool → Dense 400→64 (sigmoid) → Dense 64→10 (softmax). Trained with per-sample SGD, shuffled each epoch, with the learning rate decaying from 0.02 by ×0.7 per epoch. Epoch count chosen on a 10k validation split held out from training; test set evaluated once. Every layer verified with numerical gradient checks.
## to run
g++ -std=c++17 -O2 -o NeuralNetwork NeuralNetwork.cpp
./NeuralNetwork