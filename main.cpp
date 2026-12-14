#include "Network.hpp"
#include "ReadMnist.hpp"
int main(int argc, char** argv){
    try{Network net;
    net.addLayer(new Conv2D(1,28,28,8,5));
    net.addLayer(new ReLU());
    net.addLayer(new MaxPool(8,24,24,2));
    net.addLayer(new Conv2D(8,12,12,16,3));    
    net.addLayer(new ReLU());
    net.addLayer(new MaxPool(16,10,10,2));
    net.addLayer(new Dense(400,64));
    net.addLayer(new Sigmoid());
    net.addLayer(new Dense(64,10));
    net.addLayer(new Softmax());
    std::cout<<"Loading data"<<std::endl;
    auto train_x = load_images("train-images.idx3-ubyte");
    auto train_y = load_labels("train-labels.idx1-ubyte");
    auto test_x = load_images("t10k-images.idx3-ubyte");
    auto test_y = load_labels("t10k-labels.idx1-ubyte");
    std::cout<<"loaded data"<<std::endl;
    std::vector<size_t> idx(train_x.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::mt19937 split_rng(123);
    std::shuffle(idx.begin(), idx.end(), split_rng);

    std::vector<std::vector<double>> tr_x, tr_y, val_x, val_y;
    for (size_t n = 0; n < idx.size(); n++) {
        size_t i = idx[n];
        if (n < 50000) { tr_x.push_back(train_x[i]);  tr_y.push_back(train_y[i]); }
        else           { val_x.push_back(train_x[i]); val_y.push_back(train_y[i]); }
}
    std::cout<<"about to train"<<std::endl;
    double lr = 0.02, best = 0;
    for (int epoch = 1; epoch <= 8; epoch++) {
        net.train(tr_x, tr_y, 1, lr);
        double val = net.evaluate(val_x, val_y);
        std::cout << "Epoch " << epoch << "  validation: " << val << "%" << std::endl;
        if (val > best) {
            best = val;
            net.exportWeightsAndBiases("best_weights.bin");
            std::cout << "  saved (new best)" << std::endl;
        }
        lr *= 0.7;
    }
    std::cout<<"trained"<<std::endl;
    Network final_net("best_weights.bin");
    std::cout << "TEST accuracy (final): " << final_net.evaluate(test_x, test_y) << "%" << std::endl;
    }
    catch(const std::exception& e ){
        std::cerr<<"ERROR: " <<e.what()<<"\n";
    }
 }