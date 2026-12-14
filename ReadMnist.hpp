#include <fstream>
#include <cstdint>
#include <vector>
#include <iostream>

uint32_t read_be32(std::ifstream& f) {
    unsigned char b[4];
    f.read(reinterpret_cast<char*>(b), 4);
    return (uint32_t(b[0]) << 24) | (uint32_t(b[1]) << 16) | (uint32_t(b[2]) << 8) | uint32_t(b[3]);
}

std::vector<std::vector<double>>load_images(const std::string& path){
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("Failed to open images file");
    }
    read_be32(f); // magic number
    uint32_t num_images = read_be32(f);
    uint32_t rows = read_be32(f);
    uint32_t cols = read_be32(f);

    std::vector<std::vector<double>> images(num_images, std::vector<double>(rows * cols));
    for (uint32_t i = 0; i < num_images; ++i) {
        for (uint32_t j = 0; j < rows * cols; ++j) {
            unsigned char pixel;
            f.read(reinterpret_cast<char*>(&pixel), 1);
            images[i][j] = static_cast<double>(pixel) / 255.0;
        }
    }
    return images;
}

std::vector<std::vector<double>> load_labels(const std::string& path){
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("Failed to open labels file");
    }
    read_be32(f); // magic number
    uint32_t num_labels = read_be32(f);

    std::vector<std::vector<double>> labels(num_labels, std::vector<double>(10, 0.0));
    for (uint32_t i = 0; i < num_labels; ++i) {
        unsigned char label;
        f.read(reinterpret_cast<char*>(&label), 1);
        labels[i][label] = 1.0;
    }
    return labels;
}
void print_image(const std::vector<double>& image, int rows, int cols) {
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            std::cout << (image[i * cols + j] > 0.5 ? '#' : '.');
        }
        std::cout << std::endl;
    }
}
