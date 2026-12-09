#include "pfm_funcs.hpp"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

static_assert(sizeof(float) == 4, "PFM requires 32-bit float values.");
static_assert(std::numeric_limits<float>::is_iec559, "PFM requires IEEE-754 floats.");

void savePFM(const std::string& filename, const Image<float>& img) {
    if (img.empty()) {
        throw std::invalid_argument("Cannot save an empty image as PFM.");
    }

    const size_t channels = img.channels();
    if (channels != 1 && channels != 3) {
        throw std::invalid_argument("PFM images must have one or three channels.");
    }

    std::ofstream outfile(filename.c_str(), std::ios::binary);
    if (!outfile) {
        throw std::runtime_error("Could not open file for writing: " + filename);
    }

    outfile << (channels == 1 ? "Pf\n" : "PF\n")
            << img.cols() << " " << img.rows() << "\n-1.0\n";
    if (!outfile) {
        throw std::runtime_error("Error writing PFM header to file: " + filename);
    }

    const size_t rowSize = img.stride() * sizeof(float);
    std::vector<char> rowData(rowSize);
    for (size_t row = img.rows(); row > 0; --row) {
        const float* source = img.data() + (row - 1) * img.stride();
        for (size_t i = 0; i < img.stride(); ++i) {
            uint32_t bits;
            std::memcpy(&bits, source + i, sizeof(bits));
            rowData[i * sizeof(bits)] = static_cast<char>(bits & 0xffu);
            rowData[i * sizeof(bits) + 1] = static_cast<char>((bits >> 8) & 0xffu);
            rowData[i * sizeof(bits) + 2] = static_cast<char>((bits >> 16) & 0xffu);
            rowData[i * sizeof(bits) + 3] = static_cast<char>((bits >> 24) & 0xffu);
        }
        outfile.write(rowData.data(), static_cast<std::streamsize>(rowData.size()));
        if (!outfile) {
            throw std::runtime_error("Error writing PFM pixel data to file: " + filename);
        }
    }
}
