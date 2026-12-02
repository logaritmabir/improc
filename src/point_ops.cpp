/**
 * @file point_ops.cpp
 * @brief Translation unit for point-wise image operations.
 *
 * Template implementations are provided by include/point_ops.tpp and
 * included from point_ops.hpp. Non-template point-wise operations are
 * implemented in this translation unit.
 */

#include <array>

#include "point_ops.hpp"
#include "utils.hpp"

void histogramEqualization(const Image<uint8_t>& input, Image<uint8_t>& output) {
    checkSingleChannelImage(input);
    checkSingleChannelImage(output);
    checkMatchingImageMetadata(input, output);

    int cols = static_cast<int>(input.cols());
    int rows = static_cast<int>(input.rows());

    std::array<int, 256> histogram = {0};

    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            histogram[static_cast<int>(input(r, c))]++;
        }
    }

    std::array<int, 256> cdf = {0};
    cdf[0] = histogram[0];
    for (int i = 1; i < 256; i++) {
        cdf[i] = cdf[i - 1] + histogram[i];
    }

    int totalPixels = rows * cols;
    if (totalPixels == cdf[0]) {
        output = input;
        return;
    }

    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            output(r, c) = static_cast<uint8_t>(
                (cdf[static_cast<int>(input(r, c))] - cdf[0]) * 255 / (totalPixels - cdf[0]));
        }
    }
}
