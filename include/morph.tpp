#pragma once

#include <algorithm>
#include <limits>

#include "utils.hpp"

template<typename PixelType>
void erode(const Image<PixelType>& input, Image<PixelType>& output, size_t kernel_size) {
    checkOddKernelSize(kernel_size);
    checkSingleChannelImage(input);
    checkSingleChannelImage(output);
    checkMatchingImageMetadata(input, output);

    int filterRadius = static_cast<int>(kernel_size / 2);
    int cols = static_cast<int>(input.cols());
    int rows = static_cast<int>(input.rows());

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            PixelType minVal = input(r, c, 0);
            for (int i = -filterRadius; i <= filterRadius; ++i) {
                for (int j = -filterRadius; j <= filterRadius; ++j) {
                    int neighborRow = r + i;
                    int neighborCol = c + j;

                    if (neighborRow >= 0 && neighborRow < rows && neighborCol >= 0 &&
                        neighborCol < cols) {
                        PixelType pixelVal = input(neighborRow, neighborCol, 0);
                        minVal = std::min(minVal, pixelVal);
                    }
                }
            }
            output(r, c, 0) = minVal;
        }
    }
}

template<typename PixelType>
void dilate(const Image<PixelType>& input, Image<PixelType>& output, size_t kernel_size) {
    checkOddKernelSize(kernel_size);
    checkSingleChannelImage(input);
    checkSingleChannelImage(output);
    checkMatchingImageMetadata(input, output);

    int filterRadius = static_cast<int>(kernel_size / 2);
    int cols = static_cast<int>(input.cols());
    int rows = static_cast<int>(input.rows());

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            PixelType maxVal = input(r, c, 0);
            for (int i = -filterRadius; i <= filterRadius; ++i) {
                for (int j = -filterRadius; j <= filterRadius; ++j) {
                    int neighborRow = r + i;
                    int neighborCol = c + j;

                    if (neighborRow >= 0 && neighborRow < rows && neighborCol >= 0 &&
                        neighborCol < cols) {
                        PixelType pixelVal = input(neighborRow, neighborCol, 0);
                        maxVal = std::max(maxVal, pixelVal);
                    }
                }
            }
            output(r, c, 0) = maxVal;
        }
    }
}

template<typename PixelType>
void open(const Image<PixelType>& input, Image<PixelType>& output, size_t kernel_size) {
    Image<PixelType> temp(output);
    erode(input, temp, kernel_size);
    dilate(temp, output, kernel_size);
}

template<typename PixelType>
void close(const Image<PixelType>& input, Image<PixelType>& output, size_t kernel_size) {
    Image<PixelType> temp(output);
    dilate(input, temp, kernel_size);
    erode(temp, output, kernel_size);
}

template<typename PixelType>
void morphologicalGradient(
    const Image<PixelType>& input, Image<PixelType>& output, size_t kernel_size) {
    checkSingleChannelImage(input);
    checkSingleChannelImage(output);
    checkMatchingImageMetadata(input, output);

    Image<PixelType> dilated(input.rows(), input.cols(), input.channels());
    Image<PixelType> eroded(input.rows(), input.cols(), input.channels());

    dilate(input, dilated, kernel_size);
    erode(input, eroded, kernel_size);

    int cols = static_cast<int>(input.cols());
    int rows = static_cast<int>(input.rows());

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            output(r, c) = dilated(r, c) - eroded(r, c);
        }
    }
}

template<typename PixelType>
void topHat(const Image<PixelType>& input, Image<PixelType>& output, size_t kernel_size) {
    checkSingleChannelImage(input);
    checkSingleChannelImage(output);
    checkMatchingImageMetadata(input, output);

    Image<PixelType> opened(input.rows(), input.cols(), input.channels());
    open(input, opened, kernel_size);

    int cols = static_cast<int>(input.cols());
    int rows = static_cast<int>(input.rows());

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            output(r, c) = input(r, c) - opened(r, c);
        }
    }
}

template<typename PixelType>
void bottomHat(const Image<PixelType>& input, Image<PixelType>& output, size_t kernel_size) {
    checkSingleChannelImage(input);
    checkSingleChannelImage(output);
    checkMatchingImageMetadata(input, output);

    Image<PixelType> closed(input.rows(), input.cols(), input.channels());
    close(input, closed, kernel_size);

    int cols = static_cast<int>(input.cols());
    int rows = static_cast<int>(input.rows());

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            output(r, c) = closed(r, c) - input(r, c);
        }
    }
}
