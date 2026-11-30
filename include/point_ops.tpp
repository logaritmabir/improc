#pragma once

#include "utils.hpp"

template<typename PixelType>
void invert(const Image<PixelType>& input, Image<PixelType>& output, PixelType minIntensity,
            PixelType maxIntensity) {
    checkMatchingImageMetadata(input, output);

    int cols = static_cast<int>(input.cols());
    int rows = static_cast<int>(input.rows());
    int channels = static_cast<int>(input.channels());

    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            for (int ch = 0; ch < channels; ch++) {
                output(r, c, ch) =
                    static_cast<PixelType>(minIntensity + maxIntensity - input(r, c, ch));
            }
        }
    }
}

template<typename PixelType>
void threshold(const Image<PixelType>& input, Image<PixelType>& output, PixelType thresholdValue,
               PixelType minOutputValue, PixelType maxOutputValue) {
    checkMatchingImageMetadata(input, output);

    int cols = static_cast<int>(input.cols());
    int rows = static_cast<int>(input.rows());
    int channels = static_cast<int>(input.channels());

    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            for (int ch = 0; ch < channels; ch++) {
                output(r, c, ch) =
                    (input(r, c, ch) >= thresholdValue) ? maxOutputValue : minOutputValue;
            }
        }
    }
}
