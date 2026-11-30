#pragma once

#include <algorithm>
#include <stdexcept>

template<typename ValueType> ValueType clamp(ValueType value, ValueType min, ValueType max) {
    return std::min(std::max(value, min), max);
}

template<typename ElementType>
void requireSquareAndOddKernel(const std::vector<std::vector<ElementType>>& kernel) {
    if (kernel.empty()) {
        throw std::invalid_argument("Kernel cannot be empty");
    }

    const size_t kernelSize = kernel.size();
    for (const auto& row : kernel) {
        if (row.size() != kernelSize) {
            throw std::invalid_argument("Kernel must be square");
        }
    }

    requireOddKernelSize(kernelSize);
}

template<typename ElementType, size_t KernelSize>
void requireSquareAndOddKernel(const std::array<std::array<ElementType, KernelSize>, KernelSize>&) {
    requireOddKernelSize(KernelSize);
}

template<typename PixelType>
void checkMatchingImageMetadata(const Image<PixelType>& first, const Image<PixelType>& second) {
    if (first.rows() != second.rows() || first.cols() != second.cols() ||
        first.channels() != second.channels() || first.stride() != second.stride()) {
        throw std::invalid_argument("Images must have matching dimensions, channels, and stride");
    }
}

template<typename PixelType>
void checkMatchingSingleChannelImageMetadata(const Image<PixelType>& input,
                                             const Image<PixelType>& output) {
    if (input.channels() != 1) {
        throw std::invalid_argument("Input image must be single-channel");
    }

    if (output.channels() != 1) {
        throw std::invalid_argument("Output image must be single-channel");
    }

    checkMatchingImageMetadata(input, output);
}
