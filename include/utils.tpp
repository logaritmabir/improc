#pragma once

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <type_traits>

template<typename ValueType>
ValueType clamp(ValueType value, ValueType min, ValueType max) {
    return std::min(std::max(value, min), max);
}

template<typename PixelType>
PixelType PixelIntensityRange<PixelType>::minIntensity() {
    return std::is_floating_point<PixelType>::value ? PixelType{0} : std::numeric_limits<PixelType>::lowest();
}

template<typename PixelType>
PixelType PixelIntensityRange<PixelType>::maxIntensity() {
    return std::is_floating_point<PixelType>::value ? PixelType{1} : std::numeric_limits<PixelType>::max();
}

template<typename ElementType>
void checkSquareAndOddKernel(
    const std::vector<std::vector<ElementType>>& kernel) {
    if (kernel.empty()) {
        throw std::invalid_argument("Kernel cannot be empty");
    }

    const size_t kernelSize = kernel.size();
    for (const auto& row : kernel) {
        if (row.size() != kernelSize) {
            throw std::invalid_argument("Kernel must be square");
        }
    }

    checkOddKernelSize(kernelSize);
}

template<typename ElementType, size_t KernelSize>
void checkSquareAndOddKernel(
    const std::array<std::array<ElementType, KernelSize>, KernelSize>&) {
    checkOddKernelSize(KernelSize);
}

template<typename PixelType>
void checkMatchingImageMetadata(const Image<PixelType>& first, const Image<PixelType>& second) {
    if (first.rows() != second.rows() || first.cols() != second.cols() ||
        first.channels() != second.channels() ||
        first.stride() != second.stride()) {
        throw std::invalid_argument(
            "Images must have matching dimensions, channels, and stride");
    }
}

template<typename PixelType>
void checkSingleChannelImage(const Image<PixelType>& image) {
    if (image.channels() != 1) {
        throw std::invalid_argument("Image must be single-channel");
    }
}
