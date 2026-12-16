#pragma once

#include <cuda_runtime.h>

#include <climits>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "cuda/gpu_image.cuh"

namespace llm {
namespace deepseek_v4_1_flash_free {

constexpr const char* kGeneratorModel = "DeepSeek V4.1 Flash Free";
constexpr const char* kGeneratorRuntime = "opencode";
constexpr const char* kUnderlyingModel = "Not exposed";
constexpr const char* kGenerationDate = "2026-12-16";

template<typename AccumulatorType>
__device__ __forceinline__ AccumulatorType deepseek_v4_1_flash_free_clamp_lower(
    AccumulatorType value,
    typename std::enable_if<std::is_signed<AccumulatorType>::value, AccumulatorType>::type bound) {
    return value < bound ? bound : value;
}

template<typename AccumulatorType>
__device__ __forceinline__ AccumulatorType deepseek_v4_1_flash_free_clamp_lower(
    AccumulatorType value,
    typename std::enable_if<!std::is_signed<AccumulatorType>::value, AccumulatorType>::type) {
    return value;
}

template<typename PixelType, typename AccumulatorType>
__device__ __forceinline__ typename std::enable_if<
    std::is_integral<PixelType>::value && !std::is_signed<PixelType>::value, PixelType>::type
deepseek_v4_1_flash_free_cast_result(AccumulatorType value) {
    const unsigned long long allBits = ~static_cast<unsigned long long>(0);
    const unsigned long long maxRaw =
        (sizeof(PixelType) >= sizeof(unsigned long long))
            ? allBits
            : ((static_cast<unsigned long long>(1) << (sizeof(PixelType) * CHAR_BIT)) - 1ULL);
    const AccumulatorType hi = static_cast<AccumulatorType>(maxRaw);
    value = deepseek_v4_1_flash_free_clamp_lower(value, static_cast<AccumulatorType>(0));
    if (value > hi) {
        value = hi;
    }
    return static_cast<PixelType>(value);
}

template<typename PixelType, typename AccumulatorType>
__device__ __forceinline__ typename std::enable_if<
    std::is_integral<PixelType>::value && std::is_signed<PixelType>::value, PixelType>::type
deepseek_v4_1_flash_free_cast_result(AccumulatorType value) {
    const unsigned long long allBits = ~static_cast<unsigned long long>(0);
    const unsigned long long maxRaw =
        (sizeof(PixelType) * CHAR_BIT >= 64)
            ? (allBits >> 1)
            : ((static_cast<unsigned long long>(1) << (sizeof(PixelType) * CHAR_BIT - 1)) - 1ULL);
    const AccumulatorType hi = static_cast<AccumulatorType>(maxRaw);
    const AccumulatorType lo = -hi - static_cast<AccumulatorType>(1);
    if (value < lo) {
        value = lo;
    }
    if (value > hi) {
        value = hi;
    }
    return static_cast<PixelType>(value);
}

template<typename PixelType, typename AccumulatorType>
__device__ __forceinline__ typename std::enable_if<
    !std::is_integral<PixelType>::value, PixelType>::type
deepseek_v4_1_flash_free_cast_result(AccumulatorType value) {
    return static_cast<PixelType>(value);
}

template<typename PixelType, typename AccumulatorType>
__global__ __launch_bounds__(256) void deepseek_v4_1_flash_free_convolution_kernel(
    const PixelType* __restrict__ input, PixelType* __restrict__ output,
    const float* __restrict__ kernel, int rows, int cols, int stride, int kernelWidth) {
    constexpr int kTileRows = 16;
    constexpr int kTileCols = 16;

    extern __shared__ __align__(16) unsigned char smemRaw[];

    const int pad = kernelWidth / 2;
    const int tileRows = kTileRows + kernelWidth - 1;
    const int tileCols = kTileCols + kernelWidth - 1;
    const int tileArea = tileRows * tileCols;
    const int kernelArea = kernelWidth * kernelWidth;

    PixelType* tile = reinterpret_cast<PixelType*>(smemRaw);
    const size_t tileBytes = static_cast<size_t>(tileArea) * sizeof(PixelType);
    const size_t kernelOffset =
        ((tileBytes + sizeof(float) - 1) / sizeof(float)) * sizeof(float);
    float* sharedKernel = reinterpret_cast<float*>(smemRaw + kernelOffset);

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int threadCount = blockDim.x * blockDim.y;
    const int blockRow = blockIdx.y * kTileRows;
    const int blockCol = blockIdx.x * kTileCols;

    for (int index = tid; index < kernelArea; index += threadCount) {
        sharedKernel[index] = kernel[index];
    }

    for (int index = tid; index < tileArea; index += threadCount) {
        const int localRow = index / tileCols;
        const int localCol = index % tileCols;
        const int globalRow = blockRow + localRow - pad;
        const int globalCol = blockCol + localCol - pad;
        if (globalRow >= 0 && globalRow < rows && globalCol >= 0 && globalCol < cols) {
            tile[index] = input[static_cast<size_t>(globalRow) * stride + globalCol];
        } else {
            tile[index] = static_cast<PixelType>(0);
        }
    }

    __syncthreads();

    const int outRow = blockRow + static_cast<int>(threadIdx.y);
    const int outCol = blockCol + static_cast<int>(threadIdx.x);
    if (outRow >= rows || outCol >= cols) {
        return;
    }

    AccumulatorType accumulator = static_cast<AccumulatorType>(0);
    for (int kernelRow = 0; kernelRow < kernelWidth; ++kernelRow) {
        for (int kernelCol = 0; kernelCol < kernelWidth; ++kernelCol) {
            const int tileIndex = (threadIdx.y + kernelRow) * tileCols + threadIdx.x + kernelCol;
            const float weight = sharedKernel[kernelRow * kernelWidth + kernelCol];
            accumulator += static_cast<AccumulatorType>(tile[tileIndex]) *
                           static_cast<AccumulatorType>(weight);
        }
    }

    output[static_cast<size_t>(outRow) * stride + outCol] =
        deepseek_v4_1_flash_free_cast_result<PixelType>(accumulator);
}

template<typename PixelType, typename AccumulatorType>
void deepseek_v4_1_flash_free_convolution(const cuda::GpuImage<PixelType>& input,
                                          cuda::GpuImage<PixelType>& output,
                                          const float* hostKernel, size_t kernelWidth) {
    if (hostKernel == nullptr) {
        throw std::invalid_argument(
            "deepseek_v4_1_flash_free_convolution: kernel must not be null.");
    }
    if (kernelWidth == 0 || (kernelWidth % 2) == 0) {
        throw std::invalid_argument(
            "deepseek_v4_1_flash_free_convolution: kernel width must be odd and positive.");
    }
    if (input.channels() != 1 || output.channels() != 1) {
        throw std::invalid_argument(
            "deepseek_v4_1_flash_free_convolution: only single-channel images are supported.");
    }
    if (input.rows() != output.rows() || input.cols() != output.cols() ||
        input.stride() != output.stride()) {
        throw std::invalid_argument(
            "deepseek_v4_1_flash_free_convolution: input and output dimensions must match.");
    }
    if (input.rows() == 0 || input.cols() == 0) {
        throw std::invalid_argument(
            "deepseek_v4_1_flash_free_convolution: images must not be empty.");
    }
    if (input.data() == nullptr || output.data() == nullptr) {
        throw std::invalid_argument(
            "deepseek_v4_1_flash_free_convolution: images must have allocated data.");
    }
    if (input.rows() > static_cast<size_t>(INT_MAX) ||
        input.cols() > static_cast<size_t>(INT_MAX) ||
        input.stride() > static_cast<size_t>(INT_MAX)) {
        throw std::invalid_argument(
            "deepseek_v4_1_flash_free_convolution: image dimensions exceed supported range.");
    }
    if (kernelWidth > static_cast<size_t>(INT_MAX)) {
        throw std::invalid_argument(
            "deepseek_v4_1_flash_free_convolution: kernel width exceeds supported range.");
    }

    const int rows = static_cast<int>(input.rows());
    const int cols = static_cast<int>(input.cols());
    const int stride = static_cast<int>(input.stride());
    const int width = static_cast<int>(kernelWidth);
    const size_t kernelBytes = kernelWidth * kernelWidth * sizeof(float);

    float* deviceKernel = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&deviceKernel), kernelBytes));
    try {
        CUDA_CHECK(cudaMemcpy(deviceKernel, hostKernel, kernelBytes, cudaMemcpyHostToDevice));

        constexpr int kBlockRows = 16;
        constexpr int kBlockCols = 16;
        const dim3 block(kBlockCols, kBlockRows);
        const dim3 grid((cols + kBlockCols - 1) / kBlockCols,
                        (rows + kBlockRows - 1) / kBlockRows);

        const int tileRows = kBlockRows + width - 1;
        const int tileCols = kBlockCols + width - 1;
        const size_t tileBytes =
            static_cast<size_t>(tileRows) * tileCols * sizeof(PixelType);
        const size_t kernelOffset =
            ((tileBytes + sizeof(float) - 1) / sizeof(float)) * sizeof(float);
        const size_t sharedBytes = kernelOffset + kernelBytes;

        deepseek_v4_1_flash_free_convolution_kernel<PixelType, AccumulatorType>
            <<<grid, block, sharedBytes>>>(input.data(), output.data(), deviceKernel, rows,
                                           cols, stride, width);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    } catch (...) {
        cudaFree(deviceKernel);
        throw;
    }
    CUDA_CHECK(cudaFree(deviceKernel));
}

} // namespace deepseek_v4_1_flash_free
} // namespace llm
