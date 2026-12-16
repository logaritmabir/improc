#pragma once

#include "cuda/gpu_image.cuh"
#include "cuda/gpu_utils.cuh"
#include <cuda_runtime.h>
#include <stdexcept>

namespace llm {

namespace nemotron_3_ultra {

constexpr const char* kGeneratorModel = "Nemotron 3 Ultra";
constexpr const char* kGeneratorRuntime = "NVIDIA Nemotron 3 Ultra";
constexpr const char* kUnderlyingModel = "Not exposed";
constexpr const char* kGenerationDate = "2026-12-16";

template<typename PixelType, typename AccumulatorType>
__global__ void nemotron_3_ultra_convolution_kernel(
    const PixelType* __restrict__ input,
    PixelType* __restrict__ output,
    const float* __restrict__ kernel,
    size_t kernelWidth,
    size_t rows,
    size_t cols,
    size_t stride,
    size_t channels) {

    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= static_cast<int>(rows) || col >= static_cast<int>(cols)) {
        return;
    }

    const int radius = static_cast<int>(kernelWidth) / 2;
    AccumulatorType accum = AccumulatorType(0);

    for (int ky = -radius; ky <= radius; ++ky) {
        const int iy = row + ky;
        if (iy < 0 || iy >= static_cast<int>(rows)) continue;

        for (int kx = -radius; kx <= radius; ++kx) {
            const int ix = col + kx;
            if (ix < 0 || ix >= static_cast<int>(cols)) continue;

            const float k = kernel[(ky + radius) * kernelWidth + (kx + radius)];
            if (k == 0.0f) continue;

            const size_t srcIdx = iy * stride + ix * channels;
            accum += static_cast<AccumulatorType>(input[srcIdx] * k);
        }
    }

    const size_t dstIdx = row * stride + col * channels;
    output[dstIdx] = static_cast<PixelType>(accum);
}

template<typename PixelType, typename AccumulatorType>
void nemotron_3_ultra_convolution(
    const cuda::GpuImage<PixelType>& input,
    cuda::GpuImage<PixelType>& output,
    const float* hostKernel,
    size_t kernelWidth) {

    if (input.rows() != output.rows() || input.cols() != output.cols() ||
        input.channels() != output.channels() || input.channels() != 1) {
        throw std::invalid_argument("Input and output images must have matching single-channel dimensions");
    }

    if (kernelWidth % 2 == 0 || kernelWidth == 0) {
        throw std::invalid_argument("Kernel width must be odd and non-zero");
    }

    float* d_kernel = nullptr;
    const size_t kernelSize = kernelWidth * kernelWidth * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_kernel, kernelSize));
    CUDA_CHECK(cudaMemcpy(d_kernel, hostKernel, kernelSize, cudaMemcpyHostToDevice));

    const size_t rows = input.rows();
    const size_t cols = input.cols();
    const size_t stride = input.stride();
    const size_t channels = input.channels();

    dim3 blockDim(16, 16);
    dim3 gridDim((cols + blockDim.x - 1) / blockDim.x,
                 (rows + blockDim.y - 1) / blockDim.y);

    nemotron_3_ultra_convolution_kernel<PixelType, AccumulatorType>
        <<<gridDim, blockDim>>>(input.data(), output.data(), d_kernel, kernelWidth,
                                rows, cols, stride, channels);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(d_kernel));
}

} // namespace nemotron_3_ultra

} // namespace llm
