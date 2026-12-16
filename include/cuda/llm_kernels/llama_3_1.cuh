#pragma once

#include "cuda/gpu_image.cuh"
#include "cuda/gpu_utils.cuh"
#include <cuda_runtime.h>
#include <stdexcept>
#include <cmath>

namespace llm {
namespace llama_3_1 {

constexpr const char* kGeneratorModel = "Llama 3.1";
constexpr const char* kGeneratorRuntime = "Not exposed";
constexpr const char* kUnderlyingModel = "Not exposed";
constexpr const char* kGenerationDate = "2026-12-16";

template<typename PixelType, typename AccumulatorType>
__global__ void llama_3_1_convolution_kernel(
    const PixelType* __restrict__ input,
    PixelType* __restrict__ output,
    const float* __restrict__ kernel,
    size_t kernelWidth,
    size_t rows,
    size_t cols,
    size_t stride) {

    const size_t row = blockIdx.y * blockDim.y + threadIdx.y;
    const size_t col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= rows || col >= cols) {
        return;
    }

    const size_t radius = kernelWidth / 2;
    AccumulatorType sum = AccumulatorType(0);

    for (size_t ky = 0; ky < kernelWidth; ++ky) {
        const size_t inputRow = (row + ky >= radius) ? row + ky - radius : 0;
        const size_t inputRowClamped = (inputRow < rows) ? inputRow : rows - 1;

        for (size_t kx = 0; kx < kernelWidth; ++kx) {
            const size_t inputCol = (col + kx >= radius) ? col + kx - radius : 0;
            const size_t inputColClamped = (inputCol < cols) ? inputCol : cols - 1;

            const size_t inputIdx = inputRowClamped * stride + inputColClamped;
            const float weight = kernel[ky * kernelWidth + kx];
            sum += AccumulatorType(input[inputIdx]) * AccumulatorType(weight);
        }
    }

    output[row * stride + col] = PixelType(sum);
}

template<typename PixelType, typename AccumulatorType>
void llama_3_1_convolution(
    const cuda::GpuImage<PixelType>& input,
    cuda::GpuImage<PixelType>& output,
    const float* hostKernel,
    size_t kernelWidth) {

    if (input.rows() != output.rows() || input.cols() != output.cols() ||
        input.channels() != output.channels() || input.stride() != output.stride()) {
        throw std::invalid_argument("Input and output images must have matching dimensions and stride.");
    }

    if (input.channels() != 1) {
        throw std::invalid_argument("Convolution only supports single-channel images.");
    }

    if (kernelWidth == 0 || (kernelWidth % 2) == 0) {
        throw std::invalid_argument("Kernel width must be an odd positive integer.");
    }

    const size_t rows = input.rows();
    const size_t cols = input.cols();
    const size_t stride = input.stride();

    float* d_kernel = nullptr;
    CUDA_CHECK(cudaMalloc(&d_kernel, kernelWidth * kernelWidth * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_kernel, hostKernel, kernelWidth * kernelWidth * sizeof(float), cudaMemcpyHostToDevice));

    constexpr unsigned int blockSize = 16;
    dim3 block(blockSize, blockSize);
    dim3 grid((cols + block.x - 1) / block.x, (rows + block.y - 1) / block.y);

    llama_3_1_convolution_kernel<PixelType, AccumulatorType><<<grid, block>>>(
        input.data(), output.data(), d_kernel, kernelWidth, rows, cols, stride);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(d_kernel));
}

} // namespace llama_3_1
} // namespace llm