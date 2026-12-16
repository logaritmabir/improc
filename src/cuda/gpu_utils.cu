/**
 * @file gpu_utils.cu
 * @brief Implementation of utility functions for CUDA image processing.
 *
 * This file contains implementations of host-side validation helpers used
 * throughout GPU-accelerated image processing operations. Device-side
 * clamp and indexing helpers are defined inline in gpu_utils.cuh.
 *
 * @see gpu_utils.cuh for the function declarations and detailed documentation
 */

#include "cuda/gpu_utils.cuh"
#include <stdexcept>

__global__ void gpuWarmupKernel(float* buffer, size_t elementCount) {
    const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < elementCount) {
        float value = static_cast<float>(index) * 0.001f;
        for (int iteration = 0; iteration < 128; ++iteration) {
            value = value * 1.00001f + 0.00001f;
        }
        buffer[index] = value;
    }
}

namespace cuda {
void checkOddKernelSize(size_t kernelSize) {
    if (kernelSize % 2 == 0) {
        throw ::std::invalid_argument("Kernel size must be odd");
    }
}

void launchGpuWarmupKernel(float* buffer, size_t elementCount) {
    const unsigned int threadsPerBlock = 256;
    const unsigned int blockCount =
        static_cast<unsigned int>((elementCount + threadsPerBlock - 1) / threadsPerBlock);
    gpuWarmupKernel<<<blockCount, threadsPerBlock>>>(buffer, elementCount);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace cuda
