#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "cuda/gpu_image.cuh"

/**
 * @file llm_kernels.cuh
 * @brief CUDA kernels written by LLMs for comparison and experimentation.
 *
 * @warning This file contains AI-generated code and has not been
 * independently reviewed by a human. Use with caution.
 *
 * @note Generator: GitHub Copilot using Copilot SDK in VS Code.
 * The underlying model identifier is not exposed by the runtime.
 */

namespace llm {
namespace deepseek_v4_1_flash_free {

// Generator metadata:
// - Generator model: DeepSeek V4.1 Flash Free
// - Generator runtime: OpenCode
// - Underlying model identifier: deepseek-v4.1-flash-free
// - Generation date: 2026-12-13
static const char* const kGeneratorModel = "DeepSeek V4.1 Flash Free";
static const char* const kGeneratorRuntime = "OpenCode";
static const char* const kUnderlyingModel = "deepseek-v4.1-flash-free";

namespace deepseek_v4_1_flash_free_detail {

constexpr int kBlockWidth = 32;
constexpr int kBlockHeight = 8;

class deepseekV41FlashFreeDeviceBuffer {
  public:
    deepseekV41FlashFreeDeviceBuffer() : pointer_(nullptr) {}

    ~deepseekV41FlashFreeDeviceBuffer() {
        if (pointer_ != nullptr) {
            cudaFree(pointer_);
        }
    }

    float** address() { return &pointer_; }

    float* get() const { return pointer_; }

    float* release() {
        float* released = pointer_;
        pointer_ = nullptr;
        return released;
    }

  private:
    deepseekV41FlashFreeDeviceBuffer(const deepseekV41FlashFreeDeviceBuffer&);
    deepseekV41FlashFreeDeviceBuffer& operator=(const deepseekV41FlashFreeDeviceBuffer&);

    float* pointer_;
};

template<typename PixelType, typename AccumulatorType>
__device__ void deepseekV41FlashFreeIntegralBounds(AccumulatorType& lower,
                                                   AccumulatorType& upper,
                                                   std::true_type) {
    typedef typename std::make_unsigned<PixelType>::type UnsignedPixelType;
    const UnsignedPixelType unsignedMaximum =
        static_cast<UnsignedPixelType>(~static_cast<UnsignedPixelType>(0));
    const PixelType pixelMaximum = static_cast<PixelType>(unsignedMaximum >> 1);
    upper = static_cast<AccumulatorType>(pixelMaximum);
    lower = static_cast<AccumulatorType>(static_cast<PixelType>(-pixelMaximum - 1));
}

template<typename PixelType, typename AccumulatorType>
__device__ void deepseekV41FlashFreeIntegralBounds(AccumulatorType& lower,
                                                   AccumulatorType& upper,
                                                   std::false_type) {
    typedef typename std::make_unsigned<PixelType>::type UnsignedPixelType;
    const UnsignedPixelType unsignedMaximum =
        static_cast<UnsignedPixelType>(~static_cast<UnsignedPixelType>(0));
    lower = AccumulatorType(0);
    upper = static_cast<AccumulatorType>(unsignedMaximum);
}

template<typename PixelType, typename AccumulatorType>
__device__ PixelType deepseekV41FlashFreeClamp(AccumulatorType value,
                                               AccumulatorType lower,
                                               AccumulatorType upper,
                                               std::true_type) {
    if (value < lower) {
        value = lower;
    }
    if (value > upper) {
        value = upper;
    }
    return static_cast<PixelType>(value);
}

template<typename PixelType, typename AccumulatorType>
__device__ PixelType deepseekV41FlashFreeClamp(AccumulatorType value,
                                               AccumulatorType lower,
                                               AccumulatorType upper,
                                               std::false_type) {
    if (value > upper) {
        value = upper;
    }
    return static_cast<PixelType>(value);
}

template<typename PixelType, typename AccumulatorType>
__device__ PixelType deepseekV41FlashFreeStoreResult(AccumulatorType value, std::true_type) {
    AccumulatorType lower = AccumulatorType(0);
    AccumulatorType upper = AccumulatorType(0);
    deepseekV41FlashFreeIntegralBounds<PixelType>(
        lower, upper, std::integral_constant<bool, std::is_signed<PixelType>::value>());
    return deepseekV41FlashFreeClamp<PixelType>(
        value,
        lower,
        upper,
        std::integral_constant<bool, std::is_signed<AccumulatorType>::value>());
}

template<typename PixelType, typename AccumulatorType>
__device__ PixelType deepseekV41FlashFreeStoreResult(AccumulatorType value, std::false_type) {
    return static_cast<PixelType>(value);
}

template<typename PixelType, typename AccumulatorType>
__global__ void deepseekV41FlashFreeConvolutionKernel(
    const PixelType* __restrict__ input,
    PixelType* __restrict__ output,
    const float* __restrict__ filter,
    int width,
    int height,
    size_t inputStride,
    size_t outputStride,
    int kernelWidth,
    int radius,
    bool useSharedMemory) {
    extern __shared__ __align__(16) unsigned char sharedStorage[];

    const int tileWidth = static_cast<int>(blockDim.x) + 2 * radius;
    const int tileHeight = static_cast<int>(blockDim.y) + 2 * radius;
    const int tileElements = tileWidth * tileHeight;

    AccumulatorType* tile = reinterpret_cast<AccumulatorType*>(sharedStorage);

    const int blockStartX = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) - radius;
    const int blockStartY = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) - radius;

    const int threadIndex = static_cast<int>(threadIdx.y) * static_cast<int>(blockDim.x) +
                            static_cast<int>(threadIdx.x);
    const int threadCount = static_cast<int>(blockDim.x) * static_cast<int>(blockDim.y);

    if (useSharedMemory) {
        for (int index = threadIndex; index < tileElements; index += threadCount) {
            const int localX = index % tileWidth;
            const int localY = index / tileWidth;
            const int globalX = blockStartX + localX;
            const int globalY = blockStartY + localY;

            AccumulatorType value = AccumulatorType(0);
            if (globalX >= 0 && globalX < width && globalY >= 0 && globalY < height) {
                value = static_cast<AccumulatorType>(
                    input[static_cast<size_t>(globalY) * inputStride +
                          static_cast<size_t>(globalX)]);
            }
            tile[index] = value;
        }

        float* sharedFilter = reinterpret_cast<float*>(tile + tileElements);
        const int filterElements = kernelWidth * kernelWidth;
        for (int index = threadIndex; index < filterElements; index += threadCount) {
            sharedFilter[index] = filter[index];
        }
        __syncthreads();
    }

    const int outputX = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                        static_cast<int>(threadIdx.x);
    const int outputY = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) +
                        static_cast<int>(threadIdx.y);
    if (outputX >= width || outputY >= height) {
        return;
    }

    AccumulatorType sum = AccumulatorType(0);
    if (useSharedMemory) {
        const float* sharedFilter = reinterpret_cast<const float*>(tile + tileElements);
        const int tileStartX = static_cast<int>(threadIdx.x);
        const int tileStartY = static_cast<int>(threadIdx.y);
        for (int filterY = 0; filterY < kernelWidth; ++filterY) {
            const int tileRow = (tileStartY + filterY) * tileWidth + tileStartX;
            const int filterRow = filterY * kernelWidth;
            for (int filterX = 0; filterX < kernelWidth; ++filterX) {
                sum += tile[tileRow + filterX] *
                       static_cast<AccumulatorType>(sharedFilter[filterRow + filterX]);
            }
        }
    } else {
        for (int filterY = 0; filterY < kernelWidth; ++filterY) {
            const int globalY = outputY - radius + filterY;
            if (globalY < 0 || globalY >= height) {
                continue;
            }
            const size_t inputRow = static_cast<size_t>(globalY) * inputStride;
            const int filterRow = filterY * kernelWidth;
            for (int filterX = 0; filterX < kernelWidth; ++filterX) {
                const int globalX = outputX - radius + filterX;
                if (globalX < 0 || globalX >= width) {
                    continue;
                }
                sum += static_cast<AccumulatorType>(
                           input[inputRow + static_cast<size_t>(globalX)]) *
                       static_cast<AccumulatorType>(filter[filterRow + filterX]);
            }
        }
    }

    output[static_cast<size_t>(outputY) * outputStride + static_cast<size_t>(outputX)] =
        deepseekV41FlashFreeStoreResult<PixelType>(
            sum, std::integral_constant<bool, std::is_integral<PixelType>::value>());
}

} // namespace deepseek_v4_1_flash_free_detail

template<typename PixelType, typename AccumulatorType>
void deepseek_v4_1_flash_free_convolution(const cuda::GpuImage<PixelType>& input,
                                          cuda::GpuImage<PixelType>& output,
                                          const float* hostKernel,
                                          size_t kernelWidth) {
    if (input.data() == nullptr || output.data() == nullptr) {
        throw std::invalid_argument(
            "deepseek_v4_1_flash_free_convolution: input and output must have allocated data.");
    }
    if (input.channels() != 1 || output.channels() != 1) {
        throw std::invalid_argument(
            "deepseek_v4_1_flash_free_convolution: only single-channel images are supported.");
    }
    if (input.rows() != output.rows() || input.cols() != output.cols()) {
        throw std::invalid_argument(
            "deepseek_v4_1_flash_free_convolution: input and output dimensions must match.");
    }
    if (input.stride() != output.stride()) {
        throw std::invalid_argument(
            "deepseek_v4_1_flash_free_convolution: input and output strides must match.");
    }
    if (input.rows() == 0 || input.cols() == 0) {
        throw std::invalid_argument(
            "deepseek_v4_1_flash_free_convolution: image dimensions must be nonzero.");
    }
    if (hostKernel == nullptr) {
        throw std::invalid_argument(
            "deepseek_v4_1_flash_free_convolution: hostKernel must not be null.");
    }
    if (kernelWidth == 0 || (kernelWidth % 2) == 0) {
        throw std::invalid_argument(
            "deepseek_v4_1_flash_free_convolution: kernelWidth must be a positive odd number.");
    }
    if (input.rows() > static_cast<size_t>(std::numeric_limits<int>::max()) ||
        input.cols() > static_cast<size_t>(std::numeric_limits<int>::max()) ||
        kernelWidth > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(
            "deepseek_v4_1_flash_free_convolution: dimensions exceed the supported range.");
    }

    const int width = static_cast<int>(input.cols());
    const int height = static_cast<int>(input.rows());
    const int filterWidth = static_cast<int>(kernelWidth);
    const int radius = filterWidth / 2;

    const dim3 block(deepseek_v4_1_flash_free_detail::kBlockWidth,
                     deepseek_v4_1_flash_free_detail::kBlockHeight);
    const dim3 grid(static_cast<unsigned int>((width + block.x - 1) / block.x),
                    static_cast<unsigned int>((height + block.y - 1) / block.y));

    const size_t tileWidth = static_cast<size_t>(block.x) + 2 * static_cast<size_t>(radius);
    const size_t tileHeight = static_cast<size_t>(block.y) + 2 * static_cast<size_t>(radius);
    const size_t tileElements = tileWidth * tileHeight;
    const size_t filterBytes =
        static_cast<size_t>(filterWidth) * static_cast<size_t>(filterWidth) * sizeof(float);
    size_t requiredSharedBytes = tileElements * sizeof(AccumulatorType) + filterBytes;

    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    int maximumSharedBytes = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&maximumSharedBytes,
                                      cudaDevAttrMaxSharedMemoryPerBlock,
                                      device));

    const bool useSharedMemory = requiredSharedBytes <= static_cast<size_t>(maximumSharedBytes);
    if (!useSharedMemory) {
        requiredSharedBytes = 0;
    }

    deepseek_v4_1_flash_free_detail::deepseekV41FlashFreeDeviceBuffer deviceFilter;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(deviceFilter.address()), filterBytes));
    CUDA_CHECK(
        cudaMemcpy(deviceFilter.get(), hostKernel, filterBytes, cudaMemcpyHostToDevice));

    deepseek_v4_1_flash_free_detail::deepseekV41FlashFreeConvolutionKernel<
        PixelType, AccumulatorType><<<grid, block, requiredSharedBytes>>>(
        input.data(),
        output.data(),
        deviceFilter.get(),
        width,
        height,
        input.stride(),
        output.stride(),
        filterWidth,
        radius,
        useSharedMemory);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(deviceFilter.release()));
}

} // namespace deepseek_v4_1_flash_free

namespace nemotron_3_5_super_vl_free {

// Generator metadata:
// - Generator model: Nemotron 3.5 Super VL Free
// - Generator runtime: OpenCode
// - Underlying model identifier: Not exposed
// - Generation date: 2026-12-13
static const char* const kGeneratorModel = "Nemotron 3.5 Super VL Free";
static const char* const kGeneratorRuntime = "OpenCode";
static const char* const kUnderlyingModel = "Not exposed";
static const char* const kGenerationDate = "2026-12-13";

namespace nemotron_3_5_super_vl_free_detail {

constexpr int kBlockWidth = 16;
constexpr int kBlockHeight = 16;

// Clamp an accumulated value to the representable range of an integral pixel
// type, then convert. Floating-point pixel types are converted directly.
template<typename PixelType, typename AccumulatorType>
__device__ PixelType nemotronStoreResult(AccumulatorType value, std::true_type) {
    const AccumulatorType lower =
        static_cast<AccumulatorType>(std::numeric_limits<PixelType>::min());
    const AccumulatorType upper =
        static_cast<AccumulatorType>(std::numeric_limits<PixelType>::max());
    AccumulatorType clamped = value;
    if (clamped < lower) {
        clamped = lower;
    }
    if (clamped > upper) {
        clamped = upper;
    }
    return static_cast<PixelType>(clamped);
}

template<typename PixelType, typename AccumulatorType>
__device__ PixelType nemotronStoreResult(AccumulatorType value, std::false_type) {
    return static_cast<PixelType>(value);
}

// Independent convolution strategy: the filter is loaded once per block into
// shared memory, and each thread gathers its input pixels directly from global
// memory with zero-padding boundary handling. No input tile is used, which
// keeps the design distinct from tiling-based approaches.
template<typename PixelType, typename AccumulatorType>
__global__ void nemotronConvolutionKernel(
    const PixelType* __restrict__ input,
    PixelType* __restrict__ output,
    const float* __restrict__ filter,
    int width,
    int height,
    size_t inputStride,
    size_t outputStride,
    int kernelWidth,
    int radius) {
    extern __shared__ float sharedFilter[];

    const int filterElements = kernelWidth * kernelWidth;
    const int threadIndex = static_cast<int>(threadIdx.y) * static_cast<int>(blockDim.x) +
                            static_cast<int>(threadIdx.x);
    const int threadCount = static_cast<int>(blockDim.x) * static_cast<int>(blockDim.y);

    // Cooperatively load the filter into shared memory.
    for (int index = threadIndex; index < filterElements; index += threadCount) {
        sharedFilter[index] = filter[index];
    }
    __syncthreads();

    const int outputX = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                        static_cast<int>(threadIdx.x);
    const int outputY = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) +
                        static_cast<int>(threadIdx.y);
    if (outputX >= width || outputY >= height) {
        return;
    }

    AccumulatorType sum = AccumulatorType(0);
    for (int filterY = 0; filterY < kernelWidth; ++filterY) {
        const int globalY = outputY - radius + filterY;
        if (globalY < 0 || globalY >= height) {
            continue;
        }
        const size_t inputRow = static_cast<size_t>(globalY) * inputStride;
        const int filterRow = filterY * kernelWidth;
        for (int filterX = 0; filterX < kernelWidth; ++filterX) {
            const int globalX = outputX - radius + filterX;
            if (globalX < 0 || globalX >= width) {
                continue;
            }
            sum += static_cast<AccumulatorType>(
                       input[inputRow + static_cast<size_t>(globalX)]) *
                   static_cast<AccumulatorType>(sharedFilter[filterRow + filterX]);
        }
    }

    output[static_cast<size_t>(outputY) * outputStride + static_cast<size_t>(outputX)] =
        nemotronStoreResult<PixelType, AccumulatorType>(
            sum, std::integral_constant<bool, std::is_integral<PixelType>::value>());
}

} // namespace nemotron_3_5_super_vl_free_detail

template<typename PixelType, typename AccumulatorType>
void nemotron_3_5_super_vl_free_convolution(const cuda::GpuImage<PixelType>& input,
                                            cuda::GpuImage<PixelType>& output,
                                            const float* hostKernel,
                                            size_t kernelWidth) {
    if (input.data() == nullptr || output.data() == nullptr) {
        throw std::invalid_argument(
            "nemotron_3_5_super_vl_free_convolution: input and output must have allocated data.");
    }
    if (input.channels() != 1 || output.channels() != 1) {
        throw std::invalid_argument(
            "nemotron_3_5_super_vl_free_convolution: only single-channel images are supported.");
    }
    if (input.rows() != output.rows() || input.cols() != output.cols()) {
        throw std::invalid_argument(
            "nemotron_3_5_super_vl_free_convolution: input and output dimensions must match.");
    }
    if (input.stride() != output.stride()) {
        throw std::invalid_argument(
            "nemotron_3_5_super_vl_free_convolution: input and output strides must match.");
    }
    if (input.rows() == 0 || input.cols() == 0) {
        throw std::invalid_argument(
            "nemotron_3_5_super_vl_free_convolution: image dimensions must be nonzero.");
    }
    if (hostKernel == nullptr) {
        throw std::invalid_argument(
            "nemotron_3_5_super_vl_free_convolution: hostKernel must not be null.");
    }
    if (kernelWidth == 0 || (kernelWidth % 2) == 0) {
        throw std::invalid_argument(
            "nemotron_3_5_super_vl_free_convolution: kernelWidth must be a positive odd number.");
    }
    if (input.rows() > static_cast<size_t>(std::numeric_limits<int>::max()) ||
        input.cols() > static_cast<size_t>(std::numeric_limits<int>::max()) ||
        kernelWidth > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(
            "nemotron_3_5_super_vl_free_convolution: dimensions exceed the supported range.");
    }

    const int width = static_cast<int>(input.cols());
    const int height = static_cast<int>(input.rows());
    const int filterWidth = static_cast<int>(kernelWidth);
    const int radius = filterWidth / 2;

    const dim3 block(nemotron_3_5_super_vl_free_detail::kBlockWidth,
                     nemotron_3_5_super_vl_free_detail::kBlockHeight);
    const dim3 grid(static_cast<unsigned int>((width + block.x - 1) / block.x),
                    static_cast<unsigned int>((height + block.y - 1) / block.y));

    const size_t filterBytes =
        static_cast<size_t>(filterWidth) * static_cast<size_t>(filterWidth) * sizeof(float);
    const size_t requiredSharedBytes = filterBytes;

    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    int maximumSharedBytes = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&maximumSharedBytes,
                                      cudaDevAttrMaxSharedMemoryPerBlock,
                                      device));
    if (requiredSharedBytes > static_cast<size_t>(maximumSharedBytes)) {
        throw std::runtime_error(
            "nemotron_3_5_super_vl_free_convolution: filter too large for device shared memory.");
    }

    float* deviceFilter = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&deviceFilter), filterBytes));
    CUDA_CHECK(
        cudaMemcpy(deviceFilter, hostKernel, filterBytes, cudaMemcpyHostToDevice));

    nemotron_3_5_super_vl_free_detail::nemotronConvolutionKernel<
        PixelType, AccumulatorType><<<grid, block, requiredSharedBytes>>>(
        input.data(),
        output.data(),
        deviceFilter,
        width,
        height,
        input.stride(),
        output.stride(),
        filterWidth,
        radius);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(deviceFilter));
}

} // namespace nemotron_3_5_super_vl_free
} // namespace llm