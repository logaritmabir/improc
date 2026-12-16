#ifdef BUILD_WITH_CUDA

#include "gpu_demos.hpp"

#include "cuda/gpu_filters.cuh"
#include "cuda/gpu_image.cuh"
#include "cuda/gpu_utils.cuh"
#include "cuda/llm_kernels.cuh"
#include "cuda/npp/npp_filters.cuh"
#include "pnm_funcs.hpp"
#include "pfm_funcs.hpp"
#include "image_conversion.hpp"

void warmUpGpu() {
    const size_t elementCount = 1024 * 1024;
    cuda::GpuImage<float> scratch(1024, 1024, 1);

    for (int iteration = 0; iteration < 3; ++iteration) {
        cuda::launchGpuWarmupKernel(scratch.data(), elementCount);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
}

void runConvolutionDemo(const Image<uint8_t>& sampleImage) {
    Image<uint8_t> convolutionImage = sampleImage;
    cuda::GpuImage<uint8_t> input(sampleImage);
    cuda::GpuImage<uint8_t> output(sampleImage);
    input.upload(sampleImage);

    const uint8_t kernel[] = {1, 2, 1, 2, 4, 2, 1, 2, 1};
    cuda::convolve<uint8_t, uint8_t, uint32_t>(input, output, kernel, 3, 16);
    output.download(convolutionImage);
    savePNM("../images/outputs/ConvolutionDemo.pgm", convolutionImage, PNMFormat::P5);
}

void runNppConvolutionDemo(const Image<uint8_t>& sampleImage) {
    Image<uint8_t> nppConvolutionImage = sampleImage;
    cuda::GpuImage<uint8_t> nppInput(sampleImage);
    cuda::GpuImage<uint8_t> nppOutput(sampleImage);
    nppInput.upload(sampleImage);

    const float nppKernel[] = {0.0625f, 0.1250f, 0.0625f, 0.1250f, 0.2500f, 0.1250f, 0.0625f, 0.1250f, 0.0625f};
    cuda::npp::convolution(nppInput, nppOutput, nppKernel, 3);
    nppOutput.download(nppConvolutionImage);
    savePNM("../images/outputs/NppConvolutionDemo.pgm", nppConvolutionImage, PNMFormat::P5);
}

void runNppConvolutionDemoFloat(const Image<uint8_t>& sampleImage){
    Image<float> nppConvolutionImageFloat = convertImageTypeAndRange<uint8_t, float>(sampleImage, 0, 255, 0, 1);

    cuda::GpuImage<float> input(nppConvolutionImageFloat);
    cuda::GpuImage<float> output(nppConvolutionImageFloat);
    input.upload(nppConvolutionImageFloat);

    const float kernel[] = {0.0625f, 0.1250f, 0.0625f, 0.1250f, 0.2500f, 0.1250f, 0.0625f, 0.1250f, 0.0625f};

    cuda::npp::convolution(input, output, kernel, 3);
    output.download(nppConvolutionImageFloat);
    savePFM("../images/outputs/NppConvolutionDemoFloat.pfm", nppConvolutionImageFloat);
}

void runConvolutionDemoFloat(const Image<uint8_t>& sampleImage){
    Image<float> convolutionImageFloat = convertImageTypeAndRange<uint8_t, float>(sampleImage, 0, 255, 0, 1);

    cuda::GpuImage<float> input(convolutionImageFloat);
    cuda::GpuImage<float> output(convolutionImageFloat);
    input.upload(convolutionImageFloat);

    const float kernel[] = {0.0625f, 0.1250f, 0.0625f, 0.1250f, 0.2500f, 0.1250f, 0.0625f, 0.1250f, 0.0625f};
    cuda::convolve<float, float, float>(input, output,kernel, 3);
    output.download(convolutionImageFloat);
    savePFM("../images/outputs/ConvolutionDemoFloat.pfm", convolutionImageFloat);
}

void run_deepseek_v4_1_flash_free_convolution_demo(const Image<uint8_t>& sampleImage) {
    Image<float> demoImage = convertImageTypeAndRange<uint8_t, float>(sampleImage, 0, 255, 0, 1);
    cuda::GpuImage<float> input(demoImage);
    cuda::GpuImage<float> output(demoImage);
    input.upload(demoImage);

    const float kernel[] = {0.0625f, 0.1250f, 0.0625f,
                            0.1250f, 0.2500f, 0.1250f,
                            0.0625f, 0.1250f, 0.0625f};
    llm::deepseek_v4_1_flash_free::deepseek_v4_1_flash_free_convolution<float, float>(
        input, output, kernel, 3);
    output.download(demoImage);
    savePFM("../images/outputs/DeepseekV4_1FlashFreeConvolutionDemo.pfm", demoImage);
}

void run_llama_3_1_convolution_demo(const Image<uint8_t>& sampleImage) {
    Image<float> demoImage = convertImageTypeAndRange<uint8_t, float>(sampleImage, 0, 255, 0, 1);
    cuda::GpuImage<float> input(demoImage);
    cuda::GpuImage<float> output(demoImage);
    input.upload(demoImage);

    const float kernel[] = {0.0625f, 0.1250f, 0.0625f,
                            0.1250f, 0.2500f, 0.1250f,
                            0.0625f, 0.1250f, 0.0625f};
    llm::llama_3_1::llama_3_1_convolution<float, float>(
        input, output, kernel, 3);
    output.download(demoImage);
    savePFM("../images/outputs/Llama3_1ConvolutionDemo.pfm", demoImage);
}

void run_nemotron_3_ultra_convolution_demo(const Image<uint8_t>& sampleImage) {
    Image<float> demoImage = convertImageTypeAndRange<uint8_t, float>(sampleImage, 0, 255, 0, 1);
    cuda::GpuImage<float> input(demoImage);
    cuda::GpuImage<float> output(demoImage);
    input.upload(demoImage);

    const float kernel[] = {0.0625f, 0.1250f, 0.0625f,
                            0.1250f, 0.2500f, 0.1250f,
                            0.0625f, 0.1250f, 0.0625f};
    llm::nemotron_3_ultra::nemotron_3_ultra_convolution<float, float>(
        input, output, kernel, 3);
    output.download(demoImage);
    savePFM("../images/outputs/Nemotron3UltraConvolutionDemo.pfm", demoImage);
}

void runGpuDemos(const Image<uint8_t>& sampleImage) {
    warmUpGpu();
    runConvolutionDemo(sampleImage);
    runConvolutionDemoFloat(sampleImage);
    runNppConvolutionDemo(sampleImage);
    runNppConvolutionDemoFloat(sampleImage);
    run_deepseek_v4_1_flash_free_convolution_demo(sampleImage);
    run_llama_3_1_convolution_demo(sampleImage);
    run_nemotron_3_ultra_convolution_demo(sampleImage);
}
#endif  // BUILD_WITH_CUDA