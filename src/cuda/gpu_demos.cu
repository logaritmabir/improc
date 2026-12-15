#ifdef BUILD_WITH_CUDA

#include "gpu_demos.hpp"

#include "cuda/gpu_filters.cuh"
#include "cuda/gpu_image.cuh"
#include "cuda/llm_kernels.cuh"
#include "cuda/npp/npp_filters.cuh"
#include "pnm_funcs.hpp"
#include "pfm_funcs.hpp"
#include "image_conversion.hpp"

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
    Image<float> image =
        convertImageTypeAndRange<uint8_t, float>(sampleImage, 0, 255, 0, 1);
    cuda::GpuImage<float> input(image);
    cuda::GpuImage<float> output(image);
    input.upload(image);

    const float hostKernel[] = {
        0.0625f, 0.1250f, 0.0625f, 0.1250f, 0.2500f, 0.1250f, 0.0625f, 0.1250f, 0.0625f};
    const size_t kernelWidth = 3;
    llm::deepseek_v4_1_flash_free::deepseek_v4_1_flash_free_convolution<float, float>(
        input, output, hostKernel, kernelWidth);
    output.download(image);
    savePFM("../images/outputs/DeepseekV41FlashFreeConvolutionDemo.pfm", image);
}

void run_nemotron_3_5_super_vl_free_convolution_demo(const Image<uint8_t>& sampleImage) {
    Image<float> image =
        convertImageTypeAndRange<uint8_t, float>(sampleImage, 0, 255, 0, 1);
    cuda::GpuImage<float> input(image);
    cuda::GpuImage<float> output(image);
    input.upload(image);

    const float hostKernel[] = {
        0.0625f, 0.1250f, 0.0625f, 0.1250f, 0.2500f, 0.1250f, 0.0625f, 0.1250f, 0.0625f};
    const size_t kernelWidth = 3;
    llm::nemotron_3_5_super_vl_free::nemotron_3_5_super_vl_free_convolution<float, float>(
        input, output, hostKernel, kernelWidth);
    output.download(image);
    savePFM("../images/outputs/Nemotron35SuperVLFreeConvolutionDemo.pfm", image);
}

void runGpuDemos(const Image<uint8_t>& sampleImage) {
    runConvolutionDemo(sampleImage);
    runConvolutionDemoFloat(sampleImage);
    runNppConvolutionDemo(sampleImage);
    runNppConvolutionDemoFloat(sampleImage);
    run_deepseek_v4_1_flash_free_convolution_demo(sampleImage);
    run_nemotron_3_5_super_vl_free_convolution_demo(sampleImage);
}
#endif  // BUILD_WITH_CUDA