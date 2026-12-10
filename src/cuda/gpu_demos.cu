#ifdef BUILD_WITH_CUDA

#include "gpu_demos.hpp"

#include "cuda/gpu_filters.cuh"
#include "cuda/gpu_image.cuh"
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
    savePNM("../images/outputs/h_convolution_img.pgm", convolutionImage, PNMFormat::P5);
}

void runNppConvolutionDemo(const Image<uint8_t>& sampleImage) {
    Image<uint8_t> nppConvolutionImage = sampleImage;
    cuda::GpuImage<uint8_t> nppInput(sampleImage);
    cuda::GpuImage<uint8_t> nppOutput(sampleImage);
    nppInput.upload(sampleImage);

    const float nppKernel[] = {0.0625f, 0.1250f, 0.0625f, 0.1250f, 0.2500f, 0.1250f, 0.0625f, 0.1250f, 0.0625f};
    cuda::npp::convolution(nppInput, nppOutput, nppKernel, 3);
    nppOutput.download(nppConvolutionImage);
    savePNM("../images/outputs/h_npp_convolution_img.pgm", nppConvolutionImage, PNMFormat::P5);
}

void runConvolutionDemoFloat(const Image<uint8_t>& sampleImage){
    Image<float> convolutionImageFloat = convertImageTypeAndRange<uint8_t, float>(sampleImage, 0, 255, 0, 1);

    cuda::GpuImage<float> input(convolutionImageFloat);
    cuda::GpuImage<float> output(convolutionImageFloat);
    input.upload(convolutionImageFloat);

    const float kernel[] = {0.0625f, 0.1250f, 0.0625f, 0.1250f, 0.2500f, 0.1250f, 0.0625f, 0.1250f, 0.0625f};
    cuda::convolve<float, float, double>(input, output,kernel, 3);
    output.download(convolutionImageFloat);
    savePFM("../images/outputs/convolutionImageFloat.pfm", convolutionImageFloat);
}



void runGpuDemos(const Image<uint8_t>& sampleImage) {
    runConvolutionDemo(sampleImage);
    runConvolutionDemoFloat(sampleImage);
    runNppConvolutionDemo(sampleImage);
}
#endif  // BUILD_WITH_CUDA