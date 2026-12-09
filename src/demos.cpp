#include "demos.hpp"

#include <array>

#include "filters.hpp"
#include "image_conversion.hpp"
#include "morph.hpp"
#include "pfm_funcs.hpp"
#include "pnm_funcs.hpp"
#include "point_ops.hpp"

namespace {

template<typename PixelType>
Image<PixelType> makeImageLike(const Image<PixelType>& source) {
    return Image<PixelType>(source.rows(), source.cols(), source.channels());
}

void saveDemoImage(const char* path, const Image<uint8_t>& image) {
    savePNM(path, image, PNMFormat::P5);
}

void runGaussianBlurDemo(const Image<uint8_t>& input) {
    Image<uint8_t> output = input;
    gaussianBlur(input, output, 0.3f);
    saveDemoImage("../images/outputs/gaussianBlur_img.pgm", output);
}

void runDefaultGaussianBlurDemo(const Image<uint8_t>& input) {
    Image<uint8_t> output = input;
    gaussianBlur(input, output);
    saveDemoImage("../images/outputs/gaussianBlur_without_sigma_img.pgm", output);
}

void runMedianFilterDemo(const Image<uint8_t>& input) {
    Image<uint8_t> output = input;
    medianFilter(input, output, 3);
    saveDemoImage("../images/outputs/medianFilter_img.pgm", output);
}

void runInvertDemo(const Image<uint8_t>& input) {
    Image<uint8_t> output = input;
    invert(input, output, uint8_t{0}, uint8_t{255});
    saveDemoImage("../images/outputs/inverted_img.pgm", output);
}

Image<uint8_t> runThresholdDemo(const Image<uint8_t>& input) {
    Image<uint8_t> output = input;
    threshold(input, output, uint8_t{128}, uint8_t{0}, uint8_t{255});
    saveDemoImage("../images/outputs/threshold_img.pgm", output);
    return output;
}

void runSharpeningDemo(const Image<uint8_t>& input) {
    Image<uint8_t> output = input;
    sharpeningFilter(input, output);
    saveDemoImage("../images/outputs/sharpening_img.pgm", output);
}

void runLaplacianDemo(const Image<uint8_t>& input) {
    Image<uint8_t> output = input;
    laplacianFilter(input, output);
    saveDemoImage("../images/outputs/laplacian_img.pgm", output);
}

void runErodeDemo(const Image<uint8_t>& input, const Image<uint8_t>& outputSeed) {
    Image<uint8_t> output = outputSeed;
    erode(input, output, 3);
    saveDemoImage("../images/outputs/eroded_img.pgm", output);
}

void runDilateDemo(const Image<uint8_t>& input, const Image<uint8_t>& outputSeed) {
    Image<uint8_t> output = outputSeed;
    dilate(input, output, 3);
    saveDemoImage("../images/outputs/dilated_img.pgm", output);
}

void runOpenDemo(const Image<uint8_t>& input, const Image<uint8_t>& outputSeed) {
    Image<uint8_t> output = outputSeed;
    open(input, output, 3);
    saveDemoImage("../images/outputs/opened_img.pgm", output);
}

void runCloseDemo(const Image<uint8_t>& input, const Image<uint8_t>& outputSeed) {
    Image<uint8_t> output = outputSeed;
    close(input, output, 3);
    saveDemoImage("../images/outputs/closed_img.pgm", output);
}

void runMorphologicalGradientDemo(
    const Image<uint8_t>& input, const Image<uint8_t>& outputSeed) {
    Image<uint8_t> output = outputSeed;
    morphologicalGradient(input, output, 3);
    saveDemoImage("../images/outputs/morphGradient_img.pgm", output);
}

void runTopHatDemo(const Image<uint8_t>& input) {
    Image<uint8_t> output = input;
    topHat(input, output, 3);
    saveDemoImage("../images/outputs/topHat_img.pgm", output);
}

void runBottomHatDemo(const Image<uint8_t>& input) {
    Image<uint8_t> output = input;
    bottomHat(input, output, 3);
    saveDemoImage("../images/outputs/bottomHat_img.pgm", output);
}

void runHistogramEqualizationDemo(const Image<uint8_t>& input) {
    Image<uint8_t> output = input;
    histogramEqualization(input, output);
    saveDemoImage("../images/outputs/histogramEqualized_img.pgm", output);
}

Image<float> convertToNormalizedFloat(const Image<uint8_t>& input) {
    Image<float> output(input.rows(), input.cols(), input.channels());
    convertImageRange(input, output, 0, 255, 0, 1);
    return output;
}

void runImageRangeConversionDemo(const Image<uint8_t>& input) {
    Image<float> normalized = convertToNormalizedFloat(input);
    Image<uint8_t> output = makeImageLike(input);
    convertImageRange(normalized, output, 0, 1, 0, 255);
    saveDemoImage("../images/outputs/convertion_img.pgm", output);
}

void runFloatConvolutionDemo(const Image<uint8_t>& input) {
    Image<float> normalized = convertToNormalizedFloat(input);
    Image<float> filtered = normalized;
    const std::array<std::array<float, 3>, 3> kernel = {{
        {{0.0625f, 0.1250f, 0.0625f}},
        {{0.1250f, 0.2500f, 0.1250f}},
        {{0.0625f, 0.1250f, 0.0625f}},
    }};
    convolve<float, float, 3, double>(normalized, filtered, kernel);

    savePFM("../images/outputs/converted_float_convolution_img.pfm", filtered);

    Image<uint8_t> output = input;
    convertImageRange(filtered, output, 0, 1, 0, 255);
    saveDemoImage("../images/outputs/converted_float_convolution_img.pgm", output);
}

} // namespace

void runCpuDemos(const Image<uint8_t>& sampleImage, const Image<uint8_t>& whiteSampleImage) {
    runGaussianBlurDemo(sampleImage);
    runDefaultGaussianBlurDemo(sampleImage);
    runMedianFilterDemo(sampleImage);
    runInvertDemo(sampleImage);
    const Image<uint8_t> thresholdImage = runThresholdDemo(sampleImage);
    runSharpeningDemo(sampleImage);
    runLaplacianDemo(sampleImage);
    runErodeDemo(sampleImage, thresholdImage);
    runDilateDemo(sampleImage, thresholdImage);
    runOpenDemo(sampleImage, thresholdImage);
    runCloseDemo(sampleImage, thresholdImage);
    runMorphologicalGradientDemo(sampleImage, thresholdImage);
    runTopHatDemo(sampleImage);
    runBottomHatDemo(sampleImage);
    runHistogramEqualizationDemo(whiteSampleImage);
    runImageRangeConversionDemo(sampleImage);
    runFloatConvolutionDemo(sampleImage);
}
