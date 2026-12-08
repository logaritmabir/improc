#include "demos.hpp"

#include <array>

#include "filters.hpp"
#include "image_conversion.hpp"
#include "morph.hpp"
#include "pnm_funcs.hpp"
#include "point_ops.hpp"

void runCpuDemos(
    const Image<uint8_t>& sampleImage, const Image<uint8_t>& whiteSampleImage) {
    Image<uint8_t> gaussianBlurImage = sampleImage;
    Image<uint8_t> gaussianBlurWithoutSigmaImage = sampleImage;
    gaussianBlur(sampleImage, gaussianBlurWithoutSigmaImage);
    gaussianBlur(sampleImage, gaussianBlurImage, 0.3f);

    Image<uint8_t> medianFilterImage = sampleImage;
    medianFilter(sampleImage, medianFilterImage, 3);

    Image<uint8_t> invertedImage = sampleImage;
    invert(sampleImage, invertedImage, uint8_t{0}, uint8_t{255});

    Image<uint8_t> thresholdImage = sampleImage;
    threshold(sampleImage, thresholdImage, uint8_t{128}, uint8_t{0}, uint8_t{255});

    Image<uint8_t> sharpeningImage = sampleImage;
    sharpeningFilter(sampleImage, sharpeningImage);

    Image<uint8_t> laplacianImage = sampleImage;
    laplacianFilter(sampleImage, laplacianImage);

    Image<uint8_t> erodedImage = thresholdImage;
    erode(sampleImage, erodedImage, 3);

    Image<uint8_t> dilatedImage = thresholdImage;
    dilate(sampleImage, dilatedImage, 3);

    Image<uint8_t> openedImage = thresholdImage;
    open(sampleImage, openedImage, 3);

    Image<uint8_t> closedImage = thresholdImage;
    close(sampleImage, closedImage, 3);

    Image<uint8_t> morphGradientImage = thresholdImage;
    morphologicalGradient(sampleImage, morphGradientImage, 3);

    Image<uint8_t> topHatImage = sampleImage;
    topHat(sampleImage, topHatImage, 3);

    Image<uint8_t> bottomHatImage = sampleImage;
    bottomHat(sampleImage, bottomHatImage, 3);

    Image<uint8_t> histogramEqualizedImage = whiteSampleImage;
    histogramEqualization(whiteSampleImage, histogramEqualizedImage);

    Image<float> sampleImageFloat(sampleImage.rows(), sampleImage.cols(), sampleImage.channels());
    Image<uint8_t> convertedImage(sampleImage.rows(), sampleImage.cols(), sampleImage.channels());
    convertImageRange(sampleImage, sampleImageFloat, 0, 255, 0, 1);
    convertImageRange(sampleImageFloat, convertedImage, 0, 1, 0, 255);

    Image<float> floatConvolutionImage = sampleImageFloat;
    const std::array<std::array<float, 3>, 3> floatKernel = {{
        {{0.0625f, 0.1250f, 0.0625f}},
        {{0.1250f, 0.2500f, 0.1250f}},
        {{0.0625f, 0.1250f, 0.0625f}},
    }};
    convolve<float, float, 3, double>(sampleImageFloat, floatConvolutionImage, floatKernel);

    Image<uint8_t> convertedFloatConvolutionImage = sampleImage;
    convertImageRange(floatConvolutionImage, convertedFloatConvolutionImage, 0, 1, 0, 255);

    savePNM("../images/outputs/gaussianBlur_img.pgm", gaussianBlurImage, PNMFormat::P5);
    savePNM("../images/outputs/gaussianBlur_without_sigma_img.pgm", gaussianBlurWithoutSigmaImage, PNMFormat::P5);
    savePNM("../images/outputs/medianFilter_img.pgm", medianFilterImage, PNMFormat::P5);
    savePNM("../images/outputs/inverted_img.pgm", invertedImage, PNMFormat::P5);
    savePNM("../images/outputs/threshold_img.pgm", thresholdImage, PNMFormat::P5);
    savePNM("../images/outputs/sharpening_img.pgm", sharpeningImage, PNMFormat::P5);
    savePNM("../images/outputs/laplacian_img.pgm", laplacianImage, PNMFormat::P5);
    savePNM("../images/outputs/eroded_img.pgm", erodedImage, PNMFormat::P5);
    savePNM("../images/outputs/dilated_img.pgm", dilatedImage, PNMFormat::P5);
    savePNM("../images/outputs/opened_img.pgm", openedImage, PNMFormat::P5);
    savePNM("../images/outputs/closed_img.pgm", closedImage, PNMFormat::P5);
    savePNM("../images/outputs/morphGradient_img.pgm", morphGradientImage, PNMFormat::P5);
    savePNM("../images/outputs/topHat_img.pgm", topHatImage, PNMFormat::P5);
    savePNM("../images/outputs/bottomHat_img.pgm", bottomHatImage, PNMFormat::P5);
    savePNM("../images/outputs/histogramEqualized_img.pgm", histogramEqualizedImage, PNMFormat::P5);
    savePNM("../images/outputs/convertion_img.pgm", convertedImage, PNMFormat::P5);
    savePNM("../images/outputs/converted_float_convolution_img.pgm", convertedFloatConvolutionImage, PNMFormat::P5);
}
