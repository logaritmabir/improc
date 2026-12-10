#include <gtest/gtest.h>
#include "image_conversion.hpp"
#include <cstdint>
#include <limits>

TEST(ImageConversionTest, ExtractChannel) {
    Image<uint8_t> rgb(5, 5, 3);
    rgb.fill(100);
    rgb(0, 0, 0) = 255;
    rgb(0, 0, 1) = 128;
    rgb(0, 0, 2) = 64;

    Image<uint8_t> redChannel(5, 5, 1);
    extractChannel(rgb, redChannel, 0);

    EXPECT_EQ(redChannel(0, 0, 0), 255);
    EXPECT_EQ(redChannel(1, 1, 0), 100);
}

TEST(ImageConversionTest, ExtractChannelRejectsNonRgbImage) {
    Image<uint8_t> grayscale(5, 5, 1);
    Image<uint8_t> output(5, 5, 1);
    EXPECT_THROW(extractChannel(grayscale, output, 0), std::invalid_argument);
}

TEST(ImageConversionTest, ExtractChannelRejectsInvalidChannel) {
    Image<uint8_t> rgb(5, 5, 3);
    Image<uint8_t> output(5, 5, 1);
    EXPECT_THROW(extractChannel(rgb, output, 3), std::invalid_argument);
}

TEST(ImageConversionTest, RgbToGrayscale) {
    Image<uint8_t> rgb(2, 2, 3);
    rgb(0, 0, 0) = 255;
    rgb(0, 0, 1) = 0;
    rgb(0, 0, 2) = 0;

    Image<uint8_t> gray(2, 2, 1);
    rgbToGrayscale(rgb, gray);

    EXPECT_EQ(gray(0, 0, 0), 76);
}

TEST(ImageConversionTest, RgbToGrayscaleRejectsNonRgbImage) {
    Image<uint8_t> grayscale(5, 5, 1);
    Image<uint8_t> output(5, 5, 1);
    EXPECT_THROW(rgbToGrayscale(grayscale, output), std::invalid_argument);
}

TEST(ImageConversionTest, ConvertImageTypeCastsPixelValuesWithoutScaling) {
    Image<uint8_t> input(1, 2, 1);
    input(0, 0) = 255;
    input(0, 1) = 17;
    Image<float> output(1, 2, 1);

    convertImageType(input, output);

    EXPECT_FLOAT_EQ(output(0, 0), 255.0f);
    EXPECT_FLOAT_EQ(output(0, 1), 17.0f);
}

TEST(ImageConversionTest, ConvertImageTypeRejectsMismatchedDimensionsBeforeWriting) {
    Image<uint8_t> input(2, 2, 1);
    input.fill(10);
    Image<float> output(1, 2, 1);
    output.fill(99.0f);

    EXPECT_THROW(convertImageType(input, output), std::invalid_argument);
    EXPECT_FLOAT_EQ(output(0, 0), 99.0f);
    EXPECT_FLOAT_EQ(output(0, 1), 99.0f);
}

TEST(ImageConversionTest, ConvertImageTypeRejectsMismatchedChannels) {
    Image<uint8_t> input(1, 1, 3);
    Image<float> output(1, 1, 1);

    EXPECT_THROW(convertImageType(input, output), std::invalid_argument);
}

TEST(ImageConversionTest, ConvertImageTypeAndRangeNormalizesUint8ToUnitFloatRange) {
    Image<uint8_t> input(1, 3, 1);
    input(0, 0) = 0;
    input(0, 1) = 128;
    input(0, 2) = 255;
    Image<float> output = convertImageTypeAndRange<uint8_t, float>(input, 0, 255, 0, 1);

    EXPECT_EQ(output.rows(), input.rows());
    EXPECT_EQ(output.cols(), input.cols());
    EXPECT_EQ(output.channels(), input.channels());
    EXPECT_FLOAT_EQ(output(0, 0), 0.0f);
    EXPECT_NEAR(output(0, 1), 128.0f / 255.0f, 1e-6f);
    EXPECT_FLOAT_EQ(output(0, 2), 1.0f);
}

TEST(ImageConversionTest, ConvertImageTypeAndRangeDenormalizesAndClampsToUint8) {
    Image<float> input(1, 4, 1);
    input(0, 0) = 0.0f;
    input(0, 1) = 0.5f;
    input(0, 2) = 1.5f;
    input(0, 3) = -0.5f;
    Image<uint8_t> output = convertImageTypeAndRange<float, uint8_t>(input, 0, 1, 0, 255);

    EXPECT_EQ(output(0, 0), 0);
    EXPECT_EQ(output(0, 1), 128);
    EXPECT_EQ(output(0, 2), 255);
    EXPECT_EQ(output(0, 3), 0);
}

TEST(ImageConversionTest, ConvertImageTypeAndRangeRejectsInvalidRanges) {
    Image<uint8_t> input(1, 1, 1);
    input(0, 0) = 128;
    EXPECT_THROW(
        (convertImageTypeAndRange<uint8_t, float>(input, 1, 1, 0, 1)), std::invalid_argument);
}

TEST(ImageConversionTest, ConvertImageTypeAndRangePreservesInputMetadata) {
    Image<uint8_t> input(2, 3, 2);
    input.fill(128);

    Image<float> output = convertImageTypeAndRange<uint8_t, float>(input, 0, 255, 0, 1);

    EXPECT_EQ(output.rows(), input.rows());
    EXPECT_EQ(output.cols(), input.cols());
    EXPECT_EQ(output.channels(), input.channels());
}

TEST(ImageConversionTest, ConvertImageTypeAndRangePreservesEmptyInput) {
    Image<uint8_t> input;

    Image<float> output = convertImageTypeAndRange<uint8_t, float>(input, 0, 255, 0, 1);

    EXPECT_TRUE(output.empty());
}

TEST(ImageConversionTest, ConvertImageTypeAndRangeRejectsNaNForIntegerOutput) {
    Image<float> input(1, 2, 1);
    input(0, 0) = 0.5f;
    input(0, 1) = std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(
        (convertImageTypeAndRange<float, uint8_t>(input, 0, 1, 0, 255)), std::invalid_argument);
}
