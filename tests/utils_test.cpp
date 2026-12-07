#include <gtest/gtest.h>
#include "utils.hpp"
#include "image.hpp"
#include <cstdint>
#include <limits>

class ClampTest : public ::testing::Test {};

TEST_F(ClampTest, ClampWithinRange) {
    EXPECT_EQ(clamp(5, 0, 10), 5);
    EXPECT_EQ(clamp(0, 0, 10), 0);
    EXPECT_EQ(clamp(10, 0, 10), 10);
}

TEST_F(ClampTest, ClampBelowMin) { EXPECT_EQ(clamp(-5, 0, 10), 0); }

TEST_F(ClampTest, ClampAboveMax) { EXPECT_EQ(clamp(15, 0, 10), 10); }

TEST_F(ClampTest, ClampFloat) {
    EXPECT_EQ(clamp(5.5f, 0.0f, 10.0f), 5.5f);
    EXPECT_EQ(clamp(-1.0f, 0.0f, 10.0f), 0.0f);
    EXPECT_EQ(clamp(11.0f, 0.0f, 10.0f), 10.0f);
}

TEST_F(ClampTest, ClampUint8) {
    EXPECT_EQ(clamp<uint8_t>(100, 0, 255), 100);
    EXPECT_EQ(clamp<uint8_t>(0, 0, 255), 0);
    EXPECT_EQ(clamp<uint8_t>(255, 0, 255), 255);
}

TEST(PixelIntensityRangeTest, UsesRepresentableRangeForIntegerPixels) {
    EXPECT_EQ(PixelIntensityRange<uint8_t>::minIntensity(), 0);
    EXPECT_EQ(PixelIntensityRange<uint8_t>::maxIntensity(), 255);
    EXPECT_EQ(PixelIntensityRange<int16_t>::minIntensity(), std::numeric_limits<int16_t>::lowest());
    EXPECT_EQ(PixelIntensityRange<int16_t>::maxIntensity(), std::numeric_limits<int16_t>::max());
}

TEST(PixelIntensityRangeTest, UsesNormalizedRangeForFloatingPointPixels) {
    EXPECT_FLOAT_EQ(PixelIntensityRange<float>::minIntensity(), 0.0f);
    EXPECT_FLOAT_EQ(PixelIntensityRange<float>::maxIntensity(), 1.0f);
    EXPECT_DOUBLE_EQ(PixelIntensityRange<double>::minIntensity(), 0.0);
    EXPECT_DOUBLE_EQ(PixelIntensityRange<double>::maxIntensity(), 1.0);
}

TEST(UtilsValidationTest, CheckOddSizeAcceptsOddValues) {
    EXPECT_NO_THROW(checkOddKernelSize(3));
    EXPECT_NO_THROW(checkOddKernelSize(7));
}

TEST(UtilsValidationTest, CheckOddSizeRejectsEvenValues) {
    EXPECT_THROW(checkOddKernelSize(2), std::invalid_argument);
    EXPECT_THROW(checkOddKernelSize(0), std::invalid_argument);
}

TEST(UtilsValidationTest, CheckSquareAndOddKernelAcceptsSquareOddVectorKernel) {
    const std::vector<std::vector<float>> kernel = {
        {1.0f, 2.0f, 1.0f}, {2.0f, 4.0f, 2.0f}, {1.0f, 2.0f, 1.0f}};

    EXPECT_NO_THROW(checkSquareAndOddKernel(kernel));
}

TEST(UtilsValidationTest, CheckSquareAndOddKernelRejectsNonSquareVectorKernel) {
    const std::vector<std::vector<float>> kernel = {{1.0f, 2.0f, 1.0f}, {2.0f, 4.0f}};

    EXPECT_THROW(checkSquareAndOddKernel(kernel), std::invalid_argument);
}

TEST(UtilsValidationTest, CheckSquareAndOddKernelRejectsEvenVectorKernel) {
    const std::vector<std::vector<float>> kernel = {{1.0f, 2.0f}, {2.0f, 1.0f}};

    EXPECT_THROW(checkSquareAndOddKernel(kernel), std::invalid_argument);
}

TEST(UtilsValidationTest, CheckMatchingImageMetadataAcceptsMatchingImages) {
    Image<uint8_t> img1(3, 3, 1);
    Image<uint8_t> img2(3, 3, 1);

    EXPECT_NO_THROW(checkMatchingImageMetadata(img1, img2));
}

TEST(UtilsValidationTest, CheckMatchingImageMetadataAcceptsOtherPixelTypes) {
    Image<float> img1(3, 3, 1);
    Image<float> img2(3, 3, 1);

    EXPECT_NO_THROW(checkMatchingImageMetadata(img1, img2));
}

TEST(UtilsValidationTest, CheckMatchingImageMetadataRejectsDifferentRows) {
    Image<uint8_t> img1(3, 3, 1);
    Image<uint8_t> img2(4, 3, 1);

    EXPECT_THROW(checkMatchingImageMetadata(img1, img2), std::invalid_argument);
}

TEST(UtilsValidationTest, CheckMatchingImageMetadataRejectsDifferentChannels) {
    Image<uint8_t> img1(3, 3, 1);
    Image<uint8_t> img2(3, 3, 3);

    EXPECT_THROW(checkMatchingImageMetadata(img1, img2), std::invalid_argument);
}

TEST(UtilsValidationTest, CheckSingleChannelImageAcceptsGrayscaleImage) {
    Image<uint8_t> image(3, 3, 1);

    EXPECT_NO_THROW(checkSingleChannelImage(image));
}

TEST(UtilsValidationTest, CheckSingleChannelImageRejectsNonGrayscaleImage) {
    Image<uint8_t> image(3, 3, 3);

    EXPECT_THROW(checkSingleChannelImage(image), std::invalid_argument);
}
