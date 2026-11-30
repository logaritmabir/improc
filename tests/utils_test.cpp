#include <gtest/gtest.h>
#include "utils.hpp"
#include "image.hpp"
#include <cstdint>

class ClampTest : public ::testing::Test {};

TEST_F(ClampTest, ClampWithinRange) {
    EXPECT_EQ(clamp(5, 0, 10), 5);
    EXPECT_EQ(clamp(0, 0, 10), 0);
    EXPECT_EQ(clamp(10, 0, 10), 10);
}

TEST_F(ClampTest, ClampBelowMin) {
    EXPECT_EQ(clamp(-5, 0, 10), 0);
}

TEST_F(ClampTest, ClampAboveMax) {
    EXPECT_EQ(clamp(15, 0, 10), 10);
}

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

TEST(UtilsValidationTest, RequireOddSizeAcceptsOddValues) {
    EXPECT_NO_THROW(requireOddKernelSize(3));
    EXPECT_NO_THROW(requireOddKernelSize(7));
}

TEST(UtilsValidationTest, RequireOddSizeRejectsEvenValues) {
    EXPECT_THROW(requireOddKernelSize(2), std::invalid_argument);
    EXPECT_THROW(requireOddKernelSize(0), std::invalid_argument);
}

TEST(UtilsValidationTest, RequireSquareAndOddKernelAcceptsSquareOddVectorKernel) {
    const std::vector<std::vector<float>> kernel = {
        {1.0f, 2.0f, 1.0f},
        {2.0f, 4.0f, 2.0f},
        {1.0f, 2.0f, 1.0f}
    };

    EXPECT_NO_THROW(requireSquareAndOddKernel(kernel));
}

TEST(UtilsValidationTest, RequireSquareAndOddKernelRejectsNonSquareVectorKernel) {
    const std::vector<std::vector<float>> kernel = {
        {1.0f, 2.0f, 1.0f},
        {2.0f, 4.0f}
    };

    EXPECT_THROW(requireSquareAndOddKernel(kernel), std::invalid_argument);
}

TEST(UtilsValidationTest, RequireSquareAndOddKernelRejectsEvenVectorKernel) {
    const std::vector<std::vector<float>> kernel = {
        {1.0f, 2.0f},
        {2.0f, 1.0f}
    };

    EXPECT_THROW(requireSquareAndOddKernel(kernel), std::invalid_argument);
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

TEST(UtilsValidationTest, CheckMatchingSingleChannelImageMetadataAcceptsMatchingImages) {
    Image<uint8_t> input(3, 3, 1);
    Image<uint8_t> output(3, 3, 1);

    EXPECT_NO_THROW(checkMatchingSingleChannelImageMetadata(input, output));
}

TEST(UtilsValidationTest, CheckMatchingSingleChannelImageMetadataRejectsNonGrayscaleImages) {
    Image<uint8_t> color(3, 3, 3);
    Image<uint8_t> grayscale(3, 3, 1);

    EXPECT_THROW(checkMatchingSingleChannelImageMetadata(color, grayscale), std::invalid_argument);
    EXPECT_THROW(checkMatchingSingleChannelImageMetadata(grayscale, color), std::invalid_argument);
}

TEST(UtilsValidationTest, CheckMatchingSingleChannelImageMetadataRejectsMismatchedDimensions) {
    Image<uint8_t> input(3, 3, 1);
    Image<uint8_t> output(4, 3, 1);

    EXPECT_THROW(checkMatchingSingleChannelImageMetadata(input, output), std::invalid_argument);
}
