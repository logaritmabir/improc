#include <gtest/gtest.h>
#include "filters.hpp"
#include "image.hpp"
#include <cstdint>
#include <vector>
#include <array>
#include <limits>

class FiltersTest : public ::testing::Test {
  protected:
    void SetUp() override {
        img = Image<uint8_t>(3, 3, 1);
        img.fill(10);
    }
    Image<uint8_t> img;
};

TEST_F(FiltersTest, ConvolveBoxBlur) {
    std::vector<std::vector<float>> kernel = {{1.0f / 9, 1.0f / 9, 1.0f / 9},
        {1.0f / 9, 1.0f / 9, 1.0f / 9}, {1.0f / 9, 1.0f / 9, 1.0f / 9}};

    Image<uint8_t> output(3, 3, 1);
    convolve(img, output, kernel);

    EXPECT_EQ(output.rows(), img.rows());
    EXPECT_EQ(output.cols(), img.cols());
    EXPECT_EQ(output(1, 1, 0), 10);
    EXPECT_EQ(output(0, 0, 0), 4);
}

TEST_F(FiltersTest, ConvolveBoxBlurWithArray) {
    constexpr std::array<std::array<float, 3>, 3> kernel = {{{{1.0f / 9, 1.0f / 9, 1.0f / 9}},
        {{1.0f / 9, 1.0f / 9, 1.0f / 9}}, {{1.0f / 9, 1.0f / 9, 1.0f / 9}}}};

    Image<uint8_t> output(3, 3, 1);
    convolve(img, output, kernel);

    EXPECT_EQ(output.rows(), img.rows());
    EXPECT_EQ(output.cols(), img.cols());
    EXPECT_EQ(output(1, 1, 0), 10);
    EXPECT_EQ(output(0, 0, 0), 4);
}

TEST_F(FiltersTest, ConvolveClampsIntegerOutputToPixelRange) {
    Image<uint8_t> input(1, 1, 1);
    Image<uint8_t> output(1, 1, 1);
    input(0, 0, 0) = 10;

    const std::vector<std::vector<float>> negativeKernel = {{-2.0f}};
    convolve(input, output, negativeKernel);
    EXPECT_EQ(output(0, 0, 0), 0);

    const std::vector<std::vector<float>> largeKernel = {{30.0f}};
    convolve(input, output, largeKernel);
    EXPECT_EQ(output(0, 0, 0), 255);
}

TEST_F(FiltersTest, ConvolveArrayClampsIntegerOutputToPixelRange) {
    Image<uint8_t> input(1, 1, 1);
    Image<uint8_t> output(1, 1, 1);
    input(0, 0, 0) = 10;

    const std::array<std::array<float, 1>, 1> negativeKernel = {{{-2.0f}}};
    convolve(input, output, negativeKernel);
    EXPECT_EQ(output(0, 0, 0), 0);

    const std::array<std::array<float, 1>, 1> largeKernel = {{{30.0f}}};
    convolve(input, output, largeKernel);
    EXPECT_EQ(output(0, 0, 0), 255);
}

TEST_F(FiltersTest, ConvolveSupportsPixelRangeAboveUint8) {
    Image<uint16_t> input(1, 1, 1);
    Image<uint16_t> output(1, 1, 1);
    input(0, 0, 0) = 1000;

    const std::vector<std::vector<float>> identityKernel = {{1.0f}};
    convolve(input, output, identityKernel);

    EXPECT_EQ(output(0, 0, 0), 1000);
}

TEST_F(FiltersTest, ConvolvePreservesNegativeFloatingPointOutput) {
    Image<float> input(1, 1, 1);
    Image<float> output(1, 1, 1);
    input(0, 0, 0) = 10.0f;

    const std::vector<std::vector<float>> negativeKernel = {{-2.0f}};
    convolve(input, output, negativeKernel);

    EXPECT_FLOAT_EQ(output(0, 0, 0), -20.0f);
}

TEST_F(FiltersTest, ConvolveEmptyKernel) {
    Image<uint8_t> output(3, 3, 1);
    std::vector<std::vector<float>> emptyKernel;
    EXPECT_THROW(convolve(img, output, emptyKernel), std::invalid_argument);
}

TEST_F(FiltersTest, ConvolveNonSquareKernel) {
    Image<uint8_t> output(3, 3, 1);
    std::vector<std::vector<float>> nonSquare = {{1, 2, 3}, {4, 5, 6}};
    EXPECT_THROW(convolve(img, output, nonSquare), std::invalid_argument);
}

TEST_F(FiltersTest, ConvolveEvenKernelSize) {
    Image<uint8_t> output(3, 3, 1);
    std::vector<std::vector<float>> evenKernel = {{1, 2}, {3, 4}};
    EXPECT_THROW(convolve(img, output, evenKernel), std::invalid_argument);
}

TEST_F(FiltersTest, ConvolveDimensionMismatch) {
    Image<uint8_t> wrongSize(2, 2, 1);
    std::vector<std::vector<float>> kernel = {{1, 1}, {1, 1}};
    EXPECT_THROW(convolve(img, wrongSize, kernel), std::invalid_argument);
}

TEST_F(FiltersTest, MedianFilter) {
    Image<uint8_t> output(3, 3, 1);
    medianFilter(img, output, 3);

    EXPECT_EQ(output.rows(), img.rows());
    EXPECT_EQ(output.cols(), img.cols());
}

TEST_F(FiltersTest, MedianFilterInvalidSize) {
    Image<uint8_t> output(3, 3, 1);
    EXPECT_THROW(medianFilter(img, output, 2), std::invalid_argument);
    EXPECT_THROW(medianFilter(img, output, 1), std::invalid_argument);
}

TEST_F(FiltersTest, GaussianBlur) {
    Image<uint8_t> output(3, 3, 1);
    gaussianBlur(img, output, 1.0f);
    EXPECT_NO_THROW(gaussianBlur(img, output, 5.0f));

    EXPECT_EQ(output.rows(), img.rows());
    EXPECT_EQ(output.cols(), img.cols());
}

TEST_F(FiltersTest, GaussianBlurInvalidSigma) {
    Image<uint8_t> output(3, 3, 1);
    EXPECT_THROW(gaussianBlur(img, output, 0.0f), std::invalid_argument);
    EXPECT_THROW(gaussianBlur(img, output, -1.0f), std::invalid_argument);
    EXPECT_THROW(
        gaussianBlur(img, output, std::numeric_limits<float>::quiet_NaN()), std::invalid_argument);
    EXPECT_THROW(
        gaussianBlur(img, output, std::numeric_limits<float>::infinity()), std::invalid_argument);
    EXPECT_THROW(gaussianBlur(img, output, 6.0f), std::invalid_argument);
}

TEST_F(FiltersTest, SobelFilter) {
    Image<uint8_t> output(3, 3, 1);
    sobelFilter(img, output, uint8_t{255});

    EXPECT_EQ(output.rows(), img.rows());
    EXPECT_EQ(output.cols(), img.cols());
}

TEST_F(FiltersTest, SobelFilterDetectsVerticalEdge) {
    Image<uint8_t> edgeImg(3, 3, 1);
    Image<uint8_t> output(3, 3, 1);

    edgeImg(0, 0, 0) = 0;
    edgeImg(0, 1, 0) = 0;
    edgeImg(0, 2, 0) = 255;
    edgeImg(1, 0, 0) = 0;
    edgeImg(1, 1, 0) = 0;
    edgeImg(1, 2, 0) = 255;
    edgeImg(2, 0, 0) = 0;
    edgeImg(2, 1, 0) = 0;
    edgeImg(2, 2, 0) = 255;

    sobelFilter(edgeImg, output, uint8_t{255});

    EXPECT_GT(output(1, 1, 0), 0);
}

TEST_F(FiltersTest, SobelFilterClampsToMaximumIntensity) {
    Image<uint8_t> edgeImg(3, 3, 1);
    Image<uint8_t> output(3, 3, 1);
    edgeImg.fill(0);
    for (size_t row = 0; row < edgeImg.rows(); ++row) {
        edgeImg(row, 2) = 255;
    }

    sobelFilter(edgeImg, output, uint8_t{100});

    EXPECT_EQ(output(1, 1, 0), 100);
}

TEST_F(FiltersTest, SobelFilterDimensionMismatch) {
    Image<uint8_t> wrongSize(2, 2, 1);
    EXPECT_THROW(sobelFilter(img, wrongSize, uint8_t{255}), std::invalid_argument);
}
