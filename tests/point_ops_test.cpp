#include <gtest/gtest.h>
#include "point_ops.hpp"
#include "image.hpp"
#include <cstdint>

class PointOpsTest : public ::testing::Test {
  protected:
    void SetUp() override {
        img1 = Image<uint8_t>(3, 3, 1);
        img1.fill(100);

        img2 = Image<uint8_t>(3, 3, 3);
        img2.fill(50);
    }
    Image<uint8_t> img1;
    Image<uint8_t> img2;
};

TEST_F(PointOpsTest, InvertGrayscale) {
    Image<uint8_t> output(3, 3, 1);
    invert(img1, output, uint8_t{0}, uint8_t{255});

    for (size_t r = 0; r < img1.rows(); r++) {
        for (size_t c = 0; c < img1.cols(); c++) {
            EXPECT_EQ(output(r, c, 0), 155); // 255 - 100 = 155
        }
    }
}

TEST_F(PointOpsTest, InvertMultiChannel) {
    Image<uint8_t> output(3, 3, 3);
    invert(img2, output, uint8_t{0}, uint8_t{255});

    for (size_t i = 0; i < img2.size(); i++) {
        EXPECT_EQ(output.data()[i], 205); // 255 - 50 = 205
    }
}

TEST_F(PointOpsTest, InvertUint16UsesProvidedIntensityRange) {
    Image<uint16_t> input(1, 3, 1);
    Image<uint16_t> output(1, 3, 1);
    input(0, 0, 0) = 0;
    input(0, 1, 0) = 1000;
    input(0, 2, 0) = 65535;

    invert(input, output, uint16_t{0}, uint16_t{65535});

    EXPECT_EQ(output(0, 0, 0), 65535);
    EXPECT_EQ(output(0, 1, 0), 64535);
    EXPECT_EQ(output(0, 2, 0), 0);
}

TEST_F(PointOpsTest, InvertFloatUsesFractionalIntensityRange) {
    Image<float> input(1, 2, 1);
    Image<float> output(1, 2, 1);
    input(0, 0, 0) = 0.25f;
    input(0, 1, 0) = 0.8f;

    invert(input, output, 0.0f, 1.0f);

    EXPECT_FLOAT_EQ(output(0, 0, 0), 0.75f);
    EXPECT_FLOAT_EQ(output(0, 1, 0), 0.2f);
}

TEST_F(PointOpsTest, InvertUsesCustomIntensityRange) {
    Image<uint8_t> input(1, 2, 1);
    Image<uint8_t> output(1, 2, 1);
    input(0, 0, 0) = 40;
    input(0, 1, 0) = 180;

    invert(input, output, uint8_t{10}, uint8_t{200});

    EXPECT_EQ(output(0, 0, 0), 170);
    EXPECT_EQ(output(0, 1, 0), 30);
}

TEST_F(PointOpsTest, InvertDimensionMismatch) {
    Image<uint8_t> wrongSize(2, 2, 1);
    EXPECT_THROW(invert(img1, wrongSize, uint8_t{0}, uint8_t{255}), std::invalid_argument);
}

TEST_F(PointOpsTest, ThresholdAllAbove) {
    Image<uint8_t> output(3, 3, 1);
    threshold(img1, output, (uint8_t)50, (uint8_t)0, (uint8_t)255);

    for (size_t r = 0; r < img1.rows(); r++) {
        for (size_t c = 0; c < img1.cols(); c++) {
            EXPECT_EQ(output(r, c, 0), 255); // 100 >= 50
        }
    }
}

TEST_F(PointOpsTest, ThresholdAllBelow) {
    Image<uint8_t> output(3, 3, 1);
    threshold(img1, output, (uint8_t)200, (uint8_t)0, (uint8_t)255);

    for (size_t r = 0; r < img1.rows(); r++) {
        for (size_t c = 0; c < img1.cols(); c++) {
            EXPECT_EQ(output(r, c, 0), 0); // 100 < 200
        }
    }
}

TEST_F(PointOpsTest, ThresholdPartial) {
    Image<uint8_t> img(3, 3, 1);
    img.fill(100);
    img(1, 1, 0) = 200;

    Image<uint8_t> output(3, 3, 1);
    threshold(img, output, (uint8_t)150, (uint8_t)0, (uint8_t)255);

    EXPECT_EQ(output(0, 0, 0), 0);
    EXPECT_EQ(output(1, 1, 0), 255);
}

TEST_F(PointOpsTest, ThresholdUsesProvidedOutputRange) {
    Image<uint8_t> input(1, 2, 1);
    input(0, 0, 0) = 49;
    input(0, 1, 0) = 50;
    Image<uint8_t> output(1, 2, 1);

    threshold(input, output, uint8_t{50}, uint8_t{10}, uint8_t{200});

    EXPECT_EQ(output(0, 0, 0), 10);
    EXPECT_EQ(output(0, 1, 0), 200);
}

TEST_F(PointOpsTest, ThresholdDimensionMismatch) {
    Image<uint8_t> wrongSize(2, 2, 1);
    EXPECT_THROW(
        threshold(img1, wrongSize, (uint8_t)128, (uint8_t)0, (uint8_t)255), std::invalid_argument);
}

TEST_F(PointOpsTest, ThresholdProcessesEachChannelIndependently) {
    Image<uint8_t> input(1, 2, 3);
    Image<uint8_t> output(1, 2, 3);

    input(0, 0, 0) = 49;
    input(0, 0, 1) = 50;
    input(0, 0, 2) = 51;
    input(0, 1, 0) = 50;
    input(0, 1, 1) = 49;
    input(0, 1, 2) = 100;

    threshold(input, output, uint8_t{50}, uint8_t{10}, uint8_t{200});

    EXPECT_EQ(output(0, 0, 0), 10);
    EXPECT_EQ(output(0, 0, 1), 200);
    EXPECT_EQ(output(0, 0, 2), 200);
    EXPECT_EQ(output(0, 1, 0), 200);
    EXPECT_EQ(output(0, 1, 1), 10);
    EXPECT_EQ(output(0, 1, 2), 200);
}

TEST_F(PointOpsTest, ThresholdRejectsMismatchedChannelCounts) {
    Image<uint8_t> output(3, 3, 3);
    EXPECT_THROW(
        threshold(img1, output, (uint8_t)128, (uint8_t)0, (uint8_t)255), std::invalid_argument);
}

TEST_F(PointOpsTest, HistogramEqualizationBlackImage) {
    Image<uint8_t> black(3, 3, 1);
    black.fill(0);
    Image<uint8_t> output(3, 3, 1);

    EXPECT_NO_THROW(histogramEqualization(black, output));
    for (size_t i = 0; i < output.size(); ++i) {
        EXPECT_EQ(output.data()[i], 0);
    }
}

TEST_F(PointOpsTest, HistogramEqualizationUsesCumulativeDistribution) {
    Image<uint8_t> input(1, 4, 1);
    input(0, 0) = 10;
    input(0, 1) = 10;
    input(0, 2) = 20;
    input(0, 3) = 30;
    Image<uint8_t> output(1, 4, 1);

    histogramEqualization(input, output);

    EXPECT_EQ(output(0, 0), 127);
    EXPECT_EQ(output(0, 1), 127);
    EXPECT_EQ(output(0, 2), 191);
    EXPECT_EQ(output(0, 3), 255);
}

TEST_F(PointOpsTest, HistogramEqualizationMapsNonzeroConstantToMaximum) {
    Image<uint8_t> input(2, 2, 1);
    input.fill(42);
    Image<uint8_t> output(2, 2, 1);

    histogramEqualization(input, output);

    for (size_t i = 0; i < output.size(); ++i) {
        EXPECT_EQ(output.data()[i], 255);
    }
}

TEST_F(PointOpsTest, HistogramEqualizationRejectsMismatchedDimensions) {
    Image<uint8_t> output(2, 2, 1);

    EXPECT_THROW(histogramEqualization(img1, output), std::invalid_argument);
}

TEST_F(PointOpsTest, HistogramEqualizationRejectsMultiChannelImages) {
    Image<uint8_t> input(3, 3, 3);
    input.fill(100);
    Image<uint8_t> output(3, 3, 3);

    EXPECT_THROW(histogramEqualization(input, output), std::invalid_argument);
}
