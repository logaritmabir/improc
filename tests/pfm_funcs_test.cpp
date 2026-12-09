#include <gtest/gtest.h>

#include "pfm_funcs.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>

class PFMTest : public ::testing::Test {
  protected:
    void TearDown() override {
        std::remove("test_output.pfm");
        std::remove("test_color.pfm");
    }
};

TEST_F(PFMTest, SavesFloatPixelsLittleEndianAndBottomUp) {
    Image<float> original(2, 2, 1);
    original(0, 0) = 0.25f;
    original(0, 1) = 0.5f;
    original(1, 0) = 0.75f;
    original(1, 1) = 1.0f;
    savePFM("test_output.pfm", original);

    std::ifstream file("test_output.pfm", std::ios::binary);
    ASSERT_TRUE(file);
    std::string magic;
    std::string dimensions;
    std::string scale;
    std::getline(file, magic);
    std::getline(file, dimensions);
    std::getline(file, scale);
    EXPECT_EQ(magic, "Pf");
    EXPECT_EQ(dimensions, "2 2");
    EXPECT_EQ(scale, "-1.0");

    const float expected[] = {0.75f, 1.0f, 0.25f, 0.5f};
    for (size_t i = 0; i < sizeof(expected) / sizeof(expected[0]); ++i) {
        unsigned char bytes[4];
        ASSERT_TRUE(file.read(reinterpret_cast<char*>(bytes), sizeof(bytes)));
        const uint32_t bits = static_cast<uint32_t>(bytes[0]) |
            (static_cast<uint32_t>(bytes[1]) << 8) |
            (static_cast<uint32_t>(bytes[2]) << 16) |
            (static_cast<uint32_t>(bytes[3]) << 24);
        float actual;
        std::memcpy(&actual, &bits, sizeof(actual));
        EXPECT_FLOAT_EQ(actual, expected[i]);
    }
}

TEST_F(PFMTest, UsesColorHeaderForRgbImage) {
    Image<float> color(1, 1, 3);
    color(0, 0, 0) = 1.0f;
    color(0, 0, 1) = 0.5f;
    color(0, 0, 2) = 0.25f;
    savePFM("test_color.pfm", color);

    std::ifstream file("test_color.pfm", std::ios::binary);
    ASSERT_TRUE(file);
    std::string magic;
    std::getline(file, magic);
    EXPECT_EQ(magic, "PF");
}

TEST_F(PFMTest, RejectsUnsupportedChannelCount) {
    Image<float> twoChannel(1, 1, 2);
    EXPECT_THROW(savePFM("test_output.pfm", twoChannel), std::invalid_argument);
}

TEST_F(PFMTest, RejectsEmptyImage) {
    Image<float> empty;
    EXPECT_THROW(savePFM("test_output.pfm", empty), std::invalid_argument);
}

TEST_F(PFMTest, ReportsOpenFailure) {
    Image<float> image(1, 1, 1);
    EXPECT_THROW(savePFM("/nonexistent/dir/test.pfm", image), std::runtime_error);
}
