#pragma once

#include "image.hpp"
#include <cstdint>

#ifdef BUILD_WITH_CUDA
void runGpuDemos(const Image<uint8_t>& sampleImage);
#endif