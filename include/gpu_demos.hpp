#pragma once
#ifdef BUILD_WITH_CUDA

#include "image.hpp"
#include <cstdint>
void runGpuDemos(const Image<uint8_t>& sampleImage);
#endif // BUILD_WITH_CUDA