# improc

`improc` is a small C++ image-processing library built around templated `Image<T>` and `cuda::GpuImage<T>` containers, PNM file I/O, CPU image operations, and an optional CUDA path.

## What is implemented

- CPU image container and utilities
- P5/P6 PNM I/O for `uint8_t` images only
- Image conversions: RGB channel extraction, RGB-to-grayscale, pixel-type
  conversion, and explicit value-range conversion
- Point operations: `invert`, `threshold`, `histogramEqualization`
- CPU filters: `convolve`, `medianFilter`, `gaussianBlur`, `sobelFilter`, `sharpeningFilter`, `laplacianFilter`
- CPU morphology: `erode`, `dilate`, `open`, `close`, `morphologicalGradient`, `topHat`, `bottomHat`
- CUDA image container: `cuda::GpuImage<T>`
- CUDA filters: `cuda::convolve`, `cuda::medianFilter`, `cuda::gaussianBlur`, `cuda::sobelFilter`, `cuda::sharpeningFilter`, `cuda::laplacianFilter`
- CUDA morphology: `cuda::erode`, `cuda::dilate`, `cuda::open`, `cuda::close`, `cuda::morphologicalGradient`, `cuda::topHat`, `cuda::bottomHat`

## CUDA notes

- Build CUDA support with `make BUILD_WITH_CUDA=1`
- The CUDA filter wrappers are explicitly instantiated for `uint8_t`
- CUDA morphology requires single-channel images
- The CUDA median filter currently supports kernels up to `15x15`
- CUDA support lives in [include/cuda/gpu_filters.cuh](/home/ben/improc/include/cuda/gpu_filters.cuh), [include/cuda/gpu_morph.cuh](/home/ben/improc/include/cuda/gpu_morph.cuh), [include/cuda/gpu_morph.tpp](/home/ben/improc/include/cuda/gpu_morph.tpp), and [src/cuda/gpu_filters.cu](/home/ben/improc/src/cuda/gpu_filters.cu)

## Build

```bash
make
make test
make clean
make static_analysis
make BUILD_WITH_CUDA=1
```

## Test status

The CPU test suite currently passes:

- `101` tests across `7` test suites via `make test` and `./bin/test`

The CUDA build path currently compiles successfully with:

- `make BUILD_WITH_CUDA=1`

There is not yet a dedicated CUDA test suite in `tests/`.

## C++ style

Header and source ordering conventions are documented in
[CODE_STYLE.md](./CODE_STYLE.md).

## Project layout

```text
include/
  image.hpp
  image.tpp
  image_conversion.hpp
  image_conversion.tpp
  filters.hpp
  morph.hpp
  point_ops.hpp
  pnm_funcs.hpp
  utils.hpp
  cuda/
    gpu_image.cuh
    gpu_image.tpp
    gpu_utils.cuh
    gpu_filters.cuh
    gpu_morph.cuh
    gpu_morph.tpp
src/
  filters.cpp
  morph.cpp
  point_ops.cpp
  pnm_funcs.cpp
  utils.cpp
  main.cpp
  cuda/
    gpu_utils.cu
    gpu_filters.cu
    morph.cu
tests/
images/
Makefile
```

## Minimal CPU example

```cpp
#include "filters.hpp"
#include "morph.hpp"
#include "pnm_funcs.hpp"

Image<uint8_t> input;
readPNM("images/sampleGRAY.pgm", input, PNMFormat::P5);

Image<uint8_t> blurred(input.rows(), input.cols(), input.channels());
gaussianBlur(input, blurred, 1.0f);

Image<uint8_t> opened(input.rows(), input.cols(), input.channels());
open(input, opened, 3);

savePNM("images/out.pgm", blurred, PNMFormat::P5);
```

PNM I/O functions currently support only `Image<uint8_t>` with 8-bit P5
(grayscale) and P6 (RGB) files. Select the expected format explicitly with
`PNMFormat::P5` or `PNMFormat::P6` when calling both `readPNM` and `savePNM`.
The caller must select the format that matches the input file or output image;
the reader uses this selection to determine the channel count and does not
auto-detect the file format.

`extractChannel` and `rgbToGrayscale` are image transformations declared in
`image_conversion.hpp`, independent of PNM file I/O. Both expect a three-channel
RGB input and throw `std::invalid_argument` when that input requirement (or,
for `extractChannel`, the channel index) is invalid.

`convertImageType` changes the pixel type without scaling values.
`convertImageRange` explicitly maps values between caller-provided ranges,
clamps to the destination range, and rounds when the destination pixel type is
integral.

## Minimal CUDA example

```cpp
#include "cuda/gpu_filters.cuh"
#include "cuda/gpu_image.cuh"
#include "cuda/gpu_morph.cuh"

Image<uint8_t> input;
readPNM("images/sampleGRAY.pgm", input, PNMFormat::P5);

cuda::GpuImage<uint8_t> d_input(input);
cuda::GpuImage<uint8_t> d_output(input.rows(), input.cols(), input.channels());

d_input.upload(input);
cuda::gaussianBlur(d_input, d_output);
d_output.download(input);
```

## Current gaps

- No CUDA unit tests yet
- CUDA support is narrower than the CPU API and currently focused on `uint8_t`
- The demo program in [src/main.cpp](/home/ben/improc/src/main.cpp) still uses hard-coded sample-image paths
