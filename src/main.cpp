/**
 * @mainpage Improc Image Processing Library
 *
 * @brief A C++ image processing library with CPU and GPU (CUDA) support.
 *
 * @section overview Overview
 *
 * Improc provides image processing operations including:
 * - Image container class with multi-channel support
 * - Point operations (inversion, thresholding, histogram equalization)
 * - Filtering operations (convolution, median filter, Gaussian blur, sharpening, Laplacian)
 * - Morphological operations (erosion, dilation, opening, closing, gradient, top-/bottom-hat)
 * - PNM file format I/O (PGM for grayscale, PPM for RGB)
 * - CUDA image operations and NPP-backed convolution
 *
 * @section usage Usage
 *
 * @subsection basic Basic Example
 * @code
 * #include "pnm_funcs.hpp"
 * #include "filters.hpp"
 *
 * Image<uint8_t> img;
 * readPNM("input.pgm", img, PNMFormat::P5);
 *
 * Image<uint8_t> blurred(img.rows(), img.cols(), img.channels());
 * gaussianBlur(img, blurred, 2.0f);
 *
 * savePNM("output.pgm", blurred, PNMFormat::P5);
 * @endcode
 *
 * @subsection cuda CUDA Example
 * @code
 * #include "cuda/gpu_image.cuh"
 * #include "cuda/gpu_filters.cuh"
 * #include "pnm_funcs.hpp"
 *
 * Image<uint8_t> img;
 * readPNM("input.pgm", img, PNMFormat::P5);
 * Image<uint8_t> result(img.rows(), img.cols(), img.channels());
 * cuda::GpuImage<uint8_t> d_input(img);
 * cuda::GpuImage<uint8_t> d_output(img);
 *
 * d_input.upload(img);
 *
 * float kernel[] = { 0.0625f, 0.1250f, 0.0625f,
 *                    0.1250f, 0.2500f, 0.1250f,
 *                    0.0625f, 0.1250f, 0.0625f };
 *
 * cuda::convolve<uint8_t, float, float>(d_input, d_output, kernel, 3);
 * d_output.download(result);
 * @endcode
 *
 * @section modules Modules
 *
 * - @ref Image "Image Class" - Template-based image container
 * - Point Operations - Per-pixel transformations
 * - Filtering - Convolution and smoothing filters
 * - Morphological Operations - Erosion, dilation, opening, closing, gradient,
 *   and top-/bottom-hat transforms
 * - PNM I/O - File format support
 * - @ref cuda "CUDA Support" - GPU-accelerated processing
 *
 * @section build Building
 *
 * The project uses a Makefile for building:
 * @code
 * make        # Build the project
 * make BUILD_WITH_CUDA=1 # Build the project with CUDA support
 * make clean  # Clean build artifacts
 * @endcode
 *
 * @section license License
 *
 * This project is provided as-is for educational purposes.
 */

#include <cstdint>
#include <exception>
#include <iostream>

#include "pnm_funcs.hpp"
#include "demos.hpp"
#ifdef BUILD_WITH_CUDA
#include "gpu_demos.hpp"
#endif

int main() {
    Image<uint8_t> sample_img;
    Image<uint8_t> sample_img_white;
    try {
        readPNM("../images/samples/sampleGRAY.pgm", sample_img, PNMFormat::P5);
        readPNM("../images/samples/sampleWHITE.pgm", sample_img_white, PNMFormat::P5);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }

    try {
        runCpuDemos(sample_img, sample_img_white);
    } catch (const std::exception& e) {
        std::cerr << "Error running CPU demos: " << e.what() << std::endl;
        return 1;
    }

#ifdef BUILD_WITH_CUDA
    try {
        runGpuDemos(sample_img);
    } catch (const std::exception& e) {
        std::cerr << "Error running GPU demos: " << e.what() << std::endl;
        return 1;
    }
#endif

    return 0;
}
