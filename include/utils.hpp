#pragma once

/**
 * @file utils.hpp
 * @brief Utility functions for image processing operations.
 *
 * Template utility implementations are provided by utils.tpp.
 */

#include <array>
#include <cstddef>
#include <vector>
#include "image.hpp"

/**
 * @brief Clamps a value to a specified range.
 *
 * @tparam ValueType The data type for the value (must support comparison
 * operators)
 * @param value The value to clamp
 * @param min The minimum bound (inclusive)
 * @param max The maximum bound (inclusive)
 * @return The clamped value within [min, max]
 */
template<typename ValueType> ValueType clamp(ValueType value, ValueType min, ValueType max);

/**
 * @brief Requires that the provided dynamic kernel is square and has odd width.
 *
 * The kernel must be non-empty, each row must have the same size as the number
 * of rows, and the width must be odd.
 *
 * @tparam ElementType The data type of the kernel elements
 * @param kernel A 2D vector kernel to validate
 * @throws std::invalid_argument If @p kernel is empty, not square, or has even width
 */
template<typename ElementType>
void requireSquareAndOddKernel(const std::vector<std::vector<ElementType>>& kernel);

/**
 * @brief Requires that the provided fixed-size kernel has odd width.
 *
 * A `std::array<std::array<ElementType, KernelSize>, KernelSize>` kernel is always square by
 * construction, so this overload validates only the odd-width requirement.
 *
 * @tparam ElementType The data type of the kernel elements
 * @tparam KernelSize The kernel width and height
 * @param kernel A fixed-size square kernel to validate
 * @throws std::invalid_argument If @p KernelSize is even
 */
template<typename ElementType, size_t KernelSize>
void requireSquareAndOddKernel(
    const std::array<std::array<ElementType, KernelSize>, KernelSize>& kernel);

/**
 * @brief Requires that two images have matching metadata.
 *
 * This checks every image property except the pixel buffer itself, which makes
 * it suitable for validating input/output image compatibility.
 *
 * @tparam PixelType The data type of the image pixels
 * @param first First image to validate
 * @param second Second image to validate
 * @throws std::invalid_argument If the image metadata does not match
 */
template<typename PixelType>
void checkMatchingImageMetadata(const Image<PixelType>& first, const Image<PixelType>& second);

/**
 * @brief Requires two matching single-channel images.
 *
 * Checks that both images have exactly one channel and that their metadata
 * matches.
 *
 * @tparam PixelType The data type of the image pixels
 * @param input Source image to validate
 * @param output Destination image to validate
 * @throws std::invalid_argument If either image is not single-channel or
 * their metadata differs
 */
template<typename PixelType>
void checkMatchingSingleChannelImageMetadata(const Image<PixelType>& input,
                                             const Image<PixelType>& output);

/**
 * @brief Requires that the provided kernel size is odd.
 *
 * This helper is intended for APIs that accept a kernel/window size and build
 * the kernel internally.
 *
 * @param kernelSize The kernel size to validate
 * @throws std::invalid_argument If @p kernelSize is even
 */
void requireOddKernelSize(size_t kernelSize);

#include "utils.tpp"
