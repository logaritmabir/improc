#pragma once

/**
 * @file point_ops.hpp
 * @brief Point-wise image transformation operations.
 *
 * This module provides functions for applying point-wise (per-pixel)
 * operations to images without requiring neighborhood information.
 * Template implementations are provided by point_ops.tpp.
 *
 * @see Image for the image container class
 */

#include "image.hpp"

/**
 * @brief Inverts the pixel values of an image.
 *
 * For each pixel, the output value is calculated as:
 * output = minIntensity + maxIntensity - input
 * This operation inverts the image colors (photographic negative effect).
 * The input intensities are expected to lie within the inclusive range
 * [@p minIntensity, @p maxIntensity].
 *
 * @tparam PixelType Arithmetic pixel data type
 * @param input Source image to invert
 * @param output Destination image for inverted result (must have matching
 * dimensions, channels, and stride)
 * @param minIntensity Minimum intensity value in the input range
 * @param maxIntensity Maximum intensity value in the input range
 * @pre @p minIntensity <= @p maxIntensity, and the inversion arithmetic is
 * representable by @p PixelType.
 * @throws std::invalid_argument if input and output metadata don't match
 */
template<typename PixelType>
void invert(
    const Image<PixelType>& input,
    Image<PixelType>& output,
    PixelType minIntensity,
    PixelType maxIntensity);

/**
 * @brief Applies binary thresholding independently to each image channel.
 *
 * Each pixel is set to @p maxOutputValue if its value is >= @p thresholdValue,
 * otherwise it is set to @p minOutputValue. Multi-channel images are
 * processed one channel at a time; channels are not combined before thresholding.
 *
 * @tparam PixelType The pixel data type
 * @param input Source image
 * @param output Destination image; must have matching dimensions, channels,
 * and stride
 * @param thresholdValue The input threshold value
 * @param minOutputValue Output value for pixels below the threshold
 * @param maxOutputValue Output value for pixels greater than or equal to the threshold
 * @pre @p minOutputValue < @p maxOutputValue.
 * @throws std::invalid_argument if input and output metadata do not match
 */
template<typename PixelType>
void threshold(
    const Image<PixelType>& input,
    Image<PixelType>& output,
    PixelType thresholdValue,
    PixelType minOutputValue,
    PixelType maxOutputValue);

/**
 * @brief Applies histogram equalization to a grayscale image.
 *
 * Histogram equalization redistributes pixel intensity values across the full
 * range to improve contrast. This operation maps the cumulative distribution
 * function (CDF) of the input histogram to a uniform distribution, effectively
 * spreading out pixel values more evenly throughout the intensity range.
 *
 * @tparam PixelType The pixel data type; this implementation is intended for
 * uint8_t pixels
 * @param input Source grayscale image to equalize
 * @param output Destination image where the equalized result is stored (must
 * have matching dimensions, channels, and stride)
 * @throws std::invalid_argument if input and output metadata don't match
 *
 * @pre The input is a single-channel uint8_t grayscale image with values in
 * [0, 255].
 * @note The 256-bin histogram and [0, 255] output range make this operation
 * specific to 8-bit grayscale images.
 * @note An all-black input is copied to the output unchanged.
 */
template<typename PixelType>
void histogramEqualization(const Image<PixelType>& input, Image<PixelType>& output);

#include "point_ops.tpp"
