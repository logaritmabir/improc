#pragma once

/**
 * @file llm_kernels.cuh
 * @brief Include point for independent LLM-generated CUDA kernels.
 *
 * Add each new model implementation as a separate header and include it here.
 * Keep implementation code out of this file.
 */

#include "cuda/llm_kernels/deepseek_v4_1_flash_free.cuh"
#include "cuda/llm_kernels/llama_3_1.cuh"
#include "cuda/llm_kernels/nemotron_3_ultra.cuh"

