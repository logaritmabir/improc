# LLM CUDA Kernel Contribution Instructions

## Required Reading

Read this entire document before changing any file.

## Independence Rule

- Do not read, inspect, analyze, or compare any existing model namespace,
  kernel, wrapper, metadata, or implementation in `llm_kernels.cuh`.
- If existing code is visible to you, ignore it completely. It is not an
  input, reference, or example for your solution.
- Do not use another model's naming, structure, memory strategy, validation,
  synchronization, or code organization.
- Your implementation must be designed independently from the code of every
  other model in this file.

## Your Task

- If `include/cuda/llm_kernels.cuh` contains no model implementation, create
  the outer `namespace llm` and your model-specific namespace inside it.
- Read the existing `GpuImage` API in `include/cuda/gpu_image.cuh` and
  `include/cuda/gpu_image.tpp` before writing the wrapper. Do not inspect or
  copy another model's implementation.
- Generate one independent CUDA convolution kernel implementation for the
  model identified by your generator metadata.
- Write one general convolution kernel, not separate kernels specialized for
  particular filter sizes or data types.
- Use templates and runtime parameters so the same kernel supports different
  pixel types and odd square filter sizes.
- Do not assume that the existing main convolution kernel is correct or
  efficient. Ignore its implementation strategy and design your own
  independent approach.
- The existing implementation may contain bugs or performance problems.
  Do not copy it, mirror it, or use it as a reference for kernel design.
- The implementation must be suitable for correctness and performance
  benchmarking against the existing implementations in this file.
- Preserve the benchmark API behavior described below.
- Use this wrapper signature for your model's convolution:

```cpp
template<typename PixelType, typename AccumulatorType>
void <model_name>_convolution(
    const cuda::GpuImage<PixelType>& input,
    cuda::GpuImage<PixelType>& output,
    const float* hostKernel,
    size_t kernelWidth);
```

- The wrapper name is the exact `<model_name>_convolution` form defined below;
  do not invent a different API.
- Append only your model namespace and its convolution implementation.
- Add a dedicated, model-specific demo function at file scope in
  `src/cuda/gpu_demos.cu`. The function must own the demo setup, invocation of
  your convolution wrapper, and output handling.
- Name the demo function `run_<model_name>_convolution_demo`, using the same
  normalized model name as your convolution wrapper.
- `runGpuDemos` must not contain model-specific setup, kernel parameters,
  wrapper calls, downloads, or output handling. It must only call your
  dedicated demo function, passing `sampleImage`.
- Use this call pattern in `runGpuDemos`:

```cpp
run_<model_name>_convolution_demo(sampleImage);
```

- Inside the dedicated demo function, call your wrapper using the exact
  `<model_name>_convolution` symbol from your model namespace.
- Do not put the dedicated demo function in `runGpuDemos`, a header, or a new
  source file.
- Do not modify unrelated demo code or create a test file.
- Do not implement unrelated image operations or refactor existing code.
- Modify project files only in `include/cuda/llm_kernels.cuh` and
  `src/cuda/gpu_demos.cu`. In `gpu_demos.cu`, add only your dedicated
  model-specific demo function and its single call from `runGpuDemos`.

## Mandatory Scope

- Do not modify any existing namespace, metadata, kernel, wrapper, include,
  comment, or helper function.
- Do not rename, move, or delete existing code.
- Do not create another source/header file or a new folder.
- Do not change build files, tests, or unrelated project files.
- In `src/cuda/gpu_demos.cu`, do not add model-specific demo logic directly to
  `runGpuDemos`; keep it in your dedicated demo function and add only one
  function call to `runGpuDemos`.
- Do not add an external dependency or a new CUDA library.
- Add only one new model namespace and its convolution implementation.
- Append the new namespace immediately before the final `} // namespace llm`.

If a requested change conflicts with these instructions, follow these
instructions and stop instead of changing unrelated code.

## Build Requirement

- Run all compilation and build validation through the project's `Makefile`
  from the repository root, using `make BUILD_WITH_CUDA=1`.
- Do not invoke `nvcc` directly, construct a separate compiler command, or use
  another build system or script.
- Do not modify the `Makefile` or other build configuration files.
- Do not speculate about WSL, Windows executables, `cl.exe`, UNC paths, working
  directory translation, or path overrides. Do not change paths or create or
  modify a build script to work around an assumed environment problem.
- If the Makefile build fails, report the exact command and error output, then
  stop. Do not attempt an alternate build or workaround.

## Contribution Rules

1. Put each new model's code in its own namespace below `llm`, for example
   `llm::copilot` or `llm::model_name`. Never reuse another model's namespace.
   Use the exact model/provider name when it is known; otherwise use a stable
   descriptive namespace and mark the unknown value as `"Not exposed"`.

2. Keep new generator metadata inside that model namespace:
   `kGeneratorModel`, `kGeneratorRuntime`, `kUnderlyingModel`, and
   `kGenerationDate`. Use `"Not exposed"` when the runtime does not provide
   the underlying model ID.

3. Give new kernel and host-wrapper symbols a model-specific prefix. Avoid
   generic names that collide with other model implementations. The wrapper
   must be callable from tests without relying on another model's helper.

   The generated convolution wrapper name must follow this exact standard:
   `<model_name>_convolution`. Use the model name in lowercase with spaces and
   punctuation replaced by underscores. For example, a model named
   `"DeepSeek V4.1 Flash Free"` must expose
   `deepseek_v4_1_flash_free_convolution`. Do not use another wrapper name or
   add a suffix/prefix to this name.

4. Preserve the public behavior used by benchmarks:
   - single-channel `GpuImage` input/output
   - matching dimensions and stride
   - odd square filter support
   - explicit validation errors

5. Use `CUDA_CHECK` for CUDA calls and synchronize before returning. Do not
   silently ignore launch errors or CUDA status failures.

6. Keep implementation details independent. A model may use shared memory,
   constant memory, streams, tensor cores, or another strategy, but it must not
   copy or alter another model's kernel merely to make it compile.

7. In `src/cuda/gpu_demos.cu`, add a dedicated function named
   `run_<model_name>_convolution_demo` to contain your model's demo logic, then
   add exactly one call to it from `runGpuDemos`. Do not put the demo logic
   directly in `runGpuDemos` or modify unrelated demo code.

8. Record the model/runtime information and generation date in the model
   namespace or comments. Never claim that a model identifier is known when
   the runtime did not expose it.

9. Do not create or edit test files. The kernel contribution and demo call must
   be sufficient for compilation and runtime validation.
