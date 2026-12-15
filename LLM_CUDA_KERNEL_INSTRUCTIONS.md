# LLM CUDA Kernel Contribution Instructions

## Required Reading

Read this entire document before changing any file.

## Independence Rule

- Do not open, read, inspect, analyze, or compare any existing model header
  under `include/cuda/llm_kernels/`.
- Do not open or inspect the existing main convolution implementation in
  `include/cuda/gpu_filters.cuh` or `include/cuda/gpu_filters.tpp`.
- `include/cuda/llm_kernels.cuh` is only an aggregator. Do not follow its
  includes or open the referenced model headers.
- Do not use any existing model implementation as input, reference, or example.
- Do not use another model's naming, structure, memory strategy, validation,
  synchronization, or code organization.
- Your implementation must be designed independently from the code of every
  other model in the project.

## Your Task

- Create a new, standalone header at
  `include/cuda/llm_kernels/<model_name>.cuh`. Create the directory if it does
  not exist. Put only your model's implementation in that file.
- Read the existing `GpuImage` API in `include/cuda/gpu_image.cuh` and
  `include/cuda/gpu_image.tpp` before writing the wrapper. Do not inspect or
  copy another model's implementation.
- Generate one independent CUDA convolution kernel implementation for the
  model identified by your generator metadata.
- Write one general convolution kernel, not separate kernels specialized for
  particular filter sizes or data types.
- Use templates and runtime parameters so the same kernel supports different
  pixel types and odd square filter sizes.
- Design your kernel from the task requirements and `GpuImage` API alone.
  Do not use any existing convolution implementation as a design reference.
- Treat host-side launch configuration as part of the implementation strategy.
  Do not copy or derive block dimensions, grid dimensions, threads per block,
  launch bounds, dynamic shared-memory size, or launch expressions from the
  existing convolution kernel or another model's implementation.
- Choose launch parameters from your own kernel's thread-to-output mapping and
  resource requirements. They may coincidentally match another implementation,
  but must be selected independently rather than retained by default.
- The existing implementation may contain bugs or performance problems.
  Do not copy it, mirror it, or use it as a reference for kernel design.
- The implementation must be suitable for correctness and performance
  benchmarking against the project's existing implementations.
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
- Define your model namespace inside `namespace llm` in your standalone header.
  Include the headers your implementation needs directly; do not rely on
  transitive includes from the aggregator or another model header.
- Add one include for your new header to `include/cuda/llm_kernels.cuh`.
- The aggregator must remain a list of includes only; do not put kernel code
  or model namespaces in it.
- Add a dedicated, model-specific demo function at file scope in
  `src/cuda/gpu_demos.cu`. The function must own the demo setup, invocation of
  your convolution wrapper, and output handling.
- Name the demo function `run_<model_name>_convolution_demo`, using the same
  normalized model name as your convolution wrapper.
- Do not put model-specific setup, kernel parameters, wrapper calls, downloads,
  or output handling directly in `runGpuDemos`.
- Add exactly one call to your dedicated demo function from `runGpuDemos`,
  passing `sampleImage`, alongside its existing demo calls.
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
- Modify project files only in your new model header,
  `include/cuda/llm_kernels.cuh`, and `src/cuda/gpu_demos.cu`. In
  `gpu_demos.cu`, add only your dedicated model-specific demo function and its
  single call from `runGpuDemos`.

## Mandatory Scope

- Do not modify any existing model header, namespace, metadata, kernel,
  wrapper, comment, or helper function.
- Do not rename, move, or delete existing code.
- Create exactly one new model header in
  `include/cuda/llm_kernels/`. Create that directory if necessary, but do not
  create any other source/header file or folder.
- Do not change build files, tests, or unrelated project files.
- The only permitted change to `include/cuda/llm_kernels.cuh` is one include
  line for your new model header.
- In `src/cuda/gpu_demos.cu`, do not add model-specific demo logic directly to
  `runGpuDemos`; keep it in your dedicated demo function and add exactly one
  call to that function in `runGpuDemos`.
- Do not add an external dependency or a new CUDA library.
- Add only one new model namespace and its convolution implementation, in
  your standalone model header.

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

7. Create your standalone model header and add its include to the aggregator.
   Do not inspect the aggregator's included model headers.

8. In `src/cuda/gpu_demos.cu`, add a dedicated function named
   `run_<model_name>_convolution_demo` to contain your model's demo logic, then
   add exactly one call to it from `runGpuDemos`. Do not put the demo logic
   directly in `runGpuDemos` or modify unrelated demo code.

9. Record the model/runtime information and generation date in the model
   namespace or comments. Never claim that a model identifier is known when
   the runtime did not expose it.

10. Do not create or edit test files. The kernel contribution and demo call must
   be sufficient for compilation and runtime validation.
