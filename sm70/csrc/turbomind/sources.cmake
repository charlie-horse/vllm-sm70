# TurboMind SM70 GEMM core and ops: source list for the _sm70_C extension.
#
# sm70/CMakeLists.txt does `include(csrc/turbomind/sources.cmake)` when this
# file exists. Sources are appended to SM70_CXX_SRCS / SM70_CUDA_SRCS /
# SM70_INCLUDE_DIRS only when CUDA and sm_70 were found (a CPU-only build has
# none). VLLM_SM70_TM_SRCS / VLLM_SM70_TM_INCLUDE_DIRS stay set for reference.
#
# AWQ/int4 kernels are compiled only with -DVLLM_SM70_TM_AWQ (e.g. by setting
# VLLM_SM70_TM_AWQ=ON before the include). Requires C++20 / CUDA C++20
# (gemm.cu uses string_view::starts_with); torch's default nvcc flags apply.
# qwen38_prefill_cutlass.cu needs CUTLASS headers: pass
# -DVLLM_SM70_CUTLASS_DIR=<cutlass tree>. Link: CUDA::cudart and
# CUDA::cublas/cublasLt (headers only via cuda_utils.h), plus torch.

set(_VLLM_SM70_TM_ROOT "${CMAKE_CURRENT_LIST_DIR}")
set(_VLLM_SM70_TM_LM "${_VLLM_SM70_TM_ROOT}/lmdeploy/src/turbomind")

set(VLLM_SM70_TM_INCLUDE_DIRS
  # "src/turbomind/..." includes.
  "${_VLLM_SM70_TM_ROOT}/lmdeploy"
  # sm70_policy.h shim, tm_config.h and the op headers.
  "${_VLLM_SM70_TM_ROOT}/ops")

set(VLLM_SM70_TM_SRCS
  # TurboMind GEMM core.
  "${_VLLM_SM70_TM_LM}/core/check.cc"
  "${_VLLM_SM70_TM_LM}/core/layout.cc"
  "${_VLLM_SM70_TM_LM}/core/context.cc"
  "${_VLLM_SM70_TM_LM}/core/allocator.cc"
  "${_VLLM_SM70_TM_LM}/core/buffer.cc"
  "${_VLLM_SM70_TM_LM}/core/stream.cc"
  "${_VLLM_SM70_TM_LM}/utils/logger.cc"
  "${_VLLM_SM70_TM_LM}/utils/parser.cc"
  "${_VLLM_SM70_TM_LM}/kernels/gemm/gemm.cu"
  "${_VLLM_SM70_TM_LM}/kernels/gemm/kernel.cu"
  "${_VLLM_SM70_TM_LM}/kernels/gemm/dispatch_cache.cu"
  "${_VLLM_SM70_TM_LM}/kernels/gemm/context.cu"
  "${_VLLM_SM70_TM_LM}/kernels/gemm/convert_v3.cu"
  "${_VLLM_SM70_TM_LM}/kernels/gemm/cast.cu"
  "${_VLLM_SM70_TM_LM}/kernels/gemm/unpack.cu"
  "${_VLLM_SM70_TM_LM}/kernels/gemm/tuner/cache_utils.cu"
  "${_VLLM_SM70_TM_LM}/kernels/gemm/tuner/measurer.cu"
  "${_VLLM_SM70_TM_LM}/kernels/gemm/tuner/sampler.cu"
  "${_VLLM_SM70_TM_LM}/kernels/gemm/tuner/stopping_criterion.cc"
  "${_VLLM_SM70_TM_LM}/kernels/gemm/tuner/params.cc"
  "${_VLLM_SM70_TM_LM}/kernels/gemm/kernel/sm70_884_4.cu"
  "${_VLLM_SM70_TM_LM}/kernels/gemm/kernel/sm70_884_8.cu"
  "${_VLLM_SM70_TM_LM}/kernels/gemm/kernel/sm70_884_16.cu"
  "${_VLLM_SM70_TM_ROOT}/ops/tm_registry_sm70.cu"
  "${_VLLM_SM70_TM_ROOT}/ops/gemm_runtime.cpp"
  # Dense + MoE ops.
  "${_VLLM_SM70_TM_ROOT}/ops/tm_f16_sm70.cu"
  "${_VLLM_SM70_TM_ROOT}/ops/tm_fp8_sm70.cu"
  "${_VLLM_SM70_TM_ROOT}/ops/tm_nvfp4_sm70.cu"
  "${_VLLM_SM70_TM_ROOT}/ops/tm_moe_sm70.cu"
  "${_VLLM_SM70_TM_ROOT}/ops/qwen38_prefill_cutlass.cu"
  # Flint NVFP4 M<=2 GEMV; calls nvfp4_gemm_sm70_out for M > 2.
  "${_VLLM_SM70_TM_ROOT}/ops/nvfp4_tm_gemv_sm70.cu"
  # GGUF Q4_K/Q6_K routed-expert MoE M<=8 decode (lossless planes).
  "${_VLLM_SM70_TM_ROOT}/ops/gguf_tmq_moe_sm70.cu"
  # GGUF Q4_K/Q6_K dense M<=8 projection (lossless planes).
  "${_VLLM_SM70_TM_ROOT}/ops/gguf_tmq_dense_sm70.cu"
  # AWQ/int4 dense; an empty TU unless VLLM_SM70_TM_AWQ is on.
  "${_VLLM_SM70_TM_ROOT}/ops/tm_awq_sm70.cu")

set(VLLM_SM70_TM_DEFINITIONS "")
if(VLLM_SM70_TM_AWQ)
  list(APPEND VLLM_SM70_TM_DEFINITIONS "VLLM_SM70_TM_AWQ=1")
endif()

if(SM70_HAS_CUDA AND SM70_ARCHS)
  if(NOT VLLM_SM70_CUTLASS_DIR)
    message(FATAL_ERROR
      "vllm_sm70: TurboMind ops (K03) need CUTLASS headers for "
      "qwen38_prefill_cutlass.cu; set -DVLLM_SM70_CUTLASS_DIR=<cutlass tree>.")
  endif()
  foreach(_src IN LISTS VLLM_SM70_TM_SRCS)
    if(_src MATCHES "\\.cu$")
      list(APPEND SM70_CUDA_SRCS "${_src}")
    else()
      list(APPEND SM70_CXX_SRCS "${_src}")
    endif()
    if(VLLM_SM70_TM_DEFINITIONS)
      # COMPILE_OPTIONS carries the sm_70 gencode; definitions are separate.
      set_property(SOURCE "${_src}" APPEND PROPERTY
        COMPILE_DEFINITIONS ${VLLM_SM70_TM_DEFINITIONS})
    endif()
  endforeach()
  list(APPEND SM70_INCLUDE_DIRS ${VLLM_SM70_TM_INCLUDE_DIRS})
  message(STATUS "vllm_sm70: TurboMind core + ops (K02/K03)"
                 " AWQ=${VLLM_SM70_TM_AWQ}")
endif()

unset(_VLLM_SM70_TM_LM)
unset(_VLLM_SM70_TM_ROOT)
