# cmake/backends/macuda.cmake - Intel Mac CUDA toolchain via macuda (tinycudart/tinycublas/tinynv + Docker nvcc).
#
# Replaces enable_language(CUDA) / find_package(CUDAToolkit) on macOS when STRATA_ENABLE_MACUDA=ON.
# Provides CUDA::cudart, CUDA::cublas, and CUDA::cuda_driver backed by the vendored macuda shim (third_party/intel-mac-cuda,
# from https://github.com/buyddy/intel-mac-cuda) + src/platform/macuda_compat.c, and lowers every target's .cu sources
# at end of configure to split nvcc(--fatbin) + clang++(--cuda-host-only).  Setup: docs/MAC_INTEL_CUDA.md.
#
#   STRATA_MACUDA_SHIM_DIR   the cuda-shim tree, built for sm_86 (build/shim-sm_86) and holding the CUDA headers
#                            (cuda-13/).  Default: third_party/intel-mac-cuda/vendor/macuda/cuda-shim, built by
#                            tools/build_macuda_shim.sh.
#   STRATA_MACUDA_DEMANGLE   LLVM's libLLVMDemangle.a, which the shim links.  Default: the one beside the C++ compiler
#                            (the LLVM 20 toolchain the shim was built with).

macro(strata_macuda_toolchain)
  enable_language(C)
  enable_language(OBJCXX)
  get_filename_component(_macuda_shim_default "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/intel-mac-cuda/vendor/macuda/cuda-shim" ABSOLUTE)
  set(STRATA_MACUDA_SHIM_DIR "${_macuda_shim_default}" CACHE PATH "macuda cuda-shim tree holding build/shim-sm_86")
  set(_macuda_shim_dir "${STRATA_MACUDA_SHIM_DIR}")
  set(_macuda_shim_build "${_macuda_shim_dir}/build/shim-sm_86")
  message(STATUS "macuda shim: ${_macuda_shim_build}")
  set(_macuda_cuda_path "${_macuda_shim_dir}/cuda-13")
  set(_macuda_cuda_inc "${_macuda_cuda_path}/include")
  set(_macuda_cccl_inc "${_macuda_cuda_path}/include/cccl")
  get_filename_component(_macuda_cxx_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
  get_filename_component(_macuda_demangle_default "${_macuda_cxx_dir}/../lib/libLLVMDemangle.a" ABSOLUTE)
  set(STRATA_MACUDA_DEMANGLE "${_macuda_demangle_default}" CACHE FILEPATH "LLVM's libLLVMDemangle.a for the macuda shim")
  set(_macuda_demangle "${STRATA_MACUDA_DEMANGLE}")
  set(_macuda_nvcc "${CMAKE_CURRENT_SOURCE_DIR}/../tools/macuda_nvcc.sh")

  foreach(_req
      "${_macuda_cuda_inc}/cuda_runtime.h"
      "${_macuda_shim_build}/libtinycudart.a"
      "${_macuda_shim_build}/libtinycublas.a"
      "${_macuda_shim_build}/nv/libtinynv.a"
      "${_macuda_demangle}"
      "${_macuda_nvcc}")
    if(NOT EXISTS "${_req}")
      message(FATAL_ERROR "STRATA_ENABLE_MACUDA: required file missing: ${_req}\n"
                          "Build the macuda shim and fetch the CUDA headers first: tools/build_macuda_shim.sh <LLVM 20 prefix> "
                          "(docs/MAC_INTEL_CUDA.md)")
    endif()
  endforeach()

  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "native")
    set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "CUDA architectures (macuda sm_86)" FORCE)
  endif()
  set(CMAKE_CUDA_COMPILER_VERSION "13.0.3" CACHE STRING "macuda container nvcc version" FORCE)
  set(CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES "${_macuda_cuda_inc}")

  set(STRATA_MACUDA_NVCC "${_macuda_nvcc}" CACHE FILEPATH "macuda split CUDA compiler wrapper" FORCE)

  add_library(strata_macuda_compat OBJECT src/platform/macuda_compat.c)
  set_target_properties(strata_macuda_compat PROPERTIES C_STANDARD 11 POSITION_INDEPENDENT_CODE ON)
  target_include_directories(strata_macuda_compat PRIVATE
    "${_macuda_cuda_inc}"
    "${_macuda_shim_dir}/include"
    "${_macuda_shim_dir}/compat-x86_64")

  add_library(macuda_tinynv STATIC IMPORTED GLOBAL)
  set_target_properties(macuda_tinynv PROPERTIES IMPORTED_LOCATION "${_macuda_shim_build}/nv/libtinynv.a")

  add_library(macuda_tinycudart STATIC IMPORTED GLOBAL)
  set_target_properties(macuda_tinycudart PROPERTIES IMPORTED_LOCATION "${_macuda_shim_build}/libtinycudart.a")

  add_library(macuda_tinycublas STATIC IMPORTED GLOBAL)
  set_target_properties(macuda_tinycublas PROPERTIES IMPORTED_LOCATION "${_macuda_shim_build}/libtinycublas.a")

  add_library(macuda_llvm_demangle STATIC IMPORTED GLOBAL)
  set_target_properties(macuda_llvm_demangle PROPERTIES IMPORTED_LOCATION "${_macuda_demangle}")

  add_library(CUDA::cudart INTERFACE IMPORTED GLOBAL)
  set_target_properties(CUDA::cudart PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${_macuda_cuda_inc};${_macuda_cccl_inc};${_macuda_shim_dir}/compat-x86_64"
    INTERFACE_COMPILE_DEFINITIONS "_ALLOW_UNSUPPORTED_LIBCPP;STRATA_ENABLE_MACUDA=1"
    INTERFACE_LINK_LIBRARIES "$<TARGET_OBJECTS:strata_macuda_compat>;macuda_tinycudart;macuda_tinynv;macuda_llvm_demangle;-lc++")

  add_library(CUDA::cublas INTERFACE IMPORTED GLOBAL)
  set_target_properties(CUDA::cublas PROPERTIES
    INTERFACE_LINK_LIBRARIES "macuda_tinycublas;CUDA::cudart")

  add_library(CUDA::cuda_driver INTERFACE IMPORTED GLOBAL)
  set_target_properties(CUDA::cuda_driver PROPERTIES
    INTERFACE_LINK_LIBRARIES "CUDA::cudart")

  include_directories(BEFORE "${_macuda_cuda_inc}" "${_macuda_cccl_inc}" "${_macuda_shim_dir}/compat-x86_64")
  add_compile_definitions(STRATA_ENABLE_MACUDA=1 _ALLOW_UNSUPPORTED_LIBCPP=1)

  set(_strata_gpu_runtime_target CUDA::cudart)
  set(_strata_gpu_blas_target CUDA::cublas)
  set(_strata_gpu_include_directories "${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}")

  # Tier 2 discrete Metal GPU expert card (AMD Radeon RX Vega 64)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(_metal_src_hdr "${CMAKE_BINARY_DIR}/generated/metal_expert_card_src.hpp")
  add_custom_command(
    OUTPUT "${_metal_src_hdr}"
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/../tools/gen_metal_card_src.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/include/strata/quant/strata-quant-common.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/metal/src/poly/dequant.metal"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/poly/metal_expert_card.metal"
      "${_metal_src_hdr}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/../tools/gen_metal_card_src.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/include/strata/quant/strata-quant-common.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/metal/src/poly/dequant.metal"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/poly/metal_expert_card.metal"
    COMMENT "Generating Metal ExpertCard shader bundle"
    VERBATIM
  )
  add_library(strata_poly_metal_card STATIC
    src/poly/metal_expert_card.mm
    "${_metal_src_hdr}")
  set_target_properties(strata_poly_metal_card PROPERTIES CXX_STANDARD 17 POSITION_INDEPENDENT_CODE ON)
  target_include_directories(strata_poly_metal_card PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/poly"
    "${CMAKE_BINARY_DIR}/generated")
  target_link_libraries(strata_poly_metal_card PUBLIC
    strata_quant
    "-framework Metal"
    "-framework Foundation")

  if(STRATA_BUILD_TESTS)
    add_executable(poly_metal_expert_card_test src/poly/metal_expert_card_test.cpp)
    target_include_directories(poly_metal_expert_card_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/poly")
    set_target_properties(poly_metal_expert_card_test PROPERTIES CXX_STANDARD 17)
    target_link_libraries(poly_metal_expert_card_test PRIVATE strata_poly_metal_card strata_quant)
    add_test(NAME poly_metal_expert_card_test COMMAND poly_metal_expert_card_test)
    set_tests_properties(poly_metal_expert_card_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  endif()

  message(STATUS "Strata: macuda enabled (arch sm_${CMAKE_CUDA_ARCHITECTURES}, nvcc ${CMAKE_CUDA_COMPILER_VERSION} -> Intel Mac 3090 + Vega 64 Metal Tier 2)")
endmacro()

function(_strata_macuda_collect_dirs out_var dir)
  set(_dirs "${dir}")
  get_property(_subs DIRECTORY "${dir}" PROPERTY SUBDIRECTORIES)
  foreach(_sub IN LISTS _subs)
    _strata_macuda_collect_dirs(_sub_dirs "${_sub}")
    list(APPEND _dirs ${_sub_dirs})
  endforeach()
  set(${out_var} "${_dirs}" PARENT_SCOPE)
endfunction()

# Must run once at the end of root CMakeLists.txt after all CUDA targets exist.
function(strata_macuda_finalize)
  _strata_macuda_collect_dirs(_all_dirs "${CMAKE_CURRENT_SOURCE_DIR}")
  set(_count 0)

  foreach(_dir IN LISTS _all_dirs)
    get_property(_targets DIRECTORY "${_dir}" PROPERTY BUILDSYSTEM_TARGETS)
    foreach(_tgt IN LISTS _targets)
      get_target_property(_imported "${_tgt}" IMPORTED)
      get_target_property(_alias "${_tgt}" ALIASED_TARGET)
      get_target_property(_type "${_tgt}" TYPE)
      if(_imported OR _alias OR _type STREQUAL "INTERFACE_LIBRARY" OR _type STREQUAL "UTILITY")
        continue()
      endif()

      get_target_property(_srcs "${_tgt}" SOURCES)
      if(NOT _srcs)
        continue()
      endif()

      if(_srcs MATCHES "expert_card\\.cpp")
        target_link_libraries("${_tgt}" PRIVATE strata_poly_metal_card)
      endif()

      set(_cu_srcs)
      foreach(_s IN LISTS _srcs)
        if(_s MATCHES "\\.cu$")
          list(APPEND _cu_srcs "${_s}")
        endif()
      endforeach()
      if(NOT _cu_srcs)
        continue()
      endif()

      get_target_property(_src_dir "${_tgt}" SOURCE_DIR)
      get_target_property(_tgt_opts "${_tgt}" COMPILE_OPTIONS)
      set(_cu_extra_opts)
      if(_tgt_opts MATCHES "use_fast_math")
        list(APPEND _cu_extra_opts -use_fast_math)
      endif()

      set(_obj_dir "${CMAKE_BINARY_DIR}/macuda_objs/${_tgt}")
      file(MAKE_DIRECTORY "${_obj_dir}")

      set(_objs)
      foreach(_cu IN LISTS _cu_srcs)
        if(IS_ABSOLUTE "${_cu}")
          set(_cu_abs "${_cu}")
        else()
          set(_cu_abs "${_src_dir}/${_cu}")
        endif()

        # Check per-source compile options/definitions (e.g. AVX2/fast-math flags)
        set(_sf_opts)
        set(_sf_defs)
        get_source_file_property(_sf_opts_rel "${_cu}" DIRECTORY "${_dir}" COMPILE_OPTIONS)
        get_source_file_property(_sf_opts_abs "${_cu_abs}" DIRECTORY "${_dir}" COMPILE_OPTIONS)
        if(_sf_opts_rel)
          list(APPEND _sf_opts ${_sf_opts_rel})
        elseif(_sf_opts_abs)
          list(APPEND _sf_opts ${_sf_opts_abs})
        endif()
        get_source_file_property(_sf_defs_rel "${_cu}" DIRECTORY "${_dir}" COMPILE_DEFINITIONS)
        get_source_file_property(_sf_defs_abs "${_cu_abs}" DIRECTORY "${_dir}" COMPILE_DEFINITIONS)
        if(_sf_defs_rel)
          list(APPEND _sf_defs "-D$<JOIN:${_sf_defs_rel},;-D>")
        elseif(_sf_defs_abs)
          list(APPEND _sf_defs "-D$<JOIN:${_sf_defs_abs},;-D>")
        endif()

        string(MD5 _cu_hash "${_tgt}:${_cu_abs}")
        string(SUBSTRING "${_cu_hash}" 0 8 _cu_short)
        get_filename_component(_cu_name "${_cu_abs}" NAME_WE)
        set(_obj "${_obj_dir}/${_cu_short}_${_cu_name}.cu.o")
        set(_dep "${_obj_dir}/${_cu_short}_${_cu_name}.cu.d")

        # Mark original .cu source header-only so CMake delegates compilation to our custom command
        set_source_files_properties("${_cu}" TARGET_DIRECTORY "${_tgt}" PROPERTIES HEADER_FILE_ONLY TRUE)
        set_source_files_properties("${_cu_abs}" TARGET_DIRECTORY "${_tgt}" PROPERTIES HEADER_FILE_ONLY TRUE)

        set(_inc_expr "$<FILTER:$<TARGET_PROPERTY:${_tgt},INCLUDE_DIRECTORIES>,EXCLUDE,^$>")
        set(_def_expr "$<FILTER:$<TARGET_PROPERTY:${_tgt},COMPILE_DEFINITIONS>,EXCLUDE,^$>")

        add_custom_command(
          OUTPUT "${_obj}"
          COMMAND "${CMAKE_COMMAND}" -E env
            "MACUDA_SHIM_ROOT=${_macuda_shim_dir}" "MACUDA_CUDA_PATH=${_macuda_cuda_path}" "MACUDA_CLANG=${CMAKE_CXX_COMPILER}"
            "${STRATA_MACUDA_NVCC}"
            "${_cu_abs}"
            -o "${_obj}"
            -MD -MF "${_dep}"
            "-std=c++$<IF:$<BOOL:$<TARGET_PROPERTY:${_tgt},CXX_STANDARD>>,$<TARGET_PROPERTY:${_tgt},CXX_STANDARD>,17>"
            "$<$<CONFIG:Debug>:-O0>"
            "$<$<NOT:$<CONFIG:Debug>>:-O2>"
            "$<$<BOOL:${_inc_expr}>:-I$<JOIN:${_inc_expr},;-I>>"
            "$<$<BOOL:${_def_expr}>:-D$<JOIN:${_def_expr},;-D>>"
            ${_cu_extra_opts}
            ${_sf_opts}
            ${_sf_defs}
          DEPENDS "${_cu_abs}" "${STRATA_MACUDA_NVCC}"
          DEPFILE "${_dep}"
          COMMENT "macuda nvcc+clang: ${_cu_name}.cu (${_tgt})"
          VERBATIM
          COMMAND_EXPAND_LISTS
        )
        set_source_files_properties("${_obj}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
        list(APPEND _objs "${_obj}")
        math(EXPR _count "${_count} + 1")
      endforeach()

      if(_type STREQUAL "OBJECT_LIBRARY")
        set("_macuda_objlib_objs_${_tgt}" "${_objs}")
        list(APPEND _macuda_objlibs "${_tgt}")
        set_target_properties("${_tgt}" PROPERTIES LINKER_LANGUAGE CXX)
      else()
        target_sources("${_tgt}" PRIVATE ${_objs})
        set_target_properties("${_tgt}" PROPERTIES LINKER_LANGUAGE CXX)
      endif()
    endforeach()
  endforeach()

  if(_macuda_objlibs)
    foreach(_dir IN LISTS _all_dirs)
      get_property(_targets DIRECTORY "${_dir}" PROPERTY BUILDSYSTEM_TARGETS)
      foreach(_tgt IN LISTS _targets)
        get_target_property(_imported "${_tgt}" IMPORTED)
        get_target_property(_alias "${_tgt}" ALIASED_TARGET)
        get_target_property(_type "${_tgt}" TYPE)
        if(_imported OR _alias OR _type STREQUAL "INTERFACE_LIBRARY" OR _type STREQUAL "UTILITY")
          continue()
        endif()
        get_target_property(_srcs "${_tgt}" SOURCES)
        if(NOT _srcs)
          continue()
        endif()
        foreach(_objlib IN LISTS _macuda_objlibs)
          if(_srcs MATCHES "\\$<TARGET_OBJECTS:${_objlib}>" AND DEFINED "_macuda_objlib_objs_${_objlib}")
            target_sources("${_tgt}" PRIVATE ${_macuda_objlib_objs_${_objlib}})
            set_target_properties("${_tgt}" PROPERTIES LINKER_LANGUAGE CXX)
          endif()
        endforeach()
      endforeach()
    endforeach()
  endif()

  message(STATUS "Strata macuda: wired ${_count} .cu translation units via macuda_nvcc.sh")
endfunction()
