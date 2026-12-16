# cmake/strata_pch.cmake
# Precompiled Headers (PCH) for fast incremental C++ builds (W33-BLD-01).
#
# Safety invariants:
#   1. All headers are guarded with $<$<COMPILE_LANGUAGE:CXX>:...> so CUDA (.cu),
#      HIP, C, and ObjC/ObjC++ files never receive C++ PCH flags.
#   2. Any non-CXX source OR any source file carrying custom per-file COMPILE_OPTIONS
#      (e.g. AVX-512 / AVX2 / AVX1 / -march= / /arch: / -ffp-contract=) is explicitly
#      marked SKIP_PRECOMPILE_HEADERS ON, preserving Rule #795 (0 %zmm in non-AVX512 TUs).
#   3. Never attached to strata_kernels_cpu, strata_quant, or strata_hy4_flash_cpu.
#   4. Fully compatible with ccache (sloppiness=pch_defines,time_macros,include_file_ctime,include_file_mtime).

option(STRATA_ENABLE_PCH "Enable C++ precompiled headers for faster incremental builds" ON)

function(strata_apply_cxx_pch target)
  if(NOT STRATA_ENABLE_PCH)
    return()
  endif()
  if(NOT TARGET "${target}")
    return()
  endif()

  get_target_property(_pch_srcs "${target}" SOURCES)
  if(_pch_srcs)
    foreach(_src IN LISTS _pch_srcs)
      if(_src MATCHES "\\$<")
        continue()
      endif()
      set(_skip_pch OFF)
      if(_src MATCHES "\\.(cu|c|m|mm)$")
        set(_skip_pch ON)
      else()
        get_source_file_property(_src_lang "${_src}" LANGUAGE)
        if(_src_lang AND NOT _src_lang STREQUAL "CXX")
          set(_skip_pch ON)
        endif()
        get_source_file_property(_src_opts "${_src}" COMPILE_OPTIONS)
        if(_src_opts AND NOT _src_opts STREQUAL "NOTFOUND")
          set(_skip_pch ON)
        endif()
      endif()
      if(_skip_pch)
        set_source_files_properties("${_src}" PROPERTIES SKIP_PRECOMPILE_HEADERS ON)
      endif()
    endforeach()
  endif()

  target_precompile_headers("${target}" PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:<algorithm>>
    $<$<COMPILE_LANGUAGE:CXX>:<array>>
    $<$<COMPILE_LANGUAGE:CXX>:<atomic>>
    $<$<COMPILE_LANGUAGE:CXX>:<charconv>>
    $<$<COMPILE_LANGUAGE:CXX>:<chrono>>
    $<$<COMPILE_LANGUAGE:CXX>:<cmath>>
    $<$<COMPILE_LANGUAGE:CXX>:<condition_variable>>
    $<$<COMPILE_LANGUAGE:CXX>:<cstdint>>
    $<$<COMPILE_LANGUAGE:CXX>:<cstdio>>
    $<$<COMPILE_LANGUAGE:CXX>:<cstdlib>>
    $<$<COMPILE_LANGUAGE:CXX>:<cstring>>
    $<$<COMPILE_LANGUAGE:CXX>:<deque>>
    $<$<COMPILE_LANGUAGE:CXX>:<exception>>
    $<$<COMPILE_LANGUAGE:CXX>:<filesystem>>
    $<$<COMPILE_LANGUAGE:CXX>:<fstream>>
    $<$<COMPILE_LANGUAGE:CXX>:<functional>>
    $<$<COMPILE_LANGUAGE:CXX>:<future>>
    $<$<COMPILE_LANGUAGE:CXX>:<iostream>>
    $<$<COMPILE_LANGUAGE:CXX>:<limits>>
    $<$<COMPILE_LANGUAGE:CXX>:<map>>
    $<$<COMPILE_LANGUAGE:CXX>:<memory>>
    $<$<COMPILE_LANGUAGE:CXX>:<mutex>>
    $<$<COMPILE_LANGUAGE:CXX>:<new>>
    $<$<COMPILE_LANGUAGE:CXX>:<numeric>>
    $<$<COMPILE_LANGUAGE:CXX>:<optional>>
    $<$<COMPILE_LANGUAGE:CXX>:<set>>
    $<$<COMPILE_LANGUAGE:CXX>:<sstream>>
    $<$<COMPILE_LANGUAGE:CXX>:<stdexcept>>
    $<$<COMPILE_LANGUAGE:CXX>:<string>>
    $<$<COMPILE_LANGUAGE:CXX>:<thread>>
    $<$<COMPILE_LANGUAGE:CXX>:<unordered_map>>
    $<$<COMPILE_LANGUAGE:CXX>:<utility>>
    $<$<COMPILE_LANGUAGE:CXX>:<vector>>
  )
endfunction()
