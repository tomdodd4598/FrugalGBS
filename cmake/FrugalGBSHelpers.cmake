include(CMakeParseArguments)

function(fgbs_add_gpu_instantiation NAME)
    set(options)
    set(oneValueArgs)
    set(multiValueArgs TARGETS N_VALUES)
    cmake_parse_arguments(FGBS "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if(NOT FGBS_TARGETS)
        message(FATAL_ERROR "fgbs_add_gpu_instantiation() requires at least one target in TARGETS.")
    endif()
    if(NOT FGBS_N_VALUES)
        message(FATAL_ERROR "fgbs_add_gpu_instantiation() requires at least one template size in N_VALUES.")
    endif()

    if(DEFINED FrugalGBS_ENABLE_CUDA)
        set(_fgbs_cuda_enabled "${FrugalGBS_ENABLE_CUDA}")
    elseif(DEFINED FGBS_ENABLE_CUDA)
        set(_fgbs_cuda_enabled "${FGBS_ENABLE_CUDA}")
    else()
        message(FATAL_ERROR "fgbs_add_gpu_instantiation() could not determine whether FrugalGBS was built with CUDA enabled.")
    endif()

    if(NOT _fgbs_cuda_enabled)
        message(FATAL_ERROR "fgbs_add_gpu_instantiation() requires a CUDA-enabled FrugalGBS build.")
    endif()

    if(NOT CMAKE_CUDA_COMPILER)
        message(FATAL_ERROR "fgbs_add_gpu_instantiation() requires CUDA language to be enabled before it is called.")
    endif()

    set(_fgbs_gpu_target FrugalGBS::FrugalGBS_GPU)
    if(NOT TARGET ${_fgbs_gpu_target})
        message(FATAL_ERROR "fgbs_add_gpu_instantiation() requires the ${_fgbs_gpu_target} target to exist.")
    endif()

    foreach(FGBS_TARGET IN LISTS FGBS_TARGETS)
        if(NOT TARGET ${FGBS_TARGET})
            message(FATAL_ERROR "fgbs_add_gpu_instantiation() target \"${FGBS_TARGET}\" does not exist.")
        endif()
    endforeach()

    list(REMOVE_DUPLICATES FGBS_N_VALUES)

    set(FGBS_GPU_INSTANTIATION_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/${NAME}.cu")
    set(FGBS_GPU_INSTANTIATION_SOURCE_CONTENT "#include <fgbs/gpu/gpu_kernel_instantiation.cuh>\n\nnamespace fgbs {\nnamespace gpu {\n\n")
    foreach(FGBS_N IN LISTS FGBS_N_VALUES)
        if(NOT FGBS_N MATCHES "^[0-9]+$")
            message(FATAL_ERROR "fgbs_add_gpu_instantiation() received a non-integer N value: ${FGBS_N}")
        endif()
        string(APPEND FGBS_GPU_INSTANTIATION_SOURCE_CONTENT "FGBS_INSTANTIATE_GPU_KERNELS(${FGBS_N});\n")
    endforeach()
    string(APPEND FGBS_GPU_INSTANTIATION_SOURCE_CONTENT "\n} // namespace gpu\n} // namespace fgbs\n")

    file(GENERATE OUTPUT "${FGBS_GPU_INSTANTIATION_SOURCE}" CONTENT "${FGBS_GPU_INSTANTIATION_SOURCE_CONTENT}")

    add_library(${NAME} OBJECT "${FGBS_GPU_INSTANTIATION_SOURCE}")
    target_link_libraries(${NAME} PRIVATE ${_fgbs_gpu_target})
    set_target_properties(${NAME} PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED YES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED YES
    )

    foreach(FGBS_TARGET IN LISTS FGBS_TARGETS)
        target_sources(${FGBS_TARGET} PRIVATE $<TARGET_OBJECTS:${NAME}>)
    endforeach()
endfunction()
