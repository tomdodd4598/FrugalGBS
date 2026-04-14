find_package(Catch2 3 REQUIRED CONFIG HINTS "${FGBS_CATCH2_DIR}")
message(STATUS "Using external Catch2 (${Catch2_DIR})")

set(FGBS_TEST_SOURCES
    test_cumulant_utils.cpp
    test_fgbs_consts.cpp
    test_fgbs_structs.cpp
    test_fgbs_utils.cpp
    test_slice.cpp
    test_stat_structs.cpp
    test_type_utils.cpp
    util/test_bitstring_utils.cpp
    util/test_file_utils.cpp
    util/test_io_utils.cpp
    util/test_iter_utils.cpp
    util/test_macro_utils.cpp
    util/test_math_utils.cpp
    util/test_matrix_utils.cpp
    util/test_mmpy_format.cpp
    util/test_random_simd.cpp
    util/test_random_utils.cpp
    test_stat_utils.cpp
    util/test_string_utils.cpp
    util/test_time_utils.cpp
    util/test_tuple_utils.cpp
    test_sampler_frontend.cpp
    test_vacuum.cpp
)

if(FGBS_ENABLE_CUDA)
    list(APPEND FGBS_TEST_SOURCES
        gpu/test_gpu_kernels.cpp
        gpu/test_gpu_structs.cu
        gpu/test_gpu_utils.cu
    )
    set(FGBS_TEST_TARGET FrugalGBS::FrugalGBS_GPU)
else()
    list(APPEND FGBS_TEST_SOURCES
        cpu/test_sampler_cpu_backend.cpp
    )
    set(FGBS_TEST_TARGET FrugalGBS::FrugalGBS_CPU)
endif()

add_executable(FrugalGBSTests ${FGBS_TEST_SOURCES})

target_link_libraries(FrugalGBSTests PRIVATE ${FGBS_TEST_TARGET} Catch2::Catch2WithMain)
if(FGBS_ENABLE_CUDA)
    fgbs_add_gpu_instantiation(fgbs_tests_gpu_bridge
        TARGETS FrugalGBSTests
        N_VALUES 100
    )
endif()

include(Catch)
catch_discover_tests(FrugalGBSTests)

configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/package/Package.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/Package.cmake
    @ONLY
)

add_test(
    NAME FrugalGBSPackage
    COMMAND
        ${CMAKE_COMMAND}
        -DFGBS_PACKAGE_TEST_CONFIG=$<CONFIG>
        -P
        ${CMAKE_CURRENT_BINARY_DIR}/Package.cmake
)
set_tests_properties(FrugalGBSPackage PROPERTIES LABELS "package")
