cmake_minimum_required(VERSION 3.18)

project(FrugalGBSPackage LANGUAGES CXX)

include(CheckLanguage)

find_package(FrugalGBS CONFIG REQUIRED)

add_executable(fgbs_package_cpu main.cpp)
target_link_libraries(fgbs_package_cpu PRIVATE FrugalGBS::FrugalGBS_CPU)

if(TARGET FrugalGBS::FrugalGBS_GPU)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    else()
        message(FATAL_ERROR "FrugalGBS package test requires a CUDA compiler when the installed package uses the GPU backend.")
    endif()

    add_executable(fgbs_package_gpu main.cpp)
    target_link_libraries(fgbs_package_gpu PRIVATE FrugalGBS::FrugalGBS_GPU)
    fgbs_add_gpu_instantiation(fgbs_package_gpu_bridge
        TARGETS fgbs_package_gpu
        N_VALUES 100
    )
endif()

include(CTest)
add_test(NAME fgbs_package_cpu_run COMMAND fgbs_package_cpu)
if(TARGET FrugalGBS::FrugalGBS_GPU)
    add_test(NAME fgbs_package_gpu_run COMMAND fgbs_package_gpu)
endif()
