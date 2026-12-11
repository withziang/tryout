cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(mc LANGUAGES CXX CUDA)

add_library(mc INTERFACE)
add_library(mc::mc ALIAS mc)
target_include_directories(mc INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
target_compile_features(mc INTERFACE cxx_std_17 cuda_std_17)

if(PROJECT_IS_TOP_LEVEL)
    foreach(name pi option arm)
        add_executable(${name} examples/${name}.cu)
        target_link_libraries(${name} PRIVATE mc::mc)
    endforeach()

    enable_testing()
    foreach(name estimate plan)
        add_executable(${name}_test tests/${name}.cu)
        target_link_libraries(${name}_test PRIVATE mc::mc)
        add_test(NAME ${name} COMMAND ${name}_test)
    endforeach()
endif()
