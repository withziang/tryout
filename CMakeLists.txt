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
    add_executable(arm examples/arm.cu)
    target_link_libraries(arm PRIVATE mc::mc)

    enable_testing()
    add_executable(plan_test tests/plan.cu)
    target_link_libraries(plan_test PRIVATE mc::mc)
    add_test(NAME plan COMMAND plan_test)
endif()
