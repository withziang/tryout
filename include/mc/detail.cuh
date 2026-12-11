#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <memory>
#include <stdexcept>

namespace mc::detail {

inline constexpr double pi = 3.14159265358979323846;

inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct device_deleter {
    void operator()(void* p) const { cudaFree(p); }
};

template <class T>
using device_ptr = std::unique_ptr<T[], device_deleter>;

template <class T>
device_ptr<T> allocate(std::size_t n) {
    T* p = nullptr;
    check(cudaMalloc(&p, n * sizeof(T)));
    return device_ptr<T>(p);
}

template <class T>
void upload(T* dst, const T* src, std::size_t n) {
    check(cudaMemcpy(dst, src, n * sizeof(T), cudaMemcpyHostToDevice));
}

template <class T>
void download(T* dst, const T* src, std::size_t n) {
    check(cudaMemcpy(dst, src, n * sizeof(T), cudaMemcpyDeviceToHost));
}

}
