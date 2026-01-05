#pragma once
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <stdexcept>
#include <string>
#include <iostream>

#define CUDA_CHECK(call)                                                        \
  do {                                                                          \
    cudaError_t _err = (call);                                                  \
    if (_err != cudaSuccess) {                                                  \
      std::string msg = std::string("CUDA error: ") + cudaGetErrorString(_err) \
        + " (" + std::to_string((int)_err) + ") at " + __FILE__ + ":"           \
        + std::to_string(__LINE__);                                             \
      throw std::runtime_error(msg);                                            \
    }                                                                           \
  } while (0)

inline int div_up(int a, int b) { return (a + b - 1) / b; }
inline size_t div_up_sz(size_t a, size_t b) { return (a + b - 1) / b; }

struct CudaEventTimer {
  cudaEvent_t start{};
  cudaEvent_t stop{};

  CudaEventTimer() {
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
  }

  ~CudaEventTimer() {
    // Don't throw in destructors.
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
  }

  void begin(cudaStream_t stream = 0) { CUDA_CHECK(cudaEventRecord(start, stream)); }

  float end(cudaStream_t stream = 0) {
    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    return ms;
  }
};

inline void print_device_info() {
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  cudaDeviceProp p{};
  CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
  std::cout << "GPU: " << p.name << " | SMs=" << p.multiProcessorCount
            << " | CC=" << p.major << "." << p.minor
            << " | GlobalMem=" << (p.totalGlobalMem / (1024.0 * 1024.0 * 1024.0)) << " GB\n";
}

inline float max_abs_diff(const float* ref, const float* got, size_t n) {
  float max_err = 0.0f;
  for (size_t i = 0; i < n; ++i) {
    float e = std::fabs(ref[i] - got[i]);
    if (e > max_err) max_err = e;
  }
  return max_err;
}
