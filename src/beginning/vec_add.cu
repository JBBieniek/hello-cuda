#include "common.cuh"

#include <vector>
#include <random>
#include <iostream>

__global__ void vec_add_kernel(const float* __restrict__ a,
                               const float* __restrict__ b,
                               float* __restrict__ c,
                               size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

struct VecAddResult {
  size_t n = 0;
  float max_err = 0.0f;
  float avg_ms = 0.0f;
  float gb_per_s = 0.0f;
};

static void vec_add_cpu(const float* a, const float* b, float* c, size_t n) {
  for (size_t i = 0; i < n; ++i) c[i] = a[i] + b[i];
}

VecAddResult run_vec_add(size_t n, int warmup_iters, int iters) {
  if (n == 0) throw std::runtime_error("n must be > 0");
  if (iters <= 0) throw std::runtime_error("iters must be > 0");

  // Host buffers
  std::vector<float> h_a(n), h_b(n), h_c(n), h_ref(n);

  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (size_t i = 0; i < n; ++i) {
    h_a[i] = dist(rng);
    h_b[i] = dist(rng);
  }

  // CPU reference
  vec_add_cpu(h_a.data(), h_b.data(), h_ref.data(), n);

  // Device buffers
  float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
  CUDA_CHECK(cudaMalloc(&d_a, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_b, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_c, n * sizeof(float)));

  CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), n * sizeof(float), cudaMemcpyHostToDevice));

  const int threads = 256;
  const int blocks = (int)div_up_sz(n, (size_t)threads);

  // Warmup (compiles kernels, stabilizes clocks a bit)
  for (int i = 0; i < warmup_iters; ++i) {
    vec_add_kernel<<<blocks, threads>>>(d_a, d_b, d_c, n);
  }
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  // Timed
  CudaEventTimer timer;
  timer.begin();
  for (int i = 0; i < iters; ++i) {
    vec_add_kernel<<<blocks, threads>>>(d_a, d_b, d_c, n);
  }
  CUDA_CHECK(cudaGetLastError());
  float total_ms = timer.end();
  CUDA_CHECK(cudaDeviceSynchronize());

  // Copy back and verify
  CUDA_CHECK(cudaMemcpy(h_c.data(), d_c, n * sizeof(float), cudaMemcpyDeviceToHost));
  float max_err = max_abs_diff(h_ref.data(), h_c.data(), n);

  CUDA_CHECK(cudaFree(d_a));
  CUDA_CHECK(cudaFree(d_b));
  CUDA_CHECK(cudaFree(d_c));

  VecAddResult r;
  r.n = n;
  r.max_err = max_err;
  r.avg_ms = total_ms / (float)iters;

  // Bandwidth model for vec_add:
  // reads: a + b (2 loads), writes: c (1 store)
  // bytes per element = 3 * sizeof(float)
  double bytes = (double)n * 3.0 * (double)sizeof(float);
  double sec = (r.avg_ms / 1000.0);
  r.gb_per_s = (float)((bytes / sec) / 1e9);

  return r;
}