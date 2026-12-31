#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

namespace sglang {
namespace {
// Stable C4 top-512. One CTA owns one query. Only histogram counts use atomics.
// Valid window up to 9216 positions, int32 lengths and page table, page size 64.
namespace c4local {
__device__ __forceinline__ unsigned scan(unsigned x, int lane) {
#pragma unroll
  for (int d = 1; d < 32; d *= 2) {
    unsigned y = __shfl_up_sync(0xffffffffu, x, d);
    if (lane >= d) x += y;
  }
  return x;
}
__device__ __forceinline__ unsigned ordered(float x) {
  unsigned u = __float_as_uint(x);
  // descending, NaNs first as in argsort(descending=True), signed zeros tie.
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0;
  if ((u << 1) == 0) u = 0;
  return (u & 0x80000000u) ? u : (~u ^ 0x80000000u);
}
template <class T, int V>
__device__ __forceinline__ void run(const T* x, int n, const int* pages, int* out, int* raw) {
  const int t = threadIdx.x, w = t >> 5, l = t & 31;
  if (n <= 512) {
#pragma unroll
    for (int i = t; i < 512; i += 256) {
      int j = i < n ? i : -1;
      if (raw) raw[i] = j;
      out[i] = j < 0 ? -1 : (pages[j >> 6] << 6) + (j & 63);
    }
    return;
  }
  __shared__ unsigned bins[V * 8 > 256 ? V * 8 : 256], warp_totals[8], select[3];
  unsigned key[V];
#pragma unroll
  for (int k = 0; k < V; ++k) {
    int i = t + 256 * k;
    key[k] = i < n ? ordered(float(x[i])) : 0xffffffffu;
  }
  unsigned prefix = 0, mask = 0, need = 512;
#pragma unroll 1
  for (int bit = 24; bit >= 0; bit -= 8) {
    bins[t] = 0;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < V; ++k) {
      unsigned a = key[k];
      if ((a & mask) == prefix && t + 256 * k < n) atomicAdd(bins + ((a >> bit) & 255u), 1u);
    }
    __syncthreads();
    unsigned cnt = bins[t];
    unsigned sum = scan(cnt, l);
    if (l == 31) warp_totals[w] = sum;
    __syncthreads();
    unsigned z = l < 8 ? warp_totals[l] : 0u;
    unsigned a = scan(z, l) - z;
    sum += __shfl_sync(0xffffffffu, a, w);
    if (sum >= need && sum - cnt < need) {
      select[0] = prefix | (unsigned(t) << bit);
      select[1] = need + cnt - sum;
      select[2] = (sum == need);
    }
    __syncthreads();
    prefix = select[0];
    need = select[1];
    mask |= 255u << bit;
    if (select[2]) break;
  }
  // Each 32-position tile contributes (strictly better, equal). A scan in
  // logical order supplies both the tie rank and the compact output offset.
  unsigned gt[V], eq[V];
#pragma unroll
  for (int k = 0; k < V; ++k) {
    unsigned a = key[k] & mask;
    gt[k] = __ballot_sync(0xffffffffu, a < prefix);
    eq[k] = __ballot_sync(0xffffffffu, a == prefix && t + 256 * k < n);
    if (l == 0) bins[k * 8 + w] = __popc(gt[k]) + (__popc(eq[k]) << 16);
  }
  __syncthreads();
  if (w == 0) {
    unsigned base = 0;
#pragma unroll
    for (int j = 0; j < 8 * V; j += 32) {
      unsigned cnt = (j + l < 8 * V) ? bins[j + l] : 0;
      unsigned s = scan(cnt, l);
      if (j + l < 8 * V) bins[j + l] = base + s - cnt;
      base += __shfl_sync(0xffffffffu, s, 31);
    }
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < V; ++k) {
    const unsigned low = (1u << l) - 1;
    unsigned prior = bins[k * 8 + w];
    unsigned ties = (prior >> 16) + __popc(eq[k] & low);
    if (((gt[k] >> l) & 1u) || (((eq[k] >> l) & 1u) && ties < need)) {
      unsigned dst = (prior & 65535u) + __popc(gt[k] & low) + (ties < need ? ties : need);
      int i = t + 256 * k;
      out[dst] = (pages[i >> 6] << 6) + (i & 63);
      if (raw) raw[dst] = i;
    }
  }
}
}  // namespace c4local

template <class T>
struct StableC4Args {
  const T* x;
  const int *lo, *hi, *pages;
  int *out, *raw;
  int64_t stride, ps;
};
template <class T>
__global__ __launch_bounds__(256) void stable_c4_kernel(StableC4Args<T> s) {
  const unsigned r = blockIdx.x;
  const int a = s.lo ? s.lo[r] : 0, n = s.hi[r] - a;
  auto x = s.x + r * s.stride + a;
  auto table = s.pages + r * s.ps;
  auto out = s.out + r * 512;
  auto raw = s.raw ? s.raw + r * 512 : nullptr;
  if (n <= 2048)
    c4local::run<T, 8>(x, n, table, out, raw);
  else if (n <= 2304)
    c4local::run<T, 9>(x, n, table, out, raw);
  else
    c4local::run<T, 36>(x, n, table, out, raw);
}

template <class T>
struct StableC4 {
  using View = tvm::ffi::TensorView;
  static void run(View x, tvm::ffi::Optional<View> lo, View hi, View pages, View out, tvm::ffi::Optional<View> ids) {
    using namespace host;
    SymbolicSize b{"n"}, w{"width"}, xs{"score_stride"}, ps{"table_stride"};
    SymbolicDevice dev{};
    dev.set_options<kDLCUDA>();
    TensorMatcher({b, w}).with_strides({xs, 1}).with_dtype<T>().with_device(dev).verify(x);
    TensorMatcher({b}).with_dtype<int32_t>().with_device(dev).verify(hi);
    TensorMatcher({b, -1}).with_strides({ps, 1}).with_dtype<int32_t>().with_device(dev).verify(pages);
    TensorMatcher({b, 512}).with_dtype<int32_t>().with_device(dev).verify(out);
    RuntimeCheck(w.unwrap() <= 9216, "stable C4 width exceeds 9216");
    int *raw = nullptr, *start = nullptr;
    if (lo.has_value()) {
      TensorMatcher({b}).with_dtype<int32_t>().with_device(dev).verify(lo.value());
      start = static_cast<int*>(lo.value().data_ptr());
    }
    if (ids.has_value()) {
      TensorMatcher({b, 512}).with_dtype<int32_t>().with_device(dev).verify(ids.value());
      raw = static_cast<int*>(ids.value().data_ptr());
    }
    StableC4Args<T> args{
        static_cast<T*>(x.data_ptr()),
        start,
        static_cast<int*>(hi.data_ptr()),
        static_cast<int*>(pages.data_ptr()),
        static_cast<int*>(out.data_ptr()),
        raw,
        xs.unwrap(),
        ps.unwrap()};
    LaunchKernel(static_cast<uint32_t>(b.unwrap()), 256, dev.unwrap(), 0)(stable_c4_kernel<T>, args);
  }
};
using StableC4Float = StableC4<float>;
using StableC4Bfloat = StableC4<bf16_t>;
}  // namespace
}  // namespace sglang
