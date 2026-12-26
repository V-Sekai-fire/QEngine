// What the kernels that slangc writes (lora_kernels.cuh) use of its prelude, and the engine's functions they name
#pragma once
#include "format.cuh"

namespace gl {
using uint = unsigned int;
template <class T> struct StructuredBuffer { const T* data; size_t count; DI const T& operator[](size_t i) const { return data[i]; } };
template <class T> struct RWStructuredBuffer { T* data; size_t count; DI T& operator[](size_t i) const { return data[i]; } };
template <class T, int N> struct FixedArray { T v[N]; DI T& operator[](size_t i) { return v[i]; } DI const T& operator[](size_t i) const { return v[i]; } };
DI float U32_asfloat(uint32_t v) { return __uint_as_float(v); }
DI float F32_fma(float a, float b, float c) { return fmaf(a, b, c); }
DI uint32_t U32_max(uint32_t a, uint32_t b) { return a > b ? a : b; }
DI uint32_t engine_bf16(float v) { const bf16 b = __float2bfloat16(v); return *reinterpret_cast<const uint16_t*>(&b); }
DI float engine_scale(float amax) { return a8_scale(amax); }
DI float engine_silu(float x) { return silu(x); }
}  // namespace gl
