// A LoRA behind a product of the step (lora.h). The kernels come from lora_lean/, with proofs of what they add up and where they write
#include <algorithm>
#include <stdexcept>
#include <string>
#include "config.h"
#include "lora_card.h"
#include "kernels/lora_kernels.cuh"

namespace gl {
const LoraDev* LoraCard::of(const void* w) const {
    const char* p = static_cast<const char*>(w);
    auto it = std::upper_bound(mats.begin(), mats.end(), p, [](const char* q, const LoraDev& d) { return q < d.w; });
    return it != mats.begin() && p < (--it)->end ? &*it : nullptr;
}
template <class T, class U> static StructuredBuffer<T> in(const U* p) { return {reinterpret_cast<const T*>(p), 0}; }
template <class T, class U> static RWStructuredBuffer<T> out(U* p) { return {reinterpret_cast<T*>(p), 0}; }
void lora_add(cudaStream_t s, const LoraCard& c, const LoraDev& d, const Act& x, int row0, int n, bool glu, void* y, int ldy, float* amax) {
    const int cols = glu ? n / 2 : n, most = d.ranks / LORA_RANKS, parts = cols / 512;
    if (x.T > LORA_ROWS || cols % 512 || ldy % 2 || row0 % 16 || row0 + n > d.N) throw std::runtime_error("LoRA: a product of an unexpected shape");
    lora_down<<<x.T * most, 256, 0, s>>>(in<uint4>(d.a), in<uint2>(x.q), in<float>(x.amax), in<float>(d.gain), out<float>(c.z), d.K / 8, d.ranks, most);
    if (glu) lora_glu<<<x.T * parts, 256, 0, s>>>(in<float>(c.src), n, in<uint>(d.b), in<uint>(d.offs), in<float>(c.z), d.half, d.ranks, row0, parts, out<uint>(y), ldy / 2, out<uint>(amax));
    else lora_up<<<x.T * parts, 256, 0, s>>>(in<float>(c.src), n, in<uint>(d.b), in<uint>(d.offs), in<float>(c.z), d.half, d.ranks, row0, parts, out<uint>(y), ldy / 2);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string("LoRA: ") + cudaGetErrorString(e));
}
}  // namespace gl
