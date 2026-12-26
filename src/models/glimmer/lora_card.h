// The LoRA of a card and its launches (lora.cu). Included by state.cuh
#pragma once
#include <cuda_runtime.h>
#include <vector>
#include "lora.h"

namespace gl {
struct Act;
constexpr int LORA_ROWS = 256;                                // rows of the step at once: the fp32 products of a slice (41 MB for gate and up)
struct LoraDev {                                             // LoraMat on the card, and the weights it belongs to
    const char *w = nullptr, *end = nullptr;                 // the matrix (Mat::w): a product finds its LoRA by the address of its weights, a part of a matrix too
    int N = 0, K = 0, ranks = 0, half = 0;
    const uint16_t *a = nullptr, *b = nullptr;
    const uint32_t* offs = nullptr;
    const float* gain = nullptr;
};
struct LoraCard {
    std::vector<LoraDev> mats;                               // by address
    float *src = nullptr, *z = nullptr;                      // [LORA_ROWS][rows of the matrix], [LORA_ROWS][ranks]
    const LoraDev* of(const void* w) const;                  // null: a matrix without one (the head, the drafter)
};
// y = src + B (A x) for rows [row0, row0 + n) of the matrix, x.T <= LORA_ROWS; glu: gate and up of the pair, silu(gate) * up and the largest value per row (E_GLU).
// src has n columns
void lora_add(cudaStream_t s, const LoraCard& c, const LoraDev& d, const Act& x, int row0, int n, bool glu, void* y, int ldy, float* amax);
}  // namespace gl
