// A LoRA beside the INT4 weights: y = W x + s B (A x), the weights stay as they are. Merged into 4 bits it would be lost (its values are some hundredths of a step).
// lora_load.cpp reads a PEFT adapter into the order of the engine's matrices; lora.cu computes, behind Engine::Impl::product (step.cuh). One card.
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace gl {
enum LoraAt { LO_RAW, LO_O, LO_GLU, LO_DOWN, LO_MATS };       // the matrices of a layer (Layer in state.cuh)
constexpr int LORA_RANKS = 8;                                 // ranks of a block of lora_down: a module's ranks are filled up to a multiple
constexpr int LORA_MOST = 256;                                // largest rank of a module
struct LoraMat {                                             // of one matrix N x K; ranks 0: the adapter leaves it alone
    int N = 0, K = 0;
    int ranks = 0;                                           // rows of A of all its modules
    int half = 0;                                            // words of a row of B: ranks of a module / 2
    std::vector<uint16_t> a;                                 // [ranks][K] bf16, columns in the order of an INT8 row (x_pos)
    std::vector<uint16_t> b;                                 // [N][2 half] bf16, rows as the matrix has them
    std::vector<uint32_t> offs;                              // [N / 8] first rank of the rows' module
    std::vector<float> gain;                                 // [ranks] alpha / r of its module (rsLoRA: alpha / sqrt(r))
};
struct LoraSet {
    std::vector<std::array<LoraMat, LO_MATS>> layers;
    int modules = 0, most = 0;                               // how many modules it changes; largest rank
    size_t bytes = 0;                                        // on the card
    uint64_t hash = 0;                                       // of everything that changes a result: the disk cache's files belong to it
};
// Throws with the reason for anything it would not apply exactly: another kind of adapter, a tensor it has no place for, a missing half, wrong shapes, NaN
LoraSet lora_load(const std::string& dir);
}  // namespace gl
