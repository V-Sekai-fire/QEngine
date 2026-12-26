// The LoRA of Muse Glimmer 1.5 without a GPU: lora_load.cpp on adapters written here, and the kernels of kernels/lora_kernels.cuh (generated, src/models/glimmer/lora_lean) on the CPU (tests/cuda_host),
// against y = W x + alpha / r B (A x) written from PEFT's tensors in fp64. Every output, nothing beside it, no read behind an array.
#include "cuda_runtime.h"
#include <sys/mman.h>
#include <sys/stat.h>
#include <cassert>
#include <filesystem>
#include <fstream>
inline float __bfloat162float(__nv_bfloat16 b) { return __uint_as_float((uint32_t)b.x << 16); }
inline __nv_bfloat16 __float2bfloat16(float f) { return __float2bfloat16_rn(f); }
inline void __threadfence_block() {}
template <class T> inline T __ldg(const T* p) { return *p; }
inline uint32_t atomicMax(uint32_t* p, uint32_t v) { uint32_t o = __atomic_load_n(p, __ATOMIC_RELAXED); while (o < v && !__atomic_compare_exchange_n(p, &o, v, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)); return o; }
#include "../src/models/glimmer/kernels/lora_kernels.cuh"
#include "../src/models/glimmer/lora_load.cpp"
using namespace gl;
static int bad = 0, checks = 0;
static void ok(bool v, const std::string& what) { checks++; if (!v) bad++, printf("FAILED %s\n", what.c_str()); }
template <class T> struct Edge {                             // ends at a page nobody may touch
    char* m; size_t all; T* p;
    explicit Edge(size_t n) { const size_t P = 4096, b = (n * sizeof(T) + P - 1) / P * P; all = b + P, m = (char*)mmap(nullptr, all, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); mprotect(m + b, P, PROT_NONE), p = (T*)(m + b - n * sizeof(T)); }
    template <class U> explicit Edge(const std::vector<U>& v) : Edge(v.size() * sizeof(U) / sizeof(T)) { memcpy(p, v.data(), v.size() * sizeof(U)); }
    ~Edge() { munmap(m, all); }
};
static std::mt19937 rnd(7);
static float normal(float s) { return std::normal_distribution<float>(0.f, s)(rnd); }
struct T2 { int r, c; std::vector<float> v; float at(int i, int j) const { return v[(size_t)i * c + j]; } };
using Adapter = std::map<std::string, T2>;
static const char* DT = "BF16";
static void write(const std::string& dir, const Adapter& a, const std::string& config) {
    std::filesystem::create_directories(dir);
    std::ofstream(dir + "/adapter_config.json") << config;
    std::string head = "{", data;
    for (const auto& [n, t] : a) {
        const size_t at = data.size();
        for (float f : t.v) { uint32_t u; memcpy(&u, &f, 4); if (!strcmp(DT, "F32")) data.append((char*)&u, 4); else { const uint16_t h = u >> 16; data.append((char*)&h, 2); } }
        head += (head.size() > 1 ? ",\"" : "\"") + n + "\":{\"dtype\":\"" + DT + "\",\"shape\":[" + std::to_string(t.r) + "," + std::to_string(t.c) + "],\"data_offsets\":[" + std::to_string(at) + "," + std::to_string(data.size()) + "]}";
    }
    head += "}";
    const uint64_t n = head.size();
    std::ofstream f(dir + "/adapter_model.safetensors", std::ios::binary);
    f.write((const char*)&n, 8), f << head << data;
}
static float cut(float f) { uint32_t u; memcpy(&u, &f, 4); u &= 0xffff0000u; memcpy(&f, &u, 4); return f; }   // a bf16 value
static T2 random(int r, int c, float s) { T2 t{r, c, std::vector<float>((size_t)r * c)}; for (float& f : t.v) f = cut(normal(s)); return t; }
static const std::string PRE = "base_model.model.model.language_model.layers.";
static void add(Adapter& a, int l, const std::string& mod, int r, int out, int in) { a[PRE + std::to_string(l) + "." + mod + ".lora_A.weight"] = random(r, in, 0.02f), a[PRE + std::to_string(l) + "." + mod + ".lora_B.weight"] = random(out, r, 0.02f); }
static std::string config(const std::string& more = "", int r = 16) { return "{\"peft_type\":\"LORA\",\"r\":" + std::to_string(r) + ",\"lora_alpha\":32,\"bias\":\"none\"" + more + "}"; }

// the rows of the matrices, once more, from the calls of Packer::matrix in load.cuh
struct Row { const char* mod; int row; };
static std::vector<Row> rows_of(int at) {
    std::vector<Row> v;
    auto half = [&](const char* m, int i, int n) { for (int r = 0; r < n / 2; r++) v.push_back({m, i * n / 2 + r}); };
    if (at == LO_RAW) half("self_attn.gate_proj", 0, 4096), half("self_attn.q_proj", 0, 4096), half("self_attn.k_proj", 0, 256), half("self_attn.v_proj", 0, 256), half("self_attn.k_proj", 1, 256), half("self_attn.v_proj", 1, 256), half("self_attn.q_proj", 1, 4096), half("self_attn.gate_proj", 1, 4096);
    if (at == LO_O) for (int r = 0; r < HID; r++) v.push_back({"self_attn.o_proj", r});
    if (at == LO_DOWN) for (int r = 0; r < HID; r++) v.push_back({"mlp.down_proj", r});
    if (at == LO_GLU) for (int b = 0; b < FFN; b += 8) for (const char* m : {"mlp.gate_proj", "mlp.up_proj"}) for (int r = 0; r < 8; r++) v.push_back({m, b + r});
    return v;
}
static uint16_t bf(float f) { return __float2bfloat16(f).x; }
static float fb(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }

static void run(const Adapter& ad, const LoraSet& s, int l, int at, int T, double (*gain)(const std::string&, int), int row0, int n, bool zero, const char* name) {
    const LoraMat& m = s.layers[l][at];
    const int K = m.K, cols = at == LO_GLU ? n / 2 : n, ldy = cols + 6;
    const auto rows = rows_of(at);
    ok((int)rows.size() == m.N, "rows of a matrix");
    std::vector<int8_t> q((size_t)T * K);
    std::vector<int> x((size_t)T * K);
    std::vector<float> am(T), src((size_t)T * n);
    for (int t = 0; t < T; t++) { am[t] = std::exp(normal(1.5f)) * (t == 1 ? 1e-7f : 1.f); for (int k = 0; k < K; k++) x[(size_t)t * K + k] = (int)(rnd() % 255) - 127, q[(size_t)t * K + x_pos(k)] = (int8_t)x[(size_t)t * K + k]; }
    for (float& f : src) f = normal(1.f);
    Edge<uint4> a(m.a);
    Edge<uint2> xq(q);
    Edge<uint32_t> b(m.b), offs(m.offs);
    Edge<float> amax(am), g(m.gain), z((size_t)T * m.ranks), sr(src);
    Edge<uint16_t> y((size_t)(T - 1) * ldy + cols + 0);
    std::vector<uint16_t> before((size_t)(T - 1) * ldy + cols);
    for (size_t i = 0; i < before.size(); i++) y.p[i] = before[i] = (uint16_t)rnd();
    Edge<uint32_t> top(T);
    memset(top.p, 0, T * 4);
    onhost::Report rep;
    const int most = m.ranks / LORA_RANKS, parts = cols / 512;
    ok(onhost::launch(T * most, 256, [&] { lora_down({a.p, 0}, {xq.p, 0}, {amax.p, 0}, {g.p, 0}, {z.p, 0}, K / 8, m.ranks, most); }, rep, false, rnd()), std::string(name) + " lora_down " + rep.fault);
    ok(onhost::launch(T * parts, 256, [&] {
        if (at == LO_GLU) lora_glu({sr.p, 0}, n, {b.p, 0}, {offs.p, 0}, {z.p, 0}, m.half, m.ranks, row0, parts, {(uint32_t*)y.p, 0}, ldy / 2, {top.p, 0});
        else lora_up({sr.p, 0}, n, {b.p, 0}, {offs.p, 0}, {z.p, 0}, m.half, m.ranks, row0, parts, {(uint32_t*)y.p, 0}, ldy / 2);
    }, rep, false, rnd()), std::string(name) + " lora_up " + rep.fault);
    std::map<std::string, std::vector<double>> low;          // A x
    double worst = 0, size = 0, share = 0;
    size_t wrong = 0, beside = 0;
    for (int t = 0; t < T; t++) {
        low.clear();
        const double xs = a8_scale(am[t]);
        auto delta = [&](const Row& r) {
            const std::string p = PRE + std::to_string(l) + "." + r.mod;
            auto A = ad.find(p + ".lora_A.weight");
            if (A == ad.end()) return 0.;
            const T2 &At = A->second, &Bt = ad.at(p + ".lora_B.weight");
            auto& v = low[r.mod];
            if (v.empty()) for (int j = 0; j < At.r; j++) { double d = 0; for (int k = 0; k < K; k++) d += (double)At.at(j, k) * x[(size_t)t * K + k]; v.push_back(d * xs); }
            double d = 0;
            for (int j = 0; j < At.r; j++) d += (double)Bt.at(r.row, j) * v[j];
            return d * gain(r.mod, At.r);
        };
        float largest = 0;
        for (int c = 0; c < cols; c++) {
            const uint16_t got = y.p[(size_t)t * ldy + c];
            double want;
            uint16_t plain;
            if (at == LO_GLU) {
                const int i = c / 8 * 16 + c % 8;
                const float g0 = src[(size_t)t * n + i], u0 = src[(size_t)t * n + i + 8];
                const double gd = delta(rows[row0 + i]), ud = delta(rows[row0 + i + 8]), G = g0 + gd;
                want = G / (1 + std::exp(-G)) * (u0 + ud), plain = bf(silu(g0) * u0), share += gd * gd + ud * ud;
            } else { const double d = delta(rows[row0 + c]); want = src[(size_t)t * n + c] + d, plain = bf(src[(size_t)t * n + c]), share += d * d; }
            largest = std::max(largest, std::fabs(fb(got)));
            if (zero) wrong += got != plain;
            else { const double e = std::fabs(fb(got) - want); worst = std::max(worst, e / (std::fabs(want) / 256 + 3e-6)), size += want * want; }
        }
        if (at == LO_GLU) ok(__uint_as_float(top.p[t]) == largest, std::string(name) + ": largest value of a row");
        for (int c = cols; c < ldy && t + 1 < T; c++) beside += y.p[(size_t)t * ldy + c] != before[(size_t)t * ldy + c];
    }
    ok(!beside, std::string(name) + ": wrote beside its columns"), ok(!wrong, std::string(name) + ": without a share the bits of the engine");
    ok(worst < 1.01, std::string(name) + ": off by " + std::to_string(worst) + " of half a step of bf16");
    if (!zero) ok(share > 0 == (m.ranks > 0), std::string(name) + ": the test has a share");
    printf("%-34s T %d rows %d+%d ranks %d: worst error %.3f of a rounding, share of the LoRA %.3f\n", name, T, row0, n, m.ranks, worst, std::sqrt(share / std::max(size, 1e-30)));
}
static std::string refused(const std::string& dir) { try { lora_load(dir); return ""; } catch (const std::exception& e) { return e.what(); } }

int main() {
    const std::string dir = (std::filesystem::temp_directory_path() / ("glimmer_lora_" + std::to_string(getpid()))).string();
    auto plain = [](const std::string&, int r) { return 32. / r; };
    const std::pair<const char*, Part> mods[] = {{"self_attn.gate_proj", parts().at("self_attn.gate_proj")}, {"self_attn.q_proj", parts().at("self_attn.q_proj")}, {"self_attn.k_proj", parts().at("self_attn.k_proj")}, {"self_attn.v_proj", parts().at("self_attn.v_proj")},
        {"self_attn.o_proj", parts().at("self_attn.o_proj")}, {"mlp.gate_proj", parts().at("mlp.gate_proj")}, {"mlp.up_proj", parts().at("mlp.up_proj")}, {"mlp.down_proj", parts().at("mlp.down_proj")}};
    Adapter all;
    for (const auto& [n, p] : mods) add(all, 3, n, 16, p.out, p.in);
    write(dir, all, config());
    const LoraSet s = lora_load(dir);
    ok(s.modules == 8 && s.most == 16 && s.hash, "eight modules"), ok(!s.layers[2][0].ranks && s.layers[3][0].ranks == 64 && s.layers[3][1].ranks == 16 && s.layers[3][2].ranks == 32, "ranks");
    run(all, s, 3, LO_RAW, 3, plain, 0, RAW, false, "gate q k v");
    run(all, s, 3, LO_RAW, 2, plain, KV_AT, KV_ROWS, false, "k v alone (the last layer)");
    run(all, s, 3, LO_O, 3, plain, 0, HID, false, "o"), run(all, s, 3, LO_GLU, 2, plain, 0, 2 * FFN, false, "gate up"), run(all, s, 3, LO_DOWN, 2, plain, 0, HID, false, "down");
    {   // some modules only, ranks that are no multiple of 8 and differ, F32, rsLoRA
        Adapter a;
        add(a, 0, "self_attn.q_proj", 5, 4096, HID), add(a, 0, "self_attn.v_proj", 12, 256, HID), add(a, 0, "mlp.up_proj", 5, FFN, HID);
        DT = "F32", write(dir, a, config(",\"use_rslora\":true,\"rank_pattern\":{\"v_proj\":12},\"alpha_pattern\":{\"layers.0.self_attn.v_proj\":7}", 5)), DT = "BF16";
        const LoraSet p = lora_load(dir);
        auto rs = [](const std::string& m, int r) { return (m == "self_attn.v_proj" ? 7. : 32.) / std::sqrt((double)r); };
        run(a, p, 0, LO_RAW, 2, rs, 0, RAW, false, "q and v of other ranks, rsLoRA"), run(a, p, 0, LO_GLU, 2, rs, 0, 2 * FFN, false, "up alone");
        ok(p.hash != s.hash, "another adapter, another hash");
    }
    {   // B = 0: the engine's own bits
        Adapter a = all;
        for (auto& [n, t] : a) if (n.find("lora_B") != std::string::npos) std::fill(t.v.begin(), t.v.end(), 0.f);
        write(dir, a, config());
        const LoraSet p = lora_load(dir);
        for (int at = 0; at < LO_MATS; at++) run(a, p, 3, at, 2, plain, 0, p.layers[3][at].N, true, "B = 0");
    }
    // what it refuses
    auto no = [&](const char* why, const Adapter& a, const std::string& c) { write(dir, a, c); const std::string e = refused(dir); ok(e.find(why) != std::string::npos, std::string("refuse: ") + why + ", got: " + e); };
    Adapter one;
    add(one, 1, "self_attn.o_proj", 16, HID, 4096);
    write(dir, one, config()), ok(refused(dir).empty(), "one module");
    no("peft_type", one, "{\"peft_type\":\"LOHA\",\"r\":16,\"lora_alpha\":32}"), no("use_dora", one, config(",\"use_dora\":true")), no("modules_to_save", one, config(",\"modules_to_save\":[\"lm_head\"]"));
    no("init_lora_weights", one, config(",\"init_lora_weights\":\"pissa_niter_4\"")), no("loftq_config", one, config(",\"loftq_config\":{\"loftq_bits\":4}")), no("bias", one, "{\"peft_type\":\"LORA\",\"r\":16,\"lora_alpha\":32,\"bias\":\"all\"}");
    no("is not the one of", one, config("", 8)), no("lora_alpha", one, "{\"peft_type\":\"LORA\",\"r\":16}");
    { Adapter a = one; a.erase(PRE + "1.self_attn.o_proj.lora_B.weight"); no("missing", a, config()); }
    { Adapter a = one; a["base_model.model.lm_head.lora_A.weight"] = random(16, 64, 1.f); no("no place", a, config()); }
    { Adapter a = one; a[PRE + "1.self_attn.o_proj.lora_magnitude_vector"] = random(1, 64, 1.f); no("no place", a, config()); }
    { Adapter a; add(a, 52, "self_attn.o_proj", 16, HID, 4096); no("no such module", a, config()); }
    { Adapter a; add(a, 1, "self_attn.o_proj", 16, HID, HID); no("shapes", a, config()); }
    { Adapter a = one; a.begin()->second.v[77] = NAN; no("NaN", a, config()); }
    no("no tensors", {}, config());
    std::filesystem::remove(dir + "/adapter_config.json"), ok(refused(dir).find("no adapter_config.json") != std::string::npos, "no config");
    std::filesystem::remove_all(dir);
    printf("%s: %d checks, %d failed\n", bad ? "FAILED" : "OK", checks, bad);
    return bad != 0;
}
