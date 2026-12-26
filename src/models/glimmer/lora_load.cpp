// A PEFT LoRA adapter (adapter_config.json, adapter_model.safetensors) in the order of the engine's matrices. Same rules as tools/qformats/lora.py
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include "../../common/kv_disk.h"
#include "../../common/load_safetensors.h"
#include "config.h"
#include "format.h"
#include "lora.h"
#include "lora_layout.h"

namespace gl {
namespace {
[[noreturn]] void refuse(const std::string& s) { throw std::runtime_error("LoRA: " + s); }
bool set(const Json& c, const char* k) {
    if (!c.has(k)) return false;
    const Json& j = c[k];
    return j.type == Json::Bool ? j.b : j.type == Json::Num ? j.num != 0 : j.type == Json::Str ? !j.str.empty() : j.type == Json::Arr ? !j.arr.empty() : j.type == Json::Obj ? !j.obj.empty() : false;
}
std::string lower(std::string s) { for (char& c : s) c = (char)tolower((unsigned char)c); return s; }
double number(const Json& c, const std::string& k) {
    if (!c.has(k) || c[k].type != Json::Num || !std::isfinite(c[k].num)) refuse("adapter_config.json: " + k + ": a number expected");
    return c[k].num;
}
void check_config(const Json& c) {
    if (c.type != Json::Obj) refuse("adapter_config.json is not an object");
    if (!c.has("peft_type") || lower(c["peft_type"].str) != "lora") refuse("adapter_config.json: only peft_type LORA");
    if (c.has("bias") && c["bias"].type == Json::Str && c["bias"].str != "none") refuse("trained bias terms (bias: " + c["bias"].str + ")");
    for (const auto& [k, v] : c.obj) {
        const bool on = set(c, k.c_str());
        if (!on) continue;
        if (k == "lora_bias" || k == "fan_in_fan_out" || k == "alora_invocation_tokens" || k == "layer_replication" || k == "modules_to_save" || k == "trainable_token_indices" || k == "target_parameters")
            refuse("adapter_config.json: " + k + " is not supported");
        if (k.rfind("use_", 0) == 0 && k != "use_rslora") refuse("adapter_config.json: " + k + ": a variant of LoRA that is not supported");
        if (k.size() > 7 && k.compare(k.size() - 7, 7, "_config") == 0 && k != "eva_config") refuse("adapter_config.json: " + k + ": a variant of LoRA that is not supported");
    }
    if (c.has("init_lora_weights")) {                        // some change the base weights: the adapter is right only beside those
        const Json& i = c["init_lora_weights"];
        const std::string s = lower(i.str);
        if (i.type != Json::Bool && !(i.type == Json::Str && (s == "true" || s == "false" || s == "gaussian" || s == "eva" || s == "orthogonal"))) refuse("adapter_config.json: init_lora_weights " + i.str + " changes the base weights");
    }
}
// PEFT: a pattern names a module if (.*\.)?(pattern)$ matches. Two that disagree: refused (their order in the file is not kept here)
double by_pattern(const Json& c, const char* what, const std::string& module, double otherwise) {
    if (!set(c, what)) return otherwise;
    bool found = false;
    double v = otherwise;
    for (const auto& [k, j] : c[what].obj) {
        if (j.type != Json::Num || !std::isfinite(j.num)) refuse(std::string(what) + ": " + k + ": a number expected");
        if (!std::regex_match(module, std::regex("(.*\\.)?(" + k + ")"))) continue;
        if (found && v != j.num) refuse(std::string(what) + ": two patterns with different values for " + module);
        found = true, v = j.num;
    }
    return v;
}
struct Half { const TensorInfo* t = nullptr; };
struct Pair { Half a, b; };
float value(const TensorInfo& t, size_t i) {
    if (t.dtype == "F32") { float f; memcpy(&f, t.data + i * 4, 4); return f; }
    uint16_t h;
    memcpy(&h, t.data + i * 2, 2);
    uint32_t u;
    if (t.dtype == "BF16") u = (uint32_t)h << 16;
    else {                                                   // F16
        const uint32_t s = (uint32_t)(h & 0x8000) << 16, e = h >> 10 & 31, m = h & 1023;
        if (!e) { const float f = std::ldexp((float)m, -24); return s ? -f : f; }
        u = e == 31 ? s | 0x7f800000u | m << 13 : s | (e + 112) << 23 | m << 13;
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
}
uint16_t to_bf16(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)((u + 0x7fff + (u >> 16 & 1)) >> 16); }   // to even; NaN and Inf do not come here

constexpr int HEAD_COLS = 128;                                // values of a head (HD of the kernels)
struct Part { LoraAt at; int id, out, in; };                 // a module: its matrix, its number there, its shape
const std::map<std::string, Part>& parts() {
    static const std::map<std::string, Part> p = {
        {"self_attn.gate_proj", {LO_RAW, 0, HEADS * HEAD_COLS, HID}}, {"self_attn.q_proj", {LO_RAW, 1, HEADS * HEAD_COLS, HID}}, {"self_attn.k_proj", {LO_RAW, 2, KV_HEADS * HEAD_COLS, HID}}, {"self_attn.v_proj", {LO_RAW, 3, KV_HEADS * HEAD_COLS, HID}},
        {"self_attn.o_proj", {LO_O, 0, HID, HEADS * HEAD_COLS}}, {"mlp.gate_proj", {LO_GLU, 0, FFN, HID}}, {"mlp.up_proj", {LO_GLU, 1, FFN, HID}}, {"mlp.down_proj", {LO_DOWN, 0, HID, FFN}}};
    return p;
}
static_assert(HEAD_COLS == 128 && RAW == 68 * 128, "LORA_RAW_PIECE");
// which row of which module a row of the matrix is (load.cuh: Packer::matrix)
std::pair<int, int> row_of(LoraAt at, int n) {
    if (at == LO_RAW) return {LORA_RAW_PIECE[n / 128][0], LORA_RAW_PIECE[n / 128][1] * 128 + n % 128};
    if (at == LO_GLU) return {n / 8 % 2, n / 16 * 8 + n % 8};
    return {0, n};
}
}  // namespace

LoraSet lora_load(const std::string& dir) {
    Json c;
    {
        std::ifstream f(dir + "/adapter_config.json", std::ios::binary);
        if (!f) refuse(dir + ": no adapter_config.json (the directory of a PEFT adapter is expected)");
        std::stringstream s;
        s << f.rdbuf();
        c = Json::parse(s.str());
    }
    check_config(c);
    const double r0 = number(c, "r"), a0 = number(c, "lora_alpha");
    const bool rs = set(c, "use_rslora");
    SafeTensors st;
    const std::string file = dir + "/adapter_model.safetensors";
    if (!std::ifstream(file)) refuse(dir + ": no adapter_model.safetensors (pickled adapters are not read)");
    st.open(file);

    std::map<std::pair<int, std::string>, Pair> pairs;
    std::map<std::pair<int, std::string>, std::string> full;  // the module's name as PEFT's patterns see it
    static const std::regex name("(?:base_model\\.model\\.)?((?:model\\.)?(?:language_model\\.)?(?:model\\.)?layers\\.([0-9]{1,3})\\.((?:self_attn|mlp)\\.[a-z]+_proj))\\.lora_([AB])(?:\\.default)?\\.weight");
    for (const std::string& n : st.names()) {
        std::smatch m;
        if (!std::regex_match(n, m, name)) refuse(n + ": no place for this tensor (only attention and MLP of the language model's layers)");
        const int l = std::stoi(m[2]);
        if (l >= LAYERS || !parts().count(m[3])) refuse(n + ": the model has no such module");
        Half& h = m[4] == "A" ? pairs[{l, m[3]}].a : pairs[{l, m[3]}].b;
        if (h.t) refuse(n + ": twice");
        h.t = &st.get(n), full[{l, m[3]}] = m[1];
    }
    if (pairs.empty()) refuse(dir + ": no tensors");

    LoraSet s;
    s.layers.resize(LAYERS);
    std::array<std::array<const Pair*, 4>, LO_MATS> none{};
    std::vector<decltype(none)> have(LAYERS, none);
    std::vector<std::array<std::array<int, 4>, LO_MATS>> rank(LAYERS);
    std::vector<std::array<std::array<double, 4>, LO_MATS>> gain(LAYERS);
    for (const auto& [k, p] : pairs) {
        const std::string& mod = full[k];
        const Part& q = parts().at(k.second);
        if (!p.a.t || !p.b.t) refuse(mod + ": lora_A or lora_B is missing");
        const TensorInfo &a = *p.a.t, &b = *p.b.t;
        if (a.shape.size() != 2 || b.shape.size() != 2 || a.shape[1] != q.in || b.shape[0] != q.out || a.shape[0] != b.shape[1]) refuse(mod + ": unexpected shapes");
        const long long r = a.shape[0];
        if (r < 1 || r > LORA_MOST) refuse(mod + ": rank " + std::to_string(r) + ": 1 to " + std::to_string(LORA_MOST));
        if ((double)r != by_pattern(c, "rank_pattern", mod, r0)) refuse(mod + ": rank " + std::to_string(r) + " is not the one of adapter_config.json");
        for (const TensorInfo* t : {&a, &b}) {
            if (t->dtype != "F32" && t->dtype != "BF16" && t->dtype != "F16") refuse(mod + ": " + t->dtype + ": F32, F16 or BF16 expected");
            if (t->nbytes != (size_t)(t->shape[0] * t->shape[1]) * (t->dtype == "F32" ? 4 : 2)) refuse(mod + ": unexpected size");
        }
        have[k.first][q.at][q.id] = &p, rank[k.first][q.at][q.id] = (int)r;
        gain[k.first][q.at][q.id] = by_pattern(c, "alpha_pattern", mod, a0) / (rs ? std::sqrt((double)r) : (double)r);
        s.modules++, s.most = std::max(s.most, (int)r);
    }
    constexpr int N[LO_MATS] = {RAW, HID, 2 * FFN, HID}, K[LO_MATS] = {HID, HEADS * HEAD_COLS, HID, FFN};
    auto bf = [&](const TensorInfo& t, size_t i) {
        const float f = value(t, i);
        const uint16_t h = to_bf16(f);
        if (!std::isfinite(f) || (h & 0x7f80) == 0x7f80) refuse("NaN, Inf or a value beyond bf16 in the adapter");
        return h;
    };
    for (int l = 0; l < LAYERS; l++) for (int at = 0; at < LO_MATS; at++) {
        LoraMat& m = s.layers[l][at];
        m.N = N[at], m.K = K[at];
        int wide = 0;
        for (int i = 0; i < 4; i++) if (have[l][at][i]) wide = std::max(wide, (rank[l][at][i] + LORA_RANKS - 1) / LORA_RANKS * LORA_RANKS);
        if (!wide) continue;
        uint32_t off[4] = {};                                // modules without a LoRA: rows of zeros in B, over the first ranks
        for (int i = 0; i < 4; i++) if (have[l][at][i]) off[i] = m.ranks, m.ranks += wide;
        m.half = wide / 2;
        m.a.assign((size_t)m.ranks * m.K, 0), m.b.assign((size_t)m.N * wide, 0), m.offs.assign(m.N / 8, 0), m.gain.assign(m.ranks, 0.f);
        for (int i = 0; i < 4; i++) if (const Pair* p = have[l][at][i])
            for (int j = 0; j < rank[l][at][i]; j++) {
                m.gain[off[i] + j] = (float)gain[l][at][i];
                for (int k = 0; k < m.K; k++) m.a[(size_t)(off[i] + j) * m.K + x_pos(k)] = bf(*p->a.t, (size_t)j * m.K + k);
            }
        for (int n = 0; n < m.N; n++) {
            const auto [i, r] = row_of((LoraAt)at, n);
            m.offs[n / 8] = off[i];
            if (const Pair* p = have[l][at][i]) for (int j = 0, R = rank[l][at][i]; j < R; j++) m.b[(size_t)n * wide + j] = bf(*p->b.t, (size_t)r * R + j);
        }
        const uint64_t h[6] = {s.hash, (uint64_t)l * LO_MATS + at, kvd::hash_bytes(m.a.data(), m.a.size() * 2), kvd::hash_bytes(m.b.data(), m.b.size() * 2), kvd::hash_bytes(m.offs.data(), m.offs.size() * 4), kvd::hash_bytes(m.gain.data(), m.gain.size() * 4)};
        s.hash = kvd::hash_bytes(h, sizeof h);
        s.bytes += (m.a.size() + m.b.size()) * 2 + (m.offs.size() + m.gain.size()) * 4;
    }
    return s;
}
}  // namespace gl
