// src/poly/poly_regression_test.cpp - regression tests for strata-poly:
//   * #448: Gemma 4 loads and runs both WITH a gemma4-assistant --draft-model (no false nextn.eh_proj.weight
//     error) and WITHOUT --draft-model (no segfault), plus cross-TU ABI layout parity.
//   * #492 / #439: Inkling 2 Mini accepts default launch (batch=0 with --attn-requant q5_k --loop-bf16 --tail-skip 4),
//     --batch 1, --batch 15, and all supported --kv formats (fp16, q8_0, and fp8/q4_0 where ink_kv8_ok()), while
//     rejecting --batch 16 with the expected message.
//   * #483 / #418: route_rows() never emits sentinel expert id n_expert on degenerate all-NaN / all--inf rows.
//
// Builds tiny synthetic GGUF v3 files in a temporary directory and deletes them on exit; no model downloads needed.
// Exit 0: all checks passed; 77: no GPU device available.
#include "basinkv.hpp"
#include "engine.hpp"
#include "runtime.hpp"
#include "fattn.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "sampler.hpp"
#include "inkling2_kernels.hpp"
#include "vram_physical.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_runtime.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace strata::poly;
namespace fs = std::filesystem;

int checks = 0;
int failed = 0;

void expect(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        ++failed;
        std::fprintf(stderr, "FAIL: %s\n", what);
    } else {
        std::printf("PASS: %s\n", what);
    }
}

// Minimal GGUF v3 writer supporting UINT32, FLOAT32, STRING, UINT32-ARRAY metadata and F32/Q8_0 tensors.
class GgufBuilder {
public:
    static constexpr uint32_t kTypeF32 = 0;
    static constexpr uint32_t kTypeQ8_0 = 8;
    static constexpr uint32_t kTypeBF16 = 30;

    void add_u32(const std::string& k, uint32_t v) {
        std::vector<uint8_t> b;
        put_u32(b, v);
        kv_.push_back({k, 4u, std::move(b)});
    }
    void add_f32(const std::string& k, float v) {
        std::vector<uint8_t> b;
        put_f32(b, v);
        kv_.push_back({k, 6u, std::move(b)});
    }
    void add_str(const std::string& k, const std::string& v) {
        std::vector<uint8_t> b;
        put_str(b, v);
        kv_.push_back({k, 8u, std::move(b)});
    }
    void add_u32_arr(const std::string& k, const std::vector<uint32_t>& v) {
        std::vector<uint8_t> b;
        put_u32(b, 4u);
        put_u64(b, (uint64_t) v.size());
        for (uint32_t x : v) put_u32(b, x);
        kv_.push_back({k, 9u, std::move(b)});
    }

    void add_f32_tensor(const std::string& name, std::vector<uint64_t> dims, float fill = 0.0f) {
        uint64_t elems = 1;
        for (uint64_t d : dims) elems *= d;
        std::vector<uint8_t> raw((size_t) elems * sizeof(float));
        for (uint64_t i = 0; i < elems; ++i) std::memcpy(raw.data() + i * 4, &fill, 4);
        tensors_.push_back({name, std::move(dims), kTypeF32, std::move(raw)});
    }

    void add_f32_tensor_data(const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> raw(vals.size() * sizeof(float));
        if (!vals.empty()) std::memcpy(raw.data(), vals.data(), raw.size());
        tensors_.push_back({name, std::move(dims), kTypeF32, std::move(raw)});
    }

    void add_bf16_tensor_data(const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> raw(vals.size() * sizeof(uint16_t));
        for (size_t i = 0; i < vals.size(); ++i) {
            uint32_t u = 0;
            std::memcpy(&u, &vals[i], 4);
            const uint16_t b = (uint16_t) (u >> 16);
            std::memcpy(raw.data() + i * 2, &b, 2);
        }
        tensors_.push_back({name, std::move(dims), kTypeBF16, std::move(raw)});
    }

    void add_q8_0_tensor(const std::string& name, std::vector<uint64_t> dims, uint32_t seed = 0) {
        if (seed == 0) {
            add_quant_tensor(name, kTypeQ8_0, 32, 34, std::move(dims));
            return;
        }
        uint64_t elems = 1;
        for (uint64_t d : dims) elems *= d;
        const size_t nblk = (size_t) (elems / 32);
        std::vector<uint8_t> raw(nblk * 34, 0);
        // Deterministic small non-zero Q8_0 blocks (fp16 scale ~0.002 = 0x1819, int8 codes in [-30, 30])
        uint32_t s = seed;
        const uint16_t sc_f16 = 0x1819u;  // ~0.001999 in IEEE FP16
        for (size_t b = 0; b < nblk; ++b) {
            uint8_t* blk = raw.data() + b * 34;
            std::memcpy(blk, &sc_f16, 2);
            for (int j = 0; j < 32; ++j) {
                s = s * 1664525u + 1013904223u;
                blk[2 + j] = (uint8_t) (int8_t) ((int) ((s >> 24) % 61u) - 30);
            }
        }
        tensors_.push_back({name, std::move(dims), kTypeQ8_0, std::move(raw)});
    }

    void add_quant_tensor(const std::string& name, uint32_t ggml_type, uint64_t block_vals, size_t block_bytes,
                          std::vector<uint64_t> dims) {
        uint64_t elems = 1;
        for (uint64_t d : dims) elems *= d;
        const size_t bytes = (size_t) (elems / block_vals) * block_bytes;
        tensors_.push_back({name, std::move(dims), ggml_type, std::vector<uint8_t>(bytes, 0)});
    }

    void add_quant_tensor_seeded(const std::string& name, uint32_t ggml_type, uint64_t block_vals, size_t block_bytes,
                                 std::vector<uint64_t> dims, uint32_t seed) {
        uint64_t elems = 1;
        for (uint64_t d : dims) elems *= d;
        const size_t nblk = (size_t) (elems / block_vals);
        std::vector<uint8_t> raw(nblk * block_bytes, 0);
        uint32_t s = seed;
        const uint16_t sc_f16 = 0x1819u;  // ~0.001999 in IEEE FP16 (first 2 bytes of IQ3_S / IQ4_NL / Q8_0 blocks)
        for (size_t b = 0; b < nblk; ++b) {
            uint8_t* blk = raw.data() + b * block_bytes;
            std::memcpy(blk, &sc_f16, 2);
            for (size_t j = 2; j < block_bytes; ++j) {
                s = s * 1664525u + 1013904223u;
                blk[j] = (uint8_t) (s >> 24);
            }
        }
        tensors_.push_back({name, std::move(dims), ggml_type, std::move(raw)});
    }

    void write(const fs::path& path) const {
        std::vector<uint8_t> hdr;
        hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
        put_u32(hdr, 3u);
        put_u64(hdr, (uint64_t) tensors_.size());
        put_u64(hdr, (uint64_t) kv_.size());
        for (const auto& kv : kv_) {
            put_str(hdr, kv.key);
            put_u32(hdr, kv.type);
            hdr.insert(hdr.end(), kv.val.begin(), kv.val.end());
        }
        uint64_t off = 0;
        for (const auto& t : tensors_) {
            put_str(hdr, t.name);
            put_u32(hdr, (uint32_t) t.dims.size());
            for (uint64_t d : t.dims) put_u64(hdr, d);
            put_u32(hdr, t.type);
            put_u64(hdr, off);
            off += align32((uint64_t) t.data.size());
        }
        const size_t data_start = (size_t) align32((uint64_t) hdr.size());
        hdr.resize(data_start, 0);

        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("cannot write synthetic GGUF: " + path.string());
        out.write(reinterpret_cast<const char*>(hdr.data()), (std::streamsize) hdr.size());
        const std::vector<uint8_t> pad(32, 0);
        for (const auto& t : tensors_) {
            if (!t.data.empty())
                out.write(reinterpret_cast<const char*>(t.data.data()), (std::streamsize) t.data.size());
            const size_t rem = (size_t) (align32((uint64_t) t.data.size()) - t.data.size());
            if (rem) out.write(reinterpret_cast<const char*>(pad.data()), (std::streamsize) rem);
        }
        out.flush();
        if (!out) throw std::runtime_error("failed writing synthetic GGUF: " + path.string());
    }

private:
    struct Kv {
        std::string key;
        uint32_t type;
        std::vector<uint8_t> val;
    };
    struct Tensor {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t type;
        std::vector<uint8_t> data;
    };
    std::vector<Kv> kv_;
    std::vector<Tensor> tensors_;

    static uint64_t align32(uint64_t x) { return (x + 31u) & ~uint64_t(31u); }
    static void put_u32(std::vector<uint8_t>& b, uint32_t v) {
        const size_t p = b.size();
        b.resize(p + 4);
        std::memcpy(b.data() + p, &v, 4);
    }
    static void put_u64(std::vector<uint8_t>& b, uint64_t v) {
        const size_t p = b.size();
        b.resize(p + 8);
        std::memcpy(b.data() + p, &v, 8);
    }
    static void put_f32(std::vector<uint8_t>& b, float v) {
        const size_t p = b.size();
        b.resize(p + 4);
        std::memcpy(b.data() + p, &v, 4);
    }
    static void put_str(std::vector<uint8_t>& b, const std::string& s) {
        put_u64(b, (uint64_t) s.size());
        b.insert(b.end(), s.begin(), s.end());
    }
};

void write_synthetic_gemma4(const fs::path& model_path, const fs::path& draft_path) {
    constexpr uint32_t kLayers = 2, kEmbd = 64, kVocab = 64, kFf = 64, kFfExp = 64;
    constexpr uint32_t kExp = 4, kUsed = 2, kHead = 2, kKv = 1, kDim = 64, kWin = 16;

    GgufBuilder m;
    m.add_str("general.architecture", "gemma4");
    m.add_u32("gemma4.block_count", kLayers);
    m.add_u32("gemma4.embedding_length", kEmbd);
    m.add_u32("gemma4.vocab_size", kVocab);
    m.add_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
    m.add_u32("gemma4.expert_count", kExp);
    m.add_u32("gemma4.expert_used_count", kUsed);
    m.add_u32("gemma4.expert_feed_forward_length", kFfExp);
    m.add_u32("gemma4.attention.sliding_window", kWin);
    m.add_u32("gemma4.attention.key_length", kDim);
    m.add_u32("gemma4.attention.value_length", kDim);
    m.add_u32("gemma4.attention.key_length_swa", kDim);
    m.add_u32("gemma4.attention.value_length_swa", kDim);
    m.add_f32("gemma4.rope.freq_base", 1000000.0f);
    m.add_f32("gemma4.rope.freq_base_swa", 10000.0f);
    m.add_u32_arr("gemma4.attention.sliding_window_pattern", {1u, 0u});
    m.add_u32_arr("gemma4.attention.head_count", {kHead, kHead});
    m.add_u32_arr("gemma4.attention.head_count_kv", {kKv, kKv});

    m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab});
    m.add_f32_tensor("output_norm.weight", {kEmbd}, 1.0f);
    m.add_f32_tensor("rope_freqs.weight", {kDim / 2}, 1.0f);
    for (uint32_t il = 0; il < kLayers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        m.add_f32_tensor(p + "attn_norm.weight", {kEmbd}, 1.0f);
        m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, kHead * kDim});
        m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kKv * kDim});
        m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kKv * kDim});
        m.add_q8_0_tensor(p + "attn_output.weight", {kHead * kDim, kEmbd});
        m.add_f32_tensor(p + "attn_q_norm.weight", {kDim}, 1.0f);
        m.add_f32_tensor(p + "attn_k_norm.weight", {kDim}, 1.0f);
        m.add_f32_tensor(p + "post_attention_norm.weight", {kEmbd}, 1.0f);
        m.add_f32_tensor(p + "ffn_norm.weight", {kEmbd}, 1.0f);
        m.add_q8_0_tensor(p + "ffn_gate.weight", {kEmbd, kFf});
        m.add_q8_0_tensor(p + "ffn_up.weight", {kEmbd, kFf});
        m.add_q8_0_tensor(p + "ffn_down.weight", {kFf, kEmbd});
        m.add_f32_tensor(p + "post_ffw_norm.weight", {kEmbd}, 1.0f);
        m.add_f32_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExp}, 0.0f);
        m.add_f32_tensor(p + "ffn_gate_inp.scale", {kEmbd}, 1.0f);
        m.add_f32_tensor(p + "post_ffw_norm_1.weight", {kEmbd}, 1.0f);
        m.add_f32_tensor(p + "pre_ffw_norm_2.weight", {kEmbd}, 1.0f);
        m.add_f32_tensor(p + "post_ffw_norm_2.weight", {kEmbd}, 1.0f);
        m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kEmbd, 2 * kFfExp, kExp});
        m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp});
    }
    m.write(model_path);

    // Matching 1-layer gemma4-assistant draft GGUF (no blk.N.nextn.eh_proj.weight tensor!).
    GgufBuilder d;
    d.add_str("general.architecture", "gemma4-assistant");
    d.add_u32("gemma4-assistant.block_count", 1u);
    d.add_u32("gemma4-assistant.embedding_length", kEmbd);
    d.add_u32("gemma4-assistant.embedding_length_out", kEmbd);
    d.add_u32("gemma4-assistant.feed_forward_length", kFf);
    d.add_f32("gemma4-assistant.attention.layer_norm_rms_epsilon", 1e-6f);
    d.add_u32("gemma4-assistant.attention.sliding_window", kWin);
    d.add_u32("gemma4-assistant.attention.key_length", kDim);
    d.add_u32("gemma4-assistant.attention.key_length_swa", kDim);
    d.add_f32("gemma4-assistant.rope.freq_base", 1000000.0f);
    d.add_f32("gemma4-assistant.rope.freq_base_swa", 10000.0f);
    d.add_u32_arr("gemma4-assistant.attention.sliding_window_pattern", {1u});
    d.add_u32_arr("gemma4-assistant.attention.head_count", {kHead});
    d.add_u32_arr("gemma4-assistant.attention.head_count_kv", {kKv});

    d.add_q8_0_tensor("nextn.pre_projection.weight", {2 * kEmbd, kEmbd});
    d.add_q8_0_tensor("nextn.post_projection.weight", {kEmbd, kEmbd});
    d.add_f32_tensor("output_norm.weight", {kEmbd}, 1.0f);
    d.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab});
    d.add_f32_tensor("blk.0.attn_norm.weight", {kEmbd}, 1.0f);
    d.add_q8_0_tensor("blk.0.attn_q.weight", {kEmbd, kHead * kDim});
    d.add_q8_0_tensor("blk.0.attn_output.weight", {kHead * kDim, kEmbd});
    d.add_f32_tensor("blk.0.attn_q_norm.weight", {kDim}, 1.0f);
    d.add_f32_tensor("blk.0.post_attention_norm.weight", {kEmbd}, 1.0f);
    d.add_f32_tensor("blk.0.ffn_norm.weight", {kEmbd}, 1.0f);
    d.add_q8_0_tensor("blk.0.ffn_gate.weight", {kEmbd, kFf});
    d.add_q8_0_tensor("blk.0.ffn_up.weight", {kEmbd, kFf});
    d.add_q8_0_tensor("blk.0.ffn_down.weight", {kFf, kEmbd});
    d.add_f32_tensor("blk.0.post_ffw_norm.weight", {kEmbd}, 1.0f);
    d.write(draft_path);
}

void write_synthetic_inkling2(const fs::path& model_path, bool mixed_odd_quant = false) {
    constexpr uint32_t kLayers = 3, kEmbd = 256, kVocab = 64, kFfExp = 256;
    const uint32_t kExp = mixed_odd_quant ? 3u : 4u;
    constexpr uint32_t kUsed = 2, kHead = 2, kKv = 1, kDim = 128, kRel = 16;
    constexpr uint32_t kTaps = 4, kWin = 16, kRank = 32;
    const uint32_t swa[kLayers] = {1u, 1u, 0u};

    GgufBuilder m;
    m.add_str("general.architecture", "inkling2_loop");
    m.add_u32("inkling2_loop.block_count", kLayers);
    m.add_u32("inkling2_loop.embedding_length", kEmbd);
    m.add_u32("inkling2_loop.vocab_size", kVocab);
    m.add_f32("inkling2_loop.attention.layer_norm_rms_epsilon", 1e-6f);
    m.add_u32("inkling2_loop.expert_count", kExp);
    m.add_u32("inkling2_loop.expert_used_count", kUsed);
    m.add_u32("inkling2_loop.expert_feed_forward_length", kFfExp);
    m.add_u32("inkling2_loop.attention.head_count", kHead);
    m.add_u32("inkling2_loop.attention.head_count_kv", kKv);
    m.add_u32("inkling2_loop.attention.key_length", kDim);
    m.add_u32("inkling2_loop.attention.value_length", kDim);
    m.add_u32("inkling2_loop.attention.relative_length", kRel);
    m.add_f32("inkling2_loop.attention.qk_clip", 1.0f);
    m.add_f32("inkling2_loop.attention.relative_clip", 1.0f);
    m.add_u32("inkling2_loop.attention.log_scale_floor", 1u);
    m.add_f32("inkling2_loop.attention.log_scale_alpha", 0.0f);
    m.add_u32("inkling2_loop.attention.sliding_window", kWin);
    m.add_u32("inkling2_loop.shortconv.l_cache", kTaps);
    m.add_u32("inkling2_loop.attn_res.block_size", 1u);
    m.add_f32("inkling2_loop.activation.situ_beta", 1.0f);
    m.add_f32("inkling2_loop.activation.situ_linear_beta", 0.0f);
    m.add_u32("inkling2_loop.loop.start", 1u);
    m.add_u32("inkling2_loop.loop.end", 2u);
    m.add_u32("inkling2_loop.loop.count", 2u);
    m.add_u32("inkling2_loop.loop.gate_rank", kRank);
    m.add_u32_arr("inkling2_loop.attention.sliding_window_pattern", {swa[0], swa[1], swa[2]});

    m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab});
    m.add_f32_tensor("token_embd_norm.weight", {kEmbd}, 1.0f);
    m.add_f32_tensor("output_res_query.weight", {kEmbd}, 0.0f);
    m.add_f32_tensor("output_norm.weight", {kEmbd}, 1.0f);

    const char* ctrl_names[4] = {"q", "k", "v", "ffn"};
    for (uint32_t il = 0; il < kLayers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const uint32_t hq = kHead * kDim;
        const uint32_t kv = kKv * kDim;
        m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, hq});
        m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kv});
        m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kv});
        m.add_q8_0_tensor(p + "attn_output.weight", {hq, kEmbd});
        m.add_q8_0_tensor(p + "attn_gate.weight", {kEmbd, hq});
        m.add_q8_0_tensor(p + "attn_rel.weight", {kEmbd, kRel * kHead});
        m.add_q8_0_tensor(p + "attn_sink_proj.weight", {kEmbd, kHead});
        m.add_f32_tensor(p + "attn_q_clip.weight", {kDim, kHead}, 1.0f);
        m.add_f32_tensor(p + "attn_rel_clip.weight", {kRel, kHead}, 1.0f);
        m.add_f32_tensor(p + "attn_rel_bias.weight", {kRel, kWin}, 0.0f);
        m.add_f32_tensor(p + "attn_k_conv.weight", {kTaps, kv}, 0.0f);
        m.add_f32_tensor(p + "attn_v_conv.weight", {kTaps, kv}, 0.0f);
        m.add_f32_tensor(p + "attn_post_conv.weight", {kTaps, kEmbd}, 0.0f);
        m.add_f32_tensor(p + "ffn_post_conv.weight", {kTaps, kEmbd}, 0.0f);
        if (swa[il]) {
            m.add_f32_tensor(p + "attn_norm.weight", {kEmbd}, 1.0f);
        } else {
            m.add_f32_tensor(p + "attn_q_inp_norm.weight", {kEmbd}, 1.0f);
            m.add_f32_tensor(p + "attn_k_inp_norm.weight", {kEmbd}, 1.0f);
            m.add_f32_tensor(p + "attn_v_inp_norm.weight", {kEmbd}, 1.0f);
            m.add_q8_0_tensor(p + "attn_k_conv_proj.weight", {kEmbd, kTaps * kKv});
            m.add_q8_0_tensor(p + "attn_v_conv_proj.weight", {kEmbd, kTaps * kKv});
        }
        if (il > 0) m.add_f32_tensor(p + "attn_res_query.weight", {kEmbd, swa[il] ? 1u : 3u}, 0.0f);
        m.add_f32_tensor(p + "ffn_res_query.weight", {kEmbd}, 0.0f);
        m.add_f32_tensor(p + "ffn_norm.weight", {kEmbd}, 1.0f);
        if (il >= 1u && il < 2u) {
            m.add_f32_tensor(p + "loop_msg_query.weight", {kEmbd, 4u}, 0.0f);
            for (const char* cn : ctrl_names) {
                const std::string pre = p + "loop_" + cn + "_ctrl_";
                m.add_f32_tensor(pre + "down.weight", {2 * kEmbd, kRank}, 0.0f);
                m.add_f32_tensor(pre + "gain.weight", {kRank, kEmbd}, 0.0f);
                m.add_f32_tensor(pre + "forget.weight", {kRank, kEmbd}, 0.0f);
            }
        }
        m.add_f32_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExp}, 0.0f);
        if (mixed_odd_quant && il == 0) {
            // IQ2_S (type 22: 82 B/256) + IQ3_XXS (type 18: 98 B/256):
            // With 8-byte LCM (16072), slot_bytes = 80360 (%16 == 8); 3 odd slots shift Layer 1 (Q4_K) to 8 mod 16.
            // With 16-byte LCM (32144), slot_bytes = 96432 (%16 == 0) so every layer stays 16-byte aligned (#495, #507).
            m.add_quant_tensor(p + "ffn_gate_up_exps.weight", 22u, 256u, 82u, {kEmbd, 2 * kFfExp, kExp});
            m.add_quant_tensor(p + "ffn_down_exps.weight", 18u, 256u, 98u, {kFfExp, kEmbd, kExp});
        } else if (mixed_odd_quant) {
            // Q4_K (type 12: 144 B/256, RB%16==0): i8_mma.cuh uses 16-byte cp.async.cg.shared.global on mat base.
            m.add_quant_tensor(p + "ffn_gate_up_exps.weight", 12u, 256u, 144u, {kEmbd, 2 * kFfExp, kExp});
            m.add_quant_tensor(p + "ffn_down_exps.weight", 12u, 256u, 144u, {kFfExp, kEmbd, kExp});
        } else {
            m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kEmbd, 2 * kFfExp, kExp});
            m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp});
        }
    }
    m.write(model_path);
}

void write_synthetic_inkling2_nonzero_iq3s(const fs::path& model_path) {
    constexpr uint32_t kLayers = 3, kEmbd = 256, kVocab = 64, kFfExp = 256;
    constexpr uint32_t kExp = 8, kUsed = 4, kHead = 8, kKv = 4, kDim = 128, kRel = 16;
    constexpr uint32_t kTaps = 4, kWin = 16, kRank = 32;
    const uint32_t swa[kLayers] = {1u, 1u, 0u};

    auto make_f32 = [](size_t n, uint32_t seed, float amp, bool bf16_exact = false) {
        std::vector<float> v(n);
        uint32_t s = seed;
        for (size_t i = 0; i < n; ++i) {
            s = s * 1664525u + 1013904223u;
            float val = (((float) ((s >> 8) & 0xffffu) / 32767.5f) - 1.0f) * amp;
            if (bf16_exact) {
                uint32_t bits = 0;
                std::memcpy(&bits, &val, 4);
                bits &= 0xffff0000u;
                std::memcpy(&val, &bits, 4);
            }
            v[i] = val;
        }
        return v;
    };

    GgufBuilder m;
    m.add_str("general.architecture", "inkling2_loop");
    m.add_u32("inkling2_loop.block_count", kLayers);
    m.add_u32("inkling2_loop.embedding_length", kEmbd);
    m.add_u32("inkling2_loop.vocab_size", kVocab);
    m.add_f32("inkling2_loop.attention.layer_norm_rms_epsilon", 1e-6f);
    m.add_u32("inkling2_loop.expert_count", kExp);
    m.add_u32("inkling2_loop.expert_used_count", kUsed);
    m.add_u32("inkling2_loop.expert_feed_forward_length", kFfExp);
    m.add_u32("inkling2_loop.attention.head_count", kHead);
    m.add_u32("inkling2_loop.attention.head_count_kv", kKv);
    m.add_u32("inkling2_loop.attention.key_length", kDim);
    m.add_u32("inkling2_loop.attention.value_length", kDim);
    m.add_u32("inkling2_loop.attention.relative_length", kRel);
    m.add_f32("inkling2_loop.attention.qk_clip", 1.0f);
    m.add_f32("inkling2_loop.attention.relative_clip", 1.0f);
    m.add_u32("inkling2_loop.attention.log_scale_floor", 1u);
    m.add_f32("inkling2_loop.attention.log_scale_alpha", 0.0f);
    m.add_u32("inkling2_loop.attention.sliding_window", kWin);
    m.add_u32("inkling2_loop.shortconv.l_cache", kTaps);
    m.add_u32("inkling2_loop.attn_res.block_size", 1u);
    m.add_f32("inkling2_loop.activation.situ_beta", 4.0f);
    m.add_f32("inkling2_loop.activation.situ_linear_beta", 25.0f);
    m.add_u32("inkling2_loop.loop.start", 1u);
    m.add_u32("inkling2_loop.loop.end", 2u);
    m.add_u32("inkling2_loop.loop.count", 3u);
    m.add_u32("inkling2_loop.loop.gate_rank", kRank);
    m.add_u32_arr("inkling2_loop.attention.sliding_window_pattern", {swa[0], swa[1], swa[2]});

    m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab}, 0x101u);
    m.add_q8_0_tensor("output.weight", {kEmbd, kVocab}, 0x202u);
    m.add_f32_tensor("token_embd_norm.weight", {kEmbd}, 1.0f);
    m.add_f32_tensor_data("output_res_query.weight", {kEmbd}, make_f32(kEmbd, 0x303u, 0.25f));
    m.add_f32_tensor("output_norm.weight", {kEmbd}, 1.0f);

    const char* ctrl_names[4] = {"q", "k", "v", "ffn"};
    for (uint32_t il = 0; il < kLayers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const uint32_t hq = kHead * kDim;
        const uint32_t kv = kKv * kDim;
        const uint32_t bseed = 0x1000u + il * 97u;
        m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, hq}, bseed + 1u);
        m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kv}, bseed + 2u);
        m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kv}, bseed + 3u);
        m.add_q8_0_tensor(p + "attn_output.weight", {hq, kEmbd}, bseed + 4u);
        m.add_q8_0_tensor(p + "attn_gate.weight", {kEmbd, hq}, bseed + 5u);
        m.add_q8_0_tensor(p + "attn_rel.weight", {kEmbd, kRel * kHead}, bseed + 6u);
        m.add_q8_0_tensor(p + "attn_sink_proj.weight", {kEmbd, kHead}, bseed + 7u);
        m.add_f32_tensor(p + "attn_q_clip.weight", {kDim, kHead}, 1.0f);
        m.add_f32_tensor(p + "attn_rel_clip.weight", {kRel, kHead}, 1.0f);
        m.add_f32_tensor_data(p + "attn_rel_bias.weight", {kRel, kWin}, make_f32(kRel * kWin, bseed + 8u, 0.1f));
        m.add_f32_tensor_data(p + "attn_k_conv.weight", {kTaps, kv}, make_f32(kTaps * kv, bseed + 9u, 0.3f));
        m.add_f32_tensor_data(p + "attn_v_conv.weight", {kTaps, kv}, make_f32(kTaps * kv, bseed + 10u, 0.3f));
        m.add_f32_tensor_data(p + "attn_post_conv.weight", {kTaps, kEmbd}, make_f32(kTaps * kEmbd, bseed + 11u, 0.35f));
        m.add_f32_tensor_data(p + "ffn_post_conv.weight", {kTaps, kEmbd}, make_f32(kTaps * kEmbd, bseed + 12u, 0.4f));
        if (swa[il]) {
            m.add_f32_tensor(p + "attn_norm.weight", {kEmbd}, 1.0f);
        } else {
            m.add_f32_tensor(p + "attn_q_inp_norm.weight", {kEmbd}, 1.0f);
            m.add_f32_tensor(p + "attn_k_inp_norm.weight", {kEmbd}, 1.0f);
            m.add_f32_tensor(p + "attn_v_inp_norm.weight", {kEmbd}, 1.0f);
            m.add_q8_0_tensor(p + "attn_k_conv_proj.weight", {kEmbd, kTaps * kKv}, bseed + 13u);
            m.add_q8_0_tensor(p + "attn_v_conv_proj.weight", {kEmbd, kTaps * kKv}, bseed + 14u);
        }
        if (il > 0) {
            const uint32_t rq_cols = swa[il] ? 1u : 3u;
            m.add_f32_tensor_data(p + "attn_res_query.weight", {kEmbd, rq_cols},
                                  make_f32(kEmbd * rq_cols, bseed + 15u, 0.2f));
        }
        m.add_f32_tensor_data(p + "ffn_res_query.weight", {kEmbd}, make_f32(kEmbd, bseed + 16u, 0.2f));
        m.add_f32_tensor(p + "ffn_norm.weight", {kEmbd}, 1.0f);
        if (il >= 1u && il < 2u) {
            m.add_f32_tensor_data(p + "loop_msg_query.weight", {kEmbd, 4u}, make_f32(kEmbd * 4u, bseed + 17u, 0.2f));
            uint32_t cs = bseed + 20u;
            for (const char* cn : ctrl_names) {
                const std::string pre = p + "loop_" + cn + "_ctrl_";
                m.add_f32_tensor_data(pre + "down.weight", {2 * kEmbd, kRank}, make_f32(2 * kEmbd * kRank, cs++, 0.15f));
                m.add_f32_tensor_data(pre + "gain.weight", {kRank, kEmbd}, make_f32(kRank * kEmbd, cs++, 0.15f));
                m.add_f32_tensor_data(pre + "forget.weight", {kRank, kEmbd}, make_f32(kRank * kEmbd, cs++, 0.15f));
            }
        }
        m.add_f32_tensor_data(p + "ffn_gate_inp.weight", {kEmbd, kExp},
                              make_f32(kEmbd * kExp, bseed + 40u, 1.5f, /*bf16_exact=*/true));
        // IQ3_S (type 21: 110 B / 256) gate|up + IQ4_NL (type 20: 18 B / 32) down (matches GSQ-RCO-IQ3_S layout)
        m.add_quant_tensor_seeded(p + "ffn_gate_up_exps.weight", 21u, 256u, 110u, {kEmbd, 2 * kFfExp, kExp},
                                  bseed + 50u);
        m.add_quant_tensor_seeded(p + "ffn_down_exps.weight", 20u, 32u, 18u, {kFfExp, kEmbd, kExp}, bseed + 60u);
    }
    m.write(model_path);
}

void write_synthetic_qwen4_nvfp4(const fs::path& model_path) {
    constexpr uint32_t kLayers = 2, kEmbd = 256, kVocab = 64, kHc = 4, kHcLr = 64, kHcDim = kHc * kEmbd;
    constexpr uint32_t kExp = 4, kUsed = 2, kFfExp = 64, kFfSh = 64;
    constexpr uint32_t kHead = 16, kKv = 2, kDim = 256, kRot = 64;
    constexpr uint32_t kSDim = 64, kKHeads = 2, kVHeads = 4, kDInner = kVHeads * kSDim;
    constexpr uint32_t kConvDim = 2 * kKHeads * kSDim + kDInner, kConv = 4;
    constexpr uint32_t kIdxHeads = 4, kIdxDim = 64, kIdxTopK = 16;

    GgufBuilder m;
    m.add_str("general.architecture", "qwen4exp");
    m.add_u32("qwen4exp.block_count", kLayers);
    m.add_u32("qwen4exp.embedding_length", kEmbd);
    m.add_u32("qwen4exp.vocab_size", kVocab);
    m.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    m.add_u32("qwen4exp.expert_count", kExp);
    m.add_u32("qwen4exp.expert_used_count", kUsed);
    m.add_u32("qwen4exp.expert_feed_forward_length", kFfExp);
    m.add_u32("qwen4exp.expert_shared_feed_forward_length", kFfSh);
    m.add_u32("qwen4exp.hyper_connection.count", kHc);
    m.add_u32("qwen4exp.hyper_connection.low_rank", kHcLr);
    m.add_u32("qwen4exp.attention.head_count", kHead);
    m.add_u32("qwen4exp.attention.head_count_kv", kKv);
    m.add_u32("qwen4exp.attention.key_length", kDim);
    m.add_u32("qwen4exp.attention.value_length", kDim);
    m.add_u32("qwen4exp.rope.dimension_count", kRot);
    m.add_f32("qwen4exp.rope.freq_base", 10000000.0f);
    m.add_u32("qwen4exp.ssm.state_size", kSDim);
    m.add_u32("qwen4exp.ssm.group_count", kKHeads);
    m.add_u32("qwen4exp.ssm.time_step_rank", kVHeads);
    m.add_u32("qwen4exp.ssm.inner_size", kDInner);
    m.add_u32("qwen4exp.ssm.conv_kernel", kConv);
    m.add_u32_arr("qwen4exp.attention.recurrent_layers", {1u, 0u});
    m.add_u32_arr("qwen4exp.attention.compress_ratios", {0u, 4u});
    m.add_u32("qwen4exp.attention.indexer.head_count", kIdxHeads);
    m.add_u32("qwen4exp.attention.indexer.key_length", kIdxDim);
    m.add_u32("qwen4exp.attention.indexer.top_k", kIdxTopK);

    uint32_t seed = 100;
    m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab}, ++seed);
    m.add_q8_0_tensor("output.weight", {kEmbd, kVocab}, ++seed);
    m.add_f32_tensor("output_hc_norm.weight", {kHcDim}, 1.0f);
    m.add_q8_0_tensor("output_hc_down.weight", {kHcDim, kHcLr}, ++seed);
    m.add_q8_0_tensor("output_hc_up.weight", {kHcLr, kHcDim}, ++seed);

    for (uint32_t il = 0; il < kLayers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        m.add_f32_tensor(p + "hc_attn_norm.weight", {kHcDim}, 1.0f);
        m.add_q8_0_tensor(p + "hc_attn_down.weight", {kHcDim, kHcLr}, ++seed);
        m.add_q8_0_tensor(p + "hc_attn_inject.weight", {kHcDim, kHc}, ++seed);
        m.add_q8_0_tensor(p + "hc_attn_up.weight", {kHcLr, kHcDim}, ++seed);
        m.add_f32_tensor(p + "hc_ffn_norm.weight", {kHcDim}, 1.0f);
        m.add_q8_0_tensor(p + "hc_ffn_down.weight", {kHcDim, kHcLr}, ++seed);
        m.add_q8_0_tensor(p + "hc_ffn_inject.weight", {kHcDim, kHc}, ++seed);
        m.add_q8_0_tensor(p + "hc_ffn_up.weight", {kHcLr, kHcDim}, ++seed);
        if (il == 0) {
            m.add_q8_0_tensor(p + "attn_qkv.weight", {kEmbd, kConvDim}, ++seed);
            m.add_q8_0_tensor(p + "attn_gate.weight", {kEmbd, kDInner}, ++seed);
            m.add_q8_0_tensor(p + "ssm_alpha.weight", {kEmbd, kVHeads}, ++seed);
            m.add_q8_0_tensor(p + "ssm_beta.weight", {kEmbd, kVHeads}, ++seed);
            m.add_f32_tensor(p + "ssm_conv1d.weight", {kConv, kConvDim}, 0.1f);
            m.add_f32_tensor(p + "ssm_dt.bias", {kVHeads}, 0.0f);
            m.add_f32_tensor(p + "ssm_a", {kVHeads}, -0.5f);
            m.add_f32_tensor(p + "ssm_norm.weight", {kSDim}, 1.0f);
            m.add_q8_0_tensor(p + "ssm_out.weight", {kDInner, kEmbd}, ++seed);
        } else {
            m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, 2 * kHead * kDim}, ++seed);
            m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kKv * kDim}, ++seed);
            m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kKv * kDim}, ++seed);
            m.add_f32_tensor(p + "attn_q_norm.weight", {kDim}, 1.0f);
            m.add_f32_tensor(p + "attn_k_norm.weight", {kDim}, 1.0f);
            m.add_q8_0_tensor(p + "attn_output.weight", {kHead * kDim, kEmbd}, ++seed);
            m.add_q8_0_tensor(p + "indexer.q_proj.weight", {kEmbd, kIdxHeads * kIdxDim}, ++seed);
            m.add_q8_0_tensor(p + "indexer.k_proj.weight", {kEmbd, kIdxDim}, ++seed);
            m.add_f32_tensor(p + "indexer.q_norm.weight", {kIdxDim}, 1.0f);
            m.add_f32_tensor(p + "indexer.k_norm.weight", {kIdxDim}, 1.0f);
        }
        m.add_f32_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExp}, 0.01f);
        m.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {kEmbd}, 0.01f);
        m.add_q8_0_tensor(p + "ffn_gate_shexp.weight", {kEmbd, kFfSh}, ++seed);
        m.add_q8_0_tensor(p + "ffn_up_shexp.weight", {kEmbd, kFfSh}, ++seed);
        m.add_q8_0_tensor(p + "ffn_down_shexp.weight", {kFfSh, kEmbd}, ++seed);
        m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kEmbd, 2 * kFfExp, kExp}, ++seed);
        m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp}, ++seed);
    }
    m.write(model_path);
}

// Synthetic Qwen4 with s_dim == 128 and merged attn_qkv_gate + ssm_beta_alpha to exercise q4_gdn_decode_fused(_seqs),
// multi-token BasinKV window(2..4) CUDA Graph capture, and R=2 halved step() parity.
void write_synthetic_qwen4_s128(const fs::path& model_path) {
    constexpr uint32_t kLayers = 2, kEmbd = 256, kVocab = 64, kHc = 4, kHcLr = 64, kHcDim = kHc * kEmbd;
    constexpr uint32_t kExp = 8, kUsed = 2, kFfExp = 64, kFfSh = 64;
    constexpr uint32_t kHead = 4, kKv = 2, kDim = 128, kRot = 64;
    constexpr uint32_t kSDim = 128, kKHeads = 2, kVHeads = 4, kDInner = kVHeads * kSDim;
    constexpr uint32_t kConvDim = 2 * kKHeads * kSDim + kDInner, kConv = 4;
    constexpr uint32_t kIdxHeads = 4, kIdxDim = 128, kIdxTopK = 16;

    GgufBuilder m;
    m.add_str("general.architecture", "qwen4exp");
    m.add_u32("qwen4exp.block_count", kLayers);
    m.add_u32("qwen4exp.embedding_length", kEmbd);
    m.add_u32("qwen4exp.vocab_size", kVocab);
    m.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    m.add_u32("qwen4exp.expert_count", kExp);
    m.add_u32("qwen4exp.expert_used_count", kUsed);
    m.add_u32("qwen4exp.expert_feed_forward_length", kFfExp);
    m.add_u32("qwen4exp.expert_shared_feed_forward_length", kFfSh);
    m.add_u32("qwen4exp.hyper_connection.count", kHc);
    m.add_u32("qwen4exp.hyper_connection.low_rank", kHcLr);
    m.add_u32("qwen4exp.attention.head_count", kHead);
    m.add_u32("qwen4exp.attention.head_count_kv", kKv);
    m.add_u32("qwen4exp.attention.key_length", kDim);
    m.add_u32("qwen4exp.attention.value_length", kDim);
    m.add_u32("qwen4exp.rope.dimension_count", kRot);
    m.add_f32("qwen4exp.rope.freq_base", 10000000.0f);
    m.add_u32("qwen4exp.ssm.state_size", kSDim);
    m.add_u32("qwen4exp.ssm.group_count", kKHeads);
    m.add_u32("qwen4exp.ssm.time_step_rank", kVHeads);
    m.add_u32("qwen4exp.ssm.inner_size", kDInner);
    m.add_u32("qwen4exp.ssm.conv_kernel", kConv);
    m.add_u32_arr("qwen4exp.attention.recurrent_layers", {1u, 0u});
    m.add_u32_arr("qwen4exp.attention.compress_ratios", {0u, 4u});
    m.add_u32("qwen4exp.attention.indexer.head_count", kIdxHeads);
    m.add_u32("qwen4exp.attention.indexer.key_length", kIdxDim);
    m.add_u32("qwen4exp.attention.indexer.top_k", kIdxTopK);

    uint32_t seed = 300;
    m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab}, ++seed);
    m.add_q8_0_tensor("output.weight", {kEmbd, kVocab}, ++seed);
    m.add_f32_tensor("output_hc_norm.weight", {kHcDim}, 1.0f);
    m.add_q8_0_tensor("output_hc_down.weight", {kHcDim, kHcLr}, ++seed);
    m.add_q8_0_tensor("output_hc_up.weight", {kHcLr, kHcDim}, ++seed);

    for (uint32_t il = 0; il < kLayers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        m.add_f32_tensor(p + "hc_attn_norm.weight", {kHcDim}, 1.0f);
        m.add_q8_0_tensor(p + "hc_attn_down_inject.weight", {kHcDim, kHcLr + kHc}, ++seed);
        m.add_q8_0_tensor(p + "hc_attn_up.weight", {kHcLr, kHcDim}, ++seed);
        m.add_f32_tensor(p + "hc_ffn_norm.weight", {kHcDim}, 1.0f);
        m.add_q8_0_tensor(p + "hc_ffn_down_inject.weight", {kHcDim, kHcLr + kHc}, ++seed);
        m.add_q8_0_tensor(p + "hc_ffn_up.weight", {kHcLr, kHcDim}, ++seed);
        if (il == 0) {
            m.add_q8_0_tensor(p + "attn_qkv_gate.weight", {kEmbd, kConvDim + kDInner}, ++seed);
            m.add_q8_0_tensor(p + "ssm_beta_alpha.weight", {kEmbd, 2 * kVHeads}, ++seed);
            m.add_f32_tensor(p + "ssm_conv1d.weight", {kConv, kConvDim}, 0.1f);
            m.add_f32_tensor(p + "ssm_dt.bias", {kVHeads}, 0.0f);
            m.add_f32_tensor(p + "ssm_a", {kVHeads}, -0.5f);
            m.add_f32_tensor(p + "ssm_norm.weight", {kSDim}, 1.0f);
            m.add_q8_0_tensor(p + "ssm_out.weight", {kDInner, kEmbd}, ++seed);
        } else {
            m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, 2 * kHead * kDim}, ++seed);
            m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kKv * kDim}, ++seed);
            m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kKv * kDim}, ++seed);
            m.add_f32_tensor(p + "attn_q_norm.weight", {kDim}, 1.0f);
            m.add_f32_tensor(p + "attn_k_norm.weight", {kDim}, 1.0f);
            m.add_q8_0_tensor(p + "attn_output.weight", {kHead * kDim, kEmbd}, ++seed);
            m.add_q8_0_tensor(p + "indexer.q_proj.weight", {kEmbd, kIdxHeads * kIdxDim}, ++seed);
            m.add_q8_0_tensor(p + "indexer.k_proj.weight", {kEmbd, kIdxDim}, ++seed);
            m.add_f32_tensor(p + "indexer.q_norm.weight", {kIdxDim}, 1.0f);
            m.add_f32_tensor(p + "indexer.k_norm.weight", {kIdxDim}, 1.0f);
        }
        m.add_f32_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExp}, 0.02f);
        m.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {kEmbd}, 0.01f);
        m.add_q8_0_tensor(p + "ffn_gate_shexp.weight", {kEmbd, kFfSh}, ++seed);
        m.add_q8_0_tensor(p + "ffn_up_shexp.weight", {kEmbd, kFfSh}, ++seed);
        m.add_q8_0_tensor(p + "ffn_down_shexp.weight", {kFfSh, kEmbd}, ++seed);
        m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kEmbd, 2 * kFfExp, kExp}, ++seed);
        m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp}, ++seed);
    }
    m.write(model_path);
}

void write_synthetic_qwen4_draft(const fs::path& model_path) {
    constexpr uint32_t kTrunk = 1, kNextn = 1, kAll = kTrunk + kNextn;
    constexpr uint32_t kEmbd = 256, kVocab = 512, kHc = 4, kHcDim = kHc * kEmbd, kHcLr = 64;
    constexpr uint32_t kExp = 4, kUsed = 2, kFfExp = 64, kFfShexp = 64;
    constexpr uint32_t kHead = 2, kKv = 1, kDim = 64;

    GgufBuilder m;
    m.add_str("general.architecture", "qwen4exp");
    m.add_u32("qwen4exp.block_count", kAll);
    m.add_u32("qwen4exp.nextn_predict_layers", kNextn);
    m.add_u32("qwen4exp.embedding_length", kEmbd);
    m.add_u32("qwen4exp.vocab_size", kVocab);
    m.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    m.add_u32("qwen4exp.hyper_connection.count", kHc);
    m.add_u32("qwen4exp.hyper_connection.low_rank", kHcLr);
    m.add_u32("qwen4exp.expert_count", kExp);
    m.add_u32("qwen4exp.expert_used_count", kUsed);
    m.add_u32("qwen4exp.expert_feed_forward_length", kFfExp);
    m.add_u32("qwen4exp.expert_shared_feed_forward_length", kFfShexp);
    m.add_u32("qwen4exp.attention.head_count", kHead);
    m.add_u32("qwen4exp.attention.head_count_kv", kKv);
    m.add_u32("qwen4exp.attention.key_length", kDim);
    m.add_u32("qwen4exp.attention.value_length", kDim);
    m.add_f32("qwen4exp.rope.freq_base", 10000000.0f);
    m.add_u32("qwen4exp.ssm.conv_kernel", 4u);
    m.add_u32("qwen4exp.ssm.state_size", 32u);
    m.add_u32("qwen4exp.ssm.group_count", 1u);
    m.add_u32("qwen4exp.ssm.time_step_rank", 1u);
    m.add_u32("qwen4exp.ssm.inner_size", 32u);
    m.add_u32_arr("qwen4exp.attention.recurrent_layers", {0u, 0u});
    m.add_u32_arr("qwen4exp.attention.compress_ratios", {0u, 0u});

    // Non-zero constant-pattern token embeddings so hidden state entering output.weight is strictly non-zero and
    // aligned with planted rows 17 (strongest overall) and 411 (second strongest, in upper vocab).
    std::vector<float> emb((size_t) kVocab * kEmbd, 0.25f);
    m.add_f32_tensor_data("token_embd.weight", {kEmbd, kVocab}, emb);

    std::vector<float> out_w((size_t) kVocab * kEmbd, 0.0f);
    for (uint32_t i = 0; i < kEmbd; ++i) {
        out_w[(size_t) 17 * kEmbd + i] = 2.0f;    // global winner when full/prefix vocab is active
        out_w[(size_t) 411 * kEmbd + i] = 1.25f;  // high-ID winner when 17 is absent & curated vocab includes 411
        out_w[(size_t) 5 * kEmbd + i] = 0.40f;    // low-ID runner-up
    }
    m.add_f32_tensor_data("output.weight", {kEmbd, kVocab}, out_w);

    auto add_gr = [&](const std::string& prefix, bool need_inject) {
        m.add_f32_tensor(prefix + "_norm.weight", {kHcDim}, 1.0f);
        m.add_f32_tensor(prefix + "_down.weight", {kHcDim, kHcLr}, 0.0f);
        m.add_f32_tensor(prefix + "_up.weight", {kHcLr, kHcDim}, 0.0f);
        if (need_inject) m.add_f32_tensor(prefix + "_inject.weight", {kHcDim, kHc}, 0.0f);
    };
    add_gr("output_hc", false);

    for (uint32_t il = 0; il < kAll; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add_gr(p + "hc_attn", true);
        add_gr(p + "hc_ffn", true);
        m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, 2u * kHead * kDim});
        m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kKv * kDim});
        m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kKv * kDim});
        m.add_f32_tensor(p + "attn_q_norm.weight", {kDim}, 1.0f);
        m.add_f32_tensor(p + "attn_k_norm.weight", {kDim}, 1.0f);
        m.add_q8_0_tensor(p + "attn_output.weight", {kHead * kDim, kEmbd});
        m.add_f32_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExp}, 0.0f);
        m.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {kEmbd}, 0.0f);
        m.add_q8_0_tensor(p + "ffn_gate_shexp.weight", {kEmbd, kFfShexp});
        m.add_q8_0_tensor(p + "ffn_up_shexp.weight", {kEmbd, kFfShexp});
        m.add_q8_0_tensor(p + "ffn_down_shexp.weight", {kFfShexp, kEmbd});
        m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kEmbd, 2u * kFfExp, kExp});
        m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp});
    }
    // Embedded MTP tensors on blk.1: identity-like projection from token embedding half so r_ carries positive signal
    const std::string mp = "blk." + std::to_string(kTrunk) + ".";
    std::vector<float> eh((size_t) kEmbd * (2u * kEmbd), 0.0f);
    for (uint32_t i = 0; i < kEmbd; ++i) eh[(size_t) i * (2u * kEmbd) + i] = 1.0f;
    m.add_f32_tensor_data(mp + "nextn.eh_proj.weight", {2u * kEmbd, kEmbd}, eh);
    m.add_f32_tensor(mp + "nextn.enorm.weight", {kEmbd}, 1.0f);
    m.add_f32_tensor(mp + "nextn.hnorm.weight", {kHcDim}, 1.0f);
    add_gr(mp + "nextn.hc_head", false);
    m.write(model_path);
}

void write_synthetic_qwen35_draft(const fs::path& model_path) {
    constexpr uint32_t kTrunk = 2, kNextn = 1, kAll = kTrunk + kNextn;
    constexpr uint32_t kEmbd = 128, kVocab = 256;
    constexpr uint32_t kExp = 4, kUsed = 2, kFfExp = 64, kFfShexp = 64;
    constexpr uint32_t kHead = 4, kKv = 2, kDim = 64, kRot = 64;
    constexpr uint32_t kSDim = 32, kKHeads = 2, kVHeads = 4, kDInner = kVHeads * kSDim;
    constexpr uint32_t kConvDim = 2 * kKHeads * kSDim + kDInner, kConv = 4;

    GgufBuilder m;
    m.add_str("general.architecture", "qwen35moe");
    m.add_u32("qwen35moe.block_count", kAll);
    m.add_u32("qwen35moe.nextn_predict_layers", kNextn);
    m.add_u32("qwen35moe.embedding_length", kEmbd);
    m.add_u32("qwen35moe.vocab_size", kVocab);
    m.add_f32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6f);
    m.add_u32("qwen35moe.expert_count", kExp);
    m.add_u32("qwen35moe.expert_used_count", kUsed);
    m.add_u32("qwen35moe.expert_feed_forward_length", kFfExp);
    m.add_u32("qwen35moe.expert_shared_feed_forward_length", kFfShexp);
    m.add_u32("qwen35moe.attention.head_count", kHead);
    m.add_u32("qwen35moe.attention.head_count_kv", kKv);
    m.add_u32("qwen35moe.attention.key_length", kDim);
    m.add_u32("qwen35moe.attention.value_length", kDim);
    m.add_u32("qwen35moe.rope.dimension_count", kRot);
    m.add_u32_arr("qwen35moe.rope.dimension_sections", {16u, 16u, 16u, 0u});
    m.add_f32("qwen35moe.rope.freq_base", 1000000.0f);
    m.add_u32("qwen35moe.ssm.state_size", kSDim);
    m.add_u32("qwen35moe.ssm.group_count", kKHeads);
    m.add_u32("qwen35moe.ssm.time_step_rank", kVHeads);
    m.add_u32("qwen35moe.ssm.inner_size", kDInner);
    m.add_u32("qwen35moe.ssm.conv_kernel", kConv);

    uint32_t seed = 700;
    m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab}, ++seed);
    m.add_f32_tensor("output_norm.weight", {kEmbd}, 1.0f);
    m.add_q8_0_tensor("output.weight", {kEmbd, kVocab}, ++seed);

    for (uint32_t il = 0; il < kAll; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        m.add_f32_tensor(p + "attn_norm.weight", {kEmbd}, 1.0f);
        m.add_f32_tensor(p + "post_attention_norm.weight", {kEmbd}, 1.0f);
        if (il == 0) {
            m.add_q8_0_tensor(p + "attn_qkv.weight", {kEmbd, kConvDim}, ++seed);
            m.add_q8_0_tensor(p + "attn_gate.weight", {kEmbd, kDInner}, ++seed);
            m.add_f32_tensor(p + "ssm_conv1d.weight", {kConv, kConvDim}, 0.1f);
            m.add_f32_tensor(p + "ssm_dt.bias", {kVHeads}, 0.0f);
            m.add_f32_tensor(p + "ssm_a", {kVHeads}, -0.5f);
            m.add_q8_0_tensor(p + "ssm_alpha.weight", {kEmbd, kVHeads}, ++seed);
            m.add_q8_0_tensor(p + "ssm_beta.weight", {kEmbd, kVHeads}, ++seed);
            m.add_f32_tensor(p + "ssm_norm.weight", {kSDim}, 1.0f);
            m.add_q8_0_tensor(p + "ssm_out.weight", {kDInner, kEmbd}, ++seed);
        } else {
            m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, 2u * kHead * kDim}, ++seed);
            m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kKv * kDim}, ++seed);
            m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kKv * kDim}, ++seed);
            m.add_f32_tensor(p + "attn_q_norm.weight", {kDim}, 1.0f);
            m.add_f32_tensor(p + "attn_k_norm.weight", {kDim}, 1.0f);
            m.add_q8_0_tensor(p + "attn_output.weight", {kHead * kDim, kEmbd}, ++seed);
        }
        m.add_f32_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExp}, 0.01f);
        m.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {kEmbd}, 0.01f);
        m.add_q8_0_tensor(p + "ffn_gate_shexp.weight", {kEmbd, kFfShexp}, ++seed);
        m.add_q8_0_tensor(p + "ffn_up_shexp.weight", {kEmbd, kFfShexp}, ++seed);
        m.add_q8_0_tensor(p + "ffn_down_shexp.weight", {kFfShexp, kEmbd}, ++seed);
        m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kEmbd, 2u * kFfExp, kExp}, ++seed);
        m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp}, ++seed);
    }
    const std::string mp = "blk." + std::to_string(kTrunk) + ".";
    m.add_q8_0_tensor(mp + "nextn.eh_proj.weight", {2u * kEmbd, kEmbd}, ++seed);
    m.add_f32_tensor(mp + "nextn.enorm.weight", {kEmbd}, 1.0f);
    m.add_f32_tensor(mp + "nextn.hnorm.weight", {kEmbd}, 1.0f);
    m.add_f32_tensor(mp + "nextn.shared_head_norm.weight", {kEmbd}, 1.0f);
    m.write(model_path);
}

struct ScopedEnv {
    std::string key;
    bool had = false;
    std::string old_val;
    ScopedEnv(const char* k, const char* v) : key(k) {
        if (const char* cur = std::getenv(k)) {
            had = true;
            old_val = cur;
        }
        set(v);
    }
    ~ScopedEnv() {
        if (had) set(old_val.c_str());
        else unset();
    }
    void set(const char* v) {
#if defined(_WIN32)
        _putenv_s(key.c_str(), v ? v : "");
#else
        if (v) setenv(key.c_str(), v, 1);
        else unsetenv(key.c_str());
#endif
    }
    void unset() {
#if defined(_WIN32)
        _putenv_s(key.c_str(), "");
#else
        unsetenv(key.c_str());
#endif
    }
};

struct TempDir {
    fs::path path;
    TempDir() {
        const fs::path base = fs::temp_directory_path();
        for (int attempt = 0; attempt < 64; ++attempt) {
            fs::path cand = base / ("poly_reg_test_" + std::to_string((unsigned long long) std::time(nullptr)) + "_" +
                                    std::to_string(attempt));
            std::error_code ec;
            if (fs::create_directories(cand, ec)) {
                path = cand;
                return;
            }
        }
        throw std::runtime_error("could not create temp directory");
    }
    ~TempDir() {
        std::error_code ec;
        if (!path.empty()) fs::remove_all(path, ec);
    }
};

}  // namespace

namespace strata::poly {
struct StageNextTestAccess {
    static size_t cold_pool_readers(const Engine& e) { return e.pool_threads_.size(); }
#ifdef _WIN32
    static bool check_soft_budget(Engine& e) {
        if (!e.soft_mmap_ || e.pool_ || e.pool_bytes_ || !e.pool_threads_.empty()) return false;
        if (e.mapper_.joinable()) e.mapper_.join();
        // Pick an interior page in a hot and a cold expert. QueryWorkingSetEx only inspects residency.
        SYSTEM_INFO sys{};
        GetSystemInfo(&sys);
        const size_t page = sys.dwPageSize;
        const uint8_t* pages[2]{};
        for (size_t il = 0; il < e.layers_.size(); ++il) {
            const Layer& l = e.layers_[il];
            if (!l.moe || l.d_bytes < 2 * page) continue;
            for (size_t ex = 0; ex < (size_t) e.n_expert_; ++ex) {
                if (l.slot[ex]) continue;
                if (!e.mapped_expert((int) il, ex)) return false;
                pages[e.kept_[il * (size_t) e.n_expert_ + ex]] = l.exp_down + ex * l.d_bytes + page;
            }
        }
        if (!pages[0] || !pages[1]) return false;
        auto resident = [](const uint8_t* p) {
            PSAPI_WORKING_SET_EX_INFORMATION info{};
            info.VirtualAddress = (void*) p;
            return QueryWorkingSetEx(GetCurrentProcess(), &info, sizeof(info)) && info.VirtualAttributes.Valid;
        };
        for (const uint8_t* p : pages) (void) *static_cast<const volatile uint8_t*>(p);
        e.trim();
        if (resident(pages[0]) || !resident(pages[1])) return false;
        (void) *static_cast<const volatile uint8_t*>(pages[0]);
        e.set_host_min_free_bytes(1);
        e.trim_soft_budget(UINT64_MAX);   // prefill wants more room, but the floor itself is satisfied
        if (resident(pages[0]) || !resident(pages[1])) return false;
        const auto kept = e.kept_;
        e.set_host_min_free_bytes(UINT64_MAX);
        for (int pass = 0; pass < 2; ++pass) {
            for (const uint8_t* p : pages) (void) *static_cast<const volatile uint8_t*>(p);
            e.shrink_host_ram();
            if (resident(pages[0]) || resident(pages[1]) || e.kept_ != kept) return false;
        }
        return true;
    }
#endif
    static size_t next_pin_bytes(const Engine& e) { return e.next_pin_bytes_; }
    static bool pin_freed(const Engine& e) {
        return e.next_pin_bytes_ == 0 && e.next_pin_[0] == nullptr && e.next_pin_[1] == nullptr;
    }
    static bool clean_after_read(const Engine& e) {
        return !e.next_read_ && e.next_up_il_ == -1 && e.next_il_[0] == -1 && e.next_il_[1] == -1 &&
               !e.next_th_[0].joinable() && !e.next_th_[1].joinable();
    }
    static bool start_gather(Engine& e, int b, int il) {
        if (il < 0 || il >= (int) e.layers_.size() || !e.next_pin_[b]) return false;
        Layer& L = e.layers_[(size_t) il];
        e.plan_ahead(L, il);
        if (L.ahead.empty()) return false;
        e.next_join(b);
        e.next_ex_[b].assign(L.ahead.begin(), L.ahead.end());
        e.next_gather(b, il);
        return e.next_il_[b] == il;
    }
    static bool test_drop_invalidates_gather(Engine& e, int j) {
        const int b = j & 1;
        if (!start_gather(e, b, j)) return false;
        e.drop_ring_next();
        return e.next_il_[b] == -1 && e.next_ex_[b].empty() && !e.next_th_[b].joinable() && e.next_up_il_ == -1;
    }
    static bool test_shrink_oob_guard(Engine& e, int il, int j) {
        const int b = j & 1;
        if (!start_gather(e, b, j)) return false;
        e.next_join(b);
        if (!e.next_ok_[b] || e.next_ex_[b].empty()) return false;
        const size_t saved = e.stage_bytes_;
        e.stage_bytes_ = 1;  // strictly smaller than down_at + m * LJ.d_bytes + kTail
        e.next_copy(il, j);
        e.stage_bytes_ = saved;
        return e.next_il_[b] == -1 && e.next_ex_[b].empty() && e.next_up_il_ == -1 &&
               cudaGetLastError() == cudaSuccess;
    }
};
}  // namespace strata::poly

int main() {
    // 1. Cross-TU ABI layout parity & mismatch detection (#439, #448, #492).
    {
        Options o;
        expect(o.batch == 0 && o.kv_format == KvFmt::kFp16 && o.draft && !o.basinkv &&
               o.dmtp_dir.empty() && o.dmtp_weights.empty() && o.dmtp_full_window == -1 && o.dmtp_conf_cut < 0.f,
               "Options defaults: batch=0, kv=fp16, draft=true, basinkv=false, dmtp=off");
        bool ok = true;
        try {
            check_options_abi(o, "poly_regression_test");
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  unexpected ABI error: %s\n", e.what());
            ok = false;
        }
        expect(ok, "check_options_abi matches engine.cpp");

        // Simulate the exact +0x58 shifted layout seen in the corrupted v0.2.20-poly.10 incremental binary.
        PolyOptionsAbiLayout shifted = poly_options_abi_layout(o);
        shifted.batch_off -= 0x58;
        bool caught = false;
        try {
            verify_poly_options_abi<sizeof(Options), kPolyEngineAbiRev>(shifted, "stale_inkling2_sim");
        } catch (const std::logic_error& e) {
            caught = std::string(e.what()).find("ABI mismatch") != std::string::npos;
        }
        expect(caught, "verify_poly_options_abi rejects shifted Options offsets");
    }

    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("no GPU device; skipping GPU regression checks (%d host checks, %d failed)\n", checks, failed);
        return failed ? 1 : 77;
    }

    TempDir tmp;
    const fs::path gemma_path = tmp.path / "gemma4.gguf";
    const fs::path gemma_draft_path = tmp.path / "gemma4_assistant.gguf";
    const fs::path inkling_path = tmp.path / "inkling2.gguf";
    write_synthetic_gemma4(gemma_path, gemma_draft_path);
    write_synthetic_inkling2(inkling_path);

    // 2. #448: Gemma 4 WITH gemma4-assistant draft AND WITHOUT draft.
    {
        Options o;
        o.model = gemma_path.string();
        o.draft_model = gemma_draft_path.string();
        o.max_context = 64;
        o.prompt_batch = 32;
        o.graphs = false;
        o.kv_grow = false;
        bool ok = false;
        try {
            auto eng = Engine::open(o);
            const int32_t toks[2] = {1, 2};
            eng->eval(toks, 2, true);
            float prob = 0.f;
            const int32_t g = eng->draft(3, 0, &prob);
            ok = eng->drafts() && g >= 0 && g < eng->n_vocab();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  Gemma 4 + gemma4-assistant failed: %s\n", e.what());
        }
        expect(ok, "#448: Gemma 4 loads and drafts with gemma4-assistant (no nextn.eh_proj error)");
    }
    {
        Options o;
        o.model = gemma_path.string();
        o.max_context = 64;
        o.prompt_batch = 32;
        o.graphs = false;
        o.kv_grow = false;
        bool ok = false;
        try {
            auto eng = Engine::open(o);
            const int32_t toks[2] = {1, 2};
            eng->eval(toks, 2, true);
            const int32_t pick = most_likely(eng->logits(), eng->n_vocab());
            ok = !eng->drafts() && pick >= 0 && pick < eng->n_vocab();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  Gemma 4 no-draft failed: %s\n", e.what());
        }
        expect(ok, "#448: Gemma 4 loads and evaluates without --draft-model (no segfault)");
    }

    // 3. #492 / #439: Inkling 2 Mini default launch (no --batch), --batch 1, --batch 15, invalid --batch 16, and --kv.
    const bool fp8_supported = ink_kv8_ok();
    const KvFmt default_kv = fp8_supported ? KvFmt::kFp8 : KvFmt::kFp16;
    auto make_ink_opts = [&](int batch, KvFmt kv) {
        Options o;
        o.model = inkling_path.string();
        o.max_context = 64;
        o.prompt_batch = 32;
        o.graphs = false;
        o.kv_grow = false;
        o.attn_requant = "q5_k";
        o.loop_bf16 = true;
        o.tail_skip = 4;
        o.batch = batch;
        o.kv_format = kv;
        return o;
    };

    {
        bool ok = false;
        try {
            auto eng = Engine::open(make_ink_opts(0, default_kv));
            const int32_t toks[2] = {1, 2};
            eng->eval(toks, 2, true);
            ok = eng->sequences() == 1;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  Inkling 2 default launch failed: %s\n", e.what());
        }
        expect(ok, "#492/#439: Inkling 2 default launch (batch=0, attn-requant=q5_k, loop-bf16, tail-skip=4) succeeds");
    }
    {
        bool ok = false;
        try {
            auto eng = Engine::open(make_ink_opts(1, default_kv));
            ok = eng->sequences() == 2;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  Inkling 2 --batch 1 failed: %s\n", e.what());
        }
        expect(ok, "#492: Inkling 2 --batch 1 succeeds (sequences == 2)");
    }
    {
        bool ok = false;
        try {
            auto eng = Engine::open(make_ink_opts(15, KvFmt::kFp16));
            ok = eng->sequences() == 16;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  Inkling 2 --batch 15 failed: %s\n", e.what());
        }
        expect(ok, "#492: Inkling 2 --batch 15 succeeds (sequences == 16)");
    }
    {
        bool rejected = false;
        try {
            (void) Engine::open(make_ink_opts(16, KvFmt::kFp16));
        } catch (const std::exception& e) {
            rejected = std::string(e.what()).find("Inkling 2 takes up to 15 sequences beside the first (--batch 1 to 15)") !=
                       std::string::npos;
            if (!rejected) std::fprintf(stderr, "  Inkling 2 --batch 16 unexpected error: %s\n", e.what());
        }
        expect(rejected, "#492: Inkling 2 --batch 16 is rejected with expected message");
    }
    {
        bool all_kv_ok = true;
        std::vector<KvFmt> fmts = {KvFmt::kFp16, KvFmt::kQ8_0};
        if (fp8_supported) {
            fmts.push_back(KvFmt::kFp8);
            fmts.push_back(KvFmt::kQ4_0);
        }
        for (KvFmt fmt : fmts) {
            try {
                auto eng = Engine::open(make_ink_opts(0, fmt));
                if (eng->kv_format() != (int) fmt) all_kv_ok = false;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  Inkling 2 --kv %d failed: %s\n", (int) fmt, e.what());
                all_kv_ok = false;
            }
        }
        expect(all_kv_ok, "#439: Inkling 2 accepts supported --kv formats (fp16, q8_0, and fp8/q4_0 on Ampere+)");
    }
#if !defined(STRATA_GPU_METAL)
    // WDDM --vram-pool ensure_vram_for_kv accounting (no double-counting of unmapped vpool_ handles already charged
    // in dxgi_usage_bytes) + live 2-sequence --vram-pool KV growth past initial cover(1).
    {
        bool ok = false;
        try {
            // Windows 11 8 GB WDDM scenario (7,131 MiB DXGI budget, 6,620 MiB DXGI usage including 386 MiB of arena_
            // handles just unmapped into vpool_, 256 MiB runtime shrink reserve, growing KV by 384 MiB):
            // ext_more = 384 - min(386, 384) = 0, spare vpool = 2 MiB -> satisfies can_cover_need without false KvFull,
            // whereas genuine external shortfall (only 128 MiB in vpool_, ext_more = 256 MiB -> 6620 + 256 + 256 =
            // 7132 > 7131) still triggers ShrinkAndFree.
            constexpr uint64_t kMiB = uint64_t(1) << 20;
            VramBudgetConfig wcfg{};
            wcfg.wddm_active = true;
            wcfg.reserve_bytes = 256 * kMiB;
            wcfg.grow_reserve_bytes = 512 * kMiB;
            wcfg.wddm_floor_bytes = 256 * kMiB;
            wcfg.arena_hysteresis_bytes = 64 * kMiB;

            const uint64_t more_b = 384 * kMiB;
            const uint64_t have_b = 386 * kMiB;
            const uint64_t from_pool_b = std::min(have_b, more_b);
            VramBudgetSnapshot s_covered{};
            s_covered.dxgi_valid = true;
            s_covered.dxgi_budget_bytes = 7131 * kMiB;
            s_covered.dxgi_usage_bytes = 6620 * kMiB;
            s_covered.cuda_free_bytes = 1100 * kMiB;
            s_covered.vpool_bytes = have_b - from_pool_b;
            s_covered.extra_need_bytes = more_b - from_pool_b;
            const VramPressureDecision d_covered = evaluate_vram_budget(wcfg, s_covered);

            const uint64_t short_have_b = 128 * kMiB;
            const uint64_t short_from_b = std::min(short_have_b, more_b);
            VramBudgetSnapshot s_short = s_covered;
            s_short.vpool_bytes = short_have_b - short_from_b;
            s_short.extra_need_bytes = more_b - short_from_b;
            const VramPressureDecision d_short = evaluate_vram_budget(wcfg, s_short);

            // Live 2-sequence --vram-pool VMM KV growth across read() + step() on Inkling 2 (kHead=8, kKv=4, kExp=8,
            // max_context=8192 so kv_alloc uses VMM kv_grow and read(400) grows past initial cover(1)=256 rows).
            const fs::path ink_vpool_path = tmp.path / "inkling2_vpool_kv.gguf";
            {
                constexpr uint32_t kL = 3, kE = 256, kV = 64, kFf = 256, kEx = 8, kU = 4, kH = 8, kKv = 4, kD = 128;
                constexpr uint32_t kRel = 16, kTaps = 4, kWin = 16, kRank = 32;
                const uint32_t swa[kL] = {1u, 1u, 0u};
                GgufBuilder m;
                m.add_str("general.architecture", "inkling2_loop");
                m.add_u32("inkling2_loop.block_count", kL);
                m.add_u32("inkling2_loop.embedding_length", kE);
                m.add_u32("inkling2_loop.vocab_size", kV);
                m.add_f32("inkling2_loop.attention.layer_norm_rms_epsilon", 1e-6f);
                m.add_u32("inkling2_loop.expert_count", kEx);
                m.add_u32("inkling2_loop.expert_used_count", kU);
                m.add_u32("inkling2_loop.expert_feed_forward_length", kFf);
                m.add_u32("inkling2_loop.attention.head_count", kH);
                m.add_u32("inkling2_loop.attention.head_count_kv", kKv);
                m.add_u32("inkling2_loop.attention.key_length", kD);
                m.add_u32("inkling2_loop.attention.value_length", kD);
                m.add_u32("inkling2_loop.attention.relative_length", kRel);
                m.add_f32("inkling2_loop.attention.qk_clip", 1.0f);
                m.add_f32("inkling2_loop.attention.relative_clip", 1.0f);
                m.add_u32("inkling2_loop.attention.log_scale_floor", 1u);
                m.add_f32("inkling2_loop.attention.log_scale_alpha", 0.0f);
                m.add_u32("inkling2_loop.attention.sliding_window", kWin);
                m.add_u32("inkling2_loop.shortconv.l_cache", kTaps);
                m.add_u32("inkling2_loop.attn_res.block_size", 1u);
                m.add_f32("inkling2_loop.activation.situ_beta", 1.0f);
                m.add_f32("inkling2_loop.activation.situ_linear_beta", 0.0f);
                m.add_u32("inkling2_loop.loop.start", 1u);
                m.add_u32("inkling2_loop.loop.end", 2u);
                m.add_u32("inkling2_loop.loop.count", 2u);
                m.add_u32("inkling2_loop.loop.gate_rank", kRank);
                m.add_u32_arr("inkling2_loop.attention.sliding_window_pattern", {swa[0], swa[1], swa[2]});
                m.add_q8_0_tensor("token_embd.weight", {kE, kV}, 0x101u);
                m.add_q8_0_tensor("output.weight", {kE, kV}, 0x202u);
                m.add_f32_tensor("token_embd_norm.weight", {kE}, 1.0f);
                m.add_f32_tensor("output_res_query.weight", {kE}, 0.0f);
                m.add_f32_tensor("output_norm.weight", {kE}, 1.0f);
                const char* ctrl_names[4] = {"q", "k", "v", "ffn"};
                for (uint32_t il = 0; il < kL; ++il) {
                    const std::string p = "blk." + std::to_string(il) + ".";
                    const uint32_t hq = kH * kD, kv = kKv * kD, sd = 0x1000u + il * 31u;
                    m.add_q8_0_tensor(p + "attn_q.weight", {kE, hq}, sd + 1u);
                    m.add_q8_0_tensor(p + "attn_k.weight", {kE, kv}, sd + 2u);
                    m.add_q8_0_tensor(p + "attn_v.weight", {kE, kv}, sd + 3u);
                    m.add_q8_0_tensor(p + "attn_output.weight", {hq, kE}, sd + 4u);
                    m.add_q8_0_tensor(p + "attn_gate.weight", {kE, hq}, sd + 5u);
                    m.add_q8_0_tensor(p + "attn_rel.weight", {kE, kRel * kH}, sd + 6u);
                    m.add_q8_0_tensor(p + "attn_sink_proj.weight", {kE, kH}, sd + 7u);
                    m.add_f32_tensor(p + "attn_q_clip.weight", {kD, kH}, 1.0f);
                    m.add_f32_tensor(p + "attn_rel_clip.weight", {kRel, kH}, 1.0f);
                    m.add_f32_tensor(p + "attn_rel_bias.weight", {kRel, kWin}, 0.0f);
                    m.add_f32_tensor(p + "attn_k_conv.weight", {kTaps, kv}, 0.0f);
                    m.add_f32_tensor(p + "attn_v_conv.weight", {kTaps, kv}, 0.0f);
                    m.add_f32_tensor(p + "attn_post_conv.weight", {kTaps, kE}, 0.0f);
                    m.add_f32_tensor(p + "ffn_post_conv.weight", {kTaps, kE}, 0.0f);
                    if (swa[il]) {
                        m.add_f32_tensor(p + "attn_norm.weight", {kE}, 1.0f);
                    } else {
                        m.add_f32_tensor(p + "attn_q_inp_norm.weight", {kE}, 1.0f);
                        m.add_f32_tensor(p + "attn_k_inp_norm.weight", {kE}, 1.0f);
                        m.add_f32_tensor(p + "attn_v_inp_norm.weight", {kE}, 1.0f);
                        m.add_q8_0_tensor(p + "attn_k_conv_proj.weight", {kE, kTaps * kKv}, sd + 8u);
                        m.add_q8_0_tensor(p + "attn_v_conv_proj.weight", {kE, kTaps * kKv}, sd + 9u);
                    }
                    if (il > 0) m.add_f32_tensor(p + "attn_res_query.weight", {kE, swa[il] ? 1u : 3u}, 0.0f);
                    m.add_f32_tensor(p + "ffn_res_query.weight", {kE}, 0.0f);
                    m.add_f32_tensor(p + "ffn_norm.weight", {kE}, 1.0f);
                    if (il >= 1u && il < 2u) {
                        m.add_f32_tensor(p + "loop_msg_query.weight", {kE, 4u}, 0.0f);
                        for (const char* cn : ctrl_names) {
                            const std::string pre = p + "loop_" + cn + "_ctrl_";
                            m.add_f32_tensor(pre + "down.weight", {2 * kE, kRank}, 0.0f);
                            m.add_f32_tensor(pre + "gain.weight", {kRank, kE}, 0.0f);
                            m.add_f32_tensor(pre + "forget.weight", {kRank, kE}, 0.0f);
                        }
                    }
                    m.add_f32_tensor(p + "ffn_gate_inp.weight", {kE, kEx}, 0.0f);
                    m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kE, 2 * kFf, kEx}, sd + 10u);
                    m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFf, kE, kEx}, sd + 11u);
                }
                m.write(ink_vpool_path);
            }

            Options o;
            o.model = ink_vpool_path.string();
            o.max_context = 8192;
            o.prompt_batch = 512;
            o.graphs = true;
            o.kv_grow = true;
            o.vram_pool = true;
            o.vram_reserve_mib = 512;
            o.ram_experts_mib = -1;
            o.threads = 4;
            o.batch = 2;
            o.kv_format = default_kv;

            std::vector<int32_t> long_a(400), long_b(400);
            for (size_t i = 0; i < long_a.size(); ++i) long_a[i] = (int32_t) ((i * 3 + 1) % 60);
            for (size_t i = 0; i < long_b.size(); ++i) long_b[i] = (int32_t) ((i * 5 + 2) % 60);
            const int32_t dec_a[4] = {4, 12, 20, 28};
            const int32_t dec_b[4] = {6, 13, 22, 31};

            auto eng = Engine::open(o);
            eng->bind(1);
            eng->reset();
            const bool ra = eng->read(long_a.data(), (int) long_a.size());
            eng->end_read();
            eng->bind(2);
            eng->reset();
            const bool rb = eng->read(long_b.data(), (int) long_b.size());
            eng->end_read();
            const int seqs[2] = {1, 2};
            for (int s = 0; s < 4; ++s) {
                const int32_t feed[2] = {dec_a[s], dec_b[s]};
                eng->step(seqs, feed, 2);
            }
            bool finite_out = ra && rb;
            for (int r = 0; r < 2; ++r)
                for (int v = 0; v < eng->n_vocab(); ++v)
                    finite_out = finite_out && std::isfinite(eng->logits_of(r)[v]);
            ok = d_covered.can_cover_need && d_covered.action != VramPressureAction::ShrinkAndFree &&
                 !d_short.can_cover_need && d_short.action == VramPressureAction::ShrinkAndFree &&
                 finite_out && cudaGetLastError() == cudaSuccess;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  Inkling2 vram-pool KV growth test threw: %s\n", e.what());
        }
        expect(ok, "Inkling 2 --vram-pool WDDM vpool_ KV growth accounting & 2-seq KV growth succeed");
    }
#endif

    // 4. #483 / #418: route_rows() never emits sentinel n_expert=128 on all-NaN logits.
    {
        constexpr int kE = 128, kU = 8;
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> lg(kE, qnan), bias(kE, 0.f);
        float *d_lg = nullptr, *d_b = nullptr, *d_w = nullptr;
        int32_t* d_ids = nullptr;
        cudaMalloc(&d_lg, lg.size() * sizeof(float));
        cudaMalloc(&d_b, bias.size() * sizeof(float));
        cudaMalloc(&d_w, kU * sizeof(float));
        cudaMalloc(&d_ids, kU * sizeof(int32_t));
        cudaMemcpy(d_lg, lg.data(), lg.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_b, bias.data(), bias.size() * sizeof(float), cudaMemcpyHostToDevice);
        route_rows(d_lg, kE, kU, 1, 1, 1.f, d_b, nullptr, true, 8.f, d_ids, d_w, nullptr);
        std::vector<int32_t> ids(kU, -1);
        std::vector<float> w(kU, -1.f);
        cudaMemcpy(ids.data(), d_ids, ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(w.data(), d_w, w.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(d_lg), cudaFree(d_b), cudaFree(d_w), cudaFree(d_ids);
        bool ok = cudaGetLastError() == cudaSuccess;
        std::vector<uint8_t> seen(kE, 0);
        for (int k = 0; k < kU; ++k) {
            const int id = ids[(size_t) k];
            ok = ok && id >= 0 && id < kE && !seen[(size_t) id] && w[(size_t) k] == 0.0f;
            if (id >= 0 && id < kE) seen[(size_t) id] = 1;
        }
        expect(ok, "#483/#418: route_rows on all-NaN Inkling 2 logits emits valid distinct ids with w=0, never sentinel n_expert");
    }

    // 5. #436: logit_bias parsing, Sampler::greedy() opt-out, hard exclusion (<= -100), soft bias, and penalty ordering.
    {
        std::vector<std::pair<int32_t, float>> lb;
        expect(parse_logit_bias("", lb) && lb.empty(), "#436: empty logit_bias parses cleanly");
        expect(parse_logit_bias("9419:-100,42:2.5,0:-3.25", lb) && lb.size() == 3 &&
                   lb[0].first == 9419 && lb[0].second == -100.f &&
                   lb[1].first == 42 && lb[1].second == 2.5f &&
                   lb[2].first == 0 && lb[2].second == -3.25f,
               "#436: valid logit_bias list parses exact (id, bias) pairs");
        expect(!parse_logit_bias("9419", lb) && !parse_logit_bias("-1:1.0", lb) &&
                   !parse_logit_bias("10:nan", lb) && !parse_logit_bias("10:1.0,", lb) &&
                   !parse_logit_bias("abc:1.0", lb),
               "#436: malformed logit_bias strings are rejected");

        Sampling s;
        expect(Sampler::greedy(s), "#436: Sampler::greedy() stays true when logit_bias is empty (zero overhead)");
        s.logit_bias = {{2, -100.f}};
        expect(!Sampler::greedy(s), "#436: Sampler::greedy() turns off card_picks when logit_bias is non-empty");

        Sampler sampler;
        std::mt19937_64 rng(7);
        const std::vector<float> logits = {1.0f, 3.0f, 5.0f, 2.0f};
        std::vector<float> orig = logits;
        const std::vector<int32_t> hist = {};

        // Unbiased greedy picks token 2 (logit 5.0)
        Sampling s0;
        expect(sampler.pick(logits.data(), 4, s0, hist, rng) == 2, "#436: unbiased greedy picks token 2");
        // Hard ban token 2 (-100 -> -INFINITY) picks token 1 (logit 3.0)
        expect(sampler.pick(logits.data(), 4, s, hist, rng) == 1, "#436: -100 hard exclusion bans token 2 -> picks 1");
        // Soft positive bias (+4.5 on token 0 -> 5.5 > 5.0) picks token 0, raw logits untouched
        Sampling s_pos;
        s_pos.logit_bias = {{0, 4.5f}};
        expect(sampler.pick(logits.data(), 4, s_pos, hist, rng) == 0 && logits == orig,
               "#436: positive bias boosts token 0 without mutating raw logits");
        // Temperature > 0 sampling respects -100 ban (never draws banned token across 64 draws)
        Sampling s_temp;
        s_temp.temperature = 1.0f;
        s_temp.top_k = 0;
        s_temp.logit_bias = {{2, -100.f}, {1, -100.f}};
        bool banned_drawn = false;
        for (int i = 0; i < 64; ++i) {
            const int tok = sampler.pick(logits.data(), 4, s_temp, hist, rng);
            if (tok == 1 || tok == 2) banned_drawn = true;
        }
        expect(!banned_drawn, "#436: temperature sampling never draws -100 excluded tokens");
        // Out-of-range token ID in logit_bias is safely ignored
        Sampling s_oob;
        s_oob.logit_bias = {{999999, -100.f}, {2, -3.5f}};
        expect(sampler.pick(logits.data(), 4, s_oob, hist, rng) == 1,
               "#436: out-of-range bias ID ignored and soft negative bias (-3.5) demotes token 2 below token 1");
        // All-banned top_k subset with temperature > 0 must fall back cleanly (no NaN/UB in softmax)
        Sampling s_all_ban;
        s_all_ban.temperature = 1.0f;
        s_all_ban.top_k = 2;
        s_all_ban.logit_bias = {{0, -100.f}, {1, -100.f}, {2, -100.f}, {3, -100.f}};
        bool valid_all_ban = true;
        for (int i = 0; i < 16; ++i) {
            const int tok = sampler.pick(logits.data(), 4, s_all_ban, hist, rng);
            if (tok < 0 || tok >= 4) valid_all_ban = false;
        }
        expect(valid_all_ban, "#436: all-banned softmax falls back cleanly without NaN/UB");
    }

    // 6. #507: Inkling 2 chunked online-softmax BasinKV prefill (ink_attend_chunk) exactness & end-to-end long prefill.
    {
        auto f32_to_f16 = [](float x) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &x, 4);
            const uint32_t sign = (u >> 16) & 0x8000u;
            const int exp = (int) ((u >> 23) & 0xFFu) - 127 + 15;
            uint32_t mant = u & 0x7FFFFFu;
            if (exp <= 0) return (uint16_t) sign;
            if (exp >= 31) return (uint16_t) (sign | 0x7C00u);
            return (uint16_t) (sign | ((uint32_t) exp << 10) | ((mant + 0x1000u) >> 13));
        };
        auto f16_to_f32 = [](uint16_t h) -> float {
            const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
            const uint32_t exp = (h >> 10) & 0x1Fu;
            const uint32_t mant = h & 0x3FFu;
            uint32_t u = sign;
            if (exp == 0) {
                if (mant != 0) {
                    float f = std::ldexp((float) mant, -24);
                    return (h & 0x8000u) ? -f : f;
                }
            } else if (exp == 31) {
                u |= 0x7F800000u | (mant << 13);
            } else {
                u |= ((exp + 112u) << 23) | (mant << 13);
            }
            float f = 0.0f;
            std::memcpy(&f, &u, 4);
            return f;
        };

        // 6a. Multi-chunk ink_attend_chunk() against FP64 reference for both n=25 (Ampere+ tensor-core fast path)
        //     and n=7 (warp fallback path), with non-multiple total_kv=205, chunk_size=64, rel_bias, sink, and gate.
        auto check_chunked = [&](int n_rows, int64_t pos, float tol) -> bool {
            constexpr int kHead = 6, kKv = 2, kDim = 128, kRel = 16, kExt = 96, kChunk = 64;
            const int64_t total_kv = pos + n_rows;
            const float scale = 1.0f / std::sqrt((float) kDim);
            auto det = [](int64_t idx, float amp) -> float {
                const uint64_t h = (uint64_t) idx * 6364136223846793005ULL + 1442695040888963407ULL;
                return amp * ((float) ((int) ((h >> 33) & 0xFFFFu) - 32768) / 32768.0f);
            };
            std::vector<float> hq((size_t) n_rows * kHead * kDim);
            std::vector<float> hr((size_t) n_rows * kHead * kRel);
            std::vector<float> hsink((size_t) n_rows * kHead);
            std::vector<float> hgate((size_t) n_rows * kHead * kDim);
            std::vector<float> hrb((size_t) kExt * kRel);
            std::vector<uint16_t> hk((size_t) total_kv * kKv * kDim);
            std::vector<uint16_t> hv((size_t) total_kv * kKv * kDim);
            for (size_t i = 0; i < hq.size(); ++i) hq[i] = det((int64_t) i + 1, 0.8f);
            for (size_t i = 0; i < hr.size(); ++i) hr[i] = det((int64_t) i + 100001, 0.5f);
            for (size_t i = 0; i < hsink.size(); ++i) hsink[i] = det((int64_t) i + 200001, 1.5f);
            for (size_t i = 0; i < hgate.size(); ++i) hgate[i] = det((int64_t) i + 300001, 1.2f);
            for (size_t i = 0; i < hrb.size(); ++i) hrb[i] = det((int64_t) i + 400001, 0.4f);
            for (size_t i = 0; i < hk.size(); ++i) hk[i] = f32_to_f16(det((int64_t) i + 500001, 0.8f));
            for (size_t i = 0; i < hv.size(); ++i) hv[i] = f32_to_f16(det((int64_t) i + 900001, 0.8f));

            // FP64 reference matching Inkling 2 attention (with virtual score-0 sink term and output sigmoid gate).
            std::vector<float> ref(hq.size(), 0.0f);
            const int per = kHead / kKv;
            for (int t = 0; t < n_rows; ++t) {
                const int64_t own = pos + t;
                for (int h = 0; h < kHead; ++h) {
                    const int g = h / per;
                    const size_t th = (size_t) t * kHead + h;
                    std::vector<double> sc((size_t) own + 1, 0.0);
                    double mx = 0.0;   // virtual sink term has score 0
                    for (int64_t key = 0; key <= own; ++key) {
                        double dot = 0.0;
                        for (int d = 0; d < kDim; ++d)
                            dot += (double) hq[th * kDim + d] * (double) f16_to_f32(hk[((size_t) key * kKv + g) * kDim + d]);
                        dot *= (double) scale;
                        const int64_t dist = own - key;
                        if (dist < kExt) {
                            for (int q = 0; q < kRel; ++q)
                                dot += (double) hr[th * kRel + q] * (double) hrb[(size_t) dist * kRel + q];
                        }
                        dot -= (double) hsink[th];
                        sc[(size_t) key] = dot;
                        if (dot > mx) mx = dot;
                    }
                    double denom = std::exp(0.0 - mx);
                    std::vector<double> acc(kDim, 0.0);
                    for (int64_t key = 0; key <= own; ++key) {
                        const double w = std::exp(sc[(size_t) key] - mx);
                        denom += w;
                        for (int d = 0; d < kDim; ++d)
                            acc[(size_t) d] += w * (double) f16_to_f32(hv[((size_t) key * kKv + g) * kDim + d]);
                    }
                    for (int d = 0; d < kDim; ++d) {
                        const double sg = 1.0 / (1.0 + std::exp(-(double) hgate[th * kDim + d]));
                        ref[th * kDim + d] = (float) ((acc[(size_t) d] / denom) * sg);
                    }
                }
            }

            float *dq = nullptr, *dr = nullptr, *dsink = nullptr, *dgate = nullptr, *drb = nullptr;
            float *dout = nullptr, *dml = nullptr;
            uint16_t *dk = nullptr, *dv = nullptr;
            const size_t chunk_kv = (size_t) kChunk * kKv * kDim * sizeof(uint16_t);
            cudaMalloc(&dq, hq.size() * sizeof(float));
            cudaMalloc(&dr, hr.size() * sizeof(float));
            cudaMalloc(&dsink, hsink.size() * sizeof(float));
            cudaMalloc(&dgate, hgate.size() * sizeof(float));
            cudaMalloc(&drb, hrb.size() * sizeof(float));
            cudaMalloc(&dout, hq.size() * sizeof(float));
            cudaMalloc(&dml, 2 * (size_t) n_rows * kHead * sizeof(float));
            cudaMalloc(&dk, chunk_kv);
            cudaMalloc(&dv, chunk_kv);
            cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(dr, hr.data(), hr.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(dsink, hsink.data(), hsink.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(dgate, hgate.data(), hgate.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(drb, hrb.data(), hrb.size() * sizeof(float), cudaMemcpyHostToDevice);

            for (int64_t r0 = 0; r0 < total_kv; r0 += kChunk) {
                const int m = (int) std::min<int64_t>(total_kv - r0, kChunk);
                const size_t bytes = (size_t) m * kKv * kDim * sizeof(uint16_t);
                cudaMemcpy(dk, hk.data() + (size_t) r0 * kKv * kDim, bytes, cudaMemcpyHostToDevice);
                cudaMemcpy(dv, hv.data() + (size_t) r0 * kKv * kDim, bytes, cudaMemcpyHostToDevice);
                InkAttn a;
                a.q = dq;
                a.r = dr;
                a.sink = dsink;
                a.keys = dk;
                a.vals = dv;
                a.rel_bias = drb;
                a.gate = dgate;
                a.out = dout;
                a.pos = pos;
                a.rows = n_rows;
                a.n_head = kHead;
                a.n_kv = kKv;
                a.dim = kDim;
                a.n_rel = kRel;
                a.extent = kExt;
                a.scale = scale;
                a.chunk_ml = dml;
                a.chunk_start = r0;
                a.chunk_end = r0 + m;
                a.chunk_first = (r0 == 0);
                a.chunk_last = (r0 + m >= total_kv);
                ink_attend_chunk(a, nullptr);
            }
            std::vector<float> got(hq.size(), 0.0f);
            cudaMemcpy(got.data(), dout, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
            const cudaError_t cerr = cudaDeviceSynchronize();
            cudaFree(dq), cudaFree(dr), cudaFree(dsink), cudaFree(dgate), cudaFree(drb);
            cudaFree(dout), cudaFree(dml), cudaFree(dk), cudaFree(dv);
            if (cerr != cudaSuccess) return false;
            float max_err = 0.0f;
            for (size_t i = 0; i < got.size(); ++i) {
                if (!std::isfinite(got[i])) return false;
                max_err = std::max(max_err, std::fabs(got[i] - ref[i]));
            }
            if (max_err > tol)
                std::fprintf(stderr, "  ink_attend_chunk(n=%d, pos=%lld) max_err=%g > tol=%g\n",
                             n_rows, (long long) pos, max_err, tol);
            return max_err <= tol;
        };
        expect(check_chunked(25, 180, 1e-2f),
               "#507: ink_attend_chunk (n=25 fast path, 4 chunks, tail=13) matches FP64 reference");
        expect(check_chunked(7, 198, 2e-3f),
               "#507: ink_attend_chunk (n=7 warp fallback, 4 chunks, tail=13) matches FP64 reference");

        // 6b. End-to-end synthetic Inkling 2 with --basinkv (wht_int4) crossing resident_tokens with both
        //     batch prefill (n=32), small-chunk long prefill (n=7 < kStageRows), and single-token decode.
        bool e2e_ok = false;
        try {
            Options o = make_ink_opts(0, KvFmt::kFp16);
            o.max_context = 512;
            o.prompt_batch = 32;
            o.basinkv = true;
            o.basinkv_resident = 256;
            o.basinkv_cap = 4;
            o.basinkv_kv_quant = "wht_int4";
            auto eng = Engine::open(o);
            std::vector<int32_t> prompt(260);
            for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (int32_t) (i % 64);
            // Cross resident=256 in 32-token batches (long_prefill batch path)
            for (size_t at = 0; at < prompt.size(); at += 32) {
                const int m = (int) std::min<size_t>(32, prompt.size() - at);
                eng->eval(prompt.data() + at, m, false);
            }
            // Small chunk (1 < n < kStageRows) past resident=256 (previously risked score_n_ overflow & mid-run shrink)
            const int32_t tail7[7] = {3, 5, 7, 11, 13, 17, 19};
            eng->eval(tail7, 7, false);
            // Single-token decode step
            const int32_t dec = 23;
            eng->eval(&dec, 1, true);
            const float* lg = eng->logits();
            bool finite = lg != nullptr;
            for (int v = 0; finite && v < eng->n_vocab(); ++v) finite = std::isfinite(lg[v]);
            e2e_ok = finite && cudaGetLastError() == cudaSuccess;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  Inkling 2 BasinKV e2e failed: %s\n", e.what());
        }
        expect(e2e_ok, "#507: Inkling 2 --basinkv (wht_int4) survives batch + small-chunk long prefill + decode");
    }

    // 7. #495 / #507: Mixed-quant MoE expert slots (IQ2_S/IQ3_XXS -> Q4_K, odd 3 experts/layer) must stay 16-byte
    //    aligned in arena_ (so subsequent layers and mul_at / i8_mma.cuh RAW cp.async / gather_pieces stay 16B-aligned),
    //    and dense --kv q4_0 + resize_cache() + trim_kv() stay clean across prefill and decode.
    {
        const fs::path mixed_model = tmp.path / "inkling2-mixed-odd-align.gguf";
        write_synthetic_inkling2(mixed_model, /*mixed_odd_quant=*/true);
        bool align_ok = false;
        uint64_t exp_bytes_0 = 0, exp_bytes_1 = 0;
        try {
            Options o;
            o.model = mixed_model.string();
            o.max_context = 512;
            o.prompt_batch = 32;
            o.prompt_int8 = 1;
            o.kv_format = ink_kv8_ok() ? KvFmt::kQ4_0 : KvFmt::kFp16;
            o.draft = false;
            o.threads = 2;
            o.vram_reserve_mib = 0;
            auto eng = Engine::open(o);
            // double has 53-bit exact mantissa and 2^30 is an exact power of 2, so exp_at_ round-trips bit-exact here.
            exp_bytes_0 = (uint64_t) std::llround(eng->cached_gib() * double(1ull << 30));
            std::vector<int32_t> prompt(96);
            for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (int32_t) (i % 64);
            // Multi-batch prefill exercises moe_rows() -> i8_mma.cuh (Q4_K at Layer 1/2 after 3 odd IQ2_S/IQ3_XXS slots)
            for (size_t at = 0; at < prompt.size(); at += 32) {
                eng->eval(prompt.data() + at, 32, false);
            }
            const int32_t dec1 = 7;
            eng->eval(&dec1, 1, true);
            const float* lg1 = eng->logits();
            bool ok1 = lg1 != nullptr;
            for (int v = 0; ok1 && v < eng->n_vocab(); ++v) ok1 = std::isfinite(lg1[v]);
            // Exercise resize_cache() + trim_kv() + second batch prefill + decode
            eng->resize_cache(0);
            exp_bytes_1 = (uint64_t) std::llround(eng->cached_gib() * double(1ull << 30));
            eng->reset();
            (void) eng->trim_kv(32);
            eng->eval(prompt.data(), 32, false);
            const int32_t dec2 = 11;
            eng->eval(&dec2, 1, true);
            const float* lg2 = eng->logits();
            bool ok2 = lg2 != nullptr;
            for (int v = 0; ok2 && v < eng->n_vocab(); ++v) ok2 = std::isfinite(lg2[v]);
            align_ok = exp_bytes_0 > 0 && (exp_bytes_0 % 16) == 0 && exp_bytes_1 > 0 && (exp_bytes_1 % 16) == 0 &&
                       ok1 && ok2 && cudaGetLastError() == cudaSuccess;
            if (!align_ok)
                std::fprintf(stderr, "  exp_bytes_0=%llu (mod16=%llu) exp_bytes_1=%llu (mod16=%llu)\n",
                             (unsigned long long) exp_bytes_0, (unsigned long long) (exp_bytes_0 % 16),
                             (unsigned long long) exp_bytes_1, (unsigned long long) (exp_bytes_1 % 16));
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  #495/#507 mixed-quant odd-slot alignment test failed: %s\n", e.what());
        }
        expect(align_ok, "#495/#507: odd IQ2_S/IQ3_XXS slots + Q4_K i8_mma + dense kv_q4_0 + resize_cache stay 16B-aligned");
    }

    // 8. Qwen4 native NVFP4-G16 KV cache (--kv nvfp4): fail-fast checks, fattn_nvfp4 TC prefill parity vs FP64,
    //    and synthetic Qwen4 E2E (dense + QSA + multi-turn + CUDA graphs + --batch 2 + --kv-resident + snapshots).
    {
        const fs::path qwen4_path = tmp.path / "qwen4.gguf";
        write_synthetic_qwen4_nvfp4(qwen4_path);

        // Fail-fast: non-Qwen4 models must reject --kv nvfp4 clearly.
        for (const auto& [label, path] : std::vector<std::pair<const char*, fs::path>>{
                 {"Gemma 4", gemma_path}, {"Inkling 2", inkling_path}}) {
            Options o;
            o.model = path.string();
            o.max_context = 64;
            o.kv_format = KvFmt::kNvfp4;
            bool rejected = false;
            try {
                (void) Engine::open(o);
            } catch (const std::exception& e) {
                rejected = std::string(e.what()).find("--kv nvfp4") != std::string::npos &&
                           std::string(e.what()).find("Qwen4") != std::string::npos;
            }
            expect(rejected, (std::string("NVFP4 KV: non-Qwen4 model rejected cleanly (") + label + ")").c_str());
        }

        // Fail-fast: --basinkv combined with --kv nvfp4 must be rejected clearly.
        {
            Options o;
            o.model = qwen4_path.string();
            o.max_context = 64;
            o.basinkv = true;
            o.kv_format = KvFmt::kNvfp4;
            bool rejected = false;
            try {
                (void) Engine::open(o);
            } catch (const std::exception& e) {
                rejected = std::string(e.what()).find("--basinkv") != std::string::npos;
            }
            expect(rejected, "NVFP4 KV: --basinkv + --kv nvfp4 rejected cleanly");
        }

        bool is_cuda_sm80 = false;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8) {
            is_cuda_sm80 = true;
        }
#endif
        if (!is_cuda_sm80) {
            // Non-CUDA or pre-SM80 CUDA must also fail fast cleanly on Qwen4 --kv nvfp4.
            Options o;
            o.model = qwen4_path.string();
            o.max_context = 64;
            o.kv_format = KvFmt::kNvfp4;
            bool rejected = false;
            try {
                (void) Engine::open(o);
            } catch (const std::exception& e) {
                rejected = std::string(e.what()).find("SM80") != std::string::npos;
            }
            expect(rejected, "NVFP4 KV: non-SM80 / non-CUDA backend fails fast cleanly");
        } else {
            // 8a. fattn_nvfp4() SM80+ FP16 Tensor Core dense prefill parity vs FP64 across non-16-multiple lengths
            {
                constexpr int kDim = 256, kHeads = 16, kKv = 2, kG = kHeads / kKv, kTotal = 77;
                const size_t head_b = kv_nvfp4_bytes_per_head(kDim);
                const size_t row_b = kv_nvfp4_bytes_per_row(kKv, kDim);
                std::mt19937 rng(20261206);
                std::normal_distribution<float> nd(0.0f, 1.0f);
                std::vector<float> h_K((size_t) kTotal * kKv * kDim), h_V((size_t) kTotal * kKv * kDim);
                for (float& x : h_K) x = nd(rng);
                for (float& x : h_V) x = nd(rng);
                std::vector<uint8_t> h_knv((size_t) kTotal * row_b), h_vnv((size_t) kTotal * row_b);
                std::vector<float> deq_k(h_K.size()), deq_v(h_V.size());
                for (int t = 0; t < kTotal; ++t) {
                    for (int h = 0; h < kKv; ++h) {
                        const size_t fo = ((size_t) t * kKv + h) * kDim;
                        const size_t bo = ((size_t) t * kKv + h) * head_b;
                        kv_nvfp4_quantize_head_host(h_K.data() + fo, kDim, h_knv.data() + bo);
                        kv_nvfp4_quantize_head_host(h_V.data() + fo, kDim, h_vnv.data() + bo);
                        kv_nvfp4_dequantize_head_host(h_knv.data() + bo, kDim, deq_k.data() + fo);
                        kv_nvfp4_dequantize_head_host(h_vnv.data() + bo, kDim, deq_v.data() + fo);
                    }
                }
                uint8_t *d_k = nullptr, *d_v = nullptr;
                float *d_scratch = nullptr;
                const size_t scr_f = size_t(4) << 20;
                cudaMalloc(&d_k, h_knv.size());
                cudaMalloc(&d_v, h_vnv.size());
                cudaMalloc(&d_scratch, scr_f * sizeof(float));
                cudaMemcpy(d_k, h_knv.data(), h_knv.size(), cudaMemcpyHostToDevice);
                cudaMemcpy(d_v, h_vnv.data(), h_vnv.size(), cudaMemcpyHostToDevice);

                const float scale = 1.0f / std::sqrt((float) kDim);
                const std::pair<int, int> spans[3] = {{0, 19}, {19, 23}, {42, 35}};  // multi-turn non-16-multiple
                bool fattn_ok = true;
                for (auto [p0, n] : spans) {
                    std::vector<float> h_Q((size_t) n * kHeads * kDim);
                    for (float& x : h_Q) x = nd(rng) * 0.5f;
                    float *d_q = nullptr, *d_out = nullptr;
                    cudaMalloc(&d_q, h_Q.size() * 4);
                    cudaMalloc(&d_out, h_Q.size() * 4);
                    cudaMemcpy(d_q, h_Q.data(), h_Q.size() * 4, cudaMemcpyHostToDevice);
                    cudaMemset(d_out, 0, h_Q.size() * 4);
                    const bool ran = fattn_nvfp4(d_q, d_k, d_v, p0, n, d_out, kDim, kHeads, kKv, scale,
                                                 d_scratch, scr_f, nullptr);
                    cudaDeviceSynchronize();
                    std::vector<float> got(h_Q.size());
                    cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost);
                    cudaFree(d_q);
                    cudaFree(d_out);
                    if (!ran) { fattn_ok = false; break; }
                    double md = 0.0, max_ref = 1.0;
                    for (int qi = 0; qi < n; ++qi) {
                        const int nv = p0 + qi + 1;
                        for (int h = 0; h < kHeads; ++h) {
                            const int kvh = h / kG;
                            std::vector<double> sc((size_t) nv);
                            double mx = -1e300;
                            for (int c = 0; c < nv; ++c) {
                                double dot = 0.0;
                                for (int d = 0; d < kDim; ++d)
                                    dot += (double) h_Q[((size_t) qi * kHeads + h) * kDim + d] *
                                           (double) deq_k[((size_t) c * kKv + kvh) * kDim + d];
                                sc[(size_t) c] = dot * (double) scale;
                                mx = std::max(mx, sc[(size_t) c]);
                            }
                            double ls = 0.0;
                            for (int c = 0; c < nv; ++c) { sc[(size_t) c] = std::exp(sc[(size_t) c] - mx); ls += sc[(size_t) c]; }
                            for (int d = 0; d < kDim; ++d) {
                                double acc = 0.0;
                                for (int c = 0; c < nv; ++c)
                                    acc += sc[(size_t) c] * (double) deq_v[((size_t) c * kKv + kvh) * kDim + d];
                                const double r = acc / ls;
                                max_ref = std::max(max_ref, std::fabs(r));
                                md = std::max(md, std::fabs((double) got[((size_t) qi * kHeads + h) * kDim + d] - r));
                            }
                        }
                    }
                    if (md > 7.5e-3 * max_ref || !std::isfinite(md)) {
                        std::fprintf(stderr, "  fattn_nvfp4 pos=%d n=%d md=%.3e max_ref=%.3e\n", p0, n, md, max_ref);
                        fattn_ok = false;
                    }
                }
                cudaFree(d_k); cudaFree(d_v); cudaFree(d_scratch);
                expect(fattn_ok, "NVFP4 KV: fattn_nvfp4 SM80+ FP16 TC prefill matches FP64 (multi-turn non-16 lengths)");
            }

            // 8b. Synthetic Qwen4 E2E with --kv nvfp4 (dense + QSA + multi-turn + CUDA graphs + snapshot + --batch + --kv-resident)
            {
                auto make_q4_opts = [&](KvFmt fmt, int batch = 0, int resident = 0, bool graphs = true) {
                    Options o;
                    o.model = qwen4_path.string();
                    o.max_context = 128;
                    o.prompt_batch = 64;
                    o.graphs = graphs;
                    o.kv_grow = (resident == 0);
                    o.kv_resident = resident;
                    o.batch = batch;
                    o.kv_format = fmt;
                    return o;
                };
                std::vector<int32_t> prompt(23);
                for (int i = 0; i < 23; ++i) prompt[(size_t) i] = (i * 7 + 3) % 64;
                std::vector<int32_t> turn2(11);
                for (int i = 0; i < 11; ++i) turn2[(size_t) i] = (i * 5 + 11) % 64;
                const int32_t dec_toks[3] = {17, 29, 41};

                // Single sequence: prefill (23 -> QSA), multi-turn continuation (11), 3x single-token decode (graphs on)
                std::vector<float> logits_nvfp4_end;
                bool single_ok = false;
                try {
                    auto eng = Engine::open(make_q4_opts(KvFmt::kNvfp4, 0, 0, true));
                    // 1 QSA attention layer: 576 B KV + 64*4 B idx_pool = 832 B/row
                    const bool row_ok = eng->kv_format() == (int) KvFmt::kNvfp4 && eng->row_bytes() == (576 + 256);
                    eng->eval(prompt.data(), (int) prompt.size(), true);
                    // Save snapshot at pos 23 before turn 2
                    std::vector<uint8_t> snap_rows((size_t) 23 * eng->row_bytes());
                    std::vector<uint8_t> snap_state(eng->state_bytes());
                    eng->save_rows(0, 23, snap_rows.data());
                    eng->save_state(snap_state.data());

                    eng->eval(turn2.data(), (int) turn2.size(), true);
                    for (int32_t tok : dec_toks) eng->eval(&tok, 1, true);
                    logits_nvfp4_end.assign(eng->logits(), eng->logits() + eng->n_vocab());
                    bool finite = !logits_nvfp4_end.empty();
                    for (float v : logits_nvfp4_end) finite = finite && std::isfinite(v);

                    // Restore snapshot at pos 23 and replay turn 2 + dec_toks -> exact match!
                    eng->reset();
                    eng->load_rows(snap_rows.data(), 0, 23, 0, 23);
                    eng->load_state(snap_state.data(), 23);
                    eng->eval(turn2.data(), (int) turn2.size(), true);
                    for (int32_t tok : dec_toks) eng->eval(&tok, 1, true);
                    double snap_md = 0.0;
                    for (int v = 0; v < eng->n_vocab(); ++v)
                        snap_md = std::max(snap_md, std::fabs((double) eng->logits()[v] - (double) logits_nvfp4_end[(size_t) v]));
                    single_ok = row_ok && finite && snap_md < 1e-4;
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "  Qwen4 --kv nvfp4 single/snapshot failed: %s\n", e.what());
                }
                expect(single_ok, "NVFP4 KV: Qwen4 E2E (576 B/cell, dense+QSA, multi-turn, CUDA graphs, snapshot restore)");

                // --batch 2 multi-sequence decode with --kv nvfp4
                bool batch_ok = false;
                try {
                    auto eng = Engine::open(make_q4_opts(KvFmt::kNvfp4, 2, 0, false));
                    eng->bind(0);
                    eng->eval(prompt.data(), (int) prompt.size(), true);
                    eng->eval(turn2.data(), (int) turn2.size(), true);
                    eng->bind(1);
                    eng->eval(prompt.data(), (int) prompt.size(), true);
                    eng->eval(turn2.data(), (int) turn2.size(), true);
                    for (int32_t tok : dec_toks) {
                        const int seqs[2] = {0, 1};
                        const int32_t toks[2] = {tok, tok};
                        eng->step(seqs, toks, 2);
                    }
                    double md = 0.0;
                    const float* l0 = eng->logits_of(0);
                    const float* l1 = eng->logits_of(1);
                    for (int v = 0; v < eng->n_vocab(); ++v) {
                        md = std::max(md, std::fabs((double) l0[v] - (double) logits_nvfp4_end[(size_t) v]));
                        md = std::max(md, std::fabs((double) l1[v] - (double) logits_nvfp4_end[(size_t) v]));
                    }
                    batch_ok = eng->sequences() == 3 && std::isfinite(md) && md < 1e-3;
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "  Qwen4 --kv nvfp4 --batch 2 failed: %s\n", e.what());
                }
                expect(batch_ok, "NVFP4 KV: Qwen4 --batch 2 multi-sequence matches single-sequence logits");

                // --kv-resident 24 streaming across ring wraparound (23 + 11 + 3 = 37 > 24)
                bool stream_ok = false;
                try {
                    auto eng = Engine::open(make_q4_opts(KvFmt::kNvfp4, 0, 24, false));
                    eng->eval(prompt.data(), (int) prompt.size(), true);
                    eng->eval(turn2.data(), (int) turn2.size(), true);
                    for (int32_t tok : dec_toks) eng->eval(&tok, 1, true);
                    double md = 0.0;
                    for (int v = 0; v < eng->n_vocab(); ++v)
                        md = std::max(md, std::fabs((double) eng->logits()[v] - (double) logits_nvfp4_end[(size_t) v]));
                    stream_ok = std::isfinite(md) && md < 1e-3;
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "  Qwen4 --kv nvfp4 --kv-resident 24 failed: %s\n", e.what());
                }
                expect(stream_ok, "NVFP4 KV: Qwen4 --kv-resident 24 ring streaming matches resident logits");

                // Default-off (--kv fp16) path remains deterministic and unaffected
                bool fp16_ok = false;
                try {
                    auto e1 = Engine::open(make_q4_opts(KvFmt::kFp16, 0, 0, true));
                    e1->eval(prompt.data(), (int) prompt.size(), true);
                    e1->eval(dec_toks, 1, true);
                    std::vector<float> a(e1->logits(), e1->logits() + e1->n_vocab());
                    auto e2 = Engine::open(make_q4_opts(KvFmt::kFp16, 0, 0, true));
                    e2->eval(prompt.data(), (int) prompt.size(), true);
                    e2->eval(dec_toks, 1, true);
                    std::vector<float> b(e2->logits(), e2->logits() + e2->n_vocab());
                    fp16_ok = (a == b) && !a.empty() && std::isfinite(a[0]);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "  Qwen4 default FP16 check failed: %s\n", e.what());
                }
                expect(fp16_ok, "NVFP4 KV: default-off (--kv fp16) path stays bit-exact deterministic");
            }
        }
    }

    // 9. Poly.12 Qwen4 curated draft vocab + 4-bit (Q4_0) draft head: default-OFF bit-exactness, high-ID remapping,
    //    target-head losslessness, and illegal parameter combination fast-fail checks.
    {
        const fs::path q4_path = tmp.path / "qwen4_synth.gguf";
        write_synthetic_qwen4_draft(q4_path);
        const fs::path vocab_cur = tmp.path / "curated_q4.bin";
        const fs::path vocab_dup = tmp.path / "dup_q4.bin";
        const fs::path vocab_oob = tmp.path / "oob_q4.bin";
        auto write_ids = [](const fs::path& p, const std::vector<int32_t>& ids) {
            std::ofstream f(p, std::ios::binary | std::ios::trunc);
            f.write(reinterpret_cast<const char*>(ids.data()), (std::streamsize) (ids.size() * sizeof(int32_t)));
        };
        // Curated subset includes low IDs (including runner-up 5, excluding global winner 17) + high-ID 411
        std::vector<int32_t> cur_ids = {0, 1, 2, 3, 4, 5, 10, 20, 300, 411, 500, 511};
        write_ids(vocab_cur, cur_ids);
        write_ids(vocab_dup, {0, 5, 411, 5});
        write_ids(vocab_oob, {0, 5, 512});

        auto base_q4_opts = [&]() {
            Options o;
            o.model = q4_path.string();
            o.max_context = 64;
            o.prompt_batch = 32;
            o.graphs = false;
            o.kv_grow = false;
            return o;
        };

        // Ensure clean env for baseline checks
        ScopedEnv e_vf("STRATA_QWEN4_DRAFT_VOCAB_FILE", nullptr);
        ScopedEnv e_q4("STRATA_QWEN4_DRAFT_HEAD_Q4", nullptr);
        ScopedEnv e_h2("STRATA_QWEN4_DRAFT_HEAD2", nullptr);
        ScopedEnv e_dv("STRATA_POLY_DF2_VOCAB", nullptr);

        // Baseline: --no-draft and default-OFF MTP must produce bit-exact identical target eval logits
        std::vector<float> base_logits;
        int32_t base_pick = -1;
        int32_t base_draft = -1;
        {
            Options o = base_q4_opts();
            o.draft = false;
            auto eng = Engine::open(o);
            const int32_t toks[2] = {1, 2};
            eng->eval(toks, 2, true);
            base_logits.assign(eng->logits(), eng->logits() + eng->n_vocab());
            base_pick = most_likely(base_logits.data(), (int) base_logits.size());
        }
        {
            Options o = base_q4_opts();
            expect(o.draft_vocab_file.empty() && !o.draft_head_q4,
                   "poly.12: draft_vocab_file and draft_head_q4 default OFF");
            auto eng = Engine::open(o);
            const int32_t toks[2] = {1, 2};
            eng->eval(toks, 2, true);
            const bool exact = std::memcmp(eng->logits(), base_logits.data(), base_logits.size() * sizeof(float)) == 0;
            float prob = 0.f;
            base_draft = eng->draft(base_pick, 0, &prob);
            expect(exact && base_pick == 17 && base_draft == 17,
                   "poly.12: default-OFF Qwen4 MTP is bit-exact with --no-draft and drafts token 17");
        }

        // Feature 1 only (--draft-vocab-file): target logits 100% bit-exact, MTP drafts high-ID token 411
        {
            Options o = base_q4_opts();
            o.draft_vocab_file = vocab_cur.string();
            auto eng = Engine::open(o);
            const int32_t toks[2] = {1, 2};
            eng->eval(toks, 2, true);
            const bool exact = std::memcmp(eng->logits(), base_logits.data(), base_logits.size() * sizeof(float)) == 0;
            float prob = 0.f;
            const int32_t g = eng->draft(base_pick, 0, &prob);
            expect(exact && g == 411,
                   "poly.12: --draft-vocab-file keeps target logits bit-exact and remaps MTP draft to high-ID 411");
        }

        // Feature 2 only (--draft-head-q4): target logits 100% bit-exact, MTP Q4_0 draft head drafts token 17
        {
            Options o = base_q4_opts();
            o.draft_head_q4 = true;
            auto eng = Engine::open(o);
            const int32_t toks[2] = {1, 2};
            eng->eval(toks, 2, true);
            const bool exact = std::memcmp(eng->logits(), base_logits.data(), base_logits.size() * sizeof(float)) == 0;
            float prob = 0.f;
            const int32_t g = eng->draft(base_pick, 0, &prob);
            expect(exact && g == 17,
                   "poly.12: --draft-head-q4 keeps target logits bit-exact and drafts token 17 via Q4_0 head");
        }

        // Both orthogonal features together (--draft-vocab-file + --draft-head-q4): target bit-exact, drafts 411
        {
            Options o = base_q4_opts();
            o.draft_vocab_file = vocab_cur.string();
            o.draft_head_q4 = true;
            auto eng = Engine::open(o);
            const int32_t toks[2] = {1, 2};
            eng->eval(toks, 2, true);
            const bool exact = std::memcmp(eng->logits(), base_logits.data(), base_logits.size() * sizeof(float)) == 0;
            float prob = 0.f;
            const int32_t g = eng->draft(base_pick, 0, &prob);
            expect(exact && g == 411,
                   "poly.12: --draft-vocab-file + --draft-head-q4 keeps target bit-exact and remaps Q4_0 draft to 411");
        }

        // All three poly.12 Qwen4 features stacked (--kv nvfp4 + --draft-vocab-file + --draft-head-q4 + CUDA graphs)
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
        {
            int dev = 0, major = 0;
            if (cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8) {
                Options o = base_q4_opts();
                o.graphs = true;
                o.kv_format = KvFmt::kNvfp4;
                o.draft_vocab_file = vocab_cur.string();
                o.draft_head_q4 = true;
                auto eng = Engine::open(o);
                const int32_t toks[2] = {1, 2};
                eng->eval(toks, 2, true);
                const int32_t pick = most_likely(eng->logits(), eng->n_vocab());
                float prob = 0.f;
                const int32_t g0 = eng->draft(pick, 0, &prob);
                const int32_t next_tok = pick;
                eng->eval(&next_tok, 1, true);
                const int32_t g1 = eng->draft(most_likely(eng->logits(), eng->n_vocab()), 0, &prob);
                expect(pick == base_pick && g0 == 411 && g1 == 411 && std::isfinite(eng->logits()[pick]),
                       "poly.12: --kv nvfp4 + --draft-vocab-file + --draft-head-q4 + graphs stack cleanly");
            }
        }
#endif

        // Env var activation parity (STRATA_QWEN4_DRAFT_VOCAB_FILE + STRATA_QWEN4_DRAFT_HEAD_Q4=1)
        {
            ScopedEnv sv("STRATA_QWEN4_DRAFT_VOCAB_FILE", vocab_cur.string().c_str());
            ScopedEnv sq("STRATA_QWEN4_DRAFT_HEAD_Q4", "1");
            Options o = base_q4_opts();
            auto eng = Engine::open(o);
            const int32_t toks[2] = {1, 2};
            eng->eval(toks, 2, true);
            const bool exact = std::memcmp(eng->logits(), base_logits.data(), base_logits.size() * sizeof(float)) == 0;
            float prob = 0.f;
            const int32_t g = eng->draft(base_pick, 0, &prob);
            expect(exact && g == 411,
                   "poly.12: STRATA_QWEN4_DRAFT_VOCAB_FILE + STRATA_QWEN4_DRAFT_HEAD_Q4=1 match CLI behavior");
        }

        // --batch-mtp + --draft-vocab-file + --draft-head-q4: multi-slot draft_many remaps both slots to high-ID 411
        // while keeping target step() logits bit-exact with base_logits.
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
        {
            Options o = base_q4_opts();
            o.batch = 2;
            o.batch_mtp = true;
            o.draft_vocab_file = vocab_cur.string();
            o.draft_head_q4 = true;
            auto eng = Engine::open(o);
            expect(eng->steps_guesses(),
                   "qwen4 batch-mtp: steps_guesses() active with --draft-vocab-file + --draft-head-q4");
            const int32_t p1[1] = {1};
            const int32_t p2[1] = {3};
            eng->bind(1);
            eng->eval(p1, 1, false);
            eng->bind(2);
            eng->eval(p2, 1, false);
            eng->bind(0);
            const int seqs[2] = {1, 2};
            const int32_t feed[2] = {2, 2};
            int32_t guesses[2] = {-1, -1};
            eng->draft_many(seqs, feed, 2, guesses);
            eng->step(seqs, feed, 2, guesses);
            const bool exact1 =
                std::memcmp(eng->logits_of(0), base_logits.data(), base_logits.size() * sizeof(float)) == 0;
            const int kept[2] = {2, 1};
            eng->keep_step(kept);
            eng->bind(1);
            const int64_t pos1 = eng->pos();
            eng->bind(2);
            const int64_t pos2 = eng->pos();
            expect(guesses[0] == 411 && guesses[1] == 411 && exact1 && pos1 == 3 && pos2 == 2,
                   "qwen4 batch-mtp: draft_many remaps to 411 and step/keep_step settle positions cleanly");
        }
#endif

        // Fast-fail illegal parameter combinations
        auto expect_reject = [&](const Options& o, const char* substr, const char* label) {
            bool rejected = false;
            try {
                (void) Engine::open(o);
            } catch (const std::exception& e) {
                rejected = std::string(e.what()).find(substr) != std::string::npos;
                if (!rejected) std::fprintf(stderr, "  unexpected error for %s: %s\n", label, e.what());
            }
            expect(rejected, label);
        };
        {
            Options o = base_q4_opts();
            o.draft_vocab_file = vocab_cur.string();
            o.draft_vocab = 128;
            expect_reject(o, "cannot be combined with --draft-vocab",
                          "poly.12: reject --draft-vocab-file + --draft-vocab");
        }
        {
            ScopedEnv sdv("STRATA_POLY_DF2_VOCAB", "128");
            Options o = base_q4_opts();
            o.draft_vocab_file = vocab_cur.string();
            expect_reject(o, "cannot be combined with STRATA_POLY_DF2_VOCAB",
                          "poly.12: reject --draft-vocab-file + STRATA_POLY_DF2_VOCAB");
        }
        {
            ScopedEnv sh2("STRATA_QWEN4_DRAFT_HEAD2", "1");
            Options o1 = base_q4_opts();
            o1.draft_head_q4 = true;
            expect_reject(o1, "cannot be combined with STRATA_QWEN4_DRAFT_HEAD2=1",
                          "poly.12: reject --draft-head-q4 + STRATA_QWEN4_DRAFT_HEAD2=1");
            Options o2 = base_q4_opts();
            o2.draft_vocab_file = vocab_cur.string();
            expect_reject(o2, "cannot be combined with STRATA_QWEN4_DRAFT_HEAD2=1",
                          "poly.12: reject --draft-vocab-file + STRATA_QWEN4_DRAFT_HEAD2=1");
        }
        {
            ScopedEnv sq("STRATA_QWEN4_DRAFT_HEAD_Q4", "2");
            Options o = base_q4_opts();
            expect_reject(o, "expected 0 or 1", "poly.12: reject invalid STRATA_QWEN4_DRAFT_HEAD_Q4=2");
        }
        {
            Options o1 = base_q4_opts();
            o1.draft_vocab_file = (tmp.path / "does_not_exist.bin").string();
            expect_reject(o1, "cannot open draft vocabulary file", "poly.12: reject missing --draft-vocab-file");
            Options o2 = base_q4_opts();
            o2.draft_vocab_file = vocab_dup.string();
            expect_reject(o2, "duplicate token id", "poly.12: reject duplicate IDs in --draft-vocab-file");
            Options o3 = base_q4_opts();
            o3.draft_vocab_file = vocab_oob.string();
            expect_reject(o3, "out-of-range token id", "poly.12: reject out-of-range IDs in --draft-vocab-file");
        }
        {
            Options o1;
            o1.model = gemma_path.string();
            o1.max_context = 64;
            o1.prompt_batch = 32;
            o1.graphs = false;
            o1.kv_grow = false;
            o1.draft_head_q4 = true;
            expect_reject(o1, "supported only for qwen4exp", "poly.12: reject --draft-head-q4 on non-qwen4exp");
            Options o2 = o1;
            o2.draft_head_q4 = false;
            o2.draft_vocab_file = vocab_cur.string();
            expect_reject(o2, "supported only for qwen4exp", "poly.12: reject --draft-vocab-file on non-qwen4exp");
        }
    }

    // ---- #554: copy_rows_2d / copy_rows_2d_staged_1d parity (ROCm/clr#301 VMM-safe 2D row copies) ----
    {
        // 1. Qwen4 idx_pool geometry: r=4, key_b=512, n=1074 rows (>512 KiB VMM piece size from #554 repro)
        constexpr size_t kWidth = 512, kR = 4, kRows = 1074;
        constexpr size_t kHostPitch = kR * kWidth;
        std::vector<uint8_t> h_src(kRows * kHostPitch, 0xCC);
        for (size_t i = 0; i < kRows; ++i) {
            for (size_t b = 0; b < kWidth; ++b) {
                h_src[i * kHostPitch + b] = static_cast<uint8_t>((i * 131 + b * 17 + 5) & 0xFF);
            }
        }
        void* d_contig = nullptr;
        ck(cudaMalloc(&d_contig, kRows * kWidth), "#554 malloc contig");
        try {
            // H2D strided host -> contiguous device via staged 1D with small 64 KiB cap (forces multi-chunk)
            copy_rows_2d_staged_1d(d_contig, kWidth, h_src.data(), kHostPitch, kWidth, kRows,
                                   cudaMemcpyHostToDevice, "#554 staged h2d", /*stage_max=*/65536);
            // D2H contiguous device -> strided host via native copy_rows_2d and staged 1D (multi-chunk)
            std::vector<uint8_t> h_dst_native(kRows * kHostPitch, 0x5A);
            std::vector<uint8_t> h_dst_staged(kRows * kHostPitch, 0x5A);
            copy_rows_2d(h_dst_native.data(), kHostPitch, d_contig, kWidth, kWidth, kRows,
                         cudaMemcpyDeviceToHost, "#554 native d2h");
            copy_rows_2d_staged_1d(h_dst_staged.data(), kHostPitch, d_contig, kWidth, kWidth, kRows,
                                   cudaMemcpyDeviceToHost, "#554 staged d2h", /*stage_max=*/65536);
            bool idx_ok = (h_dst_native == h_dst_staged);
            for (size_t i = 0; idx_ok && i < kRows; ++i) {
                for (size_t b = 0; b < kWidth; ++b) {
                    if (h_dst_staged[i * kHostPitch + b] != h_src[i * kHostPitch + b]) { idx_ok = false; break; }
                }
                for (size_t b = kWidth; idx_ok && b < kHostPitch; ++b) {
                    if (h_dst_staged[i * kHostPitch + b] != 0x5A) { idx_ok = false; break; }
                }
            }
            expect(idx_ok, "#554: idx_pool (1074x512, host stride 2048) staged 1D H2D/D2H matches native 2D & keeps padding");

            // 2. Interleaved device KV geometry (spitch/dpitch > width): never corrupt inter-row bytes on H2D
            constexpr size_t kKvWidth = 256, kKvDevPitch = 768, kKvRows = 300;
            void* d_strided = nullptr;
            ck(cudaMalloc(&d_strided, kKvRows * kKvDevPitch), "#554 malloc strided");
            try {
                std::vector<uint8_t> d_init(kKvRows * kKvDevPitch, 0xA5);
                ck(cudaMemcpy(d_strided, d_init.data(), d_init.size(), cudaMemcpyHostToDevice), "#554 init strided");
                std::vector<uint8_t> h_kv_in(kKvRows * kKvWidth);
                for (size_t i = 0; i < h_kv_in.size(); ++i) h_kv_in[i] = static_cast<uint8_t>((i * 29 + 3) & 0xFF);
                copy_rows_2d_staged_1d(d_strided, kKvDevPitch, h_kv_in.data(), kKvWidth, kKvWidth, kKvRows,
                                       cudaMemcpyHostToDevice, "#554 strided dev h2d", /*stage_max=*/32768);
                // Verify device inter-row bytes remained untouched (0xA5)
                std::vector<uint8_t> d_readback(kKvRows * kKvDevPitch, 0);
                ck(cudaMemcpy(d_readback.data(), d_strided, d_readback.size(), cudaMemcpyDeviceToHost), "#554 readback");
                bool pad_intact = true;
                for (size_t i = 0; pad_intact && i < kKvRows; ++i) {
                    for (size_t b = 0; b < kKvWidth; ++b) {
                        if (d_readback[i * kKvDevPitch + b] != h_kv_in[i * kKvWidth + b]) { pad_intact = false; break; }
                    }
                    for (size_t b = kKvWidth; pad_intact && b < kKvDevPitch; ++b) {
                        if (d_readback[i * kKvDevPitch + b] != 0xA5) { pad_intact = false; break; }
                    }
                }
                expect(pad_intact, "#554: strided-device H2D writes exact rows and leaves interleaved layer bytes untouched");

                // D2H from strided device via staged 1D (multi-chunk) vs native copy_rows_2d
                std::vector<uint8_t> h_kv_out_native(kKvRows * kKvWidth, 0);
                std::vector<uint8_t> h_kv_out_staged(kKvRows * kKvWidth, 0);
                copy_rows_2d(h_kv_out_native.data(), kKvWidth, d_strided, kKvDevPitch, kKvWidth, kKvRows,
                             cudaMemcpyDeviceToHost, "#554 strided dev native d2h");
                copy_rows_2d_staged_1d(h_kv_out_staged.data(), kKvWidth, d_strided, kKvDevPitch, kKvWidth, kKvRows,
                                       cudaMemcpyDeviceToHost, "#554 strided dev staged d2h", /*stage_max=*/32768);
                expect(h_kv_out_staged == h_kv_in && h_kv_out_native == h_kv_in,
                       "#554: strided-device D2H staged 1D matches native 2D and original rows");

                // 3. Zero-row / zero-width no-op edge cases
                copy_rows_2d(nullptr, kHostPitch, nullptr, kWidth, kWidth, 0, cudaMemcpyDeviceToHost, "#554 noop n=0");
                copy_rows_2d_staged_1d(nullptr, kHostPitch, nullptr, kWidth, 0, kRows, cudaMemcpyHostToDevice, "#554 noop w=0");
                expect(true, "#554: copy_rows_2d zero-size edge cases are safe no-ops");
                cudaFree(d_strided);
            } catch (...) {
                cudaFree(d_strided);
                throw;
            }
            cudaFree(d_contig);
        } catch (...) {
            cudaFree(d_contig);
            throw;
        }
    }

    // 10. Issue #496: opt-in --ple-gguf PATH takes Qwen4's PLE n-gram table (per_layer_token_embd.weight) from a
    //     named GGUF (F32 / BF16 / Q8_0), works with --ple-direct and missing shard-2 splits, and fast-fails cleanly.
    {
        constexpr uint32_t kLayers = 2, kEmbd = 256, kVocab = 64, kHc = 4, kHcLr = 64, kHcDim = kHc * kEmbd;
        constexpr uint32_t kExp = 4, kUsed = 2, kFfExp = 64, kFfSh = 64;
        constexpr uint32_t kHead = 4, kKv = 1, kDim = 64, kRot = 64;
        constexpr uint32_t kSDim = 64, kKHeads = 2, kVHeads = 4, kDInner = kVHeads * kSDim;
        constexpr uint32_t kConvDim = 2 * kKHeads * kSDim + kDInner, kConv = 4;
        constexpr uint32_t kPleNgram = 3, kPlePerGram = 2, kPleHeadDim = 64, kPleConvK = 4, kPleRows = 64;

        auto make_ple_vals = [&](float scale, uint32_t seed) {
            std::vector<float> vals((size_t) kPleRows * kPleHeadDim);
            uint32_t s = seed;
            for (float& x : vals) {
                s = s * 1664525u + 1013904223u;
                x = scale * (float) ((int) ((s >> 24) % 41u) - 20);
            }
            return vals;
        };
        const std::vector<float> ple_f32_a = make_ple_vals(0.05f, 7001u);
        const std::vector<float> ple_bf16_b = make_ple_vals(0.12f, 9007u);

        enum class PleInline { kF32A, kBf16B, kQ8C, kNone };
        auto write_q4_ple_model = [&](const fs::path& path, PleInline mode, uint32_t split_count = 1) {
            GgufBuilder m;
            m.add_str("general.architecture", "qwen4exp");
            if (split_count > 1) {
                m.add_u32("split.no", 0u);
                m.add_u32("split.count", split_count);
            }
            m.add_u32("qwen4exp.block_count", kLayers);
            m.add_u32("qwen4exp.embedding_length", kEmbd);
            m.add_u32("qwen4exp.vocab_size", kVocab);
            m.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
            m.add_u32("qwen4exp.expert_count", kExp);
            m.add_u32("qwen4exp.expert_used_count", kUsed);
            m.add_u32("qwen4exp.expert_feed_forward_length", kFfExp);
            m.add_u32("qwen4exp.expert_shared_feed_forward_length", kFfSh);
            m.add_u32("qwen4exp.hyper_connection.count", kHc);
            m.add_u32("qwen4exp.hyper_connection.low_rank", kHcLr);
            m.add_u32("qwen4exp.attention.head_count", kHead);
            m.add_u32("qwen4exp.attention.head_count_kv", kKv);
            m.add_u32("qwen4exp.attention.key_length", kDim);
            m.add_u32("qwen4exp.attention.value_length", kDim);
            m.add_u32("qwen4exp.rope.dimension_count", kRot);
            m.add_f32("qwen4exp.rope.freq_base", 10000000.0f);
            m.add_u32("qwen4exp.ssm.state_size", kSDim);
            m.add_u32("qwen4exp.ssm.group_count", kKHeads);
            m.add_u32("qwen4exp.ssm.time_step_rank", kVHeads);
            m.add_u32("qwen4exp.ssm.inner_size", kDInner);
            m.add_u32("qwen4exp.ssm.conv_kernel", kConv);
            m.add_u32_arr("qwen4exp.attention.recurrent_layers", {1u, 0u});
            m.add_u32_arr("qwen4exp.attention.compress_ratios", {0u, 0u});
            m.add_u32_arr("qwen4exp.ple.layers", {1u});
            m.add_u32("qwen4exp.ple.ngram_size", kPleNgram);
            m.add_u32("qwen4exp.ple.heads_per_ngram", kPlePerGram);
            m.add_u32("qwen4exp.ple.conv_kernel", kPleConvK);
            m.add_u32("qwen4exp.embedding_length_per_layer_input", kPleHeadDim);
            m.add_u32("qwen4exp.ple.eos_token_id", 0u);
            m.add_u32_arr("qwen4exp.ple.layer_multipliers", {131u, 257u, 521u});
            m.add_u32_arr("qwen4exp.ple.head_offsets", {0u, 16u, 32u, 48u});
            m.add_u32_arr("qwen4exp.ple.head_vocab_sizes", {16u, 16u, 16u, 16u});

            uint32_t seed = 300;
            m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab}, ++seed);
            m.add_q8_0_tensor("output.weight", {kEmbd, kVocab}, ++seed);
            m.add_f32_tensor("output_hc_norm.weight", {kHcDim}, 1.0f);
            m.add_q8_0_tensor("output_hc_down.weight", {kHcDim, kHcLr}, ++seed);
            m.add_q8_0_tensor("output_hc_up.weight", {kHcLr, kHcDim}, ++seed);
            if (mode == PleInline::kF32A)
                m.add_f32_tensor_data("per_layer_token_embd.weight", {kPleHeadDim, kPleRows}, ple_f32_a);
            else if (mode == PleInline::kBf16B)
                m.add_bf16_tensor_data("per_layer_token_embd.weight", {kPleHeadDim, kPleRows}, ple_bf16_b);
            else if (mode == PleInline::kQ8C)
                m.add_q8_0_tensor("per_layer_token_embd.weight", {kPleHeadDim, kPleRows}, 12345u);

            for (uint32_t il = 0; il < kLayers; ++il) {
                const std::string p = "blk." + std::to_string(il) + ".";
                m.add_f32_tensor(p + "hc_attn_norm.weight", {kHcDim}, 1.0f);
                m.add_q8_0_tensor(p + "hc_attn_down.weight", {kHcDim, kHcLr}, ++seed);
                m.add_q8_0_tensor(p + "hc_attn_inject.weight", {kHcDim, kHc}, ++seed);
                m.add_q8_0_tensor(p + "hc_attn_up.weight", {kHcLr, kHcDim}, ++seed);
                m.add_f32_tensor(p + "hc_ffn_norm.weight", {kHcDim}, 1.0f);
                m.add_q8_0_tensor(p + "hc_ffn_down.weight", {kHcDim, kHcLr}, ++seed);
                m.add_q8_0_tensor(p + "hc_ffn_inject.weight", {kHcDim, kHc}, ++seed);
                m.add_q8_0_tensor(p + "hc_ffn_up.weight", {kHcLr, kHcDim}, ++seed);
                if (il == 1) {
                    m.add_q8_0_tensor(p + "ple_key.weight", {kEmbd, kHcDim}, ++seed);
                    m.add_q8_0_tensor(p + "ple_value.weight", {kEmbd, kEmbd}, ++seed);
                    m.add_f32_tensor(p + "ple_norm_key.weight", {kHcDim}, 1.0f);
                    m.add_f32_tensor(p + "ple_norm_query.weight", {kHcDim}, 1.0f);
                    m.add_f32_tensor(p + "ple_norm_conv.weight", {kHcDim}, 1.0f);
                    m.add_f32_tensor(p + "ple_conv1d.weight", {kPleConvK, kHcDim}, 0.25f);
                }
                if (il == 0) {
                    m.add_q8_0_tensor(p + "attn_qkv.weight", {kEmbd, kConvDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_gate.weight", {kEmbd, kDInner}, ++seed);
                    m.add_q8_0_tensor(p + "ssm_alpha.weight", {kEmbd, kVHeads}, ++seed);
                    m.add_q8_0_tensor(p + "ssm_beta.weight", {kEmbd, kVHeads}, ++seed);
                    m.add_f32_tensor(p + "ssm_conv1d.weight", {kConv, kConvDim}, 0.1f);
                    m.add_f32_tensor(p + "ssm_dt.bias", {kVHeads}, 0.0f);
                    m.add_f32_tensor(p + "ssm_a", {kVHeads}, -0.5f);
                    m.add_f32_tensor(p + "ssm_norm.weight", {kSDim}, 1.0f);
                    m.add_q8_0_tensor(p + "ssm_out.weight", {kDInner, kEmbd}, ++seed);
                } else {
                    m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, 2 * kHead * kDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kKv * kDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kKv * kDim}, ++seed);
                    m.add_f32_tensor(p + "attn_q_norm.weight", {kDim}, 1.0f);
                    m.add_f32_tensor(p + "attn_k_norm.weight", {kDim}, 1.0f);
                    m.add_q8_0_tensor(p + "attn_output.weight", {kHead * kDim, kEmbd}, ++seed);
                }
                m.add_f32_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExp}, 0.01f);
                m.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {kEmbd}, 0.01f);
                m.add_q8_0_tensor(p + "ffn_gate_shexp.weight", {kEmbd, kFfSh}, ++seed);
                m.add_q8_0_tensor(p + "ffn_up_shexp.weight", {kEmbd, kFfSh}, ++seed);
                m.add_q8_0_tensor(p + "ffn_down_shexp.weight", {kFfSh, kEmbd}, ++seed);
                m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kEmbd, 2 * kFfExp, kExp}, ++seed);
                m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp}, ++seed);
            }
            m.write(path);
        };

        const fs::path m_f32 = tmp.path / "q4_ple_inline_f32.gguf";
        const fs::path m_bf16 = tmp.path / "q4_ple_inline_bf16.gguf";
        const fs::path m_q8 = tmp.path / "q4_ple_inline_q8.gguf";
        const fs::path m_split1 = tmp.path / "q4_ple_split-00001-of-00002.gguf";
        const fs::path m_renamed = tmp.path / "q4_ple_renamed_trunk.gguf";
        write_q4_ple_model(m_f32, PleInline::kF32A);
        write_q4_ple_model(m_bf16, PleInline::kBf16B);
        write_q4_ple_model(m_q8, PleInline::kQ8C);
        write_q4_ple_model(m_split1, PleInline::kNone, 2);
        write_q4_ple_model(m_renamed, PleInline::kNone, 2);

        const fs::path ext_f32 = tmp.path / "ple_ext_f32.gguf";
        const fs::path ext_bf16 = tmp.path / "ple_ext_bf16.gguf";
        const fs::path ext_q8 = tmp.path / "ple_ext_q8.gguf";
        const fs::path ext_empty = tmp.path / "ple_ext_empty.gguf";
        const fs::path ext_bad_dim = tmp.path / "ple_ext_bad_dim.gguf";
        const fs::path ext_short = tmp.path / "ple_ext_short.gguf";
        {
            GgufBuilder g;
            g.add_u32("split.no", 1u);
            g.add_u32("split.count", 2u);
            g.add_f32_tensor_data("per_layer_token_embd.weight", {kPleHeadDim, kPleRows}, ple_f32_a);
            g.write(ext_f32);
        }
        {
            GgufBuilder g;
            g.add_u32("split.no", 1u);
            g.add_u32("split.count", 2u);
            g.add_bf16_tensor_data("per_layer_token_embd.weight", {kPleHeadDim, kPleRows}, ple_bf16_b);
            g.write(ext_bf16);
        }
        {
            GgufBuilder g;
            g.add_u32("split.no", 1u);
            g.add_u32("split.count", 2u);
            g.add_q8_0_tensor("per_layer_token_embd.weight", {kPleHeadDim, kPleRows}, 12345u);
            g.write(ext_q8);
        }
        {
            GgufBuilder g;
            g.add_f32_tensor("unrelated.weight", {64, 4}, 1.0f);
            g.write(ext_empty);
        }
        {
            GgufBuilder g;
            g.add_f32_tensor("per_layer_token_embd.weight", {32, kPleRows}, 0.1f);
            g.write(ext_bad_dim);
        }
        {
            GgufBuilder g;
            g.add_f32_tensor("per_layer_token_embd.weight", {kPleHeadDim, 32}, 0.1f);
            g.write(ext_short);
        }

        const int32_t ple_toks[4] = {3, 7, 11, 19};
        auto run_ple = [&](const fs::path& model, const std::string& ple_gguf, bool ple_direct = false) {
            Options o;
            o.model = model.string();
            o.ple_gguf = ple_gguf;
            o.ple_direct = ple_direct;
            o.max_context = 64;
            o.prompt_batch = 32;
            o.graphs = false;
            o.kv_grow = false;
            auto eng = Engine::open(o);
            eng->eval(ple_toks, 4, true);
            std::vector<float> out(eng->logits(), eng->logits() + eng->n_vocab());
            return out;
        };

        const std::vector<float> ref_f32 = run_ple(m_f32, "");
        const std::vector<float> ref_bf16 = run_ple(m_bf16, "");
        const std::vector<float> ref_q8 = run_ple(m_q8, "");
        bool ref_finite = !ref_f32.empty();
        for (float v : ref_f32) ref_finite = ref_finite && std::isfinite(v);
        expect(ref_finite && ref_f32 != ref_bf16 && ref_f32 != ref_q8,
               "#496: synthetic Qwen4-PLE baseline finite and sensitive to PLE table values");

        // Same F32 table via --ple-gguf (with split.no=1/count=2) is bit-exact with inline default
        expect(run_ple(m_f32, ext_f32.string()) == ref_f32,
               "#496: --ple-gguf F32 override matches inline F32 table bit-exact");
        // BF16 and Q8_0 overrides over an existing embedded F32 table match inline BF16/Q8_0 bit-exact
        expect(run_ple(m_f32, ext_bf16.string()) == ref_bf16,
               "#496: --ple-gguf BF16 override replaces embedded table and matches inline BF16 bit-exact");
        expect(run_ple(m_f32, ext_q8.string()) == ref_q8,
               "#496: --ple-gguf Q8_0 override replaces embedded table and matches inline Q8_0 bit-exact");
        // Missing shard-2 of a 2-shard split + renamed 1-of-2 trunk both load cleanly with --ple-gguf
        expect(run_ple(m_split1, ext_bf16.string()) == ref_bf16,
               "#496: --ple-gguf loads 00001-of-00002 trunk when shard 2 is absent from disk");
        expect(run_ple(m_renamed, ext_q8.string()) == ref_q8,
               "#496: --ple-gguf loads renamed 1-of-2 trunk with standalone Q8_0 table");
#if !defined(STRATA_GPU_METAL)
        // --ple-gguf + --ple-direct matches mmap --ple-gguf bit-exact
        expect(run_ple(m_split1, ext_q8.string(), true) == ref_q8,
               "#496: --ple-gguf + --ple-direct matches mmap Q8_0 table bit-exact");
#endif

        // Fast-fail rejections (missing shard 2 without --ple-gguf, bad --ple-gguf files, non-PLE / non-Qwen4)
        auto expect_ple_reject = [&](const fs::path& model, const std::string& ple_gguf, const char* substr,
                                     const char* label) {
            Options o;
            o.model = model.string();
            o.ple_gguf = ple_gguf;
            o.max_context = 64;
            o.prompt_batch = 32;
            o.graphs = false;
            o.kv_grow = false;
            bool rejected = false;
            try {
                (void) Engine::open(o);
            } catch (const std::exception& e) {
                rejected = std::string(e.what()).find(substr) != std::string::npos;
                if (!rejected) std::fprintf(stderr, "  unexpected error for %s: %s\n", label, e.what());
            }
            expect(rejected, label);
        };
        expect_ple_reject(m_split1, "", "cannot open", "#496: missing shard 2 still fails without --ple-gguf");
        expect_ple_reject(m_f32, (tmp.path / "no_such_ple.gguf").string(), "cannot open",
                          "#496: reject missing --ple-gguf file");
        expect_ple_reject(m_f32, ext_empty.string(), "per_layer_token_embd.weight",
                          "#496: reject --ple-gguf missing per_layer_token_embd.weight");
        expect_ple_reject(m_f32, ext_bad_dim.string(), "per_layer_token_embd.weight",
                          "#496: reject --ple-gguf wrong ple_head_dim");
        expect_ple_reject(m_f32, ext_short.string(), "exceeds per_layer_token_embd rows",
                          "#496: reject --ple-gguf with too few rows");
        expect_ple_reject(tmp.path / "qwen4_synth.gguf", ext_f32.string(), "no PLE n-gram table",
                          "#496: reject --ple-gguf on Qwen4 model without PLE");
        expect_ple_reject(gemma_path, ext_f32.string(), "supported only for qwen4exp",
                          "#496: reject --ple-gguf on non-qwen4exp model");
    }

    // ---- Qwen4 --batch-mtp: full GDN + PLE + QSA + 4-stream MTP multi-slot speculative decoding ----
    {
        constexpr uint32_t kTrunk = 2, kNextn = 1, kAll = kTrunk + kNextn;
        constexpr uint32_t kEmbd = 256, kVocab = 256, kHc = 4, kHcDim = kHc * kEmbd, kHcLr = 256;
        constexpr uint32_t kExp = 4, kUsed = 2, kFfExp = 256, kFfSh = 256;
        constexpr uint32_t kHead = 4, kKv = 1, kDim = 64, kRot = 64;
        constexpr uint32_t kSDim = 128, kKHeads = 1, kVHeads = 2, kDInner = 256, kConv = 4;
        constexpr uint32_t kConvDim = 2 * kKHeads * kSDim + kDInner;
        constexpr uint32_t kIdxHeads = 2, kIdxDim = 128, kIdxTopK = 8;
        constexpr uint32_t kPleNgram = 3, kPlePerGram = 2, kPleConvK = 4, kPleHeadDim = 64, kPleRows = 64;

        const fs::path q4_bmtp_path = tmp.path / "qwen4_full_batch_mtp.gguf";
        {
            GgufBuilder m;
            m.add_str("general.architecture", "qwen4exp");
            m.add_u32("qwen4exp.block_count", kAll);
            m.add_u32("qwen4exp.nextn_predict_layers", kNextn);
            m.add_u32("qwen4exp.embedding_length", kEmbd);
            m.add_u32("qwen4exp.vocab_size", kVocab);
            m.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
            m.add_u32("qwen4exp.expert_count", kExp);
            m.add_u32("qwen4exp.expert_used_count", kUsed);
            m.add_u32("qwen4exp.expert_feed_forward_length", kFfExp);
            m.add_u32("qwen4exp.expert_shared_feed_forward_length", kFfSh);
            m.add_u32("qwen4exp.hyper_connection.count", kHc);
            m.add_u32("qwen4exp.hyper_connection.low_rank", kHcLr);
            m.add_u32("qwen4exp.attention.head_count", kHead);
            m.add_u32("qwen4exp.attention.head_count_kv", kKv);
            m.add_u32("qwen4exp.attention.key_length", kDim);
            m.add_u32("qwen4exp.attention.value_length", kDim);
            m.add_u32("qwen4exp.rope.dimension_count", kRot);
            m.add_f32("qwen4exp.rope.freq_base", 10000000.0f);
            m.add_u32("qwen4exp.ssm.state_size", kSDim);
            m.add_u32("qwen4exp.ssm.group_count", kKHeads);
            m.add_u32("qwen4exp.ssm.time_step_rank", kVHeads);
            m.add_u32("qwen4exp.ssm.inner_size", kDInner);
            m.add_u32("qwen4exp.ssm.conv_kernel", kConv);
            m.add_u32_arr("qwen4exp.attention.recurrent_layers", {1u, 0u, 0u});
            m.add_u32_arr("qwen4exp.attention.compress_ratios", {0u, 4u, 0u});
            m.add_u32("qwen4exp.attention.indexer.head_count", kIdxHeads);
            m.add_u32("qwen4exp.attention.indexer.key_length", kIdxDim);
            m.add_u32("qwen4exp.attention.indexer.top_k", kIdxTopK);
            m.add_u32_arr("qwen4exp.ple.layers", {1u});
            m.add_u32("qwen4exp.ple.ngram_size", kPleNgram);
            m.add_u32("qwen4exp.ple.heads_per_ngram", kPlePerGram);
            m.add_u32("qwen4exp.ple.conv_kernel", kPleConvK);
            m.add_u32("qwen4exp.embedding_length_per_layer_input", kPleHeadDim);
            m.add_u32("qwen4exp.ple.eos_token_id", 0u);
            m.add_u32_arr("qwen4exp.ple.layer_multipliers", {131u, 257u, 521u});
            m.add_u32_arr("qwen4exp.ple.head_offsets", {0u, 16u, 32u, 48u});
            m.add_u32_arr("qwen4exp.ple.head_vocab_sizes", {16u, 16u, 16u, 16u});

            uint32_t seed = 9100;
            m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab}, ++seed);
            m.add_q8_0_tensor("output.weight", {kEmbd, kVocab}, ++seed);
            m.add_f32_tensor("output_hc_norm.weight", {kHcDim}, 1.0f);
            m.add_q8_0_tensor("output_hc_down.weight", {kHcDim, kHcLr}, ++seed);
            m.add_q8_0_tensor("output_hc_up.weight", {kHcLr, kHcDim}, ++seed);
            m.add_q8_0_tensor("per_layer_token_embd.weight", {kPleHeadDim, kPleRows}, ++seed);

            for (uint32_t il = 0; il < kAll; ++il) {
                const std::string p = "blk." + std::to_string(il) + ".";
                m.add_f32_tensor(p + "hc_attn_norm.weight", {kHcDim}, 1.0f);
                m.add_q8_0_tensor(p + "hc_attn_down.weight", {kHcDim, kHcLr}, ++seed);
                m.add_q8_0_tensor(p + "hc_attn_inject.weight", {kHcDim, kHc}, ++seed);
                m.add_q8_0_tensor(p + "hc_attn_up.weight", {kHcLr, kHcDim}, ++seed);
                m.add_f32_tensor(p + "hc_ffn_norm.weight", {kHcDim}, 1.0f);
                m.add_q8_0_tensor(p + "hc_ffn_down.weight", {kHcDim, kHcLr}, ++seed);
                m.add_q8_0_tensor(p + "hc_ffn_inject.weight", {kHcDim, kHc}, ++seed);
                m.add_q8_0_tensor(p + "hc_ffn_up.weight", {kHcLr, kHcDim}, ++seed);
                if (il == 1) {
                    m.add_q8_0_tensor(p + "ple_key.weight", {kEmbd, kHcDim}, ++seed);
                    m.add_q8_0_tensor(p + "ple_value.weight", {kEmbd, kEmbd}, ++seed);
                    m.add_f32_tensor(p + "ple_norm_key.weight", {kHcDim}, 1.0f);
                    m.add_f32_tensor(p + "ple_norm_query.weight", {kHcDim}, 1.0f);
                    m.add_f32_tensor(p + "ple_norm_conv.weight", {kHcDim}, 1.0f);
                    m.add_f32_tensor(p + "ple_conv1d.weight", {kPleConvK, kHcDim}, 0.2f);
                    m.add_q8_0_tensor(p + "indexer.q_proj.weight", {kEmbd, kIdxHeads * kIdxDim}, ++seed);
                    m.add_q8_0_tensor(p + "indexer.k_proj.weight", {kEmbd, kIdxDim}, ++seed);
                    m.add_f32_tensor(p + "indexer.q_norm.weight", {kIdxDim}, 1.0f);
                    m.add_f32_tensor(p + "indexer.k_norm.weight", {kIdxDim}, 1.0f);
                }
                if (il == 0) {
                    m.add_q8_0_tensor(p + "attn_qkv.weight", {kEmbd, kConvDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_gate.weight", {kEmbd, kDInner}, ++seed);
                    m.add_q8_0_tensor(p + "ssm_alpha.weight", {kEmbd, kVHeads}, ++seed);
                    m.add_q8_0_tensor(p + "ssm_beta.weight", {kEmbd, kVHeads}, ++seed);
                    m.add_f32_tensor(p + "ssm_conv1d.weight", {kConv, kConvDim}, 0.15f);
                    m.add_f32_tensor(p + "ssm_dt.bias", {kVHeads}, 0.0f);
                    m.add_f32_tensor(p + "ssm_a", {kVHeads}, -0.4f);
                    m.add_f32_tensor(p + "ssm_norm.weight", {kSDim}, 1.0f);
                    m.add_q8_0_tensor(p + "ssm_out.weight", {kDInner, kEmbd}, ++seed);
                } else {
                    m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, 2 * kHead * kDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kKv * kDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kKv * kDim}, ++seed);
                    m.add_f32_tensor(p + "attn_q_norm.weight", {kDim}, 1.0f);
                    m.add_f32_tensor(p + "attn_k_norm.weight", {kDim}, 1.0f);
                    m.add_q8_0_tensor(p + "attn_output.weight", {kHead * kDim, kEmbd}, ++seed);
                }
                m.add_f32_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExp}, 0.02f);
                m.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {kEmbd}, 0.02f);
                m.add_q8_0_tensor(p + "ffn_gate_shexp.weight", {kEmbd, kFfSh}, ++seed);
                m.add_q8_0_tensor(p + "ffn_up_shexp.weight", {kEmbd, kFfSh}, ++seed);
                m.add_q8_0_tensor(p + "ffn_down_shexp.weight", {kFfSh, kEmbd}, ++seed);
                m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kEmbd, 2 * kFfExp, kExp}, ++seed);
                m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp}, ++seed);
            }
            const std::string mp = "blk." + std::to_string(kTrunk) + ".";
            m.add_q8_0_tensor(mp + "nextn.eh_proj.weight", {2 * kEmbd, kEmbd}, ++seed);
            m.add_f32_tensor(mp + "nextn.enorm.weight", {kEmbd}, 1.0f);
            m.add_f32_tensor(mp + "nextn.hnorm.weight", {kHcDim}, 1.0f);
            m.add_f32_tensor(mp + "nextn.hc_head_norm.weight", {kHcDim}, 1.0f);
            m.add_q8_0_tensor(mp + "nextn.hc_head_down.weight", {kHcDim, kHcLr}, ++seed);
            m.add_q8_0_tensor(mp + "nextn.hc_head_up.weight", {kHcLr, kHcDim}, ++seed);
            m.write(q4_bmtp_path);
        }

        // Gating: default OFF, --no-draft OFF, --batch > 0 + --batch-mtp ON
        {
            Options o;
            o.model = q4_bmtp_path.string();
            o.max_context = 64;
            o.prompt_batch = 32;
            o.graphs = false;
            o.kv_grow = false;
            o.batch = 2;
            auto e_off = Engine::open(o);
            expect(!e_off->steps_guesses(), "qwen4 batch-mtp: steps_guesses() is false when --batch-mtp is off");
            o.batch_mtp = true;
            o.draft = false;
            auto e_nodraft = Engine::open(o);
            expect(!e_nodraft->steps_guesses(), "qwen4 batch-mtp: steps_guesses() is false with --no-draft");
        }

        const std::vector<int32_t> prompt_a = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43};         // 11 > idx_top_k=8
        const std::vector<int32_t> prompt_b = {5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53}; // 13 > idx_top_k=8
        constexpr int kWant = 8;

        for (KvFmt kv_fmt : {KvFmt::kFp16, KvFmt::kQ8_0}) {
            auto solo_run = [&](const std::vector<int32_t>& pr, std::vector<int32_t>& out_toks,
                                std::vector<int32_t>& out_drafts) {
                Options o;
                o.model = q4_bmtp_path.string();
                o.max_context = 64;
                o.prompt_batch = 32;
                o.graphs = false;
                o.kv_grow = false;
                o.kv_format = kv_fmt;
                auto eng = Engine::open(o);
                eng->eval(pr.data(), (int) pr.size(), true);
                out_toks.clear();
                out_drafts.clear();
                int32_t next = most_likely(eng->logits(), eng->n_vocab());
                out_toks.push_back(next);
                for (int i = 1; i < kWant; ++i) {
                    float prob = 0.f;
                    out_drafts.push_back(eng->draft(next, 0, &prob));
                    eng->eval(&next, 1, true);
                    next = most_likely(eng->logits(), eng->n_vocab());
                    out_toks.push_back(next);
                }
            };

            std::vector<int32_t> ref_a, ref_b, draft_a, draft_b;
            solo_run(prompt_a, ref_a, draft_a);
            solo_run(prompt_b, ref_b, draft_b);

            for (bool use_graphs : {false, true}) {
                Options o;
                o.model = q4_bmtp_path.string();
                o.max_context = 64;
                o.prompt_batch = 32;
                o.graphs = use_graphs;
                o.kv_grow = false;
                o.kv_format = kv_fmt;
                o.batch = 2;
                o.batch_mtp = true;
                auto eng = Engine::open(o);
                expect(eng->steps_guesses(), "qwen4 batch-mtp: steps_guesses() active");

                std::vector<int32_t> got_a, got_b;
                eng->bind(0);
                eng->eval(prompt_a.data(), (int) prompt_a.size(), true);
                got_a.push_back(most_likely(eng->logits(), eng->n_vocab()));
                eng->copy_seq(0, 1);

                eng->bind(0);
                eng->reset();
                eng->eval(prompt_b.data(), (int) prompt_b.size(), true);
                got_b.push_back(most_likely(eng->logits(), eng->n_vocab()));
                eng->copy_seq(0, 2);

                int round = 0;
                bool first_draft_exact = false;
                bool post_mixed_draft_exact = false;
                while ((int) got_a.size() < kWant || (int) got_b.size() < kWant) {
                    const int seqs[2] = {1, 2};
                    const int32_t feed[2] = {got_a.back(), got_b.back()};
                    int32_t g[2] = {-1, -1};
                    eng->draft_many(seqs, feed, 2, g);
                    if (round == 0) {
                        first_draft_exact = (g[0] == draft_a[0] && g[1] == draft_b[0]);
                    }
                    // Exercise natural draft_many guesses, forced mixed accept/reject ({2,1}, {1,2}), and {1,1}/{2,2}.
                    if (round == 1) {
                        g[0] = ((int) got_a.size() < kWant) ? ref_a[got_a.size()] : g[0];
                        g[1] = (ref_b[std::min<size_t>(got_b.size(), ref_b.size() - 1)] + 1) % (int32_t) kVocab;
                    } else if (round == 2) {
                        g[0] = (ref_a[std::min<size_t>(got_a.size(), ref_a.size() - 1)] + 1) % (int32_t) kVocab;
                        g[1] = ((int) got_b.size() < kWant) ? ref_b[got_b.size()] : g[1];
                    } else if (round == 3 && (int) got_a.size() - 1 < (int) draft_a.size() &&
                               (int) got_b.size() - 1 < (int) draft_b.size()) {
                        post_mixed_draft_exact =
                            (g[0] == draft_a[got_a.size() - 1] && g[1] == draft_b[got_b.size() - 1]);
                    }
                    if (use_graphs) eng->step_picks();
                    eng->step(seqs, feed, 2, g);
                    int kept[2] = {1, 1};
                    int row = 0;
                    for (int s = 0; s < 2; ++s) {
                        std::vector<int32_t>& got = (s == 0) ? got_a : got_b;
                        const int32_t p0 = eng->picked(row);
                        if ((int) got.size() < kWant) got.push_back(p0);
                        if (g[s] >= 0 && p0 == g[s] && (int) got.size() < kWant) {
                            const int32_t p1 = eng->picked(row + 1);
                            got.push_back(p1);
                            kept[s] = 2;
                        }
                        row += (g[s] >= 0) ? 2 : 1;
                    }
                    eng->keep_step(kept);
                    ++round;
                }
                got_a.resize(kWant);
                got_b.resize(kWant);
                const std::string tag = std::string("qwen4 batch-mtp (") +
                                        (kv_fmt == KvFmt::kQ8_0 ? "q8_0" : "fp16") +
                                        (use_graphs ? ", graphs" : ", eager") + ")";
                expect(first_draft_exact, (tag + ": initial draft_many matches solo draft()").c_str());
                expect(post_mixed_draft_exact,
                       (tag + ": draft_many after mixed accept/reject rollbacks matches solo draft()").c_str());
                expect(got_a == ref_a && got_b == ref_b,
                       (tag + ": both concurrent slots match solo greedy generation bit-for-bit").c_str());
            }
        }
    }

    // 11. PR #557: opt-in --basinkv-qsa (multi-layer QSA trunk selection, blk.40 MTP draft guard,
    //     short-context parity, long-context multi-layer async decode, and conversation-cache save/load roundtrip).
#if !defined(STRATA_GPU_METAL)
    {
        constexpr uint32_t kTrunk = 4, kNextn = 1, kAll = kTrunk + kNextn;
        constexpr uint32_t kEmbd = 256, kVocab = 64, kHc = 4, kHcLr = 64, kHcDim = kHc * kEmbd;
        constexpr uint32_t kExp = 4, kUsed = 2, kFfExp = 64, kFfSh = 64;
        constexpr uint32_t kHead = 8, kKv = 2, kDim = 64, kRot = 64;
        constexpr uint32_t kSDim = 64, kKHeads = 2, kVHeads = 4, kDInner = kVHeads * kSDim;
        constexpr uint32_t kConvDim = 2 * kKHeads * kSDim + kDInner, kConv = 4;
        constexpr uint32_t kIdxHeads = 4, kIdxDim = 64, kIdxTopK = 16;

        const fs::path q4_qsa_path = tmp.path / "qwen4_basinkv_qsa.gguf";
        {
            GgufBuilder m;
            m.add_str("general.architecture", "qwen4exp");
            m.add_u32("qwen4exp.block_count", kAll);
            m.add_u32("qwen4exp.nextn_predict_layers", kNextn);
            m.add_u32("qwen4exp.embedding_length", kEmbd);
            m.add_u32("qwen4exp.vocab_size", kVocab);
            m.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
            m.add_u32("qwen4exp.expert_count", kExp);
            m.add_u32("qwen4exp.expert_used_count", kUsed);
            m.add_u32("qwen4exp.expert_feed_forward_length", kFfExp);
            m.add_u32("qwen4exp.expert_shared_feed_forward_length", kFfSh);
            m.add_u32("qwen4exp.hyper_connection.count", kHc);
            m.add_u32("qwen4exp.hyper_connection.low_rank", kHcLr);
            m.add_u32("qwen4exp.attention.head_count", kHead);
            m.add_u32("qwen4exp.attention.head_count_kv", kKv);
            m.add_u32("qwen4exp.attention.key_length", kDim);
            m.add_u32("qwen4exp.attention.value_length", kDim);
            m.add_u32("qwen4exp.rope.dimension_count", kRot);
            m.add_f32("qwen4exp.rope.freq_base", 10000000.0f);
            m.add_u32("qwen4exp.ssm.state_size", kSDim);
            m.add_u32("qwen4exp.ssm.group_count", kKHeads);
            m.add_u32("qwen4exp.ssm.time_step_rank", kVHeads);
            m.add_u32("qwen4exp.ssm.inner_size", kDInner);
            m.add_u32("qwen4exp.ssm.conv_kernel", kConv);
            // Trunk: GDN, Full+QSA, GDN, Full+QSA; MTP blk.4: Full with compress_ratios[4]=4 (to test P1 #1 guard!)
            m.add_u32_arr("qwen4exp.attention.recurrent_layers", {1u, 0u, 1u, 0u, 0u});
            m.add_u32_arr("qwen4exp.attention.compress_ratios", {0u, 4u, 0u, 4u, 4u});
            m.add_u32("qwen4exp.attention.indexer.head_count", kIdxHeads);
            m.add_u32("qwen4exp.attention.indexer.key_length", kIdxDim);
            m.add_u32("qwen4exp.attention.indexer.top_k", kIdxTopK);

            uint32_t seed = 5570;
            m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab}, ++seed);
            m.add_q8_0_tensor("output.weight", {kEmbd, kVocab}, ++seed);
            m.add_f32_tensor("output_hc_norm.weight", {kHcDim}, 1.0f);
            m.add_q8_0_tensor("output_hc_down.weight", {kHcDim, kHcLr}, ++seed);
            m.add_q8_0_tensor("output_hc_up.weight", {kHcLr, kHcDim}, ++seed);

            for (uint32_t il = 0; il < kAll; ++il) {
                const std::string p = "blk." + std::to_string(il) + ".";
                m.add_f32_tensor(p + "hc_attn_norm.weight", {kHcDim}, 1.0f);
                m.add_q8_0_tensor(p + "hc_attn_down.weight", {kHcDim, kHcLr}, ++seed);
                m.add_q8_0_tensor(p + "hc_attn_inject.weight", {kHcDim, kHc}, ++seed);
                m.add_q8_0_tensor(p + "hc_attn_up.weight", {kHcLr, kHcDim}, ++seed);
                m.add_f32_tensor(p + "hc_ffn_norm.weight", {kHcDim}, 1.0f);
                m.add_q8_0_tensor(p + "hc_ffn_down.weight", {kHcDim, kHcLr}, ++seed);
                m.add_q8_0_tensor(p + "hc_ffn_inject.weight", {kHcDim, kHc}, ++seed);
                m.add_q8_0_tensor(p + "hc_ffn_up.weight", {kHcLr, kHcDim}, ++seed);
                if (il == 0 || il == 2) {
                    m.add_q8_0_tensor(p + "attn_qkv.weight", {kEmbd, kConvDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_gate.weight", {kEmbd, kDInner}, ++seed);
                    m.add_q8_0_tensor(p + "ssm_alpha.weight", {kEmbd, kVHeads}, ++seed);
                    m.add_q8_0_tensor(p + "ssm_beta.weight", {kEmbd, kVHeads}, ++seed);
                    m.add_f32_tensor(p + "ssm_conv1d.weight", {kConv, kConvDim}, 0.1f);
                    m.add_f32_tensor(p + "ssm_dt.bias", {kVHeads}, 0.0f);
                    m.add_f32_tensor(p + "ssm_a", {kVHeads}, -0.5f);
                    m.add_f32_tensor(p + "ssm_norm.weight", {kSDim}, 1.0f);
                    m.add_q8_0_tensor(p + "ssm_out.weight", {kDInner, kEmbd}, ++seed);
                } else {
                    m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, 2 * kHead * kDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kKv * kDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kKv * kDim}, ++seed);
                    m.add_f32_tensor(p + "attn_q_norm.weight", {kDim}, 1.0f);
                    m.add_f32_tensor(p + "attn_k_norm.weight", {kDim}, 1.0f);
                    m.add_q8_0_tensor(p + "attn_output.weight", {kHead * kDim, kEmbd}, ++seed);
                    // Only trunk layers have indexer weights; omitting them on blk.4 proves blk.4 is never loaded
                    // under --basinkv-qsa (P1 #1 guard)!
                    if (il < kTrunk) {
                        m.add_q8_0_tensor(p + "indexer.q_proj.weight", {kEmbd, kIdxHeads * kIdxDim}, ++seed);
                        m.add_q8_0_tensor(p + "indexer.k_proj.weight", {kEmbd, kIdxDim}, ++seed);
                        m.add_f32_tensor(p + "indexer.q_norm.weight", {kIdxDim}, 1.0f);
                        m.add_f32_tensor(p + "indexer.k_norm.weight", {kIdxDim}, 1.0f);
                    }
                }
                m.add_f32_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExp}, 0.01f);
                m.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {kEmbd}, 0.01f);
                m.add_q8_0_tensor(p + "ffn_gate_shexp.weight", {kEmbd, kFfSh}, ++seed);
                m.add_q8_0_tensor(p + "ffn_up_shexp.weight", {kEmbd, kFfSh}, ++seed);
                m.add_q8_0_tensor(p + "ffn_down_shexp.weight", {kFfSh, kEmbd}, ++seed);
                m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kEmbd, 2 * kFfExp, kExp}, ++seed);
                m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp}, ++seed);
            }
            const std::string mp = "blk." + std::to_string(kTrunk) + ".";
            m.add_q8_0_tensor(mp + "nextn.eh_proj.weight", {2 * kEmbd, kEmbd}, ++seed);
            m.add_f32_tensor(mp + "nextn.enorm.weight", {kEmbd}, 1.0f);
            m.add_f32_tensor(mp + "nextn.hnorm.weight", {kHcDim}, 1.0f);
            m.add_f32_tensor(mp + "nextn.hc_head_norm.weight", {kHcDim}, 1.0f);
            m.add_q8_0_tensor(mp + "nextn.hc_head_down.weight", {kHcDim, kHcLr}, ++seed);
            m.add_q8_0_tensor(mp + "nextn.hc_head_up.weight", {kHcLr, kHcDim}, ++seed);
            m.write(q4_qsa_path);
        }

        // 11a. Validation rejects --basinkv-qsa without --basinkv and on non-qwen4exp
        auto expect_qsa_reject = [&](const fs::path& model, bool basinkv, bool qsa, const char* substr,
                                     const char* label) {
            Options o;
            o.model = model.string();
            o.max_context = 512;
            o.prompt_batch = 64;
            o.graphs = false;
            o.kv_grow = false;
            o.draft = false;
            o.basinkv = basinkv;
            o.basinkv_resident = 256;
            o.basinkv_qsa = qsa;
            bool rejected = false;
            try {
                (void) Engine::open(o);
            } catch (const std::exception& e) {
                rejected = std::string(e.what()).find(substr) != std::string::npos;
                if (!rejected) std::fprintf(stderr, "  unexpected error for %s: %s\n", label, e.what());
            }
            expect(rejected, label);
        };
        expect_qsa_reject(q4_qsa_path, false, true, "requires --basinkv",
                          "#557: reject --basinkv-qsa without --basinkv");
        expect_qsa_reject(inkling_path, true, true, "supported only for Qwen4",
                          "#557: reject --basinkv --basinkv-qsa on non-qwen4exp");

        // 11b. Short-context parity (<= 256 resident): default --basinkv vs --basinkv --basinkv-qsa bit-exact
        {
            auto make_opts = [&](bool basinkv, bool qsa, bool draft) {
                Options o;
                o.model = q4_qsa_path.string();
                o.max_context = 512;
                o.prompt_batch = 64;
                o.graphs = false;
                o.kv_grow = false;
                o.draft = draft;
                o.window = draft ? 4 : 1;
                o.basinkv = basinkv;
                o.basinkv_resident = 256;
                o.basinkv_cap = 4;
                o.basinkv_qsa = qsa;
                return o;
            };
            const int32_t short_toks[12] = {1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45};
            auto e_quest = Engine::open(make_opts(true, false, false));
            auto e_qsa = Engine::open(make_opts(true, true, false));
            e_quest->eval(short_toks, 12, true);
            e_qsa->eval(short_toks, 12, true);
            std::vector<float> l_quest(e_quest->logits(), e_quest->logits() + e_quest->n_vocab());
            std::vector<float> l_qsa(e_qsa->logits(), e_qsa->logits() + e_qsa->n_vocab());
            int32_t next_tok = most_likely(l_qsa.data(), (int) l_qsa.size());
            e_quest->eval(&next_tok, 1, true);
            e_qsa->eval(&next_tok, 1, true);
            std::vector<float> l_quest2(e_quest->logits(), e_quest->logits() + e_quest->n_vocab());
            std::vector<float> l_qsa2(e_qsa->logits(), e_qsa->logits() + e_qsa->n_vocab());
            expect(l_quest == l_qsa && l_quest2 == l_qsa2,
                   "#557: short-context --basinkv-qsa matches --basinkv bit-exact");
            expect(e_qsa->row_bytes() == e_quest->row_bytes() + 2 * (size_t) kIdxDim * sizeof(float),
                   "#557: card_row_bytes() adds trunk-only idx_pool (2 trunk QSA slots, excludes blk.4)");

            // 11c. Long-context (> 256 resident) with BOTH --no-draft and --draft (blk.4 guard + MTP draft/verify)
            //      and conversation-cache save_rows/save_state -> reset -> load_rows/load_state roundtrip (P1 #2)
            for (bool with_draft : {false, true}) {
                auto eng = Engine::open(make_opts(true, true, with_draft));
                std::vector<int32_t> prompt(301);
                for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (int32_t) ((i * 7 + 3) % kVocab);
                // Prefill in chunks across resident boundary (256)
                for (size_t off = 0; off < prompt.size(); off += 64) {
                    const int m = (int) std::min<size_t>(64, prompt.size() - off);
                    eng->eval(prompt.data() + off, m, off + (size_t) m == prompt.size());
                }
                bool finite_ok = true;
                for (int v = 0; v < eng->n_vocab(); ++v) finite_ok = finite_ok && std::isfinite(eng->logits()[v]);

                // Save conversation rows + state at unaligned pos = 301 (301 % 4 == 1 tests idx_pool + idx_raw_ring!)
                const size_t rb = eng->row_bytes();
                const size_t sb = eng->state_bytes();
                expect(rb > 0 && sb > 0, with_draft ? "#557: card_row_bytes() > 0 with --draft"
                                                    : "#557: card_row_bytes() > 0 with --no-draft");
                std::vector<uint8_t> saved_rows((size_t) prompt.size() * rb);
                std::vector<uint8_t> saved_state(sb);
                eng->save_rows(0, (int64_t) prompt.size(), saved_rows.data());
                eng->save_state(saved_state.data());

                // Run 20 decode steps across multiple block boundaries (301..320); with --draft also draft & verify!
                std::vector<int32_t> gen_orig;
                int32_t tok = most_likely(eng->logits(), eng->n_vocab());
                for (int step = 0; step < 20; ++step) {
                    gen_orig.push_back(tok);
                    const float* step_logits = nullptr;
                    if (with_draft && eng->drafts()) {
                        float prob = 0.f;
                        const int32_t g = eng->draft(tok, 0, &prob);
                        finite_ok = finite_ok && g >= 0 && g < eng->n_vocab();
                        const int32_t win[2] = {tok, g};
                        eng->window(win, 2);
                        step_logits = eng->logits_of(0);
                        const int32_t t0 = most_likely(step_logits, eng->n_vocab());
                        eng->keep(1);
                        tok = t0;
                    } else {
                        eng->eval(&tok, 1, true);
                        step_logits = eng->logits();
                        tok = most_likely(step_logits, eng->n_vocab());
                    }
                    for (int v = 0; v < eng->n_vocab(); ++v) finite_ok = finite_ok && std::isfinite(step_logits[v]);
                }

                // Reset, restore saved conversation rows + state twice, and verify restored continuation across
                // a QSA idx_block boundary (301..305, exercising restored idx_raw_ring tail + idx_pool) is finite
                // and bit-exact deterministic (zero uninitialized memory, P1 #2).
                auto run_restored = [&]() {
                    eng->reset();
                    eng->load_rows(saved_rows.data(), 0, (int64_t) prompt.size(), 0, (int64_t) prompt.size());
                    eng->load_state(saved_state.data(), (int64_t) prompt.size());
                    int32_t t_cur = gen_orig[0];
                    for (int s = 0; s < 5; ++s) {
                        eng->eval(&t_cur, 1, true);
                        t_cur = most_likely(eng->logits(), eng->n_vocab());
                    }
                    return std::vector<float>(eng->logits(), eng->logits() + eng->n_vocab());
                };
                const std::vector<float> r1 = run_restored();
                const std::vector<float> r2 = run_restored();
                bool restore_ok = !r1.empty() && r1 == r2;
                for (float v : r1) restore_ok = restore_ok && std::isfinite(v);

                expect(finite_ok && restore_ok,
                       with_draft ? "#557: long-context --basinkv-qsa + --draft (blk.40 guard) + save/load roundtrip"
                                  : "#557: long-context --basinkv-qsa + --no-draft + save/load roundtrip");
            }
        }
    }
#endif

    // 12. PR #538: opt-in --stage-next 1 without --stage-ring (pinned-gather & mirror paths, bit-exact parity vs
    //     default OFF, mid-read turn cancellation, staging-shrink OOB guard & invalidation, shrink_host_ram() cleanup).
    {
        constexpr uint32_t kTrunk = 4, kEmbd = 256, kVocab = 64, kHc = 4, kHcLr = 64, kHcDim = kHc * kEmbd;
        constexpr uint32_t kExp = 12, kUsed = 2, kFfExp = 128, kFfSh = 64;
        constexpr uint32_t kHead = 8, kKv = 2, kDim = 64, kRot = 64;
        constexpr uint32_t kSDim = 64, kKHeads = 2, kVHeads = 4, kDInner = kVHeads * kSDim;
        constexpr uint32_t kConvDim = 2 * kKHeads * kSDim + kDInner, kConv = 4;

        const fs::path q4_sn_path = tmp.path / "qwen4_stage_next.gguf";
        {
            GgufBuilder m;
            m.add_str("general.architecture", "qwen4exp");
            m.add_u32("qwen4exp.block_count", kTrunk);
            m.add_u32("qwen4exp.embedding_length", kEmbd);
            m.add_u32("qwen4exp.vocab_size", kVocab);
            m.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
            m.add_u32("qwen4exp.expert_count", kExp);
            m.add_u32("qwen4exp.expert_used_count", kUsed);
            m.add_u32("qwen4exp.expert_feed_forward_length", kFfExp);
            m.add_u32("qwen4exp.expert_shared_feed_forward_length", kFfSh);
            m.add_u32("qwen4exp.hyper_connection.count", kHc);
            m.add_u32("qwen4exp.hyper_connection.low_rank", kHcLr);
            m.add_u32("qwen4exp.attention.head_count", kHead);
            m.add_u32("qwen4exp.attention.head_count_kv", kKv);
            m.add_u32("qwen4exp.attention.key_length", kDim);
            m.add_u32("qwen4exp.attention.value_length", kDim);
            m.add_u32("qwen4exp.rope.dimension_count", kRot);
            m.add_f32("qwen4exp.rope.freq_base", 10000000.0f);
            m.add_u32("qwen4exp.ssm.state_size", kSDim);
            m.add_u32("qwen4exp.ssm.group_count", kKHeads);
            m.add_u32("qwen4exp.ssm.time_step_rank", kVHeads);
            m.add_u32("qwen4exp.ssm.inner_size", kDInner);
            m.add_u32("qwen4exp.ssm.conv_kernel", kConv);
            m.add_u32_arr("qwen4exp.attention.recurrent_layers", {1u, 0u, 1u, 0u});

            uint32_t seed = 5380;
            m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab}, ++seed);
            m.add_q8_0_tensor("output.weight", {kEmbd, kVocab}, ++seed);
            m.add_f32_tensor("output_hc_norm.weight", {kHcDim}, 1.0f);
            m.add_q8_0_tensor("output_hc_down.weight", {kHcDim, kHcLr}, ++seed);
            m.add_q8_0_tensor("output_hc_up.weight", {kHcLr, kHcDim}, ++seed);

            for (uint32_t il = 0; il < kTrunk; ++il) {
                const std::string p = "blk." + std::to_string(il) + ".";
                m.add_f32_tensor(p + "hc_attn_norm.weight", {kHcDim}, 1.0f);
                m.add_q8_0_tensor(p + "hc_attn_down.weight", {kHcDim, kHcLr}, ++seed);
                m.add_q8_0_tensor(p + "hc_attn_inject.weight", {kHcDim, kHc}, ++seed);
                m.add_q8_0_tensor(p + "hc_attn_up.weight", {kHcLr, kHcDim}, ++seed);
                m.add_f32_tensor(p + "hc_ffn_norm.weight", {kHcDim}, 1.0f);
                m.add_q8_0_tensor(p + "hc_ffn_down.weight", {kHcDim, kHcLr}, ++seed);
                m.add_q8_0_tensor(p + "hc_ffn_inject.weight", {kHcDim, kHc}, ++seed);
                m.add_q8_0_tensor(p + "hc_ffn_up.weight", {kHcLr, kHcDim}, ++seed);
                if (il == 0 || il == 2) {
                    m.add_q8_0_tensor(p + "attn_qkv.weight", {kEmbd, kConvDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_gate.weight", {kEmbd, kDInner}, ++seed);
                    m.add_q8_0_tensor(p + "ssm_alpha.weight", {kEmbd, kVHeads}, ++seed);
                    m.add_q8_0_tensor(p + "ssm_beta.weight", {kEmbd, kVHeads}, ++seed);
                    m.add_f32_tensor(p + "ssm_conv1d.weight", {kConv, kConvDim}, 0.1f);
                    m.add_f32_tensor(p + "ssm_dt.bias", {kVHeads}, 0.0f);
                    m.add_f32_tensor(p + "ssm_a", {kVHeads}, -0.5f);
                    m.add_f32_tensor(p + "ssm_norm.weight", {kSDim}, 1.0f);
                    m.add_q8_0_tensor(p + "ssm_out.weight", {kDInner, kEmbd}, ++seed);
                } else {
                    m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, 2 * kHead * kDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kKv * kDim}, ++seed);
                    m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kKv * kDim}, ++seed);
                    m.add_f32_tensor(p + "attn_q_norm.weight", {kDim}, 1.0f);
                    m.add_f32_tensor(p + "attn_k_norm.weight", {kDim}, 1.0f);
                    m.add_q8_0_tensor(p + "attn_output.weight", {kHead * kDim, kEmbd}, ++seed);
                }
                m.add_f32_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExp}, 0.01f);
                m.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {kEmbd}, 0.01f);
                m.add_q8_0_tensor(p + "ffn_gate_shexp.weight", {kEmbd, kFfSh}, ++seed);
                m.add_q8_0_tensor(p + "ffn_up_shexp.weight", {kEmbd, kFfSh}, ++seed);
                m.add_q8_0_tensor(p + "ffn_down_shexp.weight", {kFfSh, kEmbd}, ++seed);
                m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kEmbd, 2 * kFfExp, kExp}, ++seed);
                m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp}, ++seed);
            }
            m.write(q4_sn_path);
        }

        // Hold 0 experts in VRAM cache (while keeping gpu_experts=true so MMQ moe_rows() stages all 12 experts per
        // layer across 3 calls of 32 tokens = 96 tokens).
        ScopedEnv gpu_exps("STRATA_GPU_EXPERTS", "0");
        std::vector<int32_t> prompt(96);
        for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (int32_t) ((i * 5 + 1) % kVocab);

        auto make_opts = [&](bool stage_next) {
            Options o;
            o.model = q4_sn_path.string();
            o.max_context = 512;
            o.prompt_batch = 32;
            o.stage_ahead = 32;
            o.stage_ring = false;
            o.stage_next = stage_next;
            o.graphs = false;
            o.kv_grow = false;
            o.draft = false;
            o.gpu_experts = true;
            return o;
        };

        // 12a. Baseline (--stage-next 0, default OFF): read() populates KV/GDN state without logits, then
        //      eval(&tail_tok, 1, true) computes real non-zero logits over the entire 96-token prompt state.
        const int32_t tail_tok = 7;
        auto read_and_logits = [&](Engine& e) {
            std::vector<float> out;
            if (!e.read(prompt.data(), (int) prompt.size())) return out;
            e.eval(&tail_tok, 1, true);
            out.assign(e.logits(), e.logits() + e.n_vocab());
            return out;
        };
        auto finite_nonzero = [](const std::vector<float>& v) {
            if (v.empty()) return false;
            bool any_nz = false;
            for (float x : v) {
                if (!std::isfinite(x)) return false;
                if (x != 0.f) any_nz = true;
            }
            return any_nz;
        };

        std::vector<float> base_logits;
        {
            ScopedEnv no_mirror("STRATA_POLY_MIRROR", "0");
            auto e = Engine::open(make_opts(false));
            base_logits = read_and_logits(*e);
            expect(finite_nonzero(base_logits), "#538: baseline read() + eval() produces finite non-zero logits");
            expect(StageNextTestAccess::pin_freed(*e), "#538: default OFF allocates zero next_pin_ buffers");
        }

        // 12b. --stage-next 1 without mirror (exercises pinned-gather thread path: next_gather + next_pin_ + next_copy)
        {
            ScopedEnv no_mirror("STRATA_POLY_MIRROR", "0");
            auto e = Engine::open(make_opts(true));
            expect(e->read(prompt.data(), (int) prompt.size()), "#538: non-mirror --stage-next 1 read() succeeds");
            expect(StageNextTestAccess::next_pin_bytes(*e) > 0, "#538: non-mirror path actually allocated & used next_pin_");
            expect(StageNextTestAccess::clean_after_read(*e), "#538: non-mirror read() leaves next_* threads/state clean");
            e->eval(&tail_tok, 1, true);
            std::vector<float> l_dec(e->logits(), e->logits() + e->n_vocab());
            expect(l_dec == base_logits, "#538: non-mirror --stage-next 1 read+decode matches default OFF bit-exact");

            // 12d. P0 #3: mid-read turn cancellation joins next_th_ and drains/clears next_up_il_ cleanly
            e->reset();
            std::function<bool(int, int)> cancel_mid = [](int k, int) { return k < 2; };
            expect(!e->read(prompt.data(), (int) prompt.size(), nullptr, 0, &cancel_mid),
                   "#538: mid-read turn cancellation returns false");
            expect(StageNextTestAccess::clean_after_read(*e),
                   "#538: P0 #3 mid-read cancellation joins next_th_ and clears next_up_il_");
            e->reset();
            const std::vector<float> l_after_cancel = read_and_logits(*e);
            expect(l_after_cancel == base_logits, "#538: post-cancel read+decode matches baseline bit-exact");

            // 12e. P0 #1: staging shrink invalidation (drop_ring_next) + next_copy() defensive OOB bounds guard
            expect(StageNextTestAccess::test_drop_invalidates_gather(*e, 1),
                   "#538: P0 #1 drop_ring_next() joins next_th_ and invalidates next_il_/next_ex_/next_up_il_");
            expect(StageNextTestAccess::test_shrink_oob_guard(*e, 0, 1),
                   "#538: P0 #1 next_copy() refuses OOB DMA after staging shrink and clears state");
            e->reset();
            const std::vector<float> l_after_shrink = read_and_logits(*e);
            expect(l_after_shrink == base_logits, "#538: post-shrink read+decode matches baseline bit-exact");

            // 12f. P1 #5: shrink_host_ram() frees next_pin_[0..1], and subsequent read() re-allocates cleanly
            e->shrink_host_ram();
            expect(StageNextTestAccess::pin_freed(*e), "#538: P1 #5 shrink_host_ram() releases next_pin_[0..1]");
            e->reset();
            const std::vector<float> l_after_realloc = read_and_logits(*e);
            expect(l_after_realloc == base_logits && StageNextTestAccess::next_pin_bytes(*e) > 0,
                   "#538: post-realloc read+decode matches baseline bit-exact");
        }

        // 12c. --stage-next 1 with default mirror (exercises mirror stage(..., up_) path on Linux CUDA)
        {
            ScopedEnv env_sn("STRATA_POLY_STAGE_NEXT", "1");
            auto e = Engine::open(make_opts(false));  // enabled via STRATA_POLY_STAGE_NEXT=1
            expect(e->read(prompt.data(), (int) prompt.size()), "#538: mirror/env --stage-next 1 read() succeeds");
            expect(StageNextTestAccess::clean_after_read(*e), "#538: mirror/env read() leaves next_* state clean");
            e->eval(&tail_tok, 1, true);
            std::vector<float> l_dec(e->logits(), e->logits() + e->n_vocab());
            expect(l_dec == base_logits, "#538: mirror/env --stage-next 1 read+decode matches default OFF bit-exact");
        }

        // 13. Qwen4 opt-in multi-row GPU doorbell + early ring + pool_ wait + defer_rank parity
        {
            ScopedEnv gpu_half("STRATA_GPU_EXPERTS", "20");   // 20/48 experts in VRAM, 28/48 on CPU
            auto make_bell_opts = [&](int ram_mib, int defer_rank, bool graphs) {
                Options o;
                o.model = q4_sn_path.string();
                o.max_context = 512;
                o.prompt_batch = 32;
                o.window = 8;
                o.graphs = graphs;
                o.kv_grow = false;
                o.draft = false;
                o.gpu_experts = true;
                o.ram_experts_mib = ram_mib;
                o.defer_rank = defer_rank;
                return o;
            };
            auto max_abs_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
                if (a.size() != b.size()) return 1e9f;
                float mx = 0.f;
                for (size_t i = 0; i < a.size(); ++i) mx = std::max(mx, std::fabs(a[i] - b[i]));
                return mx;
            };
            auto argmax = [](const std::vector<float>& v) {
                return (int) (std::max_element(v.begin(), v.end()) - v.begin());
            };
            const int32_t seq_toks[12] = {3, 7, 11, 15, 2, 9, 14, 21, 4, 8, 12, 19};

            auto run_suite = [&](Engine& e, std::vector<float>& l1, std::vector<float>& l2, std::vector<float>& l8) {
                e.reset();
                // Single-token decode x3 (warms whole graph + replays)
                for (int i = 0; i < 3; ++i) e.eval(&seq_toks[i], 1, true);
                l1.assign(e.logits(), e.logits() + e.n_vocab());
                // Multi-row window n=2 (MTP size) x2
                e.window(seq_toks + 3, 2);
                l2.assign(e.logits_of(1), e.logits_of(1) + e.n_vocab());
                e.keep(2);
                // Multi-row window n=8 (DFlash2 verify size) x2
                e.window(seq_toks + 4, 8);
                l8.assign(e.logits_of(7), e.logits_of(7) + e.n_vocab());
                e.keep(4);
                e.window(seq_toks + 4, 8);
                std::vector<float> l8b(e.logits_of(7), e.logits_of(7) + e.n_vocab());
                l8.insert(l8.end(), l8b.begin(), l8b.end());
            };

            std::vector<float> ref1, ref2, ref8;
            {
                ScopedEnv e1("STRATA_QWEN4_BELL", "0");
                ScopedEnv e2("STRATA_POLY_BELL_MULTI", "0");
                auto e = Engine::open(make_bell_opts(-1, -1, true));
                run_suite(*e, ref1, ref2, ref8);
                expect(finite_nonzero(ref1) && finite_nonzero(ref2) && finite_nonzero(ref8),
                       "P2-B bell: baseline Qwen4 partial-spill logits are finite non-zero");
            }
            // 13a. STRATA_QWEN4_BELL=1 + STRATA_POLY_BELL_MULTI=1 (whole CUDA graph + early ring)
            {
                ScopedEnv e1("STRATA_QWEN4_BELL", "1");
                ScopedEnv e2("STRATA_POLY_BELL_MULTI", "1");
                auto e = Engine::open(make_bell_opts(-1, -1, true));
                std::vector<float> b1, b2, b8;
                run_suite(*e, b1, b2, b8);
                const float d1 = max_abs_diff(ref1, b1);
                const float d2 = max_abs_diff(ref2, b2);
                const float d8 = max_abs_diff(ref8, b8);
                expect(d1 < 1e-4f && argmax(ref1) == argmax(b1),
                       "P2-B bell: Qwen4 n=1 early-ring doorbell matches baseline");
                expect(d2 < 1e-4f && argmax(ref2) == argmax(b2),
                       "P2-B bell: Qwen4 n=2 multi-row doorbell matches baseline");
                expect(d8 < 1e-4f,
                       "P2-B bell: Qwen4 n=8 multi-row doorbell matches baseline across graph replay");
            }
            // 13b. STRATA_QWEN4_BELL=1 + STRATA_POLY_BELL_MULTI=1 + --ram-experts-mib 1 (soft-mmap on Windows + pool_ fallback)
            {
#ifdef _WIN32
                {
                    ScopedEnv mapped("STRATA_COLD_POOL", nullptr);
                    ScopedEnv e1("STRATA_QWEN4_BELL", "1");
                    ScopedEnv e2("STRATA_POLY_BELL_MULTI", "1");
                    auto soft = Engine::open(make_bell_opts(1, -1, true));
                    expect(StageNextTestAccess::check_soft_budget(*soft),
                           "Windows mapped cold tail trims before hot pages and can trim refaulted pages again");
                    std::vector<float> s1, s2, s8;
                    run_suite(*soft, s1, s2, s8);
                    expect(max_abs_diff(ref1, s1) < 1e-4f && max_abs_diff(ref2, s2) < 1e-4f &&
                               max_abs_diff(ref8, s8) < 1e-4f,
                           "Windows soft-mmap (--ram-experts-mib 1) matches baseline");
                }
#endif
                ScopedEnv pool("STRATA_COLD_POOL", "1");
                ScopedEnv e1("STRATA_QWEN4_BELL", "1");
                ScopedEnv e2("STRATA_POLY_BELL_MULTI", "1");
                auto e = Engine::open(make_bell_opts(1, -1, true));
                const size_t readers = StageNextTestAccess::cold_pool_readers(*e);
                expect(readers >= 2 && readers <= 4, "bounded cold read pool starts two to four readers");
                std::vector<float> p1, p2, p8;
                run_suite(*e, p1, p2, p8);
                expect(max_abs_diff(ref1, p1) < 1e-4f && max_abs_diff(ref2, p2) < 1e-4f &&
                           max_abs_diff(ref8, p8) < 1e-4f,
                       "P2-B bell: Qwen4 doorbell + pool_ (--ram-experts-mib 1) matches baseline");
            }
            // 13c. STRATA_QWEN4_BELL=1 + STRATA_POLY_BELL_MULTI=1 + --ram-experts-mib 1 + --defer-rank 1 vs non-bell defer
            {
                std::vector<float> dref1, dref2, dref8;
                {
                    ScopedEnv e1("STRATA_QWEN4_BELL", "0");
                    ScopedEnv e2("STRATA_POLY_BELL_MULTI", "0");
                    auto e = Engine::open(make_bell_opts(-1, 1, true));
                    run_suite(*e, dref1, dref2, dref8);
                }
                ScopedEnv e1("STRATA_QWEN4_BELL", "1");
                ScopedEnv e2("STRATA_POLY_BELL_MULTI", "1");
                auto e = Engine::open(make_bell_opts(1, 1, true));
                std::vector<float> dp1, dp2, dp8;
                run_suite(*e, dp1, dp2, dp8);
                expect(max_abs_diff(dref1, dp1) < 1e-4f && max_abs_diff(dref2, dp2) < 1e-4f &&
                           max_abs_diff(dref8, dp8) < 1e-4f,
                       "P2-B bell: Qwen4 doorbell + pool_ + --defer-rank 1 matches non-bell defer baseline");
            }
            // 13d. STRATA_QWEN4_BELL=1 + STRATA_POLY_BELL_MULTI=1 + --defer-rank 0 vs non-bell --defer-rank 0
            {
                std::vector<float> d0ref1, d0ref2, d0ref8;
                {
                    ScopedEnv e1("STRATA_QWEN4_BELL", "0");
                    ScopedEnv e2("STRATA_POLY_BELL_MULTI", "0");
                    auto e = Engine::open(make_bell_opts(-1, 0, true));
                    run_suite(*e, d0ref1, d0ref2, d0ref8);
                }
                ScopedEnv e1("STRATA_QWEN4_BELL", "1");
                ScopedEnv e2("STRATA_POLY_BELL_MULTI", "1");
                auto e = Engine::open(make_bell_opts(1, 0, true));
                std::vector<float> d0p1, d0p2, d0p8;
                run_suite(*e, d0p1, d0p2, d0p8);
                expect(max_abs_diff(d0ref1, d0p1) < 1e-4f && max_abs_diff(d0ref2, d0p2) < 1e-4f &&
                           max_abs_diff(d0ref8, d0p8) < 1e-4f &&
                           argmax(d0ref1) == argmax(d0p1) && argmax(d0ref2) == argmax(d0p2) &&
                           argmax(d0ref8) == argmax(d0p8),
                       "P2-B bell: Qwen4 doorbell + pool_ + --defer-rank 0 (gr_inj_def_) matches non-bell defer");
            }
            // 13d. STRATA_POLY_TRIM_STACK=1 + STRATA_POLY_PASS_GRAPHS=2 + STRATA_POLY_ASYNC_RETURN=1
            {
                ScopedEnv e1("STRATA_QWEN4_BELL", "1");
                ScopedEnv e2("STRATA_POLY_BELL_MULTI", "1");
                ScopedEnv e3("STRATA_POLY_TRIM_STACK", "1");
                ScopedEnv e4("STRATA_POLY_PASS_GRAPHS", "2");
                ScopedEnv e5("STRATA_POLY_ASYNC_RETURN", "1");
                auto e = Engine::open(make_bell_opts(-1, -1, true));
                std::vector<float> t1, t2, t8;
                run_suite(*e, t1, t2, t8);
                expect(max_abs_diff(ref1, t1) < 1e-4f && max_abs_diff(ref2, t2) < 1e-4f &&
                           max_abs_diff(ref8, t8) < 1e-4f,
                       "P2-B vram/lru/async: Qwen4 TRIM_STACK + PASS_GRAPHS=2 + ASYNC_RETURN matches baseline");
            }
        }
    }

    // 13. #340: Turing opt-in --prompt-int8 / --no-prompt-int8 unlocked for Gemma 4 and Qwen4 (default OFF),
    //     while --attn-requant / --loop-bf16 stay Inkling 2 only and unsupported archs still reject --prompt-int8.
    {
        const fs::path q4_p = tmp.path / "qwen4.gguf";
        // 13a. Gemma 4 accepts --prompt-int8 (1) and --no-prompt-int8 (0) and matches default (-1) on synthetic prefill+decode
        {
            const auto run_g4 = [&](int pi8) {
                Options o;
                o.model = gemma_path.string();
                o.max_context = 64;
                o.prompt_batch = 16;
                o.prompt_int8 = pi8;
                o.draft = false;
                o.threads = 2;
                o.vram_reserve_mib = 0;
                auto e = Engine::open(o);
                const int32_t toks[4] = {1, 2, 3, 4};
                e->eval(toks, 4, true);
                return std::vector<float>(e->logits(), e->logits() + e->n_vocab());
            };
            const std::vector<float> base = run_g4(-1);
            const std::vector<float> on = run_g4(1);
            const std::vector<float> off = run_g4(0);
            bool finite = !base.empty() && on.size() == base.size() && off.size() == base.size();
            float max_diff = 0.0f;
            for (size_t i = 0; finite && i < base.size(); ++i) {
                finite = std::isfinite(base[i]) && std::isfinite(on[i]) && std::isfinite(off[i]);
                max_diff = std::max(max_diff, std::fabs(base[i] - on[i]));
                max_diff = std::max(max_diff, std::fabs(base[i] - off[i]));
            }
            expect(finite && max_diff < 1e-3f, "#340: Gemma 4 accepts --prompt-int8 / --no-prompt-int8 with parity vs default");
        }
        // 13b. Qwen4 accepts --prompt-int8 (1) and --no-prompt-int8 (0) and matches default (-1)
        {
            const auto run_q4 = [&](int pi8) {
                Options o;
                o.model = q4_p.string();
                o.max_context = 64;
                o.prompt_batch = 16;
                o.prompt_int8 = pi8;
                o.draft = false;
                o.threads = 2;
                o.vram_reserve_mib = 0;
                auto e = Engine::open(o);
                const int32_t toks[4] = {1, 2, 3, 4};
                e->eval(toks, 4, true);
                return std::vector<float>(e->logits(), e->logits() + e->n_vocab());
            };
            const std::vector<float> base = run_q4(-1);
            const std::vector<float> on = run_q4(1);
            const std::vector<float> off = run_q4(0);
            bool finite = !base.empty() && on.size() == base.size() && off.size() == base.size();
            float max_diff = 0.0f;
            for (size_t i = 0; finite && i < base.size(); ++i) {
                finite = std::isfinite(base[i]) && std::isfinite(on[i]) && std::isfinite(off[i]);
                max_diff = std::max(max_diff, std::fabs(base[i] - on[i]));
                max_diff = std::max(max_diff, std::fabs(base[i] - off[i]));
            }
            expect(finite && max_diff < 1e-3f, "#340: Qwen4 accepts --prompt-int8 / --no-prompt-int8 with parity vs default");
        }
        // 13c. --attn-requant and --loop-bf16 stay Inkling 2 only on Gemma 4 and Qwen4
        for (const auto& [label, path] : std::vector<std::pair<const char*, fs::path>>{
                 {"Gemma 4", gemma_path}, {"Qwen4", q4_p}}) {
            Options o;
            o.model = path.string();
            o.max_context = 64;
            o.loop_bf16 = true;
            bool rejected = false;
            try {
                (void) Engine::open(o);
            } catch (const std::exception& e) {
                rejected = std::string(e.what()).find("--loop-bf16") != std::string::npos;
            }
            expect(rejected, (std::string("#340: ") + label + " still rejects --loop-bf16").c_str());
        }
        // 13d. Unsupported arch (qwen35moe) still rejects --prompt-int8
        {
            const fs::path q35_stub = tmp.path / "qwen35-stub.gguf";
            GgufBuilder gb;
            gb.add_str("general.architecture", "qwen35moe");
            gb.write(q35_stub);
            Options o;
            o.model = q35_stub.string();
            o.max_context = 64;
            o.prompt_int8 = 1;
            bool rejected = false;
            try {
                (void) Engine::open(o);
            } catch (const std::exception& e) {
                rejected = std::string(e.what()).find("--prompt-int8") != std::string::npos &&
                           std::string(e.what()).find("qwen35moe") != std::string::npos;
            }
            expect(rejected, "#340: unsupported architecture (qwen35moe) still rejects --prompt-int8");
        }
    }

    // 13. BasinKV multi-sequence (--basinkv --batch > 0): Qwen4, Qwen35 (incl. --batch-mtp), and Inkling 2
    //     parity against single-sequence execution across linear -> sparse steady state & 16-token block boundaries,
    //     with both CUDA Graphs ON and --no-graphs, plus Engine::copy_seq() cloning.
    if (basinkv_gpu_available()) {
        std::vector<int32_t> p_long(268), p_short(45);
        for (size_t i = 0; i < p_long.size(); ++i) p_long[i] = (int32_t) ((i * 7 + 3) % 60);
        for (size_t i = 0; i < p_short.size(); ++i) p_short[i] = (int32_t) ((i * 11 + 5) % 60);
        const int32_t dec_a[18] = {5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 11, 15, 19, 23};
        const int32_t dec_b[18] = {6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 12, 16, 20, 24};

        auto eval_chunks = [](Engine& eng, const std::vector<int32_t>& p, int chunk) {
            for (size_t at = 0; at < p.size(); at += (size_t) chunk) {
                const int m = (int) std::min<size_t>((size_t) chunk, p.size() - at);
                eng.eval(p.data() + at, m, at + (size_t) m == p.size());
            }
        };

        auto verify_arch_batch = [&](const std::string& label, const fs::path& model_file,
                                     const std::string& kv_quant, bool has_mtp_draft,
                                     bool check_batch_mtp, bool basinkv_qsa = false) {
            auto make_opts = [&](int batch, bool graphs, bool batch_mtp = false) {
                Options o;
                o.model = model_file.string();
                o.max_context = 512;
                o.prompt_batch = 64;
                o.threads = 2;
                o.kv_grow = false;
                o.freeze_experts = true;
                o.cpu_share = 0.0f;
                o.basinkv = true;
                o.basinkv_resident = 256;
                o.basinkv_cap = 4;
                o.basinkv_kv_quant = kv_quant;
                o.basinkv_qsa = basinkv_qsa;
                o.batch = batch;
                o.graphs = graphs;
                o.batch_mtp = batch_mtp;
                o.draft = has_mtp_draft;
                o.window = has_mtp_draft ? 2 : 1;
                return o;
            };

            std::vector<float> ref_long, ref_short;
            try {
                auto eng = Engine::open(make_opts(0, false));
                eng->reset();
                eval_chunks(*eng, p_long, 64);
                for (int32_t t : dec_a) eng->eval(&t, 1, true);
                ref_long.assign(eng->logits(), eng->logits() + eng->n_vocab());

                eng->reset();
                eval_chunks(*eng, p_short, 64);
                for (int32_t t : dec_b) eng->eval(&t, 1, true);
                ref_short.assign(eng->logits(), eng->logits() + eng->n_vocab());
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  BasinKV single-seq ref (%s) failed: %s\n", label.c_str(), e.what());
            }
            expect(!ref_long.empty() && !ref_short.empty(),
                   (label + ": BasinKV single-sequence reference runs cleanly").c_str());
            if (ref_long.empty() || ref_short.empty()) return;

            for (bool graphs : {false, true}) {
                bool ok = false;
                try {
                    auto eng = Engine::open(make_opts(2, graphs));
                    if (eng->sequences() == 1) {
                        // Architecture dropped --batch on this backend (e.g. Inkling 2 on HIP): verify clean fallback
                        eval_chunks(*eng, p_long, 64);
                        for (int32_t t : dec_a) eng->eval(&t, 1, true);
                        double md = 0.0;
                        for (int v = 0; v < eng->n_vocab(); ++v)
                            md = std::max(md, std::fabs((double) eng->logits()[v] - (double) ref_long[(size_t) v]));
                        ok = std::isfinite(md) && md < 1e-3;
                    } else {
                        // Seq 1: long context (> 256 sparse steady state), cloned to Seq 0 via copy_seq(1, 0);
                        // Seq 2: short context (<= 256 linear hot slab). All 3 decode concurrently via step().
                        eng->bind(1);
                        eng->reset();
                        eval_chunks(*eng, p_long, 64);
                        eng->copy_seq(1, 0);

                        eng->bind(2);
                        eng->reset();
                        eval_chunks(*eng, p_short, 64);

                        for (int s = 0; s < 18; ++s) {
                            const int seqs[3] = {0, 1, 2};
                            const int32_t toks[3] = {dec_a[s], dec_a[s], dec_b[s]};
                            eng->step(seqs, toks, 3);
                        }
                        double md0 = 0.0, md1 = 0.0, md2 = 0.0;
                        const float* l0 = eng->logits_of(0);
                        const float* l1 = eng->logits_of(1);
                        const float* l2 = eng->logits_of(2);
                        for (int v = 0; v < eng->n_vocab(); ++v) {
                            md0 = std::max(md0, std::fabs((double) l0[v] - (double) ref_long[(size_t) v]));
                            md1 = std::max(md1, std::fabs((double) l1[v] - (double) ref_long[(size_t) v]));
                            md2 = std::max(md2, std::fabs((double) l2[v] - (double) ref_short[(size_t) v]));
                        }
                        ok = eng->sequences() == 3 && std::isfinite(md0) && std::isfinite(md1) && std::isfinite(md2) &&
                             md0 < 1e-3 && md1 < 1e-3 && md2 < 1e-3 && cudaGetLastError() == cudaSuccess;
                        // When an embedded MTP draft block is present, non-MTP step() skips il == n_layer_;
                        // verify copying a step()-decoded sequence back to seq 0 and running save_rows(),
                        // multi-turn eval()/read(), and draft() zero-pads the MTP BasinKV layer seamlessly.
                        if (ok && has_mtp_draft) {
                            eng->bind(0);
                            eng->copy_seq(1, 0);
                            const int64_t pos_after_step = eng->pos();
                            if (eng->row_bytes() > 0 && pos_after_step > 0) {
                                std::vector<uint8_t> parked((size_t) pos_after_step * eng->row_bytes());
                                eng->save_rows(0, pos_after_step, parked.data());
                            }
                            const int32_t turn2[6] = {3, 5, 7, 11, 13, 17};
                            eng->eval(turn2, 6, true);
                            for (int v = 0; v < eng->n_vocab(); ++v) {
                                if (!std::isfinite(eng->logits()[v])) {
                                    ok = false;
                                    break;
                                }
                            }
                            if (eng->drafts()) {
                                float gprob = 0.f;
                                const int32_t gtok = eng->draft(19, 0, &gprob);
                                ok = ok && gtok >= 0 && gtok < eng->n_vocab() && std::isfinite(gprob);
                            }
                            ok = ok && cudaGetLastError() == cudaSuccess;
                        }
                        if (!ok)
                            std::fprintf(stderr, "  BasinKV batch (%s, graphs=%d) diffs: md0=%g md1=%g md2=%g\n",
                                         label.c_str(), (int) graphs, md0, md1, md2);
                    }
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "  BasinKV batch (%s, graphs=%d) failed: %s\n",
                                 label.c_str(), (int) graphs, e.what());
                }
                expect(ok, (label + (graphs ? ": --basinkv --batch 2 + copy_seq (CUDA graphs) matches single-seq"
                                            : ": --basinkv --batch 2 + copy_seq (--no-graphs) matches single-seq"))
                               .c_str());
            }

            if (check_batch_mtp) {
                bool mtp_ok = false;
                try {
                    auto eng = Engine::open(make_opts(2, true, /*batch_mtp=*/true));
                    if (eng->steps_guesses() && eng->sequences() == 3) {
                        eng->bind(1);
                        eng->reset();
                        eval_chunks(*eng, p_long, 64);
                        eng->bind(2);
                        eng->reset();
                        eval_chunks(*eng, p_short, 64);

                        int idx1 = 0, idx2 = 0;
                        while (idx1 < 18 || idx2 < 18) {
                            if (idx1 < 18 && idx2 < 18) {
                                const int seqs[2] = {1, 2};
                                const int32_t feed[2] = {dec_a[idx1], dec_b[idx2]};
                                int32_t guesses[2] = {-1, -1};
                                eng->draft_many(seqs, feed, 2, guesses);
                                // Exercise both accepted (2 tokens when room >= 2 & even step) and rejected (1 token)
                                const bool acc1 = (idx1 + 1 < 18) && ((idx1 % 2) == 0);
                                const bool acc2 = (idx2 + 1 < 18) && ((idx2 % 3) == 0);
                                guesses[0] = (idx1 + 1 < 18) ? (acc1 ? dec_a[idx1 + 1] : ((dec_a[idx1 + 1] + 1) % 60)) : -1;
                                guesses[1] = (idx2 + 1 < 18) ? (acc2 ? dec_b[idx2 + 1] : ((dec_b[idx2 + 1] + 1) % 60)) : -1;
                                eng->step(seqs, feed, 2, guesses);
                                const int kept[2] = {acc1 ? 2 : 1, acc2 ? 2 : 1};
                                eng->keep_step(kept);
                                idx1 += kept[0];
                                idx2 += kept[1];
                            } else if (idx1 < 18) {
                                const int seqs[1] = {1};
                                const int32_t feed[1] = {dec_a[idx1++]};
                                eng->step(seqs, feed, 1);
                            } else {
                                const int seqs[1] = {2};
                                const int32_t feed[1] = {dec_b[idx2++]};
                                eng->step(seqs, feed, 1);
                            }
                        }
                        // Compare final next-token step against single-seq speculative window() + keep() following
                        // the exact same accept/reject schedule (and verify short-context <= resident is also
                        // exact against 1-token-at-a-time single-seq reference).
                        const int32_t fin_tok = 7;
                        auto run_single_spec = [&](const std::vector<int32_t>& prompt,
                                                   const int32_t* dec,
                                                   int mod_accept) {
                            auto ref_e = Engine::open(make_opts(0, false));
                            ref_e->reset();
                            eval_chunks(*ref_e, prompt, 64);
                            int idx = 0;
                            while (idx < 18) {
                                const bool has_g = (idx + 1 < 18);
                                const bool acc = has_g && ((idx % mod_accept) == 0);
                                if (has_g) {
                                    float dummy_p = 0.0f;
                                    (void) ref_e->draft(dec[idx], 0, &dummy_p);
                                    const int32_t w[2] = {
                                        dec[idx],
                                        acc ? dec[idx + 1] : ((dec[idx + 1] + 1) % 60),
                                    };
                                    ref_e->window(w, 2);
                                    const int k = acc ? 2 : 1;
                                    ref_e->keep(k);
                                    idx += k;
                                } else {
                                    ref_e->eval(&dec[idx], 1, true);
                                    ++idx;
                                }
                            }
                            ref_e->eval(&fin_tok, 1, true);
                            return std::vector<float>(ref_e->logits(), ref_e->logits() + ref_e->n_vocab());
                        };
                        std::vector<float> rl2 = run_single_spec(p_long, dec_a, 2);
                        std::vector<float> rs2 = run_single_spec(p_short, dec_b, 3);

                        // Also check short-context against non-speculative 1-token-at-a-time eval
                        auto ref_1tok = Engine::open(make_opts(0, false));
                        ref_1tok->reset();
                        eval_chunks(*ref_1tok, p_short, 64);
                        for (int32_t t : dec_b) ref_1tok->eval(&t, 1, true);
                        ref_1tok->eval(&fin_tok, 1, true);
                        std::vector<float> rs_1tok(ref_1tok->logits(), ref_1tok->logits() + ref_1tok->n_vocab());

                        const int seqs[2] = {1, 2};
                        const int32_t feed[2] = {fin_tok, fin_tok};
                        eng->step(seqs, feed, 2);
                        double md1 = 0.0, md2 = 0.0, md2_1tok = 0.0;
                        for (int v = 0; v < eng->n_vocab(); ++v) {
                            md1 = std::max(md1, std::fabs((double) eng->logits_of(0)[v] - (double) rl2[(size_t) v]));
                            md2 = std::max(md2, std::fabs((double) eng->logits_of(1)[v] - (double) rs2[(size_t) v]));
                            md2_1tok = std::max(md2_1tok, std::fabs((double) eng->logits_of(1)[v] - (double) rs_1tok[(size_t) v]));
                        }
                        mtp_ok = std::isfinite(md1) && std::isfinite(md2) && std::isfinite(md2_1tok) &&
                                 md1 < 1e-3 && md2 < 1e-3 && md2_1tok < 1e-3 &&
                                 cudaGetLastError() == cudaSuccess;
                        if (!mtp_ok)
                            std::fprintf(stderr, "  BasinKV --batch-mtp (%s) diffs: md1=%g md2=%g md2_1tok=%g\n",
                                         label.c_str(), md1, md2, md2_1tok);
                    }
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "  BasinKV --batch-mtp (%s) failed: %s\n", label.c_str(), e.what());
                }
                expect(mtp_ok, (label + ": --basinkv --batch 2 --batch-mtp accept+reject matches single-seq").c_str());
            }
        };

        const fs::path q4_bkv_path = tmp.path / "qwen4_bkv_batch.gguf";
        write_synthetic_qwen4_draft(q4_bkv_path);
        verify_arch_batch("Qwen4", q4_bkv_path, "wht_int4", true, false);
#if !defined(STRATA_GPU_METAL)
        verify_arch_batch("Qwen4-QSA", tmp.path / "qwen4_basinkv_qsa.gguf", "wht_int4", true, false, true);
#endif

        const fs::path q35_bkv_path = tmp.path / "qwen35_bkv_batch.gguf";
        write_synthetic_qwen35_draft(q35_bkv_path);
        verify_arch_batch("Qwen35", q35_bkv_path, "int8", true, true);

        verify_arch_batch("Inkling2", inkling_path, "wht_int4", false, false);

        // 13b. Qwen4 s_dim=128 fused GDN multi-seq (q4_gdn_decode_fused_seqs), multi-token BasinKV window(2..4)
        //      CUDA Graph capture across resident_tokens & block boundaries, and multi-chunk differential UVA reseed.
        const fs::path q4_s128_path = tmp.path / "qwen4_s128.gguf";
        write_synthetic_qwen4_s128(q4_s128_path);
        verify_arch_batch("Qwen4-s128", q4_s128_path, "wht_int4", false, false);

        // 11a. BasinKV multi-token window(2..4) + keep(1..4) CUDA Graphs ON vs --no-graphs parity across
        //      short-context (<= 256), crossing resident_tokens (254 -> 258), and long-context (> 256) block edges.
        {
            auto run_bkv_windows = [&](bool graphs) {
                Options o;
                o.model = q4_s128_path.string();
                o.max_context = 512;
                o.prompt_batch = 64;
                o.threads = 2;
                o.kv_grow = false;
                o.freeze_experts = true;
                o.cpu_share = 0.0f;
                o.basinkv = true;
                o.basinkv_resident = 256;
                o.basinkv_cap = 4;
                o.basinkv_kv_quant = "wht_int4";
                o.window = 4;
                o.graphs = graphs;
                auto eng = Engine::open(o);
                eng->reset();
                // Multi-chunk prefill to pos=250 (short-context), then window(4) + keep(2), window(4) crossing 256!
                std::vector<int32_t> pre(250);
                for (size_t i = 0; i < pre.size(); ++i) pre[i] = (int32_t) ((i * 5 + 1) % 60);
                eval_chunks(*eng, pre, 50);
                const int32_t w_short[4] = {11, 12, 13, 14};
                eng->window(w_short, 4);   // records short-context window(4) graph (250..253 <= 256)
                eng->keep(2);              // pos=252, short-context UVA truncate
                eng->window(w_short, 4);   // replays short-context window(4) graph (252..255 <= 256)
                eng->keep(2);              // pos=254
                const int32_t w_cross[4] = {21, 22, 23, 24};
                eng->window(w_cross, 4);   // crosses resident_tokens (254..257 > 256 -> head_key=30)
                eng->keep(3);              // pos=257 (long-context)
                // Incremental multi-chunk prefill in long context (exercises differential UVA rebuild_hot_slab_for_len)
                std::vector<int32_t> inc(62);
                for (size_t i = 0; i < inc.size(); ++i) inc[i] = (int32_t) ((i * 9 + 7) % 60);
                eval_chunks(*eng, inc, 31);   // pos=319 (1 token before 16-tok block boundary 320)
                for (int step = 0; step < 5; ++step) {
                    const int32_t w_long[4] = {
                        (int32_t) ((step * 3 + 5) % 60),
                        (int32_t) ((step * 3 + 6) % 60),
                        (int32_t) ((step * 3 + 7) % 60),
                        (int32_t) ((step * 3 + 8) % 60),
                    };
                    const int wn = (step % 2 == 0) ? 4 : 3;
                    eng->window(w_long, wn);
                    eng->keep((step % 3) + 1);
                }
                const int32_t fin = 42;
                eng->eval(&fin, 1, true);
                return std::vector<float>(eng->logits(), eng->logits() + eng->n_vocab());
            };
            bool win_ok = false;
            try {
                const std::vector<float> ref_ng = run_bkv_windows(false);
                const std::vector<float> got_gr = run_bkv_windows(true);
                double md = 0.0;
                for (size_t v = 0; v < ref_ng.size(); ++v)
                    md = std::max(md, std::fabs((double) got_gr[v] - (double) ref_ng[v]));
                win_ok = !ref_ng.empty() && std::isfinite(md) && md < 1e-4 && cudaGetLastError() == cudaSuccess;
                if (!win_ok) std::fprintf(stderr, "  Qwen4-s128 BasinKV window(3..4) graph diff: md=%g\n", md);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  Qwen4-s128 BasinKV window(3..4) graph test failed: %s\n", e.what());
            }
            expect(win_ok, "Qwen4-s128: BasinKV multi-token window(3..4) + keep() CUDA Graphs matches --no-graphs");
        }

        // 11b. Partial-VRAM (!all_cached) Qwen4-s128: short-prefill stage_ring (n=48 < stage_ahead, cpu_share=0 & 0.25),
        //      interleaved eval(48)->step(2)->eval(48)->end_read() prompt-buffer retention, and R=2 halved step() parity.
        {
            std::vector<int32_t> p96(96);
            for (size_t i = 0; i < p96.size(); ++i) p96[i] = (int32_t) ((i * 13 + 3) % 60);

            auto run_offload_ref = [&]() {
                Options o;
                o.model = q4_s128_path.string();
                o.max_context = 256;
                o.prompt_batch = 64;
                o.threads = 2;
                o.gpu_experts = false;
                o.stage_ring = false;
                o.cpu_share = 0.0f;
                o.basinkv = true;
                o.basinkv_resident = 256;
                o.basinkv_cap = 4;
                o.graphs = false;
                auto eng = Engine::open(o);
                eng->reset();
                eng->eval(p96.data(), 48, false);
                eng->eval(p96.data() + 48, 48, true);
                eng->end_read();
                for (int s = 0; s < 10; ++s) eng->eval(&dec_a[s], 1, true);
                return std::vector<float>(eng->logits(), eng->logits() + eng->n_vocab());
            };
            std::vector<float> ref_off;
            try {
                ref_off = run_offload_ref();
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  Qwen4-s128 offload ref failed: %s\n", e.what());
            }

            for (const char* hmode : {"0", "1", ""}) {
                ScopedEnv env_h("STRATA_POLY_STEP_HALVES", hmode[0] ? hmode : nullptr);
                bool off_ok = false;
                try {
                    Options o;
                    o.model = q4_s128_path.string();
                    o.max_context = 256;
                    o.prompt_batch = 64;
                    o.threads = 2;
                    o.gpu_experts = false;
                    o.stage_ring = true;
                    o.cpu_share = (hmode[0] == '0') ? 0.25f : 0.0f;
                    o.basinkv = true;
                    o.basinkv_resident = 256;
                    o.basinkv_cap = 4;
                    o.batch = 2;
                    o.graphs = true;
                    auto eng = Engine::open(o);
                    if (eng->sequences() == 3 && !ref_off.empty()) {
                        // Seq 1 & Seq 2 prefill 96 tokens via 48-tok stage_ring chunks; Seq 0 interleaves BYIELD-style
                        // 48-tok piece -> R=2 step() on {1, 2} -> second 48-tok piece -> end_read().
                        eng->bind(1);
                        eng->reset();
                        eng->eval(p96.data(), 48, false);
                        eng->eval(p96.data() + 48, 48, true);
                        eng->end_read();
                        eng->copy_seq(1, 2);

                        eng->bind(0);
                        eng->reset();
                        eng->eval(p96.data(), 48, false);
                        for (int s = 0; s < 5; ++s) {
                            const int seqs[2] = {1, 2};
                            const int32_t toks[2] = {dec_a[s], dec_a[s]};
                            eng->step(seqs, toks, 2);
                        }
                        eng->bind(0);
                        eng->eval(p96.data() + 48, 48, true);
                        eng->end_read();
                        for (int s = 5; s < 10; ++s) {
                            const int seqs[2] = {1, 2};
                            const int32_t toks[2] = {dec_a[s], dec_a[s]};
                            eng->step(seqs, toks, 2);
                        }
                        double md1 = 0.0, md2 = 0.0;
                        for (int v = 0; v < eng->n_vocab(); ++v) {
                            md1 = std::max(md1, std::fabs((double) eng->logits_of(0)[v] - (double) ref_off[(size_t) v]));
                            md2 = std::max(md2, std::fabs((double) eng->logits_of(1)[v] - (double) ref_off[(size_t) v]));
                        }
                        off_ok = std::isfinite(md1) && std::isfinite(md2) && md1 < 1e-3 && md2 < 1e-3 &&
                                 cudaGetLastError() == cudaSuccess;
                        if (!off_ok)
                            std::fprintf(stderr, "  Qwen4-s128 offload (halves=%s) diffs: md1=%g md2=%g\n",
                                         hmode[0] ? hmode : "auto", md1, md2);
                    }
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "  Qwen4-s128 offload (halves=%s) failed: %s\n",
                                 hmode[0] ? hmode : "auto", e.what());
                }
                expect(off_ok, (std::string("Qwen4-s128 offload stage_ring + BYIELD + R=2 step (halves=") +
                                (hmode[0] ? hmode : "auto") + ") matches single-seq")
                                   .c_str());
            }
        }
    }

    // 13. Inkling 2 (GSQ-IQ3_S + IQ4_NL) partial-VRAM multi-row doorbell, whole-step graph replay,
    //     deferred multi-row f_conv isolation, default pool+doorbell, and right-sized VMM prompt lending.
    {
        const fs::path ink_iq3s_path = tmp.path / "inkling2_nonzero_iq3s.gguf";
        write_synthetic_inkling2_nonzero_iq3s(ink_iq3s_path);

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
        const std::vector<int32_t> prompt_a = {3, 7, 11, 15, 19, 23, 27};
        const std::vector<int32_t> prompt_b = {2, 5, 9, 14, 18, 21, 25, 29, 33, 37, 41};
        const int32_t dec_a[6] = {4, 12, 20, 28, 36, 44};
        const int32_t dec_b[6] = {6, 13, 22, 31, 39, 47};
        // 13a. Partial-VRAM (10/24 experts cached in VRAM, 14 on CPU) --batch 2 step() doorbell + whole-step graph
        //      parity against single-sequence eval(1).
        {
            ScopedEnv cap_env("STRATA_GPU_EXPERTS", "10");
            bool ok = false;
            try {
                auto make_o = [&](int batch) {
                    Options o;
                    o.model = ink_iq3s_path.string();
                    o.max_context = 256;
                    o.prompt_batch = 64;
                    o.graphs = true;
                    o.kv_grow = false;
                    o.freeze_experts = true;
                    o.cpu_share = 0;
                    o.threads = 4;
                    o.batch = batch;
                    o.kv_format = default_kv;
                    return o;
                };

                auto run_solo = [&](const std::vector<int32_t>& pr, const int32_t* dec) {
                    auto ref = Engine::open(make_o(0));
                    ref->reset();
                    ref->eval(pr.data(), (int) pr.size(), false);
                    std::vector<std::vector<float>> outs;
                    for (int s = 0; s < 6; ++s) {
                        ref->eval(&dec[s], 1, true);
                        outs.emplace_back(ref->logits(), ref->logits() + ref->n_vocab());
                    }
                    return outs;
                };

                const auto ref_a = run_solo(prompt_a, dec_a);
                const auto ref_b = run_solo(prompt_b, dec_b);

                auto bat = Engine::open(make_o(2));
                bat->bind(1);
                bat->reset();
                bat->eval(prompt_a.data(), (int) prompt_a.size(), false);
                bat->bind(2);
                bat->reset();
                bat->eval(prompt_b.data(), (int) prompt_b.size(), false);

                double max_diff_a = 0.0, max_diff_b = 0.0;
                double max_abs_val = 0.0;
                const int seqs[2] = {1, 2};
                for (int s = 0; s < 6; ++s) {
                    const int32_t feed[2] = {dec_a[s], dec_b[s]};
                    bat->step(seqs, feed, 2);
                    for (int v = 0; v < bat->n_vocab(); ++v) {
                        const double la = bat->logits_of(0)[v];
                        const double lb = bat->logits_of(1)[v];
                        max_abs_val = std::max({max_abs_val, std::fabs(la), std::fabs(lb)});
                        max_diff_a = std::max(max_diff_a, std::fabs(la - (double) ref_a[(size_t) s][(size_t) v]));
                        max_diff_b = std::max(max_diff_b, std::fabs(lb - (double) ref_b[(size_t) s][(size_t) v]));
                    }
                }
                const Stats st = bat->stats();
                ok = std::isfinite(max_diff_a) && std::isfinite(max_diff_b) && max_abs_val > 1e-4 &&
                     max_diff_a <= 1e-5 && max_diff_b <= 1e-5 && st.cpu_experts > 0 && st.gpu_experts > 0 &&
                     cudaGetLastError() == cudaSuccess;
                if (!ok) {
                    std::fprintf(stderr,
                                 "  Inkling2 partial-VRAM batch-2 doorbell failed: diff_a=%g diff_b=%g max_val=%g "
                                 "cpu_exp=%lld gpu_exp=%lld\n",
                                 max_diff_a, max_diff_b, max_abs_val, (long long) st.cpu_experts,
                                 (long long) st.gpu_experts);
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  Inkling2 partial-VRAM batch-2 doorbell threw: %s\n", e.what());
            }
            expect(ok, "Inkling 2 (IQ3_S/IQ4_NL) partial-VRAM --batch 2 doorbell + whole-step graph matches solo eval");
        }

        // 13b. Partial-VRAM --batch 2 with --defer-rank 2 (bell_add_ink_defer_rows + whole-step graph):
        //      matches host-routed moe_defer (STRATA_POLY_BELL=0, --no-graphs) and is invariant under {1, 2} <-> {2, 1}
        //      sequence row permutation (no cross-sequence past_f state contamination).
        {
            ScopedEnv cap_env("STRATA_GPU_EXPERTS", "10");
            bool ok = false;
            try {
                auto make_def_o = [&](bool graphs) {
                    Options o;
                    o.model = ink_iq3s_path.string();
                    o.max_context = 256;
                    o.prompt_batch = 64;
                    o.graphs = graphs;
                    o.kv_grow = false;
                    o.freeze_experts = true;
                    o.cpu_share = 0;
                    o.threads = 4;
                    o.defer_rank = 2;
                    o.batch = 2;
                    o.kv_format = default_kv;
                    return o;
                };

                std::vector<float> host_a, host_b;
                {
                    ScopedEnv bell_off("STRATA_POLY_BELL", "0");
                    auto ref = Engine::open(make_def_o(false));
                    ref->bind(1);
                    ref->reset();
                    ref->eval(prompt_a.data(), (int) prompt_a.size(), false);
                    ref->bind(2);
                    ref->reset();
                    ref->eval(prompt_b.data(), (int) prompt_b.size(), false);
                    const int seqs[2] = {1, 2};
                    for (int s = 0; s < 6; ++s) {
                        const int32_t feed[2] = {dec_a[s], dec_b[s]};
                        ref->step(seqs, feed, 2);
                    }
                    host_a.assign(ref->logits_of(0), ref->logits_of(0) + ref->n_vocab());
                    host_b.assign(ref->logits_of(1), ref->logits_of(1) + ref->n_vocab());
                }

                auto bat = Engine::open(make_def_o(true));
                bat->bind(1);
                bat->reset();
                bat->eval(prompt_a.data(), (int) prompt_a.size(), false);
                bat->bind(2);
                bat->reset();
                bat->eval(prompt_b.data(), (int) prompt_b.size(), false);
                const int seqs12[2] = {1, 2};
                for (int s = 0; s < 6; ++s) {
                    const int32_t feed[2] = {dec_a[s], dec_b[s]};
                    bat->step(seqs12, feed, 2);
                }

                auto bat_rev = Engine::open(make_def_o(true));
                bat_rev->bind(1);
                bat_rev->reset();
                bat_rev->eval(prompt_a.data(), (int) prompt_a.size(), false);
                bat_rev->bind(2);
                bat_rev->reset();
                bat_rev->eval(prompt_b.data(), (int) prompt_b.size(), false);
                const int seqs21[2] = {2, 1};
                for (int s = 0; s < 6; ++s) {
                    const int32_t feed[2] = {dec_b[s], dec_a[s]};
                    bat_rev->step(seqs21, feed, 2);
                }

                double max_diff_host_a = 0.0, max_diff_host_b = 0.0;
                double max_diff_perm_a = 0.0, max_diff_perm_b = 0.0;
                for (int v = 0; v < bat->n_vocab(); ++v) {
                    max_diff_host_a = std::max(max_diff_host_a,
                                               std::fabs((double) bat->logits_of(0)[v] - (double) host_a[(size_t) v]));
                    max_diff_host_b = std::max(max_diff_host_b,
                                               std::fabs((double) bat->logits_of(1)[v] - (double) host_b[(size_t) v]));
                    max_diff_perm_a = std::max(max_diff_perm_a,
                                               std::fabs((double) bat->logits_of(0)[v] - (double) bat_rev->logits_of(1)[v]));
                    max_diff_perm_b = std::max(max_diff_perm_b,
                                               std::fabs((double) bat->logits_of(1)[v] - (double) bat_rev->logits_of(0)[v]));
                }
                const Stats st = bat->stats();
                ok = std::isfinite(max_diff_host_a) && std::isfinite(max_diff_host_b) &&
                     std::isfinite(max_diff_perm_a) && std::isfinite(max_diff_perm_b) &&
                     max_diff_host_a <= 1e-5 && max_diff_host_b <= 1e-5 &&
                     max_diff_perm_a <= 1e-5 && max_diff_perm_b <= 1e-5 &&
                     st.deferred_experts > 0 && cudaGetLastError() == cudaSuccess;
                if (!ok) {
                    std::fprintf(stderr,
                                 "  Inkling2 batch-2 bell_add_ink_defer_rows failed: host=(%g,%g) perm=(%g,%g) def_exp=%lld\n",
                                 max_diff_host_a, max_diff_host_b, max_diff_perm_a, max_diff_perm_b,
                                 (long long) st.deferred_experts);
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  Inkling2 batch-2 bell_add_ink_defer_rows threw: %s\n", e.what());
            }
            expect(ok, "Inkling 2 partial-VRAM --batch 2 --defer-rank 2 bell_add_ink_defer_rows matches host moe_defer & row-perm");
        }

        // 13c. Bounded RAM cold pool (--ram-experts-mib 16) + --batch 2 doorbell parity by default (and STRATA_POLY_BELL=nopool escape hatch).
        {
            ScopedEnv cap_env("STRATA_GPU_EXPERTS", "8");
            bool ok = false;
            try {
                Options o;
                o.model = ink_iq3s_path.string();
                o.max_context = 128;
                o.prompt_batch = 64;
                o.graphs = true;
                o.kv_grow = false;
                o.freeze_experts = true;
                o.cpu_share = 0;
                o.ram_experts_mib = 16;
                o.threads = 4;
                o.batch = 2;
                o.kv_format = default_kv;

                Options ref_o = o;
                ref_o.batch = 0;
                ref_o.ram_experts_mib = -1;

                auto ref_a_eng = Engine::open(ref_o);
                ref_a_eng->eval(prompt_a.data(), (int) prompt_a.size(), false);
                for (int s = 0; s < 4; ++s) ref_a_eng->eval(&dec_a[s], 1, true);
                const std::vector<float> ref_a(ref_a_eng->logits(), ref_a_eng->logits() + ref_a_eng->n_vocab());

                // Default (no STRATA_POLY_BELL env): pool_ uses doorbell automatically on bare-metal (!pool_uncached_).
                auto bat = Engine::open(o);
                bat->bind(1);
                bat->eval(prompt_a.data(), (int) prompt_a.size(), false);
                bat->bind(2);
                bat->eval(prompt_b.data(), (int) prompt_b.size(), false);
                const int seqs[2] = {1, 2};
                for (int s = 0; s < 4; ++s) {
                    const int32_t feed[2] = {dec_a[s], dec_b[s]};
                    bat->step(seqs, feed, 2);
                }
                double max_diff_def = 0.0;
                for (int v = 0; v < bat->n_vocab(); ++v)
                    max_diff_def = std::max(max_diff_def,
                                            std::fabs((double) bat->logits_of(0)[v] - (double) ref_a[(size_t) v]));

                // Escape hatch STRATA_POLY_BELL=nopool: host-routed pool_ fallback also agrees within 1e-5.
                double max_diff_nopool = 0.0;
                bool nopool_cpu_ok = false;
                {
                    ScopedEnv nopool_env("STRATA_POLY_BELL", "nopool");
                    auto bat_np = Engine::open(o);
                    bat_np->bind(1);
                    bat_np->eval(prompt_a.data(), (int) prompt_a.size(), false);
                    bat_np->bind(2);
                    bat_np->eval(prompt_b.data(), (int) prompt_b.size(), false);
                    for (int s = 0; s < 4; ++s) {
                        const int32_t feed[2] = {dec_a[s], dec_b[s]};
                        bat_np->step(seqs, feed, 2);
                    }
                    for (int v = 0; v < bat_np->n_vocab(); ++v)
                        max_diff_nopool = std::max(max_diff_nopool,
                                                   std::fabs((double) bat_np->logits_of(0)[v] - (double) ref_a[(size_t) v]));
                    nopool_cpu_ok = bat_np->stats().cpu_experts > 0;
                }

                ok = std::isfinite(max_diff_def) && max_diff_def <= 1e-5 &&
                     std::isfinite(max_diff_nopool) && max_diff_nopool <= 1e-5 &&
                     bat->stats().cpu_experts > 0 && nopool_cpu_ok && cudaGetLastError() == cudaSuccess;
                if (!ok)
                    std::fprintf(stderr, "  Inkling2 pool+bell failed: def_diff=%g nopool_diff=%g\n",
                                 max_diff_def, max_diff_nopool);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  Inkling2 pool+bell threw: %s\n", e.what());
            }
            expect(ok, "Inkling 2 --ram-experts-mib 16 --batch 2 default pool+doorbell (and STRATA_POLY_BELL=nopool) matches solo eval");
        }
#endif

        // 13d. Right-sized VMM prompt lending: short turn (40 tokens -> 256-row bucket) followed by wider turn
        //      (300 tokens -> 512-row bucket, testing live prompt_map_ growth and lend_prompt() reclaim).
        {
            bool ok = false;
            try {
                Options o;
                o.model = ink_iq3s_path.string();
                o.max_context = 1024;
                o.prompt_batch = 1024;
                o.graphs = true;
                o.kv_grow = true;
                o.threads = 4;
                o.batch = 1;
                o.kv_format = default_kv;

                std::vector<int32_t> short_turn(40), wide_turn(300);
                for (size_t i = 0; i < short_turn.size(); ++i) short_turn[i] = (int32_t) ((i * 7 + 3) % 60);
                for (size_t i = 0; i < wide_turn.size(); ++i) wide_turn[i] = (int32_t) ((i * 5 + 1) % 60);

                auto eng = Engine::open(o);
                eng->bind(1);
                eng->reset();
                const bool r1 = eng->read(short_turn.data(), (int) short_turn.size());
                eng->end_read();
                const int s1[1] = {1};
                const int32_t t1 = 17;
                eng->step(s1, &t1, 1);
                // Grow prompt_map_ from 256-row bucket -> 512-row bucket across consecutive evals without end_read()
                eng->eval(short_turn.data(), (int) short_turn.size(), false);
                eng->eval(wide_turn.data(), (int) wide_turn.size(), false);
                eng->end_read();
                const int32_t t2 = 29;
                eng->step(s1, &t2, 1);

                bool all_finite = r1;
                for (int v = 0; v < eng->n_vocab(); ++v)
                    all_finite = all_finite && std::isfinite(eng->logits_of(0)[v]);
                ok = all_finite && cudaGetLastError() == cudaSuccess;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  Inkling2 right-sized prompt lending test threw: %s\n", e.what());
            }
            expect(ok, "Inkling 2 right-sized prompt_map_ bucket lending (256 -> 512 rows + lend_prompt) succeeds");
        }

        // 13e. PR #611 / --vram-pool resize_cache(): raising reserve physically releases pool handles and lowering
        //      reserve back to -1 reclaims them; and #614 vram_physical_reader() does not leak across engines.
        {
            bool pool_resize_ok = false;
            bool phys_no_leak_ok = false;
            try {
                // Part A: --vram-pool physical release + reclaim via resize_cache().
                {
                    Options o;
                    o.model = ink_iq3s_path.string();
                    o.max_context = 256;
                    o.prompt_batch = 256;
                    o.graphs = false;
                    o.kv_grow = true;
                    o.vram_pool = true;
                    o.vram_reserve_mib = 256;
                    o.threads = 2;
                    o.kv_format = default_kv;

                    auto eng = Engine::open(o);
                    const size_t pool_init = eng->stage_vpool_bytes(0) + eng->stage_arena_bytes(0);
                    const int64_t free_init = eng->vram_free_mib();
                    if (pool_init >= (size_t(256) << 20)) {
                        // Ask for 256 MiB more free VRAM than currently free -> must physically release handles.
                        eng->resize_cache((int) (free_init + 256));
                        const size_t pool_shrunk = eng->stage_vpool_bytes(0) + eng->stage_arena_bytes(0);
                        // Restore startup reserve -> must reclaim handles back into the pool.
                        eng->resize_cache(-1);
                        const size_t pool_restored = eng->stage_vpool_bytes(0) + eng->stage_arena_bytes(0);
                        pool_resize_ok = (pool_shrunk + (size_t(128) << 20) <= pool_init) &&
                                         (pool_restored >= pool_shrunk + (size_t(128) << 20)) &&
                                         cudaGetLastError() == cudaSuccess;
                        if (!pool_resize_ok)
                            std::fprintf(stderr, "  pool resize failed: init=%zu MiB shrunk=%zu MiB restored=%zu MiB\n",
                                         pool_init >> 20, pool_shrunk >> 20, pool_restored >> 20);
                    } else {
                        // VMM unavailable or tiny free VRAM: skip shrinking assertion cleanly if no pool claimed.
                        pool_resize_ok = (cudaGetLastError() == cudaSuccess);
                    }
                }
                // Part B: vram_physical=true followed by vram_physical=false (and a pre-populated stale reader)
                // must never leak vram_physical_reader() into a non-physical engine.
                {
                    auto dummy_reader = +[](size_t& f) -> bool {
                        f = size_t(1234) << 20;
                        return true;
                    };
                    vram_physical_reader().store(dummy_reader, std::memory_order_relaxed);
                    {
                        Options o;
                        o.model = ink_iq3s_path.string();
                        o.max_context = 128;
                        o.prompt_batch = 128;
                        o.graphs = false;
                        o.vram_physical = false;
                        o.threads = 2;
                        o.kv_format = default_kv;
                        auto eng_non_phys = Engine::open(o);
                        phys_no_leak_ok = !vram_physical_on();
                    }
                    {
                        Options o;
                        o.model = ink_iq3s_path.string();
                        o.max_context = 128;
                        o.prompt_batch = 128;
                        o.graphs = false;
                        o.vram_physical = true;
                        o.threads = 2;
                        o.kv_format = default_kv;
                        auto eng_phys = Engine::open(o);
                    }
                    // After eng_phys is destroyed, process-global reader must be cleared.
                    phys_no_leak_ok = phys_no_leak_ok && !vram_physical_on();
                    {
                        Options o;
                        o.model = ink_iq3s_path.string();
                        o.max_context = 128;
                        o.prompt_batch = 128;
                        o.graphs = false;
                        o.vram_physical = false;
                        o.threads = 2;
                        o.kv_format = default_kv;
                        auto eng_after = Engine::open(o);
                        phys_no_leak_ok = phys_no_leak_ok && !vram_physical_on() && cudaGetLastError() == cudaSuccess;
                    }
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  pool resize / vram_physical test threw: %s\n", e.what());
            }
            expect(pool_resize_ok, "PR #611: --vram-pool resize_cache() physically releases and reclaims pool handles");
            expect(phys_no_leak_ok, "#614/#579: vram_physical_reader() does not leak across Engine lifecycles");
        }
    }

    std::printf("%d checks, %d failed\n", checks, failed);
    return failed ? 1 : 0;
}
