// src/poly/nemochonk.cpp - Mistral 5 Nano (NemoChonk 95B-A7B) on strata-poly.
#include "nemochonk.hpp"

#include "basinkv_paged.hpp"
#include "cpu_experts.hpp"
#include "join_guard.hpp"
#include "runtime.hpp"
#include "strata/poly/kernels.hpp"
#include "vram_physical.hpp"
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
#include "nemochonk_kernels.hpp"
#include "qwen4_lm_head_sm120.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#endif

#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
#include <cuda_runtime.h>
#endif
#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#ifdef near
#undef near
#endif
#ifdef far
#undef far
#endif
#ifdef OUT
#undef OUT
#endif
#ifdef IN
#undef IN
#endif
#endif

namespace strata::poly {

namespace {
constexpr float kMinWeightSum = 6.103515625e-5f;

// ---------------------------------------------------------------- optional phase timing (STRATA_NEMO_PROFILE)
// 0: off; 1: sync the stream at each phase boundary for clean device phase times; 2: host-side times only.
struct NemoProfile {
    int mode = 0;
    int every = 16;   ///< frames a printed line averages (STRATA_NEMO_PROFILE_EVERY; a long prompt is many frames)
    double acc[32] = {};
    int frames = 0;
    NemoProfile() {
        const char* v = std::getenv("STRATA_NEMO_PROFILE");
        if (v && *v) mode = std::atoi(v);
        const char* e = std::getenv("STRATA_NEMO_PROFILE_EVERY");
        if (e && *e) every = std::max(16, std::atoi(e));
    }
};
NemoProfile& nprof() {
    static NemoProfile p;
    return p;
}
const char* const kNemoProfNames[32] = {
    "pre_norm", "mixer", "ffn_pre", "ffn", "post", "gdp_proj", "gdp_conv", "gdp_recur", "gdp_wo",
    "attn_proj", "attn_idx", "attn_core", "attn_wo", "moe_router", "moe_shared", "moe_experts",
    "moe_out", "dense_ffn", "output", "cpu_host", "event_wait", "moe_cached", "layer_host", "moe_host",
    "prompt_copy", "route_host", "layer_total", "prompt_route_host",
};
inline double nemo_now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}
void nemo_prof_add(int idx, double ms) {
    nprof().acc[idx] += ms;
}
void nemo_profile_sync(void* stream) {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    (void) stream;
#else
    // Mode 1 syncs the stream at phase boundaries for device phase times.  A stream being captured (decode graphs)
    // cannot be synchronized; skip the sync there so profiling does not abort the request.
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing((cudaStream_t) stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return;
    (void) cudaStreamSynchronize((cudaStream_t) stream);
#endif
}
void nemo_prof_frame(int n) {
    NemoProfile& p = nprof();
    if (p.mode == 0) return;
    ++p.frames;
    if (p.frames < p.every) return;
    std::fprintf(stderr, "nemo prof%s n=%d frames=%d:", p.mode == 1 ? "[sync]" : "[host]", n, p.frames);
    for (int i = 0; i < 28; ++i) {
        if (p.acc[i] > 0.0) std::fprintf(stderr, " %s=%.2f", kNemoProfNames[i], p.acc[i] / p.frames);
    }
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
    std::memset(p.acc, 0, sizeof(p.acc));
    p.frames = 0;
}
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
constexpr uint32_t kTypeQ8_0 = 8;
constexpr int kHc = 3;

/// Optional WDDM / GPU command buffer flush (opt-in STRATA_NEMO_FLUSH=1; default OFF after RTX 5060 ablation).
inline void flush_gpu_queue(void* stream) noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NEMO_FLUSH");
        return v && v[0] == '1';
    }();
    if (on) (void) cudaStreamQuery((cudaStream_t) stream);
}

/// Matrices of these types read the float activation directly: a Q8_1-only activation helper's output must be
/// written back to the float buffer before their lin() call.
bool float_matrix(uint32_t type) { return type == kTypeF32 || type == kTypeBF16; }

/// One launch for several quantized projections sharing one already-quantized Q8_1 input (native_mmvq_many for pure
/// Q8_0, or native_mmvq_mixed / native_mmvq_mixed_rows for mixed {Q8_0, Q4_K, Q5_K, Q6_K} on CUDA): bit-identical to
/// separate lin() calls while eliminating 4-5 launches per layer.
struct DecodeMat {
    const Dev* w;
    float* y;
};
bool decode_q8_many(int n_in, int ncols, const DecodeMat* mats, int count, const void* xq, void* stream) {
    static const bool mixed_on = [] {
        const char* v = std::getenv("STRATA_NEMO_MIXED");
        return !(v && v[0] == '0');
    }();
    if (count < 1 || count > 8 || ncols < 1 || ncols > 8 || !xq) return false;
    kernels::NativeMmvqMany m{};
    int types[8];
    m.count = count;
    bool all_q8 = true;
    for (int i = 0; i < count; ++i) {
        const Dev* w = mats[i].w;
        if (!w || !w->p || w->scale != 1.0f || w->n_in != n_in || w->n_out <= 0 || !mats[i].y)
            return false;
        types[i] = (int) w->type;
        if (w->type != kTypeQ8_0) all_q8 = false;
        m.w[i] = w->p;
        m.x_q8_1[i] = xq;
        m.y[i] = mats[i].y;
        m.n_out[i] = w->n_out;
    }
    if (ncols == 1) {
        if (all_q8 && kernels::native_mmvq_many_fits((int) kTypeQ8_0, m, n_in)) {
            kernels::native_mmvq_many((int) kTypeQ8_0, m, n_in, stream);
            return true;
        }
        return mixed_on && kernels::native_mmvq_mixed(types, m, n_in, stream);
    }
    return mixed_on && kernels::native_mmvq_mixed_rows(types, m, n_in, ncols, stream);
}

int64_t arr_at(const MetaValue* v, int il, const char* what) {
    if (!v) throw std::runtime_error(std::string("nemochonk: no ") + what);
    if (v->type == MetaType::ARRAY) {
        if ((size_t) il >= v->items.size())
            throw std::runtime_error(std::string("nemochonk: ") + what + " ends before layer " + std::to_string(il));
        return (int64_t) v->items[(size_t) il].u;
    }
    return (int64_t) v->u;
}
#endif
}  // namespace

// ---------------------------------------------------------------- geometry / loading

void Nemochonk::load_geometry() {
    check_tu_abi("nemochonk");
#if defined(STRATA_GPU_METAL)
    metal_load_geometry();
#elif defined(STRATA_GPU_SYCL)
    throw std::runtime_error("nemochonk is built for CUDA, HIP, and Metal in this version");
#else
    load_shape();

    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("nemochonk: unsupported model: ") + what);
    };
    const MetaValue* rbs = meta_in(*gg_, "router_bias_space");
    need(rbs && rbs->type == MetaType::STRING && (rbs->s == "score" || rbs->s == "logit"),
         "router_bias_space is not score or logit");
    router_bias_on_logits_ = rbs->s == "logit";
    need(!router_bias_on_logits_, "router_bias_space=logit is not supported yet");
    need(shape_i("hyper_connection.count") == kHc, "hyper_connection.count is not 3");
    need(shape_i("expert_gating_func") == 2, "the expert gate is not sigmoid");
    need(shape_i("expert_shared_count") == 1, "expert_shared_count is not 1");
    need(shape_i("moe_latent_size") > 0 && shape_i("moe_latent_size") % 32 == 0, "bad moe_latent_size");
    latent_ = shape_i("moe_latent_size");
    w_scale_ = shape_f("expert_weights_scale");
    w_norm_ = shape_i("expert_weights_norm") != 0;
    const MetaValue* ff = meta_in(*gg_, "feed_forward_length");
    const MetaValue* kv = meta_in(*gg_, "attention.head_count_kv");
    const MetaValue* ef = meta_in(*gg_, "expert_feed_forward_length");
    need(ff && kv && ef, "missing per-layer geometry arrays");
    n_ff_ = 0;
    n_ff_expert_ = 0;
    for (int il = 0; il < n_layer_; ++il) {
        const int64_t dff = arr_at(ff, il, "feed_forward_length");
        const int64_t eff = arr_at(ef, il, "expert_feed_forward_length");
        n_ff_ = std::max(n_ff_, (int) dff);
        if (eff > 0) {
            if (n_ff_expert_ != 0 && n_ff_expert_ != (int) eff)
                need(false, "layers use different expert_feed_forward_length values");
            n_ff_expert_ = (int) eff;
        }
    }
    n_ff_exp_ = n_ff_expert_;
    int n_dense = 0, n_moe = 0;
    for (int il = 0; il < n_layer_; ++il) {
        if (arr_at(ef, il, "expert_feed_forward_length") > 0) ++n_moe;
        else if (arr_at(ff, il, "feed_forward_length") > 0) ++n_dense;
    }
    if (const MetaValue* se = meta_in(*gg_, "expert_shared_feed_forward_length"))
        n_ff_shexp_ = (int) (se->type == MetaType::ARRAY ? se->items[0].u : se->u);
    else
        n_ff_shexp_ = n_ff_exp_;
    need((n_dense == 0 || n_ff_ > 0) && (n_moe == 0 || (n_ff_expert_ > 0 && n_ff_shexp_ > 0)),
         "bad FFN widths");

    n_head_attn_ = shape_i("attention.head_count");
    n_kv_attn_ = 1;
    head_dim_ = shape_i("attention.key_length");
    need(shape_i("attention.value_length") == head_dim_, "value and key widths differ");
    need(n_head_attn_ > 0 && head_dim_ > 0 && head_dim_ % 32 == 0 && head_dim_ <= 256, "bad attention geometry");
    idx_heads_ = shape_i("attention.indexer.head_count");
    idx_dim_ = shape_i("attention.indexer.key_length");
    idx_top_k_ = shape_i("attention.indexer.top_k");
    idx_norm_eps_ = shape_f("attention.layer_norm_epsilon");
    need(idx_heads_ > 0 && idx_heads_ <= 32 && idx_dim_ == 128 && idx_top_k_ > 0,
         "bad indexer geometry (needs 128-value keys and up to 32 heads)");

    gdp_heads_ = shape_i("ssm.group_count");
    gdp_dim_ = shape_i("ssm.state_size");
    const int time_rank = shape_i("ssm.time_step_rank");
    const int inner = shape_i("ssm.inner_size");
    need(gdp_heads_ > 0 && time_rank == gdp_heads_ && inner % gdp_heads_ == 0, "bad GDP geometry");
    gdp_v_dim_ = inner / gdp_heads_;
    gdp_r_ = 3;
    need(gdp_dim_ % 32 == 0 && gdp_dim_ <= 256 && gdp_v_dim_ > 0 && gdp_v_dim_ % 32 == 0, "bad GDP dims");
    need(gdp_dim_ == 32 || gdp_dim_ == 64 || gdp_dim_ == 128 || gdp_dim_ == 256, "GDP state_size is not 32/64/128/256");
    need(n_used_ <= 32, "expert_used_count over 32 is not supported");
    need(shape_i("ssm.conv_kernel") == 4, "ssm.conv_kernel is not 4");
    gdp_channels_ = gdp_heads_ * (gdp_dim_ + gdp_r_ * (gdp_dim_ + gdp_v_dim_));
    need(shape_i("ssm.conv_kernel") == 4 && gdp_channels_ > 0, "bad GDP conv geometry");

    mixer_of_.assign((size_t) n_layer_, Mixer::kNone);
    ffn_of_.assign((size_t) n_layer_, Ffn::kNone);
    n_gdp_ = n_attn_ = 0;
    n_moe_ = 0;
    for (int il = 0; il < n_layer_; ++il) {
        const int64_t k = arr_at(kv, il, "attention.head_count_kv");
        need(k == 0 || k == 1, "attention.head_count_kv is neither 0 (GDP) nor 1 (attention)");
        mixer_of_[(size_t) il] = k == 0 ? Mixer::kGdp : Mixer::kAttn;
        if (k == 0) ++n_gdp_;
        else ++n_attn_;
        const int64_t dff = arr_at(ff, il, "feed_forward_length");
        const int64_t eff = arr_at(ef, il, "expert_feed_forward_length");
        if (eff > 0) {
            ffn_of_[(size_t) il] = Ffn::kMoe;
            ++n_moe_;
        } else if (dff > 0) {
            ffn_of_[(size_t) il] = Ffn::kDense;
        } else {
            ffn_of_[(size_t) il] = Ffn::kNone;
        }
    }
    need(n_gdp_ > 0, "no GDP layers");
    need(n_layer_ == (int) mixer_of_.size(), "bad layer count");
    if (draft_ && n_layer_ >= 20 && n_expert_ >= 64) {
        const char* mf = std::getenv("STRATA_NEMO_MTP_FORCE");
        const bool force_mtp = mf && mf[0] == '1';
        if (!force_mtp) {
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b <= (size_t(10) << 30)) {
                std::fprintf(stderr,
                             "strata-poly: nemochonk: disabling MTP on %.1f GiB GPU (<35%% expert VRAM coverage "
                             "regresses plain decode; set STRATA_NEMO_MTP_FORCE=1 to override)\n",
                             (double) total_b / (1 << 30));
                draft_ = false;
                block_layer_ = false;
                block_ = nullptr;
                dg_.reset();
            } else {
                (void) cudaGetLastError();
            }
        }
    }
    if (draft_) {
        // The block that guesses ahead is one more block after the model's: a full-attention MoE block.
        mixer_of_.push_back(Mixer::kAttn);
        ffn_of_.push_back(Ffn::kMoe);
        ++n_attn_;
        ++n_moe_;
    }
    has_attn_ = n_attn_ > 0;

    const size_t gdp_conv_floats = (size_t) 3 * (size_t) gdp_channels_;
    const size_t gdp_state_floats = (size_t) gdp_heads_ * (size_t) gdp_v_dim_ * (size_t) gdp_dim_;
    rec_n_calc_ = (size_t) n_gdp_ * (gdp_conv_floats + gdp_state_floats);

    // Parallel slots: each sequence has its own state and KV/index caches (Engine binds them a row at a time).
    if (opt_.kv_resident > 0) throw std::runtime_error("nemochonk: --kv-resident is not supported yet");
    need(opt_.kv_format == KvFmt::kAuto || opt_.kv_format == KvFmt::kFp16 || opt_.kv_format == KvFmt::kQ8_0,
         "--kv other than fp16 or q8_0");
    // Elastic VMM KV (--kv-grow, on by default) already maps KV lazily in 2 MiB granules so short/medium
    // contexts consume negligible VRAM. Keep kAuto at fp16 by default for 100% lossless parity (auto-switch
    // to q8_0 only when VMM elastic KV is unavailable and context >= 32K on <= 16 GiB GPUs).
    bool auto_kv_q8 = false;
    if (opt_.kv_format == KvFmt::kAuto && !basinkv_on() && !opt_.kv_grow && opt_.max_context >= 32768) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            auto_kv_q8 = total_b <= (size_t(16) << 30);
        } else {
            (void) cudaGetLastError();
        }
    }
    kv_q8_ = !basinkv_on() && (opt_.kv_format == KvFmt::kQ8_0 || auto_kv_q8);
    route_gpu_ = [] {
        const char* v = std::getenv("STRATA_NEMO_ROUTE_GPU");
        return !(v && v[0] == '0');
    }();
    if (host_cache_requested()) {
        // The host tier serves the cold experts itself: keep the engine's mapped-file read-ahead from putting
        // those same weights through the page cache (and the disk) again.  On Linux, VRAM experts' source pages are
        // dropped via madvise(DONTNEED) unless STRATA_NEMO_HOST_CACHE_SWAPS=1, so swaps stay off by default there.
        // On Windows, source pages remain mapped in RAM, so dynamic expert swaps stay ON unless set to 0.
        opt_.prefill_prefetch = false;
        const char* hs = std::getenv("STRATA_NEMO_HOST_CACHE_SWAPS");
#if defined(_WIN32)
        if (hs && hs[0] == '0') opt_.expert_swaps = 0;
#else
        if (!hs || hs[0] != '1') opt_.expert_swaps = 0;
#endif
    }
#endif
}

size_t Nemochonk::recurrent_floats() const {
    const size_t gdp_conv_floats = (size_t) 3 * (size_t) gdp_channels_;
    const size_t gdp_state_floats = (size_t) gdp_heads_ * (size_t) gdp_v_dim_ * (size_t) gdp_dim_;
    size_t card_gdp = 0;
    for (int il = 0; il < n_layer_; ++il) {
        if (runs(il) && mixer_of_[(size_t) il] == Mixer::kGdp) ++card_gdp;
    }
    return card_gdp * (gdp_conv_floats + gdp_state_floats);
}

void Nemochonk::begin_pass() { blocks_.assign(layers_.size(), Block{}); }

void Nemochonk::load_layer(int il) {
#if defined(STRATA_GPU_METAL)
    metal_load_layer(il);
#elif defined(STRATA_GPU_SYCL)
    (void) il;
#else
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    B.mixer = mixer_of_[(size_t) il];
    B.ffn = ffn_of_[(size_t) il];
    // The block that guesses ahead is one more block after the model's: it has no hyper-connection streams.
    const bool is_draft = il == n_layer_;

    auto f32 = [&](const char* n, int64_t a, int64_t b = 1) {
        return upload(tensor(il, n), blk(il, n), a, b, kF32);
    };
    auto mat = [&](const char* n, int64_t a, int64_t b) {
        return upload(tensor(il, n), blk(il, n), a, b, kAnyMat);
    };

    if (!next_ && !hc_head_read_.p)
        hc_head_read_ = upload(gg_->find("hc_head_read.weight"), "hc_head_read.weight", kHc, 1, kF32);
    L.attn_norm = f32("attn_norm.weight", n_embd_);
    if (!is_draft) {
        B.hc_attn_read = f32("hc_attn_read.weight", kHc, 1);
        B.hc_attn_write = f32("hc_attn_write.weight", kHc, 1);
        B.hc_attn_mix = f32("hc_attn_mix.weight", kHc, kHc);
    }
    if (B.ffn != Ffn::kNone) {
        L.ffn_norm = f32("ffn_norm.weight", n_embd_);
        if (!is_draft) {
            B.hc_ffn_read = f32("hc_ffn_read.weight", kHc, 1);
            B.hc_ffn_write = f32("hc_ffn_write.weight", kHc, 1);
            B.hc_ffn_mix = f32("hc_ffn_mix.weight", kHc, kHc);
        }
    }

    if (B.mixer == Mixer::kGdp) {
        const int64_t hd = (int64_t) gdp_heads_ * gdp_dim_;
        const int64_t hv = (int64_t) gdp_heads_ * gdp_v_dim_;
        const int64_t rd = hd * gdp_r_, rv = hv * gdp_r_;
        B.wq = mat("attn_q.weight", n_embd_, hd);
        B.wk = mat("attn_k.weight", n_embd_, rd);
        B.wv = mat("attn_v.weight", n_embd_, rv);
        B.wg = mat("attn_gate.weight", n_embd_, hv);
        B.wo = mat("attn_output.weight", hv, n_embd_);
        B.conv1d = f32("ssm_conv1d.weight", 4, gdp_channels_);
        B.alpha = mat("ssm_alpha.weight", n_embd_, gdp_heads_);
        B.beta = mat("ssm_beta.weight", n_embd_, (int64_t) gdp_heads_ * gdp_r_);
        B.ssm_a = f32("ssm_a.weight", gdp_heads_, 1);
        B.ssm_dt = f32("ssm_dt.bias", gdp_heads_, 1);
        B.ssm_norm = f32("ssm_norm.weight", hv, 1);
    } else if (B.mixer == Mixer::kAttn) {
        B.wq_a = mat("attn_q.weight", n_embd_, (int64_t) n_head_attn_ * head_dim_);
        B.wk_a = mat("attn_k.weight", n_embd_, (int64_t) n_kv_attn_ * head_dim_);
        B.wv_a = mat("attn_v.weight", n_embd_, (int64_t) n_kv_attn_ * head_dim_);
        B.wo_a = mat("attn_output.weight", (int64_t) n_head_attn_ * head_dim_, n_embd_);
        B.idx_k = mat("indexer.attn_k.weight", n_embd_, idx_dim_);
        B.idx_k_norm = f32("indexer.k_norm.weight", idx_dim_, 1);
        B.idx_k_norm_b = f32("indexer.k_norm.bias", idx_dim_, 1);
        B.idx_q_b = mat("indexer.attn_q_b.weight", n_embd_, (int64_t) idx_heads_ * idx_dim_);
        B.idx_proj = mat("indexer.proj.weight", n_embd_, idx_heads_);
        B.idx_q_norm = f32("indexer.q_norm.weight", n_embd_, 1);
        B.idx_q_norm_b = f32("indexer.q_norm.bias", n_embd_, 1);
    }

    if (B.ffn == Ffn::kDense) {
        B.ffn_up = mat("ffn_up.weight", n_embd_, n_ff_);
        B.ffn_down = mat("ffn_down.weight", n_ff_, n_embd_);
    } else if (B.ffn == Ffn::kMoe) {
        B.ffn_pre_exp_norm = f32("ffn_pre_exp_norm.weight", n_embd_);
        if (!is_draft) B.hc_moe_read = f32("hc_moe_read.weight", kHc, 1);
        B.routed_norm = f32("ffn_routed_norm.weight", latent_, 1);
        B.latent_down = mat("ffn_latent_down.weight", n_embd_, latent_);
        B.latent_up = mat("ffn_latent_up.weight", latent_, n_embd_);
        if (const TensorInfo* b = tensor(il, "exp_probs_b.bias")) {
            if (b->type != kTypeF32 || (int64_t) b->elements() != n_expert_)
                throw std::runtime_error(blk(il, "exp_probs_b.bias") + " is " + shape_of(*b) +
                                         ", expected F32 [" + std::to_string(n_expert_) + "]");
            home(*b).payload(*b);
            B.probs_b.resize((size_t) n_expert_);
            std::memcpy(B.probs_b.data(), home(*b).data(*b), (size_t) n_expert_ * sizeof(float));
            B.probs_b_dev = upload(b, blk(il, "exp_probs_b.bias"), n_expert_, 1, kF32);
        } else {
            B.probs_b.assign((size_t) n_expert_, 0.f);
        }
        L.exp_embd = latent_;
        L.ungated = true;
        L.sqrelu = true;
        load_moe(il, true);
    }
#endif
}

void Nemochonk::on_loaded() {
#if defined(STRATA_GPU_METAL)
    metal_on_loaded();
#else
    // The whole layer has already run inside layer_head(); the base MoE dispatcher must not run a second time.
    for (Layer& L : layers_) L.moe = false;
    init_host_cache();
#endif
}

// Host expert cache, adapted from PolyStrata PR #909's NC_HOST_CACHE_MIB host tier: when the GGUF is larger than
// what the page cache can keep, the CPU experts and the prompt streaming ring would fault the model mapping from disk
// on every batch.  Lock the coldest (least-used) experts' mapped pages in RAM with mlock, selected by the profile's
// use counts, and prefetch the rest into the page cache.  Locked pages are pinned page cache: no second copy of the
// weights is made and the mapping's pointers stay valid.
bool Nemochonk::host_cache_requested() const {
    const char* v = std::getenv("STRATA_NEMO_HOST_CACHE_MB");
    if (!v || !*v) v = std::getenv("NC_HOST_CACHE_MIB");   // PR #909's name, as an alias
    return v && *v && std::strcmp(v, "0") != 0;
}

void Nemochonk::init_host_cache() {
    if (!host_cache_requested()) return;
    const char* v = std::getenv("STRATA_NEMO_HOST_CACHE_MB");
    if (!v || !*v) v = std::getenv("NC_HOST_CACHE_MIB");
    const bool auto_mode = !v || !*v || std::strcmp(v, "auto") == 0 || std::strcmp(v, "prefetch") == 0 || std::atoll(v) < 0;
    const uint64_t asked = auto_mode ? SIZE_MAX : (uint64_t) std::atoll(v) << 20;
    const size_t ne = (size_t) n_expert_;
    const size_t n_layers = layers_.size();
    const double t0 = nemo_now_ms();
    struct Cand {
        int il, e;
        int64_t score;
        size_t bytes;
    };
    std::vector<Cand> cands;
    size_t cold_bytes = 0;
    for (size_t il = 0; il < n_layers; ++il) {
        if (!runs((int) il) || ffn_of_[il] != Ffn::kMoe) continue;
        const Layer& L = layers_[il];
        if (L.gu_bytes == 0 || L.d_bytes == 0 || L.u_bytes != 0) continue;
        for (int e = 0; e < n_expert_; ++e) {
            if (L.slot[(size_t) e]) continue;
            const size_t key = il * ne + (size_t) e;
            const int64_t pr = key < prior_.size() ? prior_[key] : 0;
            const int64_t us = key < use_.size() ? use_[key] : 0;
            cands.push_back({(int) il, e, pr + us, L.gu_bytes + L.d_bytes});
            cold_bytes += L.gu_bytes + L.d_bytes;
        }
    }
    if (cands.empty()) return;
#if !defined(__linux__) && !defined(_WIN32)
    std::fprintf(stderr, "nemochonk: host expert cache: only implemented on Linux/Windows: off\n");
    (void) asked; (void) auto_mode;
    return;
#elif defined(_WIN32)
    size_t avail = 0;
    if (const auto a = effective_host_avail_bytes()) avail = (size_t) *a;
    else avail = host_ram_available();
    const size_t reserve_os = (size_t(5) << 30);
    const size_t cap = avail > reserve_os ? avail - reserve_os : 0;
    const size_t budget = auto_mode ? (size_t) std::min<uint64_t>(cold_bytes, cap)
                                    : (size_t) std::min<uint64_t>(asked, cap);
    if (budget == 0) {
        std::fprintf(stderr, "nemochonk: host expert cache: not enough free host RAM (%.1f GiB available): off\n",
                     (double) avail / (1 << 30));
        return;
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.il != b.il) return a.il < b.il;
        return a.e < b.e;
    });
    struct Chosen {
        int il, e;
        size_t bytes;
    };
    std::vector<Chosen> chosen;
    size_t total_bytes = 0;
    for (const Cand& c : cands) {
        if (total_bytes + c.bytes > budget) continue;
        chosen.push_back({c.il, c.e, c.bytes});
        total_bytes += c.bytes;
    }
    if (chosen.empty()) return;
    std::sort(chosen.begin(), chosen.end(), [](const Chosen& a, const Chosen& b) {
        if (a.il != b.il) return a.il < b.il;
        return a.e < b.e;
    });
    const bool prefetch_only = v && std::strcmp(v, "prefetch") == 0;
    const HANDLE self = GetCurrentProcess();
    if (!prefetch_only) {
        SIZE_T lo = 0, hi = 0;
        DWORD flags = 0;
        if (GetProcessWorkingSetSizeEx(self, &lo, &hi, &flags)) {
            for (const SIZE_T margin : {(SIZE_T) 512 << 20, (SIZE_T) 128 << 20, (SIZE_T) 16 << 20}) {
                const SIZE_T want_min = lo + total_bytes + margin;
                if (SetProcessWorkingSetSizeEx(self, want_min, std::max(hi, want_min + margin),
                                               QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE))
                    break;
            }
        }
    }
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    const size_t pg = si.dwPageSize ? (size_t) si.dwPageSize : 4096u;
    struct Span {
        uintptr_t lo, hi;
    };
    std::vector<Span> raw_spans;
    raw_spans.reserve(chosen.size() * 2);
    auto add_span = [&](const uint8_t* p, size_t n) {
        if (!p || !n) return;
        const uintptr_t a = (uintptr_t) p & ~(uintptr_t) (pg - 1);
        const uintptr_t b = ((uintptr_t) p + n + pg - 1) & ~(uintptr_t) (pg - 1);
        if (b > a) raw_spans.push_back({a, b});
    };
    for (const Chosen& c : chosen) {
        const Layer& L = layers_[(size_t) c.il];
        add_span(L.exp_gate + (size_t) c.e * L.gu_stride, L.gu_bytes);
        add_span(L.exp_down + (size_t) c.e * L.d_bytes, L.d_bytes);
    }
    std::sort(raw_spans.begin(), raw_spans.end(), [](const Span& a, const Span& b) {
        return a.lo < b.lo || (a.lo == b.lo && a.hi < b.hi);
    });
    std::vector<Span> spans;
    spans.reserve(raw_spans.size());
    for (const Span& s : raw_spans) {
        if (!spans.empty() && s.lo <= spans.back().hi) {
            if (s.hi > spans.back().hi) spans.back().hi = s.hi;
        } else {
            spans.push_back(s);
        }
    }
    // Split huge contiguous runs into 32 MiB chunks so parallel NVMe prefetch + VirtualLock scales across threads.
    constexpr size_t kChunk = (size_t) 32 << 20;
    std::vector<Span> chunks;
    chunks.reserve(spans.size() + total_bytes / kChunk + 1);
    for (const Span& s : spans) {
        for (uintptr_t at = s.lo; at < s.hi; at += kChunk) {
            const uintptr_t end = std::min(s.hi, at + kChunk);
            chunks.push_back({at, end});
        }
    }
    using PrefetchVmFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
    auto* prefetch_vm = reinterpret_cast<PrefetchVmFn>(
        GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "PrefetchVirtualMemory"));
    const int nw = std::max(1, std::min(threads() > 0 ? threads() : 4, 8));
    std::atomic<size_t> locked_bytes_a{0};
    std::atomic<bool> lock_failed_a{false};
    std::atomic<size_t> next_chunk{0};
    on_threads(nw, [&](int) {
        for (;;) {
            const size_t ci = next_chunk.fetch_add(1, std::memory_order_relaxed);
            if (ci >= chunks.size()) break;
            const Span& ch = chunks[ci];
            const size_t len = ch.hi - ch.lo;
            if (prefetch_vm) {
                WIN32_MEMORY_RANGE_ENTRY entry{reinterpret_cast<void*>(ch.lo), len};
                (void) prefetch_vm(self, 1, &entry, 0);
            }
            if (!prefetch_only && !lock_failed_a.load(std::memory_order_relaxed)) {
                if (::VirtualLock(reinterpret_cast<void*>(ch.lo), len) != 0) {
                    locked_bytes_a.fetch_add(len, std::memory_order_relaxed);
                } else {
                    lock_failed_a.store(true, std::memory_order_relaxed);
                }
            }
        }
    });
    const size_t locked_bytes = locked_bytes_a.load();
    const bool lock_failed = lock_failed_a.load();
    host_cache_experts_ = prefetch_only ? 0 : (lock_failed ? (chosen.size() * locked_bytes / std::max<size_t>(1, total_bytes)) : chosen.size());
    host_cache_bytes_ = locked_bytes;
    std::fprintf(stderr,
                 "nemochonk: host expert cache (Windows): %.1f GiB (%zu coalesced spans, %zu experts) %s in %.1f s%s\n",
                 (double) (prefetch_only ? total_bytes : locked_bytes) / (1 << 30), spans.size(), chosen.size(),
                 prefetch_only ? "prefetched" : "locked in RAM", (nemo_now_ms() - t0) / 1000.0,
                 lock_failed ? " (rest prefetched in standby cache)" : "");
#else
    size_t avail = 0;
    if (const auto a = effective_host_avail_bytes()) avail = (size_t) *a;
    else avail = host_ram_available();
    const size_t total_ram = (size_t) host_ram_total();
    const size_t base_used = total_ram > avail ? total_ram - avail : 0;
    const size_t headroom = base_used + (size_t(8) << 30);
    const size_t cap = avail > headroom ? avail - headroom : 0;
    const size_t budget = auto_mode ? (size_t) std::min<uint64_t>(cold_bytes, cap)
                                    : (size_t) std::min<uint64_t>(asked, cap);
    if (budget == 0) {
        std::fprintf(stderr, "nemochonk: host expert cache: not enough free host RAM (%.1f GiB available, %.1f GiB headroom): off\n",
                     (double) avail / (1 << 30), (double) headroom / (1 << 30));
        return;
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.il != b.il) return a.il < b.il;
        return a.e < b.e;
    });
    struct Chosen {
        int il, e;
        size_t bytes;
    };
    std::vector<Chosen> chosen;
    size_t total_bytes = 0;
    for (const Cand& c : cands) {
        if (total_bytes + c.bytes > budget) continue;
        chosen.push_back({c.il, c.e, c.bytes});
        total_bytes += c.bytes;
    }
    if (chosen.empty()) return;
    std::sort(chosen.begin(), chosen.end(), [](const Chosen& a, const Chosen& b) {
        if (a.il != b.il) return a.il < b.il;
        return a.e < b.e;
    });
    const size_t pg = (size_t) sysconf(_SC_PAGESIZE);
    const auto mlock_span = [&](const uint8_t* p, size_t n) -> bool {
        if (!p || !n) return true;
        const uintptr_t a = (uintptr_t) p & ~(uintptr_t) (pg - 1);
        const uintptr_t b = ((uintptr_t) p + n + pg - 1) & ~(uintptr_t) (pg - 1);
        return b <= a || ::mlock((void*) a, b - a) == 0;
    };
    size_t locked_bytes = 0, locked = 0;
    bool lock_failed = false;
    for (; locked < chosen.size(); ++locked) {
        const Chosen& c = chosen[locked];
        const Layer& L = layers_[(size_t) c.il];
        const uint8_t* up = L.exp_gate + (size_t) c.e * L.gu_stride;
        const uint8_t* down = L.exp_down + (size_t) c.e * L.d_bytes;
        if (!(mlock_span(up, L.gu_bytes) && mlock_span(down, L.d_bytes))) {
            lock_failed = true;
            break;
        }
        locked_bytes += c.bytes;
    }
    if (!lock_failed) {
        std::fprintf(stderr, "nemochonk: host expert cache: %.1f GiB of %zu cold experts locked in RAM (mlock)\n",
                     (double) locked_bytes / (1 << 30), locked);
    } else {
        std::fprintf(stderr,
                     "nemochonk: host expert cache: mlock stopped after %.1f GiB (%zu of %zu cold experts); rest stays "
                     "in the page cache\n",
                     (double) locked_bytes / (1 << 30), locked, chosen.size());
    }
    if (locked == 0) return;
    host_cache_experts_ = locked;
    host_cache_bytes_ = locked_bytes;
    const char* swap_env = std::getenv("STRATA_NEMO_HOST_CACHE_SWAPS");
    const bool keep_swaps = swap_env && swap_env[0] == '1';
    std::vector<uint8_t> locked_mask(n_layers * ne, 0);
    for (size_t i = 0; i < locked; ++i) locked_mask[(size_t) chosen[i].il * ne + (size_t) chosen[i].e] = 1;
    // Drop mapped pages the prompt does not read: the dense weights and, unless swaps keep their source in RAM,
    // the card's experts' source pages.
    const auto drop_span = [&](const uint8_t* p, size_t n) {
        if (!p || !n) return;
        const uintptr_t a = (uintptr_t) p & ~(uintptr_t) (pg - 1);
        const uintptr_t b = ((uintptr_t) p + n + pg - 1) & ~(uintptr_t) (pg - 1);
        if (b > a) (void) ::madvise((void*) a, b - a, MADV_DONTNEED);
    };
    gg_->each([&](const TensorInfo& t) {
        if (t.name == "token_embd.weight") return;
        if (t.name.find("_exps") != std::string::npos) return;
        drop_span(gg_->data(t), gg_->payload(t));
    });
    size_t vram_src_bytes = 0, vram_src_experts = 0;
    for (size_t il = 0; il < n_layers; ++il) {
        if (!runs((int) il) || ffn_of_[il] != Ffn::kMoe) continue;
        const Layer& L = layers_[il];
        for (int e = 0; e < n_expert_; ++e) {
            if (!L.slot[(size_t) e]) continue;
            const uint8_t* up = L.exp_gate + (size_t) e * L.gu_stride;
            const uint8_t* dn = L.exp_down + (size_t) e * L.d_bytes;
            if (keep_swaps) {
                if (mlock_span(up, L.gu_bytes) && mlock_span(dn, L.d_bytes)) {
                    vram_src_bytes += (size_t) L.gu_bytes + L.d_bytes;
                    ++vram_src_experts;
                }
            } else {
                drop_span(up, L.gu_bytes);
                drop_span(dn, L.d_bytes);
            }
        }
    }
    if (keep_swaps && vram_src_experts > 0)
        std::fprintf(stderr, "nemochonk: host expert cache: %zu VRAM experts' source pages locked for swaps (%.1f GiB)\n",
                     vram_src_experts, (double) vram_src_bytes / (1 << 30));
    // Fetch the cold experts that are not locked, and the token embedding table, into cache in file order.
    struct SpanJob {
        int file;
        uint64_t off;
        const uint8_t* src;
        size_t len;
    };
    std::vector<SpanJob> pjobs;
    size_t prefetch_bytes = 0, prefetch_experts = 0;
    if (const TensorInfo* te = gg_->find("token_embd.weight")) {
        const uint8_t* base = gg_->data(*te);
        const auto [f, o] = gg_->place(base);
        pjobs.push_back({f, o, base, gg_->payload(*te)});
        prefetch_bytes += gg_->payload(*te);
    }
    const auto avail_now_opt = effective_host_avail_bytes();
    const size_t avail_now = avail_now_opt ? (size_t) *avail_now_opt : host_ram_available();
    const size_t prefetch_reserve = (size_t(2) << 30);
    const size_t prefetch_budget = avail_now > prefetch_reserve ? avail_now - prefetch_reserve : 0;
    for (const Cand& c : cands) {
        if (locked_mask[(size_t) c.il * ne + (size_t) c.e]) continue;
        if (prefetch_bytes + c.bytes > prefetch_budget) continue;
        const Layer& L = layers_[(size_t) c.il];
        const uint8_t* up = L.exp_gate + (size_t) c.e * L.gu_stride;
        const uint8_t* down = L.exp_down + (size_t) c.e * L.d_bytes;
        const auto [fu, ou] = gg_->place(up);
        const auto [fd, od] = gg_->place(down);
        pjobs.push_back({fu, ou, up, L.gu_bytes});
        pjobs.push_back({fd, od, down, L.d_bytes});
        prefetch_bytes += c.bytes;
        ++prefetch_experts;
    }
    if (!pjobs.empty()) {
        std::sort(pjobs.begin(), pjobs.end(), [](const SpanJob& a, const SpanJob& b) {
            if (a.file != b.file) return a.file < b.file;
            return a.off < b.off;
        });
        const int nw = std::max(1, std::min(threads() > 0 ? threads() : 1, 16));
        const double p0 = nemo_now_ms();
        on_threads(nw, [&](int t) {
            std::vector<uint8_t> buf((size_t) 4 << 20);
            volatile uint8_t seen = 0;
            const size_t i0 = pjobs.size() * (size_t) t / (size_t) nw;
            const size_t i1 = pjobs.size() * (size_t) (t + 1) / (size_t) nw;
            for (size_t i = i0; i < i1; ++i) {
                const SpanJob& j = pjobs[i];
                for (size_t at = 0; at < j.len; at += buf.size()) {
                    const size_t take = std::min(buf.size(), j.len - at);
                    if (!(j.file >= 0 && read_file(buf.data(), j.src + at, take))) {
                        const volatile uint8_t* p = j.src + at;
                        for (size_t k = 0; k < take; k += 4096) seen = (uint8_t) (seen ^ p[k]);
                    }
                }
                const volatile uint8_t* p = j.src;
                for (size_t at = 0; at < j.len; at += 4096) seen = (uint8_t) (seen ^ p[at]);
                if (j.len) seen = (uint8_t) (seen ^ p[j.len - 1]);
            }
            (void) seen;
        });
        std::fprintf(stderr,
                     "nemochonk: host expert cache: prefetched %zu more cold experts and token_embd (%.1f GiB) in %.1f s\n",
                     prefetch_experts, (double) prefetch_bytes / (1 << 30), (nemo_now_ms() - p0) / 1000.0);
    }
    std::fprintf(stderr, "nemochonk: host expert cache ready in %.1f s (%zu experts, %.1f GiB locked)\n",
                 (nemo_now_ms() - t0) / 1000.0, host_cache_experts_, (double) host_cache_bytes_ / (1 << 30));
#endif
}

int Nemochonk::widest() const {
    return std::max({n_embd_, n_ff_, n_ff_exp_, n_ff_shexp_, n_head_attn_ * head_dim_, latent_});
}

// ---------------------------------------------------------------- caches / state

void Nemochonk::alloc_caches() {
#if defined(STRATA_GPU_METAL)
    metal_alloc_caches();
#elif defined(STRATA_GPU_SYCL)
    throw std::runtime_error("nemochonk is built for CUDA, HIP, and Metal in this version");
#else
    // GDP state slices in state_ (base allocates and zeroes state_ before calling alloc_caches()).
    size_t off = 0;
    for (size_t il = 0; il < blocks_.size(); ++il) {
        Block& B = blocks_[il];
        if (!runs((int) il) || mixer_of_[il] != Mixer::kGdp) continue;
        const size_t conv_floats = (size_t) 3 * (size_t) gdp_channels_;
        const size_t state_floats = (size_t) gdp_heads_ * (size_t) gdp_v_dim_ * (size_t) gdp_dim_;
        B.state_off = off;
        B.state_len = conv_floats + state_floats;
        B.conv_state = state_ + off;
        off += conv_floats;
        B.gdp_state = state_ + off;
        off += state_floats;
    }
    if (off != recurrent_floats()) throw std::logic_error("nemochonk: state offsets disagree with recurrent_floats()");

    if (has_attn_) {
        if (basinkv_on()) {
            int basin_idx = 0;
            for (size_t il = 0; il < blocks_.size(); ++il) {
                Block& B = blocks_[il];
                if (runs((int) il) && B.mixer == Mixer::kAttn) B.basin_layer = basin_idx++;
            }
            if (basin_idx > 0 && basinkvs_.empty()) {
                BasinKvConfig cfg;
                cfg.n_layers = basin_idx;
                cfg.n_head_q = n_head_attn_;
                cfg.n_head_kv = n_kv_attn_;
                cfg.head_dim = head_dim_;
                cfg.rope_dim = 0;   // NemoChonk has no RoPE
                cfg.block_size = 16;
                basinkv_partition_window(opt_.basinkv_resident, cfg.block_size, cfg.sink_blocks, cfg.sparse_blocks,
                                         cfg.local_blocks);
                cfg.max_seq_len = opt_.max_context;
                cfg.transfer_cap = opt_.basinkv_cap;
                cfg.quest_alpha = opt_.basinkv_alpha;
                cfg.sphere_beta = opt_.basinkv_beta;
                cfg.index_mode = basinkv_parse_index_mode(opt_.basinkv_index);
                cfg.host_quant = basinkv_parse_host_quant(opt_.basinkv_kv_quant);
                cfg.hot_quant = BasinHotQuant::kF16;
                cfg.external_scores = false;
                cfg.summary_first_layer = 0;
                cfg.device_id = device_;
                const int n_seqs = std::max(1, opt_.batch + 1);
                basin_store_ = basinkv_make_store(cfg, n_seqs, opt_.basinkv_pool_mib, "Nemochonk");
                basinkvs_.resize((size_t) n_seqs);
                for (int s = 0; s < n_seqs; ++s) {
                    basinkvs_[(size_t) s] = std::make_unique<BasinKvPool>();
                    if (basin_store_) basinkvs_[(size_t) s]->init(cfg, basin_store_);
                    else basinkvs_[(size_t) s]->init(cfg);
                    basinkvs_[(size_t) s]->set_seq_tag(s);
                }
                basin_stage_rows_ = std::min(opt_.max_context, std::max(2048, rows_));
                const size_t stage_elems = (size_t) basin_stage_rows_ * (size_t) n_kv_attn_ * (size_t) head_dim_;
                basin_stage_k_ = (uint16_t*) dmalloc(stage_elems * sizeof(uint16_t), "nemochonk basin stage k");
                basin_stage_v_ = (uint16_t*) dmalloc(stage_elems * sizeof(uint16_t), "nemochonk basin stage v");
                const BasinKvFootprint fp = basinkvs_[0]->footprint();
                const double mib = 1.0 / double(1024 * 1024);
                std::fprintf(stderr,
                             "strata-poly: Nemochonk BasinKV: %d attn layers, resident %d tok (%d sink + %d sparse + %d local, B=%d), "
                             "cap=%d, index=%s, host=%s, UVA=%s | %.1f MiB VRAM, %.1f MiB host\n",
                             basin_idx, cfg.resident_tokens(), cfg.sink_blocks, cfg.sparse_blocks, cfg.local_blocks,
                             cfg.block_size, cfg.transfer_cap, opt_.basinkv_index.c_str(), opt_.basinkv_kv_quant.c_str(),
                             basinkvs_[0]->is_using_uva() ? "yes" : "no",
                             (double) fp.gpu_total_bytes * mib, (double) fp.host_pinned_bytes * mib);
            }
        } else {
            const size_t kv_dim = (size_t) n_kv_attn_ * (size_t) head_dim_;
            const size_t idx_row = (size_t) idx_dim_ * sizeof(uint16_t);
            bool any_attn = false;
            for (size_t il = 0; il < blocks_.size(); ++il) {
                if (!runs((int) il) || mixer_of_[il] != Mixer::kAttn) continue;
                any_attn = true;
                Block& B = blocks_[il];
                if (kv_q8_) {
                    B.k_codes = (int8_t*) kv_alloc(kv_dim, 1);
                    B.k_scales = (uint16_t*) kv_alloc(kv_dim / 32 * sizeof(uint16_t), 1);
                    B.v_codes = (int8_t*) kv_alloc(kv_dim, 1);
                    B.v_scales = (uint16_t*) kv_alloc(kv_dim / 32 * sizeof(uint16_t), 1);
                } else {
                    B.k_cache = (uint16_t*) kv_alloc(kv_dim * sizeof(uint16_t), 1);
                    B.v_cache = (uint16_t*) kv_alloc(kv_dim * sizeof(uint16_t), 1);
                }
                B.idx_keys = (uint16_t*) kv_alloc(idx_row, 1);
            }
            // Pre-configure idx_select_kernel and SM80+ TC attention dynamic SMEM before any capture (sm_120).
            if (any_attn && idx_top_k_ > 0)
                idx_select(nullptr, 0, nullptr, 0, idx_top_k_, 1, 0, 0, st_);
            if (any_attn) nemochonk::attend_configure();
        }
    }
    if (!moe_ev_)
        ck(cudaEventCreateWithFlags((cudaEvent_t*) &moe_ev_, cudaEventDisableTiming), "nemochonk event");
    if (!h_dec_log_ && n_expert_ > 0) {
        h_dec_log_ = (float*) hmalloc(((size_t) n_expert_ + (size_t) latent_) * sizeof(float), "nemochonk router");
        h_dec_lat_ = h_dec_log_ + n_expert_;
        h_dec_cpu_ = (float*) hmalloc((size_t) latent_ * sizeof(float), "nemochonk cpu latent");
    }
    if (!h_prompt_in_ && latent_ > 0) {
        const size_t max_rows = (size_t) std::max({rows_, opt_.prompt_batch, kWinMaxRows});
        if (max_rows == 0) throw std::logic_error("nemochonk: no prompt rows");
        gqa_max_prompt_rows_ = max_rows;
        h_prompt_in_ = (float*) hmalloc(max_rows * (size_t) latent_ * sizeof(float), "nemochonk prompt input");
        h_prompt_out_ = (float*) hmalloc(max_rows * (size_t) latent_ * sizeof(float), "nemochonk prompt output");
        h_prompt_log_ = (float*) hmalloc(max_rows * (size_t) n_expert_ * sizeof(float), "nemochonk prompt router");
        d_route_ids_ = (int32_t*) dmalloc(max_rows * (size_t) n_used_ * sizeof(int32_t), "nemochonk prompt route ids");
        d_route_w_ = (float*) dmalloc(max_rows * (size_t) n_used_ * sizeof(float), "nemochonk prompt route weights");
        h_route_ids_ = (int32_t*) hmalloc(max_rows * (size_t) n_used_ * sizeof(int32_t), "nemochonk prompt route ids");
        h_route_w_ = (float*) hmalloc(max_rows * (size_t) n_used_ * sizeof(float), "nemochonk prompt route weights");
    }
    if (!win_hid_ && n_moe_ > 0 && latent_ > 0 && n_ff_expert_ > 0) {
        const size_t wslots = (size_t) kernels::kMmvqSlotsMax;
        xq_lat_win_ = dmalloc((size_t) kWinMaxRows * kernels::native_q8_1_bytes(latent_), "nemochonk win xq lat");
        win_hid_ = (float*) dmalloc(wslots * (size_t) n_ff_expert_ * sizeof(float), "nemochonk win hid");
        win_hid_q8_ = dmalloc(wslots * kernels::native_q8_1_bytes(n_ff_expert_), "nemochonk win hid q8");
        win_out_ = (float*) dmalloc(wslots * (size_t) latent_ * sizeof(float), "nemochonk win out");
        win_cpu_dev_ = (float*) dmalloc((size_t) kWinMaxRows * (size_t) latent_ * sizeof(float), "nemochonk win cpu");
        h_win_tok_off_ = (int32_t*) hmalloc((size_t) (kWinMaxRows + 1) * sizeof(int32_t), "nemochonk win tok off h");
        d_win_tok_off_ = (int32_t*) dmalloc((size_t) (kWinMaxRows + 1) * sizeof(int32_t), "nemochonk win tok off d");
        const size_t max_w = (size_t) kWinMaxRows * (size_t) std::max(1, n_used_);
        h_win_w_ = (float*) hmalloc(max_w * sizeof(float), "nemochonk win w h");
        d_win_w_ = (float*) dmalloc(max_w * sizeof(float), "nemochonk win w d");
    }
    if (!gqa_inited_) {
        gqa_inited_ = true;
        bool any_gqa = false;
        for (const Layer& L : layers_) {
            kernels::gemm_iq_i8_allow((int) L.gu_type, true);
            kernels::gemm_iq_i8_allow((int) L.d_type, true);
            if (gqa_layer_ok(L)) any_gqa = true;
        }
        const char* pgpu = std::getenv("STRATA_NEMO_PROMPT_GPU");
        gqa_on_ = any_gqa && !(pgpu && pgpu[0] == '0');
        if (gqa_on_ && latent_ > 0 && n_ff_expert_ > 0) {
            int route_chunk = 512;
            if (const char* v = std::getenv("STRATA_NEMO_ROUTE_CHUNK")) {
                const int x = std::atoi(v);
                if (x >= 64 && x <= 4096) route_chunk = x;
            }
            gqa_route_chunk_ = route_chunk;
            const size_t chunk = (size_t) gqa_route_chunk_;
            gqa_xq_in_ = dmalloc(chunk * (size_t) latent_ * 5 / 4 + 256, "nemochonk prompt xq in");
            gqa_xq_hid_ = dmalloc(chunk * (size_t) n_ff_expert_ * 5 / 4 + 256, "nemochonk prompt xq hid");
            gqa_hid_ = (float*) dmalloc(chunk * (size_t) n_ff_expert_ * sizeof(float), "nemochonk prompt hid");
            gqa_delta_ = (float*) dmalloc(chunk * (size_t) latent_ * sizeof(float), "nemochonk prompt delta");
            gqa_cpu_dev_ =
                (float*) dmalloc(gqa_max_prompt_rows_ * (size_t) latent_ * sizeof(float), "nemochonk prompt cpu latent");
            auto al = [](size_t x) { return (x + 255) & ~size_t(255); };
            size_t o = 0;
            gqa_off_bounds_ = o;
            o = al(o + (size_t) (n_expert_ + 1) * sizeof(int32_t));
            gqa_off_at_up_ = o;
            o = al(o + (size_t) n_expert_ * sizeof(int64_t));
            gqa_off_at_down_ = o;
            o = al(o + (size_t) n_expert_ * sizeof(int64_t));
            gqa_off_tok_ = o;
            o = al(o + chunk * sizeof(int32_t));
            gqa_off_w_ = o;
            o = al(o + chunk * sizeof(float));
            gqa_off_tok_off_ = o;
            o = al(o + (gqa_max_prompt_rows_ + 1) * sizeof(int32_t));
            gqa_off_pos_idx_ = o;
            o = al(o + chunk * sizeof(int32_t));
            gqa_off_pos_w_ = o;
            o = al(o + chunk * sizeof(float));
            gqa_desc_chunk_bytes_ = o;
            gqa_max_chunks_ = (gqa_max_prompt_rows_ * (size_t) n_used_ + chunk - 1) / chunk + 4;
            if (gqa_max_chunks_ < 4) gqa_max_chunks_ = 4;
            gqa_desc_bytes_ = gqa_desc_chunk_bytes_ * gqa_max_chunks_;
            gqa_desc_ = (uint8_t*) dmalloc(gqa_desc_bytes_, "nemochonk prompt gpu descriptors");
            gqa_desc_h_ = (uint8_t*) hmalloc(gqa_desc_bytes_, "nemochonk prompt gpu descriptor staging");
            const char* sten = std::getenv("STRATA_NEMO_STREAM");
            if (sten && sten[0] == '0') stream_on_ = false;
            const char* smu = std::getenv("STRATA_NEMO_STREAM_MIN_USES");
            if (smu && *smu) stream_min_uses_ = std::atoi(smu);
            const char* smb = std::getenv("STRATA_NEMO_STAGE_MB");
            int static_stage_mb = 512;
            int lent_stage_mb = 512;
            {
                size_t free_b = 0, total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                    if (total_b <= (size_t(10) << 30)) {
                        static_stage_mb = 64;
                        lent_stage_mb = 512;
                    } else if (total_b <= (size_t(18) << 30)) {
                        static_stage_mb = 128;
                        lent_stage_mb = 512;
                    } else if (total_b <= (size_t(28) << 30)) {
                        static_stage_mb = 256;
                        lent_stage_mb = 512;
                    }
                } else {
                    (void) cudaGetLastError();
                }
            }
            const int mb_static = smb && *smb ? std::atoi(smb) : static_stage_mb;
            const int mb_lent = smb && *smb ? std::atoi(smb) : lent_stage_mb;
            size_t stride = 0;
            for (const Layer& L : layers_) {
                if (gqa_layer_ok(L) && L.gu2() > 0) {
                    const size_t one = (L.gu2() + L.d_bytes + 255) & ~size_t(255);
                    if (one > stride) stride = one;
                }
            }
            if (stream_on_ && stride > 0 && (mb_static > 0 || mb_lent > 0)) {
                const size_t slots_static = mb_static > 0 ? std::min((size_t) n_expert_, ((size_t) mb_static << 20) / stride) : 0;
                const size_t slots_lent = mb_lent > 0 ? std::min((size_t) n_expert_, ((size_t) mb_lent << 20) / stride) : 0;
                if (slots_static > 0 || slots_lent > 0) {
                    cudaStream_t copy = nullptr;
                    try {
                        ck(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking), "nemochonk copy stream");
                        gqa_copy_bounce_ = hmalloc(2 * stride, "nemochonk copy bounce");
                        std::memset(gqa_copy_bounce_, 0, 2 * stride);
                        ck(cudaEventCreateWithFlags((cudaEvent_t*) &gqa_copy_ev_[0], cudaEventDisableTiming),
                           "nemochonk copy ev0");
                        ck(cudaEventCreateWithFlags((cudaEvent_t*) &gqa_copy_ev_[1], cudaEventDisableTiming),
                           "nemochonk copy ev1");
                        gqa_slot_stride_ = stride;
                        gqa_copy_st_ = (void*) copy;
                        gqa_stage_static_bytes_ = slots_static * stride;
                        gqa_stage_lent_bytes_ = slots_lent * stride;
                        // Actual backing lives inside Engine::prompt_map_ (lent back to the expert cache during
                        // decode on VMM CUDA GPUs; statically allocated inside Engine::alloc() otherwise).
                    } catch (const std::exception& e) {
                        if (gqa_copy_ev_[0]) { (void) cudaEventDestroy((cudaEvent_t) gqa_copy_ev_[0]); gqa_copy_ev_[0] = nullptr; }
                        if (gqa_copy_ev_[1]) { (void) cudaEventDestroy((cudaEvent_t) gqa_copy_ev_[1]); gqa_copy_ev_[1] = nullptr; }
                        if (gqa_copy_bounce_) { hfree(gqa_copy_bounce_); gqa_copy_bounce_ = nullptr; }
                        if (copy) (void) cudaStreamDestroy(copy);
                        gqa_stage_ = nullptr;
                        gqa_stage_slots_ = 0;
                        gqa_slot_stride_ = 0;
                        gqa_stage_static_bytes_ = 0;
                        gqa_stage_lent_bytes_ = 0;
                        std::fprintf(stderr, "strata-poly: nemochonk prompt streaming disabled: %s\n", e.what());
                    }
                }
            }
        }
    }
    caches_ready_ = true;
#endif
}

void Nemochonk::destroy_decode_graphs() {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    for (void*& g : dec_g_) {
        if (g) {
            (void) cudaGraphExecDestroy((cudaGraphExec_t) g);
            g = nullptr;
        }
    }
    dec_g_scratch_ = nullptr;
    dec_g_state_ = nullptr;
    dec_g_failed_ = false;
#endif
}

Nemochonk::~Nemochonk() {
#if defined(STRATA_GPU_METAL)
    metal_destroy();
#elif !defined(STRATA_GPU_SYCL)
    if (split_) (void) cudaSetDevice(device_);
    destroy_decode_graphs();
    if (lm_head_sm120_) {
        q4_lm_head_sm120_destroy(lm_head_sm120_);
        lm_head_sm120_ = nullptr;
    }
    basinkvs_.clear();
    basin_store_.reset();
    if (moe_ev_) cudaEventDestroy((cudaEvent_t) moe_ev_);
    if (gqa_copy_ev_[0]) cudaEventDestroy((cudaEvent_t) gqa_copy_ev_[0]);
    if (gqa_copy_ev_[1]) cudaEventDestroy((cudaEvent_t) gqa_copy_ev_[1]);
    if (h_dec_log_) hfree(h_dec_log_);
    if (h_dec_cpu_) hfree(h_dec_cpu_);
    if (h_prompt_in_) hfree(h_prompt_in_);
    if (h_prompt_out_) hfree(h_prompt_out_);
    if (h_prompt_log_) hfree(h_prompt_log_);
    if (h_route_ids_) hfree(h_route_ids_);
    if (h_route_w_) hfree(h_route_w_);
    if (h_win_tok_off_) hfree(h_win_tok_off_);
    if (h_win_w_) hfree(h_win_w_);
    if (gqa_desc_h_) hfree(gqa_desc_h_);
    if (gqa_copy_bounce_) hfree(gqa_copy_bounce_);
    if (gqa_copy_st_) cudaStreamDestroy(cs(gqa_copy_st_));
#endif
}

void Nemochonk::prepare_lm_head() {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (!q4_lm_head_sm120_enabled() || !output_.p || output_.scale != 1.0f) return;
    if (output_.n_in <= 0 || output_.n_out <= 0 || (output_.n_in & 255) != 0) return;
    const int t = (int) output_.type;
    const size_t est = q4_lm_head_sm120_estimate_bytes(t, output_.n_in, output_.n_out);
    if (est == 0) return;
    sync_st("nemochonk lm head sm120");
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    if (vram_physical_) free_b = sizing_free_bytes(free_b);
    constexpr size_t kGuardBytes = size_t(512) << 20;
    if (free_b < est + kGuardBytes) {
        std::fprintf(stderr,
                     "strata-poly: nemochonk: STRATA_POLY_LM_HEAD_SM120=1 skipped (need %.0f MiB + 512 MiB guard, %.0f MiB free)\n",
                     est / 1048576.0, free_b / 1048576.0);
        return;
    }
    lm_head_sm120_ = q4_lm_head_sm120_create(t, output_.p, output_.n_in, output_.n_out);
    if (lm_head_sm120_) {
        std::fprintf(stderr,
                     "strata-poly: nemochonk: STRATA_POLY_LM_HEAD_SM120=1 active (type=%d, %dx%d, %.1f MiB bit-plane)\n",
                     t, output_.n_out, output_.n_in, q4_lm_head_sm120_bytes(lm_head_sm120_) / 1048576.0);
    }
#endif
}

#if !defined(STRATA_GPU_METAL)
bool Nemochonk::try_bitplane_picks(const float* h, int rows, Likeliest* out) {
#if !defined(STRATA_GPU_SYCL)
    if (!lm_head_sm120_ || !h || !out || rows < 1 || rows > 16 || opt_.dump || output_.scale != 1.0f) return false;
    kernels::native_quantize_q8_1(h, xq_, output_.n_in * rows, 1, st_);
    return q4_lm_head_sm120_pick_likeliest(lm_head_sm120_, xq_, rows, out, st_);
#else
    (void) h; (void) rows; (void) out;
    return false;
#endif
}
#endif

void Nemochonk::on_prompt_mapped() {
    stage_layer_ = -1;
}

#if !defined(STRATA_GPU_METAL)
bool Nemochonk::ro_verify_supported() const {
#if defined(STRATA_GPU_SYCL)
    return false;
#else
    static const bool ro_en = [] {
        const char* v = std::getenv("STRATA_NEMO_RO_VERIFY");
        return !(v && v[0] == '0');
    }();
    if (!ro_en || n_gdp_ <= 0 || opt_.window <= 1) return false;
    if (split_ || next_ || pass_) return false;
    return true;
#endif
}
#endif

int Nemochonk::custom_burst_cap() const {
#if defined(STRATA_GPU_METAL)
    return 0;
#else
    if (!ro_verify_supported() || opt_.dump || opt_.batch > 0) return 0;
    return std::min({31, rows_, kStageRows - 1});
#endif
}

#if !defined(STRATA_GPU_METAL)
bool Nemochonk::ro_verify_active(int t) const {
    if (bound_ != 0) return false;
    return ro_verify_supported() && ro_buf_ != nullptr && t >= 2 && t <= ro_max_rows_ && !rows_of_ && !in_read_;
}

void Nemochonk::alloc_ro_verify() {
#if !defined(STRATA_GPU_SYCL)
    if (!ro_verify_supported() || ro_buf_ != nullptr) return;
    ro_layers_ = 0;
    for (int il = 0; il < n_layer_; ++il) {
        Block& B = blocks_[(size_t) il];
        if (runs(il) && B.mixer == Mixer::kGdp) B.ro_idx = ro_layers_++;
        else B.ro_idx = -1;
    }
    if (ro_layers_ <= 0) return;
    const int cap = std::max(opt_.window, custom_burst_cap());
    ro_max_rows_ = std::min({cap, rows_, kStageRows - 1});
    if (ro_max_rows_ < 2) {
        ro_layers_ = 0;
        return;
    }
    const size_t h = (size_t) gdp_heads_, d = (size_t) gdp_dim_, v = (size_t) gdp_v_dim_, r = (size_t) gdp_r_;
    const size_t row_floats = h * d + r * h * d + r * h * v + h + r * h;
    ro_layer_floats_ = (size_t) ro_max_rows_ * row_floats;
    ro_buf_ = (float*) dmalloc((size_t) ro_layers_ * ro_layer_floats_ * sizeof(float), "nemochonk ro verify");
#endif
}

void Nemochonk::commit_ro_verify(int n) {
#if defined(STRATA_GPU_SYCL)
    (void) n;
#else
    if (n <= 0 || n > ro_max_rows_ || !ro_buf_) throw std::logic_error("nemochonk: invalid commit_ro_verify");
    const size_t h = (size_t) gdp_heads_, d = (size_t) gdp_dim_, v = (size_t) gdp_v_dim_, r = (size_t) gdp_r_;
    const size_t q_channels = h * d, k_channels = r * h * d, v_channels = r * h * v;
    const size_t mr = (size_t) ro_max_rows_;
    float* kc = gdp_conv_;
    float* vc = kc + (size_t) n * k_channels;
    for (int il = 0; il < n_layer_; ++il) {
        Block& B = blocks_[(size_t) il];
        if (B.ro_idx < 0) continue;
        const float* base = ro_buf_ + (size_t) B.ro_idx * ro_layer_floats_;
        const float* rq = base;
        const float* rk = rq + mr * q_channels;
        const float* rv = rk + mr * k_channels;
        const float* ra = rv + mr * v_channels;
        const float* rb = ra + mr * h;
        const float* conv_w = fp(B.conv1d);
        nemochonk::gdp_conv3_silu_rows(
            rq, rk, rv, B.conv_state, B.conv_state + 3 * q_channels, B.conv_state + 3 * (q_channels + k_channels),
            conv_w, conv_w + 4 * q_channels, conv_w + 4 * (q_channels + k_channels), nullptr, kc, vc, (int) q_channels,
            (int) k_channels, (int) v_channels, n, false, st_);
        nemochonk::l2_norm_rows(kc, n * (int) (r * h), (int) d, 1e-6f, 1.0f, st_);
        nemochonk::gdp_recurrence(nullptr, kc, vc, ra, rb, fp(B.ssm_dt), fp(B.ssm_a), B.gdp_state, nullptr, n,
                                  (int) h, (int) d, (int) v, (int) r, 1e-6f, st_, nullptr, 0, 0, false);
    }
#endif
}
#endif

int Nemochonk::max_draft_vram_experts() const {
    if (const char* v = std::getenv("STRATA_NEMO_DRAFT_EXPERTS")) {
        if (*v) return std::max(0, std::atoi(v));
    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (!draft_ || (int) layers_.size() <= n_layer_) return -1;
    const Layer& Ld = layers_[(size_t) n_layer_];
    if (Ld.slot_bytes <= (size_t(3) << 20)) return -1;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b <= (size_t(12) << 30)) return 16;
    (void) cudaGetLastError();
#endif
    return -1;
}

size_t Nemochonk::prompt_extra_bytes(bool lends) const {
    return lends ? gqa_stage_lent_bytes_ : gqa_stage_static_bytes_;
}

void Nemochonk::set_prompt_extra(void* p, size_t bytes) {
    gqa_stage_ = p;
    const size_t slots = (p && gqa_slot_stride_ > 0) ? (bytes / gqa_slot_stride_) : 0;
    gqa_stage_slots_ = slots;
    stage_layer_ = -1;
    stage_slot_exp_.assign(slots, -1);
    stage_slot_epoch_.assign(slots, -1);
}

void Nemochonk::assign_scratch() {
#if defined(STRATA_GPU_METAL)
    metal_assign_scratch();
#elif defined(STRATA_GPU_SYCL)
#else
    const size_t n = (size_t) buf_rows_;
    const size_t e = (size_t) n_embd_;
    auto fb = [&](size_t count) { return fbuf(count); };
    shortcut_ = fb(n * e);
    if (n_gdp_ > 0) {
        const size_t h = (size_t) gdp_heads_, d = (size_t) gdp_dim_, v = (size_t) gdp_v_dim_, r = (size_t) gdp_r_;
        gdp_q_ = fb(n * h * d);
        gdp_k_ = fb(n * r * h * d);
        gdp_v_ = fb(n * r * h * v);
        gdp_conv_ = fb(n * (size_t) gdp_channels_);
        gdp_gate_ = fb(n * h * v);
        gdp_alpha_ = fb(n * h);
        gdp_beta_ = fb(n * r * h);
        gdp_o_ = fb(n * h * v);
        gdp_out_ = fb(n * h * v);
    }
    if (has_attn_) {
        const size_t hd = (size_t) n_head_attn_ * (size_t) head_dim_;
        const size_t kvd = (size_t) n_kv_attn_ * (size_t) head_dim_;
        q_ = fb(n * hd);
        k_ = fb(n * kvd);
        v_ = fb(n * kvd);
        att_ = fb(n * hd);
        att_part_ = fb((size_t) n_head_attn_ * 32 * ((size_t) head_dim_ + 2));
        if (basinkv_on()) {
            const int res_max = std::max(opt_.basinkv_resident, basin_stage_rows_);
            basin_score_floats_ = std::max<size_t>(
                strata::poly::attend_split_floats(basin_chunk_, n_head_attn_, std::max<int>((int) n, 64), head_dim_),
                (size_t) n * (size_t) n_head_attn_ * (size_t) res_max);
            basin_score_ = fb(basin_score_floats_);
            awork_ = fb(n * hd);
            part_out_ = fb(n * hd);
            part_ml_ = fb(4 * n * (size_t) n_head_attn_);
        } else {
            idx_k_ = fb(n * (size_t) idx_dim_);
            idx_q_ = fb(n * (size_t) idx_heads_ * (size_t) idx_dim_);
            idx_w_ = fb(n * (size_t) idx_heads_);
            sel_ = (int32_t*) fb(n * (size_t) idx_top_k_);
            int want_score_rows = buf_rows_ < kStageRows ? 16 : 64;
            if (const char* v = std::getenv("STRATA_NEMO_SCORE_ROWS")) {
                const int x = std::atoi(v);
                if (x >= 1 && x <= 256) want_score_rows = x;
            }
            score_rows_ = (int) std::max<size_t>(1, std::min<size_t>(n, (size_t) want_score_rows));
            score_ = fb((size_t) score_rows_ * (size_t) opt_.max_context);
        }
    }
    if (n_moe_ > 0) {
        latent_in_ = fb(n * (size_t) latent_);
        latent_out_ = fb(n * (size_t) latent_);
        dec_rl_lat_ = fb((size_t) n_expert_ + (size_t) latent_);
        hid_ = fb((size_t) n_ff_expert_);
        expert_out_ = fb((size_t) latent_);
        const size_t xl = (kernels::native_q8_1_bytes(latent_) + 3) / 4;
        const int widest_q8 = std::max({n_ff_expert_, n_ff_shexp_, n_ff_, n_embd_});
        const size_t xh = (kernels::native_q8_1_bytes(widest_q8) + 3) / 4;
        xq_lat_ = (void*) fb(xl);
        xq_hid_ = (void*) fb(xh);
        xq_short_ = (void*) fb((kernels::native_q8_1_bytes(n_embd_) + 3) / 4);
        dec_hid_ = fb((size_t) n_used_ * (size_t) n_ff_expert_);
        dec_out_ = fb((size_t) n_used_ * (size_t) latent_);
        dec_hid_q8_ = (void*) fb(((size_t) n_used_ * kernels::native_q8_1_bytes(n_ff_expert_) + 3) / 4);
        lat_cpu_dev_ = fb((size_t) latent_);
    }
#endif
}

std::string Nemochonk::row_format_tag() const {
    if (basinkv_on()) {
        const BasinKvPool* pool = basinkv_of(0);
        const BasinHostQuant hq = pool ? pool->config().host_quant : basinkv_parse_host_quant(opt_.basinkv_kv_quant);
        const uint64_t seed = pool ? pool->config().wht_seed : BasinKvConfig{}.wht_seed;
        return "nemochonk:basinkv:v1:" + std::string(basinkv_host_quant_name(hq)) + ":seed=" + std::to_string(seed);
    }
    return kv_q8_ ? "nemochonk-q8kv-gdr-v1" : "nemochonk-fp16kv-gdr-v1";
}

size_t Nemochonk::card_row_bytes() const {
    size_t card_attn = 0;
    for (size_t il = 0; il < mixer_of_.size(); ++il) {
        if (runs((int) il) && mixer_of_[il] == Mixer::kAttn) ++card_attn;
    }
    if (card_attn == 0) return 0;
    if (basinkv_on()) {
        const BasinKvPool* pool = basinkv_of(0);
        const BasinHostQuant hq = pool ? pool->config().host_quant : basinkv_parse_host_quant(opt_.basinkv_kv_quant);
        return card_attn * basinkv_packed_row_bytes(n_kv_attn_, head_dim_, hq);
    }
    const size_t kv_dim = (size_t) n_kv_attn_ * (size_t) head_dim_;
    const size_t kv_row = kv_q8_ ? kv_dim + kv_dim / 32 * sizeof(uint16_t) : kv_dim * sizeof(uint16_t);
    const size_t idx_row = (size_t) idx_dim_ * sizeof(uint16_t);
    return card_attn * (2 * kv_row + idx_row);
}

bool Nemochonk::prepare_save_rows(int64_t end) {
    if (!basinkv_on() || !basin_store_) return true;
    return basinkv_prepare_save(basin_store_.get(), basinkv_cur(), end, st_);
}

void Nemochonk::reserve_cold(const int* seqs, const int* tokens, int n) {
    basinkv_reserve_cold(basin_store_.get(), [this](int s) { return basinkv_of(s); },
                         [this](int s) { return seq_pos(s); }, seqs, tokens, n, st_);
}

std::vector<int32_t> Nemochonk::take_lost_blocks() {
    return basin_store_ ? basin_store_->take_lost() : std::vector<int32_t>{};
}

void Nemochonk::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
#if defined(STRATA_GPU_METAL)
    metal_save_card_rows(first, n, dst);
#elif defined(STRATA_GPU_SYCL)
    (void) first; (void) n; (void) dst;
#else
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    if (!has_attn_ || n == 0) return;
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
    if (basinkv_on()) {
        BasinKvPool* pool = basinkv_cur();
        if (!pool) return;
        if (basin_store_ && !basinkv_prepare_save(basin_store_.get(), pool, first + n, st_))
            throw KvFull("BasinKV paged cold pool is full while saving rows");
        const size_t layer_bytes = (size_t) n * pool->packed_row_bytes();
        for (const Block& B : blocks_) {
            if (B.basin_layer < 0) continue;
            pool->pad_zeros_to(B.basin_layer, (int32_t) (first + n), st_);
            pool->export_rows_packed(B.basin_layer, (int32_t) first, (int32_t) n, dst, st_);
            dst += layer_bytes;
        }
        return;
    }
    const size_t kv_dim = (size_t) n_kv_attn_ * (size_t) head_dim_;
    const size_t idx_row = (size_t) idx_dim_ * sizeof(uint16_t);
    const size_t idx_bytes = (size_t) n * idx_row;
    const size_t kv_row = kv_q8_ ? kv_dim + kv_dim / 32 * sizeof(uint16_t) : kv_dim * sizeof(uint16_t);
    const size_t kv_bytes = (size_t) n * kv_row;
    const size_t codes_bytes = (size_t) n * kv_dim, scales_bytes = (size_t) n * (kv_dim / 32) * sizeof(uint16_t);
    const auto save = [&](const void* src, size_t bytes) {
        ck(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost), "save rows");
        dst += bytes;
    };
    for (const Block& B : blocks_) {
        if (kv_q8_) {
            if (!B.k_codes) continue;
            save(B.k_codes + (size_t) first * kv_dim, codes_bytes);
            save((const uint8_t*) B.k_scales + (size_t) first * (kv_dim / 32) * sizeof(uint16_t), scales_bytes);
            save(B.v_codes + (size_t) first * kv_dim, codes_bytes);
            save((const uint8_t*) B.v_scales + (size_t) first * (kv_dim / 32) * sizeof(uint16_t), scales_bytes);
        } else {
            if (!B.k_cache) continue;
            save((const uint8_t*) B.k_cache + (size_t) first * kv_row, kv_bytes);
            save((const uint8_t*) B.v_cache + (size_t) first * kv_row, kv_bytes);
        }
        save((const uint8_t*) B.idx_keys + (size_t) first * idx_row, idx_bytes);
    }
#endif
}

void Nemochonk::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
#if defined(STRATA_GPU_METAL)
    metal_load_card_rows(src, from, count, first, n);
#elif defined(STRATA_GPU_SYCL)
    (void) src; (void) from; (void) count; (void) first; (void) n;
#else
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    if (!has_attn_ || n == 0) return;
    ck(cudaStreamSynchronize(cs(st_)), "load rows");
    if (basinkv_on()) {
        BasinKvPool* pool = basinkv_cur();
        if (!pool) return;
        if (basin_store_) {
            int32_t mtp_layer = -1;
            for (size_t bi = 0; bi < blocks_.size(); ++bi) {
                if ((int) bi == n_layer_ && blocks_[bi].basin_layer >= 0) {
                    mtp_layer = blocks_[bi].basin_layer;
                    break;
                }
            }
            basinkv_prepare_import(basin_store_.get(), pool, first, n, mtp_layer, st_);
        }
        const size_t rbytes = pool->packed_row_bytes();
        const size_t layer_all = (size_t) count * rbytes;
        const size_t skip = (size_t) (first - from) * rbytes;
        for (size_t bi = 0; bi < blocks_.size(); ++bi) {
            const Block& B = blocks_[bi];
            if (B.basin_layer < 0) continue;
            if ((int) bi == n_layer_) pool->pad_zeros_to(B.basin_layer, (int32_t) first, st_);
            pool->import_rows_packed(B.basin_layer, src + skip, (int32_t) first, (int32_t) n, st_);
            src += layer_all;
        }
        return;
    }
    const size_t kv_dim = (size_t) n_kv_attn_ * (size_t) head_dim_;
    const size_t idx_row = (size_t) idx_dim_ * sizeof(uint16_t);
    const size_t idx_all = (size_t) count * idx_row;
    const size_t idx_skip = (size_t) (first - from) * idx_row;
    const size_t idx_bytes = (size_t) n * idx_row;
    const size_t kv_row = kv_q8_ ? kv_dim + kv_dim / 32 * sizeof(uint16_t) : kv_dim * sizeof(uint16_t);
    const size_t kv_all = (size_t) count * kv_row;
    const size_t kv_skip = (size_t) (first - from) * kv_row;
    const size_t kv_bytes = (size_t) n * kv_row;
    const size_t codes_all = (size_t) count * kv_dim, codes_skip = (size_t) (first - from) * kv_dim;
    const size_t codes_bytes = (size_t) n * kv_dim;
    const size_t scales_all = (size_t) count * (kv_dim / 32) * sizeof(uint16_t);
    const size_t scales_skip = (size_t) (first - from) * (kv_dim / 32) * sizeof(uint16_t);
    const size_t scales_bytes = (size_t) n * (kv_dim / 32) * sizeof(uint16_t);
    const auto load = [&](void* dst, const uint8_t* at, size_t bytes) {
        ck(cudaMemcpy(dst, at, bytes, cudaMemcpyHostToDevice), "load rows");
    };
    for (Block& B : blocks_) {
        if (kv_q8_) {
            if (!B.k_codes) continue;
            load(B.k_codes + (size_t) first * kv_dim, src + codes_skip, codes_bytes);
            src += codes_all;
            load((uint8_t*) B.k_scales + (size_t) first * (kv_dim / 32) * sizeof(uint16_t), src + scales_skip,
                 scales_bytes);
            src += scales_all;
            load(B.v_codes + (size_t) first * kv_dim, src + codes_skip, codes_bytes);
            src += codes_all;
            load((uint8_t*) B.v_scales + (size_t) first * (kv_dim / 32) * sizeof(uint16_t), src + scales_skip,
                 scales_bytes);
            src += scales_all;
        } else {
            if (!B.k_cache) continue;
            load((uint8_t*) B.k_cache + (size_t) first * kv_row, src + kv_skip, kv_bytes);
            src += kv_all;
            load((uint8_t*) B.v_cache + (size_t) first * kv_row, src + kv_skip, kv_bytes);
            src += kv_all;
        }
        load((uint8_t*) B.idx_keys + (size_t) first * idx_row, src + idx_skip, idx_bytes);
        src += idx_all;
    }
#endif
}

void Nemochonk::save_layer(int il, int64_t pos, uint8_t* dst) {
#if defined(STRATA_GPU_METAL)
    metal_save_layer(il, pos, dst);
#elif defined(STRATA_GPU_SYCL)
    (void) il; (void) pos; (void) dst;
#else
    (void) pos;
    const Block& B = blocks_[(size_t) il];
    if (B.state_len == 0 || !state_) return;
    ck(cudaMemcpyAsync(dst + B.state_off * sizeof(float), state_ + B.state_off, B.state_len * sizeof(float),
                       cudaMemcpyDeviceToHost, cs(st_)),
       "save state");
#endif
}

void Nemochonk::save_extra_only(uint8_t* dst) {
    (void) dst;
    // NemoChonk keeps all recurrent state in state_ (extra_bytes() == 0); join pending BasinKV lookahead cleanly
    // so stream state is quiescent if a caller snapshots extra state directly.
    if (BasinKvPool* pool = basinkv_cur()) pool->join_all_pending(st_);
}

bool Nemochonk::burst_needs_extra(int t) const {
    // No extra byte payload (extra_bytes() == 0); BasinKV rollback is handled by on_keep_truncate()/on_after_keep().
    return extra_bytes() > 0 && t > 0;
}

void Nemochonk::load_extra(const uint8_t* src, int64_t pos) {
    (void) src;
    if (BasinKvPool* pool = basinkv_cur()) pool->truncate_all((int32_t) pos, st_);
}

void Nemochonk::on_reset() {
    if (BasinKvPool* pool = basinkv_cur()) pool->reset_all(st_);
}

void Nemochonk::on_copy_seq(int from, int to) {
    if (from == to) return;
    BasinKvPool* src = basinkv_of(from);
    BasinKvPool* dst = basinkv_of(to);
    if (src && dst) dst->copy_from(*src, st_);
}

void Nemochonk::on_keep_truncate(int64_t new_pos, int, int) {
    BasinKvPool* pool = basinkv_cur();
    if (!pool) return;
    for (int il = 0; il < n_layer_; ++il) {
        if (runs(il) && blocks_[(size_t) il].basin_layer >= 0)
            pool->truncate_layer(blocks_[(size_t) il].basin_layer, (int32_t) new_pos, st_);
    }
}

void Nemochonk::on_after_keep(int64_t new_pos) {
    BasinKvPool* pool = basinkv_cur();
    if (!pool || !draft_ || (int) blocks_.size() <= n_layer_) return;
    const int bl = blocks_[(size_t) n_layer_].basin_layer;
    if (bl >= 0) pool->truncate_layer(bl, (int32_t) new_pos, st_);
}

void Nemochonk::on_before_capture() {
    for (auto& p : basinkvs_)
        if (p) p->join_all_pending(st_);
}

void Nemochonk::on_end_capture() {
    for (auto& p : basinkvs_)
        if (p) p->join_bg_in_capture(st_);
}

void Nemochonk::on_graph_launch() {
    if (step_launch_seqs_ && step_launch_n_ > 0) {
        for (int i = 0; i < step_launch_n_; ++i) {
            if (BasinKvPool* p = basinkv_of(step_launch_seqs_[i])) {
                p->join_all_pending(st_);
                p->mark_device_state_dirty();
            }
        }
    } else if (BasinKvPool* p = basinkv_cur()) {
        p->join_all_pending(st_);
        p->mark_device_state_dirty();
    }
}

// ---------------------------------------------------------------- forward

void Nemochonk::layer_head(Layer& L, int il, int n) {
#if defined(STRATA_GPU_METAL)
    metal_layer_head(L, il, n);
#elif defined(STRATA_GPU_SYCL)
    (void) L; (void) il; (void) n;
#else
    if (n <= 0) return;
    const bool prof = nprof().mode != 0;
    const bool ps = nprof().mode == 1;
    const double host_start = prof ? nemo_now_ms() : 0.0;
    double t0 = host_start;
    auto mark = [&](int slot) {
        if (!prof) return;
        if (ps) nemo_profile_sync(cs(st_));
        const double t1 = nemo_now_ms();
        nemo_prof_add(slot, t1 - t0);
        t0 = t1;
    };
    Block& B = blocks_[(size_t) il];
    decode_shared_done_ = false;
    static const bool dec_graphs_on = [] {
        const char* v = std::getenv("STRATA_NEMO_DEC_GRAPHS");
        return v && v[0] == '1';
    }();
    const bool use_dec_graph =
        dec_graphs_on && opt_.graphs && !opt_.dump && !split_ && n == 1 && !snap_bits_ && !ro_verify_ &&
        bound_ == 0 && !prof && !basinkv_on() && B.mixer == Mixer::kGdp && !dec_g_failed_;
    if (use_dec_graph) {
        if (dec_g_scratch_ != scratch_ || dec_g_state_ != state_) destroy_decode_graphs();
        if (dec_g_.size() < blocks_.size()) dec_g_.assign(blocks_.size(), nullptr);
    }
    auto run_or_capture = [&](void*& slot, auto&& fn) {
        if (slot) {
            ck(cudaGraphLaunch((cudaGraphExec_t) slot, cs(st_)), "nemochonk dec graph launch");
            return;
        }
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cs(st_), &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
            fn();
            return;
        }
        quiesce_swaps_for_capture();
        cudaGraph_t g = nullptr;
        if (cudaStreamBeginCapture(cs(st_), cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            (void) cudaGetLastError();
            dec_g_failed_ = true;
            fn();
            return;
        }
        try {
            fn();
        } catch (...) {
            if (cudaStreamEndCapture(cs(st_), &g) == cudaSuccess && g) (void) cudaGraphDestroy(g);
            (void) cudaGetLastError();
            throw;
        }
        const cudaError_t ee = cudaStreamEndCapture(cs(st_), &g);
        if (ee != cudaSuccess || !g) {
            if (g) (void) cudaGraphDestroy(g);
            (void) cudaGetLastError();
            dec_g_failed_ = true;
            fn();
            return;
        }
        cudaGraphExec_t exec = nullptr;
        const cudaError_t ie = cudaGraphInstantiateWithFlags(&exec, g, 0);
        (void) cudaGraphDestroy(g);
        if (ie != cudaSuccess || !exec) {
            (void) cudaGetLastError();
            dec_g_failed_ = true;
            fn();
            return;
        }
        slot = (void*) exec;
        dec_g_scratch_ = scratch_;
        dec_g_state_ = state_;
        ck(cudaGraphLaunch(exec, cs(st_)), "nemochonk dec graph first launch");
    };

    // Whole-layer CUDA Graph for dense/none GDP layers (n == 1): 11-12 WDDM kernel launches -> 1 graph launch.
    if (use_dec_graph && B.ffn != Ffn::kMoe) {
        run_or_capture(dec_g_[(size_t) il], [&]() {
            nemochonk::hc3_pre_norm(r_, fp(B.hc_attn_read), fp(L.attn_norm), nullptr, nullptr, xn_, nullptr, xq_,
                                    n_embd_, 1, rms_eps_, st_);
            gdp_layer(B, il, 1);
            if (B.ffn == Ffn::kNone) {
                nemochonk::hc3_write(r_, fp(B.hc_attn_mix), fp(B.hc_attn_write), ao_, n_embd_, 1, st_);
            } else {
                nemochonk::hc3_write_ffn_norm(r_, fp(B.hc_attn_mix), fp(B.hc_attn_write), ao_, fp(B.hc_ffn_read),
                                              fp(L.ffn_norm), xn_, xq_, n_embd_, 1, rms_eps_, st_);
                dense_ffn(B, il, 1);
                nemochonk::hc3_write(r_, fp(B.hc_ffn_mix), fp(B.hc_ffn_write), fo_, n_embd_, 1, st_);
            }
        });
        hip_xn_f16_rows_ = 0;
        return;
    }

    // Pre-mixer read (and the shortcut read from the same streams, while they are still pre-mixer), fused with the
    // RMS norm(s).
    if (B.ffn == Ffn::kMoe)
        nemochonk::hc3_pre_norm(r_, fp(B.hc_attn_read), fp(L.attn_norm), fp(B.hc_moe_read), fp(B.ffn_pre_exp_norm),
                                xn_, shortcut_, xq_, n_embd_, n, rms_eps_, st_, n == 1 ? xq_short_ : nullptr);
    else
        nemochonk::hc3_pre_norm(r_, fp(B.hc_attn_read), fp(L.attn_norm), nullptr, nullptr, xn_, nullptr, xq_, n_embd_,
                                n, rms_eps_, st_);
    mark(0);
    if (B.ffn == Ffn::kMoe) {
        // The router logits (and, for one row, the latent input) depend only on the pre-mixer shortcut, so queue
        // them before the mixer and let the CPU route and run the uncached experts while the card runs the mixer
        // and shared expert.  A prompt chunk reads its logits from pinned memory and waits on this event, not on
        // the whole stream.
        Layer& Lm = layers_[(size_t) il];
        if (n == 1) {
            bool routed_latent = false;
            if (Lm.gate_inp.type == 0 && Lm.gate_inp.scale == 1.0f && B.latent_down.type == kTypeQ8_0 &&
                B.latent_down.scale == 1.0f)
                routed_latent = nemochonk::decode_router_latent(
                    Lm.gate_inp.p, B.latent_down.p, shortcut_, xq_short_, dec_rl_lat_, n_embd_, n_expert_, latent_,
                    st_);
            if (!routed_latent) {
                lin(Lm.gate_inp, shortcut_, dec_rl_lat_, 1);
                lin(B.latent_down, shortcut_, dec_rl_lat_ + n_expert_, 1, xq_short_);
            }
            ck(cudaMemcpyAsync(h_dec_log_, dec_rl_lat_, ((size_t) n_expert_ + (size_t) latent_) * sizeof(float),
                               cudaMemcpyDeviceToHost, cs(st_)),
               "router and latent");
            ck(cudaEventRecord((cudaEvent_t) moe_ev_, cs(st_)), "moe ready");
            flush_gpu_queue(st_);
            if (use_dec_graph) {
                // Segment B CUDA Graph for MoE GDP layers: quantize latent + full GDP mixer + hc3_write_ffn_norm +
                // shared expert (11 launches -> 1 graph launch), keeping moe_ev_ router/latent D2H overlap intact.
                run_or_capture(dec_g_[(size_t) il], [&]() {
                    kernels::native_quantize_q8_1(dec_rl_lat_ + n_expert_, xq_lat_, latent_, 1, st_);
                    gdp_layer(B, il, 1);
                    nemochonk::hc3_write_ffn_norm(r_, fp(B.hc_attn_mix), fp(B.hc_attn_write), ao_, fp(B.hc_ffn_read),
                                                  fp(L.ffn_norm), xn_, xq_, n_embd_, 1, rms_eps_, st_);
                    lin(Lm.sh_up, xn_, h_, 1, xq_);
                    if (float_matrix(Lm.sh_down.type)) {
                        nemochonk::sqrelu_clamp(h_, h_, n_ff_shexp_, 16.0f, st_);
                        lin(Lm.sh_down, h_, fo_, 1);
                    } else {
                        nemochonk::sqrelu_q8_1(h_, xq_hid_, n_ff_shexp_, 16.0f, st_);
                        lin(Lm.sh_down, h_, fo_, 1, xq_hid_);
                    }
                });
                hip_xn_f16_rows_ = 0;
                decode_shared_done_ = true;
                decode_wrote_hc3_ = false;
                moe_ffn(B, il, 1);
                if (!decode_wrote_hc3_)
                    nemochonk::hc3_write(r_, fp(B.hc_ffn_mix), fp(B.hc_ffn_write), fo_, n_embd_, 1, st_, h_);
                return;
            }
            kernels::native_quantize_q8_1(dec_rl_lat_ + n_expert_, xq_lat_, latent_, 1, st_);
        } else if (n < 64) {
            // MTP verify window / small batch (1 < n < 64): queue router logits and latent projection before
            // the mixer and copy both to pinned host memory behind moe_ev_, overlapping with the mixer + shared
            // expert, and quantize latent_in_ once for all cached GPU experts.
            lin(Lm.gate_inp, shortcut_, rl_, n);
            lin(B.latent_down, shortcut_, latent_in_, n);
            ck(cudaMemcpyAsync(h_prompt_log_, rl_, (size_t) n * (size_t) n_expert_ * sizeof(float),
                               cudaMemcpyDeviceToHost, cs(st_)),
               "win router");
            ck(cudaMemcpyAsync(h_prompt_in_, latent_in_, (size_t) n * (size_t) latent_ * sizeof(float),
                               cudaMemcpyDeviceToHost, cs(st_)),
               "win latent");
            ck(cudaEventRecord((cudaEvent_t) moe_ev_, cs(st_)), "win moe ready");
            flush_gpu_queue(st_);
            // Rows are contiguous and latent_ is a multiple of 32, so quantize as one flat vector
            // (native_quantize_q8_1 caps ncols at 32 while 1 < n < 64 reaches up to 63).
            kernels::native_quantize_q8_1(latent_in_, xq_lat_win_, latent_ * n, 1, st_);
        } else {
            // Queue router AND latent_down + pinned D2H before the mixer behind moe_ev_, so moe_ffn() never stalls
            // the GPU stream waiting for mixer + shared expert to finish before launching CPU experts and PCIe copies.
            lin(Lm.gate_inp, shortcut_, rl_, n);
            lin(B.latent_down, shortcut_, latent_in_, n);
            if (route_gpu_) {
                nemochonk::moe_route(rl_, fp(B.probs_b_dev), d_route_ids_, d_route_w_, n, n_expert_, n_used_,
                                     kMinWeightSum, w_scale_, w_norm_ ? 1 : 0, st_);
                ck(cudaMemcpyAsync(h_route_ids_, d_route_ids_, (size_t) n * (size_t) n_used_ * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, cs(st_)),
                   "router ids");
                ck(cudaMemcpyAsync(h_route_w_, d_route_w_, (size_t) n * (size_t) n_used_ * sizeof(float),
                                   cudaMemcpyDeviceToHost, cs(st_)),
                   "router weights");
            } else {
                ck(cudaMemcpyAsync(h_prompt_log_, rl_, (size_t) n * (size_t) n_expert_ * sizeof(float),
                                   cudaMemcpyDeviceToHost, cs(st_)),
                   "router");
            }
            ck(cudaMemcpyAsync(h_prompt_in_, latent_in_, (size_t) n * (size_t) latent_ * sizeof(float),
                               cudaMemcpyDeviceToHost, cs(st_)),
               "latent input");
            ck(cudaEventRecord((cudaEvent_t) moe_ev_, cs(st_)), "router");
        }
    }
    if (B.mixer == Mixer::kGdp) {
        gdp_layer(B, il, n);
    } else {
        attn_layer(B, il, n, pos_);
    }
    mark(1);

    if (B.ffn == Ffn::kNone) {
        nemochonk::hc3_write(r_, fp(B.hc_attn_mix), fp(B.hc_attn_write), ao_, n_embd_, n, st_);
        if (prof) {
            nemo_prof_add(22, nemo_now_ms() - host_start);
            nemo_prof_frame(n);
        }
        return;
    }
    nemochonk::hc3_write_ffn_norm(r_, fp(B.hc_attn_mix), fp(B.hc_attn_write), ao_, fp(B.hc_ffn_read), fp(L.ffn_norm),
                                  xn_, xq_, n_embd_, n, rms_eps_, st_);
    mark(2);
    decode_wrote_hc3_ = false;
    if (B.ffn == Ffn::kDense) dense_ffn(B, il, n);
    else moe_ffn(B, il, n);
    mark(3);
    if (B.ffn == Ffn::kMoe && n == 1) {
        if (!decode_wrote_hc3_)
            nemochonk::hc3_write(r_, fp(B.hc_ffn_mix), fp(B.hc_ffn_write), fo_, n_embd_, n, st_, h_);
    } else {
        nemochonk::hc3_write(r_, fp(B.hc_ffn_mix), fp(B.hc_ffn_write), fo_, n_embd_, n, st_);
    }
    mark(4);
    if (prof) {
        nemo_prof_add(22, nemo_now_ms() - host_start);
        nemo_prof_frame(n);
    }
#endif
}

void Nemochonk::layer_tail(Layer&, int, int) {}

void Nemochonk::output_rows(int first, int rows, float* h) {
#if defined(STRATA_GPU_METAL)
    metal_output_rows(first, rows, h);
#elif defined(STRATA_GPU_SYCL)
    (void) first; (void) rows; (void) h;
#else
    const bool prof = nprof().mode != 0;
    const double t0 = prof ? nemo_now_ms() : 0.0;
    nemochonk::hc3_head_norm(r_ + (size_t) first * (size_t) streams() * (size_t) n_embd_, fp(hc_head_read_),
                             fp(out_norm_), h, n_embd_, rows, rms_eps_, st_);
    if (prof) {
        if (nprof().mode == 1) nemo_profile_sync(cs(st_));
        nemo_prof_add(18, nemo_now_ms() - t0);
    }
#endif
}

void Nemochonk::dense_ffn(const Block& B, int il, int n) {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    (void) B; (void) il; (void) n;
#else
    (void) il;
    const bool prof = nprof().mode == 1;
    double t0 = prof ? nemo_now_ms() : 0.0;
    lin(B.ffn_up, xn_, h_, n, xq_);
    if (n == 1) {
        if (float_matrix(B.ffn_down.type)) {
            nemochonk::sqrelu_clamp(h_, h_, n_ff_, 16.0f, st_);
            lin(B.ffn_down, h_, fo_, 1);
        } else {
            nemochonk::sqrelu_q8_1(h_, xq_hid_, n_ff_, 16.0f, st_);
            lin(B.ffn_down, h_, fo_, 1, xq_hid_);
        }
    } else {
        nemochonk::sqrelu_clamp(h_, h_, n * n_ff_, 16.0f, st_);
        lin(B.ffn_down, h_, fo_, n);
    }
    if (prof) {
        nemo_profile_sync(cs(st_));
        nemo_prof_add(17, nemo_now_ms() - t0);
    }
#endif
}

void Nemochonk::gdp_layer(Block& B, int il, int n) {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    (void) B; (void) il; (void) n;
#else
    (void) il;
    const bool ps = nprof().mode == 1;
    double t0 = ps ? nemo_now_ms() : 0.0;
    auto mark = [&](int slot) {
        if (!ps) return;
        nemo_profile_sync(cs(st_));
        const double t1 = nemo_now_ms();
        nemo_prof_add(slot, t1 - t0);
        t0 = t1;
    };
    const size_t h = (size_t) gdp_heads_, d = (size_t) gdp_dim_, v = (size_t) gdp_v_dim_, r = (size_t) gdp_r_;
    const DecodeMat proj[6] = {
        {&B.wq, gdp_q_}, {&B.wk, gdp_k_}, {&B.wv, gdp_v_},
        {&B.wg, gdp_gate_}, {&B.alpha, gdp_alpha_}, {&B.beta, gdp_beta_},
    };
    if (!decode_q8_many(n_embd_, n, proj, 6, xq_, st_)) {
        lin(B.wq, xn_, gdp_q_, n, xq_);
        lin(B.wk, xn_, gdp_k_, n, xq_);
        lin(B.wv, xn_, gdp_v_, n, xq_);
        lin(B.wg, xn_, gdp_gate_, n, xq_);
        lin(B.alpha, xn_, gdp_alpha_, n, xq_);
        lin(B.beta, xn_, gdp_beta_, n, xq_);
    }
    mark(5);

    const size_t q_channels = h * d, k_channels = r * h * d, v_channels = r * h * v;
    float* qc = gdp_conv_;
    float* kc = qc + n * q_channels;
    float* vc = kc + n * k_channels;
    const float* conv_w = fp(B.conv1d);
    // A window of guessed tokens snapshots the state after each token, which the fused decode kernels do not
    // write: one row of a window takes the general path.
    const bool decode_fast = n == 1 && !snap_bits_;
    const bool ro_this = ro_verify_ && B.ro_idx >= 0 && ro_buf_ && n >= 2 && n <= ro_max_rows_;
    if (ro_this) {
        float* dst = ro_buf_ + (size_t) B.ro_idx * ro_layer_floats_;
        const size_t mr = (size_t) ro_max_rows_;
        float* rq = dst;
        float* rk = rq + mr * q_channels;
        float* rv = rk + mr * k_channels;
        float* ra = rv + mr * v_channels;
        float* rb = ra + mr * h;
        ck(cudaMemcpyAsync(rq, gdp_q_, (size_t) n * q_channels * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
           "ro q");
        ck(cudaMemcpyAsync(rk, gdp_k_, (size_t) n * k_channels * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
           "ro k");
        ck(cudaMemcpyAsync(rv, gdp_v_, (size_t) n * v_channels * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
           "ro v");
        ck(cudaMemcpyAsync(ra, gdp_alpha_, (size_t) n * h * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)), "ro a");
        ck(cudaMemcpyAsync(rb, gdp_beta_, (size_t) n * r * h * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
           "ro b");
        nemochonk::gdp_conv3_silu_rows(
            gdp_q_, gdp_k_, gdp_v_, B.conv_state, B.conv_state + 3 * q_channels,
            B.conv_state + 3 * (q_channels + k_channels), conv_w, conv_w + 4 * q_channels,
            conv_w + 4 * (q_channels + k_channels), qc, kc, vc, (int) q_channels, (int) k_channels, (int) v_channels,
            n, true, st_);
        nemochonk::l2_norm_qk_decode(qc, kc, n * (int) h, n * (int) (r * h), (int) d, 1e-6f, 1.0f / sqrtf((float) d),
                                     1.0f, st_);
    } else if (decode_fast) {
        nemochonk::gdp_conv3_silu_decode(
            gdp_q_, gdp_k_, gdp_v_, B.conv_state, B.conv_state + 3 * q_channels,
            B.conv_state + 3 * (q_channels + k_channels), conv_w, conv_w + 4 * q_channels,
            conv_w + 4 * (q_channels + k_channels), qc, kc, vc, (int) q_channels, (int) k_channels, (int) v_channels,
            st_);
        nemochonk::l2_norm_qk_decode(qc, kc, (int) h, (int) (r * h), (int) d, 1e-6f, 1.0f / sqrtf((float) d), 1.0f,
                                     st_);
    } else if (!snap_bits_) {
        nemochonk::gdp_conv3_silu_rows(
            gdp_q_, gdp_k_, gdp_v_, B.conv_state, B.conv_state + 3 * q_channels,
            B.conv_state + 3 * (q_channels + k_channels), conv_w, conv_w + 4 * q_channels,
            conv_w + 4 * (q_channels + k_channels), qc, kc, vc, (int) q_channels, (int) k_channels, (int) v_channels,
            n, false, st_);
        nemochonk::l2_norm_qk_decode(qc, kc, n * (int) h, n * (int) (r * h), (int) d, 1e-6f, 1.0f / sqrtf((float) d),
                                     1.0f, st_);
    } else {
        // A window of guessed tokens: the conv and delta state after the tokens that leave it go to snap_, for a
        // rejected guess to put back (the same convention as qwen35's gdn_mma_step).
        float* const snap_conv = snap_bits_ ? snap_at_ + (B.conv_state - state_) : nullptr;
        conv4_silu(gdp_q_, B.conv_state, conv_w, qc, (int) q_channels, n, st_, snap_conv, snap_stride_, snap_bits_);
        conv4_silu(gdp_k_, B.conv_state + 3 * q_channels, conv_w + 4 * q_channels, kc, (int) k_channels, n, st_,
                   snap_conv ? snap_conv + 3 * q_channels : nullptr, snap_stride_, snap_bits_);
        conv4_silu(gdp_v_, B.conv_state + 3 * (q_channels + k_channels), conv_w + 4 * (q_channels + k_channels),
                   vc, (int) v_channels, n, st_,
                   snap_conv ? snap_conv + 3 * (q_channels + k_channels) : nullptr, snap_stride_, snap_bits_);
        nemochonk::l2_norm_rows(qc, n * (int) h, (int) d, 1e-6f, 1.0f / sqrtf((float) d), st_);
        nemochonk::l2_norm_rows(kc, n * (int) (r * h), (int) d, 1e-6f, 1.0f, st_);
    }
    mark(6);
    nemochonk::gdp_recurrence(qc, kc, vc, gdp_alpha_, gdp_beta_, fp(B.ssm_dt), fp(B.ssm_a), B.gdp_state,
                              gdp_o_, n, (int) h, (int) d, (int) v, (int) r, 1e-6f, st_,
                              snap_bits_ ? snap_at_ + (B.gdp_state - state_) : nullptr, snap_stride_, snap_bits_,
                              ro_this);
    mark(7);
    if (decode_fast) {
        nemochonk::gdp_gate_norm_q8(gdp_o_, gdp_gate_, fp(B.ssm_norm), gdp_out_, xq_hid_, 1, (int) h, (int) v,
                                    rms_eps_, st_);
        lin(B.wo, gdp_out_, ao_, 1, xq_hid_);
    } else {
        nemochonk::gdp_gate_norm(gdp_o_, gdp_gate_, fp(B.ssm_norm), gdp_out_, n, (int) h, (int) v, rms_eps_, st_);
        lin(B.wo, gdp_out_, ao_, n);
    }
    mark(8);
#endif
}

void Nemochonk::attn_basinkv_exact(int basin_layer, int64_t pos, int n, const float* q, float* out) {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    (void) basin_layer; (void) pos; (void) n; (void) q; (void) out;
#else
    BasinKvPool* pool = basinkv_cur();
    if (!pool) throw std::logic_error("Nemochonk BasinKV: missing current sequence pool");
    const int64_t total = pos + n;
    const size_t hq = (size_t) n_head_attn_ * (size_t) head_dim_;
    const float scale = 1.0f / sqrtf((float) head_dim_);
    const Kvq8 empty_q8{};
    float* acc_ml = part_ml_;
    float* piece_ml = part_ml_ + 2 * (size_t) n * (size_t) n_head_attn_;

    auto run_piece = [&](const float* qp, int64_t p0, int np, bool whole, float* dst_out, float* dst_ml) {
        if (np >= kStageRows) {
            strata::poly::attend_batch(blas_, qp, basin_stage_k_, basin_stage_v_, p0, np, basin_score_,
                                       basin_score_floats_, awork_, dst_out, head_dim_, n_head_attn_, n_kv_attn_,
                                       scale, st_, 0, 0, whole, empty_q8, empty_q8, nullptr, nullptr, 0, nullptr,
                                       dst_ml);
        } else {
            strata::poly::attend(qp, basin_stage_k_, basin_stage_v_, p0, np, basin_score_, basin_chunk_, dst_out,
                                 head_dim_, n_head_attn_, n_kv_attn_, scale, st_, 0, 0, whole, nullptr, 0,
                                 basin_score_floats_, empty_q8, empty_q8, nullptr, basin_score_floats_, dst_ml);
        }
    };

    for (int64_t r0 = 0; r0 < total; r0 += basin_stage_rows_) {
        const int m = (int) std::min<int64_t>(total - r0, basin_stage_rows_);
        const bool first_piece = (r0 == 0);
        pool->materialize_range_f16(basin_layer, (int32_t) r0, m, basin_stage_k_, basin_stage_v_, st_);

        const int t0 = (int) std::clamp<int64_t>(r0 - pos, 0, n);
        const int t1 = (int) std::clamp<int64_t>(r0 + m - pos, 0, n);
        const int n_causal = t1 - t0;
        const int n_full = n - t1;
        if (n_causal > 0) {
            const float* q_sub = q + (size_t) t0 * hq;
            float* dst_out = first_piece ? (out + (size_t) t0 * hq) : part_out_;
            float* dst_ml = first_piece ? (acc_ml + 2 * (size_t) t0 * (size_t) n_head_attn_) : piece_ml;
            run_piece(q_sub, (pos + t0) - r0, n_causal, false, dst_out, dst_ml);
            if (!first_piece)
                strata::poly::merge_attn_piece(out + (size_t) t0 * hq,
                                               acc_ml + 2 * (size_t) t0 * (size_t) n_head_attn_, part_out_, piece_ml,
                                               n_causal, n_head_attn_, head_dim_, st_);
        }
        if (n_full > 0) {
            const float* q_sub = q + (size_t) t1 * hq;
            float* dst_out = first_piece ? (out + (size_t) t1 * hq) : part_out_;
            float* dst_ml = first_piece ? (acc_ml + 2 * (size_t) t1 * (size_t) n_head_attn_) : piece_ml;
            run_piece(q_sub, (int64_t) m - n_full, n_full, true, dst_out, dst_ml);
            if (!first_piece)
                strata::poly::merge_attn_piece(out + (size_t) t1 * hq,
                                               acc_ml + 2 * (size_t) t1 * (size_t) n_head_attn_, part_out_, piece_ml,
                                               n_full, n_head_attn_, head_dim_, st_);
        }
    }
#endif
}

void Nemochonk::attn_basinkv(Block& B, int il, int n, int64_t pos) {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    (void) B; (void) il; (void) n; (void) pos;
#else
    BasinKvPool* pool = basinkv_cur();
    if (!pool) throw std::logic_error("Nemochonk BasinKV: missing current sequence pool");
    const DecodeMat attn_proj[3] = {{&B.wq_a, q_}, {&B.wk_a, k_}, {&B.wv_a, v_}};
    if (!decode_q8_many(n_embd_, n, attn_proj, 3, xq_, st_)) {
        lin(B.wq_a, xn_, q_, n, xq_);
        lin_pair(B.wk_a, B.wv_a, xn_, k_, v_, n, xq_);
    }
    if (il == n_layer_) pool->pad_zeros_to(B.basin_layer, (int32_t) pos, st_);
    if (n == 1) {
        pool->append_decode_token_f32(B.basin_layer, k_, v_, (int32_t) pos, st_);
    } else if (n < kStageRows) {
        pool->sync_host_state(st_);
        if ((int32_t) pos < pool->seq_len(B.basin_layer)) pool->truncate_layer(B.basin_layer, (int32_t) pos, st_);
        const size_t kv_s = (size_t) n_kv_attn_ * (size_t) head_dim_;
        for (int t = 0; t < n; ++t)
            pool->append_decode_token_f32(B.basin_layer, k_ + (size_t) t * kv_s, v_ + (size_t) t * kv_s,
                                          (int32_t) (pos + t), st_);
    } else {
        pool->append_prefill_chunk_f32(B.basin_layer, k_, v_, (int32_t) pos, n, st_, false);
    }

    uint16_t* hk = pool->hot_k(B.basin_layer);
    uint16_t* hv = pool->hot_v(B.basin_layer);
    const int res = pool->resident_tokens();
    const float scale = 1.0f / sqrtf((float) head_dim_);

    if (n == 1) {
        const int64_t epos = pool->effective_pos(pos);
        nemochonk::attend(q_, hk, hv, nullptr, 0, 0, 1, epos, 1, n_head_attn_, head_dim_, scale, att_, att_part_, st_);
        pool->submit_lookahead_f32(B.basin_layer, q_, st_);
    } else if (pos + n <= res) {
        nemochonk::attend(q_, hk, hv, nullptr, 0, 0, n, pos, n, n_head_attn_, head_dim_, scale, att_, att_part_, st_);
    } else {
        attn_basinkv_exact(B.basin_layer, pos, n, q_, att_);
        const int prime_cap = std::min(64, pool->config().sparse_blocks);
        if (prime_cap > 0) {
            const float* q_last = q_ + (size_t) (n - 1) * (size_t) n_head_attn_ * (size_t) head_dim_;
            pool->submit_lookahead_f32(B.basin_layer, q_last, st_, prime_cap);
        }
    }
    lin(B.wo_a, att_, ao_, n);
#endif
}

void Nemochonk::attn_layer(Block& B, int il, int n, int64_t pos) {
#if defined(STRATA_GPU_METAL)
    metal_attn_layer(B, il, n, pos);
#elif defined(STRATA_GPU_SYCL)
    (void) B; (void) il; (void) n; (void) pos;
#else
    if (basinkv_on()) {
        attn_basinkv(B, il, n, pos);
        return;
    }
    (void) il;
    const bool ps = nprof().mode == 1;
    double t0 = ps ? nemo_now_ms() : 0.0;
    auto mark = [&](int slot) {
        if (!ps) return;
        nemo_profile_sync(cs(st_));
        const double t1 = nemo_now_ms();
        nemo_prof_add(slot, t1 - t0);
        t0 = t1;
    };
    const int kv_dim = n_kv_attn_ * head_dim_;
    const DecodeMat attn_proj[5] = {
        {&B.wq_a, q_}, {&B.wk_a, k_}, {&B.wv_a, v_}, {&B.idx_k, h_}, {&B.idx_proj, idx_w_},
    };
    const bool attn_batched = decode_q8_many(n_embd_, n, attn_proj, 5, xq_, st_);
    if (!attn_batched) {
        lin(B.wq_a, xn_, q_, n, xq_);
        lin_pair(B.wk_a, B.wv_a, xn_, k_, v_, n, xq_);
        if (kv_q8_) {
            store_q8(k_, B.k_codes, B.k_scales, kv_dim, pos, n, st_);
            store_q8(v_, B.v_codes, B.v_scales, kv_dim, pos, n, st_);
        } else {
            store_f16(k_, B.k_cache, kv_dim, pos, n, st_);
            store_f16(v_, B.v_cache, kv_dim, pos, n, st_);
        }

        // Indexer keys (LayerNorm with bias) and queries.
        lin(B.idx_k, xn_, h_, n, xq_);
        layer_norm(h_, fp(B.idx_k_norm), fp(B.idx_k_norm_b), idx_k_, idx_dim_, n, idx_norm_eps_, st_);
        store_f16(idx_k_, B.idx_keys, idx_dim_, pos, n, st_);
        layer_norm(xn_, fp(B.idx_q_norm), fp(B.idx_q_norm_b), fo_, n_embd_, n, idx_norm_eps_, st_);
        lin(B.idx_q_b, fo_, idx_q_, n);
        lin(B.idx_proj, xn_, idx_w_, n, xq_);
    } else if (n == 1) {
        layer_norm(h_, fp(B.idx_k_norm), fp(B.idx_k_norm_b), idx_k_, idx_dim_, 1, idx_norm_eps_, st_);
        if (kv_q8_) {
            store_q8(k_, B.k_codes, B.k_scales, kv_dim, pos, 1, st_);
            store_q8(v_, B.v_codes, B.v_scales, kv_dim, pos, 1, st_);
            store_f16(idx_k_, B.idx_keys, idx_dim_, pos, 1, st_);
        } else {
            nemochonk::store_f16_3_decode(k_, v_, idx_k_, B.k_cache, B.v_cache, B.idx_keys, kv_dim, idx_dim_, pos,
                                          st_);
        }
        layer_norm(xn_, fp(B.idx_q_norm), fp(B.idx_q_norm_b), fo_, n_embd_, 1, idx_norm_eps_, st_);
        lin(B.idx_q_b, fo_, idx_q_, 1);
    } else {
        if (kv_q8_) {
            store_q8(k_, B.k_codes, B.k_scales, kv_dim, pos, n, st_);
            store_q8(v_, B.v_codes, B.v_scales, kv_dim, pos, n, st_);
        } else {
            store_f16(k_, B.k_cache, kv_dim, pos, n, st_);
            store_f16(v_, B.v_cache, kv_dim, pos, n, st_);
        }
        layer_norm(h_, fp(B.idx_k_norm), fp(B.idx_k_norm_b), idx_k_, idx_dim_, n, idx_norm_eps_, st_);
        store_f16(idx_k_, B.idx_keys, idx_dim_, pos, n, st_);
        layer_norm(xn_, fp(B.idx_q_norm), fp(B.idx_q_norm_b), fo_, n_embd_, n, idx_norm_eps_, st_);
        lin(B.idx_q_b, fo_, idx_q_, n);
    }
    mark(9);

    const int dense = (int) std::clamp<int64_t>((int64_t) idx_top_k_ - pos, 0, n);
    if (dense < n) {
        for (int r0 = dense; r0 < n;) {
            const int c = std::min(score_rows_, n - r0);
            static const bool idx4_on = [] {
                const char* v = std::getenv("STRATA_NEMO_IDX4");
                return !(v && v[0] == '0');
            }();
            if (idx_heads_ == 4 && idx_dim_ == 128 && idx4_on) {
                nemochonk::idx_score4(idx_q_ + (size_t) r0 * (size_t) idx_heads_ * (size_t) idx_dim_,
                                      idx_w_ + (size_t) r0 * (size_t) idx_heads_, B.idx_keys, score_,
                                      opt_.max_context, c, pos + r0, 1.0f / sqrtf((float) (idx_dim_ * idx_heads_)),
                                      st_);
            } else {
                nemochonk::idx_score_f16(idx_q_ + (size_t) r0 * (size_t) idx_heads_ * (size_t) idx_dim_,
                                         idx_w_ + (size_t) r0 * (size_t) idx_heads_, B.idx_keys, score_,
                                         opt_.max_context, idx_dim_, idx_heads_, pos + r0, c,
                                         1.0f / sqrtf((float) (idx_dim_ * idx_heads_)), st_);
            }
            idx_select(score_, opt_.max_context, sel_ + (size_t) r0 * (size_t) idx_top_k_, idx_top_k_,
                                idx_top_k_, 1, pos + r0, c, st_);
            r0 += c;
        }
    }
    mark(10);
    nemochonk::attend(q_, B.k_cache, B.v_cache, sel_, idx_top_k_, idx_top_k_, dense, pos, n, n_head_attn_, head_dim_,
                      1.0f / sqrtf((float) head_dim_), att_, att_part_, st_,
                      kv_q8_ ? B.k_codes : nullptr, kv_q8_ ? B.k_scales : nullptr,
                      kv_q8_ ? B.v_codes : nullptr, kv_q8_ ? B.v_scales : nullptr);
    mark(11);
    lin(B.wo_a, att_, ao_, n);
    mark(12);
#endif
}

void Nemochonk::route(int il, const float* logits, int32_t, int* ids, float* w, float* tmp) const {
    const Block& B = blocks_[(size_t) il];
    float* probs = tmp;
    float* pick = tmp + n_expert_;
    for (int e = 0; e < n_expert_; ++e) {
        const float p = 1.0f / (1.0f + std::exp(-logits[e]));
        probs[e] = p;
        pick[e] = p + B.probs_b[(size_t) e];
    }
    float sum = 0.f;
    for (int k = 0; k < n_used_; ++k) {
        int best = 0;
        for (int e = 1; e < n_expert_; ++e)
            if (pick[e] > pick[best]) best = e;
        pick[best] = -INFINITY;
        ids[k] = best;
        w[k] = probs[best];
        sum += w[k];
    }
    const float denom = w_norm_ ? std::max(sum, kMinWeightSum) : 1.0f;
    for (int k = 0; k < n_used_; ++k) {
        w[k] /= denom;
        if (w_scale_ != 0.0f) w[k] *= w_scale_;
    }
}

bool Nemochonk::gqa_layer_ok(const Layer& L) const {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    (void) L;
    return false;
#else
    if (L.gu2() <= 0 || L.d_bytes == 0 || L.u_type != L.gu_type) return false;
    return kernels::gemm_iq_i8_takes((int) L.gu_type, latent_) &&
           kernels::gemm_iq_i8_takes((int) L.d_type, n_ff_expert_);
#endif
}

void Nemochonk::moe_ffn(const Block& B, int il, int n) {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    (void) B; (void) il; (void) n;
#else
    Layer& L = layers_[(size_t) il];
    const int pmode = nprof().mode;
    const bool ps = pmode == 1;
    const double moe_h0 = pmode ? nemo_now_ms() : 0.0;
    if (n == 1) {
        // Decode: the router logits and latent input were queued before the mixer; start the shared expert on the
        // card, wait only for those small copies, then batch cached experts through MmvqSlots and compute uncached
        // experts on the CPU while the card finishes the mixer and shared expert.
        dec_ids_.resize((size_t) n_used_);
        dec_w_.resize((size_t) n_used_);
        dec_tmp_.resize(2 * (size_t) n_expert_);
        const double r0 = pmode ? nemo_now_ms() : 0.0;
        if (!decode_shared_done_) {
            lin(L.sh_up, xn_, h_, 1, xq_);
            if (float_matrix(L.sh_down.type)) {
                nemochonk::sqrelu_clamp(h_, h_, n_ff_shexp_, 16.0f, st_);
                lin(L.sh_down, h_, fo_, 1);
            } else {
                nemochonk::sqrelu_q8_1(h_, xq_hid_, n_ff_shexp_, 16.0f, st_);
                lin(L.sh_down, h_, fo_, 1, xq_hid_);
            }
        }
        decode_shared_done_ = false;
        const double w0 = pmode ? nemo_now_ms() : 0.0;
        ck(cudaEventSynchronize((cudaEvent_t) moe_ev_), "moe ready");
        if (pmode) nemo_prof_add(20, nemo_now_ms() - w0);
        route(il, h_dec_log_, tok_ ? tok_[0] : -1, dec_ids_.data(), dec_w_.data(), dec_tmp_.data());
        if (pmode) nemo_prof_add(13, nemo_now_ms() - r0);
        int32_t cid[64];
        float cw[64];
        int nc = 0;
        dec_cpu_.clear();
        for (int k = 0; k < n_used_; ++k) {
            const int e = dec_ids_[(size_t) k];
            const float w = dec_w_[(size_t) k];
            if (e < 0 || e >= n_expert_ || w == 0.f) continue;
            const size_t ui = (size_t) il * (size_t) n_expert_ + (size_t) e;
            if (ui < use_.size()) ++use_[ui];
            if (n_swap_ > 0 && ui < recent_.size()) recent_[ui] += 1.f;
            if (L.slot[(size_t) e]) {
                cid[nc] = e;
                cw[nc] = w;
                ++nc;
                ++stats_.gpu_experts;
            } else {
                CpuExpert c{};
                c.gate = c.up = L.exp_gate + (size_t) e * L.gu_stride;
                c.down = L.exp_down + (size_t) e * L.d_bytes;
                c.weight = w;
                c.row = 0;
                dec_cpu_.push_back(c);
                ++stats_.cpu_experts;
            }
        }
        static const bool dec_stats = [] {
            const char* v = std::getenv("STRATA_NEMO_DECODE_STATS");
            return v != nullptr && v[0] != '0';
        }();
        if (dec_stats)
            std::fprintf(stderr, "nemo decode il=%d gpu=%d cpu=%d\n", il, nc, (int) dec_cpu_.size());
        const double g0 = pmode ? nemo_now_ms() : 0.0;
        if (nc > 0) {
            kernels::MmvqSlots up{}, down{};
#if !defined(STRATA_USE_HIP)
            static const bool lanes_on = [] {
                const char* v = std::getenv("STRATA_NEMO_LANES");
                return v && v[0] == '1';
            }();
            up.lanes = lanes_on;
            down.lanes = lanes_on;
#endif
            for (int j = 0; j < nc; ++j) {
                up.w[j] = L.slot[(size_t) cid[j]];
                up.x[j] = xq_lat_;
                up.y[j] = dec_hid_ + (size_t) j * (size_t) n_ff_expert_;
            }
            const bool one_up = nc > 1 && kernels::native_mmvq_slots((int) L.gu_type, up, nc, latent_, n_ff_expert_, st_);
            if (!one_up)
                for (int j = 0; j < nc; ++j)
                    kernels::native_mmvq((int) L.gu_type, up.w[j], up.x[j], up.y[j], latent_, n_ff_expert_, 1, st_);
            nemochonk::sqrelu_q8_1(dec_hid_, dec_hid_q8_, nc * n_ff_expert_, 16.0f, st_);
            const size_t q8h = kernels::native_q8_1_bytes(n_ff_expert_);
            for (int j = 0; j < nc; ++j) {
                down.w[j] = (const uint8_t*) L.slot[(size_t) cid[j]] + L.gu2();
                down.x[j] = (const uint8_t*) dec_hid_q8_ + (size_t) j * q8h;
                down.y[j] = dec_out_ + (size_t) j * (size_t) latent_;
            }
            const bool one_down =
                nc > 1 && kernels::native_mmvq_slots((int) L.d_type, down, nc, n_ff_expert_, latent_, st_);
            if (!one_down)
                for (int j = 0; j < nc; ++j)
                    kernels::native_mmvq((int) L.d_type, down.w[j], down.x[j], down.y[j], n_ff_expert_, latent_, 1,
                                         st_);
        }
        if (pmode) {
            if (ps) nemo_profile_sync(cs(st_));
            nemo_prof_add(21, nemo_now_ms() - g0);
        }
        const double c0 = pmode ? nemo_now_ms() : 0.0;
        const bool cpu_any = !dec_cpu_.empty();
        if (cpu_any) {
            // Flush WDDM user-mode command buffer so mixer + shared + cached GPU experts run concurrently with CPU.
            flush_gpu_queue(st_);
            strata::poly::cpu_experts(*workers_, dec_cpu_.data(), (int) dec_cpu_.size(), 1, (int) L.gu_type,
                                      (int) L.u_type, (int) L.d_type, latent_, n_ff_expert_, h_dec_lat_, 16.0f, false,
                                      h_dec_cpu_, nullptr, nullptr, nullptr, 0.f, 0.f, true);
            ck(cudaMemcpyAsync(lat_cpu_dev_, h_dec_cpu_, (size_t) latent_ * sizeof(float), cudaMemcpyHostToDevice,
                               cs(st_)), "latent out");
        }
        if (pmode) {
            if (ps) nemo_profile_sync(cs(st_));
            nemo_prof_add(19, nemo_now_ms() - c0);
        }
        const double o0 = pmode ? nemo_now_ms() : 0.0;
        bool fused_epilogue = false;
        if (nc == 0 && !cpu_any) {
            ck(cudaMemsetAsync(h_, 0, (size_t) n_embd_ * sizeof(float), cs(st_)), "nemo moe zero");
        } else if (float_matrix(B.latent_up.type)) {
            nemochonk::decode_moe_combine_norm(dec_out_, cw, nc, cpu_any ? lat_cpu_dev_ : nullptr,
                                               fp(B.routed_norm), latent_out_, latent_, rms_eps_, st_);
            lin(B.latent_up, latent_out_, h_, 1);
        } else {
            // the fused epilogue writes the hyper-connection streams; the block that guesses ahead has none
            if (B.hc_ffn_mix.p && B.latent_up.type == kTypeQ8_0 && B.latent_up.scale == 1.0f)
                fused_epilogue = nemochonk::decode_moe_combine_latent_hc3(
                    dec_out_, cw, nc, cpu_any ? lat_cpu_dev_ : nullptr, fp(B.routed_norm), B.latent_up.p, r_, fo_,
                    fp(B.hc_ffn_mix), fp(B.hc_ffn_write), xq_lat_, n_embd_, latent_, rms_eps_, st_);
            if (!fused_epilogue) {
                nemochonk::decode_moe_combine_norm_q8(dec_out_, cw, nc, cpu_any ? lat_cpu_dev_ : nullptr,
                                                      fp(B.routed_norm), xq_lat_, latent_, rms_eps_, st_);
                lin(B.latent_up, latent_out_, h_, 1, xq_lat_);
            }
        }
        decode_wrote_hc3_ = fused_epilogue;
        if (pmode) {
            if (ps) nemo_profile_sync(cs(st_));
            nemo_prof_add(16, nemo_now_ms() - o0);
            nemo_prof_add(23, nemo_now_ms() - moe_h0);
        }
        return;
    }
    // Shared expert: ungated squared-ReLU, reads the post-mixer normed input (xn_).
    const double sh0 = pmode ? nemo_now_ms() : 0.0;
    lin(L.sh_up, xn_, h_, n, xq_);
    nemochonk::sqrelu_clamp(h_, h_, n * n_ff_shexp_, 16.0f, st_);
    lin(L.sh_down, h_, fo_, n);
    if (pmode) {
        if (ps) nemo_profile_sync(cs(st_));
        nemo_prof_add(14, nemo_now_ms() - sh0);
    }

    // Router logits on the pre-mixer normed shortcut: a prompt chunk's are queued by layer_head() before the
    // mixer, and this waits on their copy's event rather than draining the stream.
    const double rt0 = pmode ? nemo_now_ms() : 0.0;
    const size_t ne = (size_t) n_expert_;
    std::vector<int32_t> ids;
    std::vector<float> ws;
    const int32_t* ids_p = nullptr;
    const float* ws_p = nullptr;
    if (n >= 64) {
        // layer_head() already queued the router before the mixer; wait for its copy.
        ck(cudaEventSynchronize((cudaEvent_t) moe_ev_), "router");
        if (route_gpu_) {
            ids_p = h_route_ids_;
            ws_p = h_route_w_;
        } else {
            ids.resize((size_t) n * (size_t) n_used_);
            ws.resize((size_t) n * (size_t) n_used_);
            const auto route_one = [&](int t) {
                static thread_local std::vector<float> tmp;
                if (tmp.size() < 2 * ne) tmp.resize(2 * ne);
                route(il, h_prompt_log_ + (size_t) t * ne, tok_ ? tok_[(size_t) t] : -1,
                      ids.data() + (size_t) t * n_used_, ws.data() + (size_t) t * n_used_, tmp.data());
            };
            if (workers_)
                workers_->run(n, route_one);
            else
                for (int t = 0; t < n; ++t) route_one(t);
            ids_p = ids.data();
            ws_p = ws.data();
        }
        static const bool route_check = std::getenv("STRATA_NEMO_ROUTE_CHECK") != nullptr;
        if (route_check) {
            std::vector<float> hl((size_t) n * ne);
            ck(cudaMemcpyAsync(hl.data(), rl_, hl.size() * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)), "check");
            ck(cudaStreamSynchronize(cs(st_)), "check");
            std::vector<int> cid((size_t) n_used_);
            std::vector<float> cw((size_t) n_used_);
            std::vector<float> tmp(2 * ne);
            int bad = 0;
            for (int t = 0; t < n && bad < 3; ++t) {
                route(il, hl.data() + (size_t) t * ne, -1, cid.data(), cw.data(), tmp.data());
                bool same = true;
                for (int k = 0; k < n_used_; ++k)
                    if (cid[(size_t) k] != ids_p[(size_t) t * n_used_ + k] ||
                        cw[(size_t) k] != ws_p[(size_t) t * n_used_ + k])
                        same = false;
                if (!same) {
                    ++bad;
                    std::fprintf(stderr, "nemo route check row %d: cpu", t);
                    for (int k = 0; k < 4; ++k) std::fprintf(stderr, " %d:%.6f", cid[(size_t) k], cw[(size_t) k]);
                    std::fprintf(stderr, " gpu");
                    for (int k = 0; k < 4; ++k)
                        std::fprintf(stderr, " %d:%.6f", ids_p[(size_t) t * n_used_ + k],
                                     ws_p[(size_t) t * n_used_ + k]);
                    std::fprintf(stderr, "\n");
                }
            }
            std::fprintf(stderr, "nemo route check: %d rows differ of %d checked\n", bad, n);
        }
    } else {
        // Multi-row verify/window (1 < n < 64): layer_head() queued router + latent D2H behind moe_ev_ before the
        // mixer, and the shared expert above is already executing on the GPU.  Wait only on moe_ev_, route on host
        // from pinned memory, launch all cached GPU experts in batched native_mmvq_slots chunks, overlap CPU experts
        // on the host, and combine deterministically in exact route order (bit-identical to n == 1).
        ck(cudaEventSynchronize((cudaEvent_t) moe_ev_), "win moe ready");
        win_ids_.resize((size_t) n * (size_t) n_used_);
        win_w_.resize((size_t) n * (size_t) n_used_);
        dec_tmp_.resize(2 * ne);
        for (int t = 0; t < n; ++t) {
            route(il, h_prompt_log_ + (size_t) t * ne, tok_ ? tok_[(size_t) t] : -1,
                  win_ids_.data() + (size_t) t * n_used_, win_w_.data() + (size_t) t * n_used_, dec_tmp_.data());
        }
        if (pmode) nemo_prof_add(13, nemo_now_ms() - rt0);

        win_cid_.clear();
        win_crow_.clear();
        prompt_ce_.clear();
        int total_gpu = 0;
        h_win_tok_off_[0] = 0;
        for (int t = 0; t < n; ++t) {
            for (int k = 0; k < n_used_; ++k) {
                const int e = win_ids_[(size_t) t * n_used_ + k];
                const float w = win_w_[(size_t) t * n_used_ + k];
                if (e < 0 || e >= n_expert_ || w == 0.f) continue;
                const size_t ui = (size_t) il * (size_t) n_expert_ + (size_t) e;
                if (ui < use_.size()) ++use_[ui];
                if (n_swap_ > 0 && ui < recent_.size()) recent_[ui] += 1.f;
                if (L.slot[(size_t) e]) {
                    win_cid_.push_back(e);
                    win_crow_.push_back(t);
                    h_win_w_[total_gpu] = w;
                    ++total_gpu;
                    ++stats_.gpu_experts;
                } else {
                    CpuExpert c{};
                    c.gate = c.up = L.exp_gate + (size_t) e * L.gu_stride;
                    c.down = L.exp_down + (size_t) e * L.d_bytes;
                    c.weight = w;
                    c.row = t;
                    prompt_ce_.push_back(c);
                    ++stats_.cpu_experts;
                }
            }
            h_win_tok_off_[t + 1] = total_gpu;
        }
        const double g0 = pmode ? nemo_now_ms() : 0.0;
        if (total_gpu > 0) {
            ck(cudaMemcpyAsync(d_win_tok_off_, h_win_tok_off_, (size_t) (n + 1) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, cs(st_)),
               "win moe off");
            ck(cudaMemcpyAsync(d_win_w_, h_win_w_, (size_t) total_gpu * sizeof(float),
                               cudaMemcpyHostToDevice, cs(st_)),
               "win moe w");
            const size_t q8_lat = kernels::native_q8_1_bytes(latent_);
            const size_t q8_hid = kernels::native_q8_1_bytes(n_ff_expert_);
            int t_first = 0;
            while (t_first < n) {
                const int slot_base = h_win_tok_off_[t_first];
                int t_end = t_first + 1;
                while (t_end < n && (h_win_tok_off_[t_end + 1] - slot_base) <= kernels::kMmvqSlotsMax) ++t_end;
                const int nc = h_win_tok_off_[t_end] - slot_base;
                if (nc > 0) {
                    kernels::MmvqSlots up{}, down{};
#if !defined(STRATA_USE_HIP)
                    static const bool lanes_on = [] {
                        const char* v = std::getenv("STRATA_NEMO_LANES");
                        return v && v[0] == '1';
                    }();
                    up.lanes = lanes_on;
                    down.lanes = lanes_on;
#endif
                    for (int j = 0; j < nc; ++j) {
                        const int e = win_cid_[(size_t) (slot_base + j)];
                        const int row = win_crow_[(size_t) (slot_base + j)];
                        up.w[j] = L.slot[(size_t) e];
                        up.x[j] = (const uint8_t*) xq_lat_win_ + (size_t) row * q8_lat;
                        up.y[j] = win_hid_ + (size_t) j * (size_t) n_ff_expert_;
                    }
                    const bool one_up =
                        nc > 1 && kernels::native_mmvq_slots((int) L.gu_type, up, nc, latent_, n_ff_expert_, st_);
                    if (!one_up)
                        for (int j = 0; j < nc; ++j)
                            kernels::native_mmvq((int) L.gu_type, up.w[j], up.x[j], up.y[j], latent_, n_ff_expert_, 1,
                                                 st_);
                    nemochonk::sqrelu_q8_1(win_hid_, win_hid_q8_, nc * n_ff_expert_, 16.0f, st_);
                    for (int j = 0; j < nc; ++j) {
                        const int e = win_cid_[(size_t) (slot_base + j)];
                        down.w[j] = (const uint8_t*) L.slot[(size_t) e] + L.gu2();
                        down.x[j] = (const uint8_t*) win_hid_q8_ + (size_t) j * q8_hid;
                        down.y[j] = win_out_ + (size_t) j * (size_t) latent_;
                    }
                    const bool one_down =
                        nc > 1 && kernels::native_mmvq_slots((int) L.d_type, down, nc, n_ff_expert_, latent_, st_);
                    if (!one_down)
                        for (int j = 0; j < nc; ++j)
                            kernels::native_mmvq((int) L.d_type, down.w[j], down.x[j], down.y[j], n_ff_expert_,
                                                 latent_, 1, st_);
                }
                nemochonk::win_moe_combine(win_out_, d_win_tok_off_, d_win_w_, t_first, t_end - t_first, slot_base,
                                           latent_, latent_out_, st_);
                t_first = t_end;
            }
        } else {
            ck(cudaMemsetAsync(latent_out_, 0, (size_t) n * (size_t) latent_ * sizeof(float), cs(st_)),
               "latent out zero");
        }
        if (pmode) {
            if (ps) nemo_profile_sync(cs(st_));
            nemo_prof_add(21, nemo_now_ms() - g0);
        }
        const double c0 = pmode ? nemo_now_ms() : 0.0;
        const bool cpu_any = !prompt_ce_.empty();
        if (cpu_any) {
            flush_gpu_queue(st_);
            const size_t nl = (size_t) n * (size_t) latent_;
            strata::poly::cpu_experts(*workers_, prompt_ce_.data(), (int) prompt_ce_.size(), n, (int) L.gu_type,
                                      (int) L.u_type, (int) L.d_type, latent_, n_ff_expert_, h_prompt_in_, 16.0f,
                                      false, h_prompt_out_, nullptr, nullptr, nullptr, 0.f, 0.f, true);
            if (total_gpu > 0) {
                ck(cudaMemcpyAsync(win_cpu_dev_, h_prompt_out_, nl * sizeof(float), cudaMemcpyHostToDevice, cs(st_)),
                   "win latent cpu");
                axpy(win_cpu_dev_, 1.0f, latent_out_, (int) nl, true, st_);
            } else {
                ck(cudaMemcpyAsync(latent_out_, h_prompt_out_, nl * sizeof(float), cudaMemcpyHostToDevice, cs(st_)),
                   "win latent out");
            }
        }
        if (pmode) {
            if (ps) nemo_profile_sync(cs(st_));
            nemo_prof_add(19, nemo_now_ms() - c0);
        }
        const double o0 = pmode ? nemo_now_ms() : 0.0;
        rms_norm(latent_out_, fp(B.routed_norm), latent_out_, latent_, n, rms_eps_, st_);
        lin(B.latent_up, latent_out_, h_, n);
        axpy(h_, 1.0f, fo_, n * n_embd_, true, st_);
        if (pmode) {
            if (ps) nemo_profile_sync(cs(st_));
            nemo_prof_add(16, nemo_now_ms() - o0);
            nemo_prof_add(23, nemo_now_ms() - moe_h0);
        }
        return;
    }
    const double rh0 = pmode ? nemo_now_ms() : 0.0;
    if (pmode) {
        nemo_prof_add(13, nemo_now_ms() - rt0);
        nemo_prof_add(27, nemo_now_ms() - rh0);
    }

    if (n >= 64) {
        // Prompt batch: layer_head() already queued latent_down + h_prompt_in_ D2H behind moe_ev_ (synced above),
        // so h_prompt_in_ is ready on host while the GPU mixer and shared expert still execute asynchronously on st_.
        const size_t nl = (size_t) n * (size_t) latent_;
        const double ex0 = pmode ? nemo_now_ms() : 0.0;
        float* lin_h = h_prompt_in_;
        float* lat_h = h_prompt_out_;
        const double cp0 = pmode ? nemo_now_ms() : 0.0;
        const bool use_gpu = gqa_on_ && gqa_layer_ok(L) && gqa_desc_ != nullptr &&
                             (size_t) n <= gqa_max_prompt_rows_ && (L.gu2() % 16) == 0 &&
                             (L.d_bytes % 16) == 0;
        prompt_ce_.clear();
        prompt_ce_.reserve((size_t) n * (size_t) n_used_);
        g_chunks_.clear();
        s_slot_.assign((size_t) n_expert_, -1);
        if (use_gpu) {
            g_counts_.assign((size_t) n_expert_, 0);
            g_all_exp_.clear();
            g_all_tok_.clear();
            g_all_wf_.clear();
        }
        s_cpu_counts_.assign((size_t) n_expert_, 0);
        // First pass: collect VRAM-resident routes and count the cold routes of each expert.
        for (int t = 0; t < n; ++t) {
            for (int k = 0; k < n_used_; ++k) {
                const int e = ids_p[(size_t) t * n_used_ + k];
                const float w = ws_p[(size_t) t * n_used_ + k];
                if (e < 0 || e >= n_expert_ || w == 0.f) continue;
                const size_t ui = (size_t) il * (size_t) n_expert_ + (size_t) e;
                if (ui < use_.size()) ++use_[ui];
                if (use_gpu && L.slot[(size_t) e]) {
                    ++stats_.gpu_experts;
                    g_all_exp_.push_back(e);
                    g_all_tok_.push_back(t);
                    g_all_wf_.push_back(w);
                    ++g_counts_[(size_t) e];
                } else {
                    ++s_cpu_counts_[(size_t) e];
                }
            }
        }
        const int total_resident = use_gpu ? (int) g_all_tok_.size() : 0;
        // Streamed-expert cache shared across the layer-major prompt calls of one read: a staged expert stays in its
        // slot for the next call of the same layer, so only misses are copied from host RAM.  Among the cold experts
        // with routes now, cache hits cost no copy and misses pay an estimated stream_min_uses_ worth of routes;
        // the top slots by net benefit are selected.
        struct StreamCand {
            int benefit;
            int uses;
            int e;
            int slot;   // -1 for a miss
        };
        std::vector<std::pair<int, int>> copy_list;   // (slot, expert) misses to copy
        std::vector<StreamCand> sc;
        int stream_hits = 0;
        if (use_gpu && stream_on_ && gqa_stage_ != nullptr && gqa_stage_slots_ > 0) {
            if (stage_layer_ != il) {
                stage_layer_ = il;
                std::fill(stage_slot_exp_.begin(), stage_slot_exp_.end(), -1);
                std::fill(stage_slot_epoch_.begin(), stage_slot_epoch_.end(), -1);
                stage_epoch_ = 0;
            }
            ++stage_epoch_;
            std::vector<int> cache_slot((size_t) n_expert_, -1);
            for (size_t sl = 0; sl < stage_slot_exp_.size(); ++sl)
                if (stage_slot_exp_[sl] >= 0) cache_slot[(size_t) stage_slot_exp_[sl]] = (int) sl;
            sc.reserve(128);
            for (int e = 0; e < n_expert_; ++e) {
                const int u = s_cpu_counts_[(size_t) e];
                if (u <= 0) continue;
                const int sl = cache_slot[(size_t) e];
                if (sl >= 0) {
                    sc.push_back({u, u, e, sl});
                } else if (u > stream_min_uses_) {
                    sc.push_back({u - stream_min_uses_, u, e, -1});
                }
            }
            std::sort(sc.begin(), sc.end(), [](const StreamCand& a, const StreamCand& b) {
                if (a.benefit != b.benefit) return a.benefit > b.benefit;
                return a.e < b.e;
            });
            if (sc.size() > gqa_stage_slots_) sc.resize(gqa_stage_slots_);
            std::vector<uint8_t> used(stage_slot_exp_.size(), 0);
            for (const StreamCand& c : sc) {
                if (c.slot >= 0) {
                    s_slot_[(size_t) c.e] = c.slot;
                    used[(size_t) c.slot] = 1;
                    stage_slot_epoch_[(size_t) c.slot] = stage_epoch_;
                    ++stream_hits;
                }
            }
            // Free slots for misses, least recently used first (empty slots have epoch -1).
            std::vector<int> free_slots;
            free_slots.reserve(stage_slot_exp_.size());
            for (size_t sl = 0; sl < stage_slot_exp_.size(); ++sl)
                if (!used[sl]) free_slots.push_back((int) sl);
            std::sort(free_slots.begin(), free_slots.end(), [&](int a, int b) {
                return stage_slot_epoch_[(size_t) a] < stage_slot_epoch_[(size_t) b];
            });
            size_t fi = 0;
            for (const StreamCand& c : sc) {
                if (c.slot >= 0) continue;
                if (fi >= free_slots.size()) break;
                const int sl = free_slots[fi++];
                s_slot_[(size_t) c.e] = sl;
                stage_slot_exp_[(size_t) sl] = c.e;
                stage_slot_epoch_[(size_t) sl] = stage_epoch_;
                copy_list.emplace_back(sl, c.e);
            }
        }
        int n_selected_stream = 0;
        for (int e = 0; e < n_expert_; ++e)
            if (s_slot_[(size_t) e] >= 0) ++n_selected_stream;
        const bool any_stream = n_selected_stream > 0;
        if (any_stream) {
            s_counts_.assign((size_t) n_expert_, 0);
            s_all_exp_.clear();
            s_all_tok_.clear();
            s_all_wf_.clear();
            s_all_exp_.reserve((size_t) n * (size_t) n_used_ / 2);
            s_all_tok_.reserve((size_t) n * (size_t) n_used_ / 2);
            s_all_wf_.reserve((size_t) n * (size_t) n_used_ / 2);
        }
        // Second pass: cold routes become streamed GPU routes or CPU experts.
        for (int t = 0; t < n; ++t) {
            for (int k = 0; k < n_used_; ++k) {
                const int e = ids_p[(size_t) t * n_used_ + k];
                const float w = ws_p[(size_t) t * n_used_ + k];
                if (e < 0 || e >= n_expert_ || w == 0.f) continue;
                if (use_gpu && L.slot[(size_t) e]) continue;
                if (any_stream && s_slot_[(size_t) e] >= 0) {
                    ++stats_.gpu_experts;
                    s_all_exp_.push_back(e);
                    s_all_tok_.push_back(t);
                    s_all_wf_.push_back(w);
                    ++s_counts_[(size_t) e];
                } else {
                    ++stats_.cpu_experts;
                    CpuExpert c{};
                    c.gate = c.up = L.exp_gate + (size_t) e * L.gu_stride;
                    c.down = L.exp_down + (size_t) e * L.d_bytes;
                    c.weight = w;
                    c.row = t;
                    prompt_ce_.push_back(c);
                }
            }
        }
        const int total_stream = any_stream ? (int) s_all_tok_.size() : 0;
        auto group_routes = [&](std::vector<int>& counts, const std::vector<int32_t>& all_exp,
                                const std::vector<int32_t>& all_tok, const std::vector<float>& all_wf,
                                std::vector<int32_t>& grouped_tok, std::vector<float>& grouped_w,
                                std::vector<int>& off, std::vector<int>& cursor, std::vector<PromptGroup>& groups) {
            const int total = (int) all_tok.size();
            off.resize((size_t) n_expert_ + 1);
            int acc = 0;
            for (int e = 0; e < n_expert_; ++e) {
                off[(size_t) e] = acc;
                acc += counts[(size_t) e];
            }
            off[(size_t) n_expert_] = acc;
            cursor.resize((size_t) n_expert_);
            for (int e = 0; e < n_expert_; ++e) cursor[(size_t) e] = off[(size_t) e];
            grouped_tok.resize((size_t) total);
            grouped_w.resize((size_t) total);
            for (int i = 0; i < total; ++i) {
                const int e = all_exp[(size_t) i];
                const int p = cursor[(size_t) e]++;
                grouped_tok[(size_t) p] = all_tok[(size_t) i];
                grouped_w[(size_t) p] = all_wf[(size_t) i];
            }
            groups.clear();
            for (int e = 0; e < n_expert_; ++e)
                if (counts[(size_t) e] > 0) groups.push_back({e, off[(size_t) e], counts[(size_t) e]});
        };
        g_tok_count_.resize((size_t) n);
        g_tok_cursor_.resize((size_t) n);
        auto build_chunks = [&](const std::vector<PromptGroup>& groups, const std::vector<int32_t>& gtok,
                                const std::vector<float>& gw, uintptr_t base, auto&& offset_of, bool streamed) {
            size_t gi = 0;
            int g_at = 0;
            const size_t chunk_cap = (size_t) gqa_route_chunk_;
            while (gi < groups.size()) {
                const size_t ci = g_chunks_.size();
                if (ci >= gqa_max_chunks_) break;
                uint8_t* ch = gqa_desc_h_ + ci * gqa_desc_chunk_bytes_;
                int32_t* bounds = (int32_t*) (ch + gqa_off_bounds_);
                int32_t* rtok = (int32_t*) (ch + gqa_off_tok_);
                float* rw = (float*) (ch + gqa_off_w_);
                int rows = 0, mats = 0, max_rows = 0;
                bounds[0] = 0;
                g_ch_exp_.clear();
                g_ch_cnt_.clear();
                while (gi < groups.size() && (size_t) rows < chunk_cap) {
                    const PromptGroup& gr = groups[gi];
                    const int avail = gr.count - g_at;
                    const int take = (int) std::min<size_t>((size_t) avail, chunk_cap - (size_t) rows);
                    if (take <= 0) break;
                    std::memcpy(rtok + rows, gtok.data() + gr.start + g_at, (size_t) take * sizeof(int32_t));
                    std::memcpy(rw + rows, gw.data() + gr.start + g_at, (size_t) take * sizeof(float));
                    g_ch_exp_.push_back(gr.e);
                    g_ch_cnt_.push_back(take);
                    rows += take;
                    bounds[mats + 1] = rows;
                    ++mats;
                    if (take > max_rows) max_rows = take;
                    g_at += take;
                    if (g_at >= gr.count) {
                        ++gi;
                        g_at = 0;
                    }
                }
                if (rows == 0) break;
                int64_t* at_up = (int64_t*) (ch + gqa_off_at_up_);
                int64_t* at_down = (int64_t*) (ch + gqa_off_at_down_);
                for (int k = 0; k < mats; ++k) {
                    at_up[k] = offset_of(g_ch_exp_[(size_t) k]);
                    at_down[k] = at_up[k] + (int64_t) L.gu2();
                }
                int32_t* tok_off = (int32_t*) (ch + gqa_off_tok_off_);
                int32_t* pos_idx = (int32_t*) (ch + gqa_off_pos_idx_);
                float* pos_w = (float*) (ch + gqa_off_pos_w_);
                std::fill(g_tok_count_.begin(), g_tok_count_.begin() + n, 0);
                for (int i = 0; i < rows; ++i) ++g_tok_count_[(size_t) rtok[i]];
                tok_off[0] = 0;
                for (int t = 0; t < n; ++t) tok_off[t + 1] = tok_off[t] + g_tok_count_[(size_t) t];
                for (int t = 0; t < n; ++t) g_tok_cursor_[(size_t) t] = tok_off[t];
                for (int i = 0; i < rows; ++i) {
                    const int t = rtok[i];
                    const int p = g_tok_cursor_[(size_t) t]++;
                    pos_idx[p] = i;
                    pos_w[p] = rw[i];
                }
                g_chunks_.push_back({base, rows, mats, max_rows, streamed});
            }
        };
        if (total_resident > 0) {
            group_routes(g_counts_, g_all_exp_, g_all_tok_, g_all_wf_, g_grouped_tok_, g_grouped_w_, g_off_,
                         g_cursor_, g_groups_);
            uintptr_t base = ~(uintptr_t) 0;
            for (const PromptGroup& gr : g_groups_) {
                const uintptr_t sp = (uintptr_t) L.slot[(size_t) gr.e];
                if (sp < base) base = sp;
            }
            build_chunks(g_groups_, g_grouped_tok_, g_grouped_w_, base,
                         [&](int e) { return (int64_t) ((uintptr_t) L.slot[(size_t) e] - base); }, false);
        } else {
            g_groups_.clear();
        }
        const int n_res_chunks = (int) g_chunks_.size();
        if (total_stream > 0) {
            group_routes(s_counts_, s_all_exp_, s_all_tok_, s_all_wf_, s_grouped_tok_, s_grouped_w_, s_off_,
                         s_cursor_, s_groups_);
            build_chunks(s_groups_, s_grouped_tok_, s_grouped_w_, (uintptr_t) gqa_stage_,
                         [&](int e) {
                             return (int64_t) s_slot_[(size_t) e] * (int64_t) gqa_slot_stride_;
                         },
                         true);
        } else {
            s_groups_.clear();
        }
        const int n_total_chunks = (int) g_chunks_.size();
        const int n_stream_chunks = n_total_chunks - n_res_chunks;
        auto launch_chunk = [&](int ci) {
            const PromptChunk& pc = g_chunks_[(size_t) ci];
            uint8_t* ch = gqa_desc_ + (size_t) ci * gqa_desc_chunk_bytes_;
            const int32_t* bounds = (const int32_t*) (ch + gqa_off_bounds_);
            const int64_t* at_up = (const int64_t*) (ch + gqa_off_at_up_);
            const int64_t* at_down = (const int64_t*) (ch + gqa_off_at_down_);
            const int32_t* rtok = (const int32_t*) (ch + gqa_off_tok_);
            const int32_t* tok_off = (const int32_t*) (ch + gqa_off_tok_off_);
            const int32_t* pos_idx = (const int32_t*) (ch + gqa_off_pos_idx_);
            const float* pos_w = (const float*) (ch + gqa_off_pos_w_);
            const void* wbase = (const void*) pc.base;
            nemochonk::i8_quantize_q8(latent_in_, rtok, latent_, pc.rows, latent_, gqa_xq_in_, st_);
            if (!kernels::gemm_iq_i8_grouped((int) L.gu_type, wbase, L.gu_stride, n_ff_expert_, latent_, gqa_xq_in_,
                                             pc.rows, bounds, pc.mats, pc.max_rows, nullptr, gqa_hid_, n_ff_expert_,
                                             st_, nullptr, at_up))
                throw std::runtime_error("nemochonk: grouped prompt up failed");
            nemochonk::sqrelu_i8_quantize_q8(gqa_hid_, pc.rows, n_ff_expert_, gqa_xq_hid_, 16.0f, st_);
            if (!kernels::gemm_iq_i8_grouped((int) L.d_type, wbase, L.d_bytes, latent_, n_ff_expert_, gqa_xq_hid_,
                                             pc.rows, bounds, pc.mats, pc.max_rows, nullptr, gqa_delta_, latent_, st_,
                                             nullptr, at_down))
                throw std::runtime_error("nemochonk: grouped prompt down failed");
            nemochonk::gqa_reduce(gqa_delta_, tok_off, pos_idx, pos_w, n, latent_, latent_out_, st_);
        };
        if (n_total_chunks > 0) {
            ck(cudaMemcpyAsync(gqa_desc_, gqa_desc_h_, (size_t) n_total_chunks * gqa_desc_chunk_bytes_,
                               cudaMemcpyHostToDevice, cs(st_)),
               "prompt gpu descriptors");
            ck(cudaMemsetAsync(latent_out_, 0, nl * sizeof(float), cs(st_)), "latent out zero");
            for (int ci = 0; ci < n_res_chunks; ++ci) launch_chunk(ci);
            flush_gpu_queue(st_);
        }
        static const bool route_stats = [] {
            const char* v = std::getenv("STRATA_NEMO_ROUTES");
            return v != nullptr && v[0] != '0';
        }();
        cudaError_t copy_err = cudaSuccess;
        std::atomic<double> copy_elapsed{0.0};
        const double copy_t0 = route_stats ? nemo_now_ms() : 0.0;
        std::thread copy_thr;
        // Declared after copy_thr and every local captured by reference so unwinding joins
        // copy_thr before any referenced stack variable is destroyed.
        strata::poly::JoinGuard copy_guard(copy_thr);
        if (!copy_list.empty()) {
            const int copy_dev = device_;
            copy_thr = std::thread([&, copy_dev]() {
                cudaError_t err = cudaSetDevice(copy_dev);
                if (err != cudaSuccess) {
                    copy_err = err;
                    return;
                }
                const cudaStream_t cst = cs(gqa_copy_st_);
                const bool use_bounce = gqa_copy_bounce_ && gqa_copy_ev_[0] && gqa_copy_ev_[1];
                for (size_t ci = 0; ci < copy_list.size(); ++ci) {
                    const auto& cp = copy_list[ci];
                    const int e = cp.second;
                    const uint8_t* src_up = L.exp_gate + (size_t) e * L.gu_stride;
                    const uint8_t* src_dn = L.exp_down + (size_t) e * L.d_bytes;
                    uint8_t* dst = (uint8_t*) gqa_stage_ + (size_t) cp.first * gqa_slot_stride_;
                    if (use_bounce) {
                        const int buf = (int) (ci & 1u);
                        if (ci >= 2) {
                            err = cudaEventSynchronize((cudaEvent_t) gqa_copy_ev_[buf]);
                            if (err != cudaSuccess) {
                                copy_err = err;
                                return;
                            }
                        }
                        uint8_t* bdst = (uint8_t*) gqa_copy_bounce_ + (size_t) buf * gqa_slot_stride_;
                        std::memcpy(bdst, src_up, L.gu_bytes);
                        std::memcpy(bdst + L.gu2(), src_dn, L.d_bytes);
                        err = cudaMemcpyAsync(dst, bdst, L.gu2() + L.d_bytes, cudaMemcpyHostToDevice, cst);
                        if (err == cudaSuccess) err = cudaEventRecord((cudaEvent_t) gqa_copy_ev_[buf], cst);
                    } else {
                        err = cudaMemcpyAsync(dst, src_up, L.gu_bytes, cudaMemcpyHostToDevice, cst);
                        if (err == cudaSuccess)
                            err = cudaMemcpyAsync(dst + L.gu2(), src_dn, L.d_bytes, cudaMemcpyHostToDevice, cst);
                    }
                    if (err != cudaSuccess) {
                        copy_err = err;
                        return;
                    }
                }
                copy_err = cudaStreamSynchronize(cst);
                if (route_stats) copy_elapsed.store(nemo_now_ms() - copy_t0, std::memory_order_relaxed);
            });
        }
        const bool cpu_any = !prompt_ce_.empty();
        if (route_stats) {
            int cpu_uniq = 0;
            std::vector<int> seen((size_t) n_expert_, 0);
            for (int t = 0; t < n; ++t) {
                for (int k = 0; k < n_used_; ++k) {
                    const int e = ids_p[(size_t) t * n_used_ + (size_t) k];
                    if (e < 0 || e >= n_expert_ || L.slot[(size_t) e]) continue;
                    if (any_stream && s_slot_[(size_t) e] >= 0) continue;
                    if (!seen[(size_t) e]) {
                        seen[(size_t) e] = 1;
                        ++cpu_uniq;
                    }
                }
            }
            std::fprintf(stderr,
                         "nemo routes il=%d n=%d gpu_routes=%d stream_routes=%d cpu_routes=%d gpu_experts=%d "
                         "stream_experts=%d hits=%d copies=%d cpu_experts=%d chunks=%d+%d\n",
                         il, n, total_resident, total_stream, (int) prompt_ce_.size(), (int) g_groups_.size(),
                         n_selected_stream, stream_hits, (int) copy_list.size(), cpu_uniq, n_res_chunks,
                         n_stream_chunks);
        }
        const double cc0 = pmode ? nemo_now_ms() : 0.0;
        if (cpu_any)
            strata::poly::cpu_experts(*workers_, prompt_ce_.data(), (int) prompt_ce_.size(), n, (int) L.gu_type,
                                      (int) L.u_type, (int) L.d_type, latent_, n_ff_expert_, lin_h, 16.0f, false,
                                      lat_h, nullptr, nullptr, nullptr, 0.f, 0.f, true);
        if (pmode) nemo_prof_add(19, nemo_now_ms() - cc0);
        const double join_t0 = route_stats ? nemo_now_ms() : 0.0;
        copy_guard.join();
        if (route_stats)
            std::fprintf(stderr, "nemo stream il=%d selected=%d hits=%d misses=%d bytes=%.1fMiB copy=%.2f join=%.2f ms\n",
                         il, n_selected_stream, stream_hits, (int) copy_list.size(),
                         (double) copy_list.size() * (double) gqa_slot_stride_ / 1048576.0,
                         copy_elapsed.load(std::memory_order_relaxed), nemo_now_ms() - join_t0);
        if (copy_err != cudaSuccess) ck(copy_err, "streamed expert copy");
        for (int ci = n_res_chunks; ci < n_total_chunks; ++ci) launch_chunk(ci);
        if (n_total_chunks > 0) {
            if (cpu_any) {
                ck(cudaMemcpyAsync(gqa_cpu_dev_, lat_h, nl * sizeof(float), cudaMemcpyHostToDevice, cs(st_)),
                   "latent cpu");
                axpy(gqa_cpu_dev_, 1.0f, latent_out_, (int) nl, true, st_);
            }
        } else if (cpu_any) {
            ck(cudaMemcpyAsync(latent_out_, lat_h, nl * sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "latent out");
            ck(cudaStreamSynchronize(cs(st_)), "latent out");
        } else {
            ck(cudaMemsetAsync(latent_out_, 0, nl * sizeof(float), cs(st_)), "latent out zero");
        }
        if (pmode) {
            nemo_prof_add(15, nemo_now_ms() - ex0);
            nemo_prof_add(24, nemo_now_ms() - cp0);
        }
        const double o0 = pmode ? nemo_now_ms() : 0.0;
        rms_norm(latent_out_, fp(B.routed_norm), latent_out_, latent_, n, rms_eps_, st_);
        lin(B.latent_up, latent_out_, h_, n);
        axpy(h_, 1.0f, fo_, n * n_embd_, true, st_);
        if (pmode) {
            if (ps) nemo_profile_sync(cs(st_));
            nemo_prof_add(16, nemo_now_ms() - o0);
            nemo_prof_add(23, nemo_now_ms() - moe_h0);
        }
        return;
    }
#endif
}

// ---------------------------------------------------------------- draft block (MTP)

void Nemochonk::check_draft_block() {
    if (blocks_.size() <= (size_t) n_layer_) throw std::logic_error("nemochonk: the draft block was not loaded");
    const Block& B = blocks_[(size_t) n_layer_];
    if (B.mixer != Mixer::kAttn || B.ffn != Ffn::kMoe)
        throw std::runtime_error("nemochonk: the draft block is not an attention + MoE block");
}

// The draft block's rows of the model's tokens: its attention keeps them for the guesses, but computes no output.
void Nemochonk::attn_store_only(Block& B, int n, int64_t pos) {
#if defined(STRATA_GPU_METAL)
    metal_attn_store_only(B, n, pos);
#elif defined(STRATA_GPU_SYCL)
    (void) B; (void) n; (void) pos;
#else
    if (n <= 0) return;
    lin_pair(B.wk_a, B.wv_a, xn_, k_, v_, n, xq_);
    if (basinkv_on()) {
        BasinKvPool* pool = basinkv_cur();
        if (!pool) return;
        pool->pad_zeros_to(B.basin_layer, (int32_t) pos, st_);
        if (n == 1) {
            pool->append_decode_token_f32(B.basin_layer, k_, v_, (int32_t) pos, st_);
        } else if (n <= 16) {
            pool->sync_host_state(st_);
            if ((int32_t) pos < pool->seq_len(B.basin_layer)) pool->truncate_layer(B.basin_layer, (int32_t) pos, st_);
            const size_t kv_s = (size_t) n_kv_attn_ * (size_t) head_dim_;
            for (int t = 0; t < n; ++t)
                pool->append_decode_token_f32(B.basin_layer, k_ + (size_t) t * kv_s, v_ + (size_t) t * kv_s,
                                              (int32_t) (pos + t), st_);
        } else {
            pool->append_prefill_chunk_f32(B.basin_layer, k_, v_, (int32_t) pos, n, st_, false);
        }
        return;
    }
    const int kv_dim = n_kv_attn_ * head_dim_;
    if (kv_q8_) {
        store_q8(k_, B.k_codes, B.k_scales, kv_dim, pos, n, st_);
        store_q8(v_, B.v_codes, B.v_scales, kv_dim, pos, n, st_);
    } else {
        store_f16(k_, B.k_cache, kv_dim, pos, n, st_);
        store_f16(v_, B.v_cache, kv_dim, pos, n, st_);
    }
    lin(B.idx_k, xn_, h_, n, xq_);
    layer_norm(h_, fp(B.idx_k_norm), fp(B.idx_k_norm_b), idx_k_, idx_dim_, n, idx_norm_eps_, st_);
    store_f16(idx_k_, B.idx_keys, idx_dim_, pos, n, st_);
#endif
}

// The block that guesses ahead is one more attention layer.
void Nemochonk::block_attend(int64_t pos, int n) {
    if (!draft_ || n <= 0) return;
    attn_layer(blocks_[(size_t) n_layer_], n_layer_, n, pos);
}

void Nemochonk::block_rows(int64_t pos, int n) {
    if (!draft_ || n <= 0) return;
    attn_store_only(blocks_[(size_t) n_layer_], n, pos);
}

// keep() puts the recurrent state back to a token of the window; the rows after it are the block's again.
void Nemochonk::on_zero_draft_gap(int64_t from, int64_t to) {
#if defined(STRATA_GPU_METAL)
    metal_on_zero_draft_gap(from, to);
#elif !defined(STRATA_GPU_SYCL)
    if (!draft_ || (int) blocks_.size() <= n_layer_) return;
    Block& B = blocks_[(size_t) n_layer_];
    if (basinkv_on()) {
        BasinKvPool* pool = basinkv_cur();
        if (pool && B.basin_layer >= 0) pool->pad_zeros_to(B.basin_layer, (int32_t) to, st_);
        return;
    }
    if (!B.k_cache && !B.k_codes) return;
    from = std::max<int64_t>(0, from);
    to = std::min<int64_t>(to, opt_.max_context);
    if (to <= from) return;
    const size_t rows = (size_t) (to - from);
    const size_t kv_dim = (size_t) n_kv_attn_ * (size_t) head_dim_;
    const size_t idx_bytes = (size_t) idx_dim_ * sizeof(uint16_t);
    if (kv_q8_) {
        const size_t codes_bytes = rows * kv_dim, scales_bytes = rows * (kv_dim / 32) * sizeof(uint16_t);
        zero_vram(B.k_codes + (size_t) from * kv_dim, codes_bytes);
        zero_vram((uint8_t*) B.k_scales + (size_t) from * (kv_dim / 32) * sizeof(uint16_t), scales_bytes);
        zero_vram(B.v_codes + (size_t) from * kv_dim, codes_bytes);
        zero_vram((uint8_t*) B.v_scales + (size_t) from * (kv_dim / 32) * sizeof(uint16_t), scales_bytes);
    } else {
        const size_t kv_bytes = kv_dim * sizeof(uint16_t);
        zero_vram((uint8_t*) B.k_cache + (size_t) from * kv_bytes, rows * kv_bytes);
        zero_vram((uint8_t*) B.v_cache + (size_t) from * kv_bytes, rows * kv_bytes);
    }
    zero_vram((uint8_t*) B.idx_keys + (size_t) from * idx_bytes, rows * idx_bytes);
#else
    (void) from;
    (void) to;
#endif
}

// One guessed token through the block that guesses ahead at pos() + i.  It is a full-attention MoE block without
// hyper-connection streams, so its mixer and FFN write to the ordinary buffers and its output goes through the
// model's own head.
void Nemochonk::draft_step(int32_t token, int i) {
#if defined(STRATA_GPU_METAL)
    metal_draft_step(token, i);
#elif defined(STRATA_GPU_SYCL)
    (void) token; (void) i;
#else
    Layer& L = layers_[(size_t) n_layer_];
    Block& B = blocks_[(size_t) n_layer_];
    float* own = hn_ + n_embd_;   // the block's output, which stands in for the model's from the second guess on
    float* x = draft_input(&token, pos_ + i, i == 0 ? hn_ : own, 1);

    // The router and latent input depend only on the pre-mixer residual: queue them before the mixer, as
    // layer_head() does, so routing runs while the card does the attention.
    rms_norm(x, fp(B.ffn_pre_exp_norm), shortcut_, n_embd_, 1, rms_eps_, st_);
    bool routed_latent = false;
    if (L.gate_inp.type == 0 && L.gate_inp.scale == 1.0f && B.latent_down.type == kTypeQ8_0 &&
        B.latent_down.scale == 1.0f && xq_short_) {
        kernels::native_quantize_q8_1(shortcut_, xq_short_, n_embd_, 1, st_);
        routed_latent = nemochonk::decode_router_latent(L.gate_inp.p, B.latent_down.p, shortcut_, xq_short_,
                                                        dec_rl_lat_, n_embd_, n_expert_, latent_, st_);
    }
    if (!routed_latent) {
        lin(L.gate_inp, shortcut_, dec_rl_lat_, 1);
        lin(B.latent_down, shortcut_, dec_rl_lat_ + n_expert_, 1);
    }
    ck(cudaMemcpyAsync(h_dec_log_, dec_rl_lat_, ((size_t) n_expert_ + (size_t) latent_) * sizeof(float),
                       cudaMemcpyDeviceToHost, cs(st_)),
       "draft router");
    ck(cudaEventRecord((cudaEvent_t) moe_ev_, cs(st_)), "draft moe ready");
    flush_gpu_queue(st_);
    kernels::native_quantize_q8_1(dec_rl_lat_ + n_expert_, xq_lat_, latent_, 1, st_);

    attn_layer(B, n_layer_, 1, pos_ + i);
    axpy(ao_, 1.f, x, n_embd_, true, st_);
    rms_norm(x, fp(L.ffn_norm), xn_, n_embd_, 1, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_, 1, st_);
    tok_ = nullptr;   // a guess's row has no token of the sequence
    moe_ffn(B, n_layer_, 1);
    axpy(h_, 1.f, fo_, n_embd_, true, st_);   // the shared expert onto the routed sum
    axpy(fo_, 1.f, x, n_embd_, true, st_);    // and the residual
    rms_norm(x, fp(d_head_), own, n_embd_, 1, rms_eps_, st_);
    Dev head = output_;
    head.n_out = draft_rows();
    lin(head, own, logits_, 1);
    finish_logits(logits_, 1);
#endif
}

}  // namespace strata::poly
