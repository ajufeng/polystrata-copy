// src/poly/qwen4_kernels.hpp - CUDA/HIP kernels for Qwen4 (general.architecture == "qwen4exp").
//
// Pure CUDA/HIP C++ (no CUDA-only inline PTX) so CUDA and wave32 HIP build the same sources.
// Every decode kernel reads positions from `at` on the device when given so layers stay CUDA Graph capturable.
#pragma once

#include "strata/poly/kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::poly {

// ---- 1. Fused Gated Residual (Hyper-Connection, arbitrary n_embd, hc, hc_lr) ----

/// Per-stream RMSNorm over [rows, hc, n_embd] with weights w_norm [hc * n_embd].
/// When xq != nullptr (requires n_embd % 32 == 0), also quantizes xn to Q8_1 blocks in the same launch.
void q4_gr_norm_quant(const float* r, const float* w_norm, float* xn, void* xq,
                      int n_embd, int hc, int rows, float eps, void* stream);

/// Residual scatter write in place on r [rows, hc * n_embd]:
///   r[t, c, d] += block_out[t, d] * (2.0f * sigmoid(inject[t, c] / hc)).
void q4_gr_write(float* r, const float* block_out, const float* inject,
                 int n_embd, int hc, int rows, void* stream);

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
/// Doorbell immediate + deferred merge for Qwen4 Hyper-Connections: adds immediate misses into fo_ (same layer)
/// and scatters deferred previous-layer misses directly into r_ using prev_inj (that layer's saved hc_ffn weights),
/// bypassing current-layer shared gating (sg_) and current-layer gr_inj_ffn_.
void bell_add_q4_defer(const ExpertBell* bell, uint32_t* seq, const float* hy_imm, float* fo,
                       const float* hy_def0, const float* hy_def1, float* r, const float* prev_inj,
                       int n_embd, int hc, int rows, void* stream);
#endif

/// Fused residual write of the previous sub-layer + per-stream RMSNorm of the next sub-layer + optional Q8_1 quant.
/// Updates r in place, writes xn [rows, hc * n_embd], and (when xq != nullptr) Q8_1 blocks of xn into xq.
void q4_gr_write_norm_quant(float* r, const float* block_out, const float* prev_inject,
                            const float* w_norm, float* xn, void* xq,
                            int n_embd, int hc, int rows, float eps, void* stream);

/// Splits merged down+inject projection output [rows, hc_lr + hc] into:
///   lo[t, k]     = silu(in[t, k] / hc),   k in [0, hc_lr)
///   inject[t, c] = in[t, hc_lr + c],      c in [0, hc)
/// When lo_xq != nullptr (requires hc_lr % 32 == 0), also quantizes lo to Q8_1 blocks in the same launch.
void q4_gr_split_silu_quant(const float* lo_inj, float* lo, void* lo_xq, float* inject,
                            int hc_lr, int hc, int rows, void* stream);

/// In-place silu(lo / hc) over [rows, hc_lr], with optional fused Q8_1 quantization into lo_xq.
void q4_gr_silu_quant(float* lo, void* lo_xq, int hc_lr, int hc, int rows, void* stream);

/// Gated stream mean over [rows, hc, n_embd]:
///   mixed[t, d] = (1 / hc) * sum_c xn[t, c, d] * sigmoid(gate[t, c, d]).
/// When mixed_xq != nullptr (requires n_embd % 32 == 0), also quantizes mixed to Q8_1 blocks in the same launch.
void q4_gr_gate_mean_quant(const float* xn, const float* gate, float* mixed, void* mixed_xq,
                           int n_embd, int hc, int rows, void* stream);

// ---- 2. PLE N-gram Engram (blk.1) ----

/// Fused PLE gating and pre-conv normalization over [rows, hc, n_embd]:
///   1) grouped RMSNorm on ple_k (w_norm_key) and hidden r (w_norm_query)
///   2) per-stream dot s = dot(k, q) / sqrt(n_embd), gate = sigmoid(sgn(s) * sqrt(max(|s|, 1e-6)))
///   3) gated[t, c, d] = ple_v[t, d] * gate[t, c]
///   4) conv_in = grouped RMSNorm(gated, w_norm_conv)
void q4_ple_gate_norm(const float* ple_k, const float* ple_v, const float* hidden,
                      const float* w_norm_key, const float* w_norm_query, const float* w_norm_conv,
                      float* gated, float* conv_in, int n_embd, int hc, int rows, float eps, void* stream);

/// Dilated causal depthwise conv1d (kernel=conv_k, dilation=dil, hist=(conv_k-1)*dil) + SiLU + residual add:
///   hidden += gated + silu(conv1d(conv_in, hist, w_conv)),
/// and advances hist [D, hist_len] (oldest-first per channel). Supports window snapshots via snap / stride / snaps.
void q4_ple_conv_res(const float* conv_in, const float* gated, const float* w_conv,
                     float* hist, float* hidden, int channels, int conv_k, int dil, int rows,
                     void* stream, float* snap = nullptr, size_t stride = 0, unsigned snaps = 0);

/// Multi-sequence variant of q4_ple_conv_res for Engine::step().
void q4_ple_conv_res_seqs(const float* conv_in, const float* gated, const float* w_conv,
                          const SeqStates& seqs, float* hidden, int channels, int conv_k, int dil, void* stream);

// ---- 3. QSA Indexer & Sparse GQA Attention ----

/// Stores raw indexer keys [rows, idx_dim] into the 32-row ring idx_raw_ring [32, idx_dim], and for every position
/// completing a block of idx_block tokens computes:
///   pooled[b] = IMRoPE(RMSNorm(mean(raw[4b..4b+3]), w_k_norm, eps), first_member_pos).
/// When `at` is non-null, reads {pos, turn} from device `at` (CUDA Graph capturable).
/// When `block_axes` is non-null (image prompts), uses block_axes[t*3 + axis] for token t completing a block.
void q4_idx_store_pool(const float* idx_kraw, const float* w_k_norm, float* idx_raw_ring, float* idx_pool,
                       int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
                       int64_t pos, int64_t turn0, int rows, float eps, void* stream,
                       const long long* at = nullptr, const int32_t* block_axes = nullptr);

/// Multi-sequence variant of q4_idx_store_pool for Engine::step() (up to 32 rows across sequences).
struct Q4IdxSeqs {
    static constexpr int kMax = 32;
    float* raw_ring[kMax] = {};
    float* pool[kMax] = {};
};
void q4_idx_store_pool_seqs(const float* idx_kraw, const float* w_k_norm, const Q4IdxSeqs& seqs,
                            const long long* at, int idx_dim, int idx_block, int n_rot, float theta_scale,
                            int sections, int rows, float eps, void* stream);

/// Scores complete pooled blocks b in [0, max_blocks) for `rows` queries idx_q [rows, idx_heads, idx_dim]:
///   score[t, b] = (b < (p+1)/idx_block) ? (1/sqrt(idx_dim)) * sum_h relu(dot(idx_q[t, h], idx_pool[b])) : -inf.
void q4_qsa_score(const float* idx_q, const float* idx_pool, float* score, int score_stride,
                  int max_blocks, int idx_heads, int idx_dim, int idx_block,
                  int64_t pos, int rows, void* stream, const long long* at = nullptr);

/// Exact radix top-k selection of top_blocks complete blocks (ascending block index tie-breaking, emitted in
/// ascending order) + incomplete tail positions (p+1)%idx_block -> sel_ids [rows, sel_cap] and sel_count [rows].
/// When (p+1)/idx_block <= top_blocks, emits 0..p directly.
void q4_qsa_topk(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                 int top_blocks, int idx_block, int64_t pos, int rows, void* stream,
                 const long long* at = nullptr);

/// Sparse GQA attention over sel_ids [rows, sel_cap] (sel_count [rows] valid cells per token).
/// Supports FP16 caches (keys/vals) or Q8_0 caches (kq8/vq8 with codes != nullptr; also used by Q4_0 via Q8 unpack).
/// Uses split-K chunked decode + merge when rows <= 16 and part_buf fits, else single-pass batched online softmax.
/// `ring` > 0 indexes cache rows modulo `ring` (for resident ring caches when all selected cells lie in VRAM).
void q4_qsa_attend(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                   const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                   float* out, float* part_buf, size_t part_floats,
                   int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream);
/// For tests: false makes q4_qsa_attend() take the general batch kernel for eight query heads a KV head too, the
/// code the eight-head instance stands in for, so the two can be compared bit for bit (default true).
void q4_qsa_attend_g8(bool on);
void q4_qsa_score_tiled(bool on);   // the tiled prompt kernel (default) or the warp-per-block one, for tests

// ---- 4. MTP (blk.40) Input Fusion ----

/// Builds eh_proj input [rows * hc, 2 * n_embd] from token embeddings e [rows, n_embd] and trunk residual
/// h [rows, hc * n_embd]: row (t * hc + c) = [rms_norm(e[t], w_enorm) | rms_norm(h[t, c], w_hnorm[c])].
void q4_mtp_eh_concat(const float* e, const float* h, const float* w_enorm, const float* w_hnorm,
                      float* eh_in, int n_embd, int hc, int rows, float eps, void* stream);

/// Splits a row-major [rows, na + nb] matrix into contiguous [rows, na] (out_a) and [rows, nb] (out_b).
void q4_split_2d(const float* in, float* out_a, float* out_b, int na, int nb, int rows, void* stream);

// ---- 5. Fused GDN Decode (conv4+SiLU+L2+gates, register state update, strided sigmoid output+Q8_1) ----

/// Fused Qwen4 GDN decode path for merged qkv_gate [rows, conv_dim + d_inner] and beta_alpha [rows, 2 * v_heads]:
/// replaces 2x q4_split_2d + conv4_silu + gdn_norm + gdn_gates + gdn_state + gdn_out + Q8_1 quant (8 launches -> 3).
/// When out_xq != nullptr (requires d_inner % 32 == 0), writes Q8_1 blocks of `out` into out_xq for B.wo.
void q4_gdn_decode_fused(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                         float* past, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                         const float* dt, const float* a, float* state, const float* o_norm,
                         float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int rows,
                         float eps, void* stream, float* snap_past = nullptr, float* snap_state = nullptr,
                         size_t stride = 0, unsigned snaps = 0);

#if !defined(STRATA_GPU_METAL)
/// Multi-sequence variant of q4_gdn_decode_fused for Engine::step() (replaces 2x q4_split_2d + conv4_silu_seqs +
/// gdn_step_seqs_sigmoid + B.wo Q8_1 quant: 8 launches -> 3 launches across all sequences in one pass).
void q4_gdn_decode_fused_seqs(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                              const SeqStates& seqs_conv, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                              const float* dt, const float* a, const SeqStates& seqs_gdn, const float* o_norm,
                              float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int rows,
                              float eps, void* stream);
#endif

#if defined(STRATA_GPU_METAL)
/// Fused shared-expert scalar gate + in-place scale: for each row t in [0, rows), computes
/// s = sigmoid(dot(w_gate, xn[t])) and scales fo[t, :] *= s in one launch.
void q4_shexp_gate_mul(const float* w_gate, const float* xn, float* fo, int n_embd, int rows, void* stream);

/// Fused GR up-projection + sigmoid gate + hc-stream mean + optional Q8_1 quantization on Metal:
/// replaces lin(w_up, gr_lo, gr_gate, rows, q_up) + q4_gr_gate_mean_quant(gr_xn, gr_gate, out, out_xq, ...).
/// Supported for hc == 4, hc_lr == 256, rows in 1..8, n_embd % 32 == 0, w_type in {Q6_K (14), Q8_0 (8), Q4_K (12)}.
/// Returns true if launched, false to fall back to separate lin + q4_gr_gate_mean_quant.
bool q4_gr_up_gate_mean_quant(const void* w_up, int w_type, const void* lo_q8, const float* gr_xn,
                              float* out, void* out_xq, int n_embd, int hc, int hc_lr, int rows, void* stream);
#else
// ---- 6. CUDA/HIP Fused MoE & GR Acceleration Kernels ----

/// Fused SwiGLU clamp + Q8_1 quantization directly into q8 (separate gate [rows, n] and up [rows, n]; n % 32 == 0).
/// Bitwise identical to swiglu_clamp(gate, up, h, rows * n, limit) followed by native_quantize_q8_1(h, q8, rows * n, 1).
void q4_swiglu_clamp_q8_1(const float* gate, const float* up, void* q8, int n, int rows, float limit, void* stream);

/// Fused GR down(+inject) GEMV + split + SiLU(/hc) + optional Q8_1 quantization of lo (rows in 1..8).
/// Supports Q8_0 (type=8), Q6_K (type=14, hc_dim % 256 == 0), and BF16 (type=30, hc_dim % 8 == 0).
/// Returns false (nothing launched) if the weight type or geometry is outside the fused fast path.
/// When lo_xq != nullptr, q8_cnt must point to >= (hc_lr / 32) zero-initialized uint32 counters (self-resetting).
bool q4_gr_down_silu_quant(int w_type, const void* w, const void* xn_xq, const float* xn_f32,
                           float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                           int hc_dim, int hc_lr, int hc, bool has_inject, int rows, void* stream);

/// Fused GR up GEMV + sigmoid gate + stream mean + optional Q8_1 quantization of mixed (rows in 1..8).
/// Eliminates the [rows, hc * n_embd] gr_gate_ DRAM round-trip and separate gate_mean launch.
/// Uses 4 columns per block (n_embd / 4 blocks) to saturate high-SM GPUs (RTX 4090/5090).
/// Supports Q6_K (type=14, hc_lr % 256 == 0), Q8_0 (type=8, hc_lr % 32 == 0), and BF16 (type=30, hc_lr % 8 == 0).
/// When mixed_xq != nullptr, q8_cnt must point to >= (n_embd / 32) zero-initialized uint32 counters (self-resetting).
/// Returns false (nothing launched) if the weight type or geometry is outside the fused fast path.
bool q4_gr_up_gate_mean_quant(int w_type, const void* w_up, const void* lo_xq, const float* lo_f32,
                              const float* xn, float* mixed, void* mixed_xq, unsigned* q8_cnt,
                              int n_embd, int hc, int hc_lr, int rows, void* stream);

/// Fused MoE combine + GR tail write + optional DFlash2 HC mean tap:
///   1) fo_i = fo[t, i] * sigmoid(sg[t]) + sum_k (w[t,k] * down_scale[ids[t,k]]) * d[t,k,i]
///   2) r[t, c, i] = fmaf(fo_i, 2 * sigmoid(inject[t, c] / hc), r[t, c, i])  for c = 0..hc-1
///   3) if tap_out != nullptr: tap_out[t * tap_stride + i] = mean_c r[t, c, i]
/// Bit-for-bit identical to mul_sigmoid + expert_weights + moe_sum + q4_gr_write (+ tap_hc_mean).
void q4_moe_combine_gr_write(float* r, const float* fo, const float* sg, const float* d,
                             const float* w, const float* down_scale, const int32_t* ids,
                             const float* inject, float* tap_out, int64_t tap_stride,
                             int n_embd, int n_used, int hc, int rows, void* stream);

/// Test override for STRATA_POLY_GR_FAST (opt-in float4 MoE combine + fence-free GR + Q4_K/Q5_K GR):
/// -1 = read STRATA_POLY_GR_FAST env (default OFF), 0 = force OFF, 1 = force ON.
void q4_gr_fast_override(int mode);

/// Fused attention output gate (att * sigmoid(qg + head_dim)) + Q8_1 quantization directly into q8 for B.wo.
/// Bitwise identical to mul_sigmoid(att, qg + head_dim, head_dim, rows * n_head, 2 * head_dim, false) followed by
/// native_quantize_q8_1(att, q8, n_head * head_dim, rows).
void q4_mul_sigmoid_q8_1(const float* att, const float* qg, void* q8, int head_dim, int n_head, int rows, void* stream);

// ---- 7. Opt-in Looped Qwen4 Cross-Pass Bridge Kernels (v3 & Open-Channel v4 delta_rms_match) ----

/// Prepares HCWorkspaceEntry inputs for [rows, hc, n_embd]:
///   ns[t, c] = rms_norm(s_prev[t, c], w_norm_s[c], eps)
///   na[t, c] = rms_norm(anchor[t, c], w_norm_a[c], eps)
///   cat_in[t, 0..hc*n_embd-1] = ns[t], cat_in[t, hc*n_embd..2*hc*n_embd-1] = na[t]
///   stats[(t*hc+c)*2 + 0] = rms(anchor[t, c])
///   stats[(t*hc+c)*2 + 1] = s_hat_mul_ref_rms ? rms(anchor[t, c]) : rms(anchor[t, c]) / rms(ns[t, c])
void q4_loop_entry_prep(const float* anchor, const float* s_prev,
                        const float* w_norm_s, const float* w_norm_a,
                        float* cat_in, float* stats,
                        int n_embd, int hc, int rows, float eps, bool s_hat_mul_ref_rms, void* stream);

/// Combines HCWorkspaceEntry low-rank projection output `delta` [rows, hc * n_embd] with `anchor` and `ns` (first half
/// of `cat_in`):
///   s_hat = ns * stats[1]
///   delta_eff = delta_rms_match ? delta * (stats[0] / rms(delta)) : delta
///   out = anchor + gs_tanh * (s_hat - anchor) + gm_eff * delta_eff
void q4_loop_entry_combine(const float* anchor, const float* cat_in, const float* delta, const float* stats,
                           const float* gs_tanh, const float* gm_eff, float* out,
                           int n_embd, int hc, int rows, float eps, bool delta_rms_match, void* stream);

/// Applies HCCrossPassMixer low-rank residual bridge in place on `x_io` [rows, hc * n_embd]:
///   delta_eff = delta_rms_match ? delta * (rms(x_io) / rms(delta)) : delta
///   x_io = one_plus_dk_eff * x_io + gamma_eff * delta_eff
void q4_loop_mixer_combine(float* x_io, const float* delta,
                           const float* one_plus_dk_eff, const float* gamma_eff,
                           int n_embd, int hc, int rows, float eps, bool delta_rms_match, void* stream);

/// Applies optional inference-time LoopCD-Hidden extrapolation in place on `s_final` [rows, hc * n_embd]:
///   ext = s_final + omega * (s_final - s_ref)
///   s_final = rms_match(ext, s_final)   (per-stream [n_embd] when per_stream=true, else global [hc*n_embd])
void q4_loop_cd_hidden(float* s_final, const float* s_ref, float omega,
                       int n_embd, int hc, int rows, bool per_stream, float eps, void* stream);
#endif

#if !defined(STRATA_GPU_METAL)
// ---- The MTP draft head screened by a 2-bit copy of the output matrix (CUDA, HIP; qwen4.cu) ----

/// Bytes of the 2-bit copy of n_rows rows of 2,048 (640 a row).
size_t q4_head2_bytes(int64_t n_rows);
/// Bytes of the scratch q4_head2_pick() takes.
size_t q4_head2_scratch_bytes(int64_t n_rows);
/// The copy of n_rows Q6_K rows of n_in (2,048) values: 2-bit levels, an FP16 scale a 32 values.
void q4_head2_pack(const void* head_q6k, int n_in, int64_t n_rows, void* copy, void* stream);
/// The guess for the head's input x (2,048 floats): every row scored from the copy, the ones within 5 of the best
/// (64 at most) from the Q6_K rows, the best of those into *out with its softmax probability, the other rows at
/// their copy's scores.  *out may be mapped host memory.
void q4_head2_pick(const void* copy, const void* head_q6k, const float* x, int64_t n_rows, void* scratch,
                   Likeliest* out, void* stream);

// ---- 8. Native Unrotated NVFP4-G16 KV Cache Kernels (--kv nvfp4, SM80+ CUDA; qwen4.cu) ----

/// Quantize `rows` K and V vectors [rows, n_kv, head_dim] into native NVFP4-G16 KV pools starting at row `pos`
/// (or wrapped modulo `ring` when `ring > 0`). Per-head stride is head_dim/2 + head_dim/16 bytes (144 B at HD=256).
void q4_kv_store_nvfp4(const float* k, const float* v, uint8_t* k_nvfp4, uint8_t* v_nvfp4,
                       int n_kv, int head_dim, int64_t pos, int rows, void* stream, int ring = 0);

/// CUDA Graph / multi-batch variant of q4_kv_store_nvfp4 reading the starting row from device `*at`.
void q4_kv_store_nvfp4_at(const float* k, const float* v, uint8_t* k_nvfp4, uint8_t* v_nvfp4,
                          int n_kv, int head_dim, const long long* at, int rows, int ring, void* stream);

/// Sparse QSA GQA attention directly over native NVFP4-G16 K/V pools.
/// Uses split-K fused CUDA decode when rows <= 16 and part_buf fits, SM80+ FP16 Tensor Core prompt attention
/// (exact E2M1 x UE4M3 -> FP16) when rows > 16 and dim == 256 on Ampere+, and fused SIMT batch fallback otherwise.
void q4_qsa_attend_nvfp4(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                         const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                         float* out, float* part_buf, size_t part_floats,
                         int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream);

/// For tests: false forces q4_qsa_attend_nvfp4() to take the fused SIMT batch kernel instead of the SM80+ FP16
/// Tensor Core prompt kernel so the two can be compared against each other and FP64 (default true).
void q4_qsa_attend_nvfp4_tc(bool on);

/// Dense causal (or `whole`) GQA attention directly over native NVFP4-G16 K/V pools.
/// Supports CUDA Graph capture (`at != nullptr` with `room`), ring wrap (`ring > 0`), and streaming piece merge
/// (`ml_out != nullptr`, writing natural-log {max, sum} pairs compatible with merge_attn_piece()).
void q4_attend_nvfp4(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                     int64_t pos, int rows, float* out, float* part_buf, size_t part_floats,
                     int dim, int n_head, int n_kv, float scale, void* stream,
                     bool whole = false, const long long* at = nullptr, int room = 0,
                     int ring = 0, float* ml_out = nullptr);

// ---- 9. Opt-in Batched FP16 KV Append (STRATA_POLY_BATCH_KV_F16=1, ported from upstream 744b5d74b) ----

/// True when STRATA_POLY_BATCH_KV_F16=1 is set (default OFF).
bool q4_batch_kv_f16_enabled();

/// Batched 2D-grid FP16 K+V append for `rows` contiguous tokens in one launch.
/// Bitwise identical to `store_f16` / `store_f16_at` for both K and V (using `__float2half`).
/// - When `at != nullptr`, reads base position from device `*at` (CUDA Graph capturable); else uses `pos`.
/// - When `ring > 0`, VRAM destination row is `(base_pos + t) % ring`; caller ensures `rows <= ring`.
/// - When `h_keys != nullptr` and `h_vals != nullptr` (CUDA UVA pinned host pools), writes linear row `base_pos + t`
///   to host pools in the same launch.
void q4_kv_append_f16_steps(uint16_t* keys, uint16_t* vals, const float* k, const float* v,
                            int kv_stride, int64_t pos, int rows, int ring, void* stream,
                            const long long* at = nullptr,
                            uint16_t* h_keys = nullptr, uint16_t* h_vals = nullptr);

/// Multi-sequence FP16 K+V append table for Qwen4::attn_rows (--batch step).
struct Q4KvF16Seqs {
    static constexpr int kMax = 32;
    uint16_t* keys[kMax] = {};
    uint16_t* vals[kMax] = {};
};

/// Batched 2D-grid FP16 K+V append across `rows` (<= 32) multi-sequence rows in one launch.
/// Row `t` reads its destination row index from `at[2 * t]` (Engine::at_ layout `{pos, turn}`)
/// and writes K/V to `seqs.keys[t]` / `seqs.vals[t]` at row `at[2 * t]`.
void q4_kv_append_f16_seqs(const float* k, const float* v, const Q4KvF16Seqs& seqs,
                           const long long* at, int kv_stride, int rows, void* stream);

// ---- 10. MTP Leviathan Top-16 Logits Sampler & MEGA_GRAPH Verify->Draft Chaining ----

/// Scratch bytes required for `q4_mtp_logits_topk16_sample` (64 blocks * 16 pairs * 8 B = 8 KiB).
size_t q4_mtp_logits_topk16_scratch_bytes();

/// Exact GPU top-16 extraction + Philox4x32 ("MTPQ") softmax draw from full `logits[n_vocab]` (optionally remapped
/// through `idx_map[n_vocab]`). Writes sampled token & probability into `*out` and exact top-16 proposal into
/// `out_q_ids[16]` / `out_q_p[16]`. Output pointers may be mapped pinned host memory.
void q4_mtp_logits_topk16_sample(const float* logits, const int32_t* idx_map, int64_t n_vocab,
                                 float draw_temp, uint64_t seed, uint64_t counter,
                                 void* scratch, Likeliest* out, int32_t* out_q_ids, float* out_q_p,
                                 void* stream);

/// Candidate token IDs submitted to `Engine::window()` for GPU-side greedy verify->draft metadata update.
struct Q4MegaTokens {
    int32_t tok[8] = {};
};

/// 1-block GPU kernel run on the verify stream right after `likeliest_rows` computes `w_pick[0..t-1]`.
/// Computes greedy acceptance count `right`, next anchor token `w_pick[right].token`, and `next_s = pos0 + right + 1`,
/// writing DFlash2's 32-int `df2_d_meta` directly on GPU so `DFlash2Drafter::draft_launch_mega` runs with 0 host sync.
void q4_mega_accept_df2(const Likeliest* w_pick, Q4MegaTokens cand, int t, int64_t pos0,
                        int32_t epoch, int32_t mask_id, int block_size,
                        int32_t* df2_d_meta, void* stream);
#endif

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
// ---- 9. Opt-in CUDA SM80+ QSA v3 Warp-Specialized TC Attention & TC verify_attn (STRATA_QSA_V3=1; qwen4_qsa_tc.cu) ----

/// Returns true when STRATA_QSA_V3 is enabled (default OFF).
bool q4_qsa_v3_enabled();

/// Test override for STRATA_QSA_V3: -1 = read env, 0 = force off, 1 = on (verify_attn + prompt warp), 2 = attn_chunk_v2.
void q4_qsa_v3_override(int mode);

/// Opt-in v3 sparse QSA attention over FP16, Kvq8, or unrotated NVFP4-G16 pools with optional fused sigmoid gate
/// (`qg != nullptr`) and fused Q8_1 quantization (`q8_out != nullptr`). Returns true if launched, false to fall back.
bool q4_qsa_attend_v3(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                      const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                      const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                      float* out, float* part_buf, size_t part_floats,
                      int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream,
                      const float* qg = nullptr, void* q8_out = nullptr);

/// Opt-in v3 warp-specialized TC dense causal prompt attention directly over unrotated NVFP4-G16 K/V pools
/// (replaces fattn_nvfp4's FP16 scratch materialization when STRATA_QSA_V3=1, with optional fused gate + Q8_1).
bool q4_fattn_nvfp4_v3(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4, int64_t pos, int n,
                       float* out, int dim, int n_head, int n_kv, float scale, void* stream,
                       const float* qg = nullptr, void* q8_out = nullptr);

// ---- 10. Opt-in CUDA SM80+ NInfer-Style Fused Chunk-16 GDN Prompt Recurrence (STRATA_POLY_GDN_PROMPT=1) ----

/// Returns true when STRATA_POLY_GDN_PROMPT is enabled (default OFF).
bool q4_gdn_prompt_enabled();

/// Test override for STRATA_POLY_GDN_PROMPT: -1 = read env, 0 = force off, 1 = force on.
void q4_gdn_prompt_override(int mode);

/// Scratch workspace bytes required by q4_gdn_prompt_fused() for `rows` tokens and `v_heads` value heads.
size_t q4_gdn_prompt_work_bytes(int rows, int v_heads);

/// Fused chunk-16 GDN prompt recurrence (4-tap conv1d+SiLU + L2 norm + BF16/TF32 MMA chunk recurrence +
/// conv hist update + gated output RMSNorm). Reads strided qkv/z/alpha/beta directly (skipping split_2d)
/// and updates PolyStrata's state[v_heads, s_dim, s_dim] in place. Returns true if launched, false to fall back.
bool q4_gdn_prompt_fused(const float* qkv_in, int qkv_stride, const float* z_in, int z_stride,
                         const float* alpha_in, const float* beta_in, int ab_stride,
                         const float* conv_w, float* hist, const float* dt, const float* ssm_a,
                         float* state, const float* o_norm, float* out,
                         float* gate_tmp, float* beta_tmp, void* work, size_t work_bytes,
                         int s_dim, int v_heads, int k_heads, int rows, float eps,
                         bool sigmoid_gate, void* stream);

// ---- 11. Opt-in CUDA SM80+ QSA Select V2 (TC Scoring, Partitioned Prompt Top-K, Cluster/Reg Decode Top-K) ----

/// Returns true when STRATA_QSA_SELECT_V2 is enabled (default OFF).
bool q4_qsa_select_v2_enabled();

/// Test override for STRATA_QSA_SELECT_V2: -1 = read env, 0 = off, 1 = BF16 TC + cluster/reg,
/// 2 = 3xTF32 TC + cluster/reg, 3 = BF16 TC + force non-cluster reg/wide decode top-k.
void q4_qsa_select_v2_override(int mode);

/// Opt-in QSA block scorer: register-resident decode (rows <= 8) or BF16 / 3xTF32 TC prompt scorer (rows > 8).
/// Returns true if launched, false to fall back to stock q4_qsa_score.
bool q4_qsa_score_v2(const float* idx_q, const float* idx_pool, float* score, int score_stride,
                     int max_blocks, int idx_heads, int idx_dim, int idx_block,
                     int64_t pos, int rows, void* stream, const long long* at = nullptr);

/// Opt-in QSA top-k selector: partitioned 4096-block prompt top-k (rows > 16), sm_90+ 8-CTA cluster decode top-k,
/// and sm_89 1024-thread per-warp histogram register/wide decode top-k. Returns true if launched, false to fall back.
bool q4_qsa_topk_v2(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                    int top_blocks, int idx_block, int64_t pos, int rows, void* stream,
                    const long long* at = nullptr);
#endif

#if !defined(STRATA_GPU_METAL)
// ---- 12. Multi-Segment Single-Launch Concurrent Batch Windows (STRATA_POLY_MULTI_SEG_ATTN, Basalt 9dab096b/de2a5a0b) ----

enum QsaSegKvMode : int {
    kQsaSegFp16  = 0,
    kQsaSegQ8_0  = 1,
    kQsaSegNvfp4 = 2,
    kQsaSegQ4_0  = 3,
};

/// Per-sequence device descriptor for one attention layer's KV & QSA indexer pools.
/// Pre-allocated once at load (`Qwen4::on_loaded()`) so CUDA Graph capture requires zero per-step malloc/H2D.
struct alignas(16) QsaSegSlot {
    void*   k_primary   = nullptr;   ///< fp16: keys (uint16_t*); q8_0: k_codes (int8_t*); nvfp4: k_nvfp4; q4_0: k_q4
    void*   v_primary   = nullptr;   ///< fp16: vals (uint16_t*); q8_0: v_codes (int8_t*); nvfp4: v_nvfp4; q4_0: v_q4
    void*   k_aux       = nullptr;   ///< q8_0 / q4_0: k_scales (uint16_t*); else nullptr
    void*   v_aux       = nullptr;   ///< q8_0 / q4_0: v_scales (uint16_t*); else nullptr
    int8_t* k_q8_shadow = nullptr;   ///< q4_0 only: unpacked k_codes (int8_t*) kept coherent with k_q4
    int8_t* v_q8_shadow = nullptr;   ///< q4_0 only: unpacked v_codes (int8_t*) kept coherent with v_q4
    float*  idx_pool    = nullptr;   ///< QSA pooled indexer keys [max_blocks, idx_dim] (nullptr if !idx)
    float*  idx_raw_ring = nullptr;  ///< QSA raw key ring [kIdxRawRing, idx_dim] (nullptr if !idx)
};

static constexpr int kQsaSegMaxRows = 64;

/// By-value query-row -> sequence-slot mapping for multi-segment batch kernels (CUDA Graph safe).
struct QsaSegRowMap {
    uint8_t slot[kQsaSegMaxRows] = {};
};

/// Multi-sequence descriptor for fused GDN decode across concurrent batch slots (1 or 2 rows per seq + optional snap).
struct Q4GdnSegs {
    static constexpr int kMax = 32;
    int    n_segs = 0;
    int    first[kMax] = {};
    int    rows[kMax] = {};
    float* past[kMax] = {};
    float* state[kMax] = {};
    float* snap_past[kMax] = {};
    float* snap_state[kMax] = {};
};

/// Returns true when STRATA_POLY_MULTI_SEG_ATTN is active (default ON on CUDA SM80+, =0 rolls back to per-slot loop).
bool q4_multi_seg_attn_enabled();

/// Test override for STRATA_POLY_MULTI_SEG_ATTN: -1 = read env, 0 = force off, 1 = force on.
void q4_multi_seg_attn_override(int mode);

/// Pre-initializes dynamic SMEM attributes (> 32 KiB for Blackwell sm_120) BEFORE CUDA Graph capture.
void q4_seg_attn_warmup(int dev);

/// Single-launch multi-sequence QSA indexer raw ring write & block-mean pool across up to kQsaSegMaxRows rows.
void q4_idx_store_pool_seg(const float* idx_kraw, const float* w_k_norm, const QsaSegSlot* d_slots,
                           QsaSegRowMap row_map, const long long* at, int idx_dim, int idx_block, int n_rot,
                           float theta_scale, int sections, int rows, float eps, void* stream);

/// Single-launch multi-sequence K+V scatter store covering ALL 4 KV formats (fp16, q8_0, nvfp4, q4_0+q8_shadow)
/// across up to kQsaSegMaxRows rows, reading each row's destination position from `at[2 * r]`.
void q4_kv_store_seg(const float* k, const float* v, const QsaSegSlot* d_slots, QsaSegRowMap row_map,
                     const long long* at, int kv_mode, int n_kv, int head_dim, size_t q8_rs, int rows,
                     void* stream);

/// Single-launch multi-sequence QSA indexer block scoring across `rows` heterogeneous slots.
/// Rows with `(at[2*r] + 1) / idx_block <= top_blocks` skip scoring cleanly (dense short rows in mixed batches).
void q4_qsa_score_seg(const float* idx_q, const QsaSegSlot* d_slots, QsaSegRowMap row_map,
                      const long long* at, float* score, int score_stride, int max_blocks,
                      int top_blocks, int idx_heads, int idx_dim, int idx_block, int rows, void* stream);

/// Single-launch multi-sequence QSA radix top-K selection across `rows` heterogeneous slots reading `at[2 * qi]`.
/// Short rows (`nv <= top_blocks`) emit `0..pos` directly; long rows emit exact ascending top-K blocks + tail.
void q4_qsa_topk_seg(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                     int top_blocks, int idx_block, const long long* at, int rows, void* stream);

/// Single-launch multi-segment concurrent batch attention over `QsaSegSlot` for ALL 4 KV formats
/// (fp16, q8_0, nvfp4, q4_0), supporting both dense causal (`sparse == false`) and sparse QSA (`sparse == true`),
/// with optional fused sigmoid gate (`qg != nullptr`) and fused Q8_1 quantization (`q8_out != nullptr`).
/// Returns true if launched, false to fall back to per-slot loop.
bool q4_seg_attend(const float* q, const QsaSegSlot* d_slots, QsaSegRowMap row_map,
                   const long long* at, const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                   float* out, float* part_buf, size_t part_floats,
                   int kv_mode, bool sparse, int max_kv_cells, int dim, int n_head, int n_kv,
                   size_t q8_rs, int rows, float scale, void* stream,
                   const float* qg = nullptr, void* q8_out = nullptr);

/// Generic (arbitrary head_dim / pre-SM80 / HIP) single-launch multi-segment attention fallback.
bool q4_seg_attend_generic(const float* q, const QsaSegSlot* d_slots, QsaSegRowMap row_map,
                           const long long* at, const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                           float* out, int kv_mode, bool sparse, int dim, int n_head, int n_kv,
                           size_t q8_rs, int rows, float scale, void* stream,
                           const float* qg = nullptr, void* q8_out = nullptr);

/// Fused multi-sequence GDN decode for concurrent batch steps (up to 32 sequences, 1 or 2 rows/seq + optional snap).
/// Replaces 2x q4_split_2d + conv4_silu_seqs + gdn_step_seqs_sigmoid + Q8_1 quant (7 launches -> 3 launches).
void q4_gdn_decode_fused_seqs(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                              const Q4GdnSegs& segs, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                              const float* dt, const float* a, const float* o_norm,
                              float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int total_rows,
                              float eps, void* stream);
#endif

}  // namespace strata::poly
