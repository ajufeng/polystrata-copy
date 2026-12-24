// src/poly/qwen4_lm_head_sm120.cu - Opt-in Blackwell sm_120 (and sm_80+) 0-ULP 4-bit bit-plane LM head
// (Q8_0, Q4_K, Q5_K, Q6_K) for strata-poly Qwen4.
//
// Ported cleanly from upstream Strata 0.1.77 commit 8c9f9c0cf (vhead_bitplane.cu) into engine/src/poly/ so
// upstream Strata core keeps a 0-byte diff.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
#include "qwen4_lm_head_sm120.hpp"

#include <cstdlib>

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)

namespace strata::poly {
struct Q4BitplaneHead {};
bool q4_lm_head_sm120_supported() { return false; }
bool q4_lm_head_sm120_enabled() { return false; }
size_t q4_lm_head_sm120_estimate_bytes(int, int, int) { return 0; }
Q4BitplaneHead* q4_lm_head_sm120_create(int, const void*, int, int) { return nullptr; }
void q4_lm_head_sm120_destroy(Q4BitplaneHead*) {}
size_t q4_lm_head_sm120_bytes(const Q4BitplaneHead*) { return 0; }
bool q4_lm_head_sm120_argmax(Q4BitplaneHead*, const void*, int, int32_t*, void*) { return false; }
bool q4_lm_head_sm120_pick_likeliest(Q4BitplaneHead*, const void*, int, Likeliest*, void*) { return false; }
}  // namespace strata::poly

#else

#include "strata/kernels/dp4a.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace strata::poly {

struct Q4BitplaneHead {
    int type = 0;            // 8 = Q8_0, 12 = Q4_K, 13 = Q5_K, 14 = Q6_K
    int n_in = 0;
    int n_out = 0;
    int n_tiles = 0;         // (n_out + 15) / 16
    int nb32 = 0;            // n_in / 32
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    static constexpr int kMaxT = 64;
#else
    static constexpr int kMaxT = 16;
#endif
    static constexpr int kRhoGroups = 8;
    const void* raw_w = nullptr;
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    bool has_wmma = false;
    uint32_t* sk_codes_hi = nullptr; // uint32_t[n_tiles * nb32 * 32] (top-2b of 4b dithered codes, ~121.3 MiB)
    uint32_t* sk_codes_lo = nullptr; // uint32_t[n_tiles * nb32 * 32] (low-2b for Stage-1.5 4b refine, ~121.3 MiB)
    uint8_t* sk_scales = nullptr;    // uint8_t[n_tiles * nb32 * 16] (UE5M3 rounded-up block scales, ~15.2 MiB)
    float* d_x_off_hi = nullptr;     // [kMaxT][nb32] (2/15)*dx*sum((5.5+u_j)*q_j) for Stage-1 HI-2 pass
    float* d_x_off_4 = nullptr;      // [kMaxT][nb32] (2/15)*dx*sum((7.0+u_j)*q_j) for Stage-1.5 4-bit refine
    float* d_x_norm2 = nullptr;      // [kMaxT][nb32] dx^2 * sum(q_j^2)
#else
    uint2* hi_tiled = nullptr;      // ALL types: uint2[n_tiles * nb32 * 32] (4-bit nibbles, m16n8k32, ~254 MiB @ 248K x 2048)
    uint16_t* d_tiled = nullptr;    // ALL types: uint16_t[n_tiles * nb32 * 16] (~31.8 MiB @ 248K x 2048)
    uint16_t* m_tiled = nullptr;    // Q4_K/Q5_K only: uint16_t[n_tiles * nb32 * 16] combined offset
    uint16_t* rho_sb = nullptr;     // uint16_t[n_out * kRhoGroups] fp16 rounded UP exact per-group residual L2 norm (~3.8 MiB)
    float* d_x_norm = nullptr;      // [16] total L2 norm
    float* d_x_norm_sb = nullptr;   // [16][kRhoGroups] per-group L2 norms
    float* d_x_sum = nullptr;       // [16][nb32]
#endif
    int32_t* d_max_lo = nullptr;    // [kMaxT] ordered-int32 for atomicMax
    float* d_tile_hi = nullptr;     // [kMaxT][n_tiles]
    unsigned long long* d_seed_best = nullptr; // [kMaxT] packed (ordered_u32(approx) << 32) | (~row)
    unsigned long long* d_best = nullptr;      // [kMaxT] packed (ordered_u32(exact_val) << 32) | (~row)
    size_t total_bytes = 0;
};

namespace {

constexpr int kTypeQ8_0 = 8;
constexpr int kTypeQ4_K = 12;
constexpr int kTypeQ5_K = 13;
constexpr int kTypeQ6_K = 14;
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
constexpr float kBoundSafety = 1.005f;
constexpr int kRhoGroups = Q4BitplaneHead::kRhoGroups;
#endif

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36);

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
#define STRATA_Q4_BP_SM80 1
#else
#define STRATA_Q4_BP_SM80 0
#endif

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
// Mathematically bit-exact IEEE-754 int32 -> float for all x in [-2^22, +2^22], bypassing GeForce Blackwell's
// quarter-rate I2F.F32.S32 pipe (worst-case m16n8k32 sum is 8 * 127 * 32 = 32,512 << 2^22).
__device__ __forceinline__ float i32_to_f32_fast_0x4B400000(int32_t x) {
    return __int_as_float(x + 0x4B400000) - 12582912.0f;
}
#endif

__device__ __forceinline__ int32_t float_to_ordered(float f) {
    if (f == 0.0f) f = 0.0f;  // canonicalize -0.0f -> +0.0f for symmetric tie-breaking
    const int32_t i = __float_as_int(f);
    return i >= 0 ? i : (i ^ 0x7fffffff);
}

__device__ __forceinline__ float ordered_to_float(int32_t o) {
    return __int_as_float(o >= 0 ? o : (o ^ 0x7fffffff));
}

__device__ __forceinline__ uint32_t float_to_u32_ordered(float f) {
    return (uint32_t) float_to_ordered(f) ^ 0x80000000u;
}

__device__ __forceinline__ unsigned long long pack_val_row(float val, int32_t row) {
    return ((unsigned long long) float_to_u32_ordered(val) << 32) | (unsigned long long) (0xFFFFFFFFu - (uint32_t) row);
}

__device__ __forceinline__ void atomic_max_float(int32_t* addr, float val) {
    atomicMax(addr, float_to_ordered(val));
}

__device__ __forceinline__ int decode_q6k_elem(const uint8_t* blk, int sub, int j) {
    const int n = sub >> 3;
    const int rem = sub & 7;
    const int l = (rem & 1) * 16 + j;
    const int qid = rem >> 1;
    const uint8_t* ql_n = blk + 64 * n;
    const uint8_t* qh_n = blk + 128 + 32 * n;
    uint8_t low4 = 0;
    if (qid == 0) low4 = ql_n[l] & 0x0Fu;
    else if (qid == 1) low4 = ql_n[l + 32] & 0x0Fu;
    else if (qid == 2) low4 = ql_n[l] >> 4;
    else low4 = ql_n[l + 32] >> 4;
    const uint8_t hi2 = (qh_n[l] >> (2 * qid)) & 0x03u;
    return (int) (low4 | (hi2 << 4)) - 32;
}

__device__ __forceinline__ void get_scale_min_k4_u8(int sub, const uint8_t* scales, uint8_t& sc, uint8_t& m) {
    if (sub < 4) {
        sc = scales[sub] & 63u;
        m = scales[sub + 4] & 63u;
    } else {
        sc = (scales[sub + 4] & 0x0Fu) | ((scales[sub - 4] >> 6) << 4);
        m = (scales[sub + 4] >> 4) | ((scales[sub] >> 6) << 4);
    }
}

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
__device__ __forceinline__ uint16_t f32_to_f16_round_up(float v) {
    if (!(v > 0.0f)) return 0u;
    if (v >= 65504.0f) return 0x7C00u;
    uint16_t h = __half_as_ushort(__float2half_rn(v));
    if (__half2float(__ushort_as_half(h)) < v && h < 0x7BFFu) ++h;
    return h;
}

__device__ __forceinline__ uint32_t unpack_s4x4(uint16_t p) {
    const uint32_t v = (uint32_t) (p & 0x000Fu) |
                       ((uint32_t) (p & 0x00F0u) << 4) |
                       ((uint32_t) (p & 0x0F00u) << 8) |
                       ((uint32_t) (p & 0xF000u) << 12);
    return v | ((v & 0x08080808u) * 0x1Eu);
}

#if STRATA_Q4_BP_SM80
__device__ __forceinline__ void mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// ---- Load-time lossless tiled repack kernels (ALL types -> 4-bit uint2 hi_tiled + 8-group fp16 rho_sb) ----

__device__ __forceinline__ uint16_t pack_q8_hi4(const int8_t* qs, int k0) {
    const uint16_t h0 = (uint16_t) ((qs[k0 + 0] >> 4) & 0xF);
    const uint16_t h1 = (uint16_t) ((qs[k0 + 1] >> 4) & 0xF);
    const uint16_t h2 = (uint16_t) ((qs[k0 + 2] >> 4) & 0xF);
    const uint16_t h3 = (uint16_t) ((qs[k0 + 3] >> 4) & 0xF);
    return (uint16_t) (h0 | (h1 << 4) | (h2 << 8) | (h3 << 12));
}

__global__ void repack_q8_0_tiled_kernel(const uint8_t* __restrict__ src, uint2* __restrict__ hi_tiled,
                                         uint16_t* __restrict__ d_tiled, uint16_t* __restrict__ rho_sb,
                                         int n_in, int n_out) {
    const int tile = (int) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb = n_in >> 5;
    const int bpg = nb / kRhoGroups;
    const int r0 = tile * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const uint8_t* src0 = src + (size_t) (v0 ? r0 : 0) * (size_t) nb * 34u;
    const uint8_t* src1 = src + (size_t) (v1 ? r1 : 0) * (size_t) nb * 34u;

    for (int grp = 0; grp < kRhoGroups; ++grp) {
        double err_sq0 = 0.0, err_sq1 = 0.0;
        const int b_end = (grp + 1) * bpg;
        for (int b = grp * bpg; b < b_end; ++b) {
            uint16_t p00 = 0, p01 = 0, p10 = 0, p11 = 0;
            if (v0) {
                const uint8_t* blk = src0 + (size_t) b * 34u;
                const uint16_t d_bits = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                p00 = pack_q8_hi4(qs, tig * 4);
                p01 = pack_q8_hi4(qs, 16 + tig * 4);
                if (tig == 0) d_tiled[((size_t) tile * nb + b) * 16 + g] = d_bits;
                const float d = __half2float(__ushort_as_half(d_bits));
                int lsq = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c0 = ((int) qs[tig * 4 + j] & 15) - 8;
                    const int c1 = ((int) qs[16 + tig * 4 + j] & 15) - 8;
                    lsq += c0 * c0 + c1 * c1;
                }
                err_sq0 += (double) d * (double) d * (double) lsq;
            } else if (tig == 0) {
                d_tiled[((size_t) tile * nb + b) * 16 + g] = 0;
            }
            if (v1) {
                const uint8_t* blk = src1 + (size_t) b * 34u;
                const uint16_t d_bits = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                p10 = pack_q8_hi4(qs, tig * 4);
                p11 = pack_q8_hi4(qs, 16 + tig * 4);
                if (tig == 0) d_tiled[((size_t) tile * nb + b) * 16 + 8 + g] = d_bits;
                const float d = __half2float(__ushort_as_half(d_bits));
                int lsq = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c0 = ((int) qs[tig * 4 + j] & 15) - 8;
                    const int c1 = ((int) qs[16 + tig * 4 + j] & 15) - 8;
                    lsq += c0 * c0 + c1 * c1;
                }
                err_sq1 += (double) d * (double) d * (double) lsq;
            } else if (tig == 0) {
                d_tiled[((size_t) tile * nb + b) * 16 + 8 + g] = 0;
            }
            hi_tiled[((size_t) tile * nb + b) * 32 + lane] =
                make_uint2((uint32_t) p00 | ((uint32_t) p10 << 16), (uint32_t) p01 | ((uint32_t) p11 << 16));
        }
        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 1);
        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 2);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 1);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 2);
        if (tig == 0) {
            if (v0) rho_sb[(size_t) r0 * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq0) * kBoundSafety);
            if (v1) rho_sb[(size_t) r1 * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq1) * kBoundSafety);
        }
    }
}

__global__ void repack_q6_k_tiled_kernel(const uint8_t* __restrict__ src, uint2* __restrict__ hi_tiled,
                                         uint16_t* __restrict__ d_tiled, uint16_t* __restrict__ rho_sb,
                                         int n_in, int n_out) {
    const int tile = (int) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb = n_in >> 5;
    const int nsb = n_in >> 8;
    const int bpg = nb / kRhoGroups;
    const int r0 = tile * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const uint8_t* src0 = src + (size_t) (v0 ? r0 : 0) * (size_t) nsb * 210u;
    const uint8_t* src1 = src + (size_t) (v1 ? r1 : 0) * (size_t) nsb * 210u;

    for (int grp = 0; grp < kRhoGroups; ++grp) {
        double err_sq0 = 0.0, err_sq1 = 0.0;
        const int b_end = (grp + 1) * bpg;
        for (int b = grp * bpg; b < b_end; ++b) {
            const int sb = b >> 3;
            const int g32 = b & 7;
            const int sub0 = 2 * g32;
            const int sub1 = sub0 + 1;
            uint16_t p00 = 0, p01 = 0, p10 = 0, p11 = 0;

            auto do_row = [&](bool valid, const uint8_t* rsrc, int row_slot, uint16_t& plo, uint16_t& phi, double& esq) {
                float w0[4] = {0.f, 0.f, 0.f, 0.f};
                float w1[4] = {0.f, 0.f, 0.f, 0.f};
                float mn = 0.0f, mx = 0.0f;
                if (valid) {
                    const uint8_t* blk = rsrc + (size_t) sb * 210u;
                    const float d_all = __half2float(__ushort_as_half((uint16_t) blk[208] | ((uint16_t) blk[209] << 8)));
                    const int8_t sc0 = reinterpret_cast<const int8_t*>(blk + 192)[sub0];
                    const int8_t sc1 = reinterpret_cast<const int8_t*>(blk + 192)[sub1];
                    const float ds0 = d_all * (float) sc0;
                    const float ds1 = d_all * (float) sc1;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        w0[j] = ds0 * (float) decode_q6k_elem(blk, sub0, tig * 4 + j);
                        w1[j] = ds1 * (float) decode_q6k_elem(blk, sub1, tig * 4 + j);
                        mn = fminf(mn, fminf(w0[j], w1[j]));
                        mx = fmaxf(mx, fmaxf(w0[j], w1[j]));
                    }
                }
                mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, 1));
                mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, 2));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                if (!valid) {
                    if (tig == 0) d_tiled[((size_t) tile * nb + b) * 16 + row_slot] = 0;
                    plo = 0;
                    phi = 0;
                    return;
                }
                const float d32 = fmaxf(-mn / 8.0f, mx / 7.0f);
                const __half d_h = __float2half_rn(d32);
                const float d_q = __half2float(d_h);
                if (tig == 0) d_tiled[((size_t) tile * nb + b) * 16 + row_slot] = __half_as_ushort(d_h);
                const float inv_d = (d_q > 0.0f) ? (1.0f / d_q) : 0.0f;
                uint16_t o0 = 0, o1 = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int q0 = (d_q > 0.0f) ? max(-8, min(7, __float2int_rn(w0[j] * inv_d))) : 0;
                    const int q1 = (d_q > 0.0f) ? max(-8, min(7, __float2int_rn(w1[j] * inv_d))) : 0;
                    o0 |= (uint16_t) ((q0 & 0xF) << (4 * j));
                    o1 |= (uint16_t) ((q1 & 0xF) << (4 * j));
                    const double e0 = (double) w0[j] - (double) d_q * (double) q0;
                    const double e1 = (double) w1[j] - (double) d_q * (double) q1;
                    esq += e0 * e0 + e1 * e1;
                }
                plo = o0;
                phi = o1;
            };

            do_row(v0, src0, g, p00, p01, err_sq0);
            do_row(v1, src1, 8 + g, p10, p11, err_sq1);
            hi_tiled[((size_t) tile * nb + b) * 32 + lane] =
                make_uint2((uint32_t) p00 | ((uint32_t) p10 << 16), (uint32_t) p01 | ((uint32_t) p11 << 16));
        }

        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 1);
        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 2);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 1);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 2);
        if (tig == 0) {
            if (v0) rho_sb[(size_t) r0 * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq0) * kBoundSafety);
            if (v1) rho_sb[(size_t) r1 * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq1) * kBoundSafety);
        }
    }
}

template <bool IS_Q5K>
__global__ void repack_q45_k_tiled_kernel(const uint8_t* __restrict__ src, uint2* __restrict__ hi_tiled,
                                          uint16_t* __restrict__ d_tiled, uint16_t* __restrict__ m_tiled,
                                          uint16_t* __restrict__ rho_sb, int n_in, int n_out) {
    const int tile = (int) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb = n_in >> 5;
    const int nsb = n_in >> 8;
    const int bpg = nb / kRhoGroups;
    constexpr size_t kBlkBytes = IS_Q5K ? 176u : 144u;
    const int r0 = tile * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const uint8_t* src0 = src + (size_t) (v0 ? r0 : 0) * (size_t) nsb * kBlkBytes;
    const uint8_t* src1 = src + (size_t) (v1 ? r1 : 0) * (size_t) nsb * kBlkBytes;

    for (int grp = 0; grp < kRhoGroups; ++grp) {
        double err_sq0 = 0.0, err_sq1 = 0.0;
        const int b_end = (grp + 1) * bpg;
        for (int b = grp * bpg; b < b_end; ++b) {
            const int sb = b >> 3;
            const int sub = b & 7;
            const int pair = sub >> 1;
            const int sh = 4 * (sub & 1);
            uint16_t p00 = 0, p01 = 0, p10 = 0, p11 = 0;

            auto do_row = [&](bool valid, const uint8_t* rsrc, int row_slot, uint16_t& plo, uint16_t& phi, double& esq) {
                if (!valid) {
                    if (tig == 0) {
                        d_tiled[((size_t) tile * nb + b) * 16 + row_slot] = 0;
                        m_tiled[((size_t) tile * nb + b) * 16 + row_slot] = 0;
                    }
                    return;
                }
                const uint8_t* blk = rsrc + (size_t) sb * kBlkBytes;
                const float d_all = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
                const float m_all = __half2float(__ushort_as_half((uint16_t) blk[2] | ((uint16_t) blk[3] << 8)));
                uint8_t sc_u, mn_u;
                get_scale_min_k4_u8(sub, blk + 4, sc_u, mn_u);
                const double d_sub = (double) d_all * (double) sc_u;
                const double m_sub = (double) m_all * (double) mn_u;
                const double d_eff = IS_Q5K ? (2.0 * d_sub) : d_sub;
                const double off_eff = (IS_Q5K ? 16.5 : 8.0) * d_sub - m_sub;
                const __half d_h = __float2half_rn((float) d_eff);
                const __half m_h = __float2half_rn((float) off_eff);
                const double d_q = (double) __half2float(d_h);
                const double off_q = (double) __half2float(m_h);
                if (tig == 0) {
                    d_tiled[((size_t) tile * nb + b) * 16 + row_slot] = __half_as_ushort(d_h);
                    m_tiled[((size_t) tile * nb + b) * 16 + row_slot] = __half_as_ushort(m_h);
                }
                const uint8_t* qs = blk + (IS_Q5K ? 48 : 16) + 32 * pair;
                const uint8_t* qh = blk + 16;
                auto pack4 = [&](int base_k) -> uint16_t {
                    uint16_t out_p = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int k = base_k + j;
                        int q = (qs[k] >> sh) & 0x0F;
                        if constexpr (IS_Q5K) {
                            q |= ((qh[k] >> sub) & 1) << 4;
                            const int v = q - 16;
                            const int hi4 = v >> 1;
                            const double lo = (v & 1) ? 0.5 : -0.5;
                            out_p |= (uint16_t) ((hi4 & 0xF) << (4 * j));
                            const double e = (d_eff - d_q) * (double) hi4 + (off_eff - off_q) + d_sub * lo;
                            esq += e * e;
                        } else {
                            const int hi4 = q - 8;
                            out_p |= (uint16_t) ((hi4 & 0xF) << (4 * j));
                            const double e = (d_eff - d_q) * (double) hi4 + (off_eff - off_q);
                            esq += e * e;
                        }
                    }
                    return out_p;
                };
                plo = pack4(tig * 4);
                phi = pack4(16 + tig * 4);
            };

            do_row(v0, src0, g, p00, p01, err_sq0);
            do_row(v1, src1, 8 + g, p10, p11, err_sq1);
            hi_tiled[((size_t) tile * nb + b) * 32 + lane] =
                make_uint2((uint32_t) p00 | ((uint32_t) p10 << 16), (uint32_t) p01 | ((uint32_t) p11 << 16));
        }

        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 1);
        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 2);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 1);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 2);
        if (tig == 0) {
            if (v0) rho_sb[(size_t) r0 * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq0) * kBoundSafety);
            if (v1) rho_sb[(size_t) r1 * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq1) * kBoundSafety);
        }
    }
}

__global__ void vhead_prep_kernel(const Q81Block* __restrict__ xq, int n_in, int T,
                                  float* __restrict__ x_norm, float* __restrict__ x_norm_sb,
                                  float* __restrict__ x_sum, int32_t* __restrict__ d_max_lo,
                                  unsigned long long* __restrict__ d_seed_best,
                                  unsigned long long* __restrict__ d_best) {
    const int t = (int) blockIdx.x;
    if (t >= T) return;
    const int tid = (int) threadIdx.x;
    const int nb32 = n_in >> 5;
    const int bpg = nb32 / kRhoGroups;
    const Q81Block* xt = xq + (size_t) t * (size_t) nb32;

    if (tid == 0) {
        d_max_lo[t] = float_to_ordered(-1e30f);
        d_seed_best[t] = 0ull;
        d_best[t] = 0ull;
    }

    __shared__ double s_blk_sq[256];
    for (int b = tid; b < nb32; b += blockDim.x) {
        const float dx = __low2float(xt[b].ds);
        const int8_t* q = xt[b].qs;
        int s = 0, q_sq = 0;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int v = (int) q[j];
            s += v;
            q_sq += v * v;
        }
        x_sum[(size_t) t * nb32 + b] = (float) s * dx;
        if (nb32 <= 256) {
            s_blk_sq[b] = (double) dx * (double) dx * (double) q_sq;
        }
    }
    __syncthreads();
    if (nb32 <= 256) {
        if (tid == 0) {
            double tot = 0.0;
            for (int g = 0; g < kRhoGroups; ++g) {
                double gs = 0.0;
                const int b0 = g * bpg;
                const int b1 = b0 + bpg;
                for (int b = b0; b < b1; ++b) gs += s_blk_sq[b];
                tot += gs;
                x_norm_sb[(size_t) t * kRhoGroups + g] = (float) sqrt(gs);
            }
            x_norm[t] = (float) sqrt(tot);
        }
    } else {
        __shared__ double s_grp[kRhoGroups];
        if (tid < kRhoGroups) s_grp[tid] = 0.0;
        __syncthreads();
        for (int b = tid; b < nb32; b += blockDim.x) {
            const float dx = __low2float(xt[b].ds);
            const int8_t* q = xt[b].qs;
            int q_sq = 0;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                const int v = (int) q[j];
                q_sq += v * v;
            }
            const int grp = b / bpg;
            atomicAdd(&s_grp[grp], (double) dx * (double) dx * (double) q_sq);
        }
        __syncthreads();
        if (tid == 0) {
            double tot = 0.0;
#pragma unroll
            for (int g = 0; g < kRhoGroups; ++g) {
                tot += s_grp[g];
                x_norm_sb[(size_t) t * kRhoGroups + g] = (float) sqrt(s_grp[g]);
            }
            x_norm[t] = (float) sqrt(tot);
        }
    }
}

// ---- Stage 1 Screen: High-occupancy K-chunked INT8 m16n8k32 streaming over 4-bit hi_tiled ----
// MODE: 0 = Q8_0 (k32 + 8*x_sum), 1 = Q6_K (k32, zero-offset), 2 = Q4_K / Q5_K (k32 + m_tiled * x_sum).
// Note: all 128 threads stay active across __syncthreads() in the K-loop (safe for any n_out, even n_tiles % 4 != 0).
template <int MODE, int MAX_NTILES>
__global__ void __launch_bounds__(128) vhead_stage1_tc_kernel(
    const uint2* __restrict__ hi_tiled, const uint16_t* __restrict__ d_tiled, const uint16_t* __restrict__ m_tiled,
    const uint16_t* __restrict__ rho_sb, const Q81Block* __restrict__ xq, const float* __restrict__ x_norm_sb,
    const float* __restrict__ x_sum, int n_in, int n_out, int T,
    int32_t* __restrict__ d_max_lo, float* __restrict__ d_tile_hi,
    unsigned long long* __restrict__ d_seed_best) {
#if STRATA_Q4_BP_SM80
    constexpr bool IS_Q6K = (MODE == 1);
    constexpr bool HAS_OFF = (MODE == 2);
    constexpr int WARPS = 4;
    constexpr int MAX_T = MAX_NTILES * 8;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb32 = n_in >> 5;
    const int n_tiles = (n_out + 15) >> 4;
    const int tile = (int) blockIdx.x * WARPS + warp;
    const bool tile_valid = (tile < n_tiles);

    __shared__ alignas(16) int8_t s_xq[MAX_T * 256];
    __shared__ float s_dx[MAX_T * 8];
    __shared__ float s_xsum[IS_Q6K ? 1 : (MAX_T * 8)];
    __shared__ float s_xnorm_sb[MAX_T][kRhoGroups];

    for (int idx = tid; idx < MAX_T * kRhoGroups; idx += 128) {
        const int t = idx / kRhoGroups;
        const int gg = idx - t * kRhoGroups;
        s_xnorm_sb[t][gg] = t < T ? x_norm_sb[(size_t) t * kRhoGroups + gg] : 0.0f;
    }

    const int r_base = tile << 4;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = tile_valid && r0 < n_out;
    const bool v1 = tile_valid && r1 < n_out;

    float acc[MAX_NTILES][4];
#pragma unroll
    for (int nt = 0; nt < MAX_NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const uint2* hi2_base = tile_valid ? (hi_tiled + (size_t) tile * nb32 * 32u + lane) : nullptr;
    const uint16_t* dt_base = tile_valid ? (d_tiled + (size_t) tile * nb32 * 16u) : nullptr;
    const uint16_t* mt_base = (tile_valid && HAS_OFF) ? (m_tiled + (size_t) tile * nb32 * 16u) : nullptr;

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        for (int idx = tid; idx < MAX_T * 8; idx += 128) {
            const int t = idx >> 3;
            const int b = idx & 7;
            if (t < T) {
                const Q81Block& blk = xq[(size_t) t * nb32 + k_blk0 + b];
                const float dx = __low2float(blk.ds);
                s_dx[idx] = (MODE == 0) ? (16.0f * dx) : dx;
                if constexpr (HAS_OFF) {
                    s_xsum[idx] = x_sum[(size_t) t * nb32 + (k_blk0 + b)];
                } else if constexpr (!IS_Q6K) {
                    s_xsum[idx] = 8.0f * x_sum[(size_t) t * nb32 + (k_blk0 + b)];
                }
                const uint32_t* src32 = reinterpret_cast<const uint32_t*>(blk.qs);
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
                dst4[0] = make_uint4(src32[0], src32[1], src32[2], src32[3]);
                dst4[1] = make_uint4(src32[4], src32[5], src32[6], src32[7]);
            } else {
                s_dx[idx] = 0.0f;
                if constexpr (!IS_Q6K) s_xsum[idx] = 0.0f;
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (tile_valid) {
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const uint2 pk = __ldg(hi2_base + (size_t) (k_blk0 + b) * 32u);
                const uint32_t a0 = unpack_s4x4((uint16_t) (pk.x & 0xFFFFu));
                const uint32_t a1 = unpack_s4x4((uint16_t) (pk.x >> 16));
                const uint32_t a2 = unpack_s4x4((uint16_t) (pk.y & 0xFFFFu));
                const uint32_t a3 = unpack_s4x4((uint16_t) (pk.y >> 16));
                const uint16_t* db = dt_base + (size_t) (k_blk0 + b) * 16u;
                const float dw0 = __half2float(__ushort_as_half(__ldg(db + g)));
                const float dw1 = __half2float(__ushort_as_half(__ldg(db + 8 + g)));
                float off0 = 0.0f, off1 = 0.0f;
                if constexpr (HAS_OFF) {
                    const uint16_t* mb = mt_base + (size_t) (k_blk0 + b) * 16u;
                    off0 = __half2float(__ushort_as_half(__ldg(mb + g)));
                    off1 = __half2float(__ushort_as_half(__ldg(mb + 8 + g)));
                }

#pragma unroll
                for (int nt = 0; nt < MAX_NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    const float f0 = i32_to_f32_fast_0x4B400000(d[0]);
                    const float f1 = i32_to_f32_fast_0x4B400000(d[1]);
                    const float f2 = i32_to_f32_fast_0x4B400000(d[2]);
                    const float f3 = i32_to_f32_fast_0x4B400000(d[3]);
                    if constexpr (IS_Q6K) {
                        acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], f0, acc[nt][0]);
                        acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], f1, acc[nt][1]);
                        acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], f2, acc[nt][2]);
                        acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], f3, acc[nt][3]);
                    } else if constexpr (HAS_OFF) {
                        acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], f0, fmaf(off0, s_xsum[t0 * 8 + b], acc[nt][0]));
                        acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], f1, fmaf(off0, s_xsum[t1 * 8 + b], acc[nt][1]));
                        acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], f2, fmaf(off1, s_xsum[t0 * 8 + b], acc[nt][2]));
                        acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], f3, fmaf(off1, s_xsum[t1 * 8 + b], acc[nt][3]));
                    } else {
                        acc[nt][0] = fmaf(dw0, fmaf(s_dx[t0 * 8 + b], f0, s_xsum[t0 * 8 + b]), acc[nt][0]);
                        acc[nt][1] = fmaf(dw0, fmaf(s_dx[t1 * 8 + b], f1, s_xsum[t1 * 8 + b]), acc[nt][1]);
                        acc[nt][2] = fmaf(dw1, fmaf(s_dx[t0 * 8 + b], f2, s_xsum[t0 * 8 + b]), acc[nt][2]);
                        acc[nt][3] = fmaf(dw1, fmaf(s_dx[t1 * 8 + b], f3, s_xsum[t1 * 8 + b]), acc[nt][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!tile_valid) return;

    // Load 8 fp16 per-group residual norms in a single 16B coalesced transaction per row
    float r0_g[kRhoGroups], r1_g[kRhoGroups];
    {
        const uint4 pk0 = v0 ? __ldg(reinterpret_cast<const uint4*>(rho_sb + (size_t) r0 * kRhoGroups))
                             : make_uint4(0u, 0u, 0u, 0u);
        const uint4 pk1 = v1 ? __ldg(reinterpret_cast<const uint4*>(rho_sb + (size_t) r1 * kRhoGroups))
                             : make_uint4(0u, 0u, 0u, 0u);
        const __half2* h0 = reinterpret_cast<const __half2*>(&pk0);
        const __half2* h1 = reinterpret_cast<const __half2*>(&pk1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f0 = __half22float2(h0[j]);
            const float2 f1 = __half22float2(h1[j]);
            r0_g[2 * j + 0] = f0.x; r0_g[2 * j + 1] = f0.y;
            r1_g[2 * j + 0] = f1.x; r1_g[2 * j + 1] = f1.y;
        }
    }

#pragma unroll
    for (int nt = 0; nt < MAX_NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        const int ts[2] = {t0, t1};
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int tc = ts[c];
            const bool active = tc < T;
            const float ap0 = acc[nt][c];
            const float ap1 = acc[nt][2 + c];
            float rad0 = 0.0f, rad1 = 0.0f;
            if (active) {
#pragma unroll
                for (int gg = 0; gg < kRhoGroups; ++gg) {
                    const float xn = s_xnorm_sb[tc][gg];
                    if (xn > 0.0f) {
                        if (r0_g[gg] > 0.0f) rad0 = fmaf(r0_g[gg], xn, rad0);
                        if (r1_g[gg] > 0.0f) rad1 = fmaf(r1_g[gg], xn, rad1);
                    }
                }
                // Guard FP32 accumulation differences across all 4 quant formats
                rad0 += 1e-3f * fabsf(ap0) + 1e-4f;
                rad1 += 1e-3f * fabsf(ap1) + 1e-4f;
            }
            const float lo0 = (active && v0) ? (ap0 - rad0) : -1e30f;
            const float hi0 = (active && v0) ? (ap0 + rad0) : -1e38f;
            const float lo1 = (active && v1) ? (ap1 - rad1) : -1e30f;
            const float hi1 = (active && v1) ? (ap1 + rad1) : -1e38f;

            float tile_lo = fmaxf(lo0, lo1);
            float tile_hi = fmaxf(hi0, hi1);

            const float my_ap0 = (active && v0) ? ap0 : -1e38f;
            const float my_ap1 = (active && v1) ? ap1 : -1e38f;
            float best_ap = (my_ap1 > my_ap0) ? my_ap1 : my_ap0;
            int32_t best_r = (my_ap1 > my_ap0) ? r1 : r0;
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) {
                tile_lo = fmaxf(tile_lo, __shfl_xor_sync(0xffffffffu, tile_lo, o));
                tile_hi = fmaxf(tile_hi, __shfl_xor_sync(0xffffffffu, tile_hi, o));
                const float o_ap = __shfl_xor_sync(0xffffffffu, best_ap, o);
                const int32_t o_r = __shfl_xor_sync(0xffffffffu, best_r, o);
                if (o_ap > best_ap || (o_ap == best_ap && o_r < best_r)) {
                    best_ap = o_ap;
                    best_r = o_r;
                }
            }
            if (active && g == 0) {
                d_tile_hi[(size_t) tc * (size_t) n_tiles + (size_t) tile] = tile_hi;
                if (tile_lo > ordered_to_float(*reinterpret_cast<volatile int32_t*>(d_max_lo + tc))) {
                    atomic_max_float(d_max_lo + tc, tile_lo);
                }
                const unsigned long long seed_cand = pack_val_row(best_ap, best_r);
                if (seed_cand > *reinterpret_cast<volatile unsigned long long*>(d_seed_best + tc)) {
                    atomicMax(d_seed_best + tc, seed_cand);
                }
            }
        }
    }
#else
    (void) hi_tiled; (void) d_tiled; (void) m_tiled; (void) rho_sb; (void) xq; (void) x_norm_sb; (void) x_sum;
    (void) n_in; (void) n_out; (void) T; (void) d_max_lo; (void) d_tile_hi; (void) d_seed_best;
#endif
}
#endif  // !__HIPCC__ && !STRATA_USE_HIP

#if defined(__HIPCC__) || defined(STRATA_USE_HIP)

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#define STRATA_Q4_BP_HIP_DEV_WMMA 1
typedef int vh_wmma_i4 __attribute__((ext_vector_type(4)));
typedef int vh_wmma_i8 __attribute__((ext_vector_type(8)));
typedef uint32_t vh_nt_u32x4 __attribute__((ext_vector_type(4)));
#else
#define STRATA_Q4_BP_HIP_DEV_WMMA 0
#endif

#if STRATA_Q4_BP_HIP_DEV_WMMA
__device__ __forceinline__ auto vh_make_ro_rsrc(const void* base) {
    const uintptr_t p = reinterpret_cast<uintptr_t>(base);
    const uint64_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(p))));
    const uint64_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(p >> 32))));
    const uint64_t u = lo | (hi << 32);
    return __builtin_amdgcn_make_buffer_rsrc(
        reinterpret_cast<void __attribute__((address_space(1)))*>(u),
        0, 0xfffffffeu, 0x30004000u);
}

static constexpr int kVhBufAux = 6;  // SLC+DLC: bypass both 4 MiB GL2 and 32 MiB MALL while keeping GL0/L1 + s_clause

__device__ __forceinline__ uint32_t vh_buf_ld_u32(__amdgpu_buffer_rsrc_t rsrc, uint32_t voff, uint32_t soff) {
    return __builtin_amdgcn_raw_buffer_load_b32(rsrc, voff, soff, kVhBufAux);
}

__device__ __forceinline__ uint8_t vh_buf_ld_u8(__amdgpu_buffer_rsrc_t rsrc, uint32_t voff, uint32_t soff) {
    return __builtin_amdgcn_raw_buffer_load_b8(rsrc, voff, soff, kVhBufAux);
}

__device__ __forceinline__ uint4 vh_buf_ld_u4(__amdgpu_buffer_rsrc_t rsrc, uint32_t voff, uint32_t soff) {
    const vh_nt_u32x4 v = __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, soff, kVhBufAux);
    return make_uint4(v[0], v[1], v[2], v[3]);
}
#else
__device__ __forceinline__ uint32_t vh_nt_u32(const uint32_t* p) { return __ldg(p); }
__device__ __forceinline__ uint8_t vh_nt_u8(const uint8_t* p) { return __ldg(p); }
[[maybe_unused]] __device__ __forceinline__ uint4 vh_nt_u4(const uint4* p) { return __ldg(p); }
#endif

static bool hip_arch_supports_q4_bp_wmma(const char* arch) {
    if (!arch) return false;
    return std::strncmp(arch, "gfx1100", 7) == 0 || std::strncmp(arch, "gfx1101", 7) == 0 ||
           std::strncmp(arch, "gfx1102", 7) == 0 || std::strncmp(arch, "gfx1103", 7) == 0 ||
           std::strncmp(arch, "gfx1150", 7) == 0 || std::strncmp(arch, "gfx1151", 7) == 0;
}

__device__ __forceinline__ int vh_dpp_xor_i(int bits, int offset) {
#if STRATA_Q4_BP_HIP_DEV_WMMA
    if (offset == 1) return __builtin_amdgcn_mov_dpp(bits, 0xB1, 0xF, 0xF, false);
    if (offset == 2) return __builtin_amdgcn_mov_dpp(bits, 0x4E, 0xF, 0xF, false);
    if (offset == 4) return __builtin_amdgcn_update_dpp(bits, bits, 0x164, 0xF, 0xF, false);
    if (offset == 8) return __builtin_amdgcn_update_dpp(bits, bits, 0x168, 0xF, 0xF, false);
    if (offset == 16) return __builtin_amdgcn_permlanex16(bits, bits, 0x76543210u, 0xFEDCBA98u, false, false);
#endif
    return __shfl_xor_sync(0xffffffffu, bits, offset);
}

__device__ __forceinline__ float vh_dpp_xor_f(float v, int offset) {
    return __int_as_float(vh_dpp_xor_i(__float_as_int(v), offset));
}

// Subtractive column dither u_k in [0, 1): independent across columns k, zero per-row offset storage.
__device__ __forceinline__ float sk_dither_u(int k) {
    uint32_t x = (uint32_t) k * 0x9E3779B9u + 0x85EBCA6Bu;
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return (float) (x >> 8) * (1.0f / 16777216.0f);
}

// 1-byte unsigned float UE5M3 (bias=105 -> normal range [2.68e-7, 960.0]) rounded UP so s >= max|w|.
// Decodes in 1 ALU op: (q ? __uint_as_float(((uint32_t)q + (105u << 3)) << 20) : 0.0f).
__device__ __forceinline__ uint8_t f32_to_ue5m3_up(float v) {
    if (!(v > 0.0f)) return 0u;
    const uint32_t bits = __float_as_uint(v);
    constexpr uint32_t kMinBits = 105u << 23;
    if (bits <= kMinBits) return 1u;
    constexpr uint32_t kMaxBits = (136u << 23) | (7u << 20);  // 960.0f
    if (bits >= kMaxBits) return 255u;
    const uint32_t rounded = (bits + ((1u << 20) - 1u)) & ~((1u << 20) - 1u);
    const uint32_t q = (rounded - kMinBits) >> 20;
    return (uint8_t) min(255u, max(1u, q));
}

__device__ __forceinline__ float ue5m3_to_f32(uint8_t q) {
    return q ? __uint_as_float(((uint32_t) q + (105u << 3)) << 20) : 0.0f;
}

template <int TYPE>
__device__ __forceinline__ void sk_dequant_block32(const uint8_t* __restrict__ src, int row, int b, int n_in,
                                                   float w[32]) {
    if constexpr (TYPE == kTypeQ8_0) {
        const int nb = n_in >> 5;
        const uint8_t* blk = src + ((size_t) row * (size_t) nb + (size_t) b) * 34u;
        const float d = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
#pragma unroll
        for (int j = 0; j < 32; ++j) w[j] = d * (float) qs[j];
    } else if constexpr (TYPE == kTypeQ6_K) {
        const int nsb = n_in >> 8;
        const int sb = b >> 3;
        const int g32 = b & 7;
        const int sub0 = 2 * g32;
        const int sub1 = sub0 + 1;
        const uint8_t* blk = src + ((size_t) row * (size_t) nsb + (size_t) sb) * 210u;
        const float d_all = __half2float(__ushort_as_half((uint16_t) blk[208] | ((uint16_t) blk[209] << 8)));
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        const float ds0 = d_all * (float) sc[sub0];
        const float ds1 = d_all * (float) sc[sub1];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            w[j] = ds0 * (float) decode_q6k_elem(blk, sub0, j);
            w[16 + j] = ds1 * (float) decode_q6k_elem(blk, sub1, j);
        }
    } else {
        constexpr bool IS_Q5K = (TYPE == kTypeQ5_K);
        constexpr size_t kBlkBytes = IS_Q5K ? 176u : 144u;
        const int nsb = n_in >> 8;
        const int sb = b >> 3;
        const int sub = b & 7;
        const int pair = sub >> 1;
        const int sh = 4 * (sub & 1);
        const uint8_t* blk = src + ((size_t) row * (size_t) nsb + (size_t) sb) * kBlkBytes;
        const float d_all = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
        const float m_all = __half2float(__ushort_as_half((uint16_t) blk[2] | ((uint16_t) blk[3] << 8)));
        uint8_t sc_u, mn_u;
        get_scale_min_k4_u8(sub, blk + 4, sc_u, mn_u);
        const float ds = d_all * (float) sc_u;
        const float ms = m_all * (float) mn_u;
        const uint8_t* qs = blk + (IS_Q5K ? 48 : 16) + 32 * pair;
        const uint8_t* qh = blk + 16;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            int q = (qs[j] >> sh) & 0x0F;
            if constexpr (IS_Q5K) q |= ((qh[j] >> sub) & 1) << 4;
            w[j] = ds * (float) q - ms;
        }
    }
}

// Load-time progressive 4.25-bit dithered sketch pack split into HI-2 (121.25 MiB) + LO-2 (121.25 MiB)
// + UE5M3 block scales (15.16 MiB) at 248K x 2048 (~262 MiB total).
// Stage 1 reads ONLY sk_codes_hi + sk_scales (136.4 MiB -> ~0.65 ms @ T=1); Stage 1.5 refines only surviving
// tiles with sk_codes_lo to exact 4-bit (5x tighter radius -> zero Stage-2 blowup on high-entropy prose!).
template <int TYPE>
__global__ void pack_hip_sketch_kernel(const uint8_t* __restrict__ src, uint32_t* __restrict__ sk_codes_hi,
                                       uint32_t* __restrict__ sk_codes_lo, uint8_t* __restrict__ sk_scales,
                                       int n_in, int n_out) {
    const int nb32 = n_in >> 5;
    const int n_tiles = (n_out + 15) >> 4;
    const int tid = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int total = n_tiles * 16 * nb32;
    if (tid >= total) return;
    const int b = tid % nb32;
    const int tmp = tid / nb32;
    const int r_in_tile = tmp & 15;
    const int tile = tmp >> 4;
    const int row = (tile << 4) + r_in_tile;
    const size_t tb = (size_t) tile * (size_t) nb32 + (size_t) b;
    if (row >= n_out) {
        sk_codes_hi[tb * 32u + r_in_tile] = 0u;
        sk_codes_hi[tb * 32u + 16u + r_in_tile] = 0u;
        sk_codes_lo[tb * 32u + r_in_tile] = 0u;
        sk_codes_lo[tb * 32u + 16u + r_in_tile] = 0u;
        sk_scales[tb * 16u + r_in_tile] = 0u;
        return;
    }
    float w[32];
    sk_dequant_block32<TYPE>(src, row, b, n_in, w);
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(w[j]));
    const uint8_t qs = f32_to_ue5m3_up(amax);
    const float s = ue5m3_to_f32(qs);
    uint32_t h_lo = 0u, h_hi = 0u, l_lo = 0u, l_hi = 0u;
    if (s > 0.0f) {
        const float inv_s = 7.5f / s;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int sh = 8 * (j & 3) + 2 * (j >> 2);
            const float y0 = fmaf(w[j], inv_s, 7.5f) + sk_dither_u(b * 32 + j);
            const uint32_t c0 = (uint32_t) min(15, max(0, (int) floorf(y0)));
            h_lo |= (c0 >> 2) << sh;
            l_lo |= (c0 & 3u) << sh;
            const float y1 = fmaf(w[16 + j], inv_s, 7.5f) + sk_dither_u(b * 32 + 16 + j);
            const uint32_t c1 = (uint32_t) min(15, max(0, (int) floorf(y1)));
            h_hi |= (c1 >> 2) << sh;
            l_hi |= (c1 & 3u) << sh;
        }
    }
    sk_codes_hi[tb * 32u + r_in_tile] = h_lo;
    sk_codes_hi[tb * 32u + 16u + r_in_tile] = h_hi;
    sk_codes_lo[tb * 32u + r_in_tile] = l_lo;
    sk_codes_lo[tb * 32u + 16u + r_in_tile] = l_hi;
    sk_scales[tb * 16u + r_in_tile] = qs;
}

__global__ void vhead_prep_hip_sketch_kernel(const Q81Block* __restrict__ xq, int n_in, int T,
                                             float* __restrict__ d_x_off_hi, float* __restrict__ d_x_off_4,
                                             float* __restrict__ d_x_norm2, int32_t* __restrict__ d_max_lo,
                                             unsigned long long* __restrict__ d_seed_best,
                                             unsigned long long* __restrict__ d_best) {
    const int t = (int) blockIdx.x;
    if (t >= T) return;
    const int tid = (int) threadIdx.x;
    const int nb32 = n_in >> 5;
    if (tid == 0) {
        d_max_lo[t] = float_to_ordered(-1e30f);
        d_seed_best[t] = 0ull;
        d_best[t] = 0ull;
    }
    const Q81Block* xt = xq + (size_t) t * (size_t) nb32;
    for (int b = tid; b < nb32; b += (int) blockDim.x) {
        const float dx = __low2float(xt[b].ds);
        const int8_t* q = xt[b].qs;
        float off_hi = 0.0f;
        float off_4 = 0.0f;
        int qsq = 0;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const float vf = (float) (int) q[j];
            const float uj = sk_dither_u(b * 32 + j);
            off_hi = fmaf(5.5f + uj, vf, off_hi);
            off_4 = fmaf(7.0f + uj, vf, off_4);
            qsq += (int) q[j] * (int) q[j];
        }
        d_x_off_hi[(size_t) t * (size_t) nb32 + b] = (2.0f / 15.0f) * dx * off_hi;
        d_x_off_4[(size_t) t * (size_t) nb32 + b] = (2.0f / 15.0f) * dx * off_4;
        d_x_norm2[(size_t) t * (size_t) nb32 + b] = dx * dx * (float) qsq;
    }
}

// HIP Wave32 Stage 1 DP4A 2.25-bit dithered sketch kernel (T = 1..4):
// 100% coalesced 128B sk_codes loads + 16B sk_scales loads, ZERO shuffles in K-loop!
template <int MAX_T>
__global__ void __launch_bounds__(256) vhead_stage1_hip_sketch_dp4a_kernel(
    const uint32_t* __restrict__ sk_codes, const uint8_t* __restrict__ sk_scales,
    const Q81Block* __restrict__ xq, const float* __restrict__ d_x_off, const float* __restrict__ d_x_norm2,
    int n_in, int n_out, int T,
    int32_t* __restrict__ d_max_lo, float* __restrict__ d_tile_hi,
    unsigned long long* __restrict__ d_seed_best) {
    constexpr int WARPS = 8;
    constexpr int kPreloadMaxNb = (MAX_T <= 4) ? 64 : 32;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_in_tile = lane & 15;
    const int half16 = lane >> 4;
    const int nb32 = n_in >> 5;
    const int n_tiles = (n_out + 15) >> 4;
    const int tile = (int) blockIdx.x * WARPS + warp;
    const bool tile_valid = (tile < n_tiles);
    const int row = (tile << 4) + r_in_tile;
    const bool row_valid = tile_valid && (row < n_out);

    __shared__ alignas(16) uint4 s_xq[MAX_T * kPreloadMaxNb * 2];  // [t][b][half16] = 16 bytes
    __shared__ float s_dx[MAX_T * kPreloadMaxNb];
    __shared__ float s_xoff[MAX_T * kPreloadMaxNb];
    __shared__ float s_xn2[MAX_T * kPreloadMaxNb];
    __shared__ float s_blk_lo[WARPS];
    __shared__ unsigned long long s_blk_seed[WARPS];

    float acc[MAX_T];
    float err_s2[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        acc[t] = 0.0f;
        err_s2[t] = 0.0f;
    }

#if STRATA_Q4_BP_HIP_DEV_WMMA
    const uint32_t* c_tile = tile_valid ? (sk_codes + (size_t) tile * (size_t) nb32 * 32u) : sk_codes;
    const uint8_t* s_tile = tile_valid ? (sk_scales + (size_t) tile * (size_t) nb32 * 16u) : sk_scales;
    const auto rsrc_c = vh_make_ro_rsrc(c_tile);
    const auto rsrc_s = vh_make_ro_rsrc(s_tile);
    const uint32_t voff_c = static_cast<uint32_t>(lane) * 4u;
    const uint32_t voff_s = static_cast<uint32_t>(r_in_tile);
#else
    const uint32_t* c_base = tile_valid ? (sk_codes + (size_t) tile * (size_t) nb32 * 32u + lane) : nullptr;
    const uint8_t* s_base = tile_valid ? (sk_scales + (size_t) tile * (size_t) nb32 * 16u + r_in_tile) : nullptr;
#endif
    const int k_step = (nb32 <= kPreloadMaxNb) ? nb32 : kPreloadMaxNb;

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += k_step) {
        const int chunk_nb = min(k_step, nb32 - k_blk0);
        const int total_blks = T * chunk_nb;
        for (int idx = tid; idx < total_blks; idx += 256) {
            const int t = idx / chunk_nb;
            const int b = idx - t * chunk_nb;
            const int slot = t * k_step + b;
            const int kb = k_blk0 + b;
            const Q81Block& blk = xq[(size_t) t * (size_t) nb32 + kb];
            s_dx[slot] = (8.0f / 15.0f) * __low2float(blk.ds);
            s_xoff[slot] = d_x_off[(size_t) t * (size_t) nb32 + kb];
            s_xn2[slot] = d_x_norm2[(size_t) t * (size_t) nb32 + kb];
            const uint32_t* q32 = reinterpret_cast<const uint32_t*>(blk.qs);
            s_xq[slot * 2 + 0] = make_uint4(q32[0], q32[1], q32[2], q32[3]);
            s_xq[slot * 2 + 1] = make_uint4(q32[4], q32[5], q32[6], q32[7]);
        }
        __syncthreads();

        if (tile_valid) {
#if STRATA_Q4_BP_HIP_DEV_WMMA
            __builtin_amdgcn_s_setprio(3);
#endif
            const bool do_rot = (chunk_nb == 64 || chunk_nb == 32);
            const int rot_mask = chunk_nb - 1;
#if STRATA_Q4_BP_HIP_DEV_WMMA
            const int b_rot = do_rot ? __builtin_amdgcn_readfirstlane(((int(blockIdx.x) + warp) * 4) & rot_mask) : 0;
#else
            const int b_rot = do_rot ? (((int(blockIdx.x) + warp) * 4) & rot_mask) : 0;
#endif
            int b = 0;
            for (; b + 1 < chunk_nb; b += 2) {
                const int lb0 = do_rot ? ((b + b_rot) & rot_mask) : b;
                const int lb1 = do_rot ? ((b + 1 + b_rot) & rot_mask) : (b + 1);
                const int kb0 = k_blk0 + lb0;
                const int kb1 = k_blk0 + lb1;
#if STRATA_Q4_BP_HIP_DEV_WMMA
                const uint32_t ukb0 = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(kb0));
                const uint32_t ukb1 = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(kb1));
                const uint32_t v0 = vh_buf_ld_u32(rsrc_c, voff_c, ukb0 * 128u);
                const uint32_t v1 = vh_buf_ld_u32(rsrc_c, voff_c, ukb1 * 128u);
                const float sb0 = ue5m3_to_f32(vh_buf_ld_u8(rsrc_s, voff_s, ukb0 * 16u));
                const float sb1 = ue5m3_to_f32(vh_buf_ld_u8(rsrc_s, voff_s, ukb1 * 16u));
#else
                const uint32_t v0 = vh_nt_u32(c_base + (size_t) kb0 * 32u);
                const uint32_t v1 = vh_nt_u32(c_base + (size_t) kb1 * 32u);
                const float sb0 = ue5m3_to_f32(vh_nt_u8(s_base + (size_t) kb0 * 16u));
                const float sb1 = ue5m3_to_f32(vh_nt_u8(s_base + (size_t) kb1 * 16u));
#endif
                const float sb0_sq = sb0 * sb0;
                const float sb1_sq = sb1 * sb1;
                const uint32_t a0_0 = v0 & 0x03030303u;
                const uint32_t a1_0 = (v0 >> 2) & 0x03030303u;
                const uint32_t a2_0 = (v0 >> 4) & 0x03030303u;
                const uint32_t a3_0 = (v0 >> 6) & 0x03030303u;
                const uint32_t a0_1 = v1 & 0x03030303u;
                const uint32_t a1_1 = (v1 >> 2) & 0x03030303u;
                const uint32_t a2_1 = (v1 >> 4) & 0x03030303u;
                const uint32_t a3_1 = (v1 >> 6) & 0x03030303u;
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (t < T) {
                        const int tb0 = t * k_step + lb0;
                        const int tb1 = t * k_step + lb1;
                        const uint4 x0 = s_xq[tb0 * 2 + half16];
                        const uint4 x1 = s_xq[tb1 * 2 + half16];
                        int d0 = STRATA_DP4A((int) a0_0, (int) x0.x, 0);
                        d0 = STRATA_DP4A((int) a1_0, (int) x0.y, d0);
                        d0 = STRATA_DP4A((int) a2_0, (int) x0.z, d0);
                        d0 = STRATA_DP4A((int) a3_0, (int) x0.w, d0);
                        int d1 = STRATA_DP4A((int) a0_1, (int) x1.x, 0);
                        d1 = STRATA_DP4A((int) a1_1, (int) x1.y, d1);
                        d1 = STRATA_DP4A((int) a2_1, (int) x1.z, d1);
                        d1 = STRATA_DP4A((int) a3_1, (int) x1.w, d1);
                        const float off0 = (half16 == 0) ? -s_xoff[tb0] : 0.0f;
                        const float off1 = (half16 == 0) ? -s_xoff[tb1] : 0.0f;
                        acc[t] = fmaf(sb0, fmaf(s_dx[tb0], (float) d0, off0), acc[t]);
                        acc[t] = fmaf(sb1, fmaf(s_dx[tb1], (float) d1, off1), acc[t]);
                        if (half16 == 0) {
                            err_s2[t] = fmaf(sb0_sq, s_xn2[tb0], err_s2[t]);
                            err_s2[t] = fmaf(sb1_sq, s_xn2[tb1], err_s2[t]);
                        }
                    }
                }
            }
            for (; b < chunk_nb; ++b) {
                const int kb = k_blk0 + b;
#if STRATA_Q4_BP_HIP_DEV_WMMA
                const uint32_t ukb = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(kb));
                const uint32_t v = vh_buf_ld_u32(rsrc_c, voff_c, ukb * 128u);
                const float sb = ue5m3_to_f32(vh_buf_ld_u8(rsrc_s, voff_s, ukb * 16u));
#else
                const uint32_t v = vh_nt_u32(c_base + (size_t) kb * 32u);
                const float sb = ue5m3_to_f32(vh_nt_u8(s_base + (size_t) kb * 16u));
#endif
                const float sb_sq = sb * sb;
                const uint32_t a0 = v & 0x03030303u;
                const uint32_t a1 = (v >> 2) & 0x03030303u;
                const uint32_t a2 = (v >> 4) & 0x03030303u;
                const uint32_t a3 = (v >> 6) & 0x03030303u;
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (t < T) {
                        const int tb = t * k_step + b;
                        const uint4 x = s_xq[tb * 2 + half16];
                        int d = STRATA_DP4A((int) a0, (int) x.x, 0);
                        d = STRATA_DP4A((int) a1, (int) x.y, d);
                        d = STRATA_DP4A((int) a2, (int) x.z, d);
                        d = STRATA_DP4A((int) a3, (int) x.w, d);
                        const float off = (half16 == 0) ? -s_xoff[tb] : 0.0f;
                        acc[t] = fmaf(sb, fmaf(s_dx[tb], (float) d, off), acc[t]);
                        if (half16 == 0) err_s2[t] = fmaf(sb_sq, s_xn2[tb], err_s2[t]);
                    }
                }
            }
#if STRATA_Q4_BP_HIP_DEV_WMMA
            __builtin_amdgcn_s_setprio(0);
#endif
        }
        if (k_blk0 + k_step < nb32) __syncthreads();
    }

    constexpr float kSubGaussTau = 1.40f;  // HI-2 of 4b: e in [-(4/15)s,+(4/15)s], 9.1-sigma P(miss) < 2e-6 Hoeffding / < 1e-19 Gauss
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t >= T) break;
        float tile_lo = -1e30f;
        float tile_hi = -1e38f;
        float best_ap = -1e38f;
        int32_t best_r = row;
        if (tile_valid) {
            const float ap = acc[t] + vh_dpp_xor_f(acc[t], 16);
            if (half16 == 0) {
                const float rad = kSubGaussTau * sqrtf(err_s2[t]) + 2e-3f * fabsf(ap) + 1e-4f;
                tile_lo = row_valid ? (ap - rad) : -1e30f;
                tile_hi = row_valid ? (ap + rad) : -1e38f;
                best_ap = row_valid ? ap : -1e38f;
            }
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) {
                tile_lo = fmaxf(tile_lo, vh_dpp_xor_f(tile_lo, o));
                tile_hi = fmaxf(tile_hi, vh_dpp_xor_f(tile_hi, o));
                const float o_ap = vh_dpp_xor_f(best_ap, o);
                const int32_t o_r = (int32_t) vh_dpp_xor_i((int) best_r, o);
                if (o_ap > best_ap || (o_ap == best_ap && o_r < best_r)) {
                    best_ap = o_ap;
                    best_r = o_r;
                }
            }
        }
        if (lane == 0) {
            if (tile_valid) d_tile_hi[(size_t) t * (size_t) n_tiles + (size_t) tile] = tile_hi;
            s_blk_lo[warp] = tile_valid ? tile_lo : -1e30f;
            s_blk_seed[warp] = tile_valid ? pack_val_row(best_ap, best_r) : 0ull;
        }
        __syncthreads();
        if (tid == 0) {
            float blo = s_blk_lo[0];
            unsigned long long bseed = s_blk_seed[0];
#pragma unroll
            for (int w = 1; w < WARPS; ++w) {
                if (s_blk_lo[w] > blo) blo = s_blk_lo[w];
                if (s_blk_seed[w] > bseed) bseed = s_blk_seed[w];
            }
            if (blo > ordered_to_float(*reinterpret_cast<volatile int32_t*>(d_max_lo + t))) {
                atomic_max_float(d_max_lo + t, blo);
            }
            if (bseed > *reinterpret_cast<volatile unsigned long long*>(d_seed_best + t)) {
                atomicMax(d_seed_best + t, bseed);
            }
        }
        if (t + 1 < T) __syncthreads();
    }
}

// HIP RDNA3/3.5 Transposed Wave32 INT8 WMMA 2.25-bit dithered sketch kernel (T = 2..16):
// Swaps WMMA operands to A = X[MAX_T x 16] (signed i8), B = W[16 x 16 rows] (unsigned u2):
// - Every lane l16 = 0..15 owns 1 weight row (100% lane utilization, 1 ue5m3 scale decode/lane/block vs 8!)
// - hi=0 owns even tokens (0,2,...), hi=1 owns odd tokens (1,3,...) -> only MAX_T/2 accumulators & FMAs!
// - Zero-padded LDS staging + a_col = l16 & (MAX_T - 1) eliminates all K-loop exec-mask branches.
// - Uniform raw_buffer_load (aux=6 slc+dlc) with UNROLL=4/8 s_clause achieves ~215-221 GB/s with 0 MALL eviction.
template <int MAX_T, int WARPS, int UNROLL, int CHUNK_NB>
__global__ void __launch_bounds__(WARPS * 32) vhead_stage1_hip_sketch_wmma_t_kernel(
    const uint32_t* __restrict__ sk_codes, const uint8_t* __restrict__ sk_scales,
    const Q81Block* __restrict__ xq, const float* __restrict__ d_x_off, const float* __restrict__ d_x_norm2,
    int n_in, int n_out, int T,
    int32_t* __restrict__ d_max_lo, float* __restrict__ d_tile_hi,
    unsigned long long* __restrict__ d_seed_best) {
#if STRATA_Q4_BP_HIP_DEV_WMMA
    static_assert(MAX_T == 4 || MAX_T == 8 || MAX_T == 16);
    static_assert((CHUNK_NB & (CHUNK_NB - 1)) == 0);
    constexpr int HALF_T = MAX_T / 2;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int a_col = l16 & (MAX_T - 1);
    const int nb32 = n_in >> 5;
    const int n_tiles = (n_out + 15) >> 4;
    const int tile = (int) blockIdx.x * WARPS + warp;
    const bool tile_valid = (tile < n_tiles);
    const int row = (tile << 4) + l16;
    const bool row_valid = tile_valid && (row < n_out);

    __shared__ alignas(16) uint4 s_xq0[CHUNK_NB][MAX_T];
    __shared__ alignas(16) uint4 s_xq1[CHUNK_NB][MAX_T];
    __shared__ float s_dx[CHUNK_NB][MAX_T];
    __shared__ float s_xoff[CHUNK_NB][MAX_T];
    __shared__ float s_xn2[CHUNK_NB][MAX_T];
    __shared__ float s_blk_lo[MAX_T][WARPS];
    __shared__ unsigned long long s_blk_seed[MAX_T][WARPS];

    float acc[HALF_T];
    float err_s2[HALF_T];
#pragma unroll
    for (int i = 0; i < HALF_T; ++i) {
        acc[i] = 0.0f;
        err_s2[i] = 0.0f;
    }

    const uint32_t voff_c = static_cast<uint32_t>(lane) * 4u;
    const uint32_t voff_s = static_cast<uint32_t>(l16);

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += CHUNK_NB) {
        const int chunk_nb = min(CHUNK_NB, nb32 - k_blk0);
        const int total_blks = MAX_T * chunk_nb;
        if (chunk_nb == CHUNK_NB) {
            constexpr int kShift = (CHUNK_NB == 64) ? 6 : ((CHUNK_NB == 32) ? 5 : 4);
            constexpr int kMask = CHUNK_NB - 1;
            for (int idx = tid; idx < total_blks; idx += WARPS * 32) {
                const int t = idx >> kShift;
                const int b = idx & kMask;
                if (t < T) {
                    const int kb = k_blk0 + b;
                    const Q81Block& blk = xq[(size_t) t * (size_t) nb32 + kb];
                    s_dx[b][t] = (8.0f / 15.0f) * __low2float(blk.ds);
                    s_xoff[b][t] = -d_x_off[(size_t) t * (size_t) nb32 + kb];
                    s_xn2[b][t] = d_x_norm2[(size_t) t * (size_t) nb32 + kb];
                    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(blk.qs);
                    s_xq0[b][t] = make_uint4(q32[0], q32[1], q32[2], q32[3]);
                    s_xq1[b][t] = make_uint4(q32[4], q32[5], q32[6], q32[7]);
                } else {
                    s_dx[b][t] = 0.0f;
                    s_xoff[b][t] = 0.0f;
                    s_xn2[b][t] = 0.0f;
                    s_xq0[b][t] = make_uint4(0u, 0u, 0u, 0u);
                    s_xq1[b][t] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            for (int idx = tid; idx < total_blks; idx += WARPS * 32) {
                const int t = idx / chunk_nb;
                const int b = idx - t * chunk_nb;
                if (t < T) {
                    const int kb = k_blk0 + b;
                    const Q81Block& blk = xq[(size_t) t * (size_t) nb32 + kb];
                    s_dx[b][t] = (8.0f / 15.0f) * __low2float(blk.ds);
                    s_xoff[b][t] = -d_x_off[(size_t) t * (size_t) nb32 + kb];
                    s_xn2[b][t] = d_x_norm2[(size_t) t * (size_t) nb32 + kb];
                    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(blk.qs);
                    s_xq0[b][t] = make_uint4(q32[0], q32[1], q32[2], q32[3]);
                    s_xq1[b][t] = make_uint4(q32[4], q32[5], q32[6], q32[7]);
                } else {
                    s_dx[b][t] = 0.0f;
                    s_xoff[b][t] = 0.0f;
                    s_xn2[b][t] = 0.0f;
                    s_xq0[b][t] = make_uint4(0u, 0u, 0u, 0u);
                    s_xq1[b][t] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        __syncthreads();

        if (tile_valid && chunk_nb > 0) {
            const auto rsrc_c = vh_make_ro_rsrc(sk_codes + (size_t) tile * (size_t) nb32 * 32u);
            const auto rsrc_s = vh_make_ro_rsrc(sk_scales + (size_t) tile * (size_t) nb32 * 16u);
            __builtin_amdgcn_s_setprio(3);
            const bool do_rot = (chunk_nb == CHUNK_NB);
            const int rot_mask = CHUNK_NB - 1;
            const int b_rot = do_rot ? __builtin_amdgcn_readfirstlane(((int(blockIdx.x) + warp) * 4) & rot_mask) : 0;

            auto compute_blk = [&](uint32_t v_cur, uint8_t s_cur, int lb_idx) {
                const float sb = ue5m3_to_f32(s_cur);
                const float sb2 = sb * sb;
                const uint32_t v_o = (uint32_t) vh_dpp_xor_i((int) v_cur, 16);
                const uint32_t v_lo = (hi == 0) ? v_cur : v_o;
                const uint32_t v_hi = (hi == 1) ? v_cur : v_o;
                const vh_wmma_i4 b_lo{(int) (v_lo & 0x03030303u), (int) ((v_lo >> 2) & 0x03030303u),
                                      (int) ((v_lo >> 4) & 0x03030303u), (int) ((v_lo >> 6) & 0x03030303u)};
                const vh_wmma_i4 b_hi{(int) (v_hi & 0x03030303u), (int) ((v_hi >> 2) & 0x03030303u),
                                      (int) ((v_hi >> 4) & 0x03030303u), (int) ((v_hi >> 6) & 0x03030303u)};
                const uint4 x0 = s_xq0[lb_idx][a_col];
                const uint4 x1 = s_xq1[lb_idx][a_col];
                const vh_wmma_i4 a_lo{(int) x0.x, (int) x0.y, (int) x0.z, (int) x0.w};
                const vh_wmma_i4 a_hi{(int) x1.x, (int) x1.y, (int) x1.z, (int) x1.w};
                vh_wmma_i8 d{0, 0, 0, 0, 0, 0, 0, 0};
                d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_lo, false, b_lo, d, false);
                d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_hi, false, b_hi, d, false);
#pragma unroll
                for (int i = 0; i < HALF_T; ++i) {
                    const int t = 2 * i + hi;
                    acc[i] = fmaf(sb, fmaf(s_dx[lb_idx][t], (float) d[i], s_xoff[lb_idx][t]), acc[i]);
                    err_s2[i] = fmaf(sb2, s_xn2[lb_idx][t], err_s2[i]);
                }
            };

            int b = 0;
            for (; b + UNROLL <= chunk_nb; b += UNROLL) {
                uint32_t vc[UNROLL];
                uint8_t vs[UNROLL];
                int lb[UNROLL];
#pragma unroll
                for (int u = 0; u < UNROLL; ++u) {
                    lb[u] = do_rot ? ((b + u + b_rot) & rot_mask) : (b + u);
                    const uint32_t ukb = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(k_blk0 + lb[u]));
                    vc[u] = vh_buf_ld_u32(rsrc_c, voff_c, ukb * 128u);
                    vs[u] = vh_buf_ld_u8(rsrc_s, voff_s, ukb * 16u);
                }
#pragma unroll
                for (int u = 0; u < UNROLL; ++u) {
                    compute_blk(vc[u], vs[u], lb[u]);
                }
            }
            for (; b < chunk_nb; ++b) {
                const uint32_t ukb = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(k_blk0 + b));
                const uint32_t vc = vh_buf_ld_u32(rsrc_c, voff_c, ukb * 128u);
                const uint8_t vs = vh_buf_ld_u8(rsrc_s, voff_s, ukb * 16u);
                compute_blk(vc, vs, b);
            }
            __builtin_amdgcn_s_setprio(0);
        }
        if (k_blk0 + CHUNK_NB < nb32) __syncthreads();
    }

    constexpr float kSubGaussTau = 1.40f;
#pragma unroll
    for (int i = 0; i < HALF_T; ++i) {
        const int t = 2 * i + hi;
        if (t < T) {
            float tile_lo = -1e30f;
            float tile_hi = -1e38f;
            float best_ap = -1e38f;
            int32_t best_r = row;
            if (tile_valid) {
                const float ap = acc[i];
                const float rad = kSubGaussTau * sqrtf(err_s2[i]) + 2e-3f * fabsf(ap) + 1e-4f;
                tile_lo = row_valid ? (ap - rad) : -1e30f;
                tile_hi = row_valid ? (ap + rad) : -1e38f;
                best_ap = row_valid ? ap : -1e38f;
#pragma unroll
                for (int o = 1; o < 16; o <<= 1) {
                    tile_lo = fmaxf(tile_lo, vh_dpp_xor_f(tile_lo, o));
                    tile_hi = fmaxf(tile_hi, vh_dpp_xor_f(tile_hi, o));
                    const float o_ap = vh_dpp_xor_f(best_ap, o);
                    const int32_t o_r = (int32_t) vh_dpp_xor_i((int) best_r, o);
                    if (o_ap > best_ap || (o_ap == best_ap && o_r < best_r)) {
                        best_ap = o_ap;
                        best_r = o_r;
                    }
                }
            }
            if (l16 == 0) {
                if (tile_valid) d_tile_hi[(size_t) t * (size_t) n_tiles + (size_t) tile] = tile_hi;
                s_blk_lo[t][warp] = tile_valid ? tile_lo : -1e30f;
                s_blk_seed[t][warp] = tile_valid ? pack_val_row(best_ap, best_r) : 0ull;
            }
        }
    }
    __syncthreads();
    if (tid < T) {
        float blo = s_blk_lo[tid][0];
        unsigned long long bseed = s_blk_seed[tid][0];
#pragma unroll
        for (int w = 1; w < WARPS; ++w) {
            if (s_blk_lo[tid][w] > blo) blo = s_blk_lo[tid][w];
            if (s_blk_seed[tid][w] > bseed) bseed = s_blk_seed[tid][w];
        }
        if (blo > ordered_to_float(*reinterpret_cast<volatile int32_t*>(d_max_lo + tid))) {
            atomic_max_float(d_max_lo + tid, blo);
        }
        if (bseed > *reinterpret_cast<volatile unsigned long long*>(d_seed_best + tid)) {
            atomicMax(d_seed_best + tid, bseed);
        }
    }
#else
    (void) sk_codes; (void) sk_scales; (void) xq; (void) d_x_off; (void) d_x_norm2;
    (void) n_in; (void) n_out; (void) T; (void) d_max_lo; (void) d_tile_hi; (void) d_seed_best;
#endif
}

// Transposed 2-group Wave32 INT8 WMMA Stage-1 HI-2 kernel for T = 17..32 (Multi-DF2 C=8 hot path!):
// Reads cold sk_codes/sk_scales ONCE per vocab tile with raw_buffer_load (aux=6 slc+dlc -> 0% MALL eviction!),
// runs 2 token groups (0..15 and 16..MAX_T-1) against the same decoded weight tile, unions epilogue LDS
// (17.0 KiB @ T=24, 22.7 KiB @ T=32), and writes d_tile_hi coalesced across all 16 warps (0-ULP exact).
template <int MAX_T, int WARPS, int UNROLL, int CHUNK_NB>
__global__ void __launch_bounds__(WARPS * 32) vhead_stage1_hip_sketch_wmma_t2_kernel(
    const uint32_t* __restrict__ sk_codes, const uint8_t* __restrict__ sk_scales,
    const Q81Block* __restrict__ xq, const float* __restrict__ d_x_off, const float* __restrict__ d_x_norm2,
    int n_in, int n_out, int T,
    int32_t* __restrict__ d_max_lo, float* __restrict__ d_tile_hi,
    unsigned long long* __restrict__ d_seed_best) {
#if STRATA_Q4_BP_HIP_DEV_WMMA
    static_assert(MAX_T == 24 || MAX_T == 32);
    constexpr int HALF_T = MAX_T / 2;
    constexpr int HALF_G1 = HALF_T - 8;
    constexpr int G1_MASK = (MAX_T == 24) ? 7 : 15;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int a1_col = 16 + (l16 & G1_MASK);
    const int nb32 = n_in >> 5;
    const int n_tiles = (n_out + 15) >> 4;
    const int tile = (int) blockIdx.x * WARPS + warp;
    const bool tile_valid = (tile < n_tiles);
    const int row = (tile << 4) + l16;
    const bool row_valid = tile_valid && (row < n_out);

    __shared__ alignas(16) union {
        struct {
            uint4 xq0[CHUNK_NB][MAX_T];
            uint4 xq1[CHUNK_NB][MAX_T];
            float dx[CHUNK_NB][2][HALF_T];
            float nxoff[CHUNK_NB][2][HALF_T];
            float xn2[CHUNK_NB][2][HALF_T];
        } stg;
        struct {
            float hi[MAX_T][WARPS];
            float lo[MAX_T][WARPS];
            unsigned long long seed[MAX_T][WARPS];
        } epi;
    } smem;

    float acc0[8] = {};
    float err0[8] = {};
    float acc1[HALF_G1] = {};
    float err1[HALF_G1] = {};
    const uint32_t voff_c = static_cast<uint32_t>(lane) * 4u;
    const uint32_t voff_s = static_cast<uint32_t>(l16);

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += CHUNK_NB) {
        const int chunk_nb = min(CHUNK_NB, nb32 - k_blk0);
        const int total_blks = MAX_T * CHUNK_NB;
        for (int idx = tid; idx < total_blks; idx += WARPS * 32) {
            const int t = idx / CHUNK_NB;
            const int b = idx % CHUNK_NB;
            const int th = t & 1;
            const int ti = t >> 1;
            if (t < T && b < chunk_nb) {
                const int kb = k_blk0 + b;
                const Q81Block& blk = xq[(size_t) t * (size_t) nb32 + kb];
                smem.stg.dx[b][th][ti] = (8.0f / 15.0f) * __low2float(blk.ds);
                smem.stg.nxoff[b][th][ti] = -d_x_off[(size_t) t * (size_t) nb32 + kb];
                smem.stg.xn2[b][th][ti] = d_x_norm2[(size_t) t * (size_t) nb32 + kb];
                const uint32_t* q32 = reinterpret_cast<const uint32_t*>(blk.qs);
                smem.stg.xq0[b][t] = make_uint4(q32[0], q32[1], q32[2], q32[3]);
                smem.stg.xq1[b][t] = make_uint4(q32[4], q32[5], q32[6], q32[7]);
            } else {
                smem.stg.dx[b][th][ti] = 0.0f;
                smem.stg.nxoff[b][th][ti] = 0.0f;
                smem.stg.xn2[b][th][ti] = 0.0f;
                smem.stg.xq0[b][t] = make_uint4(0u, 0u, 0u, 0u);
                smem.stg.xq1[b][t] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (tile_valid && chunk_nb > 0) {
            const auto rsrc_c = vh_make_ro_rsrc(sk_codes + (size_t) tile * (size_t) nb32 * 32u);
            const auto rsrc_s = vh_make_ro_rsrc(sk_scales + (size_t) tile * (size_t) nb32 * 16u);
            __builtin_amdgcn_s_setprio(3);

            auto compute_blk = [&](uint32_t v_cur, uint8_t s_cur, int lb) {
                const float sb = ue5m3_to_f32(s_cur);
                const float sb2 = sb * sb;
                const uint32_t v_o = (uint32_t) vh_dpp_xor_i((int) v_cur, 16);
                const uint32_t v_lo = (hi == 0) ? v_cur : v_o;
                const uint32_t v_hi = (hi == 1) ? v_cur : v_o;
                const vh_wmma_i4 b_lo{
                    (int) (v_lo & 0x03030303u),
                    (int) ((v_lo >> 2) & 0x03030303u),
                    (int) ((v_lo >> 4) & 0x03030303u),
                    (int) ((v_lo >> 6) & 0x03030303u),
                };
                const vh_wmma_i4 b_hi{
                    (int) (v_hi & 0x03030303u),
                    (int) ((v_hi >> 2) & 0x03030303u),
                    (int) ((v_hi >> 4) & 0x03030303u),
                    (int) ((v_hi >> 6) & 0x03030303u),
                };
                {
                    const uint4 x0 = smem.stg.xq0[lb][l16];
                    const uint4 x1 = smem.stg.xq1[lb][l16];
                    vh_wmma_i8 d{0, 0, 0, 0, 0, 0, 0, 0};
                    d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, vh_wmma_i4{(int) x0.x, (int) x0.y, (int) x0.z, (int) x0.w}, false, b_lo, d, false);
                    d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, vh_wmma_i4{(int) x1.x, (int) x1.y, (int) x1.z, (int) x1.w}, false, b_hi, d, false);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc0[i] = fmaf(sb, fmaf(smem.stg.dx[lb][hi][i], (float) d[i], smem.stg.nxoff[lb][hi][i]), acc0[i]);
                        err0[i] = fmaf(sb2, smem.stg.xn2[lb][hi][i], err0[i]);
                    }
                }
                {
                    const uint4 x0 = smem.stg.xq0[lb][a1_col];
                    const uint4 x1 = smem.stg.xq1[lb][a1_col];
                    vh_wmma_i8 d{0, 0, 0, 0, 0, 0, 0, 0};
                    d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, vh_wmma_i4{(int) x0.x, (int) x0.y, (int) x0.z, (int) x0.w}, false, b_lo, d, false);
                    d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, vh_wmma_i4{(int) x1.x, (int) x1.y, (int) x1.z, (int) x1.w}, false, b_hi, d, false);
#pragma unroll
                    for (int i = 0; i < HALF_G1; ++i) {
                        acc1[i] = fmaf(sb, fmaf(smem.stg.dx[lb][hi][8 + i], (float) d[i], smem.stg.nxoff[lb][hi][8 + i]), acc1[i]);
                        err1[i] = fmaf(sb2, smem.stg.xn2[lb][hi][8 + i], err1[i]);
                    }
                }
            };

            int b = 0;
            for (; b + UNROLL <= chunk_nb; b += UNROLL) {
                uint32_t vc[UNROLL];
                uint8_t vs[UNROLL];
#pragma unroll
                for (int u = 0; u < UNROLL; ++u) {
                    const uint32_t ukb = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(k_blk0 + b + u));
                    vc[u] = vh_buf_ld_u32(rsrc_c, voff_c, ukb * 128u);
                    vs[u] = vh_buf_ld_u8(rsrc_s, voff_s, ukb * 16u);
                }
#pragma unroll
                for (int u = 0; u < UNROLL; ++u) {
                    compute_blk(vc[u], vs[u], b + u);
                }
            }
            for (; b < chunk_nb; ++b) {
                const uint32_t ukb = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(k_blk0 + b));
                compute_blk(vh_buf_ld_u32(rsrc_c, voff_c, ukb * 128u),
                            vh_buf_ld_u8(rsrc_s, voff_s, ukb * 16u), b);
            }
            __builtin_amdgcn_s_setprio(0);
        }
        __syncthreads();
    }

    constexpr float kSubGaussTau = 1.40f;
    auto emit_tok = [&](int t, float ap, float es2) {
        if (t >= T) return;
        float tile_lo = -1e30f;
        float tile_hi = -1e38f;
        float best_ap = -1e38f;
        int32_t best_r = row;
        if (tile_valid) {
            const float rad = kSubGaussTau * sqrtf(es2) + 2e-3f * fabsf(ap) + 1e-4f;
            tile_lo = row_valid ? (ap - rad) : -1e30f;
            tile_hi = row_valid ? (ap + rad) : -1e38f;
            best_ap = row_valid ? ap : -1e38f;
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) {
                tile_lo = fmaxf(tile_lo, vh_dpp_xor_f(tile_lo, o));
                tile_hi = fmaxf(tile_hi, vh_dpp_xor_f(tile_hi, o));
                const float o_ap = vh_dpp_xor_f(best_ap, o);
                const int32_t o_r = (int32_t) vh_dpp_xor_i((int) best_r, o);
                if (o_ap > best_ap || (o_ap == best_ap && o_r < best_r)) {
                    best_ap = o_ap;
                    best_r = o_r;
                }
            }
        }
        if (l16 == 0) {
            smem.epi.hi[t][warp] = tile_hi;
            smem.epi.lo[t][warp] = tile_valid ? tile_lo : -1e30f;
            smem.epi.seed[t][warp] = tile_valid ? pack_val_row(best_ap, best_r) : 0ull;
        }
    };
#pragma unroll
    for (int i = 0; i < 8; ++i) emit_tok(2 * i + hi, acc0[i], err0[i]);
#pragma unroll
    for (int i = 0; i < HALF_G1; ++i) emit_tok(16 + 2 * i + hi, acc1[i], err1[i]);
    __syncthreads();
    const int base_tile = (int) blockIdx.x * WARPS;
    const int total_out = T * WARPS;
    for (int idx = tid; idx < total_out; idx += WARPS * 32) {
        const int t = idx / WARPS;
        const int w = idx % WARPS;
        if (base_tile + w < n_tiles) {
            d_tile_hi[(size_t) t * (size_t) n_tiles + (size_t) (base_tile + w)] = smem.epi.hi[t][w];
        }
    }
    if (tid < T) {
        float blo = smem.epi.lo[tid][0];
        unsigned long long bseed = smem.epi.seed[tid][0];
#pragma unroll
        for (int w = 1; w < WARPS; ++w) {
            if (smem.epi.lo[tid][w] > blo) blo = smem.epi.lo[tid][w];
            if (smem.epi.seed[tid][w] > bseed) bseed = smem.epi.seed[tid][w];
        }
        if (blo > ordered_to_float(*reinterpret_cast<volatile int32_t*>(d_max_lo + tid))) {
            atomic_max_float(d_max_lo + tid, blo);
        }
        if (bseed > *reinterpret_cast<volatile unsigned long long*>(d_seed_best + tid)) {
            atomicMax(d_seed_best + tid, bseed);
        }
    }
#else
    (void) sk_codes; (void) sk_scales; (void) xq; (void) d_x_off; (void) d_x_norm2;
    (void) n_in; (void) n_out; (void) T; (void) d_max_lo; (void) d_tile_hi; (void) d_seed_best;
#endif
}

// HIP RDNA3/3.5 Wave32 INT8 WMMA 2.25-bit dithered sketch kernel (T = 17..32 per call, chunked for T=33..64):
// Transposed bank-conflict-free LDS [kChunkNb][MAX_T] keeps ds_read (lgkmcnt) completely decoupled from
// software-pipelined uniform raw_buffer_load (aux=6 slc+dlc: bypasses GL2 + 32 MiB MALL while keeping GL0/L1 + s_clause).
template <int MAX_CG, int MAX_T = MAX_CG * 16, int WARPS = 4>
__global__ void __launch_bounds__(WARPS * 32, (MAX_CG == 1 && WARPS == 8) ? 4 : (MAX_CG == 1 ? 4 : 2))
vhead_stage1_hip_sketch_wmma_kernel(
    const uint32_t* __restrict__ sk_codes, const uint8_t* __restrict__ sk_scales,
    const Q81Block* __restrict__ xq, const float* __restrict__ d_x_off, const float* __restrict__ d_x_norm2,
    int n_in, int n_out, int T,
    int32_t* __restrict__ d_max_lo, float* __restrict__ d_tile_hi,
    unsigned long long* __restrict__ d_seed_best) {
#if STRATA_Q4_BP_HIP_DEV_WMMA
    constexpr int kChunkNb = (MAX_T == 8) ? 32 : ((MAX_CG == 1) ? 16 : 8);
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int hi_sh = hi << 3;
    const int nb32 = n_in >> 5;
    const int n_tiles = (n_out + 15) >> 4;
    const int tile = (int) blockIdx.x * WARPS + warp;
    const bool tile_valid = (tile < n_tiles);

    // Transposed [b][col] layout -> adjacent lanes l16=0..15 hit distinct LDS banks (0 bank conflicts!).
    __shared__ alignas(16) uint4 s_xq0[kChunkNb][MAX_T];
    __shared__ alignas(16) uint4 s_xq1[kChunkNb][MAX_T];
    __shared__ float s_dx[kChunkNb][MAX_T];
    __shared__ float s_xoff[kChunkNb][MAX_T];
    __shared__ float s_xn2[kChunkNb][MAX_T];

    float acc[MAX_CG][8];
    float err_s2[MAX_CG][8];
#pragma unroll
    for (int cg = 0; cg < MAX_CG; ++cg) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[cg][i] = 0.0f;
            err_s2[cg][i] = 0.0f;
        }
    }

    const uint32_t* c_tile = tile_valid ? (sk_codes + (size_t) tile * (size_t) nb32 * 32u) : sk_codes;
    const uint8_t* s_tile = tile_valid ? (sk_scales + (size_t) tile * (size_t) nb32 * 16u) : sk_scales;
    const auto rsrc_c = vh_make_ro_rsrc(c_tile);
    const auto rsrc_s = vh_make_ro_rsrc(s_tile);
    const uint32_t voff_c = static_cast<uint32_t>(lane) * 4u;

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += kChunkNb) {
        const int chunk_nb = min(kChunkNb, nb32 - k_blk0);
        const int total_blks = T * chunk_nb;
        for (int idx = tid; idx < total_blks; idx += WARPS * 32) {
            const int t = idx / chunk_nb;
            const int b = idx - t * chunk_nb;
            const int kb = k_blk0 + b;
            const Q81Block& blk = xq[(size_t) t * (size_t) nb32 + kb];
            s_dx[b][t] = (8.0f / 15.0f) * __low2float(blk.ds);
            s_xoff[b][t] = d_x_off[(size_t) t * (size_t) nb32 + kb];
            s_xn2[b][t] = d_x_norm2[(size_t) t * (size_t) nb32 + kb];
            const uint32_t* q32 = reinterpret_cast<const uint32_t*>(blk.qs);
            s_xq0[b][t] = make_uint4(q32[0], q32[1], q32[2], q32[3]);
            s_xq1[b][t] = make_uint4(q32[4], q32[5], q32[6], q32[7]);
        }
        __syncthreads();

        if (tile_valid && chunk_nb > 0) {
            __builtin_amdgcn_s_setprio(3);
            uint32_t soff_c = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(k_blk0)) * 128u;
            uint32_t soff_s = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(k_blk0)) * 16u;
            uint32_t v_cur = vh_buf_ld_u32(rsrc_c, voff_c, soff_c);
            uint4 sc4_cur = vh_buf_ld_u4(rsrc_s, 0u, soff_s);
            for (int b = 0; b < chunk_nb; ++b) {
                uint32_t v_nxt = 0u;
                uint4 sc4_nxt{};
                if (b + 1 < chunk_nb) {
                    soff_c += 128u;
                    soff_s += 16u;
                    v_nxt = vh_buf_ld_u32(rsrc_c, voff_c, soff_c);
                    sc4_nxt = vh_buf_ld_u4(rsrc_s, 0u, soff_s);
                }
                const uint32_t v_other = (uint32_t) vh_dpp_xor_i((int) v_cur, 16);
                const uint32_t v_lo = (hi == 0) ? v_cur : v_other;
                const uint32_t v_hi = (hi == 1) ? v_cur : v_other;
                const vh_wmma_i4 a_lo{(int) (v_lo & 0x03030303u), (int) ((v_lo >> 2) & 0x03030303u),
                                      (int) ((v_lo >> 4) & 0x03030303u), (int) ((v_lo >> 6) & 0x03030303u)};
                const vh_wmma_i4 a_hi{(int) (v_hi & 0x03030303u), (int) ((v_hi >> 2) & 0x03030303u),
                                      (int) ((v_hi >> 4) & 0x03030303u), (int) ((v_hi >> 6) & 0x03030303u)};
                const uint32_t sc_w[4] = {sc4_cur.x, sc4_cur.y, sc4_cur.z, sc4_cur.w};
                float sb[8], sb2[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint8_t q = (uint8_t) ((sc_w[i >> 1] >> (((i & 1) << 4) + hi_sh)) & 0xFFu);
                    const float s_i = ue5m3_to_f32(q);
                    sb[i] = s_i;
                    sb2[i] = s_i * s_i;
                }

#pragma unroll
                for (int cg = 0; cg < MAX_CG; ++cg) {
                    const int col = cg * 16 + l16;
                    vh_wmma_i4 b_lo{0, 0, 0, 0};
                    vh_wmma_i4 b_hi{0, 0, 0, 0};
                    float dx = 0.0f, xoff = 0.0f, xn2 = 0.0f;
                    if (col < T) {
                        const uint4 x0 = s_xq0[b][col];
                        const uint4 x1 = s_xq1[b][col];
                        b_lo = vh_wmma_i4{(int) x0.x, (int) x0.y, (int) x0.z, (int) x0.w};
                        b_hi = vh_wmma_i4{(int) x1.x, (int) x1.y, (int) x1.z, (int) x1.w};
                        dx = s_dx[b][col];
                        xoff = s_xoff[b][col];
                        xn2 = s_xn2[b][col];
                    }
                    vh_wmma_i8 d{0, 0, 0, 0, 0, 0, 0, 0};
                    d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a_lo, true, b_lo, d, false);
                    d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a_hi, true, b_hi, d, false);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[cg][i] = fmaf(sb[i], fmaf(dx, (float) d[i], -xoff), acc[cg][i]);
                        err_s2[cg][i] = fmaf(sb2[i], xn2, err_s2[cg][i]);
                    }
                }
                v_cur = v_nxt;
                sc4_cur = sc4_nxt;
            }
            __builtin_amdgcn_s_setprio(0);
        }
        if (k_blk0 + kChunkNb < nb32) __syncthreads();
    }

    if (!tile_valid) return;
    constexpr float kSubGaussTau = 1.40f;
    const int r_base = tile << 4;
#pragma unroll
    for (int cg = 0; cg < MAX_CG; ++cg) {
        const int col = cg * 16 + l16;
        if (col >= T) continue;
        float t_lo = -1e30f;
        float t_hi = -1e38f;
        float b_ap = -1e38f;
        int32_t b_r = r_base + hi;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = r_base + 2 * i + hi;
            if (r < n_out) {
                const float ap = acc[cg][i];
                const float rad = kSubGaussTau * sqrtf(err_s2[cg][i]) + 2e-3f * fabsf(ap) + 1e-4f;
                t_lo = fmaxf(t_lo, ap - rad);
                t_hi = fmaxf(t_hi, ap + rad);
                if (ap > b_ap || (ap == b_ap && r < b_r)) {
                    b_ap = ap;
                    b_r = r;
                }
            }
        }
        t_lo = fmaxf(t_lo, vh_dpp_xor_f(t_lo, 16));
        t_hi = fmaxf(t_hi, vh_dpp_xor_f(t_hi, 16));
        const float o_ap = vh_dpp_xor_f(b_ap, 16);
        const int32_t o_r = (int32_t) vh_dpp_xor_i((int) b_r, 16);
        if (o_ap > b_ap || (o_ap == b_ap && o_r < b_r)) {
            b_ap = o_ap;
            b_r = o_r;
        }
        if (hi == 0) {
            d_tile_hi[(size_t) col * (size_t) n_tiles + (size_t) tile] = t_hi;
            if (t_lo > ordered_to_float(*reinterpret_cast<volatile int32_t*>(d_max_lo + col))) {
                atomic_max_float(d_max_lo + col, t_lo);
            }
            const unsigned long long seed_cand = pack_val_row(b_ap, b_r);
            if (seed_cand > *reinterpret_cast<volatile unsigned long long*>(d_seed_best + col)) {
                atomicMax(d_seed_best + col, seed_cand);
            }
        }
    }
#else
    (void) sk_codes; (void) sk_scales; (void) xq; (void) d_x_off; (void) d_x_norm2;
    (void) n_in; (void) n_out; (void) T; (void) d_max_lo; (void) d_tile_hi; (void) d_seed_best;
#endif
}

// Stage 1.5 on HIP: refine ONLY tiles surviving Stage-1 HI-2 using sk_codes_lo to exact 4-bit dithered sketch
// (|e| <= s/15, 4.4x tighter radius -> collapses surviving set on high-entropy prose from 5,000 tiles to ~2 tiles!).
__global__ void __launch_bounds__(128) vhead_stage15_hip_refine4_kernel(
    const uint32_t* __restrict__ sk_codes_hi, const uint32_t* __restrict__ sk_codes_lo,
    const uint8_t* __restrict__ sk_scales, const Q81Block* __restrict__ xq,
    const float* __restrict__ d_x_off_4, const float* __restrict__ d_x_norm2,
    int n_in, int n_out, int n_tiles,
    int32_t* __restrict__ d_max_lo, float* __restrict__ d_tile_hi,
    unsigned long long* __restrict__ d_seed_best) {
    constexpr int kMaxSurv = 256;
    constexpr int kS15MaxNb = 128;
    __shared__ int s_surv[kMaxSurv];
    __shared__ int s_surv_cnt;
    __shared__ alignas(16) uint4 s_xq[kS15MaxNb * 2];
    __shared__ float s_dx4[kS15MaxNb];
    __shared__ float s_xoff4[kS15MaxNb];
    __shared__ float s_xn2[kS15MaxNb];

    const int t = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_in_tile = lane & 15;
    const int half16 = lane >> 4;
    const int nb32 = n_in >> 5;
    float* th = d_tile_hi + (size_t) t * (size_t) n_tiles;

    if (tid == 0) s_surv_cnt = 0;
    __syncthreads();

    float cur_lo = ordered_to_float(*reinterpret_cast<const volatile int32_t*>(d_max_lo + t));
    const int tile_stride = (int) gridDim.x * 128;
    for (int tile = (int) blockIdx.x * 128 + tid; tile < n_tiles; tile += tile_stride) {
        if (th[tile] >= cur_lo) {
            const int pos = atomicAdd(&s_surv_cnt, 1);
            if (pos < kMaxSurv) s_surv[pos] = tile;
        }
    }
    __syncthreads();
    const int n_surv = s_surv_cnt;
    if (n_surv == 0) return;

    const Q81Block* g_xt = xq + (size_t) t * (size_t) nb32;
    const float* g_xoff4 = d_x_off_4 + (size_t) t * (size_t) nb32;
    const float* g_xn2 = d_x_norm2 + (size_t) t * (size_t) nb32;
    const bool use_smem = (nb32 <= kS15MaxNb);
    if (use_smem) {
        for (int b = tid; b < nb32; b += 128) {
            const Q81Block& blk = g_xt[b];
            s_dx4[b] = (2.0f / 15.0f) * __low2float(blk.ds);
            s_xoff4[b] = g_xoff4[b];
            s_xn2[b] = g_xn2[b];
            const uint32_t* q32 = reinterpret_cast<const uint32_t*>(blk.qs);
            s_xq[b * 2 + 0] = make_uint4(q32[0], q32[1], q32[2], q32[3]);
            s_xq[b * 2 + 1] = make_uint4(q32[4], q32[5], q32[6], q32[7]);
        }
        __syncthreads();
    }

    constexpr float kSubGaussTau4 = 0.40f;  // 4-bit: |e| <= s/15, 10.4-sigma P(miss) < 3e-8 Hoeffding / < 1e-24 Gauss
    unsigned long long best_seed = 0ull;

    auto refine_tile = [&](int tile) {
        const float hi_old = th[tile];
        if (hi_old < cur_lo) return;
        if (lane == 0) cur_lo = ordered_to_float(*reinterpret_cast<const volatile int32_t*>(d_max_lo + t));
        cur_lo = __shfl_sync(0xffffffffu, cur_lo, 0);
        if (hi_old < cur_lo) return;

#if STRATA_Q4_BP_HIP_DEV_WMMA
        const auto rsrc_ch = vh_make_ro_rsrc(sk_codes_hi + (size_t) tile * (size_t) nb32 * 32u);
        const auto rsrc_cl = vh_make_ro_rsrc(sk_codes_lo + (size_t) tile * (size_t) nb32 * 32u);
        const auto rsrc_sc = vh_make_ro_rsrc(sk_scales + (size_t) tile * (size_t) nb32 * 16u);
        const uint32_t voff_c = static_cast<uint32_t>(lane) * 4u;
        const uint32_t voff_s = static_cast<uint32_t>(r_in_tile);
#else
        const uint32_t* ch_base = sk_codes_hi + (size_t) tile * (size_t) nb32 * 32u + lane;
        const uint32_t* cl_base = sk_codes_lo + (size_t) tile * (size_t) nb32 * 32u + lane;
        const uint8_t* sc_base = sk_scales + (size_t) tile * (size_t) nb32 * 16u + r_in_tile;
#endif
        float acc = 0.0f;
        float err_s2 = 0.0f;
        for (int b = 0; b < nb32; ++b) {
#if STRATA_Q4_BP_HIP_DEV_WMMA
            const uint32_t ub = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(b));
            const uint32_t vh = vh_buf_ld_u32(rsrc_ch, voff_c, ub * 128u);
            const uint32_t vl = vh_buf_ld_u32(rsrc_cl, voff_c, ub * 128u);
            const float sb = ue5m3_to_f32(vh_buf_ld_u8(rsrc_sc, voff_s, ub * 16u));
#else
            const uint32_t vh = vh_nt_u32(ch_base + (size_t) b * 32u);
            const uint32_t vl = vh_nt_u32(cl_base + (size_t) b * 32u);
            const float sb = ue5m3_to_f32(vh_nt_u8(sc_base + (size_t) b * 16u));
#endif
            uint4 xv;
            float dx4, xoff4, xn2;
            if (use_smem) {
                xv = s_xq[b * 2 + half16];
                dx4 = s_dx4[b];
                xoff4 = s_xoff4[b];
                xn2 = s_xn2[b];
            } else {
                const uint32_t* q32 = reinterpret_cast<const uint32_t*>(g_xt[b].qs) + half16 * 4;
                xv = make_uint4(q32[0], q32[1], q32[2], q32[3]);
                dx4 = (2.0f / 15.0f) * __low2float(g_xt[b].ds);
                xoff4 = g_xoff4[b];
                xn2 = g_xn2[b];
            }
            int dh = STRATA_DP4A((int) (vh & 0x03030303u), (int) xv.x, 0);
            dh = STRATA_DP4A((int) ((vh >> 2) & 0x03030303u), (int) xv.y, dh);
            dh = STRATA_DP4A((int) ((vh >> 4) & 0x03030303u), (int) xv.z, dh);
            dh = STRATA_DP4A((int) ((vh >> 6) & 0x03030303u), (int) xv.w, dh);
            int dl = STRATA_DP4A((int) (vl & 0x03030303u), (int) xv.x, 0);
            dl = STRATA_DP4A((int) ((vl >> 2) & 0x03030303u), (int) xv.y, dl);
            dl = STRATA_DP4A((int) ((vl >> 4) & 0x03030303u), (int) xv.z, dl);
            dl = STRATA_DP4A((int) ((vl >> 6) & 0x03030303u), (int) xv.w, dl);
            const float d4 = (float) ((dh << 2) + dl);
            const float off = (half16 == 0) ? -xoff4 : 0.0f;
            acc = fmaf(sb, fmaf(dx4, d4, off), acc);
            if (half16 == 0) err_s2 = fmaf(sb * sb, xn2, err_s2);
        }
        const int row = (tile << 4) + r_in_tile;
        const bool row_valid = (row < n_out);
        const float ap4 = acc + vh_dpp_xor_f(acc, 16);
        float tile_lo = -1e30f;
        float tile_hi = -1e38f;
        float best_ap = -1e38f;
        int32_t best_r = row;
        if (half16 == 0) {
            const float rad4 = kSubGaussTau4 * sqrtf(err_s2) + 2e-3f * fabsf(ap4) + 1e-4f;
            tile_lo = row_valid ? (ap4 - rad4) : -1e30f;
            tile_hi = row_valid ? (ap4 + rad4) : -1e38f;
            best_ap = row_valid ? ap4 : -1e38f;
        }
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            tile_lo = fmaxf(tile_lo, vh_dpp_xor_f(tile_lo, o));
            tile_hi = fmaxf(tile_hi, vh_dpp_xor_f(tile_hi, o));
            const float o_ap = vh_dpp_xor_f(best_ap, o);
            const int32_t o_r = (int32_t) vh_dpp_xor_i((int) best_r, o);
            if (o_ap > best_ap || (o_ap == best_ap && o_r < best_r)) {
                best_ap = o_ap;
                best_r = o_r;
            }
        }
        if (lane == 0) {
            th[tile] = tile_hi;
            if (tile_lo > cur_lo) {
                atomic_max_float(d_max_lo + t, tile_lo);
                cur_lo = tile_lo;
            }
            const unsigned long long cand = pack_val_row(best_ap, best_r);
            if (cand > best_seed) best_seed = cand;
        }
        cur_lo = __shfl_sync(0xffffffffu, cur_lo, 0);
    };

    if (n_surv <= kMaxSurv) {
        for (int idx = warp; idx < n_surv; idx += 4) {
            refine_tile(s_surv[idx]);
        }
    } else {
        for (int chunk = (int) blockIdx.x * 128; chunk < n_tiles; chunk += tile_stride) {
            const int c_end = min(chunk + 128, n_tiles);
            for (int tile = chunk + warp; tile < c_end; tile += 4) {
                refine_tile(tile);
            }
        }
    }
    if (lane == 0 && best_seed != 0ull) {
        if (best_seed > *reinterpret_cast<volatile unsigned long long*>(d_seed_best + t)) {
            atomicMax(d_seed_best + t, best_seed);
        }
    }
}

// Tile-major batched Wave32 INT8 WMMA Stage 1.5 (T >= 2 on gfx11):
// Checks all tc <= 32 tokens per tile in one 32-lane ballot; reads sk_codes_hi + sk_codes_lo + sk_scales
// ONCE (non-temporal) per surviving tile instead of up to 32x per token, and computes exact 4-bit dots
// for up to 16 surviving tokens simultaneously via v_wmma_i32_16x16x16_iu8_w32(unsigned u4, signed i8).
__global__ void __launch_bounds__(128) vhead_stage15_hip_tile_wmma_kernel(
    const uint32_t* __restrict__ sk_codes_hi, const uint32_t* __restrict__ sk_codes_lo,
    const uint8_t* __restrict__ sk_scales, const Q81Block* __restrict__ xq,
    const float* __restrict__ d_x_off_4, const float* __restrict__ d_x_norm2,
    int n_in, int n_out, int n_tiles, int tc,
    int32_t* __restrict__ d_max_lo, float* __restrict__ d_tile_hi,
    unsigned long long* __restrict__ d_seed_best) {
#if STRATA_Q4_BP_HIP_DEV_WMMA
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int nb32 = n_in >> 5;
    const int tile_step = (int) gridDim.x * 4;
    constexpr float kSubGaussTau4 = 0.40f;

    float my_lo = (lane < tc) ? ordered_to_float(*reinterpret_cast<const volatile int32_t*>(d_max_lo + lane)) : 1e30f;

    for (int tile = (int) blockIdx.x * 4 + warp; tile < n_tiles; tile += tile_step) {
        const float th_v = (lane < tc) ? d_tile_hi[(size_t) lane * (size_t) n_tiles + (size_t) tile] : -1e38f;
        uint32_t mask = __ballot_sync(0xffffffffu, lane < tc && th_v >= my_lo);
        if (mask == 0u) continue;
        // Refresh lower bounds from global atomic maxima before paying DRAM code loads.
        if (lane < tc) my_lo = ordered_to_float(*reinterpret_cast<const volatile int32_t*>(d_max_lo + lane));
        mask = __ballot_sync(0xffffffffu, lane < tc && th_v >= my_lo);
        if (mask == 0u) continue;

        const int n_act = __popc(mask);
        const auto rsrc_ch = vh_make_ro_rsrc(sk_codes_hi + (size_t) tile * (size_t) nb32 * 32u);
        const auto rsrc_cl = vh_make_ro_rsrc(sk_codes_lo + (size_t) tile * (size_t) nb32 * 32u);
        const auto rsrc_s4 = vh_make_ro_rsrc(sk_scales + (size_t) tile * (size_t) nb32 * 16u);
        const uint32_t voff_c = static_cast<uint32_t>(lane) * 4u;
        const int hi_sh = hi << 3;
        const int r_base = tile << 4;

        for (int c0 = 0; c0 < n_act; c0 += 16) {
            int my_t = -1;
            const int target_rank = c0 + l16;
            if (target_rank < n_act) {
                uint32_t m = mask;
                for (int k = 0; k < target_rank; ++k) m &= (m - 1u);
                my_t = __ffs((int) m) - 1;
            }
            const Q81Block* xt_p = (my_t >= 0) ? (xq + (size_t) my_t * (size_t) nb32) : nullptr;
            const float* xoff4_p = (my_t >= 0) ? (d_x_off_4 + (size_t) my_t * (size_t) nb32) : nullptr;
            const float* xn2_p = (my_t >= 0) ? (d_x_norm2 + (size_t) my_t * (size_t) nb32) : nullptr;

            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float err_s2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

            __builtin_amdgcn_s_setprio(3);
            uint32_t soff_c = 0u, soff_s = 0u;
            uint32_t vh_cur = vh_buf_ld_u32(rsrc_ch, voff_c, 0u);
            uint32_t vl_cur = vh_buf_ld_u32(rsrc_cl, voff_c, 0u);
            uint4 sc4_cur = vh_buf_ld_u4(rsrc_s4, 0u, 0u);
            for (int b = 0; b < nb32; ++b) {
                uint32_t vh_nxt = 0u, vl_nxt = 0u;
                uint4 sc4_nxt{};
                if (b + 1 < nb32) {
                    soff_c += 128u;
                    soff_s += 16u;
                    vh_nxt = vh_buf_ld_u32(rsrc_ch, voff_c, soff_c);
                    vl_nxt = vh_buf_ld_u32(rsrc_cl, voff_c, soff_c);
                    sc4_nxt = vh_buf_ld_u4(rsrc_s4, 0u, soff_s);
                }
                const uint32_t vh_o = (uint32_t) vh_dpp_xor_i((int) vh_cur, 16);
                const uint32_t vl_o = (uint32_t) vh_dpp_xor_i((int) vl_cur, 16);
                const uint32_t vh_lo = (hi == 0) ? vh_cur : vh_o;
                const uint32_t vh_hi = (hi == 1) ? vh_cur : vh_o;
                const uint32_t vl_lo = (hi == 0) ? vl_cur : vl_o;
                const uint32_t vl_hi = (hi == 1) ? vl_cur : vl_o;
                const vh_wmma_i4 a_lo{
                    (int) ((((vh_lo     ) & 0x03030303u) << 2) | ((vl_lo     ) & 0x03030303u)),
                    (int) ((((vh_lo >> 2) & 0x03030303u) << 2) | ((vl_lo >> 2) & 0x03030303u)),
                    (int) ((((vh_lo >> 4) & 0x03030303u) << 2) | ((vl_lo >> 4) & 0x03030303u)),
                    (int) ((((vh_lo >> 6) & 0x03030303u) << 2) | ((vl_lo >> 6) & 0x03030303u))};
                const vh_wmma_i4 a_hi{
                    (int) ((((vh_hi     ) & 0x03030303u) << 2) | ((vl_hi     ) & 0x03030303u)),
                    (int) ((((vh_hi >> 2) & 0x03030303u) << 2) | ((vl_hi >> 2) & 0x03030303u)),
                    (int) ((((vh_hi >> 4) & 0x03030303u) << 2) | ((vl_hi >> 4) & 0x03030303u)),
                    (int) ((((vh_hi >> 6) & 0x03030303u) << 2) | ((vl_hi >> 6) & 0x03030303u))};
                vh_wmma_i4 b_lo{0, 0, 0, 0};
                vh_wmma_i4 b_hi{0, 0, 0, 0};
                float dx4 = 0.0f, xoff4 = 0.0f, xn2 = 0.0f;
                if (my_t >= 0) {
                    const Q81Block& blk = xt_p[b];
                    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(blk.qs);
                    b_lo = vh_wmma_i4{(int) q32[0], (int) q32[1], (int) q32[2], (int) q32[3]};
                    b_hi = vh_wmma_i4{(int) q32[4], (int) q32[5], (int) q32[6], (int) q32[7]};
                    dx4 = (2.0f / 15.0f) * __low2float(blk.ds);
                    xoff4 = xoff4_p[b];
                    xn2 = xn2_p[b];
                }
                vh_wmma_i8 d{0, 0, 0, 0, 0, 0, 0, 0};
                d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a_lo, true, b_lo, d, false);
                d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a_hi, true, b_hi, d, false);
                const uint32_t sc_w[4] = {sc4_cur.x, sc4_cur.y, sc4_cur.z, sc4_cur.w};
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint8_t q = (uint8_t) ((sc_w[i >> 1] >> (((i & 1) << 4) + hi_sh)) & 0xFFu);
                    const float sb_i = ue5m3_to_f32(q);
                    acc[i] = fmaf(sb_i, fmaf(dx4, (float) d[i], -xoff4), acc[i]);
                    err_s2[i] = fmaf(sb_i * sb_i, xn2, err_s2[i]);
                }
                vh_cur = vh_nxt;
                vl_cur = vl_nxt;
                sc4_cur = sc4_nxt;
            }
            __builtin_amdgcn_s_setprio(0);

            if (my_t >= 0) {
                float t_lo = -1e30f;
                float t_hi = -1e38f;
                float b_ap = -1e38f;
                int32_t b_r = r_base + hi;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = r_base + 2 * i + hi;
                    if (r < n_out) {
                        const float ap = acc[i];
                        const float rad = kSubGaussTau4 * sqrtf(err_s2[i]) + 2e-3f * fabsf(ap) + 1e-4f;
                        t_lo = fmaxf(t_lo, ap - rad);
                        t_hi = fmaxf(t_hi, ap + rad);
                        if (ap > b_ap || (ap == b_ap && r < b_r)) {
                            b_ap = ap;
                            b_r = r;
                        }
                    }
                }
                t_lo = fmaxf(t_lo, vh_dpp_xor_f(t_lo, 16));
                t_hi = fmaxf(t_hi, vh_dpp_xor_f(t_hi, 16));
                const float o_ap = vh_dpp_xor_f(b_ap, 16);
                const int32_t o_r = (int32_t) vh_dpp_xor_i((int) b_r, 16);
                if (o_ap > b_ap || (o_ap == b_ap && o_r < b_r)) {
                    b_ap = o_ap;
                    b_r = o_r;
                }
                if (hi == 0) {
                    d_tile_hi[(size_t) my_t * (size_t) n_tiles + (size_t) tile] = t_hi;
                    if (t_lo > ordered_to_float(*reinterpret_cast<volatile int32_t*>(d_max_lo + my_t))) {
                        atomic_max_float(d_max_lo + my_t, t_lo);
                    }
                    const unsigned long long seed_cand = pack_val_row(b_ap, b_r);
                    if (seed_cand > *reinterpret_cast<volatile unsigned long long*>(d_seed_best + my_t)) {
                        atomicMax(d_seed_best + my_t, seed_cand);
                    }
                }
            }
        }
    }
#else
    (void) sk_codes_hi; (void) sk_codes_lo; (void) sk_scales; (void) xq; (void) d_x_off_4; (void) d_x_norm2;
    (void) n_in; (void) n_out; (void) n_tiles; (void) tc; (void) d_max_lo; (void) d_tile_hi; (void) d_seed_best;
#endif
}

#endif  // __HIPCC__ || STRATA_USE_HIP

// ---- Exact dot helpers for Seed & Stage 2 (bit-exact with native_mmvq.cu) ----

__device__ __forceinline__ uint32_t lm_load_u32_b2(const uint8_t* p) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) __ldg(h) | ((uint32_t) __ldg(h + 1) << 16);
}

__device__ __forceinline__ float exact_dot_q8_0_warp(const uint8_t* __restrict__ raw_w, int row,
                                                     const Q81Block* __restrict__ xt, int nb32, int lane) {
    const uint8_t* rsrc = raw_w + (size_t) row * (size_t) nb32 * 34u;
    float sum = 0.0f;
    for (int b = lane; b < nb32; b += 32) {
        const uint8_t* blk = rsrc + (size_t) b * 34u;
        const float dw = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
        const float dx = __low2float(xt[b].ds);
        const int* x4 = reinterpret_cast<const int*>(xt[b].qs);
        int dot = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int wv = (int) lm_load_u32_b2(blk + 2 + j * 4);
            dot = STRATA_DP4A(wv, x4[j], dot);
        }
        sum = fmaf(dw * dx, (float) dot, sum);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    return sum;
}

__device__ __forceinline__ float exact_dot_q6_k_warp(const uint8_t* __restrict__ raw_w, int row,
                                                     const Q81Block* __restrict__ xt, int n_in, int lane) {
    const int nsb = n_in >> 8;
    const uint8_t* rsrc = raw_w + (size_t) row * (size_t) nsb * 210u;
    float sum = 0.0f;
    const int total_items = nsb * 32;
    for (int item = lane; item < total_items; item += 32) {
        const int sb = item >> 5;
        const int iqs = item & 31;
        const uint8_t* blk = rsrc + (size_t) sb * 210u;
        const int half32 = iqs >> 4;
        const int rem16 = iqs & 15;
        const int bq8_offset = 4 * half32 + (rem16 >> 3);
        const int scale_offset = 8 * half32 + (rem16 >> 2);
        const int vh_shift = 2 * (rem16 >> 3);
        const uint32_t vl = lm_load_u32_b2(blk + iqs * 4);
        const uint32_t vh_raw = lm_load_u32_b2(blk + 128 + (8 * half32 + (rem16 & 7)) * 4);
        const uint32_t vh = vh_raw >> vh_shift;
        const int8_t* scales = reinterpret_cast<const int8_t*>(blk + 192) + scale_offset;
        const float d_all = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk + 208))));
        const int u_idx = iqs & 7;
        const Q81Block* xb = xt + sb * 8;
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int sc = (int) __ldg(scales + 4 * i);
            const uint32_t vil = (vl >> (4 * i)) & 0x0F0F0F0Fu;
            const uint32_t vih = ((vh >> (4 * i)) << 4) & 0x30303030u;
            const uint32_t u4 = vil | vih;
            const uint32_t vi = ((u4 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
            const int u = reinterpret_cast<const int*>(xb[bq8_offset + 2 * i].qs)[u_idx];
            const float d8 = __low2float(xb[bq8_offset + 2 * i].ds);
            sumf += d8 * (float) (STRATA_DP4A((int) vi, u, 0) * sc);
        }
        sum += d_all * sumf;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    return sum;
}

template <bool IS_Q5K>
__device__ __forceinline__ float exact_dot_q45_k_warp(const uint8_t* __restrict__ raw_w, int row,
                                                      const Q81Block* __restrict__ xt, int n_in, int lane) {
    const int nb32 = n_in >> 5;
    const int nsb = n_in >> 8;
    constexpr size_t kBlkBytes = IS_Q5K ? 176u : 144u;
    const uint8_t* rsrc = raw_w + (size_t) row * (size_t) nsb * kBlkBytes;
    float sum = 0.0f;
    for (int b = lane; b < nb32; b += 32) {
        const int sb = b >> 3;
        const int sub = b & 7;
        const int pair = sub >> 1;
        const int sh = 4 * (sub & 1);
        const uint8_t* blk = rsrc + (size_t) sb * kBlkBytes;
        const float d_all = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
        const float m_all = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk + 2))));
        uint8_t sc_u, mn_u;
        get_scale_min_k4_u8(sub, blk + 4, sc_u, mn_u);
        const float d_sub = d_all * (float) sc_u;
        const float m_sub = m_all * (float) mn_u;
        const float dx = __low2float(xt[b].ds);
        const int* x4 = reinterpret_cast<const int*>(xt[b].qs);
        const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(blk + (IS_Q5K ? 48 : 16) + 32 * pair);
        const uint32_t* qh32 = reinterpret_cast<const uint32_t*>(blk + 16);
        int dot1 = 0, sumq = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t ql = __ldg(qs32 + j);
            uint32_t wv = (ql >> sh) & 0x0F0F0F0Fu;
            if constexpr (IS_Q5K) {
                const uint32_t h4 = __ldg(qh32 + j);
                wv |= ((h4 >> sub) & 0x01010101u) << 4;
            }
            dot1 = STRATA_DP4A((int) wv, x4[j], dot1);
            sumq = STRATA_DP4A(0x01010101, x4[j], sumq);
        }
        sum = fmaf(d_sub * dx, (float) dot1, fmaf(-m_sub * dx, (float) sumq, sum));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    return sum;
}

template <int TYPE>
__device__ __forceinline__ float exact_dot_dispatch(const uint8_t* __restrict__ raw_w, int row,
                                                    const Q81Block* __restrict__ xt, int n_in, int lane) {
    if constexpr (TYPE == kTypeQ6_K) return exact_dot_q6_k_warp(raw_w, row, xt, n_in, lane);
    else if constexpr (TYPE == kTypeQ4_K) return exact_dot_q45_k_warp<false>(raw_w, row, xt, n_in, lane);
    else if constexpr (TYPE == kTypeQ5_K) return exact_dot_q45_k_warp<true>(raw_w, row, xt, n_in, lane);
    else return exact_dot_q8_0_warp(raw_w, row, xt, n_in >> 5, lane);
}

template <int TYPE, bool CLEAR_SEED = false>
__global__ void __launch_bounds__(32) vhead_eval_seed_kernel(
    const uint8_t* __restrict__ raw_w, const Q81Block* __restrict__ xq, int n_in, int n_out,
    unsigned long long* __restrict__ d_seed_best,
    int32_t* __restrict__ d_max_lo, unsigned long long* __restrict__ d_best) {
    const int t = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    const unsigned long long seed_pk = d_seed_best[t];
    if constexpr (CLEAR_SEED) {
        if (lane == 0) d_seed_best[t] = 0ull;
    }
    if (seed_pk == 0ull) return;
    const int row = (int) (0xFFFFFFFFu - (uint32_t) (seed_pk & 0xFFFFFFFFull));
    if (row < 0 || row >= n_out) return;
    const int nb32 = n_in >> 5;
    const Q81Block* xt = xq + (size_t) t * (size_t) nb32;
    const float val = exact_dot_dispatch<TYPE>(raw_w, row, xt, n_in, lane);
    if (lane == 0 && isfinite(val)) {
        atomic_max_float(d_max_lo + t, val);
        atomicMax(d_best + t, pack_val_row(val, row));
    }
}

template <int TYPE>
__global__ void __launch_bounds__(128) vhead_stage2_tiles_kernel(
    const uint8_t* __restrict__ raw_w, const Q81Block* __restrict__ xq, int n_in, int n_out, int n_tiles,
    int32_t* __restrict__ d_max_lo, const float* __restrict__ d_tile_hi,
    unsigned long long* __restrict__ d_best) {
    constexpr int kSmemBlocks = 256;
    __shared__ Q81Block s_xt[kSmemBlocks];
    const int t = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb32 = n_in >> 5;
    const Q81Block* g_xt = xq + (size_t) t * (size_t) nb32;
    const float* th = d_tile_hi + (size_t) t * (size_t) n_tiles;

#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    // Two-phase Stage 2 on HIP: all 128 threads scan 128 distinct tiles in parallel FIRST and exit
    // immediately if zero tiles survive, skipping the 2.3 KiB s_xt LDS copy on empty CTAs.
    constexpr int kMaxSurv = 256;
    __shared__ int s_surv[kMaxSurv];
    __shared__ int s_surv_cnt;
    if (tid == 0) s_surv_cnt = 0;
    __syncthreads();

    float cur_lo = ordered_to_float(*reinterpret_cast<const volatile int32_t*>(d_max_lo + t));
    const int tile_stride = (int) gridDim.x * 128;
    for (int tile = (int) blockIdx.x * 128 + tid; tile < n_tiles; tile += tile_stride) {
        if (th[tile] >= cur_lo) {
            const int pos = atomicAdd(&s_surv_cnt, 1);
            if (pos < kMaxSurv) s_surv[pos] = tile;
        }
    }
    __syncthreads();
    const int n_surv = s_surv_cnt;
    if (n_surv == 0) return;

    const Q81Block* xt = g_xt;
    if (nb32 <= kSmemBlocks) {
        const uint32_t* src32 = reinterpret_cast<const uint32_t*>(g_xt);
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(s_xt);
        const int n_words = nb32 * (int) (sizeof(Q81Block) / 4u);
        for (int i = tid; i < n_words; i += 128) dst32[i] = src32[i];
        __syncthreads();
        xt = s_xt;
    }

    unsigned long long best = 0ull;
    if (n_surv <= kMaxSurv) {
        for (int idx = 0; idx < n_surv; ++idx) {
            const int tile = s_surv[idx];
            const float hi_t = th[tile];
            if (hi_t < cur_lo) continue;
            if (lane == 0) cur_lo = ordered_to_float(*reinterpret_cast<const volatile int32_t*>(d_max_lo + t));
            cur_lo = __shfl_sync(0xffffffffu, cur_lo, 0);
            if (hi_t < cur_lo) continue;
            const int r0 = tile << 4;
            const int r_end = min(r0 + 16, n_out);
            for (int row = r0 + warp; row < r_end; row += 4) {
                const float val = exact_dot_dispatch<TYPE>(raw_w, row, xt, n_in, lane);
                if (lane == 0 && isfinite(val)) {
                    const unsigned long long cand = pack_val_row(val, row);
                    if (cand > best) best = cand;
                    if (val > cur_lo) {
                        atomic_max_float(d_max_lo + t, val);
                        cur_lo = val;
                    }
                }
            }
            cur_lo = __shfl_sync(0xffffffffu, cur_lo, 0);
        }
    } else {
        for (int tile = (int) blockIdx.x; tile < n_tiles; tile += (int) gridDim.x) {
            const float hi_t = th[tile];
            if (hi_t < cur_lo) continue;
            if (lane == 0) cur_lo = ordered_to_float(*reinterpret_cast<const volatile int32_t*>(d_max_lo + t));
            cur_lo = __shfl_sync(0xffffffffu, cur_lo, 0);
            if (hi_t < cur_lo) continue;
            const int r0 = tile << 4;
            const int r_end = min(r0 + 16, n_out);
            for (int row = r0 + warp; row < r_end; row += 4) {
                const float val = exact_dot_dispatch<TYPE>(raw_w, row, xt, n_in, lane);
                if (lane == 0 && isfinite(val)) {
                    const unsigned long long cand = pack_val_row(val, row);
                    if (cand > best) best = cand;
                    if (val > cur_lo) {
                        atomic_max_float(d_max_lo + t, val);
                        cur_lo = val;
                    }
                }
            }
            cur_lo = __shfl_sync(0xffffffffu, cur_lo, 0);
        }
    }
    if (lane == 0 && best != 0ull) {
        atomicMax(d_best + t, best);
    }
#else
    const Q81Block* xt = g_xt;
    if (nb32 <= kSmemBlocks) {
        const uint32_t* src32 = reinterpret_cast<const uint32_t*>(g_xt);
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(s_xt);
        const int n_words = nb32 * (int) (sizeof(Q81Block) / 4u);
        for (int i = tid; i < n_words; i += 128) dst32[i] = src32[i];
        __syncthreads();
        xt = s_xt;
    }

    float cur_lo = 0.0f;
    if (lane == 0) cur_lo = ordered_to_float(*reinterpret_cast<const volatile int32_t*>(d_max_lo + t));
    cur_lo = __shfl_sync(0xffffffffu, cur_lo, 0);

    unsigned long long best = 0ull;

    // All 4 warps cooperate on each surviving 16-row tile (4 rows/warp instead of 16 rows/warp),
    // dynamically tightening d_max_lo[t] with verified exact logits for lossless mid-scan pruning.
    // Broadcast cur_lo across all 32 lanes of the warp so branch decisions are strictly warp-uniform.
    for (int tile = (int) blockIdx.x; tile < n_tiles; tile += (int) gridDim.x) {
        const float hi_t = th[tile];
        if (hi_t < cur_lo) continue;
        if (lane == 0) cur_lo = ordered_to_float(*reinterpret_cast<const volatile int32_t*>(d_max_lo + t));
        cur_lo = __shfl_sync(0xffffffffu, cur_lo, 0);
        if (hi_t < cur_lo) continue;
        const int r0 = tile << 4;
        const int r_end = min(r0 + 16, n_out);
        for (int row = r0 + warp; row < r_end; row += 4) {
            const float val = exact_dot_dispatch<TYPE>(raw_w, row, xt, n_in, lane);
            if (lane == 0 && isfinite(val)) {
                const unsigned long long cand = pack_val_row(val, row);
                if (cand > best) best = cand;
                if (val > cur_lo) {
                    atomic_max_float(d_max_lo + t, val);
                    cur_lo = val;
                }
            }
        }
        cur_lo = __shfl_sync(0xffffffffu, cur_lo, 0);
    }
    if (lane == 0 && best != 0ull) {
        atomicMax(d_best + t, best);
    }
#endif
}

__global__ void vhead_extract_tokens_kernel(const unsigned long long* __restrict__ d_best, int T,
                                            int32_t* __restrict__ out_tokens) {
    const int t = (int) threadIdx.x;
    if (t < T) {
        const unsigned long long packed = d_best[t];
        out_tokens[t] = (packed != 0ull) ? (int32_t) (0xFFFFFFFFu - (uint32_t) (packed & 0xFFFFFFFFull)) : 0;
    }
}

__global__ void vhead_extract_likeliest_kernel(const unsigned long long* __restrict__ d_best, int T,
                                               Likeliest* __restrict__ out_picks) {
    const int t = (int) threadIdx.x;
    if (t < T) {
        const unsigned long long packed = d_best[t];
        const bool valid =
            (packed != 0ull) && isfinite(ordered_to_float((int32_t) ((uint32_t) (packed >> 32) ^ 0x80000000u)));
        out_picks[t].token = valid ? (int32_t) (0xFFFFFFFFu - (uint32_t) (packed & 0xFFFFFFFFull)) : 0;
        out_picks[t].prob = valid ? 1.0f : 0.0f;
    }
}

bool launch_stages(Q4BitplaneHead* h, const void* x_q8_1, int T, cudaStream_t s) {
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    vhead_prep_hip_sketch_kernel<<<(unsigned) T, 128, 0, s>>>(
        xq, h->n_in, T, h->d_x_off_hi, h->d_x_off_4, h->d_x_norm2, h->d_max_lo, h->d_seed_best, h->d_best);

    const unsigned grid_dp4a = (unsigned) ((h->n_tiles + 7) / 8);
    const unsigned grid_w16 = (unsigned) ((h->n_tiles + 15) / 16);
    const unsigned grid_wmma = (unsigned) ((h->n_tiles + 3) / 4);
    for (int t0 = 0; t0 < T; t0 += 32) {
        const int tc = std::min(32, T - t0);
        const Q81Block* xq_c = xq + (size_t) t0 * (size_t) h->nb32;
        const float* xoff_c = h->d_x_off_hi + (size_t) t0 * (size_t) h->nb32;
        const float* xn2_c = h->d_x_norm2 + (size_t) t0 * (size_t) h->nb32;
        int32_t* maxlo_c = h->d_max_lo + t0;
        float* tilehi_c = h->d_tile_hi + (size_t) t0 * (size_t) h->n_tiles;
        unsigned long long* seed_c = h->d_seed_best + t0;
        if (tc == 1) {
            vhead_stage1_hip_sketch_dp4a_kernel<1><<<grid_dp4a, 256, 0, s>>>(
                h->sk_codes_hi, h->sk_scales, xq_c, xoff_c, xn2_c, h->n_in, h->n_out, 1, maxlo_c, tilehi_c, seed_c);
        } else if (h->has_wmma && tc <= 4) {
            vhead_stage1_hip_sketch_wmma_t_kernel<4, 16, 4, 64><<<grid_w16, 512, 0, s>>>(
                h->sk_codes_hi, h->sk_scales, xq_c, xoff_c, xn2_c, h->n_in, h->n_out, tc, maxlo_c, tilehi_c, seed_c);
        } else if (h->has_wmma && tc <= 8) {
            vhead_stage1_hip_sketch_wmma_t_kernel<8, 16, 8, 64><<<grid_w16, 512, 0, s>>>(
                h->sk_codes_hi, h->sk_scales, xq_c, xoff_c, xn2_c, h->n_in, h->n_out, tc, maxlo_c, tilehi_c, seed_c);
        } else if (h->has_wmma && tc <= 16) {
            vhead_stage1_hip_sketch_wmma_t_kernel<16, 16, 8, 32><<<grid_w16, 512, 0, s>>>(
                h->sk_codes_hi, h->sk_scales, xq_c, xoff_c, xn2_c, h->n_in, h->n_out, tc, maxlo_c, tilehi_c, seed_c);
        } else if (h->has_wmma && tc <= 24) {
            vhead_stage1_hip_sketch_wmma_t2_kernel<24, 16, 8, 16><<<grid_w16, 512, 0, s>>>(
                h->sk_codes_hi, h->sk_scales, xq_c, xoff_c, xn2_c, h->n_in, h->n_out, tc, maxlo_c, tilehi_c, seed_c);
        } else if (h->has_wmma) {
            vhead_stage1_hip_sketch_wmma_t2_kernel<32, 16, 8, 16><<<grid_w16, 512, 0, s>>>(
                h->sk_codes_hi, h->sk_scales, xq_c, xoff_c, xn2_c, h->n_in, h->n_out, tc, maxlo_c, tilehi_c, seed_c);
        } else if (tc <= 4) {
            vhead_stage1_hip_sketch_dp4a_kernel<4><<<grid_dp4a, 256, 0, s>>>(
                h->sk_codes_hi, h->sk_scales, xq_c, xoff_c, xn2_c, h->n_in, h->n_out, tc, maxlo_c, tilehi_c, seed_c);
        } else if (tc <= 8) {
            vhead_stage1_hip_sketch_dp4a_kernel<8><<<grid_dp4a, 256, 0, s>>>(
                h->sk_codes_hi, h->sk_scales, xq_c, xoff_c, xn2_c, h->n_in, h->n_out, tc, maxlo_c, tilehi_c, seed_c);
        } else {
            for (int st = 0; st < tc; st += 4) {
                const int m = std::min(4, tc - st);
                vhead_stage1_hip_sketch_dp4a_kernel<4><<<grid_dp4a, 256, 0, s>>>(
                    h->sk_codes_hi, h->sk_scales, xq_c + (size_t) st * h->nb32,
                    xoff_c + (size_t) st * h->nb32, xn2_c + (size_t) st * h->nb32,
                    h->n_in, h->n_out, m, maxlo_c + st, tilehi_c + (size_t) st * h->n_tiles, seed_c + st);
            }
        }
    }
    (void) grid_wmma;
    (void) grid_w16;
    // Seed #1: evaluate Stage-1 HI-2 argmax exactly to raise d_max_lo[t] before Stage 1.5, then clear d_seed_best.
    if (h->type == kTypeQ6_K) {
        vhead_eval_seed_kernel<kTypeQ6_K, true><<<(unsigned) T, 32, 0, s>>>(
            reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->d_seed_best, h->d_max_lo, h->d_best);
    } else if (h->type == kTypeQ4_K) {
        vhead_eval_seed_kernel<kTypeQ4_K, true><<<(unsigned) T, 32, 0, s>>>(
            reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->d_seed_best, h->d_max_lo, h->d_best);
    } else if (h->type == kTypeQ5_K) {
        vhead_eval_seed_kernel<kTypeQ5_K, true><<<(unsigned) T, 32, 0, s>>>(
            reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->d_seed_best, h->d_max_lo, h->d_best);
    } else {
        vhead_eval_seed_kernel<kTypeQ8_0, true><<<(unsigned) T, 32, 0, s>>>(
            reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->d_seed_best, h->d_max_lo, h->d_best);
    }
    // Stage 1.5: progressive 4-bit refinement on surviving tiles only (5x tighter radius -> kills Stage-2 blowup).
    if (h->has_wmma && T >= 2) {
        for (int t0 = 0; t0 < T; t0 += 32) {
            const int tc = std::min(32, T - t0);
            const unsigned grid_s15 = (unsigned) std::min((h->n_tiles + 3) / 4, 240);
            vhead_stage15_hip_tile_wmma_kernel<<<grid_s15, 128, 0, s>>>(
                h->sk_codes_hi, h->sk_codes_lo, h->sk_scales,
                xq + (size_t) t0 * (size_t) h->nb32,
                h->d_x_off_4 + (size_t) t0 * (size_t) h->nb32,
                h->d_x_norm2 + (size_t) t0 * (size_t) h->nb32,
                h->n_in, h->n_out, h->n_tiles, tc,
                h->d_max_lo + t0,
                h->d_tile_hi + (size_t) t0 * (size_t) h->n_tiles,
                h->d_seed_best + t0);
        }
    } else {
        const unsigned s15_gx = (unsigned) std::max(4, std::min(80, (320 + T - 1) / T));
        vhead_stage15_hip_refine4_kernel<<<dim3(s15_gx, (unsigned) T), 128, 0, s>>>(
            h->sk_codes_hi, h->sk_codes_lo, h->sk_scales, xq, h->d_x_off_4, h->d_x_norm2,
            h->n_in, h->n_out, h->n_tiles, h->d_max_lo, h->d_tile_hi, h->d_seed_best);
    }
#else
    const bool is_q6k = (h->type == kTypeQ6_K);
    const bool has_off = (h->type == kTypeQ4_K || h->type == kTypeQ5_K);

    vhead_prep_kernel<<<(unsigned) T, 128, 0, s>>>(xq, h->n_in, T, h->d_x_norm, h->d_x_norm_sb,
                                                   h->d_x_sum, h->d_max_lo, h->d_seed_best, h->d_best);

    const unsigned grid_s1 = (unsigned) ((h->n_tiles + 3) / 4);
    const int ntiles = T <= 8 ? 1 : 2;

    if (is_q6k) {
        if (ntiles == 1)
            vhead_stage1_tc_kernel<1, 1><<<grid_s1, 128, 0, s>>>(h->hi_tiled, h->d_tiled, nullptr, h->rho_sb, xq,
                                                                 h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                 h->d_max_lo, h->d_tile_hi, h->d_seed_best);
        else
            vhead_stage1_tc_kernel<1, 2><<<grid_s1, 128, 0, s>>>(h->hi_tiled, h->d_tiled, nullptr, h->rho_sb, xq,
                                                                 h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                 h->d_max_lo, h->d_tile_hi, h->d_seed_best);
    } else if (has_off) {
        if (ntiles == 1)
            vhead_stage1_tc_kernel<2, 1><<<grid_s1, 128, 0, s>>>(h->hi_tiled, h->d_tiled, h->m_tiled, h->rho_sb, xq,
                                                                 h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                 h->d_max_lo, h->d_tile_hi, h->d_seed_best);
        else
            vhead_stage1_tc_kernel<2, 2><<<grid_s1, 128, 0, s>>>(h->hi_tiled, h->d_tiled, h->m_tiled, h->rho_sb, xq,
                                                                 h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                 h->d_max_lo, h->d_tile_hi, h->d_seed_best);
    } else {
        if (ntiles == 1)
            vhead_stage1_tc_kernel<0, 1><<<grid_s1, 128, 0, s>>>(h->hi_tiled, h->d_tiled, nullptr, h->rho_sb, xq,
                                                                 h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                 h->d_max_lo, h->d_tile_hi, h->d_seed_best);
        else
            vhead_stage1_tc_kernel<0, 2><<<grid_s1, 128, 0, s>>>(h->hi_tiled, h->d_tiled, nullptr, h->rho_sb, xq,
                                                                 h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                 h->d_max_lo, h->d_tile_hi, h->d_seed_best);
    }
#endif

#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    // Scale Stage-2 CTAs per token inversely with T so total CTAs stay near ~160 (4 per CU on gfx1151)
    // instead of launching 80*64 = 5,120 CTAs at T=64.
    const unsigned s2_gx = (unsigned) std::max(4, std::min(80, (160 + T - 1) / T));
    const dim3 grid_s2(s2_gx, (unsigned) T);
#else
    const dim3 grid_s2(64u, (unsigned) T);
#endif
    if (h->type == kTypeQ6_K) {
        vhead_eval_seed_kernel<kTypeQ6_K><<<(unsigned) T, 32, 0, s>>>(
            reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->d_seed_best, h->d_max_lo, h->d_best);
        vhead_stage2_tiles_kernel<kTypeQ6_K><<<grid_s2, 128, 0, s>>>(
            reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->n_tiles,
            h->d_max_lo, h->d_tile_hi, h->d_best);
    } else if (h->type == kTypeQ4_K) {
        vhead_eval_seed_kernel<kTypeQ4_K><<<(unsigned) T, 32, 0, s>>>(
            reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->d_seed_best, h->d_max_lo, h->d_best);
        vhead_stage2_tiles_kernel<kTypeQ4_K><<<grid_s2, 128, 0, s>>>(
            reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->n_tiles,
            h->d_max_lo, h->d_tile_hi, h->d_best);
    } else if (h->type == kTypeQ5_K) {
        vhead_eval_seed_kernel<kTypeQ5_K><<<(unsigned) T, 32, 0, s>>>(
            reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->d_seed_best, h->d_max_lo, h->d_best);
        vhead_stage2_tiles_kernel<kTypeQ5_K><<<grid_s2, 128, 0, s>>>(
            reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->n_tiles,
            h->d_max_lo, h->d_tile_hi, h->d_best);
    } else {
        vhead_eval_seed_kernel<kTypeQ8_0><<<(unsigned) T, 32, 0, s>>>(
            reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->d_seed_best, h->d_max_lo, h->d_best);
        vhead_stage2_tiles_kernel<kTypeQ8_0><<<grid_s2, 128, 0, s>>>(
            reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->n_tiles,
            h->d_max_lo, h->d_tile_hi, h->d_best);
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace

bool q4_lm_head_sm120_supported() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        (void) cudaGetLastError();
        return false;
    }
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return p.warpSize == 32;
#else
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return major >= 8;
#endif
}

bool q4_lm_head_sm120_enabled() {
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_POLY_LM_HEAD_SM120");
        return v != nullptr && v[0] == '1';
    }();
    return env_on && q4_lm_head_sm120_supported();
}

size_t q4_lm_head_sm120_estimate_bytes(int ggml_type, int n_in, int n_out) {
    if (n_in <= 0 || n_out <= 0 || (n_in & 255) != 0) return 0;
    if (ggml_type != kTypeQ8_0 && ggml_type != kTypeQ4_K && ggml_type != kTypeQ5_K && ggml_type != kTypeQ6_K) return 0;
    const size_t n_tiles = (size_t) ((n_out + 15) >> 4);
    const size_t nb32 = (size_t) (n_in >> 5);
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    const size_t codes_bytes = n_tiles * nb32 * 32u * sizeof(uint32_t);
    const size_t scales_bytes = n_tiles * nb32 * 16u * sizeof(uint8_t);
    const size_t scratch = (size_t) Q4BitplaneHead::kMaxT *
                           (3u * nb32 * sizeof(float) + sizeof(int32_t) + n_tiles * sizeof(float) +
                            2u * sizeof(unsigned long long));
    return 2u * codes_bytes + scales_bytes + scratch;
#else
    const bool has_off = (ggml_type == kTypeQ4_K || ggml_type == kTypeQ5_K);
    const size_t hi_bytes = n_tiles * nb32 * 32u * sizeof(uint2);
    const size_t d_bytes = n_tiles * nb32 * 16u * sizeof(uint16_t);
    const size_t m_bytes = has_off ? d_bytes : 0u;
    const size_t rho_bytes = (size_t) n_out * (size_t) kRhoGroups * sizeof(uint16_t);
    const size_t scratch = (size_t) Q4BitplaneHead::kMaxT *
                           (sizeof(float) + (size_t) kRhoGroups * sizeof(float) + nb32 * sizeof(float) +
                            sizeof(int32_t) + n_tiles * sizeof(float) + 2u * sizeof(unsigned long long));
    return hi_bytes + d_bytes + m_bytes + rho_bytes + scratch;
#endif
}

Q4BitplaneHead* q4_lm_head_sm120_create(int ggml_type, const void* d_weights, int n_in, int n_out) {
    if (!q4_lm_head_sm120_supported() || d_weights == nullptr || n_in <= 0 || n_out <= 0 || (n_in & 255) != 0)
        return nullptr;
    if (ggml_type != kTypeQ8_0 && ggml_type != kTypeQ4_K && ggml_type != kTypeQ5_K && ggml_type != kTypeQ6_K)
        return nullptr;

    auto* h = new Q4BitplaneHead();
    h->type = ggml_type;
    h->n_in = n_in;
    h->n_out = n_out;
    h->n_tiles = (n_out + 15) >> 4;
    h->nb32 = n_in >> 5;
    h->raw_w = d_weights;

#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    {
        int dev = 0;
        cudaDeviceProp p{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
            h->has_wmma = hip_arch_supports_q4_bp_wmma(p.gcnArchName);
        } else {
            (void) cudaGetLastError();
        }
    }
    const size_t codes_bytes = (size_t) h->n_tiles * (size_t) h->nb32 * 32u * sizeof(uint32_t);
    const size_t scales_bytes = (size_t) h->n_tiles * (size_t) h->nb32 * 16u * sizeof(uint8_t);
    const size_t scratch_xoff = (size_t) Q4BitplaneHead::kMaxT * (size_t) h->nb32 * sizeof(float);
    const size_t scratch_xn2 = (size_t) Q4BitplaneHead::kMaxT * (size_t) h->nb32 * sizeof(float);
    const size_t scratch_maxlo = Q4BitplaneHead::kMaxT * sizeof(int32_t);
    const size_t scratch_tilehi = (size_t) Q4BitplaneHead::kMaxT * (size_t) h->n_tiles * sizeof(float);
    const size_t scratch_seed = Q4BitplaneHead::kMaxT * sizeof(unsigned long long);
    const size_t scratch_best = Q4BitplaneHead::kMaxT * sizeof(unsigned long long);

    bool ok = cudaMalloc(&h->sk_codes_hi, codes_bytes) == cudaSuccess &&
              cudaMalloc(&h->sk_codes_lo, codes_bytes) == cudaSuccess &&
              cudaMalloc(&h->sk_scales, scales_bytes) == cudaSuccess &&
              cudaMalloc(&h->d_x_off_hi, scratch_xoff) == cudaSuccess &&
              cudaMalloc(&h->d_x_off_4, scratch_xoff) == cudaSuccess &&
              cudaMalloc(&h->d_x_norm2, scratch_xn2) == cudaSuccess &&
              cudaMalloc(&h->d_max_lo, scratch_maxlo) == cudaSuccess &&
              cudaMalloc(&h->d_tile_hi, scratch_tilehi) == cudaSuccess &&
              cudaMalloc(&h->d_seed_best, scratch_seed) == cudaSuccess &&
              cudaMalloc(&h->d_best, scratch_best) == cudaSuccess;
    if (!ok) {
        (void) cudaGetLastError();
        q4_lm_head_sm120_destroy(h);
        return nullptr;
    }

    h->total_bytes = 2u * codes_bytes + scales_bytes + 2u * scratch_xoff + scratch_xn2 +
                     scratch_maxlo + scratch_tilehi + scratch_seed + scratch_best;

    const int total_items = h->n_tiles * 16 * h->nb32;
    const unsigned grid = (unsigned) ((total_items + 255) / 256);
    if (ggml_type == kTypeQ8_0) {
        pack_hip_sketch_kernel<kTypeQ8_0><<<grid, 256>>>(reinterpret_cast<const uint8_t*>(d_weights),
                                                         h->sk_codes_hi, h->sk_codes_lo, h->sk_scales, n_in, n_out);
    } else if (ggml_type == kTypeQ4_K) {
        pack_hip_sketch_kernel<kTypeQ4_K><<<grid, 256>>>(reinterpret_cast<const uint8_t*>(d_weights),
                                                         h->sk_codes_hi, h->sk_codes_lo, h->sk_scales, n_in, n_out);
    } else if (ggml_type == kTypeQ5_K) {
        pack_hip_sketch_kernel<kTypeQ5_K><<<grid, 256>>>(reinterpret_cast<const uint8_t*>(d_weights),
                                                         h->sk_codes_hi, h->sk_codes_lo, h->sk_scales, n_in, n_out);
    } else {
        pack_hip_sketch_kernel<kTypeQ6_K><<<grid, 256>>>(reinterpret_cast<const uint8_t*>(d_weights),
                                                         h->sk_codes_hi, h->sk_codes_lo, h->sk_scales, n_in, n_out);
    }
#else
    const bool has_off = (ggml_type == kTypeQ4_K || ggml_type == kTypeQ5_K);
    const size_t hi_bytes = (size_t) h->n_tiles * (size_t) h->nb32 * 32u * sizeof(uint2);
    const size_t d_bytes = (size_t) h->n_tiles * (size_t) h->nb32 * 16u * sizeof(uint16_t);
    const size_t m_bytes = has_off ? d_bytes : 0u;
    const size_t rho_bytes = (size_t) n_out * (size_t) kRhoGroups * sizeof(uint16_t);
    const size_t scratch_xnorm = Q4BitplaneHead::kMaxT * sizeof(float);
    const size_t scratch_xnorm_sb = (size_t) Q4BitplaneHead::kMaxT * (size_t) kRhoGroups * sizeof(float);
    const size_t scratch_xsum = (size_t) Q4BitplaneHead::kMaxT * (size_t) h->nb32 * sizeof(float);
    const size_t scratch_maxlo = Q4BitplaneHead::kMaxT * sizeof(int32_t);
    const size_t scratch_tilehi = (size_t) Q4BitplaneHead::kMaxT * (size_t) h->n_tiles * sizeof(float);
    const size_t scratch_seed = Q4BitplaneHead::kMaxT * sizeof(unsigned long long);
    const size_t scratch_best = Q4BitplaneHead::kMaxT * sizeof(unsigned long long);

    bool ok = cudaMalloc(&h->hi_tiled, hi_bytes) == cudaSuccess &&
              cudaMalloc(&h->d_tiled, d_bytes) == cudaSuccess &&
              (!has_off || cudaMalloc(&h->m_tiled, m_bytes) == cudaSuccess) &&
              cudaMalloc(&h->rho_sb, rho_bytes) == cudaSuccess &&
              cudaMalloc(&h->d_x_norm, scratch_xnorm) == cudaSuccess &&
              cudaMalloc(&h->d_x_norm_sb, scratch_xnorm_sb) == cudaSuccess &&
              cudaMalloc(&h->d_x_sum, scratch_xsum) == cudaSuccess &&
              cudaMalloc(&h->d_max_lo, scratch_maxlo) == cudaSuccess &&
              cudaMalloc(&h->d_tile_hi, scratch_tilehi) == cudaSuccess &&
              cudaMalloc(&h->d_seed_best, scratch_seed) == cudaSuccess &&
              cudaMalloc(&h->d_best, scratch_best) == cudaSuccess;
    if (!ok) {
        (void) cudaGetLastError();
        q4_lm_head_sm120_destroy(h);
        return nullptr;
    }

    h->total_bytes = hi_bytes + d_bytes + m_bytes + rho_bytes + scratch_xnorm + scratch_xnorm_sb +
                     scratch_xsum + scratch_maxlo + scratch_tilehi + scratch_seed + scratch_best;

    const unsigned grid = (unsigned) ((h->n_tiles + 7) / 8);
    if (ggml_type == kTypeQ8_0) {
        repack_q8_0_tiled_kernel<<<grid, 256>>>(reinterpret_cast<const uint8_t*>(d_weights),
                                                h->hi_tiled, h->d_tiled, h->rho_sb, n_in, n_out);
    } else if (ggml_type == kTypeQ4_K) {
        repack_q45_k_tiled_kernel<false><<<grid, 256>>>(reinterpret_cast<const uint8_t*>(d_weights),
                                                        h->hi_tiled, h->d_tiled, h->m_tiled, h->rho_sb, n_in, n_out);
    } else if (ggml_type == kTypeQ5_K) {
        repack_q45_k_tiled_kernel<true><<<grid, 256>>>(reinterpret_cast<const uint8_t*>(d_weights),
                                                       h->hi_tiled, h->d_tiled, h->m_tiled, h->rho_sb, n_in, n_out);
    } else {
        repack_q6_k_tiled_kernel<<<grid, 256>>>(reinterpret_cast<const uint8_t*>(d_weights),
                                                h->hi_tiled, h->d_tiled, h->rho_sb, n_in, n_out);
    }
#endif
    if (cudaDeviceSynchronize() != cudaSuccess) {
        (void) cudaGetLastError();
        q4_lm_head_sm120_destroy(h);
        return nullptr;
    }
    return h;
}

void q4_lm_head_sm120_destroy(Q4BitplaneHead* h) {
    if (h == nullptr) return;
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    if (h->sk_codes_hi) (void) cudaFree(h->sk_codes_hi);
    if (h->sk_codes_lo) (void) cudaFree(h->sk_codes_lo);
    if (h->sk_scales) (void) cudaFree(h->sk_scales);
    if (h->d_x_off_hi) (void) cudaFree(h->d_x_off_hi);
    if (h->d_x_off_4) (void) cudaFree(h->d_x_off_4);
    if (h->d_x_norm2) (void) cudaFree(h->d_x_norm2);
#else
    if (h->hi_tiled) (void) cudaFree(h->hi_tiled);
    if (h->d_tiled) (void) cudaFree(h->d_tiled);
    if (h->m_tiled) (void) cudaFree(h->m_tiled);
    if (h->rho_sb) (void) cudaFree(h->rho_sb);
    if (h->d_x_norm) (void) cudaFree(h->d_x_norm);
    if (h->d_x_norm_sb) (void) cudaFree(h->d_x_norm_sb);
    if (h->d_x_sum) (void) cudaFree(h->d_x_sum);
#endif
    if (h->d_max_lo) (void) cudaFree(h->d_max_lo);
    if (h->d_tile_hi) (void) cudaFree(h->d_tile_hi);
    if (h->d_seed_best) (void) cudaFree(h->d_seed_best);
    if (h->d_best) (void) cudaFree(h->d_best);
    delete h;
}

size_t q4_lm_head_sm120_bytes(const Q4BitplaneHead* h) {
    return h ? h->total_bytes : 0;
}

bool q4_lm_head_sm120_argmax(Q4BitplaneHead* h, const void* x_q8_1, int T, int32_t* out_tokens, void* stream) {
    if (h == nullptr || x_q8_1 == nullptr || out_tokens == nullptr || T < 1 || T > Q4BitplaneHead::kMaxT)
        return false;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (!launch_stages(h, x_q8_1, T, s)) return false;
    vhead_extract_tokens_kernel<<<1, 64, 0, s>>>(h->d_best, T, out_tokens);
    return cudaGetLastError() == cudaSuccess;
}

bool q4_lm_head_sm120_pick_likeliest(Q4BitplaneHead* h, const void* x_q8_1, int T, Likeliest* out_picks, void* stream) {
    if (h == nullptr || x_q8_1 == nullptr || out_picks == nullptr || T < 1 || T > Q4BitplaneHead::kMaxT)
        return false;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (!launch_stages(h, x_q8_1, T, s)) return false;
    vhead_extract_likeliest_kernel<<<1, 64, 0, s>>>(h->d_best, T, out_picks);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::poly

#endif
