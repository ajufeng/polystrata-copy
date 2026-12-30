// src/poly/moe_grouped.cu - Poly-owned 2-launch fused MoE grouped kernels (STRATA_POLY_MOE_FUSED=1).
//
// Fuses gate + up + SwiGLU + clamp + Q8_1 quantization into poly_gu_fused_kernel (eliminating the global gate/up
// buffer round-trip and separate swiglu_clamp_q8_rows launch), followed by Mode-8 LDS-staged poly_down_lds_kernel.
// Ported cleanly from upstream Strata (iq_kernels.cu) into engine/src/poly/ with 0-byte diff to upstream core:
//   - Split-bank u32 LDS grid staging + branchless SWAR sign negation (iq2_swar_neg) for IQ2_XXS/XS/S
//   - Staged grid + sign-mask LDS tables for IQ3_XXS/S and staged grid for IQ1_S/M
//   - Full support for IQ4_XS, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0 at n >= 1 on ALL cards (CUDA & wave32 HIP)
//   - 16-warp (NT=512) specialization for Qwen4 2048x512 on sm_89 and sm_120
//   - 16-lane sub-warp down path when n_items == 16 (n_ff == 512 on IQ*/Q2_K/Q3_K/IQ4_XS): 100% active lanes, 0-ULP
#define STRATA_Q81_FASTMATH_DIV 1
#include "moe_grouped.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace strata::poly {
namespace {

using strata::kernels::launch_pdl;
using strata::kernels::pdl_trigger;
using strata::kernels::pdl_wait;

constexpr int kLdsRb = 64;  // rows per CTA in poly_down_lds_kernel
#if defined(__HIPCC__)
constexpr int kLdsNt = 8;   // up to 8 concurrent tokens share 1 weight pass in 64 KiB WGP LDS on gfx1151
#else
constexpr int kLdsNt = 4;   // entries staged in LDS per chunk (keeps register count low for full SM occupancy)
#endif
constexpr int kMaxGroupSlots = kPolyMoeMaxGroupSlots;

constexpr int VDR_Q4_K = 2;
constexpr int VDR_Q5_K = 2;
constexpr int VDR_Q6_K = 1;
constexpr int VDR_Q8_0 = 2;

std::atomic<int> g_nt512_override{-1};
std::atomic<int> g_force_group_override{-1};

inline cudaStream_t cs(void* s) { return static_cast<cudaStream_t>(s); }

void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// PolyMoeGroups is defined in moe_grouped.hpp so router kernels can populate it directly.

// ---- Low-level device helpers (CUDA + wave32 HIP) ----

#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__))
#define MOE_DEV_GFX11_BUF 1
#else
#define MOE_DEV_GFX11_BUF 0
#endif

#if MOE_DEV_GFX11_BUF
using moe_u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
using moe_u32x2_t = uint32_t __attribute__((ext_vector_type(2)));
using MoeRsrc = __amdgpu_buffer_rsrc_t;

// Explicitly wave-uniform GFX11 raw buffer descriptor (readfirstlane prevents LLVM waterfall loops and eliminates all
// generic flat_load / 64-bit v_add_co). On gfx1151, AUX=4 (dlc) bypasses the 32 MiB MALL while retaining 4 MiB GL2
// coalescing across multi-load K-quant blocks (used for all down kernels and MAX_CN<=4 gu kernels); AUX=6 (slc|dlc)
// bypasses BOTH 4 MiB GL2 (protecting re-staged xq in MAX_CN==8 KSTAGE gu) AND 32 MiB MALL while preserving s_clause.
__device__ __forceinline__ __amdgpu_buffer_rsrc_t moe_weight_rsrc(const void* row) {
    const uintptr_t p = reinterpret_cast<uintptr_t>(row);
    const uint64_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(p))));
    const uint64_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(p >> 32))));
    const uint64_t u = lo | (hi << 32);
    return __builtin_amdgcn_make_buffer_rsrc(
        reinterpret_cast<void __attribute__((address_space(1)))*>(u),
        0, 0xfffffffeu, 0x30004000u);
}

template <int AUX = 2>
__device__ __forceinline__ uint4 moe_buf_b128(__amdgpu_buffer_rsrc_t r, uint32_t off) {
    moe_u32x4_t v = __builtin_amdgcn_raw_buffer_load_b128(r, off, 0, AUX);
    return make_uint4(v[0], v[1], v[2], v[3]);
}
template <int AUX = 2>
__device__ __forceinline__ uint2 moe_buf_b64(__amdgpu_buffer_rsrc_t r, uint32_t off) {
    moe_u32x2_t v = __builtin_amdgcn_raw_buffer_load_b64(r, off, 0, AUX);
    return make_uint2(v[0], v[1]);
}
template <int AUX = 2>
__device__ __forceinline__ uint32_t moe_buf_b32(__amdgpu_buffer_rsrc_t r, uint32_t off) {
    return __builtin_amdgcn_raw_buffer_load_b32(r, off, 0, AUX);
}
template <int AUX = 2>
__device__ __forceinline__ uint16_t moe_buf_b16(__amdgpu_buffer_rsrc_t r, uint32_t off) {
    return __builtin_amdgcn_raw_buffer_load_b16(r, off, 0, AUX);
}
template <int AUX = 2>
__device__ __forceinline__ int8_t moe_buf_i8(__amdgpu_buffer_rsrc_t r, uint32_t off) {
    return static_cast<int8_t>(__builtin_amdgcn_raw_buffer_load_b8(r, off, 0, AUX));
}
#elif defined(__HIPCC__)
using MoeRsrc = int;
#endif

__device__ __forceinline__ int get_int_b2(const void* x, int i32) {
#if defined(__HIPCC__)
    // RDNA2/3/3.5/4 natively loads 2-byte-aligned 32-bit words in one global_load_b32 instruction.
    int v;
    __builtin_memcpy(&v, static_cast<const uint16_t*>(x) + 2 * i32, sizeof(v));
    return v;
#else
    const uint16_t* x16 = static_cast<const uint16_t*>(x);
    int x32 = static_cast<int>(x16[2 * i32 + 0]);
    x32 |= static_cast<int>(x16[2 * i32 + 1]) << 16;
    return x32;
#endif
}

__device__ __forceinline__ int get_int_b4(const void* x, int i32) {
    return static_cast<const int*>(x)[i32];
}

#if defined(__HIPCC__)
typedef uint4 moe_u128a2 __attribute__((aligned(2)));
__device__ __forceinline__ uint4 moe_ld_g128a2(const void* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    return *(const __attribute__((address_space(1))) moe_u128a2*) p;
#else
    uint4 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
#endif
}
__device__ __forceinline__ void k_scale_min_hdr(uint4 hdr, int bq8_offset, half2& dm_out, uint16_t aux[2]) {
    __builtin_memcpy(&dm_out, &hdr.x, sizeof(dm_out));
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = jm ? (hdr.y >> 16) : (hdr.y & 0xFFFFu);
    const uint32_t s2 = jm ? (hdr.z >> 16) : (hdr.z & 0xFFFFu);
    const uint32_t s4 = jm ? (hdr.w >> 16) : (hdr.w & 0xFFFFu);
    const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(j >= 2));
    aux[0] = static_cast<uint16_t>(((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    aux[1] = static_cast<uint16_t>(((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
}
#endif

__device__ __forceinline__ float moe_dpp_xor_f(float v, int offset) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    int bits = __float_as_int(v);
    int res;
    if (offset == 1) res = __builtin_amdgcn_mov_dpp(bits, 0xB1, 0xF, 0xF, false);
    else if (offset == 2) res = __builtin_amdgcn_mov_dpp(bits, 0x4E, 0xF, 0xF, false);
    else if (offset == 4) res = __builtin_amdgcn_update_dpp(bits, bits, 0x164, 0xF, 0xF, false);
    else if (offset == 8) res = __builtin_amdgcn_update_dpp(bits, bits, 0x168, 0xF, 0xF, false);
    else res = __builtin_amdgcn_permlanex16(bits, bits, 0x76543210u, 0xFEDCBA98u, false, false);
    return __int_as_float(res);
#else
    return __shfl_xor_sync(0xffffffffu, v, offset);
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    // Materialize `v` before the reduction so LLVM does not contract a preceding single-term multiply into v_fmac_f32
    // across the first DPP shuffle (keeps 0-ULP parity across MAX_CN specializations and with native_mmvq_ids).
    asm("" : "+v"(v));
    v += moe_dpp_xor_f(v, 16);
    v += moe_dpp_xor_f(v, 8);
    v += moe_dpp_xor_f(v, 4);
    v += moe_dpp_xor_f(v, 2);
    v += moe_dpp_xor_f(v, 1);
    return v;
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
#endif
}

__device__ __forceinline__ int2 get_int_from_table_16(int q4, const int8_t* table) {
#if defined(__HIPCC__)
    const uint32_t* v32 = reinterpret_cast<const uint32_t*>(table);
    const uint32_t q_even = static_cast<uint32_t>(q4);
    const uint32_t q_odd = static_cast<uint32_t>(q4) >> 4;
    const uint32_t el = __builtin_amdgcn_perm(v32[1], v32[0], q_even & 0x07070707u);
    const uint32_t ol = __builtin_amdgcn_perm(v32[1], v32[0], q_odd & 0x07070707u);
    const uint32_t eh = __builtin_amdgcn_perm(v32[3], v32[2], q_even & 0x07070707u);
    const uint32_t oh = __builtin_amdgcn_perm(v32[3], v32[2], q_odd & 0x07070707u);
    return make_int2(
        static_cast<int>(__builtin_amdgcn_perm(eh, el, 0x03020100u | ((q_even & 0x08080808u) >> 1))),
        static_cast<int>(__builtin_amdgcn_perm(oh, ol, 0x03020100u | ((q_odd & 0x08080808u) >> 1))));
#else
    const uint32_t* table32 = reinterpret_cast<const uint32_t*>(table);
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = (0x32103210u | ((static_cast<uint32_t>(q4) & 0x88888888u) >> 1));
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16u * i;
        const uint32_t low = __byte_perm(table32[0], table32[1], static_cast<uint32_t>(q4) >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], static_cast<uint32_t>(q4) >> shift);
        tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
    }
    return make_int2(static_cast<int>(__byte_perm(tmp[0], tmp[1], 0x6420u)),
                     static_cast<int>(__byte_perm(tmp[0], tmp[1], 0x7531u)));
#endif
}

__device__ __forceinline__ int iq2_swar_neg(uint32_t g, uint32_t nib) {
    // All iq2*_grid bytes are in {8, 25, 43} (>= 1), so (g ^ m) + b negates 1-bit masked bytes with no carry.
    const uint32_t b = ((nib & 0x0Fu) * 0x00204081u) & 0x01010101u;
    const uint32_t m = (b << 8) - b;
    return static_cast<int>((g ^ m) + b);
}

__device__ __forceinline__ int nib_mask(uint32_t n) {
    const uint32_t b = ((n & 0x0Fu) * 0x00204081u) & 0x01010101u;
    return static_cast<int>((b << 8) - b);
}

template <int N>
__device__ __forceinline__ void stage_iq2_split(uint32_t* s_buf, const uint64_t* src, int tid, int nthreads) {
    // Split 64-bit codebook entries into grid_lo[0..N-1] and grid_hi[N..2*N-1] for bank-conflict-free LDS.32 lookups.
    const uint2* src2 = reinterpret_cast<const uint2*>(src);
    for (int i = tid; i < N; i += nthreads) {
        const uint2 v = src2[i];
        s_buf[i] = v.x;
        s_buf[N + i] = v.y;
    }
}

__device__ __forceinline__ void stage_iq3xxs_masks(uint32_t* s_buf, int tid, int nthreads) {
    for (int u = tid; u < 128; u += nthreads) {
        const uint32_t s = static_cast<uint32_t>(u) | ((__popc(static_cast<uint32_t>(u)) & 1u) << 7);
        uint32_t ml = 0, mh = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            ml |= ((s >> i) & 1u) * (0xffu << (8 * i));
            mh |= ((s >> (4 + i)) & 1u) * (0xffu << (8 * i));
        }
        s_buf[256 + u] = ml;
        s_buf[384 + u] = mh;
    }
}

#if !defined(__HIPCC__)
__device__ __forceinline__ void k_scale_min(const uint8_t* scales8, int bq8_offset, uint16_t aux[2]) {
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(scales8);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(j >= 2));
    aux[0] = static_cast<uint16_t>(((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    aux[1] = static_cast<uint16_t>(((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
}
#endif

__device__ __forceinline__ int q3_k_scale_at(const uint8_t* __restrict__ scales, int is) {
    const int us = is < 4  ? ((scales[is] & 0xF) | (((scales[is + 8] >> 0) & 3) << 4)) :
                   is < 8  ? ((scales[is] & 0xF) | (((scales[is + 4] >> 2) & 3) << 4)) :
                   is < 12 ? ((scales[is - 8] >> 4) | (((scales[is] >> 4) & 3) << 4)) :
                             ((scales[is - 8] >> 4) | (((scales[is - 4] >> 6) & 3) << 4));
    return us - 32;
}

__device__ __forceinline__ float vec_dot_q4_K_q8_1_impl(const int* __restrict__ v, const int* __restrict__ u,
                                                        const uint8_t* __restrict__ sc, const uint8_t* __restrict__ m,
                                                        const half2& dm4, const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0F0F0F0F;
        const int v1i = (v[1] >> (4 * i)) & 0x0F0F0F0F;
        const int dot1 = STRATA_DP4A(v1i, u[2 * i + 1], STRATA_DP4A(v0i, u[2 * i + 0], 0));
        const int dot2 = STRATA_DP4A(0x01010101, u[2 * i + 1], STRATA_DP4A(0x01010101, u[2 * i + 0], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm4f = __half22float2(dm4);
    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

__device__ __forceinline__ float vec_dot_q5_K_q8_1_impl(const int* __restrict__ vl, const int* __restrict__ vh,
                                                        const int* __restrict__ u, const uint8_t* __restrict__ sc,
                                                        const uint8_t* __restrict__ m, const half2& dm5,
                                                        const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0F0F0F0F;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0F0F0F0F;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = STRATA_DP4A(v0i, u[2 * i + 0], STRATA_DP4A(v1i, u[2 * i + 1], 0));
        const int dot2 = STRATA_DP4A(0x01010101, u[2 * i + 0], STRATA_DP4A(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm5f = __half22float2(dm5);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}

// ---- Format geometry + Split (decode-once, apply-to-NTC) traits ----

template <int TY> struct Fmt;
template <> struct Fmt<8>  { static constexpr int qk = 32,  ipb = QI8_0 / VDR_Q8_0, step = VDR_Q8_0; };
template <> struct Fmt<10> { static constexpr int qk = 256, ipb = 8,                step = 1; };
template <> struct Fmt<11> { static constexpr int qk = 256, ipb = 8,                step = 1; };
template <> struct Fmt<12> { static constexpr int qk = 256, ipb = QI4_K / VDR_Q4_K, step = VDR_Q4_K; };
template <> struct Fmt<13> { static constexpr int qk = 256, ipb = QI5_K / VDR_Q5_K, step = VDR_Q5_K; };
template <> struct Fmt<14> { static constexpr int qk = 256, ipb = QI6_K / VDR_Q6_K, step = VDR_Q6_K; };
template <> struct Fmt<16> { static constexpr int qk = 256, ipb = 8,                step = 2; };
template <> struct Fmt<17> { static constexpr int qk = 256, ipb = 8,                step = 2; };
template <> struct Fmt<18> { static constexpr int qk = 256, ipb = 8,                step = 2; };
template <> struct Fmt<19> { static constexpr int qk = 256, ipb = 8,                step = 1; };
template <> struct Fmt<21> { static constexpr int qk = 256, ipb = 8,                step = 2; };
template <> struct Fmt<22> { static constexpr int qk = 256, ipb = 8,                step = 2; };
template <> struct Fmt<23> { static constexpr int qk = 256, ipb = 8,                step = 4; };
template <> struct Fmt<29> { static constexpr int qk = 256, ipb = 8,                step = 1; };

template <int TY> struct Split;

struct SplitLs2 {
    struct W { int g[8]; int ls0, ls1; float dw; };
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi0 = 0, sumi1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) sumi0 = STRATA_DP4A(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi0);
#pragma unroll
        for (int j = 4; j < 8; ++j) sumi1 = STRATA_DP4A(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi1);
        const int sumi = (sumi0 * r.ls0 + sumi1 * r.ls1 + (sumi0 + sumi1) / 2) / 4;
        const float d = r.dw * __low2float(bq8_1[iqs / 2].ds);
        return d * sumi;
    }
};

template <> struct Split<16> {  // IQ2_XXS: split-bank u32 LDS + SWAR sign negation
    struct W { int g[8]; int ls; float dw; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid) {
        const block_iq2_xxs* bq2 = static_cast<const block_iq2_xxs*>(vbq) + kbx;
        const int q2 = get_int_b2(bq2->qs, iqs);
        const uint8_t* aux8 = reinterpret_cast<const uint8_t*>(&q2);
        const uint32_t aux32 = static_cast<uint32_t>(get_int_b2(bq2->qs, iqs + 1));
        W r;
#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const uint32_t idx = aux8[k0 / 2];
            const uint32_t v = (aux32 >> (7 * k0 / 2)) & 0x7Fu;
            const uint32_t s = v | ((__popc(v) & 1u) << 7);
            const uint32_t gx = s_grid[idx];
            const uint32_t gy = s_grid[256 + idx];
            r.g[k0 + 0] = iq2_swar_neg(gx, s);
            r.g[k0 + 1] = iq2_swar_neg(gy, s >> 4);
        }
        r.ls = static_cast<int>((aux32 >> 27) | 1u);
        r.dw = __half2float(bq2->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sumi = STRATA_DP4A(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi);
        sumi = sumi * r.ls / 8;
        const float d = r.dw * __low2float(bq8_1[iqs / 2].ds);
        return d * sumi;
    }
};

template <> struct Split<17> : SplitLs2 {  // IQ2_XS: split-bank u32 LDS + SWAR sign negation
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid) {
        const block_iq2_xs* bq2 = static_cast<const block_iq2_xs*>(vbq) + kbx;
        const int2 q2_packed = make_int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
        const uint16_t* q2 = reinterpret_cast<const uint16_t*>(&q2_packed);
        W r;
        r.ls0 = bq2->scales[iqs / 2] & 0x0F;
        r.ls1 = bq2->scales[iqs / 2] >> 4;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t idx = q2[l0 / 2] & 0x1FFu;
            const uint32_t v = (q2[l0 / 2] >> 9) & 0x7Fu;
            const uint32_t s = v | ((__popc(v) & 1u) << 7);
            const uint32_t gx = s_grid[idx];
            const uint32_t gy = s_grid[512 + idx];
            r.g[l0 + 0] = iq2_swar_neg(gx, s);
            r.g[l0 + 1] = iq2_swar_neg(gy, s >> 4);
        }
        r.dw = __half2float(bq2->d);
        return r;
    }
};

template <> struct Split<22> : SplitLs2 {  // IQ2_S: split-bank u32 LDS + SWAR sign negation
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid) {
        const block_iq2_s* bq2 = static_cast<const block_iq2_s*>(vbq) + kbx;
        const int qs_packed = get_int_b2(bq2->qs, iqs / 2);
        const uint8_t* qs = reinterpret_cast<const uint8_t*>(&qs_packed);
        const int qh = bq2->qh[iqs / 2];
        const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
        const uint8_t* signs_packed_8 = reinterpret_cast<const uint8_t*>(&signs_packed_32);
        W r;
        r.ls0 = bq2->scales[iqs / 2] & 0x0F;
        r.ls1 = bq2->scales[iqs / 2] >> 4;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t idx = static_cast<uint32_t>(qs[l0 / 2] | ((qh << (8 - l0)) & 0x300));
            const uint32_t sb = signs_packed_8[l0 / 2];
            const uint32_t gx = s_grid[idx];
            const uint32_t gy = s_grid[1024 + idx];
            r.g[l0 + 0] = iq2_swar_neg(gx, sb);
            r.g[l0 + 1] = iq2_swar_neg(gy, sb >> 4);
        }
        r.dw = __half2float(bq2->d);
        return r;
    }
};

template <> struct Split<18> {  // IQ3_XXS: staged grid + staged sign masks
    struct W { int g[8]; int ls; float dw; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid) {
        const block_iq3_xxs* bq3 = static_cast<const block_iq3_xxs*>(vbq) + kbx;
        const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
        const uint8_t* q3 = reinterpret_cast<const uint8_t*>(&q3_packed);
        const uint32_t aux32 = static_cast<uint32_t>(get_int_b2(bq3->qs, QK_K / 16 + iqs / 2));
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t gx = s_grid[q3[l0 + 0]];
            const uint32_t gy = s_grid[q3[l0 + 1]];
            const uint32_t v = (aux32 >> (7 * l0 / 2)) & 0x7Fu;
            const uint32_t ml = s_grid[256 + v];
            const uint32_t mh = s_grid[384 + v];
            r.g[l0 + 0] = static_cast<int>((gx ^ ml) + (ml & 0x01010101u));
            r.g[l0 + 1] = static_cast<int>((gy ^ mh) + (mh & 0x01010101u));
        }
        r.ls = static_cast<int>(aux32 >> 28);
        r.dw = __half2float(bq3->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sumi = STRATA_DP4A(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi);
        sumi = (r.ls * sumi + sumi / 2) / 2;
        const float d = r.dw * __low2float(bq8_1[iqs / 2].ds);
        return d * sumi;
    }
};

template <> struct Split<21> {  // IQ3_S: staged grid + staged sign masks
    struct W { int g[8]; int ls; float dw; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid) {
        const block_iq3_s* bq3 = static_cast<const block_iq3_s*>(vbq) + kbx;
        const int2 qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
        const uint8_t* qs = reinterpret_cast<const uint8_t*>(&qs_packed);
        const int qh = bq3->qh[iqs / 2];
        const int signs_packed_32 = get_int_b2(bq3->signs, iqs / 2);
        const uint8_t* signs_packed_8 = reinterpret_cast<const uint8_t*>(&signs_packed_32);
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t gx = s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
            const uint32_t gy = s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)];
            const uint32_t ml = s_grid[512 + signs_packed_8[l0 / 2]];
            const uint32_t mh = s_grid[768 + signs_packed_8[l0 / 2]];
            r.g[l0 + 0] = static_cast<int>((gx ^ ml) + (ml & 0x01010101u));
            r.g[l0 + 1] = static_cast<int>((gy ^ mh) + (mh & 0x01010101u));
        }
        r.ls = 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
        r.dw = __half2float(bq3->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sumi = STRATA_DP4A(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi);
        sumi *= r.ls;
        const float d = r.dw * __low2float(bq8_1[iqs / 2].ds);
        return d * sumi;
    }
};

template <> struct Split<19> {  // IQ1_S: staged 2048-word grid (0-ULP match to vec_dot_iq1_s_q8_1)
    struct W { int g[8]; float d1q; float delta; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid) {
        const block_iq1_s* bq1 = static_cast<const block_iq1_s*>(vbq) + kbx;
        const int qs_packed = get_int_b2(bq1->qs, iqs);
        const uint8_t* qs = reinterpret_cast<const uint8_t*>(&qs_packed);
        const int qh = bq1->qh[iqs];
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t grid = s_grid[qs[l0 / 2] | (((qh >> (3 * (l0 / 2))) & 0x07) << 8)];
            r.g[l0 + 0] = static_cast<int>((grid >> 0) & 0x0F0F0F0Fu);
            r.g[l0 + 1] = static_cast<int>((grid >> 4) & 0x0F0F0F0Fu);
        }
        r.d1q = __half2float(bq1->d) * (((qh >> 11) & 0x0E) + 1);
        r.delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f * IQ1S_DELTA / 0x8000);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
            const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
            sumi = STRATA_DP4A(r.g[l0 + 0], u0, sumi);
            sumi = STRATA_DP4A(r.g[l0 + 1], u1, sumi);
        }
        const float2 ds = __half22float2(bq8_1[iqs].ds);
        return r.d1q * (ds.x * sumi + ds.y * r.delta);
    }
};

template <> struct Split<29> {  // IQ1_M: staged 2048-word grid
    struct W { int g[8]; float delta[4]; int sc0, sc1; float dw; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid) {
        const block_iq1_m* bq1 = static_cast<const block_iq1_m*>(vbq) + kbx;
        const int qs_packed = get_int_b4(bq1->qs, iqs);
        const uint8_t* qs = reinterpret_cast<const uint8_t*>(&qs_packed);
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int qhl = bq1->qh[2 * iqs + l0 / 4] >> (4 * ((l0 / 2) % 2));
            const uint32_t grid = s_grid[qs[l0 / 2] | ((qhl & 0x07) << 8)];
            r.g[l0 + 0] = static_cast<int>((grid >> 0) & 0x0F0F0F0Fu);
            r.g[l0 + 1] = static_cast<int>((grid >> 4) & 0x0F0F0F0Fu);
            r.delta[l0 / 2] = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f * IQ1M_DELTA / 0x08);
        }
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(bq1->scales);
        iq1m_scale_t scale;
        scale.u16 = static_cast<uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) |
                                          ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000));
        r.dw = __half2float(scale.f16);
        const int tmp = sc[iqs / 2] >> (6 * (iqs % 2));
        r.sc0 = 2 * ((tmp >> 0) & 0x07) + 1;
        r.sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi[2] = {0, 0};
        float sumf[2] = {0.0f, 0.0f};
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
            const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
            sumi[l0 / 4] = STRATA_DP4A(r.g[l0 + 0], u0, sumi[l0 / 4]);
            sumi[l0 / 4] = STRATA_DP4A(r.g[l0 + 1], u1, sumi[l0 / 4]);
            int sumy = 0;
            sumy = STRATA_DP4A(u0, 0x01010101, sumy);
            sumy = STRATA_DP4A(u1, 0x01010101, sumy);
            sumf[l0 / 4] += r.delta[l0 / 2] * sumy;
        }
        const float d = r.dw * __low2float(bq8_1[iqs].ds);
        return d * ((sumi[0] + sumf[0]) * r.sc0 + (sumi[1] + sumf[1]) * r.sc1);
    }
};

template <> struct Split<23> {  // IQ4_XS
    struct W { int2 v[4]; int ls; float dw; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_iq4_xs* bq4 = static_cast<const block_iq4_xs*>(vbq) + kbx;
        W r;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.v[j] = get_int_from_table_16(get_int_b4(bq4->qs, iqs + j), kvalues_iq4nl);
        r.ls = ((bq4->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs / 2)) & 0x03) << 4);
        r.dw = __half2float(bq4->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u0 = get_int_b4(bq8_1[iqs / 4].qs, j + 0);
            const int u1 = get_int_b4(bq8_1[iqs / 4].qs, j + 4);
            sumi = STRATA_DP4A(r.v[j].x, u0, sumi);
            sumi = STRATA_DP4A(r.v[j].y, u1, sumi);
        }
        sumi *= r.ls - 32;
        const float d = r.dw * __low2float(bq8_1[iqs / 4].ds);
#if defined(__HIPCC__)
        // Prevent FMA contraction of (d * sumi) into s += ... so IQ4_XS matches native_mmvq_ids 0-ULP (CUDA uses __fmul_rn).
        float v = d * static_cast<float>(sumi);
        asm("" : "+v"(v));
        return v;
#else
        return __fmul_rn(d, static_cast<float>(sumi));
#endif
    }
};

template <> struct Split<8> {  // Q8_0
    struct W { int q[VDR_Q8_0]; float d; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q8_0* b = static_cast<const block_q8_0*>(vbq) + kbx;
        W r;
#pragma unroll
        for (int i = 0; i < VDR_Q8_0; ++i) r.q[i] = get_int_b2(b->qs, iqs + i);
        r.d = __half2float(b->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < VDR_Q8_0; ++i) sumi = STRATA_DP4A(r.q[i], get_int_b4(bq8_1->qs, iqs + i), sumi);
        const float d8_1 = __low2float(bq8_1->ds);
        return r.d * d8_1 * static_cast<float>(sumi);
    }
#if MOE_DEV_GFX11_BUF
    template <int AUX = 2>
    __device__ __forceinline__ static W load_buf(MoeRsrc rsrc, uint32_t row_off, int kbx, int iqs) {
        static_assert(VDR_Q8_0 == 2 && offsetof(block_q8_0, d) == 0 && offsetof(block_q8_0, qs) == 2 &&
                      sizeof(block_q8_0) == 34, "block_q8_0 layout");
        const uint32_t blk_off = row_off + static_cast<uint32_t>(__mul24(kbx, 34));
        const uint2 q2 = moe_buf_b64<AUX>(rsrc, blk_off + 2u + 4u * static_cast<uint32_t>(iqs));
        W r;
        r.q[0] = static_cast<int>(q2.x);
        r.q[1] = static_cast<int>(q2.y);
        r.d = __half2float(__ushort_as_half(moe_buf_b16<AUX>(rsrc, blk_off)));
        return r;
    }
#endif
#if defined(__HIPCC__)
    __device__ __forceinline__ static void dot_pair_val(const W& a, const W& b,
                                                        const block_q8_1* __restrict__ bq8_1, int iqs,
                                                        float& v0, float& v1) {
        static_assert(VDR_Q8_0 == 2, "VDR_Q8_0 == 2");
        const int u0 = get_int_b4(bq8_1->qs, iqs + 0);
        const int u1 = get_int_b4(bq8_1->qs, iqs + 1);
        const float d8_1 = __low2float(bq8_1->ds);
        const int sa = STRATA_DP4A(a.q[1], u1, STRATA_DP4A(a.q[0], u0, 0));
        const int sb = STRATA_DP4A(b.q[1], u1, STRATA_DP4A(b.q[0], u0, 0));
        float r0 = a.d * d8_1 * static_cast<float>(sa);
        float r1 = b.d * d8_1 * static_cast<float>(sb);
        asm("" : "+v"(r0));
        asm("" : "+v"(r1));
        v0 = r0;
        v1 = r1;
    }
    __device__ __forceinline__ static void dot_pair(const W& a, const W& b,
                                                    const block_q8_1* __restrict__ bq8_1, int iqs,
                                                    float& s0, float& s1) {
        float v0, v1;
        dot_pair_val(a, b, bq8_1, iqs, v0, v1);
        s0 += v0;
        s1 += v1;
    }
#endif
};

template <> struct Split<10> {  // Q2_K
    struct W { int q[8]; int s0, s1, m0, m1; half2 dm; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q2_K* b = static_cast<const block_q2_K*>(vbq) + kbx;
        const int n = iqs >> 2, j = iqs & 3, shift = 2 * j;
        const uint8_t* q = b->qs + 32 * n;
        W r;
#pragma unroll
        for (int k = 0; k < 8; ++k) r.q[k] = (get_int_b2(q, k) >> shift) & 0x03030303;
        const uint8_t sc0 = b->scales[2 * iqs + 0], sc1 = b->scales[2 * iqs + 1];
        r.s0 = static_cast<int>(sc0 & 0x0F);
        r.m0 = static_cast<int>(sc0 >> 4);
        r.s1 = static_cast<int>(sc1 & 0x0F);
        r.m1 = static_cast<int>(sc1 >> 4);
        r.dm = b->dm;
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int* u = reinterpret_cast<const int*>(bq8_1[iqs].qs);
        int sumi0 = 0, sumu0 = 0, sumi1 = 0, sumu1 = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            sumi0 = STRATA_DP4A(r.q[k], u[k], sumi0);
            sumu0 = STRATA_DP4A(0x01010101, u[k], sumu0);
            sumi1 = STRATA_DP4A(r.q[k + 4], u[k + 4], sumi1);
            sumu1 = STRATA_DP4A(0x01010101, u[k + 4], sumu1);
        }
        const int sumi = sumi0 * r.s0 + sumi1 * r.s1;
        const int sumu = sumu0 * r.m0 + sumu1 * r.m1;
        const float2 dm = __half22float2(r.dm);
        const float d8 = __low2float(bq8_1[iqs].ds);
        return d8 * (dm.x * static_cast<float>(sumi) - dm.y * static_cast<float>(sumu));
    }
};

template <> struct Split<11> {  // Q3_K
    struct W { int w[8]; int s0, s1; float d; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q3_K* b = static_cast<const block_q3_K*>(vbq) + kbx;
        const int n = iqs >> 2, j = iqs & 3, shift = 2 * j;
        const uint8_t* q = b->qs + 32 * n;
        W r;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t ql = (static_cast<uint32_t>(get_int_b2(q, k)) >> shift) & 0x03030303u;
            const uint32_t hm = (static_cast<uint32_t>(get_int_b2(b->hmask, k)) >> iqs) & 0x01010101u;
            r.w[k] = __vsub4(static_cast<int>(ql | (hm << 2)), 0x04040404);
        }
        r.s0 = q3_k_scale_at(b->scales, 2 * iqs + 0);
        r.s1 = q3_k_scale_at(b->scales, 2 * iqs + 1);
        r.d = __half2float(b->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int* u = reinterpret_cast<const int*>(bq8_1[iqs].qs);
        int sumi0 = 0, sumi1 = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            sumi0 = STRATA_DP4A(r.w[k], u[k], sumi0);
            sumi1 = STRATA_DP4A(r.w[k + 4], u[k + 4], sumi1);
        }
        return r.d * __low2float(bq8_1[iqs].ds) * static_cast<float>(sumi0 * r.s0 + sumi1 * r.s1);
    }
};

template <> struct Split<12> {  // Q4_K
    struct W { int v[2]; uint16_t aux[2]; half2 dm; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q4_K* b = static_cast<const block_q4_K*>(vbq) + kbx;
        W r;
        const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
        const uint8_t* q4 = b->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4);
#if defined(__HIPCC__)
        static_assert(offsetof(block_q4_K, dm) == 0 && offsetof(block_q4_K, scales) == 4 &&
                      offsetof(block_q4_K, qs) == 16 && sizeof(block_q4_K) == 144, "block_q4_K layout");
        const uint4 hdr = moe_ld_g128a2(b);
        r.v[0] = get_int_b2(q4, 0);
        r.v[1] = get_int_b2(q4, 4);
        k_scale_min_hdr(hdr, bq8_offset, r.dm, r.aux);
#else
        r.v[0] = get_int_b2(q4, 0);
        r.v[1] = get_int_b2(q4, 4);
        k_scale_min(b->scales, bq8_offset, r.aux);
        r.dm = b->dm;
#endif
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
        int u[2 * QR4_K];
        float d8[QR4_K];
#pragma unroll
        for (int i = 0; i < QR4_K; ++i) {
            const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            u[2 * i + 0] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
        const uint8_t* m = sc + 2;
        return vec_dot_q4_K_q8_1_impl(r.v, u, sc, m, r.dm, d8);
    }
#if MOE_DEV_GFX11_BUF
    template <int AUX = 2>
    __device__ __forceinline__ static W load_buf(MoeRsrc rsrc, uint32_t row_off, int kbx, int iqs) {
        static_assert(offsetof(block_q4_K, dm) == 0 && offsetof(block_q4_K, scales) == 4 &&
                      offsetof(block_q4_K, qs) == 16 && sizeof(block_q4_K) == 144, "block_q4_K layout");
        const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
        const uint32_t blk_off = row_off + static_cast<uint32_t>(__mul24(kbx, 144));
        const uint32_t q4_off = blk_off + 16u + static_cast<uint32_t>(16 * bq8_offset + 4 * ((iqs / 2) % 4));
        const uint4 hdr = moe_buf_b128<AUX>(rsrc, blk_off);
        W r;
        r.v[0] = static_cast<int>(moe_buf_b32<AUX>(rsrc, q4_off));
        r.v[1] = static_cast<int>(moe_buf_b32<AUX>(rsrc, q4_off + 16u));
        k_scale_min_hdr(hdr, bq8_offset, r.dm, r.aux);
        return r;
    }
    template <int AUX = 2>
    __device__ __forceinline__ static W load_raw(MoeRsrc rsrc, uint32_t row_off, int kbx, int iqs) {
        return load_buf<AUX>(rsrc, row_off, kbx, iqs);
    }
    __device__ __forceinline__ static W decode_raw(const W& w, int) { return w; }
#endif
#if defined(__HIPCC__)
    struct U {
        int q0[2], q1[2];
        uint32_t aux32;
        float2 dmf;
    };
    __device__ __forceinline__ static U unpack(const W& r) {
        U u;
        u.q0[0] = r.v[0] & 0x0F0F0F0F;
        u.q1[0] = r.v[1] & 0x0F0F0F0F;
        u.q0[1] = (r.v[0] >> 4) & 0x0F0F0F0F;
        u.q1[1] = (r.v[1] >> 4) & 0x0F0F0F0F;
        u.aux32 = static_cast<uint32_t>(r.aux[0]) | (static_cast<uint32_t>(r.aux[1]) << 16);
        u.dmf = __half22float2(r.dm);
        return u;
    }
    __device__ __forceinline__ static float eval_one(const U& a, int u00, int u01, int u10, int u11,
                                                     float d8_0, float d8_1, int dot2_0, int dot2_1) {
        const int da0 = STRATA_DP4A(a.q1[0], u01, STRATA_DP4A(a.q0[0], u00, 0));
        const int da1 = STRATA_DP4A(a.q1[1], u11, STRATA_DP4A(a.q0[1], u10, 0));
        const int sc0 = static_cast<int>(a.aux32 & 0xFFu);
        const int sc1 = static_cast<int>((a.aux32 >> 8) & 0xFFu);
        const int m0  = static_cast<int>((a.aux32 >> 16) & 0xFFu);
        const int m1  = static_cast<int>(a.aux32 >> 24);
        const float sd = fmaf(d8_1, static_cast<float>(__mul24(da1, sc1)),
                              d8_0 * static_cast<float>(__mul24(da0, sc0)));
        const float sm = fmaf(d8_1, static_cast<float>(__mul24(dot2_1, m1)),
                              d8_0 * static_cast<float>(__mul24(dot2_0, m0)));
        float v = fmaf(a.dmf.x, sd, -(a.dmf.y * sm));
        asm("" : "+v"(v));
        return v;
    }
    __device__ __forceinline__ static void dot_pair_val(const U& a, const U& b,
                                                        const block_q8_1* __restrict__ bq8_1, int iqs,
                                                        float& v0, float& v1) {
        static_assert(QR4_K == 2, "QR4_K == 2");
        const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
        const int q8_off = (iqs / 2) % 4;
        const block_q8_1* b0 = bq8_1 + bq8_offset;
        const block_q8_1* b1 = b0 + 1;
        const float d8_0 = __low2float(b0->ds);
        const float d8_1 = __low2float(b1->ds);
        const int* q8_0 = reinterpret_cast<const int*>(b0->qs) + q8_off;
        const int* q8_1 = reinterpret_cast<const int*>(b1->qs) + q8_off;
        const int u00 = q8_0[0], u01 = q8_0[4];
        const int u10 = q8_1[0], u11 = q8_1[4];
        const int dot2_0 = STRATA_DP4A(0x01010101, u01, STRATA_DP4A(0x01010101, u00, 0));
        const int dot2_1 = STRATA_DP4A(0x01010101, u11, STRATA_DP4A(0x01010101, u10, 0));
        v0 = eval_one(a, u00, u01, u10, u11, d8_0, d8_1, dot2_0, dot2_1);
        v1 = eval_one(b, u00, u01, u10, u11, d8_0, d8_1, dot2_0, dot2_1);
    }
    __device__ __forceinline__ static void dot_pair(const U& a, const U& b,
                                                    const block_q8_1* __restrict__ bq8_1, int iqs,
                                                    float& s0, float& s1) {
        float v0, v1;
        dot_pair_val(a, b, bq8_1, iqs, v0, v1);
        s0 += v0;
        s1 += v1;
    }
    __device__ __forceinline__ static void dot_pair_plane_val(const U& a, const U& b,
                                                              const uint32_t* __restrict__ pl, int lane,
                                                              float& v0, float& v1) {
        const int u00 = static_cast<int>(pl[0 * 32 + lane]);
        const int u01 = static_cast<int>(pl[1 * 32 + lane]);
        const int u10 = static_cast<int>(pl[2 * 32 + lane]);
        const int u11 = static_cast<int>(pl[3 * 32 + lane]);
        const float2 d8 = __half22float2(__builtin_bit_cast(__half2, pl[4 * 32 + lane]));
        const uint32_t d2p = pl[5 * 32 + lane];
        const int dot2_0 = static_cast<int>(static_cast<int16_t>(d2p & 0xFFFFu));
        const int dot2_1 = static_cast<int>(static_cast<int16_t>(d2p >> 16));
        v0 = eval_one(a, u00, u01, u10, u11, d8.x, d8.y, dot2_0, dot2_1);
        v1 = eval_one(b, u00, u01, u10, u11, d8.x, d8.y, dot2_0, dot2_1);
    }
    __device__ __forceinline__ static void dot_pair_plane(const U& a, const U& b,
                                                          const uint32_t* __restrict__ pl, int lane,
                                                          float& s0, float& s1) {
        float v0, v1;
        dot_pair_plane_val(a, b, pl, lane, v0, v1);
        s0 += v0;
        s1 += v1;
    }
    __device__ __forceinline__ static float dot_one_plane_val(const U& a, const uint32_t* __restrict__ pl, int lane) {
        const int u00 = static_cast<int>(pl[0 * 32 + lane]);
        const int u01 = static_cast<int>(pl[1 * 32 + lane]);
        const int u10 = static_cast<int>(pl[2 * 32 + lane]);
        const int u11 = static_cast<int>(pl[3 * 32 + lane]);
        const float2 d8 = __half22float2(__builtin_bit_cast(__half2, pl[4 * 32 + lane]));
        const uint32_t d2p = pl[5 * 32 + lane];
        const int dot2_0 = static_cast<int>(static_cast<int16_t>(d2p & 0xFFFFu));
        const int dot2_1 = static_cast<int>(static_cast<int16_t>(d2p >> 16));
        return eval_one(a, u00, u01, u10, u11, d8.x, d8.y, dot2_0, dot2_1);
    }
    __device__ __forceinline__ static void dot_one_plane(const U& a, const uint32_t* __restrict__ pl, int lane, float& s) {
        s += dot_one_plane_val(a, pl, lane);
    }
#endif
};

template <> struct Split<13> {  // Q5_K
    struct W { int vl[2]; int vh[2]; uint16_t aux[2]; half2 dm; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q5_K* b = static_cast<const block_q5_K*>(vbq) + kbx;
        W r;
        const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
        const uint8_t* ql = b->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4);
        const uint8_t* qh = b->qh + 4 * ((iqs / 2) % 4);
#if defined(__HIPCC__)
        static_assert(offsetof(block_q5_K, dm) == 0 && offsetof(block_q5_K, scales) == 4 &&
                      offsetof(block_q5_K, qh) == 16 && offsetof(block_q5_K, qs) == 48 &&
                      sizeof(block_q5_K) == 176, "block_q5_K layout");
        const uint4 hdr = moe_ld_g128a2(b);
        r.vl[0] = get_int_b2(ql, 0);
        r.vl[1] = get_int_b2(ql, 4);
        r.vh[0] = get_int_b2(qh, 0) >> bq8_offset;
        r.vh[1] = get_int_b2(qh, 4) >> bq8_offset;
        k_scale_min_hdr(hdr, bq8_offset, r.dm, r.aux);
#else
        r.vl[0] = get_int_b2(ql, 0);
        r.vl[1] = get_int_b2(ql, 4);
        r.vh[0] = get_int_b2(qh, 0) >> bq8_offset;
        r.vh[1] = get_int_b2(qh, 4) >> bq8_offset;
        k_scale_min(b->scales, bq8_offset, r.aux);
        r.dm = b->dm;
#endif
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
        int u[2 * QR5_K];
        float d8[QR5_K];
#pragma unroll
        for (int i = 0; i < QR5_K; ++i) {
            const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            u[2 * i + 0] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
        const uint8_t* m = sc + 2;
        return vec_dot_q5_K_q8_1_impl(r.vl, r.vh, u, sc, m, r.dm, d8);
    }
#if MOE_DEV_GFX11_BUF
    template <int AUX = 2>
    __device__ __forceinline__ static W load_buf(MoeRsrc rsrc, uint32_t row_off, int kbx, int iqs) {
        static_assert(offsetof(block_q5_K, dm) == 0 && offsetof(block_q5_K, scales) == 4 &&
                      offsetof(block_q5_K, qh) == 16 && offsetof(block_q5_K, qs) == 48 &&
                      sizeof(block_q5_K) == 176, "block_q5_K layout");
        const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
        const uint32_t blk_off = row_off + static_cast<uint32_t>(__mul24(kbx, 176));
        const uint32_t q_sub = static_cast<uint32_t>(4 * ((iqs / 2) % 4));
        const uint32_t ql_off = blk_off + 48u + static_cast<uint32_t>(16 * bq8_offset) + q_sub;
        const uint32_t qh_off = blk_off + 16u + q_sub;
        const uint4 hdr = moe_buf_b128<AUX>(rsrc, blk_off);
        W r;
        r.vl[0] = static_cast<int>(moe_buf_b32<AUX>(rsrc, ql_off));
        r.vl[1] = static_cast<int>(moe_buf_b32<AUX>(rsrc, ql_off + 16u));
        r.vh[0] = static_cast<int>(moe_buf_b32<AUX>(rsrc, qh_off)) >> bq8_offset;
        r.vh[1] = static_cast<int>(moe_buf_b32<AUX>(rsrc, qh_off + 16u)) >> bq8_offset;
        k_scale_min_hdr(hdr, bq8_offset, r.dm, r.aux);
        return r;
    }
    template <int AUX = 2>
    __device__ __forceinline__ static W load_raw(MoeRsrc rsrc, uint32_t row_off, int kbx, int iqs) {
        return load_buf<AUX>(rsrc, row_off, kbx, iqs);
    }
    __device__ __forceinline__ static W decode_raw(const W& w, int) { return w; }
#endif
#if defined(__HIPCC__)
    struct U {
        int q0[2], q1[2];
        uint32_t aux32;
        float2 dmf;
    };
    __device__ __forceinline__ static U unpack(const W& r) {
        U u;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int vl0i = (r.vl[0] >> (4 * i)) & 0x0F0F0F0F;
            const int vl1i = (r.vl[1] >> (4 * i)) & 0x0F0F0F0F;
            const int vh0i = ((r.vh[0] >> i) << 4) & 0x10101010;
            const int vh1i = ((r.vh[1] >> i) << 4) & 0x10101010;
            u.q0[i] = vl0i | vh0i;
            u.q1[i] = vl1i | vh1i;
        }
        u.aux32 = static_cast<uint32_t>(r.aux[0]) | (static_cast<uint32_t>(r.aux[1]) << 16);
        u.dmf = __half22float2(r.dm);
        return u;
    }
    __device__ __forceinline__ static float eval_one(const U& a, int u00, int u01, int u10, int u11,
                                                     float d8_0, float d8_1, int dot2_0, int dot2_1) {
        const int da0 = STRATA_DP4A(a.q0[0], u00, STRATA_DP4A(a.q1[0], u01, 0));
        const int da1 = STRATA_DP4A(a.q0[1], u10, STRATA_DP4A(a.q1[1], u11, 0));
        const int sc0 = static_cast<int>(a.aux32 & 0xFFu);
        const int sc1 = static_cast<int>((a.aux32 >> 8) & 0xFFu);
        const int m0  = static_cast<int>((a.aux32 >> 16) & 0xFFu);
        const int m1  = static_cast<int>(a.aux32 >> 24);
        const float sd = fmaf(d8_1, static_cast<float>(__mul24(da1, sc1)),
                              d8_0 * static_cast<float>(__mul24(da0, sc0)));
        const float sm = fmaf(d8_1, static_cast<float>(__mul24(dot2_1, m1)),
                              d8_0 * static_cast<float>(__mul24(dot2_0, m0)));
        float v = fmaf(a.dmf.x, sd, -(a.dmf.y * sm));
        asm("" : "+v"(v));
        return v;
    }
    __device__ __forceinline__ static void dot_pair_val(const U& a, const U& b,
                                                        const block_q8_1* __restrict__ bq8_1, int iqs,
                                                        float& v0, float& v1) {
        static_assert(QR5_K == 2, "QR5_K == 2");
        const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
        const int q8_off = (iqs / 2) % 4;
        const block_q8_1* b0 = bq8_1 + bq8_offset;
        const block_q8_1* b1 = b0 + 1;
        const float d8_0 = __low2float(b0->ds);
        const float d8_1 = __low2float(b1->ds);
        const int* q8_0 = reinterpret_cast<const int*>(b0->qs) + q8_off;
        const int* q8_1 = reinterpret_cast<const int*>(b1->qs) + q8_off;
        const int u00 = q8_0[0], u01 = q8_0[4];
        const int u10 = q8_1[0], u11 = q8_1[4];
        const int dot2_0 = STRATA_DP4A(0x01010101, u00, STRATA_DP4A(0x01010101, u01, 0));
        const int dot2_1 = STRATA_DP4A(0x01010101, u10, STRATA_DP4A(0x01010101, u11, 0));
        v0 = eval_one(a, u00, u01, u10, u11, d8_0, d8_1, dot2_0, dot2_1);
        v1 = eval_one(b, u00, u01, u10, u11, d8_0, d8_1, dot2_0, dot2_1);
    }
    __device__ __forceinline__ static void dot_pair(const U& a, const U& b,
                                                    const block_q8_1* __restrict__ bq8_1, int iqs,
                                                    float& s0, float& s1) {
        float v0, v1;
        dot_pair_val(a, b, bq8_1, iqs, v0, v1);
        s0 += v0;
        s1 += v1;
    }
    __device__ __forceinline__ static void dot_pair_plane_val(const U& a, const U& b,
                                                              const uint32_t* __restrict__ pl, int lane,
                                                              float& v0, float& v1) {
        const int u00 = static_cast<int>(pl[0 * 32 + lane]);
        const int u01 = static_cast<int>(pl[1 * 32 + lane]);
        const int u10 = static_cast<int>(pl[2 * 32 + lane]);
        const int u11 = static_cast<int>(pl[3 * 32 + lane]);
        const float2 d8 = __half22float2(__builtin_bit_cast(__half2, pl[4 * 32 + lane]));
        const uint32_t d2p = pl[5 * 32 + lane];
        const int dot2_0 = static_cast<int>(static_cast<int16_t>(d2p & 0xFFFFu));
        const int dot2_1 = static_cast<int>(static_cast<int16_t>(d2p >> 16));
        v0 = eval_one(a, u00, u01, u10, u11, d8.x, d8.y, dot2_0, dot2_1);
        v1 = eval_one(b, u00, u01, u10, u11, d8.x, d8.y, dot2_0, dot2_1);
    }
    __device__ __forceinline__ static void dot_pair_plane(const U& a, const U& b,
                                                          const uint32_t* __restrict__ pl, int lane,
                                                          float& s0, float& s1) {
        float v0, v1;
        dot_pair_plane_val(a, b, pl, lane, v0, v1);
        s0 += v0;
        s1 += v1;
    }
    __device__ __forceinline__ static float dot_one_plane_val(const U& a, const uint32_t* __restrict__ pl, int lane) {
        const int u00 = static_cast<int>(pl[0 * 32 + lane]);
        const int u01 = static_cast<int>(pl[1 * 32 + lane]);
        const int u10 = static_cast<int>(pl[2 * 32 + lane]);
        const int u11 = static_cast<int>(pl[3 * 32 + lane]);
        const float2 d8 = __half22float2(__builtin_bit_cast(__half2, pl[4 * 32 + lane]));
        const uint32_t d2p = pl[5 * 32 + lane];
        const int dot2_0 = static_cast<int>(static_cast<int16_t>(d2p & 0xFFFFu));
        const int dot2_1 = static_cast<int>(static_cast<int16_t>(d2p >> 16));
        return eval_one(a, u00, u01, u10, u11, d8.x, d8.y, dot2_0, dot2_1);
    }
    __device__ __forceinline__ static void dot_one_plane(const U& a, const uint32_t* __restrict__ pl, int lane, float& s) {
        s += dot_one_plane_val(a, pl, lane);
    }
#endif
};

template <> struct Split<14> {  // Q6_K
    struct W { int vi[QR6_K]; int sc[QR6_K]; float d; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q6_K* bq6_K = static_cast<const block_q6_K*>(vbq) + kbx;
        const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
        const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
        const int vl = get_int_b2(bq6_K->ql, iqs);
        const int vh = get_int_b2(bq6_K->qh, (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4)) >> vh_shift;
        const int8_t* scales = bq6_K->scales + scale_offset;
        W r;
#pragma unroll
        for (int i = 0; i < QR6_K; ++i) {
            r.sc[i] = scales[4 * i];
            const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
            const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
#if defined(__HIPCC__)
            const uint32_t u = static_cast<uint32_t>(vil | vih) ^ 0x20202020u;
            const uint32_t m = u & 0x20202020u;
            r.vi[i] = static_cast<int>(u | (m << 1) | (m << 2));
#else
            r.vi[i] = __vsubss4(vil | vih, 0x20202020);
#endif
        }
        r.d = __half2float(bq6_K->d);
        return r;
    }
#if MOE_DEV_GFX11_BUF
    template <int AUX = 2>
    __device__ __forceinline__ static W load_buf(MoeRsrc rsrc, uint32_t row_off, int kbx, int iqs) {
        static_assert(offsetof(block_q6_K, ql) == 0 && offsetof(block_q6_K, qh) == 128 &&
                      offsetof(block_q6_K, scales) == 192 && offsetof(block_q6_K, d) == 208 &&
                      sizeof(block_q6_K) == 210, "block_q6_K layout");
        const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
        const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
        const uint32_t blk_off = row_off + static_cast<uint32_t>(__mul24(kbx, 210));
        const int vl = static_cast<int>(moe_buf_b32<AUX>(rsrc, blk_off + 4u * static_cast<uint32_t>(iqs)));
        const uint32_t qh_i32 = static_cast<uint32_t>((QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4));
        const int vh = static_cast<int>(moe_buf_b32<AUX>(rsrc, blk_off + 128u + 4u * qh_i32)) >> vh_shift;
        W r;
#pragma unroll
        for (int i = 0; i < QR6_K; ++i) {
            r.sc[i] = static_cast<int>(moe_buf_i8<AUX>(rsrc, blk_off + 192u + static_cast<uint32_t>(scale_offset + 4 * i)));
            const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
            const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
            const uint32_t u = static_cast<uint32_t>(vil | vih) ^ 0x20202020u;
            const uint32_t m = u & 0x20202020u;
            r.vi[i] = static_cast<int>(u | (m << 1) | (m << 2));
        }
        r.d = __half2float(__ushort_as_half(moe_buf_b16<AUX>(rsrc, blk_off + 208u)));
        return r;
    }
    template <int AUX = 2>
    __device__ __forceinline__ static W load_raw(MoeRsrc rsrc, uint32_t row_off, int kbx, int iqs) {
        return load_buf<AUX>(rsrc, row_off, kbx, iqs);
    }
    __device__ __forceinline__ static W decode_raw(const W& w, int) { return w; }
#endif
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < QR6_K; ++i) {
            const int u = get_int_b4(bq8_1[bq8_offset + 2 * i].qs, iqs % QI8_1);
            const float d8 = __low2float(bq8_1[bq8_offset + 2 * i].ds);
            sumf += d8 * (STRATA_DP4A(r.vi[i], u, 0) * r.sc[i]);
        }
        return r.d * sumf;
    }
#if defined(__HIPCC__)
    __device__ __forceinline__ static void dot_pair_val(const W& a, const W& b,
                                                        const block_q8_1* __restrict__ bq8_1, int iqs,
                                                        float& v0, float& v1) {
        static_assert(QR6_K == 2, "QR6_K == 2");
        const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
        const int q8_off = iqs % QI8_1;
        const block_q8_1* b0 = bq8_1 + bq8_offset;
        const block_q8_1* b1 = b0 + 2;
        const int u0 = get_int_b4(b0->qs, q8_off);
        const float d8_0 = __low2float(b0->ds);
        const int u1 = get_int_b4(b1->qs, q8_off);
        const float d8_1 = __low2float(b1->ds);
        const float sa = fmaf(d8_1, static_cast<float>(__mul24(STRATA_DP4A(a.vi[1], u1, 0), a.sc[1])),
                              d8_0 * static_cast<float>(__mul24(STRATA_DP4A(a.vi[0], u0, 0), a.sc[0])));
        const float sb = fmaf(d8_1, static_cast<float>(__mul24(STRATA_DP4A(b.vi[1], u1, 0), b.sc[1])),
                              d8_0 * static_cast<float>(__mul24(STRATA_DP4A(b.vi[0], u0, 0), b.sc[0])));
        float r0 = a.d * sa;
        float r1 = b.d * sb;
        asm("" : "+v"(r0));
        asm("" : "+v"(r1));
        v0 = r0;
        v1 = r1;
    }
    __device__ __forceinline__ static void dot_pair(const W& a, const W& b,
                                                    const block_q8_1* __restrict__ bq8_1, int iqs,
                                                    float& s0, float& s1) {
        float v0, v1;
        dot_pair_val(a, b, bq8_1, iqs, v0, v1);
        s0 += v0;
        s1 += v1;
    }
    __device__ __forceinline__ static void dot_pair_plane(const W& a, const W& b,
                                                          const uint32_t* __restrict__ pl, int lane,
                                                          float& s0, float& s1) {
        const int u0 = static_cast<int>(pl[0 * 32 + lane]);
        const int u1 = static_cast<int>(pl[1 * 32 + lane]);
        const float2 d8 = __half22float2(__builtin_bit_cast(__half2, pl[2 * 32 + lane]));
        const float sa = fmaf(d8.y, static_cast<float>(__mul24(STRATA_DP4A(a.vi[1], u1, 0), a.sc[1])),
                              d8.x * static_cast<float>(__mul24(STRATA_DP4A(a.vi[0], u0, 0), a.sc[0])));
        const float sb = fmaf(d8.y, static_cast<float>(__mul24(STRATA_DP4A(b.vi[1], u1, 0), b.sc[1])),
                              d8.x * static_cast<float>(__mul24(STRATA_DP4A(b.vi[0], u0, 0), b.sc[0])));
        float r0 = a.d * sa;
        float r1 = b.d * sb;
        asm("" : "+v"(r0));
        asm("" : "+v"(r1));
        s0 += r0;
        s1 += r1;
    }
#endif
};

#if defined(__HIPCC__)
__device__ __forceinline__ void moe_sched_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_sched_barrier(0);
#endif
}

template <int TY, int AUX = 2>
__device__ __forceinline__ typename Split<TY>::W moe_load(const void* __restrict__ vbq, MoeRsrc rsrc, uint32_t row_off,
                                                          int kbx, int iqs, const uint32_t* __restrict__ sgrid) {
#if MOE_DEV_GFX11_BUF
    if constexpr (TY == 8 || TY == 12 || TY == 13 || TY == 14) {
        (void) vbq; (void) sgrid;
        return Split<TY>::template load_buf<AUX>(rsrc, row_off, kbx, iqs);
    } else
#endif
    {
        (void) rsrc; (void) row_off;
        return Split<TY>::load(vbq, kbx, iqs, sgrid);
    }
}

template <int TY, int AUX = 2>
__device__ __forceinline__ auto moe_load_raw(const void* __restrict__ vbq, MoeRsrc rsrc, uint32_t row_off,
                                             int kbx, int iqs, const uint32_t* __restrict__ sgrid) {
#if MOE_DEV_GFX11_BUF
    if constexpr (TY == 12 || TY == 13 || TY == 14) {
        (void) vbq; (void) sgrid;
        return Split<TY>::template load_raw<AUX>(rsrc, row_off, kbx, iqs);
    } else
#endif
    {
        return moe_load<TY, AUX>(vbq, rsrc, row_off, kbx, iqs, sgrid);
    }
}

template <int TY, typename Raw>
__device__ __forceinline__ auto moe_decode_unpack(const Raw& raw, int iqs) {
#if MOE_DEV_GFX11_BUF
    if constexpr (TY == 12 || TY == 13) {
        return Split<TY>::unpack(Split<TY>::decode_raw(raw, iqs));
    } else if constexpr (TY == 14) {
        return Split<14>::decode_raw(raw, iqs);
    } else
#endif
    {
        (void) iqs;
        if constexpr (TY == 12 || TY == 13) return Split<TY>::unpack(raw);
        else return raw;
    }
}

// Bank-conflict-free 6-plane LDS staging for Q4_K / Q5_K (192 dwords = 768 B per 512-elem K-slice & token):
//   Plane 0..3: x0[0..3], x0[4..7], x1[0..3], x1[4..7]
//   Plane 4:    packed FP16 {d8_0, d8_1}
//   Plane 5:    precomputed packed signed int16 {dot2_0, dot2_1}
template <int FIXED_NSL = 0>
__device__ __forceinline__ void stage_6plane_q45(uint32_t* __restrict__ lds,
                                                 const block_q8_1* __restrict__ xq_base,
                                                 int xb, int slice_base, int n_slices_in,
                                                 int cn, int c0, int n_used,
                                                 const PolyMoeGroups* __restrict__ grp,
                                                 bool is_down, int warp, int lane, int kWarps) {
    const int nsl = (FIXED_NSL > 0) ? FIXED_NSL : n_slices_in;
    const int total = __mul24(cn, nsl);
    const int b0_idx = (lane >> 2) * 2;
    const int q8_off = lane & 3;
    for (int sidx = warp; sidx < total; sidx += kWarps) {
        int j, sl;
        if constexpr (FIXED_NSL == 1) {
            j = sidx; sl = 0;
        } else if constexpr (FIXED_NSL == 2) {
            j = sidx >> 1; sl = sidx & 1;
        } else if constexpr (FIXED_NSL == 4) {
            j = sidx >> 2; sl = sidx & 3;
        } else {
            j = sidx / nsl; sl = sidx - __mul24(j, nsl);
        }
        const int tok = is_down ? (c0 + j)
                                : ((grp != nullptr) ? static_cast<int>(grp->ent_tok[c0 + j]) : ((c0 + j) / n_used));
        const block_q8_1* xq_sl = xq_base + static_cast<uint32_t>(__mul24(tok, xb)) +
                                  static_cast<unsigned>(slice_base + sl) * 16u;
        const block_q8_1* b0 = xq_sl + b0_idx;
        const block_q8_1* b1 = b0 + 1;
        const int* q8_0 = reinterpret_cast<const int*>(b0->qs) + q8_off;
        const int* q8_1 = reinterpret_cast<const int*>(b1->qs) + q8_off;
        const int u00 = q8_0[0];
        const int u01 = q8_0[4];
        const int u10 = q8_1[0];
        const int u11 = q8_1[4];
        uint16_t h0, h1;
        __builtin_memcpy(&h0, &b0->ds, 2);
        __builtin_memcpy(&h1, &b1->ds, 2);
        const uint32_t d_pack = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
        const int dot2_0 = STRATA_DP4A(0x01010101, u01, STRATA_DP4A(0x01010101, u00, 0));
        const int dot2_1 = STRATA_DP4A(0x01010101, u11, STRATA_DP4A(0x01010101, u10, 0));
        const uint32_t d2_pack = static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(dot2_0))) |
                                 (static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(dot2_1))) << 16);
        uint32_t* dst = lds + static_cast<unsigned>(sidx) * 192u;
        dst[0 * 32 + lane] = static_cast<uint32_t>(u00);
        dst[1 * 32 + lane] = static_cast<uint32_t>(u01);
        dst[2 * 32 + lane] = static_cast<uint32_t>(u10);
        dst[3 * 32 + lane] = static_cast<uint32_t>(u11);
        dst[4 * 32 + lane] = d_pack;
        dst[5 * 32 + lane] = d2_pack;
    }
}

// Bank-conflict-free 3-plane LDS staging for Q6_K down (96 dwords = 384 B per 256-elem super-block & token):
//   Plane 0: u0, Plane 1: u1, Plane 2: packed FP16 {d8_0, d8_1}.
template <int FIXED_NB = 0>
__device__ __forceinline__ void stage_3plane_q6(uint32_t* __restrict__ lds,
                                                const block_q8_1* __restrict__ hq_base,
                                                int hb, int nb_in, int cn, int c0,
                                                int warp, int lane, int kWarps) {
    const int nb = (FIXED_NB > 0) ? FIXED_NB : nb_in;
    const int total = __mul24(cn, nb);
    const int b0_idx = 4 * (lane >> 4) + ((lane >> 3) & 1);
    const int q8_off = lane & 7;
    for (int sidx = warp; sidx < total; sidx += kWarps) {
        int j, sb;
        if constexpr (FIXED_NB == 1) {
            j = sidx; sb = 0;
        } else if constexpr (FIXED_NB == 2) {
            j = sidx >> 1; sb = sidx & 1;
        } else {
            j = sidx / nb; sb = sidx - __mul24(j, nb);
        }
        const block_q8_1* xq_sb = hq_base + static_cast<uint32_t>(__mul24(c0 + j, hb)) +
                                  static_cast<unsigned>(sb) * 8u;
        const block_q8_1* b0 = xq_sb + b0_idx;
        const block_q8_1* b1 = b0 + 2;
        const int u0 = get_int_b4(b0->qs, q8_off);
        const int u1 = get_int_b4(b1->qs, q8_off);
        uint16_t h0, h1;
        __builtin_memcpy(&h0, &b0->ds, 2);
        __builtin_memcpy(&h1, &b1->ds, 2);
        const uint32_t d_pack = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
        uint32_t* dst = lds + static_cast<unsigned>(sidx) * 96u;
        dst[0 * 32 + lane] = static_cast<uint32_t>(u0);
        dst[1 * 32 + lane] = static_cast<uint32_t>(u1);
        dst[2 * 32 + lane] = d_pack;
    }
}

template <int TY>
__device__ __forceinline__ auto moe_unpack(const typename Split<TY>::W& r) {
    if constexpr (TY == 12 || TY == 13) return Split<TY>::unpack(r);
    else return r;
}

template <int TY, typename U>
__device__ __forceinline__ void moe_dot_pair(const U& a, const U& b,
                                             const block_q8_1* __restrict__ bq8_1, int iqs,
                                             float& s0, float& s1) {
    if constexpr (TY == 8 || TY == 12 || TY == 13 || TY == 14) {
        Split<TY>::dot_pair(a, b, bq8_1, iqs, s0, s1);
    } else {
        s0 += Split<TY>::apply(a, bq8_1, iqs);
        s1 += Split<TY>::apply(b, bq8_1, iqs);
    }
}

template <int TY, typename U>
__device__ __forceinline__ void moe_dot_pair_val(const U& a, const U& b,
                                                 const block_q8_1* __restrict__ bq8_1, int iqs,
                                                 float& v0, float& v1) {
    if constexpr (TY == 8 || TY == 12 || TY == 13 || TY == 14) {
        Split<TY>::dot_pair_val(a, b, bq8_1, iqs, v0, v1);
    } else {
        v0 = Split<TY>::apply(a, bq8_1, iqs);
        v1 = Split<TY>::apply(b, bq8_1, iqs);
    }
}
#endif

template <int TY>
__host__ __device__ constexpr int grid_words() {
    return (TY == 22 || TY == 19 || TY == 29) ? 2048 :
           (TY == 17 || TY == 21) ? 1024 :
           (TY == 16 || TY == 18) ? 512 : 1;
}

template <int TY, int NT>
__device__ __forceinline__ void stage_grid(uint32_t* sgrid, int tid) {
    if constexpr (TY == 16) {
        stage_iq2_split<256>(sgrid, iq2xxs_grid, tid, NT);
    } else if constexpr (TY == 17) {
        stage_iq2_split<512>(sgrid, iq2xs_grid, tid, NT);
    } else if constexpr (TY == 22) {
        stage_iq2_split<1024>(sgrid, iq2s_grid, tid, NT);
    } else if constexpr (TY == 18) {
        for (int i = tid; i < 256; i += NT) sgrid[i] = iq3xxs_grid[i];
        stage_iq3xxs_masks(sgrid, tid, NT);
    } else if constexpr (TY == 21) {
        for (int i = tid; i < 512; i += NT) sgrid[i] = iq3s_grid[i];
        for (int i = tid; i < 256; i += NT) {
            sgrid[512 + i] = static_cast<uint32_t>(nib_mask(static_cast<uint32_t>(i)));
            sgrid[768 + i] = static_cast<uint32_t>(nib_mask(static_cast<uint32_t>(i) >> 4));
        }
    } else if constexpr (TY == 19 || TY == 29) {
        for (int i = tid; i < 2048; i += NT) sgrid[i] = iq1s_grid_gpu[i];
    }
}

// ---- Kernel 0: GPU expert deduplication into contiguous group slices (n_tok > 1 && rr <= 512) ----

template <int NT>
__global__ void __launch_bounds__(NT)
poly_moe_group_kernel(const int32_t* ids_, int count, int n_used, PolyMoeGroups* out_) {
    pdl_trigger();
    pdl_wait();
    const int32_t* STRATA_PDL_RESTRICT ids = ids_;
    PolyMoeGroups* __restrict__ out = out_;
    constexpr int NW = NT / 32;
    __shared__ int32_t se[NT];
    __shared__ uint32_t s_mask[NW];
    __shared__ uint16_t s_grp[NT];
    __shared__ uint16_t s_cnt[NT];
    __shared__ uint16_t s_base[NT];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    se[tid] = tid < count ? ids[tid] : -1;
    __syncthreads();

    int prev = 0, lead = tid, is_lead = 0;
    const int32_t e = se[tid];
    if (tid < count) {
        for (int k = 0; k < tid; ++k) {
            if (se[k] == e) {
                if (prev == 0) lead = k;
                ++prev;
            }
        }
        if (prev == 0) {
            is_lead = 1;
            lead = tid;
        }
    }
    const uint32_t wm = __ballot_sync(0xffffffffu, is_lead != 0);
    if (lane == 0) s_mask[warp] = wm;
    __syncthreads();

    int ng = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) ng += __popc(s_mask[w]);
    if (tid == 0) out->n_groups = ng;
    if (is_lead) {
        int g = 0;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w < warp) {
                g += __popc(s_mask[w]);
            } else if (w == warp) {
                const uint32_t below = lane == 0 ? 0u : ((1u << lane) - 1u);
                g += __popc(s_mask[w] & below);
            }
        }
        s_grp[tid] = static_cast<uint16_t>(g);
        int cnt = 1;
        for (int k = tid + 1; k < count; ++k) {
            if (se[k] == e) ++cnt;
        }
        out->grp_expert[g] = e;
        s_cnt[g] = static_cast<uint16_t>(cnt);
    }
    __syncthreads();

    if (tid == 0) {
        uint16_t acc = 0;
        for (int g = 0; g < ng; ++g) {
            out->grp_start[g] = acc;
            s_base[g] = acc;
            acc = static_cast<uint16_t>(acc + s_cnt[g]);
        }
        out->grp_start[ng] = acc;
    }
    __syncthreads();

    if (tid < count) {
        const int g = static_cast<int>(s_grp[lead]);
        const int pos = static_cast<int>(s_base[g]) + prev;
        out->ent_slot[pos] = static_cast<uint16_t>(tid);
        out->ent_tok[pos] = static_cast<uint16_t>(tid / n_used);
    }
}

// ---- Kernel 1: Fused Gate + Up + SwiGLU + Clamp + Q8_1 ----
// Grid: (n_ff / 32, n_groups_cap).  Each block handles 32 gate rows and 32 up rows -> 1 Q8_1 block per entry.

template <int TG, int NT = 256, int MAX_CN = kLdsNt, bool KSTAGE = false>
__global__ void __launch_bounds__(NT)
poly_gu_fused_kernel(const void* const* table_, const int32_t* ids_, const PolyMoeGroups* grp_,
                     size_t up_off, size_t gu_row, const block_q8_1* xq_, block_q8_1* hq_,
                     const float* gate_scale_, const float* up_scale_,
                     float limit, int rr, int n_used, int n_embd, int n_ff) {
    pdl_trigger();
    pdl_wait();
    const void* const* STRATA_PDL_RESTRICT table = table_;
    const int32_t* STRATA_PDL_RESTRICT ids = ids_;
    const PolyMoeGroups* STRATA_PDL_RESTRICT grp = grp_;
    const block_q8_1* STRATA_PDL_RESTRICT xq = xq_;
    block_q8_1* __restrict__ hq = hq_;
    const float* STRATA_PDL_RESTRICT gate_scale = gate_scale_;
    const float* STRATA_PDL_RESTRICT up_scale = up_scale_;

    using F = Fmt<TG>;
    constexpr int kWarps = NT / 32;
    constexpr int kPasses = 32 / kWarps;
    __shared__ uint32_t sgrid[grid_words<TG>()];
    __shared__ float res[MAX_CN][64];
    extern __shared__ int sx_raw[];

    const int g = static_cast<int>(blockIdx.y);
    int e0, e1, expert;
    if constexpr (MAX_CN == 1) {
        if (g >= rr) return;
        e0 = g;
        e1 = g + 1;
        expert = ids[g];
    } else if (grp != nullptr) {
        if (g >= grp->n_groups) return;
        e0 = static_cast<int>(grp->grp_start[g]);
        e1 = static_cast<int>(grp->grp_start[g + 1]);
        if (e0 >= e1) return;
        expert = grp->grp_expert[g];
    } else {
        if (g >= rr) return;
        e0 = g;
        e1 = g + 1;
        expert = ids[g];
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    stage_grid<TG, NT>(sgrid, tid);

    const uint8_t* blob = static_cast<const uint8_t*>(table[expert]);
    const float s_gate = gate_scale ? gate_scale[expert] : 1.0f;
    const float s_up = up_scale ? up_scale[expert] : 1.0f;
    const int nb = n_embd / F::qk;
    const int n_items = nb * F::ipb;
    const int xb = n_embd / 32;
    const int hb = n_ff / 32;
#if defined(__HIPCC__)
    const int bx = (static_cast<int>(blockIdx.x) + __mul24(g, 5)) % static_cast<int>(gridDim.x);
#else
    const int bx = static_cast<int>(blockIdx.x);
#endif
    const int r0 = bx * 32;
    const block_q8_1* sx = reinterpret_cast<const block_q8_1*>(sx_raw);
    auto wrow = [&](int i) -> const uint8_t* {
        return blob + (i < 32 ? size_t(0) : up_off) + static_cast<size_t>(r0 + (i & 31)) * gu_row;
    };
#if defined(__HIPCC__)
    constexpr int kBufAux = (MAX_CN <= 4) ? 4 : 6;
    constexpr int kHalfW = kWarps >> 1;
    const int is_up_w = warp >= kHalfW ? 1 : 0;
    const int lw_w = warp - is_up_w * kHalfW;
    const uint32_t gu_row_u32 = static_cast<uint32_t>(gu_row);
#if MOE_DEV_GFX11_BUF
    const MoeRsrc w_rsrc = moe_weight_rsrc(blob + (is_up_w ? up_off : size_t(0)));
#else
    const MoeRsrc w_rsrc = 0;
#endif
    auto wrow_off = [&](int i) -> uint32_t {
        return static_cast<uint32_t>(__mul24(r0 + (i & 31), static_cast<int>(gu_row_u32)));
    };
    uint32_t* sx_pl = reinterpret_cast<uint32_t*>(sx_raw);
#endif

    for (int c0 = e0; c0 < e1; c0 += MAX_CN) {
        const int cn = (MAX_CN == 1) ? 1 : min(MAX_CN, e1 - c0);
#if defined(__HIPCC__)
        if constexpr (KSTAGE && (TG == 12 || TG == 13)) {
            // Bank-conflict-free 6-plane LDS (12.0 KiB sx + 2.0 KiB res = 14.0 KiB total -> 4 CTAs/WGP = 64 waves/WGP at NT=512).
            const int n_slices = n_embd >> 9;
            const int iqs = 2 * (lane & 15);
            const int kbx_lo = lane >> 4;
            if (__mul24(cn, n_slices) <= 16) {
                __syncthreads();
                if (n_slices == 4) {
                    stage_6plane_q45<4>(sx_pl, xq, xb, 0, 4, cn, c0, n_used, grp, false, warp, lane, kWarps);
                } else if (n_slices == 2) {
                    stage_6plane_q45<2>(sx_pl, xq, xb, 0, 2, cn, c0, n_used, grp, false, warp, lane, kWarps);
                } else {
                    stage_6plane_q45<0>(sx_pl, xq, xb, 0, n_slices, cn, c0, n_used, grp, false, warp, lane, kWarps);
                }
                __syncthreads();
                for (int p_i = 0; p_i < kPasses; ++p_i) {
                    const int p = is_up_w ? (p_i ^ (kPasses >> 1)) : p_i;
                    const int i0 = is_up_w * 32 + p * (2 * kHalfW) + lw_w;
                    const int i1 = i0 + kHalfW;
                    const uint8_t* w0 = wrow(i0);
                    const uint8_t* w1 = wrow(i1);
                    const uint32_t ro0 = wrow_off(i0);
                    const uint32_t ro1 = wrow_off(i1);
                    if (cn == 1) {
                        float s0 = 0.0f, s1 = 0.0f;
                        int sl = 0;
                        for (; sl + 1 < n_slices; sl += 2) {
                            const int kbx0 = sl * 2 + kbx_lo;
                            const int kbx1 = (sl + 1) * 2 + kbx_lo;
                            const auto rw0a = moe_load_raw<TG, kBufAux>(w0, w_rsrc, ro0, kbx0, iqs, sgrid);
                            const auto rw1a = moe_load_raw<TG, kBufAux>(w1, w_rsrc, ro1, kbx0, iqs, sgrid);
                            const auto rw0b = moe_load_raw<TG, kBufAux>(w0, w_rsrc, ro0, kbx1, iqs, sgrid);
                            const auto rw1b = moe_load_raw<TG, kBufAux>(w1, w_rsrc, ro1, kbx1, iqs, sgrid);
                            moe_sched_barrier();
                            const uint32_t* pla = sx_pl + static_cast<unsigned>(sl) * 192u;
                            Split<TG>::dot_one_plane(moe_decode_unpack<TG>(rw0a, iqs), pla, lane, s0);
                            moe_sched_barrier();
                            Split<TG>::dot_one_plane(moe_decode_unpack<TG>(rw1a, iqs), pla, lane, s1);
                            moe_sched_barrier();
                            const uint32_t* plb = sx_pl + static_cast<unsigned>(sl + 1) * 192u;
                            Split<TG>::dot_one_plane(moe_decode_unpack<TG>(rw0b, iqs), plb, lane, s0);
                            moe_sched_barrier();
                            Split<TG>::dot_one_plane(moe_decode_unpack<TG>(rw1b, iqs), plb, lane, s1);
                        }
                        for (; sl < n_slices; ++sl) {
                            const int kbx = sl * 2 + kbx_lo;
                            const auto rw0 = moe_load_raw<TG, kBufAux>(w0, w_rsrc, ro0, kbx, iqs, sgrid);
                            const auto rw1 = moe_load_raw<TG, kBufAux>(w1, w_rsrc, ro1, kbx, iqs, sgrid);
                            moe_sched_barrier();
                            const uint32_t* pl = sx_pl + static_cast<unsigned>(sl) * 192u;
                            Split<TG>::dot_one_plane(moe_decode_unpack<TG>(rw0, iqs), pl, lane, s0);
                            moe_sched_barrier();
                            Split<TG>::dot_one_plane(moe_decode_unpack<TG>(rw1, iqs), pl, lane, s1);
                        }
                        const float a = warp_sum(s0);
                        const float b = warp_sum(s1);
                        if (lane == 0) {
                            res[0][i0] = a;
                            res[0][i1] = b;
                        }
                    } else if (cn == 2) {
                        float s0_0 = 0.0f, s0_1 = 0.0f, s1_0 = 0.0f, s1_1 = 0.0f;
                        int sl = 0;
                        for (; sl + 1 < n_slices; sl += 2) {
                            const int kbx0 = sl * 2 + kbx_lo;
                            const int kbx1 = (sl + 1) * 2 + kbx_lo;
                            const auto rw0a = moe_load_raw<TG, kBufAux>(w0, w_rsrc, ro0, kbx0, iqs, sgrid);
                            const auto rw1a = moe_load_raw<TG, kBufAux>(w1, w_rsrc, ro1, kbx0, iqs, sgrid);
                            const auto rw0b = moe_load_raw<TG, kBufAux>(w0, w_rsrc, ro0, kbx1, iqs, sgrid);
                            const auto rw1b = moe_load_raw<TG, kBufAux>(w1, w_rsrc, ro1, kbx1, iqs, sgrid);
                            moe_sched_barrier();
                            const uint32_t* pla0 = sx_pl + static_cast<unsigned>(sl) * 192u;
                            const uint32_t* pla1 = sx_pl + static_cast<unsigned>(n_slices + sl) * 192u;
                            {
                                const auto u0a = moe_decode_unpack<TG>(rw0a, iqs);
                                Split<TG>::dot_one_plane(u0a, pla0, lane, s0_0);
                                Split<TG>::dot_one_plane(u0a, pla1, lane, s0_1);
                            }
                            moe_sched_barrier();
                            {
                                const auto u1a = moe_decode_unpack<TG>(rw1a, iqs);
                                Split<TG>::dot_one_plane(u1a, pla0, lane, s1_0);
                                Split<TG>::dot_one_plane(u1a, pla1, lane, s1_1);
                            }
                            moe_sched_barrier();
                            const uint32_t* plb0 = sx_pl + static_cast<unsigned>(sl + 1) * 192u;
                            const uint32_t* plb1 = sx_pl + static_cast<unsigned>(n_slices + sl + 1) * 192u;
                            {
                                const auto u0b = moe_decode_unpack<TG>(rw0b, iqs);
                                Split<TG>::dot_one_plane(u0b, plb0, lane, s0_0);
                                Split<TG>::dot_one_plane(u0b, plb1, lane, s0_1);
                            }
                            moe_sched_barrier();
                            {
                                const auto u1b = moe_decode_unpack<TG>(rw1b, iqs);
                                Split<TG>::dot_one_plane(u1b, plb0, lane, s1_0);
                                Split<TG>::dot_one_plane(u1b, plb1, lane, s1_1);
                            }
                        }
                        for (; sl < n_slices; ++sl) {
                            const int kbx = sl * 2 + kbx_lo;
                            const auto rw0 = moe_load_raw<TG, kBufAux>(w0, w_rsrc, ro0, kbx, iqs, sgrid);
                            const auto rw1 = moe_load_raw<TG, kBufAux>(w1, w_rsrc, ro1, kbx, iqs, sgrid);
                            moe_sched_barrier();
                            const uint32_t* pl0 = sx_pl + static_cast<unsigned>(sl) * 192u;
                            const uint32_t* pl1 = sx_pl + static_cast<unsigned>(n_slices + sl) * 192u;
                            {
                                const auto u0 = moe_decode_unpack<TG>(rw0, iqs);
                                Split<TG>::dot_one_plane(u0, pl0, lane, s0_0);
                                Split<TG>::dot_one_plane(u0, pl1, lane, s0_1);
                            }
                            moe_sched_barrier();
                            {
                                const auto u1 = moe_decode_unpack<TG>(rw1, iqs);
                                Split<TG>::dot_one_plane(u1, pl0, lane, s1_0);
                                Split<TG>::dot_one_plane(u1, pl1, lane, s1_1);
                            }
                        }
                        const float a0 = warp_sum(s0_0), b0 = warp_sum(s1_0);
                        const float a1 = warp_sum(s0_1), b1 = warp_sum(s1_1);
                        if (lane == 0) {
                            res[0][i0] = a0; res[0][i1] = b0;
                            res[1][i0] = a1; res[1][i1] = b1;
                        }
                    } else {
                        float s0[4], s1[4];
#pragma unroll
                        for (int j = 0; j < 4; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                        for (int sl = 0; sl < n_slices; ++sl) {
                            const int kbx = sl * 2 + kbx_lo;
                            const auto rw0 = moe_load_raw<TG, kBufAux>(w0, w_rsrc, ro0, kbx, iqs, sgrid);
                            const auto rw1 = moe_load_raw<TG, kBufAux>(w1, w_rsrc, ro1, kbx, iqs, sgrid);
                            moe_sched_barrier();
                            {
                                const auto u0 = moe_decode_unpack<TG>(rw0, iqs);
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    if (j >= 2 && j >= cn) break;
                                    const uint32_t* pl = sx_pl + static_cast<unsigned>(__mul24(j, n_slices) + sl) * 192u;
                                    Split<TG>::dot_one_plane(u0, pl, lane, s0[j]);
                                    moe_sched_barrier();
                                }
                            }
                            {
                                const auto u1 = moe_decode_unpack<TG>(rw1, iqs);
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    if (j >= 2 && j >= cn) break;
                                    const uint32_t* pl = sx_pl + static_cast<unsigned>(__mul24(j, n_slices) + sl) * 192u;
                                    Split<TG>::dot_one_plane(u1, pl, lane, s1[j]);
                                    moe_sched_barrier();
                                }
                            }
                        }
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (j >= 2 && j >= cn) break;
                            const float a = warp_sum(s0[j]);
                            const float b = warp_sum(s1[j]);
                            if (lane == 0) {
                                res[j][i0] = a;
                                res[j][i1] = b;
                            }
                        }
                    }
                }
            } else {
                // P = 2 passes per K-half (2 slices = 1024 elems per chunk h), software-pipelined across (pr, sl) with
                // Up-warp pass stagger to break 64 KiB Gate/Up L0/L1 cache-set aliasing.
                const int h_chunks = n_slices >> 1;
                for (int p_base = 0; p_base < kPasses; p_base += 2) {
                    float s0[2][MAX_CN], s1[2][MAX_CN];
#pragma unroll
                    for (int pr = 0; pr < 2; ++pr) {
#pragma unroll
                        for (int j = 0; j < MAX_CN; ++j) {
                            s0[pr][j] = 0.0f;
                            s1[pr][j] = 0.0f;
                        }
                    }
                    for (int h = 0; h < h_chunks; ++h) {
                        __syncthreads();
                        stage_6plane_q45<2>(sx_pl, xq, xb, h * 2, 2, cn, c0, n_used, grp, false, warp, lane, kWarps);
                        __syncthreads();
                        const int pr0 = is_up_w ? 1 : 0;
                        const int pr1 = is_up_w ? 0 : 1;
                        const int p0 = p_base + pr0, p1 = p_base + pr1;
                        const int i0_0 = is_up_w * 32 + p0 * (2 * kHalfW) + lw_w, i1_0 = i0_0 + kHalfW;
                        const int i0_1 = is_up_w * 32 + p1 * (2 * kHalfW) + lw_w, i1_1 = i0_1 + kHalfW;
                        const uint8_t *w0_0 = wrow(i0_0), *w1_0 = wrow(i1_0), *w0_1 = wrow(i0_1), *w1_1 = wrow(i1_1);
                        const uint32_t ro0_0 = wrow_off(i0_0), ro1_0 = wrow_off(i1_0), ro0_1 = wrow_off(i0_1), ro1_1 = wrow_off(i1_1);
                        const int kbx0 = (h * 2 + 0) * 2 + kbx_lo;
                        const int kbx1 = (h * 2 + 1) * 2 + kbx_lo;
                        auto step_u = [&](const auto& u, int pr, int sl, float (&acc)[2][MAX_CN]) {
#pragma unroll
                            for (int j = 0; j < MAX_CN; ++j) {
                                if (j >= cn) break;
                                Split<TG>::dot_one_plane(u, sx_pl + static_cast<unsigned>(j * 2 + sl) * 192u, lane, acc[pr][j]);
                                moe_sched_barrier();
                            }
                        };
                        auto rw0 = moe_load_raw<TG, kBufAux>(w0_0, w_rsrc, ro0_0, kbx0, iqs, sgrid);
                        auto rw1 = moe_load_raw<TG, kBufAux>(w1_0, w_rsrc, ro1_0, kbx0, iqs, sgrid);
                        moe_sched_barrier();
                        step_u(moe_decode_unpack<TG>(rw0, iqs), pr0, 0, s0);
                        rw0 = moe_load_raw<TG, kBufAux>(w0_0, w_rsrc, ro0_0, kbx1, iqs, sgrid);
                        moe_sched_barrier();
                        step_u(moe_decode_unpack<TG>(rw1, iqs), pr0, 0, s1);
                        rw1 = moe_load_raw<TG, kBufAux>(w1_0, w_rsrc, ro1_0, kbx1, iqs, sgrid);
                        moe_sched_barrier();
                        step_u(moe_decode_unpack<TG>(rw0, iqs), pr0, 1, s0);
                        rw0 = moe_load_raw<TG, kBufAux>(w0_1, w_rsrc, ro0_1, kbx0, iqs, sgrid);
                        moe_sched_barrier();
                        step_u(moe_decode_unpack<TG>(rw1, iqs), pr0, 1, s1);
                        rw1 = moe_load_raw<TG, kBufAux>(w1_1, w_rsrc, ro1_1, kbx0, iqs, sgrid);
                        moe_sched_barrier();
                        step_u(moe_decode_unpack<TG>(rw0, iqs), pr1, 0, s0);
                        rw0 = moe_load_raw<TG, kBufAux>(w0_1, w_rsrc, ro0_1, kbx1, iqs, sgrid);
                        moe_sched_barrier();
                        step_u(moe_decode_unpack<TG>(rw1, iqs), pr1, 0, s1);
                        rw1 = moe_load_raw<TG, kBufAux>(w1_1, w_rsrc, ro1_1, kbx1, iqs, sgrid);
                        moe_sched_barrier();
                        step_u(moe_decode_unpack<TG>(rw0, iqs), pr1, 1, s0);
                        step_u(moe_decode_unpack<TG>(rw1, iqs), pr1, 1, s1);
                    }
#pragma unroll
                    for (int pr = 0; pr < 2; ++pr) {
                        const int p = p_base + pr;
                        const int i0 = is_up_w * 32 + p * (2 * kHalfW) + lw_w;
                        const int i1 = i0 + kHalfW;
#pragma unroll
                        for (int j = 0; j < MAX_CN; ++j) {
                            if (j >= cn) break;
                            const float a = warp_sum(s0[pr][j]);
                            const float b = warp_sum(s1[pr][j]);
                            if (lane == 0) {
                                res[j][i0] = a;
                                res[j][i1] = b;
                            }
                        }
                    }
                }
            }
        } else if constexpr (KSTAGE) {
            // K-staged 9.0 KiB sx_raw for Q8_0 / Q6_K at MAX_CN == 8 (11.0 KiB total LDS -> 4 CTAs/CU).
            if (cn <= 4) {
                __syncthreads();
                for (int j = 0; j < cn; ++j) {
                    const int tok = (grp != nullptr) ? static_cast<int>(grp->ent_tok[c0 + j]) : ((c0 + j) / n_used);
                    const int* src = reinterpret_cast<const int*>(xq + __umul24(static_cast<unsigned>(tok), static_cast<unsigned>(xb)));
                    for (int i = tid; i < xb * 9; i += NT) sx_raw[__mul24(j, xb * 9) + i] = src[i];
                }
                __syncthreads();
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
                __builtin_amdgcn_s_setprio(3);
#endif
                for (int p = 0; p < kPasses; ++p) {
                    const int i0 = is_up_w * 32 + p * (2 * kHalfW) + lw_w;
                    const int i1 = i0 + kHalfW;
                    const uint8_t* w0 = wrow(i0);
                    const uint8_t* w1 = wrow(i1);
                    const uint32_t ro0 = wrow_off(i0);
                    const uint32_t ro1 = wrow_off(i1);
                    if (cn == 1) {
                        float s0 = 0.0f, s1 = 0.0f;
                        int k = lane;
                        for (; k + 32 < n_items; k += 64) {
                            const int kbx0 = k / F::ipb, iqs0 = F::step * (k % F::ipb);
                            const int k1 = k + 32;
                            const int kbx1 = k1 / F::ipb, iqs1 = F::step * (k1 % F::ipb);
                            const auto rw0a = moe_load<TG, kBufAux>(w0, w_rsrc, ro0, kbx0, iqs0, sgrid);
                            const auto rw1a = moe_load<TG, kBufAux>(w1, w_rsrc, ro1, kbx0, iqs0, sgrid);
                            const auto rw0b = moe_load<TG, kBufAux>(w0, w_rsrc, ro0, kbx1, iqs1, sgrid);
                            const auto rw1b = moe_load<TG, kBufAux>(w1, w_rsrc, ro1, kbx1, iqs1, sgrid);
                            moe_dot_pair<TG>(rw0a, rw1a, sx + kbx0 * (F::qk / 32), iqs0, s0, s1);
                            moe_dot_pair<TG>(rw0b, rw1b, sx + kbx1 * (F::qk / 32), iqs1, s0, s1);
                        }
                        for (; k < n_items; k += 32) {
                            const int kbx = k / F::ipb;
                            const int iqs = F::step * (k % F::ipb);
                            const auto rw0 = moe_load<TG, kBufAux>(w0, w_rsrc, ro0, kbx, iqs, sgrid);
                            const auto rw1 = moe_load<TG, kBufAux>(w1, w_rsrc, ro1, kbx, iqs, sgrid);
                            moe_dot_pair<TG>(rw0, rw1, sx + kbx * (F::qk / 32), iqs, s0, s1);
                        }
                        const float a = warp_sum(s0);
                        const float b = warp_sum(s1);
                        if (lane == 0) {
                            res[0][i0] = a;
                            res[0][i1] = b;
                        }
                    } else {
                        float s0[4], s1[4];
#pragma unroll
                        for (int j = 0; j < 4; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                        for (int k = lane; k < n_items; k += 32) {
                            const int kbx = k / F::ipb;
                            const int iqs = F::step * (k % F::ipb);
                            const auto rw0 = moe_load<TG, kBufAux>(w0, w_rsrc, ro0, kbx, iqs, sgrid);
                            const auto rw1 = moe_load<TG, kBufAux>(w1, w_rsrc, ro1, kbx, iqs, sgrid);
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                if (j >= 2 && j >= cn) break;
                                const block_q8_1* xk = sx + __umul24(static_cast<unsigned>(j), static_cast<unsigned>(xb)) + kbx * (F::qk / 32);
                                moe_dot_pair<TG>(rw0, rw1, xk, iqs, s0[j], s1[j]);
                                if ((j & 1) == 1) moe_sched_barrier();
                            }
                        }
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (j >= 2 && j >= cn) break;
                            const float a = warp_sum(s0[j]);
                            const float b = warp_sum(s1[j]);
                            if (lane == 0) {
                                res[j][i0] = a;
                                res[j][i1] = b;
                            }
                        }
                    }
                }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
                __builtin_amdgcn_s_setprio(0);
#endif
            } else {
                const int half_xb = xb >> 1;
                const int half_nb = nb >> 1;
                const int half_items = half_nb * F::ipb;
                for (int p = 0; p < kPasses; ++p) {
                    const int i0 = is_up_w * 32 + p * (2 * kHalfW) + lw_w;
                    const int i1 = i0 + kHalfW;
                    const uint8_t* w0 = wrow(i0);
                    const uint8_t* w1 = wrow(i1);
                    const uint32_t ro0 = wrow_off(i0);
                    const uint32_t ro1 = wrow_off(i1);
                    float s0[MAX_CN], s1[MAX_CN];
#pragma unroll
                    for (int j = 0; j < MAX_CN; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                    for (int h = 0; h < 2; ++h) {
                        __syncthreads();
                        const int b_off = h * half_xb;
                        for (int j = 0; j < cn; ++j) {
                            const int tok = (grp != nullptr) ? static_cast<int>(grp->ent_tok[c0 + j]) : ((c0 + j) / n_used);
                            const int* src = reinterpret_cast<const int*>(xq + __umul24(static_cast<unsigned>(tok), static_cast<unsigned>(xb)) + b_off);
                            for (int i = tid; i < half_xb * 9; i += NT) sx_raw[__mul24(j, half_xb * 9) + i] = src[i];
                        }
                        __syncthreads();
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
                        __builtin_amdgcn_s_setprio(3);
#endif
                        for (int k_loc = lane; k_loc < half_items; k_loc += 32) {
                            const int kbx_loc = k_loc / F::ipb;
                            const int kbx = h * half_nb + kbx_loc;
                            const int iqs = F::step * (k_loc % F::ipb);
                            const auto rw0 = moe_load<TG, kBufAux>(w0, w_rsrc, ro0, kbx, iqs, sgrid);
                            const auto rw1 = moe_load<TG, kBufAux>(w1, w_rsrc, ro1, kbx, iqs, sgrid);
#pragma unroll
                            for (int j = 0; j < MAX_CN; ++j) {
                                if (j >= cn) break;
                                const block_q8_1* xk = sx + __umul24(static_cast<unsigned>(j), static_cast<unsigned>(half_xb)) + kbx_loc * (F::qk / 32);
                                moe_dot_pair<TG>(rw0, rw1, xk, iqs, s0[j], s1[j]);
                                moe_sched_barrier();
                            }
                        }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
                        __builtin_amdgcn_s_setprio(0);
#endif
                    }
#pragma unroll
                    for (int j = 0; j < MAX_CN; ++j) {
                        if (j >= cn) break;
                        const float a = warp_sum(s0[j]);
                        const float b = warp_sum(s1[j]);
                        if (lane == 0) {
                            res[j][i0] = a;
                            res[j][i1] = b;
                        }
                    }
                }
            }
        } else if constexpr (TG == 12 || TG == 13) {
            // Non-KSTAGE Q4_K / Q5_K (MAX_CN = 1, 2, 4, or small n_embd at MAX_CN = 8): use 6-plane bank-conflict-free
            // LDS whenever n_embd % 512 == 0 and MAX_CN * (n_embd / 512) <= 16 (covers all C=1..4 & Single-DFlash2!).
            const int n_slices = n_embd >> 9;
            if (((n_embd & 511) == 0) && (__mul24(MAX_CN, n_slices) <= 16)) {
                __syncthreads();
                if (n_slices == 4) {
                    stage_6plane_q45<4>(sx_pl, xq, xb, 0, 4, cn, c0, n_used, grp, false, warp, lane, kWarps);
                } else if (n_slices == 2) {
                    stage_6plane_q45<2>(sx_pl, xq, xb, 0, 2, cn, c0, n_used, grp, false, warp, lane, kWarps);
                } else if (n_slices == 1) {
                    stage_6plane_q45<1>(sx_pl, xq, xb, 0, 1, cn, c0, n_used, grp, false, warp, lane, kWarps);
                } else {
                    stage_6plane_q45<0>(sx_pl, xq, xb, 0, n_slices, cn, c0, n_used, grp, false, warp, lane, kWarps);
                }
                __syncthreads();
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
                __builtin_amdgcn_s_setprio(3);
#endif
                const int iqs = 2 * (lane & 15);
                const int kbx_lo = lane >> 4;
                for (int p_i = 0; p_i < kPasses; ++p_i) {
                    const int p = is_up_w ? (p_i ^ (kPasses >> 1)) : p_i;
                    const int i0 = is_up_w * 32 + p * (2 * kHalfW) + lw_w;
                    const int i1 = i0 + kHalfW;
                    const uint8_t* w0 = wrow(i0);
                    const uint8_t* w1 = wrow(i1);
                    const uint32_t ro0 = wrow_off(i0);
                    const uint32_t ro1 = wrow_off(i1);
                    if (cn == 1) {
                        float s0 = 0.0f, s1 = 0.0f;
                        int sl = 0;
                        for (; sl + 1 < n_slices; sl += 2) {
                            const int kbx0 = sl * 2 + kbx_lo;
                            const int kbx1 = (sl + 1) * 2 + kbx_lo;
                            const auto rw0a = moe_load_raw<TG, kBufAux>(w0, w_rsrc, ro0, kbx0, iqs, sgrid);
                            const auto rw1a = moe_load_raw<TG, kBufAux>(w1, w_rsrc, ro1, kbx0, iqs, sgrid);
                            const auto rw0b = moe_load_raw<TG, kBufAux>(w0, w_rsrc, ro0, kbx1, iqs, sgrid);
                            const auto rw1b = moe_load_raw<TG, kBufAux>(w1, w_rsrc, ro1, kbx1, iqs, sgrid);
                            moe_sched_barrier();
                            const uint32_t* pla = sx_pl + static_cast<unsigned>(sl) * 192u;
                            Split<TG>::dot_one_plane(moe_decode_unpack<TG>(rw0a, iqs), pla, lane, s0);
                            moe_sched_barrier();
                            Split<TG>::dot_one_plane(moe_decode_unpack<TG>(rw1a, iqs), pla, lane, s1);
                            moe_sched_barrier();
                            const uint32_t* plb = sx_pl + static_cast<unsigned>(sl + 1) * 192u;
                            Split<TG>::dot_one_plane(moe_decode_unpack<TG>(rw0b, iqs), plb, lane, s0);
                            moe_sched_barrier();
                            Split<TG>::dot_one_plane(moe_decode_unpack<TG>(rw1b, iqs), plb, lane, s1);
                        }
                        for (; sl < n_slices; ++sl) {
                            const int kbx = sl * 2 + kbx_lo;
                            const auto rw0 = moe_load_raw<TG, kBufAux>(w0, w_rsrc, ro0, kbx, iqs, sgrid);
                            const auto rw1 = moe_load_raw<TG, kBufAux>(w1, w_rsrc, ro1, kbx, iqs, sgrid);
                            moe_sched_barrier();
                            const uint32_t* pl = sx_pl + static_cast<unsigned>(sl) * 192u;
                            Split<TG>::dot_one_plane(moe_decode_unpack<TG>(rw0, iqs), pl, lane, s0);
                            moe_sched_barrier();
                            Split<TG>::dot_one_plane(moe_decode_unpack<TG>(rw1, iqs), pl, lane, s1);
                        }
                        const float a = warp_sum(s0);
                        const float b = warp_sum(s1);
                        if (lane == 0) {
                            res[0][i0] = a;
                            res[0][i1] = b;
                        }
                    } else if constexpr (MAX_CN > 1) {
                        if (cn == 2) {
                            float s0_0 = 0.0f, s0_1 = 0.0f, s1_0 = 0.0f, s1_1 = 0.0f;
                            int sl = 0;
                            for (; sl + 1 < n_slices; sl += 2) {
                                const int kbx0 = sl * 2 + kbx_lo;
                                const int kbx1 = (sl + 1) * 2 + kbx_lo;
                                const auto rw0a = moe_load_raw<TG, kBufAux>(w0, w_rsrc, ro0, kbx0, iqs, sgrid);
                                const auto rw1a = moe_load_raw<TG, kBufAux>(w1, w_rsrc, ro1, kbx0, iqs, sgrid);
                                const auto rw0b = moe_load_raw<TG, kBufAux>(w0, w_rsrc, ro0, kbx1, iqs, sgrid);
                                const auto rw1b = moe_load_raw<TG, kBufAux>(w1, w_rsrc, ro1, kbx1, iqs, sgrid);
                                moe_sched_barrier();
                                const uint32_t* pla0 = sx_pl + static_cast<unsigned>(sl) * 192u;
                                const uint32_t* pla1 = sx_pl + static_cast<unsigned>(n_slices + sl) * 192u;
                                {
                                    const auto u0a = moe_decode_unpack<TG>(rw0a, iqs);
                                    Split<TG>::dot_one_plane(u0a, pla0, lane, s0_0);
                                    Split<TG>::dot_one_plane(u0a, pla1, lane, s0_1);
                                }
                                moe_sched_barrier();
                                {
                                    const auto u1a = moe_decode_unpack<TG>(rw1a, iqs);
                                    Split<TG>::dot_one_plane(u1a, pla0, lane, s1_0);
                                    Split<TG>::dot_one_plane(u1a, pla1, lane, s1_1);
                                }
                                moe_sched_barrier();
                                const uint32_t* plb0 = sx_pl + static_cast<unsigned>(sl + 1) * 192u;
                                const uint32_t* plb1 = sx_pl + static_cast<unsigned>(n_slices + sl + 1) * 192u;
                                {
                                    const auto u0b = moe_decode_unpack<TG>(rw0b, iqs);
                                    Split<TG>::dot_one_plane(u0b, plb0, lane, s0_0);
                                    Split<TG>::dot_one_plane(u0b, plb1, lane, s0_1);
                                }
                                moe_sched_barrier();
                                {
                                    const auto u1b = moe_decode_unpack<TG>(rw1b, iqs);
                                    Split<TG>::dot_one_plane(u1b, plb0, lane, s1_0);
                                    Split<TG>::dot_one_plane(u1b, plb1, lane, s1_1);
                                }
                            }
                            for (; sl < n_slices; ++sl) {
                                const int kbx = sl * 2 + kbx_lo;
                                const auto rw0 = moe_load_raw<TG, kBufAux>(w0, w_rsrc, ro0, kbx, iqs, sgrid);
                                const auto rw1 = moe_load_raw<TG, kBufAux>(w1, w_rsrc, ro1, kbx, iqs, sgrid);
                                moe_sched_barrier();
                                const uint32_t* pl0 = sx_pl + static_cast<unsigned>(sl) * 192u;
                                const uint32_t* pl1 = sx_pl + static_cast<unsigned>(n_slices + sl) * 192u;
                                {
                                    const auto u0 = moe_decode_unpack<TG>(rw0, iqs);
                                    Split<TG>::dot_one_plane(u0, pl0, lane, s0_0);
                                    Split<TG>::dot_one_plane(u0, pl1, lane, s0_1);
                                }
                                moe_sched_barrier();
                                {
                                    const auto u1 = moe_decode_unpack<TG>(rw1, iqs);
                                    Split<TG>::dot_one_plane(u1, pl0, lane, s1_0);
                                    Split<TG>::dot_one_plane(u1, pl1, lane, s1_1);
                                }
                            }
                            const float a0 = warp_sum(s0_0), b0 = warp_sum(s1_0);
                            const float a1 = warp_sum(s0_1), b1 = warp_sum(s1_1);
                            if (lane == 0) {
                                res[0][i0] = a0; res[0][i1] = b0;
                                res[1][i0] = a1; res[1][i1] = b1;
                            }
                        } else if constexpr (MAX_CN > 2) {
                            float s0[MAX_CN], s1[MAX_CN];
#pragma unroll
                            for (int j = 0; j < MAX_CN; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                            for (int sl = 0; sl < n_slices; ++sl) {
                                const int kbx = sl * 2 + kbx_lo;
                                const auto rw0 = moe_load_raw<TG, kBufAux>(w0, w_rsrc, ro0, kbx, iqs, sgrid);
                                const auto rw1 = moe_load_raw<TG, kBufAux>(w1, w_rsrc, ro1, kbx, iqs, sgrid);
                                moe_sched_barrier();
                                {
                                    const auto u0 = moe_decode_unpack<TG>(rw0, iqs);
#pragma unroll
                                    for (int j = 0; j < MAX_CN; ++j) {
                                        if (j >= 3 && j >= cn) break;
                                        const uint32_t* pl = sx_pl + static_cast<unsigned>(__mul24(j, n_slices) + sl) * 192u;
                                        Split<TG>::dot_one_plane(u0, pl, lane, s0[j]);
                                        moe_sched_barrier();
                                    }
                                }
                                {
                                    const auto u1 = moe_decode_unpack<TG>(rw1, iqs);
#pragma unroll
                                    for (int j = 0; j < MAX_CN; ++j) {
                                        if (j >= 3 && j >= cn) break;
                                        const uint32_t* pl = sx_pl + static_cast<unsigned>(__mul24(j, n_slices) + sl) * 192u;
                                        Split<TG>::dot_one_plane(u1, pl, lane, s1[j]);
                                        moe_sched_barrier();
                                    }
                                }
                            }
#pragma unroll
                            for (int j = 0; j < MAX_CN; ++j) {
                                if (j >= 3 && j >= cn) break;
                                const float a = warp_sum(s0[j]);
                                const float b = warp_sum(s1[j]);
                                if (lane == 0) {
                                    res[j][i0] = a;
                                    res[j][i1] = b;
                                }
                            }
                        }
                    }
                }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
                __builtin_amdgcn_s_setprio(0);
#endif
            } else {
                // Fallback for n_embd % 512 != 0 (e.g., 256) or large n_embd=4096 at MAX_CN=4.
                __syncthreads();
                for (int j = 0; j < cn; ++j) {
                    const int tok = (MAX_CN > 1 && grp != nullptr) ? static_cast<int>(grp->ent_tok[c0 + j]) : ((c0 + j) / n_used);
                    const int* src = reinterpret_cast<const int*>(xq + __umul24(static_cast<unsigned>(tok), static_cast<unsigned>(xb)));
                    for (int i = tid; i < xb * 9; i += NT) sx_raw[__mul24(j, xb * 9) + i] = src[i];
                }
                __syncthreads();
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
                __builtin_amdgcn_s_setprio(3);
#endif
                for (int p = 0; p < kPasses; ++p) {
                    const int i0 = is_up_w * 32 + p * (2 * kHalfW) + lw_w;
                    const int i1 = i0 + kHalfW;
                    const uint8_t* w0 = wrow(i0);
                    const uint8_t* w1 = wrow(i1);
                    const uint32_t ro0 = wrow_off(i0);
                    const uint32_t ro1 = wrow_off(i1);
                    float s0[MAX_CN], s1[MAX_CN];
#pragma unroll
                    for (int j = 0; j < MAX_CN; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                    for (int k = lane; k < n_items; k += 32) {
                        const int kbx = k / F::ipb;
                        const int iqs = F::step * (k % F::ipb);
                        const auto rw0 = moe_load<TG, kBufAux>(w0, w_rsrc, ro0, kbx, iqs, sgrid);
                        const auto rw1 = moe_load<TG, kBufAux>(w1, w_rsrc, ro1, kbx, iqs, sgrid);
                        const auto u0 = moe_unpack<TG>(rw0);
                        const auto u1 = moe_unpack<TG>(rw1);
#pragma unroll
                        for (int j = 0; j < MAX_CN; ++j) {
                            if (j >= cn) break;
                            const block_q8_1* xk = sx + __umul24(static_cast<unsigned>(j), static_cast<unsigned>(xb)) + kbx * (F::qk / 32);
                            moe_dot_pair<TG>(u0, u1, xk, iqs, s0[j], s1[j]);
                            if ((j & 1) == 1) moe_sched_barrier();
                        }
                    }
#pragma unroll
                    for (int j = 0; j < MAX_CN; ++j) {
                        if (j >= cn) break;
                        const float a = warp_sum(s0[j]);
                        const float b = warp_sum(s1[j]);
                        if (lane == 0) {
                            res[j][i0] = a;
                            res[j][i1] = b;
                        }
                    }
                }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
                __builtin_amdgcn_s_setprio(0);
#endif
            }
        } else
#endif
        {
        __syncthreads();
        for (int j = 0; j < cn; ++j) {
            const int tok = (MAX_CN > 1 && grp != nullptr) ? static_cast<int>(grp->ent_tok[c0 + j]) : ((c0 + j) / n_used);
            const int* src = reinterpret_cast<const int*>(xq + static_cast<size_t>(tok) * xb);
            for (int i = tid; i < xb * 9; i += NT) sx_raw[j * xb * 9 + i] = src[i];
        }
        __syncthreads();

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
        __builtin_amdgcn_s_setprio(3);
#endif
        for (int p = 0; p < kPasses; ++p) {
#if defined(__HIPCC__)
            // Split gate (waves 0..kWarps/2-1) and up (waves kWarps/2..kWarps-1) concurrently across DRAM banks.
            const int i0 = is_up_w * 32 + p * (2 * kHalfW) + lw_w;
            const int i1 = i0 + kHalfW;
            const uint32_t ro0 = wrow_off(i0);
            const uint32_t ro1 = wrow_off(i1);
#else
            const int i0 = p * (2 * kWarps) + warp;
            const int i1 = i0 + kWarps;
#endif
            const uint8_t* w0 = wrow(i0);
            const uint8_t* w1 = wrow(i1);
            auto pass = [&](auto ntc) {
                constexpr int NTC = decltype(ntc)::value;
                float s0[NTC], s1[NTC];
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    s0[j] = 0.0f;
                    s1[j] = 0.0f;
                }
#if defined(__HIPCC__)
                int k = lane;
                // 2-step K load-ahead for NTC==1 (C=1 / ungrouped): keeps VGPRs compact at C=2 (vgpr<=80 vs 112).
                if constexpr (NTC == 1 && (TG == 8 || TG == 12 || TG == 13 || TG == 14)) {
                    for (; k + 32 < n_items; k += 64) {
                        const int kbx0 = k / F::ipb, iqs0 = F::step * (k % F::ipb);
                        const int k1 = k + 32;
                        const int kbx1 = k1 / F::ipb, iqs1 = F::step * (k1 % F::ipb);
                        const auto rw0a = moe_load<TG, kBufAux>(w0, w_rsrc, ro0, kbx0, iqs0, sgrid);
                        const auto rw1a = moe_load<TG, kBufAux>(w1, w_rsrc, ro1, kbx0, iqs0, sgrid);
                        const auto rw0b = moe_load<TG, kBufAux>(w0, w_rsrc, ro0, kbx1, iqs1, sgrid);
                        const auto rw1b = moe_load<TG, kBufAux>(w1, w_rsrc, ro1, kbx1, iqs1, sgrid);
                        const auto u0a = moe_unpack<TG>(rw0a);
                        const auto u1a = moe_unpack<TG>(rw1a);
                        moe_dot_pair<TG>(u0a, u1a, sx + kbx0 * (F::qk / 32), iqs0, s0[0], s1[0]);
                        const auto u0b = moe_unpack<TG>(rw0b);
                        const auto u1b = moe_unpack<TG>(rw1b);
                        moe_dot_pair<TG>(u0b, u1b, sx + kbx1 * (F::qk / 32), iqs1, s0[0], s1[0]);
                    }
                }
                for (; k < n_items; k += 32) {
                    const int kbx = k / F::ipb;
                    const int iqs = F::step * (k % F::ipb);
                    const auto rw0 = moe_load<TG, kBufAux>(w0, w_rsrc, ro0, kbx, iqs, sgrid);
                    const auto rw1 = moe_load<TG, kBufAux>(w1, w_rsrc, ro1, kbx, iqs, sgrid);
                    const auto u0 = moe_unpack<TG>(rw0);
                    const auto u1 = moe_unpack<TG>(rw1);
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const block_q8_1* xk = sx + __umul24(static_cast<unsigned>(j), static_cast<unsigned>(xb)) + kbx * (F::qk / 32);
                        moe_dot_pair<TG>(u0, u1, xk, iqs, s0[j], s1[j]);
                    }
                }
#else
                for (int k = lane; k < n_items; k += 32) {
                    const int kbx = k / F::ipb;
                    const int iqs = F::step * (k % F::ipb);
                    const auto rw0 = Split<TG>::load(w0, kbx, iqs, sgrid);
                    const auto rw1 = Split<TG>::load(w1, kbx, iqs, sgrid);
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const block_q8_1* xk = sx + static_cast<size_t>(j) * xb + kbx * (F::qk / 32);
                        s0[j] += Split<TG>::apply(rw0, xk, iqs);
                        s1[j] += Split<TG>::apply(rw1, xk, iqs);
                    }
                }
#endif
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    const float a = warp_sum(s0[j]);
                    const float b = warp_sum(s1[j]);
                    if (lane == 0) {
                        res[j][i0] = a;
                        res[j][i1] = b;
                    }
                }
            };
            if constexpr (MAX_CN == 1) {
                pass(std::integral_constant<int, 1>{});
            } else if constexpr (MAX_CN == 2) {
                if (cn == 1) pass(std::integral_constant<int, 1>{});
                else pass(std::integral_constant<int, 2>{});
            } else {
#if defined(__HIPCC__)
                // Specialize cn==1 for 2-step K load-ahead; for cn=2..MAX_CN unroll over constant j with CTA-uniform
                // early break so s0[j]/s1[j] stay pure SSA VGPRs (zero v_cndmask, zero scratch) and unpack once!
                if (cn == 1) {
                    pass(std::integral_constant<int, 1>{});
                } else {
                    float s0[MAX_CN], s1[MAX_CN];
#pragma unroll
                    for (int j = 0; j < MAX_CN; ++j) {
                        s0[j] = 0.0f;
                        s1[j] = 0.0f;
                    }
                    for (int k = lane; k < n_items; k += 32) {
                        const int kbx = k / F::ipb;
                        const int iqs = F::step * (k % F::ipb);
                        const auto rw0 = moe_load<TG, kBufAux>(w0, w_rsrc, ro0, kbx, iqs, sgrid);
                        const auto rw1 = moe_load<TG, kBufAux>(w1, w_rsrc, ro1, kbx, iqs, sgrid);
                        const auto u0 = moe_unpack<TG>(rw0);
                        const auto u1 = moe_unpack<TG>(rw1);
#pragma unroll
                        for (int j = 0; j < MAX_CN; ++j) {
                            if (j >= 2 && j >= cn) break;
                            const block_q8_1* xk = sx + __umul24(static_cast<unsigned>(j), static_cast<unsigned>(xb)) + kbx * (F::qk / 32);
                            moe_dot_pair<TG>(u0, u1, xk, iqs, s0[j], s1[j]);
                            if ((j & 1) == 1) moe_sched_barrier();
                        }
                    }
#pragma unroll
                    for (int j = 0; j < MAX_CN; ++j) {
                        if (j >= 2 && j >= cn) break;
                        const float a = warp_sum(s0[j]);
                        const float b = warp_sum(s1[j]);
                        if (lane == 0) {
                            res[j][i0] = a;
                            res[j][i1] = b;
                        }
                    }
                }
#else
                if constexpr (MAX_CN == 4) {
                    switch (cn) {
                        case 1: pass(std::integral_constant<int, 1>{}); break;
                        case 2: pass(std::integral_constant<int, 2>{}); break;
                        case 3: pass(std::integral_constant<int, 3>{}); break;
                        default: pass(std::integral_constant<int, 4>{}); break;
                    }
                } else {
                    switch (cn) {
                        case 1: pass(std::integral_constant<int, 1>{}); break;
                        case 2: pass(std::integral_constant<int, 2>{}); break;
                        case 3: pass(std::integral_constant<int, 3>{}); break;
                        case 4: pass(std::integral_constant<int, 4>{}); break;
                        case 5: pass(std::integral_constant<int, 5>{}); break;
                        case 6: pass(std::integral_constant<int, 6>{}); break;
                        case 7: pass(std::integral_constant<int, 7>{}); break;
                        default: pass(std::integral_constant<int, 8>{}); break;
                    }
                }
#endif
            }
        }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
        __builtin_amdgcn_s_setprio(0);
#endif
        }

        __syncthreads();
        if (warp < cn) {
            const float gg = fminf(res[warp][lane] * s_gate, limit);
            const float uu = fminf(fmaxf(res[warp][32 + lane] * s_up, -limit), limit);
            const float xi = gg / (1.0f + expf(-gg)) * uu;
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, moe_dpp_xor_f(amax, o));
                sum += moe_dpp_xor_f(sum, o);
            }
            const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
            const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
            block_q8_1* y = hq + static_cast<size_t>(c0 + warp) * hb + bx;
            y->qs[lane] = q;
            if (lane == 0) y->ds = strata::kernels::q8_1_ds(d, sum);
        }
    }
}

// ---- Kernel 2: Mode-8 LDS Down Projection ----
// Grid: (ceil(n_embd / 64), n_groups_cap).  Stages hq (576 B at n_ff=512, n=1) once per CTA.
// Uses 16-lane sub-warps when n_items == 16 (n_ff == 512 on IQ*/Q2_K/Q3_K/IQ4_XS) for 100% active lanes + 0-ULP parity.

template <int TD, int NT = 256, int MAX_CN = kLdsNt>
__global__ void __launch_bounds__(NT)
poly_down_lds_kernel(const void* const* table_, const int32_t* ids_, const PolyMoeGroups* grp_,
                     size_t down_off, size_t d_row, const block_q8_1* hq_, float* out_,
                     int rr, int n_ff, int n_embd) {
    pdl_trigger();
    pdl_wait();
    const void* const* STRATA_PDL_RESTRICT table = table_;
    const int32_t* STRATA_PDL_RESTRICT ids = ids_;
    const PolyMoeGroups* STRATA_PDL_RESTRICT grp = grp_;
    const block_q8_1* STRATA_PDL_RESTRICT hq = hq_;
    float* __restrict__ out = out_;

    using F = Fmt<TD>;
    constexpr int kWarps = NT / 32;
    constexpr int kSub16 = NT / 16;
    __shared__ uint32_t sgrid[grid_words<TD>()];
    extern __shared__ int sh_raw[];

    const int g = static_cast<int>(blockIdx.y);
    int e0, e1, expert;
    if constexpr (MAX_CN == 1) {
        if (g >= rr) return;
        e0 = g;
        e1 = g + 1;
        expert = ids[g];
    } else if (grp != nullptr) {
        if (g >= grp->n_groups) return;
        e0 = static_cast<int>(grp->grp_start[g]);
        e1 = static_cast<int>(grp->grp_start[g + 1]);
        if (e0 >= e1) return;
        expert = grp->grp_expert[g];
    } else {
        if (g >= rr) return;
        e0 = g;
        e1 = g + 1;
        expert = ids[g];
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    stage_grid<TD, NT>(sgrid, tid);

    const uint8_t* blob = static_cast<const uint8_t*>(table[expert]);
    const int nb = n_ff / F::qk;
    const int hb = n_ff / 32;
    const int n_items = nb * F::ipb;
    const block_q8_1* sh = reinterpret_cast<const block_q8_1*>(sh_raw);
    // 16-lane sub-warp when n_items == 16 and n_embd % 32 == 0: 100% lane occupancy and exact 0-ULP match to warp_sum.
    const bool use_sub16 = (n_items == 16) && ((n_embd & 31) == 0);
#if defined(__HIPCC__)
    constexpr int kBufAux = 4;
    const uint32_t d_row_u32 = static_cast<uint32_t>(d_row);
#if MOE_DEV_GFX11_BUF
    const MoeRsrc w_rsrc = moe_weight_rsrc(blob + down_off);
#else
    const MoeRsrc w_rsrc = 0;
#endif
    uint32_t* sh_pl = reinterpret_cast<uint32_t*>(sh_raw);
#endif

    for (int c0 = e0; c0 < e1; c0 += MAX_CN) {
        const int cn = (MAX_CN == 1) ? 1 : min(MAX_CN, e1 - c0);
#if defined(__HIPCC__)
        if constexpr (TD == 12 || TD == 13) {
            const int n_slices = n_ff >> 9;
            if (((n_ff & 511) == 0) && (__mul24(MAX_CN, n_slices) <= 16)) {
                // Preload CTA-uniform ent_slot offsets into SGPRs ONCE per chunk (readfirstlane frees 8 VGPRs!).
                uint32_t dst_off_s[MAX_CN];
#pragma unroll
                for (int j = 0; j < MAX_CN; ++j) {
                    if (j < cn) {
                        const int dst = (MAX_CN > 1 && grp != nullptr) ? static_cast<int>(grp->ent_slot[c0 + j]) : (c0 + j);
                        const uint32_t off_v = static_cast<uint32_t>(__mul24(dst, n_embd));
#if defined(__HIP_DEVICE_COMPILE__)
                        dst_off_s[j] = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(off_v)));
#else
                        dst_off_s[j] = off_v;
#endif
                    } else {
                        dst_off_s[j] = 0u;
                    }
                }
                __syncthreads();
                if (n_slices == 1) {
                    stage_6plane_q45<1>(sh_pl, hq, hb, 0, 1, cn, c0, 1, grp, true, warp, lane, kWarps);
                } else if (n_slices == 2) {
                    stage_6plane_q45<2>(sh_pl, hq, hb, 0, 2, cn, c0, 1, grp, true, warp, lane, kWarps);
                } else {
                    stage_6plane_q45<0>(sh_pl, hq, hb, 0, n_slices, cn, c0, 1, grp, true, warp, lane, kWarps);
                }
                __syncthreads();
                const int iqs = 2 * (lane & 15);
                const int kbx_lo = lane >> 4;
                const int dn_bx = (static_cast<int>(blockIdx.x) + __mul24(g, 5)) % static_cast<int>(gridDim.x);
                if (n_slices == 1) {
#pragma unroll 1
                    for (int p = 0; p < kLdsRb / (2 * kWarps); ++p) {
                        const int r0 = dn_bx * kLdsRb + p * (2 * kWarps) + warp;
                        const int r1 = r0 + kWarps;
                        if (r0 >= n_embd) break;
                        const bool two = r1 < n_embd;
                        const uint8_t* w0 = blob + down_off + static_cast<size_t>(r0) * d_row;
                        const uint8_t* w1 = blob + down_off + static_cast<size_t>(two ? r1 : r0) * d_row;
                        const uint32_t ro0 = static_cast<uint32_t>(__mul24(r0, static_cast<int>(d_row_u32)));
                        const uint32_t ro1 = static_cast<uint32_t>(__mul24(two ? r1 : r0, static_cast<int>(d_row_u32)));
                        const auto rw0 = moe_load_raw<TD, kBufAux>(w0, w_rsrc, ro0, kbx_lo, iqs, sgrid);
                        const auto rw1 = moe_load_raw<TD, kBufAux>(w1, w_rsrc, ro1, kbx_lo, iqs, sgrid);
                        moe_sched_barrier();
                        const auto u0 = moe_decode_unpack<TD>(rw0, iqs);
                        const auto u1 = moe_decode_unpack<TD>(rw1, iqs);
                        moe_sched_barrier();
#pragma unroll
                        for (int j = 0; j < MAX_CN; ++j) {
                            if (j >= cn) break;
                            float v0, v1;
                            Split<TD>::dot_pair_plane_val(u0, u1, sh_pl + static_cast<unsigned>(j) * 192u, lane, v0, v1);
                            const float a = warp_sum(v0);
                            const float b = warp_sum(v1);
                            if (lane == 0) {
                                out[static_cast<size_t>(dst_off_s[j]) + r0] = a;
                                if (two) out[static_cast<size_t>(dst_off_s[j]) + r1] = b;
                            }
                            moe_sched_barrier();
                        }
                    }
                } else {
#pragma unroll 1
                    for (int p = 0; p < kLdsRb / (2 * kWarps); ++p) {
                        const int r0 = dn_bx * kLdsRb + p * (2 * kWarps) + warp;
                        const int r1 = r0 + kWarps;
                        if (r0 >= n_embd) break;
                        const bool two = r1 < n_embd;
                        const uint8_t* w0 = blob + down_off + static_cast<size_t>(r0) * d_row;
                        const uint8_t* w1 = blob + down_off + static_cast<size_t>(two ? r1 : r0) * d_row;
                        const uint32_t ro0 = static_cast<uint32_t>(__mul24(r0, static_cast<int>(d_row_u32)));
                        const uint32_t ro1 = static_cast<uint32_t>(__mul24(two ? r1 : r0, static_cast<int>(d_row_u32)));
                        float s0[MAX_CN], s1[MAX_CN];
#pragma unroll
                        for (int j = 0; j < MAX_CN; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                        for (int sl = 0; sl < n_slices; ++sl) {
                            const int kbx = sl * 2 + kbx_lo;
                            const auto rw0 = moe_load_raw<TD, kBufAux>(w0, w_rsrc, ro0, kbx, iqs, sgrid);
                            const auto rw1 = moe_load_raw<TD, kBufAux>(w1, w_rsrc, ro1, kbx, iqs, sgrid);
                            moe_sched_barrier();
                            {
                                const auto u0 = moe_decode_unpack<TD>(rw0, iqs);
#pragma unroll
                                for (int j = 0; j < MAX_CN; ++j) {
                                    if (j >= cn) break;
                                    const uint32_t* pl = sh_pl + static_cast<unsigned>(__mul24(j, n_slices) + sl) * 192u;
                                    Split<TD>::dot_one_plane(u0, pl, lane, s0[j]);
                                    moe_sched_barrier();
                                }
                            }
                            {
                                const auto u1 = moe_decode_unpack<TD>(rw1, iqs);
#pragma unroll
                                for (int j = 0; j < MAX_CN; ++j) {
                                    if (j >= cn) break;
                                    const uint32_t* pl = sh_pl + static_cast<unsigned>(__mul24(j, n_slices) + sl) * 192u;
                                    Split<TD>::dot_one_plane(u1, pl, lane, s1[j]);
                                    moe_sched_barrier();
                                }
                            }
                        }
#pragma unroll
                        for (int j = 0; j < MAX_CN; ++j) {
                            if (j >= cn) break;
                            const float a = warp_sum(s0[j]);
                            const float b = warp_sum(s1[j]);
                            if (lane == 0) {
                                out[static_cast<size_t>(dst_off_s[j]) + r0] = a;
                                if (two) out[static_cast<size_t>(dst_off_s[j]) + r1] = b;
                            }
                        }
                    }
                }
                continue;
            }
        } else if constexpr (TD == 14) {
            if (((n_ff & 255) == 0) && (__mul24(MAX_CN, nb) <= 16)) {
                uint32_t dst_off_s[MAX_CN];
#pragma unroll
                for (int j = 0; j < MAX_CN; ++j) {
                    if (j < cn) {
                        const int dst = (MAX_CN > 1 && grp != nullptr) ? static_cast<int>(grp->ent_slot[c0 + j]) : (c0 + j);
                        const uint32_t off_v = static_cast<uint32_t>(__mul24(dst, n_embd));
#if defined(__HIP_DEVICE_COMPILE__)
                        dst_off_s[j] = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(off_v)));
#else
                        dst_off_s[j] = off_v;
#endif
                    } else {
                        dst_off_s[j] = 0u;
                    }
                }
                __syncthreads();
                if (nb == 2) {
                    stage_3plane_q6<2>(sh_pl, hq, hb, 2, cn, c0, warp, lane, kWarps);
                } else if (nb == 1) {
                    stage_3plane_q6<1>(sh_pl, hq, hb, 1, cn, c0, warp, lane, kWarps);
                } else {
                    stage_3plane_q6<0>(sh_pl, hq, hb, nb, cn, c0, warp, lane, kWarps);
                }
                __syncthreads();
                const int dn_bx = (static_cast<int>(blockIdx.x) + __mul24(g, 5)) % static_cast<int>(gridDim.x);
                for (int p = 0; p < kLdsRb / (2 * kWarps); ++p) {
                    const int r0 = dn_bx * kLdsRb + p * (2 * kWarps) + warp;
                    const int r1 = r0 + kWarps;
                    if (r0 >= n_embd) break;
                    const bool two = r1 < n_embd;
                    const uint8_t* w0 = blob + down_off + static_cast<size_t>(r0) * d_row;
                    const uint8_t* w1 = blob + down_off + static_cast<size_t>(two ? r1 : r0) * d_row;
                    const uint32_t ro0 = static_cast<uint32_t>(__mul24(r0, static_cast<int>(d_row_u32)));
                    const uint32_t ro1 = static_cast<uint32_t>(__mul24(two ? r1 : r0, static_cast<int>(d_row_u32)));
                    if (cn == 1) {
                        float s0 = 0.0f, s1 = 0.0f;
                        int sb = 0;
                        for (; sb + 1 < nb; sb += 2) {
                            const auto raw0a = moe_load_raw<14, kBufAux>(w0, w_rsrc, ro0, sb, lane, sgrid);
                            const auto raw1a = moe_load_raw<14, kBufAux>(w1, w_rsrc, ro1, sb, lane, sgrid);
                            const auto raw0b = moe_load_raw<14, kBufAux>(w0, w_rsrc, ro0, sb + 1, lane, sgrid);
                            const auto raw1b = moe_load_raw<14, kBufAux>(w1, w_rsrc, ro1, sb + 1, lane, sgrid);
                            moe_sched_barrier();
                            const auto rw0a = moe_decode_unpack<14>(raw0a, lane);
                            const auto rw1a = moe_decode_unpack<14>(raw1a, lane);
                            Split<14>::dot_pair_plane(rw0a, rw1a, sh_pl + static_cast<unsigned>(sb) * 96u, lane, s0, s1);
                            moe_sched_barrier();
                            const auto rw0b = moe_decode_unpack<14>(raw0b, lane);
                            const auto rw1b = moe_decode_unpack<14>(raw1b, lane);
                            Split<14>::dot_pair_plane(rw0b, rw1b, sh_pl + static_cast<unsigned>(sb + 1) * 96u, lane, s0, s1);
                        }
                        for (; sb < nb; ++sb) {
                            const auto raw0 = moe_load_raw<14, kBufAux>(w0, w_rsrc, ro0, sb, lane, sgrid);
                            const auto raw1 = moe_load_raw<14, kBufAux>(w1, w_rsrc, ro1, sb, lane, sgrid);
                            moe_sched_barrier();
                            const auto rw0 = moe_decode_unpack<14>(raw0, lane);
                            const auto rw1 = moe_decode_unpack<14>(raw1, lane);
                            Split<14>::dot_pair_plane(rw0, rw1, sh_pl + static_cast<unsigned>(sb) * 96u, lane, s0, s1);
                        }
                        const float a = warp_sum(s0);
                        const float b = warp_sum(s1);
                        if (lane == 0) {
                            out[static_cast<size_t>(dst_off_s[0]) + r0] = a;
                            if (two) out[static_cast<size_t>(dst_off_s[0]) + r1] = b;
                        }
                    } else if constexpr (MAX_CN > 1) {
                        if (cn == 2) {
                            float s0_0 = 0.0f, s0_1 = 0.0f, s1_0 = 0.0f, s1_1 = 0.0f;
                            int sb = 0;
                            for (; sb + 1 < nb; sb += 2) {
                                const auto raw0a = moe_load_raw<14, kBufAux>(w0, w_rsrc, ro0, sb, lane, sgrid);
                                const auto raw1a = moe_load_raw<14, kBufAux>(w1, w_rsrc, ro1, sb, lane, sgrid);
                                const auto raw0b = moe_load_raw<14, kBufAux>(w0, w_rsrc, ro0, sb + 1, lane, sgrid);
                                const auto raw1b = moe_load_raw<14, kBufAux>(w1, w_rsrc, ro1, sb + 1, lane, sgrid);
                                moe_sched_barrier();
                                {
                                    const auto rw0a = moe_decode_unpack<14>(raw0a, lane);
                                    const auto rw1a = moe_decode_unpack<14>(raw1a, lane);
                                    Split<14>::dot_pair_plane(rw0a, rw1a, sh_pl + static_cast<unsigned>(sb) * 96u, lane, s0_0, s1_0);
                                    Split<14>::dot_pair_plane(rw0a, rw1a, sh_pl + static_cast<unsigned>(nb + sb) * 96u, lane, s0_1, s1_1);
                                }
                                moe_sched_barrier();
                                {
                                    const auto rw0b = moe_decode_unpack<14>(raw0b, lane);
                                    const auto rw1b = moe_decode_unpack<14>(raw1b, lane);
                                    Split<14>::dot_pair_plane(rw0b, rw1b, sh_pl + static_cast<unsigned>(sb + 1) * 96u, lane, s0_0, s1_0);
                                    Split<14>::dot_pair_plane(rw0b, rw1b, sh_pl + static_cast<unsigned>(nb + sb + 1) * 96u, lane, s0_1, s1_1);
                                }
                            }
                            for (; sb < nb; ++sb) {
                                const auto raw0 = moe_load_raw<14, kBufAux>(w0, w_rsrc, ro0, sb, lane, sgrid);
                                const auto raw1 = moe_load_raw<14, kBufAux>(w1, w_rsrc, ro1, sb, lane, sgrid);
                                moe_sched_barrier();
                                const auto rw0 = moe_decode_unpack<14>(raw0, lane);
                                const auto rw1 = moe_decode_unpack<14>(raw1, lane);
                                Split<14>::dot_pair_plane(rw0, rw1, sh_pl + static_cast<unsigned>(sb) * 96u, lane, s0_0, s1_0);
                                Split<14>::dot_pair_plane(rw0, rw1, sh_pl + static_cast<unsigned>(nb + sb) * 96u, lane, s0_1, s1_1);
                            }
                            const float a0 = warp_sum(s0_0), b0 = warp_sum(s1_0);
                            const float a1 = warp_sum(s0_1), b1 = warp_sum(s1_1);
                            if (lane == 0) {
                                out[static_cast<size_t>(dst_off_s[0]) + r0] = a0;
                                out[static_cast<size_t>(dst_off_s[1]) + r0] = a1;
                                if (two) {
                                    out[static_cast<size_t>(dst_off_s[0]) + r1] = b0;
                                    out[static_cast<size_t>(dst_off_s[1]) + r1] = b1;
                                }
                            }
                        } else if constexpr (MAX_CN > 2) {
                            float s0[MAX_CN], s1[MAX_CN];
#pragma unroll
                            for (int j = 0; j < MAX_CN; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                            for (int sb = 0; sb < nb; ++sb) {
                                const auto raw0 = moe_load_raw<14, kBufAux>(w0, w_rsrc, ro0, sb, lane, sgrid);
                                const auto raw1 = moe_load_raw<14, kBufAux>(w1, w_rsrc, ro1, sb, lane, sgrid);
                                moe_sched_barrier();
                                const auto rw0 = moe_decode_unpack<14>(raw0, lane);
                                const auto rw1 = moe_decode_unpack<14>(raw1, lane);
#pragma unroll
                                for (int j = 0; j < MAX_CN; ++j) {
                                    if (j >= 3 && j >= cn) break;
                                    const uint32_t* pl = sh_pl + static_cast<unsigned>(__mul24(j, nb) + sb) * 96u;
                                    Split<14>::dot_pair_plane(rw0, rw1, pl, lane, s0[j], s1[j]);
                                    if ((j & 1) == 1) moe_sched_barrier();
                                }
                            }
#pragma unroll
                            for (int j = 0; j < MAX_CN; ++j) {
                                if (j >= 3 && j >= cn) break;
                                const float a = warp_sum(s0[j]);
                                const float b = warp_sum(s1[j]);
                                if (lane == 0) {
                                    out[static_cast<size_t>(dst_off_s[j]) + r0] = a;
                                    if (two) out[static_cast<size_t>(dst_off_s[j]) + r1] = b;
                                }
                            }
                        }
                    }
                }
                continue;
            }
        }
        // On HIP, NT=512 for TD=12/13/14 is only dispatched when use_6p_dn || use_3p_dn holds (guarded in poly_moe_fused_run).
        // Pruning the unreachable block_q8_1 fallback keeps dn<12/13,512,8> <= 96 VGPR (full 4 CTAs/WGP = 32 waves/CU).
        if constexpr (NT == 512 && (TD == 12 || TD == 13 || TD == 14)) {
            return;
        }
#endif
        __syncthreads();
        {
            const int* src = reinterpret_cast<const int*>(hq + static_cast<size_t>(c0) * hb);
            for (int i = tid; i < cn * hb * 9; i += NT) sh_raw[i] = src[i];
        }
        __syncthreads();

        if (use_sub16) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
            __builtin_amdgcn_s_setprio(3);
#endif
            const int sub_row = tid >> 4;
            const int t16 = tid & 15;
            const int kbx = t16 / F::ipb;
            const int iqs = F::step * (t16 % F::ipb);
#if defined(__HIPCC__)
            // 2-row load-ahead per 16-lane subwarp with zero accumulator array (reads weights ONCE for cn=1..8!).
            for (int p = 0; p < kLdsRb / (2 * kSub16); ++p) {
                const int r0 = static_cast<int>(blockIdx.x) * kLdsRb + p * (2 * kSub16) + sub_row;
                const int r1 = r0 + kSub16;
                if (r0 >= n_embd) break;
                const bool two = (r1 < n_embd);
                const uint8_t* w0 = blob + down_off + static_cast<size_t>(r0) * d_row;
                const uint8_t* w1 = blob + down_off + static_cast<size_t>(two ? r1 : r0) * d_row;
                const uint32_t ro0 = static_cast<uint32_t>(__mul24(r0, static_cast<int>(d_row_u32)));
                const uint32_t ro1 = static_cast<uint32_t>(__mul24(two ? r1 : r0, static_cast<int>(d_row_u32)));
                const auto rw0 = moe_load<TD, kBufAux>(w0, w_rsrc, ro0, kbx, iqs, sgrid);
                const auto rw1 = moe_load<TD, kBufAux>(w1, w_rsrc, ro1, kbx, iqs, sgrid);
                moe_sched_barrier();
                const auto u0 = moe_unpack<TD>(rw0);
                moe_sched_barrier();
                const auto u1 = moe_unpack<TD>(rw1);
                if constexpr (MAX_CN == 1) {
                    const block_q8_1* xk = sh + kbx * (F::qk / 32);
                    float v0, v1;
                    moe_dot_pair_val<TD>(u0, u1, xk, iqs, v0, v1);
                    asm("" : "+v"(v0));
                    asm("" : "+v"(v1));
#pragma unroll
                    for (int o = 8; o > 0; o >>= 1) {
                        v0 += moe_dpp_xor_f(v0, o);
                        v1 += moe_dpp_xor_f(v1, o);
                    }
                    if (t16 == 0) {
                        out[static_cast<size_t>(c0) * n_embd + r0] = v0;
                        if (two) out[static_cast<size_t>(c0) * n_embd + r1] = v1;
                    }
                } else {
#pragma unroll 1
                    for (int j = 0; j < cn; ++j) {
                        const block_q8_1* xk = sh + static_cast<size_t>(j) * hb + kbx * (F::qk / 32);
                        float v0, v1;
                        moe_dot_pair_val<TD>(u0, u1, xk, iqs, v0, v1);
                        asm("" : "+v"(v0));
                        asm("" : "+v"(v1));
#pragma unroll
                        for (int o = 8; o > 0; o >>= 1) {
                            v0 += moe_dpp_xor_f(v0, o);
                            v1 += moe_dpp_xor_f(v1, o);
                        }
                        if (t16 == 0) {
                            const int dst = (grp != nullptr) ? static_cast<int>(grp->ent_slot[c0 + j]) : (c0 + j);
                            const size_t dst_off = static_cast<size_t>(static_cast<uint32_t>(__mul24(dst, n_embd)));
                            out[dst_off + r0] = v0;
                            if (two) out[dst_off + r1] = v1;
                        }
                    }
                }
            }
#else
            for (int p = 0; p < kLdsRb / kSub16; ++p) {
                const int r = static_cast<int>(blockIdx.x) * kLdsRb + p * kSub16 + sub_row;
                if (r >= n_embd) break;
                const uint8_t* w = blob + down_off + static_cast<size_t>(r) * d_row;
                auto pass16 = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    float s[NTC];
#pragma unroll
                    for (int j = 0; j < NTC; ++j) s[j] = 0.0f;
                    const auto rw = Split<TD>::load(w, kbx, iqs, sgrid);
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const block_q8_1* xk = sh + static_cast<size_t>(j) * hb + kbx * (F::qk / 32);
                        s[j] = Split<TD>::apply(rw, xk, iqs);
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        float v = s[j];
#pragma unroll
                        for (int o = 8; o > 0; o >>= 1) v += moe_dpp_xor_f(v, o);
                        if (t16 == 0) {
                            const int dst = (MAX_CN > 1 && grp != nullptr) ? static_cast<int>(grp->ent_slot[c0 + j]) : (c0 + j);
                            out[static_cast<size_t>(dst) * n_embd + r] = v;
                        }
                    }
                };
                if constexpr (MAX_CN == 1) {
                    pass16(std::integral_constant<int, 1>{});
                } else if constexpr (MAX_CN == 2) {
                    if (cn == 1) pass16(std::integral_constant<int, 1>{});
                    else pass16(std::integral_constant<int, 2>{});
                } else if constexpr (MAX_CN == 4) {
                    switch (cn) {
                        case 1: pass16(std::integral_constant<int, 1>{}); break;
                        case 2: pass16(std::integral_constant<int, 2>{}); break;
                        case 3: pass16(std::integral_constant<int, 3>{}); break;
                        default: pass16(std::integral_constant<int, 4>{}); break;
                    }
                } else {
                    switch (cn) {
                        case 1: pass16(std::integral_constant<int, 1>{}); break;
                        case 2: pass16(std::integral_constant<int, 2>{}); break;
                        case 3: pass16(std::integral_constant<int, 3>{}); break;
                        case 4: pass16(std::integral_constant<int, 4>{}); break;
                        case 5: pass16(std::integral_constant<int, 5>{}); break;
                        case 6: pass16(std::integral_constant<int, 6>{}); break;
                        case 7: pass16(std::integral_constant<int, 7>{}); break;
                        default: pass16(std::integral_constant<int, 8>{}); break;
                    }
                }
            }
#endif
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
            __builtin_amdgcn_s_setprio(0);
#endif
            continue;
        }

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
        __builtin_amdgcn_s_setprio(3);
#endif
        for (int p = 0; p < kLdsRb / (2 * kWarps); ++p) {
            const int r0 = static_cast<int>(blockIdx.x) * kLdsRb + p * (2 * kWarps) + warp;
            const int r1 = r0 + kWarps;
            if (r0 >= n_embd) break;
            const bool two = r1 < n_embd;
            const uint8_t* w0 = blob + down_off + static_cast<size_t>(r0) * d_row;
            const uint8_t* w1 = blob + down_off + static_cast<size_t>(two ? r1 : r0) * d_row;
#if defined(__HIPCC__)
            const uint32_t ro0 = static_cast<uint32_t>(__mul24(r0, static_cast<int>(d_row_u32)));
            const uint32_t ro1 = static_cast<uint32_t>(__mul24(two ? r1 : r0, static_cast<int>(d_row_u32)));
#endif
            auto pass = [&](auto ntc) {
                constexpr int NTC = decltype(ntc)::value;
                float s0[NTC], s1[NTC];
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    s0[j] = 0.0f;
                    s1[j] = 0.0f;
                }
#if defined(__HIPCC__)
                int k = lane;
                // 2-step K load-ahead only when NTC<=2 and TD has >32 items at n_ff=512 (Q6_K=128, Q8_0=32/64).
                if constexpr (NTC <= 2 && (TD == 8 || TD == 14)) {
                    for (; k + 32 < n_items; k += 64) {
                        const int kbx0 = k / F::ipb, iqs0 = F::step * (k % F::ipb);
                        const int k1 = k + 32;
                        const int kbx1 = k1 / F::ipb, iqs1 = F::step * (k1 % F::ipb);
                        const auto rw0a = moe_load<TD, kBufAux>(w0, w_rsrc, ro0, kbx0, iqs0, sgrid);
                        const auto rw1a = moe_load<TD, kBufAux>(w1, w_rsrc, ro1, kbx0, iqs0, sgrid);
                        const auto rw0b = moe_load<TD, kBufAux>(w0, w_rsrc, ro0, kbx1, iqs1, sgrid);
                        const auto rw1b = moe_load<TD, kBufAux>(w1, w_rsrc, ro1, kbx1, iqs1, sgrid);
                        const auto u0a = moe_unpack<TD>(rw0a);
                        const auto u1a = moe_unpack<TD>(rw1a);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xka = sh + __umul24(static_cast<unsigned>(j), static_cast<unsigned>(hb)) + kbx0 * (F::qk / 32);
                            moe_dot_pair<TD>(u0a, u1a, xka, iqs0, s0[j], s1[j]);
                        }
                        const auto u0b = moe_unpack<TD>(rw0b);
                        const auto u1b = moe_unpack<TD>(rw1b);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xkb = sh + __umul24(static_cast<unsigned>(j), static_cast<unsigned>(hb)) + kbx1 * (F::qk / 32);
                            moe_dot_pair<TD>(u0b, u1b, xkb, iqs1, s0[j], s1[j]);
                        }
                    }
                }
                for (; k < n_items; k += 32) {
                    const int kbx = k / F::ipb;
                    const int iqs = F::step * (k % F::ipb);
                    const auto rw0 = moe_load<TD, kBufAux>(w0, w_rsrc, ro0, kbx, iqs, sgrid);
                    const auto rw1 = moe_load<TD, kBufAux>(w1, w_rsrc, ro1, kbx, iqs, sgrid);
                    const auto u0 = moe_unpack<TD>(rw0);
                    const auto u1 = moe_unpack<TD>(rw1);
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const block_q8_1* xk = sh + __umul24(static_cast<unsigned>(j), static_cast<unsigned>(hb)) + kbx * (F::qk / 32);
                        moe_dot_pair<TD>(u0, u1, xk, iqs, s0[j], s1[j]);
                    }
                }
#else
                for (int k = lane; k < n_items; k += 32) {
                    const int kbx = k / F::ipb;
                    const int iqs = F::step * (k % F::ipb);
                    const auto rw0 = Split<TD>::load(w0, kbx, iqs, sgrid);
                    const auto rw1 = Split<TD>::load(w1, kbx, iqs, sgrid);
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const block_q8_1* xk = sh + static_cast<size_t>(j) * hb + kbx * (F::qk / 32);
                        s0[j] += Split<TD>::apply(rw0, xk, iqs);
                        s1[j] += Split<TD>::apply(rw1, xk, iqs);
                    }
                }
#endif
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    const float a = warp_sum(s0[j]);
                    const float b = warp_sum(s1[j]);
                    if (lane == 0) {
                        const int dst = (MAX_CN > 1 && grp != nullptr) ? static_cast<int>(grp->ent_slot[c0 + j]) : (c0 + j);
#if defined(__HIPCC__)
                        const size_t dst_off = static_cast<size_t>(static_cast<uint32_t>(__mul24(dst, n_embd)));
                        out[dst_off + r0] = a;
                        if (two) out[dst_off + r1] = b;
#else
                        out[static_cast<size_t>(dst) * n_embd + r0] = a;
                        if (two) out[static_cast<size_t>(dst) * n_embd + r1] = b;
#endif
                    }
                }
            };
            if constexpr (MAX_CN == 1) {
                pass(std::integral_constant<int, 1>{});
            } else if constexpr (MAX_CN == 2) {
                if (cn == 1) pass(std::integral_constant<int, 1>{});
                else pass(std::integral_constant<int, 2>{});
            } else {
#if defined(__HIPCC__)
                if (cn == 1) {
                    pass(std::integral_constant<int, 1>{});
                } else {
                    float s0[MAX_CN], s1[MAX_CN];
#pragma unroll
                    for (int j = 0; j < MAX_CN; ++j) {
                        s0[j] = 0.0f;
                        s1[j] = 0.0f;
                    }
                    for (int k = lane; k < n_items; k += 32) {
                        const int kbx = k / F::ipb;
                        const int iqs = F::step * (k % F::ipb);
                        const auto rw0 = moe_load<TD, kBufAux>(w0, w_rsrc, ro0, kbx, iqs, sgrid);
                        const auto rw1 = moe_load<TD, kBufAux>(w1, w_rsrc, ro1, kbx, iqs, sgrid);
                        moe_sched_barrier();
                        if constexpr (MAX_CN == 8 && (TD == 12 || TD == 13)) {
                            // Sequential u0/u1 in the cold fallback path keeps dn<13,256,8> <= 96 VGPR (full 8 CTAs/WGP!).
                            {
                                const auto u0 = moe_unpack<TD>(rw0);
#pragma unroll
                                for (int j = 0; j < MAX_CN; ++j) {
                                    if (j >= 2 && j >= cn) break;
                                    const block_q8_1* xk = sh + static_cast<uint32_t>(__mul24(j, hb)) + kbx * (F::qk / 32);
                                    const int bq8_offset = 2 * ((iqs / 2) / (QI8_1 / 2));
                                    const int q8_off = (iqs / 2) % 4;
                                    const block_q8_1* b0 = xk + bq8_offset;
                                    const block_q8_1* b1 = b0 + 1;
                                    const float d8_0 = __low2float(b0->ds), d8_1 = __low2float(b1->ds);
                                    const int* q8_0 = reinterpret_cast<const int*>(b0->qs) + q8_off;
                                    const int* q8_1 = reinterpret_cast<const int*>(b1->qs) + q8_off;
                                    const int u00 = q8_0[0], u01 = q8_0[4], u10 = q8_1[0], u11 = q8_1[4];
                                    const int d2_0 = (TD == 12) ? STRATA_DP4A(0x01010101, u01, STRATA_DP4A(0x01010101, u00, 0))
                                                                : STRATA_DP4A(0x01010101, u00, STRATA_DP4A(0x01010101, u01, 0));
                                    const int d2_1 = (TD == 12) ? STRATA_DP4A(0x01010101, u11, STRATA_DP4A(0x01010101, u10, 0))
                                                                : STRATA_DP4A(0x01010101, u10, STRATA_DP4A(0x01010101, u11, 0));
                                    s0[j] += Split<TD>::eval_one(u0, u00, u01, u10, u11, d8_0, d8_1, d2_0, d2_1);
                                    moe_sched_barrier();
                                }
                            }
                            {
                                const auto u1 = moe_unpack<TD>(rw1);
#pragma unroll
                                for (int j = 0; j < MAX_CN; ++j) {
                                    if (j >= 2 && j >= cn) break;
                                    const block_q8_1* xk = sh + static_cast<uint32_t>(__mul24(j, hb)) + kbx * (F::qk / 32);
                                    const int bq8_offset = 2 * ((iqs / 2) / (QI8_1 / 2));
                                    const int q8_off = (iqs / 2) % 4;
                                    const block_q8_1* b0 = xk + bq8_offset;
                                    const block_q8_1* b1 = b0 + 1;
                                    const float d8_0 = __low2float(b0->ds), d8_1 = __low2float(b1->ds);
                                    const int* q8_0 = reinterpret_cast<const int*>(b0->qs) + q8_off;
                                    const int* q8_1 = reinterpret_cast<const int*>(b1->qs) + q8_off;
                                    const int u00 = q8_0[0], u01 = q8_0[4], u10 = q8_1[0], u11 = q8_1[4];
                                    const int d2_0 = (TD == 12) ? STRATA_DP4A(0x01010101, u01, STRATA_DP4A(0x01010101, u00, 0))
                                                                : STRATA_DP4A(0x01010101, u00, STRATA_DP4A(0x01010101, u01, 0));
                                    const int d2_1 = (TD == 12) ? STRATA_DP4A(0x01010101, u11, STRATA_DP4A(0x01010101, u10, 0))
                                                                : STRATA_DP4A(0x01010101, u10, STRATA_DP4A(0x01010101, u11, 0));
                                    s1[j] += Split<TD>::eval_one(u1, u00, u01, u10, u11, d8_0, d8_1, d2_0, d2_1);
                                    moe_sched_barrier();
                                }
                            }
                        } else {
                            const auto u0 = moe_unpack<TD>(rw0);
                            moe_sched_barrier();
                            const auto u1 = moe_unpack<TD>(rw1);
#pragma unroll
                            for (int j = 0; j < MAX_CN; ++j) {
                                if (j >= 2 && j >= cn) break;
                                const block_q8_1* xk = sh + static_cast<uint32_t>(__mul24(j, hb)) + kbx * (F::qk / 32);
                                moe_dot_pair<TD>(u0, u1, xk, iqs, s0[j], s1[j]);
                                moe_sched_barrier();
                            }
                        }
                    }
#pragma unroll
                    for (int j = 0; j < MAX_CN; ++j) {
                        if (j >= 2 && j >= cn) break;
                        const float a = warp_sum(s0[j]);
                        const float b = warp_sum(s1[j]);
                        if (lane == 0) {
                            const int dst = (grp != nullptr) ? static_cast<int>(grp->ent_slot[c0 + j]) : (c0 + j);
                            const size_t dst_off = static_cast<size_t>(static_cast<uint32_t>(__mul24(dst, n_embd)));
                            out[dst_off + r0] = a;
                            if (two) out[dst_off + r1] = b;
                        }
                    }
                }
#else
                if constexpr (MAX_CN == 4) {
                    switch (cn) {
                        case 1: pass(std::integral_constant<int, 1>{}); break;
                        case 2: pass(std::integral_constant<int, 2>{}); break;
                        case 3: pass(std::integral_constant<int, 3>{}); break;
                        default: pass(std::integral_constant<int, 4>{}); break;
                    }
                } else {
                    switch (cn) {
                        case 1: pass(std::integral_constant<int, 1>{}); break;
                        case 2: pass(std::integral_constant<int, 2>{}); break;
                        case 3: pass(std::integral_constant<int, 3>{}); break;
                        case 4: pass(std::integral_constant<int, 4>{}); break;
                        case 5: pass(std::integral_constant<int, 5>{}); break;
                        case 6: pass(std::integral_constant<int, 6>{}); break;
                        case 7: pass(std::integral_constant<int, 7>{}); break;
                        default: pass(std::integral_constant<int, 8>{}); break;
                    }
                }
#endif
            }
        }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
        __builtin_amdgcn_s_setprio(0);
#endif
    }
}

bool fmt_ok(int t) noexcept {
    switch (t) {
        case 8: case 10: case 11: case 12: case 13: case 14:
        case 16: case 17: case 18: case 19: case 21: case 22: case 23: case 29:
            return true;
        default:
            return false;
    }
}

int fmt_qk(int t) noexcept {
    return t == 8 ? 32 : 256;
}

size_t fmt_row_bytes(int t, int n_in) noexcept {
    switch (t) {
        case 8:  return static_cast<size_t>(n_in / 32)  * sizeof(block_q8_0);
        case 10: return static_cast<size_t>(n_in / 256) * sizeof(block_q2_K);
        case 11: return static_cast<size_t>(n_in / 256) * sizeof(block_q3_K);
        case 12: return static_cast<size_t>(n_in / 256) * sizeof(block_q4_K);
        case 13: return static_cast<size_t>(n_in / 256) * sizeof(block_q5_K);
        case 14: return static_cast<size_t>(n_in / 256) * sizeof(block_q6_K);
        case 16: return static_cast<size_t>(n_in / 256) * sizeof(block_iq2_xxs);
        case 17: return static_cast<size_t>(n_in / 256) * sizeof(block_iq2_xs);
        case 18: return static_cast<size_t>(n_in / 256) * sizeof(block_iq3_xxs);
        case 19: return static_cast<size_t>(n_in / 256) * sizeof(block_iq1_s);
        case 21: return static_cast<size_t>(n_in / 256) * sizeof(block_iq3_s);
        case 22: return static_cast<size_t>(n_in / 256) * sizeof(block_iq2_s);
        case 23: return static_cast<size_t>(n_in / 256) * sizeof(block_iq4_xs);
        case 29: return static_cast<size_t>(n_in / 256) * sizeof(block_iq1_m);
        default: return 0;
    }
}

bool use_nt512_now(int n_embd, int n_ff) noexcept {
#if defined(__HIPCC__)
    (void) n_embd; (void) n_ff;
    return false;
#else
    const int ov = g_nt512_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov == 1;
    if (n_embd != 2048 || n_ff != 512) return false;
    static int per_dev[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (per_dev[dev] == 0) {
        int major = 0, minor = 0, mp = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&mp, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess) {
            per_dev[dev] = (mp >= 64 && ((major == 8 && minor == 9) || (major == 12 && minor == 0))) ? 2 : 1;
        } else {
            (void) cudaGetLastError();
            per_dev[dev] = 1;
        }
    }
    return per_dev[dev] == 2;
#endif
}

template <int NT, int MAX_CN = kLdsNt>
void launch_gu(int gu_type, dim3 grid, size_t sh, cudaStream_t s,
               const void* const* table, const int32_t* ids, const PolyMoeGroups* grp,
               size_t up_off, size_t gu_row, const block_q8_1* xq, block_q8_1* hq,
               const float* gate_scale, const float* up_scale,
               float limit, int rr, int n_used, int n_embd, int n_ff) {
#define POLY_GU_CASE(T)                                                                                               \
    case T:                                                                                                           \
        launch_pdl(poly_gu_fused_kernel<T, NT, MAX_CN>, grid, dim3(NT), sh, s, table, ids, grp, up_off, gu_row, xq,   \
                   hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff);                                        \
        break;
    switch (gu_type) {
        POLY_GU_CASE(8)  POLY_GU_CASE(10) POLY_GU_CASE(11) POLY_GU_CASE(12) POLY_GU_CASE(13) POLY_GU_CASE(14)
        POLY_GU_CASE(16) POLY_GU_CASE(17) POLY_GU_CASE(18) POLY_GU_CASE(19) POLY_GU_CASE(21) POLY_GU_CASE(22)
        POLY_GU_CASE(23) POLY_GU_CASE(29)
        default: break;
    }
#undef POLY_GU_CASE
}

#if defined(__HIPCC__)
void launch_gu_kstage(int gu_type, dim3 grid, size_t sh, cudaStream_t s,
                      const void* const* table, const int32_t* ids, const PolyMoeGroups* grp,
                      size_t up_off, size_t gu_row, const block_q8_1* xq, block_q8_1* hq,
                      const float* gate_scale, const float* up_scale,
                      float limit, int rr, int n_used, int n_embd, int n_ff) {
#define POLY_GU_KS_CASE(T)                                                                                            \
    case T:                                                                                                           \
        if constexpr (T == 12 || T == 13) {                                                                           \
            launch_pdl(poly_gu_fused_kernel<T, 512, kLdsNt, true>, grid, dim3(512), sh, s, table, ids, grp, up_off,   \
                       gu_row, xq, hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff);                        \
        } else {                                                                                                      \
            launch_pdl(poly_gu_fused_kernel<T, 256, kLdsNt, true>, grid, dim3(256), sh, s, table, ids, grp, up_off,   \
                       gu_row, xq, hq, gate_scale, up_scale, limit, rr, n_used, n_embd, n_ff);                        \
        }                                                                                                             \
        break;
    switch (gu_type) {
        POLY_GU_KS_CASE(8) POLY_GU_KS_CASE(12) POLY_GU_KS_CASE(13) POLY_GU_KS_CASE(14)
        default: break;
    }
#undef POLY_GU_KS_CASE
}
#endif

template <int NT, int MAX_CN = kLdsNt>
void launch_down(int d_type, dim3 grid, size_t sh, cudaStream_t s,
                 const void* const* table, const int32_t* ids, const PolyMoeGroups* grp,
                 size_t down_off, size_t d_row, const block_q8_1* hq, float* out,
                 int rr, int n_ff, int n_embd) {
#define POLY_DN_CASE(T)                                                                                               \
    case T:                                                                                                           \
        launch_pdl(poly_down_lds_kernel<T, NT, MAX_CN>, grid, dim3(NT), sh, s, table, ids, grp, down_off, d_row, hq,  \
                   out, rr, n_ff, n_embd);                                                                            \
        break;
    switch (d_type) {
        POLY_DN_CASE(8)  POLY_DN_CASE(10) POLY_DN_CASE(11) POLY_DN_CASE(12) POLY_DN_CASE(13) POLY_DN_CASE(14)
        POLY_DN_CASE(16) POLY_DN_CASE(17) POLY_DN_CASE(18) POLY_DN_CASE(19) POLY_DN_CASE(21) POLY_DN_CASE(22)
        POLY_DN_CASE(23) POLY_DN_CASE(29)
        default: break;
    }
#undef POLY_DN_CASE
}

}  // namespace

bool poly_moe_fused_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_POLY_MOE_FUSED");
        return !(v != nullptr && v[0] == '0');
    }();
    return on;
}

bool poly_moe_fused_supported(int gu_type, int d_type, int n_embd, int n_ff) noexcept {
    if (!fmt_ok(gu_type) || !fmt_ok(d_type)) return false;
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    // In HIP auto-mode (STRATA_POLY_MOE_FUSED unset), restrict to K-quant/Q8 types verified clean on ROCm
    // (explicit STRATA_POLY_MOE_FUSED=1 still allows all formats).
    static const bool explicit_on = [] {
        const char* v = std::getenv("STRATA_POLY_MOE_FUSED");
        return v != nullptr && v[0] == '1';
    }();
    auto hip_auto_ok = [](int t) { return t == 8 || t == 10 || t == 11 || t == 12 || t == 13 || t == 14; };
    if (!explicit_on && (!hip_auto_ok(gu_type) || !hip_auto_ok(d_type))) return false;
#endif
    if (n_embd <= 0 || n_embd > 4096 || (n_embd % 32) != 0 || (n_embd % fmt_qk(gu_type)) != 0) return false;
    if (n_ff <= 0 || n_ff > 4096 || (n_ff % 32) != 0 || (n_ff % fmt_qk(d_type)) != 0) return false;
    return true;
}

void poly_moe_fused_set_nt512(int mode) noexcept {
    g_nt512_override.store(mode, std::memory_order_relaxed);
}

void poly_moe_fused_set_force_group(int mode) noexcept {
    g_force_group_override.store(mode, std::memory_order_relaxed);
}

void poly_moe_group_run(const int32_t* ids, int rr, int n_used, void* grp_buf, void* stream) {
    if (!ids || !grp_buf || rr < 1 || rr > kMaxGroupSlots || n_used < 1) return;
    const cudaStream_t s = cs(stream);
    PolyMoeGroups* gbuf = static_cast<PolyMoeGroups*>(grp_buf);
    if (rr <= 64) {
        launch_pdl(poly_moe_group_kernel<64>, dim3(1), dim3(64), 0, s, ids, rr, n_used, gbuf);
    } else if (rr <= 128) {
        launch_pdl(poly_moe_group_kernel<128>, dim3(1), dim3(128), 0, s, ids, rr, n_used, gbuf);
    } else if (rr <= 256) {
        launch_pdl(poly_moe_group_kernel<256>, dim3(1), dim3(256), 0, s, ids, rr, n_used, gbuf);
    } else {
        launch_pdl(poly_moe_group_kernel<512>, dim3(1), dim3(512), 0, s, ids, rr, n_used, gbuf);
    }
    check_launch("poly_moe_group_kernel");
}

bool poly_moe_fused_run(int gu_type, int d_type, const PolyMoeFusedArgs& a, void* stream) {
    if (!poly_moe_fused_supported(gu_type, d_type, a.n_embd, a.n_ff)) return false;
    if (!a.table || !a.ids || !a.xq || !a.hq || !a.out || a.n_tok < 1 || a.n_used < 1) return false;
    const int rr = a.n_tok * a.n_used;
    if (rr < 1 || rr > 65535) return false;

    const cudaStream_t s = cs(stream);
    const int fg = g_force_group_override.load(std::memory_order_relaxed);
    const bool use_grp = (a.grp_buf != nullptr && a.grp_bytes >= sizeof(PolyMoeGroups) && rr <= kMaxGroupSlots) &&
                         (fg == 1 || (fg < 0 && a.n_tok > 1));
    const PolyMoeGroups* grp = nullptr;
    if (use_grp) {
        PolyMoeGroups* gbuf = static_cast<PolyMoeGroups*>(a.grp_buf);
        if (!a.grp_ready) {
            if (rr <= 64) {
                launch_pdl(poly_moe_group_kernel<64>, dim3(1), dim3(64), 0, s, a.ids, rr, a.n_used, gbuf);
            } else if (rr <= 128) {
                launch_pdl(poly_moe_group_kernel<128>, dim3(1), dim3(128), 0, s, a.ids, rr, a.n_used, gbuf);
            } else if (rr <= 256) {
                launch_pdl(poly_moe_group_kernel<256>, dim3(1), dim3(256), 0, s, a.ids, rr, a.n_used, gbuf);
            } else {
                launch_pdl(poly_moe_group_kernel<512>, dim3(1), dim3(512), 0, s, a.ids, rr, a.n_used, gbuf);
            }
            check_launch("poly_moe_group_kernel");
        }
        grp = gbuf;
    }

    const size_t gu_row = fmt_row_bytes(gu_type, a.n_embd);
    const size_t d_row = fmt_row_bytes(d_type, a.n_ff);
    const size_t up_off = a.up_off ? a.up_off : static_cast<size_t>(a.n_ff) * gu_row;
#if defined(__HIPCC__)
    // On RDNA3/3.5 HIP, runtime cn loops avoid 8-way switch VGPR bloat so MAX_CN=4 (C=3..4) and MAX_CN=8 (C>=5)
    // read shared expert weights ONCE across concurrent users (up to 4x DRAM savings in multi-user AR / DFlash2).
    const int chunk_nt = !use_grp ? 1 : (a.n_tok <= 2 ? 2 : (a.n_tok <= 4 ? 4 : kLdsNt));
    // Q4_K/Q5_K KSTAGE at MAX_CN=8 uses 12.0 KiB 6-plane bank-conflict-free LDS (+ 2 KiB res = 14 KiB -> 8 CTAs/WGP).
    // Q8_0/Q6_K KSTAGE at MAX_CN=8 uses 9.0 KiB K-staged Q8_1 LDS (+ 2 KiB res = 11 KiB -> 8 CTAs/WGP).
    const bool kstage_q45 = (chunk_nt == kLdsNt) && (gu_type == 12 || gu_type == 13) &&
                            (a.n_embd >= 1024) && ((a.n_embd % 1024) == 0);
    const bool kstage_q68 = (chunk_nt == kLdsNt) && (gu_type == 8 || gu_type == 14) &&
                            (a.n_embd >= 2048) && ((a.n_embd % 2048) == 0);
    const bool kstage_gu = kstage_q45 || kstage_q68;
    const bool use_6p_gu = !kstage_gu && (gu_type == 12 || gu_type == 13) &&
                           ((a.n_embd & 511) == 0) && (chunk_nt * (a.n_embd >> 9) <= 16);
    const size_t sh_gu = kstage_q45
        ? static_cast<size_t>(16u * 192u * sizeof(uint32_t))
        : kstage_q68
            ? static_cast<size_t>(4) * static_cast<size_t>(a.n_embd / 32) * sizeof(block_q8_1)
            : use_6p_gu
                ? static_cast<size_t>(chunk_nt) * static_cast<size_t>(a.n_embd >> 9) * 192u * sizeof(uint32_t)
                : static_cast<size_t>(chunk_nt) * static_cast<size_t>(a.n_embd / 32) * sizeof(block_q8_1);
    const bool use_6p_dn = (d_type == 12 || d_type == 13) && ((a.n_ff & 511) == 0) &&
                           (chunk_nt * (a.n_ff >> 9) <= 16);
    const bool use_3p_dn = (d_type == 14) && ((a.n_ff & 255) == 0) &&
                           (chunk_nt * (a.n_ff >> 8) <= 16);
    const size_t sh_dn = use_6p_dn
        ? static_cast<size_t>(chunk_nt) * static_cast<size_t>(a.n_ff >> 9) * 192u * sizeof(uint32_t)
        : use_3p_dn
            ? static_cast<size_t>(chunk_nt) * static_cast<size_t>(a.n_ff >> 8) * 96u * sizeof(uint32_t)
            : static_cast<size_t>(chunk_nt) * static_cast<size_t>(a.n_ff / 32) * sizeof(block_q8_1);
#else
    const int chunk_nt = !use_grp ? 1 : (a.n_tok <= 4 ? 4 : kLdsNt);
    const size_t sh_gu = static_cast<size_t>(chunk_nt) * static_cast<size_t>(a.n_embd / 32) * sizeof(block_q8_1);
    const size_t sh_dn = static_cast<size_t>(chunk_nt) * static_cast<size_t>(a.n_ff / 32) * sizeof(block_q8_1);
#endif
    const dim3 grid_gu(static_cast<unsigned>(a.n_ff / 32), static_cast<unsigned>(rr));
    const dim3 grid_dn(static_cast<unsigned>((a.n_embd + kLdsRb - 1) / kLdsRb), static_cast<unsigned>(rr));

    const bool nt512 = use_nt512_now(a.n_embd, a.n_ff);
#if !defined(__HIPCC__)
    if (nt512) {
        launch_gu<512, kLdsNt>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                               static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                               a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
        check_launch("poly_gu_fused_kernel<512>");
        launch_down<512, kLdsNt>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                 static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
        check_launch("poly_down_lds_kernel<512>");
        return true;
    }
#else
    (void) nt512;
#endif
    if (chunk_nt == 1) {
        launch_gu<256, 1>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                          static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                          a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
        check_launch("poly_gu_fused_kernel<256,1>");
        launch_down<256, 1>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                            static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
        check_launch("poly_down_lds_kernel<256,1>");
    } else if (chunk_nt == 2) {
        launch_gu<256, 2>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                          static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                          a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
        check_launch("poly_gu_fused_kernel<256,2>");
        launch_down<256, 2>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                            static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
        check_launch("poly_down_lds_kernel<256,2>");
    } else if (chunk_nt == 4) {
#if defined(__HIPCC__)
        if (use_6p_gu && (gu_type == 12 || gu_type == 13)) {
            if (gu_type == 12) {
                launch_pdl(poly_gu_fused_kernel<12, 512, 4, false>, grid_gu, dim3(512), sh_gu, s, a.table, a.ids, grp, up_off,
                           gu_row, static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                           a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
            } else {
                launch_pdl(poly_gu_fused_kernel<13, 512, 4, false>, grid_gu, dim3(512), sh_gu, s, a.table, a.ids, grp, up_off,
                           gu_row, static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                           a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
            }
            check_launch("poly_gu_fused_kernel<512,4>");
        } else {
            launch_gu<256, 4>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                              static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                              a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
            check_launch("poly_gu_fused_kernel<256,4>");
        }
#else
        launch_gu<256, 4>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                          static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                          a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
        check_launch("poly_gu_fused_kernel<256,4>");
#endif
#if defined(__HIPCC__)
        if ((use_6p_dn || use_3p_dn) && (d_type == 12 || d_type == 13 || d_type == 14)) {
            if (d_type == 12) {
                launch_pdl(poly_down_lds_kernel<12, 512, 4>, grid_dn, dim3(512), sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                           static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
            } else if (d_type == 13) {
                launch_pdl(poly_down_lds_kernel<13, 512, 4>, grid_dn, dim3(512), sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                           static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
            } else {
                launch_pdl(poly_down_lds_kernel<14, 512, 4>, grid_dn, dim3(512), sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                           static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
            }
            check_launch("poly_down_lds_kernel<512,4>");
        } else {
            launch_down<256, 4>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
            check_launch("poly_down_lds_kernel<256,4>");
        }
#else
        launch_down<256, 4>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                            static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
        check_launch("poly_down_lds_kernel<256,4>");
#endif
    } else {
#if defined(__HIPCC__)
        if (kstage_gu) {
            launch_gu_kstage(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                             static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                             a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
            check_launch("poly_gu_fused_kernel<kstage>");
        } else {
            launch_gu<256, kLdsNt>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                                   static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                                   a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
            check_launch("poly_gu_fused_kernel<256,8>");
        }
#else
        launch_gu<256, kLdsNt>(gu_type, grid_gu, sh_gu, s, a.table, a.ids, grp, up_off, gu_row,
                               static_cast<const block_q8_1*>(a.xq), static_cast<block_q8_1*>(a.hq),
                               a.gate_scale, a.up_scale, a.clamp_limit, rr, a.n_used, a.n_embd, a.n_ff);
        check_launch("poly_gu_fused_kernel<256,8>");
#endif
#if defined(__HIPCC__)
        if ((use_6p_dn || use_3p_dn) && (d_type == 12 || d_type == 13 || d_type == 14)) {
            if (d_type == 12) {
                launch_pdl(poly_down_lds_kernel<12, 512, kLdsNt>, grid_dn, dim3(512), sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                           static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
            } else if (d_type == 13) {
                launch_pdl(poly_down_lds_kernel<13, 512, kLdsNt>, grid_dn, dim3(512), sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                           static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
            } else {
                launch_pdl(poly_down_lds_kernel<14, 512, kLdsNt>, grid_dn, dim3(512), sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                           static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
            }
            check_launch("poly_down_lds_kernel<512,8>");
        } else {
            launch_down<256, kLdsNt>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                     static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
            check_launch("poly_down_lds_kernel<256,8>");
        }
#else
        launch_down<256, kLdsNt>(d_type, grid_dn, sh_dn, s, a.table, a.ids, grp, a.down_off, d_row,
                                 static_cast<const block_q8_1*>(a.hq), a.out, rr, a.n_ff, a.n_embd);
        check_launch("poly_down_lds_kernel<256,8>");
#endif
    }
    return true;
}

}  // namespace strata::poly
