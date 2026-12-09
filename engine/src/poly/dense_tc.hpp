// src/poly/dense_tc.hpp - Tensor Core dense prefill GEMM dispatcher:
//  1) W8A8 Q8_0 INT8 Tensor Core GEMM (STRATA_POLY_Q8_TC, prefill_q8_gemm.cu)
//  2) 64x64 Thin Prefill Kernel for narrow BF16/FP16 projections (STRATA_POLY_THIN_PREFILL, Basalt 81c623d4)
//  3) BF16 Tensor Core cuBLAS GEMM for large dense prefill projections (STRATA_POLY_DENSE_TC)
//
// Scratch buffers are allocated lazily with VRAM headroom checks and freed in end_read() so decode
// pays zero VRAM overhead.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

/// One weight matrix segment for DenseTc::thin_gemm() (up to 3 matrices sharing X in 1 launch).
struct ThinSeg {
    const uint16_t* w = nullptr;  ///< BF16 or FP16 weights [n_out, k] (16-byte aligned)
    float* y = nullptr;           ///< FP32 output [t, ldy]
    int n_out = 0;                ///< output rows (1 .. 256)
    int64_t ldy = 0;              ///< output row stride in floats (0 -> n_out)
    float scale = 1.0f;           ///< optional scalar multiplier applied in epilogue
};

class DenseTc {
public:
    DenseTc() noexcept;
    ~DenseTc();
    DenseTc(const DenseTc&) = delete;
    DenseTc& operator=(const DenseTc&) = delete;

    /// True when STRATA_POLY_DENSE_TC is enabled (default ON on SM80+, =0 rolls back).
    static bool enabled() noexcept;

    /// True when STRATA_POLY_THIN_PREFILL is enabled (opt-in default OFF; =1 enables 64x64 thin prefill kernel).
    static bool thin_enabled() noexcept;

    /// Test override for STRATA_POLY_THIN_PREFILL: -1 = read env, 0 = force OFF, 1 = force ON.
    static void thin_override(int mode) noexcept;

    /// Maximum output rows N routed through the 64x64 thin prefill kernel.
    static constexpr int kThinMaxN = 256;

    /// Minimum batch size `n` routed through DenseTc (STRATA_POLY_DENSE_TC_MIN_N, default 128).
    static int min_rows() noexcept;

    /// 64x64 Thin Prefill Kernel (Basalt 81c623d4): 3-stage cp.async.cg, ldmatrix.x4, m16n8k16, 32x32/warp.
    /// Computes Y_s = scale_s * (X * W_s^T) (+ beta * Y_s when beta == 1.0f) for 1..3 matrices sharing X.
    /// Returns false without launching if device is not CUDA SM80+ or operands do not fit.
    static bool thin_gemm(bool f16, const uint16_t* x, const ThinSeg* segs, int nseg,
                          int t, int k, float beta, void* stream);

    /// True when this device (SM80+ CUDA) and matrix geometry/type are eligible for DenseTc.
    bool supported(int ggml_type, int n_in, int n_out, int n) const noexcept;

    /// Computes y[n, n_out] = x[n, n_in] * W[n_out, n_in]^T (alpha = 1.0f; caller applies Dev::scale).
    /// Returns false without modifying `y` if unsupported or VRAM headroom is insufficient.
    bool mul(void* blas, int ggml_type, const void* w, int n_in, int n_out,
             const float* x, float* y, int n, void* stream);

    /// Computes y1 = s1 * (x * W1^T) and y2 = s2 * (x * W2^T), converting/quantizing `x` once.
    /// Returns false without modifying `y1`/`y2` if either matrix is ineligible or VRAM headroom is insufficient.
    bool mul_pair(void* blas,
                  int type1, const void* w1, float scale1, int n_out1,
                  int type2, const void* w2, float scale2, int n_out2,
                  int n_in, const float* x, float* y1, float* y2, int n, void* stream);

    /// Fused 1..3 q8_planes prefill GEMM sharing one quantized activation plane (e.g. Q/K/V or QKV_gate + beta_alpha).
    bool mul_q8_planes_multi(const void* const* ws, const float* scales, const int* n_outs, float* const* ys,
                             int n_seg, int n_in, const float* x, int n, void* stream);

    /// True when any prefill scratch buffer is currently allocated.
    bool has_scratch() const noexcept {
        return x_bf16_ != nullptr || w_bf16_ != nullptr || q8_act_ != nullptr || q8_wscale_ != nullptr;
    }

    /// Frees lazy prefill scratch buffers (called from Engine::end_read() so decode keeps 100% VRAM).
    void release() noexcept;

private:
    bool ensure_x(size_t bytes, void* stream) noexcept;
    bool ensure_w(size_t bytes, void* stream) noexcept;
    bool ensure_q8_act(size_t bytes, void* stream) noexcept;
    bool ensure_q8_wscale(size_t bytes, void* stream) noexcept;
    bool mul_prepared(void* blas, int ggml_type, const void* w, float scale,
                      int n_in, int n_out, float* y, int n, void* stream);

    bool sm80_ = false;
    size_t w_cap_bytes_ = size_t(16) << 20;
    uint16_t* x_bf16_ = nullptr;
    size_t x_bytes_ = 0;
    uint16_t* w_bf16_ = nullptr;
    size_t w_bytes_ = 0;
    void* q8_act_ = nullptr;
    size_t q8_act_bytes_ = 0;
    uint16_t* q8_wscale_ = nullptr;
    size_t q8_wscale_bytes_ = 0;
};

}  // namespace strata::poly
