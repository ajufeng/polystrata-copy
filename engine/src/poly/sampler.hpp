// src/poly/sampler.hpp - token sampling, repetition penalties, and per-request logit_bias (#436) for strata-poly.
#pragma once

#include "engine.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::poly {

struct Sampling {
    float temperature = 0.f;   // 0: the most likely token
    float top_p = 1.f, min_p = 0.f;
    int top_k = 20;            // 0: no limit
    int penalty_last_n = 0;
    float penalty_repeat = 1.f, penalty_freq = 0.f, penalty_present = 0.f;
    unsigned long long seed = 0;
    std::vector<std::pair<int32_t, float>> logit_bias;   ///< per-request (token_id, bias) pairs (#436); <= -100 excludes
};

/// Parse `id:bias,id:bias,...` into `out`. Empty string succeeds with empty `out`.
/// Rejects malformed syntax, negative/overflow IDs, or non-finite biases.
inline bool parse_logit_bias(const char* s, std::vector<std::pair<int32_t, float>>& out) {
    out.clear();
    if (!s || *s == '\0') return true;
    while (*s != '\0') {
        char* end = nullptr;
        const long long id = std::strtoll(s, &end, 10);
        if (end == s || *end != ':' || id < 0 || id > INT32_MAX) {
            out.clear();
            return false;
        }
        s = end + 1;
        const float bias = std::strtof(s, &end);
        if (end == s || !std::isfinite(bias)) {
            out.clear();
            return false;
        }
        out.emplace_back((int32_t) id, bias);
        s = end;
        if (*s == ',') {
            ++s;
            if (*s == '\0') {
                out.clear();
                return false;
            }
        } else if (*s != '\0') {
            out.clear();
            return false;
        }
    }
    return true;
}

// llama.cpp's sampler chain in its default order: logit_bias, penalties, top-k, top-p, min-p, temperature, then the draw.
class Sampler {
public:
    /// pick() is most_likely() of the logits as they are: no temperature, no penalty, and no logit_bias.
    static bool greedy(const Sampling& s) { return s.temperature <= 0.f && !penalizes(s) && s.logit_bias.empty(); }

    int pick(const float* logits, int n_vocab, const Sampling& s, const std::vector<int32_t>& history,
             std::mt19937_64& rng) {
        int32_t greedy_tok = 0;
        if (!build_target_dist(logits, n_vocab, s, history, greedy_tok)) return greedy_tok;
        return cand_[std::discrete_distribution<size_t>(p_.begin(), p_.end())(rng)].id;
    }

    /// Exact Leviathan lossless speculative rejection sampling (Basalt 0a8fc0ca / b8953f40 / #1485).
    /// Computes the exact filtered target distribution p(x) (after logit_bias, repetition/freq/presence penalties,
    /// top_k, top_p, min_p, temperature), accepts `draft_token` with probability min(1, p(d) / q(d)), and on
    /// rejection draws `tok_out` from the exact residual distribution proportional to max(0, p(x) - q(x)).
    /// Works identically for multi-candidate DFlash2 proposals (q_n <= 16) and one-hot MTP/lookup proposals
    /// (q_n == 1 with q_ids[0] == draft_token, q_p[0] == 1.0f, or q_ids == nullptr).
    /// Returns true if `draft_token` was accepted (and sets `tok_out = draft_token`), false on rejection (setting
    /// `tok_out` to the exact residual-sampled replacement token).
    bool verify_leviathan(const float* logits, int n_vocab, const Sampling& s, const std::vector<int32_t>& history,
                          std::mt19937_64& rng, int32_t draft_token, const int32_t* q_ids, const float* q_p, int q_n,
                          int32_t& tok_out) {
        int32_t greedy_tok = 0;
        if (!build_target_dist(logits, n_vocab, s, history, greedy_tok)) {
            tok_out = greedy_tok;
            return tok_out == draft_token;
        }

        // Normalize proposal distribution q in double precision (merging any duplicate ids).
        // Fast stack path for q_n <= 32 (covers both MTP one-hot q_n==1 and DFlash2 q_n==16 with zero heap alloc).
        constexpr int kSmallQ = 32;
        int32_t q_small_id[kSmallQ];
        double q_small_p[kSmallQ];
        int q_cnt = 0;
        double q_sum = 0.0;
        bool use_q_map = false;
        int32_t q_min_id = INT32_MAX, q_max_id = -1;

        if (q_ids != nullptr && q_p != nullptr && q_n > 0) {
            if (q_n <= kSmallQ) {
                for (int j = 0; j < q_n; ++j) {
                    const int32_t id = q_ids[j];
                    const float qp = q_p[j];
                    if (id < 0 || id >= n_vocab || !(qp > 0.f) || !std::isfinite(qp)) continue;
                    q_sum += (double) qp;
                    int at = -1;
                    for (int m = 0; m < q_cnt; ++m) {
                        if (q_small_id[m] == id) {
                            at = m;
                            break;
                        }
                    }
                    if (at >= 0) {
                        q_small_p[at] += (double) qp;
                    } else {
                        q_small_id[q_cnt] = id;
                        q_small_p[q_cnt] = (double) qp;
                        ++q_cnt;
                        if (id < q_min_id) q_min_id = id;
                        if (id > q_max_id) q_max_id = id;
                    }
                }
            } else {
                use_q_map = true;
                q_map_.clear();
                for (int j = 0; j < q_n; ++j) {
                    const int32_t id = q_ids[j];
                    const float qp = q_p[j];
                    if (id < 0 || id >= n_vocab || !(qp > 0.f) || !std::isfinite(qp)) continue;
                    q_sum += (double) qp;
                    q_map_[id] += (double) qp;
                    if (id < q_min_id) q_min_id = id;
                    if (id > q_max_id) q_max_id = id;
                }
            }
        }

        // Fall back to one-hot q = delta(draft_token) when caller passed null/empty q (MTP / lookup path).
        if (!(q_sum > 0.0) || !std::isfinite(q_sum)) {
            use_q_map = false;
            q_cnt = 0;
            if (draft_token >= 0 && draft_token < n_vocab) {
                q_small_id[0] = draft_token;
                q_small_p[0] = 1.0;
                q_cnt = 1;
                q_min_id = q_max_id = draft_token;
            }
        } else {
            const double inv_q = 1.0 / q_sum;
            if (use_q_map) {
                for (auto& kv : q_map_) kv.second *= inv_q;
            } else {
                for (int m = 0; m < q_cnt; ++m) q_small_p[m] *= inv_q;
            }
        }

        // Look up p(draft_token) and q(draft_token) for the exact acceptance test min(1, p(d) / q(d)).
        double p_d = 0.0;
        for (size_t i = 0; i < cand_.size(); ++i) {
            if (cand_[i].id == draft_token) {
                p_d = p_[i];
                break;
            }
        }
        double q_d = 0.0;
        if (use_q_map) {
            auto it = q_map_.find(draft_token);
            if (it != q_map_.end()) q_d = it->second;
        } else {
            for (int m = 0; m < q_cnt; ++m) {
                if (q_small_id[m] == draft_token) {
                    q_d = q_small_p[m];
                    break;
                }
            }
        }

        const double u_acc = std::generate_canonical<double, 53>(rng);
        if (q_d > 0.0 && p_d > 0.0 && (p_d >= q_d || u_acc * q_d < p_d)) {
            tok_out = draft_token;
            return true;
        }

        // Rejection: draw exact replacement token from residual proportional to max(0, p(x) - q(x)).
        res_.resize(cand_.size());
        double res_sum = 0.0;
        if (!use_q_map && q_cnt == 1) {
            const int32_t qid0 = q_small_id[0];
            const double qp0 = q_small_p[0];
            for (size_t i = 0; i < cand_.size(); ++i) {
                const double r = (cand_[i].id == qid0) ? std::max(0.0, p_[i] - qp0) : p_[i];
                res_[i] = r;
                res_sum += r;
            }
        } else if (!use_q_map) {
            for (size_t i = 0; i < cand_.size(); ++i) {
                const int32_t id = cand_[i].id;
                double qx = 0.0;
                if (id >= q_min_id && id <= q_max_id) {
                    for (int m = 0; m < q_cnt; ++m) {
                        if (q_small_id[m] == id) {
                            qx = q_small_p[m];
                            break;
                        }
                    }
                }
                const double r = std::max(0.0, p_[i] - qx);
                res_[i] = r;
                res_sum += r;
            }
        } else {
            for (size_t i = 0; i < cand_.size(); ++i) {
                const int32_t id = cand_[i].id;
                double qx = 0.0;
                if (id >= q_min_id && id <= q_max_id) {
                    auto it = q_map_.find(id);
                    if (it != q_map_.end()) qx = it->second;
                }
                const double r = std::max(0.0, p_[i] - qx);
                res_[i] = r;
                res_sum += r;
            }
        }

        if (!(res_sum > 0.0) || !std::isfinite(res_sum)) {
            // Degenerate numerical tie where p == q everywhere; sample directly from p_.
            tok_out = cand_[std::discrete_distribution<size_t>(p_.begin(), p_.end())(rng)].id;
            return false;
        }

        const double target = std::generate_canonical<double, 53>(rng) * res_sum;
        double cum = 0.0;
        size_t pick_idx = 0;
        size_t last_pos = 0;
        bool picked = false;
        for (size_t i = 0; i < res_.size(); ++i) {
            if (res_[i] > 0.0) {
                last_pos = i;
                cum += res_[i];
                if (!picked && target < cum) {
                    pick_idx = i;
                    picked = true;
                    break;
                }
            }
        }
        tok_out = cand_[picked ? pick_idx : last_pos].id;
        return false;
    }

private:
    struct Cand {
        float logit;
        int id;
    };

    /// Builds filtered target distribution in `cand_` / `p_`.
    /// Returns false when `s.temperature <= 0.f` (writing greedy argmax into `greedy_tok`).
    bool build_target_dist(const float* logits, int n_vocab, const Sampling& s, const std::vector<int32_t>& history,
                           int32_t& greedy_tok) {
        const bool biased = !s.logit_bias.empty();
        const bool pen = penalizes(s);
        if (biased || pen) {
            pen_.assign(logits, logits + n_vocab);
            if (biased) apply_logit_bias(s);
            if (pen) penalize(s, history);
            logits = pen_.data();
        }
        if (s.temperature <= 0.f) {
            greedy_tok = (int32_t) most_likely(logits, n_vocab);
            return false;
        }

        // The k best, the best first and of equals the lower id.  A token is a candidate only when it beats the
        // worst of the k so far, which is the heap's first; most of a vocabulary never does.
        auto by_logit = [](const Cand& a, const Cand& b) { return a.logit != b.logit ? a.logit > b.logit : a.id < b.id; };
        const size_t k = s.top_k > 0 ? std::min((size_t) s.top_k, (size_t) n_vocab) : (size_t) n_vocab;
        cand_.resize(k);
        if (k == (size_t) n_vocab) {
            for (int i = 0; i < n_vocab; ++i) cand_[(size_t) i] = {logits[i], i};
            std::sort(cand_.begin(), cand_.end(), by_logit);
        } else {
            for (int i = 0; i < (int) k; ++i) cand_[(size_t) i] = {logits[i], i};
            std::make_heap(cand_.begin(), cand_.end(), by_logit);
            float worst = cand_.front().logit;
            int i = (int) k;
            // 8-wide branchless fast-skip (IEEE-754 NaN-safe; bit-identical tie-breaking to scalar scan).
            for (; i + 8 <= n_vocab; i += 8) {
                const float* p = logits + i;
                const int any = (int) (p[0] > worst) | (int) (p[1] > worst) | (int) (p[2] > worst) |
                                (int) (p[3] > worst) | (int) (p[4] > worst) | (int) (p[5] > worst) |
                                (int) (p[6] > worst) | (int) (p[7] > worst);
                if (!any) continue;
                for (int j = 0; j < 8; ++j) {
                    const float v = p[j];
                    if (v > worst) {
                        std::pop_heap(cand_.begin(), cand_.end(), by_logit);
                        cand_.back() = {v, i + j};
                        std::push_heap(cand_.begin(), cand_.end(), by_logit);
                        worst = cand_.front().logit;
                    }
                }
            }
            for (; i < n_vocab; ++i) {
                const float v = logits[i];
                if (v > worst) {
                    std::pop_heap(cand_.begin(), cand_.end(), by_logit);
                    cand_.back() = {v, i};
                    std::push_heap(cand_.begin(), cand_.end(), by_logit);
                    worst = cand_.front().logit;
                }
            }
            std::sort_heap(cand_.begin(), cand_.end(), by_logit);
        }

        if (s.top_p < 1.f) {
            softmax();
            double cum = 0.0;
            size_t keep = cand_.size();
            for (size_t i = 0; i < cand_.size(); ++i) {
                cum += p_[i];
                if (cum >= s.top_p) {
                    keep = i + 1;
                    break;
                }
            }
            cand_.resize(keep);
        }
        if (s.min_p > 0.f) {
            const float floor = cand_[0].logit + std::log(s.min_p);
            size_t keep = 1;
            while (keep < cand_.size() && cand_[keep].logit >= floor) ++keep;
            cand_.resize(keep);
        }
        for (Cand& c : cand_) c.logit /= s.temperature;
        softmax();
        return true;
    }

    static bool penalizes(const Sampling& s) {
        return s.penalty_last_n != 0 &&
               (s.penalty_repeat != 1.f || s.penalty_freq != 0.f || s.penalty_present != 0.f);
    }

    // on pen_, the logits' copy (before penalties, matching docs/LOGIT_BIAS.md)
    void apply_logit_bias(const Sampling& s) {
        for (const auto& [id, bias] : s.logit_bias) {
            if (id < 0 || (size_t) id >= pen_.size() || !std::isfinite(bias)) continue;
            pen_[(size_t) id] = (bias <= -100.f) ? -INFINITY : (pen_[(size_t) id] + bias);
        }
    }

    // on pen_, the logits' copy
    void penalize(const Sampling& s, const std::vector<int32_t>& history) {
        const size_t n = s.penalty_last_n < 0 ? history.size() : std::min(history.size(), (size_t) s.penalty_last_n);
        seen_.clear();
        for (size_t i = history.size() - n; i < history.size(); ++i) {
            const int32_t id = history[i];
            if (id >= 0 && (size_t) id < pen_.size()) ++seen_[id];
        }
        for (const auto& [id, count] : seen_) {
            float& l = pen_[(size_t) id];
            l = l <= 0.f ? l * s.penalty_repeat : l / s.penalty_repeat;
            l -= (float) count * s.penalty_freq + s.penalty_present;
        }
    }

    void softmax() {
        p_.resize(cand_.size());
        float mx = cand_[0].logit;
        for (const Cand& c : cand_) mx = std::max(mx, c.logit);
        double sum = 0.0;
        if (std::isfinite(mx)) {
            for (size_t i = 0; i < cand_.size(); ++i) sum += p_[i] = std::exp((double) (cand_[i].logit - mx));
        }
        if (!(sum > 0.0) || !std::isfinite(sum)) {
            const double u = 1.0 / (double) cand_.size();
            for (double& p : p_) p = u;
            return;
        }
        for (double& p : p_) p /= sum;
    }

    std::vector<Cand> cand_;
    std::vector<float> pen_;
    std::vector<double> p_;
    std::vector<double> res_;
    std::unordered_map<int32_t, int> seen_;
    std::unordered_map<int32_t, double> q_map_;
};

}  // namespace strata::poly
