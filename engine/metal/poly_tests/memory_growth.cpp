#include "engine.hpp"
#include "inkling2.hpp"
#include "qwen35.hpp"
#include "qwen4.hpp"
#include "runtime.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/kernels.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>
#include <unistd.h>

namespace g = strata::gpu;
using strata::poly::Layer;
static void ck(g::Error e) { if (e != g::kSuccess) throw std::runtime_error(g::error_string(e)); }
static void require(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }
static constexpr uint32_t kTestQ8_0 = 8; // GGML_TYPE_Q8_0

// Exercise the real engine allocation, sequence and graph machinery without a model or memory-pressure
// dependency. Only the host-memory reading and architecture-specific operations are replaced.
class MemoryEngine final : public strata::poly::Engine {
public:
    std::optional<uint64_t> host = uint64_t(64) << 30;
    std::optional<uint64_t> small_host;
    uint64_t total_ram = uint64_t(64) << 30;
    std::optional<size_t> mock_metal_used;
    bool fail_rebind = false;
    bool mock_cache = false;
    bool supports_card_cache_bias = false;
    unsigned resizes = 0;
    size_t resized_to = 0;
    void *key = nullptr, *value = nullptr, *ring = nullptr;
    std::vector<uint8_t> dummy_exp_backing;

    explicit MemoryEngine(bool balanced = true, bool whole = false) {
        opt_.metal_balanced = balanced;
        opt_.kv_grow = !whole;
        opt_.max_context = 12288;
        opt_.gpu_experts = false;
        g::Stream stream; ck(g::stream_create(&stream)); st_ = stream;
        state_n_ = 4;
        state_ = static_cast<float*>(dmalloc(16, "test state"));
        layers_.resize(1);
        alloc_caches(); cover(1); seqs_.resize(1);
    }
    void grow(int64_t rows) { cover(rows); }
    size_t capacity() const { return bufs_[0].capacity; }
    size_t allocations() const { return dev_allocs_.size(); }
    int64_t covered() const { return kv_rows_; }
    size_t headroom() { return metal_host_headroom(); }
    size_t host_reserve() const { return metal_host_reserve(); }
    size_t small_cap() const { return metal_small_ram_cap(); }
    static std::optional<uint64_t> eval_small_ram_vm(std::optional<uint64_t> file_backed,
                                                     uint64_t total,
                                                     uint64_t wired,
                                                     uint64_t reclaim) {
        return metal_small_ram_avail_from_vm(file_backed, total, wired, reclaim);
    }
    void set_cache_bytes(size_t b) { metal_cache_bytes_ = b; }
    void policy_fixture() {
        mock_cache = true; opt_.gpu_experts = true; n_moe_ = 1; n_expert_ = 2;
        cached_ = 0; metal_cache_bytes_ = size_t(1) << 20;
    }
    bool mind() { return metal_mind_memory(); }
    void freeze_policy() { freeze_experts_ = true; }
    void small_cache_fill_fixture(int n_exp, size_t mat_bytes) {
        const auto path = std::filesystem::temp_directory_path() /
                          ("poly-metal-small-cache-" + std::to_string(getpid()) + ".gguf");
        const uint64_t header[] = {(uint64_t(3) << 32) | 0x46554747, 0, 0, 0};
        { std::ofstream out(path, std::ios::binary); out.write(reinterpret_cast<const char*>(header), sizeof(header)); }
        try { gg_ = std::make_unique<strata::poly::Shards>(path.string()); }
        catch (...) { std::filesystem::remove(path); throw; }
        std::filesystem::remove(path);
        opt_.gpu_experts = true;
        opt_.expert_swaps = 0;
        n_moe_ = 1;
        n_expert_ = n_exp;
        cached_ = 0;
        exp_at_ = 0;
        scratch_at_ = 0;
        recorded_ = false;
        metal_cache_limit_ = SIZE_MAX;
        metal_cache_bytes_ = 0;
        dummy_exp_backing.assign((size_t) n_exp * mat_bytes, 0);
        Layer& L = layers_[0];
        L.moe = true;
        L.gu_type = L.u_type = L.d_type = kTestQ8_0;
        L.gu_bytes = L.u_bytes = L.d_bytes = mat_bytes;
        L.gu_stride = L.u_stride = mat_bytes;
        L.exp_gate = dummy_exp_backing.data();
        L.exp_up = dummy_exp_backing.data();
        L.exp_down = dummy_exp_backing.data();
        L.slot.assign((size_t) n_exp, nullptr);
        use_.assign((size_t) n_exp, 0);
        fill_expert_cache();
    }
    void fill(unsigned char byte) {
        for (const auto& b : bufs_) ck(g::memset_async(b.p, byte, b.capacity, static_cast<g::Stream>(st_)));
        ck(g::stream_synchronize(static_cast<g::Stream>(st_)));
    }
    void check_prefix(size_t key_bytes, unsigned char byte) {
        std::vector<unsigned char> result(key_bytes);
        ck(g::memcpy_sync(result.data(), key, result.size(), g::kDeviceToHost));
        require(std::all_of(result.begin(), result.end(), [=](auto v) { return v == byte; }), "old KV contents changed");
        result.resize(17);
        ck(g::memcpy_sync(result.data(), ring, result.size(), g::kDeviceToHost));
        require(std::all_of(result.begin(), result.end(), [=](auto v) { return v == byte; }), "fixed ring changed");
    }
    void add_sequence() {
        seqs_.resize(2); park_bound(); bound_ = 1; pos_ = kv_rows_ = kv_reach_ = 0;
        state_ = static_cast<float*>(dmalloc(16, "test sequence state"));
        alloc_caches(); cover(1); park_bound(); take_bound(0);
    }
    void select(int seq) { hold(seq); }
    void set_position(int64_t pos) { pos_ = pos; }
    void check_other_capacity() {
        bool rejected = false;
        try { (void) seq_buf(1, static_cast<char*>(key) + 5000 * 8); }
        catch (const std::logic_error&) { rejected = true; }
        require(rejected, "seq_buf accepted an offset past destination allocation");
    }
    void cache_graph(void* resource = nullptr) {
        auto s = static_cast<g::Stream>(st_);
        g::Graph graph; g::GraphExec exec;
        ck(g::begin_capture(s)); ck(g::memset_async(resource ? resource : key, 9, 8, s)); ck(g::end_capture(s, &graph));
        ck(g::graph_instantiate(&exec, graph)); ck(g::graph_destroy(graph)); graphs_.push_back(exec);
        auto& l = layers_[0];
        l.heads = l.shared = l.tail = l.card_moe = {exec}; l.rows_heads[{1}] = exec;
        passes_[{1}] = exec; tail_ = exec;
        for (auto& q : seqs_) { q.heads = {{exec}}; q.passes[{1}] = exec; q.tail = exec; }
    }
    void check_graphs_empty() {
        require(graphs_.empty() && passes_.empty() && !tail_, "engine graph survived relocation");
        const auto& l = layers_[0];
        require(l.heads.empty() && l.shared.empty() && l.tail.empty() && l.card_moe.empty() && l.rows_heads.empty(),
                "layer graph survived relocation");
        for (const auto& q : seqs_) require(q.heads.empty() && q.passes.empty() && !q.tail, "parked graph survived relocation");
    }
    void freeze_with_cache() {
        exp_ = static_cast<uint8_t*>(dmalloc(256, "test frozen expert allocation"));
        metal_cache_bytes_ = 256; freeze_experts_ = true;
    }
    void set_cache_bias(float b) { opt_.cache_bias = b; }
    bool test_bell_on(int n) const { return bell_on(n); }
    bool test_picks_like_alone() const { return picks_like_alone(); }
    bool card_cache_bias() const override { return supports_card_cache_bias; }
    void picks_fixture() {
        n_used_ = 4;
        opt_.dump = false;
        h_wts_ = static_cast<float*>(hmalloc(16 * sizeof(float), "test h_wts"));
        d_slots_ = static_cast<void**>(dmalloc(4 * sizeof(void*), "test slots"));
    }
    void legacy_cache_fixture() {
        // A valid empty GGUF supplies only the file-size query in fill_expert_cache(); no weights are loaded.
        const auto path = std::filesystem::temp_directory_path() /
                          ("poly-metal-memory-growth-" + std::to_string(getpid()) + ".gguf");
        const uint64_t header[] = {(uint64_t(3) << 32) | 0x46554747, 0, 0, 0};
        { std::ofstream out(path, std::ios::binary); out.write(reinterpret_cast<const char*>(header), sizeof(header)); }
        try { gg_ = std::make_unique<strata::poly::Shards>(path.string()); }
        catch (...) { std::filesystem::remove(path); throw; }
        std::filesystem::remove(path);
        opt_.gpu_experts = true; n_moe_ = n_expert_ = cached_ = 1;
        exp_ = static_cast<uint8_t*>(dmalloc(1024, "test legacy expert allocation"));
        metal_cache_bytes_ = 1024; layers_[0].slot = {exp_};
        cache_graph(exp_);
    }
protected:
    std::optional<uint64_t> metal_host_available() const override { return host; }
    std::optional<uint64_t> metal_small_ram_host_avail() const override { return small_host ? small_host : host; }
    uint64_t metal_host_total_bytes() const override { return total_ram; }
    size_t metal_current_allocated_bytes() const override {
        return mock_metal_used ? *mock_metal_used : Engine::metal_current_allocated_bytes();
    }
    void metal_resize_cache(size_t limit) override {
        if (!mock_cache) { Engine::metal_resize_cache(limit); return; }
        ++resizes; resized_to = limit; metal_cache_bytes_ = limit;
    }
    void alloc_caches() override {
        key = kv_alloc(8, 1);
        if (fail_rebind && again_ != SIZE_MAX) { fail_rebind = false; throw std::runtime_error("injected rebind failure"); }
        value = kv_alloc(4, 2);
        ring = seq_alloc(17, "test fixed ring");
    }
    void load_geometry() override {}
    void load_layer(int) override {}
    size_t recurrent_floats() const override { return 4; }
    size_t card_row_bytes() const override { return 10; }
    void save_card_rows(int64_t, int64_t, uint8_t*) override {}
    void load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) override {}
    void assign_scratch() override {}
    int widest() const override { return 1; }
    int streams() const override { return 1; }
    void layer_head(Layer&, int, int) override {}
    void layer_tail(Layer&, int, int) override {}
    void output_rows(int, int, float*) override {}
    void route(int, const float*, int32_t, int*, float*, float*) const override {}
    void moe_shared(const Layer&, int, int) override {}
    void save_layer(int, int64_t, uint8_t*) override {}
};

// Standalone harness verifying Qwen4/Qwen35-style slots_moved() + route_card() gate=4 parity against
// Engine::route_cached(), cache_bias == 0 non-allocation, prompt-batch & all_cached() fallbacks, and
// in-place cache_b_ updates with Metal graph replay across dynamic expert swaps.
class CacheBiasRouteEngine final : public strata::poly::Engine {
public:
    static constexpr int kLayers = 2;
    static constexpr int kExperts = 16;
    static constexpr int kUsed = 4;
    static constexpr int kMaxRows = strata::poly::kStageRows;

    CacheBiasRouteEngine() {
        g::Stream stream; ck(g::stream_create(&stream)); st_ = stream;
        n_layer_ = kLayers;
        n_moe_ = kLayers;
        n_expert_ = kExperts;
        n_used_ = kUsed;
        layers_.resize(kLayers);
        for (int il = 0; il < kLayers; ++il) {
            layers_[il].moe = true;
            layers_[il].slot.assign(kExperts, nullptr);
        }
        dummy_slot_ = static_cast<uint8_t*>(dmalloc(64, "test dummy slot"));
        rl_ = static_cast<float*>(dmalloc(size_t(kMaxRows) * kExperts * sizeof(float), "test rl"));
        d_ids_ = static_cast<int32_t*>(dmalloc(size_t(kMaxRows) * kUsed * sizeof(int32_t), "test d_ids"));
        d_wts_ = static_cast<float*>(dmalloc(size_t(kMaxRows) * kUsed * sizeof(float), "test d_wts"));
        set_cached_ranges({{0, 4}, {4, 8}});
    }

    bool card_cache_bias() const override { return true; }
    const float* cache_bias_ptr() const { return cache_b_; }

    void set_cache_bias(float cb) {
        opt_.cache_bias = cb;
        if (cb > 0.f) bias_rl_.assign(kExperts, 0.f);
        else bias_rl_.clear();
    }

    void set_cached_ranges(const std::vector<std::pair<int, int>>& ranges) {
        cached_ = 0;
        for (int il = 0; il < kLayers; ++il) {
            std::fill(layers_[il].slot.begin(), layers_[il].slot.end(), nullptr);
            for (int e = ranges[il].first; e < ranges[il].second; ++e) {
                layers_[il].slot[e] = dummy_slot_;
                ++cached_;
            }
        }
    }

    void notify_slots_moved() { slots_moved(); }

    void upload_logits(const std::vector<float>& logits) {
        h2d(rl_, logits.data(), logits.size() * sizeof(float));
        sync_st("test logits");
    }

    void run_gpu_route(int il, int n, std::vector<int32_t>& ids, std::vector<float>& w) {
        require(route_card(il, n, d_ids_, d_wts_), "route_card returned false");
        sync_st("test route_card");
        read_outputs(n, ids, w);
    }

    g::GraphExec capture_gpu_route(int il, int n) {
        auto s = static_cast<g::Stream>(st_);
        g::Graph graph;
        g::GraphExec exec;
        ck(g::begin_capture(s));
        require(route_card(il, n, d_ids_, d_wts_), "route_card returned false during capture");
        ck(g::end_capture(s, &graph));
        ck(g::graph_instantiate(&exec, graph));
        ck(g::graph_destroy(graph));
        return exec;
    }

    void replay_gpu_route(g::GraphExec exec, int n, std::vector<int32_t>& ids, std::vector<float>& w) {
        ck(g::graph_launch(exec, static_cast<g::Stream>(st_)));
        sync_st("test route_card replay");
        read_outputs(n, ids, w);
    }

    void run_cpu_route(int il, const std::vector<float>& logits, int n, bool use_cached,
                       std::vector<int32_t>& ids, std::vector<float>& w) {
        ids.assign(size_t(n) * kUsed, -1);
        w.assign(size_t(n) * kUsed, 0.f);
        std::vector<float> tmp(2 * kExperts, 0.f);
        for (int r = 0; r < n; ++r) {
            const float* row = logits.data() + size_t(r) * kExperts;
            int* rid = ids.data() + size_t(r) * kUsed;
            float* rw = w.data() + size_t(r) * kUsed;
            if (use_cached) route_cached(layers_[il], il, row, -1, rid, rw, tmp.data());
            else route(il, row, -1, rid, rw, tmp.data());
        }
    }

protected:
    void slots_moved() override {
        if (!(opt_.cache_bias > 0.f)) return;
        const size_t ne = (size_t) n_expert_;
        std::vector<float> b(layers_.size() * ne, 0.f);
        for (size_t il = 0; il < layers_.size(); ++il) {
            const Layer& L = layers_[il];
            if (!L.moe) continue;
            const size_t nslot = std::min(ne, L.slot.size());
            for (size_t e = 0; e < nslot; ++e)
                if (L.slot[e]) b[il * ne + e] = opt_.cache_bias;
        }
        if (!cache_b_) cache_b_ = static_cast<float*>(dmalloc(b.size() * sizeof(float), "test cache_b"));
        h2d(cache_b_, b.data(), b.size() * sizeof(float));
        sync_st("cache bias");
    }

    bool route_card(int il, int n, int32_t* ids, float* w) override {
        if (opt_.cache_bias > 0.f && cache_b_ && !all_cached() && n < strata::poly::kStageRows) {
            strata::poly::route_rows(rl_, n_expert_, n_used_, n, strata::poly::kGateSoftmaxLogitAdd, 1.f,
                                     cache_b_ + (size_t) il * n_expert_, nullptr, true, 0.f, ids, w, st_);
            return true;
        }
        strata::poly::route_rows(rl_, n_expert_, n_used_, n, 0, 1.f, nullptr, nullptr, true, 0.f, ids, w, st_);
        return true;
    }

    void route(int, const float* logits, int32_t, int* ids, float* w, float* tmp) const override {
        float* probs = tmp;
        float mx = logits[0];
        for (int e = 1; e < n_expert_; ++e) mx = std::max(mx, logits[e]);
        double all = 0.0;
        for (int e = 0; e < n_expert_; ++e) all += probs[e] = std::exp(logits[e] - mx);
        const float inv = float(1.0 / all);
        float sum = 0.f;
        for (int k = 0; k < n_used_; ++k) {
            int best = 0;
            for (int e = 1; e < n_expert_; ++e)
                if (probs[e] > probs[best]) best = e;
            ids[k] = best;
            w[k] = probs[best] * inv;
            sum += w[k];
            probs[best] = -1.f;
        }
        const float denom = std::max(sum, 6.103515625e-5f);
        for (int k = 0; k < n_used_; ++k) w[k] /= denom;
    }

    void load_geometry() override {}
    void load_layer(int) override {}
    size_t recurrent_floats() const override { return 0; }
    size_t card_row_bytes() const override { return 0; }
    void save_card_rows(int64_t, int64_t, uint8_t*) override {}
    void load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) override {}
    void alloc_caches() override {}
    void assign_scratch() override {}
    int widest() const override { return 1; }
    int streams() const override { return 1; }
    void layer_head(Layer&, int, int) override {}
    void layer_tail(Layer&, int, int) override {}
    void output_rows(int, int, float*) override {}
    void moe_shared(const Layer&, int, int) override {}
    void save_layer(int, int64_t, uint8_t*) override {}

private:
    void read_outputs(int n, std::vector<int32_t>& ids, std::vector<float>& w) {
        ids.resize(size_t(n) * kUsed);
        w.resize(size_t(n) * kUsed);
        ck(g::memcpy_sync(ids.data(), d_ids_, ids.size() * sizeof(int32_t), g::kDeviceToHost));
        ck(g::memcpy_sync(w.data(), d_wts_, w.size() * sizeof(float), g::kDeviceToHost));
    }

    uint8_t* dummy_slot_ = nullptr;
    float* cache_b_ = nullptr;
};

// Minimal Engine subclass verifying frequency-aware gradual shrink_host_ram(target_bytes) and Metal
// unified-memory direct zero-blit Engine::stage().
class HostShrinkEngine final : public strata::poly::Engine {
public:
    static constexpr int kExperts = 6;
    static constexpr size_t kMatBytes = size_t(64) << 10;   // 64 KiB per matrix (4 macOS pages)
    static constexpr size_t kExpBytes = 3 * kMatBytes;      // 192 KiB per expert

    HostShrinkEngine() {
        opt_.gpu_experts = true;
        opt_.ram_experts_mib = -2;
        n_embd_ = 64;
        n_ff_exp_ = 64;
        n_expert_ = kExperts;
        n_used_ = 2;
        n_layer_ = 1;
        n_moe_ = 1;
        lo_ = 0;
        hi_ = 1;
        g::Stream stream; ck(g::stream_create(&stream)); st_ = stream;
        workers_ = std::make_shared<strata::poly::Workers>(2);

        backing_.resize((size_t) kExperts * kExpBytes);
        for (int e = 0; e < kExperts; ++e) {
            std::memset(backing_.data() + (size_t) e * kMatBytes, 0x10 + e, kMatBytes);
            std::memset(backing_.data() + (size_t) (kExperts + e) * kMatBytes, 0x30 + e, kMatBytes);
            std::memset(backing_.data() + (size_t) (2 * kExperts + e) * kMatBytes, 0x50 + e, kMatBytes);
        }

        layers_.resize(1);
        Layer& L = layers_[0];
        L.moe = true;
        L.gu_type = L.u_type = L.d_type = kTestQ8_0;
        L.gu_bytes = L.u_bytes = L.d_bytes = kMatBytes;
        L.gu_stride = L.u_stride = kMatBytes;
        L.gu_step = L.gu2();
        L.exp_gate = backing_.data();
        L.exp_up = backing_.data() + (size_t) kExperts * kMatBytes;
        L.exp_down = backing_.data() + (size_t) (2 * kExperts) * kMatBytes;
        L.slot.assign(kExperts, nullptr);
        L.slot[4] = static_cast<uint8_t*>(dmalloc(256, "test vram slot"));   // VRAM-cached: must never be dropped

        // Distinct scores: coldest -> hottest among droppable {0..3}: e=2 (0.005), e=1 (0.2), e=3 (2.0), e=0 (5.01).
        // e=4 is VRAM-cached and e=5 is locked (both have score 0.0f so any bug ignoring slot/locked would pick them first).
        recent_ = {5.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f};
        use_ = {10, 200, 5, 0, 0, 0};
        locked_ = {0, 0, 0, 0, 0, 1};
        locks_ready_.store(true, std::memory_order_release);

        stage_bytes_ = 2 * kExpBytes;
        stage_ = static_cast<uint8_t*>(dmalloc(stage_bytes_ + 256 + strata::poly::kTail, "test stage"));
        seqs_.resize(1);
    }

    bool pages_dropped_latched() const { return host_pages_dropped_; }
    bool host_dropped_empty() const { return host_dropped_.empty(); }
    uint8_t dropped_at(int e) const {
        return (size_t) e < host_dropped_.size() ? host_dropped_[(size_t) e] : 0;
    }
    void set_kept_all() { kept_.assign(kExperts, 1); }
    void clear_kept() { kept_.clear(); }
    void mark_reused(int il, size_t e) { clear_host_dropped(il, e); }
    void run_stage(const int32_t* experts, int m) {
        std::memset(g::host_view(stage_), 0xAA, stage_bytes_ + 256 + strata::poly::kTail);
        stage(layers_[0], experts, m, st_);
    }
    const uint8_t* stage_host_bytes() const { return static_cast<const uint8_t*>(g::host_view(stage_)); }
    bool has_stage_pins() const { return h_stage_[0] != nullptr || h_stage_[1] != nullptr; }
    size_t layer_gu_step() const { return layers_[0].gu_step; }

protected:
    void alloc_caches() override {}
    void load_geometry() override {}
    void load_layer(int) override {}
    size_t recurrent_floats() const override { return 0; }
    size_t card_row_bytes() const override { return 0; }
    void save_card_rows(int64_t, int64_t, uint8_t*) override {}
    void load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) override {}
    void assign_scratch() override {}
    int widest() const override { return 64; }
    int streams() const override { return 1; }
    void layer_head(Layer&, int, int) override {}
    void layer_tail(Layer&, int, int) override {}
    void output_rows(int, int, float*) override {}
    void route(int, const float*, int32_t, int*, float*, float*) const override {}
    void moe_shared(const Layer&, int, int) override {}
    void save_layer(int, int64_t, uint8_t*) override {}

private:
    std::vector<uint8_t> backing_;
};

int main() {
    try {
        g::metal::set_scoped_residency(true);
        {
            MemoryEngine e;
            require(e.capacity() == 4096 * 8 && e.covered() == 4096, "balanced KV is not initially 4096 rows");
            e.fill(23); e.add_sequence(); e.cache_graph();
            auto old_key = e.key, old_ring = e.ring;
            e.grow(4097);
            require(e.capacity() == 8192 * 8 && e.covered() == 8192 && e.key != old_key, "KV did not relocate to 8192 rows");
            require(e.ring == old_ring, "fixed allocation relocated");
            e.check_prefix(4096 * 8, 23); e.check_graphs_empty(); e.check_other_capacity();
            e.set_position(6000); e.copy_seq(0, 1); e.select(1);
            require(e.capacity() == 8192 * 8, "copied sequence did not grow");
            e.check_prefix(4096 * 8, 23);
            e.select(0); require(e.key != old_key, "sequence rebind restored retired pointer");
        }
        {
            MemoryEngine e; e.fill(31);
            const auto old = e.key; const size_t count = e.allocations();
            e.fail_rebind = true;
            bool failed = false;
            try { e.grow(4097); } catch (const std::runtime_error&) { failed = true; }
            require(failed && e.key == old && e.capacity() == 4096 * 8 && e.covered() == 4096,
                    "failed relocation changed the live KV allocation");
            require(e.allocations() == count, "failed relocation leaked allocations");
            e.check_prefix(4096 * 8, 31);
            e.grow(4097); e.check_prefix(4096 * 8, 31);
        }
        {
            MemoryEngine e; e.fill(29);
            const auto old = e.key; const size_t count = e.allocations();
            const auto allocated = g::metal::testing::allocated_bytes();
            g::metal::testing::fail_allocation_after(1); // first new KV succeeds, the second fails
            bool failed = false;
            try { e.grow(4097); } catch (const std::runtime_error&) { failed = true; }
            g::metal::testing::fail_allocation_after(-1);
            require(failed && e.key == old && e.covered() == 4096, "allocation failure changed live KV");
            require(e.allocations() == count && g::metal::testing::allocated_bytes() == allocated,
                    "allocation failure leaked a replacement buffer");
            e.check_prefix(4096 * 8, 29);
        }
        {
            MemoryEngine e; e.fill(17); e.freeze_with_cache(); e.host = uint64_t(4) << 30;
            const auto old = e.key; bool failed = false;
            try { e.grow(4097); } catch (const std::runtime_error&) { failed = true; }
            require(failed && e.key == old && e.covered() == 4096, "frozen cache OOM changed old pointers");
            e.check_prefix(4096 * 8, 17);
            require(e.headroom() == 0, "host reserve was not applied");
            e.host = (uint64_t(4) << 30) + 123;
            require(e.headroom() == 123, "host reserve was counted twice");
            e.host.reset(); require(e.headroom() == SIZE_MAX, "unknown memory did not use GPU fallback");
        }
        {
            MemoryEngine e; e.policy_fixture();
            e.host = (uint64_t(4) << 30) - (uint64_t(512) << 10);
            require(e.mind() && e.resizes == 1 && e.resized_to == (size_t(512) << 10),
                    "pressure did not immediately shrink by the host reserve deficit");
            e.host = (uint64_t(4) << 30) + (uint64_t(640) << 20);
            require(!e.mind() && !e.mind() && e.resizes == 1,
                    "growth margin ignored the refill cushion");
            e.host = (uint64_t(4) << 30) + (uint64_t(768) << 20) + 1;
            require(!e.mind() && e.resizes == 1, "cache grew on its first high-headroom observation");
            e.host = (uint64_t(4) << 30) + (uint64_t(64) << 10);
            require(!e.mind(), "small headroom changed the cache");
            e.host = (uint64_t(4) << 30) + (uint64_t(768) << 20) + 1;
            require(!e.mind() && e.resizes == 1, "low headroom did not reset growth hysteresis");
            require(e.mind() && e.resizes == 2, "two high-headroom boundaries did not grow the cache");
            e.freeze_policy(); e.host = 0;
            require(!e.mind() && e.resizes == 2, "memory pressure resized frozen experts");
        }
        {
            // Adaptive <= 24 GiB balanced Metal budget: 1.5 GiB reserve on <= 16 GiB, total_ram/8 on (16, 24] GiB,
            // 48% hard Metal working-set cap on <= 24 GiB, and 100% unchanged 4 GiB / no cap above 24 GiB or unknown.
            constexpr uint64_t kGiB = uint64_t(1) << 30;
            constexpr uint64_t kMiB = uint64_t(1) << 20;
            MemoryEngine e;
            e.total_ram = 0;
            require(e.host_reserve() == 4 * kGiB && e.small_cap() == SIZE_MAX,
                    "unknown RAM did not keep 4 GiB reserve and uncapped working set");
            e.total_ram = 24 * kGiB + 1;
            require(e.host_reserve() == 4 * kGiB && e.small_cap() == SIZE_MAX,
                    ">24 GiB RAM did not keep 4 GiB reserve and uncapped working set");

            // 16 GiB Apple Silicon Mac
            const size_t cap16 = size_t((16 * kGiB / 100) * 48 + ((16 * kGiB % 100) * 48) / 100);
            e.total_ram = 16 * kGiB;
            require(e.host_reserve() == 1536 * kMiB, "16 GiB Mac host reserve is not 1.5 GiB");
            require(e.small_cap() == cap16, "16 GiB Mac working-set cap is not 48% of RAM");

            // Busy 16 GB desktop (~2.6 GiB dense+KV used, ~3.5 GiB available host): gets 2.0 GiB headroom (not 0!)
            const size_t used_dense = size_t(2600) * kMiB;
            e.mock_metal_used = used_dense;
            e.host = 3584 * kMiB;
            require(e.headroom() == 3584 * kMiB - 1536 * kMiB,
                    "16 GiB busy desktop did not apply 1.5 GiB host reserve");

            // Quiet 16 GB desktop (~9 GiB available host): clamped to 48% hard Metal cap (7.68 GiB - 2.6 GiB)
            e.host = 9 * kGiB;
            require(e.headroom() == cap16 - used_dense,
                    "16 GiB quiet desktop was not clamped by 48% Metal working-set cap");

            // Over-cap Metal usage: 0 headroom even with ample host RAM
            e.mock_metal_used = 8 * kGiB;
            e.host = 6 * kGiB;
            require(e.headroom() == 0, "16 GiB over-cap Metal usage did not yield 0 headroom");

            // Host reading unavailable on 16 GiB Mac still enforces the 48% cap
            e.mock_metal_used = used_dense;
            e.host.reset();
            require(e.headroom() == cap16 - used_dense,
                    "16 GiB unknown host memory did not enforce 48% Metal working-set cap");

            // metal_mind_memory() on 16 GiB Mac: host-reserve shrink, 48%-cap shrink, and capped 2-sample growth
            MemoryEngine p16;
            p16.total_ram = 16 * kGiB;
            p16.policy_fixture();
            p16.mock_metal_used = used_dense + (size_t(1) << 20);
            p16.host = 1536 * kMiB - (uint64_t(512) << 10);
            require(p16.mind() && p16.resizes == 1 && p16.resized_to == (size_t(512) << 10),
                    "16 GiB pressure did not shrink by 1.5 GiB host-reserve deficit");

            // Exceeding 48% cap shrinks cache immediately even when host memory looks plentiful
            const size_t over_cache = size_t(5500) * kMiB;
            p16.set_cache_bytes(over_cache);
            p16.mock_metal_used = used_dense + over_cache;
            p16.host = 6 * kGiB;
            require(p16.mind() && p16.resizes == 2 && p16.resized_to == cap16 - used_dense,
                    "16 GiB metal_mind_memory did not shrink cache to 48% cap");

            // Growing from 1 GiB cache on quiet 16 GiB Mac respects 2-sample hysteresis and stops at 48% cap
            const size_t small_cache = size_t(1) * kGiB;
            p16.set_cache_bytes(small_cache);
            p16.mock_metal_used = used_dense + small_cache;
            p16.host = 8 * kGiB;
            require(!p16.mind() && p16.resizes == 2, "16 GiB cache grew on first high-headroom sample");
            require(p16.mind() && p16.resizes == 3 && p16.resized_to == cap16 - used_dense,
                    "16 GiB cache did not grow cleanly to 48% cap on second sample");

            // 24 GiB Apple Silicon Mac: host reserve = 24 / 8 = 3 GiB, cap = 48% of 24 GiB (~11.52 GiB)
            const size_t cap24 = size_t((24 * kGiB / 100) * 48 + ((24 * kGiB % 100) * 48) / 100);
            e.total_ram = 24 * kGiB;
            e.mock_metal_used = 3 * kGiB;
            require(e.host_reserve() == 3 * kGiB, "24 GiB Mac host reserve is not 3 GiB");
            require(e.small_cap() == cap24, "24 GiB Mac working-set cap is not 48% of RAM");
            e.host = 5 * kGiB;
            require(e.headroom() == 2 * kGiB, "24 GiB Mac did not apply 3 GiB host reserve");
            e.host = 14 * kGiB;
            require(e.headroom() == cap24 - 3 * kGiB, "24 GiB Mac was not clamped by 48% cap");

            // STRATA_METAL_HOST_RESERVE_MIB override
            struct EnvGuard {
                const char* key;
                std::optional<std::string> prev;
                explicit EnvGuard(const char* k) : key(k) {
                    if (const char* v = std::getenv(k)) prev = std::string(v);
                }
                ~EnvGuard() {
                    if (prev) setenv(key, prev->c_str(), 1);
                    else unsetenv(key);
                }
            } env_guard("STRATA_METAL_HOST_RESERVE_MIB");
            e.total_ram = 16 * kGiB;
            setenv("STRATA_METAL_HOST_RESERVE_MIB", "2048", 1);
            require(e.host_reserve() == 2 * kGiB, "STRATA_METAL_HOST_RESERVE_MIB override was ignored");
            unsetenv("STRATA_METAL_HOST_RESERVE_MIB");
            require(e.host_reserve() == 1536 * kMiB, "unsetting STRATA_METAL_HOST_RESERVE_MIB did not restore 1.5 GiB");
        }
        {
            // <= 24 GiB balanced Metal small-RAM availability helper (wired <= 55% vs > 55% guard),
            // fill_expert_cache() reduced 128 MiB initial cushion, and metal_mind_memory() consistency.
            constexpr uint64_t kGiB = uint64_t(1) << 30;
            constexpr uint64_t kMiB = uint64_t(1) << 20;
            const uint64_t total16 = 16 * kGiB;
            const uint64_t wired55 = (total16 / 100) * 55 + ((total16 % 100) * 55) / 100;

            // Healthy 16 GiB Mac (wired 18% <= 55%): uses reclaimable (free + purgeable + inactive).
            const auto healthy = MemoryEngine::eval_small_ram_vm(1200 * kMiB, total16, 2932 * kMiB, 4062 * kMiB);
            require(healthy && *healthy == 4062 * kMiB,
                    "healthy <= 24 GiB Mac did not count reclaimable inactive pages");

            // Exact 55% boundary still allows reclaimable; 55% + 1 byte triggers strict file-backed fallback.
            const auto at55 = MemoryEngine::eval_small_ram_vm(1200 * kMiB, total16, wired55, 4062 * kMiB);
            require(at55 && *at55 == 4062 * kMiB, "wired == 55% wrongly triggered fallback");
            const auto over55 = MemoryEngine::eval_small_ram_vm(1200 * kMiB, total16, wired55 + 1, 4062 * kMiB);
            require(over55 && *over55 == 1200 * kMiB,
                    "wired > 55% did not fall back strictly to conservative file-backed availability");

            // Overlapping reclaimable pages cannot exceed non_wired (total - wired).
            const auto clamped = MemoryEngine::eval_small_ram_vm(1200 * kMiB, total16, 8 * kGiB, 10 * kGiB);
            require(clamped && *clamped == 8 * kGiB, "reclaimable was not bounded by non_wired");

            // Unknown conservative availability stays unknown (triggers 48% cap fallback).
            const auto unknown = MemoryEngine::eval_small_ram_vm(std::nullopt, total16, 2 * kGiB, 4 * kGiB);
            require(!unknown.has_value(), "unknown file-backed availability did not stay unknown");

            // Consistency between metal_host_headroom() and metal_mind_memory() on 16 GiB Mac:
            // conservative file-backed is below 1.5 GiB reserve (would have given 0 headroom / shrunk cache),
            // while small-RAM reclaimable is healthy (4,062 MiB).
            MemoryEngine s16;
            s16.total_ram = total16;
            s16.mock_metal_used = 2939 * kMiB;
            s16.host = 1200 * kMiB;
            s16.small_host = 4062 * kMiB;
            require(s16.headroom() == 4062 * kMiB - 1536 * kMiB,
                    "16 GiB headroom did not use metal_small_ram_host_avail()");

            MemoryEngine m16;
            m16.total_ram = total16;
            m16.policy_fixture();
            const size_t held = 2000 * kMiB;
            m16.set_cache_bytes(held);
            m16.mock_metal_used = 2939 * kMiB + held;
            m16.host = 300 * kMiB;        // conservative file-backed would demand immediate shrink!
            m16.small_host = 1600 * kMiB; // reclaimable stays above 1,536 MiB reserve
            require(!m16.mind() && m16.resizes == 0,
                    "16 GiB metal_mind_memory() inconsistently shrank cache using conservative host_available()");

            // If small-RAM availability drops (e.g. wired > 55% falls back to conservative 1,200 MiB), shrink immediately.
            m16.small_host = 1200 * kMiB;
            require(m16.mind() && m16.resizes == 1 && m16.resized_to == (1200 * kMiB + held - 1536 * kMiB),
                    "16 GiB metal_mind_memory() did not shrink under small-RAM pressure");

            // > 24 GiB Macs stay 100% unchanged: ignore small_host and use metal_host_available() strictly.
            MemoryEngine big;
            big.total_ram = 32 * kGiB;
            big.host = 5 * kGiB;
            big.small_host = 12 * kGiB;
            require(big.headroom() == 1 * kGiB, "> 24 GiB Mac wrongly used small-RAM availability");

            // fill_expert_cache() reduced 128 MiB initial cushion on <= 24 GiB vs unchanged 512 MiB on > 24 GiB:
            // with 200 MiB headroom and 384 MiB total experts (above 128 MiB, below 512 MiB, triggering arena < all),
            // 16 GiB caches experts (~72 MiB arena -> 1 expert) while 32 GiB leaves 0.
            MemoryEngine f16;
            f16.total_ram = total16;
            f16.mock_metal_used = 2 * kGiB;
            f16.host = 1000 * kMiB;
            f16.small_host = (1536 + 200) * kMiB; // headroom = 200 MiB
            f16.small_cache_fill_fixture(/*n_exp=*/8, /*mat_bytes=*/size_t(16) << 20);
            require(f16.cached_experts() == 1,
                    "16 GiB fill_expert_cache() did not apply reduced 128 MiB initial cushion");

            MemoryEngine f32;
            f32.total_ram = 32 * kGiB;
            f32.host = (4096 + 200) * kMiB; // headroom = 200 MiB (< 512 MiB >24 GiB cushion)
            f32.small_cache_fill_fixture(/*n_exp=*/8, /*mat_bytes=*/size_t(16) << 20);
            require(f32.cached_experts() == 0,
                    "> 24 GiB fill_expert_cache() did not preserve 512 MiB initial cushion");
        }
        {
            MemoryEngine legacy(false), whole(true, true);
            require(legacy.capacity() == 12288 * 8 && whole.capacity() == 12288 * 8, "legacy/whole KV changed");
            require(legacy.release_kv() == 0 && whole.release_kv() == 0,
                    "release_kv() must be a no-op on non-balanced/whole KV");
            const auto before = g::metal::testing::allocated_bytes();
            legacy.legacy_cache_fixture(); legacy.resize_cache(-1); legacy.check_graphs_empty();
            require(g::metal::testing::allocated_bytes() == before, "legacy cache resize retained the retired arena");
        }
        {
            // Engine::release_kv() on Metal balanced: precondition, shrink/free accounting, graph invalidation, rollback.
            MemoryEngine e;
            const size_t min_cap = e.capacity();
            const size_t base_allocs = e.allocations();
            const size_t base_bytes = g::metal::testing::allocated_bytes();
            require(e.release_kv() == 0, "release_kv() at minimum capacity must return 0");

            e.grow(4097);
            require(e.capacity() == 8192 * 8 && e.covered() == 8192, "expected balanced KV growth before release_kv()");
            // key = kv_alloc(8, 1) grew +4096*8, value = kv_alloc(4, 2) grew +(4096/2)*4
            const size_t expected_freed = (8192 - 4096) * 8 + ((8192 - 4096) / 2) * 4;
            const size_t grown_bytes = g::metal::testing::allocated_bytes();
            require(grown_bytes == base_bytes + expected_freed, "unexpected grown byte accounting");

            e.set_position(123);
            bool rejected = false;
            try { (void) e.release_kv(); } catch (const std::logic_error&) { rejected = true; }
            require(rejected, "release_kv() must reject a non-reset sequence (pos_ != 0)");

            e.reset();
            e.cache_graph();
            const size_t freed = e.release_kv();
            require(freed == expected_freed, "release_kv() did not report exact freed Metal balanced bytes");
            require(e.capacity() == min_cap && e.covered() == 4096, "release_kv() did not shrink back to min_rows");
            require(e.allocations() == base_allocs && g::metal::testing::allocated_bytes() == base_bytes,
                    "release_kv() leaked allocations or bytes");
            e.check_graphs_empty();
            require(e.release_kv() == 0, "second release_kv() must return 0");

            // Rollback on rebind failure and allocation failure during release_kv() shrink.
            e.grow(4097);
            const auto grown_key = e.key;
            const size_t grown_allocs = e.allocations();
            e.fail_rebind = true;
            bool failed = false;
            try { (void) e.release_kv(); } catch (const std::runtime_error&) { failed = true; }
            require(failed && e.key == grown_key && e.capacity() == 8192 * 8 && e.covered() == 8192,
                    "failed release_kv() rebind mutated live KV");
            require(e.allocations() == grown_allocs && g::metal::testing::allocated_bytes() == grown_bytes,
                    "failed release_kv() rebind leaked buffers");

            g::metal::testing::fail_allocation_after(1);
            failed = false;
            try { (void) e.release_kv(); } catch (const std::runtime_error&) { failed = true; }
            g::metal::testing::fail_allocation_after(-1);
            require(failed && e.key == grown_key && e.capacity() == 8192 * 8 && e.covered() == 8192,
                    "failed release_kv() allocation mutated live KV");
            require(e.allocations() == grown_allocs && g::metal::testing::allocated_bytes() == grown_bytes,
                    "failed release_kv() allocation leaked buffers");
        }
        {
            // GPU --cache-bias contract: card_cache_bias() capability reporting & picks_like_alone() gating.
            strata::poly::Qwen4 q4;
            strata::poly::Qwen35 q35;
            strata::poly::Inkling2 ink;
            require(static_cast<const strata::poly::Engine&>(q4).card_cache_bias(),
                    "Qwen4 must report card_cache_bias() == true");
            require(static_cast<const strata::poly::Engine&>(q35).card_cache_bias(),
                    "Qwen35 must report card_cache_bias() == true");
            require(static_cast<const strata::poly::Engine&>(ink).card_cache_bias(),
                    "Inkling2 must report card_cache_bias() == true");

            MemoryEngine e;
            e.picks_fixture();
            require(!static_cast<const strata::poly::Engine&>(e).card_cache_bias(),
                    "base Engine / MemoryEngine must default card_cache_bias() == false");
            e.set_cache_bias(0.0f);
            require(!e.test_bell_on(1) && !e.test_picks_like_alone(),
                    "on Metal origin/main bell_on(1) and picks_like_alone() stay false");
            e.set_cache_bias(0.5f);
            require(!e.test_bell_on(1) && !e.test_picks_like_alone(),
                    "picks_like_alone() must stay false with cache_bias > 0 when card_cache_bias() is false");
            e.supports_card_cache_bias = true;
            require(static_cast<const strata::poly::Engine&>(e).card_cache_bias(),
                    "overridden card_cache_bias() must report true");
            require(!e.test_bell_on(1) && !e.test_picks_like_alone(),
                    "on Metal origin/main picks_like_alone() remains gated by bell_on(1)");
        }
        {
            // End-to-end Qwen4-style slots_moved() + route_card() gate=4 parity, non-allocation at cache_bias == 0,
            // prompt-batch & all_cached() fallbacks, and in-place pointer stability across dynamic expert swaps.
            auto route_close = [](const std::vector<int32_t>& a_id, const std::vector<float>& a_w,
                                  const std::vector<int32_t>& b_id, const std::vector<float>& b_w) {
                if (a_id != b_id || a_w.size() != b_w.size()) return false;
                for (size_t i = 0; i < a_w.size(); ++i)
                    if (!std::isfinite(a_w[i]) || std::abs(a_w[i] - b_w[i]) > 3e-5f * (1.0f + std::abs(b_w[i])))
                        return false;
                return true;
            };

            CacheBiasRouteEngine eng;
            std::vector<float> logits(size_t(CacheBiasRouteEngine::kMaxRows) * CacheBiasRouteEngine::kExperts);
            for (int r = 0; r < CacheBiasRouteEngine::kMaxRows; ++r) {
                for (int e = 0; e < CacheBiasRouteEngine::kExperts; ++e) {
                    // Highest raw scores sit on experts 12..15 (uncached initially), while cached experts 0..3 / 4..7
                    // sit 1.5 below them so cache_bias = 2.5f deterministically shifts picks without affecting weights.
                    logits[size_t(r) * CacheBiasRouteEngine::kExperts + size_t(e)] =
                        0.15f * float(e) + 0.05f * std::sin(float(r * 13 + e * 5));
                }
            }
            eng.upload_logits(logits);

            // 1. cache_bias == 0.0f: slots_moved() must never allocate cache_b_, and route_card() stays unbiased.
            eng.set_cache_bias(0.0f);
            eng.notify_slots_moved();
            require(eng.cache_bias_ptr() == nullptr, "cache_bias == 0.0f unexpectedly allocated cache_b_");
            std::vector<int32_t> g_ids, c_ids, unbiased_ids0;
            std::vector<float> g_w, c_w, unbiased_w0;
            eng.run_gpu_route(0, 2, g_ids, g_w);
            eng.run_cpu_route(0, logits, 2, false, unbiased_ids0, unbiased_w0);
            require(route_close(g_ids, g_w, unbiased_ids0, unbiased_w0),
                    "cache_bias == 0.0f route_card() diverged from unbiased CPU route()");

            // 2. cache_bias = 2.5f with partial cache: allocates cache_b_, shifts picks to cached experts,
            //    and matches Engine::route_cached() across layers and batch sizes < kStageRows.
            eng.set_cache_bias(2.5f);
            eng.notify_slots_moved();
            const float* cb_ptr = eng.cache_bias_ptr();
            require(cb_ptr != nullptr, "slots_moved() did not allocate cache_b_ for cache_bias > 0");
            std::vector<int32_t> biased_ids0;
            std::vector<float> biased_w0;
            for (int il = 0; il < CacheBiasRouteEngine::kLayers; ++il) {
                for (int n : {1, 2}) {
                    eng.run_gpu_route(il, n, g_ids, g_w);
                    eng.run_cpu_route(il, logits, n, true, c_ids, c_w);
                    require(route_close(g_ids, g_w, c_ids, c_w),
                            "cache_bias > 0 route_card() diverged from Engine::route_cached()");
                    if (il == 0 && n == 2) {
                        biased_ids0 = g_ids;
                        biased_w0 = g_w;
                        require(biased_ids0 != unbiased_ids0,
                                "cache_bias = 2.5f did not alter expert picks relative to unbiased baseline");
                    }
                }
            }

            // 3. Prompt batch (n == kStageRows) and all_cached() must both fall back to unbiased gate == 0.
            eng.run_gpu_route(0, strata::poly::kStageRows, g_ids, g_w);
            eng.run_cpu_route(0, logits, strata::poly::kStageRows, false, c_ids, c_w);
            require(route_close(g_ids, g_w, c_ids, c_w),
                    "n >= kStageRows prompt batch did not fall back to unbiased route()");

            eng.set_cached_ranges({{0, CacheBiasRouteEngine::kExperts}, {0, CacheBiasRouteEngine::kExperts}});
            eng.run_gpu_route(0, 2, g_ids, g_w);
            require(route_close(g_ids, g_w, unbiased_ids0, unbiased_w0),
                    "all_cached() did not fall back to unbiased route()");
            eng.set_cached_ranges({{0, 4}, {4, 8}});

            // 4. Capture a Metal graph using route_card(), then dynamically swap cached experts and call slots_moved().
            //    cache_b_ must keep the exact same GPU pointer (updated in place) so replaying the recorded graph
            //    picks the new post-swap cached experts and matches post-swap Engine::route_cached()!
            g::GraphExec exec0 = eng.capture_gpu_route(0, 2);
            eng.replay_gpu_route(exec0, 2, g_ids, g_w);
            require(route_close(g_ids, g_w, biased_ids0, biased_w0),
                    "pre-swap recorded route_card() graph mismatch");

            eng.set_cached_ranges({{8, 12}, {0, 4}});
            eng.notify_slots_moved();
            require(eng.cache_bias_ptr() == cb_ptr,
                    "slots_moved() reallocated cache_b_ instead of updating in place");

            eng.replay_gpu_route(exec0, 2, g_ids, g_w);
            eng.run_cpu_route(0, logits, 2, true, c_ids, c_w);
            require(g_ids != biased_ids0, "dynamic expert swap did not change cache-biased routing picks");
            require(route_close(g_ids, g_w, c_ids, c_w),
                    "post-swap recorded route_card() graph diverged from Engine::route_cached()");

            eng.run_gpu_route(1, 2, g_ids, g_w);
            eng.run_cpu_route(1, logits, 2, true, c_ids, c_w);
            require(route_close(g_ids, g_w, c_ids, c_w),
                    "post-swap layer 1 route_card() diverged from Engine::route_cached()");
            ck(g::graph_exec_destroy(exec0));
        }
        // Fatal GPU error classification (`is_fatal_gpu_error_text` / `is_fatal_gpu_error_message` + `ck`) and `kv_fmt_name`.
        {
            using strata::poly::FatalGpuError;
            using strata::poly::KvFmt;
            using strata::poly::is_fatal_gpu_error_message;
            using strata::poly::is_fatal_gpu_error_text;
            using strata::poly::kv_fmt_name;

            require(!is_fatal_gpu_error_text(nullptr), "null text classified as fatal");
            require(!is_fatal_gpu_error_text(""), "empty text classified as fatal");
            require(!is_fatal_gpu_error_message(nullptr), "null message classified as fatal");
            require(!is_fatal_gpu_error_message(""), "empty message classified as fatal");
            for (const char* benign : {"no error", "out of memory", "invalid argument", "device not ready",
                                       "operation not supported on Metal", "prompt exceeds context", "uncorrectable"}) {
                require(!is_fatal_gpu_error_text(benign), "recoverable error misclassified as fatal text");
                require(!is_fatal_gpu_error_message(benign), "recoverable error misclassified as fatal message");
            }
            for (const char* host_err : {"cannot open /tmp/device lost/m.gguf",
                                         "CANNOT OPEN /tmp/device lost/m.gguf",
                                         "cannot write /tmp/uncorrectable ecc/profile.txt",
                                         "bad shm picture segment: device lost",
                                         "the prompt mentions device lost",
                                         "prompt mentions command buffer failed",
                                         "expected: GEN <max_new> (device lost)",
                                         "unsupported model: /tmp/device lost/model.gguf"}) {
                require(!is_fatal_gpu_error_message(host_err), "host/file/request error misclassified as fatal GPU");
            }
            for (const char* fatal : {"command buffer failed", "COMMAND BUFFER FAILED",
                                      "SYCL kernel or command failed", "eval: sycl kernel or command failed",
                                      "eval: an illegal memory access was encountered",
                                      "cudaStreamSynchronize: Illegal Address", "unspecified launch failure",
                                      "launch failure", "hardware exception", "illegal instruction",
                                      "misaligned address", "eval: uncorrectable ECC error encountered",
                                      "launch timed out", "device-side assert triggered",
                                      "device lost", "context is destroyed"}) {
                require(is_fatal_gpu_error_text(fatal), "fatal GPU error phrase not detected in text");
                require(is_fatal_gpu_error_message(fatal), "fatal GPU error phrase not detected in message");
            }

            // ck(cudaSuccess) does not throw
            strata::poly::ck(cudaSuccess, "noop");

            // ck(kErrorLaunchFailure) throws FatalGpuError ("command buffer failed")
            bool threw_fatal = false;
            try {
                strata::poly::ck(g::kErrorLaunchFailure, "eval");
            } catch (const FatalGpuError& e) {
                threw_fatal = std::string(e.what()) == "eval: command buffer failed";
            }
            require(threw_fatal, "ck(kErrorLaunchFailure) did not throw FatalGpuError with expected message");

            // ck(kErrorMemoryAllocation) and ck(kErrorInvalidValue) throw plain std::runtime_error, NOT FatalGpuError
            for (const auto& tc : std::vector<std::pair<g::Error, const char*>>{
                     {g::kErrorMemoryAllocation, "alloc: out of memory"},
                     {g::kErrorInvalidValue, "alloc: invalid argument"}}) {
                bool threw_plain = false;
                try {
                    strata::poly::ck(tc.first, "alloc");
                } catch (const FatalGpuError&) {
                    require(false, "recoverable error unexpectedly threw FatalGpuError");
                } catch (const std::runtime_error& e) {
                    threw_plain = std::string(e.what()) == tc.second;
                }
                require(threw_plain, "recoverable error did not throw plain std::runtime_error with expected message");
            }

            // kv_fmt_name maps every KvFmt enum value accurately
            require(std::string(kv_fmt_name(KvFmt::kFp16)) == "fp16", "kv_fmt_name(kFp16)");
            require(std::string(kv_fmt_name(KvFmt::kQ8_0)) == "q8_0", "kv_fmt_name(kQ8_0)");
            require(std::string(kv_fmt_name(KvFmt::kQ4_0)) == "q4_0", "kv_fmt_name(kQ4_0)");
            require(std::string(kv_fmt_name(KvFmt::kFp8)) == "fp8", "kv_fmt_name(kFp8)");
            require(std::string(kv_fmt_name(KvFmt::kInt8)) == "int8", "kv_fmt_name(kInt8)");
            require(std::string(kv_fmt_name(KvFmt::kInt8K)) == "int8k", "kv_fmt_name(kInt8K)");
            require(std::string(kv_fmt_name(KvFmt::kNvfp4)) == "nvfp4", "kv_fmt_name(kNvfp4)");
            require(std::string(kv_fmt_name(KvFmt::kAuto)) == "fp16", "kv_fmt_name(kAuto) default");
        }
        // Split Metal whole-pass chunk recording: partial `made` chunks must be destroyed and removed from
        // `graphs_`/`rec_made_` (and `passes_` left empty) when a later chunk throws or returns nullptr.
        {
            class SplitChunkCleanupEngine final : public strata::poly::Engine {
            public:
                bool throw_on_layer1 = false;
                bool null_after_layer0 = false;
                int reset_calls = 0;
                int layers_ran = 0;
                float pass_buf[4] = {1.f, 2.f, 3.f, 4.f};
                void* scratch = nullptr;

                SplitChunkCleanupEngine() {
                    opt_.metal_balanced = false;
                    opt_.kv_grow = false;
                    opt_.max_context = 16;
                    opt_.window = 1;
                    opt_.graphs = true;
                    opt_.gpu_experts = false;
                    metal_whole_chunk_ = 1;
                    n_layer_ = 3;
                    lo_ = 0;
                    hi_ = 3;
                    n_embd_ = 4;
                    rows_ = 1;
                    n_moe_ = 0;
                    n_expert_ = 0;
                    n_used_ = 0;
                    cached_ = 0;
                    g::Stream stream; ck(g::stream_create(&stream)); st_ = stream;
                    scratch = dmalloc(64, "test split chunk scratch");
                    d_slots_ = static_cast<void**>(dmalloc(16, "test split chunk slots"));
                    h_r_ = static_cast<float*>(hmalloc(4 * sizeof(float), "test h_r"));
                    r_ = static_cast<float*>(dmalloc(4 * sizeof(float), "test r"));
                    h_at_ = static_cast<int64_t*>(hmalloc(2 * sizeof(int64_t), "test h_at"));
                    at_ = static_cast<int64_t*>(dmalloc(2 * sizeof(int64_t), "test at"));
                    pass_ = pass_buf;
                    pass_at_ = 0;
                    layers_.resize(3);
                    for (auto& l : layers_) {
                        l.fixed = true;
                        l.moe = false;
                    }
                    seqs_.resize(1);
                }

                void run_one() {
                    int32_t tok = 1;
                    run(&tok, 1);
                }
                void set_rec_off(int v) { rec_off_ = v; }
                size_t graph_count() const { return graphs_.size(); }
                size_t rec_made_count() const { return rec_made_.size(); }
                size_t pass_count() const { return passes_.size(); }
                bool moe_left_dirty() const { return moe_left_ || moe_left_scale_ != nullptr; }

            protected:
                void alloc_caches() override {}
                void load_geometry() override {}
                void load_layer(int) override {}
                size_t recurrent_floats() const override { return 0; }
                size_t card_row_bytes() const override { return 0; }
                void save_card_rows(int64_t, int64_t, uint8_t*) override {}
                void load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) override {}
                void assign_scratch() override {}
                int widest() const override { return 1; }
                int streams() const override { return 1; }
                void reset_call() override { ++reset_calls; }
                void layer_head(Layer&, int il, int) override {
                    ++layers_ran;
                    ck(g::memset_async(scratch, il + 1, 16, static_cast<g::Stream>(st_)));
                    if (il == 0) {
                        moe_left_ = true;
                        moe_left_scale_ = pass_buf;
                        if (null_after_layer0 && !direct_) rec_off_ = 1;
                    }
                    if (il == 1 && throw_on_layer1) {
                        throw std::runtime_error("injected split chunk 1 failure");
                    }
                }
                void layer_tail(Layer&, int, int) override {}
                void output_rows(int, int, float*) override {}
                void route(int, const float*, int32_t, int*, float*, float*) const override {}
                void moe_shared(const Layer&, int, int) override {}
                void save_layer(int, int64_t, uint8_t*) override {}
            };

            SplitChunkCleanupEngine split;
            // 1) Exception on chunk 1: chunk 0's recorded Metal graph must be destroyed and rolled back.
            split.throw_on_layer1 = true;
            bool caught = false;
            try {
                split.run_one();
            } catch (const std::runtime_error& e) {
                caught = std::string(e.what()) == "injected split chunk 1 failure";
            }
            require(caught, "expected split chunk 1 exception");
            require(split.graph_count() == 0, "chunk 0 graph leaked in graphs_ after chunk 1 throw");
            require(split.rec_made_count() == 0, "chunk 0 graph leaked in rec_made_ after chunk 1 throw");
            require(split.pass_count() == 0, "passes_ not empty after chunk 1 throw");
            require(!split.moe_left_dirty(), "moe_left_ not reset after chunk 1 throw");
            require(split.reset_calls >= 2, "reset_call() was not invoked on chunk 1 throw rollback");

            // 2) nullptr return on chunk 1 (!ok): chunk 0's graph destroyed, falls back cleanly to run_direct.
            split.throw_on_layer1 = false;
            split.null_after_layer0 = true;
            split.layers_ran = 0;
            split.run_one();
            require(split.graph_count() == 0, "chunk 0 graph leaked in graphs_ after chunk 1 nullptr");
            require(split.rec_made_count() == 0, "chunk 0 graph leaked in rec_made_ after chunk 1 nullptr");
            require(split.pass_count() == 0, "passes_ not empty after chunk 1 nullptr fallback");
            require(split.layers_ran == 4, "expected 1 recorded layer + 3 direct fallback layers");

            // 3) Clean split recording succeeds and caches all 3 chunk graphs.
            split.null_after_layer0 = false;
            split.set_rec_off(0);
            split.run_one();
            require(split.graph_count() == 3, "expected 3 recorded split chunk graphs");
            require(split.rec_made_count() == 3, "expected 3 rec_made_ entries");
            require(split.pass_count() == 3, "expected 3 passes_ entries");
        }
        {
            // Verify frequency-aware gradual Engine::shrink_host_ram(target_bytes) and Metal direct zero-blit stage().
            HostShrinkEngine eng;
            constexpr size_t kE = HostShrinkEngine::kExpBytes;
            constexpr size_t kM = HostShrinkEngine::kMatBytes;

            // target == 0 must be a no-op.
            require(eng.shrink_host_ram(0) == 0 && eng.host_dropped_empty() && !eng.pages_dropped_latched(),
                    "shrink_host_ram(0) unexpectedly dropped pages or mutated state");

            // Partial shrink (> 1 expert) drops ONLY the 2 coldest experts (e=2 then e=1), leaving hottest untouched.
            const size_t f1 = eng.shrink_host_ram(kE + 1);
            require(f1 == 2 * kE, "first partial shrink_host_ram did not free exactly 2 coldest experts");
            require(eng.dropped_at(2) == 1 && eng.dropped_at(1) == 1 &&
                        eng.dropped_at(3) == 0 && eng.dropped_at(0) == 0 &&
                        eng.dropped_at(4) == 0 && eng.dropped_at(5) == 0,
                    "first partial shrink_host_ram dropped wrong expert set");
            require(!eng.pages_dropped_latched(),
                    "partial shrink_host_ram prematurely latched host_pages_dropped_");

            // Second partial shrink drops the next coldest (e=3) without re-dropping e=2 or e=1.
            const size_t f2 = eng.shrink_host_ram(kE);
            require(f2 == kE, "second partial shrink_host_ram freed wrong byte count");
            require(eng.dropped_at(2) == 1 && eng.dropped_at(1) == 1 && eng.dropped_at(3) == 1 &&
                        eng.dropped_at(0) == 0 && eng.dropped_at(4) == 0 && eng.dropped_at(5) == 0,
                    "second partial shrink_host_ram did not advance to next coldest expert");
            require(!eng.pages_dropped_latched(),
                    "second partial shrink_host_ram latched before hottest expert was dropped");

            // Third partial shrink drops the last droppable expert (e=0) and latches host_pages_dropped_.
            const size_t f3 = eng.shrink_host_ram(kE);
            require(f3 == kE && eng.dropped_at(0) == 1 && eng.dropped_at(4) == 0 && eng.dropped_at(5) == 0 &&
                        eng.pages_dropped_latched(),
                    "final partial shrink_host_ram did not drop last droppable expert and latch");
            require(eng.shrink_host_ram(kE) == 0,
                    "latched mild shrink_host_ram unexpectedly dropped pages again");

            // Emergency SIZE_MAX shrink bypasses the latch and re-drops all 4 eligible experts
            // (covering OS mmap readahead / re-faulted pages), while still respecting L.slot[4] and
            // locked_[5]. All 4 were already dropped above, so the re-drop counts no new bytes.
            const size_t f_emerg = eng.shrink_host_ram(SIZE_MAX);
            require(f_emerg == 0 && eng.pages_dropped_latched() &&
                        eng.dropped_at(4) == 0 && eng.dropped_at(5) == 0,
                    "emergency shrink_host_ram(SIZE_MAX) recounted already-dropped experts");

            // clear_host_dropped(il, e) after host_pages_dropped_ == true resets the latch so a subsequent mild
            // shrink can drop the re-faulted expert again.
            eng.mark_reused(0, 1);
            require(!eng.pages_dropped_latched() && eng.dropped_at(1) == 0,
                    "clear_host_dropped() did not reset host_pages_dropped_ and host_dropped_[1]");
            require(eng.shrink_host_ram(kE) == kE && eng.dropped_at(1) == 1 && eng.pages_dropped_latched(),
                    "mild shrink_host_ram after clear_host_dropped() did not drop re-faulted expert and re-latch");

            // Metal direct zero-blit Engine::stage() writes directly to host_view(stage_) with no h_stage_ bounce
            // buffers, zeroes kTail, and clears host_dropped_ for staged experts.
            const int32_t stage_ids[2] = {2, 0};
            eng.run_stage(stage_ids, 2);
            require(!eng.has_stage_pins(), "Metal direct stage() unexpectedly allocated h_stage_ bounce buffers");
            require(eng.dropped_at(2) == 0 && eng.dropped_at(0) == 0 && !eng.pages_dropped_latched(),
                    "stage() did not clear host_dropped_ and unlatch for re-staged experts");
            const uint8_t* sb = eng.stage_host_bytes();
            const size_t step = eng.layer_gu_step();
            const size_t down_at = strata::poly::pad(2 * step);
            auto all_eq = [](const uint8_t* p, size_t n, uint8_t v) {
                for (size_t i = 0; i < n; ++i)
                    if (p[i] != v) return false;
                return true;
            };
            require(all_eq(sb + 0 * step, kM, 0x10 + 2) &&
                        all_eq(sb + 0 * step + kM, kM, 0x30 + 2) &&
                        all_eq(sb + 1 * step, kM, 0x10 + 0) &&
                        all_eq(sb + 1 * step + kM, kM, 0x30 + 0) &&
                        all_eq(sb + down_at + 0 * kM, kM, 0x50 + 2) &&
                        all_eq(sb + down_at + 1 * kM, kM, 0x50 + 0) &&
                        all_eq(sb + down_at + 2 * kM, strata::poly::kTail, 0),
                    "Metal direct stage() output bytes or zeroed kTail mismatch");

            // note_host_ram_ok() clears host_dropped_ and resets latch; full SIZE_MAX drops all 4 droppable experts
            // while respecting VRAM-cached L.slot[4] and locked_[5], and mild shrink afterwards returns 0.
            eng.note_host_ram_ok();
            require(eng.host_dropped_empty() && !eng.pages_dropped_latched(),
                    "note_host_ram_ok() did not clear host_dropped_ and host_pages_dropped_");
            const size_t f_all = eng.shrink_host_ram(SIZE_MAX);
            require(f_all == 4 * kE && eng.pages_dropped_latched(),
                    "shrink_host_ram(SIZE_MAX) did not drop all 4 droppable experts while respecting slot/locked");
            require(eng.shrink_host_ram(kE) == 0,
                    "mild shrink_host_ram after SIZE_MAX did not respect host_pages_dropped_ latch");

            // Also verify kept_ branch (without pool_) orders coldest-first without re-dropping on mild shrink,
            // while emergency SIZE_MAX re-drops all 4 eligible experts but only counts the 2 not yet dropped.
            eng.note_host_ram_ok();
            eng.set_kept_all();
            require(eng.shrink_host_ram(kE) == kE && eng.dropped_at(2) == 1 && eng.dropped_at(1) == 0 &&
                        eng.dropped_at(3) == 0 && eng.dropped_at(0) == 0,
                    "kept_ gradual shrink did not drop coldest expert first");
            require(eng.shrink_host_ram(kE) == kE && eng.dropped_at(2) == 1 && eng.dropped_at(1) == 1 &&
                        eng.dropped_at(3) == 0 && eng.dropped_at(0) == 0,
                    "kept_ gradual shrink did not advance to second coldest expert");
            require(eng.shrink_host_ram(SIZE_MAX) == 2 * kE &&
                        eng.dropped_at(0) == 1 && eng.dropped_at(1) == 1 &&
                        eng.dropped_at(2) == 1 && eng.dropped_at(3) == 1 &&
                        eng.dropped_at(4) == 0 && eng.dropped_at(5) == 0,
                    "kept_ emergency shrink_host_ram(SIZE_MAX) did not drop all 4 eligible experts");
            eng.clear_kept();
        }
        std::puts("Metal KV growth, rollback, graphs, sequences and memory reserve: OK");
    } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
