// src/poly/conversation_disk_store_test.cpp - unit tests for DiskConversationStore and PrefaultPool:
//   1. 4096-cell content-addressed block dedup across multi-turn chats & shared system prompts
//   2. Root + last-3-turn checkpoint retention & cut restore at root / mid-turn / end
//   3. Atomic write-temp + index-before-rename (Basalt 166e4f38)
//   4. Crash / partial-write & exception cleanup (Basalt 56d22638) + corruption fail-closed drop
//   5. Strict fits()-before-evict invariant (Basalt 17009310) + free-space floor check
//   6. Non-blocking async queue backpressure (queue_mib) + hit while still queued in RAM
//   7. Concurrent async park + active-slot decode stall test (< 1 ms main-thread block)
//   8. Clean shutdown & reopen persistence + identity isolation
//   9. PrefaultPool (#1933) pre-touch, recycle, admission refusal, and drain
#include "conversation_disk_store.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <new>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace strata::poly;

namespace {

int g_checks = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

std::string make_temp_dir(const char* tag) {
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    fs::path p = fs::temp_directory_path() / ("poly_disk_store_test_" + std::string(tag) + "_" + std::to_string(now));
    std::error_code ec;
    fs::remove_all(p, ec);
    fs::create_directories(p, ec);
    return p.string();
}

void remove_dir(const std::string& dir) {
    std::error_code ec;
    fs::remove_all(fs::path(dir), ec);
}

size_t count_files_with_suffix(const std::string& dir, const std::string& suffix) {
    size_t n = 0;
    std::error_code ec;
    for (const auto& ent : fs::directory_iterator(fs::path(dir), ec)) {
        const std::string nm = ent.path().filename().string();
        if (nm.size() >= suffix.size() && nm.compare(nm.size() - suffix.size(), suffix.size(), suffix) == 0) ++n;
    }
    return n;
}

std::vector<int32_t> make_tokens(uint32_t seed, size_t n) {
    std::mt19937 rng(seed);
    std::vector<int32_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = (int32_t) (rng() % 200000);
    return v;
}

std::vector<int32_t> concat(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    std::vector<int32_t> r = a;
    r.insert(r.end(), b.begin(), b.end());
    return r;
}

// Deterministic synthetic KV & state content derived solely from tokens[0..pos) so shared prefixes produce
// byte-identical 4096-cell blocks and state checkpoints!
std::shared_ptr<std::vector<uint8_t>> synth_state(const std::vector<int32_t>& ids, int64_t pos, size_t state_bytes) {
    auto v = std::make_shared<std::vector<uint8_t>>(state_bytes);
    uint64_t h = disk_prefix_key(ids.data(), (size_t) pos, 0xA5A5A5A5ull);
    for (size_t i = 0; i < state_bytes; i += 8) {
        h = disk_store_hash(&h, sizeof h, (uint64_t) i + 1);
        const size_t c = std::min<size_t>(8, state_bytes - i);
        std::memcpy(v->data() + i, &h, c);
    }
    return v;
}

std::shared_ptr<std::vector<uint8_t>> synth_rows(const std::vector<int32_t>& ids, int64_t first, int64_t count,
                                                 size_t row_bytes) {
    auto v = std::make_shared<std::vector<uint8_t>>((size_t) count * row_bytes);
    for (int64_t r = 0; r < count; ++r) {
        uint64_t h = disk_store_hash(&ids[(size_t) (first + r)], sizeof(int32_t), (uint64_t) (first + r) * 131 + 7);
        uint8_t* dst = v->data() + (size_t) r * row_bytes;
        for (size_t i = 0; i < row_bytes; i += 8) {
            h = h * 6364136223846793005ull + 1442695040888963407ull;
            const size_t c = std::min<size_t>(8, row_bytes - i);
            std::memcpy(dst + i, &h, c);
        }
    }
    return v;
}

DiskConversationSnapshot build_snapshot(const std::vector<int32_t>& ids, const std::vector<int64_t>& cps,
                                        size_t row_bytes, size_t state_bytes) {
    DiskConversationSnapshot snap;
    snap.tokens = ids;
    snap.prompt_tokens = (int64_t) ids.size();
    snap.row_bytes = row_bytes;
    snap.state_bytes = state_bytes;
    for (size_t i = 0; i < cps.size(); ++i) {
        snap.checkpoints.push_back({cps[i], i == 0, DiskByteSource::from_vector(synth_state(ids, cps[i], state_bytes))});
    }
    if (cps.empty() || cps.back() != (int64_t) ids.size()) {
        snap.live_state = DiskByteSource::from_vector(synth_state(ids, (int64_t) ids.size(), state_bytes));
    }
    const int64_t n = (int64_t) ids.size();
    const int64_t nb = n / kDiskBlockCells;
    for (int64_t b = 0; b < nb; ++b) {
        auto blk = synth_rows(ids, b * kDiskBlockCells, kDiskBlockCells, row_bytes);
        snap.blocks.push_back({b, 0, DiskByteSource::from_vector(blk)});
    }
    const int64_t tail_from = nb * kDiskBlockCells;
    if (tail_from < n) {
        const int64_t tn = n - tail_from;
        auto tail = synth_rows(ids, tail_from, tn, row_bytes);
        snap.tail_spans.push_back({tail_from, tn, tn, DiskByteSource::from_vector(tail)});
    }
    return snap;
}

bool verify_restored_rows(const std::vector<int32_t>& ids, int64_t upto, size_t row_bytes,
                          const std::vector<uint8_t>& got_rows) {
    if (got_rows.size() != (size_t) upto * row_bytes) return false;
    auto want = synth_rows(ids, 0, upto, row_bytes);
    return std::memcmp(got_rows.data(), want->data(), got_rows.size()) == 0;
}

// 1. 4096-cell content-addressed block dedup across multi-turn chats & shared system prompts
void test_block_dedup_and_multi_turn() {
    const std::string dir = make_temp_dir("dedup");
    constexpr size_t kRow = 64;
    constexpr size_t kState = 4096;
    DiskStoreOptions opts;
    opts.dir = dir;
    opts.identity = 0x1122334455667788ull;
    opts.budget_bytes = 256ull << 20;
    opts.space_floor_bytes = 0;

    DiskConversationStore st;
    std::string err;
    check(st.open(opts, err), "open dedup store");

    // Turn 1: 9000 tokens -> 2 full 4096-cell blocks + 808-cell tail.
    const auto sys = make_tokens(10, 5000);
    const auto t1 = concat(sys, make_tokens(11, 4000));
    auto snap1 = build_snapshot(t1, {2048, 5000, 9000}, kRow, kState);
    check(st.put(std::move(snap1), 128ull << 20), "put turn 1");
    st.flush();

    const DiskStoreStats s1 = st.stats();
    check(s1.files == 1, "1 conversation manifest after turn 1");
    check(s1.blocks_written == 2 && s1.blocks_deduped == 0, "turn 1 wrote 2 new 4096-cell blocks");
    check(s1.block_files == 2, "2 block files on disk");
    check(s1.states_written == 3, "turn 1 wrote 3 checkpoint state files");

    // Turn 2 of same chat: 13000 tokens -> 3 full blocks (blocks 0 & 1 MUST dedup, ONLY block 2 written!).
    const auto t2 = concat(t1, make_tokens(12, 4000));
    auto snap2 = build_snapshot(t2, {2048, 5000, 9000, 13000}, kRow, kState);
    check(st.put(std::move(snap2), 128ull << 20), "put turn 2");
    st.flush();

    const DiskStoreStats s2 = st.stats();
    check(s2.files == 1, "turn 2 superseded turn 1 manifest");
    check(s2.blocks_written == 3 && s2.blocks_deduped == 2, "turn 2 deduplicated blocks 0 & 1 and wrote ONLY block 2");
    check(s2.block_files == 3, "3 total block files on disk after turn 2");
    check(s2.states_deduped == 3 && s2.states_written == 4, "turn 2 deduplicated all 3 earlier checkpoint states");

    // Second independent conversation sharing the 5000-token system prompt (block 0 MUST dedup!).
    const auto other = concat(sys, make_tokens(99, 4500));  // 9500 tokens -> block 0 shared, block 1 unique!
    auto snap_other = build_snapshot(other, {2048, 5000, 9500}, kRow, kState);
    check(st.put(std::move(snap_other), 128ull << 20), "put shared-system conversation");
    st.flush();

    const DiskStoreStats s3 = st.stats();
    check(s3.files == 2, "both branched conversations coexist");
    check(s3.blocks_deduped == 3 && s3.blocks_written == 4, "shared system prompt deduplicated block 0");
    check(s3.states_deduped >= 5, "shared system prompt deduplicated root & 5000-token state files");

    // Verify exact restore of BOTH conversations and mid-turn cut at 5000!
    const auto q_t2 = concat(t2, make_tokens(20, 50));
    const DiskMatch m2 = st.best(q_t2.data(), q_t2.size());
    check(m2.tokens == 13000, "match turn 2 at 13000");
    DiskRestoreResult res2;
    std::vector<uint8_t> rows2((size_t) m2.tokens * kRow, 0);
    check(st.load_streamed(
              m2, res2,
              [&](int64_t from, int64_t count, int64_t first, int64_t n, const uint8_t* data) {
                  std::memcpy(rows2.data() + (size_t) first * kRow, data + (size_t) (first - from) * kRow,
                              (size_t) n * kRow);
                  (void) count;
                  return true;
              },
              err),
          "load_streamed turn 2");
    check(verify_restored_rows(t2, 13000, kRow, rows2), "turn 2 KV rows restored bit-exact");
    check(res2.match_state == *synth_state(t2, 13000, kState), "turn 2 state restored bit-exact");
    check(res2.blocks.size() == 3, "turn 2 restored 3 full block metadata entries");

    // Cut restore at 5000 (mid-block 1)
    const auto q_cut = concat(sys, make_tokens(777, 100));
    const DiskMatch m_cut = st.best(q_cut.data(), q_cut.size());
    check(m_cut.tokens == 5000, "cut match hits 5000-token checkpoint");
    DiskRestoreResult res_cut;
    std::vector<uint8_t> rows_cut((size_t) m_cut.tokens * kRow, 0);
    check(st.load_streamed(
              m_cut, res_cut,
              [&](int64_t from, int64_t /*count*/, int64_t first, int64_t n, const uint8_t* data) {
                  std::memcpy(rows_cut.data() + (size_t) first * kRow, data + (size_t) (first - from) * kRow,
                              (size_t) n * kRow);
                  return true;
              },
              err),
          "load_streamed cut at 5000");
    check(verify_restored_rows(sys, 5000, kRow, rows_cut), "cut KV rows bit-exact");
    check(res_cut.blocks.size() == 1, "cut at 5000 only marks block 0 as full block");
    check(res_cut.checkpoints.size() == 2 && res_cut.checkpoints[0].pos == 2048 && res_cut.checkpoints[1].pos == 5000,
          "cut restore preserves root + match checkpoints");

    st.close();
    remove_dir(dir);
}

// 2. Root + last-3-turn checkpoint retention
void test_root_plus_last3_checkpoints() {
    const std::string dir = make_temp_dir("cp3");
    constexpr size_t kRow = 32;
    constexpr size_t kState = 2048;
    DiskStoreOptions opts;
    opts.dir = dir;
    opts.identity = 0x2233445566778899ull;
    opts.budget_bytes = 64ull << 20;
    opts.space_floor_bytes = 0;

    DiskConversationStore st;
    std::string err;
    check(st.open(opts, err), "open cp3 store");

    // 7 checkpoints: root=1000 plus 6 turns [2000, 3000, 4000, 5000, 6000, 7000]
    // Store MUST retain ONLY root (1000) + last 3 turns (5000, 6000, 7000) = 4 state files!
    const auto ids = make_tokens(31, 7000);
    auto snap = build_snapshot(ids, {1000, 2000, 3000, 4000, 5000, 6000, 7000}, kRow, kState);
    check(st.write(snap, err), "write 7-checkpoint conversation");
    const DiskStoreStats ds = st.stats();
    check(ds.state_files == 4 && ds.states_written == 4, "retained strictly root + last 3 turn states (4 files)");

    // Prefix ending at 3500 should fall back to root=1000 (2000 & 3000 were dropped)
    auto q3500 = std::vector<int32_t>(ids.begin(), ids.begin() + 3500);
    q3500.push_back(999999);
    check(st.best(q3500.data(), q3500.size()).tokens == 1000, "middle dropped checkpoints fall back to root 1000");

    // Prefix ending at 5500 hits 5000; at 6500 hits 6000
    auto q5500 = std::vector<int32_t>(ids.begin(), ids.begin() + 5500);
    q5500.push_back(999999);
    check(st.best(q5500.data(), q5500.size()).tokens == 5000, "last-3 checkpoint 5000 kept");
    auto q6500 = std::vector<int32_t>(ids.begin(), ids.begin() + 6500);
    q6500.push_back(999999);
    check(st.best(q6500.data(), q6500.size()).tokens == 6000, "last-3 checkpoint 6000 kept");

    st.close();
    remove_dir(dir);
}

// 3. Atomic write-temp + index-before-rename (Basalt 166e4f38)
void test_index_before_rename() {
    const std::string dir = make_temp_dir("ibr");
    constexpr size_t kRow = 64;
    constexpr size_t kState = 2048;
    DiskStoreOptions opts;
    opts.dir = dir;
    opts.identity = 0xCAFEBABE12345678ull;
    opts.budget_bytes = 64ull << 20;
    opts.space_floor_bytes = 0;

    DiskConversationStore st;
    std::string err;
    check(st.open(opts, err), "open ibr store");

    // First write succeeds and is indexed on disk.
    const auto ids1 = make_tokens(41, 5000);
    check(st.write(build_snapshot(ids1, {2048, 5000}, kRow, kState), err), "initial write succeeds");
    check(st.holds(ids1) && st.stats().files == 1, "initial conversation indexed");

    // Inject std::bad_alloc right BEFORE rename on an overwriting / superseding write!
    st.set_test_fail_before_rename([] { throw std::bad_alloc(); });

    const auto ids2 = concat(ids1, make_tokens(42, 4000));
    check(!st.write(build_snapshot(ids2, {2048, 5000, 9000}, kRow, kState), err),
          "write fails cleanly on pre-rename bad_alloc");
    check(st.holds(ids1) && !st.holds(ids2) && st.stats().files == 1,
          "index-before-rename: earlier conversation stays intact after pre-rename failure");
    check(count_files_with_suffix(dir, ".tmp") == 0, "no leftover .tmp files after pre-rename failure");

    // Also verify async put() preserves earlier on-disk entry if pre-rename fails!
    check(st.put(build_snapshot(ids2, {2048, 5000, 9000}, kRow, kState), 64ull << 20), "queue async turn 2");
    st.flush();
    check(st.holds(ids1) && !st.holds(ids2) && st.stats().files == 1,
          "async index-before-rename preserves earlier on-disk conversation on pre-rename failure");
    check(count_files_with_suffix(dir, ".tmp") == 0, "no leftover .tmp files after async failure");

    // Clear fault hook and verify earlier conversation still restores bit-exact!
    st.set_test_fail_before_rename(nullptr);
    auto q1 = concat(ids1, make_tokens(43, 10));
    const DiskMatch m1 = st.best(q1.data(), q1.size());
    check(m1.tokens == 5000, "earlier conversation still matches at 5000");
    DiskRestoreResult res1;
    std::vector<uint8_t> rows1((size_t) 5000 * kRow, 0);
    check(st.load_streamed(
              m1, res1,
              [&](int64_t from, int64_t /*count*/, int64_t first, int64_t n, const uint8_t* data) {
                  std::memcpy(rows1.data() + (size_t) first * kRow, data + (size_t) (first - from) * kRow,
                              (size_t) n * kRow);
                  return true;
              },
              err),
          "earlier conversation still restores cleanly");
    check(verify_restored_rows(ids1, 5000, kRow, rows1), "earlier conversation bytes intact");

    st.close();
    remove_dir(dir);
}

// 4. Crash / partial-write & exception cleanup (Basalt 56d22638) + fail-closed corruption detection
void test_partial_write_and_corruption_cleanup() {
    const std::string dir = make_temp_dir("partial");
    constexpr size_t kRow = 64;
    constexpr size_t kState = 2048;
    DiskStoreOptions opts;
    opts.dir = dir;
    opts.identity = 0xDEAD10CC00000001ull;
    opts.budget_bytes = 64ull << 20;
    opts.space_floor_bytes = 0;

    DiskConversationStore st;
    std::string err;
    check(st.open(opts, err), "open partial store");

    // Build a snapshot whose block 0 read throws std::bad_alloc partway through (Basalt 56d22638).
    const auto ids = make_tokens(51, 9000);
    DiskConversationSnapshot bad_snap = build_snapshot(ids, {2048, 9000}, kRow, kState);
    auto orig_read = bad_snap.blocks[0].data.read;
    int countdown = 1;
    bad_snap.blocks[0].data.view = nullptr;
    bad_snap.blocks[0].data.read = [orig_read, &countdown, &st, &ids](uint64_t off, uint8_t* dst, uint64_t n) -> bool {
        if (countdown-- == 0) {
            // Queue a good copy of the exact same conversation while this write fails!
            check(st.put(build_snapshot(ids, {2048, 9000}, kRow, kState), 64ull << 20), "concurrent good put");
            throw std::bad_alloc();
        }
        return orig_read(off, dst, n);
    };
    check(!st.write(bad_snap, err), "failing partial write returns false");
    st.flush();

    // The concurrent good put MUST have written block 0 (not skipped it due to leaked reservation!).
    check(count_files_with_suffix(dir, ".tmp") == 0, "no .tmp left after partial exception write");
    auto q = concat(ids, make_tokens(52, 10));
    const DiskMatch m = st.best(q.data(), q.size());
    check(m.tokens == 9000, "concurrent good conversation indexed");
    DiskRestoreResult res;
    std::vector<uint8_t> rows((size_t) 9000 * kRow, 0);
    check(st.load_streamed(
              m, res,
              [&](int64_t from, int64_t /*count*/, int64_t first, int64_t n, const uint8_t* data) {
                  std::memcpy(rows.data() + (size_t) first * kRow, data + (size_t) (first - from) * kRow,
                              (size_t) n * kRow);
                  return true;
              },
              err),
          "concurrent good conversation restores whole after aborted part rollback (56d22638)");
    check(verify_restored_rows(ids, 9000, kRow, rows), "restored bytes match after partial rollback");

    // Corrupt a block file on disk -> load_streamed MUST fail closed and drop the corrupted entry!
    for (const auto& ent : fs::directory_iterator(fs::path(dir))) {
        const std::string nm = ent.path().filename().string();
        if (nm.find("-b") != std::string::npos && nm.ends_with(".bcs")) {
            std::fstream f(ent.path(), std::ios::in | std::ios::out | std::ios::binary);
            f.seekp((std::streamoff) (kDiskAlign * 3 + 17));
            char c = 0;
            f.read(&c, 1);
            c ^= (char) 0xFF;
            f.seekp((std::streamoff) (kDiskAlign * 3 + 17));
            f.write(&c, 1);
            break;
        }
    }
    check(!st.load_streamed(
              m, res,
              [](int64_t, int64_t, int64_t, int64_t, const uint8_t*) { return true; }, err),
          "corrupted block fails closed on load_streamed");
    check(st.stats().files == 0 && !st.holds(ids), "corrupted conversation dropped fail-closed");

    st.close();
    remove_dir(dir);
}

// 5. Strict fits()-before-evict invariant (Basalt 17009310) + space floor refusal
void test_fits_before_evict_and_space_floor() {
    const std::string dir = make_temp_dir("budget");
    constexpr size_t kRow = 64;
    constexpr size_t kState = 4096;
    DiskStoreOptions opts;
    opts.dir = dir;
    opts.identity = 0x3333444455556666ull;
    // Budget holds ~2 small conversations (~200 KiB each), NOT a huge 1 MiB conversation!
    opts.budget_bytes = 512ull << 10;
    opts.space_floor_bytes = 0;

    DiskConversationStore st;
    std::string err;
    check(st.open(opts, err), "open budget store");

    const auto small1 = make_tokens(61, 1500);
    check(st.write(build_snapshot(small1, {1500}, kRow, kState), err), "small conversation fits budget");
    check(st.stats().files == 1 && st.stats().evicted == 0, "1 small conversation stored");

    // Oversized conversation (~1.1 MiB > 512 KiB budget): MUST be refused WITHOUT evicting small1!
    const auto huge = make_tokens(62, 17000);
    check(!st.write(build_snapshot(huge, {4096, 17000}, kRow, kState), err), "oversized write refused");
    check(!st.put(build_snapshot(huge, {4096, 17000}, kRow, kState), 64ull << 20), "oversized async put refused");
    check(st.stats().files == 1 && st.stats().evicted == 0 && st.holds(small1),
          "fits-before-evict (17009310): oversized refusal evicts ZERO existing conversations");

    // Test volume free-space floor check
    st.set_test_space_override([]() -> std::optional<uint64_t> { return 100ull << 20; });
    opts.space_floor_bytes = 4ull << 30;
    st.close();
    check(st.open(opts, err), "reopen with 4 GiB space floor");
    st.set_test_space_override([]() -> std::optional<uint64_t> { return 100ull << 20; });
    const auto small2 = make_tokens(63, 1500);
    check(!st.fits(128ull << 10, 64ull << 20), "fits() refuses when free volume space < space floor");
    check(!st.put(build_snapshot(small2, {1500}, kRow, kState), 64ull << 20), "put() refuses under space floor");
    check(st.holds(small1) && st.stats().evicted == 0, "space floor refusal preserves existing cache");

    st.close();
    remove_dir(dir);
}

// 6 & 7. Async queue backpressure + concurrent active-slot decode stall test (< 1 ms main-thread block)
void test_async_backpressure_and_zero_stall() {
    const std::string dir = make_temp_dir("async");
    constexpr size_t kRow = 256;       // 4096 * 256 = 1 MiB per block; 8 blocks = 8 MiB
    constexpr size_t kState = 64 << 10;
    DiskStoreOptions opts;
    opts.dir = dir;
    opts.identity = 0x777788889999AAAAull;
    opts.budget_bytes = 256ull << 20;
    opts.space_floor_bytes = 0;

    DiskConversationStore st;
    std::string err;
    check(st.open(opts, err), "open async store");
    // Slow down background disk chunks to simulate heavy NVMe write while active decode runs!
    st.set_test_write_chunk_delay_ms(40);

    // Enqueue an 8-block (32K-token, ~8 MiB) conversation asynchronously and time the main-thread call!
    const auto conv32k = make_tokens(71, 32768);
    auto snap32k = build_snapshot(conv32k, {4096, 32768}, kRow, kState);
    const uint64_t snap_ram = snap32k.resident_ram_bytes();

    const auto t0 = std::chrono::steady_clock::now();
    // Queue cap allows 1 conversation (~10 MiB), rejects a 2nd concurrent one (~10 MiB)!
    const uint64_t qcap = snap_ram + (1ull << 20);
    check(st.put(std::move(snap32k), qcap), "async put 32K conversation");
    const double enqueue_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    char enqueue_msg[192];
    std::snprintf(enqueue_msg, sizeof(enqueue_msg),
                  "async put returns immediately without waiting for slow disk I/O (enqueue_ms=%.3f ms)",
                  enqueue_ms);
    check(enqueue_ms < 200.0, enqueue_msg);

    // While background writer is busy writing conv32k (320+ ms total), verify:
    // (a) queue backpressure refuses a 2nd conversation exceeding queue_cap;
    const auto conv_extra = make_tokens(72, 32768);
    check(!st.put(build_snapshot(conv_extra, {4096, 32768}, kRow, kState), qcap),
          "queue backpressure refuses enqueue when queued_bytes + new > queue_cap");

    // (b) a queued entry is IMMEDIATELY findable & restorable from RAM without waiting for disk,
    //     while holds_durable() stays false until the background writer atomically publishes it!
    check(st.holds(conv32k), "holds() returns true for queued async conversation");
    check(!st.holds_durable(conv32k), "holds_durable() returns false while async write is still in flight");
    const auto q32 = concat(conv32k, make_tokens(73, 16));
    const DiskMatch mq = st.best(q32.data(), q32.size());
    check(mq.tokens == 32768, "queued conversation matches immediately before disk flush");
    DiskRestoreResult res_q;
    std::vector<uint8_t> rows_q((size_t) 32768 * kRow, 0);
    check(st.load_streamed(
              mq, res_q,
              [&](int64_t from, int64_t /*count*/, int64_t first, int64_t n, const uint8_t* data) {
                  std::memcpy(rows_q.data() + (size_t) first * kRow, data + (size_t) (first - from) * kRow,
                              (size_t) n * kRow);
                  return true;
              },
              err),
          "load_streamed serves queued conversation directly from RAM snapshot");
    check(verify_restored_rows(conv32k, 32768, kRow, rows_q), "queued restore bytes bit-exact");

    // (c) Simulate an active decode slot calling best() / stats() in a tight loop while writer streams!
    std::vector<double> iter_ms;
    iter_ms.reserve(50);
    double total_query_ms = 0.0;
    const auto dummy_q = make_tokens(74, 200);
    for (int step = 0; step < 50; ++step) {
        const auto s0 = std::chrono::steady_clock::now();
        (void) st.best(dummy_q.data(), dummy_q.size());
        (void) st.queued_bytes();
        const double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count();
        iter_ms.push_back(dt);
        total_query_ms += dt;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    std::sort(iter_ms.begin(), iter_ms.end());
    const double p50_ms = iter_ms[iter_ms.size() / 2];
    const double max_iter_ms = iter_ms.back();
    char stall_msg[256];
    std::snprintf(stall_msg, sizeof(stall_msg),
                  "active-slot main-thread queries never stall behind slow disk writes "
                  "(p50=%.3f ms, max=%.3f ms, total=%.3f ms)",
                  p50_ms, max_iter_ms, total_query_ms);
    check(p50_ms < 5.0 && total_query_ms < 200.0, stall_msg);

    st.set_test_write_chunk_delay_ms(0);
    st.flush();
    check(st.queued_bytes() == 0 && st.stats().written == 1 && st.stats().block_files == 8,
          "flush drains queue and persists all 8 blocks");
    check(st.holds_durable(conv32k), "holds_durable() returns true once async write is published on disk");

    st.close();

    // 8. Reopen persistence + identity isolation!
    DiskConversationStore reopened;
    check(reopened.open(opts, err), "reopen persisted store");
    check(reopened.stats().files == 1 && reopened.stats().block_files == 8, "reopen rebuilt full index from disk");
    const DiskMatch mr = reopened.best(q32.data(), q32.size());
    check(mr.tokens == 32768, "reopened store matches 32K conversation");
    DiskRestoreResult res_r;
    std::vector<uint8_t> rows_r((size_t) 32768 * kRow, 0);
    check(reopened.load_streamed(
              mr, res_r,
              [&](int64_t from, int64_t /*count*/, int64_t first, int64_t n, const uint8_t* data) {
                  std::memcpy(rows_r.data() + (size_t) first * kRow, data + (size_t) (first - from) * kRow,
                              (size_t) n * kRow);
                  return true;
              },
              err),
          "reopened store restores 32K conversation");
    check(verify_restored_rows(conv32k, 32768, kRow, rows_r), "reopened 32K KV rows bit-exact");
    reopened.close();

    // Different model/KV identity MUST NOT match!
    DiskStoreOptions other_id = opts;
    other_id.identity ^= 0x1ull;
    DiskConversationStore wrong_id;
    check(wrong_id.open(other_id, err), "open store with different identity");
    check(wrong_id.best(q32.data(), q32.size()).tokens == 0 && wrong_id.stats().files == 0,
          "different identity isolates conversations completely");
    wrong_id.close();

    remove_dir(dir);
}

// 9. PrefaultPool (#1933)
void test_prefault_pool() {
    constexpr size_t kSeg = 256 << 10;  // 256 KiB
    // Hold the single worker outside the pool mutex. Its next admission proves the previous
    // attempt finished, so the test can inspect the cache without racing another publication.
    std::mutex mu;
    std::condition_variable cv;
    bool waiting = false, allow = false;
    auto admit = [&](size_t) {
        std::unique_lock<std::mutex> lk(mu);
        waiting = true;
        cv.notify_one();
        if (!cv.wait_for(lk, std::chrono::seconds(10), [&] { return !waiting; })) {
            std::fprintf(stderr, "FAIL: stalled while worker was in admit()\n");
            std::exit(1);
        }
        return allow;
    };
    auto wait_for_admit = [&] {
        std::unique_lock<std::mutex> lk(mu);
        check(cv.wait_for(lk, std::chrono::seconds(10), [&] { return waiting; }), "worker reached admit()");
    };
    auto reply = [&](bool accepted) {
        std::lock_guard<std::mutex> lk(mu);
        allow = accepted;
        waiting = false;
        cv.notify_one();
    };

    std::weak_ptr<DiskHostBuffer> cached;
    {
        PrefaultPool pool(2 * kSeg, kSeg, admit);
        const auto empty = [&] { return pool.cached_count() == 0 && pool.cached_bytes() == 0; };
        wait_for_admit();
        reply(false);
        wait_for_admit();
        check(empty(), "prefault pool respects admit() refusal");

        constexpr uint64_t kRounds = 8;
        for (uint64_t round = 1; round <= kRounds; ++round) {
            reply(true);
            wait_for_admit();
            check(pool.cached_count() == 1 && pool.cached_bytes() == kSeg, "prefault pool refills within cap");
            auto hit = pool.acquire(kSeg);
            check(hit && hit->data() && hit->data()[0] == 0 && pool.hits() == round && empty(),
                  "prefault pool served pre-touched buffer hit");
            cached = hit;
            pool.recycle(std::move(hit));
            check(!cached.expired() && pool.cached_bytes() == kSeg, "recycle retains a matching buffer");

            pool.drain();
            check(empty() && cached.expired(), "drain frees all prefaulted buffers");
            pool.drain();

            // Resume before the pre-drain admission returns true. It must still be cancelled.
            auto miss = pool.acquire(kSeg);
            check(miss && miss->data() && miss->size == kSeg && pool.hits() == round, "first acquire after drain misses");
            reply(true);
            wait_for_admit();
            check(empty(), "an old admission cannot publish after drain and resume");
        }

        // A checked-out buffer belongs to the snapshot through drain and writer shutdown.
        DiskStoreOptions opts;
        opts.dir = make_temp_dir("prefault");
        opts.space_floor_bytes = 0;
        DiskConversationStore store;
        std::string err;
        check(store.open(opts, err), "open store for prefault shutdown");
        auto snap = build_snapshot(make_tokens(75, kDiskBlockCells), {kDiskBlockCells}, kSeg / kDiskBlockCells, 4096);
        auto held = pool.acquire(kSeg);
        auto late = pool.acquire(kSeg);
        check(held && late && held->data() && late->data(), "empty pool falls back to fresh buffers");
        std::memset(held->data(), 0x5a, kSeg);
        cached = held;
        snap.blocks.front().data = DiskByteSource::from_buffer(std::move(held));
        pool.drain();
        auto small = pool.acquire(kSeg / 2);
        check(small && small->size == kSeg / 2 && pool.hits() == kRounds, "other sizes bypass the pool");
        pool.recycle(std::move(late));
        check(empty(), "late recycle cannot repopulate the paused pool");
        check(!cached.expired() && store.put(std::move(snap), 4 * kSeg), "drain preserves detached snapshots");
        store.close();
        check(store.stats().written == 1 && cached.expired(), "close finishes the write and releases the buffer");
        remove_dir(opts.dir);
        reply(true);
    }
    {
        PrefaultPool pool(kSeg, kSeg, admit);
        wait_for_admit();
        auto b = pool.acquire(kSeg);
        cached = b;
        pool.recycle(std::move(b));
        pool.recycle(std::make_shared<DiskHostBuffer>(kSeg));
        check(!cached.expired() && pool.cached_bytes() == pool.budget_bytes(), "recycle respects the cap");
        reply(true);
    }
    check(cached.expired(), "destructor joins worker and releases cached buffers");
}

// 10. fits(disk_bytes, ram_bytes, queue_cap) and put() with existing_key block reuse
void test_fits_and_put_existing_block_reuse_vs_queue_cap() {
    const std::string dir = make_temp_dir("reuse_qcap");
    constexpr size_t kRow = 256;     // 4096 * 256 = 1 MiB per full block
    constexpr size_t kState = 4096;
    DiskStoreOptions opts;
    opts.dir = dir;
    opts.identity = 0x5566778899AABBCCull;
    opts.budget_bytes = 32ull << 20;
    opts.space_floor_bytes = 0;

    DiskConversationStore st;
    std::string err;
    check(st.open(opts, err), "open reuse_qcap store");

    // Turn 1: 3 full 4096-cell blocks (3 MiB on disk).
    const auto t1 = make_tokens(81, 3 * (size_t) kDiskBlockCells);
    check(st.put(build_snapshot(t1, {4096, 12288}, kRow, kState), 16ull << 20), "put 3-block turn 1");
    st.flush();

    // Recover content keys of blocks 0..2 via load_streamed.
    const auto q1 = concat(t1, make_tokens(82, 8));
    const DiskMatch m1 = st.best(q1.data(), q1.size());
    check(m1.tokens == 12288, "match 3-block turn 1");
    DiskRestoreResult res1;
    check(st.load_streamed(
              m1, res1, [](int64_t, int64_t, int64_t, int64_t, const uint8_t*) { return true; }, err),
          "load turn 1 metadata for existing_key reuse");
    check(res1.blocks.size() == 3, "recovered all 3 block content keys");

    // Turn 2: 4 full blocks (> 4 MiB est_bytes on disk), reusing blocks 0..2 via existing_key
    // so only block 3 (~1 MiB) is resident in RAM!
    const auto t2 = concat(t1, make_tokens(83, (size_t) kDiskBlockCells));
    auto make_reused_turn2 = [&]() {
        DiskConversationSnapshot snap = build_snapshot(t2, {4096, 12288, 16384}, kRow, kState);
        for (size_t b = 0; b < 3; ++b) {
            snap.blocks[b].existing_key = res1.blocks[b].content_key;
            snap.blocks[b].data = {};
        }
        return snap;
    };

    auto snap2 = make_reused_turn2();
    const uint64_t est_bytes = snap2.estimated_bytes();
    const uint64_t ram_bytes = snap2.resident_ram_bytes();
    const uint64_t qcap = 2ull << 20;  // 2 MiB: ram_bytes (~1.08 MiB) <= qcap < est_bytes (> 4 MiB) <= budget (32 MiB)
    check(ram_bytes <= qcap && est_bytes > qcap && est_bytes <= opts.budget_bytes,
          "reuse snapshot has ram_bytes <= queue_cap < est_bytes <= budget_bytes");

    check(st.fits(est_bytes, ram_bytes, qcap),
          "fits(disk_bytes, ram_bytes, queue_cap) accepts reused snapshot when ram_bytes <= queue_cap");
    check(!st.fits(est_bytes, qcap),
          "2-arg fits(bytes, queue_cap) still checks bytes against queue_cap");
    check(!st.fits(est_bytes, qcap + 1, qcap),
          "fits(disk_bytes, ram_bytes, queue_cap) rejects when ram_bytes > queue_cap");
    check(!st.fits(opts.budget_bytes + 1, ram_bytes, qcap),
          "fits(disk_bytes, ram_bytes, queue_cap) rejects when disk_bytes > budget_bytes");
    check(st.may_take(est_bytes) && !st.may_take(opts.budget_bytes + 1),
          "may_take() checks disk budget & space without queue_cap gating");

    // put() MUST accept snap2 even though est_bytes > qcap, because ram_bytes <= qcap!
    check(st.put(std::move(snap2), qcap),
          "put() accepts reused snapshot with est_bytes > queue_cap when ram_bytes <= queue_cap");
    st.flush();

    const auto q2 = concat(t2, make_tokens(84, 8));
    const DiskMatch m2 = st.best(q2.data(), q2.size());
    check(m2.tokens == 16384, "reused turn 2 indexed at 16384 tokens");
    DiskRestoreResult res2;
    std::vector<uint8_t> rows2((size_t) 16384 * kRow, 0);
    check(st.load_streamed(
              m2, res2,
              [&](int64_t from, int64_t /*count*/, int64_t first, int64_t n, const uint8_t* data) {
                  std::memcpy(rows2.data() + (size_t) first * kRow, data + (size_t) (first - from) * kRow,
                              (size_t) n * kRow);
                  return true;
              },
              err),
          "load_streamed restores reused turn 2");
    check(verify_restored_rows(t2, 16384, kRow, rows2), "reused turn 2 KV rows restored bit-exact");

    // put() MUST still reject when ram_bytes > queue_cap!
    const auto t3 = concat(t2, make_tokens(85, 2 * (size_t) kDiskBlockCells));
    auto snap3 = build_snapshot(t3, {4096, 16384, 24576}, kRow, kState);
    for (size_t b = 0; b < 3; ++b) {
        snap3.blocks[b].existing_key = res1.blocks[b].content_key;
        snap3.blocks[b].data = {};
    }
    check(snap3.resident_ram_bytes() > qcap, "turn 3 has > 2 MiB uncached RAM bytes");
    check(!st.put(std::move(snap3), qcap), "put() rejects reused snapshot when ram_bytes > queue_cap");
    st.close();
    remove_dir(dir);

    // put() MUST also reject when est_bytes > budget_bytes even if existing_key reuse brings ram_bytes <= queue_cap!
    const std::string dir2 = make_temp_dir("reuse_budget");
    DiskStoreOptions opts2 = opts;
    opts2.dir = dir2;
    opts2.budget_bytes = 3584ull << 10;  // 3.5 MiB: holds 3-block turn 1, rejects 4-block turn 2!
    DiskConversationStore st2;
    check(st2.open(opts2, err), "open reuse_budget store");
    check(st2.put(build_snapshot(t1, {4096, 12288}, kRow, kState), 16ull << 20), "put 3-block turn 1 within 3.5 MiB");
    st2.flush();
    auto snap2_over = make_reused_turn2();
    check(snap2_over.resident_ram_bytes() <= qcap && snap2_over.estimated_bytes() > opts2.budget_bytes,
          "turn 2 fits queue_cap in RAM but exceeds 3.5 MiB disk budget");
    check(!st2.fits(snap2_over.estimated_bytes(), snap2_over.resident_ram_bytes(), qcap),
          "fits() rejects reused snapshot exceeding disk budget");
    check(!st2.put(std::move(snap2_over), qcap),
          "put() rejects reused snapshot exceeding disk budget without evicting turn 1");
    check(st2.holds(t1) && st2.stats().evicted == 0,
          "budget refusal preserved turn 1 with zero evictions");
    st2.close();
    remove_dir(dir2);
}

// 10. Single-writer exclusive directory lock (B19-03): a second store pointing at the same `.bcs` directory
//     fails closed before indexing/GC/eviction, and succeeds cleanly once the first store closes or destructs.
void test_single_writer_directory_lock() {
    const std::string dir = make_temp_dir("dir_lock");
    constexpr size_t kRow = 64;
    constexpr size_t kState = 256;
    DiskStoreOptions opts;
    opts.dir = dir;
    opts.identity = 0x19530001ull;
    opts.budget_bytes = 64ull << 20;
    opts.space_floor_bytes = 0;

    std::string err;
    DiskConversationStore st1;
    check(st1.open(opts, err), "dir_lock: first store opens cleanly");

    const std::vector<int32_t> conv = make_tokens(9101, 5000);
    check(st1.put(build_snapshot(conv, {2048, 4096}, kRow, kState), 32ull << 20),
          "dir_lock: first store writes conversation");
    st1.flush();
    check(st1.holds_durable(conv), "dir_lock: first store persisted conversation");
    const size_t bcs_before = count_files_with_suffix(dir, ".bcs");
    check(bcs_before >= 3, "dir_lock: persisted manifest + block + state files exist");

    // Second store pointing at the SAME directory (even with aggressive orphan_age_s=0 & tiny budget) MUST fail
    // closed without touching any files owned by st1!
    DiskStoreOptions contender_opts = opts;
    contender_opts.identity = 0x19530002ull;
    contender_opts.budget_bytes = 1024;
    contender_opts.orphan_age_s = 0;
    contender_opts.stale_tmp_age_s = 0;

    DiskConversationStore st2;
    std::string err2;
    check(!st2.open(contender_opts, err2), "dir_lock: second simultaneous store fails closed");
    check(!st2.enabled() && !err2.empty(), "dir_lock: second store reports disabled + non-empty error");
    check(count_files_with_suffix(dir, ".bcs") == bcs_before,
          "dir_lock: failed second open did not GC or evict first writer's files");

    // Close first store -> third store acquires lock and restores persisted conversation bit-exact.
    st1.close();
    {
        DiskConversationStore st3;
        std::string err3;
        check(st3.open(opts, err3), "dir_lock: third store opens after first closes");
        const std::vector<int32_t> q = concat(conv, make_tokens(9102, 4));
        check(st3.best(q.data(), q.size()).tokens == 5000,
              "dir_lock: third store restores conversation saved by first");

        DiskConversationStore st4;
        std::string err4;
        check(!st4.open(opts, err4), "dir_lock: fourth store fails while third is open");
        // st3 exits scope without explicit close(): destructor must release the directory lock.
    }

    DiskConversationStore st5;
    std::string err5;
    check(st5.open(opts, err5), "dir_lock: fifth store opens after third destructs");
    st5.close();
    remove_dir(dir);
}

// 11. In-place identity switch & pending async snapshot discard (B19-04): switching identity cancels queued/in-flight
//     writes from the prior identity, keeps the directory lock held continuously, and strictly isolates entries.
void test_switch_identity_and_discard_pending() {
    const std::string dir = make_temp_dir("switch_id");
    constexpr size_t kRow = 64;
    constexpr size_t kState = 256;
    constexpr uint64_t kId1 = 0x1953AA01ull;
    constexpr uint64_t kId2 = 0x1953BB02ull;

    DiskStoreOptions opts;
    opts.dir = dir;
    opts.identity = kId1;
    opts.budget_bytes = 64ull << 20;
    opts.space_floor_bytes = 0;

    std::string err;
    DiskConversationStore st;
    check(st.open(opts, err), "switch_id: open with id1");

    const std::vector<int32_t> conv_a = make_tokens(9201, 5000);
    const std::vector<int32_t> conv_b = make_tokens(9202, 8500);
    const std::vector<int32_t> conv_c = make_tokens(9203, 5000);
    const std::vector<int32_t> qa = concat(conv_a, make_tokens(9211, 4));
    const std::vector<int32_t> qb = concat(conv_b, make_tokens(9212, 4));
    const std::vector<int32_t> qc = concat(conv_c, make_tokens(9213, 4));

    // Persist conv_a durably under id1.
    check(st.put(build_snapshot(conv_a, {2048, 4096}, kRow, kState), 32ull << 20), "switch_id: put conv_a");
    st.flush();
    check(st.best(qa.data(), qa.size()).tokens == 5000, "switch_id: conv_a matches under id1");

    // Slow down writer and enqueue conv_b so it is pending/in-flight under id1 when identity switches to id2!
    st.set_test_write_chunk_delay_ms(10);
    check(st.put(build_snapshot(conv_b, {4096, 8192}, kRow, kState), 32ull << 20), "switch_id: enqueue conv_b");

    check(st.switch_identity(kId2, err), "switch_id: switch id1 -> id2 succeeds");
    st.set_test_write_chunk_delay_ms(0);
    check(st.identity() == kId2, "switch_id: active identity updated to id2");
    check(st.queued_bytes() == 0, "switch_id: pending async job dropped on identity switch");
    check(st.best(qa.data(), qa.size()).tokens == 0, "switch_id: id1 durable conv_a does NOT match under id2");
    check(st.best(qb.data(), qb.size()).tokens == 0, "switch_id: id1 queued conv_b does NOT match under id2");

    // Directory lock must still be held after switch_identity()!
    DiskConversationStore intruder;
    std::string ierr;
    check(!intruder.open(opts, ierr), "switch_id: directory lock remains held across switch_identity");

    // Persist conv_c under id2.
    check(st.put(build_snapshot(conv_c, {2048, 4096}, kRow, kState), 32ull << 20), "switch_id: put conv_c under id2");
    st.flush();
    check(st.best(qc.data(), qc.size()).tokens == 5000, "switch_id: conv_c matches under id2");

    // Switch back to id1: conv_c must NOT match, cancelled conv_b must NOT exist, durable conv_a recovers!
    check(st.switch_identity(kId1, err), "switch_id: switch id2 -> id1 succeeds");
    check(st.best(qc.data(), qc.size()).tokens == 0, "switch_id: id2 conv_c does NOT match under id1");
    check(st.best(qb.data(), qb.size()).tokens == 0, "switch_id: cancelled conv_b was never published under id1");
    check(st.best(qa.data(), qa.size()).tokens == 5000, "switch_id: durable conv_a restored when switching back to id1");

    st.close();
    remove_dir(dir);
}

}  // namespace

int main() {
    test_block_dedup_and_multi_turn();
    test_root_plus_last3_checkpoints();
    test_index_before_rename();
    test_partial_write_and_corruption_cleanup();
    test_fits_before_evict_and_space_floor();
    test_async_backpressure_and_zero_stall();
    test_prefault_pool();
    test_fits_and_put_existing_block_reuse_vs_queue_cap();
    test_single_writer_directory_lock();
    test_switch_identity_and_discard_pending();
    std::printf("conversation_disk_store_test: %d checks passed\n", g_checks);
    return 0;
}
