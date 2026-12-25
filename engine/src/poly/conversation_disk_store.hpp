// src/poly/conversation_disk_store.hpp - non-blocking async conversation disk-tier store (.bcs-style 4096-cell
// content-addressed KV block files + root & last-3-turn state checkpoints).
//
// Modeled on Basalt's ConversationStore architecture and adapted to PolyStrata's model-agnostic
// save_rows()/load_rows() & save_state()/load_state() contract:
//   - Content-addressed 4096-cell KV block files (<id>-b<key>.bcs) keyed by model/KV identity + cumulative
//     token prefix hash + payload block hashes, so multi-turn conversations and shared system prompts
//     deduplicate blocks and write ONLY new blocks.
//   - Root + last-3-turn state checkpoint files (<id>-s<key>.bcs), content-addressed and deduplicated.
//   - Conversation manifest files (<id>-<key>.bcs) holding token IDs, checkpoint references, block keys, and
//     trailing non-full-block KV spans.
//   - Dedicated background writer thread streaming 8 MiB chunks from detached snapshots so active decode
//     slots keep decoding with zero main-thread disk stall.
//   - Parallel 4 MiB verified chunk readers with streaming restore callback (no full-conversation RAM copy
//     required on restore).
//   - Strict invariants:
//       * fits() budget & free-space check BEFORE eviction (an oversized conversation never evicts existing
//         cached conversations only to fail admission).
//       * Index entry & supersession prepared BEFORE atomic rename (cross-platform POSIX rename / Windows
//         MoveFileExW MOVEFILE_REPLACE_EXISTING); allocation failure leaves existing entries intact.
//       * Partial-write and exception cleanup removes staged .tmp files and rolls back part-file
//         reservations so a concurrent or subsequent write cleanly writes every referenced part.
//   - Opt-in PrefaultPool (#1933) pre-touches host buffers on a background thread when prefault_mib > 0.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "kv_cold_layout.hpp"

namespace strata::poly {

inline constexpr uint32_t kDiskStoreFormat = 1;
inline constexpr int64_t kDiskBlockCells = 4096;
inline constexpr uint64_t kDiskAlign = 4096;
inline constexpr uint64_t kDiskHashBlock = 1ull << 20;           // 1 MiB per payload hash
inline constexpr uint64_t kDiskWriteChunk = 8ull << 20;          // 8 MiB streamed write chunk
inline constexpr uint64_t kDiskReadChunk = 4ull << 20;           // 4 MiB streamed read chunk
inline constexpr int kDiskTurnStates = 3;                        // root + last 3 turn-end checkpoints
inline constexpr uint64_t kDiskDefaultSpaceFloor = 4ull << 30;   // keep 4 GiB free on volume

/// Deterministic 64-bit XXH64-style hash used for content addressing, identity fingerprinting, and block checksums.
uint64_t disk_store_hash(const void* data, size_t n, uint64_t seed);

/// Cumulative prefix hash binding `identity` and `ids[0..n)`.
uint64_t disk_prefix_key(const int32_t* ids, size_t n, uint64_t identity);

/// Whether the async write queue can accept `bytes` behind `queued` bytes under `queue_cap`.
inline bool disk_queue_takes(uint64_t queued, uint64_t bytes, uint64_t queue_cap) {
    return bytes <= queue_cap && queued <= queue_cap - bytes;
}

/// 4096-byte-aligned owned host buffer (null when allocation fails).
struct DiskAlignedBuf {
    void* ptr = nullptr;
    size_t capacity = 0;

    DiskAlignedBuf() = default;
    explicit DiskAlignedBuf(size_t bytes);
    ~DiskAlignedBuf();
    DiskAlignedBuf(const DiskAlignedBuf&) = delete;
    DiskAlignedBuf& operator=(const DiskAlignedBuf&) = delete;
    DiskAlignedBuf(DiskAlignedBuf&& other) noexcept;
    DiskAlignedBuf& operator=(DiskAlignedBuf&& other) noexcept;

    uint8_t* data() const { return static_cast<uint8_t*>(ptr); }
    explicit operator bool() const { return ptr != nullptr; }
};

/// Owned mutable/immutable host buffer for detached async snapshots (optionally recycled via PrefaultPool).
struct DiskHostBuffer {
    uint8_t* ptr = nullptr;
    size_t size = 0;
    bool aligned = false;

    DiskHostBuffer() = default;
    explicit DiskHostBuffer(size_t n, bool prefault_touch = false);
    ~DiskHostBuffer();
    DiskHostBuffer(const DiskHostBuffer&) = delete;
    DiskHostBuffer& operator=(const DiskHostBuffer&) = delete;

    uint8_t* data() const { return ptr; }
    explicit operator bool() const { return ptr != nullptr || size == 0; }
};

/// Opt-in background prefaulted host buffer pool (#1933). Zero overhead / no thread when budget_bytes == 0.
class PrefaultPool {
public:
    PrefaultPool(uint64_t budget_bytes, size_t target_buf_bytes, std::function<bool(size_t)> admit = {});
    ~PrefaultPool();
    PrefaultPool(const PrefaultPool&) = delete;
    PrefaultPool& operator=(const PrefaultPool&) = delete;

    /// Acquire a host buffer of `bytes` bytes (from prefaulted pool on exact size match, else freshly allocated).
    std::shared_ptr<DiskHostBuffer> acquire(size_t bytes);
    /// Return a matching buffer if the pool is active and has room. While drained, drop it.
    void recycle(std::shared_ptr<DiskHostBuffer> buf);
    /// Release all cached buffers and pause refills until the next target-size acquire() takes mu_.
    /// Does not wait for admission or page touching. An attempt already in flight cannot publish,
    /// even if acquire() resumes the pool before it finishes. Checked-out buffers remain valid.
    void drain();

    uint64_t budget_bytes() const { return budget_bytes_; }
    uint64_t cached_bytes() const;
    size_t cached_count() const;
    uint64_t hits() const { return hits_.load(std::memory_order_relaxed); }

private:
    void worker();
    bool can_cache_locked() const { return !paused_ && target_bytes_ <= budget_bytes_ - cached_bytes_; }

    uint64_t budget_bytes_ = 0;
    size_t target_bytes_ = 0;
    std::function<bool(size_t)> admit_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<DiskHostBuffer>> ready_;
    uint64_t cached_bytes_ = 0;
    bool stop_ = false;
    bool paused_ = false;
    bool cancel_refill_ = false;  // Only the single worker clears this, when starting a new attempt.
    std::atomic<uint64_t> hits_{0};
    std::thread thread_;
};

/// Abstract byte reader for snapshot/streaming serialization.
struct DiskByteSource {
    uint64_t size = 0;
    std::function<const uint8_t*(uint64_t off, uint64_t len)> view;
    std::function<bool(uint64_t off, uint8_t* dst, uint64_t len)> read;
    std::shared_ptr<const void> owner;

    static DiskByteSource from_buffer(std::shared_ptr<const DiskHostBuffer> buf);
    static DiskByteSource from_raw(const void* data, uint64_t bytes, std::shared_ptr<const void> owner = {});
    static DiskByteSource from_vector(std::shared_ptr<const std::vector<uint8_t>> vec);
    /// Zero-RAM lazy POSIX FD reader for layer-major interleaved cold KV blocks (n_layers * block_layer_bytes).
    static DiskByteSource from_mounted_kv(const MountedKvBlock& mb, int n_layers, uint64_t block_layer_bytes);
};

struct DiskCheckpointSnapshot {
    int64_t pos = 0;
    bool is_root = false;
    DiskByteSource state;
    uint64_t existing_key = 0;    ///< non-zero: reuse already-stored state file without re-copying bytes
};

struct DiskBlockSnapshot {
    int64_t block_index = 0;      ///< cell range [block_index * 4096, (block_index + 1) * 4096)
    uint64_t existing_key = 0;    ///< non-zero: reuse already-stored block file without re-copying bytes
    DiskByteSource data;          ///< legacy: 4096 * row_bytes bytes when existing_key == 0 and !split
    DiskByteSource kv_data;       ///< direct-mount split: interleaved cold KV bytes (n_layers * 4096 * row_stride)
    DiskByteSource idx_data;      ///< direct-mount split: compact FP16 QSA idx_pool bytes
    bool kv_is_ram_resident = true; ///< false when kv_data is lazily backed by an on-disk FD (0 anonymous RAM)
    std::optional<MountedKvBlock> direct_mount_source; ///< optional direct-mount FD handle for queued-job fast restore

    bool is_split_kv_idx() const noexcept {
        return existing_key == 0 && static_cast<bool>(kv_data.read) && static_cast<bool>(idx_data.read);
    }
};

struct DiskTailSpan {
    int64_t first = 0;
    int64_t count = 0;
    int64_t keep = 0;
    DiskByteSource data;          ///< count * row_bytes bytes
};

struct DiskConversationSnapshot {
    std::vector<int32_t> tokens;
    int64_t prompt_tokens = 0;
    uint64_t row_bytes = 0;
    uint64_t state_bytes = 0;
    std::vector<DiskCheckpointSnapshot> checkpoints;
    DiskByteSource live_state;
    std::vector<DiskBlockSnapshot> blocks;
    std::vector<DiskTailSpan> tail_spans;
    uint64_t kv_block_bytes = 0;           ///< > 0 when blocks use split kSecBlockKvInterleaved + kSecBlockIdxF16
    uint64_t idx_block_bytes = 0;          ///< > 0 when blocks use split kSecBlockKvInterleaved + kSecBlockIdxF16
    int32_t kv_cold_layers = 0;            ///< cold KV layer count stored in kSecBlockKvInterleaved meta[0]
    uint64_t kv_cold_row_stride = 0;       ///< interleaved row stride stored in kSecBlockKvInterleaved meta[1]
    uint64_t detached_temp_disk_bytes = 0; ///< approximate disk bytes held by detached sparse temp FDs while queued

    uint64_t estimated_bytes() const;
    uint64_t resident_ram_bytes() const;
};

struct DiskStoreOptions {
    std::string dir;
    uint64_t identity = 0;
    uint64_t budget_bytes = 0;
    uint64_t space_floor_bytes = kDiskDefaultSpaceFloor;
    int64_t orphan_age_s = 60;
    int64_t stale_tmp_age_s = 3600;
    FILE* log = nullptr;
};

struct DiskMatch {
    size_t index = 0;
    int64_t tokens = 0;
    uint64_t entry_id = 0;
};

struct DiskRestoredCheckpoint {
    int64_t pos = 0;
    bool is_root = false;
    std::vector<uint8_t> state;
    uint64_t prefix_key = 0;
    uint64_t content_key = 0;
};

struct DiskPublishedStateMeta {
    int64_t pos = 0;
    uint64_t prefix_key = 0;
    uint64_t content_key = 0;
};

struct DiskRestoredBlockMeta {
    int64_t block_index = 0;
    uint64_t prefix_key = 0;
    uint64_t content_key = 0;
};

struct DiskRootStateRef {
    int64_t pos = 0;
    uint64_t prefix_key = 0;
    uint64_t content_key = 0;
};

struct DiskLoadOptions {
    bool skip_root_cp = false;        ///< do not read root checkpoint state (root stays indexed in store for future branch)
    bool direct_mount_kv = false;     ///< mount split-section kSecBlockKvInterleaved via FDs + batched idx/state/tail read
    uint64_t expect_kv_block_bytes = 0;
    uint64_t expect_idx_block_bytes = 0;
    int64_t kv_layer_stride = 0;      ///< byte stride per cold layer inside a block file (4096 * row_stride)
};

struct DiskRestoreResult {
    std::vector<int32_t> tokens;
    int64_t prompt_tokens = 0;
    std::vector<DiskRestoredCheckpoint> checkpoints;
    std::vector<uint8_t> match_state;
    std::vector<DiskRestoredBlockMeta> blocks;
    std::optional<DiskRootStateRef> skipped_root;
    bool direct_mounted = false;
    std::vector<MountedKvBlock> mounted_blocks;
    std::vector<std::vector<uint8_t>> idx_blocks;
};

/// Streaming KV sink called for each restored block or tail span:
/// `data` holds `count * row_bytes` bytes starting at `from`; load rows `[first, first + n)`.
using DiskRowSink = std::function<bool(int64_t from, int64_t count, int64_t first, int64_t n, const uint8_t* data)>;

struct DiskStoreStats {
    size_t files = 0;
    size_t block_files = 0;
    size_t state_files = 0;
    size_t written = 0;
    size_t restored = 0;
    size_t evicted = 0;
    size_t dropped = 0;
    size_t blocks_written = 0;
    size_t blocks_deduped = 0;
    size_t states_written = 0;
    size_t states_deduped = 0;
    uint64_t bytes = 0;
    uint64_t written_bytes = 0;
    uint64_t read_bytes = 0;
    uint64_t whole_bytes = 0;
    uint64_t queued_bytes = 0;
};

class DiskConversationStore {
public:
    DiskConversationStore();
    ~DiskConversationStore();
    DiskConversationStore(const DiskConversationStore&) = delete;
    DiskConversationStore& operator=(const DiskConversationStore&) = delete;

    bool open(const DiskStoreOptions& opts, std::string& error);
    void close();
    bool enabled() const { return open_.load(std::memory_order_acquire); }
    uint64_t budget_bytes() const { return opts_.budget_bytes; }
    uint64_t identity() const { return identity_.load(std::memory_order_acquire); }
    const std::string& dir() const { return opts_.dir; }

    /// Drop all queued and cancel any in-flight async snapshot writes so entries from a invalidated state
    /// (such as a control-vector flip) cannot be published or restored.
    void discard_pending();

    /// Switch the active store identity in place while continuously holding the directory lock. Drops all
    /// queued/in-flight async writes from the prior identity and re-indexes `dir()` for `new_identity`.
    bool switch_identity(uint64_t new_identity, std::string& error);

    /// Longest stored prefix of `prompt[0..n)` up to `n - 1` (live end or stored checkpoint).
    DiskMatch best(const int32_t* prompt, size_t n) const;

    /// Whether a conversation with these exact tokens is stored (and, when `required_checks` is non-empty,
    /// carries every required checkpoint position). When `durable_only` is true, ignores in-flight async
    /// writes that have not yet been atomically published on disk.
    bool holds(const std::vector<int32_t>& ids, const std::vector<int64_t>* required_checks = nullptr,
               bool durable_only = false) const;

    /// Whether a conversation with these exact tokens is durably persisted on disk (never returns true for
    /// pending async queue entries whose background write could still fail or be dropped).
    bool holds_durable(const std::vector<int32_t>& ids,
                       const std::vector<int64_t>* required_checks = nullptr) const {
        return holds(ids, required_checks, /*durable_only=*/true);
    }

    /// Whether a content-addressed 4096-cell block file with `content_key` currently exists in the store index.
    bool has_block(uint64_t content_key) const;

    /// Whether a content-addressed 4096-cell block file exists with exact format (`want_split=true` for split
    /// kSecBlockKvInterleaved+kSecBlockIdxF16, `false` for legacy kSecBlockRows).
    bool has_block_format(uint64_t content_key, bool want_split) const;

    /// Whether a content-addressed checkpoint state file with `content_key` currently exists in the store index.
    bool has_state(uint64_t content_key) const;

    /// Populate durably published block & checkpoint state keys for exact token sequence `ids`.
    bool published_keys(const std::vector<int32_t>& ids, std::vector<DiskRestoredBlockMeta>& blocks_out,
                        std::vector<DiskPublishedStateMeta>& states_out) const;

    /// Pause / resume background async disk writes (refcounted) so foreground restores get uncontended SSD read bandwidth.
    void pause_writes();
    void resume_writes();

    class ScopedWritePause {
    public:
        explicit ScopedWritePause(DiskConversationStore* store) noexcept : store_(store) {
            if (store_) store_->pause_writes();
        }
        ~ScopedWritePause() noexcept { release(); }
        void release() noexcept {
            if (store_) {
                store_->resume_writes();
                store_ = nullptr;
            }
        }
        ScopedWritePause(const ScopedWritePause&) = delete;
        ScopedWritePause& operator=(const ScopedWritePause&) = delete;

    private:
        DiskConversationStore* store_ = nullptr;
    };

    /// Mark entry MRU so LRU eviction spares it.
    void touch(const DiskMatch& m);

    /// Streamed restore of `m`: reads & verifies metadata/states and streams KV blocks & tail spans into `row_sink`.
    /// Works identically whether `m` is already on disk or still in the async write queue!
    bool load_streamed(const DiskMatch& m, DiskRestoreResult& out, const DiskRowSink& row_sink, std::string& error,
                       const DiskLoadOptions& load_opts = {});

    /// Non-blocking async enqueue of detached `snap`. Returns false without evicting anything if it fails fits()/takes().
    /// If `snap` references `existing_key` blocks that were concurrently evicted, returns false so caller can re-capture.
    bool put(DiskConversationSnapshot&& snap, uint64_t queue_cap);

    /// Synchronous streaming write directly from `snap` (e.g. when RAM queue cannot buffer it), invoking `progress`
    /// between chunks. Enforces fits()-before-evict and index-before-rename strictly!
    bool write(const DiskConversationSnapshot& snap, std::string& error, const std::function<void()>& progress = {});

    /// Pre-flight checks: never copy off GPU if disk cannot accept the conversation.
    bool fits(uint64_t bytes, uint64_t queue_cap) const { return fits(bytes, bytes, queue_cap, 0); }
    bool fits(uint64_t disk_bytes, uint64_t ram_bytes, uint64_t queue_cap,
              uint64_t extra_temp_disk_bytes = 0) const;
    bool takes(uint64_t bytes, uint64_t queue_cap) const;
    bool may_take(uint64_t bytes, uint64_t extra_temp_disk_bytes = 0) const;

    /// Wait until all queued async writes complete and release their snapshot RAM.
    void flush(const std::function<void()>& waiting = {});

    /// Wait up to `timeout` until all queued async writes complete. Returns true if drained.
    bool flush_for(std::chrono::milliseconds timeout);

    uint64_t queued_bytes() const;
    DiskStoreStats stats() const;

    // Optional deterministic hooks for unit testing fault/budget/stall scenarios (unused in production).
    void set_test_fail_before_rename(std::function<void()> fn);
    void set_test_space_override(std::function<std::optional<uint64_t>()> fn);
    void set_test_write_chunk_delay_ms(int ms);

private:
    struct DirLock;
    struct Entry;
    struct Job;
    struct LeaseControl;
    struct DiskMountedLease;
    struct PartFile {
        uint64_t bytes = 0;
        int refs = 0;
        int64_t mtime = 0;
        bool is_block = false;
        bool is_split_kv_idx = false;
    };

    void release_reading_names(const std::vector<std::string>& names);
    uint64_t pending_disk_bytes() const;
    bool index_directory_locked(std::string& error);
    void writer_loop();
    void wait_if_writes_paused();
    void reader_worker(int tid);
    void stop_read_pool();
    void run_read_workers(int n_threads, const std::function<void(int, DiskAlignedBuf&)>& work);
    bool write_job(Job& job, const DiskConversationSnapshot& snap, uint64_t& wrote, uint64_t& whole,
                   std::string& error, std::string* staged, const std::function<void()>& progress,
                   const std::function<void()>& pause_check);
    bool write_now(Job& job, const DiskConversationSnapshot& snap, uint64_t& wrote, uint64_t& whole,
                   std::string& error, std::string* staged, const std::function<void()>& progress,
                   const std::function<void()>& pause_check);
    std::unique_ptr<Entry> make_entry(const DiskConversationSnapshot& snap, uint64_t key,
                                      const std::string& name, uint64_t bytes) const;
    std::vector<const Entry*> superseded_locked(const Entry& e) const;
    Entry& place_locked(std::unique_ptr<Entry> e);
    void supersede_locked(std::vector<const Entry*>& superseded, const Entry& e, bool own_file,
                          std::vector<std::shared_ptr<Job>>* deferred_drop = nullptr);
    Entry* find_entry_locked(const DiskMatch& m) const;
    void drop_locked(size_t index, bool keep_file = false,
                     std::vector<std::shared_ptr<Job>>* deferred_drop = nullptr);
    void drop_read(const std::string& name, uint64_t entry_id, const std::string& bad_part, std::string& error);
    void release_locked(const std::vector<std::string>& refs);
    void unlink_unread_locked();
    void gc_locked(int64_t min_age);
    void evict_locked(std::vector<std::shared_ptr<Job>>* deferred_drop = nullptr);
    uint64_t free_space_bytes() const;
    bool within_budget(uint64_t bytes) const;
    bool within_queue(uint64_t bytes, uint64_t queue_cap) const;
    void log_warn(const char* fmt, ...) const;

    DiskStoreOptions opts_;
    std::unique_ptr<DirLock> dir_lock_;
    std::atomic<bool> open_{false};
    std::atomic<uint64_t> identity_{0};
    std::atomic<bool> cancel_write_{false};
    mutable std::atomic<bool> full_said_{false};
    mutable std::atomic<bool> over_said_{false};
    mutable std::atomic<bool> queue_said_{false};

    mutable std::mutex mu_;
    std::shared_mutex publish_mu_;
    std::timed_mutex write_mu_;
    int direct_waiting_ = 0;
    std::condition_variable cv_;
    std::condition_variable idle_;

    std::map<std::string, int> reading_;
    std::vector<std::string> unlinked_;
    std::vector<std::unique_ptr<Entry>> entries_;
    std::map<std::string, PartFile> parts_;
    std::deque<std::shared_ptr<Job>> queue_;
    uint64_t queue_bytes_ = 0;
    uint64_t writing_bytes_ = 0;
    uint64_t queue_est_disk_bytes_ = 0;
    uint64_t writing_est_disk_bytes_ = 0;
    uint64_t queue_detached_disk_bytes_ = 0;
    uint64_t writing_detached_disk_bytes_ = 0;
    std::shared_ptr<LeaseControl> lease_ctrl_;
    uint64_t clock_ = 0;
    uint64_t next_id_ = 0;
    uint64_t revision_ = 0;
    bool stop_ = false;
    bool busy_ = false;
    DiskStoreStats stats_;
    struct ReadPool {
        std::mutex mu;
        std::condition_variable cv_work;
        std::condition_variable cv_done;
        std::vector<std::thread> workers;
        std::vector<std::unique_ptr<DiskAlignedBuf>> bufs;
        bool started = false;
        bool stop = false;
        bool busy = false;
        uint64_t generation = 0;
        int active_workers = 0;
        int remaining_workers = 0;
        const std::function<void(int)>* task = nullptr;
    };

    ReadPool read_pool_;
    std::atomic<int> write_pause_count_{0};
    std::atomic<bool> stop_requested_{false};
    std::atomic<int> direct_waiting_atomic_{0};
    mutable std::mutex pause_mu_;
    std::condition_variable pause_cv_;
    std::thread thread_;

    // Test-only fault/timing hooks (null / 0 in production)
    std::function<void()> test_fail_before_rename_;
    std::function<std::optional<uint64_t>()> test_space_override_;
    std::atomic<int> test_write_delay_ms_{0};
};

}  // namespace strata::poly
