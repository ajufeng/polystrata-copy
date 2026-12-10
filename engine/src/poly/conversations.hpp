// src/poly/conversations.hpp - the conversations a server has read, kept so that a prompt which starts like one of
// them is not read again from its first token.
//
// The engine holds one sequence at a time.  Coming back to an earlier point of a sequence takes two things: the
// recurrent state at that point, which is a checkpoint, and the rows its tokens left in the attention caches.  The
// rows of the sequence in the engine are there already.  A conversation that makes room for another is parked:
// its rows are copied to host memory, up to its last checkpoint.  What is saved is written once and never changed,
// so conversations that start alike share it, and a parked conversation comes back bit for bit.  Between requests
// it leaves the process for the file cache (release(), spill.hpp).
//
// Nothing here knows the model.  E is the engine:
//     void reset();
//     size_t state_bytes() const;  void save_state(uint8_t*);  void load_state(const uint8_t*, int64_t pos);
//     size_t row_bytes() const;    void save_rows(int64_t first, int64_t n, uint8_t*);
//     void load_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n);
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "spill.hpp"

#ifndef STRATA_POLY_HAVE_DISK_STORE
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
#define STRATA_POLY_HAVE_DISK_STORE 0
#else
#define STRATA_POLY_HAVE_DISK_STORE 1
#endif
#endif

#if STRATA_POLY_HAVE_DISK_STORE
#include "conversation_disk_store.hpp"
#endif

namespace strata::poly {

struct CacheOptions {
    int checkpoints = 6;       ///< kept per conversation; 0: a prompt is reread unless it goes on from the last token
    int64_t every = 2048;      ///< a checkpoint every so many prompt tokens, besides the one at a prompt's end and
                               ///< the one where its last turn begins (turn_at()); 0: none
    int64_t park_mib = 0;      ///< host memory for parked conversations; 0: none is parked
    int park_slots = 4;        ///< parked conversations at most
    int64_t park_min = 1024;   ///< a conversation with fewer tokens before its last checkpoint is not parked
    int64_t pin_mib = 0;       ///< host memory limit for pinned prefixes; 0: unlimited
    int64_t auto_prefix_mib = 0;   ///< host memory / spill budget for automatically captured shared prefixes; 0: off
    int auto_prefix_slots = 4;     ///< automatically captured shared prefixes at most
    int64_t auto_prefix_min = 256; ///< minimum prefix length in tokens to auto-pin
    std::function<bool(size_t)> admit;                 ///< whether the host can spare this many bytes; unset: it can
    std::function<bool(size_t)> auto_prefix_admit;     ///< host RAM admission gate for auto-prefix capture; unset: admit
    std::function<std::optional<uint64_t>()> available;///< live free host RAM sampler; unset: disabled
    FILE* log = nullptr;       ///< where parking is reported; the server reads these lines
    // Opt-in async disk-tier parking (.bcs-style 4096-cell content-addressed blocks). Empty disk_dir = disabled.
    std::string disk_dir;                              ///< directory for async disk-tier parking; empty: off
    int64_t disk_mib = 0;                              ///< on-disk budget in MiB (0: 16384 when disk_dir is set)
    int64_t disk_queue_mib = 4096;                     ///< max RAM in MiB held by in-flight async disk writes
    int64_t disk_min_tokens = 1024;                    ///< minimum tokens before parking to disk
    int64_t prefault_mib = 0;                          ///< opt-in prefaulted host buffer pool in MiB (#1933; 0: off)
    uint64_t disk_identity = 0;                        ///< optional explicit model/KV fingerprint (0: auto-derived)
    uint64_t disk_space_floor_bytes = 4ull << 30;      ///< free space floor kept on disk volume (default 4 GiB)
    bool read_disk_env = true;                         ///< read STRATA_POLY_CONV_DISK_* env vars when disk_dir empty
};

template<class E>
class Conversations {
public:
    Conversations(E& engine, CacheOptions o)
        : e_(engine), o_(std::move(o)), slots_((size_t) std::max(o_.park_slots, 0) + 1) {
        init_disk_tier();
    }

    ~Conversations() { shutdown_disk_tier(); }

    /// The tokens the engine has read.
    std::vector<int32_t> seq() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return slots_[cur_].seq;
    }

    /// The furthest position of `ids` that resume() can take up without copying from a batch slot.
    /// Pure read-only query across slots_, pinned_, and auto_prefixes_.
    int64_t best_reach(const std::vector<int32_t>& ids) const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        const int64_t n = (int64_t) ids.size();
        int64_t best = 0;
        for (size_t i = 0; i < slots_.size(); ++i)
            best = std::max(best, reach(i, common(slots_[i].seq, ids), n));
        for (const PinnedEntry& p : pinned_)
            best = std::max(best, marked(p.slot, common(p.slot.seq, ids), n));
        for (const PinnedEntry& p : auto_prefixes_)
            best = std::max(best, marked(p.slot, common(p.slot.seq, ids), n));
        return best;
    }

    /// Same query under the shared-prefix name: furthest resume() would reach across all kept prefixes.
    int64_t max_reach(const std::vector<int32_t>& ids) const { return best_reach(ids); }

    /// Leaves the engine at the furthest point of `ids` that can be come back to, and returns that position.
    int64_t resume(const std::vector<int32_t>& ids) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        const int64_t n = (int64_t) ids.size();
        turn_ = -1;
        prefix_ = -1;
        size_t best = cur_;
        int64_t at = 0, same = 0;
        for (size_t i = 0; i < slots_.size(); ++i) {
            const int64_t c = common(slots_[i].seq, ids), r = reach(i, c, n);
            if (r > at || (r == at && i == cur_)) best = i, at = r, same = c;
        }
        ++clock_;
        // Pinned prefixes get the prompt further than any kept one (longest matching prefix wins).
        size_t best_pin = pinned_.size();
        int64_t best_far = at, best_same = 0;
        for (size_t i = 0; i < pinned_.size(); ++i) {
            const int64_t c = common(pinned_[i].slot.seq, ids);
            const int64_t f = marked(pinned_[i].slot, c, n);
            if (f > best_far ||
                (f == best_far && best_pin < pinned_.size() &&
                 (c > best_same || (c == best_same && pinned_[i].stamp > pinned_[best_pin].stamp)))) {
                best_pin = i;
                best_far = f;
                best_same = c;
            } else if (f == at && at > 0 && best_pin == pinned_.size() &&
                       (f > 0)) {
                best_pin = i;
                best_same = c;
            }
        }
        // Auto-captured shared prefixes: longest match wins across slots_, pinned_, and auto_prefixes_;
        // ties prefer slots_ / explicit pinned_ over auto_prefixes_, and more recent stamp within auto_prefixes_.
        size_t best_auto = auto_prefixes_.size();
        int64_t best_auto_far = best_far, best_auto_same = 0;
        for (size_t i = 0; i < auto_prefixes_.size(); ++i) {
            const int64_t c = common(auto_prefixes_[i].slot.seq, ids);
            const int64_t f = marked(auto_prefixes_[i].slot, c, n);
            if (f > best_auto_far ||
                (f == best_auto_far && best_auto < auto_prefixes_.size() &&
                 (c > best_auto_same || (c == best_auto_same && auto_prefixes_[i].stamp > auto_prefixes_[best_auto].stamp)))) {
                best_auto = i;
                best_auto_far = f;
                best_auto_same = c;
            } else if (f == best_far && best_far > 0 && best_auto == auto_prefixes_.size()) {
                best_auto = i;
                best_auto_same = c;
            }
        }
        if (best_auto < auto_prefixes_.size() && best_auto_far > best_far) {
            auto_prefixes_[best_auto].stamp = clock_;
            return from_pinned(auto_prefixes_[best_auto].slot, best_auto_far, " (shared prefix)");
        }
        if (best_pin < pinned_.size() && best_far > at) {
#if STRATA_POLY_HAVE_DISK_STORE
            if (disk_ && disk_->enabled()) {
                const DiskMatch dm = disk_->best(ids.data(), ids.size());
                if (dm.tokens > best_far) {
                    const int64_t got = restore_from_disk(dm);
                    if (got > 0) return got;
                }
            }
#endif
            pinned_[best_pin].stamp = clock_;
            if (best_auto < auto_prefixes_.size() && best_auto_far == best_far && best_far > 0)
                auto_prefixes_[best_auto].stamp = clock_;
            return from_pinned(pinned_[best_pin].slot, best_far);
        }
        if (best_pin < pinned_.size() && best_far == at && at > 0) pinned_[best_pin].stamp = clock_;
        if (best_auto < auto_prefixes_.size() && best_auto_far == at && at > 0) auto_prefixes_[best_auto].stamp = clock_;
#if STRATA_POLY_HAVE_DISK_STORE
        if (disk_ && disk_->enabled()) {
            const DiskMatch dm = disk_->best(ids.data(), ids.size());
            if (dm.tokens > at) {
                const int64_t got = restore_from_disk(dm);
                if (got > 0) return got;
                // The failed restore already cleared slots_[cur_] and reset
                // the engine, so falling through would return a stale `at`
                // on an empty engine. Read from the start instead; the
                // pinned branch above is safe to fall through because
                // from_pinned() rebuilds cur() from the pinned slot.
                return 0;
            }
        }
#endif
        if (at == 0) {
            // nothing kept starts like this
            if (!cur().seq.empty() && park(slots_.size())) cur_ = take(cur_);
            slots_[cur_] = Slot{};
            e_.reset();
        } else if (best != cur_ || at < len(cur())) {
            if (best != cur_) enter(best, at);
            // The conversation is left at `at`.  If the prompt the client sent for it went on from there, the
            // client may send that again, so the conversation is parked and this one goes on in a copy.
            if (same >= cur().prompt || !branch(at)) cut(cur(), at);
            e_.load_state(state_at(cur(), at), at);
        }
        cur().stamp = clock_;
        return at;
    }

    /// One more checkpoint of the prompt resume() took up: where its chat's last turn begins, which the server
    /// knows from the template.  The chat's next request renders the conversation up to there as this one does,
    /// but this turn's header and reply not always in the same tokens (a template drops the reply's thinking), so
    /// the checkpoint before the prompt's last token is seldom where it goes on from.  A place the read does not
    /// pass adds none.
    void turn_at(int64_t at) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        turn_ = at;
    }

    /// One more checkpoint of the prompt resume() took up: where its static system/tools prefix ends.
    /// Strict no-op when auto_prefix_mib == 0 so the default path stays byte-identical.
    void prefix_at(int64_t at) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (o_.auto_prefix_mib < 1) return;
        prefix_ = at;
    }

    /// Of `want` tokens from position `at`, how many to read before the next checkpoint is due.
    int64_t until_checkpoint(int64_t at, int64_t want) const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (o_.checkpoints < 1) return want;
        if (o_.every > 0) want = std::min(want, (at / o_.every + 1) * o_.every - at);
        if (turn_ > at) want = std::min(want, turn_ - at);
        if (prefix_ > at) want = std::min(want, prefix_ - at);
        return want;
    }

    /// Before the engine reads the token at `at`; `last` says it is the prompt's last.  Takes a checkpoint if one is
    /// due.  One sits before the last token of every prompt, so coming back to it leaves a token to read and the
    /// logits that come with it.
    void before(int64_t at, bool last) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (o_.checkpoints < 1 || at < 1 ||
            (!last && at != turn_ && at != prefix_ && (o_.every < 1 || at % o_.every != 0)))
            return;
        if (const BlobPtr b = mark(at)) e_.save_state(b->data());
    }

    /// For an engine that reads past checkpoints in one go, of n tokens from `at`: the checkpoints due after the
    /// read's first token.  `out` gets, for each, how many of the read's tokens come before it and where its
    /// state_bytes() go; null where no state is wanted, and the engine still breaks its work there as if one
    /// were.  The engine writes a state when it has it.  The checkpoints are the conversation's once read() has
    /// the read's tokens, and not at all when the read is given up (rewind()).
    ///
    /// A state is wanted for the checkpoints the conversation would still have, had each been taken in turn as
    /// before() takes one.  A long prompt has more due than are kept, and a state can be hundreds of MiB.
    void inside(int64_t at, int64_t n, std::vector<std::pair<int64_t, uint8_t*>>& out) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        out.clear();
        due_.clear();
        after_.clear();
        if (o_.checkpoints < 1) return;
        std::vector<int64_t> due;
        if (o_.every > 0)
            for (int64_t p = (at / o_.every + 1) * o_.every; p < at + n; p += o_.every) due.push_back(p);
        auto add_due = [&](int64_t pos) {
            if (pos > at && pos < at + n && !std::binary_search(due.begin(), due.end(), pos))
                due.insert(std::upper_bound(due.begin(), due.end(), pos), pos);
        };
        add_due(turn_);
        add_due(prefix_);
        if (due.empty()) return;
        for (const Checkpoint& m : cur().marks) after_.push_back(m.pos);
        for (const int64_t p : due) {
            after_.push_back(p);
            while (after_.size() > (size_t) o_.checkpoints)
                after_.erase(after_.begin() + (std::ptrdiff_t) drop_of(after_, prefix_));
        }
        for (const int64_t p : due) {
            const bool stays = std::find(after_.begin(), after_.end(), p) != after_.end();
            due_.push_back({p, stays ? blob(e_.state_bytes()) : nullptr});
            out.emplace_back(p - at, due_.back().state ? due_.back().state->data() : nullptr);
        }
    }

    /// The engine has read these tokens.  A read that inside() was asked about is done with them, and its
    /// checkpoints take their places.
    void read(const int32_t* t, int64_t n) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        Slot& s = cur();
        s.seq.insert(s.seq.end(), t, t + n);
        if (due_.empty()) return;
        const auto stays = [&](const Checkpoint& m) {
            return m.state && std::find(after_.begin(), after_.end(), m.pos) != after_.end();
        };
        std::vector<Checkpoint> marks;
        for (const Checkpoint& m : s.marks)
            if (stays(m)) marks.push_back(m);
        for (const Checkpoint& m : due_)
            if (stays(m)) marks.push_back(m);
        s.marks = std::move(marks);
        due_.clear();
    }

    /// A read was given up part way: what it left in the engine is not the conversation's, and the checkpoints
    /// inside it are not taken.  The conversation goes back to its last checkpoint, which the engine is left
    /// at, or is forgotten when it has none.  Returns where the conversation is then.
    int64_t rewind() {
        std::lock_guard<std::recursive_mutex> lk(m_);
        due_.clear();
        Slot& s = cur();
        if (s.marks.empty()) {
            slots_[cur_] = Slot{};
            e_.reset();
            return 0;
        }
        const int64_t at = s.marks.back().pos;
        cut(s, at);
        e_.load_state(s.marks.back().state->data(), at);
        return at;
    }
    /// The first n tokens of the conversation are the prompt the client sent.
    void prompt_was(int64_t n) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        cur().prompt = std::min(n, len(cur()));
    }
    /// After an engine error: the conversation being read is lost.  The caller resets the engine.
    void drop() {
        std::lock_guard<std::recursive_mutex> lk(m_);
        slots_[cur_] = Slot{};
        due_.clear();
    }

    /// The engine's sequence is about to hold another conversation, read elsewhere (a batch slot's copy): the one
    /// it holds is parked, as resume() parks it, or forgotten.  adopt() then says what it holds.
    void leave() {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (!cur().seq.empty() && park(slots_.size())) cur_ = take(cur_);
        slots_[cur_] = Slot{};
        due_.clear();
    }
    /// The engine holds `seq` now, with the state at its end: a prompt that goes on from there reads none of it.
    void adopt(std::vector<int32_t> seq) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        Slot& s = cur();
        s = Slot{};
        s.seq = std::move(seq);
        s.prompt = len(s);
        s.stamp = ++clock_;
    }

    // A session file's part of the conversation in the engine, to come back to in another run of the engine
    // (SAVE and RESTORE in main.cpp, which bind the file to the model and hash it).  The bytes, in order: a Saved,
    // the tokens, each checkpoint's position and state with the state at the conversation's end as the last,
    // then the rows in pieces of Saved::piece_rows rows, each as the engine's save_rows() writes it.
    //
    // Of the conversation's checkpoints a file has the last two: where its last turn began and the end of its
    // prompt, which is where its next turn goes on from when not from its end.  A state is 63 MiB of Qwen3.6's,
    // and with all of them the file of a 24K conversation was half states.  An edit before those two is read
    // from the start after a restore.
    struct Saved {
        uint64_t row_bytes, state_bytes, tokens, prompt, marks, piece_rows;
    };
    /// What save() writes for the conversation as it stands; 0: the engine holds none.
    uint64_t save_bytes() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return slot_save_bytes(cur());
    }
    /// put(data, bytes) gets save_bytes() bytes, the rows in pieces of `piece` bytes at most, and returns false
    /// to stop.  The engine must be at the conversation's end.  The conversation stays as it is.  False: put
    /// stopped, or there was no memory for a piece.
    template<class Put>
    bool save(size_t piece, Put&& put) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        const Slot& s = cur();
        const int64_t n = len(s);
        const size_t row = e_.row_bytes(), state = e_.state_bytes();
        const int64_t per = std::max<int64_t>((int64_t) (piece / std::max<size_t>(row, 1)), 1);
        const Saved head{row, state, (uint64_t) n, (uint64_t) s.prompt, marks_saved(s), (uint64_t) per};
        const std::unique_ptr<uint8_t[]> buf(new (std::nothrow) uint8_t[std::max((size_t) per * row, state)]);
        if (n < 1 || !buf || !put(&head, sizeof head) || !put(s.seq.data(), (size_t) n * 4)) return false;
        for (size_t k = first_saved(s); k < s.marks.size(); ++k) {
            const Checkpoint& m = s.marks[k];
            if (!m.state->data() || !put(&m.pos, 8) || !put(m.state->data(), state)) return false;
        }
        if (!at_end(s)) {
            e_.save_state(buf.get());
            if (!put(&n, 8) || !put(buf.get(), state)) return false;
        }
        for (int64_t first = 0; first < n; first += per) {
            const int64_t m = std::min(per, n - first);
            e_.save_rows(first, m, buf.get());
            if (!put(buf.get(), (size_t) m * row)) return false;
        }
        return true;
    }

    enum class Restored {
        ok,
        other,    ///< not what save() writes for this engine and `bytes`, or longer than `most` tokens; nothing changed
        memory,   ///< no memory for it; nothing changed
        cut,      ///< get() ended inside the rows: the engine holds no conversation now
    };
    /// What save() wrote, `bytes` of it from get(data, bytes), becomes the conversation in the engine, with its
    /// checkpoints.  The one that was there is parked if it can be.  The caller that then finds the bytes were
    /// not the saved ones (a hash) calls drop() and resets the engine.
    template<class Get>
    Restored restore(uint64_t bytes, int64_t most, size_t piece, Get&& get) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        const size_t row = e_.row_bytes();
        Saved head;
        Slot in;
        if (const Restored r = read_start(bytes, most, piece, get, head, in); r != Restored::ok) return r;
        const int64_t n = (int64_t) head.tokens, per = (int64_t) head.piece_rows;
        const std::unique_ptr<uint8_t[]> buf(new (std::nothrow) uint8_t[(size_t) per * row]);
        if (!buf) return Restored::memory;
        // from here the engine holds the file's conversation, or none
        leave();
        e_.reset();
        for (int64_t first = 0; first < n; first += per) {
            const int64_t m = std::min(per, n - first);
            if (!get(buf.get(), (size_t) m * row)) {
                e_.reset();
                return Restored::cut;
            }
            e_.load_rows(buf.get(), first, m, first, m);
        }
        e_.load_state(in.marks.back().state->data(), n);
        while (!in.marks.empty() && in.marks.size() > (size_t) std::max(o_.checkpoints, 0)) {
            std::vector<int64_t> pos;
            for (const Checkpoint& m : in.marks) pos.push_back(m.pos);
            in.marks.erase(in.marks.begin() + (std::ptrdiff_t) drop_of(pos));
        }
        in.prompt = (int64_t) head.prompt;
        in.stamp = ++clock_;
        slots_[cur_] = std::move(in);
        return Restored::ok;
    }

    struct PinInfo {
        std::string name;
        int64_t tokens = 0;
        size_t bytes = 0;
        bool resident = true;
    };

    /// What save() wrote becomes the anonymous pinned conversation (`""`), in place of one pinned before: a system
    /// prompt that every chat starts with, read once.
    template<class Get>
    Restored pin(uint64_t bytes, int64_t most, size_t piece, Get&& get) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return pin_named("", true, bytes, most, piece, std::forward<Get>(get));
    }
    /// Pin what save() wrote under `name` beside the conversation cache (resident in RAM when `resident` is true).
    template<class Get>
    Restored pin_named(const std::string& name, bool resident, uint64_t bytes, int64_t most, size_t piece, Get&& get) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        unpin_named(name);
        const size_t row = e_.row_bytes();
        Saved head;
        Slot in;
        if (const Restored r = read_start(bytes, most, piece, get, head, in); r != Restored::ok) return r;
        const int64_t n = (int64_t) head.tokens, per = (int64_t) head.piece_rows;
        for (int64_t first = 0; first < n; first += per) {
            const int64_t m = std::min(per, n - first);
            const BlobPtr b = blob((size_t) m * row);
            if (!b) return Restored::memory;
            if (!get(b->data(), (size_t) m * row)) return Restored::cut;
            in.rows.push_back({b, first, m, m});
        }
        in.prompt = n;
        if (!fit_pins(name, slot_bytes(in))) return Restored::memory;
        if (resident) {
            for (const Checkpoint& m : in.marks)
                if (!m.state->pin_ram()) return Restored::memory;
            for (const Rows& r : in.rows)
                if (!r.blob->pin_ram()) return Restored::memory;
        }
        pinned_.push_back({name, resident, ++clock_, std::move(in)});
        return Restored::ok;
    }
    /// Capture the current conversation in the engine into a named pinned slot (`name` must be non-empty).
    Restored pin_current(const std::string& name, bool resident = true) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (name.empty()) return Restored::other;
        Slot& s = cur();
        const int64_t n = len(s);
        if (n < 1) return Restored::other;
        const size_t row = e_.row_bytes(), state = e_.state_bytes();
        const int64_t from = saved(s);
        const bool need_end = !at_end(s);
        size_t need = 0;
        for (const Checkpoint& m : s.marks)
            if (!is_pinned_excluding(m.state.get(), name)) need += m.state->bytes();
        if (need_end) need += state;
        for (const Rows& r : s.rows)
            if (!is_pinned_excluding(r.blob.get(), name)) need += r.blob->bytes();
        if (from < n) need += (size_t) (n - from) * row;
        if (!fit_pins(name, need)) return Restored::memory;

        const BlobPtr end_mark = need_end ? blob(state) : nullptr;
        if (need_end && !end_mark) return Restored::memory;
        const BlobPtr tail = from < n ? blob((size_t) (n - from) * row) : nullptr;
        if (from < n && !tail) return Restored::memory;

        if (end_mark) e_.save_state(end_mark->data());
        if (tail) {
            e_.save_rows(from, n - from, tail->data());
            s.rows.push_back({tail, from, n - from, n - from});
        }
        Slot in;
        in.seq = s.seq;
        in.prompt = n;
        in.marks = s.marks;
        if (end_mark) in.marks.push_back({n, end_mark});
        in.rows = s.rows;
        if (resident) {
            for (const Checkpoint& m : in.marks)
                if (!m.state->pin_ram()) return Restored::memory;
            for (const Rows& r : in.rows)
                if (!r.blob->pin_ram()) return Restored::memory;
        }
        unpin_named(name);
        pinned_.push_back({name, resident, ++clock_, std::move(in)});
        return Restored::ok;
    }
    /// Automatically capture the first `at` tokens of the current conversation as a Spill-backed shared prefix.
    /// Explicit `pinned_` entries are never evicted; only `auto_prefixes_` is LRU-managed within `auto_prefix_mib`,
    /// `auto_prefix_slots`, and `auto_prefix_admit`.
    Restored pin_auto_prefix(int64_t at) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (o_.auto_prefix_mib < 1 || o_.auto_prefix_slots < 1 || at < o_.auto_prefix_min) return Restored::other;
        Slot& s = cur();
        if (len(s) < at) return Restored::other;
        for (int64_t i = 0; i < at; ++i)
            if (s.seq[(size_t) i] < 0) return Restored::other;
        auto same_prefix = [&](PinnedEntry& entry) {
            if (len(entry.slot) != at) return false;
            if (!std::equal(entry.slot.seq.begin(), entry.slot.seq.end(), s.seq.begin())) return false;
            if (!has_mark(entry.slot, at)) return false;
            entry.stamp = ++clock_;
            return true;
        };
        for (PinnedEntry& p : pinned_)
            if (same_prefix(p)) return Restored::ok;
        for (PinnedEntry& p : auto_prefixes_)
            if (same_prefix(p)) return Restored::ok;
        if (!has_mark(s, at)) return Restored::other;

        const size_t row = e_.row_bytes();
        const int64_t saved_from = saved(s);
        const size_t tail_bytes = saved_from < at ? (size_t) (at - saved_from) * row : 0;
        const size_t budget = (size_t) o_.auto_prefix_mib << 20;
        if (tail_bytes > budget) return Restored::memory;
        const auto& auto_admit = o_.auto_prefix_admit ? o_.auto_prefix_admit : o_.admit;
        if (auto_admit && !auto_admit(tail_bytes)) return Restored::memory;

        std::vector<const Blob*> cur_blobs;
        for (const Checkpoint& m : s.marks)
            if (m.pos <= at) cur_blobs.push_back(m.state.get());
        for (const Rows& r : s.rows)
            if (r.first < at) cur_blobs.push_back(r.blob.get());
        std::sort(cur_blobs.begin(), cur_blobs.end());
        cur_blobs.erase(std::unique(cur_blobs.begin(), cur_blobs.end()), cur_blobs.end());

        if (!fit_auto_pins(cur_blobs, tail_bytes)) return Restored::memory;

        const BlobPtr tail = saved_from < at ? blob(tail_bytes) : nullptr;
        if (saved_from < at && !tail) return Restored::memory;

        if (tail) {
            e_.save_rows(saved_from, at - saved_from, tail->data());
            s.rows.push_back({tail, saved_from, at - saved_from, at - saved_from});
        }
        Slot in;
        in.seq.assign(s.seq.begin(), s.seq.begin() + (std::ptrdiff_t) at);
        in.prompt = at;
        for (const Checkpoint& m : s.marks)
            if (m.pos <= at) in.marks.push_back(m);
        for (const Rows& r : s.rows)
            if (r.first < at) in.rows.push_back({r.blob, r.first, r.count, std::min(r.keep, at - r.first)});
        const size_t entry_bytes = slot_bytes(in);
        auto_prefixes_.push_back({"", /*resident=*/false, ++clock_, std::move(in)});
        if (o_.log) {
            std::fprintf(o_.log,
                         "strata-poly: shared prefix cache: captured %lld tokens (%zu MiB); slots=%zu bytes=%zu MiB\n",
                         (long long) at, entry_bytes >> 20, auto_prefixes_.size(), auto_prefix_bytes_locked() >> 20);
        }
        return Restored::ok;
    }
    size_t auto_prefix_count() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return auto_prefixes_.size();
    }
    int64_t auto_prefix_tokens() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        int64_t total = 0;
        for (const PinnedEntry& p : auto_prefixes_) total += len(p.slot);
        return total;
    }
    size_t auto_prefix_bytes() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return auto_prefix_bytes_locked();
    }
    void clear_auto_prefixes() {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (auto_prefixes_.empty()) return;
        const size_t n = auto_prefixes_.size();
        const size_t bytes = auto_prefix_bytes_locked();
        auto_prefixes_.clear();
        if (o_.log)
            std::fprintf(o_.log, "strata-poly: shared prefix cache: cleared %zu entries (%zu MiB)\n", n, bytes >> 20);
    }
    void unpin() {
        std::lock_guard<std::recursive_mutex> lk(m_);
        unpin_named("");
    }
    bool unpin_named(const std::string& name) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        for (size_t i = 0; i < pinned_.size(); ++i) {
            if (pinned_[i].name != name) continue;
            PinnedEntry old = std::move(pinned_[i]);
            pinned_.erase(pinned_.begin() + (std::ptrdiff_t) i);
            release_unpinned_blobs(old);
            return true;
        }
        return false;
    }
    void unpin_all() {
        std::lock_guard<std::recursive_mutex> lk(m_);
        auto old = std::move(pinned_);
        pinned_.clear();
        for (const PinnedEntry& p : old) release_unpinned_blobs(p);
    }
    size_t pinned_count() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return pinned_.size();
    }
    /// Total tokens across all pinned slots (0: none), or one slot's tokens when named.
    int64_t pinned_tokens() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        int64_t total = 0;
        for (const PinnedEntry& p : pinned_) total += len(p.slot);
        return total;
    }
    int64_t pinned_tokens(const std::string& name) const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        for (const PinnedEntry& p : pinned_)
            if (p.name == name) return len(p.slot);
        return 0;
    }
    size_t pinned_bytes() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return pinned_bytes_excluding(nullptr);
    }
    size_t pinned_bytes(const std::string& name) const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        for (const PinnedEntry& p : pinned_)
            if (p.name == name) return slot_bytes(p.slot);
        return 0;
    }
    std::vector<PinInfo> pinned_info() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        std::vector<PinInfo> out;
        out.reserve(pinned_.size());
        for (const PinnedEntry& p : pinned_)
            out.push_back({p.name, len(p.slot), slot_bytes(p.slot), p.resident});
        return out;
    }

    /// Between requests: what the parked conversations hold leaves the process.  On the laptop four parked
    /// conversations of Qwen3.6 held 1.1 to 1.7 GB, one of 29K tokens 1.05 GB.  The one in the engine keeps its
    /// states in memory: every request saves one (63 MB of Qwen3.6's), and the next request most likely goes on
    /// from it, so written to the disk it would mostly be read back at once.  Resident pinned prefixes stay hot in
    /// Host RAM.
    void release() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (i == cur_) continue;
            for (const Checkpoint& m : slots_[i].marks)
                if (!is_resident_pinned(m.state.get())) m.state->release();
            for (const Rows& r : slots_[i].rows)
                if (!is_resident_pinned(r.blob.get())) r.blob->release();
        }
        for (const PinnedEntry& p : pinned_) {
            if (p.resident) continue;
            for (const Checkpoint& m : p.slot.marks)
                if (!is_resident_pinned(m.state.get())) m.state->release();
            for (const Rows& r : p.slot.rows)
                if (!is_resident_pinned(r.blob.get())) r.blob->release();
        }
        for (const PinnedEntry& p : auto_prefixes_) {
            for (const Checkpoint& m : p.slot.marks)
                if (!is_resident_pinned(m.state.get())) m.state->release();
            for (const Rows& r : p.slot.rows)
                if (!is_resident_pinned(r.blob.get())) r.blob->release();
        }
    }

    /// Evicts LRU parked conversations (never cur_ and never pinned_) until o_.available() >= min_free_bytes or no
    /// parked conversations remain.  No-op when o_.available is unset or returns nullopt.
    size_t evict_to_ram_budget(uint64_t min_free_bytes) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (!o_.available) return 0;
        const size_t held_before = held(slots_.size()).bytes;
        size_t evicted = 0;
        uint64_t last_avail = 0;
        for (;;) {
            const std::optional<uint64_t> avail = o_.available();
            if (!avail || *avail >= min_free_bytes) break;
            last_avail = *avail;
            size_t out = slots_.size();
            for (size_t i = 0; i < slots_.size(); ++i)
                if (i != cur_ && !slots_[i].seq.empty() &&
                    (out == slots_.size() || slots_[i].stamp < slots_[out].stamp))
                    out = i;
            if (out == slots_.size()) break;
#if STRATA_POLY_HAVE_DISK_STORE
            if (prefault_) prefault_->drain();
            spill_slot_to_disk_async(slots_[out], out);
#endif
            slots_[out] = Slot{};
            ++evictions_;
            ++evicted;
        }
        if (evicted > 0 && o_.log) {
            const Held h = held(slots_.size());
            const size_t freed_bytes = held_before > h.bytes ? held_before - h.bytes : 0;
            std::fprintf(o_.log,
                         "strata-poly: conversation cache: evicted %zu parked (%zu MiB) for host RAM "
                         "(avail=%llu MiB < floor=%llu MiB); parked=%zu bytes=%zu evictions=%zu\n",
                         evicted, freed_bytes >> 20, (unsigned long long) (last_avail >> 20),
                         (unsigned long long) (min_free_bytes >> 20), h.count, h.bytes, evictions_);
        }
        return evicted;
    }

    /// The parked conversations, the bytes they hold, and how many were pushed out so far.
    size_t parked() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return held(slots_.size()).count;
    }
    size_t parked_bytes() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return held(slots_.size()).bytes;
    }
    size_t evictions() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return evictions_;
    }

#if STRATA_POLY_HAVE_DISK_STORE
    bool disk_enabled() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return disk_ && disk_->enabled();
    }
    DiskStoreStats disk_stats() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return disk_ && disk_->enabled() ? disk_->stats() : DiskStoreStats{};
    }
    void flush_disk() {
        DiskConversationStore* d = nullptr;
        {
            std::lock_guard<std::recursive_mutex> lk(m_);
            d = disk_.get();
        }
        if (d && d->enabled()) d->flush();
    }
    DiskConversationStore* disk_store() { return disk_.get(); }
    PrefaultPool* prefault_pool() { return prefault_.get(); }
#endif

private:
    using Clock = std::chrono::steady_clock;

    using Blob = Spill;
    using BlobPtr = std::shared_ptr<const Blob>;
    struct Checkpoint {
        int64_t pos;
        BlobPtr state;
    };
    // The blob holds `count` rows from row `first`; the first `keep` of them are this conversation's.
    struct Rows {
        BlobPtr blob;
        int64_t first, count, keep;
    };
    struct Slot {
        std::vector<int32_t> seq;
        int64_t prompt = 0;             // seq's first tokens that the client sent
        std::vector<Checkpoint> marks;  // by position
        std::vector<Rows> rows;         // back to back from row 0; a parked conversation has all of its rows
        std::vector<std::pair<uint64_t, uint64_t>> disk_blocks;  // (prefix_key, content_key) of whole 4096-cell blocks on disk
        uint64_t stamp = 0;
    };
    struct PinnedEntry {
        std::string name;
        bool resident = true;
        uint64_t stamp = 0;
        Slot slot;
    };
    struct Held {
        size_t count = 0, bytes = 0;
    };

    uint64_t slot_save_bytes(const Slot& s) const {
        const uint64_t n = (uint64_t) len(s);
        return n == 0 ? 0 : sizeof(Saved) + n * 4 + marks_saved(s) * (8 + e_.state_bytes()) + n * e_.row_bytes();
    }
    static size_t slot_bytes(const Slot& s) {
        size_t bytes = 0;
        for (const Checkpoint& m : s.marks) bytes += m.state->bytes();
        for (const Rows& r : s.rows) bytes += r.blob->bytes();
        return bytes;
    }
    bool is_pinned_blob(const Blob* b) const {
        for (const PinnedEntry& p : pinned_) {
            for (const Checkpoint& m : p.slot.marks)
                if (m.state.get() == b) return true;
            for (const Rows& r : p.slot.rows)
                if (r.blob.get() == b) return true;
        }
        return false;
    }
    bool is_auto_prefix_blob(const Blob* b) const {
        for (const PinnedEntry& p : auto_prefixes_) {
            for (const Checkpoint& m : p.slot.marks)
                if (m.state.get() == b) return true;
            for (const Rows& r : p.slot.rows)
                if (r.blob.get() == b) return true;
        }
        return false;
    }
    size_t auto_prefix_bytes_locked() const {
        std::vector<const Blob*> seen;
        for (const PinnedEntry& p : auto_prefixes_) {
            for (const Checkpoint& m : p.slot.marks) seen.push_back(m.state.get());
            for (const Rows& r : p.slot.rows) seen.push_back(r.blob.get());
        }
        std::sort(seen.begin(), seen.end());
        seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
        size_t total = 0;
        for (const Blob* b : seen)
            if (!is_pinned_blob(b)) total += b->bytes();
        return total;
    }
    bool fit_auto_pins(const std::vector<const Blob*>& cur_blobs, size_t tail_bytes) {
        if (o_.auto_prefix_mib < 1 || o_.auto_prefix_slots < 1) return false;
        const size_t budget = (size_t) o_.auto_prefix_mib << 20;
        size_t alone = tail_bytes;
        for (const Blob* b : cur_blobs)
            if (!is_pinned_blob(b)) alone += b->bytes();
        if (alone > budget) return false;

        auto projected = [&]() {
            std::vector<const Blob*> seen = cur_blobs;
            for (const PinnedEntry& p : auto_prefixes_) {
                for (const Checkpoint& m : p.slot.marks) seen.push_back(m.state.get());
                for (const Rows& r : p.slot.rows) seen.push_back(r.blob.get());
            }
            std::sort(seen.begin(), seen.end());
            seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
            size_t total = tail_bytes;
            for (const Blob* b : seen)
                if (!is_pinned_blob(b)) total += b->bytes();
            return total;
        };
        while (auto_prefixes_.size() >= (size_t) o_.auto_prefix_slots || projected() > budget) {
            if (auto_prefixes_.empty()) return false;
            size_t victim = 0;
            for (size_t i = 1; i < auto_prefixes_.size(); ++i)
                if (auto_prefixes_[i].stamp < auto_prefixes_[victim].stamp) victim = i;
            auto_prefixes_.erase(auto_prefixes_.begin() + (std::ptrdiff_t) victim);
        }
        return true;
    }
    bool is_pinned_excluding(const Blob* b, const std::string& exclude) const {
        for (const PinnedEntry& p : pinned_) {
            if (p.name == exclude) continue;
            for (const Checkpoint& m : p.slot.marks)
                if (m.state.get() == b) return true;
            for (const Rows& r : p.slot.rows)
                if (r.blob.get() == b) return true;
        }
        return false;
    }
    bool is_resident_pinned(const Blob* b) const {
        for (const PinnedEntry& p : pinned_) {
            if (!p.resident) continue;
            for (const Checkpoint& m : p.slot.marks)
                if (m.state.get() == b) return true;
            for (const Rows& r : p.slot.rows)
                if (r.blob.get() == b) return true;
        }
        return false;
    }
    void release_unpinned_blobs(const PinnedEntry& dropped) const {
        if (!dropped.resident) return;
        for (const Checkpoint& m : dropped.slot.marks)
            if (!is_resident_pinned(m.state.get())) m.state->unpin_ram();
        for (const Rows& r : dropped.slot.rows)
            if (!is_resident_pinned(r.blob.get())) r.blob->unpin_ram();
    }
    size_t pinned_bytes_excluding(const std::string* exclude) const {
        std::vector<const Blob*> seen;
        for (const PinnedEntry& p : pinned_) {
            if (exclude && p.name == *exclude) continue;
            for (const Checkpoint& m : p.slot.marks) seen.push_back(m.state.get());
            for (const Rows& r : p.slot.rows) seen.push_back(r.blob.get());
        }
        std::sort(seen.begin(), seen.end());
        seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
        size_t total = 0;
        for (const Blob* b : seen) total += b->bytes();
        return total;
    }
    bool fit_pins(const std::string& keep_name, size_t need) {
        if (o_.pin_mib < 1) return true;
        const size_t budget = (size_t) o_.pin_mib << 20;
        while (pinned_bytes_excluding(&keep_name) + need > budget) {
            size_t victim = pinned_.size();
            for (size_t i = 0; i < pinned_.size(); ++i)
                if (pinned_[i].name != keep_name && (victim == pinned_.size() || pinned_[i].stamp < pinned_[victim].stamp))
                    victim = i;
            if (victim == pinned_.size()) return false;
            PinnedEntry gone = std::move(pinned_[victim]);
            pinned_.erase(pinned_.begin() + (std::ptrdiff_t) victim);
            release_unpinned_blobs(gone);
            if (o_.log)
                std::fprintf(o_.log, "strata-poly: pinned prefix '%s' evicted (%lld tokens) to stay within %lld MiB\n",
                             gone.name.c_str(), (long long) len(gone.slot), (long long) o_.pin_mib);
        }
        return true;
    }

    Slot& cur() { return slots_[cur_]; }
    const Slot& cur() const { return slots_[cur_]; }
    static int64_t len(const Slot& s) { return (int64_t) s.seq.size(); }
    static int64_t saved(const Slot& s) { return s.rows.empty() ? 0 : s.rows.back().first + s.rows.back().keep; }
    // The checkpoints save() writes: the last two before the conversation's end, and one at its end, which is
    // the conversation's own when it has one there.
    static bool at_end(const Slot& s) { return !s.marks.empty() && s.marks.back().pos == len(s); }
    static size_t first_saved(const Slot& s) {
        const size_t keep = at_end(s) ? 3 : 2;
        return s.marks.size() > keep ? s.marks.size() - keep : 0;
    }
    static uint64_t marks_saved(const Slot& s) { return s.marks.size() - first_saved(s) + (at_end(s) ? 0 : 1); }

    static int64_t common(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
        size_t n = 0;
        while (n < a.size() && n < b.size() && a[n] == b[n]) ++n;
        return (int64_t) n;
    }

    // How far into a prompt of n tokens slot i gets it, given that they start with `same` tokens alike.
    int64_t reach(size_t i, int64_t same, int64_t n) const {
        const Slot& s = slots_[i];
        if (i == cur_ && same > 0 && same == len(s) && n > same) return same;   // the engine is right there
        return marked(s, same, n);
    }
    // The last checkpoint of s a prompt of n tokens can be taken up from, when they start with `same` tokens alike.
    static int64_t marked(const Slot& s, int64_t same, int64_t n) {
        int64_t at = 0;
        for (const Checkpoint& m : s.marks)
            if (m.pos <= std::min(same, n - 1)) at = m.pos;
        return at;
    }

    // The start of what save() wrote, for restore() and pin(): the sizes checked against this engine and `bytes`,
    // the tokens and the checkpoints with their states.  The checkpoints are taken as a request's are (mark()),
    // without asking CacheOptions::admit: that is for what parking adds, and on a PC whose RAM the model fills
    // the question refused every restore.
    template<class Get>
    Restored read_start(uint64_t bytes, int64_t most, size_t piece, Get&& get, Saved& head, Slot& in) {
        const size_t row = e_.row_bytes(), state = e_.state_bytes();
        if (bytes < sizeof head || !get(&head, sizeof head) || head.row_bytes != row || head.state_bytes != state ||
            head.tokens == 0 || head.tokens > (uint64_t) most || head.prompt > head.tokens || head.marks == 0 ||
            head.marks > 64 || head.piece_rows == 0 ||
            head.piece_rows > std::max<uint64_t>(piece / std::max<size_t>(row, 1), 1) ||
            bytes != sizeof head + head.tokens * 4 + head.marks * (8 + state) + head.tokens * row)
            return Restored::other;
        const int64_t n = (int64_t) head.tokens;
        try {
            in.seq.resize((size_t) n);
        } catch (const std::bad_alloc&) {
            return Restored::memory;
        }
        if (!get(in.seq.data(), (size_t) n * 4)) return Restored::other;
        for (uint64_t k = 0; k < head.marks; ++k) {
            int64_t pos = 0;
            const int64_t after = in.marks.empty() ? 0 : in.marks.back().pos;
            if (!get(&pos, 8) || pos <= after || pos > n || (pos == n) != (k + 1 == head.marks)) return Restored::other;
            const BlobPtr b = blob(state);
            if (!b) return Restored::memory;
            if (!get(b->data(), state)) return Restored::other;
            in.marks.push_back({pos, b});
        }
        return Restored::ok;
    }

    // The engine takes a copy of the pinned conversation's first `at` tokens, a checkpoint of it, and the pinned one
    // stays as it is.  The conversation that leaves is parked if it can be.  The rows it has from the pinned one's
    // blobs are in the caches already: a chat that began as such a copy gives way to the next one without a copy.
    int64_t from_pinned(const Slot& p, int64_t at, const char* note = " (pinned)") {
        const Clock::time_point t0 = Clock::now();
        int64_t have = 0;
        for (size_t k = 0; k < p.rows.size() && k < cur().rows.size() && p.rows[k].blob == cur().rows[k].blob; ++k) {
            have = p.rows[k].first + std::min(p.rows[k].keep, cur().rows[k].keep);
            if (p.rows[k].keep != cur().rows[k].keep) break;
        }
        if (!cur().seq.empty() && park(slots_.size())) cur_ = take(cur_);
        Slot c;
        c.seq.assign(p.seq.begin(), p.seq.begin() + (std::ptrdiff_t) at);
        c.prompt = at;
        for (const Checkpoint& m : p.marks)
            if (m.pos <= at) c.marks.push_back(m);
        for (const Rows& r : p.rows) {
            if (r.first >= at) break;
            c.rows.push_back({r.blob, r.first, r.count, std::min(r.keep, at - r.first)});
            const int64_t a = std::max(r.first, have), b = std::min(r.first + r.keep, at);
            if (a < b) e_.load_rows(r.blob->data(), r.first, r.count, a, b - a);
        }
        e_.load_state(state_at(p, at), at);
        while (c.marks.size() > (size_t) std::max(o_.checkpoints, 0)) c.marks.erase(c.marks.begin());
        c.stamp = clock_;
        slots_[cur_] = std::move(c);
        say("restored", at, t0, slots_.size(), note);
        return at;
    }

    static bool has_mark(const Slot& s, int64_t at) {
        for (const Checkpoint& m : s.marks)
            if (m.pos == at && m.state) return true;
        return false;
    }

    static const uint8_t* state_at(const Slot& s, int64_t at) {
        for (const Checkpoint& m : s.marks)
            if (m.pos == at) return m.state->data();
        return nullptr;   // resume() only goes to positions reach() found
    }

    static BlobPtr blob(size_t bytes) {
        auto b = std::make_shared<Blob>(bytes);
        return b->data() ? b : nullptr;
    }

    // A checkpoint of the current conversation at `at`, its state still to be written.  Null: there is one there,
    // or no memory for it.
    BlobPtr mark(int64_t at) {
        Slot& s = cur();
        if (!s.marks.empty() && s.marks.back().pos == at) return nullptr;
        const BlobPtr b = blob(e_.state_bytes());
        if (!b) return nullptr;
        s.marks.push_back({at, b});
        while (s.marks.size() > (size_t) o_.checkpoints) {
            std::vector<int64_t> pos;
            for (const Checkpoint& m : s.marks) pos.push_back(m.pos);
            s.marks.erase(s.marks.begin() + (std::ptrdiff_t) drop_of(pos, prefix_));
        }
        return b;
    }

    // Of more checkpoints than are kept, the one that goes: the one whose neighbours are closest together.  The
    // last two stay, the end of this prompt and of the one before being where a client most often comes back to.
    // An active `protect` position (prefix_at) is spared whenever another droppable intermediate checkpoint exists.
    static size_t drop_of(const std::vector<int64_t>& pos, int64_t protect = -1) {
        size_t drop = 0;
        int64_t gap = INT64_MAX;
        for (size_t k = 0; k + 2 < pos.size(); ++k) {
            if (protect > 0 && pos[k] == protect) continue;
            const int64_t g = pos[k + 1] - (k ? pos[k - 1] : 0);
            if (g < gap) gap = g, drop = k;
        }
        if (gap == INT64_MAX) {
            for (size_t k = 0; k + 2 < pos.size(); ++k) {
                const int64_t g = pos[k + 1] - (k ? pos[k - 1] : 0);
                if (g < gap) gap = g, drop = k;
            }
        }
        return drop;
    }

    static void cut(Slot& s, int64_t at) {
        if (at >= len(s)) return;
        s.seq.resize((size_t) at);
        s.prompt = std::min(s.prompt, at);
        while (!s.marks.empty() && s.marks.back().pos > at) s.marks.pop_back();
        while (!s.rows.empty() && s.rows.back().first >= at) s.rows.pop_back();
        if (!s.rows.empty()) s.rows.back().keep = std::min(s.rows.back().keep, at - s.rows.back().first);
        const size_t full_blocks = at > 0 ? (size_t) (at / 4096) : 0;
        if (s.disk_blocks.size() > full_blocks) s.disk_blocks.resize(full_blocks);
    }

    // The parked conversations and what they hold; a blob several of them share counts once.  The current one
    // counts when `with` is its slot.
    Held held(size_t with) const {
        Held h;
        std::vector<const Blob*> seen;
        for (size_t i = 0; i < slots_.size(); ++i) {
            const Slot& s = slots_[i];
            if (s.seq.empty() || (i == cur_ && i != with)) continue;
            ++h.count;
            for (const Checkpoint& m : s.marks) seen.push_back(m.state.get());
            for (const Rows& r : s.rows) seen.push_back(r.blob.get());
        }
        std::sort(seen.begin(), seen.end());
        seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
        // what a conversation shares with any pinned or auto-captured prefix is outside the parked budget
        for (const Blob* b : seen)
            if (!is_pinned_blob(b) && !is_auto_prefix_blob(b)) h.bytes += b->bytes();
        return h;
    }

    // Makes the parked conversations, the current one among them and `extra` bytes more, fit the budget and the
    // slots.  The least recently used goes first, whatever its length: a long conversation can lose its place to
    // several short ones.  Slot `keep` stays; it is the one about to take the engine, if any, so it frees a slot.
    // False: it does not fit, or the host cannot spare the bytes.
    bool fit(size_t extra, size_t keep) {
        const size_t budget = (size_t) o_.park_mib << 20;
        for (;;) {
            const Held h = held(cur_);
            const size_t leaving = keep < slots_.size() && keep != cur_ && !slots_[keep].seq.empty() ? 1 : 0;
            if (h.bytes + extra <= budget && h.count - leaving <= (size_t) o_.park_slots) break;
            size_t out = slots_.size();
            for (size_t i = 0; i < slots_.size(); ++i)
                if (i != cur_ && i != keep && !slots_[i].seq.empty() &&
                    (out == slots_.size() || slots_[i].stamp < slots_[out].stamp))
                    out = i;
            if (out == slots_.size()) return false;
#if STRATA_POLY_HAVE_DISK_STORE
            spill_slot_to_disk_async(slots_[out], out);
#endif
            slots_[out] = Slot{};
            ++evictions_;
        }
        return extra == 0 || !o_.admit || o_.admit(extra);
    }

    // Copies the rows the current conversation still has only in the engine, up to its last checkpoint; what it
    // read after that cannot be come back to and is dropped.  False: it cannot be kept in RAM (it may still have
    // overflowed asynchronously to the disk tier when enabled).
    bool park(size_t keep) {
        Slot& s = cur();
#if STRATA_POLY_HAVE_DISK_STORE
        if (disk_ && disk_->enabled()) return park_with_disk(keep);
#endif
        if (o_.park_mib < 1 || o_.park_slots < 1 || s.marks.empty() || s.marks.back().pos < o_.park_min) return false;
        const Clock::time_point t0 = Clock::now();
        const int64_t end = s.marks.back().pos, from = saved(s);
        cut(s, end);
        const size_t bytes = (size_t) (end - from) * e_.row_bytes();
        const BlobPtr b = from < end && fit(bytes, keep) ? blob(bytes) : nullptr;
        if (from < end && !b) {
            say("skipped", end, t0, slots_.size());
            return false;
        }
        if (b) {
            e_.save_rows(from, end - from, b->data());
            s.rows.push_back({b, from, end - from, end - from});
        }
        if (!fit(0, keep)) return false;
        say("parked", end, t0, cur_);
        return true;
    }

    // An empty slot other than `keep`.
    size_t take(size_t keep) {
        size_t out = slots_.size();
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (i == keep) continue;
            if (slots_[i].seq.empty()) return i;
            if (out == slots_.size() || slots_[i].stamp < slots_[out].stamp) out = i;
        }
        slots_[out] = Slot{};   // park() left one empty, so this is not reached
        ++evictions_;
        return out;
    }

    // Slot i takes the engine, with its rows before `need` back in the caches.  The conversation that leaves is
    // parked if it can be.  Rows that both have from the same blob are in the caches already.
    void enter(size_t i, int64_t need) {
        const Clock::time_point t0 = Clock::now();
        const Slot& in = slots_[i];
        int64_t have = 0;
        for (size_t k = 0; k < in.rows.size() && k < cur().rows.size() && in.rows[k].blob == cur().rows[k].blob; ++k) {
            have = in.rows[k].first + std::min(in.rows[k].keep, cur().rows[k].keep);
            if (in.rows[k].keep != cur().rows[k].keep) break;
        }
        if (cur().seq.empty() || !park(i)) slots_[cur_] = Slot{};
        for (const Rows& r : in.rows) {
            const int64_t a = std::max(r.first, have), b = std::min(r.first + r.keep, need);
            if (a < b) e_.load_rows(r.blob->data(), r.first, r.count, a, b - a);
        }
        cur_ = i;
        say("restored", need, t0, slots_.size());
    }

    // Parks the current conversation whole and goes on at `at` in a copy of its start, which shares what is
    // saved.  False: it cannot be parked.
    bool branch(int64_t at) {
        const size_t from = cur_;
        if (!park(slots_.size())) return false;
        const size_t to = take(from);
        const Slot& a = slots_[from];
        Slot b;
        b.seq.assign(a.seq.begin(), a.seq.begin() + (std::ptrdiff_t) at);
        b.prompt = std::min(a.prompt, at);
        for (const Checkpoint& m : a.marks)
            if (m.pos <= at) b.marks.push_back(m);
        for (const Rows& r : a.rows)
            if (r.first < at) b.rows.push_back({r.blob, r.first, r.count, std::min(r.keep, at - r.first)});
        const size_t full_blocks = at > 0 ? (size_t) (at / 4096) : 0;
        const size_t copy_blocks = std::min(full_blocks, a.disk_blocks.size());
        b.disk_blocks.assign(a.disk_blocks.begin(), a.disk_blocks.begin() + (std::ptrdiff_t) copy_blocks);
        slots_[to] = std::move(b);
        cur_ = to;
        return true;
    }

    // `with` is the current slot when its conversation is the one just parked.
    void say(const char* what, int64_t tokens, Clock::time_point t0, size_t with, const char* note = "") const {
        if (!o_.log) return;
        const Held h = held(with);
        std::fprintf(o_.log,
                     "strata-poly: conversation cache: %s %lld tokens%s in %.1f ms; parked=%zu bytes=%zu evictions=%zu\n",
                     what, (long long) tokens, note,
                     std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), h.count, h.bytes, evictions_);
    }

    void init_disk_tier() {
#if STRATA_POLY_HAVE_DISK_STORE
        if (o_.read_disk_env) {
            auto env_i64 = [](const char* name, int64_t& dst) {
                if (const char* v = std::getenv(name); v && v[0]) {
                    char* end = nullptr;
                    const long long parsed = std::strtoll(v, &end, 10);
                    if (end != v && *end == '\0' && parsed >= 0) dst = (int64_t) parsed;
                }
            };
            if (o_.disk_dir.empty()) {
                if (const char* d = std::getenv("STRATA_POLY_CONV_DISK_DIR"); d && d[0]) o_.disk_dir = d;
            }
            if (!o_.disk_dir.empty()) {
                if (o_.disk_mib == 0) env_i64("STRATA_POLY_CONV_DISK_MIB", o_.disk_mib);
                if (o_.disk_queue_mib == 4096) env_i64("STRATA_POLY_CONV_DISK_QUEUE_MIB", o_.disk_queue_mib);
                if (o_.disk_min_tokens == 1024) env_i64("STRATA_POLY_CONV_DISK_MIN_TOKENS", o_.disk_min_tokens);
            }
            if (o_.prefault_mib == 0) env_i64("STRATA_POLY_CONV_PREFAULT_MIB", o_.prefault_mib);
        }
        if (o_.disk_dir.empty()) return;

        DiskStoreOptions dopts;
        dopts.dir = o_.disk_dir;
        dopts.identity = o_.disk_identity != 0 ? o_.disk_identity : derive_disk_identity();
        const int64_t eff_mib = o_.disk_mib > 0 ? o_.disk_mib : 16384;
        dopts.budget_bytes = (uint64_t) eff_mib << 20;
        dopts.space_floor_bytes = o_.disk_space_floor_bytes;
        dopts.log = o_.log;

        auto st = std::make_unique<DiskConversationStore>();
        std::string err;
        if (!st->open(dopts, err)) {
            if (o_.log) std::fprintf(o_.log, "strata-poly: %s; disk tier disabled\n", err.c_str());
            return;
        }
        disk_ = std::move(st);
        if (o_.prefault_mib > 0 && e_.row_bytes() > 0) {
            prefault_ = std::make_unique<PrefaultPool>((uint64_t) o_.prefault_mib << 20,
                                                       (size_t) kDiskBlockCells * e_.row_bytes(), o_.admit);
        }
        if (o_.log) {
            const DiskStoreStats ds = disk_->stats();
            std::fprintf(o_.log,
                         "strata-poly: conversation disk cache: dir=%s budget=%lld MiB queue=%lld MiB "
                         "min_tokens=%lld prefault=%lld MiB indexed_files=%zu indexed_bytes=%llu\n",
                         o_.disk_dir.c_str(), (long long) eff_mib, (long long) o_.disk_queue_mib,
                         (long long) o_.disk_min_tokens, (long long) o_.prefault_mib, ds.files,
                         (unsigned long long) ds.bytes);
        }
#endif
    }

    void shutdown_disk_tier() {
#if STRATA_POLY_HAVE_DISK_STORE
        if (disk_ && disk_->enabled()) {
            // Persist any parked RAM slots before shutting down so conversations survive clean restart.
            for (size_t i = 0; i < slots_.size(); ++i) {
                if (i == cur_ || slots_[i].seq.empty()) continue;
                spill_slot_to_disk_async(slots_[i], i);
            }
            disk_->flush();
            disk_->close();
        }
        prefault_.reset();
        disk_.reset();
#endif
    }

#if STRATA_POLY_HAVE_DISK_STORE
    uint64_t derive_disk_identity() const {
        uint64_t h = 0x504F4C594449534Bull;
        const uint64_t rb = (uint64_t) e_.row_bytes();
        const uint64_t sb = (uint64_t) e_.state_bytes();
        h = disk_store_hash(&rb, sizeof rb, h);
        h = disk_store_hash(&sb, sizeof sb, h);
        if constexpr (requires(const E& x) { x.kv_format(); }) {
            const int64_t kvf = (int64_t) e_.kv_format();
            h = disk_store_hash(&kvf, sizeof kvf, h);
        }
        if constexpr (requires(const E& x) { x.model_views(); }) {
            for (const auto& [data, size] : e_.model_views()) {
                const uint64_t sz = (uint64_t) size;
                h = disk_store_hash(&sz, sizeof sz, h);
                if (data && size > 0) {
                    const size_t edge = std::min<size_t>(size, 1u << 20);
                    h = disk_store_hash(data, edge, h);
                    h = disk_store_hash(data + (size - edge), edge, h);
                }
            }
        }
        return h;
    }

    uint64_t disk_queue_cap() const {
        return o_.disk_queue_mib > 0 ? ((uint64_t) o_.disk_queue_mib << 20) : 0;
    }

    std::shared_ptr<DiskHostBuffer> acquire_disk_buf(size_t bytes) {
        if (prefault_) return prefault_->acquire(bytes);
        auto b = std::make_shared<DiskHostBuffer>(bytes, false);
        return b->ptr || bytes == 0 ? b : nullptr;
    }

    // Copy a Spill blob into a detached immutable DiskHostBuffer so the background writer never races Spill::release().
    DiskByteSource detach_blob(const BlobPtr& b) {
        if (!b || !b->data()) return {};
        auto buf = acquire_disk_buf(b->bytes());
        if (!buf) return {};
        if (b->bytes() > 0) std::memcpy(buf->data(), b->data(), b->bytes());
        return DiskByteSource::from_buffer(std::move(buf));
    }

    void say_disk(const char* what, int64_t tokens, Clock::time_point t0, size_t with, const char* note) const {
        if (!o_.log) return;
        const Held h = held(with);
        const DiskStoreStats ds = disk_ ? disk_->stats() : DiskStoreStats{};
        std::fprintf(o_.log,
                     "strata-poly: conversation cache: %s %lld tokens%s in %.1f ms; parked=%zu bytes=%zu evictions=%zu "
                     "disk_files=%zu disk_bytes=%llu\n",
                     what, (long long) tokens, note,
                     std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), h.count, h.bytes,
                     evictions_, ds.files, (unsigned long long) ds.bytes);
    }

    // Move an already-parked RAM slot to the async disk writer when evicted from RAM or on clean shutdown.
    bool spill_slot_to_disk_async(const Slot& s, size_t /*slot_idx*/) {
        if (!disk_ || !disk_->enabled() || s.marks.empty()) return false;
        const int64_t end = s.marks.back().pos;
        if (end < o_.disk_min_tokens || saved(s) < end) return false;
        std::vector<int32_t> cut_seq(s.seq.begin(), s.seq.begin() + (std::ptrdiff_t) end);
        if (disk_->holds(cut_seq)) return true;

        DiskConversationSnapshot snap;
        snap.tokens = std::move(cut_seq);
        snap.prompt_tokens = std::min(s.prompt, end);
        snap.row_bytes = e_.row_bytes();
        snap.state_bytes = e_.state_bytes();

        for (size_t i = 0; i < s.marks.size(); ++i) {
            if (s.marks[i].pos > end) break;
            DiskCheckpointSnapshot cp;
            cp.pos = s.marks[i].pos;
            cp.is_root = (i == 0);
            cp.state = detach_blob(s.marks[i].state);
            if (!cp.state.read) return false;
            snap.checkpoints.push_back(std::move(cp));
        }
        // Extract contiguous 4096-cell blocks from row 0 if aligned; any trailing/non-aligned spans go to tail_spans.
        int64_t next_block_row = 0;
        for (const Rows& r : s.rows) {
            if (r.first >= end) break;
            const int64_t keep = std::min(r.keep, end - r.first);
            if (keep <= 0) continue;
            if (r.first == next_block_row && r.count == kDiskBlockCells && keep == kDiskBlockCells) {
                const int64_t b = next_block_row / kDiskBlockCells;
                const uint64_t pfx =
                    disk_prefix_key(snap.tokens.data(), (size_t) ((b + 1) * kDiskBlockCells), disk_->identity());
                if ((size_t) b < s.disk_blocks.size() && s.disk_blocks[(size_t) b].first == pfx &&
                    disk_->has_block(s.disk_blocks[(size_t) b].second)) {
                    snap.blocks.push_back({b, s.disk_blocks[(size_t) b].second, {}});
                } else {
                    DiskByteSource bs = detach_blob(r.blob);
                    if (!bs.read) return false;
                    snap.blocks.push_back({b, 0, std::move(bs)});
                }
                next_block_row += kDiskBlockCells;
            } else {
                DiskByteSource bs = detach_blob(r.blob);
                if (!bs.read) return false;
                snap.tail_spans.push_back({r.first, r.count, keep, std::move(bs)});
                next_block_row = -1;  // stop matching full blocks once a non-block span starts
            }
        }
        const uint64_t qcap = disk_queue_cap();
        if (!disk_->fits(snap.estimated_bytes(), qcap)) return false;
        const Clock::time_point t0 = Clock::now();
        if (disk_->put(std::move(snap), qcap)) {
            say_disk("parked", end, t0, slots_.size(), " (disk, spill)");
            return true;
        }
        return false;
    }

    // Park cur() when disk tier is enabled:
    //  1) If RAM park is allowed and fits, capture in aligned 4096-cell blocks + tail in RAM (zero-cost spill later).
    //  2) Otherwise (RAM park disabled, budget full, or admit() refused — Basalt ff4268e3), overflow straight to disk
    //     asynchronously via detached 4096-cell blocks (with streamed direct write fallback if queue cap is too tight).
    bool park_with_disk(size_t keep) {
        Slot& s = cur();
        if (s.marks.empty()) return false;
        const int64_t end = s.marks.back().pos;
        const bool ram_eligible = (o_.park_mib >= 1 && o_.park_slots >= 1 && end >= o_.park_min);
        const bool disk_eligible = (end >= o_.disk_min_tokens);
        if (!ram_eligible && !disk_eligible) return false;

        const Clock::time_point t0 = Clock::now();
        cut(s, end);

        if (ram_eligible) {
            // Trim trailing partial block in s.rows if end now reaches a full 4096-cell block boundary past it.
            std::vector<Rows> aligned_rows = s.rows;
            if (!aligned_rows.empty()) {
                const Rows& last = aligned_rows.back();
                if (last.first % kDiskBlockCells == 0 && last.count < kDiskBlockCells &&
                    end >= last.first + kDiskBlockCells) {
                    aligned_rows.pop_back();
                }
            }
            const int64_t from = aligned_rows.empty() ? 0 : aligned_rows.back().first + aligned_rows.back().keep;
            const size_t need = from < end ? (size_t) (end - from) * e_.row_bytes() : 0;
            if (fit(need, keep)) {
                bool alloc_ok = true;
                std::vector<Rows> added;
                int64_t pos = from;
                while (pos < end) {
                    const int64_t chunk =
                        (pos % kDiskBlockCells == 0 && end - pos >= kDiskBlockCells) ? kDiskBlockCells : (end - pos);
                    const BlobPtr b = blob((size_t) chunk * e_.row_bytes());
                    if (!b) {
                        alloc_ok = false;
                        break;
                    }
                    e_.save_rows(pos, chunk, b->data());
                    added.push_back({b, pos, chunk, chunk});
                    pos += chunk;
                }
                if (alloc_ok) {
                    s.rows = std::move(aligned_rows);
                    for (Rows& r : added) s.rows.push_back(std::move(r));
                    if (fit(0, keep)) {
                        say("parked", end, t0, cur_);
                        return true;
                    }
                }
            }
        }

        // RAM refused (or park_mib == 0 / admit() returned false): overflow straight to disk (Basalt ff4268e3)!
        if (!disk_eligible) {
            say("skipped", end, t0, slots_.size());
            return false;
        }
        park_current_to_disk(s, end, t0);
        return false;  // not held in RAM slots_
    }

    void park_current_to_disk(const Slot& s, int64_t end, Clock::time_point t0) {
        const size_t rb = e_.row_bytes();
        const size_t sb = e_.state_bytes();
        const int64_t nb = end / kDiskBlockCells;
        const int64_t tail_from = nb * kDiskBlockCells;
        const int64_t tail_n = end - tail_from;
        const uint64_t qcap = disk_queue_cap();

        // Pre-flight size estimate BEFORE any GPU save_rows() DMA (fits-before-evict / zero wasted copies!).
        const auto align4k = [](uint64_t v) -> uint64_t { return (v + kDiskAlign - 1) / kDiskAlign * kDiskAlign; };
        const size_t kept_cp_count = std::min<size_t>(s.marks.size(), (size_t) (1 + kDiskTurnStates));
        const uint64_t est_disk =
            kDiskAlign * 4 + (uint64_t) end * sizeof(int32_t) +
            (uint64_t) kept_cp_count * (align4k(sb) + kDiskAlign * 3) +
            (uint64_t) nb * (align4k((uint64_t) kDiskBlockCells * rb) + kDiskAlign * 3) +
            (tail_n > 0 ? align4k((uint64_t) tail_n * rb) : 0);

        if (!disk_->may_take(est_disk)) {
            say("skipped", end, t0, slots_.size(), " (disk budget/space)");
            return;
        }

        // Find any aligned 4096-cell block already in s.rows (avoid GPU DMA).
        auto find_ram_block = [&](int64_t block_idx) -> const Rows* {
            const int64_t row0 = block_idx * kDiskBlockCells;
            for (const Rows& r : s.rows) {
                if (r.first == row0 && r.count == kDiskBlockCells && r.keep == kDiskBlockCells) return &r;
            }
            return nullptr;
        };

        auto build_async_snapshot = [&](bool allow_existing, DiskConversationSnapshot& snap, bool& oom) -> bool {
            oom = false;
            snap = DiskConversationSnapshot{};
            snap.tokens.assign(s.seq.begin(), s.seq.begin() + (std::ptrdiff_t) end);
            snap.prompt_tokens = std::min(s.prompt, end);
            snap.row_bytes = rb;
            snap.state_bytes = sb;

            // Keep root + last kDiskTurnStates checkpoints.
            std::vector<size_t> keep_idx;
            if (!s.marks.empty()) {
                keep_idx.push_back(0);
                const size_t start_tail = s.marks.size() > (size_t) kDiskTurnStates ? s.marks.size() - kDiskTurnStates : 1;
                for (size_t i = start_tail; i < s.marks.size(); ++i) {
                    if (i != 0) keep_idx.push_back(i);
                }
            }
            for (size_t idx : keep_idx) {
                DiskCheckpointSnapshot cp;
                cp.pos = s.marks[idx].pos;
                cp.is_root = (idx == 0);
                cp.state = detach_blob(s.marks[idx].state);
                if (!cp.state.read) {
                    oom = true;
                    return false;
                }
                snap.checkpoints.push_back(std::move(cp));
            }

            // Compute resident RAM cost first so we never DMA if the async queue cap cannot take it.
            uint64_t ram_need = (uint64_t) end * sizeof(int32_t) + (uint64_t) snap.checkpoints.size() * sb +
                                (uint64_t) tail_n * rb;
            std::vector<uint64_t> reuse_keys((size_t) nb, 0);
            for (int64_t b = 0; b < nb; ++b) {
                if (allow_existing && (size_t) b < s.disk_blocks.size()) {
                    const uint64_t pfx =
                        disk_prefix_key(snap.tokens.data(), (size_t) ((b + 1) * kDiskBlockCells), disk_->identity());
                    if (s.disk_blocks[(size_t) b].first == pfx && disk_->has_block(s.disk_blocks[(size_t) b].second)) {
                        reuse_keys[(size_t) b] = s.disk_blocks[(size_t) b].second;
                        continue;
                    }
                }
                ram_need += (uint64_t) kDiskBlockCells * rb;
            }
            if (!disk_->takes(ram_need, qcap)) return false;

            snap.blocks.reserve((size_t) nb);
            for (int64_t b = 0; b < nb; ++b) {
                if (reuse_keys[(size_t) b] != 0) {
                    snap.blocks.push_back({b, reuse_keys[(size_t) b], {}});
                    continue;
                }
                if (const Rows* rr = find_ram_block(b)) {
                    DiskByteSource bs = detach_blob(rr->blob);
                    if (!bs.read) {
                        oom = true;
                        return false;
                    }
                    snap.blocks.push_back({b, 0, std::move(bs)});
                } else {
                    auto buf = acquire_disk_buf((size_t) kDiskBlockCells * rb);
                    if (!buf) {
                        oom = true;
                        return false;
                    }
                    e_.save_rows(b * kDiskBlockCells, kDiskBlockCells, buf->data());
                    snap.blocks.push_back({b, 0, DiskByteSource::from_buffer(std::move(buf))});
                }
            }
            if (tail_n > 0) {
                auto tbuf = acquire_disk_buf((size_t) tail_n * rb);
                if (!tbuf) {
                    oom = true;
                    return false;
                }
                e_.save_rows(tail_from, tail_n, tbuf->data());
                snap.tail_spans.push_back({tail_from, tail_n, tail_n, DiskByteSource::from_buffer(std::move(tbuf))});
            }
            return true;
        };

        // Try fast non-blocking async queue first (retry once without existing_key if a block was concurrently evicted).
        for (int pass = 0; pass < 2; ++pass) {
            DiskConversationSnapshot snap;
            bool oom = false;
            if (!build_async_snapshot(pass == 0, snap, oom)) break;
            if (disk_->put(std::move(snap), qcap)) {
                say_disk("parked", end, t0, slots_.size(), " (disk, async)");
                return;
            }
            if (pass == 0 && s.disk_blocks.empty()) break;
        }

        // Fallback: streamed direct write (c1ecc085) using a single reusable 4096-cell staging buffer (no full RAM copy!).
        if (!disk_->may_take(est_disk)) {
            say("skipped", end, t0, slots_.size(), " (disk queue/budget)");
            return;
        }
        DiskConversationSnapshot direct;
        direct.tokens.assign(s.seq.begin(), s.seq.begin() + (std::ptrdiff_t) end);
        direct.prompt_tokens = std::min(s.prompt, end);
        direct.row_bytes = rb;
        direct.state_bytes = sb;
        if (!s.marks.empty()) {
            std::vector<size_t> keep_idx{0};
            const size_t start_tail = s.marks.size() > (size_t) kDiskTurnStates ? s.marks.size() - kDiskTurnStates : 1;
            for (size_t i = start_tail; i < s.marks.size(); ++i) {
                if (i != 0) keep_idx.push_back(i);
            }
            for (size_t idx : keep_idx) {
                const uint8_t* p = s.marks[idx].state->data();
                if (!p) return;
                direct.checkpoints.push_back({s.marks[idx].pos, idx == 0, DiskByteSource::from_raw(p, sb)});
            }
        }
        auto single_stage = std::make_shared<DiskHostBuffer>(
            (size_t) std::max<int64_t>(nb > 0 ? kDiskBlockCells : 0, tail_n) * rb, false);
        if (!single_stage->ptr && (nb > 0 || tail_n > 0)) {
            say("skipped", end, t0, slots_.size(), " (disk oom)");
            return;
        }
        auto staged_from = std::make_shared<int64_t>(-1);
        auto make_engine_source = [&](int64_t row_first, int64_t row_count) -> DiskByteSource {
            DiskByteSource bs;
            bs.size = (uint64_t) row_count * rb;
            bs.read = [this, single_stage, staged_from, row_first, row_count, rb](uint64_t off, uint8_t* dst,
                                                                                  uint64_t n) -> bool {
                if (*staged_from != row_first) {
                    e_.save_rows(row_first, row_count, single_stage->data());
                    *staged_from = row_first;
                }
                const uint64_t total = (uint64_t) row_count * rb;
                if (off > total || n > total - off) return false;
                if (n > 0) std::memcpy(dst, single_stage->data() + off, (size_t) n);
                return true;
            };
            return bs;
        };
        for (int64_t b = 0; b < nb; ++b) {
            direct.blocks.push_back({b, 0, make_engine_source(b * kDiskBlockCells, kDiskBlockCells)});
        }
        if (tail_n > 0) {
            direct.tail_spans.push_back({tail_from, tail_n, tail_n, make_engine_source(tail_from, tail_n)});
        }
        std::string err;
        if (disk_->write(direct, err)) {
            say_disk("parked", end, t0, slots_.size(), " (disk, streamed)");
        } else {
            say("skipped", end, t0, slots_.size(), " (disk write failed)");
        }
    }

    int64_t restore_from_disk(const DiskMatch& dm) {
        const Clock::time_point t0 = Clock::now();
        disk_->touch(dm);
        if (!cur().seq.empty() && park(slots_.size())) cur_ = take(cur_);
        slots_[cur_] = Slot{};
        e_.reset();

        DiskRestoreResult res;
        std::string err;
        const bool ok = disk_->load_streamed(
            dm, res,
            [&](int64_t from, int64_t count, int64_t first, int64_t n, const uint8_t* data) -> bool {
                e_.load_rows(data, from, count, first, n);
                return true;
            },
            err);
        if (!ok || res.match_state.size() != e_.state_bytes()) {
            e_.reset();
            if (o_.log && !err.empty()) std::fprintf(o_.log, "strata-poly: %s\n", err.c_str());
            return 0;
        }
        e_.load_state(res.match_state.data(), dm.tokens);

        Slot in;
        in.seq = std::move(res.tokens);
        in.prompt = res.prompt_tokens;
        in.stamp = clock_;
        if (o_.checkpoints >= 1) {
            for (const auto& cp : res.checkpoints) {
                if (cp.state.size() != e_.state_bytes()) continue;
                const BlobPtr b = blob(e_.state_bytes());
                if (!b) continue;
                std::memcpy(b->data(), cp.state.data(), e_.state_bytes());
                in.marks.push_back({cp.pos, b});
            }
            if (in.marks.empty() || in.marks.back().pos != dm.tokens) {
                const BlobPtr b = blob(e_.state_bytes());
                if (b) {
                    std::memcpy(b->data(), res.match_state.data(), e_.state_bytes());
                    in.marks.push_back({dm.tokens, b});
                }
            }
            while (in.marks.size() > (size_t) o_.checkpoints) {
                std::vector<int64_t> pos;
                for (const Checkpoint& m : in.marks) pos.push_back(m.pos);
                in.marks.erase(in.marks.begin() + (std::ptrdiff_t) drop_of(pos));
            }
        }
        for (const auto& blk : res.blocks) {
            if ((size_t) blk.block_index == in.disk_blocks.size()) {
                in.disk_blocks.emplace_back(blk.prefix_key, blk.content_key);
            }
        }
        slots_[cur_] = std::move(in);
        say_disk("restored", dm.tokens, t0, slots_.size(), " (disk)");
        return dm.tokens;
    }
#endif

    E& e_;
    CacheOptions o_;
    mutable std::recursive_mutex m_;
    std::vector<Slot> slots_;           // the current conversation and the parked ones
    std::vector<PinnedEntry> pinned_;   // named & anonymous pinned prefixes beside them, never pushed out by chats
    std::vector<PinnedEntry> auto_prefixes_;   // Spill-backed auto-captured shared prefixes, LRU-managed independently
    size_t cur_ = 0;
    uint64_t clock_ = 0;
    size_t evictions_ = 0;
    std::vector<Checkpoint> due_;   // inside()'s checkpoints, until read() makes them the conversation's
    std::vector<int64_t> after_;    // where the conversation's checkpoints are once that read is done
    int64_t turn_ = -1;             // turn_at()'s place in the prompt being read; -1: none
#if STRATA_POLY_HAVE_DISK_STORE
    std::unique_ptr<DiskConversationStore> disk_;
    std::unique_ptr<PrefaultPool> prefault_;
#endif
    int64_t prefix_ = -1;           // prefix_at()'s place in the prompt being read; -1: none
};

}  // namespace strata::poly
