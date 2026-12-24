#pragma once

// The classifier asks for a short, ordered list of first-position logits.
// This protocol is independent of LP (which describes a *sampled* token).
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace strata::poly {

// The prefill thread normally adjusts CPU work from timings of earlier requests.
// A stable score must not depend on those timings. Scope the policy to this read.
inline thread_local bool stable_decision_read = false;
struct StableDecisionRead {
    bool previous = stable_decision_read;
    explicit StableDecisionRead(bool active) { stable_decision_read = active; }
    ~StableDecisionRead() { stable_decision_read = previous; }
};

struct Decision {
    std::vector<int32_t> ids;
    // 0 = ordinary score, 1 = branch and score, 2 = prepare the base only.
    int cache = 0;
    bool stable = false;
    bool captured = false;

    bool parse(const char* begin, const char* end, int vocab) {
        if (!ids.empty()) return false;
        for (;;) {
            int32_t id;
            const auto result = std::from_chars(begin, end, id);
            if (result.ec != std::errc{} || id < 0 || id >= vocab || ids.size() >= 16 ||
                std::find(ids.begin(), ids.end(), id) != ids.end()) return false;
            ids.push_back(id);
            if (result.ptr == end) return ids.size() >= 2;
            if (*result.ptr != ',') return false;
            begin = result.ptr + 1;
        }
    }

    // A single line before DONE, no T line. Reject the entire row on bad data.
    void emit(const float* row, int vocab) const {
        if (cache == 2) {
            std::puts(captured ? "DS prepared" : "DS uncached");
            return;
        }
        for (int32_t id : ids) {
            if (!row || id < 0 || id >= vocab || !std::isfinite(row[id])) {
                std::puts("DS invalid");
                return;
            }
        }
        char line[640];  // 16 x (space, int32, colon, float32 with nine significant digits)
        int n = 0;
        for (int32_t id : ids) {
            int w = std::snprintf(line + n, sizeof(line) - n, " %d:%.9g", int(id), double(row[id]));
            if (w < 0 || size_t(w) >= sizeof(line) - n) {
                std::puts("DS invalid");
                return;
            }
            n += w;
        }
        std::printf("DS%s\n", line);
    }
};

}  // namespace strata::poly
