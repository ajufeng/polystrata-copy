// src/poly/join_guard.hpp - RAII join guard for local std::thread instances.
#pragma once

#include <thread>

namespace strata::poly {

// Ensures a local std::thread is joined before any stack locals captured by
// reference leave scope, preventing std::terminate() on exception or early
// return unwinding paths. Declare JoinGuard AFTER both the std::thread and all
// local variables referenced by the thread body.
class JoinGuard {
public:
    explicit JoinGuard(std::thread& t) noexcept : t_(t) {}
    JoinGuard(const JoinGuard&) = delete;
    JoinGuard& operator=(const JoinGuard&) = delete;
    JoinGuard(JoinGuard&&) = delete;
    JoinGuard& operator=(JoinGuard&&) = delete;

    void join() {
        if (t_.joinable()) t_.join();
    }

    ~JoinGuard() noexcept {
        if (t_.joinable()) {
            try {
                t_.join();
            } catch (...) {
                // Destructor is noexcept; swallow join errors while unwinding.
            }
        }
    }

private:
    std::thread& t_;
};

}  // namespace strata::poly
