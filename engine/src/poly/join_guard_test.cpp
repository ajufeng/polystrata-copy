// src/poly/join_guard_test.cpp - Regression tests for strata::poly::JoinGuard.
//
// Verifies that local std::thread instances guarded by JoinGuard are cleanly
// joined on exception unwinding, early return, explicit join, and empty-thread
// paths without invoking std::terminate() or destroying referenced stack locals
// while the worker thread is still running.
#include "join_guard.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

struct LiveToken {
    std::atomic<bool> alive{true};
    std::atomic<int> writes_while_alive{0};
    std::atomic<int> writes_after_destroy{0};

    ~LiveToken() { alive.store(false, std::memory_order_release); }
};

void test_exception_joins_before_locals_destroyed() {
    bool caught = false;
    bool worker_finished = false;
    int alive_writes = 0;
    int dead_writes = 0;

    try {
        LiveToken local_state;
        std::atomic<bool> worker_started{false};
        std::thread worker;
        // Declared after worker and local_state: stack unwind destroys guard first,
        // joining worker before worker and local_state are destroyed.
        strata::poly::JoinGuard guard(worker);

        worker = std::thread([&] {
            worker_started.store(true, std::memory_order_release);
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            if (local_state.alive.load(std::memory_order_acquire)) {
                local_state.writes_while_alive.fetch_add(1, std::memory_order_relaxed);
            } else {
                local_state.writes_after_destroy.fetch_add(1, std::memory_order_relaxed);
            }
            worker_finished = true;
        });

        while (!worker_started.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        // Simulate a throwing path (e.g. std::bad_alloc or cpu_experts failure) before explicit join.
        throw std::runtime_error("simulated failure after thread spawn");
    } catch (const std::runtime_error&) {
        caught = true;
    }

    check(caught, "exception propagated to caller without std::terminate()");
    check(worker_finished, "worker thread ran to completion via JoinGuard::~JoinGuard()");

    // Repeat with externally visible counters to verify ordering against LiveToken destruction.
    std::atomic<bool> local_alive{false};
    std::atomic<bool> saw_alive_at_end{false};
    struct ScopeFlag {
        std::atomic<bool>& flag;
        explicit ScopeFlag(std::atomic<bool>& f) : flag(f) { flag.store(true, std::memory_order_release); }
        ~ScopeFlag() { flag.store(false, std::memory_order_release); }
    };

    caught = false;
    try {
        ScopeFlag scope(local_alive);
        std::thread worker;
        strata::poly::JoinGuard guard(worker);

        worker = std::thread([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            if (local_alive.load(std::memory_order_acquire)) {
                ++alive_writes;
                saw_alive_at_end.store(true, std::memory_order_release);
            } else {
                ++dead_writes;
            }
        });
        throw std::runtime_error("simulated unwind ordering check");
    } catch (const std::runtime_error&) {
        caught = true;
    }

    check(caught, "second exception path propagated cleanly");
    check(saw_alive_at_end.load(std::memory_order_acquire) && alive_writes == 1 && dead_writes == 0,
          "JoinGuard joined worker before earlier stack locals were destroyed");
}

void test_early_return_joins_cleanly() {
    std::atomic<int> counter{0};
    auto fn = [&]() -> int {
        std::thread worker;
        strata::poly::JoinGuard guard(worker);
        worker = std::thread([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            counter.store(42, std::memory_order_release);
        });
        return 7;
    };
    const int rc = fn();
    check(rc == 7, "early return returned expected value");
    check(counter.load(std::memory_order_acquire) == 42, "early return joined worker thread");
}

void test_explicit_join_is_idempotent() {
    std::atomic<int> done{0};
    {
        std::thread worker;
        strata::poly::JoinGuard guard(worker);
        worker = std::thread([&] { done.store(1, std::memory_order_release); });
        guard.join();
        check(!worker.joinable(), "explicit guard.join() joined worker");
        check(done.load(std::memory_order_acquire) == 1, "worker finished before explicit join returned");
        guard.join();  // second join must be a safe no-op
    }
}

void test_empty_thread_safe_on_normal_and_exception() {
    {
        std::thread empty_thr;
        strata::poly::JoinGuard guard(empty_thr);
        guard.join();
    }
    bool caught = false;
    try {
        std::thread empty_thr;
        strata::poly::JoinGuard guard(empty_thr);
        throw std::runtime_error("throw with non-joinable thread");
    } catch (const std::runtime_error&) {
        caught = true;
    }
    check(caught, "non-joinable thread guard handled exception cleanly");
}

}  // namespace

int main() {
    test_exception_joins_before_locals_destroyed();
    test_early_return_joins_cleanly();
    test_explicit_join_is_idempotent();
    test_empty_thread_safe_on_normal_and_exception();
    if (g_failures != 0) {
        std::fprintf(stderr, "poly_join_guard_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("poly_join_guard_test: OK\n");
    return 0;
}
