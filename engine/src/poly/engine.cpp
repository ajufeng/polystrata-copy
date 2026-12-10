// src/poly/engine.cpp - see the header.  What every architecture shares: the files, the weights' way to VRAM, the
// routed experts (the cache, the CPU, a prompt batch), the sequence's state, and the calls that feed tokens.
#include "engine.hpp"
#include "basinkv.hpp"
#include "device_pick.hpp"
#include "stage_copy.hpp"
#include "win_direct_io.hpp"
#include "vram_physical.hpp"

#include "deepseek4.hpp"
#include "gemma4.hpp"
#include "glm5next.hpp"
#include "kolibri1.hpp"
#include "lfm2moe.hpp"
#include "flint.hpp"
#include "inkling2.hpp" // its kernels: inkling2.cu, and metal/src/poly/inkling.cpp on Metal
#include "qwen4.hpp"
#include "qwen4_loop.hpp"    // its kernels: qwen4.cu, and metal/src/poly/qwen4.cpp on Metal
#if !defined(STRATA_GPU_METAL)
#include "laguna.hpp"   // CUDA and HIP: its YaRN turn and softplus gate have no Metal kernels yet
#include "expert_card.hpp"
#if !defined(STRATA_GPU_SYCL)
#include "moe_grouped.hpp"
#endif
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
#include "dense_tc.hpp"
#include "hc_fp8.hpp"
#include "moe_mxfp8.hpp"
#include "prefill_q8_gemm.hpp"
#include "wide_mmvq.hpp"
#endif
#include "mmq.hpp"
#include "qwen35.hpp"
#include "runtime.hpp"
#include "split_plan.hpp"
#include "strata/poly/cold_budget.hpp"
#include "strata/poly/cpu_topology.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/poly/vram_budget.hpp"
#include "strata/poly/vmm_rollback.hpp"
#if defined(STRATA_POLY_HAS_STACK_LIMIT)
#include "poly_stack_limit.hpp"
#else
namespace strata::poly {
inline constexpr size_t kPolyMaxKernelStackBytes = 0;
}
#endif
#if defined(STRATA_GPU_METAL)
#include "strata/core/conversation_memory.hpp"
#include "strata/gpu/metal.hpp"
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
#include "strata/kernels/iq_kernels.hpp"
#endif
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/platform/memory.hpp"

#include "gguf_types.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "strata/platform/cpu_relax.hpp"
#include <exception>
#include <filesystem>
#include <new>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <set>
#include <unordered_map>

#ifdef __linux__
#include <dirent.h>
#include <sched.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <malloc.h>
#include <psapi.h>
#endif
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#include <mach/mach.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#endif

namespace strata::poly {
namespace {

#if defined(_WIN32) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
#define STRATA_POLY_VRAM_NVML 1
// --vram-physical (vram_physical.hpp): the whole card's free and total VRAM for CUDA device `device`, from NVML
// (nvml.dll, installed with every NVIDIA driver, loaded from the system directory only, at first use).  nvidia-smi
// reads the same figures.  False when NVML cannot answer.  The same calls as the Strata project's
// STRATA_VRAM_FREE=device (src/core/expert_cache.cpp), which is not shared with this engine.
bool nvml_card_memory(int device, size_t& free_b, size_t& total_b) {
    struct Memory { unsigned long long total, free, used; };   // nvmlMemory_t
    typedef int (*InitFn)(void);
    typedef int (*ByBusFn)(const char*, void**);
    typedef int (*MemFn)(void*, Memory*);
    struct Lib {
        ByBusFn by_bus = nullptr;
        MemFn mem = nullptr;
        Lib() {
            HMODULE h = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
            if (h == nullptr) return;
            const auto init = (InitFn) (void*) GetProcAddress(h, "nvmlInit_v2");
            const auto bus = (ByBusFn) (void*) GetProcAddress(h, "nvmlDeviceGetHandleByPciBusId_v2");
            const auto m = (MemFn) (void*) GetProcAddress(h, "nvmlDeviceGetMemoryInfo");
            if (init == nullptr || bus == nullptr || m == nullptr || init() != 0) return;
            by_bus = bus;
            mem = m;
        }
    };
    static const Lib lib;
    if (lib.mem == nullptr) return false;
    int domain = 0, bus_id = 0, dev_id = 0;
    if (cudaDeviceGetAttribute(&domain, cudaDevAttrPciDomainId, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&bus_id, cudaDevAttrPciBusId, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&dev_id, cudaDevAttrPciDeviceId, device) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    char bus[32];
    std::snprintf(bus, sizeof bus, "%08X:%02X:%02X.0", (unsigned) domain, (unsigned) bus_id, (unsigned) dev_id);
    void* handle = nullptr;
    Memory m{};
    if (lib.by_bus(bus, &handle) != 0 || lib.mem(handle, &m) != 0) return false;
    free_b = (size_t) m.free;
    total_b = (size_t) m.total;
    return true;
}

// The reader --vram-physical installs (vram_physical.hpp): the current device's free VRAM from NVML.
bool nvml_current_free(size_t& free_b) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    size_t total_b = 0;
    return nvml_card_memory(dev, free_b, total_b);
}
#endif

bool resolve_vram_physical_opt(bool cli_flag) {
    const auto on_word = [](const char* v) {
        return v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y' ||
               std::strcmp(v, "on") == 0 || std::strcmp(v, "ON") == 0;
    };
    bool v = cli_flag;
    if (const char* e = std::getenv("STRATA_VRAM_POOL_PHYSICAL"); e && *e) v = on_word(e);
    if (const char* e = std::getenv("STRATA_VRAM_PHYSICAL"); e && *e) v = on_word(e);
    return v;
}

std::atomic<int>& vram_physical_owners() {
    static std::atomic<int> count{0};
    return count;
}

// pdl_scope() for a whole pass's recording: CUDA's and HIP's (verify_kernels.cu); the Metal build has no PDL launches
// and does not build that file, so there it is a flag nothing reads
bool& whole_pdl_scope() {
#if defined(STRATA_GPU_METAL)
    static thread_local bool off = false;
    return off;
#else
    return kernels::pdl_scope();
#endif
}

void drop_file_pages(const void* p, size_t n) {
#if defined(__APPLE__)
    constexpr uintptr_t kPage = 16384;
    const uintptr_t a = ((uintptr_t) p + kPage - 1) & ~(kPage - 1);
    const uintptr_t b = ((uintptr_t) p + n) & ~(kPage - 1);
    if (b > a) (void) msync((void*) a, b - a, MS_INVALIDATE);
#else
    (void) p;
    (void) n;
#endif
}

// A launch's tiles are as wide as the most rows one of its matrices has, up to 128, and every matrix in it
// computes whole tiles.  So a prompt batch's cached experts go by how many rows they have (moe_rows()): a launch
// for the experts of up to 32 rows, one for those of up to 128, and one for the experts with more.  Narrower
// widths saved less work than their launches cost.
constexpr int kTile[] = {32, 128};
constexpr int kClasses = (int) (sizeof(kTile) / sizeof(kTile[0])) + 1;
constexpr int kMaxStagedTiles = 8;   // the most size classes STRATA_POLY_STAGED_TILES makes of the staged experts

int tile_class(int rows) {
    int c = 0;
    while (c < kClasses - 1 && rows > kTile[c]) ++c;
    return c;
}

// A container's CPU quota is not in the affinity mask: a 25-CPU pod on a 208-thread host shows 208.
// `quota` is set when there is one.
int usable_cpus(bool* quota_set = nullptr) {
    long long n = (long long) std::thread::hardware_concurrency();
#ifdef __linux__
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) == 0) n = CPU_COUNT(&set);
    long long quota = -1, period = 0;
    if (FILE* f = std::fopen("/sys/fs/cgroup/cpu.max", "r")) {   // "max 100000" when there is no quota
        if (std::fscanf(f, "%lld %lld", &quota, &period) != 2) quota = -1;
        std::fclose(f);
    } else if (FILE* q = std::fopen("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "r")) {
        if (std::fscanf(q, "%lld", &quota) != 1) quota = -1;
        std::fclose(q);
        if (FILE* p = std::fopen("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "r")) {
            if (std::fscanf(p, "%lld", &period) != 1) period = 0;
            std::fclose(p);
        }
    }
    if (quota > 0 && period > 0) {
        n = std::min(n, std::max(1LL, quota / period));
        if (quota_set) *quota_set = true;
    }
#elif defined(_WIN32)
    (void) quota_set;
    const CpuTopologySummary topo = detect_win32_cpu_topology();
    if (topo.total_logical > 0) n = topo.total_logical;
#else
    (void) quota_set;
#endif
    return (int) std::max(n, 1LL);
}

#ifdef __linux__
size_t page_bytes();
void drop_pages(const uint8_t* p, size_t n);

std::string read_small_text_file(const char* path, size_t max_bytes = 65536) {
    std::string text;
    FILE* f = std::fopen(path, "r");
    if (!f) return text;
    char buf[1024];
    while (text.size() < max_bytes) {
        const size_t want = std::min(sizeof(buf), max_bytes - text.size());
        const size_t got = std::fread(buf, 1, want, f);
        if (got == 0) break;
        text.append(buf, got);
    }
    std::fclose(f);
    return text;
}

// Per-NUMA-node allowed CPUs (intersected with this process's affinity mask), indexed by node ID.
// Returns empty on single-node hosts (fewer than 2 node<N> directories under /sys/devices/system/node).
std::vector<std::vector<int>> read_linux_numa_allowed_cpus() {
    DIR* dir = opendir("/sys/devices/system/node");
    if (!dir) return {};
    std::vector<int> node_ids;
    while (const dirent* ent = readdir(dir)) {
        if (std::strncmp(ent->d_name, "node", 4) != 0) continue;
        const char* s = ent->d_name + 4;
        if (*s == '\0') continue;
        int id = 0;
        bool ok = true;
        for (const char* p = s; *p != '\0'; ++p) {
            if (!std::isdigit(static_cast<unsigned char>(*p))) {
                ok = false;
                break;
            }
            id = id * 10 + (*p - '0');
            if (id >= 4096) {
                ok = false;
                break;
            }
        }
        if (ok) node_ids.push_back(id);
    }
    closedir(dir);
    if (node_ids.size() < 2) return {};

    cpu_set_t may;
    if (sched_getaffinity(0, sizeof(may), &may) != 0) return {};

    const int max_id = *std::max_element(node_ids.begin(), node_ids.end());
    std::vector<std::vector<int>> out(static_cast<size_t>(max_id) + 1);
    for (int id : node_ids) {
        const std::string path = "/sys/devices/system/node/node" + std::to_string(id) + "/cpulist";
        const std::string text = read_small_text_file(path.c_str());
        if (text.empty()) continue;

        cpu_set_t node_set;
        CPU_ZERO(&node_set);
        for (int cpu : parse_linux_cpulist(text.c_str())) {
            if (cpu >= 0 && cpu < CPU_SETSIZE) CPU_SET(cpu, &node_set);
        }
        CPU_AND(&node_set, &node_set, &may);
        std::vector<int>& allowed = out[static_cast<size_t>(id)];
        allowed.clear();
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (CPU_ISSET(cpu, &node_set)) allowed.push_back(cpu);
        }
    }
    return out;
}

// Largest number of CPUs the process may run on within a single NUMA node, or 0 on a single-node host
// (or when the process's affinity mask is already restricted to at most one node).
int single_numa_node_cpus() {
    const std::vector<std::vector<int>> nodes = read_linux_numa_allowed_cpus();
    int active_nodes = 0;
    int max_node = 0;
    for (const auto& cpus : nodes) {
        if (cpus.empty()) continue;
        ++active_nodes;
        max_node = std::max(max_node, static_cast<int>(cpus.size()));
    }
    return active_nodes >= 2 ? max_node : 0;
}

std::vector<int> query_linux_gpu_numa_nodes(const std::vector<int>& devices) {
    std::vector<int> nodes;
#if defined(STRATA_USE_HIP) || (!defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL))
    nodes.reserve(devices.size());
    for (int d : devices) {
        int node = -1;
        char bus[64] = {};
#if defined(STRATA_USE_HIP)
        const bool ok = hipDeviceGetPCIBusId(bus, static_cast<int>(sizeof(bus)), d) == hipSuccess;
        if (!ok) (void) hipGetLastError();
#else
        const bool ok = cudaDeviceGetPCIBusId(bus, static_cast<int>(sizeof(bus)), d) == cudaSuccess;
        if (!ok) (void) cudaGetLastError();
#endif
        if (ok) {
            const std::string bdf = normalize_pci_sysfs_bdf(bus);
            if (!bdf.empty()) {
                const std::string path = "/sys/bus/pci/devices/" + bdf + "/numa_node";
                const std::string text = read_small_text_file(path.c_str(), 128);
                node = parse_linux_numa_node(text.c_str());
            }
        }
        nodes.push_back(node);
    }
#else
    (void) devices;
#endif
    return nodes;
}

std::vector<long long> sample_linux_numa_pages(const std::vector<std::pair<const uint8_t*, size_t>>& spans,
                                               const std::vector<std::string>& files) {
    // A page shows in numa_maps once it is mapped in this process's page tables.  Check residency with mincore()
    // first and only touch pages ALREADY in the OS page cache so a cold start does not fault pages onto an arbitrary
    // node and mis-report 100% locality there.
    size_t total = 0;
    for (const auto& s : spans) total += s.second;
    if (total == 0) return {};
    const size_t page = std::max<size_t>(page_bytes(), 4096);
    const size_t window = std::max<size_t>(0x10000, page);
    const size_t step = std::max<size_t>(total / 4096, page);

    struct Touched {
        uintptr_t lo;
        size_t len;
    };
    std::vector<Touched> touched;
    size_t total_samples = 0;
    size_t resident_samples = 0;
    volatile uint8_t seen = 0;
    for (const auto& s : spans) {
        const uintptr_t b = (uintptr_t) s.first;
        const uintptr_t e = b + s.second;
        for (size_t at = 0; at < s.second; at += step) {
            ++total_samples;
            const uintptr_t addr = b + at;
            const uintptr_t pg = addr & ~(uintptr_t) (page - 1);
            unsigned char vec = 0;
            if (mincore((void*) pg, page, &vec) != 0 || (vec & 1u) == 0) continue;
            ++resident_samples;
            seen = (uint8_t) (seen + s.first[at]);
            const uintptr_t lo = std::max(b, pg & ~(uintptr_t) (window - 1));
            const uintptr_t hi = std::min(e, lo + window);
            if (hi > lo) touched.push_back({lo, (size_t) (hi - lo)});
        }
    }
    (void) seen;

    const auto drop_touched = [&]() {
        for (const Touched& t : touched) {
            drop_pages((const uint8_t*) t.lo, t.len);
        }
    };

    // Cold start (< 16 or < 25% of sampled cold-expert pages resident): avoid letting a handful of GGUF header or
    // incidental pages dominate /proc/self/numa_maps; let decide_linux_numa_node() fall back to the GPU node.
    if (total_samples == 0 || resident_samples < 16 || resident_samples * 4 < total_samples) {
        drop_touched();
        return {};
    }

    std::vector<std::string> real;
    for (const std::string& f : files)
        if (char* r = realpath(f.c_str(), nullptr)) {
            real.emplace_back(r);
            std::free(r);
        }
    std::vector<long long> pages;   // per node, of the model's files
    if (FILE* f = std::fopen("/proc/self/numa_maps", "r")) {
        char* line = nullptr;
        size_t cap = 0;
        while (getline(&line, &cap, f) > 0) {
            const char* file = std::strstr(line, " file=");
            if (!file) continue;
            file += 6;
            const size_t len = std::strcspn(file, " \n");
            bool ours = false;
            for (const std::string& r : real) ours = ours || (r.size() == len && r.compare(0, len, file, len) == 0);
            for (const char* p = file + len; ours && (p = std::strstr(p, " N")) != nullptr; ++p) {
                int node = 0;
                long long n = 0;
                if (std::sscanf(p, " N%d=%lld", &node, &n) != 2 || node < 0 || node >= 4096) continue;
                if ((size_t) node >= pages.size()) pages.resize((size_t) node + 1, 0);
                pages[(size_t) node] += n;
            }
        }
        std::free(line);
        std::fclose(f);
    }
    // The touches mapped up to 64 KiB around each (the fault-around), which would stay resident with every expert
    // in VRAM.  Drop them again; the CPU's experts come back by map_pages().
    drop_touched();
    return pages;
}
#endif

// The CPU threads when --threads names none: 70% of the usable CPUs, so that the PC's other programs keep the
// rest.  With a thread for every CPU the CPU was 90 to 94% busy while an answer was written, on 16 cores of a
// Xeon beside a card held to 8 GB; 22 threads of 32 left it 66% busy, wrote as fast, and 19 to 23% faster
// beside another program's load on 8 CPUs, since a layer waits for its slowest thread and a thread that has to
// share its CPU is the slowest.  A container with a CPU quota keeps them all: that is a server with no desktop
// to leave CPU to, and GLM 5.3 Flash's CPU experts there take 15 ms a token with 18 threads where 12.8 with 24.
int default_threads(bool stay_near = true) {
    bool quota = false;
#ifdef _WIN32
    const CpuTopologySummary topo = detect_win32_cpu_topology();
    if (topo.total_logical > 0) return recommend_poly_threads(topo, false, 0);
#endif
    const int n = usable_cpus(&quota);
#ifdef __linux__
    const int node_cpus = stay_near ? single_numa_node_cpus() : 0;
#else
    const int node_cpus = 0;
#endif
    return recommend_linux_default_threads(n, quota, node_cpus, stay_near);
}

// On a machine with several NUMA nodes the file cache's pages are on the node whose CPU read them first, and the
// CPU reads the experts at the speed of memory: from the other node that is slower (29.4 against 22.5 ms of CPU
// experts a token on a two-socket Xeon).  When page-cache-backed CPU experts have >= 60% of their pages on one
// eligible node, keep this thread (and the threads it starts) on that node; otherwise (full-VRAM, self-allocated
// cold buffers, cold start, or split page cache) bind to the GPU's PCIe NUMA node when all participating GPUs share
// one eligible node allowed by Mems_allowed_list (STRATA_NUMA_CARD=0 disables the GPU-node bind).
LinuxNumaDecision stay_near(const std::vector<std::pair<const uint8_t*, size_t>>& spans,
                            const std::vector<std::string>& files,
                            const std::vector<int>& gpu_devices,
                            int threads,
                            bool prefer_gpu_node,
                            bool skip_page_sample) {
#ifdef __linux__
    LinuxNumaInput in{};
    in.stay_near = true;
    in.numa_card_off = is_numa_card_switch_off(std::getenv("STRATA_NUMA_CARD"));
    in.threads = threads;
    in.prefer_gpu_node = prefer_gpu_node;
    in.node_allowed_cpus = read_linux_numa_allowed_cpus();

    size_t active_nodes = 0;
    for (const auto& cpus : in.node_allowed_cpus) {
        if (!cpus.empty()) ++active_nodes;
    }
    if (in.node_allowed_cpus.size() < 2 || active_nodes < 2) return {};

    in.gpu_nodes = query_linux_gpu_numa_nodes(gpu_devices);
    {
        const std::string status = read_small_text_file("/proc/self/status", 65536);
        in.mems_known = parse_proc_status_mems_allowed(status.c_str(), in.mems_allowed);
    }

    bool need_page_sample = !skip_page_sample && !spans.empty();
    if (need_page_sample && in.prefer_gpu_node) {
        const LinuxNumaDecision pre = decide_linux_numa_node(in);
        if (pre.node >= 0 && pre.reason == LinuxNumaReason::kGpuNode) {
            need_page_sample = false;
        }
    }
    if (need_page_sample) {
        in.page_node_pages = sample_linux_numa_pages(spans, files);
    }

    const LinuxNumaDecision dec = decide_linux_numa_node(in);
    if (dec.node < 0) return dec;

    cpu_set_t set;
    CPU_ZERO(&set);
    for (int cpu : in.node_allowed_cpus[static_cast<size_t>(dec.node)]) {
        if (cpu >= 0 && cpu < CPU_SETSIZE) CPU_SET(cpu, &set);
    }
    if (CPU_COUNT(&set) < std::max(1, threads) || sched_setaffinity(0, sizeof(set), &set) != 0) {
        return {-1, LinuxNumaReason::kNone, dec.page_share};
    }
    return dec;
#else
    (void) spans;
    (void) files;
    (void) gpu_devices;
    (void) threads;
    (void) prefer_gpu_node;
    (void) skip_page_sample;
    return {};
#endif
}

#ifdef _WIN32
// The spans' bytes read through the file cache, 16 MiB a request, into a buffer that is thrown away.  A span that
// is not in the model's files (a draft's own file) or a read that fails is left to map_pages()'s faults.
void read_cached(const std::vector<std::pair<const uint8_t*, size_t>>& spans, const Shards& model,
                 const std::atomic<bool>& quit) {
    constexpr size_t kPiece = size_t(1) << 24;
    std::vector<HANDLE> files(model.paths().size(), INVALID_HANDLE_VALUE);
    std::vector<uint8_t> buf(kPiece);
    for (const auto& s : spans) {
        const auto [file, off] = model.place(s.first);
        if (file < 0) continue;
        HANDLE& h = files[(size_t) file];
        if (h == INVALID_HANDLE_VALUE)
            h = CreateFileA(model.paths()[(size_t) file].c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h == INVALID_HANDLE_VALUE) continue;
        for (size_t at = 0; at < s.second && !quit.load(std::memory_order_relaxed); at += kPiece) {
            OVERLAPPED o{};
            o.Offset = (DWORD) (off + at);
            o.OffsetHigh = (DWORD) ((off + at) >> 32);
            DWORD got = 0;
            if (!ReadFile(h, buf.data(), (DWORD) std::min(kPiece, s.second - at), &got, &o)) break;
        }
    }
    for (HANDLE h : files)
        if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
}
#endif

// A byte of every page of a span of the mapped files, read: its pages come into this process.
void touch_pages(const uint8_t* p, size_t n) {
    volatile uint8_t seen = 0;
    for (size_t at = 0; at < n; at += 4096) seen = (uint8_t) (seen + p[at]);
    if (n > 0) seen = (uint8_t) (seen + p[n - 1]);   // its last page, when it starts in one
}

// The mapped file's pages come into this process's page table as they are first read, a fault every few pages,
// and an expert read through those faults arrives at half the speed: 21.0 against 11.0 ms a token for GLM 5.3
// Flash's CPU experts on the two-socket Xeon, while every expert a token meets is new to the process.  So one
// thread reads a byte of every page of the CPU's experts, once, beside whatever the engine is doing: the 100 GiB of a
// model that the file cache holds take it 4 s.  What the cache does not hold is read from the disk here, not
// while a token waits.
//
// On Windows a fault reads only a few pages from the disk: 1.3 GB/s from a laptop's SSD, so the 10 GiB of experts
// the file cache did not hold took 10 s, and an answer asked meanwhile came at half speed.  The same bytes read
// through the file cache come at 3.2 GB/s (it reads ahead in large requests), and the mapping shares the cache's
// pages, so a second thread reads the spans from the file (read_cached()) while this one touches them: from an
// empty cache it runs ahead and the touches find the pages in memory.  When the cache holds them it only copies
// what it reads, beside the touches.  PrefetchVirtualMemory() returns at once and brings nothing in.
void map_pages(const std::vector<std::pair<const uint8_t*, size_t>>& spans, const Shards& model,
               const std::atomic<bool>& quit) {
#ifdef _WIN32
    std::jthread reader(read_cached, std::cref(spans), std::cref(model), std::cref(quit));
#else
    (void) model;
#endif
    constexpr size_t kLook = size_t(1) << 24;   // `quit` is looked at every 16 MiB
    for (const auto& s : spans)
        for (size_t at = 0; at < s.second; at += kLook) {
            if (quit.load(std::memory_order_relaxed)) return;
            touch_pages(s.first + at, std::min(kLook, s.second - at));
        }
}

// The whole pages of a span of the mapped files leave this process's memory, for what the card has a copy of and
// the CPU does not read.  The file cache keeps them (the standby list on Windows, the page cache on Linux): the
// machine counts them as available and takes them for whatever needs memory, and a read that comes after finds
// them there without the disk.  After a 32K prompt on the laptop the engine held all 15.9 GiB of Qwen3.6's file,
// 4.2 GiB of it dense weights and experts the card had; with those dropped, the 11.7 GiB of experts the CPU reads.
size_t page_bytes() {
    static const size_t page = [] {
#ifdef _WIN32
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        return (size_t) si.dwPageSize;
#else
        return (size_t) sysconf(_SC_PAGESIZE);
#endif
    }();
    return page;
}

void drop_pages(const uint8_t* p, size_t n) {
    const size_t page = page_bytes();
    const uintptr_t a = ((uintptr_t) p + page - 1) / page * page, b = ((uintptr_t) p + n) / page * page;
    if (!p || b <= a) return;
#ifdef _WIN32
    VirtualUnlock((void*) a, b - a);   // pages that are not locked leave the working set (and it returns FALSE)
#else
    madvise((void*) a, b - a, MADV_DONTNEED);   // a private mapping that is never written reads the file again
#endif
}

#ifndef _WIN32
// A file's handle whose reads skip the file cache: O_DIRECT (whole 4 KiB blocks into aligned memory), F_NOCACHE on
// macOS; -1 where neither is there.
int open_uncached(const char* path) {
#if defined(O_DIRECT)
    return ::open(path, O_RDONLY | O_CLOEXEC | O_DIRECT);
#elif defined(F_NOCACHE)
    const int fd = ::open(path, O_RDONLY | O_CLOEXEC);
    if (fd >= 0 && fcntl(fd, F_NOCACHE, 1) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
#else
    (void) path;
    return -1;
#endif
}

// n bytes at off of open_uncached()'s fd into dst: aligned interiors land directly into dst when dst and off share
// kBlock phase (Basalt a6cb577f, zero bounce memcpy); unaligned head/tail or phase-mismatched spans use a thread-local
// aligned bounce buffer.  macOS serves an F_NOCACHE read from the file cache unless in whole 16 KiB pages.
bool read_uncached(int fd, uint8_t* dst, uint64_t off, size_t n) {
    if (n == 0) return true;
#if defined(__APPLE__)
    constexpr size_t kBlock = 16384;
#else
    constexpr size_t kBlock = 4096;
#endif
    struct Buf {
        uint8_t* p = nullptr;
        size_t n = 0;
        ~Buf() { std::free(p); }
    };
    thread_local Buf b;
    const auto ensure_buf = [&](size_t span) -> bool {
        if (b.n >= span) return true;
        std::free(b.p);
        b.p = (uint8_t*) std::aligned_alloc(kBlock, span);
        b.n = b.p ? span : 0;
        return b.p != nullptr;
    };
    const auto pread_loop = [&](uint8_t* out, size_t len, size_t need, uint64_t pos) -> bool {
        size_t done = 0;
        while (done < need) {   // the file's last block may end short of len
            const ssize_t got = ::pread(fd, out + done, len - done, (off_t) (pos + done));
            if (got <= 0) return false;
            done += (size_t) got;
        }
        return true;
    };
    const size_t phase = (size_t) (off % kBlock);
    if (((uintptr_t) dst % kBlock) == phase) {
        size_t rem = n;
        uint64_t cur_off = off;
        uint8_t* cur_dst = dst;
        if (phase > 0) {
            if (!ensure_buf(kBlock)) return false;
            const size_t head = std::min(rem, kBlock - phase);
            if (!pread_loop(b.p, kBlock, phase + head, cur_off - phase)) return false;
            std::memcpy(cur_dst, b.p + phase, head);
            cur_off += head;
            cur_dst += head;
            rem -= head;
        }
        const size_t direct = (rem / kBlock) * kBlock;
        if (direct > 0) {
            if (!pread_loop(cur_dst, direct, direct, cur_off)) return false;
            cur_off += direct;
            cur_dst += direct;
            rem -= direct;
        }
        if (rem > 0) {
            if (!ensure_buf(kBlock)) return false;
            if (!pread_loop(b.p, kBlock, rem, cur_off)) return false;
            std::memcpy(cur_dst, b.p, rem);
        }
        return true;
    }
    const uint64_t lo = off / kBlock * kBlock, hi = (off + n + kBlock - 1) / kBlock * kBlock;
    const size_t span = (size_t) (hi - lo), need = (size_t) (off + n - lo);
    if (!ensure_buf(span)) return false;
    if (!pread_loop(b.p, span, need, lo)) return false;
    std::memcpy(dst, b.p + (off - lo), n);
    return true;
}
#endif

// Options::lock_experts: a span's pages locked into RAM, where the file cache cannot hand them to another program,
// reading in the ones it had already dropped; false when the system refuses (Linux past `ulimit -l`, Windows past
// the working-set minimum lock_outside() raised).  Unlocking takes the span's whole pages only: one it shares with
// a neighbour stays as the neighbour has it.
bool lock_pages(const uint8_t* p, size_t n, bool lock) {
    if (lock) {
#ifdef _WIN32
        return VirtualLock((void*) p, n) != 0;
#else
        return mlock(p, n) == 0;
#endif
    }
    const size_t page = page_bytes();
    const uintptr_t a = ((uintptr_t) p + page - 1) / page * page, b = ((uintptr_t) p + n) / page * page;
    if (b <= a) return true;
#ifdef _WIN32
    return VirtualUnlock((void*) a, b - a) != 0;
#else
    return munlock((void*) a, b - a) == 0;
#endif
}

// `ulimit -l` as the shell prints it (KiB) for the --lock-experts lines: "" where there is none, or no limit.
std::string memlock_kib() {
#ifdef _WIN32
    return {};
#else
    rlimit r{};
    if (getrlimit(RLIMIT_MEMLOCK, &r) != 0 || r.rlim_cur == RLIM_INFINITY) return {};
    return std::to_string((unsigned long long) (r.rlim_cur >> 10));
#endif
}

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
// The mirror's lock line: the NVIDIA driver pins past RLIMIT_MEMLOCK (under `ulimit -l 8192` it pinned 3.3 GiB of
// Qwen3.6's experts, driver 580 on Linux).
std::string memlock_note() {
    const std::string kib = memlock_kib();
    return kib.empty() ? std::string() : "; `ulimit -l` (" + kib + " here) does not limit it";
}

// Host memory for the pinned mirror, aligned to 2 MiB.  Not asked for in huge pages (MADV_HUGEPAGE): on
// lab-pro6000, whose memory others had fragmented, the kernel compacted memory for each fault, the mirror took
// minutes and an answer meanwhile came at 4 tokens/s.
uint8_t* host_alloc(size_t bytes) {
    constexpr size_t kAlign = size_t(2) << 20;
    const size_t n = (bytes + kAlign - 1) / kAlign * kAlign;
#ifdef _WIN32
    return (uint8_t*) _aligned_malloc(n, kAlign);
#else
    return (uint8_t*) std::aligned_alloc(kAlign, n);
#endif
}

void host_free(void* p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
#endif

void free_pieces(std::vector<MirrorPiece>& pieces) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    for (const MirrorPiece& p : pieces) {
        if (!p.base) continue;
        if (p.registered) {
            cudaHostUnregister(p.base);
            host_free(p.base);
        } else {
            cudaFreeHost(p.base);
        }
    }
#endif
    pieces.clear();
}

// cuBLAS's libraries: loaded at start, they stayed in the working set after that (135 MiB on the laptop, 68 MiB
// under Linux), though a request runs little of them.  Their pages leave it as drop_pages()'s do, and what a
// request runs comes back from the file cache.  Not the engine's own image: under Linux its code went to the disk
// with MADV_PAGEOUT and came back from it on the next request, 4 ms of a short prompt's 85.
void drop_images() {
#ifdef _WIN32
    const HANDLE self = GetCurrentProcess();
    HMODULE mods[1024];
    DWORD got = 0;
    if (!EnumProcessModules(self, mods, sizeof mods, &got)) return;
    for (DWORD i = 0; i < std::min<DWORD>(got / sizeof(HMODULE), 1024); ++i) {
        char name[MAX_PATH];
        if (!GetModuleBaseNameA(self, mods[i], name, sizeof name) || _strnicmp(name, "cublas", 6) != 0) continue;
        MODULEINFO mi{};
        if (!GetModuleInformation(self, mods[i], &mi, sizeof mi)) continue;
        const uint8_t* p = (const uint8_t*) mi.lpBaseOfDll;
        const uint8_t* end = p + mi.SizeOfImage;
        MEMORY_BASIC_INFORMATION r;
        while (p < end && VirtualQuery(p, &r, sizeof r) == sizeof r) {   // one call a region: they differ in rights
            if (r.State == MEM_COMMIT) VirtualUnlock(r.BaseAddress, r.RegionSize);
            p = (const uint8_t*) r.BaseAddress + r.RegionSize;
        }
    }
#else
    // Their code only: it is never written, so MADV_DONTNEED leaves it in the file cache.  Their other read-only
    // pages may be relocated private copies, which MADV_DONTNEED would throw away.
    FILE* f = std::fopen("/proc/self/maps", "r");
    if (!f) return;
    char line[4352];
    while (std::fgets(line, sizeof line, f)) {
        unsigned long a = 0, b = 0;
        char rights[8] = {};
        if (std::sscanf(line, "%lx-%lx %7s", &a, &b, rights) == 3 && std::strcmp(rights, "r-xp") == 0 &&
            std::strstr(line, "/libcublas"))
            madvise((void*) a, b - a, MADV_DONTNEED);
    }
    std::fclose(f);
#endif
}

// Experts [e0, e1) of L in the mapped file, to f(start, bytes): their gates and ups (one span where the file keeps
// an expert's two in one tensor), and their downs.
template <class F> void expert_bytes(const Layer& L, int e0, int e1, F&& f) {
    const size_t n = (size_t) (e1 - e0);
    f(L.exp_gate + (size_t) e0 * L.gu_stride, n * L.gu_stride);
    if (L.gu_stride == L.gu_bytes) f(L.exp_up + (size_t) e0 * L.u_stride, n * L.u_stride);
    f(L.exp_down + (size_t) e0 * L.d_bytes, n * L.d_bytes);
}

// expert_bytes() of each run of L's experts that take() takes, a run of neighbours in one call
template <class P, class F> void expert_runs(const Layer& L, int n_expert, P&& take, F&& f) {
    for (int e = 0; e < n_expert;) {
        if (!take(e)) {
            ++e;
            continue;
        }
        int g = e + 1;
        while (g < n_expert && take(g)) ++g;
        expert_bytes(L, e, g, f);
        e = g;
    }
}

// Lines of "layer expert count".  A missing file is not an error: the first run writes it.
void read_profile(const std::string& path, int n_layer, int n_expert, std::vector<int64_t>& out) {
    FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return;
    out.assign((size_t) n_layer * n_expert, 0);
    int il = 0, e = 0;
    long long n = 0;
    while (std::fscanf(f, "%d %d %lld", &il, &e, &n) == 3)
        if (il >= 0 && il < n_layer && e >= 0 && e < n_expert && n > 0) out[(size_t) il * n_expert + e] = n;
    std::fclose(f);
}

// Locate a bundled built-in profile next to the executable or within standard PolyStrata data/profile directories.
std::string find_builtin_profile(const char* filename) {
    namespace fs = std::filesystem;
    std::vector<fs::path> dirs;
    std::error_code ec;
#ifdef _WIN32
    char buf[MAX_PATH * 4] = {};
    const DWORD len = GetModuleFileNameA(nullptr, buf, (DWORD) sizeof(buf) - 1);
    if (len > 0 && len < sizeof(buf) - 1) {
        fs::path exe_dir = fs::path(buf).parent_path();
        dirs.push_back(exe_dir);
        dirs.push_back(exe_dir / "profiles");
        dirs.push_back(exe_dir / "data" / "profiles");
        dirs.push_back(exe_dir / ".." / "data" / "profiles");
        dirs.push_back(exe_dir / ".." / "terminal" / "data" / "profiles");
        dirs.push_back(exe_dir / ".." / ".." / "terminal" / "data" / "profiles");
        dirs.push_back(exe_dir / ".." / ".." / ".." / "terminal" / "data" / "profiles");
    }
#elif defined(__linux__)
    char buf[4096] = {};
    const ssize_t len = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (len > 0) {
        buf[len] = '\0';
        fs::path exe_dir = fs::path(buf).parent_path();
        dirs.push_back(exe_dir);
        dirs.push_back(exe_dir / "profiles");
        dirs.push_back(exe_dir / "data" / "profiles");
        dirs.push_back(exe_dir / ".." / "data" / "profiles");
        dirs.push_back(exe_dir / ".." / "terminal" / "data" / "profiles");
        dirs.push_back(exe_dir / ".." / ".." / "terminal" / "data" / "profiles");
        dirs.push_back(exe_dir / ".." / ".." / ".." / "terminal" / "data" / "profiles");
    }
#elif defined(__APPLE__)
    char buf[4096] = {};
    uint32_t sz = (uint32_t) sizeof(buf);
    if (_NSGetExecutablePath(buf, &sz) == 0) {
        fs::path exe_dir = fs::path(buf).parent_path();
        dirs.push_back(exe_dir);
        dirs.push_back(exe_dir / "profiles");
        dirs.push_back(exe_dir / "data" / "profiles");
        dirs.push_back(exe_dir / ".." / "data" / "profiles");
        dirs.push_back(exe_dir / ".." / "terminal" / "data" / "profiles");
        dirs.push_back(exe_dir / ".." / ".." / "terminal" / "data" / "profiles");
        dirs.push_back(exe_dir / ".." / ".." / ".." / "terminal" / "data" / "profiles");
    }
#endif
    const fs::path cwd = fs::current_path(ec);
    if (!ec) {
        dirs.push_back(cwd / "profiles");
        dirs.push_back(cwd / "data" / "profiles");
        dirs.push_back(cwd / "terminal" / "data" / "profiles");
    }
    for (const fs::path& d : dirs) {
        const fs::path p = d / filename;
        if (fs::is_regular_file(p, ec) && !ec) return p.string();
        ec.clear();
    }
    return {};
}

void cu_ck(CUresult r, const char* what) {
    if (r == CUDA_SUCCESS) return;
    const char* s = nullptr;
    cuGetErrorString(r, &s);
    const std::string msg = std::string(what) + ": " + (s ? s : "a CUDA driver error");
    if (is_fatal_gpu_error_text(s)) throw FatalGpuError(msg);
    throw std::runtime_error(msg);
}

size_t up_to(size_t n, size_t grain) { return (n + grain - 1) / grain * grain; }

// The largest of n values, as eight maxima side by side: one best-so-far is a chain every compare waits on, and
// a vocabulary is 150,000 values.
constexpr int kLanes = 8;
float largest(const float* x, int n) {
    float mx[kLanes];
    std::fill(mx, mx + kLanes, -INFINITY);
    int i = 0;
    for (; i + kLanes <= n; i += kLanes)
        for (int j = 0; j < kLanes; ++j) mx[j] = std::max(mx[j], x[i + j]);
    float best = -INFINITY;
    for (int j = 0; j < kLanes; ++j) best = std::max(best, mx[j]);
    for (; i < n; ++i) best = std::max(best, x[i]);
    return best;
}

// The CUDA calls of a card's engine go to its card: a split's engines share the caller's thread (but in read()),
// and the card is the thread's.  Back to the caller's card at the end.  One engine alone changes nothing.
class OnCard {
public:
    OnCard(int device, bool split) : split_(split) {
        if (!split_) return;
        cudaGetDevice(&was_);
        cudaSetDevice(device);   // a failure shows in the calls that follow
    }
    ~OnCard() {
        if (split_) cudaSetDevice(was_);
    }
    OnCard(const OnCard&) = delete;
    OnCard& operator=(const OnCard&) = delete;

private:
    bool split_;
    int was_ = 0;
};

// Work on a thread of its own, whose exception wait() throws.  Going out of scope it waits and drops the exception.
class Behind {
public:
    Behind() = default;
    Behind(const Behind&) = delete;
    Behind& operator=(const Behind&) = delete;
    ~Behind() {
        if (th_.joinable()) th_.join();
    }
    void go(std::function<void()> work) {
        th_ = std::thread([this, work = std::move(work)] {
            try {
                work();
            } catch (...) {
                err_ = std::current_exception();
            }
        });
    }
    void wait() {
        if (th_.joinable()) th_.join();
        if (err_) std::rethrow_exception(std::exchange(err_, nullptr));
    }

private:
    std::thread th_;
    std::exception_ptr err_;
};

// The devices this process uses, in order; empty where every device is used as it is (CUDA, Metal).  On HIP an
// integrated device (a Ryzen iGPU that some setups list as device 0) is left out when a discrete one exists, unless HIP_VISIBLE_DEVICES
// or ROCR_VISIBLE_DEVICES chooses (device_pick.hpp).  Prints one line, once, saying which and why.
const std::vector<int>& device_ids() {
    static const std::vector<int> ids = [] {
#if defined(STRATA_USE_HIP)
        int n = 0;
        ck(cudaGetDeviceCount(&n), "cudaGetDeviceCount");
        std::vector<device_pick::Dev> devs((size_t) std::max(n, 0));
        for (int i = 0; i < n; ++i) {
            cudaDeviceProp p{};
            if (cudaGetDeviceProperties(&p, i) != cudaSuccess) {
                (void) cudaGetLastError();
                continue;
            }
            devs[(size_t) i].arch = p.gcnArchName;
            devs[(size_t) i].integrated = p.integrated != 0;
        }
        const device_pick::Pick pk = device_pick::pick(devs, device_pick::env_selects_devices());
        if (n > 0) {
            std::string list;
            for (int i : pk.ids) list += (list.empty() ? "" : ",") + std::to_string(i);
            std::fprintf(stderr, "strata-poly: GPU device %s of %d: %s\n", list.c_str(), n, pk.why.c_str());
        }
        return pk.ids;
#else
        return std::vector<int>();
#endif
    }();
    return ids;
}

// The device for the i-th part of a split over `devices` devices, in turn.
int device_at(int i, int devices) {
    const std::vector<int>& ids = device_ids();
    return ids.empty() ? i % devices : ids[(size_t) (i % devices)];
}

// A card's memory bandwidth in GB/s for split_plan.hpp, from its peak memory clock and bus width; 0 where it is not
// known (Metal; HIP, whose clocks are not read this way yet).  STRATA_POLY_CARD_GBS=a,b,... gives each card's.
double card_gbs(int d) {
    if (const char* v = std::getenv("STRATA_POLY_CARD_GBS"); v && *v) {
        const char* at = v;
        for (int k = 0; k < d && at; ++k) at = std::strchr(at, ',') ? std::strchr(at, ',') + 1 : nullptr;
        return at ? std::max(0.0, std::atof(at)) : 0.0;
    }
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP)
    return 0;
#else
    int khz = 0, bits = 0;
    if (cudaDeviceGetAttribute(&khz, cudaDevAttrMemoryClockRate, d) != cudaSuccess ||
        cudaDeviceGetAttribute(&bits, cudaDevAttrGlobalMemoryBusWidth, d) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return 2.0 * khz * 1e3 * (bits / 8.0) / 1e9;   // double data rate
#endif
}

// The first layer of each card's share of n_layer layers, for Options::layer_split on `cards` cards; empty: no
// split.  "auto" shares the layers' bytes out by each card's free VRAM, less what every card's engine takes beside
// its layers and, on the last card, the output and the draft block.  Then every card caches about the same share
// of its layers' experts, which is where a byte of VRAM on one is worth as much as on another.  No card starts
// inside [keep_lo, keep_hi) but at keep_lo: those layers run on one card (Inkling 2's loop); "auto" takes the
// nearer of keep_lo and keep_hi by the layers' bytes.  With such a range run `loop_runs` times a token on two cards
// of different speeds, "auto" may take another start and swap the cards (*swap: the second device takes the first
// layers) where split_plan.hpp estimates that clearly faster: the loop on the faster card.
std::vector<int> layer_starts(const std::string& split, const Shards& file, int n_layer, int cards, int keep_lo = 0,
                              int keep_hi = 0, int loop_runs = 1, bool* swap = nullptr) {
    if (split.empty() || cards < 2) return {};
    const auto inside = [&](int il) { return il > keep_lo && il < keep_hi; };
    std::vector<int> starts{0};
    if (split != "auto") {
        for (size_t at = 0; at < split.size();) {
            const size_t comma = std::min(split.find(',', at), split.size());
            const std::string s = split.substr(at, comma - at);
            char* end = nullptr;
            const long v = std::strtol(s.c_str(), &end, 10);
            // the last card keeps two layers at least: Gemma 4's draft model reads the last two layers' caches
            if (s.empty() || *end || v <= starts.back() || v > n_layer - 2)
                throw std::runtime_error("--layer-split " + split + ": the first layer of each later card, rising, "
                                         "between 1 and " + std::to_string(n_layer - 2) + " (\"auto\" shares them "
                                         "out by each card's free VRAM)");
            if (inside((int) v))
                throw std::runtime_error("--layer-split " + split + ": layers " + std::to_string(keep_lo) + " to " +
                                         std::to_string(keep_hi - 1) + " run on one card, so a card starts at layer " +
                                         std::to_string(keep_lo) + " or " + std::to_string(keep_hi) +
                                         ", or outside them");
            starts.push_back((int) v);
            at = comma + 1;
        }
        if ((int) starts.size() > cards)
            throw std::runtime_error("--layer-split " + split + " is for " + std::to_string(starts.size()) +
                                     " cards; this process sees " + std::to_string(cards));
        return starts;
    }
    if (n_layer < 2 * cards) throw std::runtime_error("the model has too few layers to split them on " + std::to_string(cards) + " cards");
    std::vector<double> before((size_t) n_layer + 1, 0.0);   // the bytes of the layers before each one
    std::vector<SplitLayer> layers((size_t) n_layer);         // split_plan.hpp's
    double head = 0;
    file.each([&](const TensorInfo& t) {
        int il = -1;
        if (std::sscanf(t.name.c_str(), "blk.%d.", &il) == 1 && il >= 0 && il < n_layer) {
            before[(size_t) il + 1] += (double) file.payload(t);
            (t.name.find("_exps.") != std::string::npos ? layers[(size_t) il].experts : layers[(size_t) il].dense) +=
                (double) file.payload(t);
        }
        else if (il >= n_layer || t.name == "output.weight")   // the draft block, the output
            head += (double) file.payload(t);
    });
    if (!file.find("output.weight") && file.find("token_embd.weight"))   // the output is the token table
        head += (double) file.payload(*file.find("token_embd.weight"));
    for (int il = 0; il < n_layer; ++il) before[(size_t) il + 1] += before[(size_t) il];
    constexpr double kBeside = 1.5 * double(1ull << 30);   // scratch, the staging buffer and the reserve, about
    std::vector<double> room((size_t) cards);
    SplitCard two[2];
    double all_room = 0;
    const std::vector<int>& dev_ids = device_ids();
    int devices = (int) dev_ids.size();
    if (dev_ids.empty()) ck(cudaGetDeviceCount(&devices), "cudaGetDeviceCount");
    for (int d = 0; d < cards; ++d) {   // (STRATA_POLY_CARDS: parts on the devices there are, in turn)
        size_t free_b = 0, total_b = 0;
        ck(cudaSetDevice(device_at(d, devices)), "cudaSetDevice");
        ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        free_b = sizing_free_bytes(free_b);   // --vram-physical: the card's own free VRAM (NVML)
        room[(size_t) d] = std::max((double) free_b - kBeside - (d == cards - 1 ? head : 0.0), double(1ull << 28));
        all_room += room[(size_t) d];
        if (d < 2) two[d] = SplitCard{std::max((double) free_b - kBeside, 0.0), card_gbs(d)};
    }
    double share = 0;
    for (int d = 1; d < cards; ++d) {
        share += room[(size_t) d - 1] / all_room;
        int il = starts.back() + 1;   // card d starts where the layers before it pass the cards before it's share
        const int most = n_layer - 2 * (cards - d);
        while (il < most && before[(size_t) il] < share * before[(size_t) n_layer]) ++il;
        if (inside(il)) {
            const double want = share * before[(size_t) n_layer];
            const bool lo_ok = keep_lo > starts.back(), hi_ok = keep_hi <= most;
            if (!lo_ok && !hi_ok)
                throw std::runtime_error("layers " + std::to_string(keep_lo) + " to " + std::to_string(keep_hi - 1) +
                                         " run on one card: there is no place for card " + std::to_string(d) +
                                         " to start");
            il = !hi_ok || (lo_ok && want - before[(size_t) keep_lo] <= before[(size_t) keep_hi] - want) ? keep_lo
                                                                                                          : keep_hi;
        }
        starts.push_back(il);
    }
    if (swap && cards == 2 && keep_hi > keep_lo && loop_runs > 1) {   // Inkling 2's loop on the faster card
        for (int il = keep_lo; il < keep_hi; ++il) layers[(size_t) il].runs = loop_runs;
        const std::string arch = file.get("general.architecture") ? file.get("general.architecture")->s : "";
        const MetaValue* used = file.get(arch + ".expert_used_count");
        const MetaValue* all = file.get(arch + ".expert_count");
        const double reads = used && all && all->u > 0 ? double(used->u) / double(all->u) : 1.0 / 16;
        const SplitPlan plan = loop_split(layers, head, two, keep_lo, keep_hi, starts[1], reads);
        if (plan.cut != starts[1] || plan.swap) {
            const bool first = plan.cut >= keep_hi;   // the first part has the loop
            std::fprintf(stderr,
                         "strata-poly: layer split auto: the loop (layers %d to %d, %d runs a token) on the faster "
                         "card, device %d (%.0f GB/s, the other %.0f): the second part from layer %d%s, %.1f ms a "
                         "token estimated where %d in the devices' order is %.1f\n",
                         keep_lo, keep_hi - 1, loop_runs, first != plan.swap ? 0 : 1, two[first != plan.swap ? 0 : 1].gbs,
                         two[first != plan.swap ? 1 : 0].gbs, plan.cut, plan.swap ? ", the devices swapped" : "",
                         plan.ms, starts[1], split_ms(layers, head, two, starts[1], false, reads));
        }
        starts[1] = plan.cut;
        *swap = plan.swap;
    }
    return starts;
}

// The reserve when none is asked for: a thirty-second of the card, 256 to 768 MiB.  When the machine's RAM is
// tight for the model, a sixteenth, 512 to 1,024: on an 8 GB laptop with 32 GB, Ornith's APEX-I-Quality (23 GB)
// read a 24,000-token prompt at 1,392 and 1,138 tokens/s with 256 MiB kept free and at 1,532 and 1,451 with 512,
// in turns with the build that kept 512 (1,496 and 1,311); the smaller files read as fast either way.  Under
// Windows what the card is short of moves to the system's RAM, which the file then has less of.
int default_reserve_mib(size_t total_b, bool ram_tight) {
    if (ram_tight) return (int) std::clamp<size_t>(total_b >> 24, 512, 1024);
    return (int) std::clamp<size_t>(total_b >> 25, 256, 768);
}

#ifdef __linux__
// A cgroup's memory limit is not in /proc/meminfo: a container, or a systemd scope, with one shows the host's RAM.
// The room under the tightest limit on the way to the root: each limit less what its group holds that the kernel
// cannot drop (its file pages it can).  SIZE_MAX when no group has a limit.
size_t cgroup_room() {
    std::string path;
    if (FILE* f = std::fopen("/proc/self/cgroup", "r")) {
        char line[512];
        while (std::fgets(line, sizeof(line), f))
            if (std::strncmp(line, "0::", 3) == 0) {
                path = line + 3;
                break;
            }
        std::fclose(f);
    }
    while (!path.empty() && path.back() == '\n') path.pop_back();
    if (path.empty() || path[0] != '/') return SIZE_MAX;   // cgroup v1 only
    size_t room = SIZE_MAX;
    for (;;) {
        const std::string dir = "/sys/fs/cgroup" + (path == "/" ? std::string() : path);
        unsigned long long max = 0, cur = 0, file = 0;
        bool limited = false;   // "max" when there is no limit
        if (FILE* f = std::fopen((dir + "/memory.max").c_str(), "r")) {
            limited = std::fscanf(f, "%llu", &max) == 1;
            std::fclose(f);
        }
        if (limited) {
            if (FILE* f = std::fopen((dir + "/memory.current").c_str(), "r")) {
                if (std::fscanf(f, "%llu", &cur) != 1) cur = 0;
                std::fclose(f);
            }
            if (FILE* f = std::fopen((dir + "/memory.stat").c_str(), "r")) {
                char key[64];
                unsigned long long v = 0;
                while (std::fscanf(f, "%63s %llu", key, &v) == 2)
                    if (std::strcmp(key, "file") == 0) {
                        file = v;
                        break;
                    }
                std::fclose(f);
            }
            const unsigned long long held = cur > file ? cur - file : 0;
            room = std::min(room, max > held ? (size_t) (max - held) : 0);
        }
        if (path == "/") break;
        const size_t cut = path.find_last_of('/');
        path = cut == 0 ? "/" : path.substr(0, cut);
    }
    return room;
}
#endif

// The RAM the machine has free for the model's file, or 0 when it cannot tell: under a cgroup's limit, what that
// leaves if it is less, and then *own is true.
size_t ram_available(bool* own = nullptr) {
    if (own) *own = false;
#if defined(STRATA_GPU_METAL)
    return strata::core::available_host_bytes().value_or(0);
#elif defined(_WIN32)
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    return GlobalMemoryStatusEx(&st) ? (size_t) st.ullAvailPhys : 0;
#else
    size_t kb = 0;
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[128];
        while (std::fgets(line, sizeof(line), f))
            if (std::sscanf(line, "MemAvailable: %zu kB", &kb) == 1) break;
        std::fclose(f);
    }
#ifdef __linux__
    const size_t group = cgroup_room();
    if (own) *own = group < (kb << 10);
    return std::min(kb << 10, group);
#else
    return kb << 10;
#endif
#endif
}

}  // namespace

// One expert on its way into the cache.  The engine's thread asks, the follower copies and sends, and the engine's
// thread gives it the slot once the upload has arrived.
struct Engine::Swap {
    enum { kFree, kAsked, kSent };
    std::atomic<int> at{kFree};
    int il = 0, e = 0;
    uint8_t* slot = nullptr;       // where it goes in VRAM: the slot of the expert it replaces
    bool adds = false;             // the slot was empty (grow_cache()): the cache holds one more
    cudaEvent_t done = nullptr;    // marks its upload
    int32_t from = -1;             // the pool_ slot it is copied from, held (pool_pin_) until it has arrived
    bool mapped = true;            // else read from the files
    int64_t takes = -1;            // the expert (layer * n_expert + expert) given its place in kept_, or -1
    int64_t gets = -1;             // the expert given `from` once it has arrived, or -1
    const uint8_t* mirror = nullptr;   // its slot in the mirror, uploaded from there; given back once it has arrived
    uint8_t* spare = nullptr;      // a spare mirror slot the expert it replaces is copied back into, or null
    int64_t out = -1;              // that expert (layer * n_expert + expert)
    cudaEvent_t freed = nullptr;   // card_far_: the expert it replaces is in its spare already, copied on st_
    bool wait_freed = false;
};

struct Engine::AsyncRank {
    struct PickEntry {
        int il = -1, e = 0;
        float recent = 0.f;
        int64_t prior = 0;
    };
    struct Scratch {
        std::vector<std::vector<PickEntry>> cand;
        std::vector<std::vector<PickEntry>> vict;
        std::vector<std::vector<PickEntry>> once;
        std::vector<size_t> trade_at;
        std::vector<size_t> once_at;
        std::vector<size_t> vict_at;
    };

    std::mutex mu;
    std::condition_variable cv;
    std::condition_variable done_cv;
    std::thread worker;
    bool quit = false;
    uint64_t req_seq = 0;
    uint64_t done_seq = 0;
    int req_written = 0;
    int req_n_free = 0;
    int req_n_trade = 0;
    std::vector<float> req_recent;
    std::vector<uint8_t> req_resident;
    std::vector<uint8_t> req_coming;
    std::vector<int> req_trade;
    std::vector<SwapPair> result;
    Scratch worker_scratch;
    Scratch main_scratch;
    std::vector<uint8_t> main_resident;
    std::vector<SwapPair> main_pairs;
};

namespace {

struct StepWayEntry {
    struct Arm {
        double ms = 0.0;
        int n = 0;
    };
    Arm way[2][4] = {};   // [0=whole, 1=halves][R in 0..3]
    int calls[4] = {};
    int backoff[4] = {};
    bool last_choice[4] = {};
};

std::mutex g_step_way_mu;
std::unordered_map<const Engine*, StepWayEntry> g_step_ways;

void step_way_forget(const Engine* e) {
    std::lock_guard<std::mutex> lk(g_step_way_mu);
    g_step_ways.erase(e);
}

bool step_way_pick(const Engine* e, int r, bool frozen) {
    if (r < 2 || r > 3) return false;
    std::lock_guard<std::mutex> lk(g_step_way_mu);
    StepWayEntry& st = g_step_ways[e];
    if (frozen && (st.way[0][r].n > 0 || st.way[1][r].n > 0)) return st.last_choice[r];
    constexpr int kFirst = 4, kAgain = 16, kAgainMost = 256;
    const auto& whole = st.way[0][r];
    const auto& split = st.way[1][r];
    bool halves = false;
    if (split.n < kFirst || whole.n < kFirst) {
        halves = split.n < whole.n;
    } else {
        halves = split.ms < whole.ms;
        if (++st.calls[r] >= std::min(kAgain << st.backoff[r], kAgainMost)) {
            st.calls[r] = 0;
            if ((kAgain << st.backoff[r]) < kAgainMost) ++st.backoff[r];
            halves = !halves;
        }
    }
    st.last_choice[r] = halves;
    return halves;
}

void step_way_took(const Engine* e, int r, bool halves, double ms) {
    if (r < 2 || r > 3) return;
    constexpr int kFirst = 4;
    constexpr double kWeight = 0.125, kBehind = 0.5;
    std::lock_guard<std::mutex> lk(g_step_way_mu);
    StepWayEntry& st = g_step_ways[e];
    auto& w = st.way[halves ? 1 : 0][r];
    const auto& other = st.way[halves ? 0 : 1][r];
    const bool behind = other.n >= kFirst && w.ms > other.ms;
    w.ms = w.n < kFirst ? (w.ms * w.n + ms) / (w.n + 1) : w.ms + (behind ? kBehind : kWeight) * (ms - w.ms);
    ++w.n;
    if (behind && w.ms < other.ms) st.calls[r] = st.backoff[r] = 0;
    st.last_choice[r] =
        (st.way[1][r].n >= kFirst && st.way[0][r].n >= kFirst) ? (st.way[1][r].ms < st.way[0][r].ms) : halves;
}

}  // namespace

Engine::Engine() = default;

Engine::~Engine() {
    step_way_forget(this);
    if (graph_stats_ && (pass_hits_ > 0 || pass_captures_ > 0)) {
        std::fprintf(stderr,
                     "strata-poly: pass-graph stats: cap=%zu hits=%lld captures=%lld (%.2f ms) "
                     "evictions=%lld (%.2f ms) live=%zu\n",
                     pass_graph_cap_, (long long) pass_hits_, (long long) pass_captures_, pass_capture_ms_,
                     (long long) pass_evictions_, pass_evict_ms_, passes_.size());
    }
    next_.reset();
    OnCard here(device_, split_);
    map_quit_.store(true);
    if (mapper_.joinable()) mapper_.join();
    {
        std::lock_guard<std::mutex> l(pool_m_);
        pool_quit_ = true;
    }
    pool_cv_.notify_all();
    for (std::thread& t : pool_threads_) t.join();
    stop_async_ranker();
    if (follower_.joinable()) {
        {
            std::lock_guard<std::mutex> l(swap_m_);
            swap_quit_ = true;
        }
        swap_cv_.notify_all();
        follower_.join();
    }
    if (lock_thread_.joinable()) {
        {
            std::lock_guard<std::mutex> l(lock_m_);
            lock_quit_ = true;
        }
        lock_cv_.notify_all();
        lock_thread_.join();
    }
    try {
        finish_async_loan_return(true);
    } catch (...) {
    }
    // #419: if a doorbell ring is still queued on st_ (e.g. after an early error/throw), abort it before
    // synchronizing any streams so teardown never deadlocks or aborts the GPU/rocBLAS context.
    if (bell_pending_) bell_unwind();
    if (swap_st_) cudaStreamSynchronize(cs(swap_st_));
    if (up_) cudaStreamSynchronize(cs(up_));
    if (rs_) cudaStreamSynchronize(cs(rs_));
    if (st_) cudaStreamSynchronize(cs(st_));
    drop_next_gather();
    defer_aside_.reset();
    aside_.reset();
    workers_.reset();
    mmq_.reset();
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    dense_tc_.reset();
#endif
#if defined(STRATA_GPU_METAL)
    // Metal recordings retain their resources. Retire them before releasing the allocation owners.
    for (void* g : graphs_) cudaGraphExecDestroy((cudaGraphExec_t) g);
    graphs_.clear();
#endif
    free_pieces(mirror_blocks_);
    free_pieces(lock_blocks_);
    for (const auto& r : pinned_host_ranges_)
        strata::platform::unlock_resident(r.first, r.second);
    pinned_host_ranges_.clear();
    for (void* e : gather_ev_)
        if (e) cudaEventDestroy((cudaEvent_t) e);
    for (void* p : dev_allocs_) cudaFree(p);
    for (Kv& k : kv_) vmm_free(k);
    for (Seq& q : seqs_) {
        for (Kv& k : q.kv) vmm_free(k);
        // The fp16 twins of the int8 caches (Gemma 4's --kv int8) are the sequences'.
        if (q.twin_k.base) vmm_free(q.twin_k);
        if (q.twin_v.base) vmm_free(q.twin_v);
    }
    vmm_free(arena_);
    vmm_free(stage_map_);
    vmm_free(carry_map_);
    vmm_free(prompt_map_);
    vmm_free(work_map_);
    for (unsigned long long h : vpool_) cuMemRelease(h);   // the pool goes back to the card with the engine
    vpool_.clear();
    free_h_res();
    free_next_pin();
    if (vram_physical_owned_) {
        vram_physical_owned_ = false;
        if (vram_physical_owners().fetch_sub(1, std::memory_order_relaxed) == 1)
            vram_physical_reader().store(nullptr, std::memory_order_relaxed);
    }
    for (void* p : host_allocs_) cudaFreeHost(p);
    for (void* e : {ev_stage_[0], ev_stage_[1], ev_ahead_, ev_free_, ev_slot_free_[0], ev_slot_free_[1], ev_slot_ready_[0],
                    ev_slot_ready_[1], ev_in_[0], ev_in_[1], ev_out_[0], ev_out_[1], ev_hr_, ev_saved_, ev_bell_})
        if (e) cudaEventDestroy((cudaEvent_t) e);
    for (void*& e : next_ev_) {
        if (e) cudaEventDestroy((cudaEvent_t) e);
        e = nullptr;
    }
    for (void* e : swap_pin_ev_)
        if (e) cudaEventDestroy((cudaEvent_t) e);
    for (void* e : loan_ret_.events)
        if (e) cudaEventDestroy((cudaEvent_t) e);
    loan_ret_.events.clear();
    for (void*& e : loan_pin_ev_) {
        if (e) cudaEventDestroy((cudaEvent_t) e);
        e = nullptr;
    }
    for (void* e : ev_row_)
        if (e) cudaEventDestroy((cudaEvent_t) e);
    for (const Ahead& g : ahead_) {
        for (void* e : {g.up, g.read})
            if (e) cudaEventDestroy((cudaEvent_t) e);
        for (void* e : g.arrived)
            if (e) cudaEventDestroy((cudaEvent_t) e);
    }
    for (int j = 0; j < n_swap_; ++j)
        for (cudaEvent_t e : {swap_[(size_t) j].done, swap_[(size_t) j].freed})
            if (e) cudaEventDestroy(e);
    for (void* g : graphs_) cudaGraphExecDestroy((cudaGraphExec_t) g);
    blas_destroy(blas_);
    if (swap_st_) cudaStreamDestroy(cs(swap_st_));
    if (up_) cudaStreamDestroy(cs(up_));
    if (rs_) cudaStreamDestroy(cs(rs_));
    if (st_) cudaStreamDestroy(cs(st_));
}

void* Engine::dmalloc(size_t bytes, const char* what) {
    void* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, std::max<size_t>(bytes, 256));
    if (e != cudaSuccess) {
        cudaGetLastError();   // as ck() does
        throw std::runtime_error("no VRAM for " + std::string(what) + " (" + std::to_string(bytes >> 20) +
                                 " MiB): " + cudaGetErrorString(e));
    }
    dev_allocs_.push_back(p);
    return p;
}

void* Engine::hmalloc(size_t bytes, const char* what, [[maybe_unused]] bool live) {
    void* p = nullptr;
    const std::string why = std::string(what) + " (" + std::to_string(bytes) + " bytes)";
    // A container at its memory limit refused pinned memory with "invalid argument" five times in five minutes
    // while a download filled its page cache; a moment later the kernel has reclaimed some.
    cudaError_t e = cudaSuccess;
    for (int tries = 0; tries < 4; ++tries) {
#if defined(STRATA_USE_HIP)
        // hipHostMalloc's default memory is not coherent (HIP_HOST_COHERENT=0): a kernel may read it from a cache
        // and see the host's writes only at its next launch; portable lets --expert-gpu access the bell too
        if (live)
            e = hipHostMalloc(&p, std::max<size_t>(bytes, 256),
                              hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent);
        else
            e = cudaMallocHost(&p, std::max<size_t>(bytes, 256));
#elif !defined(STRATA_GPU_METAL)
        if (live)
            e = cudaHostAlloc(&p, std::max<size_t>(bytes, 256), cudaHostAllocPortable | cudaHostAllocMapped);
        else
            e = cudaMallocHost(&p, std::max<size_t>(bytes, 256));
#else
        e = cudaMallocHost(&p, std::max<size_t>(bytes, 256));
#endif
        if (e == cudaSuccess) break;
        cudaGetLastError();
        std::fprintf(stderr, "strata-poly: %s: %s, trying again\n", why.c_str(), cudaGetErrorString(e));
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
    }
    ck(e, why.c_str());
    host_allocs_.push_back(p);
    return p;
}

// What hmalloc() gave, given back.  Null is nothing.
void Engine::hfree(void* p) {
    if (!p) return;
    host_allocs_.erase(std::find(host_allocs_.begin(), host_allocs_.end(), p));
    ck(cudaFreeHost(p), "freeing pinned memory");
}

void Engine::free_h_res() noexcept {
    h_res_buf_.release(
        [](void* p) {
            if (cudaFreeHost(p) != cudaSuccess) cudaGetLastError();
        },
        [](void* p) { std::free(p); });
}

void Engine::alloc_h_res(int need_rows, size_t r_bytes) {
    h_res_buf_.ensure(
        need_rows, read_rows_, r_bytes,
        [](void** p, size_t bytes) -> int {
            const cudaError_t e = cudaMallocHost(p, bytes);
            if (e != cudaSuccess) {
                cudaGetLastError();
                *p = nullptr;
            }
            return (int) e;
        },
        [](void* p) {
            if (cudaFreeHost(p) != cudaSuccess) cudaGetLastError();
        },
        [](size_t bytes) -> void* { return std::malloc(bytes); },
        [](void* p) { std::free(p); },
        [](size_t bytes, int err) {
            std::fprintf(stderr,
                         "strata-poly: prompt residual buffer (%.1f MiB): pinned memory unavailable (%s), "
                         "using pageable host memory\n",
                         (double) bytes / (1 << 20), cudaGetErrorString((cudaError_t) err));
        });
}

// A write into VRAM and a run of zeros in it, both on st_.
//
// They used to be plain cudaMemcpy()/cudaMemset(), which run on the implicit (legacy) stream.  That stream is
// NOT ordered against this engine's - every one of them is created with cudaStreamNonBlocking - so none of the
// cudaStreamSynchronize(cs(st_)) that guard VRAM waits for those copies.  The load fills the expert cache with
// them, and the first request whose prompt is longer than kKvGrow reaches cover() with rows to map: cover()
// asks shrink_cache() for the VRAM, and shrink_cache() gives pieces back (vmm_unmap, "the card must be done
// with them") while the load's last copies are still writing them.  The card then says
// "rms_norm: an illegal memory access" at the first token of the prompt - for any prompt over kKvGrow tokens, on
// any architecture (LFM2.5 and Qwen3.6 alike), and never for a shorter one, whose cover() has nothing to map
// and so never gives VRAM back.  On st_ the same copies are behind the syncs that were already there.
void Engine::h2d(void* dst, const void* src, size_t bytes) {
    ck(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, cs(st_)), "a copy into VRAM");
}

void Engine::zero_vram(void* dst, size_t bytes) {
    ck(cudaMemsetAsync(dst, 0, bytes, cs(st_)), "zeroing VRAM");
}

// A container whose memory is not much more than the model's files.  The file cache cannot hold them beside
// the engine, so an answer reads experts from the disk: on a pod with 80 GiB and two RTX 3080s, GLM REAP50's
// 79 GB file wrote at 6 tokens/s where 20.  And the pod ended the engine with SIGKILL in half of its long reads,
// within 2% of the limit, with no OOM kill counted by the kernel.  Said once at load; the remedy is RAM.
void Engine::mind_memory() {
#ifdef __linux__
    if (split_ && lo_ > 0) return;   // the first card's engine says it for all of them
    static const char* const files[] = {"/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"};
    unsigned long long limit = 0;
    for (const char* path : files) {
        FILE* f = std::fopen(path, "r");
        if (!f) continue;
        if (std::fscanf(f, "%llu", &limit) != 1) limit = 0;   // "max" when there is none
        std::fclose(f);
        break;
    }
    if (limit == 0 || limit >= (1ULL << 50)) return;   // none, or one beyond any machine's RAM
    const uint64_t file = gg_->bytes() + (dg_ ? dg_->bytes() : 0);
    if (file + (8ULL << 30) <= limit) return;   // the engine and the rest of the container take a few GiB
    std::fprintf(stderr, "strata-poly: the model's files are %.1f GiB and the container has %.1f GiB: the file "
                         "cache cannot hold them beside the engine, so answers will read experts from the disk, "
                         "and the container may end the engine\n",
                 (double) file / (1 << 30), (double) limit / (1 << 30));
#endif
}

#if defined(STRATA_VMM_EQUAL_PIECES) || defined(STRATA_VMM_RELEASE_WITH_ADDRESSES)
// WSL2: ROCm reaches the card through librocdxg (/dev/dxg, and no /dev/kfd).  Read once.
static bool vmm_under_dxg() {
    static const bool on = [] {
        std::error_code ec;
        return std::filesystem::exists("/dev/dxg", ec) && !std::filesystem::exists("/dev/kfd", ec);
    }();
    return on;
}
#endif

#ifdef STRATA_VMM_EQUAL_PIECES
// Which reservations' pieces must all be of one size (hip_compat/cuda.h): 2 every one, under WSL2 (vmm_under_dxg());
// 1 the expert cache's only, on native ROCm 7.2.4 (/dev/kfd, an RX 9070 XT), which refuses its shorter last piece as
// WSL2 does, while the other reservations (attention caches, the staging buffer, a prompt's work memory) map as before
// there; 0 none.  STRATA_VMM_EQUAL_PIECES=all (or 1), =arena and =0 say it for any Linux HIP build.
static int vmm_equal_mode() {
    static const int mode = [] {
        if (const char* v = std::getenv("STRATA_VMM_EQUAL_PIECES"); v && v[0])
            return v[0] == '0' ? 0 : std::strcmp(v, "arena") == 0 ? 1 : 2;
        return vmm_under_dxg() ? 2 : 1;
    }();
    return mode;
}
static bool vmm_equal_pieces() { return vmm_equal_mode() == 2; }
static bool arena_equal_pieces() { return vmm_equal_mode() >= 1; }

// The unit such pieces are made of, 2 MiB like the pool's handles: vmm_reserve() reserves a whole number of them.
static size_t vmm_unit(size_t grain) { return up_to(size_t(2) << 20, grain); }

// The size of every piece of a reservation of `reserved` bytes: `first`, the size of the piece it has, or for its
// first map the most units that divide the reservation and are no more than the piece asked for and the map's bytes.
// A map then covers a whole number of pieces, and the last one is no shorter than the others.  A map of any piece size
// (SIZE_MAX: the staging buffer, a read's rows) takes the divisor that maps the fewest units past the map's bytes, of
// 16 MiB or more where one maps at most half again as much (a piece is a file descriptor on ROCm), the larger on a tie:
// the most units would map a reservation of 100 units whole for a first map of 51.
static size_t vmm_piece(size_t reserved, size_t first, size_t bytes, size_t piece, size_t unit) {
    if (first) return first;
    const size_t r = reserved / unit;
    if (piece == SIZE_MAX) {
        const size_t b = std::max<size_t>(up_to(std::min(bytes, reserved), unit) / unit, 1);
        const auto least = [&](size_t from) {   // {the divisor of r from `from` on that maps least past b, its excess}
            size_t best = r, past = up_to(b, r) - b;
            for (size_t k = r; k-- > from;)
                if (k > 0 && r % k == 0 && up_to(b, k) - b < past) best = k, past = up_to(b, k) - b;
            return std::pair<size_t, size_t>(best, past);
        };
        const auto wide = least(std::min<size_t>(r, (size_t(16) << 20) / unit));
        return (2 * wide.second <= b ? wide.first : least(1).first) * unit;
    }
    const size_t most = std::min(up_to(std::min(piece, reserved), unit), up_to(bytes, unit)) / unit;
    size_t k = std::max<size_t>(most, 1);
    while (k > 1 && r % k != 0) --k;
    return k * unit;
}
#endif

void Engine::vmm_reserve(Mapped& m, size_t bytes) {
    CUdeviceptr p = 0;
#ifdef STRATA_VMM_EQUAL_PIECES
    // with equal pieces, a whole number of their units
    m.reserved = up_to(std::max<size_t>(bytes, 1), pool_on_ ? pg_ : (m.equal || vmm_equal_pieces()) ? vmm_unit(grain_) : grain_);
#else
    m.reserved = up_to(std::max<size_t>(bytes, 1), pool_on_ ? pg_ : grain_);   // a whole number of pool handles
#endif
    cu_ck(cuMemAddressReserve(&p, m.reserved, 0, 0, 0), "reserving addresses for VRAM");
    m.base = p;
}

// The pool: `bytes` of VRAM as handles of pg_ bytes, kept until the engine ends.  Creating a handle takes its VRAM
// (measured on Windows HIP: the card's free figure drops at the create, before anything is mapped), so what is
// claimed here is the engine's from now on.  The card may have less: the pool is what it could give.
void Engine::vpool_claim(size_t bytes) {
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_;
    vpool_.reserve(vpool_.size() + bytes / pg_ + 1);
    for (size_t got = 0; got + pg_ <= bytes; got += pg_) {
        CUmemGenericAllocationHandle h = 0;
        if (cuMemCreate(&h, pg_, &prop, 0) != CUDA_SUCCESS) {
            (void) cudaGetLastError();
            break;
        }
        vpool_.push_back(h);
    }
}

// The pool sized by what the OS lets this process have, where the OS says (Windows: the video memory budget).  The
// budget is not a constant: it fell from 7,383 to 6,975 MiB on an 8 GB card while this engine claimed 3.6 GiB, and a
// process that is over it has memory moved out to system RAM (150 MiB over: 2.4 GB moved, decode at 6 tokens/s).  So
// handles are created a step at a time and the budget and the usage are read again before each step, until what is
// left under the budget is `margin`: the room for what the engine allocates after the pool (recorded launches, library
// work space) and the desktop's growth.  False when there is no budget to read (elsewhere than Windows): the caller
// sizes the pool from the card's free VRAM.
bool Engine::vpool_claim_to_budget(size_t margin, size_t limit, size_t& claimed) {
    claimed = 0;
    const bool use_dxgi = !vram_physical_;
    uint8_t local_luid[8] = {};
    const void* luid_ptr = nullptr;
    if (use_dxgi) {
        if (luid_valid_) {
            luid_ptr = luid_;
        } else {
            cudaDeviceProp p{};
            if (cudaGetDeviceProperties(&p, device_) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            std::memcpy(local_luid, p.luid, sizeof(local_luid));
            luid_ptr = local_luid;
        }
        uint64_t budget = 0, usage = 0;
        std::string why;
        if (!strata::platform::gpu_local_memory_budget(luid_ptr, budget, usage, why)) return false;
    }
    const size_t step = size_t(256) << 20;
    for (;;) {
        uint64_t budget = 0, usage = 0;
        bool dxgi_ok = false;
        if (use_dxgi) {
            std::string why;
            if (!strata::platform::gpu_local_memory_budget(luid_ptr, budget, usage, why)) break;
            dxgi_ok = true;
        }
        size_t cuda_free_b = 0, cuda_total_b = 0;
        if (cudaMemGetInfo(&cuda_free_b, &cuda_total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            break;
        }
        if (vram_physical_) cuda_free_b = sizing_free_bytes(cuda_free_b);   // --vram-physical: the card's own free VRAM (NVML)
        VpoolClaimStepInput in{};
        in.ignore_dxgi_budget = vram_physical_;
        in.dxgi_valid = dxgi_ok;
        in.dxgi_budget_bytes = budget;
        in.dxgi_usage_bytes = usage;
        in.cuda_free_bytes = cuda_free_b;
        in.margin_bytes = margin;
        in.page_bytes = pg_;
        in.step_bytes = step;
        in.current_pool_bytes = vpool_bytes();
        in.limit_bytes = limit;
        const size_t room = (size_t) compute_vpool_claim_step(in);
        if (room < pg_) break;
        const size_t before = vpool_.size();
        vpool_claim(room);
        claimed += (vpool_.size() - before) * pg_;
        if (vpool_.size() - before < room / pg_) break;   // the card had no more
    }
    return true;
}

bool Engine::vpool_release(size_t target_bytes, size_t* released_out) {
    size_t released = 0;
#if !defined(STRATA_GPU_METAL)
    while (!vpool_.empty() && released < target_bytes) {
        const CUmemGenericAllocationHandle h = (CUmemGenericAllocationHandle) vpool_.back();
        vpool_.pop_back();
        cu_ck(cuMemRelease(h), "releasing VRAM");
        released += pg_;
    }
#else
    (void) target_bytes;
#endif
    if (released_out) *released_out = released;
    return released > 0;
}

// What the attention caches take for one step of their growth (cover() maps kv_grow() rows at a time across active
// and parked sequences): the room the pool keeps for the next one.
size_t Engine::kv_step_bytes() const {
    if (!vmm_ || !opt_.kv_grow) return 0;
    const size_t unit = pg_ ? pg_ : (grain_ ? grain_ : 1);
    const int64_t grow = kv_grow();
    size_t b = 0;
    auto add_kv = [&](const std::vector<Kv>& kvs) {
        for (const Kv& k : kvs) {
            b += up_to((size_t) ((grow + k.per - 1) / k.per) * k.bytes, unit);
        }
    };
    add_kv(kv_);
    for (const Seq& q : seqs_) {
        if (!q.kv.empty()) add_kv(q.kv);
    }
    return b;
}

size_t Engine::total_kv_mapped_bytes() const {
    size_t b = 0;
    for (const Kv& k : kv_) b += k.mapped;
    for (const Seq& q : seqs_) {
        for (const Kv& k : q.kv) b += k.mapped;
    }
    return b;
}

size_t Engine::pool_bytes_total() const {
    return arena_.mapped + vpool_bytes() + total_kv_mapped_bytes() + stage_map_.mapped + carry_map_.mapped +
           prompt_map_.mapped + work_map_.mapped;
}

size_t Engine::projected_step_kv_bytes(const int* seqs, int n, const int32_t* guesses) const {
    if (!vmm_ || !opt_.kv_grow) return 0;
    size_t total_more = 0;
    for (int i = 0; i < n; ++i) {
        const int s = seqs[i];
        const int64_t s_pos = (s == bound_) ? pos_ : seqs_[(size_t) s].pos;
        const int64_t s_kv_rows = (s == bound_) ? kv_rows_ : seqs_[(size_t) s].kv_rows;
        const std::vector<Kv>& s_kv = (s == bound_) ? kv_ : seqs_[(size_t) s].kv;
        const int m = guesses && guesses[i] >= 0 ? 2 : 1;
        const int64_t end = s_pos + m;
        if (s_kv.empty() || end <= s_kv_rows) continue;
        if (opt_.kv_resident > 0 && s_kv_rows >= opt_.kv_resident) continue;
        const int64_t rows = kv_rows_for(end);
        for (const Kv& k : s_kv) {
            const size_t sz = (size_t) ((rows + k.per - 1) / k.per) * k.bytes;
#ifdef STRATA_VMM_EQUAL_PIECES
            const size_t piece = pool_on_ ? pg_
                                 : !vmm_equal_pieces()
                                     ? grain_
                                     : vmm_piece(k.reserved, k.pieces.empty() ? 0 : k.pieces.front().second, sz,
                                                 (size_t) ((kv_grow() + k.per - 1) / k.per) * k.bytes, vmm_unit(grain_));
            const size_t want = std::min(up_to(sz, piece), k.reserved);
#else
            const size_t want = std::min(up_to(sz, pool_on_ ? pg_ : grain_), k.reserved);
#endif
            if (want > k.mapped) total_more += want - k.mapped;
        }
    }
    return total_more;
}

VramBudgetConfig Engine::vram_budget_config() const {
    VramBudgetConfig cfg{};
    // Preserve poly.8's hysteresis deadband so normal post-load CUDA graph/cuBLAS allocations (~180-200 MiB)
    // and transient prompt buffers (take_prompt() leaves reserve_mib_/4) never trigger false panic shrink:
    //   - grow_reserve_bytes (`keep`): target headroom before growing the cache back.
    //     Explicit --vram-reserve-mib or tight host RAM honors the full reserve; otherwise half (min 128 MiB).
    //   - reserve_bytes (shrink floor): `keep / 2` (min 64 MiB), so only genuine external VRAM pressure shrinks
    //     the expert cache.
    const bool full_keep = (opt_.vram_reserve_mib >= 0 || ram_tight_);
    const int base_keep_mib = full_keep ? std::max(reserve_mib_, 0) : std::max(reserve_mib_ / 2, 128);
    const int keep_mib = std::max(base_keep_mib + rec_room_mib_, 0);
    int shrink_mib = std::max(keep_mib / 2, 64);
    if (pool_on_ && pool_claimed_ && asked_reserve_mib_ >= 0) {
        // Explicit --vram-reserve-mib with --vram-pool sets the load-time margin outside the pool
        // (CUDA context, cuBLAS workspace, graph captures, desktop). At runtime only enforce the
        // safety floor for ShrinkAndFree so normal graph/cuBLAS allocations inside that margin do
        // not trigger false panic shrink, while GrowCache continues to honor the full explicit reserve.
#ifdef _WIN32
        constexpr int kPoolRuntimeCapMib = 1024;
#else
        constexpr int kPoolRuntimeCapMib = 512;
#endif
        shrink_mib = std::min(shrink_mib, kPoolRuntimeCapMib);
    }
    cfg.reserve_bytes = (uint64_t) std::max(shrink_mib, 0) << 20;
    cfg.grow_reserve_bytes = (uint64_t) std::max(keep_mib, 0) << 20;
    cfg.arena_hysteresis_bytes = kArenaPiece;
    cfg.poll_interval_ms = kDefaultVramPollIntervalMs;
    cfg.ignore_dxgi_budget = vram_physical_;
#ifdef _WIN32
    cfg.wddm_active = true;
    const char* wddm_env = std::getenv("STRATA_WDDM_MARGIN_MIB");
    if (wddm_env && *wddm_env) {
        cfg.wddm_floor_override = true;
        cfg.wddm_floor_bytes = parse_wddm_vram_floor_bytes(wddm_env);
    } else {
        // DXGI CurrentBudget already accounts for WDDM OS/DWM overhead; scale the default WDDM shrink floor to
        // the runtime shrink floor (capped at 1 GiB) so 8 GB cards do not double-count a 1 GiB reserve.
        cfg.wddm_floor_bytes = std::min<uint64_t>(cfg.reserve_bytes, kDefaultWddmVramFloorBytes);
    }
#else
    cfg.wddm_active = false;
    cfg.wddm_floor_bytes = kDefaultWddmVramFloorBytes;
#endif
    return cfg;
}

VramBudgetSnapshot Engine::query_vram_snapshot(size_t extra_need_bytes, bool force) {
    const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    const size_t cur_kv_step = kv_step_bytes();
    if (!vram_limiter_.should_poll(now_ms, cur_kv_step, force)) {
        VramBudgetSnapshot cached = vram_limiter_.last_snapshot();
        cached.vpool_bytes = vpool_bytes();
        cached.kv_step_bytes = cur_kv_step;
        cached.extra_need_bytes = extra_need_bytes;
        cached.pending_dxgi_reclaim_bytes = dxgi_reclaim_.pending_bytes();
        return cached;
    }
    VramBudgetSnapshot snap{};
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    if (vram_physical_) free_b = sizing_free_bytes(free_b);   // --vram-physical: the card's own free VRAM (NVML)
    snap.cuda_free_bytes = free_b;
    snap.vpool_bytes = vpool_bytes();
    snap.kv_step_bytes = cur_kv_step;
    snap.extra_need_bytes = extra_need_bytes;
#ifdef _WIN32
    if (luid_valid_) {
        std::string why;
        snap.dxgi_valid = strata::platform::gpu_local_memory_budget(
            luid_, snap.dxgi_budget_bytes, snap.dxgi_usage_bytes, why);
    }
#endif
    snap.pending_dxgi_reclaim_bytes = dxgi_reclaim_.observe(snap.dxgi_valid, snap.dxgi_usage_bytes);
    vram_limiter_.record_poll(now_ms, cur_kv_step, snap);
    return snap;
}

bool Engine::ensure_vram_for_kv(size_t more, bool allow_reclaim) {
    // A claimed pool's rows are taken from what it holds (below), on HIP: measured on an RX 5700 XT under Windows.  On
    // CUDA, Windows NVIDIA included, the claimed pool answers the pressure check as before.
#if defined(STRATA_USE_HIP)
    const bool held = pool_claimed_;
#else
    constexpr bool held = false;
#endif
    if (more == 0) return true;
    const VramBudgetConfig cfg = vram_budget_config();
    VramBudgetSnapshot snap{};
    VramPressureDecision dec{};

    if (pool_on_) {
        // Unmapped vpool_ handles are already allocated from CUDA VRAM and (once created/unmapped from arena_ on
        // Windows WDDM) already charged in snap.dxgi_usage_bytes: only the shortfall beyond vpool_bytes() requires
        // new OS/CUDA VRAM headroom, while only handles beyond `more` are spare to cuMemRelease().
        const auto refresh_pool_budget = [&]() {
            const size_t have = vpool_bytes();
            const size_t from_pool = std::min(have, more);
            snap = query_vram_snapshot(more - from_pool, /*force=*/true);
            snap.vpool_bytes = have - from_pool;
            dec = evaluate_vram_budget(cfg, snap);
        };
        refresh_pool_budget();
        if (allow_reclaim) {
            if (!held && dec.action == VramPressureAction::ShrinkAndFree && vpool_bytes() > more) {
                const size_t rel_target = std::min(vpool_bytes() - more, (size_t) dec.shrink_target_bytes);
                if (rel_target > 0) {
                    size_t rel = 0;
                    vpool_release(rel_target, &rel);
                    dxgi_reclaim_.note_reclaim(snap.dxgi_valid, snap.dxgi_usage_bytes, rel);
                    refresh_pool_budget();
                }
            }
            if ((more > vpool_bytes() || dec.action == VramPressureAction::ShrinkAndFree) && carry_lent_) {
                if (up_) ck(cudaStreamSynchronize(cs(up_)), "a read's rows");
                sync_st("a read's rows");
                const size_t before = vpool_bytes();
                vmm_unmap(carry_map_, 0);
                carry_lent_ = false;
                const size_t freed = vpool_bytes() > before ? vpool_bytes() - before : 0;
                const size_t used = more > before ? std::min(more - before, freed) : 0;
                carry_cut_ -= std::min(carry_cut_, used);
                refresh_pool_budget();
            }
            const size_t need_pool = more > vpool_bytes() ? more - vpool_bytes() : 0;
            // A claimed pool's handles are allocated already: the card and Windows count them as used whether or not
            // they are mapped (on an RX 5700 XT, Windows' usage for the process stayed at 6,812 MiB while 1,068 MiB of
            // experts were unmapped into the pool).  Rows mapped from it take no VRAM that is not counted already, so
            // the growth takes from the expert cache only what the pool lacks, and succeeds once the pool holds it.
            // VRAM that other programs take is mind_vram()'s to give back, as it is without a growth.  Answering that
            // here as well took 1,068 MiB of experts for 44 MiB of rows on that card, and then refused the rows when
            // the free figure did not rise after the release.
            const size_t need_shrink = held ? need_pool : std::max(need_pool, (size_t) dec.shrink_target_bytes);
            if (exp_ && need_shrink > 0 && arena_.mapped > 0) {
                shrink_cache(need_shrink);
                refresh_pool_budget();
            }
            if (more > vpool_bytes() && stage_lent_) {
                if (up_) ck(cudaStreamSynchronize(cs(up_)), "the expert staging buffer");
                sync_st("the expert staging buffer");
                drop_ring_next();
                const size_t before = vpool_bytes();
                vmm_unmap(stage_map_, stage_narrow_ + 256 + kTail);
                stage_bytes_ = stage_narrow_;
                stage_two_ = false;
                staged_il_ = -1;
                ring_il_ = -1;
                for (Ahead& g : ahead_) g.il = -1;
                stage_lent_ = false;
                const size_t freed = vpool_bytes() > before ? vpool_bytes() - before : 0;
                const size_t used = more > before ? std::min(more - before, freed) : 0;
                stage_cut_ -= std::min(stage_cut_, used);
                refresh_pool_budget();
            }
            if (!held && dec.action == VramPressureAction::ShrinkAndFree && vpool_bytes() > more) {
                const size_t rel_target = std::min(vpool_bytes() - more, (size_t) dec.shrink_target_bytes);
                if (rel_target > 0) {
                    size_t rel = 0;
                    vpool_release(rel_target, &rel);
                    dxgi_reclaim_.note_reclaim(snap.dxgi_valid, snap.dxgi_usage_bytes, rel);
                    refresh_pool_budget();
                }
            }
            if (more > vpool_bytes() && pool_claimed_ && dec.can_cover_need) {
                size_t claimed = 0;
                if (stage_pool_bytes_ > 0) {
                    const size_t stage_cap = up_to(stage_pool_bytes_, pg_);
                    const size_t held_total = pool_bytes_total();
                    const size_t room = stage_cap > held_total ? stage_cap - held_total : 0;
                    const size_t add = std::min(room, more - vpool_bytes());
                    if (add >= pg_) {
                        vpool_claim_to_budget(dec.effective_margin_bytes, vpool_bytes() + add, claimed);
                        dxgi_reclaim_.note_alloc(claimed);
                        refresh_pool_budget();
                    }
                } else {
                    const size_t target_pool = std::max(pool_cap_bytes_, vpool_bytes() + (more - vpool_bytes()));
                    vpool_claim_to_budget(dec.effective_margin_bytes, target_pool, claimed);
                    dxgi_reclaim_.note_alloc(claimed);
                    refresh_pool_budget();
                }
            }
        }
#if defined(STRATA_USE_HIP)
        if (held) return vpool_bytes() >= more;   // held already: mapping it needs no free VRAM
#else
        if (pool_claimed_ && vpool_bytes() < more) return false;
        if (!pool_claimed_ && stage_pool_bytes_ > 0 &&
            pool_bytes_total() + (more > vpool_bytes() ? more - vpool_bytes() : 0) > up_to(stage_pool_bytes_, pg_))
            return false;
#endif
        if (!dec.can_cover_need) {
            const size_t from_vpool = std::min(vpool_bytes(), more);
            const size_t ext_more = more - from_vpool;
            const uint64_t hard_floor = std::min<uint64_t>(dec.effective_margin_bytes, uint64_t(256) << 20);
            if (!cfg.ignore_dxgi_budget && snap.dxgi_valid &&
                vram_saturating_add(snap.dxgi_usage_bytes, vram_saturating_add(hard_floor, ext_more)) >
                    snap.dxgi_budget_bytes) {
                return false;
            }
            if (snap.cuda_free_bytes < ext_more + std::min<uint64_t>(hard_floor, uint64_t(64) << 20)) {
                return false;
            }
        }
        return true;
    }

    snap = query_vram_snapshot(more, /*force=*/true);
    dec = evaluate_vram_budget(cfg, snap);

    if (allow_reclaim && (exp_ || carry_lent_ || stage_lent_)) {
        size_t held = arena_.mapped + other_rows();
        for (const Kv& k : kv_) held += k.mapped;
        const bool over_budget = held + more > budget_;
        if (carry_lent_ && (over_budget || dec.action == VramPressureAction::ShrinkAndFree)) {
            if (up_) ck(cudaStreamSynchronize(cs(up_)), "a read's rows");
            sync_st("a read's rows");
            const size_t had_carry = carry_map_.mapped;
            vmm_unmap(carry_map_, 0);
            carry_lent_ = false;
            if (had_carry > carry_map_.mapped) {
                dxgi_reclaim_.note_reclaim(snap.dxgi_valid, snap.dxgi_usage_bytes, had_carry - carry_map_.mapped);
            }
            budget_ += carry_cut_;
            carry_cut_ -= std::min(carry_cut_, more);
            snap = query_vram_snapshot(more, /*force=*/true);
            dec = evaluate_vram_budget(cfg, snap);
        }
        size_t cut = held + more > budget_ ? held + more - budget_ : 0;
        if (stage_pool_bytes_ > 0 && held + more > stage_pool_bytes_) {
            cut = std::max(cut, held + more - stage_pool_bytes_);
        }
        if (dec.action == VramPressureAction::ShrinkAndFree) {
            cut = std::max(cut, (size_t) dec.shrink_target_bytes);
        }
        if (exp_ && cut > 0 && arena_.mapped > 0) {
            const size_t had_arena = arena_.mapped;
            shrink_cache(cut);
            if (had_arena > arena_.mapped) {
                dxgi_reclaim_.note_reclaim(snap.dxgi_valid, snap.dxgi_usage_bytes, had_arena - arena_.mapped);
            }
            snap = query_vram_snapshot(more, /*force=*/true);
            dec = evaluate_vram_budget(cfg, snap);
        }
        if (stage_lent_ && dec.action == VramPressureAction::ShrinkAndFree) {
            if (up_) ck(cudaStreamSynchronize(cs(up_)), "the expert staging buffer");
            sync_st("the expert staging buffer");
            drop_ring_next();
            const size_t had_stage = stage_map_.mapped;
            vmm_unmap(stage_map_, stage_narrow_ + 256 + kTail);
            if (had_stage > stage_map_.mapped) {
                dxgi_reclaim_.note_reclaim(snap.dxgi_valid, snap.dxgi_usage_bytes, had_stage - stage_map_.mapped);
            }
            stage_bytes_ = stage_narrow_;
            stage_two_ = false;
            staged_il_ = -1;
            ring_il_ = -1;
            for (Ahead& g : ahead_) g.il = -1;
            stage_lent_ = false;
            budget_ += stage_cut_;
            stage_cut_ -= std::min(stage_cut_, more);
            snap = query_vram_snapshot(more, /*force=*/true);
            dec = evaluate_vram_budget(cfg, snap);
        }
    }
    if (stage_pool_bytes_ > 0) {
        size_t held_now = arena_.mapped + other_rows();
        for (const Kv& k : kv_) held_now += k.mapped;
        if (held_now + more > stage_pool_bytes_) return false;
    }
    if (!dec.can_cover_need) {
        const uint64_t hard_floor = std::min<uint64_t>(dec.effective_margin_bytes, uint64_t(256) << 20);
        if (!cfg.ignore_dxgi_budget && snap.dxgi_valid &&
            vram_saturating_add(snap.dxgi_usage_bytes, vram_saturating_add(hard_floor, more)) >
                snap.dxgi_budget_bytes) {
            return false;
        }
        if (snap.cuda_free_bytes < more + std::min<uint64_t>(hard_floor, uint64_t(64) << 20)) {
            return false;
        }
    }
    return true;
}

// ROCm on Linux maps a piece through amdgpu's GEM_VA call (the handle's dmabuf, imported into the render node and
// given its address there), which queues the page-table update and returns.  A graphics job waits for that update
// when it is submitted; a kernel launched from a user-mode queue waits for nothing.  Where amdgpu writes a compute
// VM's page tables with SDMA jobs and not from the CPU - a card whose BAR does not cover its VRAM, so a PC without
// Resizable BAR (amdgpu's vm_update_mode) - the kernel that touches the piece next can run before its pages are
// there: "Memory Fault Error ... kernel: __amd_rocclr_fillBufferAligned", and "an illegal memory access" from every
// call after it.
//
// An ordinary allocation is mapped by KFD's own call, which waits for its page-table job, queued behind the VM's
// earlier ones, and then flushes the TLB.  One made and freed here is the wait, for as long as the kernel takes.  It
// has to reach the kernel: 4 MiB does, 64 KiB came out of a block ROCm already held and waited for nothing.  A card
// with no VRAM left for it gets 20 ms.  STRATA_VMM_SETTLE=0 leaves the wait out, to see the fault.
void Engine::vmm_settle() {
#ifdef STRATA_VMM_MAP_SETTLES
    static const bool off = [] {
        const char* v = std::getenv("STRATA_VMM_SETTLE");
        return v && v[0] == '0';
    }();
    if (off) return;
    OnCard here(device_, split_);
    void* p = nullptr;
    if (cudaMalloc(&p, size_t(4) << 20) == cudaSuccess) {
        ck(cudaFree(p), "waiting for a VRAM mapping");
    } else {
        (void) cudaGetLastError();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
#endif
}

// VRAM for the first `bytes` of m, in pieces of at most `piece` bytes.  Throws std::runtime_error.
void Engine::vmm_map(Mapped& m, size_t bytes, size_t piece, const char* what) {
    // With the pool a piece is one of its handles and comes from it, never from the card; a map it cannot serve
    // throws as a card that has no more VRAM does
    if (pool_on_) piece = pg_;
#ifdef STRATA_VMM_EQUAL_PIECES
    if (!pool_on_ && (m.equal || vmm_equal_pieces())) {   // whole pieces of the reservation's one size
        // an expert cache that was cut to nothing keeps its piece size for the next map (native only: under WSL
        // vmm_equal_pieces() chooses it again, as before)
        const bool keep = m.equal && !vmm_equal_pieces();
        piece = vmm_piece(m.reserved, m.pieces.empty() ? (keep ? m.piece0 : 0) : m.pieces.front().second, bytes, piece,
                          vmm_unit(grain_));
        if (keep && m.pieces.empty()) m.piece0 = piece;
        bytes = std::min(up_to(bytes, piece), m.reserved);
    } else {
        bytes = std::min(up_to(bytes, pool_on_ ? pg_ : grain_), m.reserved);
    }
#else
    bytes = std::min(up_to(bytes, pool_on_ ? pg_ : grain_), m.reserved);
#endif
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_;
    CUmemAccessDesc access = {};
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    piece = std::max(grain_, piece / grain_ * grain_);
    while (m.mapped < bytes) {
        const size_t n = std::min(bytes - m.mapped, piece);
        CUmemGenericAllocationHandle h = 0;
        // A handle of the pool when it has one.  Before fill_expert_cache() claims the pool, or in a model that has no
        // expert cache to claim it, a map with the pool empty still creates its handle, of the pool's size, and the
        // handle joins the pool when it is unmapped; once the pool is claimed an empty one means the card has no more.
        if (pool_on_ && !vpool_.empty()) {
            h = vpool_.back();
            vpool_.pop_back();
        } else if (pool_on_ && pool_claimed_) {
            throw std::runtime_error("no VRAM for " + std::string(what) + " (" + std::to_string(n >> 20) +
                                     " MiB more)");
        } else if (cuMemCreate(&h, n, &prop, 0) != CUDA_SUCCESS) {
            throw std::runtime_error("no VRAM for " + std::string(what) + " (" + std::to_string(n >> 20) +
                                     " MiB more)");
        }
        const CUdeviceptr at = m.base + m.mapped;
        const CUresult mapped = cuMemMap(at, n, 0, h, 0);
        if (mapped != CUDA_SUCCESS) {
            if (pool_on_) vpool_.push_back(h);
            else cuMemRelease(h);
        }
        cu_ck(mapped, "mapping VRAM");
        m.pieces.emplace_back(h, n);
        m.mapped += n;
        const CUresult acc = cuMemSetAccess(at, n, &access, 1);
        if (acc != CUDA_SUCCESS) {   // HIP hands out the physical pages here, not at create: the card may not have
            cuMemUnmap(at, n);       // them even though the addresses do.  Leave m as it was and say no.
            if (pool_on_) vpool_.push_back(h);
            else cuMemRelease(h);
            m.pieces.pop_back();
            m.mapped -= n;
            (void) cudaGetLastError();   // HIP's failed SetAccess leaves a sticky error: do not let it escape with the throw
            if (pool_on_ && pool_claimed_ && vram_physical_ && !vpool_.empty()) {
                // --vram-physical (#579): Windows would not put this handle's VRAM in reach.  On the RTX 4060 Laptop the
                // claim created 4,448 MiB of handles while the process was under its DXGI budget (usage 3,250 of
                // 7,188 MiB), and once the expert cache had mapped 4,264 MiB (usage 7,512) every handle left failed
                // so (out of memory, 2), again after 500 ms.  The card had the VRAM: handles created then, as many as
                // were left (184 MiB), mapped and were written at 241 GB/s, and NVML's free figure fell from 443 to
                // 259 MiB; 600 MiB more were written at 27 GB/s (past the card, in system RAM).  So the handles left
                // are made again, once: as many as the claim sized under the card's free VRAM, no more.  Kept unmapped,
                // vpool_bytes() counted them, and a read's staging buffer cut too few experts for its map and read
                // long prompts through the narrow buffer, 18% slower.
                const size_t dead = vpool_bytes();
                size_t gave = 0;
                vpool_release(dead, &gave);
                if (!vpool_renewed_) {
                    vpool_renewed_ = true;
                    vpool_claim(gave);
                    std::fprintf(stderr, "strata-poly: --vram-physical: Windows would not map %zu MiB of the pool's "
                                         "handles for %s; %zu MiB made again\n",
                                 gave >> 20, what, vpool_bytes() >> 20);
                    continue;   // this piece again, from a handle made now
                }
                std::fprintf(stderr, "strata-poly: --vram-physical: Windows gave no more VRAM for %s; %zu MiB of the "
                                     "pool's unmapped handles given back\n",
                             what, gave >> 20);
            }
            throw std::runtime_error("no VRAM for " + std::string(what) + " (" + std::to_string(n >> 20) +
                                     " MiB more)");
        }
        vmm_settle();   // on Linux ROCm the piece's pages are there once this returns, not before
        // A handle the pool kept holds what its last map left in it, expert bytes or old rows, where a created one
        // comes zeroed from the system.  Rows nothing has written yet are read by the kernels' tiles (the causal mask
        // does not stop a NaN from them), so a piece is zeroed as it is mapped.  Not the staging buffer: its uploads
        // run on another stream, and everything it holds is written before it is read.
        if (pool_on_ && &m != &stage_map_) zero_vram((void*) at, n);
    }
}

#ifdef STRATA_VMM_RELEASE_WITH_ADDRESSES
// WSL2 (the card through /dev/dxg, no /dev/kfd: librocdxg) gives a released piece's VRAM back at the release, with its
// addresses still reserved: a 64 MiB handle unmapped and released came back whole within 100 ms (an RX 9060 XT and an
// RX 9070 XT class card under WSL2, ROCm 7.2.4).  So there the kept pieces are not unmapped and mapped again (below):
// that cycle was the 4.2 s hipMemUnmap at an 8K prompt's first read.  STRATA_VMM_READDRESS=1 keeps the cycle there too;
// =0 skips it on any Linux HIP build (a test switch: on native amdgpu the released VRAM then stays the process's, and
// the engine says so).  A release whose VRAM does not come back within the wait turns the cycle on from then on.
static bool& vmm_release_frees() {
    static bool on = [] {
        if (const char* v = std::getenv("STRATA_VMM_READDRESS"); v && v[0]) {
            if (v[0] == '0' && !vmm_under_dxg())
                std::fprintf(stderr, "strata-poly: STRATA_VMM_READDRESS=0 outside WSL2: VRAM given back stays this "
                                     "process's until it ends\n");
            return v[0] == '0';
        }
        return vmm_under_dxg();
    }();
    return on;
}
#endif

// Gives back the pieces of m that lie past its first `bytes`.  The card must be done with them.
void Engine::vmm_unmap(Mapped& m, size_t bytes) {
    const size_t had = m.mapped;
#ifdef STRATA_VMM_RELEASE_WITH_ADDRESSES
    size_t free0 = 0;
    if (!pool_on_ && vmm_release_frees() && m.mapped > bytes) {
        size_t t = 0;
        (void) cudaMemGetInfo(&free0, &t);
    }
#endif
    while (!m.pieces.empty() && m.mapped - m.pieces.back().second >= bytes) {
        const auto [h, n] = m.pieces.back();
        m.mapped -= n;
        m.pieces.pop_back();
        cu_ck(cuMemUnmap(m.base + m.mapped, n), "unmapping VRAM");
        if (pool_on_) vpool_.push_back(h);   // kept: the next map of any region takes it
        else cu_ck(cuMemRelease(h), "unmapping VRAM");
    }
    if (pool_on_) return;   // nothing went back to the card, so there are no addresses to free for it either
#ifdef STRATA_VMM_RELEASE_WITH_ADDRESSES
    // On ROCm the released pieces stay the process's while their addresses are reserved (an RX 9070 XT: 320 MiB
    // unmapped and released, 32 MiB more free; the addresses freed, all of it).  The kept pieces leave their
    // addresses, which are freed and reserved again where they were, and come back with their bytes.  Once the first
    // has left, the slots, the recorded launches and m point at VRAM that is not there: a step that fails from
    // there on ends the engine (the server starts it again for the next request) rather than reading that VRAM.
    if (m.mapped == had || !m.base) return;
    // WSL2 (vmm_release_frees()): the VRAM is back already, counted a moment later (as below, 100 ms at most), and the
    // kept pieces stay where they are.  Not for a map given back whole (m.pieces empty): a read's rows are mapped again
    // with another piece size, which librocdxg refuses after a larger one in the same reservation (vmm_map()), so that
    // one still gets fresh addresses - there is nothing kept to map again, so the cycle costs nothing there.
    if (vmm_release_frees() && !m.pieces.empty()) {
        const size_t want = free0 + (had - m.mapped) / 8 * 7;
        size_t f = 0, t = 0;
        for (int i = 0; i < 100 && f < want; ++i) {
            (void) cudaMemGetInfo(&f, &t);
            if (f < want) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (f >= want) return;
        vmm_release_frees() = false;   // this driver kept it: the cycle from now on, this time included
        std::fprintf(stderr, "strata-poly: the VRAM given back did not come back without its addresses (%zu of %zu MiB "
                             "within 100 ms): mapping the kept VRAM again from now on\n",
                     f > free0 ? (f - free0) >> 20 : 0, (had - m.mapped) >> 20);
    }
    // The cycle (native amdgpu): below.
    const auto must = [](CUresult r, const char* what) {
        if (r == CUDA_SUCCESS) return;
        const char* s = nullptr;
        (void) cuGetErrorString(r, &s);
        std::fprintf(stderr, "strata-poly: %s while giving VRAM back: %s; the caches are no longer mapped, so the "
                             "engine stops\n", what, s ? s : "unknown error");
        std::abort();
    };
    for (size_t at = m.mapped, i = m.pieces.size(); i > 0; --i) {
        at -= m.pieces[i - 1].second;
        must(cuMemUnmap(m.base + at, m.pieces[i - 1].second), "unmapping the kept VRAM");
    }
    size_t free_b = 0, total_b = 0;
    (void) cudaMemGetInfo(&free_b, &total_b);
    const CUdeviceptr was = m.base;
    must(cuMemAddressFree(m.base, m.reserved), "freeing the addresses");
    CUdeviceptr p = 0;
    must(cuMemAddressReserve(&p, m.reserved, 0, was, 0), "reserving the addresses again");
    if (p != was) {   // the slots and the recorded launches point into the old addresses
        std::fprintf(stderr, "strata-poly: the VRAM addresses could not be reserved again where they were, so the "
                             "engine stops\n");
        std::abort();
    }
    CUmemAccessDesc access = {};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = device_;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    size_t at = 0;
    for (const auto& [h, n] : m.pieces) {
        must(cuMemMap(m.base + at, n, 0, h, 0), "mapping VRAM again");
        must(cuMemSetAccess(m.base + at, n, &access, 1), "mapping VRAM again");
        at += n;
    }
    vmm_settle();   // the slots and the recorded launches point into these pieces: nothing may run before they are back
    // amdgpu counts the VRAM as free 2 to 5 ms later: a reading before that (mind_vram()'s log line, cover()) is
    // short by what was given back.  At most 100 ms, as another program may take VRAM meanwhile.
    const size_t back = (had - m.mapped) / 8 * 7, want = free_b + back;
    for (int i = 0; i < 100 && free_b < want; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        (void) cudaMemGetInfo(&free_b, &total_b);
    }
#else
    (void) had;
#endif
}

// For the destructor: what is left of m, and its addresses, without throwing.
void Engine::vmm_free(Mapped& m) {
    for (; !m.pieces.empty(); m.pieces.pop_back()) {
        m.mapped -= m.pieces.back().second;
        cuMemUnmap(m.base + m.mapped, m.pieces.back().second);
        cuMemRelease(m.pieces.back().first);
    }
    if (m.base) cuMemAddressFree(m.base, m.reserved);
    m.base = 0;
}

#if defined(STRATA_GPU_METAL)
namespace {
constexpr size_t kMetalHostReserve = size_t(4) << 30;
constexpr uint64_t kMetalSmallRamBytes = uint64_t(24) << 30;
constexpr uint64_t kMetal16GbRamBytes = uint64_t(16) << 30;
constexpr size_t kMetal16GbHostReserve = size_t(1536) << 20;
constexpr size_t kMetalSmallInitCushion = size_t(128) << 20;
constexpr size_t kMetalGrowthMargin = size_t(512) << 20;
constexpr size_t kMetalRefillCushion = size_t(256) << 20;
}

uint64_t Engine::metal_system_ram_bytes() {
    static const uint64_t ram = [] {
#if defined(__APPLE__)
        uint64_t mem = 0;
        size_t len = sizeof(mem);
        if (sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0 && len == sizeof(mem)) return mem;
#endif
        return uint64_t(0);
    }();
    return ram;
}

std::optional<uint64_t> Engine::metal_small_ram_avail_from_vm(
    std::optional<uint64_t> file_backed_avail,
    uint64_t total_ram,
    uint64_t wired_bytes,
    uint64_t reclaimable_bytes) {
    if (!file_backed_avail || total_ram == 0) return file_backed_avail;
    // Hard OOM / external-GPU-pressure guard: if wired pages exceed 55% of RAM, stay strictly on conservative
    // free + file-backed availability so balanced Metal backs off before hitting IOGPU OOM.
    const uint64_t wired_limit = (total_ram / 100) * 55 + ((total_ram % 100) * 55) / 100;
    if (wired_bytes > wired_limit) return file_backed_avail;
    const uint64_t non_wired = total_ram > wired_bytes ? total_ram - wired_bytes : 0;
    const uint64_t reclaim = std::min(reclaimable_bytes, non_wired);
    return std::min(non_wired, std::max(*file_backed_avail, reclaim));
}

std::optional<uint64_t> Engine::metal_host_available() const {
    return strata::core::available_host_bytes();
}

std::optional<uint64_t> Engine::metal_small_ram_host_avail() const {
    const auto file_backed = metal_host_available();
    const uint64_t total_ram = metal_host_total_bytes();
    if (!file_backed || total_ram == 0 || strata::core::memory_limit_bytes() > 0) return file_backed;
#if defined(__APPLE__)
    vm_statistics64_data_t vs{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vs, &count) != KERN_SUCCESS)
        return file_backed;
    const uint64_t pg = (uint64_t) vm_page_size;
    const uint64_t wired = (uint64_t) vs.wire_count * pg;
    // Note: XNU already includes speculative_count inside free_count (<mach/vm_statistics.h>).
    const uint64_t reclaimable =
        ((uint64_t) vs.free_count + vs.purgeable_count + vs.inactive_count) * pg;
    return metal_small_ram_avail_from_vm(file_backed, total_ram, wired, reclaimable);
#else
    return file_backed;
#endif
}

uint64_t Engine::metal_host_total_bytes() const {
    return metal_system_ram_bytes();
}

size_t Engine::metal_current_allocated_bytes() const {
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "balanced Metal budget");
    return total_b > free_b ? total_b - free_b : 0;
}

size_t Engine::metal_host_reserve() const {
    if (const char* v = std::getenv("STRATA_METAL_HOST_RESERVE_MIB"); v && *v) {
        char* end = nullptr;
        const long long parsed = std::strtoll(v, &end, 10);
        if (end != v && *end == '\0' && parsed >= 0 && uint64_t(parsed) <= (SIZE_MAX >> 20))
            return size_t(parsed) << 20;
    }
    const uint64_t total_ram = metal_host_total_bytes();
    if (total_ram == 0 || total_ram > kMetalSmallRamBytes) return kMetalHostReserve;
    if (total_ram <= kMetal16GbRamBytes) return kMetal16GbHostReserve;
    return std::clamp<size_t>(size_t(total_ram / 8), kMetal16GbHostReserve, kMetalHostReserve);
}

size_t Engine::metal_small_ram_cap() const {
    const uint64_t total_ram = metal_host_total_bytes();
    if (total_ram == 0 || total_ram > kMetalSmallRamBytes) return SIZE_MAX;
    return size_t((total_ram / 100) * 48 + ((total_ram % 100) * 48) / 100);
}

size_t Engine::metal_host_headroom() {
    const size_t host_reserve = metal_host_reserve();
    const size_t small_cap = metal_small_ram_cap();
    size_t room = SIZE_MAX;
    const auto memory = small_cap != SIZE_MAX ? metal_small_ram_host_avail() : metal_host_available();
    if (memory) {
        room = *memory > host_reserve ? size_t(*memory - host_reserve) : 0;
    } else if (!metal_host_warning_) {
        std::fprintf(stderr, "strata-poly: host memory is unavailable; balanced Metal uses the Metal budget only\n");
        metal_host_warning_ = true;
    }
    if (small_cap != SIZE_MAX) {
        const size_t used = metal_current_allocated_bytes();
        const size_t cap_room = small_cap > used ? small_cap - used : 0;
        if (cap_room < room) {
            if (!metal_small_cap_logged_) {
                std::fprintf(stderr,
                             "strata-poly: <= 24 GiB balanced Metal budget: capping total Metal working set at "
                             "%zu MiB (48%% of %zu MiB RAM; %zu MiB used, %zu MiB headroom, %zu MiB host reserve)\n",
                             small_cap >> 20, size_t(metal_host_total_bytes() >> 20), used >> 20,
                             cap_room >> 20, host_reserve >> 20);
                metal_small_cap_logged_ = true;
            }
            room = cap_room;
        }
    }
    return room;
}

void Engine::metal_sync_memory() {
    settle_swaps();
    for (void* s : {st_, up_, rs_, swap_st_})
        if (s) ck(cudaStreamSynchronize(cs(s)), "moving Metal allocations");
}

void Engine::metal_invalidate_graphs() {
    // Graphs own resources as well as raw argument pointers. Clear every sequence's recordings before
    // retiring an allocation; otherwise a parked sequence can replay old pointers or keep that memory alive.
    for (void* g : graphs_) ck(cudaGraphExecDestroy((cudaGraphExec_t) g), "invalidating Metal graphs");
    graphs_.clear();
    clear_arch_graphs();
    for (Layer& l : layers_) {
        l.heads.clear(); l.shared.clear(); l.tail.clear(); l.card_moe.clear(); l.rows_heads.clear();
        l.rows_tails.clear();
        l.card = -1;
    }
    passes_.clear();
    pass_used_.clear();
    full_eval_passes_.clear();
    step_passes_.clear();
    step_used_.clear();   // (destroyed with graphs_ above)
    rec_made_.clear();
    tail_ = tail_picks_ = nullptr;
    for (Seq& q : seqs_) {
        q.heads.clear(); q.passes.clear(); q.pass_used.clear(); q.full_eval_passes.clear(); q.tail = q.tail_picks = nullptr;
    }
    recorded_ = false;
    // Force the next GPU-routed call to upload fresh expert addresses, including indirect dependencies.
    h_slots_.clear();
    if (d_slots_) {
        const void* empty = nullptr;
        ck(gpu::metal::register_indirect(d_slots_, &empty, 0), "clearing expert dependencies");
    }
}

void Engine::metal_resize_cache(size_t limit) {
    if (freeze_experts_) throw std::runtime_error("balanced Metal cannot resize a frozen expert cache");
    const size_t previous_limit = metal_cache_limit_;
    const int previous_reserve = opt_.vram_reserve_mib;
    metal_cache_limit_ = limit;
    try {
        resize_card_cache(previous_reserve);
    } catch (...) {
        metal_cache_limit_ = previous_limit;
        opt_.vram_reserve_mib = previous_reserve;
        throw;
    }
    metal_cache_limit_ = previous_limit;
    opt_.vram_reserve_mib = previous_reserve;
}

bool Engine::metal_mind_memory() {
    if (!opt_.gpu_experts || n_moe_ == 0 || freeze_experts_) return false;
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "balanced Metal budget");
    const size_t reserve = size_t(std::max(reserve_mib_, 256)) << 20;
    const size_t host_reserve = metal_host_reserve();
    const size_t small_cap = metal_small_ram_cap();
    const size_t held = metal_cache_bytes_;
    const size_t available = free_b > SIZE_MAX - held ? SIZE_MAX : free_b + held;
    size_t target = available > reserve ? available - reserve : 0;
    const auto host = small_cap != SIZE_MAX ? metal_small_ram_host_avail() : metal_host_available();
    if (host) {
        const size_t host_total = *host > SIZE_MAX - held ? SIZE_MAX : size_t(*host) + held;
        target = std::min(target, host_total > host_reserve ? host_total - host_reserve : 0);
    } else {
        (void) metal_host_headroom(); // issue the one-time fallback diagnostic
    }
    if (small_cap != SIZE_MAX) {
        const size_t used = metal_current_allocated_bytes();
        const size_t used_non_cache = used > held ? used - held : 0;
        const size_t cap_target = small_cap > used_non_cache ? small_cap - used_non_cache : 0;
        if (cap_target < target) {
            if (!metal_small_cap_logged_) {
                std::fprintf(stderr,
                             "strata-poly: <= 24 GiB balanced Metal budget: capping total Metal working set at "
                             "%zu MiB (48%% of %zu MiB RAM; %zu MiB non-cache, %zu MiB max cache, %zu MiB host reserve)\n",
                             small_cap >> 20, size_t(metal_host_total_bytes() >> 20), used_non_cache >> 20,
                             cap_target >> 20, host_reserve >> 20);
                metal_small_cap_logged_ = true;
            }
            target = cap_target;
        }
    }
    if (target < held) {
        metal_growth_samples_ = 0;
        metal_resize_cache(target);
        return metal_cache_bytes_ != held;
    }
    // A refill leaves its own cushion. Require a useful net increase before rereading the whole cache.
    if (all_cached() || target - held < kMetalGrowthMargin + kMetalRefillCushion ||
        (host && *host < host_reserve + kMetalGrowthMargin)) {
        metal_growth_samples_ = 0;
        return false;
    }
    if (++metal_growth_samples_ < 2) return false;
    metal_growth_samples_ = 0;
    metal_resize_cache(target);
    return metal_cache_bytes_ != held;
}

void Engine::metal_cover(int64_t end) {
    if (end < 0 || end > opt_.max_context) throw std::runtime_error("the context is full");
    if (end <= kv_rows_) { kv_reach_ = std::max(kv_reach_, end); return; }
    const int64_t rows = kv_rows_for(end);
    struct Replacement { size_t index, capacity; void* p; };
    std::vector<Replacement> next;
    size_t peak = 0;
    for (size_t i = 0; i < bufs_.size(); ++i) {
        const Buf& b = bufs_[i];
        if (!b.per) continue;
        const size_t capacity = size_t((rows + b.per - 1) / b.per) * b.bytes;
        if (capacity <= b.capacity) continue;
        if (capacity > SIZE_MAX - peak) throw std::runtime_error("Metal attention cache size overflow");
        peak += capacity; // old buffers stay alive until every replacement has been copied and rebound
        next.push_back({i, capacity, nullptr});
    }
    if (next.empty()) { kv_rows_ = rows; kv_reach_ = std::max(kv_reach_, end); return; }
    metal_sync_memory();
    const auto headroom = [&] {
        size_t free_b = 0, total_b = 0;
        ck(cudaMemGetInfo(&free_b, &total_b), "growing Metal attention cache");
        const size_t reserve = size_t(std::max(reserve_mib_, 256)) << 20;
        return std::min(free_b > reserve ? free_b - reserve : 0, metal_host_headroom());
    };
    size_t room = headroom();
    bool reduced = false;
    if (room < peak && exp_) {
        if (freeze_experts_)
            throw KvFull("balanced Metal KV growth needs memory held by frozen experts; reduce context or unfreeze the cache");
        const size_t cut = peak - room;
        metal_resize_cache(metal_cache_bytes_ > cut ? metal_cache_bytes_ - cut : 0);
        reduced = true;
        room = headroom();
    }
    if (room < peak)
        throw KvFull("not enough unified memory to grow the Metal attention cache; existing rows are preserved");
    const auto release = [&](void* p) {
        if (!p) return;
        const auto it = std::find(dev_allocs_.begin(), dev_allocs_.end(), p);
        if (it != dev_allocs_.end()) dev_allocs_.erase(it);
        ck(cudaFree(p), "retiring a Metal attention cache");
    };
    const std::vector<Buf> old = bufs_;
    try {
        for (Replacement& r : next) {
            r.p = dmalloc(r.capacity, "growing the attention cache");
            if (old[r.index].draft && r.capacity > old[r.index].capacity)
                zero_vram((uint8_t*) r.p + old[r.index].capacity, r.capacity - old[r.index].capacity);
            // Preserve the entire old capacity: speculative draft rows can extend beyond pos_.
            ck(cudaMemcpyAsync(r.p, old[r.index].p, old[r.index].capacity, cudaMemcpyDeviceToDevice, cs(st_)),
               "copying the attention cache");
        }
        sync_st("copying the attention cache");
        metal_invalidate_graphs();
        for (const Replacement& r : next) { bufs_[r.index].p = r.p; bufs_[r.index].capacity = r.capacity; }
        again_ = 0;
        alloc_caches();
        again_ = SIZE_MAX;
    } catch (...) {
        // Rebind the old addresses before freeing replacements, including on an architecture rebind failure.
        bufs_ = old;
        again_ = 0;
        try { alloc_caches(); } catch (...) { again_ = SIZE_MAX; std::terminate(); }
        again_ = SIZE_MAX;
        (void) cudaStreamSynchronize(cs(st_));
        for (const Replacement& r : next) release(r.p);
        throw;
    }
    for (const Replacement& r : next) release(old[r.index].p);
    kv_rows_ = rows;
    kv_reach_ = std::max(kv_reach_, end);
    if (reduced && !freeze_experts_) {
        // Refill only after the old KV buffers have gone; failure must not invalidate committed rows.
        try { metal_resize_cache(SIZE_MAX); }
        catch (const std::exception& e) { std::fprintf(stderr, "strata-poly: Metal expert cache remains reduced: %s\n", e.what()); }
    }
}
#endif

void* Engine::kv_alloc(size_t bytes, int per) {
    if (again_ != SIZE_MAX) return bufs_.at(again_++).p;
    const int64_t cap_rows = opt_.kv_resident > 0 ? std::min<int64_t>(opt_.max_context, opt_.kv_resident) : opt_.max_context;
    const size_t all = (size_t) ((cap_rows + per - 1) / per) * bytes;
#if defined(STRATA_GPU_METAL)
    if (opt_.metal_balanced && opt_.kv_grow) {
        const size_t capacity = (size_t) ((kv_rows_for(1) + per - 1) / per) * bytes;
        void* p = dmalloc(capacity, "the initial attention cache");
        if (alloc_for_draft_ && capacity) zero_vram(p, capacity);
        Buf b;
        b.p = p;
        b.bytes = bytes;
        b.per = per;
        b.capacity = capacity;
        b.draft = alloc_for_draft_;
        bufs_.push_back(b);
        return p;
    }
#endif
    void* p = nullptr;
    if (!vmm_ || !opt_.kv_grow) {
        p = dmalloc(all, "the attention cache");
        if (alloc_for_draft_ && all) zero_vram(p, all);
    } else {
        Kv k;
        k.bytes = bytes;
        k.per = per;
#ifdef STRATA_VMM_EQUAL_PIECES
        // with equal pieces, a whole number of cover()'s (addresses only; at most a piece more is mapped at the whole
        // context): vmm_piece() takes the most units that divide the reservation, which for one of another size could
        // be one unit, every piece 2 MiB and a file descriptor on ROCm
        if (!pool_on_ && vmm_equal_pieces()) {
            const size_t unit = vmm_unit(grain_), piece = (size_t) ((kv_grow() + per - 1) / per) * bytes;
            vmm_reserve(k, up_to(all, up_to(std::min(piece, up_to(all, unit)), unit)));
        } else {
            vmm_reserve(k, all);
        }
#else
        vmm_reserve(k, all);
#endif
        kv_.push_back(std::move(k));
        p = (void*) kv_.back().base;
    }
    Buf b;
    b.p = p;
    b.bytes = bytes;
    b.per = per;
#if defined(STRATA_GPU_METAL)
    b.capacity = all;
#endif
    b.draft = alloc_for_draft_;
    bufs_.push_back(b);
    return p;
}

void* Engine::seq_alloc(size_t bytes, const char* what) {
    if (again_ != SIZE_MAX) return bufs_.at(again_++).p;
    void* p = dmalloc(bytes, what);
    if (bytes) zero_vram(p, bytes);
    Buf b;
    b.p = p;
    b.bytes = bytes;
    b.per = 0;
#if defined(STRATA_GPU_METAL)
    b.capacity = bytes;
#endif
    b.draft = alloc_for_draft_;
    bufs_.push_back(b);
    return p;
}

// The bound sequence's members to its place in seqs_, and the layers' launches recorded with its buffers.
void Engine::park_bound() {
    Seq& q = seqs_[(size_t) bound_];
    q.pos = pos_;
    q.draft_pos = draft_pos_;
    q.kv_rows = kv_rows_;
    q.kv_reach = kv_reach_;
    q.ahead_pos = ahead_pos_;
    q.ahead_tok = ahead_tok_;
    q.state = state_;
    q.kv = std::exchange(kv_, {});
    q.bufs = std::exchange(bufs_, {});
    q.images = std::exchange(images_, {});
    q.heads.resize(layers_.size());
    for (size_t il = 0; il < layers_.size(); ++il) q.heads[il] = std::exchange(layers_[il].heads, {});
    q.passes = std::exchange(passes_, {});
    q.pass_used = std::exchange(pass_used_, {});
    q.full_eval_passes = std::exchange(full_eval_passes_, {});
    full_graph_synced_ = false;
    q.tail = std::exchange(tail_, nullptr);
    q.tail_picks = std::exchange(tail_picks_, nullptr);
    // The fp16 twin of the int8 caches is the sequence's too (Gemma 4's --kv int8).
    q.twin_k = std::exchange(twin_k_, {});
    q.twin_v = std::exchange(twin_v_, {});
    q.twin_mapped = std::exchange(twin_mapped_, 0);
}

// Sequence s's members in place of the ones park_bound() put away, and the architecture's pointers into its
// buffers: alloc_caches() again, handed the buffers it was given for s in the order it asked for them.
void Engine::take_bound(int s) {
    Seq& q = seqs_[(size_t) s];
    pos_ = q.pos;
    draft_pos_ = q.draft_pos;
    kv_rows_ = q.kv_rows;
    kv_reach_ = q.kv_reach;
    ahead_pos_ = q.ahead_pos;
    ahead_tok_ = q.ahead_tok;
    state_ = q.state;
    if (draft_) hn_ = state_ + rec_n_;
    kv_ = std::exchange(q.kv, {});
    bufs_ = std::exchange(q.bufs, {});
    images_ = std::exchange(q.images, {});
    ++images_set_;
    for (size_t il = 0; il < layers_.size() && il < q.heads.size(); ++il) layers_[il].heads = std::exchange(q.heads[il], {});
    passes_ = std::exchange(q.passes, {});
    pass_used_ = std::exchange(q.pass_used, {});
    full_eval_passes_ = std::exchange(q.full_eval_passes, {});
    full_graph_synced_ = false;
    tail_ = std::exchange(q.tail, nullptr);
    tail_picks_ = std::exchange(q.tail_picks, nullptr);
    // The fp16 twin of the int8 caches (Gemma 4's --kv int8) comes back with the sequence it belongs to.
    twin_k_ = std::exchange(q.twin_k, {});
    twin_v_ = std::exchange(q.twin_v, {});
    twin_mapped_ = std::exchange(q.twin_mapped, 0);
    bound_ = s;
    again_ = 0;
    alloc_caches();
    again_ = SIZE_MAX;
}

void Engine::hold(int s) {
    if (s == bound_) return;
    park_bound();
    take_bound(s);
}

void Engine::bind(int s) {
    if (s < 0 || s >= (int) seqs_.size()) throw std::logic_error("bind: no such sequence");
    if (win_ > 0) throw std::logic_error("bind: a window's tokens are not kept yet");
    hold(s);
    if (next_) next_->bind(s);
}

// The buffers of the two sequences were asked for in the same order with the same sizes.  Of a growing one the rows
// before the position are copied, of another one all of it.
void Engine::copy_seq(int from, int to) {
    if (from < 0 || from >= sequences() || to < 0 || to >= sequences()) throw std::logic_error("copy_seq: no such sequence");
    if (win_ > 0) throw std::logic_error("copy_seq: a window's tokens are not kept yet");
    if (from != to) {
        OnCard here(device_, split_);
        const int home = bound_;
        struct RestoreBound {
            Engine& e;
            int home;
            ~RestoreBound() {
                if (e.bound_ != home) {
                    try { e.hold(home); } catch (...) {}
                }
            }
        } restore_bound{*this, home};
        hold(from);
        const int64_t pos = pos_;
        if (!pass_ && next_ && split_elastic_ && pos > 0) {
            for (Engine* e = this; e; e = e->next_.get()) {
                OnCard c(e->device_, e->split_);
                e->hold(to);
            }
            try {
                cover_all(pos);
            } catch (...) {
                for (Engine* e = this; e; e = e->next_.get()) {
                    OnCard c(e->device_, e->split_);
                    e->hold(home);
                }
                throw;
            }
            for (Engine* e = this; e; e = e->next_.get()) {
                OnCard c(e->device_, e->split_);
                e->hold(home);
            }
            hold(from);
        }
        const int64_t draft_pos = draft_pos_;
        const std::vector<Buf> src = bufs_;
        const float* state = state_;
        const std::vector<Image> images = images_;
        hold(to);
        if (pos > 0) cover(pos);
        for (size_t i = 0; i < bufs_.size(); ++i) {
            const Buf& b = src[i];
            const size_t bytes = b.per ? (size_t) ((pos + b.per - 1) / b.per) * b.bytes : b.bytes;
            if (bytes) ck(cudaMemcpyAsync(bufs_[i].p, b.p, bytes, cudaMemcpyDeviceToDevice, cs(st_)), "copy_seq");
        }
        ck(cudaMemcpyAsync(state_, state, state_n_ * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)), "copy_seq");
        sync_st("copy_seq");
        pos_ = pos;
        draft_pos_ = draft_pos;
        images_ = images;
        ++images_set_;
        ahead_pos_ = -1;
        on_copy_seq(from, to);
        if (draft_ && draft_pos_ < pos_) {
            heal_draft_gap();
            sync_st("copy_seq");
        }
        hold(home);
    }
    if (next_) next_->copy_seq(from, to);
}

// The attention caches' VRAM for the rows below `end`: rows kv_grow() at a time, kv_ahead() more for the answer to go
// on.  The expert cache gives it up (shrink_cache()), as if the rows had been there when it was filled: the
// reserve stays for what is recorded later.  A quarter of the reserve stays free whatever else took VRAM since
// (mind_vram()).
void Engine::cover(int64_t end) {
#if defined(STRATA_GPU_METAL)
    if (opt_.metal_balanced && opt_.kv_grow) {
        metal_cover(end);
        return;
    }
#endif
    kv_reach_ = std::max(kv_reach_, end);
    if (kv_.empty() || end <= kv_rows_) return;
    if (opt_.kv_resident > 0 && kv_rows_ >= opt_.kv_resident) return;
    const int64_t rows = kv_rows_for(end);
    const auto size = [rows](const Kv& k) { return (size_t) ((rows + k.per - 1) / k.per) * k.bytes; };
    size_t more = 0;
    for (const Kv& k : kv_) {
#ifdef STRATA_VMM_EQUAL_PIECES
        // what vmm_map() below maps: with equal pieces, whole pieces
        const size_t piece = pool_on_ ? pg_
                             : !vmm_equal_pieces()
                                 ? grain_
                                 : vmm_piece(k.reserved, k.pieces.empty() ? 0 : k.pieces.front().second, size(k),
                                             (size_t) ((kv_grow() + k.per - 1) / k.per) * k.bytes, vmm_unit(grain_));
        const size_t want = std::min(up_to(size(k), piece), k.reserved);
#else
        const size_t want = std::min(up_to(size(k), pool_on_ ? pg_ : grain_), k.reserved);
#endif
        if (want > k.mapped) more += want - k.mapped;   // trim_card_kv() leaves a piece it cuts through
    }
    if (more > 0 && !ensure_vram_for_kv(more, /*allow_reclaim=*/true)) {
        throw KvFull("not enough VRAM to grow the attention cache; existing rows are preserved");
    }
    // Map atomically across all KV tensors in pieces of kv_grow() rows; roll back on failure and throw KvFull.
    std::vector<size_t> prev_mapped;
    prev_mapped.reserve(kv_.size());
    for (const Kv& k : kv_) prev_mapped.push_back(k.mapped);
    try {
        map_ranges_with_rollback(
            kv_.size(), prev_mapped,
            [&](size_t i) {
                vmm_map(kv_[i], size(kv_[i]), (size_t) ((kv_grow() + kv_[i].per - 1) / kv_[i].per) * kv_[i].bytes,
                        "the attention cache");
            },
            [&]() {
                if (st_) {
                    (void) cudaStreamSynchronize(cs(st_));
                    (void) cudaGetLastError();
                }
            },
            [&](size_t i, size_t prev) {
                if (kv_[i].mapped > prev) vmm_unmap(kv_[i], prev);
            });
    } catch (const std::exception& e) {
        throw KvFull(e.what());
    }
    if (!pool_on_ || !pool_claimed_) {
        size_t added = 0;
        for (size_t i = 0; i < kv_.size(); ++i) {
            if (kv_[i].mapped > prev_mapped[i]) added += kv_[i].mapped - prev_mapped[i];
        }
        dxgi_reclaim_.note_alloc(added);
    }
    kv_rows_ = rows;
}

int64_t Engine::kv_rows_for(int64_t end) const {
    int64_t cap = opt_.max_context;
    if (opt_.kv_resident > 0) cap = std::min<int64_t>(cap, opt_.kv_resident);
    return std::min<int64_t>(cap, (end + kv_ahead() + kv_grow() - 1) / kv_grow() * kv_grow());
}

// The smaller steps of batch slots are for cover(), which maps more pages of a reservation.  metal_cover() copies the
// sequence's caches into new buffers and drops every recording, and where memory is short it cuts the expert cache
// and reads it in again, or ends the step's answers (KvFull): a slot that starts at 1,024 rows grows in the middle
// of the answer to a 900-token prompt.  On Metal the slots keep kKvGrow's steps, as poly.10's did.
int64_t Engine::kv_grow() const {
#if defined(STRATA_GPU_METAL)
    return kKvGrow;
#else
    return opt_.batch > 0 ? kKvGrowBatch : kKvGrow;
#endif
}

int64_t Engine::kv_ahead() const {
#if defined(STRATA_GPU_METAL)
    return kKvAhead;
#else
    return opt_.batch > 0 ? kKvAheadBatch : kKvAhead;
#endif
}

size_t Engine::trim_kv(int64_t end) {
    size_t freed = 0;
    for (Engine* e = this; e; e = e->next_.get()) {
        const size_t f = e->trim_card_kv(end);
        freed += f;
        if (f > 0 && e->split_ && e->split_elastic_ && e->exp_ && !e->freeze_experts_ && !e->swaps_in_flight()) {
            OnCard here(e->device_, e->split_);
            e->grow_cache(f, /*later=*/false);
        }
    }
    return freed;
}

void Engine::cover_all(int64_t end) {
    if (!next_ || !split_elastic_) {
        cover(end);
        return;
    }
    struct StageSaved {
        Engine* eng = nullptr;
        int64_t kv_rows = 0;
        int64_t kv_reach = 0;
        std::vector<size_t> mapped;
    };
    std::vector<StageSaved> saved;
    for (Engine* e = this; e; e = e->next_.get()) {
        StageSaved s;
        s.eng = e;
        s.kv_rows = e->kv_rows_;
        s.kv_reach = e->kv_reach_;
        s.mapped.reserve(e->kv_.size());
        for (const Kv& k : e->kv_) s.mapped.push_back(k.mapped);
        saved.push_back(std::move(s));
    }
    for (size_t idx = 0; idx < saved.size(); ++idx) {
        Engine* e = saved[idx].eng;
        try {
            OnCard here(e->device_, e->split_);
            e->cover(end);
        } catch (...) {
            for (size_t j = 0; j < idx; ++j) {
                Engine* sj = saved[j].eng;
                OnCard rb(sj->device_, sj->split_);
                try {
                    sj->sync_st("cover_all rollback");
                    size_t freed = 0;
                    for (size_t i = 0; i < sj->kv_.size() && i < saved[j].mapped.size(); ++i) {
                        if (sj->kv_[i].mapped > saved[j].mapped[i]) {
                            const size_t had = sj->kv_[i].mapped;
                            sj->vmm_unmap(sj->kv_[i], saved[j].mapped[i]);
                            freed += had - sj->kv_[i].mapped;
                        }
                    }
                    sj->kv_rows_ = saved[j].kv_rows;
                    sj->kv_reach_ = saved[j].kv_reach;
                    if (freed > 0 && sj->exp_ && !sj->freeze_experts_ && !sj->swaps_in_flight()) {
                        sj->grow_cache(freed, /*later=*/false);
                    }
                } catch (...) {
                }
            }
            throw;
        }
    }
}

bool Engine::swaps_in_flight() const {
    if (!swap_ || n_swap_ <= 0) return false;
    for (int j = 0; j < n_swap_; ++j) {
        if (swap_[(size_t) j].at.load(std::memory_order_acquire) != Swap::kFree) return true;
    }
    return false;
}

const Engine* Engine::stage_at(int stage) const {
    const Engine* e = this;
    for (int k = 0; e && k < stage; ++k) e = e->next_.get();
    return e;
}

int Engine::stage_count() const {
    int n = 0;
    for (const Engine* e = this; e; e = e->next_.get()) ++n;
    return n;
}

int Engine::stage_cached_experts(int stage) const {
    const Engine* e = stage_at(stage);
    return e ? e->cached_ : 0;
}

int Engine::stage_total_experts(int stage) const {
    const Engine* e = stage_at(stage);
    return e ? e->n_moe_ * e->n_expert_ : 0;
}

bool Engine::stage_bell_active(int stage, int n) const {
    const Engine* e = stage_at(stage);
    return e ? e->bell_on(n) : false;
}

int64_t Engine::stage_swapped_experts(int stage) const {
    const Engine* e = stage_at(stage);
    return e ? e->stats_.swapped_experts : 0;
}

int64_t Engine::stage_kv_rows(int stage) const {
    const Engine* e = stage_at(stage);
    return e ? e->kv_rows_ : 0;
}

size_t Engine::stage_vpool_bytes(int stage) const {
    const Engine* e = stage_at(stage);
    return e ? e->vpool_bytes() : 0;
}

size_t Engine::stage_arena_bytes(int stage) const {
    const Engine* e = stage_at(stage);
    return e ? e->arena_.mapped : 0;
}

StageKvCeiling Engine::kv_ceiling_card(int stage_idx, int64_t cap_tokens) const {
    OnCard here(device_, split_);
    StageKvCeiling out{};
    out.stage = stage_idx;
    out.device = device_;
    out.lo_layer = lo_;
    out.hi_layer = hi_;
    out.row_bytes = card_row_bytes();
    const int n_seq = sequences();
    const int64_t total_max = (int64_t) n_seq * (int64_t) opt_.max_context;
    const int64_t step = std::max<int64_t>(kv_grow(), 1);

    if (!vmm_ || !opt_.kv_grow || kv_.empty()) {
        out.max_tokens = total_max;
        out.coordinated_tokens = cap_tokens >= 0 ? std::min(total_max, cap_tokens) : total_max;
        out.kv_bytes_for_coord = (size_t) out.coordinated_tokens * out.row_bytes;
        out.spare_bytes = 0;
        return out;
    }

    const size_t unit = pool_on_ ? pg_ : grain_;
    const size_t evictable = (exp_ && !freeze_experts_) ? arena_.mapped : 0;
    size_t spare = 0;
    if (pool_on_) {
        size_t claimable = 0;
        if (stage_pool_bytes_ > 0) {
            const size_t stage_cap = up_to(stage_pool_bytes_, pg_);
            const size_t held_total = pool_bytes_total();
            claimable = stage_cap > held_total ? stage_cap - held_total : 0;
        }
        spare = vpool_bytes() + evictable + claimable;
    } else if (stage_pool_bytes_ > 0) {
        const size_t used = total_kv_mapped_bytes() + arena_.mapped;
        const size_t free_in_cap = stage_pool_bytes_ > used ? stage_pool_bytes_ - used : 0;
        spare = free_in_cap + evictable;
    } else {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            free_b = 0;
        }
        const size_t res = (size_t) std::max(reserve_mib_, 0) << 20;
        spare = (free_b > res ? free_b - res : 0) + evictable;
    }
    out.spare_bytes = spare;

    const auto seq_kv_vec = [&](int s) -> const std::vector<Kv>& {
        return s == bound_ ? kv_ : seqs_[(size_t) s].kv;
    };
    const auto seq_backed = [&](int s) -> int64_t {
        return s == bound_ ? kv_rows_ : seqs_[(size_t) s].kv_rows;
    };
    const auto kv_extra_bytes = [&](int s, int64_t target_rows) -> size_t {
        const std::vector<Kv>& vec = seq_kv_vec(s);
        if (target_rows <= seq_backed(s)) return 0;
        size_t extra = 0;
        for (const Kv& k : vec) {
            const size_t sz = (size_t) ((target_rows + k.per - 1) / k.per) * k.bytes;
            const size_t want = std::min(up_to(sz, unit), k.reserved);
            if (want > k.mapped) extra += want - k.mapped;
        }
        return extra;
    };
    const auto kv_total_bytes_at = [&](int s, int64_t target_rows) -> size_t {
        const std::vector<Kv>& vec = seq_kv_vec(s);
        size_t total = 0;
        for (const Kv& k : vec) {
            const size_t sz = (size_t) ((target_rows + k.per - 1) / k.per) * k.bytes;
            const size_t want = std::min(up_to(sz, unit), k.reserved);
            total += std::max(k.mapped, want);
        }
        return total;
    };

    size_t rem_spare = spare;
    int64_t accum_tokens = 0;
    size_t accum_bytes = 0;
    for (int s = 0; s < n_seq; ++s) {
        const int64_t backed = std::min<int64_t>(seq_backed(s), opt_.max_context);
        int64_t limit = opt_.max_context;
        if (cap_tokens >= 0) {
            limit = std::min<int64_t>(opt_.max_context, std::max<int64_t>(backed, cap_tokens - accum_tokens));
        }
        int64_t best = backed;
        if (limit > backed) {
            int64_t lo = backed / step + 1;
            int64_t hi = (limit + step - 1) / step;
            while (lo <= hi) {
                const int64_t mid = lo + (hi - lo) / 2;
                const int64_t cand = std::min<int64_t>(mid * step, limit);
                if (kv_extra_bytes(s, cand) <= rem_spare) {
                    best = cand;
                    lo = mid + 1;
                } else {
                    hi = mid - 1;
                }
            }
        }
        const size_t need = kv_extra_bytes(s, best);
        rem_spare = rem_spare > need ? rem_spare - need : 0;
        accum_tokens += best;
        accum_bytes += kv_total_bytes_at(s, best);
    }
    out.max_tokens = accum_tokens;
    out.coordinated_tokens = cap_tokens >= 0 ? accum_tokens : accum_tokens;
    out.kv_bytes_for_coord = accum_bytes;
    return out;
}

std::vector<StageKvCeiling> Engine::kv_ceilings() const {
    std::vector<StageKvCeiling> out;
    int idx = 0;
    for (const Engine* e = this; e; e = e->next_.get(), ++idx) {
        out.push_back(e->kv_ceiling_card(idx, -1));
    }
    if (out.empty()) return out;
    int64_t coord = out[0].max_tokens;
    for (const StageKvCeiling& c : out) coord = std::min(coord, c.max_tokens);
    idx = 0;
    for (const Engine* e = this; e; e = e->next_.get(), ++idx) {
        const StageKvCeiling at_coord = e->kv_ceiling_card(idx, coord);
        out[(size_t) idx].coordinated_tokens = coord;
        out[(size_t) idx].kv_bytes_for_coord = at_coord.kv_bytes_for_coord;
    }
    return out;
}

// A card that holds every expert keeps the whole context's rows (load()): nothing would take what they give back.
size_t Engine::trim_card_kv(int64_t end) {
    const int64_t before = kv_reach_;
    kv_reach_ = end;
    if (kv_.empty() || !exp_ || all_cached()) return 0;
    const int64_t rows = kv_rows_for(std::max(end, before));
    if (rows >= kv_rows_) return 0;
    OnCard here(device_, split_);
    ck(cudaDeviceSynchronize(), "the attention cache");
    size_t freed = 0;
    for (Kv& k : kv_) {
        const size_t had = k.mapped;
        vmm_unmap(k, (size_t) ((rows + k.per - 1) / k.per) * k.bytes);
        freed += had - k.mapped;
    }
    kv_rows_ = rows;
    return freed;
}

size_t Engine::release_kv() {
    for (const Engine* e = this; e; e = e->next_.get()) {
        if (e->pos_ != 0 || e->win_ != 0) throw std::logic_error("release_kv: sequence is not reset");
    }
    size_t freed = 0;
    for (Engine* e = this; e; e = e->next_.get()) freed += e->release_card_kv();
    return freed;
}

size_t Engine::release_card_kv() {
    if (pos_ != 0 || win_ != 0) throw std::logic_error("release_kv: sequence is not reset");
#if defined(STRATA_GPU_METAL)
    if (opt_.metal_balanced && opt_.kv_grow) {
        const int64_t min_rows = kv_rows_for(1);
        struct Replacement {
            size_t index, capacity;
            void* p;
        };
        std::vector<Replacement> next;
        size_t freed = 0;
        for (size_t i = 0; i < bufs_.size(); ++i) {
            const Buf& b = bufs_[i];
            if (!b.per) continue;
            const size_t min_cap = (size_t) ((min_rows + b.per - 1) / b.per) * b.bytes;
            if (b.capacity <= min_cap) continue;
            freed += b.capacity - min_cap;
            next.push_back({i, min_cap, nullptr});
        }
        if (next.empty()) {
            kv_reach_ = 0;
            return 0;
        }
        sync_st("release kv");
        metal_sync_memory();
        const auto release = [&](void* p) {
            if (!p) return;
            const auto it = std::find(dev_allocs_.begin(), dev_allocs_.end(), p);
            if (it != dev_allocs_.end()) dev_allocs_.erase(it);
            ck(cudaFree(p), "retiring a Metal attention cache");
        };
        const std::vector<Buf> old = bufs_;
        try {
            for (Replacement& r : next) {
                r.p = dmalloc(r.capacity, "shrinking the attention cache");
                if (old[r.index].draft && r.capacity) zero_vram(r.p, r.capacity);
            }
            sync_st("shrinking the attention cache");
            metal_invalidate_graphs();
            for (const Replacement& r : next) {
                bufs_[r.index].p = r.p;
                bufs_[r.index].capacity = r.capacity;
            }
            again_ = 0;
            alloc_caches();
            again_ = SIZE_MAX;
        } catch (...) {
            bufs_ = old;
            again_ = 0;
            try {
                alloc_caches();
            } catch (...) {
                again_ = SIZE_MAX;
                std::terminate();
            }
            again_ = SIZE_MAX;
            (void) cudaStreamSynchronize(cs(st_));
            for (const Replacement& r : next) release(r.p);
            throw;
        }
        for (const Replacement& r : next) release(old[r.index].p);
        kv_rows_ = min_rows;
        kv_reach_ = 0;
        return freed;
    }
#endif
    if (!kv_.empty()) {
        OnCard here(device_, split_);
        ck(cudaDeviceSynchronize(), "the attention cache");
        size_t freed = 0;
        for (Kv& k : kv_) {
            const size_t had = k.mapped;
            vmm_unmap(k, 0);
            freed += had - k.mapped;
        }
        kv_rows_ = 0;
        kv_reach_ = 0;
        return freed;
    }
    kv_reach_ = 0;
    return 0;
}

// Every expert on its way into the cache arrives and takes its slot.
void Engine::settle_swaps() {
    OnCard here(device_, split_);
    finish_async_loan_return(true);
    if (n_swap_ == 0) return;
    const auto failed = [&] {
        std::lock_guard<std::mutex> l(swap_m_);
        return !swap_error_.empty();
    };
    for (int j = 0; j < n_swap_; ++j)
        while (swap_[(size_t) j].at.load() == Swap::kAsked && !failed()) std::this_thread::yield();
    if (failed()) {
        std::string err;
        {
            std::lock_guard<std::mutex> l(swap_m_);
            err = swap_error_;
        }
        const std::string msg = "expert upload: " + err;
        if (is_fatal_gpu_error_text(err.c_str())) throw FatalGpuError(msg);
        throw std::runtime_error(msg);
    }
    ck(cudaStreamSynchronize(cs(swap_st_)), "expert upload");
    follow(0);
}

void Engine::invalidate_card_moe_graphs() {
    std::set<void*> gone;
    for (Layer& L : layers_) {
        for (void*& g : L.card_moe) {
            if (g) {
                gone.insert(g);
                g = nullptr;
            }
        }
    }
    if (gone.empty()) return;
    sync_st("card_moe graphs");
    graphs_.erase(std::remove_if(graphs_.begin(), graphs_.end(), [&](void* g) { return gone.count(g) > 0; }),
                  graphs_.end());
    for (void* g : gone) {
        ck(cudaGraphExecDestroy((cudaGraphExec_t) g), "card_moe graphs");
        rec_made_.erase(g);
    }
}

// The expert cache gives up `bytes` or a little more from its end, and loads nothing again: the experts whose
// slots lie there and that were used more than cached ones before the cut take those ones' slots, as follow()
// ranks them, and the others leave the cache.
void Engine::shrink_cache(size_t bytes) {
    // STRATA_FREEZE_EXPERTS: a frozen answer reads a cache that never changes.  shrink_cache() would move
    // experts between slots mid-answer (cover() calls it when the attention caches grow, and mind_vram() when
    // another program takes VRAM), which is exactly the change the freeze is there to keep out.  A frozen
    // answer's cache is the one its first token saw; the request after it may size it again.
    if (freeze_experts_) return;
    const bool was_all_cached = all_cached();
    size_t cut = arena_.mapped;
    for (size_t i = arena_.pieces.size(); i > 0 && arena_.mapped - cut < bytes; --i) cut -= arena_.pieces[i - 1].second;
    const size_t ne = (size_t) n_expert_, end = cut > kTail ? cut - kTail : 0;   // kTail stays past the last slot
    settle_swaps();
    if (!refill_.empty()) {
        size_t keep_n = 0;
        for (size_t i = 0; i < refill_.size(); ++i) {
            const Refill r = refill_[i];
            if ((size_t) (r.slot - exp_) + layers_[(size_t) r.il].slot_bytes > end) {
                coming_[(size_t) r.il * ne + (size_t) r.e] = 0;
            } else {
                refill_[keep_n++] = r;
            }
        }
        refill_.resize(keep_n);
    }
    fill_now();
    if (up_) ck(cudaStreamSynchronize(cs(up_)), "the expert cache");
    sync_st("the expert cache");
    drop_ring_next();
    struct Held {
        float recent;
        int64_t prior;
        int il, e;
    };
    const auto held = [&](int il, int e) {
        const size_t i = (size_t) il * ne + (size_t) e;
        return Held{recent_.empty() ? 0.f : recent_[i], (prior_.empty() ? 0 : prior_[i]) + use_[i], il, e};
    };
    const auto more = [](const Held& a, const Held& b) {
        return a.recent != b.recent ? a.recent > b.recent : a.prior > b.prior;
    };
    std::vector<Held> past;
    std::vector<std::vector<Held>> low((size_t) n_trade_);   // the cached ones before the cut, by slot size
    for (int il = 0; il < (int) layers_.size(); ++il) {
        const Layer& L = layers_[(size_t) il];
        if (L.trade < 0) continue;
        for (int e = 0; e < n_expert_; ++e) {
            const uint8_t* s = L.slot[(size_t) e];
            if (!s) continue;
            if ((size_t) (s - exp_) + L.slot_bytes > end) past.push_back(held(il, e));
            else low[(size_t) L.trade].push_back(held(il, e));
        }
    }
    std::sort(past.begin(), past.end(), more);
    for (std::vector<Held>& l : low) std::sort(l.begin(), l.end(), [&](const Held& a, const Held& b) { return more(b, a); });
    std::vector<size_t> next((size_t) n_trade_, 0);
    for (const Held& x : past) {
        const Layer& L = layers_[(size_t) x.il];
        uint8_t*& from = layers_[(size_t) x.il].slot[(size_t) x.e];
        const std::vector<Held>& l = low[(size_t) L.trade];
        size_t& k = next[(size_t) L.trade];
        if (k < l.size() && more(x, l[k])) {
            uint8_t*& to = layers_[(size_t) l[k].il].slot[(size_t) l[k].e];
            mirror_keep(l[k].il, l[k].e, to);   // before x's copy takes its slot
            ck(cudaMemcpyAsync(to, from, L.slot_bytes, cudaMemcpyDeviceToDevice, cs(st_)), "the expert cache");
            from = to;
            to = nullptr;
            ++k;
        } else {
            mirror_keep(x.il, x.e, from);
            from = nullptr;
        }
        --cached_;
    }
    sync_st("the expert cache");
    vmm_unmap(arena_, cut);
    if (cut > kTail) zero_vram(exp_ + end, kTail);
    size_t live_end = 0;
    for (const Layer& L : layers_) {
        if (L.trade < 0) continue;
        for (int e = 0; e < n_expert_; ++e)
            if (const uint8_t* s = L.slot[(size_t) e])
                live_end = std::max(live_end, (size_t) (s - exp_) + L.slot_bytes);
    }
    exp_at_ = std::min(live_end, end);
    staged_il_ = -1;
    ring_il_ = -1;
    drop_ring_next();
    if (was_all_cached != all_cached()) {
        invalidate_card_moe_graphs();
        if (was_all_cached && !all_cached()) {
            if (mmq_ && !h_stage_[0]) stage_pins();
            if (!swap_ && cached_ > 0 && opt_.expert_swaps != 0) start_swaps();
#if !defined(STRATA_GPU_METAL)
            if (h_bell_ && bell_retain_ && started_all_cached_ && !bell_evict_logged_) {
                bell_evict_logged_ = true;
                std::fprintf(stderr,
                             "strata-poly: elastic-KV evicted experts (%d/%d resident); retaining device-planned GPU "
                             "doorbell path\n",
                             cached_, n_moe_ * n_expert_);
            }
#endif
        }
    }
    if (!past.empty() && opt_.ram_experts_mib >= 0 && !pool_ && !bounded_pinned_) {
        if (soft_mmap_ || init_unbounded_cold_pool(true)) {
            std::vector<uint8_t> keep = ram_keep();
            std::lock_guard<std::mutex> l(swap_m_);
            kept_.swap(keep);
        }
    }
}

float* Engine::fbuf(size_t n) {
    float* p = scratch_ ? scratch_ + scratch_at_ : nullptr;
    scratch_at_ += (n + 63) & ~size_t(63);
    return p;
}

std::vector<std::pair<const uint8_t*, size_t>> Engine::model_views() const {
    return gg_ ? gg_->views() : std::vector<std::pair<const uint8_t*, size_t>>{};
}

int64_t Engine::meta_u(const char* key, int64_t fallback) const {
    const MetaValue* v = gg_ ? gg_->get(key) : nullptr;
    return v && v->is_num() ? (int64_t) v->u : fallback;
}

// A layer's tensor, under any of its names.  The draft block's are in the file it comes from.
const TensorInfo* Engine::tensor(int il, const char* name) const {
    const Shards& g = block_ && il >= n_layer_ ? *block_ : *gg_;
    if (const TensorInfo* t = g.find(blk(il, name))) return t;
    if (const Names* n = tensor_alias(name))
        for (const char* other : n->other)
            if (const TensorInfo* t = other ? g.find(blk(il, other)) : nullptr) return t;
    return nullptr;
}

// A value of the metadata of the model that `g` is a file of, under any of the names converters give it.
const MetaValue* Engine::meta_in(const Shards& g, const char* key) const {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return nullptr;
    const std::string pre = arch->s + ".";
    if (const MetaValue* v = g.get(pre + key)) return v;
    if (const Names* n = meta_alias(key))
        for (const char* other : n->other)
            if (const MetaValue* v = other ? g.get(pre + other) : nullptr) return v;
    return nullptr;
}

int Engine::shape_i(const char* key) const {
    const MetaValue* v = meta_in(*gg_, key);
    if (!v) throw std::runtime_error("the GGUF has no " + gg_->get("general.architecture")->s + "." + key);
    return (int) v->u;
}

float Engine::shape_f(const char* key) const {
    const MetaValue* v = meta_in(*gg_, key);
    if (!v) throw std::runtime_error("the GGUF has no " + gg_->get("general.architecture")->s + "." + key);
    return (float) v->f;
}

// What every architecture's file says of the model: its layers, its width, its vocabulary and its experts.
//
// The block that guesses a second token after the model's own is one more block after the model's.  It is the
// model's and not a file's: a file that leaves it out can take it from another file of the model (draft_model).
// One converter gives the block a token table or an output matrix of its own, which this engine does not run.
void Engine::load_shape() {
    const MetaValue* nextn = meta_in(*gg_, "nextn_predict_layers");
    n_layer_ = shape_i("block_count") - (nextn ? (int) nextn->u : 0);
    const bool ext_block_drafter = !opt_.draft_model.empty() && !dg_;
    if (opt_.draft && opt_.window != 1 && !ext_block_drafter) {
        const std::string probe = blk(n_layer_, "nextn.eh_proj.weight");
        if (dg_ && dg_->find(probe)) block_ = dg_.get();
        else if (nextn && nextn->u == 1 && gg_->find(probe)) block_ = gg_.get();
        else if (dg_)
            throw std::runtime_error(opt_.draft_model + " has no block that guesses ahead for this model: no tensor " +
                                     probe);
    }
    draft_ = block_ && !tensor(n_layer_, "nextn.embed_tokens.weight") &&
             !tensor(n_layer_, "nextn.shared_head_head.weight");
    if (!draft_) block_ = nullptr;
    block_layer_ = draft_;
    n_embd_ = shape_i("embedding_length");
    // a file without the key has as many tokens as its token table
    const MetaValue* vocab = meta_in(*gg_, "vocab_size");
    const TensorInfo* te = gg_->find("token_embd.weight");
    n_vocab_ = vocab ? (int) vocab->u : te && te->shape.size() == 2 ? (int) te->shape[1] : 0;
    rms_eps_ = shape_f("attention.layer_norm_rms_epsilon");
    n_expert_ = shape_i("expert_count");
    n_used_ = shape_i("expert_used_count");
    n_ff_exp_ = shape_i("expert_feed_forward_length");
    const MetaValue* shexp = meta_in(*gg_, "expert_shared_feed_forward_length");
    n_ff_shexp_ = shexp ? (int) shexp->u : n_ff_exp_;

    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported model: ") + what);
    };
    need(n_layer_ > 0 && n_embd_ > 0 && n_embd_ % 32 == 0 && n_vocab_ > 0, "bad block_count or embedding_length");
    need(n_used_ >= 1 && n_used_ <= kMaxUsed && n_used_ <= n_expert_, "bad expert_used_count");

    // a block from another file must be this model's: a pruned model's has fewer experts to choose among
    if (block_ && block_ != gg_.get()) {
        const TensorInfo* gate = tensor(n_layer_, "ffn_gate_inp.weight");
        if (!gate || gate->shape.size() != 2 || (int64_t) gate->shape[0] != n_embd_ ||
            (int64_t) gate->shape[1] != n_expert_)
            throw std::runtime_error(opt_.draft_model + " is not a file of this model: its block's router is " +
                                     (gate ? shape_of(*gate) : std::string("missing")) + ", the model's layers have [" +
                                     std::to_string(n_embd_) + ", " + std::to_string(n_expert_) + "]");
    }
}

// A MoE layer: its router and shared expert to VRAM, and its routed experts' places in the file, where they
// stay; fill_expert_cache() copies the ones VRAM has room for.  A file may keep an expert's gate and up in one
// tensor, the gate's rows first.
void Engine::load_moe(int il, bool shared) {
    Layer& L = layers_[(size_t) il];
    auto mat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(il, n), blk(il, n), a, b, kAnyMat); };
    L.moe = true;
    L.gate_inp = upload(tensor(il, "ffn_gate_inp.weight"), blk(il, "ffn_gate_inp.weight"), n_embd_, n_expert_,
                        router_bf16() ? kExactBF16 : kAnyMat);
    if (shared) {
        L.sh_gate = mat("ffn_gate_shexp.weight", n_embd_, n_ff_shexp_);
        L.sh_up = mat("ffn_up_shexp.weight", n_embd_, n_ff_shexp_);
        L.sh_down = mat("ffn_down_shexp.weight", n_ff_shexp_, n_embd_);
    }

    auto exps = [&](const char* n, int64_t n_in, int64_t rows) -> const TensorInfo& {
        const TensorInfo* t = tensor(il, n);
        if (!t) throw std::runtime_error("the GGUF has no tensor " + blk(il, n));
        if (t->shape.size() != 3 || (int64_t) t->shape[0] != n_in || (int64_t) t->shape[1] != rows ||
            (int64_t) t->shape[2] != n_expert_)
            throw std::runtime_error(t->name + " is " + shape_of(*t) + ", expected [" + std::to_string(n_in) + ", " +
                                     std::to_string(rows) + ", " + std::to_string(n_expert_) + "]");
        return *t;
    };
    const TensorInfo& td = exps("ffn_down_exps.weight", n_ff_exp_, n_embd_);
    L.d_type = td.type;
    L.d_bytes = home(td).payload(td) / (size_t) n_expert_;
    L.exp_down = home(td).data(td);
    if (tensor(il, "ffn_gate_up_exps.weight")) {
        const TensorInfo& gu = exps("ffn_gate_up_exps.weight", n_embd_, 2 * n_ff_exp_);
        L.gu_type = gu.type;
        L.gu_stride = home(gu).payload(gu) / (size_t) n_expert_;
        L.gu_bytes = L.gu_stride / 2;
        L.exp_gate = home(gu).data(gu);
        L.exp_up = L.exp_gate + L.gu_bytes;
        L.u_type = L.gu_type;
        L.u_bytes = L.gu_bytes;
        L.u_stride = L.gu_stride;
    } else {
        const TensorInfo& tg = exps("ffn_gate_exps.weight", n_embd_, n_ff_exp_);
        const TensorInfo& tu = exps("ffn_up_exps.weight", n_embd_, n_ff_exp_);
        L.gu_type = tg.type;
        L.gu_stride = L.gu_bytes = home(tg).payload(tg) / (size_t) n_expert_;
        L.u_type = tu.type;
        L.u_stride = L.u_bytes = home(tu).payload(tu) / (size_t) n_expert_;
        L.exp_gate = home(tg).data(tg);
        L.exp_up = home(tu).data(tu);
        // up starts gu_bytes into a slot, which keeps every slot's blocks at 8 bytes (see the slot sizes)
        if (L.mixed() && L.gu_bytes % 8 != 0)
            throw std::runtime_error(tg.name + " and " + tu.name + " have different types and the gate of an expert is "
                                     + std::to_string(L.gu_bytes) + " bytes, not a multiple of 8");
    }
    L.gu_step = L.gu2();
    if (L.mixed() || L.gu_step % 16 != 0) {   // Flint NanoPlus: 335,872 + 270,336 bytes, whole blocks of neither IQ2_S (82) nor IQ2_XXS (66); 16B for cp.async
        const size_t unit = std::lcm(std::lcm(type_block_bytes(L.gu_type), type_block_bytes(L.u_type)),
                                     size_t(16));
        L.gu_step = (L.gu_step + unit - 1) / unit * unit;
    }
    // NVFP4 experts converted from NVIDIA's checkpoints carry each expert's global scale of gate, up and down
    // (llama.cpp's ffn_*_exps_s).  Gate's and up's go on their products ahead of the activation (ExpertScales),
    // down's on the expert's weight in its token's sum.  Only NVFP4's: Gemma 4's ffn_down_exps.scale is its own.
    const bool nv = L.gu_type == kTypeNVFP4 || L.u_type == kTypeNVFP4 || L.d_type == kTypeNVFP4;
    if (nv && !joined_scales_ && tensor(il, "ffn_gate_up_exps.scale"))
        throw std::runtime_error(blk(il, "ffn_gate_up_exps.scale: NVFP4 scales of a joined gate and up are not supported"));
    // A projection of another type in the same layer has none (Qwen3.6 NVFP4-MTP-HQ: some ups are Q4_K).
    const auto one = [&](const char* n, uint32_t type, Dev& d, std::vector<float>& h) {
        const TensorInfo* t = tensor(il, n);
        h.clear();
        if ((type != kTypeNVFP4 && !joined_scales_) || !t) return;
        if (t->type != kTypeF32) throw std::runtime_error(t->name + " is not F32");
        d = upload(t, blk(il, n), n_expert_, 1, kF32);
        h.resize((size_t) n_expert_);
        std::memcpy(h.data(), home(*t).data(*t), h.size() * sizeof(float));
    };
    if (joined_scales_ && tensor(il, "ffn_gate_up_exps.weight")) {
        // one scale an expert on the joined product: its gate's and its up's
        one("ffn_gate_up_exps.scale", L.gu_type, L.s_gate, L.h_s_gate);
        L.s_up = L.s_gate;
        L.h_s_up = L.h_s_gate;
    } else {
        one("ffn_gate_exps.scale", L.gu_type, L.s_gate, L.h_s_gate);
        one("ffn_up_exps.scale", L.u_type, L.s_up, L.h_s_up);
    }
    one("ffn_down_exps.scale", L.d_type, L.s_down, L.h_s_down);
    std::string err;
    if (!cpu_expert_types_ok((int) L.gu_type, (int) L.d_type, n_embd_, n_ff_exp_, err) ||
        !cpu_expert_types_ok((int) L.u_type, (int) L.d_type, n_embd_, n_ff_exp_, err))
        throw std::runtime_error(blk(il, "ffn_*_exps.weight: ") + err);
    L.slot.assign((size_t) n_expert_, nullptr);
    ++n_moe_;
}

PolyEngineAbiLayout Engine::core_abi_layout() const noexcept {
    const char* const base = reinterpret_cast<const char*>(this);
    return {
        poly_options_abi_layout(opt_),
        sizeof(Layer),
        sizeof(Stats),
        sizeof(Engine),
        static_cast<size_t>(reinterpret_cast<const char*>(&opt_) - base),
        static_cast<size_t>(reinterpret_cast<const char*>(&dg_) - base),
        static_cast<size_t>(reinterpret_cast<const char*>(&split_) - base),
    };
}

template <size_t OptSize, uint32_t Rev>
void verify_poly_options_abi(const PolyOptionsAbiLayout& tu_layout, const char* tu_name) {
    const Options ref{};
    const PolyOptionsAbiLayout core = poly_options_abi_layout(ref);
    if (tu_layout.opt_size != core.opt_size || tu_layout.kv_off != core.kv_off ||
        tu_layout.draft_off != core.draft_off || tu_layout.draft_model_off != core.draft_model_off ||
        tu_layout.attn_requant_off != core.attn_requant_off || tu_layout.batch_off != core.batch_off) {
        throw std::logic_error(std::string("strata-poly ABI mismatch in ") + (tu_name ? tu_name : "unknown") +
                               ": Options layout differs from engine.cpp (stale incremental build; rebuild cleanly)");
    }
}

template <size_t OptSize, size_t LayerSize, size_t StatsSize, size_t EngSize, uint32_t Rev>
void verify_poly_engine_abi(const Engine* self, const PolyEngineAbiLayout& tu_layout, const char* tu_name) {
    verify_poly_options_abi<OptSize, Rev>(tu_layout.opt, tu_name);
    if (!self) return;
    const PolyEngineAbiLayout core = self->core_abi_layout();
    if (tu_layout.layer_size != core.layer_size || tu_layout.stats_size != core.stats_size ||
        tu_layout.eng_size != core.eng_size || tu_layout.eng_opt_off != core.eng_opt_off ||
        tu_layout.eng_dg_off != core.eng_dg_off || tu_layout.eng_split_off != core.eng_split_off) {
        throw std::logic_error(std::string("strata-poly ABI mismatch in ") + (tu_name ? tu_name : "unknown") +
                               ": Engine layout differs from engine.cpp (stale incremental build; rebuild cleanly)");
    }
}

template void verify_poly_options_abi<sizeof(Options), kPolyEngineAbiRev>(const PolyOptionsAbiLayout&, const char*);
template void verify_poly_engine_abi<sizeof(Options), sizeof(Layer), sizeof(Stats), sizeof(Engine),
                                     kPolyEngineAbiRev>(const Engine*, const PolyEngineAbiLayout&, const char*);

// The engine for a model file: its general.architecture says which.
std::unique_ptr<Engine> Engine::open(const Options& o) {
    const Shards file(o.model, o.shards, !o.ple_gguf.empty());
    const MetaValue* arch = file.get("general.architecture");
    const std::string name = arch ? arch->s : std::string();
    // Clover is a qwen35moe model trained to also guess a block of tokens at once (Qwen35)
    const bool qwen35 = name == "qwen35moe" || name == "clover_moe";
    const bool qwen4 = name == "qwen4exp";
    if (!o.ple_gguf.empty() && !qwen4)
        throw std::runtime_error("--ple-gguf is supported only for qwen4exp; this is a '" + name + "' model");
    if (o.kv_format == KvFmt::kQ8_0 && !qwen35 && !qwen4 && name != "kolibri1" && name != "flint" && name != "lfm2moe" &&
        name != "laguna" && name != "inkling2_loop" &&
        name != "inkling2")
        throw std::runtime_error("--kv q8_0 is supported for qwen35moe, qwen4exp, kolibri1, flint, lfm2moe, laguna and "
                                 "Inkling 2 models in v1; this is a '" + name + "' model");
    // q4_0 is Qwen35's, Qwen4's and Inkling 2's (the other architectures read a q8_0 cache, not this one, and would
    // run fp16 without a word)
    if (o.kv_format == KvFmt::kQ4_0 && !qwen35 && !qwen4 && name != "inkling2_loop" && name != "inkling2")
        throw std::runtime_error("--kv q4_0 is supported for qwen35moe, qwen4exp and Inkling 2 models in v1; this is a '" +
                                 name + "' model");
    // --kv-resident streams the attention caches from host RAM: Qwen35's and Qwen4's (kv_stage_, the pinned rows)
    if (o.kv_resident > 0 && !qwen35 && !qwen4)
        throw std::runtime_error("--kv-resident is supported for qwen35moe and qwen4exp models in v1; this is a '" +
                                 name + "' model");
#if defined(STRATA_GPU_METAL)
    // --kv-resident host-PCIe cache streaming is for discrete GPUs (UMA shares host/GPU memory)
    if (o.kv_resident > 0)
        throw std::runtime_error("--kv-resident is not supported on Metal unified memory");
#endif
    // Inkling 2: the inkling2_loop files llama.cpp runs, or Unsloth's own layout of the same weights ("inkling2")
    const bool inkling = name == "inkling2_loop" || name == "inkling2";
    if (o.basinkv) {
        if (!qwen35 && !qwen4 && !inkling)
            throw std::runtime_error("--basinkv is supported for qwen35moe / clover_moe / qwen4exp / inkling2 models in v1; this is a '" +
                                     name + "' model");
        if (!basinkv_gpu_available())
            throw std::runtime_error("--basinkv is not supported on this backend (requires CUDA or HIP)");
        if (o.kv_resident > 0)
            throw std::runtime_error("--basinkv cannot be combined with --kv-resident");
        if (o.kv_format != KvFmt::kFp16 && o.kv_format != KvFmt::kAuto)
            throw std::runtime_error("--basinkv uses its own FP16 hot slab + quantized host tier; omit --kv (use "
                                     "--basinkv-kv-quant int8|wht_int4)");
        if (o.batch < 0)
            throw std::runtime_error("--basinkv requires --batch >= 0");
        if (inkling && !o.draft_model.empty())
            throw std::runtime_error("--basinkv does not yet support --draft-model on Inkling 2");
        if (o.basinkv_resident < 256 || (o.basinkv_resident % 256) != 0)
            throw std::runtime_error("--basinkv-resident must be a multiple of 256 and >= 256");
        if (o.basinkv_cap < 1 || o.basinkv_cap > 64)
            throw std::runtime_error("--basinkv-cap must be between 1 and 64");
        (void) basinkv_parse_index_mode(o.basinkv_index);
        (void) basinkv_parse_host_quant(o.basinkv_kv_quant);
        if (!std::isfinite(o.basinkv_alpha) || (o.basinkv_alpha >= 0.f && o.basinkv_alpha > 1.f))
            throw std::runtime_error("--basinkv-alpha must be < 0 (auto) or in [0, 1]");
        if (!std::isfinite(o.basinkv_beta) || o.basinkv_beta < 0.f)
            throw std::runtime_error("--basinkv-beta must be >= 0");
        if (o.basinkv_qsa && !qwen4)
            throw std::runtime_error("--basinkv-qsa is supported only for Qwen4 (qwen4exp) models; this is a '" +
                                     name + "' model");
    } else if (o.basinkv_qsa) {
        throw std::runtime_error("--basinkv-qsa requires --basinkv");
    }
    if (o.kv_format == KvFmt::kFp8 && !inkling)
        throw std::runtime_error("--kv fp8 is Inkling 2's; this is a '" + name + "' model");
    if (o.kv_format == KvFmt::kNvfp4) {
        if (!qwen4)
            throw std::runtime_error("--kv nvfp4 is only supported for Qwen4 (qwen4exp) models; this is a '" + name +
                                     "' model");
#if defined(STRATA_GPU_METAL)
        throw std::runtime_error("--kv nvfp4 requires an NVIDIA CUDA SM80+ GPU; it is not supported on Metal");
#elif defined(STRATA_USE_HIP)
        throw std::runtime_error("--kv nvfp4 requires an NVIDIA CUDA SM80+ GPU; it is not supported on AMD HIP");
#elif defined(STRATA_GPU_SYCL)
        throw std::runtime_error("--kv nvfp4 requires an NVIDIA CUDA SM80+ GPU; it is not supported on Intel SYCL");
#else
        int dev = 0, major = 0, minor = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess)
            throw std::runtime_error("--kv nvfp4 requires an NVIDIA CUDA SM80+ GPU (failed to query active CUDA device)");
        if (major < 8)
            throw std::runtime_error("--kv nvfp4 requires an NVIDIA Ampere or newer GPU (SM80+); detected SM " +
                                     std::to_string(major) + "." + std::to_string(minor));
#endif
    }
    // int8 and int8k are Gemma 4's: their readers are not the arithmetic q8_0's are, so a model takes one
    // family or the other rather than a choice between them.
    if (name != "gemma4" && (o.kv_format == KvFmt::kInt8 || o.kv_format == KvFmt::kInt8K))
        throw std::runtime_error("--kv int8 and --kv int8k are Gemma 4's; for a qwen35moe or kolibri1 model use "
                                 "--kv q8_0 (this is a '" + name + "' model)");
    // route_cached(): the engine's is qwen35moe's/qwen4exp's router (softmax weights); Inkling 2 has its own
    if (o.cache_bias > 0.f && !qwen35 && !qwen4 && !inkling)
        throw std::runtime_error("--cache-bias is supported for qwen35moe, qwen4exp and Inkling 2 models; this is a '" +
                                 name + "' model");
    const bool gemma4 = name == "gemma4";
    if ((!o.attn_requant.empty() || o.loop_bf16) && !inkling)
        throw std::runtime_error("--attn-requant and --loop-bf16 are Inkling 2's; this is a '" + name + "' model");
    if (o.prompt_int8 >= 0 && !inkling && !gemma4 && !qwen4)
        throw std::runtime_error("--prompt-int8 / --no-prompt-int8 are supported for Inkling 2, Gemma 4 and Qwen4 models; this is a '" + name + "' model");
    if ((o.loopcd_hidden != 0.f || o.loopcd_set) && !inkling && !(qwen4 && !o.loop_adapter.empty()))
        throw std::runtime_error("--loopcd-hidden requires Inkling 2 or Qwen4 with --loop-adapter; this is a '" + name + "' model");
    if (!std::isfinite(o.loopcd_hidden) || o.loopcd_hidden < 0.f || o.loopcd_hidden > 1.f)
        throw std::runtime_error("--loopcd-hidden must be between 0 and 1");
    if ((!o.loop_adapter.empty() || o.loop_passes > 0 || !o.loopcd_ref.empty()) && !qwen4)
        throw std::runtime_error("--loop-adapter, --loop-passes and --loopcd-ref are Qwen4's (qwen4exp); this is a '" + name + "' model");
    if (o.loop_passes < 0)
        throw std::runtime_error("--loop-passes must be >= 1");
    if ((o.loop_passes > 0 || !o.loopcd_ref.empty()) && o.loop_adapter.empty())
        throw std::runtime_error("--loop-passes and --loopcd-ref require --loop-adapter");
    if (!o.loopcd_ref.empty() && o.loopcd_ref != "first" && o.loopcd_ref != "prev")
        throw std::runtime_error("--loopcd-ref takes 'first' or 'prev'");
#if defined(STRATA_GPU_METAL)
    if (!o.loop_adapter.empty())
        throw std::runtime_error("--loop-adapter is currently supported on CUDA and HIP builds");
#endif
    if (o.expert_gpu >= 0 && (!inkling || !o.layer_split.empty()))
        throw std::runtime_error("--expert-gpu is Inkling 2's, on one card beside it (no --layer-split); this is a '" +
                                 name + "' model");
    if (!o.attn_requant.empty() && o.attn_requant != "q4_0" && o.attn_requant != "q5_0" &&
        o.attn_requant != "iq4_nl" && o.attn_requant != "q5_k" && o.attn_requant != "q6_k")
        throw std::runtime_error("--attn-requant takes q4_0, q5_0, q5_k, q6_k or iq4_nl");
    const auto make = [&]() -> std::unique_ptr<Engine> {
        if (name == "glm5-next" || name == "glm5next") return std::make_unique<Glm5Next>();   // Unsloth: no hyphen
        if (qwen35) return std::make_unique<Qwen35>();
        if (name == "gemma4") return std::make_unique<Gemma4>();
        if (name == "deepseek4") return std::make_unique<DeepSeek4>();
        if (name == "lfm2moe") return std::make_unique<Lfm2Moe>();
        if (name == "flint") return std::make_unique<Flint>();
        if (name == "kolibri1") return std::make_unique<Kolibri1>();
        if (inkling) return std::make_unique<Inkling2>();
#if defined(STRATA_GPU_SYCL)
        // Qwen4's kernels (qwen4.cu, dflash2_poly.cu) are not on SYCL yet: said here, not at its first kernel
        if (qwen4) throw std::runtime_error(o.model + " is a Qwen4 ('qwen4exp') model, which the SYCL build does not run yet");
#else
        if (qwen4) return std::make_unique<Qwen4>();
#endif
#if !defined(STRATA_GPU_METAL)
        if (name == "laguna") return std::make_unique<Laguna>();
#endif
        throw std::runtime_error(o.model + " is a '" + name + "' model, which this engine does not run");
    };
    int cards = 1, devices = 1;
    const std::vector<int>& dev_ids = device_ids();
    devices = (int) dev_ids.size();
    if (dev_ids.empty() && !o.layer_split.empty()) ck(cudaGetDeviceCount(&devices), "cudaGetDeviceCount");
    devices = std::max(devices, 1);
    if (!dev_ids.empty()) ck(cudaSetDevice(dev_ids[0]), "cudaSetDevice");   // the engine's first device
    // Configure the process-global NVML reader BEFORE layer_starts() so `--layer-split auto --vram-physical`
    // sizes splits from physical VRAM on first load and non-physical opens never inherit a stale reader.
    const bool want_physical = resolve_vram_physical_opt(o.vram_physical);
    struct OpenPhysicalGuard {
        bool installed = false;
        ~OpenPhysicalGuard() {
            if (installed && vram_physical_owners().load(std::memory_order_relaxed) == 0)
                vram_physical_reader().store(nullptr, std::memory_order_relaxed);
        }
    } open_phys_guard;
    if (want_physical) {
#if defined(STRATA_POLY_VRAM_NVML)
        int dev = 0;
        size_t f = 0, t = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && nvml_card_memory(dev, f, t)) {
            vram_physical_reader().store(&nvml_current_free, std::memory_order_relaxed);
            open_phys_guard.installed = true;
        }
#endif
    } else if (vram_physical_owners().load(std::memory_order_relaxed) == 0) {
        vram_physical_reader().store(nullptr, std::memory_order_relaxed);
    }
    cards = o.layer_split.empty() ? 1 : devices;
    // STRATA_POLY_CARDS=N: a split's N parts on the devices there are, in turn, so that a split is tried on one card
    if (const char* v = std::getenv("STRATA_POLY_CARDS"); v && !o.layer_split.empty()) cards = std::max(1, std::atoi(v));
    std::vector<int> starts;
    bool swap = false;   // "auto" put the first layers on the second device (layer_starts())
    if (cards > 1) {
        const MetaValue* blocks = file.get(name + ".block_count");
        const MetaValue* nextn = file.get(name + ".nextn_predict_layers");
        if (!blocks) throw std::runtime_error("the GGUF has no " + name + ".block_count");
        // Inkling 2's loop runs on one card: a later pass of it runs the core's layers again (Inkling2::next_layer())
        int keep_lo = 0, keep_hi = 0, loop_runs = 1;
        if (inkling) {
            const auto get_key = [&](const char* k1, const char* k2) -> const MetaValue* {
                if (const MetaValue* v = file.get(name + "." + k1)) return v;
                if (const MetaValue* v = file.get(name + "." + k2)) return v;
                return nullptr;
            };
            const MetaValue* lo = get_key("loop.start", "loop.core_start");
            const MetaValue* hi = get_key("loop.end", "loop.core_end");
            const MetaValue* count = get_key("loop.count", "num_loops");
            if (!lo || !hi) throw std::runtime_error("unsupported model: no " + name + ".loop.start and .loop.end");
            keep_lo = (int) lo->u;
            keep_hi = (int) hi->u;
            loop_runs = count ? (int) count->u : 1;
        } else if (qwen4 && !o.loop_adapter.empty()) {
            const Qwen4LoopConfig lcfg = load_qwen4_loop_config(o.loop_adapter);
            keep_lo = lcfg.core_start;
            keep_hi = lcfg.core_end;
            loop_runs = o.loop_passes > 0 ? o.loop_passes : lcfg.num_passes;
        }
        int was = 0;
        ck(cudaGetDevice(&was), "cudaGetDevice");
        starts = layer_starts(o.layer_split, file, (int) blocks->u - (nextn ? (int) nextn->u : 0), cards, keep_lo,
                              keep_hi, loop_runs, &swap);
        ck(cudaSetDevice(was), "cudaSetDevice");
    }
    if (starts.empty()) {
        std::unique_ptr<Engine> engine = make();
        engine->load(o);
        return engine;
    }

    // a card after another, each with the next run of layers; the last one has the output and the draft block
    std::vector<int> stage_caps = o.stage_vram_pool_mib;
    if (stage_caps.empty()) {
        if (const char* v = std::getenv("STRATA_POLY_STAGE_POOL_MIB"); v && *v) {
            for (const char* p = v; *p;) {
                char* end = nullptr;
                const long m = std::strtol(p, &end, 10);
                if (end == p || m < 0) break;
                stage_caps.push_back((int) m);
                p = (*end == ',') ? end + 1 : end;
            }
        }
    }
    std::vector<int> split_devs;
    split_devs.reserve(starts.size());
    for (size_t k = 0; k < starts.size(); ++k) {
        split_devs.push_back(device_at(swap ? 1 - (int) k : (int) k, devices));
    }
    std::unique_ptr<Engine> first;
    Engine* prev = nullptr;
    for (size_t k = 0; k < starts.size(); ++k) {
        std::unique_ptr<Engine> e = make();
        const bool last = k + 1 == starts.size();
        Options so = o;
        if (!last) {
            so.draft = false;
            if (!inkling) so.draft_model.clear();
        }
        if (first) {
            so.window = first->opt_.window;   // every card's windows are the first one's
            e->workers_ = first->workers_;
        } else {
            e->split_devices_ = split_devs;
        }
        e->lo_ = starts[k];
        e->end_ = last ? -1 : starts[k + 1];
        e->split_ = true;
        if (k < stage_caps.size() && stage_caps[k] > 0) {
            e->stage_pool_bytes_ = (size_t) stage_caps[k] << 20;
        }
        ck(cudaSetDevice(split_devs[k]), "cudaSetDevice");
        try {
            e->load(so);
        } catch (const std::runtime_error& err) {
            throw std::runtime_error("card " + std::to_string(k) + ": " + err.what());
        }
        Engine* at = e.get();
        if (prev) prev->next_ = std::move(e);
        else first = std::move(e);
        prev = at;
    }
    ck(cudaSetDevice(device_at(0, devices)), "cudaSetDevice");
    for (Engine* e = first.get(); e; e = e->next_.get()) {
        OnCard here(e->device_, e->split_);
        e->on_loaded();
    }
    int k = 0;
    for (const Engine* e = first.get(); e; e = e->next_.get(), ++k)
        std::fprintf(stderr, "strata-poly: layers %d to %d on card %d: %d of %d routed experts in VRAM (%.1f GiB)\n",
                     e->lo_, e->hi_ - 1, swap ? e->device_ : k, e->cached_, e->n_moe_ * e->n_expert_,
                     double(e->exp_at_) / double(1ull << 30));
    if (first && first->split_elastic_) {
        const std::vector<StageKvCeiling> ceilings = first->kv_ceilings();
        if (!ceilings.empty()) {
            const int64_t coord = ceilings[0].coordinated_tokens;
            const int n_seq = first->sequences();
            std::fprintf(stderr, "strata-poly: split elastic KV ceiling: %lld tokens across %d sequence%s\n",
                         (long long) coord, n_seq, n_seq == 1 ? "" : "s");
            for (const StageKvCeiling& c : ceilings) {
                std::fprintf(stderr,
                             "strata-poly:   stage %d (card %d, layers %d..%d): max %lld tokens "
                             "(%.1f MiB KV for %lld coord tokens, %.1f MiB elastic headroom)\n",
                             c.stage, c.device, c.lo_layer, c.hi_layer - 1, (long long) c.max_tokens,
                             (double) c.kv_bytes_for_coord / 1048576.0, (long long) c.coordinated_tokens,
                             (double) c.spare_bytes / 1048576.0);
            }
        }
    }
    return first;
}

// The file a tensor is in.
const Shards& Engine::home(const TensorInfo& t) const {
    return block_ && gg_->find(t.name) != &t ? *block_ : *gg_;
}

// A tensor to VRAM.  It goes as the file has it when the kernels compute with that type.  Otherwise it is
// converted on the way: to F32 where a kernel reads floats, to BF16 for a matrix.  `fix` is applied to every
// value, which also takes the float path.  While dense_ is null the call only adds up the arena (load() runs the
// model's tensors through twice).
Dev Engine::upload(const TensorInfo* t, const std::string& name, int64_t n_in, int64_t n_out, Want want,
                   float (*fix)(float)) {
    Dev d = upload_as(t, name, n_in, n_out, want, fix);
    d.scale = global_scale(*t);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    const bool is_custom_mat = (d.type == hc_fp8::kTypeHcFp8);
#else
    const bool is_custom_mat = false;
#endif
    if (dense_ && d.type != kTypeF32 && d.type != kTypeBF16 && !is_custom_mat) mats_.push_back(d);   // (the second pass's)
    return d;
}

// An NVFP4 matrix converted from NVIDIA's checkpoints has its global scale beside it, "<name>.scale" for
// "<name>.weight" (llama.cpp's *_s tensors, which multiply the product): about 1e-4, so it cannot go into the
// blocks' E4M3 scales.  1 for any other matrix.
float Engine::global_scale(const TensorInfo& t) const {
    static const std::string w = ".weight";
    if (t.type != kTypeNVFP4 || t.name.size() <= w.size() ||
        t.name.compare(t.name.size() - w.size(), w.size(), w) != 0)
        return 1.0f;
    const TensorInfo* s = home(t).find(t.name.substr(0, t.name.size() - w.size()) + ".scale");
    if (!s || s->type != kTypeF32 || s->elements() != 1) return 1.0f;
    float v;
    std::memcpy(&v, home(*s).data(*s), sizeof v);
    return v;
}

bool Engine::exact_bf16(const TensorInfo* t) const {
    if (!t || t->type != kTypeF32) return false;
    const uint32_t* v = (const uint32_t*) home(*t).data(*t);
    for (size_t i = 0, n = (size_t) t->elements(); i < n; ++i)
        if (v[i] & 0xffffu) return false;
    return true;
}

Dev Engine::upload_as(const TensorInfo* t, const std::string& name, int64_t n_in, int64_t n_out, Want want,
                      float (*fix)(float)) {
    if (!t) throw std::runtime_error("the GGUF has no tensor " + name);
    if (want == kExactBF16 && (fix || !exact_bf16(t))) want = kAnyMat;
    const uint64_t rest = t->elements() / std::max<uint64_t>(t->shape[0], 1);
    if ((int64_t) t->shape[0] != n_in || (int64_t) rest != n_out)
        throw std::runtime_error(t->name + " is " + shape_of(*t) + ", expected [" + std::to_string(n_in) + ", " +
                                 std::to_string(n_out) + "]");
    const size_t bytes = home(*t).payload(*t), count = (size_t) t->elements();
    // Once the matrix is on the card the CPU does not read it again: its pages leave the working set when this
    // returns.  Left until the end of the load, they and the experts the card took were the process's peak, 15 GB
    // of Qwen3.6 UD-Q3_K_M's 15.9 at any VRAM.
    struct Drop {
        const uint8_t* p;
        size_t n;
        ~Drop() {
            if (p) drop_pages(p, n);
        }
    } drop{dense_ ? (const uint8_t*) home(*t).data(*t) : nullptr, bytes};
    if (want == kGuessMat && !fix && n_in % type_block_values(guess_type_) == 0 && type_converts(t->type)) {
        const size_t row = strata::quant::row_bytes((int) guess_type_, n_in), out = row * (size_t) n_out;
        const Dev d{dense_ ? dense_ + dense_at_ : nullptr, guess_type_, (int) n_in, (int) n_out};
        void (*quantize)(const float*, void*, int64_t) = guess_type_ == 6    ? strata::quant::quantize_q5_0_ref
                                                         : guess_type_ == 13 ? strata::quant::quantize_q5_K_ref
                                                         : guess_type_ == 14 ? strata::quant::quantize_q6_K_ref
                                                         : guess_type_ == 20 ? strata::quant::quantize_iq4_nl_ref
                                                                             : strata::quant::quantize_q4_0_ref;
        dense_at_ += pad(out) + kTail;
        if (!dense_) return d;
        if (dense_at_ > dense_bytes_) throw std::logic_error("the dense arena is too small for " + t->name);
        // a few thousand rows at a time, to floats and to Q4_0, on threads of their own: the engine's are not
        // started yet
        const size_t in_row = bytes / (size_t) n_out, rows = 4096;
        std::vector<uint8_t> q(out);
        std::vector<float> f(rows * (size_t) n_in);
        const uint8_t* src = (const uint8_t*) home(*t).data(*t);
        Workers pool(std::max(1u, std::thread::hardware_concurrency() / 2));
        for (size_t r0 = 0; r0 < (size_t) n_out; r0 += rows) {
            const size_t m = std::min(rows, (size_t) n_out - r0);
            pool.run((int) ((m + 255) / 256), [&](int k) {
                const size_t a = (size_t) k * 256, b = std::min(m, a + 256);
                type_to_floats(t->type, src + (r0 + a) * in_row, f.data() + a * n_in, (int64_t) ((b - a) * n_in));
                quantize(f.data() + a * n_in, q.data() + (r0 + a) * row, (int64_t) ((b - a) * n_in));
            });
        }
        h2d(d.p, q.data(), out);
#if defined(STRATA_GPU_METAL)
        if (opt_.metal_balanced) drop_file_pages(src, bytes);
#endif
        return d;
    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (want == kHcFp8) {
        if (hc_fp8_on_ && !fix && (n_in % 32) == 0 && hc_fp8::source_type_eligible(t->type) &&
            (t->type == kTypeF32 || type_converts(t->type))) {
            const size_t out = hc_fp8::packed_bytes(n_out, n_in);
            const Dev d{dense_ ? dense_ + dense_at_ : nullptr, hc_fp8::kTypeHcFp8, (int) n_in, (int) n_out};
            dense_at_ += pad(out) + kTail;
            if (!dense_) return d;
            if (dense_at_ > dense_bytes_) throw std::logic_error("the dense arena is too small for " + t->name);
            const size_t in_row = bytes / (size_t) n_out;
            const size_t chunk_rows = 2048;
            std::vector<uint8_t> packed(out, 0);
            uint8_t* dst_codes = packed.data();
            float* dst_scales = hc_fp8::weight_scales_mut(packed.data(), n_out, n_in);
            std::vector<float> f(std::min<size_t>(chunk_rows, (size_t) n_out) * (size_t) n_in);
            const uint8_t* src = (const uint8_t*) home(*t).data(*t);
            Workers pool(std::max(1u, std::thread::hardware_concurrency() / 2));
            for (size_t r0 = 0; r0 < (size_t) n_out; r0 += chunk_rows) {
                const size_t m = std::min(chunk_rows, (size_t) n_out - r0);
                pool.run((int) ((m + 63) / 64), [&](int k) {
                    const size_t a = (size_t) k * 64;
                    const size_t b = std::min(m, a + 64);
                    const size_t nr = b - a;
                    float* fdst = f.data() + a * (size_t) n_in;
                    if (t->type == kTypeF32) {
                        std::memcpy(fdst, src + (r0 + a) * in_row, nr * in_row);
                    } else {
                        type_to_floats(t->type, src + (r0 + a) * in_row, fdst, (int64_t) (nr * (size_t) n_in));
                    }
                    hc_fp8::quantize_rows_host(fdst, (int64_t) nr, n_in,
                                               dst_codes + (r0 + a) * (size_t) n_in,
                                               dst_scales + (r0 + a));
                });
            }
            h2d(d.p, packed.data(), out);
            ++hc_fp8_count_;
            hc_fp8_orig_bytes_ += bytes;
            hc_fp8_packed_bytes_ += out;
            return d;
        }
        want = kAnyMat;
    }
#else
    if (want == kHcFp8) want = kAnyMat;
#endif
    const bool as_is = !fix && ((t->type == kTypeF32 && want != kExactBF16) ||
                                (want != kF32 && t->type == kTypeBF16) ||
                                (want == kAnyMat && kernels::native_mmvq_supported((int) t->type)));
    const uint32_t type = as_is ? t->type : want == kF32 ? kTypeF32 : kTypeBF16;
    const size_t out = as_is ? bytes : count * (type == kTypeF32 ? sizeof(float) : sizeof(uint16_t));
    if (type == kTypeBF16) bf16_max_ = std::max(bf16_max_, count);
    const Dev d{dense_ ? dense_ + dense_at_ : nullptr, type, (int) n_in, (int) n_out};
    dense_at_ += pad(out) + kTail;
    if (!dense_) return d;
    if (dense_at_ > dense_bytes_) throw std::logic_error("the dense arena is too small for " + t->name);
    if (as_is) {
        h2d(d.p, home(*t).data(*t), bytes);
#if defined(STRATA_GPU_METAL)
        if (opt_.metal_balanced) drop_file_pages(home(*t).data(*t), bytes);
#endif
        return d;
    }

    std::vector<float> f(count);
    if (t->type == kTypeF32) std::memcpy(f.data(), home(*t).data(*t), bytes);
    else if (type_converts(t->type)) type_to_floats(t->type, home(*t).data(*t), f.data(), (int64_t) count);
    else throw std::runtime_error(t->name + " is " + shape_of(*t) + ", a type this engine cannot read");
#if defined(STRATA_GPU_METAL)
    if (opt_.metal_balanced) drop_file_pages(home(*t).data(*t), bytes);
#endif
    if (fix)
        for (float& v : f) v = fix(v);
    if (type == kTypeF32) {
        h2d(d.p, f.data(), out);
        return d;
    }
    std::vector<uint16_t> h(count);
    for (size_t i = 0; i < count; ++i) h[i] = bf16_of(f[i]);
    h2d(d.p, h.data(), out);
    return d;
}

int64_t Engine::vram_free_mib() const {
    OnCard here(device_, split_);
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    if (vram_physical_) free_b = sizing_free_bytes(free_b);   // --vram-physical: the card's own free VRAM (NVML)
    const int64_t mib = (int64_t) (free_b >> 20);
    return next_ ? std::min(mib, next_->vram_free_mib()) : mib;
}

// Experts go to VRAM by use per byte when there are counts, the profile's and this run's, and otherwise the same
// number from every layer.
//
// The cache takes what is free but for a reserve.  What the engine allocates after it comes out of the reserve:
// the recorded launches and a library's work space took 180 MiB of an 8 GB card in the first request.  Unless the
// caller names it, the reserve is a thirty-second of the card, between 256 and 768 MiB (mind_vram() keeps what is
// free near half of it later), or a sixteenth when the machine's RAM is within 5 GiB of the model's files
// (default_reserve_mib()).  Under Windows a card that is asked for more than it has does not refuse: memory
// moves to the system's, and an answer came at 13 tokens/s where it comes at 30.
//
// The line was 4 GiB while the two staging chunks held 1 GiB of pinned memory by now; they hold 128 MiB, and
// the line moved with them, so that the same PC in the same state keeps the reserve it had.
Engine::PostCacheVramBreakdown Engine::post_cache_vram_breakdown() const {
    PostCacheVramBreakdown bd{};
    bd.extra = extra_vram_bytes_;
    if (!post_cache_budget_) return bd;
    bool dmtp_on = false;
#if !defined(STRATA_GPU_METAL)
    {
        const char* env_dir = std::getenv("STRATA_POLY_DMTP_DIR");
        const bool has_dmtp_dir = !opt_.dmtp_dir.empty() || (env_dir && *env_dir);
        dmtp_on = has_dmtp_dir && opt_.draft && opt_.window > 1 && !split_ && opt_.batch == 0;
    }
#endif
    if (opt_.graphs && !opt_.dump) {
        // Solo / window CUDA graphs captured after load() (Basalt 096440a1 / #1461):
        // ~48 MiB base for solo pass graphs, +32 MiB when drafting (MTP / DFlash2 / DMTP), +64 MiB for batched steps.
        bd.graphs = size_t(48) << 20;
        if (draft_ || block_guess_ || !opt_.draft_model.empty() || dmtp_on) bd.draft = size_t(32) << 20;
        if (opt_.batch > 0) bd.batch = size_t(64) << 20;
    }
#if !defined(STRATA_GPU_METAL)
    // W1-A DMTP explicit VRAM reservation ONLY when DMTP was not already allocated prior to fill_expert_cache()
    // (avoids double-counting when Qwen4::load_block_drafter() has already allocated DMTP weights + L4 ring).
    if (dmtp_on && pre_alloc_dmtp_bytes_ == 0) {
        std::string wf = opt_.dmtp_weights;
        if (const char* env_wf = std::getenv("STRATA_POLY_DMTP_WEIGHTS"); env_wf && *env_wf) wf = env_wf;
        for (char& c : wf) c = (char) std::tolower((unsigned char) c);
        bool is_nvfp4 = (wf == "nvfp4" || wf == "fp4");
        const bool is_bf16 = (wf == "bf16" || wf == "f16" || wf == "fp16");
        if (wf.empty() || wf == "auto") {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
            int sm_major = 0;
            if (cudaDeviceGetAttribute(&sm_major, cudaDevAttrComputeCapabilityMajor, device_) == cudaSuccess &&
                sm_major >= 12) {
                is_nvfp4 = true;
            }
#endif
        }
        if (is_nvfp4) {
            bd.dmtp = size_t(256) << 20;
        } else if (is_bf16) {
            bd.dmtp = size_t(512) << 20;
        } else {
            bd.dmtp = size_t(416) << 20;
        }
    }
    // W1-B --draft-screen (STRATA_POLY_DRAFT_SCREEN=1) 2-bit shortlist table reservation ONLY when not yet allocated.
    {
        const char* ds = std::getenv("STRATA_POLY_DRAFT_SCREEN");
        const bool screen_on =
            ds && (ds[0] == '1' || ds[0] == 't' || ds[0] == 'T' || ds[0] == 'y' || ds[0] == 'Y');
        if (screen_on && opt_.draft && opt_.window > 1 && !opt_.draft_head_q4 && pre_alloc_screen_bytes_ == 0) {
            bd.screen = size_t(160) << 20;
        }
    }
#endif
    if (mmq_ && !stage_ && !pool_on_) bd.stage = stage_narrow_ + 256 + kTail;
    return bd;
}

size_t Engine::post_cache_vram_bytes() const { return post_cache_vram_breakdown().total(); }

bool Engine::should_win_direct_mirror() const {
#if defined(_WIN32) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    if (win_direct_env_mode() == 0) return false;
    const char* asked = std::getenv("STRATA_POLY_MIRROR");
    if (asked && asked[0] == '0') return false;
    if (opt_.cold_lut || opt_.cold_q2_lut) return false;
    return true;
#else
    return false;
#endif
}

void Engine::fill_expert_cache() {
    if (!opt_.gpu_experts || n_moe_ == 0) return;
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
#if defined(_WIN32) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    // On Windows WDDM, clamp free_b to DXGI CurrentBudget - CurrentUsage even without --vram-pool so 8 GB cards
    // never overshoot the WDDM budget into shared system RAM (unless --vram-physical or STRATA_GPU_EXPERTS).
    if (post_cache_budget_ && !vram_physical_ && expert_cap_ < 0 && luid_valid_) {
        uint64_t dxgi_b = 0, dxgi_u = 0;
        std::string why;
        if (strata::platform::gpu_local_memory_budget(luid_, dxgi_b, dxgi_u, why) && dxgi_b > 0) {
            const size_t dxgi_room = dxgi_b > dxgi_u ? (size_t) (dxgi_b - dxgi_u) : 0;
            if (dxgi_room < free_b) {
                std::fprintf(stderr,
                             "strata-poly: WDDM DXGI budget clamp: cuda_free=%zu MiB -> dxgi_room=%zu MiB "
                             "(usage=%llu/%llu MiB)\n",
                             free_b >> 20, dxgi_room >> 20, (unsigned long long) (dxgi_u >> 20),
                             (unsigned long long) (dxgi_b >> 20));
                free_b = dxgi_room;
            }
        }
    }
#endif
    if (vram_physical_) free_b = sizing_free_bytes(free_b);   // --vram-physical: the card's own free VRAM (NVML)
    // (not what the architecture reads from its file with no page cache, direct_file_bytes(): it takes no RAM)
    const size_t all_files = gg_->bytes() + (dg_ ? dg_->bytes() : 0) + extra_file_bytes();
    const size_t ram = ram_available(), files = all_files - std::min(all_files, direct_file_bytes());
    ram_tight_ = ram > 0 && files + (5ULL << 30) > ram;
    // 256 MiB at least, whatever was asked: the launches recorded later take theirs out of the reserve (mind_vram())
    reserve_mib_ = opt_.vram_reserve_mib >= 0 ? std::max(opt_.vram_reserve_mib, 256) :
#if defined(STRATA_GPU_METAL)
                   opt_.metal_balanced ? 256 :
#endif
                   default_reserve_mib(total_b, ram_tight_);
#if defined(_WIN32) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    // On <= 10 GiB Windows WDDM GPUs (e.g. 8 GB RTX 5060 Laptop), enforce >= 512 MiB auto reserve floor (Basalt #1461)
    // so peak WDDM VRAM stays safely below the 7.1 GiB spillover cliff even with graphs + DFlash2 + pinned mirror.
    if (post_cache_budget_ && opt_.vram_reserve_mib < 0 && expert_cap_ < 0 && total_b <= (size_t(10) << 30))
        reserve_mib_ = std::max(reserve_mib_, 512);
#endif
    size_t reserve = size_t(reserve_mib_) << 20;
    const PostCacheVramBreakdown pc_bd = expert_cap_ < 0 ? post_cache_vram_breakdown() : PostCacheVramBreakdown{};
    const size_t post_cache = pc_bd.total();
    if (post_cache > 0) {
        reserve += post_cache;
        std::string parts;
        auto add_part = [&](const char* label, size_t bytes) {
            if (bytes == 0) return;
            if (!parts.empty()) parts += ", ";
            parts += label;
            parts += "=";
            parts += std::to_string(bytes >> 20);
            parts += " MiB";
        };
        add_part("graphs", pc_bd.graphs);
        add_part("draft", pc_bd.draft);
        add_part("batch", pc_bd.batch);
        add_part("dmtp", pc_bd.dmtp);
        add_part("screen", pc_bd.screen);
        add_part("stage", pc_bd.stage);
        add_part("extra", pc_bd.extra);
        std::string pre;
        if (pre_alloc_dmtp_bytes_ > 0 || pre_alloc_screen_bytes_ > 0) {
            pre = " [pre-allocated:";
            if (pre_alloc_dmtp_bytes_ > 0) pre += " dmtp=" + std::to_string(pre_alloc_dmtp_bytes_ >> 20) + " MiB";
            if (pre_alloc_screen_bytes_ > 0) pre += " screen=" + std::to_string(pre_alloc_screen_bytes_ >> 20) + " MiB";
            pre += "]";
        }
        std::fprintf(stderr,
                     "strata-poly: post-cache VRAM audit: +%zu MiB (%s) -> effective reserve %zu MiB%s\n",
                     post_cache >> 20, parts.empty() ? "none" : parts.c_str(), reserve >> 20, pre.c_str());
    }
#if defined(_WIN32) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    // Opt-in STRATA_POLY_TRIM_STACK=1 on Windows WDDM: measure the driver's device-VRAM mapping tax per pinned host
    // byte for pinned buffers allocated after fill_expert_cache() (stage_pins, swap_pin, h_state, optional mirror),
    // including --vram-pool first claim (claim_later), so auto sizing stays below the WDDM paging cliff.
    if (trim_stack_ && opt_.vram_reserve_mib < 0 && expert_cap_ < 0 && free_b > reserve) {
        size_t est_all = 0, est_slot_max = 0;
        for (const Layer& L : layers_) {
            if (!L.moe) continue;
            const size_t sb = L.gu2() + L.d_bytes + kTail;
            est_slot_max = std::max(est_slot_max, sb);
            est_all += sb * (size_t) n_expert_;
        }
        size_t pinned_after = card_state_bytes();
        if (mmq_) pinned_after += 2 * (chunk_bytes_ ? chunk_bytes_ : (size_t(64) << 20));
        if (opt_.expert_swaps != 0) pinned_after += kSwapPins * est_slot_max;
        const char* asked_mirror = std::getenv("STRATA_POLY_MIRROR");
        const bool mirror_off = asked_mirror && asked_mirror[0] == '0';
        const bool mirror_on = !mirror_off &&
                               ((asked_mirror && asked_mirror[0] == '1') ||
                                (opt_.ram_experts_mib < 0 &&
                                 (opt_.lock_experts || should_win_direct_mirror() ||
                                  (prefill_fast_enabled() && !opt_.cold_lut && !opt_.cold_q2_lut))));
        if (mirror_on) {
            const size_t est_cache = free_b - reserve;
            if (est_all > est_cache) pinned_after += est_all - est_cache;
        }
        if (pinned_after >= (size_t(64) << 20)) {
            const size_t probe_b = std::min<size_t>(size_t(256) << 20, pinned_after);
            cudaDeviceSynchronize();
            size_t f0 = 0, f1 = 0, t0 = 0;
            if (cudaMemGetInfo(&f0, &t0) == cudaSuccess) {
                void* probe = nullptr;
                if (cudaHostAlloc(&probe, probe_b, cudaHostAllocDefault) == cudaSuccess) {
                    if (cudaMemGetInfo(&f1, &t0) == cudaSuccess && f0 > f1) {
                        const double per_byte = (double) (f0 - f1) / (double) probe_b;
                        const size_t tax = std::min<size_t>((size_t) (per_byte * (double) pinned_after),
                                                            (free_b - reserve) / 2);
                        if (tax > 0) {
                            reserve += tax;
                            std::fprintf(stderr,
                                         "strata-poly: STRATA_POLY_TRIM_STACK: WDDM pinned-host VRAM tax +%zu MiB "
                                         "(for ~%zu MiB pinned after cache)\n",
                                         tax >> 20, pinned_after >> 20);
                        }
                    }
                    cudaFreeHost(probe);
                } else {
                    (void) cudaGetLastError();
                }
            }
        }
    }
#endif
    // The first time the pool claims what the card has but the margin (the reserve), for the whole run, and no more
    // than the model can use (below, where the experts' bytes are known): from then on the cache and the rows share it.
    // A later call (resize_cache()) divides what the pool holds again.
    const bool claim_later = pool_on_ && !pool_claimed_;
    // the staging buffer is mapped later in load(), from the pool: its narrow size stays out of the cache
    const size_t stage_slack = (size_t(opt_.stage_mib > 0 ? opt_.stage_mib : 128) + 8) << 20;
    if (pool_on_ && !claim_later) {
        free_b = vpool_bytes();
        reserve = (stage_map_.base || !mmq_)
                      ? 0
                      : (stage_pool_bytes_ > 0 && stage_bytes_ > 0
                             ? std::min(stage_slack, up_to(stage_bytes_ + 256 + kTail, pg_))
                             : stage_slack);
    }
    // STRATA_GPU_EXPERTS: an N the VRAM cannot hold is refused rather than cached in part
    const auto short_of = [&](size_t room, size_t need) {
        if (expert_cap_ <= 0) return;
        throw std::runtime_error("STRATA_GPU_EXPERTS=" + std::to_string(expert_cap_) + ": the card has " +
                                 std::to_string(room >> 20) + " MiB for the expert cache" +
                                 (need ? ", the first " + std::to_string(expert_cap_) + " experts take " +
                                             std::to_string(need >> 20) + " MiB" : std::string()) +
                                 ": lower N or --vram-reserve-mib");
    };
    // STRATA_GPU_EXPERTS=0 caches nothing: its line (FNV's starting value, no pairs) is printed here, before the
    // returns below for a cache of no bytes, so that every N prints one
    if (expert_cap_ == 0) std::fprintf(stderr, "strata-poly: cache set 0 experts fnv %016llx\n", 14695981039346656037ULL);
    if (!claim_later && free_b <= reserve) return short_of(0, 0);

    struct Cand {
        int il, e;
        size_t bytes;
        double value;
    };
    std::vector<Cand> cands;
    std::vector<size_t> sizes;   // the slot sizes there are; a layer's place among them is its trade number
    size_t all = 0;
    for (int il = 0; il < (int) layers_.size(); ++il) {
        Layer& L = layers_[(size_t) il];
        if (!L.moe || !kernels::native_mmvq_supported((int) L.gu_type) ||
            !kernels::native_mmvq_supported((int) L.u_type) || !kernels::native_mmvq_supported((int) L.d_type))
            continue;
        // A slot is a whole number of blocks of each of the experts' types, so the slots of a layer that lie one
        // behind the other are the matrices of one launch (moe_rows()), and of 16 bytes, which keeps every slot
        // aligned for 16-byte cp.async / vectorized global loads across all layers in arena_ (#495, #507).
        const size_t unit = std::lcm(std::lcm(std::lcm(type_block_bytes(L.gu_type),
                                                       type_block_bytes(L.u_type)),
                                              type_block_bytes(L.d_type)),
                                     size_t(16));
        const size_t bytes = (L.gu2() + L.d_bytes + kTail + unit - 1) / unit * unit;
        L.slot_bytes = bytes;
        if (std::find(sizes.begin(), sizes.end(), bytes) == sizes.end()) sizes.push_back(bytes);
        L.trade = (int) (std::find(sizes.begin(), sizes.end(), bytes) - sizes.begin());
        slot_max_ = std::max(slot_max_, bytes);
        for (int e = 0; e < n_expert_; ++e) {
            const size_t i = (size_t) il * n_expert_ + e;
            const double used = (double) ((prior_.empty() ? 0 : prior_[i]) + use_[i]);
            cands.push_back({il, e, bytes, used / (double) bytes});
            all += bytes;
        }
    }
    std::stable_sort(cands.begin(), cands.end(),
                     [](const Cand& a, const Cand& b) { return a.value != b.value ? a.value > b.value : a.e < b.e; });
    if (expert_cap_ >= 0) {   // the first N and nothing but them: the cache is sized to hold them
        if ((size_t) expert_cap_ > cands.size())
            throw std::runtime_error("STRATA_GPU_EXPERTS=" + std::to_string(expert_cap_) + ": the model has " +
                                     std::to_string(cands.size()) + " experts the card can hold");
        cands.resize((size_t) expert_cap_);
        all = 0;
        for (const Cand& c : cands) all += c.bytes;
    }

    n_trade_ = (int) sizes.size();
    if (claim_later) {
        // What the engine can use is every expert's slot, the attention caches' whole address range and 512 MiB for the
        // staging buffer and the rounding: a card that holds more than that keeps the rest for its other programs.
        size_t kv_total = 0;
        for (const Kv& k : kv_) kv_total += k.reserved;
        for (const Seq& q : seqs_)
            for (const Kv& k : q.kv) kv_total += k.reserved;
        const size_t prompt_cap = prompt_lends_ ? prompt_bytes_ + work_bytes_ : 0;
        size_t limit = all + 256 + kv_total + prompt_cap + (size_t(512) << 20);
        if (stage_pool_bytes_ > 0) {
            const size_t stage_cap = up_to(stage_pool_bytes_, pg_);
            const size_t already = pool_bytes_total();
            const size_t room_to_claim = stage_cap > already ? stage_cap - already : 0;
            limit = std::min(limit, room_to_claim);
            pool_cap_bytes_ = stage_cap;
        } else {
            pool_cap_bytes_ = std::max(pool_cap_bytes_, limit);
        }
        // The card's free VRAM bounds the budget's claim too.  Under Windows on an RTX 4070 Laptop (8,188 MiB) the
        // budget's usage did not grow while the handles were created, and the pool took 13,204 MiB with 4,760 free:
        // the expert cache filled all of it, and every prompt past a few dozen words then failed with "no VRAM for
        // the prompt products' work memory".
        // (--vram-physical: free_b is the card's own figure, and its warning was printed at load)
        const size_t cap = std::min(free_b > reserve ? free_b - reserve : (size_t) 0, limit);
        size_t by_budget = 0;
        const bool handled = vpool_claim_to_budget(reserve, cap, by_budget);
        if (!handled) vpool_claim(cap);
        const bool under_os_budget = handled && !vram_physical_;
        pool_claimed_ = vpool_bytes() > 0;   // a card with nothing to spare keeps the maps that create their handles
        std::fprintf(stderr, "strata-poly: VRAM pool: %zu MiB claimed for the run (the card had %zu MiB free; margin left "
                             "outside it %d MiB, %s; the most the model can use: %zu MiB)\n",
                     vpool_bytes() >> 20, free_b >> 20, reserve_mib_,
                     under_os_budget ? "under the OS's budget for this process"
                                     : (vram_physical_ ? "of the card's physical free VRAM (OS DXGI budget ignored)"
                                                       : "of the card's free VRAM"),
                     limit >> 20);
        free_b = vpool_bytes();
        const size_t eff_stage_slack = (stage_map_.base || !mmq_)
                                           ? 0
                                           : (stage_pool_bytes_ > 0 && stage_bytes_ > 0
                                                  ? std::min(stage_slack, up_to(stage_bytes_ + 256 + kTail, pg_))
                                                  : stage_slack);
        reserve = eff_stage_slack;
        if (free_b <= reserve) return short_of(0, 0);
    }
    // sized again (resize_cache()), it is no larger than load() made it, or than its addresses with VMM
    const size_t most = vmm_ ? std::min(all, total_b) :
#if defined(STRATA_GPU_METAL)
                       opt_.metal_balanced ? all :
#endif
                       full_bytes_ > 0 ? full_bytes_ : all;
    size_t arena = std::min({all, free_b - reserve, arena_.base ? arena_.reserved - 256 : most});
    if (!pool_on_ && stage_pool_bytes_ > 0) {
        const size_t kv_now = total_kv_mapped_bytes();
        const size_t cap_arena = stage_pool_bytes_ > kv_now ? stage_pool_bytes_ - kv_now : 0;
        arena = std::min(arena, cap_arena);
    }
#if defined(STRATA_GPU_METAL)
    size_t metal_cap = 0, metal_stage_need = 0;
    if (opt_.metal_balanced) {
        for (const Layer& L : layers_) {
            if (!L.moe) continue;
            drop_file_pages(L.exp_gate, (size_t) n_expert_ * L.gu_stride);
            if (L.gu_stride == L.gu_bytes) drop_file_pages(L.exp_up, (size_t) n_expert_ * L.u_stride);
            drop_file_pages(L.exp_down, (size_t) n_expert_ * L.d_bytes);
        }
        metal_cap = metal_cache_limit_ != SIZE_MAX ? metal_cache_limit_ : metal_host_headroom();
        arena = std::min(arena, metal_cap > 256 ? metal_cap - 256 : 0);
        if (arena < all) {
            if (mmq_ && !stage_) metal_stage_need += stage_bytes_ + 256 + kTail;
            if (!swap_ && opt_.expert_swaps != 0)   // -1 is decided after the cache is filled: as many as it can be
                metal_stage_need += (size_t) (opt_.expert_swaps < 0 ? default_swaps() : opt_.expert_swaps) * slot_max_;
            const size_t init_cushion =
                metal_small_ram_cap() != SIZE_MAX ? kMetalSmallInitCushion : (size_t(512) << 20);
            if (metal_cache_limit_ == SIZE_MAX && !recorded_)
                metal_stage_need += size_t(scratch_at_) * sizeof(float) + state_n_ * sizeof(float) + init_cushion;
            else if (arena > (size_t(512) << 20))
                metal_stage_need += kMetalRefillCushion;
            arena = arena > metal_stage_need ? arena - metal_stage_need : 0;
        }
    }
#endif
    if (expert_cap_ > 0 && arena < all) short_of(arena, all);
    if (arena == 0) return;
    if (vmm_) {   // in pieces, so that it can give some up to the attention caches (shrink_cache()) and grow
#ifdef STRATA_VMM_EQUAL_PIECES
        // with equal pieces, a whole number of kArenaPiece, so that its pieces can all be of that size (vmm_map())
        if (!arena_.base) {
            arena_.equal = arena_equal_pieces();
            vmm_reserve(arena_, pool_on_ || !(arena_.equal || vmm_equal_pieces()) ? most + 256 : up_to(most + 256, kArenaPiece));
        }
#else
        if (!arena_.base) vmm_reserve(arena_, most + 256);   // addresses only: grow_cache() maps more of them
#endif
        size_t arena_piece = kArenaPiece;
#ifdef STRATA_VMM_EQUAL_PIECES
        if (!pool_on_ && arena_.equal && !vmm_equal_pieces() && free_b > reserve) {   // native; WSL sizes as before
            arena_.piece0 = 0;   // chosen again for this load
            // With equal pieces a map covers whole pieces, so it must be sized to the pieces that fit under free
            // minus the reserve, never past it: a cap that needs the room rounded up to a piece is tried with 32 and
            // 16 MiB pieces too, and a cache the room limits is rounded down to whole pieces of the size that holds the
            // most.  A piece the cache already has stays the size.
            const size_t unit = vmm_unit(grain_), room = free_b - reserve;
            const size_t front = arena_.pieces.empty() ? 0 : arena_.pieces.front().second;
            const auto mapped = [&](size_t want, size_t p, bool down) {
                const size_t pc = vmm_piece(arena_.reserved, front, want, p, unit);
                return std::min(down ? want / pc * pc : up_to(want, pc), arena_.reserved);
            };
            const size_t sizes[3] = {kArenaPiece, kArenaPiece / 2, kArenaPiece / 4};
            const size_t n = front ? 1 : 3, want = arena + 256;
            bool fits = false;
            if (arena >= all)
                for (size_t i = 0; i < n && !fits; ++i)
                    if (mapped(want, front ? kArenaPiece : sizes[i], false) <= room) fits = true, arena_piece = sizes[i];
            if (!fits) {
                size_t best = 0;
                for (size_t i = 0; i < n; ++i) {
                    const size_t b = mapped(std::min(want, room), front ? kArenaPiece : sizes[i], true);
                    if (b > best) best = b, arena_piece = sizes[i];
                }
                arena = best > 256 ? best - 256 : 0;
                if (expert_cap_ > 0 && arena < all) short_of(arena, all);
                if (arena == 0) return;
            }
        }
#endif
        const size_t before_arena = arena_.mapped;
        try {
            vmm_map(arena_, arena + 256, arena_piece, "the expert cache");
        } catch (const std::runtime_error&) {   // the card may not have it all (grow_cache() is just as tolerant)
            if ((!pool_on_ || !pool_claimed_) && arena_.mapped > before_arena)
                dxgi_reclaim_.note_alloc(arena_.mapped - before_arena);
            arena = arena_.mapped > 256 ? arena_.mapped - 256 : 0;
            if (expert_cap_ > 0 && arena < all) short_of(arena, all);
            if (arena == 0) return;
        }
        if ((!pool_on_ || !pool_claimed_) && arena_.mapped > before_arena)
            dxgi_reclaim_.note_alloc(arena_.mapped - before_arena);
        exp_ = (uint8_t*) arena_.base;
        budget_ = free_b - reserve + other_rows();   // when it holds every expert, the rest goes to the rows first
        for (const Kv& k : kv_) budget_ += k.mapped;
    } else {
        exp_ = (uint8_t*) dmalloc(arena + 256, "the expert cache");
    }
#if defined(STRATA_GPU_METAL)
    metal_cache_bytes_ = arena + 256;
    if (!opt_.metal_balanced)
#endif
    zero_vram(exp_, arena + 256);   // the slots' tails stay zero (kTail)
    // Which experts is by value; where they go is by layer, a layer's side by side in the experts' order.
    std::vector<Cand> taken;
    size_t room = arena;
    for (const Cand& c : cands) {
        if (c.bytes > room) continue;   // a smaller expert of another layer may still fit
        room -= c.bytes;
        taken.push_back(c);
    }
    std::sort(taken.begin(), taken.end(),
              [](const Cand& a, const Cand& b) { return a.il != b.il ? a.il < b.il : a.e < b.e; });
#if !defined(STRATA_GPU_METAL)
    // A layer's experts on the card leave the working set once they are uploaded, as the dense weights do
    // (upload_as()): the CPU does not read them, and all of them held were most of the load's peak.
    int at_il = -1;
    const auto uploaded = [&](int il) {
        if (il < 0) return;
        const Layer& L = layers_[(size_t) il];
        expert_runs(L, n_expert_, [&](int e) { return L.slot[(size_t) e] != nullptr; }, drop_pages);
    };
#endif
    std::vector<uint8_t> mx_tmp;
    for (const Cand& c : taken) {
        Layer& L = layers_[(size_t) c.il];
#if !defined(STRATA_GPU_METAL)
        if (c.il != at_il) {
            uploaded(at_il);
            at_il = c.il;
        }
#endif
        uint8_t* s = exp_ + exp_at_;
        exp_at_ += c.bytes;
        const size_t e = (size_t) c.e;
        const uint8_t* g_src = L.exp_gate + e * L.gu_stride;
        const uint8_t* u_src = L.exp_up + e * L.u_stride;
        const uint8_t* d_src = L.exp_down + e * L.d_bytes;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
        if (L.mxfp8_slots) {
            const size_t total_mx = 2 * L.mxfp8_gu_bytes + L.mxfp8_d_bytes;
            if (mx_tmp.size() < total_mx) mx_tmp.resize(total_mx);
            moe_mxfp8::convert_q8_0_host(g_src, mx_tmp.data(), n_ff_exp_, n_embd_);
            moe_mxfp8::convert_q8_0_host(u_src, mx_tmp.data() + L.mxfp8_gu_bytes, n_ff_exp_, n_embd_);
            moe_mxfp8::convert_q8_0_host(d_src, mx_tmp.data() + 2 * L.mxfp8_gu_bytes, n_embd_, n_ff_exp_);
            h2d(s, mx_tmp.data(), total_mx);
        } else
#endif
        {
            h2d(s, g_src, L.gu_bytes);
            h2d(s + L.gu_bytes, u_src, L.u_bytes);
            h2d(s + L.gu2(), d_src, L.d_bytes);
        }
#if defined(STRATA_GPU_METAL)
        if (opt_.metal_balanced) {
            const size_t used = L.gu2() + L.d_bytes;
            if (c.bytes > used) {
                if (void* hv = gpu::host_view(s + used)) std::memset(hv, 0, c.bytes - used);
                else zero_vram(s + used, c.bytes - used);
            }
            drop_file_pages(g_src, L.gu_bytes);
            drop_file_pages(u_src, L.u_bytes);
            drop_file_pages(d_src, L.d_bytes);
        }
#endif
        L.slot[e] = s;
        ++cached_;
    }
#if !defined(STRATA_GPU_METAL)
    uploaded(at_il);
#endif
    // STRATA_GPU_EXPERTS: which experts the cache holds, an FNV-style hash of its (layer, expert) pairs (FNV-1a's
    // constants, one 32-bit value a step).  Only there is the set fixed for the run; experts of several sizes are
    // taken past one that does not fit, so two runs can cache as many experts but not the same ones.  (N = 0: above.)
    if (expert_cap_ > 0) {
        uint64_t h = 14695981039346656037ULL;
        int n = 0;
        for (size_t il = 0; il < layers_.size(); ++il)
            for (size_t e = 0; e < layers_[il].slot.size(); ++e)
                if (layers_[il].slot[e]) {
                    for (const size_t v : {il, e}) h = (h ^ (uint32_t) v) * 1099511628211ULL;
                    ++n;
                }
        std::fprintf(stderr, "strata-poly: cache set %d experts fnv %016llx\n", n, (unsigned long long) h);
    }
#if defined(STRATA_GPU_METAL)
    if (opt_.metal_balanced) {
        if (arena + 256 > exp_at_) {
            if (void* hv = gpu::host_view(exp_ + exp_at_)) std::memset(hv, 0, arena + 256 - exp_at_);
            else zero_vram(exp_ + exp_at_, arena + 256 - exp_at_);
        }
        const size_t used_host = exp_at_ + 256 + metal_stage_need;
        metal_warm_bytes_ = arena == all && metal_cap > used_host ? metal_cap - used_host : 0;
        for (const Layer& L : layers_) {
            if (!L.moe) continue;
            drop_file_pages(L.exp_gate, (size_t) n_expert_ * L.gu_stride);
            if (L.gu_stride == L.gu_bytes) drop_file_pages(L.exp_up, (size_t) n_expert_ * L.u_stride);
            drop_file_pages(L.exp_down, (size_t) n_expert_ * L.d_bytes);
        }
    }
#endif
    if (full_bytes_ == 0) {
        full_bytes_ = arena;
        full_cached_ = cached_;
    }
}

void Engine::ensure_stage() {
    if (!mmq_ || stage_) return;
#if defined(STRATA_GPU_METAL)
    if (opt_.metal_balanced && all_cached()) return;
#endif
    if (stage_trims_) {
        // whole pieces of kArenaPiece, all of one size: native Fedora's ROCm 7.2.4 (an RX 9070 XT) refused the 8 MiB
        // piece after the 64 MiB ones ("no VRAM"), as WSL's does (STRATA_VMM_EQUAL_PIECES)
        stage_full_ = stage_narrow_;
        vmm_reserve(stage_map_, up_to(stage_narrow_ + 256 + kTail, kArenaPiece));
        vmm_map(stage_map_, stage_map_.reserved, kArenaPiece, "the expert staging buffer");
        stage_ = (uint8_t*) stage_map_.base;
    } else if (stage_wide_ > stage_narrow_) {
        vmm_reserve(stage_map_, stage_wide_ + 256 + kTail);
        // with the pool the buffer comes out of it, and out of the expert cache when the pool lacks the room
        if (pool_on_ && pool_claimed_ && exp_) {
            const size_t need = up_to(stage_narrow_ + 256 + kTail, pg_);
            if (need > vpool_bytes()) shrink_cache(need - vpool_bytes());
        }
        vmm_map(stage_map_, stage_narrow_ + 256 + kTail, SIZE_MAX, "the expert staging buffer");
        stage_ = (uint8_t*) stage_map_.base;
    } else {
        stage_ = (uint8_t*) dmalloc(stage_bytes_ + 256 + kTail, "the expert staging buffer");
    }
}

// The pinned buffers that stage() fills in turn.  A card that holds every expert stages none: they wait for the
// first one that it lacks, 128 MiB of RAM the load no longer takes.
void Engine::stage_pins() {
    for (int b = 0; b < 2; ++b)
        if (!h_stage_[b]) h_stage_[b] = (uint8_t*) hmalloc(chunk_bytes_, "pinned memory");
}

// The thread and the stream that bring experts into the cache while an answer is written (follow()).
void Engine::start_swaps() {
    if (swap_ || cached_ == 0 || opt_.expert_swaps == 0) return;
    OnCard here(device_, split_);
#if defined(STRATA_GPU_METAL)
    if (opt_.metal_balanced && all_cached()) return;
#endif
    swap_ = std::make_unique<Swap[]>((size_t) opt_.expert_swaps);
    cudaStream_t up = nullptr;
    ck(cudaStreamCreateWithFlags(&up, cudaStreamNonBlocking), "cudaStreamCreate");
    swap_st_ = up;
    for (; n_swap_ < opt_.expert_swaps; ++n_swap_) {
        ck(cudaEventCreateWithFlags(&swap_[(size_t) n_swap_].done, cudaEventDisableTiming), "cudaEventCreate");
        ck(cudaEventCreateWithFlags(&swap_[(size_t) n_swap_].freed, cudaEventDisableTiming), "cudaEventCreate");
    }
    for (int b = 0; b < kSwapPins; ++b) {
        swap_pin_[b] = (uint8_t*) hmalloc(slot_max_, "pinned memory");
        cudaEvent_t ev = nullptr;
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
        swap_pin_ev_[b] = ev;
    }
    recent_.assign(use_.size(), 0.f);
    coming_.assign(use_.size(), 0);
    follower_ = std::thread([this] { follow_loop(); });
    start_async_ranker();
}

void Engine::start_async_ranker() {
    if (!async_swap_ || async_rank_ || n_swap_ == 0) return;
    auto ar = std::make_unique<AsyncRank>();
    AsyncRank* const p = ar.get();
    p->worker = std::thread([this, p] {
        lower_background_thread_priority();
        uint64_t seen = 0;
        std::unique_lock<std::mutex> lk(p->mu);
        for (;;) {
            p->cv.wait(lk, [&] { return p->quit || p->req_seq != seen; });
            if (p->quit) return;
            const uint64_t my_seq = p->req_seq;
            const int written = p->req_written;
            const int n_free = p->req_n_free;
            const int n_trade = p->req_n_trade;
            seen = my_seq;
            lk.unlock();

            const float keep = std::exp2(-(float) written / (float) swap_half());
            for (float& r : p->req_recent) r *= keep;
            p->result.clear();
            if (n_free > 0 && n_trade > 0) {
                const size_t ne = (size_t) n_expert_;
                auto& sc = p->worker_scratch;
                sc.cand.resize((size_t) n_trade);
                sc.vict.resize((size_t) n_trade);
                sc.once.resize((size_t) n_trade);
                for (int c = 0; c < n_trade; ++c) {
                    sc.cand[(size_t) c].clear();
                    sc.vict[(size_t) c].clear();
                    sc.once[(size_t) c].clear();
                }
                const auto more = [](const AsyncRank::PickEntry& a, const AsyncRank::PickEntry& b) {
                    if (a.recent != b.recent) return a.recent > b.recent;
                    if (a.prior != b.prior) return a.prior > b.prior;
                    return a.il != b.il ? a.il < b.il : a.e < b.e;
                };
                const auto less = [](const AsyncRank::PickEntry& a, const AsyncRank::PickEntry& b) {
                    if (a.recent != b.recent) return a.recent < b.recent;
                    if (a.prior != b.prior) return a.prior < b.prior;
                    return a.il != b.il ? a.il < b.il : a.e < b.e;
                };
                const auto sort_prefix = [](std::vector<AsyncRank::PickEntry>& v, size_t n, auto cmp) {
                    if (n == 0 || v.empty()) return;
                    const size_t k = std::min(n, v.size());
                    const auto mid = v.begin() + (ptrdiff_t) k;
                    if (mid != v.end()) std::nth_element(v.begin(), mid, v.end(), cmp);
                    std::sort(v.begin(), mid, cmp);
                };
                const int n_layers = (int) p->req_trade.size();
                for (int il = 0; il < n_layers; ++il) {
                    const int c = p->req_trade[(size_t) il];
                    if (c < 0 || c >= n_trade) continue;
                    auto& vc = sc.vict[(size_t) c];
                    auto& cc = sc.cand[(size_t) c];
                    auto& oc = sc.once[(size_t) c];
                    for (int e = 0; e < n_expert_; ++e) {
                        const size_t i = (size_t) il * ne + (size_t) e;
                        const float r = p->req_recent[i];
                        const int64_t pr = prior_.empty() ? 0 : prior_[i];
                        if (p->req_resident[i]) {
                            vc.push_back({il, e, r, pr});
                        } else if (!p->req_coming[i]) {
                            if (r >= kSwapMin) cc.push_back({il, e, r, pr});
                            else if (r >= 1.0f) oc.push_back({il, e, r, pr});
                        }
                    }
                }
                const size_t cap = (size_t) n_free;
                for (int c = 0; c < n_trade; ++c) {
                    auto& cc = sc.cand[(size_t) c];
                    auto& vc = sc.vict[(size_t) c];
                    auto& oc = sc.once[(size_t) c];
                    const size_t pairs = std::min({cc.size(), vc.size(), cap});
                    const size_t vneed = oc.empty() ? pairs : std::min(vc.size(), cap);
                    sort_prefix(cc, pairs, more);
                    sort_prefix(vc, vneed, less);
                }
                sc.trade_at.assign((size_t) n_trade, 0);
                sc.vict_at.assign((size_t) n_trade, 0);
                for (int rem = n_free; rem > 0; --rem) {
                    int best = -1;
                    float gain = 0.f;
                    for (int c = 0; c < n_trade; ++c) {
                        const size_t ci = sc.trade_at[(size_t) c];
                        const size_t vi = sc.vict_at[(size_t) c];
                        if (ci >= sc.cand[(size_t) c].size() || vi >= sc.vict[(size_t) c].size()) continue;
                        const auto& in = sc.cand[(size_t) c][ci];
                        const auto& out = sc.vict[(size_t) c][vi];
                        if (in.recent < 2.f * out.recent + kSwapMin) continue;
                        const float g = in.recent - out.recent;
                        if (best < 0 || g > gain) {
                            best = c;
                            gain = g;
                        }
                    }
                    if (best < 0) break;
                    const auto& in = sc.cand[(size_t) best][sc.trade_at[(size_t) best]++];
                    const auto& out = sc.vict[(size_t) best][sc.vict_at[(size_t) best]++];
                    p->result.push_back({in.il, in.e, out.il, out.e, in.recent - out.recent});
                }
                constexpr size_t kOnceCap = 16;
                if (p->result.size() < cap) {
                    const size_t once_room = std::min(cap - p->result.size(), kOnceCap);
                    sc.once_at.assign((size_t) n_trade, 0);
                    for (int c = 0; c < n_trade; ++c) {
                        auto& oc = sc.once[(size_t) c];
                        if (!oc.empty()) sort_prefix(oc, std::min(oc.size(), once_room), more);
                    }
                    for (size_t k = 0; k < once_room; ++k) {
                        int best = -1;
                        float gain = 0.f;
                        for (int c = 0; c < n_trade; ++c) {
                            const size_t oi = sc.once_at[(size_t) c];
                            const size_t vi = sc.vict_at[(size_t) c];
                            if (oi >= sc.once[(size_t) c].size() || vi >= sc.vict[(size_t) c].size()) continue;
                            const auto& in = sc.once[(size_t) c][oi];
                            const auto& out = sc.vict[(size_t) c][vi];
                            if (!(out.recent < 0.5f) || in.recent < out.recent + 1.0f) continue;
                            const float g = in.recent - out.recent;
                            if (best < 0 || g > gain) {
                                best = c;
                                gain = g;
                            }
                        }
                        if (best < 0) break;
                        const auto& in = sc.once[(size_t) best][sc.once_at[(size_t) best]++];
                        const auto& out = sc.vict[(size_t) best][sc.vict_at[(size_t) best]++];
                        p->result.push_back({in.il, in.e, out.il, out.e, in.recent - out.recent});
                    }
                }
            }

            lk.lock();
            p->done_seq = my_seq;
            p->done_cv.notify_all();
        }
    });
    async_rank_ = std::move(ar);
}

void Engine::stop_async_ranker() {
    if (!async_rank_) return;
    {
        std::lock_guard<std::mutex> l(async_rank_->mu);
        async_rank_->quit = true;
    }
    async_rank_->cv.notify_all();
    if (async_rank_->worker.joinable()) async_rank_->worker.join();
    if (async_rank_hits_ + async_rank_misses_ > 0) {
        std::fprintf(stderr, "strata-poly: async swap ranker: %lld hits, %lld misses\n",
                     (long long) async_rank_hits_, (long long) async_rank_misses_);
    }
    async_rank_.reset();
}

void Engine::rank_swaps_fast(const std::vector<float>& recent, const std::vector<uint8_t>& resident,
                             const std::vector<uint8_t>& coming, int n_free, std::vector<SwapPair>& out) {
    out.clear();
    if (n_free <= 0 || n_trade_ <= 0) return;
    const size_t ne = (size_t) n_expert_;
    AsyncRank::Scratch local_sc;
    AsyncRank::Scratch& sc = async_rank_ ? async_rank_->main_scratch : local_sc;
    sc.cand.resize((size_t) n_trade_);
    sc.vict.resize((size_t) n_trade_);
    sc.once.resize((size_t) n_trade_);
    for (int c = 0; c < n_trade_; ++c) {
        sc.cand[(size_t) c].clear();
        sc.vict[(size_t) c].clear();
        sc.once[(size_t) c].clear();
    }
    const auto more = [](const AsyncRank::PickEntry& a, const AsyncRank::PickEntry& b) {
        if (a.recent != b.recent) return a.recent > b.recent;
        if (a.prior != b.prior) return a.prior > b.prior;
        return a.il != b.il ? a.il < b.il : a.e < b.e;
    };
    const auto less = [](const AsyncRank::PickEntry& a, const AsyncRank::PickEntry& b) {
        if (a.recent != b.recent) return a.recent < b.recent;
        if (a.prior != b.prior) return a.prior < b.prior;
        return a.il != b.il ? a.il < b.il : a.e < b.e;
    };
    const auto sort_prefix = [](std::vector<AsyncRank::PickEntry>& v, size_t n, auto cmp) {
        if (n == 0 || v.empty()) return;
        const size_t k = std::min(n, v.size());
        const auto mid = v.begin() + (ptrdiff_t) k;
        if (mid != v.end()) std::nth_element(v.begin(), mid, v.end(), cmp);
        std::sort(v.begin(), mid, cmp);
    };
    for (int il = 0; il < (int) layers_.size(); ++il) {
        const Layer& L = layers_[(size_t) il];
        if (L.trade < 0 || L.trade >= n_trade_) continue;
        auto& vc = sc.vict[(size_t) L.trade];
        auto& cc = sc.cand[(size_t) L.trade];
        auto& oc = sc.once[(size_t) L.trade];
        for (int e = 0; e < n_expert_; ++e) {
            const size_t i = (size_t) il * ne + (size_t) e;
            const float r = recent[i];
            const int64_t pr = prior_.empty() ? 0 : prior_[i];
            if (resident[i]) {
                vc.push_back({il, e, r, pr});
            } else if (!coming[i]) {
                if (r >= kSwapMin) cc.push_back({il, e, r, pr});
                else if (r >= 1.0f) oc.push_back({il, e, r, pr});
            }
        }
    }
    const size_t cap = (size_t) n_free;
    for (int c = 0; c < n_trade_; ++c) {
        auto& cc = sc.cand[(size_t) c];
        auto& vc = sc.vict[(size_t) c];
        auto& oc = sc.once[(size_t) c];
        const size_t pairs = std::min({cc.size(), vc.size(), cap});
        const size_t vneed = oc.empty() ? pairs : std::min(vc.size(), cap);
        sort_prefix(cc, pairs, more);
        sort_prefix(vc, vneed, less);
    }
    sc.trade_at.assign((size_t) n_trade_, 0);
    sc.vict_at.assign((size_t) n_trade_, 0);
    for (int rem = n_free; rem > 0; --rem) {
        int best = -1;
        float gain = 0.f;
        for (int c = 0; c < n_trade_; ++c) {
            const size_t ci = sc.trade_at[(size_t) c];
            const size_t vi = sc.vict_at[(size_t) c];
            if (ci >= sc.cand[(size_t) c].size() || vi >= sc.vict[(size_t) c].size()) continue;
            const auto& in = sc.cand[(size_t) c][ci];
            const auto& victim = sc.vict[(size_t) c][vi];
            if (in.recent < 2.f * victim.recent + kSwapMin) continue;
            const float g = in.recent - victim.recent;
            if (best < 0 || g > gain) {
                best = c;
                gain = g;
            }
        }
        if (best < 0) break;
        const auto& in = sc.cand[(size_t) best][sc.trade_at[(size_t) best]++];
        const auto& victim = sc.vict[(size_t) best][sc.vict_at[(size_t) best]++];
        out.push_back({in.il, in.e, victim.il, victim.e, in.recent - victim.recent});
    }
    constexpr size_t kOnceCap = 16;
    if (out.size() < cap) {
        const size_t once_room = std::min(cap - out.size(), kOnceCap);
        sc.once_at.assign((size_t) n_trade_, 0);
        for (int c = 0; c < n_trade_; ++c) {
            auto& oc = sc.once[(size_t) c];
            if (!oc.empty()) sort_prefix(oc, std::min(oc.size(), once_room), more);
        }
        for (size_t k = 0; k < once_room; ++k) {
            int best = -1;
            float gain = 0.f;
            for (int c = 0; c < n_trade_; ++c) {
                const size_t oi = sc.once_at[(size_t) c];
                const size_t vi = sc.vict_at[(size_t) c];
                if (oi >= sc.once[(size_t) c].size() || vi >= sc.vict[(size_t) c].size()) continue;
                const auto& in = sc.once[(size_t) c][oi];
                const auto& victim = sc.vict[(size_t) c][vi];
                if (!(victim.recent < 0.5f) || in.recent < victim.recent + 1.0f) continue;
                const float g = in.recent - victim.recent;
                if (best < 0 || g > gain) {
                    best = c;
                    gain = g;
                }
            }
            if (best < 0) break;
            const auto& in = sc.once[(size_t) best][sc.once_at[(size_t) best]++];
            const auto& victim = sc.vict[(size_t) best][sc.vict_at[(size_t) best]++];
            out.push_back({in.il, in.e, victim.il, victim.e, in.recent - victim.recent});
        }
    }
}

void Engine::kick_async_rank(int predicted_written) {
    if (!async_swap_ || !async_rank_ || n_swap_ == 0 || freeze_experts_ || all_cached() || n_trade_ <= 0 ||
        recent_.empty() || !refill_.empty() || predicted_written <= 0 || loan_ret_.active())
        return;
    int nf = n_swap_;
    if (card_far_) nf = std::max(0, std::min(nf, kFarTrades));
    nf = std::min(nf, kSwapTrades);
    if (nf <= 0) return;
    const size_t ne = (size_t) n_expert_;
    const size_t total = layers_.size() * ne;
    std::unique_lock<std::mutex> lk(async_rank_->mu);
    // Wait for any previous job to finish touching req_* before overwriting it.
    async_rank_->done_cv.wait(lk, [&] { return async_rank_->done_seq == async_rank_->req_seq || async_rank_->quit; });
    if (async_rank_->quit) return;
    async_rank_->req_written = predicted_written;
    async_rank_->req_n_free = nf;
    async_rank_->req_n_trade = n_trade_;
    async_rank_->req_recent = recent_;
    async_rank_->req_resident.assign(total, 0);
    async_rank_->req_trade.resize(layers_.size());
    for (size_t il = 0; il < layers_.size(); ++il) {
        const Layer& L = layers_[il];
        async_rank_->req_trade[il] = L.trade;
        if (L.trade < 0) continue;
        for (size_t e = 0; e < ne; ++e)
            if (L.slot[e]) async_rank_->req_resident[il * ne + e] = 1;
    }
    // Predict settle_swaps() before the next follow(): every active swap lands into VRAM and clears coming_.
    for (int j = 0; j < n_swap_; ++j) {
        const Swap& s = swap_[(size_t) j];
        if (s.at.load() != Swap::kFree && s.il >= 0 && (size_t) s.il < layers_.size() && s.e >= 0 && s.e < n_expert_)
            async_rank_->req_resident[(size_t) s.il * ne + (size_t) s.e] = 1;
    }
    async_rank_->req_coming.assign(total, 0);
    ++async_rank_->req_seq;
    lk.unlock();
    async_rank_->cv.notify_one();
}

bool Engine::take_async_rank(int written, int n_free, std::vector<SwapPair>& out) {
    if (!async_rank_) return false;
    const size_t ne = (size_t) n_expert_;
    const size_t total = layers_.size() * ne;
    std::unique_lock<std::mutex> lk(async_rank_->mu);
    if (async_rank_->req_seq == 0 || async_rank_->req_written != written || async_rank_->req_n_free != n_free ||
        async_rank_->req_n_trade != n_trade_) {
        ++async_rank_misses_;
        return false;
    }
    async_rank_->done_cv.wait(lk, [&] { return async_rank_->done_seq == async_rank_->req_seq || async_rank_->quit; });
    if (async_rank_->quit) {
        ++async_rank_misses_;
        return false;
    }
    async_rank_->main_resident.assign(total, 0);
    for (size_t il = 0; il < layers_.size(); ++il) {
        const Layer& L = layers_[il];
        if (L.trade < 0) continue;
        for (size_t e = 0; e < ne; ++e)
            if (L.slot[e]) async_rank_->main_resident[il * ne + e] = 1;
    }
    const bool same = async_rank_->req_recent.size() == recent_.size() &&
                      async_rank_->req_resident.size() == total && async_rank_->req_coming.size() == coming_.size() &&
                      std::memcmp(async_rank_->req_recent.data(), recent_.data(), recent_.size() * sizeof(float)) ==
                          0 &&
                      std::memcmp(async_rank_->req_resident.data(), async_rank_->main_resident.data(), total) == 0 &&
                      std::memcmp(async_rank_->req_coming.data(), coming_.data(), coming_.size()) == 0;
    if (!same) {
        ++async_rank_misses_;
        return false;
    }
    out = async_rank_->result;
    ++async_rank_hits_;
    return true;
}

// The cache gives up what it has and is filled again for another reserve.  The experts on their way into it
// arrive first: their slots are about to go.
void Engine::resize_cache(int mib) {
    for (Engine* e = this; e; e = e->next_.get()) e->resize_card_cache(mib);
}

void Engine::resize_card_cache(int mib) {
    if (!opt_.gpu_experts || n_moe_ == 0) return;
    // As shrink_cache(): a frozen answer's cache does not change under it (the vram API resizes between
    // requests; unfreeze_experts() ends the freeze before one begins).  STRATA_GPU_EXPERTS holds it for the run.
    if (freeze_experts_ || expert_cap_ >= 0) return;
    const bool was_all_cached = all_cached();
    OnCard here(device_, split_);
    stop_async_ranker();
#if defined(STRATA_GPU_METAL)
    // Every Metal graph retains its indirect resources, including in the legacy memory mode.
    metal_sync_memory();
    metal_invalidate_graphs();
#endif
    sync_st("resize");
    finish_async_loan_return(true);
    // Drain in-flight swaps via settle_swaps() so pool_pin_[s.from], s.mirror, and s.spare are released cleanly
    // instead of leaking pins/spares or leaving stale metadata on Swap slots reused by later grow_cache() refills.
    settle_swaps();
    for (int j = 0; j < n_swap_; ++j) {
        Swap& s = swap_[(size_t) j];
        s.at.store(Swap::kFree);
        s.mirror = nullptr;
        s.spare = nullptr;
        s.out = -1;
        s.from = -1;
        s.gets = -1;
        s.takes = -1;
        s.adds = false;
        s.wait_freed = false;
    }
    std::fill(coming_.begin(), coming_.end(), (uint8_t) 0);
    for (Layer& L : layers_) std::fill(L.slot.begin(), L.slot.end(), nullptr);
    refill_.clear();
    staged_il_ = -1;
    ring_il_ = -1;
    drop_ring_next();
    cached_ = 0;
    exp_at_ = 0;
    prompt_cut_ = 0;
    stage_cut_ = 0;
    carry_cut_ = 0;
    // Snapshot VRAM BEFORE vmm_unmap(arena_, 0) so Windows WDDM DXGI CurrentUsage still includes the expert cache
    // that fill_expert_cache() will immediately re-map.
    VramBudgetSnapshot pre_unmap_snap{};
    if (pool_on_ && vmm_ && pool_claimed_) pre_unmap_snap = query_vram_snapshot(0, /*force=*/true);
    if (exp_ && vmm_) {
        vmm_unmap(arena_, 0);
        exp_ = nullptr;
    } else if (exp_) {
        dev_allocs_.erase(std::find(dev_allocs_.begin(), dev_allocs_.end(), (void*) exp_));
        ck(cudaFree(exp_), "resize");
        exp_ = nullptr;
    }
#if defined(STRATA_GPU_METAL)
    metal_cache_bytes_ = 0;
#endif
    opt_.vram_reserve_mib = mib < 0 ? asked_reserve_mib_ : mib;
    if (pool_on_ && vmm_ && pool_claimed_) {
        // Under --vram-pool, vmm_unmap(arena_, 0) only returns handles to vpool_ without releasing VRAM to the OS.
        // Physically release excess handles when the requested reserve rises (e.g. elastic strata-vision) and
        // reclaim up to the DXGI/CUDA-bounded cap when the reserve is lowered again.
        size_t free_b = 0, total_b = 0;
        ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        int new_reserve_mib = opt_.vram_reserve_mib >= 0 ? std::max(opt_.vram_reserve_mib, 256)
                                                         : default_reserve_mib(total_b, ram_tight_);
#if defined(_WIN32) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
        if (post_cache_budget_ && opt_.vram_reserve_mib < 0 && expert_cap_ < 0 && total_b <= (size_t(10) << 30))
            new_reserve_mib = std::max(new_reserve_mib, 512);
#endif
        reserve_mib_ = new_reserve_mib;
        const size_t target_reserve = size_t(reserve_mib_) << 20;
        const size_t cap_total = stage_pool_bytes_ > 0 ? up_to(stage_pool_bytes_, pg_) : pool_cap_bytes_;
        const size_t held_total = pool_bytes_total();
        const size_t room_cap = cap_total > held_total ? cap_total - held_total : 0;
        const VpoolResizePlan plan =
            plan_vpool_resize(pre_unmap_snap, vram_physical_, target_reserve, pg_, room_cap);
        if (plan.release_bytes > 0 && !vpool_.empty()) {
            size_t rel = 0;
            vpool_release((size_t) std::min<uint64_t>(plan.release_bytes, (uint64_t) SIZE_MAX), &rel);
            dxgi_reclaim_.note_reclaim(pre_unmap_snap.dxgi_valid, pre_unmap_snap.dxgi_usage_bytes, rel);
            if (rel > 0) vram_limiter_.reset();
        } else if (plan.claim_cap_bytes >= pg_) {
            const size_t add_cap = (size_t) std::min<uint64_t>(plan.claim_cap_bytes, (uint64_t) SIZE_MAX);
            size_t claimed = 0;
            const size_t limit_pool = vpool_bytes() + add_cap;
            if (!vpool_claim_to_budget(target_reserve, limit_pool, claimed)) {
                const size_t before = vpool_.size();
                vpool_claim(add_cap);
                claimed = (vpool_.size() - before) * pg_;
            }
            dxgi_reclaim_.note_alloc(claimed);
            if (claimed > 0) vram_limiter_.reset();
        }
    }
    if (stage_trims_ && stage_ && stage_full_ > stage_bytes_) {   // the whole layer again, cut for the new cache below
        if (up_) ck(cudaStreamSynchronize(cs(up_)), "resize");
        vmm_map(stage_map_, stage_map_.reserved, kArenaPiece, "the expert staging buffer");
        stage_bytes_ = stage_narrow_ = stage_wide_ = stage_full_;
    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    mxfp8_experts_on_ = false;
    if (moe_mxfp8::enabled()) {
        if (!moe_mxfp8::device_supported()) {
            std::fprintf(stderr,
                         "strata-poly: STRATA_POLY_MXFP8_EXPERTS=1 requires Blackwell sm_120a+; keeping native experts\n");
        } else if (card_route_supported() && (n_embd_ % 128) == 0 && (n_ff_exp_ % 128) == 0 && !opt_.dump && !split_ && n_moe_ > 0) {
            moe_mxfp8::warm();
            int n_mx_layers = 0;
            for (Layer& L : layers_) {
                if (L.moe && L.gu_type == 8u && L.u_type == 8u && L.d_type == 8u &&
                    L.h_s_gate.empty() && L.h_s_up.empty() && L.h_s_down.empty()) {
                    L.mxfp8_slots = true;
                    L.mxfp8_gu_bytes = moe_mxfp8::matrix_bytes(n_ff_exp_, n_embd_);
                    L.mxfp8_d_bytes = moe_mxfp8::matrix_bytes(n_embd_, n_ff_exp_);
                    ++n_mx_layers;
                }
            }
            if (n_mx_layers > 0) {
                mxfp8_experts_on_ = true;
                opt_.expert_swaps = 0;
                const int cap_exp = std::max(n_expert_, moe_mxfp8::kMaxExperts);
                mxfp8_blk_off_ = (int32_t*) dmalloc((size_t) (cap_exp + 1) * sizeof(int32_t), "MXFP8 prefill blk_off");
                mxfp8_blobs_ = (unsigned long long*) dmalloc((size_t) cap_exp * sizeof(unsigned long long), "MXFP8 blobs");
                h_mxfp8_blobs_ = (unsigned long long*) hmalloc((size_t) cap_exp * sizeof(unsigned long long), "MXFP8 host blobs");
                mxfp8_dec_x_ = dmalloc(moe_mxfp8::act_bytes(16, n_embd_), "MXFP8 decode x act");
                mxfp8_dec_h_ = dmalloc(moe_mxfp8::act_bytes((int64_t) std::max(16 * n_used_, card_rows()), n_ff_exp_),
                                       "MXFP8 decode h act");
                std::fprintf(stderr,
                             "strata-poly: STRATA_POLY_MXFP8_EXPERTS=1: converting cached Q8_0 routed experts in %d layers "
                             "to Blackwell sm_120a MXFP8 (mxf8f6f4 TC, 0 extra weight VRAM)\n",
                             n_mx_layers);
            } else {
                std::fprintf(stderr,
                             "strata-poly: STRATA_POLY_MXFP8_EXPERTS=1: no Q8_0 routed expert layers in this model; "
                             "keeping native experts\n");
            }
        }
    }
#endif
    fill_expert_cache();
    trim_stage();
    ensure_stage();
    if (prompt_lends_) {
        prompt_cut_ = (!prompt_lent_ ? prompt_map_.mapped : 0) +
                      (work_map_.base && !work_lent_ ? work_map_.mapped : 0);
        if (all_cached() && (prompt_lent_ || work_lent_)) {
            take_prompt(rows_);
            if (two_scratch_) use_scratch(false);
        }
    }
#if defined(STRATA_GPU_METAL)
    const bool allow_lazy_pool = !opt_.metal_balanced;
#else
    const bool allow_lazy_pool = true;
#endif
    if (allow_lazy_pool && !all_cached() && opt_.ram_experts_mib >= 0 && !pool_ && !bounded_pinned_) {
        if (init_unbounded_cold_pool(true)) {
            std::vector<uint8_t> keep = ram_keep();
            std::lock_guard<std::mutex> l(swap_m_);
            kept_.swap(keep);
        }
    }
    start_swaps();
    if (was_all_cached != all_cached()) {
        invalidate_card_moe_graphs();
        if (mmq_ && !all_cached() && !h_stage_[0]) stage_pins();
    }
}

// The launches the engine records as it runs take VRAM after the cache was sized: 180 to 200 MiB of an 8 GB card,
// most of it in the first request.  That is what the reserve is for.  From the second request on the cache keeps
// `keep` free: the reserve the caller named, else half the one it was filled for and 128 MiB at least, or the
// whole of it when the PC's RAM is tight for the model (default_reserve_mib(): with the reserve named, the laptop
// read as the release did; with half of it kept, 7% to 14% slower).  It gives back what another program took, its
// least used experts, and takes VRAM that came free again for the most used experts it lacks.  Filled again
// whole it went down with every program that held VRAM a moment, and never came back up.
bool Engine::mind_vram() {
    bool changed = false;
    for (Engine* e = this; e; e = e->next_.get()) changed = e->mind_card_vram() || changed;
    return changed;
}

bool Engine::mind_card_vram(bool allow_grow) {
#if defined(STRATA_GPU_METAL)
    (void) allow_grow;
    if (opt_.metal_balanced) return metal_mind_memory();
#endif
    if (!exp_ || reserve_mib_ <= 0) return false;
    // As shrink_cache(): a frozen answer's cache is the one its first token saw.
    if (freeze_experts_) return false;
    // Fast path for mid-generation checks (Engine::run / Engine::step): skip while transient prompt
    // buffers are mapped (take_prompt() manages its own quarter-reserve margin and lend_prompt() gives
    // them back after prefill), and rate-limit before touching OnCard, kv_step_bytes, or cudaMemGetInfo.
    if (!allow_grow) {
        if (prompt_lends_ && !all_cached() && (!prompt_lent_ || (work_map_.base && !work_lent_))) return false;
        constexpr int64_t kMidGenVramPollIntervalMs = 500;
        const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        if (vram_last_mid_poll_ms_ >= 0 && now_ms >= vram_last_mid_poll_ms_ &&
            (now_ms - vram_last_mid_poll_ms_) < kMidGenVramPollIntervalMs) {
            return false;
        }
        vram_last_mid_poll_ms_ = now_ms;
    }
    OnCard here(device_, split_);
    if (!vmm_) {   // a cache in one allocation is filled again
        size_t free_b = 0, total_b = 0;
        ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        if (vram_physical_) free_b = sizing_free_bytes(free_b);   // --vram-physical: the card's own free VRAM (NVML)
        const int64_t free = (int64_t) (free_b >> 20);   // this card's
        bool pressure = free < reserve_mib_ / 4;
#ifdef _WIN32
        if (!pressure && luid_valid_ && !vram_physical_) {   // --vram-physical: the budget is not the card's limit
            uint64_t budget = 0, usage = 0;
            std::string why;
            if (strata::platform::gpu_local_memory_budget(luid_, budget, usage, why)) {
                const char* wddm_env = std::getenv("STRATA_WDDM_MARGIN_MIB");
                const uint64_t margin =
                    (wddm_env && *wddm_env)
                        ? parse_wddm_vram_floor_bytes(wddm_env)
                        : std::min<uint64_t>((uint64_t) std::max(reserve_mib_ / 2, 64) << 20,
                                             kDefaultWddmVramFloorBytes);
                if (vram_saturating_add(usage, margin) > budget) pressure = true;
            }
        }
#endif
        if (!pressure) return false;
        resize_card_cache(opt_.vram_reserve_mib);
        return true;
    }
    const bool first_call = allow_grow && (minds_++ == 0);
    const VramBudgetConfig cfg = vram_budget_config();
    const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    const size_t cur_kv_step = kv_step_bytes();
    if (!vram_limiter_.should_poll(now_ms, cur_kv_step, first_call)) return false;
    vram_last_mid_poll_ms_ = now_ms;

    const VramBudgetSnapshot snap = query_vram_snapshot(0, /*force=*/true);
    const VramPressureDecision dec = evaluate_vram_budget(cfg, snap);
    if (dec.action == VramPressureAction::ShrinkAndFree) {
        const size_t target = (size_t) dec.shrink_target_bytes;
        const size_t had_arena_before = arena_.mapped;
        size_t released = 0;
        if (pool_on_ && target > 0 && !vpool_.empty()) {
            size_t rel = 0;
            vpool_release(target, &rel);
            released += rel;
        }
        const size_t need_arena = target > released ? target - released : 0;
        if (need_arena > 0 && arena_.mapped > 0) {
            const size_t had = arena_.mapped;
            shrink_cache(need_arena);
            if (pool_on_ && arena_.mapped < had && !vpool_.empty()) {
                size_t rel = 0;
                vpool_release(std::min(need_arena, had - arena_.mapped), &rel);
                released += rel;
            }
        }
        const uint64_t freed_from_vram =
            pool_on_ ? released : (had_arena_before > arena_.mapped ? had_arena_before - arena_.mapped : 0);
        dxgi_reclaim_.note_reclaim(snap.dxgi_valid, snap.dxgi_usage_bytes, freed_from_vram);
        held_is_budget();
        if (released > 0 || need_arena > 0) {
            std::fprintf(stderr,
                         "strata-poly: VRAM pressure guard: dxgi=%llu/%llu MiB %s=%llu MiB -> "
                         "arena=%zu MiB vpool=%zu MiB released=%zu MiB\n",
                         (unsigned long long) (snap.dxgi_usage_bytes >> 20),
                         (unsigned long long) (snap.dxgi_budget_bytes >> 20),
                         (vram_physical_ && vram_physical_on()) ? "card_free(nvml)" : "cuda_free",
                         (unsigned long long) (snap.cuda_free_bytes >> 20),
                         arena_.mapped >> 20, vpool_bytes() >> 20, released >> 20);
        }
        return true;
    }
    if (first_call || !allow_grow) return false;   // nothing is recorded before the first request; never grow mid-decode
    if (dec.action == VramPressureAction::GrowCache) {
        if (split_ && split_elastic_ && swaps_in_flight()) return false;
        if (pool_on_) {
            if (vpool_bytes() < (size_t) dec.grow_budget_bytes && pool_bytes_total() < pool_cap_bytes_) {
                size_t claimed = 0;
                const size_t room_cap = pool_cap_bytes_ - pool_bytes_total();
                const size_t add = std::min(room_cap, (size_t) dec.grow_budget_bytes - vpool_bytes());
                if (add >= pg_) {
                    vpool_claim_to_budget((size_t) dec.grow_margin_bytes, vpool_bytes() + add, claimed);
                    dxgi_reclaim_.note_alloc(claimed);
                }
            }
            const size_t have = vpool_bytes(), slack = 2 * cur_kv_step;
            if (have >= slack + (16u << 20)) {
                const size_t want = std::min(have - slack, (size_t) dec.grow_budget_bytes);
                if (want >= (16u << 20)) return grow_cache(want) > 0;
            }
            return false;
        }
        const size_t before_grow = arena_.mapped;
        const bool grew = grow_cache((size_t) dec.grow_budget_bytes) > 0;
        if (arena_.mapped > before_grow) dxgi_reclaim_.note_alloc(arena_.mapped - before_grow);
        return grew;
    }
    return false;
}

// A read of several calls copies each layer's experts that are not cached through the staging buffer, a round
// at a time, and again for each call: at 1 GiB, a layer of GLM 5.3 Flash Q2_K (about 2.4 GiB) went through in
// three rounds a call.  For the read the buffer grows to stage_wide_, which holds the layer, with VRAM the
// expert cache gives up (its least used experts) when the card has not that much free; narrow_stage() gives it
// back.  VRAM the card does not give leaves the buffer as it was.
// A call of kStageRows rows or more needs the buffers lend_prompt() gave the expert cache: it takes the VRAM back,
// the cache's least used experts first, and maps them again.  The products' work memory (work_map_) is lent from
// the start, so the first prompt takes it here.
size_t Engine::layout_prompt_buffers(int cap_rows, bool assign) {
    cap_rows = std::clamp(cap_rows, std::min(rows_, kStageRows), std::max(rows_, 1));
    size_t cap_batch_floats = 0;
    if (two_scratch_) {
        float* const prev_scratch = scratch_;
        const int prev_buf_rows = buf_rows_;
        const size_t prev_at = scratch_at_;
        const bool was_batch = prompt_scratch_;
        scratch_ = nullptr;
        buf_rows_ = cap_rows;
        scratch_at_ = 0;
        shared_scratch();
        assign_scratch();
        cap_batch_floats = scratch_at_;
        scratch_ = prev_scratch;
        buf_rows_ = prev_buf_rows;
        scratch_at_ = prev_at;
        if (!assign && prev_scratch != nullptr) use_scratch(was_batch);
    }
    const size_t rr = (size_t) cap_rows * (size_t) n_used_;
    const size_t sizes[] = {
        rr * 2 * (size_t) n_ff_exp_ * sizeof(float),
        rr * (size_t) n_ff_exp_ * sizeof(float),
        rr * (size_t) n_embd_ * sizeof(float),
        rr * sizeof(float),
        Mmq::q8_bytes((int64_t) rr, n_embd_),
        Mmq::q8_bytes((int64_t) rr, n_ff_exp_),
        prompt_mixed_tiles_ ? Mmq::q8_bytes((int64_t) rr, n_embd_) : 0,
        Mmq::q8_bytes(cap_rows, prompt_q_max_),
        two_scratch_ ? cap_batch_floats * sizeof(float) : 0,
    };
    size_t at[9], total = 0;
    for (int i = 0; i < 9; ++i) {
        at[i] = total;
        total += (sizes[i] + 255) / 256 * 256;
    }
    if (assign && prompt_map_.base) {
        uint8_t* const base = (uint8_t*) prompt_map_.base;
        gu_ = (float*) (base + at[0]);
        hx_ = (float*) (base + at[1]);
        dx_ = (float*) (base + at[2]);
        hf_ = (float*) (base + at[3]);
        mq_ = base + at[4];
        mq2_ = base + at[5];
        mqu_ = prompt_mixed_tiles_ ? base + at[6] : nullptr;
        mqx_ = base + at[7];
        mqx_bytes_ = sizes[7];
        prompt_cap_rows_ = cap_rows;
        if (two_scratch_) {
            scratch_batch_ = (float*) (base + at[8]);
            use_scratch(prompt_scratch_);
        }
    }
    return total;
}

size_t Engine::reclaimable_cache_headroom() {
    const size_t slack = std::max(kArenaPiece, 2 * kv_step_bytes());
    const VramBudgetConfig cfg = vram_budget_config();
    const VramBudgetSnapshot snap = query_vram_snapshot(0, /*force=*/true);
    if (pool_on_) {
        const VramPressureDecision dec = evaluate_vram_budget(cfg, snap);
        if (dec.action == VramPressureAction::ShrinkAndFree) return 0;
        const size_t have = vpool_bytes();
        return have > slack ? have - slack : 0;
    }
    const uint64_t room = reclaimable_cache_headroom_bytes(cfg, snap, slack);
    return (size_t) std::min<uint64_t>(room, (uint64_t) SIZE_MAX);
}

void Engine::take_prompt(int need_rows) {
    finish_async_loan_return(true);
    int want_rows = rows_;
    if (prompt_lends_) {
        if (draft_ && need_rows > 0 && need_rows < rows_)
            need_rows = (int) std::min<int64_t>(rows_, (int64_t) need_rows * 4);
        if (need_rows > 0 && need_rows < rows_)
            want_rows = std::clamp((need_rows + 255) / 256 * 256, std::min(rows_, 256), rows_);
        if (!prompt_lent_ && prompt_cap_rows_ > want_rows) want_rows = prompt_cap_rows_;
    }
    const size_t want_bytes = prompt_lends_ ? layout_prompt_buffers(want_rows, false) : prompt_bytes_;
    const bool need_prompt = prompt_lends_ && (prompt_lent_ || prompt_map_.mapped < want_bytes);
    if (!need_prompt && !work_lent_) {
        if (prompt_lends_ && prompt_cap_rows_ != want_rows) layout_prompt_buffers(want_rows, true);
        if (two_scratch_ && !prompt_scratch_) use_scratch(true);
        return;
    }
    if (up_) ck(cudaStreamSynchronize(cs(up_)), "a prompt's buffers");
    sync_st("a prompt's buffers");
    const size_t grain = pool_on_ ? pg_ : grain_;
    const size_t target_prompt = up_to(want_bytes, grain);
    const size_t cur_prompt = prompt_lent_ ? 0 : prompt_map_.mapped;
    const size_t mine = need_prompt && target_prompt > cur_prompt ? target_prompt - cur_prompt : 0;
    const size_t want = mine + (work_lent_ ? up_to(work_bytes_, grain) : 0);
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
#ifdef _WIN32
    if (!pool_on_ && !vram_physical_ && luid_valid_) {
        uint64_t dxgi_budget = 0, dxgi_usage = 0;
        std::string why;
        if (strata::platform::gpu_local_memory_budget(luid_, dxgi_budget, dxgi_usage, why)) {
            const size_t dxgi_free =
                dxgi_budget > dxgi_usage ? (size_t) std::min<uint64_t>(dxgi_budget - dxgi_usage, SIZE_MAX) : 0;
            free_b = std::min(free_b, dxgi_free);
        }
    }
#endif
    if (vram_physical_) free_b = sizing_free_bytes(free_b);   // --vram-physical: the card's own free VRAM (NVML)
    if (pool_on_) free_b = vpool_bytes();
    const size_t quarter = pool_on_ ? 0 : (size_t(std::max(reserve_mib_, 0)) << 20) / 4;
    if (exp_ && free_b < want + quarter) {
        const size_t need = want + quarter - free_b;
        const size_t had = arena_.mapped;
        shrink_cache(need);
        held_is_budget();
        prompt_cut_ += had - arena_.mapped;
    }
    if (pool_on_ && pool_claimed_ && vpool_bytes() < want) {
        size_t claimed = 0;
        const VramBudgetConfig cfg = vram_budget_config();
        const VramBudgetSnapshot snap = query_vram_snapshot(want - vpool_bytes(), /*force=*/true);
        const VramPressureDecision dec = evaluate_vram_budget(cfg, snap);
        size_t target_pool = std::max(pool_cap_bytes_, vpool_bytes() + (want - vpool_bytes()));
        if (stage_pool_bytes_ > 0) target_pool = std::min(target_pool, up_to(stage_pool_bytes_, pg_));
        vpool_claim_to_budget((size_t) dec.effective_margin_bytes, target_pool, claimed);
        dxgi_reclaim_.note_alloc(claimed);
    }
    const size_t prev_prompt = prompt_map_.mapped;
    const size_t prev_work = work_map_.mapped;
    if (need_prompt) {
        vmm_map(prompt_map_, want_bytes, SIZE_MAX, "a prompt's buffers");
        prompt_lent_ = false;
    }
    if (prompt_lends_ && prompt_cap_rows_ != want_rows) layout_prompt_buffers(want_rows, true);
    if (work_lent_) {
        vmm_map(work_map_, work_bytes_, SIZE_MAX, "the prompt products' work memory");
        work_lent_ = false;
    }
    if (!pool_on_ || !pool_claimed_) {
        const size_t added =
            (prompt_map_.mapped > prev_prompt ? prompt_map_.mapped - prev_prompt : 0) +
            (work_map_.mapped > prev_work ? work_map_.mapped - prev_work : 0);
        dxgi_reclaim_.note_alloc(added);
    }
    if (two_scratch_) use_scratch(true);
}

// Between prompts, the expert cache has the VRAM of the buffers only a prompt's calls use (alloc()), the scratch's
// layout for a prompt's batch among them: a call of a few tokens has its own.
void Engine::lend_prompt() {
    if (two_scratch_ && prompt_scratch_) use_scratch(false);
    if (prompt_lent_ || !prompt_lends_ || freeze_experts_ || !exp_ || all_cached()) return;
    sync_st("a prompt's buffers");
    const size_t unmapped_prompt = prompt_map_.mapped;
    vmm_unmap(prompt_map_, 0);
    prompt_lent_ = true;
    size_t unmapped_work = 0;
    if (work_map_.base && !work_lent_) {   // (whole pieces: alloc() rounds it to them)
        unmapped_work = work_map_.mapped;
        vmm_unmap(work_map_, 0);
        work_lent_ = true;
    }
    size_t want_grow = prompt_cut_;
    prompt_cut_ = 0;
    work_over_ = 0;
    if (std::exchange(prompt_init_mapped_, false)) {
        want_grow = std::max(want_grow, unmapped_prompt + unmapped_work);
    }
    if (want_grow > 0) {
        const size_t grow = std::min(want_grow, reclaimable_cache_headroom());
        if (grow > 0) {
            const size_t before_grow = arena_.mapped;
            grow_cache(grow, true);
            if ((!pool_on_ || !pool_claimed_) && arena_.mapped > before_grow) dxgi_reclaim_.note_alloc(arena_.mapped - before_grow);
        } else held_is_budget();
    } else {
        held_is_budget();
    }
}

void Engine::widen_stage(bool two_layers) {
    finish_async_loan_return(true);
    // STRATA_POLY_STAGE_NEXT: two layers' width only for a read whose layers copy the next one's experts (read())
    size_t wide = two_layers || !stage_wide1_ ? stage_wide_ : std::min(stage_wide_, stage_wide1_);
    if (stage_lent_ || wide <= stage_narrow_) return;
    if (up_) ck(cudaStreamSynchronize(cs(up_)), "the expert staging buffer");
    sync_st("the expert staging buffer");
    drop_ring_next();
    const size_t want = up_to(wide + 256 + kTail, pool_on_ ? pg_ : grain_) - stage_map_.mapped;
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    if (vram_physical_) free_b = sizing_free_bytes(free_b);   // --vram-physical: the card's own free VRAM (NVML)
    if (pool_on_) free_b = vpool_bytes();   // what the card has is the pool's
    const size_t quarter = pool_on_ ? 0 : (size_t(std::max(reserve_mib_, 0)) << 20) / 4;
    if (exp_ && free_b < want + quarter) {
        const size_t had = arena_.mapped;
        shrink_cache(want + quarter - free_b);
        held_is_budget();
        stage_cut_ += had - arena_.mapped;
    }
    if (pool_on_ && pool_claimed_ && vpool_bytes() < want) {
        size_t claimed = 0;
        const VramBudgetConfig cfg = vram_budget_config();
        const VramBudgetSnapshot snap = query_vram_snapshot(want - vpool_bytes(), /*force=*/true);
        const VramPressureDecision dec = evaluate_vram_budget(cfg, snap);
        size_t target_pool = std::max(pool_cap_bytes_, vpool_bytes() + (want - vpool_bytes()));
        if (stage_pool_bytes_ > 0) target_pool = std::min(target_pool, up_to(stage_pool_bytes_, pg_));
        vpool_claim_to_budget((size_t) dec.effective_margin_bytes, target_pool, claimed);
        dxgi_reclaim_.note_alloc(claimed);
    }
    const size_t prev_stage = stage_map_.mapped;
    stage_lent_ = true;   // narrow_stage() gives back what was cut even if the map below fails
    try {
        vmm_map(stage_map_, wide + 256 + kTail, SIZE_MAX, "the expert staging buffer");
    } catch (const std::runtime_error&) {
        // STRATA_POLY_STAGE_NEXT's two layers did not fit (a frozen cache gives none back): one layer, as without it
        bool one = false;
        if (stage_wide1_ > stage_narrow_ && stage_wide1_ < wide) {
            try {
                vmm_map(stage_map_, stage_wide1_ + 256 + kTail, SIZE_MAX, "the expert staging buffer");
                wide = stage_wide1_;
                one = true;
            } catch (const std::runtime_error&) {
            }
        }
        if (!one) {
            narrow_stage();
            return;
        }
    }
    if ((!pool_on_ || !pool_claimed_) && stage_map_.mapped > prev_stage)
        dxgi_reclaim_.note_alloc(stage_map_.mapped - prev_stage);
    stage_bytes_ = wide;
    stage_two_ = wide > stage_wide1_ && stage_wide1_ > 0;
    staged_il_ = -1;
    ring_il_ = -1;
    for (Ahead& g : ahead_) g.il = -1;
    drop_ring_next();
}

// The read is done: the staging buffer goes back to stage_narrow_, and the expert cache takes back what it gave
// up for it, the most used experts it lacks.
void Engine::narrow_stage() {
    finish_async_loan_return(true);
    if (!stage_lent_ && stage_cut_ == 0) return;
    if (stage_lent_) {
        if (up_) ck(cudaStreamSynchronize(cs(up_)), "the expert staging buffer");
        sync_st("the expert staging buffer");
        drop_ring_next();
        vmm_unmap(stage_map_, stage_narrow_ + 256 + kTail);
        stage_bytes_ = stage_narrow_;
        stage_two_ = false;
        staged_il_ = -1;
        ring_il_ = -1;
        for (Ahead& g : ahead_) g.il = -1;
        stage_lent_ = false;
    }
    if (exp_ && stage_cut_ > 0) {
        const size_t grow = std::min(stage_cut_, reclaimable_cache_headroom());
        if (grow > 0) {
            const size_t before_grow = arena_.mapped;
            grow_cache(grow, true);
            if ((!pool_on_ || !pool_claimed_) && arena_.mapped > before_grow) dxgi_reclaim_.note_alloc(arena_.mapped - before_grow);
        } else held_is_budget();
    }
    stage_cut_ = 0;
}

void Engine::end_read() {
    full_graph_synced_ = false;
    OnCard here(device_, split_);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (dense_tc_ && dense_tc_->has_scratch()) {
        sync_st("dense_tc release");
        dense_tc_->release();
    }
#endif
#if !defined(STRATA_GPU_METAL)
    if (async_return_ && !freeze_experts_ && !split_ && up_ && n_swap_ > 0) {
        size_t reclaim = 0;
        if (stage_lent_ || stage_cut_ > 0) {
            if (stage_lent_) {
                finish_async_loan_return(true);
                ck(cudaStreamSynchronize(cs(up_)), "the expert staging buffer");
                sync_st("the expert staging buffer");
                drop_ring_next();
                vmm_unmap(stage_map_, stage_narrow_ + 256 + kTail);
                stage_bytes_ = stage_narrow_;
                stage_two_ = false;
                staged_il_ = -1;
                ring_il_ = -1;
                for (Ahead& g : ahead_) g.il = -1;
                stage_lent_ = false;
            }
            reclaim += stage_cut_;
            stage_cut_ = 0;
        }
        if (carry_lent_ || carry_cut_ > 0) {
            if (carry_lent_) {
                finish_async_loan_return(true);
                ck(cudaStreamSynchronize(cs(up_)), "a read's rows");
                sync_st("a read's rows");
                vmm_unmap(carry_map_, 0);
                carry_lent_ = false;
            }
            reclaim += carry_cut_;
            carry_cut_ = 0;
        }
        if (prompt_lends_) {
            if (two_scratch_ && prompt_scratch_) use_scratch(false);
            if (!prompt_lent_ && exp_ && !all_cached()) {
                sync_st("a prompt's buffers");
                const size_t unmapped_prompt = prompt_map_.mapped;
                vmm_unmap(prompt_map_, 0);
                prompt_lent_ = true;
                size_t unmapped_work = 0;
                if (work_map_.base && !work_lent_) {
                    unmapped_work = work_map_.mapped;
                    vmm_unmap(work_map_, 0);
                    work_lent_ = true;
                }
                size_t want_grow = prompt_cut_;
                prompt_cut_ = 0;
                work_over_ = 0;
                if (std::exchange(prompt_init_mapped_, false)) {
                    want_grow = std::max(want_grow, unmapped_prompt + unmapped_work);
                }
                reclaim += want_grow;
            }
        }
        if (exp_ && reclaim > 0) {
            const size_t grow = std::min(reclaim, reclaimable_cache_headroom());
            if (grow > 0) {
                const size_t before_grow = arena_.mapped;
                grow_cache(grow, true);
                if ((!pool_on_ || !pool_claimed_) && arena_.mapped > before_grow) dxgi_reclaim_.note_alloc(arena_.mapped - before_grow);
            } else held_is_budget();
        }
        if (next_) next_->end_read();
        return;
    }
#endif
    const size_t extra_cut = (prompt_lends_ && !prompt_lent_ && !freeze_experts_ && exp_ && !all_cached())
                                 ? std::exchange(stage_cut_, 0) + std::exchange(carry_cut_, 0)
                                 : 0;
    if (stage_lent_ || stage_cut_ > 0) narrow_stage();
    if (carry_lent_ || carry_cut_ > 0) carry_give();
    prompt_cut_ += extra_cut;
    if (prompt_lends_) lend_prompt();
    if (next_) next_->end_read();
}

// ROCm on Linux lends nothing (vmm_unmap() gives VRAM back only with its addresses), so the staging buffer is a
// whole layer for the run: 1,033 MiB for Inkling 2 Mini IQ4_NL, whose last four layers are Q8_0 (128 experts of
// 8.1 MiB).  A call copies through it only the experts the cache lacks, so once the cache is filled the buffer is
// cut to the most of those a layer has, with a margin for the experts the attention caches may still take from
// the cache as they grow (spread over the layers by bytes) plus kStageSpare, and the VRAM goes to the expert cache.
// It keeps room for vram_ahead()'s groups of 4 slots, so that ahead_slots_ and the router launches that go with it
// stay as they were (HIP builds no mirror, so nothing is uploaded into them).  A call that lacks more experts than
// the buffer holds copies them in rounds, as a call of a layer larger than the buffer always did.  Where a row's
// product depends on the launch's rows (Mmq::split_exact() false: RDNA4's default BLAS loop, CDNA's stream-k) its last
// bits then differ from one round's; the margin keeps that to a cache that lost more than the attention caches take,
// which a frozen cache never does.  STRATA_POLY_STAGE_FIT=0 keeps the whole layer.
void Engine::trim_stage() {
#if defined(STRATA_VMM_RELEASE_WITH_ADDRESSES) && !defined(STRATA_GPU_METAL)
    constexpr int kStageSpare = 4, kAheadSlots = 4;
    if (!stage_trims_ || !mmq_ || !stage_ || !exp_ || all_cached()) return;
    // what the cache may still give up: the attention caches still to map, and the reserve that mind_vram() keeps
    // free once the recorded launches have taken theirs
    size_t kv_left = size_t(std::max(reserve_mib_, 0)) << 20;
    for (const Kv& k : kv_) kv_left += k.reserved - k.mapped;
    for (const Seq& q : seqs_)
        for (const Kv& k : q.kv) kv_left += k.reserved - k.mapped;
    size_t slots = 0;   // a slot of each MoE layer
    for (const Layer& L : layers_)
        if (L.moe) slots += L.slot_bytes ? L.slot_bytes : L.gu_step + L.d_bytes;
    const int spare = kStageSpare + (slots ? (int) ((kv_left + slots - 1) / slots) : 0);
    size_t miss = 0;
    for (const Layer& L : layers_) {
        if (!L.moe) continue;
        int lacks = 0;
        for (int e = 0; e < n_expert_; ++e) lacks += !L.slot[(size_t) e];
        miss = std::max(miss, (size_t) std::min(lacks + spare, n_expert_) * (L.gu_step + L.d_bytes));
    }
    const size_t stride = (slot_max_ + 4095) / 4096 * 4096;   // ahead_stride_, set later in load()
    // vram_ahead()'s groups, and card_rows() slots so that far_plan()'s buffer still fits (STRATA_POLY_CARD_FAR)
    const size_t floor = (size_t) std::max((kAheadGroups + 1) * kAheadSlots, card_rows()) * stride;
    const size_t want = std::min(stage_bytes_, std::max(miss, floor));
    const size_t piece = stage_map_.pieces.empty() ? kArenaPiece : stage_map_.pieces.front().second;
    const size_t had = stage_map_.mapped, now = up_to(want + 256 + kTail, piece);
    if (now + kArenaPiece > had) {   // less than a piece of the cache to gain
        std::fprintf(stderr, "strata-poly: the expert staging buffer stays at %zu MiB: a call may copy %zu MiB "
                             "(%d experts spare a layer for %zu MiB the cache may still give up)\n",
                     stage_bytes_ >> 20, want >> 20, spare, kv_left >> 20);
        return;
    }
    if (up_) ck(cudaStreamSynchronize(cs(up_)), "the expert staging buffer");
    sync_st("the expert staging buffer");
    drop_ring_next();
    vmm_unmap(stage_map_, want + 256 + kTail);   // whole pieces: what it keeps covers `want`
    const size_t was = stage_bytes_, freed = had - stage_map_.mapped;
    stage_bytes_ = stage_narrow_ = stage_wide_ = std::min(was, stage_map_.mapped - 256 - kTail);   // whole pieces' worth
    staged_il_ = -1;
    ring_il_ = -1;
    for (Ahead& g : ahead_) g.il = -1;
    const int before = cached_;
    // STRATA_GPU_EXPERTS holds the cache to its N: the buffer is cut all the same, and the VRAM stays free.  A freeze
    // (STRATA_FREEZE_EXPERTS) holds the cache still from the first request on, not during the load.
    const bool frozen = std::exchange(freeze_experts_, false);
    const int took = expert_cap_ < 0 ? grow_cache(freed) : 0;
    freeze_experts_ = frozen;
    std::fprintf(stderr, "strata-poly: the expert staging buffer %zu -> %zu MiB (the most a layer's call copies); the "
                         "expert cache %d -> %d experts\n",
                 was >> 20, stage_bytes_ >> 20, before, before + took);
#endif
}

// The cache's VRAM and the attention caches' as they are now become the budget cover() keeps them to.
void Engine::held_is_budget() {
    budget_ = arena_.mapped + other_rows();
    for (const Kv& k : kv_) budget_ += k.mapped;
}

float* Engine::seq_state(int s, const float* p) const {
    const float* base = s == bound_ ? state_ : seqs_[(size_t) s].state;
    return const_cast<float*>(base) + (p - state_);
}

// The buffers of every sequence were asked for in the same order with the same sizes (kv_alloc(), seq_alloc()).
void* Engine::seq_buf(int s, const void* p) const {
    const std::vector<Buf>& to = s == bound_ ? bufs_ : seqs_[(size_t) s].bufs;
    const auto* q = (const uint8_t*) p;
    for (size_t i = 0; i < bufs_.size(); ++i) {
        const Buf& b = bufs_[i];
#if defined(STRATA_GPU_METAL)
        const size_t all = b.capacity;
#else
        const size_t all = b.per ? (size_t) ((opt_.max_context + b.per - 1) / b.per) * b.bytes : b.bytes;
#endif
        const auto* at = (const uint8_t*) b.p;
        if (q >= at && q < at + all) {
#if defined(STRATA_GPU_METAL)
            if ((size_t) (q - at) >= to[i].capacity) throw std::logic_error("seq_buf: destination capacity");
#endif
            return (uint8_t*) to[i].p + (q - at);
        }
    }
    throw std::logic_error("seq_buf: not in a buffer of the sequence");
}

// The VRAM the attention caches of the sequences that are not bound hold.
size_t Engine::other_rows() const {
    size_t b = 0;
    for (const Seq& q : seqs_)
        for (const Kv& k : q.kv) b += k.mapped;
    return b;
}

// `bytes` more VRAM at the cache's end, for the experts it lacks that are used most (use per byte, as
// fill_expert_cache() chooses), side by side by layer.  VRAM the card does not give is not an error: the cache
// keeps what was mapped.  Returns the experts it took.  `later`: the follower uploads them while the answer is
// written (follow()), in place of a wait here: 57 ms for the 148 experts Gemma 4 lent a read's staging buffer.
// Options::lock_experts: an expert that comes back this way keeps its slot in the mirror (refills_mirror()).
int Engine::grow_cache(size_t bytes, bool later) {
    if (!vmm_ || !exp_) return 0;
    // As shrink_cache(): a frozen answer's cache does not change under it.
    if (freeze_experts_) return 0;
    const bool was_all_cached = all_cached();
    later = later && n_swap_ > 0;
    settle_swaps();
    sync_st("the expert cache");
    if (swap_st_) ck(cudaStreamSynchronize(cs(swap_st_)), "the expert cache");
    const bool use_async_loan =
#if defined(STRATA_GPU_METAL)
        false;
#else
        later && async_return_ && !split_ && up_ != nullptr;
#endif
    struct Cand {
        int il, e;
        double value;
    };
    std::vector<Cand> cands;
    for (int il = 0; il < (int) layers_.size(); ++il) {
        const Layer& L = layers_[(size_t) il];
        if (L.trade < 0) continue;
        for (int e = 0; e < n_expert_; ++e) {
            const size_t i = (size_t) il * n_expert_ + e;
            if (L.slot[(size_t) e] || (!coming_.empty() && coming_[i])) continue;
            double used = (double) ((prior_.empty() ? 0 : prior_[i]) + use_[i]);
            if (use_async_loan) {
                if (i < prompt_use_.size()) used += 10.0 * (double) prompt_use_[i];
                if (i < recent_.size()) used += (double) recent_[i];
            }
            cands.push_back({il, e, used / (double) L.slot_bytes});
        }
    }
    if (cands.empty()) return 0;
    try {
        vmm_map(arena_, std::min(arena_.mapped + bytes, arena_.reserved), kArenaPiece, "the expert cache");
    } catch (const std::runtime_error&) {
    }
    if (arena_.mapped < exp_at_ + kTail) return 0;
    zero_vram(exp_ + exp_at_, arena_.mapped - exp_at_);   // the new slots' tails
    std::stable_sort(cands.begin(), cands.end(),
                     [](const Cand& a, const Cand& b) { return a.value != b.value ? a.value > b.value : a.e < b.e; });
    std::vector<Cand> taken;
    size_t room = arena_.mapped - kTail - exp_at_;
    for (const Cand& c : cands) {
        const size_t n = layers_[(size_t) c.il].slot_bytes;
        if (n > room) continue;
        room -= n;
        taken.push_back(c);
    }
    if (use_async_loan && !taken.empty()) {
        // Keep usage-descending order so the hottest post-prefill experts land in batch 0 first.
        sync_st("the expert cache");   // ensure zero_vram(exp_ + exp_at_) completes on st_ before up_ copies into slots
        std::vector<LoanEntry> entries;
        entries.reserve(taken.size());
        for (const Cand& c : taken) {
            Layer& L = layers_[(size_t) c.il];
            uint8_t* s = exp_ + exp_at_;
            exp_at_ += L.slot_bytes;
            coming_[(size_t) c.il * n_expert_ + (size_t) c.e] = 1;
            entries.push_back({c.il, c.e, s, mirror(c.il, c.e)});
        }
        begin_async_loan_return(std::move(entries));
        staged_il_ = -1;
        ring_il_ = -1;
        drop_ring_next();
        held_is_budget();
        return (int) taken.size();
    }
    std::sort(taken.begin(), taken.end(),
              [](const Cand& a, const Cand& b) { return a.il != b.il ? a.il < b.il : a.e < b.e; });
    std::vector<std::pair<int, int>> to_give;
    for (const Cand& c : taken) {
        Layer& L = layers_[(size_t) c.il];
        uint8_t* s = exp_ + exp_at_;
        exp_at_ += L.slot_bytes;
        if (later) {
            refill_.push_back({c.il, c.e, s});
            coming_[(size_t) c.il * n_expert_ + c.e] = 1;
            continue;
        }
        const size_t e = (size_t) c.e;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
        if (L.mxfp8_slots) {
            const size_t total_mx = 2 * L.mxfp8_gu_bytes + L.mxfp8_d_bytes;
            std::vector<uint8_t> mx_tmp(total_mx);
            moe_mxfp8::convert_q8_0_host(L.exp_gate + e * L.gu_stride, mx_tmp.data(), n_ff_exp_, n_embd_);
            moe_mxfp8::convert_q8_0_host(L.exp_up + e * L.u_stride, mx_tmp.data() + L.mxfp8_gu_bytes, n_ff_exp_, n_embd_);
            moe_mxfp8::convert_q8_0_host(L.exp_down + e * L.d_bytes, mx_tmp.data() + 2 * L.mxfp8_gu_bytes, n_embd_, n_ff_exp_);
            h2d(s, mx_tmp.data(), total_mx);
        } else
#endif
        if (const uint8_t* m = mirror(c.il, c.e)) {
            h2d(s, m, L.gu2() + L.d_bytes);
            if (!refills_mirror()) to_give.emplace_back(c.il, c.e);
        } else {
            h2d(s, L.exp_gate + e * L.gu_stride, L.gu_bytes);
            h2d(s + L.gu_bytes, L.exp_up + e * L.u_stride, L.u_bytes);
            h2d(s + L.gu2(), L.exp_down + e * L.d_bytes, L.d_bytes);
        }
        L.slot[e] = s;
        ++cached_;
    }
    if (!to_give.empty()) {
        sync_st("the expert cache");   // h2d() on st_ reads mirror buffers before they return to mirror_spare_
        for (const auto& [il, e] : to_give) mirror_give(il, e);
    }
    staged_il_ = -1;
    ring_il_ = -1;
    drop_ring_next();
    held_is_budget();
    if (was_all_cached != all_cached()) invalidate_card_moe_graphs();
    return (int) taken.size();
}

// The slots grow_cache() left to the follower that it has not asked for yet, filled here: the cache is about to
// be cut or sized again, and an empty slot of it is lost to both.
void Engine::fill_now() {
    finish_async_loan_return(true);
    std::vector<std::pair<int, int>> to_give;
    for (const Refill& r : refill_) {
        Layer& L = layers_[(size_t) r.il];
        const size_t e = (size_t) r.e;
        if (const uint8_t* m = mirror(r.il, r.e)) {
            h2d(r.slot, m, L.gu2() + L.d_bytes);
            if (!refills_mirror()) to_give.emplace_back(r.il, r.e);
        } else {
            h2d(r.slot, L.exp_gate + e * L.gu_stride, L.gu_bytes);
            h2d(r.slot + L.gu_bytes, L.exp_up + e * L.u_stride, L.u_bytes);
            h2d(r.slot + L.gu2(), L.exp_down + e * L.d_bytes, L.d_bytes);
        }
        L.slot[e] = r.slot;
        coming_[(size_t) r.il * n_expert_ + e] = 0;
        ++cached_;
    }
    if (!to_give.empty()) {
        sync_st("the expert cache");   // h2d() on st_ reads mirror buffers before they return to mirror_spare_
        for (const auto& [il, e] : to_give) mirror_give(il, e);
    }
    refill_.clear();
}

void Engine::begin_async_loan_return(std::vector<LoanEntry> entries) {
#if defined(STRATA_GPU_METAL)
    (void) entries;
#else
    if (entries.empty()) return;
    finish_async_loan_return(true);
    const size_t batches = (entries.size() + kLoanReturnBatch - 1) / kLoanReturnBatch;
    loan_ret_.events.reserve(batches);
    while (loan_ret_.events.size() < batches) {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming | cudaEventBlockingSync) != cudaSuccess) {
            (void) cudaGetLastError();
            // Fall back to synchronous upload if event creation fails
            for (const LoanEntry& le : entries) {
                Layer& L = layers_[(size_t) le.il];
                const size_t e = (size_t) le.e;
                if (le.mirror) {
                    h2d(le.slot, le.mirror, L.gu2() + L.d_bytes);
                } else {
                    h2d(le.slot, L.exp_gate + e * L.gu_stride, L.gu_bytes);
                    h2d(le.slot + L.gu_bytes, L.exp_up + e * L.u_stride, L.u_bytes);
                    h2d(le.slot + L.gu2(), L.exp_down + e * L.d_bytes, L.d_bytes);
                }
                L.slot[e] = le.slot;
                coming_[(size_t) le.il * (size_t) n_expert_ + e] = 0;
                ++cached_;
            }
            sync_st("the expert cache");
            for (const LoanEntry& le : entries)
                if (le.mirror && !refills_mirror()) mirror_give(le.il, le.e);
            return;
        }
        loan_ret_.events.push_back(ev);
    }
    bool need_pin = false;
    for (const LoanEntry& le : entries)
        if (!le.mirror) {
            need_pin = true;
            break;
        }
    if (need_pin && slot_max_ > loan_pin_bytes_) {
        for (int b = 0; b < 2; ++b) {
            if (!loan_pin_[b]) loan_pin_[b] = (uint8_t*) hmalloc(slot_max_, "pinned loan return");
            if (!loan_pin_ev_[b]) {
                cudaEvent_t ev = nullptr;
                ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming | cudaEventBlockingSync), "loan pin event");
                loan_pin_ev_[b] = ev;
            }
        }
        loan_pin_bytes_ = slot_max_;
    }
    loan_ret_.entries = std::move(entries);
    loan_ret_.landed = 0;
    loan_ret_.published = 0;
    loan_ret_.copy_error.clear();
    loan_ret_.recorded.store(0, std::memory_order_relaxed);
    loan_ret_.done.store(false, std::memory_order_relaxed);
    try {
        loan_ret_.worker = std::thread([this] {
            copy_loan_batches();
            loan_ret_.done.store(true, std::memory_order_release);
        });
    } catch (...) {
        // Fallback: upload synchronously on st_ if thread spawn fails
        std::vector<LoanEntry> fallback = std::move(loan_ret_.entries);
        for (const LoanEntry& le : fallback) {
            Layer& L = layers_[(size_t) le.il];
            const size_t e = (size_t) le.e;
            if (le.mirror) {
                h2d(le.slot, le.mirror, L.gu2() + L.d_bytes);
            } else {
                h2d(le.slot, L.exp_gate + e * L.gu_stride, L.gu_bytes);
                h2d(le.slot + L.gu_bytes, L.exp_up + e * L.u_stride, L.u_bytes);
                h2d(le.slot + L.gu2(), L.exp_down + e * L.d_bytes, L.d_bytes);
            }
            L.slot[e] = le.slot;
            coming_[(size_t) le.il * (size_t) n_expert_ + e] = 0;
            ++cached_;
        }
        sync_st("the expert cache");
        for (const LoanEntry& le : fallback)
            if (le.mirror && !refills_mirror()) mirror_give(le.il, le.e);
    }
#endif
}

void Engine::copy_loan_batches() {
#if !defined(STRATA_GPU_METAL)
    lower_background_thread_priority();
    if (const cudaError_t de = cudaSetDevice(device_); de != cudaSuccess) {
        loan_ret_.copy_error = cudaGetErrorString(de);
        return;
    }
    const size_t total = loan_ret_.entries.size();
    size_t batch = 0;
    int pin_b = 0;
    for (size_t first = 0; first < total;) {
        const size_t last = std::min(total, first + kLoanReturnBatch);
        for (size_t i = first; i < last; ++i) {
            const LoanEntry& le = loan_ret_.entries[i];
            const Layer& L = layers_[(size_t) le.il];
            const size_t e = (size_t) le.e;
            const size_t bytes = L.gu2() + L.d_bytes;
            cudaError_t err = cudaSuccess;
            if (le.mirror) {
                err = cudaMemcpyAsync(le.slot, le.mirror, bytes, cudaMemcpyHostToDevice, cs(up_));
            } else {
                err = cudaEventSynchronize((cudaEvent_t) loan_pin_ev_[pin_b]);
                if (err == cudaSuccess) {
                    uint8_t* h = loan_pin_[pin_b];
                    const bool mapped = (!pool_ && opt_.ram_experts_mib < 0) ||
                                        (!kept_.empty() && kept_[(size_t) le.il * (size_t) n_expert_ + e]);
                    const auto get = [&](uint8_t* dst, const uint8_t* src, size_t n) {
                        if (mapped || !read_file(dst, src, n)) std::memcpy(dst, src, n);
                    };
                    get(h, L.exp_gate + e * L.gu_stride, L.gu_bytes);
                    get(h + L.gu_bytes, L.exp_up + e * L.u_stride, L.u_bytes);
                    get(h + L.gu2(), L.exp_down + e * L.d_bytes, L.d_bytes);
                    err = cudaMemcpyAsync(le.slot, h, bytes, cudaMemcpyHostToDevice, cs(up_));
                    if (err == cudaSuccess)
                        err = cudaEventRecord((cudaEvent_t) loan_pin_ev_[pin_b], cs(up_));
                    pin_b ^= 1;
                }
            }
            if (err != cudaSuccess) {
                loan_ret_.copy_error = cudaGetErrorString(err);
                break;
            }
            swap_htod_bytes_.fetch_add((int64_t) bytes, std::memory_order_relaxed);
            swap_htod_count_.fetch_add(1, std::memory_order_relaxed);
        }
        if (!loan_ret_.copy_error.empty()) break;
        const cudaEvent_t ev = (cudaEvent_t) loan_ret_.events[batch];
        if (const cudaError_t rec = cudaEventRecord(ev, cs(up_)); rec != cudaSuccess) {
            loan_ret_.copy_error = cudaGetErrorString(rec);
            break;
        }
        ++batch;
        loan_ret_.recorded.store(batch, std::memory_order_release);
        // Throttle copy engine: sleep (BlockingSync) until this 64-expert batch lands before submitting the next.
        if (const cudaError_t sync = cudaEventSynchronize(ev); sync != cudaSuccess) {
            loan_ret_.copy_error = cudaGetErrorString(sync);
            return;
        }
        first = last;
    }
#endif
}

void Engine::finish_async_loan_return(bool wait) {
#if defined(STRATA_GPU_METAL)
    (void) wait;
#else
    if (!loan_ret_.active()) return;
    const size_t total = loan_ret_.entries.size();
    const bool worker_done = loan_ret_.done.load(std::memory_order_acquire);
    const bool worker_failed = worker_done && !loan_ret_.copy_error.empty();
    if (wait || worker_failed) {
        if (loan_ret_.worker.joinable()) loan_ret_.worker.join();
        if (up_) (void) cudaStreamSynchronize(cs(up_));
    }
    const size_t rec = loan_ret_.recorded.load(std::memory_order_acquire);
    bool ev_failed = false;
    while (loan_ret_.landed < total) {
        const size_t batch = loan_ret_.landed / kLoanReturnBatch;
        if (batch >= rec) break;
        const cudaError_t q = wait ? cudaEventSynchronize((cudaEvent_t) loan_ret_.events[batch])
                                   : cudaEventQuery((cudaEvent_t) loan_ret_.events[batch]);
        if (q == cudaErrorNotReady) break;
        if (q != cudaSuccess) {
            (void) cudaGetLastError();
            ev_failed = true;
            break;
        }
        loan_ret_.landed = std::min(total, (batch + 1) * kLoanReturnBatch);
    }
    if (loan_ret_.published < loan_ret_.landed) {
        const bool was_all_cached = all_cached();
        const size_t ne = (size_t) n_expert_;
        for (size_t i = loan_ret_.published; i < loan_ret_.landed; ++i) {
            const LoanEntry& le = loan_ret_.entries[i];
            layers_[(size_t) le.il].slot[(size_t) le.e] = le.slot;
            coming_[(size_t) le.il * ne + (size_t) le.e] = 0;
            if (le.mirror && !refills_mirror()) mirror_give(le.il, le.e);
            ++cached_;
            ++stats_.swapped_experts;
        }
        loan_ret_.published = loan_ret_.landed;
        staged_il_ = -1;
        ring_il_ = -1;
        if (was_all_cached != all_cached()) invalidate_card_moe_graphs();
    }
    const bool finished = (loan_ret_.landed == total) || wait || worker_failed || ev_failed;
    if (!finished) return;
    if (loan_ret_.worker.joinable()) loan_ret_.worker.join();
    if (loan_ret_.published < total) {
        // Partial failure: keep the landed prefix resident, release coming_ on unlanded experts cleanly.
        const size_t ne = (size_t) n_expert_;
        for (size_t i = loan_ret_.published; i < total; ++i) {
            const LoanEntry& le = loan_ret_.entries[i];
            coming_[(size_t) le.il * ne + (size_t) le.e] = 0;
        }
        if (!loan_ret_.copy_error.empty()) {
            std::fprintf(stderr, "strata-poly: async loan return: %zu/%zu experts landed (%s)\n",
                         loan_ret_.published, total, loan_ret_.copy_error.c_str());
        }
    }
    loan_ret_.entries.clear();
    loan_ret_.landed = 0;
    loan_ret_.published = 0;
    loan_ret_.recorded.store(0, std::memory_order_relaxed);
    loan_ret_.copy_error.clear();
#endif
}

double Engine::probe_h2d_gbps() {
#if defined(STRATA_GPU_METAL)
    return 0.0;
#else
    constexpr size_t kProbeBytes = size_t(16) << 20;
    void* h = nullptr;
    void* d = nullptr;
    if (cudaMallocHost(&h, kProbeBytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0.0;
    }
    if (cudaMalloc(&d, kProbeBytes) != cudaSuccess) {
        (void) cudaGetLastError();
        cudaFreeHost(h);
        return 0.0;
    }
    std::memset(h, 0, kProbeBytes);
    double best_gbps = 0.0;
    // 1 warmup + 3 timed H2D bursts, take peak burst bandwidth (matches Basalt 6add595e).
    for (int it = 0; it < 4; ++it) {
        const Clock::time_point t0 = Clock::now();
        if (cudaMemcpyAsync(d, h, kProbeBytes, cudaMemcpyHostToDevice, cs(st_)) != cudaSuccess ||
            cudaStreamSynchronize(cs(st_)) != cudaSuccess) {
            (void) cudaGetLastError();
            best_gbps = 0.0;
            break;
        }
        if (it > 0) {
            const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
            if (sec > 0.0) best_gbps = std::max(best_gbps, (double) kProbeBytes / (sec * 1e9));
        }
    }
    cudaFree(d);
    cudaFreeHost(h);
    return best_gbps;
#endif
}

void Engine::evict_pass_graphs(size_t max_keep) {
    auto count_live = [&] {
        size_t n = 0;
        for (const auto& [k, g] : passes_)
            if (g) ++n;
        return n;
    };
    while (count_live() > max_keep) {
        auto victim = passes_.end();
        uint64_t oldest = UINT64_MAX;
        for (auto it = passes_.begin(); it != passes_.end(); ++it) {
            if (!it->second) continue;
            const auto u = pass_used_.find(it->first);
            const uint64_t ts = u != pass_used_.end() ? u->second : 0;
            if (victim == passes_.end() || ts < oldest) {
                victim = it;
                oldest = ts;
            }
        }
        if (victim == passes_.end()) break;
        void* g = victim->second;
        pass_used_.erase(victim->first);
        passes_.erase(victim);
        graphs_.erase(std::remove(graphs_.begin(), graphs_.end(), g), graphs_.end());
        rec_made_.erase(g);
        const Clock::time_point te = Clock::now();
#if defined(STRATA_USE_HIP)
        sync_st("a recording");
#endif
        ck(cudaGraphExecDestroy((cudaGraphExec_t) g), "a recording");
        ++pass_evictions_;
        pass_evict_ms_ += ms_since(te);
    }
}

// What a layer copies to the staging buffer ahead of its routing: the experts outside the cache, the most used
// first, as many as the buffer holds.  Worked out when the layer runs: the cache changes (follow()).
void Engine::plan_ahead(Layer& L, int il) {
    L.ahead.clear();
    for (int e = 0; e < n_expert_; ++e)
        if (!L.slot[(size_t) e]) L.ahead.push_back(e);
    if (!prior_.empty()) {
        const int64_t* used = prior_.data() + (size_t) il * n_expert_;
        std::stable_sort(L.ahead.begin(), L.ahead.end(), [used](int32_t a, int32_t b) { return used[a] > used[b]; });
    }
    size_t cap = stage_bytes_ / (L.gu_step + L.d_bytes);
    int half = 0;
    if (opt_.stage_ring && ring_plan(&half)) cap = std::min(cap, (size_t) 2 * (size_t) half);   // two rounds, a half each
    L.ahead.resize(std::min(L.ahead.size(), cap));
}

void Engine::drop_next_gather() noexcept {
    for (int k = 0; k < 2; ++k) {
        next_join(k);
        next_il_[k] = -1;
        next_ex_[k].clear();
        next_ok_[k] = false;
    }
}

void Engine::free_next_pin() noexcept {
    drop_next_gather();
    for (int k = 0; k < 2; ++k) {
        if (!next_pin_[k]) continue;
        auto it = std::find(host_allocs_.begin(), host_allocs_.end(), next_pin_[k]);
        if (it != host_allocs_.end()) host_allocs_.erase(it);
        if (cudaFreeHost(next_pin_[k]) != cudaSuccess) cudaGetLastError();
        next_pin_[k] = nullptr;
    }
    next_pin_bytes_ = 0;
}

// STRATA_POLY_STAGE_NEXT: the next layer's experts on their way into a half (or into stage_ via next_copy()) are not
// wanted any more: their copy and any background gather into next_pin_ are done before the buffer is anything else's.
void Engine::drop_ring_next() {
    if ((ring_next_il_ >= 0 || next_up_il_ >= 0) && up_) ck(cudaStreamSynchronize(cs(up_)), "expert staging");
    ring_next_il_ = -1;
    next_up_il_ = -1;
    drop_next_gather();
}

// STRATA_POLY_STAGE_RING: the staging buffer as two halves, each holding `*half` experts of the largest layer's size,
// `ring_stride_` bytes apart.  False where the buffer holds too few experts for it, or there is no upload stream.
bool Engine::ring_plan(int* half) {
    if (ring_for_ != stage_bytes_) {
        ring_for_ = stage_bytes_;
        size_t step = 0, down = 0;
        for (const Layer& L : layers_)
            if (L.moe) step = std::max(step, L.gu_step), down = std::max(down, L.d_bytes);
        const auto stride = [&](int n) { return pad(pad((size_t) n * step) + (size_t) n * down + kTail); };
        int h = step + down > 0 ? (int) (stage_bytes_ / (step + down)) / 2 : 0;
        while (h > 0 && 2 * stride(h) > stage_bytes_ + 256 + kTail) --h;
        ring_half_ = h;
        ring_stride_ = h > 0 ? stride(h) : 0;
    }
    *half = ring_half_;
    return ring_half_ >= 1 && up_ && ev_slot_free_[0];
}

// The follower: an asked-for expert goes from the mapped file to a pinned buffer, and from there to its slot.
// The file may have to be read for it, which is why this is not the engine's thread.  Two buffers take turns: an
// expert is copied into one while the other uploads, and the upload is the quicker of the two.  (A buffer for
// each of the 64 uploads that may be asked at once held 515 MiB of LFM2.5's RAM.)
void Engine::follow_loop() {
    lower_background_thread_priority();
    cudaSetDevice(device_);   // a thread starts on card 0
    std::unique_lock<std::mutex> lk(swap_m_);
    for (int b = 0;; b = (b + 1) % kSwapPins) {
        Swap* s = nullptr;
        swap_cv_.wait(lk, [&] {
            for (int j = 0; j < n_swap_ && !s; ++j)
                if (swap_[(size_t) j].at.load() == Swap::kAsked) s = &swap_[(size_t) j];
            return swap_quit_ || s;
        });
        if (swap_quit_) return;
        // Under the RAM budget an expert comes from its pool_ slot, or else from the files: through the mapping its
        // pages stayed in the working set.  A copy from RAM is many times faster than a read: with every one read,
        // Qwen3.6's cache kept up with an answer after a 32K prompt so much more slowly that the CPU computed 14%
        // more experts.
        const int32_t from = s->from;
        const bool mapped = s->mapped;
        const int64_t takes = s->takes;
        const uint8_t* const mirrored = s->mirror;
        uint8_t* const spare = s->spare;
        const bool wait_freed = std::exchange(s->wait_freed, false);
        lk.unlock();
        const Layer& L = layers_[(size_t) s->il];
        const size_t e = (size_t) s->e, gu = L.gu_bytes, gu2 = L.gu2();
        uint8_t* const h = swap_pin_[b];
        cudaError_t err = cudaSuccess;
        // the expert whose slot this is, back into the mirror before the upload takes its place there
        if (wait_freed) err = cudaStreamWaitEvent(cs(swap_st_), s->freed, 0);
        if (err == cudaSuccess && spare)
            err = cudaMemcpyAsync(spare, s->slot, L.slot_bytes, cudaMemcpyDeviceToHost, cs(swap_st_));
        if (err == cudaSuccess && mirrored) {
            err = cudaMemcpyAsync(s->slot, mirrored, gu2 + L.d_bytes, cudaMemcpyHostToDevice, cs(swap_st_));
            if (err == cudaSuccess) {
                swap_htod_bytes_.fetch_add((int64_t) (gu2 + L.d_bytes), std::memory_order_relaxed);
                swap_htod_count_.fetch_add(1, std::memory_order_relaxed);
            }
        } else if (err == cudaSuccess && (err = cudaEventSynchronize((cudaEvent_t) swap_pin_ev_[b])) == cudaSuccess) {
            // h's last upload has left it
            const auto get = [&](uint8_t* dst, const uint8_t* src, size_t n) {
                if (mapped || !read_file(dst, src, n)) std::memcpy(dst, src, n);
            };
            if (from >= 0) {
                std::memcpy(h, pool_at((size_t) from), gu2 + L.d_bytes);
            } else {
                get(h, L.exp_gate + e * L.gu_stride, gu);
                get(h + gu, L.exp_up + e * L.u_stride, L.u_bytes);
                get(h + gu2, L.exp_down + e * L.d_bytes, L.d_bytes);
            }
            err = cudaMemcpyAsync(s->slot, h, gu2 + L.d_bytes, cudaMemcpyHostToDevice, cs(swap_st_));
            if (err == cudaSuccess) {
                swap_htod_bytes_.fetch_add((int64_t) (gu2 + L.d_bytes), std::memory_order_relaxed);
                swap_htod_count_.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (err == cudaSuccess) {
            if (takes >= 0) {
                // Its pages are copied: they go, and those of the expert that takes its place come, by the read
                // threads.  Here they held the uploads up while the cache was busiest, in the first answer.
                const Layer& T = layers_[(size_t) takes / (size_t) n_expert_];
                const int te = (int) (takes % n_expert_);
                std::vector<PoolJob> jobs;
                const auto as = [&](int32_t k) {
                    return [&jobs, k](const uint8_t* p, size_t n) { jobs.push_back({nullptr, p, n, k}); };
                };
                expert_bytes(L, (int) e, (int) e + 1, as(kDrop));
                expert_bytes(T, te, te + 1, as(kTouch));
                {
                    std::lock_guard<std::mutex> l(pool_m_);
                    pool_pages_.insert(pool_pages_.end(), jobs.begin(), jobs.end());
                    pool_n_.fetch_add((int) jobs.size(), std::memory_order_release);
                }
                pool_cv_.notify_all();
            }
        }
        if (err == cudaSuccess) err = cudaEventRecord(s->done, cs(swap_st_));
        if (err == cudaSuccess) err = cudaEventRecord((cudaEvent_t) swap_pin_ev_[b], cs(swap_st_));
        lk.lock();
        if (err != cudaSuccess) {
            swap_error_ = cudaGetErrorString(err);
            return;
        }
        s->at.store(Swap::kSent);
    }
}

int Engine::swap_half() const { return kSwapHalf; }

// The cache follows what is written.  Called at the start of an eval, where nothing queued reads the cache, with
// the number of tokens the eval writes (0 for a prompt batch).  The experts whose upload has arrived get their
// slots.  Then, for written tokens, the experts used lately that the cache lacks start on their way, each to the
// slot of the cached expert of its size that was used least (among equals, the one the profile ranks last).
//
// A prompt batch neither counts nor moves anything.  What a prompt routes to says no more about the answer than
// the profile does, and moving the cache while the prompt was read cost 3% of the reading speed (measured).
void Engine::follow(int written) {
    OnCard here(device_, split_);
    finish_async_loan_return(false);
    {
        std::lock_guard<std::mutex> l(swap_m_);
        if (!swap_error_.empty()) throw std::runtime_error("expert upload: " + swap_error_);
    }
    // STRATA_FREEZE_EXPERTS: the split between the card's experts and the CPU's is the request's first token's
    // for the whole answer, so an arrival claims no slot and no trade is asked while one is being written.  A
    // frozen answer sees a cache that never changes, which makes it a function of the request alone.  The
    // uploads themselves go on: the followers fill their slots, and unfreeze_experts() lets the next request's
    // first token claim them.
    if (freeze_experts_) return;
    const size_t ne = (size_t) n_expert_;
#if !defined(STRATA_GPU_METAL)
    // card_far_ or the doorbell: the calls routed on the card counted their picks on the card (moe_card()).  The
    // doorbell counts only in the calls that rang (bell_counts_): with every expert in VRAM it never does, and this
    // copy, which waits for the card, would hold every token's launches until the one before it is done.
    if ((card_far_ || bell_counts_) && d_use_) {
        bell_counts_ = false;
        const size_t count = layers_.size() * ne;
        h_use_.resize(count);
        ck(cudaMemcpyAsync(h_use_.data(), d_use_, count * sizeof(int32_t), cudaMemcpyDeviceToHost, cs(st_)),
           "expert uses");
        sync_st("expert uses");
        ck(cudaMemsetAsync(d_use_, 0, count * sizeof(int32_t), cs(st_)), "expert uses");
        for (size_t i = 0; i < count; ++i) {
            if (!h_use_[i]) continue;
            use_[i] += h_use_[i];
            if (n_swap_ > 0 && i < recent_.size()) recent_[i] += (float) h_use_[i];
        }
    }
#endif
    int n_free = 0;
    for (int j = 0; j < n_swap_; ++j) {
        Swap& s = swap_[(size_t) j];
        if (s.at.load() == Swap::kSent) {
            const cudaError_t arrived = cudaEventQuery(s.done);
            if (arrived == cudaErrorNotReady) continue;
            ck(arrived, "expert upload");
            layers_[(size_t) s.il].slot[(size_t) s.e] = s.slot;
            coming_[(size_t) s.il * ne + (size_t) s.e] = 0;
            if (s.mirror && !(s.adds && refills_mirror())) mirror_give(s.il, s.e);
            if (s.spare) mirror_of_[(size_t) s.out] = s.spare;
            s.mirror = nullptr;
            s.spare = nullptr;
            s.out = -1;
            if (s.from >= 0) {   // the card has it now: its pool_ slot is free for another
                const size_t v = (size_t) s.from;
                --pool_pin_[v];
                pool_sizes_[pool_size_of_[(size_t) s.il]].nprot -= pool_prot_[v];
                pool_prot_[v] = 0;
                pool_of_[(size_t) s.il * ne + (size_t) s.e] = -1;
                pool_who_[v] = -1;
                s.from = -1;
                // the expert the cache gave up for it, if it is still the CPU's and of the slot's size
                const int64_t g = s.gets;
                if (g >= 0 && pool_of_[(size_t) g] < 0 && (kept_.empty() || !kept_[(size_t) g]) &&
                    !has_cold_lut((int) ((size_t) g / ne), (int) ((size_t) g % ne)) &&
                    !layers_[(size_t) g / ne].slot[(size_t) g % ne] &&
                    pool_size_of_[(size_t) g / ne] == pool_size_of_[(size_t) s.il]) {
                    pool_who_[v] = g;
                    pool_of_[(size_t) g] = (int32_t) v;
                    pool_tick_[v] = pool_now_;
                    pool_queue(layers_[(size_t) g / ne], (size_t) g % ne, (int32_t) v);
                }
                s.gets = -1;
            }
            cached_ += s.adds;
            s.adds = false;
            s.at.store(Swap::kFree);
            ++stats_.swapped_experts;
            staged_il_ = -1;   // the staging buffer holds what was not cached
            ring_il_ = -1;
            drop_ring_next();
        }
        n_free += s.at.load() == Swap::kFree;
    }
    if (written <= 0) return;
    const float keep = std::exp2(-(float) written / (float) swap_half());
    for (float& r : recent_) r *= keep;
    const auto from_pool = [&](Swap& s) {   // the slot follow_loop() copies s from, held until s arrives
        s.from = -1;
        if (!pool_) return;
        const int32_t v = pool_of_[(size_t) s.il * ne + (size_t) s.e];
        if (v < 0 || pool_state_[(size_t) v].load(std::memory_order_acquire) != 0) return;
        s.from = v;
        ++pool_pin_[(size_t) v];
    };
    // The empty slots grow_cache() left to the uploads go first.
    bool asked = false;
    for (int j = 0; j < n_swap_ && !refill_.empty(); ++j) {
        Swap& s = swap_[(size_t) j];
        if (s.at.load() != Swap::kFree) continue;
        const Refill r = refill_.back();
        refill_.pop_back();
        s.il = r.il;
        s.e = r.e;
        s.slot = r.slot;
        s.adds = true;
        s.spare = nullptr;
        s.out = -1;
        s.gets = -1;
        s.wait_freed = false;
        from_pool(s);
        s.mirror = mirror(s.il, s.e);
        s.mapped = mapped_expert(s.il, (size_t) s.e) && (!pool_ || !has_cold_lut(s.il, s.e));
        s.takes = -1;
        s.at.store(Swap::kAsked);
        asked = true;
        --n_free;
    }
    // card_far_: a trade's outgoing expert is copied on st_ (below), so a window asks kFarTrades at most.  At 12 GB,
    // forced, 16 a window took the mirror's spares faster than arrivals gave them back, and calls fell back to the
    // host; 1 a window kept the cache from following the answer.
    if (card_far_) n_free = std::max(0, std::min(n_free, kFarTrades));
    // Trades take a mirror spare each for the expert that goes out (build_mirror() keeps about kSwapTrades): more
    // uploads at a time (Inkling 2's default_swaps()) only fill a read's empty slots sooner, trades stay as many.
    n_free = std::min(n_free, kSwapTrades);
    if (n_free == 0) {
        if (asked) {
            { std::lock_guard<std::mutex> l(swap_m_); }
            swap_cv_.notify_one();
        }
        return;
    }

    // Dispatch helper: launches one (in, out) swap pair on a free Swap slot.
    const auto dispatch_pair = [&](int in_il, int in_e, int out_il, int out_e) {
        Swap* s = nullptr;
        for (int j = 0; j < n_swap_ && !s; ++j)
            if (swap_[(size_t) j].at.load() == Swap::kFree) s = &swap_[(size_t) j];
        if (!s) return;
        uint8_t*& given = layers_[(size_t) out_il].slot[(size_t) out_e];
        if (!given) return;
        s->il = in_il;
        s->e = in_e;
        s->slot = given;
        given = nullptr;
        staged_il_ = -1;
        ring_il_ = -1;
        drop_ring_next();
        coming_[(size_t) in_il * ne + (size_t) in_e] = 1;
        from_pool(*s);
        s->mirror = mirror(in_il, in_e);
        if (!mirror_of_.empty() && !mirror(out_il, out_e)) {
            if ((s->spare = mirror_take(out_il))) s->out = (int64_t) out_il * (int64_t) ne + out_e;
            else lock_queue(out_il, out_e);
        }
        // card_far_: the outgoing expert goes to its spare now, on st_, and is the mirror's at once, so that a call
        // routed on the card while the swap is on its way finds it there; the upload waits for that copy
        if (card_far_ && s->spare) {
            ck(cudaMemcpyAsync(s->spare, s->slot, layers_[(size_t) out_il].slot_bytes, cudaMemcpyDeviceToHost, cs(st_)),
               "expert upload");
            ck(cudaEventRecord(s->freed, cs(st_)), "expert upload");
            mirror_of_[(size_t) s->out] = s->spare;
            s->spare = nullptr;
            s->out = -1;
            s->wait_freed = true;
        }
        // Under the RAM budget the expert the cache gives up is the CPU's from now on.  The one that comes in leaves
        // kept_, and the one that goes out takes its place there, of the same size: the follower drops the first
        // one's pages once it has copied them and reads the other's in.  Left out of kept_ and the slots, an expert
        // the cache gave up was read from the files by the call that met it: the first answer after the load missed
        // 194 experts with every other one in RAM.
        const size_t xi = (size_t) in_il * ne + (size_t) in_e, xo = (size_t) out_il * ne + (size_t) out_e;
        s->mapped = mapped_expert(in_il, (size_t) in_e) && (!pool_ || !has_cold_lut(in_il, in_e));
        s->takes = -1;
        s->gets = -1;
        // One that comes from a slot leaves it to the outgoing one, read into it once the upload has arrived.  With
        // only kept_ handed over, the experts the cache gave up for slotted ones were 28% of a short chat's misses
        // after a 32K prompt on lab-pro6000.
        if (pool_ && s->from >= 0 && (kept_.empty() || !kept_[xo])) s->gets = (int64_t) xo;
        if ((pool_ || soft_mmap_) && !kept_.empty() && kept_[xi]) {
            kept_[xi] = 0;
            kept_[xo] = 1;
            if (pool_) s->takes = (int64_t) xo;
        }
        s->at.store(Swap::kAsked);
        asked = true;
    };

    if (async_swap_) {
        std::vector<SwapPair> local_pairs;
        std::vector<SwapPair>& pairs = async_rank_ ? async_rank_->main_pairs : local_pairs;
        if (!take_async_rank(written, n_free, pairs)) {
            std::vector<uint8_t> local_res;
            std::vector<uint8_t>& resident = async_rank_ ? async_rank_->main_resident : local_res;
            resident.assign(layers_.size() * ne, 0);
            for (size_t il = 0; il < layers_.size(); ++il) {
                const Layer& L = layers_[il];
                if (L.trade < 0) continue;
                for (size_t e = 0; e < ne; ++e)
                    if (L.slot[e]) resident[il * ne + e] = 1;
            }
            rank_swaps_fast(recent_, resident, coming_, n_free, pairs);
        }
        for (const SwapPair& sp : pairs) dispatch_pair(sp.in_il, sp.in_e, sp.out_il, sp.out_e);
    } else {
        // Legacy synchronous ranker (STRATA_POLY_ASYNC_SWAP=0 rollback path).
        const size_t most = (size_t) n_free;
        in_.assign((size_t) n_trade_ * most, Pick{});
        out_.assign((size_t) n_trade_ * most, Pick{});
        const auto put = [most](Pick* list, const Pick& p, bool (*before)(const Pick&, const Pick&)) {
            if (list[most - 1].il >= 0 && !before(p, list[most - 1])) return;
            size_t at = most - 1;
            for (; at > 0 && (list[at - 1].il < 0 || before(p, list[at - 1])); --at) list[at] = list[at - 1];
            list[at] = p;
        };
        const auto more = [](const Pick& a, const Pick& b) {
            return a.recent != b.recent ? a.recent > b.recent : a.prior > b.prior;
        };
        const auto less = [](const Pick& a, const Pick& b) {
            return a.recent != b.recent ? a.recent < b.recent : a.prior < b.prior;
        };
        for (int il = 0; il < (int) layers_.size(); ++il) {
            const Layer& L = layers_[(size_t) il];
            if (L.trade < 0) continue;
            Pick* in = in_.data() + (size_t) L.trade * most;
            Pick* out = out_.data() + (size_t) L.trade * most;
            for (int e = 0; e < n_expert_; ++e) {
                const size_t i = (size_t) il * ne + (size_t) e;
                const float r = recent_[i];
                const int64_t p = prior_.empty() ? 0 : prior_[i];
                if (L.slot[(size_t) e]) put(out, {il, e, r, p}, less);
                else if (r >= kSwapMin && !coming_[i]) put(in, {il, e, r, p}, more);
            }
        }
        trade_at_.assign((size_t) n_trade_, 0);
        for (; n_free > 0; --n_free) {
            int best = -1;
            float gain = 0.f;
            for (int c = 0; c < n_trade_; ++c) {
                const size_t k = (size_t) c * most + trade_at_[(size_t) c];
                const Pick& in = in_[k];
                const Pick& out = out_[k];
                if (in.il < 0 || out.il < 0 || in.recent < 2.f * out.recent + kSwapMin) continue;
                if (best < 0 || in.recent - out.recent > gain) {
                    best = c;
                    gain = in.recent - out.recent;
                }
            }
            if (best < 0) break;
            const size_t k = (size_t) best * most + trade_at_[(size_t) best]++;
            const Pick in = in_[k], out = out_[k];
            dispatch_pair(in.il, in.e, out.il, out.e);
        }
    }
    if (asked) {
        { std::lock_guard<std::mutex> l(swap_m_); }
        swap_cv_.notify_one();
    }
}

void Engine::load(const Options& o) {
#if defined(STRATA_GPU_METAL)
    gpu::metal::set_optimize(o.metal_optimize);
    gpu::metal::set_scoped_residency(o.metal_balanced);
#endif
    opt_ = o;
    if ((!opt_.kv_grow || opt_.batch > 0) && opt_.kv_resident > 0) opt_.kv_resident = 0;
    asked_reserve_mib_ = o.vram_reserve_mib;
    if (opt_.max_context < 16) throw std::runtime_error("the context must be at least 16 tokens");
    if (opt_.prompt_batch < 1 || opt_.prompt_batch > 4096)
        throw std::runtime_error("a prompt batch is 1 to 4096 tokens");
    if (opt_.stage_mib < 0) throw std::runtime_error("the staging buffer must be at least 1 MiB (0: the default)");
    if (opt_.stage_ahead < 0) throw std::runtime_error("the batch size to stage ahead from cannot be negative");
    if (opt_.expert_swaps < -1 || opt_.expert_swaps > 256)
        throw std::runtime_error("0 to 256 experts can be on their way into the cache at a time (-1: the default)");
    if (opt_.window < 0 || opt_.window > 8)
        throw std::runtime_error("a window is 1 to 8 tokens, or 0 for the model's own");
    if (opt_.tail_skip < 0) throw std::runtime_error("--tail-skip (STRATA_ROUTE_TAIL_SKIP) cannot be negative");
    if (opt_.defer_rank < -1)
        throw std::runtime_error("--defer-rank (STRATA_DEFER_RANK) must be -1 (off) or non-negative");
    if (opt_.route_top < 0) throw std::runtime_error("--route-top cannot be negative");
    if (!(opt_.skip_weight >= 0.f && opt_.skip_weight < 1.f))
        throw std::runtime_error("--skip-weight is a share of a token's experts' weight: 0 (off) up to below 1");
    if (!(opt_.cache_bias >= 0.f && opt_.cache_bias <= 16.f))
        throw std::runtime_error("--cache-bias is added to a router score: 0 (off) up to 16");
    if (opt_.dump || std::min(opt_.prompt_batch, opt_.max_context) == 1) opt_.window = 1;
    const char* stream_stage = std::getenv("STRATA_POLY_STREAM_STAGE");
    const bool requested_stream_stage = stream_stage && std::atoi(stream_stage) == 1;
    stream_stage_ = requested_stream_stage && stage_copy_streaming_available();
    if (requested_stream_stage)
        std::fprintf(stderr, "strata-poly: STRATA_POLY_STREAM_STAGE: %s\n",
                     stream_stage_ ? "streaming CPU stores for expert staging" : "unsupported CPU build; stock copies");
    gg_ = std::make_unique<Shards>(opt_.model, opt_.shards, !opt_.ple_gguf.empty());
    const auto is_external_draft = [](const std::string& p) {
        auto ends_ci = [&](const char* suf) {
            const size_t sl = std::strlen(suf);
            if (p.size() < sl) return false;
            for (size_t i = 0; i < sl; ++i)
                if (std::tolower((unsigned char) p[p.size() - sl + i]) != (unsigned char) suf[i]) return false;
            return true;
        };
        if (ends_ci(".safetensors")) return true;
        std::error_code ec;
        return std::filesystem::is_directory(p, ec);
    };
    if (!opt_.draft_model.empty() && opt_.draft && opt_.window != 1 && !is_external_draft(opt_.draft_model))
        dg_ = std::make_unique<Shards>(opt_.draft_model);
#if defined(STRATA_GPU_METAL)
    if (opt_.kv_format == KvFmt::kAuto) {
        const MetaValue* arch = gg_->get("general.architecture");
        const MetaValue* heads = gg_->get("qwen35moe.attention.head_count_kv");
        const MetaValue* key = gg_->get("qwen35moe.attention.key_length");
        const MetaValue* value = gg_->get("qwen35moe.attention.value_length");
        // The Q8 attention kernels store a scale for each 32 values within each head.
        opt_.kv_format = arch && arch->s == "qwen35moe" && heads && heads->u > 0 &&
                         key && key->u > 0 && key->u % 32 == 0 && value && value->u == key->u
                             ? KvFmt::kQ8_0 : KvFmt::kFp16;
    }
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    // Opt-in Turing (sm_75) int8 tensor-core prefill (--prompt-int8) for Inkling 2, Gemma 4, and Qwen4 (#340).
    // Default OFF on Turing CUDA (FP16/cuBLAS), default ON on AMD HIP (--no-prompt-int8 turns it off).
#if defined(STRATA_USE_HIP)
    if (opt_.prompt_int8 >= 0)
#endif
        kernels::gemm_iq_i8_turing(opt_.prompt_int8 == 1);
#if !defined(STRATA_USE_HIP)
    if (opt_.prompt_int8 == 1) {
        int dev = 0, major = 0, minor = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
            major == 7 && minor >= 5) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
                const std::string gname(prop.name);
                if (gname.find("GTX 16") != std::string::npos || gname.find("MX450") != std::string::npos ||
                    gname.find("MX550") != std::string::npos) {
                    std::fprintf(stderr,
                                 "strata-poly: warning: --prompt-int8 requested on %s (sm_75 without hardware Tensor "
                                 "Cores; emulated m8n8k16 may be slower than default FP16)\n",
                                 prop.name);
                }
            }
            if (const char* v = std::getenv("STRATA_POLY_EXPERT_TILES"); !(v && v[0] == '0'))
                expert_tiles_ = true;
        }
    }
#endif
#endif
#if defined(_WIN32) && !defined(STRATA_GPU_METAL)
    // Under Windows cache-less direct I/O, keep large qwen4exp PLE tables on NVMe via --ple-direct when the model
    // file plus 4 GiB exceeds available RAM so host RAM stays open for the cache-less pinned cold-expert mirror.
    if (!opt_.ple_direct && win_direct_env_mode() != 0) {
        const char* aple = std::getenv("STRATA_POLY_AUTO_PLE_DIRECT");
        if (!(aple && aple[0] == '0')) {
            const MetaValue* ga = gg_->get("general.architecture");
            const size_t avail_pre = ram_available();
            if (ga && ga->s == "qwen4exp" && avail_pre > 0 && gg_->bytes() + (4ULL << 30) > avail_pre) {
                opt_.ple_direct = true;
                std::fprintf(stderr,
                             "strata-poly: STRATA_POLY_WIN_DIRECT: enabling --ple-direct to preserve host RAM for "
                             "cache-less cold-expert mirror\n");
            }
        }
    }
#endif
    load_geometry();
    {
        const MetaValue* ga = gg_->get("general.architecture");
        const bool is_qwen4 = ga && ga->s == "qwen4exp";
        if ((!opt_.draft_vocab_file.empty() || opt_.draft_head_q4) && !is_qwen4)
            throw std::runtime_error("--draft-vocab-file and --draft-head-q4 are supported only for qwen4exp");
        if (!opt_.ple_gguf.empty() && !is_qwen4)
            throw std::runtime_error("--ple-gguf is supported only for qwen4exp");
    }
#if defined(STRATA_GPU_METAL)
    std::fprintf(stderr, "strata-poly: Metal optimize=%s memory=%s kv=%s\n",
                 opt_.metal_optimize ? "on" : "off", opt_.metal_balanced ? "balanced" : "legacy",
                 kv_fmt_name(opt_.kv_format));
    metal_whole_chunk_ = 0;
    if (const char* v = std::getenv("STRATA_METAL_WHOLE_CHUNK"); v && *v) {
        errno = 0;
        char* end = nullptr;
        const long val = std::strtol(v, &end, 10);
        if (errno == 0 && end != v && *end == '\0' && val == 0) {
            metal_whole_chunk_ = 0;
        } else if (errno == 0 && end != v && *end == '\0' && val >= 1 && val <= 1024) {
            metal_whole_chunk_ = (int) val;
            std::fprintf(stderr,
                         "strata-poly: STRATA_METAL_WHOLE_CHUNK=%d (splitting full-VRAM Metal graphs every %d layer runs)\n",
                         metal_whole_chunk_, metal_whole_chunk_);
        } else {
            std::fprintf(stderr,
                         "strata-poly: ignoring invalid STRATA_METAL_WHOLE_CHUNK=%s (expected 0 or 1..1024)\n",
                         v);
        }
    }
#endif
    if (block_ != dg_.get()) dg_.reset();
    hi_ = end_ < 0 ? n_layer_ : end_;

    // STRATA_POLY_PIN_WORKERS=auto|off|LIST: --pin-workers
    if (const char* v = std::getenv("STRATA_POLY_PIN_WORKERS"); v && *v) opt_.pin_workers = v;
    // STRATA_POLY_STAGE_RING=1: --stage-ring 1
    if (const char* v = std::getenv("STRATA_POLY_STAGE_RING"); v && *v) opt_.stage_ring = v[0] != '0';
    else if (prefill_fast_enabled()) opt_.stage_ring = true;
    // STRATA_POLY_STAGE_NEXT=1: --stage-next 1
    if (const char* v = std::getenv("STRATA_POLY_STAGE_NEXT"); v && *v) opt_.stage_next = v[0] != '0';
    else if (prefill_fast_enabled()) opt_.stage_next = true;
    // STRATA_VRAM_PHYSICAL=1: --vram-physical (opt-in; default off).  STRATA_VRAM_POOL_PHYSICAL=1, the older name, is
    // the same; when both are set the new name decides.
    opt_.vram_physical = resolve_vram_physical_opt(opt_.vram_physical);
#if !defined(STRATA_GPU_METAL)
    // STRATA_POLY_BELL_MULTI: multi-row GPU doorbell (up to kBellMaxRows / bell_cap_jobs_); default ON on CUDA.
    {
        const char* v = std::getenv("STRATA_POLY_BELL_MULTI");
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
        bell_multi_ = !(v && v[0] == '0');
#else
        bell_multi_ = v && v[0] == '1';
#endif
    }
    // STRATA_POLY_BELL_RETAIN: keep device-planned GPU doorbell after elastic-KV eviction on initially all-cached
    // loads (Basalt 9f29928b); default ON, =0 rolls back to host-planned fallback.
    {
        const char* v = std::getenv("STRATA_POLY_BELL_RETAIN");
        bell_retain_ = !(v && v[0] == '0');
    }
    // STRATA_POLY_SPLIT_ELASTIC: per-stage elastic KV, startup ceilings, split adaptive swaps, doorbell retention,
    // and bounded pinned MTP row bounce across --layer-split stages (default ON, =0 rolls back cleanly).
    {
        const char* v = std::getenv("STRATA_POLY_SPLIT_ELASTIC");
        split_elastic_ = !(v && v[0] == '0');
    }
    // STRATA_POLY_BELL_CAP: multi-row doorbell job cap (default 128 = kBellJobs; opt-in up to 256 = 32 rows x 8 experts
    // via STRATA_POLY_BELL_CAP=256; W1-D measured 256 regressed 12-slot high-miss UD-Q4_K_XL 378.52 -> 229.81 tok/s).
    {
        bell_cap_jobs_ = kBellJobs;
        bell_cap_explicit_ = false;
        if (const char* v = std::getenv("STRATA_POLY_BELL_CAP"); v && *v) {
            const long cap = std::strtol(v, nullptr, 10);
            if (cap > 0) {
                bell_cap_jobs_ = (int) std::clamp<long>(cap, std::max(1, n_used_), kBellMaxJobs);
                bell_cap_explicit_ = true;
            }
        }
    }
    // STRATA_POLY_ASYNC_RETURN: async post-prefill loan return on up_ with blocking-sync event throttle; default ON on CUDA.
    {
        const char* v = std::getenv("STRATA_POLY_ASYNC_RETURN");
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
        async_return_ = !(v && v[0] == '0');
#else
        async_return_ = v && v[0] == '1';
#endif
    }
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
    // STRATA_POLY_TRIM_STACK: VRAM reclamation pack (stack limit trim, cuBLAS :16:8 + explicit workspace,
    // WDDM pinned-host VRAM tax, bounded GraphLru cap, startup PCIe H2D swap probe); default ON on CUDA.
    if (const char* v = std::getenv("STRATA_POLY_TRIM_STACK"); !(v && v[0] == '0')) {
        trim_stack_ = true;
        if (!std::getenv("CUBLAS_WORKSPACE_CONFIG")) {
#ifdef _WIN32
            _putenv_s("CUBLAS_WORKSPACE_CONFIG", ":16:8");
#else
            setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8", 0);
#endif
        }
    }
#endif
    pass_graph_cap_ = trim_stack_ ? 16 : 0;
    if (const char* v = std::getenv("STRATA_POLY_PASS_GRAPHS"); v && *v) {
        const long c = std::strtol(v, nullptr, 10);
        if (c >= 0) pass_graph_cap_ = (size_t) c;
    }
    if (const char* v = std::getenv("STRATA_POLY_GRAPH_STATS"); v && v[0] == '1') {
        graph_stats_ = true;
    }
#else
    bell_multi_ = false;
    bell_retain_ = false;
    bell_cap_jobs_ = kBellJobs;
    bell_cap_explicit_ = false;
    async_return_ = false;
    trim_stack_ = false;
    pass_graph_cap_ = 0;
#endif
    // STRATA_POLY_ASYNC_SWAP: single-scan usable-pair + once-routed fill + overlapped async swap ranker (default ON).
    {
        const char* v = std::getenv("STRATA_POLY_ASYNC_SWAP");
        async_swap_ = !(v && v[0] == '0');
    }
    // STRATA_POLY_POST_CACHE_BUDGET + STRATA_POLY_EXTRA_VRAM_MIB: post-load VRAM audit before sizing expert cache.
    {
        const char* v = std::getenv("STRATA_POLY_POST_CACHE_BUDGET");
        post_cache_budget_ = !(v && v[0] == '0');
        extra_vram_bytes_ = 0;
        if (const char* e = std::getenv("STRATA_POLY_EXTRA_VRAM_MIB"); e && *e) {
            const long mib = std::strtol(e, nullptr, 10);
            if (mib > 0) extra_vram_bytes_ = (size_t) mib << 20;
        }
    }
    // STRATA_POLY_STAGED_TILES=8,16,32: a prompt batch's staged experts go to llama.cpp's MMQ in size classes, the
    // experts of up to 8 rows in one launch, up to 16 in the next, up to 32 in the next, the rest in the last.  One
    // launch takes its tile width from its largest expert, and a tile computes that many columns whatever rows
    // are in them: with the median staged expert at 15 rows, a 64-column tile is 43% full.  The numbers are
    // ascending row counts.  The results are one launch's to the bit, except where llama.cpp's MMQ uses stream-k
    // (Mmq::split_exact()), which adds a row's partial sums in an order set by the launch's tile count.
    if (const char* v = std::getenv("STRATA_POLY_STAGED_TILES"); v && *v) {
        std::vector<int> t;
        bool ok = true;
        for (const char* p = v; *p && ok;) {
            char* end = nullptr;
            const long x = std::strtol(p, &end, 10);
            ok = end != p && x > 0 && x < 100000 && (t.empty() || x > t.back()) && (*end == ',' || !*end) &&
                 (int) t.size() < kMaxStagedTiles - 1;
            t.push_back((int) x);
            p = *end ? end + 1 : end;
        }
        if (ok) {
            staged_tiles_ = t;
        } else {
            std::fprintf(stderr, "strata-poly: STRATA_POLY_STAGED_TILES=%s is not ascending row counts a comma apart: "
                                 "ignored\n", v);
        }
    }
    // STRATA_FREEZE_EXPERTS=1: an answer's experts are the cache's as it was at the request's first token.  The
    // split between the card's experts and the CPU's (moe()) decides a layer's sums to the last bit - the two
    // paths add in different orders - so a greedy answer is a function of the request alone only while the split
    // is.  A freeze holds it still from the request's first token to its last: the followers' uploads are still
    // made and still arrive, but their slots are claimed only between requests, where nothing reads the cache.
    // What it costs: an expert the answer keeps using but that arrived after its first token is computed on the
    // CPU instead (the cache holds it, but the split is the first token's).  What it buys: greedy answers that
    // repeat bit for bit, which is what a test, a benchmark of quality or a comparison with another engine needs.
    freeze_experts_ = freeze_experts_asked_ = opt_.freeze_experts || std::getenv("STRATA_FREEZE_EXPERTS") != nullptr;
    // STRATA_GPU_EXPERTS=N, a test knob: the expert cache holds exactly the first N experts of the order it fills
    // in, frozen, with no uploads and no resize, for the whole run.  Two builds that leave different VRAM free (one
    // records more launches) cache different numbers of experts, and their sums differ wherever the split does; with
    // the same N (and the same --expert-profile, or none) they hold the same set, so that their logits can be
    // compared byte for byte.  An N the card cannot hold is an error, not a smaller set.
    if (const char* v = std::getenv("STRATA_GPU_EXPERTS"); v && *v) {
        char* end = nullptr;
        const long n = std::strtol(v, &end, 10);
        if (*end || n < 0 || n > (1L << 24))
            throw std::runtime_error(std::string("STRATA_GPU_EXPERTS=") + v + " is not a number of experts");
        if (split_ || opt_.expert_gpu >= 0)
            throw std::runtime_error("STRATA_GPU_EXPERTS is for one card's expert cache: not with --layer-split or "
                                     "--expert-gpu");
        expert_cap_ = (int) n;
        freeze_experts_ = freeze_experts_asked_ = true;
        opt_.expert_swaps = 0;
        std::fprintf(stderr, "strata-poly: STRATA_GPU_EXPERTS=%d: the expert cache holds the first %d experts of its "
                             "order, frozen, with no uploads and no resize, for the whole run\n",
                     expert_cap_, expert_cap_);
    } else if (freeze_experts_) {
        std::fprintf(stderr, "strata-poly: the experts' split is frozen for the engine's whole run "
                             "(STRATA_FREEZE_EXPERTS): greedy answers are a function of the request alone, "
                             "and the only cache change after load is the serve VRAM resize\n");
    }
    cudaStream_t st = nullptr;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "cudaStreamCreate");
    st_ = st;
    for (void*& row : ev_row_) {
        cudaEvent_t ev = nullptr;
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
        row = ev;
    }
    ev_ = ev_row_[0];
    blas_ = blas_create(st_);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
    if (trim_stack_) {
        constexpr size_t kBlasWsBytes = size_t(4) << 20;
        blas_ws_ = dmalloc(kBlasWsBytes, "cuBLAS workspace");
        blas_ws_bytes_ = kBlasWsBytes;
        blas_set_workspace(blas_, blas_ws_, blas_ws_bytes_);
    }
#endif
    // The card maps VRAM onto reserved addresses a piece at a time: the attention caches grow with the sequence,
    // and the expert cache has what a short one leaves (cover()).  With --kv-whole the attention caches are one
    // allocation each (kv_alloc()) and the expert cache still gives VRAM to other programs and takes it back
    // (mind_vram()): refilled in one allocation instead, it only ever got smaller.
    ck(cudaGetDevice(&device_), "cudaGetDevice");
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
    // Apply GPU stack trimming BEFORE any kernel launches or CUDA graph captures (e.g. load_block_drafter() /
    // DFlash2 prepare_graphs()): on CUDA 12.x, changing cudaLimitStackSize after a cudaGraphExec_t is instantiated
    // invalidates the graph's stack backing store and causes unspecified launch failure on cudaGraphLaunch.
    if (trim_stack_) {
        size_t old_stack = 0;
        if (cudaDeviceGetLimit(&old_stack, cudaLimitStackSize) == cudaSuccess) {
            const size_t target_stack = kPolyMaxKernelStackBytes;
            if (target_stack == 0) {
                std::fprintf(stderr,
                             "strata-poly: STRATA_POLY_TRIM_STACK: cuobjdump absent at build time; keeping GPU stack limit %zu B/thread\n",
                             old_stack);
            } else if (target_stack < old_stack) {
                if (cudaDeviceSetLimit(cudaLimitStackSize, target_stack) == cudaSuccess) {
                    std::fprintf(stderr, "strata-poly: STRATA_POLY_TRIM_STACK: GPU stack limit %zu -> %zu B/thread\n",
                                 old_stack, target_stack);
                } else {
                    (void) cudaGetLastError();
                }
            }
        } else {
            (void) cudaGetLastError();
        }
    }
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (DenseTc::enabled()) dense_tc_ = std::make_unique<DenseTc>();
    if (prefill_fast_enabled() && !opt_.dump && opt_.prompt_batch == 1024 && opt_.max_context >= 2048) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b >= (size_t(20) << 30)) {
            opt_.prompt_batch = 2048;
        } else {
            (void) cudaGetLastError();
        }
    }
#endif
#if defined(_WIN32) && !defined(STRATA_GPU_METAL)
    {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device_) == cudaSuccess && prop.luidDeviceNodeMask != 0) {
            std::memcpy(luid_, prop.luid, sizeof(luid_));
            luid_valid_ = true;
        } else {
            (void) cudaGetLastError();
        }
    }
#endif
#if defined(STRATA_USE_HIP) && defined(__linux__)
    // ROCm keeps a file descriptor open for each VMM handle (its dmabuf; librocdxg under WSL2): with --vram-pool's
    // 2 MiB handles the usual soft limit of 1,024 descriptors held an RX 9070 XT's pool to 2 GiB ("fail to import fd",
    // and the map fails as a card without VRAM does).  The soft limit goes up to the hard one (at most 2^20), as a
    // process may, and never down.
    if (rlimit r{}; getrlimit(RLIMIT_NOFILE, &r) == 0 && r.rlim_cur < r.rlim_max) {
        r.rlim_cur = std::max(r.rlim_cur, std::min<rlim_t>(r.rlim_max, rlim_t(1) << 20));
        (void) setrlimit(RLIMIT_NOFILE, &r);
    }
#endif
    CUdevice dev = 0;
    int vmm = 0;
    if (cuDeviceGet(&dev, device_) == CUDA_SUCCESS &&
        cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev) == CUDA_SUCCESS && vmm) {
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device_;
        vmm_ = cuMemGetAllocationGranularity(&grain_, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS &&
               grain_ > 0;
    }
    pool_on_ = opt_.vram_pool && vmm_ && opt_.kv_grow;
    if (opt_.vram_pool && !pool_on_)
        std::fprintf(stderr, "strata-poly: --vram-pool needs VMM and growing attention caches: off\n");
    // --vram-physical (#579): the Windows DXGI budget is ignored (the pool's claim, the runtime guard, mind_vram()) and,
    // on an NVIDIA card, every free figure that sizes VRAM is the card's own from NVML (sizing_free_bytes()): under
    // WDDM cudaMemGetInfo's free is capped by the same budget.  With the pool or without it (--kv-whole).
    vram_physical_ = opt_.vram_physical;
    if (vram_physical_) {
#if defined(_WIN32)
        uint64_t dxgi_b = 0, dxgi_u = 0;
        std::string why, dxgi_note;
        if (luid_valid_ && strata::platform::gpu_local_memory_budget(luid_, dxgi_b, dxgi_u, why))
            dxgi_note = " (" + std::to_string(dxgi_b >> 20) + " MiB)";
        std::fprintf(stderr,
                     "strata-poly: WARNING: --vram-physical / STRATA_VRAM_PHYSICAL=1 ignores the Windows DXGI budget%s; "
                     "use only on a dedicated GPU with no display attached (exceeding the DXGI budget on a "
                     "display-driving GPU can cause WDDM spillover to system RAM)\n",
                     dxgi_note.c_str());
#endif
#if defined(STRATA_POLY_VRAM_NVML)
        size_t nvml_free = 0, nvml_total = 0, cuda_free = 0, cuda_total = 0;
        if (nvml_card_memory(device_, nvml_free, nvml_total)) {
            vram_physical_reader().store(&nvml_current_free, std::memory_order_relaxed);
            if (!vram_physical_owned_) {
                vram_physical_owned_ = true;
                vram_physical_owners().fetch_add(1, std::memory_order_relaxed);
            }
            OnCard here(device_, split_);
            if (cudaMemGetInfo(&cuda_free, &cuda_total) != cudaSuccess) (void) cudaGetLastError();
            std::fprintf(stderr, "strata-poly: --vram-physical: the card's free VRAM is read from NVML: %zu of %zu MiB "
                                 "free now (CUDA's figure, capped by the Windows budget: %zu MiB)\n",
                         nvml_free >> 20, nvml_total >> 20, cuda_free >> 20);
        } else {
            if (!vram_physical_owned_ && vram_physical_owners().load(std::memory_order_relaxed) == 0)
                vram_physical_reader().store(nullptr, std::memory_order_relaxed);
            std::fprintf(stderr, "strata-poly: --vram-physical: NVML did not answer (nvml.dll); free VRAM stays CUDA's "
                                 "figure, which the Windows budget caps\n");
        }
#endif
    } else {
        if (vram_physical_owned_) {
            vram_physical_owned_ = false;
            vram_physical_owners().fetch_sub(1, std::memory_order_relaxed);
        }
        if (vram_physical_owners().load(std::memory_order_relaxed) == 0)
            vram_physical_reader().store(nullptr, std::memory_order_relaxed);
    }
    if (pool_on_) pg_ = up_to(size_t(2) << 20, grain_);

    // the token table stays in the file, a row a token, and embed() reads a row in whatever type it has
    const TensorInfo* te = gg_->find("token_embd.weight");
    if (!te || te->shape.size() != 2 || (int64_t) te->shape[0] != n_embd_ || (int64_t) te->shape[1] != n_vocab_ ||
        type_block_values(te->type) <= 0 || n_embd_ % type_block_values(te->type) != 0 ||
        (te->type != kTypeF32 && !type_converts(te->type)))
        throw std::runtime_error("token_embd.weight must be [" + std::to_string(n_embd_) + ", " +
                                 std::to_string(n_vocab_) + "] in a type this engine converts to floats, it is " +
                                 (te ? shape_of(*te) : "missing"));
    tok_row_ = gg_->payload(*te) / (size_t) n_vocab_;
    tok_type_ = te->type;
    tok_embd_ = gg_->data(*te);

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (wide_mmvq::enabled()) {
        wide_mmvq::warm();
        std::fprintf(stderr, "strata-poly: STRATA_POLY_WIDE_MMA=1: %s\n",
                     wide_mmvq::device_supported()
                         ? "wide masked-MMA MMVQ active (8-blk cp.async Q8_0 + ncols>8 Q8_0/Q6_K/Q5_K/Q4_K)"
                         : "unsupported GPU (< SM80); falling back to stock native_mmvq");
    }
    hc_fp8_on_ = false;
    hc_fp8_count_ = 0;
    hc_fp8_orig_bytes_ = 0;
    hc_fp8_packed_bytes_ = 0;
    {
        const bool want_hc_fp8 = opt_.hc_fp8 || hc_fp8::env_enabled();
        if (want_hc_fp8) {
            if (hc_fp8::device_supported()) {
                hc_fp8_on_ = true;
                hc_fp8::warm();
            } else {
                std::fprintf(stderr,
                             "strata-poly: --hc-fp8 / STRATA_POLY_HC_FP8=1 requires CUDA SM89+ (Ada/Blackwell); "
                             "falling back to native HC weights\n");
            }
        }
    }
#endif
    // twice: the first pass adds up the arena, the second fills it
    for (int pass = 0; pass < 2; ++pass) {
        const int n_all = n_layer_ + (block_layer_ ? 1 : 0);
        layers_.assign((size_t) n_all, Layer{});
        n_moe_ = 0;
        dense_at_ = 0;
        if (pass == 1) {
            hc_fp8_count_ = 0;
            hc_fp8_orig_bytes_ = 0;
            hc_fp8_packed_bytes_ = 0;
        }
        begin_pass();
        for (int il = 0; il < n_all; ++il)
            if (runs(il)) load_layer(il);
        if (hi_ == n_layer_) {
            if (has_output_norm()) {
                const TensorInfo* norm = gg_->find("output_norm.weight");
                if (const Names* a = norm ? nullptr : tensor_alias("output_norm.weight"))
                    for (const char* other : a->other)
                        if (other && !norm) norm = gg_->find(other);
                out_norm_ = upload(norm, "output_norm.weight", n_embd_, 1, kF32);
            }
            // a file without an output matrix ties the output to the token table
            const TensorInfo* head = gg_->find("output.weight");
            output_ = upload(head ? head : gg_->find("token_embd.weight"), "output.weight", n_embd_, n_vocab_,
                             kAnyMat);
        }
        if (draft_) load_drafter();
        if (pass == 0) {
            dense_bytes_ = dense_at_;
            dense_ = (uint8_t*) dmalloc(dense_bytes_ + 256, "the dense weights");
            zero_vram(dense_, dense_bytes_ + 256);   // between the tensors: kTail
        }
    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (hc_fp8_count_ > 0) {
        const double orig_mib = (double) hc_fp8_orig_bytes_ / 1048576.0;
        const double pack_mib = (double) hc_fp8_packed_bytes_ / 1048576.0;
        const double freed_mib = orig_mib - pack_mib;
        std::fprintf(stderr,
                     "strata-poly: --hc-fp8: quantized %d HC tensors -> row-scaled FP8 E4M3 "
                     "(%.1f MiB vs %.1f MiB native, freed %.1f MiB VRAM before expert cache)\n",
                     hc_fp8_count_, pack_mib, orig_mib, freed_mib);
    }
#endif
    prepare_lm_head();

    // A guess needs the recurrent layers' state as it was before it.  Where that is a copy in VRAM for every
    // guess of a window, a window is four tokens: the copies come out of what the experts would have.  A model
    // without such layers pays nothing for a longer one, and one whose layers leave the state after a few of a
    // window's tokens (snaps_spread()) no more than for four.  A repeat of the conversation can fill a window
    // of eight.  The layers are counted by now.
    if (opt_.window == 0) opt_.window = recurrent_floats() == 0 || snaps_spread() ? 8 : 4;
    opt_.window = std::min({opt_.window, opt_.prompt_batch, opt_.max_context});
    load_block_drafter();
    // A model that guesses its own block runs every layer for it, so on one card.  Off unless STRATA_BLOCK_GUESS=1:
    // a call of a few tokens costs about as much more as it has tokens, each with experts of its own, and the block is
    // one more such call a round.  With every expert on an RTX PRO 6000 Clover wrote 157 tokens/s after a 30K prompt
    // with its blocks and 204 without, and the policy asked for few (docs/BACKENDS.md).
    const char* bg = std::getenv("STRATA_BLOCK_GUESS");
    block_guess_ = ((bg && std::atoi(bg) == 1 && !draft_ && opt_.draft && block_mask() >= 0 && !split_) || own_blocks()) &&
                   opt_.window > 1;
    if (block_guess_ && !own_blocks()) std::fprintf(stderr, "strata-poly: STRATA_BLOCK_GUESS: the model guesses its own blocks\n");
    alloc();
    if (!opt_.profile.empty()) {
        read_profile(opt_.profile, (int) layers_.size(), n_expert_, prior_);
    } else {
        const char* ap = std::getenv("STRATA_POLY_AUTO_PROFILE");
        const bool auto_prof = !(ap && ap[0] == '0');
        const MetaValue* ga = gg_->get("general.architecture");
        const bool is_qwen4 = ga && ga->s == "qwen4exp";
        if (auto_prof && is_qwen4 && n_layer_ == 40 && n_moe_ > 0 && n_expert_ == 256) {
            const std::string found = find_builtin_profile("qwen4exp-40x256.prof");
            if (!found.empty()) {
                read_profile(found, (int) layers_.size(), n_expert_, prior_);
                if (!prior_.empty()) {
                    auto_profile_loaded_ = true;
                    std::fprintf(stderr, "strata-poly: auto-loaded built-in expert profile %s\n", found.c_str());
                }
            }
        }
    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    mxfp8_experts_on_ = false;
    if (moe_mxfp8::enabled()) {
        if (!moe_mxfp8::device_supported()) {
            std::fprintf(stderr,
                         "strata-poly: STRATA_POLY_MXFP8_EXPERTS=1 requires Blackwell sm_120a+; keeping native experts\n");
        } else if (card_route_supported() && (n_embd_ % 128) == 0 && (n_ff_exp_ % 128) == 0 && !opt_.dump && !split_ && n_moe_ > 0) {
            moe_mxfp8::warm();
            int n_mx_layers = 0;
            for (Layer& L : layers_) {
                if (L.moe && L.gu_type == 8u && L.u_type == 8u && L.d_type == 8u &&
                    L.h_s_gate.empty() && L.h_s_up.empty() && L.h_s_down.empty()) {
                    L.mxfp8_slots = true;
                    L.mxfp8_gu_bytes = moe_mxfp8::matrix_bytes(n_ff_exp_, n_embd_);
                    L.mxfp8_d_bytes = moe_mxfp8::matrix_bytes(n_embd_, n_ff_exp_);
                    ++n_mx_layers;
                }
            }
            if (n_mx_layers > 0) {
                mxfp8_experts_on_ = true;
                opt_.expert_swaps = 0;
                const int cap_exp = std::max(n_expert_, moe_mxfp8::kMaxExperts);
                mxfp8_blk_off_ = (int32_t*) dmalloc((size_t) (cap_exp + 1) * sizeof(int32_t), "MXFP8 prefill blk_off");
                mxfp8_blobs_ = (unsigned long long*) dmalloc((size_t) cap_exp * sizeof(unsigned long long), "MXFP8 blobs");
                h_mxfp8_blobs_ = (unsigned long long*) hmalloc((size_t) cap_exp * sizeof(unsigned long long), "MXFP8 host blobs");
                mxfp8_dec_x_ = dmalloc(moe_mxfp8::act_bytes(16, n_embd_), "MXFP8 decode x act");
                mxfp8_dec_h_ = dmalloc(moe_mxfp8::act_bytes((int64_t) std::max(16 * n_used_, card_rows()), n_ff_exp_),
                                       "MXFP8 decode h act");
                std::fprintf(stderr,
                             "strata-poly: STRATA_POLY_MXFP8_EXPERTS=1: converting cached Q8_0 routed experts in %d layers "
                             "to Blackwell sm_120a MXFP8 (mxf8f6f4 TC, 0 extra weight VRAM)\n",
                             n_mx_layers);
            } else {
                std::fprintf(stderr,
                             "strata-poly: STRATA_POLY_MXFP8_EXPERTS=1: no Q8_0 routed expert layers in this model; "
                             "keeping native experts\n");
            }
        }
    }
#endif
    fill_expert_cache();
    started_all_cached_ = all_cached();
#if !defined(STRATA_GPU_METAL)
    fill_expert_card();
#endif
    trim_stage();
    ensure_stage();
    if (all_cached() && prompt_lends_ && (prompt_lent_ || work_lent_)) {
        take_prompt(rows_);
        if (two_scratch_) use_scratch(false);
    }
#if !defined(STRATA_GPU_METAL)
    if (mmq_ && !all_cached()) stage_pins();
#endif
    // The weights and the expert cache are written on st_ now (h2d(), zero_vram()): the load is not over until
    // those are done, so that everything after it - a read of what the cache holds, the first request's cover()
    // mapping the attention caches - finds what it expects.
    sync_st("the load");
    // A card of a split that has less free beside its layers than the reserve it keeps by default runs out of VRAM
    // in a later request, where one card alone can do nothing else.  It may be that another program held VRAM when
    // the split was made.  A larger reserve asked for (--vram-reserve-mib) only leaves the card without experts.
    if (split_ && !exp_) {
        size_t free_b = 0, total_b = 0;
        ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        if (vram_physical_) free_b = sizing_free_bytes(free_b);   // --vram-physical: the card's own free VRAM (NVML)
        const int need = default_reserve_mib(total_b, ram_tight_);
        if (free_b <= (size_t(need) << 20))
            throw std::runtime_error("layers " + std::to_string(lo_) + " to " + std::to_string(hi_ - 1) + " leave " +
                                     std::to_string(free_b >> 20) + " MiB of VRAM free, less than the " +
                                     std::to_string(need) + " MiB the card needs beside them: give it fewer layers "
                                     "(--layer-split), or free VRAM another program holds");
    }
    // A card that holds every expert has VRAM to spare, and the attention caches take the whole context's rows
    // there now when they fit: VRAM left free is what another program takes, and the caches would then grow out of
    // the expert cache (cover()), which does not get it back when that program ends.  A piece of the expert cache
    // (kArenaPiece) is the margin, so that cover() cuts nothing.
    if (!kv_.empty() && all_cached()) {
        size_t more = 0;
        for (const Kv& k : kv_) more += k.reserved - k.mapped;
        for (const Seq& q : seqs_)
            for (const Kv& k : q.kv) more += k.reserved - k.mapped;
        const bool stage_fits =
            stage_pool_bytes_ == 0 ||
            (pool_on_ ? (more + kArenaPiece <= vpool_bytes())
                      : (arena_.mapped + total_kv_mapped_bytes() + more + kArenaPiece <= stage_pool_bytes_));
        if (stage_fits && (int64_t) ((more + kArenaPiece) >> 20) + reserve_mib_ <= vram_free_mib()) {
            for (int s = sequences() - 1; s >= 0; --s) {   // ends with the first one bound
                if (s != bound_) {
                    park_bound();
                    take_bound(s);
                }
                cover(opt_.max_context);
            }
        }
    }
    const int threads = opt_.threads > 0 ? opt_.threads : default_threads(opt_.stay_near);
    mind_memory();
    // the routed experts the CPU reads through the mapping: those the card does not have, as many as
    // Options::ram_experts_mib keeps
    std::vector<std::pair<const uint8_t*, size_t>> cpu;
    const auto to = [](auto& v) { return [&v](const uint8_t* p, size_t n) { v.emplace_back(p, n); }; };
    outside_bytes_ = 0;
    for (const Layer& L : layers_)
        if (L.moe)
            expert_runs(L, n_expert_, [&](int e) { return !L.slot[(size_t) e]; },
                        [&](const uint8_t*, size_t n) { outside_bytes_ += n; });
    // Options::ram_experts_mib below -1, the default: every expert outside VRAM in RAM when they fit in what is free,
    // with kRamHeadroom left for the rest of the process; else a budget of what is free less that.  Through the
    // mapping, experts that do not fit are read back a fault at a time: on the lab's machine held to 12 GB, Qwen3.6
    // UD-Q3_K_M wrote 51, 73 and 99 tokens/s (a chat, after a 24,000-token prompt, a chat again) with every expert
    // mapped and 61, 88 and 120 with a budget of 6 GiB.
    //
    // Under a cgroup's limit (a container) as well: on lab-241 under MemoryMax=8G, Qwen3.6 UD-Q3_K_M at 8 GB of VRAM
    // with 1.5 GiB left budgeted 6,389 MiB and peaked at 8,034 MiB; with the 4 GiB, 3,834 MiB, it peaked at 5,507
    // and still read 1.27 and wrote 2.13 times as fast as poly.10 with the same budget.
    {
        bool own = false;
        ram_available(&own);
        pool_uncached_ = own;   // read_file()
    }
    if (const char* dump = std::getenv("STRATA_COVER_DUMP"); dump && dump[0] == '1')   // measuring only
        for (int pct : {70, 75, 80, 85, 90, 93, 95, 96, 97, 98, 99})
            std::fprintf(stderr, "strata-poly: STRATA_COVER_DUMP: %d%% of the use outside VRAM in %zu MiB, of %zu MiB "
                                 "outside\n", pct, covering(pct) >> 20, outside_bytes_ >> 20);
    if (opt_.ram_experts_mib < -1) {
        const bool relaxed_ram = prefill_fast_enabled() || should_win_direct_mirror();
        const size_t kRamHeadroom = relaxed_ram ? (size_t(2) << 30) : (size_t(4) << 30);
        size_t avail = ram_available();
#ifdef _WIN32
        // fill_expert_cache() let the card's experts go from the working set to the standby list, which Windows
        // counts as available: the budget would take for the CPU's experts the RAM the load just saved.  They are
        // counted as used, as they were before they went.  On the laptop Qwen3.6 UD-Q3_K_M saw 11.0 GiB free with
        // its 3.6 GiB of cached experts let go, and 7.3 GiB held.  Linux counts file pages as available either way.
        const size_t held = relaxed_ram ? 0 : cached_file_bytes();
        if (avail) avail = avail > held ? avail - held : 1;   // 0 is "cannot tell"
#endif
        opt_.ram_experts_mib = -1;
        if (avail && !opt_.lock_experts && outside_bytes_ + kRamHeadroom > avail) {
            size_t budget = std::min(avail > kRamHeadroom ? avail - kRamHeadroom : 0, outside_bytes_);
            std::fprintf(stderr, "strata-poly: %.1f GiB of RAM free for %.1f GiB of experts outside VRAM: they do not fit, "
                                 "so the ones used most stay in RAM (--ram-experts-mib -1 maps them all)\n",
                         (double) avail / (1 << 30), (double) outside_bytes_ / (1 << 30));
#ifdef _WIN32
            // No more than the experts that take kCover of the profile's uses outside VRAM, and no less than three
            // quarters of the budget.  On the RTX 4070 laptop, with the profiles its runs had written, Qwen3.6
            // UD-Q3_K_M wrote as fast with 75% of the budget (96.3% of those uses) and 10% slower with 50% (83.0%);
            // LFM2.5 UD-Q4_K_XL, whose few experts are all used, wrote 26% slower at 75% of it.  Where the experts
            // fit, every one stays: Gemma 4 UD-Q3_K_M, put under a budget there, wrote 14-36% slower.
            //
            // kCover was 96.  In the first runs after an install LFM2.5's profile put 96% of its uses in 5,835 MiB
            // of a 7,100 MiB budget, and with that pool it wrote 42.2 tokens/s after a 30,156-token prompt where
            // poly.10 wrote 49.3; a few runs later the same profile wanted 7,400 MiB for 96%, no pool was cut, and
            // it wrote 54.4.  At 99 Qwen3.6's pool is still the three quarters (5,694 MiB cover 99% there, 6,103
            // MiB are three quarters), and LFM2.5 wants 8,171 MiB, more than its budget.
            constexpr int kCover = 99;
            const size_t most = std::max(covering(kCover), budget / 4 * 3);
            if (most < budget) {
                budget = most;
                std::fprintf(stderr, "strata-poly: %zu MiB of RAM for the experts that take %d%% of the use outside "
                                     "VRAM, or three quarters of the budget\n", most >> 20, kCover);
            }
#endif
            opt_.ram_experts_mib = std::max<int64_t>(1024, (int64_t) (budget >> 20));
        }
    }
    // Under a budget the experts swapped into VRAM come from the pool or the disk, as the CPU's own do, and the one
    // that goes out is read back for the CPU.  The cache that follows the answer is worth those reads all the same.
    // On lab-241 (RTX 4090 D, RAM held by a scope, the file's pages dropped first), the answers after four long
    // prompts found 30-76% of their experts in VRAM with none and 63-98% with 64, and wrote, tokens/s, with none
    // and with 64: Qwen3.6 UD-Q3_K_M at 8 GB of VRAM and 6,000 MiB for the pool under 8 GiB 120 and 174, at 4.8 GB
    // and 5,120 MiB 87 and 98, UD-Q4_K_M there 31 and 38, Gemma 4 UD-Q6_K_XL with 5,120 MiB under 11 GiB at 6.9 GB
    // 100 and 137, at 2.9 GB 42 and 78.  In unified memory a swap is a copy within RAM: on the M5 Ultra held to 6-7
    // GiB, 64 of them wrote 3-5% faster.
    if (opt_.expert_swaps < 0) {
        int swaps = default_swaps();
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
        if (trim_stack_ && !all_cached() && !freeze_experts_) {
            h2d_gbps_ = probe_h2d_gbps();
            if (h2d_gbps_ > 0.0 && h2d_gbps_ < 50.0) {
                swaps = std::max(8, (int) std::lround((double) swaps * h2d_gbps_ / 50.0));
                std::fprintf(stderr, "strata-poly: STRATA_POLY_TRIM_STACK: PCIe H2D probe %.1f GB/s -> expert swaps %d "
                                     "(base %d)\n",
                             h2d_gbps_, swaps, default_swaps());
            } else if (h2d_gbps_ >= 50.0) {
                std::fprintf(stderr, "strata-poly: STRATA_POLY_TRIM_STACK: PCIe H2D probe %.1f GB/s -> expert swaps %d\n",
                             h2d_gbps_, swaps);
            }
        }
#endif
        opt_.expert_swaps = swaps;
    }
    bounded_pinned_ = opt_.lock_experts && opt_.ram_experts_mib >= 0;
    if (!workers_) {   // a later card's engine has the first one's; bind NUMA before pool_threads_, workers_, mirror, LUT
        const bool explicit_pin_workers = is_explicit_pin_workers(opt_.pin_workers.c_str());
        if (opt_.stay_near && !explicit_pin_workers) {
            std::vector<std::pair<const uint8_t*, size_t>> spans, cold_spans;
            for (size_t il = 0; il < layers_.size(); ++il) {
                const Layer& L = layers_[il];
                if (!L.moe) continue;
                expert_bytes(L, 0, n_expert_, to(spans));
                expert_runs(
                    L, n_expert_,
                    [&](int e) {
                        if (L.slot[(size_t) e]) return false;
#if !defined(STRATA_GPU_METAL)
                        if (ecard_ && ecard_->slot((int) il, e)) return false;
#endif
                        return true;
                    },
                    to(cold_spans));
            }
            bool will_mirror = false;
#if defined(__linux__) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
            {
                const char* asked = std::getenv("STRATA_POLY_MIRROR");
                const size_t kHeadroom = prefill_fast_enabled() ? (size_t(2) << 30) : (size_t(4) << 30);
                const size_t avail = ram_available();
                if (!(asked && asked[0] == '0') && opt_.ram_experts_mib == -1 && !pool_ && mmq_ && stage_ &&
                    !all_cached() && !split_ && n_trade_ >= 1 && !opt_.cold_lut && !opt_.cold_q2_lut &&
                    avail > kHeadroom && outside_bytes_ <= avail - kHeadroom) {
                    int unified = 0;
                    if (cudaDeviceGetAttribute(&unified, cudaDevAttrUnifiedAddressing, device_) == cudaSuccess) {
                        will_mirror = (unified != 0);
                    } else {
                        (void) cudaGetLastError();
                    }
                }
            }
#endif
            std::vector<std::string> files = gg_->paths();
            if (dg_) files.insert(files.end(), dg_->paths().begin(), dg_->paths().end());
            const bool single_card_all_cached = !split_ && all_cached();
            const bool prefer_gpu =
                single_card_all_cached || bounded_pinned_ || opt_.cold_lut || opt_.cold_q2_lut || will_mirror;
            const auto& sample_spans = (!all_cached() && !cold_spans.empty()) ? cold_spans : spans;
            std::vector<int> gpu_devices;
            if (!split_devices_.empty()) {
                gpu_devices = split_devices_;
            } else {
                gpu_devices.push_back(device_);
                if (opt_.expert_gpu >= 0 && opt_.expert_gpu != device_) gpu_devices.push_back(opt_.expert_gpu);
            }
            const LinuxNumaDecision dec = stay_near(sample_spans, files, gpu_devices, threads, prefer_gpu,
                                                    single_card_all_cached);
            node_ = dec.node;
            node_reason_ = dec.reason;
            node_share_ = dec.page_share;
        }
    }
#ifdef _WIN32
    constexpr bool kIsWindows = true;
    const char* cold_pool = std::getenv("STRATA_COLD_POOL");
    soft_mmap_ = opt_.ram_experts_mib >= 0 && !pool_uncached_ && !bounded_pinned_ &&
                 !(cold_pool && std::strcmp(cold_pool, "1") == 0);
#else
    constexpr bool kIsWindows = false;
#endif
    size_t lut_budget_bytes = SIZE_MAX;
    bool have_selected_lut = false;
    std::vector<std::pair<int, int>> selected_lut_experts;
    if (opt_.ram_experts_mib >= 0 && !soft_mmap_) {
        // each size of slot takes the share of the budget its experts outside VRAM have of all of those
        pool_size_of_.assign(layers_.size(), 0);
        for (size_t il = 0; il < layers_.size(); ++il) {
            const Layer& L = layers_[il];
            if (!L.moe) continue;
            const size_t b = (L.gu2() + L.d_bytes + 63) / 64 * 64;
            size_t c = 0;
            while (c < pool_sizes_.size() && pool_sizes_[c].bytes != b) ++c;
            if (c == pool_sizes_.size()) pool_sizes_.push_back({b, 0, 0, 0, 0, 0, 0});
            pool_size_of_[il] = (uint8_t) c;
        }
        if (bounded_pinned_) {
            const bool want_lut = opt_.cold_lut || opt_.cold_q2_lut;
            const bool force_q2 = opt_.cold_q2_lut;
            auto align64 = [](size_t n) { return (n + 63u) & ~size_t(63); };
            std::vector<size_t> outside_cnt_cls(pool_sizes_.size(), 0);
            std::vector<ColdExpertCand> cands;
            for (int il = 0; il < (int) layers_.size(); ++il) {
                const Layer& L = layers_[(size_t) il];
                if (!L.moe) continue;
                const size_t cls = pool_size_of_[(size_t) il];
                size_t expert_lut_bytes = 0;
                if (want_lut) {
                    const auto g_fmt = strata::quant::tmac_format_for((strata::quant::Type) L.gu_type, force_q2);
                    const auto u_fmt = strata::quant::tmac_format_for((strata::quant::Type) L.u_type, force_q2);
                    const auto d_fmt = strata::quant::tmac_format_for((strata::quant::Type) L.d_type, force_q2);
                    const size_t gb = strata::quant::tmac_packed_bytes(n_ff_exp_, n_embd_, g_fmt);
                    const size_t ub = strata::quant::tmac_packed_bytes(n_ff_exp_, n_embd_, u_fmt);
                    const size_t db = strata::quant::tmac_packed_bytes(n_embd_, n_ff_exp_, d_fmt);
                    if (gb > 0 && ub > 0 && db > 0) expert_lut_bytes = align64(gb) + align64(ub) + align64(db);
                }
                for (int e = 0; e < n_expert_; ++e) {
                    if (L.slot[(size_t) e]) continue;
                    ++outside_cnt_cls[cls];
                    const size_t x = (size_t) il * (size_t) n_expert_ + (size_t) e;
                    ColdExpertCand cand{};
                    cand.layer = il;
                    cand.expert = e;
                    cand.raw_bytes = L.gu2() + L.d_bytes;
                    cand.lut_bytes = expert_lut_bytes;
                    cand.recent = recent_.empty() ? 0.0f : recent_[x];
                    cand.used = (prior_.empty() ? 0 : prior_[x]) + use_[x];
                    cands.push_back(cand);
                }
            }
            std::vector<PoolClassSpec> specs;
            specs.reserve(pool_sizes_.size());
            for (size_t c = 0; c < pool_sizes_.size(); ++c) {
                specs.push_back({pool_sizes_[c].bytes, outside_cnt_cls[c]});
            }
            const size_t asked_bytes = (size_t) opt_.ram_experts_mib << 20;
            const PinnedRamBudget ram_b =
                compute_pinned_ram_budget(asked_bytes, ram_available(), cached_file_bytes(), kIsWindows);
            const BoundedPinnedPlan plan = compute_bounded_pinned_plan(
                ram_b.budget_bytes, want_lut, specs, cands, (size_t) 2 * kCpuRows * kMaxUsed);
            pool_bytes_ = 0;
            activate_cold_pool(plan.pool_total_slots, plan.pool_alloc_bytes, &plan.pool_classes);
            lut_budget_bytes = plan.cold_lut_budget_bytes;
            have_selected_lut = want_lut;
            selected_lut_experts.reserve(plan.selected_lut_indices.size());
            for (const size_t idx : plan.selected_lut_indices) {
                selected_lut_experts.emplace_back(cands[idx].layer, cands[idx].expert);
            }
            std::fprintf(stderr,
                         "strata-poly: bounded pinned RAM: asked=%lld MiB, safe_avail=%zu MiB, budget=%zu MiB%s -> "
                         "pool=%zu MiB (%zu slots), cold_lut=%zu MiB (%zu/%zu experts), kept=0 MiB\n",
                         (long long) opt_.ram_experts_mib, ram_b.safe_avail_phys_bytes >> 20,
                         plan.pinned_budget_bytes >> 20, ram_b.clamped ? " (clamped)" : "",
                         plan.pool_alloc_bytes >> 20, plan.pool_total_slots,
                         plan.cold_lut_alloc_bytes >> 20, selected_lut_experts.size(), cands.size());
        } else {
            init_unbounded_cold_pool(false);
            if (opt_.lock_experts) {
                lut_budget_bytes = compute_unbounded_lock_cap(ram_available(), cached_file_bytes(), kIsWindows);
            }
        }
    } else if (opt_.lock_experts) {
        lut_budget_bytes = compute_unbounded_lock_cap(ram_available(), cached_file_bytes(), kIsWindows);
    }
    const std::vector<uint8_t> keep =
        bounded_pinned_ ? std::vector<uint8_t>(layers_.size() * (size_t) n_expert_, 0) : ram_keep();
    if (opt_.ram_experts_mib >= 0) {
        kept_ = keep;
        if (soft_mmap_)
            std::fprintf(stderr, "strata-poly: mapped cold experts, %lld MiB hot budget (STRATA_COLD_POOL=1 for read pool)\n",
                         (long long) opt_.ram_experts_mib);
        for (const Shards* sh : {gg_.get(), dg_.get()}) {
            if (!sh) continue;
            const auto v = sh->views();
            for (size_t i = 0; i < v.size(); ++i)
                if (v[i].first) views_.push_back({v[i].first, v[i].second, sh->paths()[i]});
        }
    }
    for (size_t il = 0; il < layers_.size(); ++il) {
        const Layer& L = layers_[il];
        if (!L.moe) continue;
        const uint8_t* k = keep.data() + il * (size_t) n_expert_;
        expert_runs(L, n_expert_, [&](int e) { return !L.slot[(size_t) e] && k[e]; }, to(cpu));
    }
    if (!workers_) {   // a later card's engine has the first one's
        workers_ = std::make_shared<Workers>(threads);
        if (!opt_.pin_workers.empty() && opt_.pin_workers != "off") {   // --pin-workers
            std::vector<int> cpus;
            if (opt_.pin_workers == "auto") {
                cpus = worker_cpu_order(cpu_slots());
            } else if (!parse_cpu_list(opt_.pin_workers, cpus)) {
                throw std::invalid_argument("--pin-workers takes auto, off or a CPU list such as 2,4,6-9, not '" +
                                            opt_.pin_workers + "'");
            }
            const int pinned = workers_->pin(cpus);
            std::string used;
            for (int i = 0; i < pinned; ++i) used += (i ? "," : "") + std::to_string(cpus[(size_t) i % cpus.size()]);
            if (pinned > 0)
                std::fprintf(stderr, "strata-poly: %d CPU threads pinned to CPUs %s (--pin-workers %s; the first "
                                     "thread is not)\n", pinned, used.c_str(), opt_.pin_workers.c_str());
            else
                std::fprintf(stderr, "strata-poly: --pin-workers %s: the CPU threads are not pinned (Linux only, or "
                                     "no CPU to give them)\n", opt_.pin_workers.c_str());
        }
    }
    if (!aside_) aside_ = std::make_unique<Aside>();
    if (opt_.defer_rank >= 0 && !defer_aside_) defer_aside_ = std::make_unique<Aside>();
    // save_state()'s pinned memory, and read()'s for the checkpoints inside a read, with the load: made at the
    // first checkpoint, it held a request up 32 ms
    if (!h_state_) {
        h_state_bytes_ = card_state_bytes();
        h_state_ = (uint8_t*) hmalloc(h_state_bytes_, "pinned memory");
        cudaEvent_t ev = nullptr;
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
        ev_saved_ = ev;
    }
    route_tmp_.assign((size_t) workers_->threads() * 2 * n_expert_, 0.f);
    if (opt_.cache_bias > 0.f) bias_rl_.assign((size_t) n_expert_, 0.f);
    start_swaps();
    reset();
    build_cold_lut(lut_budget_bytes, have_selected_lut ? &selected_lut_experts : nullptr);
    if (opt_.lock_experts) {
        std::vector<std::pair<void*, uint64_t>> lock_regions;
        if (cold_lut_buf_ && cold_lut_bytes_ > 0) {
            lock_regions.emplace_back(cold_lut_buf_.get(), (uint64_t) (cold_lut_bytes_ + 64u));
        }
        if (pool_ && pool_bytes_ > 0) {
            lock_regions.emplace_back(pool_base_ ? pool_base_ : pool_.get(), (uint64_t) pool_bytes_);
        }
        if (!lock_regions.empty()) {
            uint64_t req_bytes = 0;
            for (const auto& rg : lock_regions) req_bytes += rg.second;
            const auto lr = strata::platform::lock_resident_ranges(lock_regions);
            pinned_host_ranges_ = lr.locked_ranges;
            std::fprintf(stderr, "strata-poly: pinned host cold buffers: %llu / %llu MiB (%s)\n",
                         (unsigned long long) (lr.locked_bytes >> 20), (unsigned long long) (req_bytes >> 20),
                         lr.note.c_str());
        }
    }
    build_mirror();
    std::vector<std::pair<int, int>> outside;
    if (opt_.lock_experts && !bounded_pinned_ && mirror_of_.empty()) {   // the mirror's pages are pinned already
        locked_.assign(layers_.size() * (size_t) n_expert_, 0);
        for (size_t il = 0; il < layers_.size(); ++il)
            for (int e = 0; layers_[il].moe && e < n_expert_; ++e)
                if (!layers_[il].slot[(size_t) e] && !has_cold_lut((int) il, e)) outside.emplace_back((int) il, e);
    }
    // nothing is read from the files when every expert is in VRAM, nor through the mapping for the mirror, bounded pinned, or cold LUT
    if (!all_cached() && mirror_of_.empty() && !bounded_pinned_ && (!cold_lut_active() || !outside.empty())) {
#if defined(STRATA_GPU_METAL)
        if (opt_.metal_balanced) {
            if (metal_warm_bytes_ > 0) {
                struct Warm {
                    int64_t used;
                    std::pair<const uint8_t*, size_t> gate, up, down;
                };
                std::vector<Warm> cold;
                for (size_t il = 0; il < layers_.size(); ++il) {
                    const Layer& l = layers_[il];
                    if (!l.moe) continue;
                    for (int e = 0; e < n_expert_; ++e) {
                        if (l.slot[(size_t) e]) continue;
                        const size_t i = il * n_expert_ + size_t(e);
                        const int64_t used = (prior_.empty() ? 0 : prior_[i]) + use_[i];
                        cold.push_back({used, {l.exp_gate + size_t(e) * l.gu_stride, l.gu_bytes},
                                             {l.exp_up + size_t(e) * l.u_stride, l.u_bytes},
                                             {l.exp_down + size_t(e) * l.d_bytes, l.d_bytes}});
                    }
                }
                std::stable_sort(cold.begin(), cold.end(), [](const Warm& a, const Warm& b) { return a.used > b.used; });
                const size_t warm_cap = metal_warm_bytes_;
                mapper_ = std::thread([this, cold = std::move(cold), warm_cap] {
                    lower_background_thread_priority();
                    constexpr size_t page = 16384, check_every = size_t(16) << 20;
                    size_t touched = check_every, total_warmed = 0;
                    bool warned = false;
                    volatile uint8_t seen = 0;
                    for (const Warm& expert : cold) for (const auto& span : {expert.gate, expert.up, expert.down}) {
                        for (size_t at = 0; at < span.second; at += page) {
                            if (map_quit_.load(std::memory_order_relaxed) || total_warmed >= warm_cap) return;
                            if (touched >= check_every) {
                                const auto available = strata::core::available_host_bytes();
                                if (available && *available <= kMetalHostReserve) return;
                                if (!available && !warned) {
                                    std::fprintf(stderr, "strata-poly: host memory is unavailable while warming uncached experts\n");
                                    warned = true;
                                }
                                touched = 0;
                            }
                            seen = uint8_t(seen + span.first[at]);
                            touched += page;
                            total_warmed += page;
                        }
                        if (span.second) seen = uint8_t(seen + span.first[span.second - 1]);
                    }
                });
            }
        } else
#endif
        mapper_ = std::thread([this, cpu = std::move(cpu), outside = std::move(outside)] {
            lower_background_thread_priority();
            map_pages(cpu, *gg_, map_quit_);
            if (!outside.empty()) lock_outside(outside);
        });
    }
    if (!split_) on_loaded();
}

void Engine::load_drafter() {
    check_draft_block();
    auto part = [&](const char* n, int64_t a, int64_t b, Want w) {
        return upload(tensor(n_layer_, n), blk(n_layer_, n), a, b, w);
    };
    d_proj_ = part("nextn.eh_proj.weight", 2 * n_embd_, n_embd_, kAnyMat);
    d_enorm_ = part("nextn.enorm.weight", n_embd_, 1, kF32);
    d_hnorm_ = part("nextn.hnorm.weight", n_embd_, 1, kF32);
    // without a norm of its own, the block's output goes through the model's
    d_head_ = tensor(n_layer_, "nextn.shared_head_norm.weight")
                  ? part("nextn.shared_head_norm.weight", n_embd_, 1, kF32)
                  : out_norm_;
}

// Per-token buffers hold buf_rows_ tokens, row after row.
void Engine::shared_scratch() {
    const size_t n = (size_t) buf_rows_, e = n * n_embd_;
    const size_t ff = n * std::max({n_ff_, n_ff_shexp_, 2 * n_ff_exp_});
    const size_t card_ff = (size_t) card_rows() * (size_t) n_ff_exp_;
    // the draft block works in it too (draft_input()); read() keeps two calls' rows in it
    r_ = fbuf(std::max(streams(), draft_ ? 3 : 1) * (size_t) (read_rows_ > rows_ ? 2 : 1) * n * n_embd_);
    cur_ = fbuf(e);
    xn_ = fbuf(e);
    ao_ = fbuf(e);
    fo_ = fbuf(e);
    g_ = fbuf(std::max(ff, 2 * card_ff));   // a routed expert's gate and up rows come out of one launch, back to back
    u_ = fbuf(ff);
    h_ = fbuf(std::max(ff, card_ff));
    d_ = fbuf((size_t) card_rows() * n_embd_);   // the routed experts of a few tokens, until they are added up
    rl_ = fbuf(n * n_expert_);
    logits_ = fbuf((size_t) n_vocab_);
    if (buf_rows_ >= kStageRows && bf16_max_ > 0) wf_ = fbuf(bf16_max_);   // a BF16 matrix as floats, for lin()
}

void Engine::use_scratch(bool batch) {
    scratch_ = batch ? scratch_batch_ : scratch_few_;
    buf_rows_ = batch ? (prompt_lends_ && prompt_cap_rows_ > 0 ? prompt_cap_rows_ : rows_) : kStageRows - 1;
    scratch_at_ = 0;
    shared_scratch();
    assign_scratch();
    prompt_scratch_ = batch;
}

// The sequence's state, the caches and every buffer, once the weights are known.
void Engine::alloc() {
    // --dump-layers prints one token's stages
    rows_ = opt_.dump ? 1 : std::min(opt_.prompt_batch, opt_.max_context);
    const size_t most = std::min<size_t>(kReadBytes / ((size_t) streams() * n_embd_ * sizeof(float)), opt_.max_context);
    read_rows_ = rows_ < kStageRows ? rows_ : std::max(rows_, (int) most / rows_ * rows_);
    rec_n_ = recurrent_floats();
    const size_t dh = (size_t) draft_h_floats();
    state_n_ = rec_n_ + (draft_ ? dh : 0);
    const size_t state_floats = state_n_ + (draft_ ? (size_t) rows_ * dh : 0);
    state_ = (float*) dmalloc(state_floats * sizeof(float), "the recurrent state");
    if (draft_) {
        hn_ = state_ + rec_n_;
        h_guess_ = (Likeliest*) hmalloc(sizeof(Likeliest), "pinned memory");   // likeliest() writes it
    }
    if (block_guess_) h_block_ = (Likeliest*) hmalloc((size_t) opt_.window * sizeof(Likeliest), "pinned memory");
    // window(): the state after tokens of it, for keep(), and every token's logits
    snap_places_ = snaps_spread() ? std::min(opt_.window - 1, kSnapPlaces) : opt_.window - 1;
    if (snap_places_ > 0)
        snap_ = (float*) dmalloc(size_t(snap_places_) * rec_n_ * sizeof(float), "the recurrent state");
    // step() with guesses: every sequence's state after its first row
    const bool use_batch_mtp = opt_.batch_mtp && opt_.batch > 0 && draft_ && block_layer_ && !block_guess_ &&
                               !own_blocks() && !next_ && !pass_ && batch_heads() && (rec_n_ == 0 || rows_snaps());
    if (use_batch_mtp && rec_n_ > 0)
        step_snap_ = (float*) dmalloc(size_t(opt_.batch + 1) * rec_n_ * sizeof(float), "the recurrent state");
    if (use_batch_mtp) {
        step_h_ = (float*) dmalloc(2 * size_t(opt_.batch + 1) * dh * sizeof(float), "scratch");
        h_guesses_ = (Likeliest*) hmalloc(size_t(opt_.batch + 1) * sizeof(Likeliest), "pinned memory");
    }
    // window()'s, step()'s (two rows a sequence with guesses), and sliced all-logits evaluation
    const int min_logit_rows = opt_.all_logits ? std::min(rows_, 32) : 0;
    const size_t logit_rows =
        (size_t) std::max({opt_.window, (use_batch_mtp ? 2 : 1) * (opt_.batch + 1), min_logit_rows});
    wlogits_rows_ = (int) logit_rows;
    wlogits_ = (float*) dmalloc(logit_rows * n_vocab_ * sizeof(float), "scratch");
    h_wlogits_ = (float*) hmalloc(logit_rows * n_vocab_ * sizeof(float), "pinned memory");
    d_picks_ = (Likeliest*) dmalloc(logit_rows * sizeof(Likeliest), "scratch");   // step_picks(), eval_picks()
    h_picks_ = (Likeliest*) hmalloc(logit_rows * sizeof(Likeliest), "pinned memory");
    alloc_caches();
    cover(1);   // a short conversation's rows, before the expert cache is sized
    // --batch: the other sequences, each with a state and caches of its own (bind())
    seqs_.resize((size_t) opt_.batch + 1);
    for (int s = 1; s <= opt_.batch; ++s) {
        park_bound();
        bound_ = s;
        pos_ = draft_pos_ = kv_rows_ = kv_reach_ = 0;
        ahead_pos_ = -1;
        state_ = (float*) dmalloc(state_floats * sizeof(float), "the recurrent state");
        ck(cudaMemset(state_, 0, state_n_ * sizeof(float)), "the recurrent state");
        if (draft_) hn_ = state_ + rec_n_;
        alloc_caches();
        cover(1);
    }
    if (bound_ != 0) {
        park_bound();
        take_bound(0);
    }

    // A prompt batch runs a layer's routed experts through MMQ when the card has a tile for each of their types
    // (batched()).  The model's layers: the draft block's experts never run a batch at a time.
    const size_t n = (size_t) rows_;
    bool tiles = false, mixed_tiles = false;
    size_t one_expert = 0;
    for (int il = 0; il < n_layer_; ++il) {
        Layer& L = layers_[(size_t) il];
        if (!L.moe) continue;
        // a mixed layer multiplies gate and up apart (moe_rows()), each a matrix of n_ff rows
        const bool gu_fits = L.mixed() ? Mmq::fits((int) L.gu_type, n_ff_exp_, n_embd_) &&
                                             Mmq::fits((int) L.u_type, n_ff_exp_, n_embd_)
                                       : Mmq::fits((int) L.gu_type, 2 * n_ff_exp_, n_embd_);
        L.mmq = opt_.gpu_experts && rows_ >= kStageRows && gu_fits && Mmq::fits((int) L.d_type, n_embd_, n_ff_exp_);
        tiles = tiles || L.mmq;
        mixed_tiles = mixed_tiles || (L.mmq && L.mixed());
        one_expert = std::max(one_expert, L.gu_step + L.d_bytes);
    }
    if (tiles) mmq_ = std::make_unique<Mmq>();

    buf_rows_ = rows_;
    shared_scratch();   // the first pass only counts
    assign_scratch();
    const size_t batch_floats = scratch_at_;
    // The scratch in two layouts where the prompt's buffers are lent (below) and the architecture can: the one for
    // a prompt's batch is lent with them, and a call of a few tokens has a layout of its own.  At a prompt batch of
    // 2,048 Qwen3.6's scratch is 450 MB, of which the few tokens' layout keeps some 70 (the attention's scores).
    const int most_step = (opt_.batch + 1) * (use_batch_mtp ? 2 : 1);
    // Whether the prompt's buffers are lent (prompt_lends_, below).  Not on HIP (STRATA_VMM_NO_PROMPT_LEND, below):
    // there nothing is lent, so the scratch keeps one layout, and a call of a few tokens never finds the prompt's
    // layout left in place (which kept graph replay off for every later step).
#ifdef STRATA_VMM_NO_PROMPT_LEND
    const bool lends = false;
#else
    const bool lends = vmm_ && !split_ && std::max(opt_.window, most_step) < kStageRows;
#endif
    two_scratch_ = scratch_layouts() && mmq_ && vmm_ && !split_ && rows_ >= kStageRows &&
                   std::max(opt_.window, most_step) < kStageRows && lends;
    if (two_scratch_) {
        buf_rows_ = kStageRows - 1;
        scratch_at_ = 0;
        shared_scratch();   // counts the few tokens' layout
        assign_scratch();
        scratch_few_ = (float*) dmalloc(scratch_at_ * sizeof(float), "scratch");
    } else {
        scratch_ = (float*) dmalloc(batch_floats * sizeof(float), "scratch");
        scratch_at_ = 0;
        shared_scratch();
        assign_scratch();
    }

    const int q_max = std::max({n_embd_, n_ff_, n_ff_exp_, n_ff_shexp_, widest(), 256});
    const size_t q8_rows = std::max(n, (size_t) card_rows());
    xq_ = dmalloc(n * kernels::native_q8_1_bytes(n_embd_), "scratch");
    q8_ = dmalloc(q8_rows * kernels::native_q8_1_bytes((q_max + 255) / 256 * 256), "scratch");

    h_r_ = (float*) hmalloc(n * streams() * n_embd_ * sizeof(float), "pinned memory");
    const size_t at_rows = (size_t) std::max({opt_.window, most_step, (bell_multi_ && bells()) ? kBellMaxRows : 1});
    at_ = (long long*) dmalloc(at_rows * 2 * sizeof(long long), "scratch");
    h_at_ = (long long*) hmalloc(at_rows * 2 * sizeof(long long), "pinned memory");
    h_rl_ = (float*) hmalloc(n * n_expert_ * sizeof(float), "pinned memory");
    // the doorbell's input and answer (bells()): the card writes h_x_ and reads h_cpu_ while the host works on them
    h_x_ = (float*) hmalloc(n * n_embd_ * sizeof(float), "pinned memory", bells());
    h_cpu_ = (float*) hmalloc(n * n_embd_ * sizeof(float), "pinned memory", bells());
    if (opt_.defer_rank >= 0) {
        const size_t def_floats = (size_t) kStageRows * (size_t) n_embd_;
        for (int p = 0; p < 2; ++p) {
            h_x_def_[p] = (float*) hmalloc(def_floats * sizeof(float), "pinned memory", bells());
            h_cpu_def_[p] = (float*) hmalloc(def_floats * sizeof(float), "pinned memory", bells());
        }
    }
    h_logits_ = (float*) hmalloc((size_t) n_vocab_ * sizeof(float), "pinned memory");

    if (mmq_) {
        const size_t rr = n * n_used_,
                     tab = (3 * rr + 3 * (size_t) n_expert_ + 3 + kClasses * ((size_t) n_expert_ + 1) +
                            2 * kMaxStagedTiles * (2 * (size_t) n_expert_ + 2)) * sizeof(int32_t);
        // What the products take beside their arguments (Mmq::work(): mmq_own.cu's FP16 and BLAS paths): the
        // experts', whose rows go by ids, and lin()'s, with the quantized matrices upload() kept, the output's only
        // where a step can have kStageRows rows.  Made by the products themselves, it came out of the reserve the
        // expert cache leaves, while a prompt was read: with less than that free, the first long prompt failed.
        // Where the prompt's buffers are lent, it has addresses of its own (work_map_), mapped only while a prompt
        // is read (take_prompt()), as those buffers are: the expert cache has it until the first prompt and between
        // prompts.  Elsewhere it is one of those buffers, for good.
        Mmq::Work need;
#if !defined(STRATA_GPU_METAL)
        const auto take = [&](uint32_t type, int64_t w_rows, int64_t w_cols, int64_t rows, bool by_ids, int64_t ld) {
            const Mmq::Work w = Mmq::work((int) type, w_rows, w_cols, rows, by_ids, ld);
            need.floats = std::max(need.floats, w.floats);
            need.halves = std::max(need.halves, w.halves);
        };
        for (const Layer& L : layers_) {
            if (!L.mmq) continue;
            if (L.mixed()) {
                take(L.gu_type, n_ff_exp_, n_embd_, (int64_t) rr, true, 2 * n_ff_exp_);
                take(L.u_type, n_ff_exp_, n_embd_, (int64_t) rr, true, 2 * n_ff_exp_);
            } else {
                take(L.gu_type, 2 * n_ff_exp_, n_embd_, (int64_t) rr, true, 2 * n_ff_exp_);
            }
            take(L.d_type, n_embd_, n_ff_exp_, (int64_t) rr, true, n_embd_);
        }
        const bool wide_steps =
            std::max(opt_.window, most_step) >= kStageRows || (opt_.all_logits && min_logit_rows >= kStageRows);
        for (const Dev& d : mats_)
            if (d.n_in <= q_max && (d.p != output_.p || wide_steps)) {
                const int output_work_rows =
                    d.p == output_.p && opt_.all_logits && std::max(opt_.window, most_step) < kStageRows
                        ? min_logit_rows
                        : rows_;
                take(d.type, d.n_out, d.n_in, output_work_rows, false, d.n_out);
            }
#endif
        const size_t floats_bytes = (need.floats * sizeof(float) + 255) / 256 * 256,
                     work = floats_bytes + (need.halves * 2 + 255) / 256 * 256;
        // The buffers only a call of kStageRows rows or more uses (moe_rows(), lin_raw()'s products), side by side:
        // where they can be mapped apart (VMM) and the answer's calls never have that many rows, the expert cache
        // has their VRAM between prompts (lend_prompt()), 300 MB of Qwen3.6's at a prompt batch of 2,048.  Not on HIP
        // (STRATA_VMM_NO_PROMPT_LEND): with the buffers lent, strata-poly crashed inside the HIP runtime (SIGSEGV
        // inside hipLaunchKernel, the dequantize launch of a prompt's dense product into the lent work memory) in 15
        // of 16 runs of Inkling 2 Mini IQ4_NL on an RX 9070 XT with 2,443 of its 3,072 experts in VRAM, ROCm 7.2.4
        // under WSL2 (librocdxg), and issue 305's access violation in amdhip64_7.dll on Windows fits the same path.
        prompt_lends_ = lends;
        prompt_mixed_tiles_ = mixed_tiles;
        prompt_q_max_ = q_max;
        const size_t sizes[] = {rr * 2 * n_ff_exp_ * sizeof(float), rr * n_ff_exp_ * sizeof(float),
                                rr * n_embd_ * sizeof(float), rr * sizeof(float),
                                Mmq::q8_bytes((int64_t) rr, n_embd_), Mmq::q8_bytes((int64_t) rr, n_ff_exp_),
                                mixed_tiles ? Mmq::q8_bytes((int64_t) rr, n_embd_) : 0, Mmq::q8_bytes(rows_, q_max),
                                two_scratch_ ? batch_floats * sizeof(float) : 0, prompt_lends_ ? 0 : work};
        size_t at[10], total = 0;
        for (int i = 0; i < 10; ++i) {
            at[i] = total;
            total += (sizes[i] + 255) / 256 * 256;
        }
        uint8_t* base = nullptr;
        if (prompt_lends_) {
            vmm_reserve(prompt_map_, total);
            base = (uint8_t*) prompt_map_.base;
            prompt_bytes_ = total;
            prompt_cap_rows_ = rows_;
            if (freeze_experts_ || freeze_experts_asked_ || expert_cap_ >= 0) {
                vmm_map(prompt_map_, total, SIZE_MAX, "a prompt's buffers");
                prompt_lent_ = false;
                prompt_init_mapped_ = true;
            } else {
                prompt_lent_ = true;
                prompt_init_mapped_ = false;
            }
        } else {
            base = (uint8_t*) dmalloc(total, "scratch");
        }
        gu_ = (float*) (base + at[0]);
        hx_ = (float*) (base + at[1]);
        dx_ = (float*) (base + at[2]);
        hf_ = (float*) (base + at[3]);
        mq_ = base + at[4];
        mq2_ = base + at[5];
        if (mixed_tiles) mqu_ = base + at[6];
        mqx_ = base + at[7];
        mqx_bytes_ = sizes[7];
        if (two_scratch_) {
            scratch_batch_ = (float*) (base + at[8]);
            use_scratch(false);
        }
#if !defined(STRATA_GPU_METAL)
        uint8_t* w = base + at[9];
        if (prompt_lends_ && work > 0) {
            work_bytes_ = up_to(work, grain_);
            vmm_reserve(work_map_, work_bytes_);
            w = (uint8_t*) work_map_.base;
            work_lent_ = true;
        }
        mmq_->give(need.floats ? (float*) w : nullptr, need.floats, need.halves ? w + floats_bytes : nullptr,
                   need.halves, blas_);
        if (blas_ws_ && blas_ws_bytes_ > 0) mmq_->set_blas_workspace(blas_ws_, blas_ws_bytes_);
#endif
        const size_t card_rr = (bell_multi_ && bells()) ? std::max(rr, (size_t) card_rows()) : rr;
        d_ids_ = (int32_t*) dmalloc(card_rr * sizeof(int32_t), "scratch");
        d_wts_ = (float*) dmalloc(card_rr * sizeof(float), "scratch");
        d_grp_ = dmalloc(kernels::kMmvqIdsGroupBytes, "scratch");
        h_ids_ = (int32_t*) hmalloc(card_rr * sizeof(int32_t), "pinned memory");
        // the weights of step()'s rows and a window's, back from the card where a token alone routes there (doorbell)
        if (bells() && (opt_.batch > 0 || opt_.window > 1))
            h_wts_ = (float*) hmalloc(card_rr * sizeof(float), "pinned memory");
        d_slots_ = (void**) dmalloc(layers_.size() * (size_t) n_expert_ * sizeof(void*), "scratch");
#if !defined(STRATA_GPU_METAL)
        d_far_ = (void**) dmalloc((size_t) n_layer_ * n_expert_ * sizeof(void*), "scratch");
        d_tab_ = (void**) dmalloc((size_t) n_expert_ * sizeof(void*), "scratch");
        d_fetch_ = (FarFetch*) dmalloc((size_t) card_rows() * sizeof(FarFetch), "scratch");
        d_nfetch_ = (int*) dmalloc(sizeof(int), "scratch");
        d_use_ = (int32_t*) dmalloc(layers_.size() * (size_t) n_expert_ * sizeof(int32_t), "scratch");
        zero_vram(d_use_, layers_.size() * (size_t) n_expert_ * sizeof(int32_t));
        // the doorbell (bell_on()): every layer's experts by picks on the card, or none of them; STRATA_POLY_BELL=0: none
        const char* bell_env = std::getenv("STRATA_POLY_BELL");
        bool bell = bells() && (!split_ || split_elastic_) && !(bell_env && bell_env[0] == '0');
        size_t most = 0;
        for (int il = 0; il < n_layer_ && bell; ++il) {
            const Layer& L = layers_[(size_t) il];
            if (!L.moe) continue;
            bell = kernels::native_mmvq_ids_supported((int) L.gu_type) &&
                   kernels::native_mmvq_ids_supported((int) L.u_type) && kernels::native_mmvq_ids_supported((int) L.d_type);
            most = std::max(most, L.gu2() + L.d_bytes);   // (slot_bytes is not known before fill_expert_cache())
        }
        if (bell && most > 0) {
            h_bell_ = (ExpertBell*) hmalloc(sizeof(ExpertBell), "pinned memory", true);
            std::memset((void*) h_bell_, 0, sizeof(ExpertBell));
            d_bell_seq_ = (uint32_t*) dmalloc(4 * sizeof(uint32_t), "scratch");
            zero_vram(d_bell_seq_, 4 * sizeof(uint32_t));
            if (bell_cap_jobs_ > kBellJobs) {
                h_bell2_ = (ExpertBell*) hmalloc(sizeof(ExpertBell), "pinned memory", true);
                std::memset((void*) h_bell2_, 0, sizeof(ExpertBell));
                d_bell_seq2_ = (uint32_t*) dmalloc(4 * sizeof(uint32_t), "scratch");
                zero_vram(d_bell_seq2_, 4 * sizeof(uint32_t));
            }
            d_zslots_ = (void**) dmalloc((layers_.size() * (size_t) n_expert_ + 1) * sizeof(void*), "scratch");
            most = (most + 4096 + kTail) / 256 * 256;   // past an expert's bytes, as far as a slot's padding goes
            zero_slot_ = (uint8_t*) dmalloc(most, "scratch");
            zero_vram(zero_slot_, most);
            cudaEvent_t ev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
            ev_bell_ = ev;
        }
#endif
        tab_ = (int32_t*) dmalloc(tab, "scratch");
        h_tab_ = (int32_t*) hmalloc(tab, "pinned memory");
        if (!expert_tiles_ && Mmq::nvfp4_fast() && Mmq::nvfp4(40, 256)) {
            const char* v = std::getenv("STRATA_POLY_EXPERT_TILES");
            if (!(v && v[0] == '0')) expert_tiles_ = true;
        }
        if (expert_tiles_) {
            d_slot_at_ = (int64_t*) dmalloc((size_t) n_expert_ * sizeof(int64_t), "scratch");
            h_slot_at_ = (int64_t*) hmalloc((size_t) n_expert_ * sizeof(int64_t), "pinned memory");
        }
        if (mmq_) mmq_->mirror(tab_, h_tab_, tab);   // the bounds moe_rows() hands mul() are in tab_, written from h_tab_
        // the ids of the gate and up products, with Mmq::kIdsTail behind the call's last row (d_place, the down
        // products' ids, has the rest of tab_ behind it)
        const size_t ids = rr + (size_t) Mmq::kIdsTail;
        iota_ = (int32_t*) dmalloc(ids * sizeof(int32_t), "scratch");
        d_ex_ = (int32_t*) dmalloc(rr * sizeof(int32_t), "scratch");
        h_ex_ = (int32_t*) hmalloc(rr * sizeof(int32_t), "pinned memory");
        std::vector<int32_t> ramp(ids);
        std::iota(ramp.begin(), ramp.end(), 0);
        h2d(iota_, ramp.data(), ids * sizeof(int32_t));
        sync_st("scratch");
        // the next MoE layer's router on a layer's input (moe_router()), for vram_ahead() or pool_ahead(): here, so
        // that the expert cache is sized without it
        const size_t part = 16 * (size_t) n_expert_;
        ahead_dev_ = (float*) dmalloc(8 * part * sizeof(float), "scratch");
        h_ahead_ = (float*) hmalloc(8 * part * sizeof(float), "pinned memory");

        // One layer's experts pass through it at a time, so it never holds more than a layer has.  A model of
        // small experts has a few hundred MiB a layer, and the rest of the default would be VRAM that the
        // expert cache of a small card does without.
        //
        // By default, where a read can widen it (VMM, one card), it is 128 MiB and a read of several batches
        // widens it to a layer: it is the expert cache's VRAM while an answer is written.  On the laptop Gemma 4
        // cached 1,166 experts in place of 1,013 and Qwen3.6 2,712 in place of 2,444; prompts of 3,000 to 6,000
        // tokens read up to 2% slower.  A batch alone (up to --prompt-batch tokens) reads with the narrow one: 300
        // and 1,000 tokens no slower.  Without the widening, 128 MiB read 6,000 tokens 20% slower.  ROCm keeps the old
        // default: it gives back VRAM only with its addresses (vmm_unmap()), and a read's widening is untested there.
        const bool widens = vmm_ && !split_;
#ifdef STRATA_VMM_RELEASE_WITH_ADDRESSES
        const bool lend = false;
#else
        const bool lend = widens;
#endif
        const int stage_mib = opt_.stage_mib > 0 ? opt_.stage_mib : lend ? 128 : 2048;
        const int read_mib = opt_.stage_read_mib >= 0 ? opt_.stage_read_mib : opt_.stage_mib > 0 || !lend ? 0 : 2048;
        stage_bytes_ = std::max(std::min((size_t) stage_mib << 20, (size_t) n_expert_ * one_expert), one_expert);
        chunk_bytes_ = std::max(kChunkBytes, one_expert);
        // With stage_read_mib the buffer's addresses are reserved for the larger size, and a read maps the rest.
        stage_narrow_ = stage_wide_ = stage_bytes_;
        // STRATA_POLY_STAGE_NEXT with the ring: two layers' worth, a half a layer, so that the next layer's experts go
        // into the half this layer does not use while its calls multiply theirs (moe_rows())
        const size_t layers_wide = opt_.stage_ring && opt_.stage_next ? 2 : 1;
        if (widens && read_mib > 0) {
            stage_wide_ = std::max(stage_bytes_,
                                   std::min((size_t) read_mib << 20, layers_wide * (size_t) n_expert_ * one_expert));
            stage_wide1_ = std::max(stage_bytes_, std::min((size_t) read_mib << 20, (size_t) n_expert_ * one_expert));
        }
#if defined(STRATA_VMM_RELEASE_WITH_ADDRESSES) && !defined(STRATA_GPU_METAL)
        // trim_stage(): mapped in pieces, which it gives back once the cache is filled.  Not a cudaMalloc it frees and
        // makes again smaller: on ROCm 7.2.4 (an RX 9070 XT) the expert cache's addresses then could not be reserved
        // again where they were the next time it gave VRAM back (vmm_unmap()), and the engine stopped.
        {
            const char* trim = std::getenv("STRATA_POLY_STAGE_FIT");
            stage_trims_ = trims_stage() && opt_.stage_mib <= 0 && widens && !pool_on_ && stage_wide_ == stage_narrow_ &&
                           !(trim && trim[0] == '0');
        }
#endif
#if defined(STRATA_GPU_METAL)
        if (!opt_.metal_balanced)
#endif
            ensure_stage();
        for (void** e : {&ev_stage_[0], &ev_stage_[1], &ev_ahead_, &ev_free_, &ev_slot_free_[0], &ev_slot_free_[1],
                         &ev_slot_ready_[0], &ev_slot_ready_[1]}) {
            cudaEvent_t ev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
            *e = ev;
        }
        cudaStream_t up = nullptr;
        ck(cudaStreamCreateWithFlags(&up, cudaStreamNonBlocking), "cudaStreamCreate");
        up_ = up;
        ids_.resize(rr);
        first_.resize((size_t) n_expert_);

        for (void** e : {&ev_in_[0], &ev_in_[1], &ev_out_[0], &ev_out_[1]}) {   // read()
            cudaEvent_t ev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
            *e = ev;
        }
        cudaStream_t rs = nullptr;
        ck(cudaStreamCreateWithFlags(&rs, cudaStreamNonBlocking), "cudaStreamCreate");
        rs_ = rs;
    }
    use_.assign(layers_.size() * n_expert_, 0);
}

void Engine::save_profile() const {
    if (opt_.profile.empty()) return;
    const std::string tmp = opt_.profile + ".tmp";
    // every card's engine counts its own layers' experts, and the last one's profile has the draft block's too
    const Engine* last = this;
    while (last->next_) last = last->next_.get();
    std::vector<int64_t> all = last->prior_;
    for (const Engine* e = this; e; e = e->next_.get()) {
        if (all.size() < e->use_.size()) all.resize(e->use_.size(), 0);
        for (size_t i = 0; i < e->use_.size(); ++i) all[i] += e->use_[i];
    }
    FILE* f = std::fopen(tmp.c_str(), "w");
    if (!f) throw std::runtime_error("cannot write " + tmp);
    for (size_t i = 0; i < all.size(); ++i) {
        const int64_t n = all[i];
        if (n > 0)
            std::fprintf(f, "%d %d %lld\n", (int) (i / (size_t) n_expert_), (int) (i % (size_t) n_expert_),
                         (long long) n);
    }
    const bool written = std::fclose(f) == 0;
    std::error_code ec;
    if (written) std::filesystem::rename(tmp, opt_.profile, ec);   // std::rename replaces no file on Windows
    if (!written || ec) throw std::runtime_error("cannot write " + opt_.profile);
}

void Engine::reset() {
    full_graph_synced_ = false;
    burst_n_ = 0;
    clear_fused_draft();
    OnCard here(device_, split_);
    ck(cudaMemsetAsync(state_, 0, state_n_ * sizeof(float), cs(st_)), "reset");
    pos_ = draft_pos_ = 0;
    ahead_pos_ = -1;
    on_reset();
    if (next_) next_->reset();
}

// STRATA_FREEZE_EXPERTS: the freeze is for the engine's whole run, not one request — a greedy answer
// has to be a function of the request alone, and with a cache that changes between requests it is
// not.  The followers' uploads pile up in their slots (kSent) and are claimed by the one call below,
// which the operator's VRAM resize makes between requests; after it, unfreeze stays off and the
// cache is as the resize left it for every request after.
void Engine::unfreeze_experts() {
    freeze_experts_ = expert_cap_ >= 0;   // STRATA_GPU_EXPERTS: frozen for the whole run
    if (next_) next_->unfreeze_experts();
}

void Engine::refreeze_experts() {
    if (!freeze_experts_asked_) return;
    freeze_experts_ = true;
    if (next_) next_->refreeze_experts();
}

// The layers copy their state to pinned memory, which the card writes at its own speed, and the CPU's threads copy
// that to dst.  Straight into dst, which is pageable, Qwen3.6's 66 MB took 44 ms with the card idle, three times in
// a 4,833-token prompt (a conversation's checkpoints).
void Engine::save_state(uint8_t* dst) {
    OnCard here(device_, split_);
    heal_draft_gap();
    const size_t bytes = card_state_bytes();
    if (h_state_bytes_ < bytes) {
        hfree(h_state_);
        h_state_ = nullptr;
        h_state_bytes_ = 0;
        h_state_ = (uint8_t*) hmalloc(bytes, "pinned memory");
        h_state_bytes_ = bytes;
    }
    for (int il = 0; il < (int) layers_.size(); ++il)
        if (runs(il)) save_layer(il, pos_, h_state_);
    save_last(h_state_);
    sync_st("save state");
    state_out(h_state_, dst);
    if (next_) next_->save_state(dst + bytes);
}

// A card's state from pinned memory to its place, a piece a CPU thread.
void Engine::state_out(const uint8_t* from, uint8_t* to) {
    constexpr size_t kPiece = size_t(1) << 20;
    const size_t bytes = card_state_bytes();
    const int pieces = (int) ((bytes + kPiece - 1) / kPiece);
    const auto piece = [&](int i) {
        const size_t at = (size_t) i * kPiece;
        std::memcpy(to + at, from + at, std::min(kPiece, bytes - at));
    };
    if (workers_) workers_->run(pieces, piece);
    else
        for (int i = 0; i < pieces; ++i) piece(i);
}

// Pinned buffers for the states of a read's checkpoints, where the layers' copies go in the stream: h_state_ for
// the first, h_marks_ for the others.  A copy into pageable memory returns only once the card has done the work
// queued before it, so the host stopped issuing launches at each layer of each checkpoint after the first and the
// card waited for them.  The buffers are made between requests (trim()), as many as a read has had checkpoints
// after the first: cudaMallocHost() of Inkling 2 Mini's 330 MiB state took 210 ms, and on a thread of its own it
// held the read's CUDA calls up as long.  They stay pinned, so one is made only while the RAM free holds the ones
// still to make, the checkpoints' own (pageable) states the next read fills, and two states more; a checkpoint
// without one goes straight to its state, as before.
void Engine::mark_buffers() {
    const size_t bytes = card_state_bytes();
    if (h_mark_bytes_ < bytes) {   // the states grew: the buffers made for the smaller ones go
        for (uint8_t* p : h_marks_) hfree(p);
        h_marks_.clear();
        h_mark_bytes_ = bytes;
    }
    if (h_marks_.size() >= marks_wanted_) return;
    OnCard here(device_, split_);
    while (h_marks_.size() < marks_wanted_) {
        const size_t avail = ram_available();
        const size_t need = (2 * (marks_wanted_ - h_marks_.size()) + 2) * bytes;
        if (avail <= host_min_free_bytes_ || (avail - host_min_free_bytes_) < need) break;
        void* p = nullptr;
        if (cudaMallocHost(&p, bytes) != cudaSuccess) {
            cudaGetLastError();
            break;
        }
        host_allocs_.push_back(p);
        h_marks_.push_back((uint8_t*) p);
    }
}

// Null for a mark without a state or a buffer (it goes straight to its state).
std::vector<uint8_t*> Engine::stage_marks(const Mark* marks, int n_marks) {
    std::vector<uint8_t*> staged((size_t) n_marks, nullptr);
    const size_t bytes = card_state_bytes();
    bool first = h_state_bytes_ >= bytes;
    size_t k = 0, with_state = 0;
    for (int m = 0; m < n_marks; ++m) {
        if (!marks[m].state) continue;
        ++with_state;
        if (std::exchange(first, false)) {
            staged[(size_t) m] = h_state_;
            continue;
        }
        if (h_mark_bytes_ >= bytes && k < h_marks_.size()) staged[(size_t) m] = h_marks_[k++];
    }
    // the first goes through h_state_ once save_state() has made it the state's size
    marks_wanted_ = std::max(marks_wanted_, with_state > 0 ? with_state - 1 : 0);
    return staged;
}

// What the state has that is no layer's: the model's output for the last token, which the draft block pairs the
// next one with.  It lies behind the layers' state.
void Engine::save_last(uint8_t* dst) {
    if (!draft_) return;
    ck(cudaMemcpyAsync(dst + rec_n_ * sizeof(float), hn_, (size_t) draft_h_floats() * sizeof(float),
                       cudaMemcpyDeviceToHost, cs(st_)),
       "save state");
}

void Engine::load_state(const uint8_t* src, int64_t pos) {
    full_graph_synced_ = false;
    if (pos < 0 || pos > opt_.max_context) throw std::logic_error("load_state: the position is outside the context");
    OnCard here(device_, split_);
    sync_st("load state");
    h2d(state_, src, state_n_ * sizeof(float));
    sync_st("load state");
    load_extra(src + state_n_ * sizeof(float), pos);
    pos_ = draft_pos_ = pos;
    ahead_pos_ = -1;
    if (next_) next_->load_state(src + card_state_bytes(), pos);
}

void Engine::save_rows(int64_t first, int64_t n, uint8_t* dst) {
    OnCard here(device_, split_);
    save_card_rows(first, n, dst);
    if (next_) next_->save_rows(first, n, dst + (size_t) n * card_row_bytes());
}

void Engine::load_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    full_graph_synced_ = false;
    OnCard here(device_, split_);
    load_card_rows(src, from, count, first, n);
    if (next_) next_->load_rows(src + (size_t) count * card_row_bytes(), from, count, first, n);
}

// The CPU reads an expert the card has only after an answer moves it out of the cache (follow() gives away the
// slot of the least used one), and a page brought back while an answer is written costs that answer: with every
// cached expert's pages dropped at load, LFM2.5's first short chat moved 624 of its 838 cached experts out and
// wrote at 70 tokens/s in place of 80.  So of the card's experts only the half used most lately go, the last to
// move out (the same chat at 90 tokens/s, as with nothing dropped).  The CPU's experts past the RAM budget go too,
// and the pinned rows of a long read: 256 MiB after Qwen3.6's 32K prompt, held for the next one that long.
// It runs once after the load as well.  Before an answer only the profile's counts order the card's experts, and
// that half still held LFM2.5's first short chat to 61 tokens/s in place of 67, so it goes then only under the RAM
// budget: Qwen3.6 held 5.3 GiB after the load with --ram-experts-mib 3072 in place of 7.1.  Under the budget all of
// the card's experts go: one the cache moves out comes to the CPU through pool_, read from the files.
// Options::lock_experts, on mapper_ once map_pages() is done: the experts outside VRAM at the load, locked one by
// one so that relock() knows which are.  Windows locks no more pages than the working-set minimum leaves room
// for, so it is raised once, by those experts and 512 MiB for the rest of the process.  It says what it got.
void Engine::lock_outside(const std::vector<std::pair<int, int>>& outside) {
    if (bounded_pinned_) {
        locks_ready_.store(true, std::memory_order_release);
        return;
    }
    std::vector<ColdExpertCand> sorted;
    sorted.reserve(outside.size());
    for (const auto& [il, e] : outside) {
        if (has_cold_lut(il, e)) continue;
        size_t b = 0;
        expert_bytes(layers_[(size_t) il], e, e + 1, [&](const uint8_t*, size_t n) { b += n; });
        const size_t x = (size_t) il * (size_t) n_expert_ + (size_t) e;
        sorted.push_back({il, e, b, 0, recent_.empty() ? 0.0f : recent_[x], (prior_.empty() ? 0 : prior_[x]) + use_[x]});
    }
    sort_cold_experts_by_hotness(sorted);
#ifdef _WIN32
    constexpr bool kIsWin = true;
#else
    constexpr bool kIsWin = false;
#endif
    size_t cap = compute_unbounded_lock_cap(ram_available(), cached_file_bytes(), kIsWin);
    size_t already_pinned = 0;
    for (const auto& rg : pinned_host_ranges_) already_pinned += rg.second;
    if (cap != SIZE_MAX) cap = cap > already_pinned ? (cap - already_pinned) : 0;

    size_t want = 0, got = 0;
    std::vector<std::pair<int, int>> target;
    target.reserve(sorted.size());
    for (const ColdExpertCand& c : sorted) {
        if (cap != SIZE_MAX && want + c.raw_bytes > cap) break;
        want += c.raw_bytes;
        target.emplace_back(c.layer, c.expert);
    }
    if (target.empty()) {
        locks_ready_.store(true, std::memory_order_release);
        return;
    }
#ifdef _WIN32
    const HANDLE self = GetCurrentProcess();
    SIZE_T lo = 0, hi = 0;
    DWORD flags = 0;
    if (GetProcessWorkingSetSizeEx(self, &lo, &hi, &flags)) {
        for (const SIZE_T margin : {(SIZE_T) 512 << 20, (SIZE_T) 128 << 20, (SIZE_T) 16 << 20}) {
            const SIZE_T min = lo + want + margin;
            if (SetProcessWorkingSetSizeEx(self, min, std::max(hi, min + margin),
                                           QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE))
                break;
        }
    }
#endif
    bool refused = false;
    for (const auto& [il, e] : target) {
        if (map_quit_.load(std::memory_order_relaxed)) return;
        bool ok = true;
        size_t n = 0;
        expert_bytes(layers_[(size_t) il], e, e + 1, [&](const uint8_t* p, size_t b) {
            ok = ok && lock_pages(p, b, true);
            n += b;
        });
        if (!ok) {
            refused = true;
            break;
        }
        locked_[(size_t) il * n_expert_ + e] = 1;
        got += n;
    }
    const double gib = 1.0 / (1ull << 30);
    if (!refused) {
        std::fprintf(stderr, "strata-poly: %.1f GiB of experts outside VRAM locked in RAM (--lock-experts)\n",
                     want * gib);
    } else {
#ifdef _WIN32
        const unsigned long err = GetLastError();
        const std::string why = "VirtualLock refused the rest (error " + std::to_string(err) + ")";
#else
        const std::string kib = memlock_kib();
        const std::string why = kib.empty() ? std::string("mlock refused the rest")
                                            : "mlock refused the rest: `ulimit -l` is " + kib +
                                                  " (KiB); raise it before strata-poly starts, with `ulimit -l "
                                                  "unlimited` where `ulimit -Hl` allows it, else a memlock line in "
                                                  "/etc/security/limits.conf";
#endif
        std::fprintf(stderr, "strata-poly: --lock-experts locked %.1f of the %.1f GiB of experts outside VRAM; %s, "
                             "so the rest stays in the file cache\n", got * gib, want * gib, why.c_str());
    }
    locks_ready_.store(true, std::memory_order_release);
}

// Options::lock_experts, between requests: the experts the cache took since are unlocked, then the ones it gave
// up are locked, until the system refuses one.  The split changes while an answer is written (follow()) and when
// the cache is cut or sized again; this keeps the locked ones the CPU's without a lock at each of those.  Nothing
// before lock_outside() is done.
void Engine::relock() {
    if (!opt_.lock_experts || bounded_pinned_ || !locks_ready_.load(std::memory_order_acquire)) return;
    for (int pass = 0; pass < 2; ++pass)
        for (size_t il = 0; il < layers_.size(); ++il) {
            const Layer& L = layers_[il];
            if (!L.moe) continue;
            for (int e = 0; e < n_expert_; ++e) {
                uint8_t& k = locked_[il * (size_t) n_expert_ + e];
                const bool outside = !L.slot[(size_t) e] && !has_cold_lut((int) il, e);
                if (pass == 0 && k && !outside) {
                    expert_bytes(L, e, e + 1, [](const uint8_t* p, size_t n) { lock_pages(p, n, false); });
                    k = 0;
                } else if (pass == 1 && !k && outside) {
                    bool ok = true;
                    expert_bytes(L, e, e + 1, [&](const uint8_t* p, size_t n) { ok = ok && lock_pages(p, n, true); });
                    if (!ok) return;
                    k = 1;
                }
            }
        }
}

size_t Engine::cached_file_bytes() const {
    size_t n = 0;
    for (const Layer& L : layers_)
        if (L.moe)
            expert_runs(L, n_expert_, [&](int e) { return L.slot[(size_t) e] != nullptr; },
                        [&](const uint8_t*, size_t b) { n += b; });
    return n + (next_ ? next_->cached_file_bytes() : 0);
}

size_t Engine::host_ram_available() const { return ram_available(); }

size_t Engine::pending_cold_expert_ram_bytes() const {
    size_t pending = 0;
    if (!all_cached() && mirror_of_.empty()) {
        if (pool_ && !opt_.lock_experts) pending = saturating_add_sz(pending, pool_bytes_);
        if (!bounded_pinned_) {
            for (size_t il = 0; il < layers_.size(); ++il) {
                const Layer& L = layers_[il];
                if (!L.moe) continue;
                const uint8_t* k = kept_.empty() ? nullptr : kept_.data() + il * (size_t) n_expert_;
                for (int e = 0; e < n_expert_; ++e) {
                    if (L.slot[(size_t) e] || has_cold_lut((int) il, e)) continue;
                    if (opt_.ram_experts_mib < 0 || (k && k[e])) {
                        pending = saturating_add_sz(pending, L.gu2() + L.d_bytes);
                    }
                }
            }
        }
    }
    return next_ ? saturating_add_sz(pending, next_->pending_cold_expert_ram_bytes()) : pending;
}

// The bytes of the experts outside VRAM that take pct% of their uses in the profile (prior_), the most used first;
// all of them where there is no profile.
size_t Engine::covering(int pct) const {
    std::vector<std::pair<int64_t, size_t>> outs;   // uses, bytes
    int64_t all = 0;
    for (size_t il = 0; il < layers_.size(); ++il) {
        const Layer& L = layers_[il];
        if (!L.moe) continue;
        for (int e = 0; e < n_expert_; ++e) {
            if (L.slot[(size_t) e]) continue;
            const int64_t u = prior_.empty() ? 0 : prior_[il * (size_t) n_expert_ + (size_t) e];
            size_t b = 0;
            expert_bytes(L, e, e + 1, [&](const uint8_t*, size_t n) { b += n; });
            outs.push_back({u, b});
            all += u;
        }
    }
    if (all <= 0) return outside_bytes_;
    std::sort(outs.begin(), outs.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    size_t bytes = 0;
    int64_t got = 0;
    for (const auto& [u, b] : outs) {
        if (got * 100 >= all * pct) break;
        got += u;
        bytes += b;
    }
    return bytes;
}

void Engine::trim() {
    relock();   // first: under Linux the pages dropped below must not be locked
    mark_buffers();   // between requests: the next read's checkpoints all go through pinned memory
    struct Held {
        float recent;
        int64_t used;
        int il, e;
    };
    std::vector<Held> held;
    const bool answered = std::any_of(use_.begin(), use_.end(), [](int64_t u) { return u > 0; });
    for (int il = 0; il < (int) layers_.size() && (answered || opt_.ram_experts_mib >= 0); ++il)
        if (layers_[(size_t) il].moe)
            for (int e = 0; e < n_expert_; ++e)
                if (layers_[(size_t) il].slot[(size_t) e]) {
                    const size_t i = (size_t) il * n_expert_ + e;
                    held.push_back({recent_.empty() ? 0.f : recent_[i], (prior_.empty() ? 0 : prior_[i]) + use_[i],
                                    il, e});
                }
    const size_t n = (pool_ || opt_.ram_experts_mib >= 0) ? held.size() : held.size() / 2;
    std::partial_sort(held.begin(), held.begin() + (ptrdiff_t) n, held.end(), [](const Held& a, const Held& b) {
        return a.recent != b.recent ? a.recent > b.recent : a.used > b.used;
    });
    for (size_t i = 0; i < n; ++i) expert_bytes(layers_[(size_t) held[i].il], held[i].e, held[i].e + 1, drop_pages);
    if (!kept_.empty()) trim_mapped_experts(false, 0);
    free_h_res();
#if !defined(STRATA_GPU_METAL)
    if (h_bell_ && n_swap_ == 0 && d_use_) {   // the doorbell's picks into the profile, which follow() does with swaps
        const size_t count = layers_.size() * (size_t) n_expert_;
        h_use_.resize(count);
        ck(cudaMemcpyAsync(h_use_.data(), d_use_, count * sizeof(int32_t), cudaMemcpyDeviceToHost, cs(st_)),
           "expert uses");
        ck(cudaMemsetAsync(d_use_, 0, count * sizeof(int32_t), cs(st_)), "expert uses");
        sync_st("expert uses");
        for (size_t i = 0; i < count; ++i) use_[i] += h_use_[i];
    }
#endif
    if (pool_ && !answered) pool_fill();
    if (pool_) {
        std::fill(prompt_use_.begin(), prompt_use_.end(), 0.f);
        prompt_rows_ = 0;
    }
    if (lock_thread_.joinable()) {   // between requests: lock_loop()'s turn
        {
            std::lock_guard<std::mutex> l(lock_m_);
            lock_idle_.store(true, std::memory_order_relaxed);
        }
        lock_cv_.notify_one();
    }
    if (next_) next_->trim();
    else drop_images();   // once, by the last card's engine
}

// Drop whole mapped pages in contiguous expert runs. During pressure, stop as soon as the OS
// reports enough available RAM. A later poll can trim pages that have since been faulted back in.
void Engine::trim_mapped_experts(bool hot, uint64_t target_free) {
    const bool locks_ready = locks_ready_.load(std::memory_order_acquire);
    for (size_t il = 0; il < layers_.size(); ++il) {
        const Layer& L = layers_[il];
        if (!L.moe) continue;
        if (target_free) {
            const size_t available = ram_available();
            if (!available || available >= target_free) break;
        }
        expert_runs(L, n_expert_, [&](int e) {
            const size_t x = il * (size_t) n_expert_ + (size_t) e;
            return !L.slot[(size_t) e] && (kept_[x] != 0) == hot &&
                   (!locks_ready || locked_.empty() || !locked_[x]);
        }, drop_pages);
    }
}

void Engine::trim_soft_budget(uint64_t target_free) {
    const size_t available = ram_available();
    if (!available || available >= target_free || kept_.empty()) return;
    std::lock_guard<std::mutex> l(swap_m_);
    trim_mapped_experts(false, target_free);
    if (host_min_free_bytes_) trim_mapped_experts(true, host_min_free_bytes_);
}

void Engine::set_host_min_free_bytes(uint64_t bytes) {
    host_min_free_bytes_ = bytes;
    if (next_) next_->set_host_min_free_bytes(bytes);
}

void Engine::note_host_ram_ok() {
    host_pages_dropped_ = false;
    host_dropped_.clear();
    if (next_) next_->note_host_ram_ok();
}

size_t Engine::shrink_host_ram(size_t target_bytes) {
    if (target_bytes == 0) return 0;
    size_t freed = 0;
    drop_next_gather();
    if (!in_read_) {
        OnCard here(device_, split_);
        for (uint8_t* p : h_marks_) {
            freed += h_mark_bytes_;
            hfree(p);
        }
        h_marks_.clear();
        marks_wanted_ = 0;
        if (h_res_buf_.ptr) {
            freed += h_res_buf_.bytes;
            free_h_res();
        }
        if (next_pin_[0] || next_pin_[1]) {
            for (int k = 0; k < 2; ++k) {
                if (next_ev_[k] && cudaEventSynchronize((cudaEvent_t) next_ev_[k]) != cudaSuccess) cudaGetLastError();
                if (next_pin_[k]) freed += next_pin_bytes_;
            }
            free_next_pin();
        }
    }
    const size_t ne = (size_t) n_expert_;
    const bool locks_ready = locks_ready_.load(std::memory_order_acquire);
    const auto hotness = [&](size_t x) {
        return (x < recent_.size() ? recent_[x] : 0.f) + 0.001f * (x < use_.size() ? float(use_[x]) : 0.f);
    };
    struct DropCand {
        float score;
        size_t il;
        int e;
    };
    const auto cold_first = [](const DropCand& a, const DropCand& b) {
        if (a.score != b.score) return a.score < b.score;
        if (a.il != b.il) return a.il < b.il;
        return a.e < b.e;
    };
    if (freed < target_bytes) {
        if (soft_mmap_) {
            trim_soft_budget(host_min_free_bytes_);
        } else if (!kept_.empty()) {
            std::lock_guard<std::mutex> l(swap_m_);
            if (target_bytes == SIZE_MAX) {
                for (size_t il = 0; il < layers_.size(); ++il) {
                    const Layer& L = layers_[il];
                    if (!L.moe) continue;
                    for (int e = 0; e < n_expert_; ++e) {
                        const size_t x = il * ne + (size_t) e;
                        if (L.slot[(size_t) e] || !kept_[x]) continue;
                        if (locks_ready && !locked_.empty() && locked_[x]) continue;
                        if (has_cold_lut((int) il, e)) continue;
                        // Emergency shrink re-drops already-dropped experts too
                        // (their pages may have been re-faulted by readahead),
                        // but only counts bytes not already counted as dropped:
                        // drop_pages is idempotent, the freed tally must not
                        // double-count (mirrors the kept_-empty branch below).
                        const bool counted = pool_ || x >= host_dropped_.size() || !host_dropped_[x];
                        expert_bytes(L, e, e + 1, [&](const uint8_t* p, size_t n) {
                            drop_pages(p, n);
                            if (counted) freed += n;
                        });
                        if (pool_) kept_[x] = 0;
                        else if (x < host_dropped_.size()) host_dropped_[x] = 1;
                    }
                }
            } else {
                const size_t total = layers_.size() * ne;
                if (!pool_ && host_dropped_.size() != total) host_dropped_.assign(total, 0);
                std::vector<DropCand> cands;
                for (size_t il = 0; il < layers_.size(); ++il) {
                    const Layer& L = layers_[il];
                    if (!L.moe) continue;
                    for (int e = 0; e < n_expert_; ++e) {
                        const size_t x = il * ne + (size_t) e;
                        if (L.slot[(size_t) e] || !kept_[x]) continue;
                        if (!pool_ && x < host_dropped_.size() && host_dropped_[x]) continue;
                        if (locks_ready && !locked_.empty() && locked_[x]) continue;
                        if (has_cold_lut((int) il, e)) continue;
                        cands.push_back({hotness(x), il, e});
                    }
                }
                std::sort(cands.begin(), cands.end(), cold_first);
                for (const DropCand& c : cands) {
                    if (freed >= target_bytes) break;
                    const Layer& L = layers_[c.il];
                    const size_t x = c.il * ne + (size_t) c.e;
                    expert_bytes(L, c.e, c.e + 1, [&](const uint8_t* p, size_t n) {
                        drop_pages(p, n);
                        freed += n;
                    });
                    if (pool_) kept_[x] = 0;
                    else if (x < host_dropped_.size()) host_dropped_[x] = 1;
                }
            }
        } else if (!bounded_pinned_ && (target_bytes == SIZE_MAX || !host_pages_dropped_)) {
            if (target_bytes == SIZE_MAX) {
                size_t dropped = 0;
                for (size_t il = 0; il < layers_.size(); ++il) {
                    const Layer& L = layers_[il];
                    if (!L.moe) continue;
                    for (int e = 0; e < n_expert_; ++e) {
                        const size_t x = il * ne + (size_t) e;
                        if (L.slot[(size_t) e]) continue;
                        if (locks_ready && !locked_.empty() && locked_[x]) continue;
                        if (has_cold_lut((int) il, e)) continue;
                        // As in the kept_ emergency branch: re-drop covers
                        // re-faulted pages, but already-counted bytes are not
                        // counted again.
                        const bool counted = x >= host_dropped_.size() || !host_dropped_[x];
                        expert_bytes(L, e, e + 1, [&](const uint8_t* p, size_t n) {
                            drop_pages(p, n);
                            if (counted) dropped += n;
                        });
                        if (x < host_dropped_.size()) host_dropped_[x] = 1;
                    }
                }
                if (dropped > 0) {
                    host_pages_dropped_ = true;
                    freed += dropped;
                }
            } else {
                const size_t total = layers_.size() * ne;
                if (host_dropped_.size() != total) host_dropped_.assign(total, 0);
                std::vector<DropCand> cands;
                for (size_t il = 0; il < layers_.size(); ++il) {
                    const Layer& L = layers_[il];
                    if (!L.moe) continue;
                    for (int e = 0; e < n_expert_; ++e) {
                        const size_t x = il * ne + (size_t) e;
                        if (L.slot[(size_t) e] || host_dropped_[x]) continue;
                        if (locks_ready && !locked_.empty() && locked_[x]) continue;
                        if (has_cold_lut((int) il, e)) continue;
                        cands.push_back({hotness(x), il, e});
                    }
                }
                std::sort(cands.begin(), cands.end(), cold_first);
                size_t dropped_cnt = 0;
                for (const DropCand& c : cands) {
                    if (freed >= target_bytes) break;
                    const Layer& L = layers_[c.il];
                    const size_t x = c.il * ne + (size_t) c.e;
                    expert_bytes(L, c.e, c.e + 1, [&](const uint8_t* p, size_t n) {
                        drop_pages(p, n);
                        freed += n;
                    });
                    host_dropped_[x] = 1;
                    ++dropped_cnt;
                }
                if (!cands.empty() && dropped_cnt == cands.size()) {
                    host_pages_dropped_ = true;
                }
            }
        }
    }
    if (next_) {
        const size_t rem = target_bytes == SIZE_MAX ? SIZE_MAX : (freed < target_bytes ? target_bytes - freed : 0);
        freed += next_->shrink_host_ram(rem);
    } else if (freed < target_bytes || target_bytes == SIZE_MAX) {
        drop_images();
    }
    return freed;
}

// n bytes of the mapped files from src into dst, read through the file cache instead of the mapping, so that the
// pages stay out of this process's working set; false when src is in none of the files or the read fails.  A
// thread keeps a handle to each file.  For the experts the RAM budget leaves out (Options::ram_experts_mib), which
// a prompt batch copies to the card: through the mapping they came back into the working set a fault at a time.
bool Engine::read_file(uint8_t* dst, const uint8_t* src, size_t n, bool copy) const {
    const FileView* v = nullptr;
    for (const FileView& f : views_)
        if (src >= f.base && src + n <= f.base + f.bytes) v = &f;
    if (!v) return false;
    const uint64_t off = (uint64_t) (src - v->base);
#ifdef _WIN32
    // Single-span worker reads (stage_rest / pool_threads) target files already memory-mapped by Shards (views_):
    // keep these on a zero-allocation thread-local HANDLE + synchronous ReadFile rather than spawning per-worker
    // FILE_FLAG_NO_BUFFERING IOCP pools against an active MapViewOfFile (which NTFS serializes via Cc/Mm).
    // Bulk cache-less / depth-32 IOCP batching runs in build_mirror(), pool_fill(), and pool_reseed().
    struct Handles {
        std::map<std::string, HANDLE> h;
        ~Handles() {
            for (auto& [path, fh] : h) CloseHandle(fh);
        }
    };
    thread_local Handles mine;
    HANDLE& fh = mine.h[v->path];
    if (!fh) fh = CreateFileA(v->path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
    if (fh == INVALID_HANDLE_VALUE) return false;
    for (size_t done = 0; done < n;) {
        OVERLAPPED o{};
        o.Offset = (DWORD) (off + done);
        o.OffsetHigh = (DWORD) ((off + done) >> 32);
        DWORD got = 0;
        const DWORD want = (DWORD) std::min<size_t>(n - done, size_t(1) << 30);
        if (!ReadFile(fh, dst + done, want, &got, &o) || got == 0) return false;
        done += got;
    }
#else
    struct Fds {
        std::map<std::string, int> fd;
        ~Fds() {
            for (auto& [path, f] : fd)
                if (f >= 0) ::close(f);
        }
    };
    thread_local Fds mine;
    // Under a RAM budget (pool_) inside a cgroup's limit, the experts it leaves out are read past the file cache: the
    // cgroup is charged for those pages too, so they took the budget's RAM a second time, and the system made room for
    // them by dropping the pages of the ones it keeps.  With no such limit the cache is the machine's free RAM, not
    // this process's: the pages it has room for stay there, and a miss found there is no disk read.
    //
    // `copy`: the pinned copy of the experts outside VRAM (build_mirror(), lock_loop()), read past the file cache under
    // a cgroup's limit too.  Through it, the copy's pages were charged twice while it was made: on an RTX 5090 pod held
    // to 90 GiB, DeepSeek V4 Flash's 56.8 GiB copy took the container to its limit and the pod ended the engine with
    // SIGKILL at each of four starts (no OOM kill counted), where with no copy it started.
    if ((pool_ || copy) && pool_uncached_) {
        thread_local Fds raw;
        auto it = raw.fd.find(v->path);
        if (it == raw.fd.end()) it = raw.fd.emplace(v->path, open_uncached(v->path.c_str())).first;
        if (it->second >= 0 && read_uncached(it->second, dst, off, n)) return true;
    }
    auto it = mine.fd.find(v->path);
    if (it == mine.fd.end()) it = mine.fd.emplace(v->path, ::open(v->path.c_str(), O_RDONLY | O_CLOEXEC)).first;
    if (it->second < 0) return false;
    for (size_t done = 0; done < n;) {
        const ssize_t got = ::pread(it->second, dst + done, n - done, (off_t) (off + done));
        if (got <= 0) return false;
        done += (size_t) got;
    }
#endif
    return true;
}

const Stats& Engine::stats() const {
    all_stats_ = stats_;   // the tokens are counted once
    all_stats_.htod_bytes += swap_htod_bytes_.load(std::memory_order_relaxed);
    all_stats_.htod_count += swap_htod_count_.load(std::memory_order_relaxed);
    for (const Engine* e = next_.get(); e; e = e->next_.get()) {
        const Stats& s = e->stats_;
        all_stats_.gpu_experts += s.gpu_experts;
        all_stats_.cpu_experts += s.cpu_experts;
        all_stats_.batch_cached += s.batch_cached;
        all_stats_.batch_staged += s.batch_staged;
        all_stats_.swapped_experts += s.swapped_experts;
        all_stats_.tail_experts += s.tail_experts;
        all_stats_.deferred_experts += s.deferred_experts;
        all_stats_.ahead_sent += s.ahead_sent;
        all_stats_.ahead_used += s.ahead_used;
        all_stats_.tmac_cpu_experts += s.tmac_cpu_experts;
        all_stats_.htod_bytes += s.htod_bytes + e->swap_htod_bytes_.load(std::memory_order_relaxed);
        all_stats_.htod_count += s.htod_count + e->swap_htod_count_.load(std::memory_order_relaxed);
        all_stats_.cpu_ms += s.cpu_ms;
        all_stats_.route_wait_ms += s.route_wait_ms;
        all_stats_.stage_wait_ms += s.stage_wait_ms;
    }
    return all_stats_;
}

void Engine::embed(int32_t token, float* dst) const {
    const uint8_t* row = tok_embd_ + (size_t) token * tok_row_;
    if (tok_type_ == kTypeF32) std::memcpy(dst, row, (size_t) n_embd_ * sizeof(float));
    else type_to_floats(tok_type_, row, dst, n_embd_);
}

void Engine::images(const Image* im, int n) {
    for (int i = 0; i < n; ++i) {
        const Image& a = im[i];
        if (a.n < 1 || a.nx < 1 || a.n % a.nx != 0 || !a.rows || a.at < (i ? im[i - 1].at + im[i - 1].n : 0))
            throw std::logic_error("images: a picture's rows are not a grid, or the pictures are out of order");
    }
    images_.assign(im, im + n);
    ++images_set_;
    if (next_) next_->images(im, n);   // positions and masks depend on where the pictures are
}

const Image* Engine::image_at(int64_t row) const {
    for (const Image& im : images_)
        if (row >= im.at && row < im.at + im.n) return &im;
    return nullptr;
}

// What the model reads at a row of the sequence: a picture's row there, else the token's embedding.  True for a
// picture's row, which goes in as the encoder made it (llama.cpp scales token embeddings only).
bool Engine::input(int32_t token, int64_t row, float* dst) const {
    if (const Image* im = image_at(row)) {
        std::memcpy(dst, im->rows + (size_t) (row - im->at) * n_embd_, (size_t) n_embd_ * sizeof(float));
        return true;
    }
    if (token < 0 || token >= n_vocab_) throw std::runtime_error("a token id is outside the vocabulary");
    embed(token, dst);
    return false;
}

// What the model reads at rows [pos, pos + n): input()'s, scaled as the model scales token embeddings, and copied to
// every residual stream.  A row is a dequantized row of the embeddings: on one thread a 2,048-token call's rows
// took 5-9 ms of Qwen3.6's, which the card waited out, so the CPU threads take a row each (0.4-0.7 ms).
void Engine::embed_rows(const int32_t* tokens, int64_t pos, int n, float* rows) const {
    for (int t = 0; t < n; ++t)
        if ((tokens[t] < 0 || tokens[t] >= n_vocab_) && !image_at(pos + t))
            throw std::runtime_error("a token id is outside the vocabulary");
    const size_t e_row = (size_t) n_embd_, r_row = (size_t) streams() * e_row;
    const float scale = embed_scale();
    const auto one = [&](int t) {
        float* r = rows + (size_t) t * r_row;
        if (!input(tokens[t], pos + t, r) && scale != 1.f)
            for (size_t i = 0; i < e_row; ++i) r[i] *= scale;
        for (int h = 1; h < streams(); ++h) std::memcpy(r + (size_t) h * e_row, r, e_row * sizeof(float));
    };
    if (n >= 64 && workers_) workers_->run(n, one);
    else
        for (int t = 0; t < n; ++t) one(t);
}

void Engine::dbg(const char* name, int il, const float* dev, int n) {
    if (!opt_.dump) return;
    std::vector<float> h((size_t) n);
    sync_st("dump");
    ck(cudaMemcpy(h.data(), dev, (size_t) n * sizeof(float), cudaMemcpyDeviceToHost), "dump");
    double sum = 0, abs = 0;
    for (float v : h) {
        sum += v;
        abs += std::fabs(v);
    }
    std::fprintf(stderr, "dump pos=%lld blk=%d %-8s n=%d sum=%.6f abs=%.6f first=%.6f %.6f %.6f\n", (long long) pos_,
                 il, name, n, sum, abs, h[0], h[1], h[2]);
}

// y = w x for n tokens.  xq is x already in Q8_1, when the caller has it.  rows_per_x below n_out gives each group
// of rows its own input (see gemv_f32); only the float types take it.
void Engine::lin(const Dev& w, const float* x, float* y, int n, const void* xq, int rows_per_x) {
    lin_raw(w, x, y, n, xq, rows_per_x, false);
    if (w.scale != 1.0f) axpy(y, w.scale, y, n * w.n_out, false, st_);
}

void Engine::lin_half(const Dev& w, const float* x, float* y, int n, const void* x_h, int rows_per_x) {
    lin_raw(w, x, y, n, x_h, rows_per_x, true);
    if (w.scale != 1.0f) axpy(y, w.scale, y, n * w.n_out, false, st_);
}

const void* Engine::prepare_half_x(const float* x, int64_t cols, int n, bool require_mm_rows) const {
#if defined(STRATA_GPU_METAL)
    if (!mmq_ || !mqx_ || n < kStageRows || cols <= 0 || (cols % 4) != 0) return nullptr;
    if ((size_t) n * (size_t) cols * 2 > mqx_bytes_) return nullptr;
    if (require_mm_rows ? !mm_rows_active(cols) : !opt_.metal_optimize) return nullptr;
    to_half(x, mqx_, cols, cols, n, st_);
    return mqx_;
#else
    (void) x, (void) cols, (void) n, (void) require_mm_rows;
    return nullptr;
#endif
}

// Two Q8_0 matrices on one input, a few tokens' worth (Unsloth's files keep attention, the recurrent layers'
// projections and the shared expert in Q8_0): one launch, each output the bits of its own launch, the second
// matrix's rows after the first's (a recurrent layer's 8,192 rows of queries, keys and values and 4,096 of its
// output gate).  A small matrix alone leaves most of the card idle for its launch.
void Engine::lin_pair(const Dev& w1, const Dev& w2, const float* x, float* y1, float* y2, int n, const void* xq) {
#if !defined(STRATA_GPU_METAL)
#if !defined(STRATA_GPU_SYCL)
    const bool any_q8p =
        (w1.type == prefill_q8::kTypeQ8Planes || w2.type == prefill_q8::kTypeQ8Planes);
    if (dense_tc_ && !recording_ && w1.n_in == w2.n_in &&
        (any_q8p ? (n >= 32) : (n >= DenseTc::min_rows())) &&
        dense_tc_->mul_pair(blas_, (int) w1.type, w1.p, w1.scale, w1.n_out,
                            (int) w2.type, w2.p, w2.scale, w2.n_out,
                            w1.n_in, x, y1, y2, n, st_))
        return;
    if (w1.type == prefill_q8::kTypeQ8Planes && w2.type == prefill_q8::kTypeQ8Planes && w1.n_in == w2.n_in) {
        const void* qin = xq;
        if (!qin) {
            kernels::native_quantize_q8_1(x, q8_, w1.n_in * n, 1, st_);
            qin = q8_;
        }
        const prefill_q8::DecodeMat dm[2] = {
            {w1.p, y1, w1.n_out, w1.scale},
            {w2.p, y2, w2.n_out, w2.scale},
        };
        prefill_q8::mmvq_multi(dm, 2, qin, w1.n_in, n, st_);
        return;
    }
#endif
    // F32 or BF16, the few tokens' products of gemv_f32() or gemv_bf16(): a recurrent layer's alpha and beta, a
    // router and the next layer's (moe_router())
    if (w1.type == w2.type && (w1.type == kTypeF32 || w1.type == kTypeBF16) && w1.n_in == w2.n_in && n < kStageRows &&
        w1.scale == 1.0f && w2.scale == 1.0f) {
        gemv_pair(w1.type == kTypeBF16 ? 1 : 0, w1.p, w2.p, x, y1, y2, w1.n_in, w1.n_out, w2.n_out, n, st_);
        return;
    }
    const bool pair = xq && n >= 2 && n <= 8 && w1.type == w2.type && w1.n_in == w2.n_in && w1.scale == 1.0f &&
                      w2.scale == 1.0f && !(mmq_ && n >= kStageRows);
    if (pair && kernels::native_mmvq_pair((int) w1.type, w1.p, w2.p, xq, y1, y2, w1.n_in, w1.n_out, n, st_, w2.n_out))
        return;
#else
    if (n >= kStageRows && w1.n_in == w2.n_in) {
        const bool bf16_pair = (w1.type == kTypeBF16 && w2.type == kTypeBF16);
        if (const void* xh = prepare_half_x(x, w1.n_in, n, !bf16_pair)) {
            lin_half(w1, x, y1, n, xh);
            lin_half(w2, x, y2, n, xh);
            return;
        }
    }
    if (n >= 1 && n <= 8 && w1.type == w2.type && w1.n_in == w2.n_in && w1.scale == 1.0f && w2.scale == 1.0f &&
        w1.type != kTypeF32 && w1.type != kTypeBF16 && !(mmq_ && n >= kStageRows)) {
        const void* qin = xq;
        if (!qin && (w1.n_in % 32) == 0) {
            kernels::native_quantize_q8_1(x, q8_, w1.n_in * n, 1, st_);
            qin = q8_;
        }
        if (qin) {
            kernels::NativeMmvqMany many{};
            many.w[0] = w1.p; many.x_q8_1[0] = qin; many.y[0] = y1; many.n_out[0] = w1.n_out;
            many.w[1] = w2.p; many.x_q8_1[1] = qin; many.y[1] = y2; many.n_out[1] = w2.n_out;
            many.count = 2;
            if (kernels::native_mmvq_many_rows_fits((int) w1.type, many, w1.n_in, n)) {
                kernels::native_mmvq_many_rows((int) w1.type, many, w1.n_in, n, st_);
                return;
            }
        }
    }
#endif
    lin(w1, x, y1, n, xq);
    lin(w2, x, y2, n, xq);
}

ExpertScales Engine::expert_scales(const Layer& L, const int32_t* ids) const {
    ExpertScales s;
    if (L.h_s_gate.empty() && L.h_s_up.empty()) return s;
    s.gate = L.h_s_gate.empty() ? nullptr : fp(L.s_gate);
    s.up = L.h_s_up.empty() ? nullptr : fp(L.s_up);
    s.ids = ids;
    return s;
}

void Engine::lin_raw(const Dev& w, const float* x, float* y, int n, const void* xq, int rows_per_x, bool xq_is_half) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (dense_tc_ && !recording_ && (rows_per_x == 0 || rows_per_x == w.n_out) &&
        dense_tc_->mul(blas_, (int) w.type, w.p, w.n_in, w.n_out, x, y, n, st_))
        return;
    if (w.type == prefill_q8::kTypeQ8Planes) {
        const void* qin = xq_is_half ? nullptr : xq;
        if (!qin) {
            kernels::native_quantize_q8_1(x, q8_, w.n_in * n, 1, st_);
            qin = q8_;
        }
        prefill_q8::mmvq(w.p, qin, y, w.n_in, w.n_out, n, st_, 1.0f);
        return;
    }
    if (w.type == hc_fp8::kTypeHcFp8) {
        hc_fp8::gemm(w.p, x, q8_, y, w.n_in, w.n_out, n, st_);
        return;
    }
#endif
    if (w.type == kTypeF32 || w.type == kTypeBF16) {
        const int per = rows_per_x ? rows_per_x : w.n_out;
        const size_t count = (size_t) w.n_in * w.n_out;
        // A prompt batch: one matrix product.  The kernel below has a block for every output of every token,
        // and GLM 5.3 Flash's per-head projections are 32,768 outputs a token.
#if defined(STRATA_GPU_METAL)
        if (n >= kStageRows && w.type == kTypeBF16 &&
            gemm_bf16((const uint16_t*) w.p, x, xq_is_half ? xq : nullptr, mqx_, mqx_bytes_, y, w.n_in, w.n_out, per, n,
                      st_))
            return;
#endif
        if (n >= kStageRows && (w.type == kTypeF32 || (wf_ && count <= bf16_max_))) {
            const float* wf = fp(w);
            if (w.type == kTypeBF16) {
                bf16_to_f32((const uint16_t*) w.p, wf_, count, st_);
                wf = wf_;
            }
            return gemm_f32(blas_, wf, x, y, w.n_in, w.n_out, per, n);
        }
        if (w.type == kTypeF32) return gemv_f32(fp(w), x, y, w.n_in, w.n_out, per, n, st_);
        return gemv_bf16((const uint16_t*) w.p, x, y, w.n_in, w.n_out, per, n, st_);
    }
    // a prompt batch: llama.cpp's matrix-matrix kernels read the weights once for all the tokens
    if (mmq_ && n >= kStageRows && Mmq::fits((int) w.type, w.n_out, w.n_in)) {
        if (prompt_lent_ || work_lent_)
            throw std::logic_error("a prompt's product with its buffers lent to the expert cache");
        // A row too large for the halves its blocks keep their sums in goes in divided by a power of two, and x is
        // left as it was for whatever reads it next (both exact): its product comes out divided by the same.
        const bool guard = half_sum_guard_ && Mmq::half_sums((int) w.type);
        if (!guard && xq_is_half && xq && mm_rows_active(w.n_in)) {
            mmq_->mul(w.p, (int) w.type, w.n_out, w.n_in, 0, 1, xq, nullptr, nullptr, n, n, y, w.n_out, st_);
            return;
        }
        float* xs = const_cast<float*>(x);
        if (guard) guard_half_sums(xs, w.n_in, w.n_in, n, hf_, st_);
        Mmq::quantize(x, nullptr, mqx_, (int) w.type, w.n_in, w.n_in, n, st_);
        if (guard) scale_rows(xs, w.n_in, w.n_in, n, nullptr, hf_, false, st_);
        mmq_->mul(w.p, (int) w.type, w.n_out, w.n_in, 0, 1, mqx_, nullptr, nullptr, n, n, y, w.n_out, st_);
        if (guard) scale_rows(y, w.n_out, w.n_out, n, nullptr, hf_, false, st_);
        return;
    }
    if (!xq) {
        // the tokens' blocks are back to back, so they quantize as one long vector
        kernels::native_quantize_q8_1(x, q8_, w.n_in * n, 1, st_);
        xq = q8_;
    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (wide_mmvq::enabled() && wide_mmvq::run((int) w.type, w.p, xq, y, w.n_in, w.n_out, n, st_))
        return;
#endif
    // a launch takes up to 8 tokens, and each comes out as it would alone
    const size_t token = kernels::native_q8_1_bytes(w.n_in);
    for (int at = 0; at < n; at += 8)
        kernels::native_mmvq((int) w.type, w.p, (const uint8_t*) xq + (size_t) at * token,
                             y + (size_t) at * w.n_out, w.n_in, w.n_out, std::min(8, n - at), st_);
}

void Engine::router_scores(const Layer& L, int n) { lin(L.gate_inp, xn_, rl_, n, xq_); }

bool Engine::batched(const Layer& L, int n) const { return mmq_ && L.mmq && n >= kStageRows; }

// The routed experts' rows a call routed on the card can have: window()'s with guesses, and step()'s, every
// sequence's token and its guess.  Sized for kSumRows only, a step of more than four sequences was routed on the
// host and waited for the card at every layer.
int Engine::card_rows() const {
    const int step_rows = (opt_.batch_mtp ? 2 : 1) * (opt_.batch + 1);
    const int bell_rows = std::max(opt_.window, std::min(step_rows, kBellMaxRows));
    const int bell_rr = (bell_multi_ && bells()) ? std::min(bell_rows * n_used_, bell_cap_jobs_) : 0;
    return std::max({kSumRows, (block_guess_ ? opt_.window : 1) * n_used_, step_rows * n_used_, bell_rr});
}

// The router's scores, and the copies of them and of the experts' input to the host.
void Engine::moe_router(const Layer& L, int n) {
    const size_t ne = (size_t) n_expert_;
    int j = (int) (&L - layers_.data()) + 1;   // the next MoE layer, whose router on this layer's input guesses ahead
    while (j < n_layer_ && !layers_[(size_t) j].moe) ++j;
    size_t part = 0;
    for (size_t q = 0; q < 8; ++q)
        if (ev_ == ev_row_[q]) part = q;
    const bool ahead =
        prefetch_k_ > 0 && !whole_rec_ && !bell_ && !block_pass_ && !shared_ahead_ && n <= 16 && j < n_layer_;
#if !defined(STRATA_GPU_METAL)
    // vram_ahead(): both routers in one launch where the router reads xn_, and the guesses' scores go to the host in
    // the router's copy, a kernel's as the router's own: a copy engine's copy on st_ waits for the launches around it
    if (ahead && ahead_slots_ > 0) {
        float* d = ahead_dev_ + part * 16 * ne;
        if (plain_router()) {
            lin_pair(L.gate_inp, layers_[(size_t) j].gate_inp, xn_, rl_, d, n, xq_);
        } else {
            router_scores(L, n);
            lin(layers_[(size_t) j].gate_inp, xn_, d, n, xq_);
        }
        copy3(rl_, h_rl_, n * n_expert_, xn_, h_x_, n * n_embd_, d, h_ahead_ + part * 16 * ne, n * n_expert_, st_);
        return;
    }
#endif
    router_scores(L, n);
    if (!ahead && !router_rows_to_host(n)) return;
    copy2(rl_, h_rl_, n * n_expert_, xn_, h_x_, n * n_embd_, st_);
    if (!ahead) return;
    float* d = ahead_dev_ + part * 16 * ne;   // pool_ahead()
    lin(layers_[(size_t) j].gate_inp, xn_, d, n, xq_);
    ck(cudaMemcpyAsync(h_ahead_ + part * 16 * ne, d, (size_t) n * ne * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
       "read ahead");
}

// Layer j's likeliest prefetch_k_ experts of each of n tokens, as moe_router() guessed them before ev_: those the CPU
// would read from the files get a slot now, and pool_threads_ read them while this layer is computed, every token's
// best guess first, then every token's second, and so on.  A slot read ahead is held through the calls up to its
// layer's (a window's halves are a call each): held for the next call alone, it could go to the other half's misses
// before its own half came to it.  It is on trial: one its layer does not use goes when the clock comes to it.
void Engine::pool_ahead(int j, int n, size_t part, int k) {
    const Layer& L = layers_[(size_t) j];
    const size_t ne = (size_t) n_expert_;
    k = std::min(k, 16);
    n = std::min(n, 16);
    int32_t top[16][16];
    int m[16];
    for (int r = 0; r < n; ++r) {
        // the k best in one pass: a sort of all of them was a fifth of a millisecond a token on the laptop
        const float* g = h_ahead_ + part * 16 * ne + (size_t) r * ne;
        int32_t* t = top[r];
        float best[16];
        m[r] = 0;
        for (int e = 0; e < (int) ne; ++e) {
            const float s = g[e];
            if (m[r] == k && s <= best[k - 1]) continue;
            int at = m[r] < k ? m[r]++ : k - 1;
            for (; at > 0 && best[at - 1] < s; --at) best[at] = best[at - 1], t[at] = t[at - 1];
            best[at] = s;
            t[at] = e;
        }
    }
    int queued = 0;
    for (int q = 0; q < k; ++q)
        for (int r = 0; r < n; ++r) {
            if (q >= m[r]) continue;
            const size_t e = (size_t) top[r][q], x = (size_t) j * ne + e;
            if (L.slot[e] || (!kept_.empty() && kept_[x]) || has_cold_lut(j, (int) e) || pool_of_[x] >= 0) continue;
            const size_t v = pool_victim(j);
            if (v == SIZE_MAX) return;   // no slot to spare; what was queued is still read
            if (pool_who_[v] >= 0) pool_of_[(size_t) pool_who_[v]] = -1;
            pool_who_[v] = (int64_t) x;
            pool_of_[x] = (int32_t) v;
            pool_tick_[v] = pool_now_ + 4;
            pool_queue(L, e, (int32_t) v);
            if (++queued == k) return;   // one layer budget across all rows; pool_of_ deduplicates
        }
}

// Layer j's likeliest experts that the card lacks, kAheadGuesses of each of n tokens, every token's best guess
// first, up from the mirror into the next group of the staging buffer's slots while the CPU computes this layer's
// experts (moe()'s launch).  The group's last reader is done before they land (its `read`).  A guess another group
// already has for j is not sent twice.
//
// The guesses are the next layer's router on this layer's input (moe_router()).  Qwen3.6 UD-Q3_K_M on lab-pro6000
// GPU2 held to 6 GB (--vram-pool): of the experts a call uploaded, 1.05 to 1.1 uses each with 4 guesses a token;
// with 6 the card took 84% of the experts in place of 81%, but more uploads were late and the answer slower; with
// 8 a third of them went unused.
void Engine::vram_ahead(int j, int n, size_t part) {
    // up_ copies in order: guesses put behind uploads it has not finished land after their layer has run, and a
    // call's own miss (moe()) waits behind them with the card.  A bus that keeps up is done before the next layer.
    // Qwen3.6 UD-Q4_K_M on a 4090 D held to 11 GiB, PCIe 4.0 x8: the first answer after a load wrote 102-109
    // tokens/s with them queued, 173-185 without; UD-Q3_K_M on the PRO 6000, PCIe 5.0 x16: 300-358 and 334-347.
    if (up_busy()) return;
    const Layer& L = layers_[(size_t) j];
    const size_t ne = (size_t) n_expert_;
    constexpr int k = kAheadGuesses;
    n = std::min(n, 16);
    const int me = ahead_turn_;
    Ahead& g = ahead_[me];
    g.il = -1;
    g.n = 0;
    int32_t top[16][k];
    int m[16];
    for (int r = 0; r < n; ++r) {   // the k best in one pass, as pool_ahead()
        const float* s = h_ahead_ + part * 16 * ne + (size_t) r * ne;
        int32_t* t = top[r];
        float best[k];
        m[r] = 0;
        for (int e = 0; e < (int) ne; ++e) {
            if (m[r] == k && s[e] <= best[k - 1]) continue;
            int at = m[r] < k ? m[r]++ : k - 1;
            for (; at > 0 && best[at - 1] < s[e]; --at) best[at] = best[at - 1], t[at] = t[at - 1];
            best[at] = s[e];
            t[at] = e;
        }
    }
    const auto sent = [&](int32_t e) {
        for (int h = 0; h < kAheadGroups; ++h) {
            const Ahead& o = ahead_[h];
            if (o.il == j && std::find(o.e, o.e + o.n, e) != o.e + o.n) return true;
        }
        return false;
    };
    for (int q = 0; q < k && g.n < ahead_slots_; ++q)
        for (int r = 0; r < n && g.n < ahead_slots_; ++r) {
            if (q >= m[r]) continue;
            const int32_t e = top[r][q];
            if (L.slot[(size_t) e] || !mirror(j, e) || std::find(g.e, g.e + g.n, e) != g.e + g.n || sent(e)) continue;
            g.e[g.n++] = e;
        }
    if (g.n == 0) return;
    ahead_turn_ = (ahead_turn_ + 1) % kAheadGroups;
    staged_il_ = -1;   // the staging buffer holds other experts now
    ring_il_ = -1;
    drop_ring_next();
    if (ev_free_) ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) ev_free_, 0), "upload ahead");
    ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) g.read, 0), "upload ahead");
    uint8_t* at = stage_ + (size_t) me * ahead_slots_ * ahead_stride_;
    for (int i = 0; i < g.n; ++i, at += ahead_stride_) {
        ck(cudaMemcpyAsync(at, mirror(j, g.e[i]), L.gu2() + L.d_bytes, cudaMemcpyHostToDevice, cs(up_)), "upload ahead");
        ck(cudaEventRecord((cudaEvent_t) g.arrived[i], cs(up_)), "upload ahead");   // usable on its own
    }
    ck(cudaEventRecord((cudaEvent_t) g.up, cs(up_)), "upload ahead");
    up_last_ = g.up;
    g.here = 0;
    g.il = j;
    stats_.ahead_sent += g.n;
    stats_.htod_bytes += (int64_t) g.n * (int64_t) (L.gu2() + L.d_bytes);
    stats_.htod_count += g.n;
}

bool Engine::up_busy() const {
    return loan_ret_.active() || (up_last_ && cudaEventQuery((cudaEvent_t) up_last_) == cudaErrorNotReady);
}

// Expert e of layer il in a group vram_ahead() uploaded, once it has arrived, or null.  `read` gets the group's bit:
// moe() marks the group's last reader after its launches.
const uint8_t* Engine::ahead_of(int il, int e, unsigned& read) {
    for (int h = 0; h < kAheadGroups; ++h) {
        Ahead& g = ahead_[h];
        if (g.il != il) continue;
        const int32_t* p = std::find(g.e, g.e + g.n, e);
        if (p == g.e + g.n) continue;
        const int i = (int) (p - g.e);
        if (!(g.here >> i & 1u)) {
            const cudaError_t q = cudaEventQuery((cudaEvent_t) g.arrived[i]);
            if (q == cudaErrorNotReady) return nullptr;
            ck(q, "upload ahead");
            g.here |= 1u << i;
        }
        read |= 1u << h;
        return stage_ + ((size_t) h * ahead_slots_ + (size_t) (p - g.e)) * ahead_stride_;
    }
    return nullptr;
}

int Engine::first_moe_layer() const {
    int il = 0;
    while (il < n_layer_ && !layers_[(size_t) il].moe) ++il;
    return il;
}

// The CPU's experts this process keeps in its working set, by (layer, expert): the most used lately, then by the
// profile's and this run's counts, as many as Options::ram_experts_mib holds past pool_; every one without a budget.
// The card's are none of them.
std::vector<uint8_t> Engine::ram_keep(const std::vector<float>* lately) const {
    const size_t ne = (size_t) n_expert_;
    std::vector<uint8_t> keep(layers_.size() * ne, 1);
    if (opt_.ram_experts_mib < 0) return keep;
    std::fill(keep.begin(), keep.end(), 0);
    struct Cand {
        float recent;
        int64_t used;
        size_t i;
    };
    std::vector<Cand> cands;
    for (size_t il = 0; il < layers_.size(); ++il) {
        if (!layers_[il].moe) continue;
        for (size_t e = 0; e < ne; ++e) {
            const size_t i = il * ne + e;
            if (layers_[il].slot[e]) continue;
            cands.push_back({lately ? (*lately)[i] : recent_.empty() ? 0.f : recent_[i],
                             (prior_.empty() ? 0 : prior_[i]) + use_[i], i});
        }
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        return a.recent != b.recent ? a.recent > b.recent : a.used > b.used;
    });
    size_t room = (size_t) opt_.ram_experts_mib << 20;
    room -= std::min(room, pool_bytes_);
    for (const Cand& c : cands) {
        size_t bytes = 0;
        expert_bytes(layers_[c.i / ne], 0, 1, [&](const uint8_t*, size_t n) { bytes += n; });
        if (bytes > room) break;
        room -= bytes;
        keep[c.i] = 1;
    }
    return keep;
}

// After a long prompt (with pool_reseed()): kept_ by the prompt's own uses, then the counts.  The pages of the
// experts that leave it go, and those that come in are read into the working set, by the read threads.
void Engine::rekeep() {
    if (bounded_pinned_ || opt_.lock_experts || (opt_.ram_experts_mib >= 0 && !pool_)) return;
    if (host_min_free_bytes_ > 0) {
        const size_t avail = ram_available();
        if (avail > 0 && avail < host_min_free_bytes_) {
            shrink_host_ram();
            return;
        }
    }
    std::vector<uint8_t> was = ram_keep(&prompt_use_);
    {
        std::lock_guard<std::mutex> l(swap_m_);   // the follower looks at it (follow_loop())
        kept_.swap(was);
    }
    // The page work goes to the read threads behind their reads, in pieces of 4 MiB, and the answer starts at once:
    // its first call waited for it.  An expert of the new kept_ that a call meets first is faulted in by it.
    static constexpr size_t kPiece = size_t(4) << 20;
    std::vector<PoolJob> jobs;
    const auto as = [&jobs](int32_t k) {
        return [&jobs, k](const uint8_t* p, size_t n) {
            for (size_t at = 0; at < n; at += kPiece) jobs.push_back({nullptr, p + at, std::min(kPiece, n - at), k});
        };
    };
    for (size_t il = 0; il < layers_.size(); ++il) {
        const Layer& L = layers_[il];
        if (!L.moe) continue;
        const uint8_t* a = was.data() + il * (size_t) n_expert_;
        const uint8_t* b = kept_.data() + il * (size_t) n_expert_;
        expert_runs(L, n_expert_, [&](int e) { return a[e] && !b[e] && !L.slot[(size_t) e]; }, as(kDrop));
        expert_runs(L, n_expert_, [&](int e) { return !a[e] && b[e] && !L.slot[(size_t) e]; }, as(kTouch));
    }
    {
        std::lock_guard<std::mutex> l(pool_m_);
        pool_pages_.insert(pool_pages_.end(), jobs.begin(), jobs.end());
        pool_n_.fetch_add((int) jobs.size(), std::memory_order_release);
    }
    pool_cv_.notify_all();
}

void Engine::activate_cold_pool(size_t slots, size_t alloc_bytes,
                                const std::vector<PoolClassPlan>* commit_classes) {
    if (pool_ || slots == 0 || alloc_bytes == 0) return;

    // Allocate all host memory into locals first for strong exception safety.
    // Over-allocate by 4096 bytes so pool_base_ is 4 KiB-aligned for direct-landed IOCP / O_DIRECT reads.
    std::unique_ptr<uint8_t[]> buf(new uint8_t[alloc_bytes + 4096u]);
    uint8_t* const aligned_base =
        reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(buf.get()) + 4095u) & ~uintptr_t(4095u));
    std::unique_ptr<std::atomic<int>[]> pending(new std::atomic<int>[slots]);
    std::unique_ptr<std::atomic<uint8_t>[]> failed(new std::atomic<uint8_t>[slots]);
    std::unique_ptr<std::atomic<uint8_t>[]> state(new std::atomic<uint8_t>[slots]);
    for (size_t v = 0; v < slots; ++v) {
        pending[v].store(0, std::memory_order_relaxed);
        failed[v].store(0, std::memory_order_relaxed);
        state[v].store(0, std::memory_order_relaxed);
    }
    const size_t total_exp = layers_.size() * (size_t) n_expert_;
    std::vector<int32_t> of(total_exp, -1);
    std::vector<int64_t> who(slots, -1);
    std::vector<uint64_t> tick(slots, 0);
    std::vector<uint8_t> ref(slots, 0);
    std::vector<uint8_t> prot(slots, 0);
    std::vector<uint8_t> pin(slots, 0);
    std::vector<float> puse(total_exp, 0.f);

    // Ensure ahead_dev_ and h_ahead_ independently; roll back newly allocated ahead_dev_ if hmalloc fails.
    {
        OnCard here(device_, split_);
        const size_t part = 16 * (size_t) n_expert_;   // a part's rows: up to 16
        float* new_dev = nullptr;
        if (!ahead_dev_) new_dev = (float*) dmalloc(8 * part * sizeof(float), "scratch");
        try {
            if (!h_ahead_) h_ahead_ = (float*) hmalloc(8 * part * sizeof(float), "pinned memory");
        } catch (...) {
            if (new_dev) {
                auto it = std::find(dev_allocs_.begin(), dev_allocs_.end(), (void*) new_dev);
                if (it != dev_allocs_.end()) dev_allocs_.erase(it);
                cudaFree(new_dev);
            }
            throw;
        }
        if (new_dev) ahead_dev_ = new_dev;
        std::memset(h_ahead_, 0, 8 * part * sizeof(float));
    }

    // Spawn pool worker threads before committing state; tear down any started threads on failure.
    std::vector<std::thread> threads;
    if (pool_threads_.empty()) {
        const int compute = workers_ ? workers_->threads()
                                     : (opt_.threads > 0 ? opt_.threads : default_threads(opt_.stay_near));
        const int readers = std::clamp(usable_cpus() - compute, 2, 4);
        threads.reserve((size_t) readers);
        try {
            for (int t = 0; t < readers; ++t) threads.emplace_back([this] { pool_loop(); });
        } catch (...) {
            {
                std::lock_guard<std::mutex> l(pool_m_);
                pool_quit_ = true;
            }
            pool_cv_.notify_all();
            for (std::thread& t : threads)
                if (t.joinable()) t.join();
            {
                std::lock_guard<std::mutex> l(pool_m_);
                pool_quit_ = false;
            }
            throw;
        }
    }

    // Commit atomically (all operations below are noexcept moves/stores).
    if (commit_classes) {
        for (size_t c = 0; c < pool_sizes_.size() && c < commit_classes->size(); ++c) {
            pool_sizes_[c].n = (*commit_classes)[c].slots;
            pool_sizes_[c].prot_max = (*commit_classes)[c].prot_max;
            pool_sizes_[c].first = (*commit_classes)[c].first_slot;
            pool_sizes_[c].at = (*commit_classes)[c].byte_offset;
            pool_sizes_[c].hand = 0;
            pool_sizes_[c].nprot = 0;
        }
    }
    pool_of_ = std::move(of);
    pool_who_ = std::move(who);
    pool_tick_ = std::move(tick);
    pool_ref_ = std::move(ref);
    pool_prot_ = std::move(prot);
    pool_pin_ = std::move(pin);
    prompt_use_ = std::move(puse);
    pool_pending_ = std::move(pending);
    pool_failed_ = std::move(failed);
    pool_state_ = std::move(state);
    pool_bytes_ = alloc_bytes;
    pool_base_ = aligned_base;
    pool_ = std::move(buf);
    if (!threads.empty()) pool_threads_ = std::move(threads);

    // the next layer's top 8: the best of 0, 8, 12 and 16, and of 8 with the layer after's top 8 as well
    const bool was_off = prefetch_k_ == 0;
    prefetch_k_ = 8;
    // Lazy activation after graphs were recorded with prefetch_k_ == 0: invalidate stale head recordings
    // so moe_router() re-captures the next-layer ahead copy into h_ahead_.
    if (was_off && (!rec_made_.empty() || !step_used_.empty())) {
        OnCard here(device_, split_);
#if defined(STRATA_GPU_METAL)
        metal_invalidate_graphs();
#else
        if (!rec_made_.empty()) {
            ++rec_call_;
            drop_recordings();
        }
        if (!step_used_.empty()) trim_step_graphs(0, true);
#endif
    }
}

bool Engine::init_unbounded_cold_pool(bool lazy) {
    if (pool_ || opt_.ram_experts_mib < 0 || bounded_pinned_ || pool_sizes_.empty()) return false;
    std::vector<size_t> weight_cnt_cls(pool_sizes_.size(), 0);
    size_t total_outside = 0;
    for (size_t il = 0; il < layers_.size(); ++il) {
        const Layer& L = layers_[il];
        if (!L.moe) continue;
        const size_t c = pool_size_of_[il];
        size_t layer_outside = 0;
        for (int e = 0; e < n_expert_; ++e) {
            if (!L.slot[(size_t) e]) ++layer_outside;
        }
        total_outside += layer_outside;
        // At load (lazy == false), weight classes by outside experts (matches existing behavior).
        // On lazy activation after partial eviction, weight by total MoE experts per class so a
        // tail-only shrink on a mixed-quant model does not starve remaining classes at 64 slots.
        weight_cnt_cls[c] += lazy ? (size_t) n_expert_ : layer_outside;
    }
    if (total_outside == 0) {
        pool_bytes_ = 0;
        return false;
    }
    std::vector<PoolClassSpec> specs;
    specs.reserve(pool_sizes_.size());
    for (size_t c = 0; c < pool_sizes_.size(); ++c) {
        specs.push_back({pool_sizes_[c].bytes, weight_cnt_cls[c]});
    }
    std::vector<PoolClassPlan> planned;
    size_t slots = 0, alloc_bytes = 0;
    plan_unbounded_cold_pool((size_t) opt_.ram_experts_mib, pool_uncached_, specs,
                             (size_t) 2 * kCpuRows * kMaxUsed, planned, slots, alloc_bytes);
    if (slots == 0 || alloc_bytes == 0) {
        pool_bytes_ = 0;
        return false;
    }
    if (lazy) {
        try {
            activate_cold_pool(slots, alloc_bytes, &planned);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "strata-poly: lazy cold pool activation skipped: %s\n", e.what());
            return pool_ != nullptr;
        }
        return true;
    }
    activate_cold_pool(slots, alloc_bytes, &planned);
    return true;
}

// After the load: the slots take the experts the profile has used most of those outside kept_ and the card, read
// on every CPU thread, so that the first answer finds them.
void Engine::pool_fill() {
    const size_t ne = (size_t) n_expert_;
    std::vector<std::pair<int64_t, size_t>> cands;
    for (size_t il = 0; il < layers_.size(); ++il)
        if (layers_[il].moe)
            for (size_t e = 0; e < ne; ++e)
                if (!layers_[il].slot[e] && (kept_.empty() || !kept_[il * ne + e]) &&
                    !has_cold_lut((int) il, (int) e))
                    cands.push_back({prior_.empty() ? 0 : prior_[il * ne + e], il * ne + e});
    std::sort(cands.rbegin(), cands.rend());
    struct Fill {
        size_t x;
        PoolRead r;
    };
    std::vector<Fill> fills;
    std::vector<size_t> next;   // by size: the next slot to fill
    for (const PoolSize& z : pool_sizes_) next.push_back(z.first);
    for (const auto& cand : cands) {
        const size_t x = cand.second, c = pool_size_of_[x / ne], k = next[c];
        PoolSize& z = pool_sizes_[c];
        if (k == z.first + z.n) continue;
        ++next[c];
        if (pool_who_[k] >= 0) pool_of_[(size_t) pool_who_[k]] = -1;
        pool_who_[k] = (int64_t) x;
        pool_of_[x] = (int32_t) k;
        pool_prot_[k] = k - z.first < z.prot_max;   // the profile's most used start held
        fills.push_back({x, {x % ne, (int32_t) k, false}});
    }
    const auto run_fills_direct = [&]() -> bool {
#ifdef _WIN32
        const bool want_direct = win_direct_enabled();
#else
        const bool want_direct = win_direct_enabled() && (pool_uncached_ || win_direct_env_mode() == 1);
#endif
        if (!want_direct || fills.empty() || views_.empty()) return false;
#ifdef _WIN32
        // Windows views_ hold active MapViewOfFile sections from Shards: pass mapped_elsewhere=true so NTFS runs
        // depth-32 IOCP overlapped reads in parallel instead of serializing FILE_FLAG_NO_BUFFERING against Cc/Mm.
        const bool mapped_elsewhere = true;
#else
        const bool mapped_elsewhere = !pool_uncached_ && !bounded_pinned_ && !kept_.empty();
#endif
        struct BatchItem {
            size_t fill_idx;
            DirectReadSpan span;
        };
        std::vector<std::vector<BatchItem>> per_file(views_.size());
        std::vector<uint8_t> covered(fills.size(), 1);
        for (size_t t = 0; t < fills.size(); ++t) {
            const Layer& L = layers_[fills[t].x / ne];
            const size_t e = fills[t].r.e;
            uint8_t* p = pool_at((size_t) fills[t].r.s);
            const std::pair<uint8_t*, const uint8_t*> parts[3] = {
                {p, L.exp_gate + e * L.gu_stride},
                {p + L.gu_bytes, L.exp_up + e * L.u_stride},
                {p + L.gu2(), L.exp_down + e * L.d_bytes},
            };
            const size_t lens[3] = {L.gu_bytes, L.u_bytes, L.d_bytes};
            for (int k = 0; k < 3; ++k) {
                if (lens[k] == 0) continue;
                size_t fv = views_.size();
                for (size_t fi = 0; fi < views_.size(); ++fi) {
                    if (parts[k].second >= views_[fi].base &&
                        parts[k].second + lens[k] <= views_[fi].base + views_[fi].bytes) {
                        fv = fi;
                        break;
                    }
                }
                if (fv == views_.size()) {
                    covered[t] = 0;
                    break;
                }
                per_file[fv].push_back({t, {(uint64_t) (parts[k].second - views_[fv].base), (uint64_t) lens[k],
                                            parts[k].first}});
            }
        }
        bool any_file_ok = false;
        for (size_t fi = 0; fi < views_.size(); ++fi) {
            auto& items = per_file[fi];
            if (items.empty()) continue;
            std::sort(items.begin(), items.end(),
                      [](const BatchItem& a, const BatchItem& b) { return a.span.offset < b.span.offset; });
            DirectIoReader reader;
            std::string err;
            if (!reader.open(views_[fi].path, err, /*workers=*/0, mapped_elsewhere, DirectAccessHint::kSequential)) {
                for (const BatchItem& it : items) covered[it.fill_idx] = 0;
                continue;
            }
            std::vector<DirectReadSpan> spans;
            spans.reserve(items.size());
            for (const BatchItem& it : items) spans.push_back(it.span);
            if (!reader.read_batch(spans.data(), spans.size(), err)) {
                for (const BatchItem& it : items) covered[it.fill_idx] = 0;
                continue;
            }
            any_file_ok = true;
        }
        if (!any_file_ok) return false;
        std::vector<size_t> fallback;
        for (size_t t = 0; t < fills.size(); ++t) {
            if (covered[t]) fills[t].r.ok = true;
            else fallback.push_back(t);
        }
        if (!fallback.empty()) {
            workers_->run((int) fallback.size(), [&](int k) {
                const size_t t = fallback[(size_t) k];
                pool_read(layers_[fills[t].x / ne], fills[t].r);
            });
        }
        return true;
    };
    if (!run_fills_direct())
        workers_->run((int) fills.size(), [&](int t) { pool_read(layers_[fills[(size_t) t].x / ne], fills[(size_t) t].r); });
    for (const Fill& f : fills)
        if (!f.r.ok) {
            pool_of_[f.x] = -1;
            pool_who_[(size_t) f.r.s] = -1;
            pool_prot_[(size_t) f.r.s] = 0;
        }
    for (PoolSize& z : pool_sizes_)
        z.nprot = (size_t) std::count(pool_prot_.begin() + (ptrdiff_t) z.first,
                                      pool_prot_.begin() + (ptrdiff_t) (z.first + z.n), 1);
}

// After a prompt of 4,096 tokens or more, at the answer's first call: the held part of each size of slot (prot_max)
// takes the experts the prompt used most, read on every CPU thread; the slots of experts it used less give way.
// The answer to a new document routes to its experts, not to the last answer's: after a 32K prompt the slots
// missed 4.5 experts a token, and waiting for them was the CPU's whole extra time.
void Engine::pool_reseed() {
    prompt_rows_ = 0;
    const size_t ne = (size_t) n_expert_;
    std::vector<std::pair<float, size_t>> cands;
    for (size_t il = 0; il < layers_.size(); ++il)
        if (layers_[il].moe)
            for (size_t e = 0; e < ne; ++e)
                if (!layers_[il].slot[e] && (kept_.empty() || !kept_[il * ne + e]) &&
                    !has_cold_lut((int) il, (int) e) && prompt_use_[il * ne + e] > 0.f)
                    cands.push_back({prompt_use_[il * ne + e], il * ne + e});
    std::fill(prompt_use_.begin(), prompt_use_.end(), 0.f);
    size_t held = 0;
    for (const PoolSize& z : pool_sizes_) held += z.prot_max;
    const size_t want = std::min(cands.size(), held);
    std::partial_sort(cands.begin(), cands.begin() + (ptrdiff_t) want, cands.end(), std::greater<>());
    std::vector<uint8_t> wanted(layers_.size() * ne, 0);
    for (size_t k = 0; k < want; ++k) wanted[cands[k].second] = 1;
    // by size: the slots that may take them, the last one first, and how many more may be held
    std::vector<std::vector<size_t>> free(pool_sizes_.size());
    std::vector<size_t> room;
    for (size_t c = 0; c < pool_sizes_.size(); ++c) {
        const PoolSize& z = pool_sizes_[c];
        room.push_back(z.prot_max);
        for (size_t v = z.first + z.n; v-- > z.first;)
            if (!pool_pin_[v] && pool_state_[v].load(std::memory_order_acquire) != 1 &&
                (pool_who_[v] < 0 || !wanted[(size_t) pool_who_[v]]))
                free[c].push_back(v);
    }
    struct Fill {
        size_t x;
        PoolRead r;
    };
    std::vector<Fill> fills;
    for (size_t k = 0; k < want; ++k) {
        const size_t x = cands[k].second, c = pool_size_of_[x / ne];
        if (room[c] == 0) continue;
        --room[c];
        if (pool_of_[x] >= 0) {
            pool_prot_[(size_t) pool_of_[x]] = 1;
            continue;
        }
        if (free[c].empty()) continue;
        const size_t v = free[c].back();
        free[c].pop_back();
        if (pool_who_[v] >= 0) pool_of_[(size_t) pool_who_[v]] = -1;
        pool_who_[v] = (int64_t) x;
        pool_of_[x] = (int32_t) v;
        pool_prot_[v] = 1;
        pool_tick_[v] = pool_ref_[v] = 0;
        fills.push_back({x, {x % ne, (int32_t) v, false}});
    }
    const auto run_fills_direct = [&]() -> bool {
#ifdef _WIN32
        const bool want_direct = win_direct_enabled();
#else
        const bool want_direct = win_direct_enabled() && (pool_uncached_ || win_direct_env_mode() == 1);
#endif
        if (!want_direct || fills.empty() || views_.empty()) return false;
#ifdef _WIN32
        // Windows views_ hold active MapViewOfFile sections from Shards: pass mapped_elsewhere=true so NTFS runs
        // depth-32 IOCP overlapped reads in parallel instead of serializing FILE_FLAG_NO_BUFFERING against Cc/Mm.
        const bool mapped_elsewhere = true;
#else
        const bool mapped_elsewhere = !pool_uncached_ && !bounded_pinned_ && !kept_.empty();
#endif
        struct BatchItem {
            size_t fill_idx;
            DirectReadSpan span;
        };
        std::vector<std::vector<BatchItem>> per_file(views_.size());
        std::vector<uint8_t> covered(fills.size(), 1);
        for (size_t t = 0; t < fills.size(); ++t) {
            const Layer& L = layers_[fills[t].x / ne];
            const size_t e = fills[t].r.e;
            uint8_t* p = pool_at((size_t) fills[t].r.s);
            const std::pair<uint8_t*, const uint8_t*> parts[3] = {
                {p, L.exp_gate + e * L.gu_stride},
                {p + L.gu_bytes, L.exp_up + e * L.u_stride},
                {p + L.gu2(), L.exp_down + e * L.d_bytes},
            };
            const size_t lens[3] = {L.gu_bytes, L.u_bytes, L.d_bytes};
            for (int k = 0; k < 3; ++k) {
                if (lens[k] == 0) continue;
                size_t fv = views_.size();
                for (size_t fi = 0; fi < views_.size(); ++fi) {
                    if (parts[k].second >= views_[fi].base &&
                        parts[k].second + lens[k] <= views_[fi].base + views_[fi].bytes) {
                        fv = fi;
                        break;
                    }
                }
                if (fv == views_.size()) {
                    covered[t] = 0;
                    break;
                }
                per_file[fv].push_back({t, {(uint64_t) (parts[k].second - views_[fv].base), (uint64_t) lens[k],
                                            parts[k].first}});
            }
        }
        bool any_file_ok = false;
        for (size_t fi = 0; fi < views_.size(); ++fi) {
            auto& items = per_file[fi];
            if (items.empty()) continue;
            std::sort(items.begin(), items.end(),
                      [](const BatchItem& a, const BatchItem& b) { return a.span.offset < b.span.offset; });
            DirectIoReader reader;
            std::string err;
            if (!reader.open(views_[fi].path, err, /*workers=*/0, mapped_elsewhere, DirectAccessHint::kSequential)) {
                for (const BatchItem& it : items) covered[it.fill_idx] = 0;
                continue;
            }
            std::vector<DirectReadSpan> spans;
            spans.reserve(items.size());
            for (const BatchItem& it : items) spans.push_back(it.span);
            if (!reader.read_batch(spans.data(), spans.size(), err)) {
                for (const BatchItem& it : items) covered[it.fill_idx] = 0;
                continue;
            }
            any_file_ok = true;
        }
        if (!any_file_ok) return false;
        std::vector<size_t> fallback;
        for (size_t t = 0; t < fills.size(); ++t) {
            if (covered[t]) fills[t].r.ok = true;
            else fallback.push_back(t);
        }
        if (!fallback.empty()) {
            workers_->run((int) fallback.size(), [&](int k) {
                const size_t t = fallback[(size_t) k];
                pool_read(layers_[fills[t].x / ne], fills[t].r);
            });
        }
        return true;
    };
    if (!run_fills_direct())
        workers_->run((int) fills.size(), [&](int t) { pool_read(layers_[fills[(size_t) t].x / ne], fills[(size_t) t].r); });
    for (const Fill& f : fills)
        if (!f.r.ok) {
            pool_of_[f.x] = -1;
            pool_who_[(size_t) f.r.s] = -1;
            pool_prot_[(size_t) f.r.s] = 0;
        }
    for (PoolSize& z : pool_sizes_)
        z.nprot = (size_t) std::count(pool_prot_.begin() + (ptrdiff_t) z.first,
                                      pool_prot_.begin() + (ptrdiff_t) (z.first + z.n), 1);
}

uint8_t* Engine::pool_at(size_t v) const {
    size_t c = 0;
    while (v >= pool_sizes_[c].first + pool_sizes_[c].n) ++c;
    uint8_t* const base = pool_base_ ? pool_base_ : pool_.get();
    return base + pool_sizes_[c].at + (v - pool_sizes_[c].first) * pool_sizes_[c].bytes;
}

// The slot of layer il's size that p is in, or SIZE_MAX: p is in the mapping.
size_t Engine::pool_slot_of(int il, const uint8_t* p) const {
    const PoolSize& z = pool_sizes_[pool_size_of_[(size_t) il]];
    const uint8_t* const base = pool_base_ ? pool_base_ : pool_.get();
    const uintptr_t a = (uintptr_t) base + z.at, q = (uintptr_t) p;
    if (q < a || q >= a + z.n * z.bytes) return SIZE_MAX;
    return z.first + (size_t) (q - a) / z.bytes;
}

// The slot of layer il's size that the next expert takes: the hand of that size's clock goes past those this call or
// the next one holds, that are being read or that an upload copies, and past the held ones (pool_prot_), clearing
// the mark of those used since it last came by and putting the others back on trial while too many are held.  It
// takes the first trial slot.  A search of every slot for the least lately used one was a few million comparisons a
// step on the thread that computes the CPU's experts.  SIZE_MAX: none after three rounds.
size_t Engine::pool_victim(int il) {
    PoolSize& z = pool_sizes_[pool_size_of_[(size_t) il]];
    for (size_t k = 0; k < 3 * z.n; ++k) {
        const size_t v = z.first + z.hand++ % z.n;
        if (pool_tick_[v] >= pool_now_ || pool_pin_[v] || pool_state_[v].load(std::memory_order_acquire) == 1)
            continue;
        if (pool_prot_[v]) {
            if (pool_ref_[v]) {
                pool_ref_[v] = 0;
            } else if (z.nprot > z.prot_max) {
                pool_prot_[v] = 0;
                --z.nprot;
            }
            continue;
        }
        return v;
    }
    return SIZE_MAX;
}

void Engine::pool_run(const PoolJob& job) {
    if (job.s < 0) {   // the pages of an expert that changed places in kept_ (follow_loop()): read in, or let go
        if (job.s == kTouch) touch_pages(job.src, job.n);
        else drop_pages(job.src, job.n);
        return;
    }
    const size_t v = (size_t) job.s;
    if (!read_file(job.dst, job.src, job.n)) pool_failed_[v].store(1, std::memory_order_relaxed);
    if (pool_pending_[v].fetch_sub(1, std::memory_order_acq_rel) == 1)   // its last piece
        pool_state_[v].store(pool_failed_[v].load(std::memory_order_relaxed) ? 2 : 0, std::memory_order_release);
}

// Give a just-arriving read a few pauses before parking the thread.
void Engine::pool_loop() {
    lower_background_thread_priority();
    for (;;) {
        for (int spin = 0; spin < 64 && pool_n_.load(std::memory_order_acquire) == 0; ++spin)
            strata_cpu_pause();
        PoolJob job;
        {
            std::unique_lock<std::mutex> l(pool_m_);
            pool_cv_.wait(l, [&] { return pool_quit_ || !pool_jobs_.empty() || !pool_pages_.empty(); });
            if (pool_quit_) return;
            std::deque<PoolJob>& q = pool_jobs_.empty() ? pool_pages_ : pool_jobs_;
            job = q.front();
            q.pop_front();
            pool_n_.fetch_sub(1, std::memory_order_relaxed);
        }
        pool_run(job);
    }
}

// A thread that waits for a read takes the first piece queued (those of the reads a call waits for are first);
// false when none is.  Spinning, the CPU's threads left a call's few late experts to the read threads alone.
bool Engine::pool_help() {
    PoolJob job;
    {
        std::lock_guard<std::mutex> l(pool_m_);
        if (pool_jobs_.empty()) return false;
        job = pool_jobs_.front();
        pool_jobs_.pop_front();
        pool_n_.fetch_sub(1, std::memory_order_relaxed);
    }
    pool_run(job);
    return true;
}

// Expert e of L into slot s by the read threads, in pieces of 256 KiB: ahead of what is queued with `first`, for a
// call that is about to compute it.  The threads that wait for it share its pieces; in pieces of 64 KiB a piece took
// 89 to 109 us on the laptop while the others read (one of 256 KiB 143 to 154), and the call waited longer.
void Engine::pool_enqueue_locked(const Layer& L, size_t e, int32_t s, bool first) {
    constexpr int kMost = 64;
    uint8_t* p = pool_at((size_t) s);
    const std::pair<uint8_t*, const uint8_t*> part[3] = {{p, L.exp_gate + e * L.gu_stride},
                                                         {p + L.gu_bytes, L.exp_up + e * L.u_stride},
                                                         {p + L.gu2(), L.exp_down + e * L.d_bytes}};
    const size_t bytes[3] = {L.gu_bytes, L.u_bytes, L.d_bytes};
    // pieces of the larger experts grow so that each matrix takes at most a third of jobs
    const size_t most = (std::max({bytes[0], bytes[1], bytes[2]}) + kMost / 3 - 1) / (kMost / 3);
    const size_t piece = std::max(size_t(256) << 10, (most + 4095) / 4096 * 4096);
    PoolJob jobs[kMost];
    int n = 0;
    for (int k = 0; k < 3; ++k)
        for (size_t at = 0; at < bytes[k]; at += piece)
            jobs[n++] = {part[k].first + at, part[k].second + at, std::min(piece, bytes[k] - at), s};
    pool_failed_[(size_t) s].store(0, std::memory_order_relaxed);
    pool_pending_[(size_t) s].store(n, std::memory_order_relaxed);
    pool_state_[(size_t) s].store(1, std::memory_order_release);
    if (first) pool_jobs_.insert(pool_jobs_.begin(), jobs, jobs + n);
    else pool_jobs_.insert(pool_jobs_.end(), jobs, jobs + n);
    pool_n_.fetch_add(n, std::memory_order_release);
}

void Engine::pool_queue(const Layer& L, size_t e, int32_t s) {
    {
        std::lock_guard<std::mutex> l(pool_m_);
        pool_enqueue_locked(L, e, s, false);
    }
    pool_cv_.notify_all();
}

void Engine::pool_queue_reads(const Layer& L) {
    if (pool_reads_.empty()) return;
    {
        std::lock_guard<std::mutex> l(pool_m_);
        for (const PoolRead& r : pool_reads_) pool_enqueue_locked(L, r.e, r.s, true);
    }
    pool_cv_.notify_all();
}

// qwen35moe's: the router's scores with Options::cache_bias added to the ones of the experts in VRAM choose the
// experts; the weights are the router's own, a softmax of the scores it gave the chosen ones.
void Engine::route_cached(const Layer& L, int il, const float* scores, int32_t token, int* ids, float* w, float* tmp) {
    for (int e = 0; e < n_expert_; ++e) bias_rl_[(size_t) e] = scores[e] + (L.slot[(size_t) e] ? opt_.cache_bias : 0.f);
    route(il, bias_rl_.data(), token, ids, w, tmp);
    float mx = scores[ids[0]], sum = 0.f;
    for (int k = 1; k < n_used_; ++k) mx = std::max(mx, scores[ids[k]]);
    for (int k = 0; k < n_used_; ++k) sum += w[k] = std::exp(scores[ids[k]] - mx);
    for (int k = 0; k < n_used_; ++k) w[k] /= sum;
}

// The call's experts from pool_'s slots.  One not there takes the slot pool_victim() gives and goes on
// pool_reads_, which moe() hands the read threads ahead of everything else.
void Engine::pool_take(const Layer& L, int il, CpuExpert* host, int n) {
    const size_t ne = (size_t) n_expert_;
    ++pool_now_;
    pool_reads_.clear();
    for (int i = 0; i < n; ++i) {
        if (host[i].tmac_gate) continue;   // computed from the T-MAC cold LUT buffer, not pool_ or mmap
        const uintptr_t gp = (uintptr_t) host[i].gate;
        const uintptr_t base = (uintptr_t) L.exp_gate;
        if (gp < base || gp >= base + ne * L.gu_stride) continue;   // mirror or non-mmap expert pointer
        const size_t e = (size_t) (gp - base) / L.gu_stride;
        if (!kept_.empty() && kept_[(size_t) il * ne + e]) continue;   // through the mapping
        int32_t& s = pool_of_[(size_t) il * ne + e];
        if (s >= 0 && !pool_prot_[(size_t) s]) {   // used after it was read: held
            pool_prot_[(size_t) s] = 1;
            ++pool_sizes_[pool_size_of_[(size_t) il]].nprot;
        }
        if (s < 0) {
            const size_t v = pool_victim(il);
            if (v == SIZE_MAX) continue;   // every slot held by this call or the next: the mapping, then
            if (pool_who_[v] >= 0) pool_of_[(size_t) pool_who_[v]] = -1;
            pool_who_[v] = (int64_t) ((size_t) il * ne + e);
            s = (int32_t) v;
            pool_reads_.push_back({e, s, false});
        }
        pool_tick_[(size_t) s] = pool_now_;
        pool_ref_[(size_t) s] = 1;
        uint8_t* p = pool_at((size_t) s);
        host[i].gate = p;
        host[i].up = p + L.gu_bytes;
        host[i].down = p + L.gu2();
    }
}

// Expert e of layer il's bytes in its pool_ slot, or nullptr: none, or still being read.
const uint8_t* Engine::pool_has(int il, int e) const {
    const int32_t v = pool_ ? pool_of_[(size_t) il * n_expert_ + (size_t) e] : -1;
    if (v < 0 || pool_state_[(size_t) v].load(std::memory_order_acquire) != 0) return nullptr;
    return pool_at((size_t) v);
}

void Engine::pool_read(const Layer& L, PoolRead& r) {
    uint8_t* p = pool_at((size_t) r.s);
    r.ok = read_file(p, L.exp_gate + r.e * L.gu_stride, L.gu_bytes) &&
           read_file(p + L.gu_bytes, L.exp_up + r.e * L.u_stride, L.u_bytes) &&
           read_file(p + L.gu2(), L.exp_down + r.e * L.d_bytes, L.d_bytes);
}

// The routed experts of tokens that come a few at a time.  moe_router() is on its way, with ev_ behind it.  True
// when experts were computed on the CPU: their sum waits in h_cpu_ for moe_add().  `first` is run once, by the
// thread that hands the cached experts to the card and ahead of them.
bool Engine::moe(Layer& L, int il, int n, const std::function<void()>* first) {
    const size_t e_row = (size_t) n_embd_;
    Clock::time_point t0 = Clock::now();
    ck(cudaEventSynchronize((cudaEvent_t) ev_), "router");
    stats_.route_wait_ms += ms_since(t0);
    if (block_pass_) route_block(il, h_rl_, n);
    if (pool_ && prompt_rows_ >= 4096 && !block_pass_) {
        rekeep();
        pool_reseed();
    }
    int ahead_j = -1;   // vram_ahead()'s layer: launch() sends its guesses
    size_t ahead_part = 0;
    const bool aheads = ahead_slots_ > 0 && !freeze_experts_ && !shared_ahead_;   // a frozen answer's experts go where its first's did; a read's small calls keep stage_ intact
    if (prefetch_k_ > 0 && !block_pass_ && !shared_ahead_ && n <= 16) {   // as moe_router() asked for it
        size_t part = 0;
        for (size_t q = 0; q < 8; ++q)
            if (ev_ == ev_row_[q]) part = q;
        int j = il + 1;
        while (j < n_layer_ && !layers_[(size_t) j].moe) ++j;
        if (j < n_layer_ && pool_) pool_ahead(j, n, part, prefetch_k_);
        else if (j < n_layer_ && aheads) ahead_j = j, ahead_part = part;
    }
    unsigned read = 0;   // the groups of vram_ahead() this call reads

    const float limit = clamp_exp_[(size_t) il];
    const size_t xq_row = kernels::native_q8_1_bytes(n_embd_);
    bool any_host = false;
    // A window's tokens together: the CPU reads an expert that several of them chose once.
    for (int at = 0; at < n; at += kCpuRows) {
        const int m = std::min(kCpuRows, n - at);
        struct Cached {
            const uint8_t* slot;
            float w;
            int row;
            int e;
        };
        CpuExpert host[kCpuRows * kMaxUsed];
        Cached cached[kCpuRows * kMaxUsed];
        int32_t host_e[kCpuRows * kMaxUsed], host_k[kCpuRows * kMaxUsed];   // a host entry's expert and its place
#if !defined(STRATA_GPU_METAL)
        ExpertCard::Job card2[kCpuRows * kMaxUsed];   // --expert-gpu: the experts the second card holds
        int n_far = 0;
#endif
        float host_rel[kCpuRows * kMaxUsed];   // and its weight's share of its token's experts' weight
        int n_host = 0, n_cached = 0;
        // A row's routing is a softmax over every expert and a search for the likeliest: 3.4 us a row of Qwen3.6's
        // 256, which on this thread was 27 us of a step's half of 8 rows.  The workers take a row each, as a prompt's
        // rows (moe_rows()); --cache-bias's scores are in one buffer, so its rows go one by one here.
        int ids_of[kCpuRows][kMaxUsed];
        float w_of[kCpuRows][kMaxUsed];
        // route_tmp_ has a share for each host thread: the workers' rows take a share each, rows on this thread the first
        const bool spread = m > 1 && opt_.cache_bias <= 0.f && route_tmp_.size() >= (size_t) m * 2 * n_expert_;
        const auto route_row = [&](int t) {
            int* ids = ids_of[t];
            float* w = w_of[t];
            if (step_ids_) {   // step()'s rows or a window's: the card's picks and weights (step_ids_)
                const size_t from = (size_t) (step_ids_ - h_ids_) + (size_t) (at + t) * n_used_;
                std::copy(h_ids_ + from, h_ids_ + from + n_used_, ids);
                std::copy(h_wts_ + from, h_wts_ + from + n_used_, w);
                return;
            }
            const float* scores = h_rl_ + (size_t) (at + t) * n_expert_;
            float* tmp = route_tmp_.data() + (size_t) (spread ? t : 0) * 2 * n_expert_;
            if (opt_.cache_bias > 0.f) route_cached(L, il, scores, tok_ ? tok_[at + t] : -1, ids, w, tmp);
            else route(il, scores, tok_ ? tok_[at + t] : -1, ids, w, tmp);
        };
        if (spread)
            workers_->run(m, route_row);
        else
            for (int t = 0; t < m; ++t) route_row(t);
        for (int t = 0; t < m; ++t) {
            const int* ids = ids_of[t];
            const float* w = w_of[t];
            float w_all = 0.f;
            for (int k = 0; k < n_used_; ++k) w_all += w[k];
            for (int k = 0; k < n_used_; ++k) {
                // a block of guesses routed among fewer experts than a token takes: the rest weigh nothing
                if (block_pass_ && w[k] == 0.f) continue;
                if (opt_.route_top > 0 && k >= opt_.route_top) {   // --route-top: the token's last places
                    ++stats_.tail_experts;
                    continue;
                }
                host_rel[n_host] = w_all > 0.f ? w[k] / w_all : 1.f;
                const int id = ids[k];
                if (id < 0 || id >= n_expert_) continue;
                const size_t e = (size_t) id;
                // a block's guesses are not the answer's tokens: the cache is not filled by them
                if (!block_pass_) {
                    ++use_[(size_t) il * n_expert_ + e];
                    if (n_swap_ > 0) recent_[(size_t) il * n_expert_ + e] += 1.f;
                }
                // NVFP4's down scale goes on the weight (ExpertScales)
                const float we = L.h_s_down.empty() ? w[k] : w[k] * L.h_s_down[e];
                if (const uint8_t* s = L.slot[e]) {
                    cached[n_cached++] = {s, we, at + t, (int) e};
                    continue;
                }
                if (const uint8_t* s = aheads ? ahead_of(il, (int) e, read) : nullptr) {
                    cached[n_cached++] = {s, we, at + t, (int) e};
                    ++stats_.ahead_used;
                    continue;
                }
#if !defined(STRATA_GPU_METAL)
                if (const uint8_t* s = ecard_ ? ecard_->slot(il, (int) e) : nullptr) {
                    card2[n_far++] = {s, we, t, (int) e};
                    continue;
                }
#endif
                host_e[n_host] = (int32_t) e;
                host_k[n_host] = k;
                const float gs = L.h_s_gate.empty() ? 1.f : L.h_s_gate[e], us = L.h_s_up.empty() ? 1.f : L.h_s_up[e];
                if (const uint8_t* m = mirror(il, (int) e))
                    host[n_host++] = {m, m + L.gu_bytes, m + L.gu2(), we, t, gs, us};
                else
                    host[n_host++] = {L.exp_gate + e * L.gu_stride, L.exp_up + e * L.u_stride, L.exp_down + e * L.d_bytes,
                                      we, t, gs, us};
            }
        }
        // Strata's STRATA_ROUTE_TAIL_SKIP: an expert outside VRAM that every token here ranks at tail_skip or later
        // adds little to any of them, so it is not computed.  The others keep the weights the router gave them.
        // Options::skip_weight in place of the places: one whose weight is under that share of its token's experts'
        // weight, for every token here.  It keeps an expert the router weighs high at any place, and leaves out one it
        // weighs low at any place, so for the same change of the answers it leaves out more (docs/BACKENDS.md).
        int32_t kept_e[kCpuRows * kMaxUsed];   // host_e of the ones kept
        if (opt_.skip_weight > 0.f) {
            int kept = 0;
            for (int i = 0; i < n_host; ++i) {
                bool low = true;
                for (int j = 0; j < n_host && low; ++j) low = host_e[j] != host_e[i] || host_rel[j] < opt_.skip_weight;
                if (low) ++stats_.tail_experts;
                else kept_e[kept] = host_e[i], host[kept++] = host[i];
            }
            n_host = kept;
            std::copy(kept_e, kept_e + kept, host_e);
        } else if (opt_.tail_skip > 0) {
            int kept = 0;
            for (int i = 0; i < n_host; ++i) {
                bool low = true;
                for (int j = 0; j < n_host && low; ++j) low = host_e[j] != host_e[i] || host_k[j] >= opt_.tail_skip;
                if (low) ++stats_.tail_experts;
                else kept_e[kept] = host_e[i], host[kept++] = host[i];
            }
            n_host = kept;
            std::copy(kept_e, kept_e + kept, host_e);
        }
        // The miss the most tokens here chose goes up from the mirror now, ahead of the card's experts, and the card
        // computes it in the CPU's place: the CPU's share of a call costs it most where it is one expert more, and
        // the card waits for one upload less than the CPU takes for it.  At 6 GB (vram_ahead()) 85% of the experts
        // went to the card in place of 81%, 182-189 tokens/s in place of 175-187; two or three a call left the card
        // waiting for their uploads, and were slower than none.
        // Not while up_ still copies the guesses for this layer or earlier ones: the card would wait for all of them.
        int own = -1;   // that expert, which launch() uploads; -1: none
        if (aheads && n_host > 0 && at == 0 && !up_busy()) {
            int best = 0, most = 0;
            for (int i = 0; i < n_host; ++i) {
                if (host[i].gate != mirror(il, host_e[i])) continue;
                int uses = 0;
                for (int q = 0; q < n_host; ++q) uses += host_e[q] == host_e[i];
                if (uses > most) best = host_e[i], most = uses;
            }
            if (most > 0) {
                Ahead& g = ahead_[kAheadGroups];
                uint8_t* slot = stage_ + (size_t) kAheadGroups * ahead_slots_ * ahead_stride_;
                staged_il_ = -1;   // uploading into stage_ invalidates any prompt-staged layer
                ring_il_ = -1;
                drop_ring_next();
                g.il = il;
                g.n = 1;
                g.e[0] = best;
                own = best;
                read |= 1u << kAheadGroups;
                ++stats_.ahead_sent;
                int kept = 0;
                for (int i = 0; i < n_host; ++i) {
                    if (host_e[i] == best) {
                        cached[n_cached++] = {slot, host[i].weight, at + host[i].row, best};
                        ++stats_.ahead_used;
                    } else {
                        host[kept] = host[i];
                        host_e[kept++] = host_e[i];
                    }
                }
                n_host = kept;
            }
        }
        if (cold_lut_active()) {
            for (int i = 0; i < n_host; ++i)
                if (attach_cold_lut(il, host_e[i], host[i])) ++stats_.tmac_cpu_experts;
        }
        if (!host_dropped_.empty())
            for (int i = 0; i < n_host; ++i) clear_host_dropped(il, (size_t) host_e[i]);
        if (pool_) pool_take(L, il, host, n_host);
        stats_.gpu_experts += n_cached;
#if !defined(STRATA_GPU_METAL)
        if (n_far > 0) {   // on the second card while the first one and the CPU do theirs
            ecard_->start(L, il, h_x_ + (size_t) at * e_row, m, card2, n_far, limit, gelu_, situ_beta_, situ_lb_);
            stats_.gpu_experts += n_far;
        }
#endif
        stats_.cpu_experts += n_host;
        // The launches cost this thread more than they cost the card, so each one less counts.  The cached experts
        // go kSlots at a time, a launch a stage for all of them: gate and up, the activation, its quantization,
        // down.  Then one launch adds up to kSumRows of them into their tokens' rows, in the order they came.  A
        // format without a kernel for several matrices gets the four launches an expert.
        // Nothing else goes to the stream until the CPU experts are done, so one of their threads hands these to
        // the card meanwhile: on this thread they held the CPU experts up.
        const std::function<void()> launch = [&] {
            if (split_) cudaSetDevice(device_);   // one of the experts' threads, which every card's engine shares
            if (first && at == 0) (*first)();
            if (own >= 0) {   // the miss this call took for the card, up before its experts run
                const Ahead& g = ahead_[kAheadGroups];
                if (ev_free_) ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) ev_free_, 0), "upload ahead");
                ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) g.read, 0), "upload ahead");
                ck(cudaMemcpyAsync(stage_ + (size_t) kAheadGroups * ahead_slots_ * ahead_stride_, mirror(il, own),
                                   L.gu2() + L.d_bytes, cudaMemcpyHostToDevice, cs(up_)),
                   "upload ahead");
                ck(cudaEventRecord((cudaEvent_t) g.up, cs(up_)), "upload ahead");
                up_last_ = g.up;
            }
            // The upload's uses come last in cached: the experts before them go at once, and only the launches with
            // its uses wait for it.  When every launch waited for it, the card was still busy after the CPU's experts
            // in three calls of four at 6 GB, 43 us on average.  The sums are added in the same order either way.
            int own_at = n_cached;
            while (own >= 0 && own_at > 0 && cached[own_at - 1].e == own) --own_at;
            const size_t ff = (size_t) n_ff_exp_, q8_row = kernels::native_q8_1_bytes(n_ff_exp_);
            // the scratch holds rows_ experts' values, and a launch's down rows stay inside one add_scaled's kSumRows
            const int most = kernels::native_mmvq_slots_wide() ? kSlots : 8;
            const int per = rows_ >= most ? most : rows_ >= 8 ? 8 : 1;
            ScaledRows sum{};
            for (int i0 = 0, m; i0 < n_cached; i0 += m) {
                // nor past the end of add_scaled()'s rows: d_'s rows from the start are the ones not added yet
                m = std::min({per, (i0 < own_at ? own_at : n_cached) - i0, kSumRows - i0 % kSumRows});
                if (i0 == own_at)
                    ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ahead_[kAheadGroups].up, 0), "upload ahead");
                kernels::MmvqSlots gate_up{}, up{}, down{};
                gate_up.lanes = up.lanes = down.lanes = lane_slots_;
                for (int j = 0; j < m; ++j) {
                    const Cached& c = cached[i0 + j];
                    gate_up.w[j] = c.slot;
                    gate_up.x[j] = (const uint8_t*) xq_ + (size_t) c.row * xq_row;
                    gate_up.y[j] = g_ + (size_t) j * 2 * ff;
                    up.w[j] = c.slot + L.gu_bytes;
                    up.x[j] = gate_up.x[j];
                    up.y[j] = gate_up.y[j] + ff;
                    down.w[j] = c.slot + L.gu2();
                    down.x[j] = (const uint8_t*) q8_ + (size_t) j * q8_row;
                    down.y[j] = d_ + (size_t) ((i0 + j) % kSumRows) * e_row;
                }
                // a mixed layer's gate and up are each a matrix of n_ff rows of its own type, up's into the second half
                const int gu_rows = L.mixed() ? n_ff_exp_ : 2 * n_ff_exp_;
                const bool one = m > 1 && kernels::native_mmvq_slots((int) L.gu_type, gate_up, m, n_embd_, gu_rows, st_);
                for (int j = 0; j < m && !one; ++j)
                    kernels::native_mmvq((int) L.gu_type, gate_up.w[j], gate_up.x[j], gate_up.y[j], n_embd_, gu_rows, 1,
                                         st_);
                if (L.mixed()) {
                    const bool one_u = m > 1 && kernels::native_mmvq_slots((int) L.u_type, up, m, n_embd_, n_ff_exp_, st_);
                    for (int j = 0; j < m && !one_u; ++j)
                        kernels::native_mmvq((int) L.u_type, up.w[j], up.x[j], up.y[j], n_embd_, n_ff_exp_, 1, st_);
                }
                ExpertScales es = expert_scales(L);
                for (int j = 0; j < m && (es.gate || es.up); ++j) es.e[j] = cached[i0 + j].e;
                if (situ_beta_ > 0) situ_rows(g_, h_, n_ff_exp_, m, situ_beta_, situ_lb_, st_, nullptr, &es);
                else if (gelu_) geglu_rows(g_, h_, n_ff_exp_, m, st_, &es);
                else swiglu_clamp_rows(g_, h_, n_ff_exp_, m, limit, st_, &es);
                kernels::native_quantize_q8_1(h_, q8_, n_ff_exp_, m, st_);
                if (!(m > 1 && kernels::native_mmvq_slots((int) L.d_type, down, m, n_ff_exp_, n_embd_, st_)))
                    for (int j = 0; j < m; ++j)
                        kernels::native_mmvq((int) L.d_type, down.w[j], down.x[j], down.y[j], n_ff_exp_, n_embd_, 1,
                                             st_);
                for (int j = 0; j < m; ++j) {
                    const Cached& c = cached[i0 + j];
                    const int k = (i0 + j) % kSumRows;
                    sum.x[k] = down.y[j];
                    sum.acc[k] = fo_ + (size_t) c.row * e_row;
                    sum.w[k] = c.w;
                    if (k == kSumRows - 1 || i0 + j == n_cached - 1) add_scaled(sum, k + 1, n_embd_, st_);
                }
            }
#if defined(STRATA_GPU_METAL)
            if (opt_.metal_optimize && n_host > 0)
                ck(gpu::metal::submit(static_cast<gpu::Stream>(st_)), "submitting cached experts");
#endif
            // the next layer's guesses, up while the CPU computes this layer's experts.  vram_ahead() takes the
            // group uploaded longest ago, once its `read` has passed, and that can be a group this call reads: one
            // with this layer's guesses from an earlier token, when fewer uploads than groups went up since (a bus
            // that is often busy).  `read` is marked again after the launches above first, so the upload waits for
            // them and not for an older call's.
            if (ahead_j >= 0 && at == 0) {
                for (int h = 0; h < kAheadGroups; ++h)
                    if (read >> h & 1u) ck(cudaEventRecord((cudaEvent_t) ahead_[h].read, cs(st_)), "upload ahead");
                vram_ahead(ahead_j, n, ahead_part);
            }
        };

        // The next layer's router wait is what makes h_cpu_ free to write again.
        float* cpu = h_cpu_ + (size_t) at * e_row;
        if (n_host == 0) {
            launch();
            std::fill(cpu, cpu + (size_t) m * e_row, 0.f);
#if !defined(STRATA_GPU_METAL)
            if (n_far > 0) {   // the second card's sums take the CPU's place in moe_add()
                ecard_->finish_into(cpu);
                any_host = true;
            }
#endif
            continue;
        }
        any_host = true;
        t0 = Clock::now();
        const std::function<void()>* meanwhile =
            n_cached > 0 || (first && at == 0) || (ahead_j >= 0 && at == 0) ? &launch : nullptr;
        // The experts still being read (missed now, or read ahead and not there yet) are computed last, by
        // cpu_experts(), and the others meanwhile: read before them, a call's reads held its whole CPU part up.
        uint8_t late[kCpuRows * kMaxUsed];
        bool any_late = false;
        pool_queue_reads(L);
        for (int i = 0; i < n_host && pool_; ++i) {
            const size_t v = pool_slot_of(il, host[i].gate);
            late[i] = v != SIZE_MAX && pool_state_[v].load(std::memory_order_acquire) != 0;
            any_late = any_late || late[i];
        }
        // A read that failed is made once more by one of the waiting threads, then through the mapping.
        const std::function<void(int)> wait = [&](int j) {
            const size_t v = pool_slot_of(il, host[j].gate);
            uint8_t st;
            while ((st = pool_state_[v].load(std::memory_order_acquire)) != 0) {
                if (st == 2 && pool_state_[v].compare_exchange_strong(st, 3)) {
                    const size_t x = (size_t) pool_who_[v], e = x % (size_t) n_expert_;
                    PoolRead r{e, (int32_t) v, false};
                    pool_read(L, r);
                    if (!r.ok) {
                        uint8_t* p = pool_at(v);
                        std::memcpy(p, L.exp_gate + e * L.gu_stride, L.gu_bytes);
                        std::memcpy(p + L.gu_bytes, L.exp_up + e * L.u_stride, L.u_bytes);
                        std::memcpy(p + L.gu2(), L.exp_down + e * L.d_bytes, L.d_bytes);
                    }
                    pool_state_[v].store(0, std::memory_order_release);
                    break;
                }
                if (!pool_help()) std::this_thread::yield();
            }
        };
        // The launches go on a thread of their own: as a task of the CPU's first products, every one of those waited
        // for them.  `first` moves the buffers to the other half's rows while it runs, so this call's are taken now.
        const float* x = h_x_ + (size_t) at * e_row;
        const bool aside = meanwhile && aside_;
        if (aside) aside_->start(*meanwhile);
        try {
            cpu_experts(*workers_, host, n_host, m, (int) L.gu_type, (int) L.u_type, (int) L.d_type, n_embd_, n_ff_exp_,
                        x, limit, gelu_, cpu, aside ? nullptr : meanwhile, any_late ? late : nullptr, &wait,
                        situ_beta_, situ_lb_);
        } catch (...) {
            if (aside) try {
                    aside_->finish();
                } catch (...) {
                }
            throw;
        }
        if (aside) aside_->finish();
#if !defined(STRATA_GPU_METAL)
        if (n_far > 0) ecard_->finish_into(cpu);
#endif
        pool_reads_.clear();
        stats_.cpu_ms += ms_since(t0);
    }
    for (int h = 0; read; ++h, read >>= 1)
        if (read & 1u) ck(cudaEventRecord((cudaEvent_t) ahead_[h].read, cs(st_)), "upload ahead");
    return any_host;
}

// The CPU's experts of n tokens into the routed experts' sum.
void Engine::moe_add(int n) { axpy(h_cpu_, 1.f, fo_, n * n_embd_, true, st_); }

bool Engine::can_defer_step(int il) const {
    if (opt_.defer_rank < 0 || all_cached() || il < lo_ || il >= hi_) return false;
    for (int j = il + 1; j < hi_; ++j)
        if (layers_[(size_t) j].moe) return true;
    return false;
}

void Engine::apply_deferred(int prev_il, int prev_pass, int cur_il, const float* def, int n) {
    (void) prev_il, (void) prev_pass, (void) cur_il;
    if (!def || n <= 0) return;
    axpy(def, 1.f, fo_, n * n_embd_, true, st_);
}

#if !defined(STRATA_GPU_METAL)
void Engine::bell_apply_deferred(int prev_il, int prev_pass, int cur_il, int n) {
    (void) prev_il, (void) prev_pass, (void) cur_il;
    bell_add_defer(h_bell_, d_bell_seq_, h_cpu_, fo_, h_cpu_def_[0], h_cpu_def_[1],
                   prev_il >= 0 ? fo_ : nullptr, n * n_embd_, st_);
}
#endif

void Engine::defer_finish(DeferState& pending) {
    if (!pending.active) return;
    std::exception_ptr err;
    try {
        if (defer_aside_) defer_aside_->finish();
    } catch (...) {
        err = std::current_exception();
    }
    stats_.cpu_ms += pending.cpu_ms;
    pending.cpu_ms = 0.0;
    for (size_t v : pending.pinned_slots)
        if (v < pool_pin_.size()) pool_pin_[v] = 0;
    pending.pinned_slots.clear();
    if (err) {
        pending.active = false;
        std::rethrow_exception(err);
    }
}

// Host-routed MoE with Expert Deferral (non-doorbell decode/verify/step path).  While the card executes layer_tail +
// next layer_head + next gpu_experts, defer_aside_ computes the previous layer's deferred CPU experts on workers_.
bool Engine::moe_defer(Layer& L, int il, int n, bool allow_defer_cur, DeferState& pending,
                       const std::function<void()>* apply_prev) {
    constexpr int kDeferMaxRows = 16;
    if (n > kDeferMaxRows || !defer_aside_ || !h_cpu_def_[0]) {
        if (pending.active) {
            defer_finish(pending);
            if (apply_prev) (*apply_prev)();
            else apply_deferred(pending.prev_il, pending.prev_pass, il, h_cpu_def_[pending.slot], pending.rows);
            pending.active = false;
        }
        return moe(L, il, n);
    }
    const size_t e_row = (size_t) n_embd_;
    Clock::time_point t0 = Clock::now();
    ck(cudaEventSynchronize((cudaEvent_t) ev_), "router");
    stats_.route_wait_ms += ms_since(t0);
    if (block_pass_) route_block(il, h_rl_, n);
    if (pool_ && prompt_rows_ >= 4096 && !block_pass_) {
        if (pending.active) {
            defer_finish(pending);
            if (apply_prev) (*apply_prev)();
            else apply_deferred(pending.prev_il, pending.prev_pass, il, h_cpu_def_[pending.slot], pending.rows);
            pending.active = false;
        }
        rekeep();
        pool_reseed();
    }
    int ahead_j = -1;
    size_t ahead_part = 0;
    const bool aheads = ahead_slots_ > 0 && !freeze_experts_ && !shared_ahead_;
    if (prefetch_k_ > 0 && !block_pass_ && !shared_ahead_ && n <= 16) {
        size_t part = 0;
        for (size_t q = 0; q < 8; ++q)
            if (ev_ == ev_row_[q]) part = q;
        int j = il + 1;
        while (j < n_layer_ && !layers_[(size_t) j].moe) ++j;
        if (j < n_layer_ && pool_) pool_ahead(j, n, part, prefetch_k_);
        else if (j < n_layer_ && aheads) ahead_j = j, ahead_part = part;
    }
    unsigned read = 0;
    const float limit = clamp_exp_[(size_t) il];
    const size_t xq_row = kernels::native_q8_1_bytes(n_embd_);

    struct Cached {
        const uint8_t* slot;
        float w;
        int row;
        int e;
    };
    std::vector<CpuExpert> host;
    std::vector<Cached> cached;
    std::vector<int32_t> host_e, host_k;
    std::vector<float> host_rel;
    host.reserve((size_t) n * n_used_);
    cached.reserve((size_t) n * n_used_);
    host_e.reserve((size_t) n * n_used_);
    host_k.reserve((size_t) n * n_used_);
    host_rel.reserve((size_t) n * n_used_);
#if !defined(STRATA_GPU_METAL)
    std::vector<ExpertCard::Job> card2;
#endif
    int ids_of[kDeferMaxRows][kMaxUsed];
    float w_of[kDeferMaxRows][kMaxUsed];
    // Avoid contending on workers_'s mutex with a background deferred batch while routing small decode windows.
    const bool spread = !pending.active && n > 1 && opt_.cache_bias <= 0.f &&
                        route_tmp_.size() >= (size_t) n * 2 * n_expert_;
    const auto route_row = [&](int t) {
        int* ids = ids_of[t];
        float* w = w_of[t];
        if (step_ids_) {
            const size_t from = (size_t) (step_ids_ - h_ids_) + (size_t) t * n_used_;
            std::copy(h_ids_ + from, h_ids_ + from + n_used_, ids);
            std::copy(h_wts_ + from, h_wts_ + from + n_used_, w);
            return;
        }
        const float* scores = h_rl_ + (size_t) t * n_expert_;
        float* tmp = route_tmp_.data() + (size_t) (spread ? t : 0) * 2 * n_expert_;
        if (opt_.cache_bias > 0.f) route_cached(L, il, scores, tok_ ? tok_[t] : -1, ids, w, tmp);
        else route(il, scores, tok_ ? tok_[t] : -1, ids, w, tmp);
    };
    if (spread) workers_->run(n, route_row);
    else for (int t = 0; t < n; ++t) route_row(t);

    for (int t = 0; t < n; ++t) {
        const int* ids = ids_of[t];
        const float* w = w_of[t];
        float w_all = 0.f;
        for (int k = 0; k < n_used_; ++k) w_all += w[k];
        for (int k = 0; k < n_used_; ++k) {
            if (block_pass_ && w[k] == 0.f) continue;
            if (opt_.route_top > 0 && k >= opt_.route_top) {
                ++stats_.tail_experts;
                continue;
            }
            const float rel = w_all > 0.f ? w[k] / w_all : 1.f;
            const int id = ids[k];
            if (id < 0 || id >= n_expert_) continue;
            const size_t e = (size_t) id;
            if (!block_pass_) {
                ++use_[(size_t) il * n_expert_ + e];
                if (n_swap_ > 0) recent_[(size_t) il * n_expert_ + e] += 1.f;
            }
            const float we = L.h_s_down.empty() ? w[k] : w[k] * L.h_s_down[e];
            if (const uint8_t* s = L.slot[e]) {
                cached.push_back({s, we, t, (int) e});
                continue;
            }
            if (const uint8_t* s = aheads ? ahead_of(il, (int) e, read) : nullptr) {
                cached.push_back({s, we, t, (int) e});
                ++stats_.ahead_used;
                continue;
            }
#if !defined(STRATA_GPU_METAL)
            if (const uint8_t* s = ecard_ ? ecard_->slot(il, (int) e) : nullptr) {
                card2.push_back({s, we, t, (int) e});
                continue;
            }
#endif
            host_e.push_back((int32_t) e);
            host_k.push_back(k);
            host_rel.push_back(rel);
            const float gs = L.h_s_gate.empty() ? 1.f : L.h_s_gate[e], us = L.h_s_up.empty() ? 1.f : L.h_s_up[e];
            if (const uint8_t* m = mirror(il, (int) e))
                host.push_back({m, m + L.gu_bytes, m + L.gu2(), we, t, gs, us});
            else
                host.push_back({L.exp_gate + e * L.gu_stride, L.exp_up + e * L.u_stride, L.exp_down + e * L.d_bytes,
                                we, t, gs, us});
        }
    }
    int n_host = (int) host.size();
    if (opt_.skip_weight > 0.f) {
        int kept = 0;
        for (int i = 0; i < n_host; ++i) {
            bool low = true;
            for (int j = 0; j < n_host && low; ++j) low = host_e[(size_t) j] != host_e[(size_t) i] || host_rel[(size_t) j] < opt_.skip_weight;
            if (low) ++stats_.tail_experts;
            else host_e[(size_t) kept] = host_e[(size_t) i], host_k[(size_t) kept] = host_k[(size_t) i], host[(size_t) kept++] = host[(size_t) i];
        }
        n_host = kept;
        host.resize((size_t) n_host);
        host_e.resize((size_t) n_host);
        host_k.resize((size_t) n_host);
    } else if (opt_.tail_skip > 0) {
        int kept = 0;
        for (int i = 0; i < n_host; ++i) {
            bool low = true;
            for (int j = 0; j < n_host && low; ++j) low = host_e[(size_t) j] != host_e[(size_t) i] || host_k[(size_t) j] >= opt_.tail_skip;
            if (low) ++stats_.tail_experts;
            else host_e[(size_t) kept] = host_e[(size_t) i], host_k[(size_t) kept] = host_k[(size_t) i], host[(size_t) kept++] = host[(size_t) i];
        }
        n_host = kept;
        host.resize((size_t) n_host);
        host_e.resize((size_t) n_host);
        host_k.resize((size_t) n_host);
    }
    int own = -1;
    if (aheads && n_host > 0 && !up_busy()) {
        int best = 0, most = 0;
        for (int i = 0; i < n_host; ++i) {
            if (host[(size_t) i].gate != mirror(il, host_e[(size_t) i])) continue;
            int uses = 0;
            for (int q = 0; q < n_host; ++q) uses += host_e[(size_t) q] == host_e[(size_t) i];
            if (uses > most) best = host_e[(size_t) i], most = uses;
        }
        if (most > 0) {
            Ahead& g = ahead_[kAheadGroups];
            uint8_t* slot = stage_ + (size_t) kAheadGroups * ahead_slots_ * ahead_stride_;
            staged_il_ = -1;   // uploading into stage_ invalidates any prompt-staged layer
            ring_il_ = -1;
            drop_ring_next();
            g.il = il;
            g.n = 1;
            g.e[0] = best;
            own = best;
            read |= 1u << kAheadGroups;
            ++stats_.ahead_sent;
            int kept = 0;
            for (int i = 0; i < n_host; ++i) {
                if (host_e[(size_t) i] == best) {
                    cached.push_back({slot, host[(size_t) i].weight, host[(size_t) i].row, best});
                    ++stats_.ahead_used;
                } else {
                    host[(size_t) kept] = host[(size_t) i];
                    host_e[(size_t) kept] = host_e[(size_t) i];
                    host_k[(size_t) kept++] = host_k[(size_t) i];
                }
            }
            n_host = kept;
            host.resize((size_t) n_host);
            host_e.resize((size_t) n_host);
            host_k.resize((size_t) n_host);
        }
    }

    // Attach T-MAC cold-expert bit-plane LUTs before partitioning into immediate vs deferred sets.
    if (cold_lut_active()) {
        for (int i = 0; i < n_host; ++i)
            if (attach_cold_lut(il, host_e[(size_t) i], host[(size_t) i])) ++stats_.tmac_cpu_experts;
    }
    if (!host_dropped_.empty())
        for (int i = 0; i < n_host; ++i) clear_host_dropped(il, (size_t) host_e[(size_t) i]);

    // Partition host misses into immediate vs deferred (defer expert e iff every token here ranks it >= defer_rank).
    std::vector<CpuExpert> host_imm, host_def;
    if (allow_defer_cur && opt_.defer_rank >= 0 && opt_.defer_rank < n_used_) {
        host_imm.reserve((size_t) n_host);
        host_def.reserve((size_t) n_host);
        for (int i = 0; i < n_host; ++i) {
            bool d = true;
            for (int j = 0; j < n_host && d; ++j)
                if (host_e[(size_t) j] == host_e[(size_t) i] && host_k[(size_t) j] < opt_.defer_rank) d = false;
            if (d) host_def.push_back(host[(size_t) i]);
            else host_imm.push_back(host[(size_t) i]);
        }
    } else {
        host_imm = std::move(host);
    }
    const int n_imm = (int) host_imm.size(), n_def = (int) host_def.size();
    const int n_cached = (int) cached.size();
    stats_.gpu_experts += n_cached;
#if !defined(STRATA_GPU_METAL)
    const int n_far = (int) card2.size();
    if (n_far > 0) {
        ecard_->start(L, il, h_x_, n, card2.data(), n_far, limit, gelu_, situ_beta_, situ_lb_);
        stats_.gpu_experts += n_far;
    }
#endif
    stats_.cpu_experts += n_imm;

    const std::function<void()> launch = [&] {
        if (split_) cudaSetDevice(device_);
        if (own >= 0) {
            const Ahead& g = ahead_[kAheadGroups];
            if (ev_free_) ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) ev_free_, 0), "upload ahead");
            ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) g.read, 0), "upload ahead");
            ck(cudaMemcpyAsync(stage_ + (size_t) kAheadGroups * ahead_slots_ * ahead_stride_, mirror(il, own),
                               L.gu2() + L.d_bytes, cudaMemcpyHostToDevice, cs(up_)),
               "upload ahead");
            ck(cudaEventRecord((cudaEvent_t) g.up, cs(up_)), "upload ahead");
            up_last_ = g.up;
        }
        int own_at = n_cached;
        while (own >= 0 && own_at > 0 && cached[(size_t) own_at - 1].e == own) --own_at;
        const size_t ff = (size_t) n_ff_exp_, q8_row = kernels::native_q8_1_bytes(n_ff_exp_);
        const int most = kernels::native_mmvq_slots_wide() ? kSlots : 8;
        const int per = rows_ >= most ? most : rows_ >= 8 ? 8 : 1;
        ScaledRows sum{};
        for (int i0 = 0, m; i0 < n_cached; i0 += m) {
            m = std::min({per, (i0 < own_at ? own_at : n_cached) - i0, kSumRows - i0 % kSumRows});
            if (i0 == own_at)
                ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ahead_[kAheadGroups].up, 0), "upload ahead");
            kernels::MmvqSlots gate_up{}, up{}, down{};
            gate_up.lanes = up.lanes = down.lanes = lane_slots_;
            for (int j = 0; j < m; ++j) {
                const Cached& c = cached[(size_t) (i0 + j)];
                gate_up.w[j] = c.slot;
                gate_up.x[j] = (const uint8_t*) xq_ + (size_t) c.row * xq_row;
                gate_up.y[j] = g_ + (size_t) j * 2 * ff;
                up.w[j] = c.slot + L.gu_bytes;
                up.x[j] = gate_up.x[j];
                up.y[j] = gate_up.y[j] + ff;
                down.w[j] = c.slot + L.gu2();
                down.x[j] = (const uint8_t*) q8_ + (size_t) j * q8_row;
                down.y[j] = d_ + (size_t) ((i0 + j) % kSumRows) * e_row;
            }
            const int gu_rows = L.mixed() ? n_ff_exp_ : 2 * n_ff_exp_;
            const bool one = m > 1 && kernels::native_mmvq_slots((int) L.gu_type, gate_up, m, n_embd_, gu_rows, st_);
            for (int j = 0; j < m && !one; ++j)
                kernels::native_mmvq((int) L.gu_type, gate_up.w[j], gate_up.x[j], gate_up.y[j], n_embd_, gu_rows, 1,
                                     st_);
            if (L.mixed()) {
                const bool one_u = m > 1 && kernels::native_mmvq_slots((int) L.u_type, up, m, n_embd_, n_ff_exp_, st_);
                for (int j = 0; j < m && !one_u; ++j)
                    kernels::native_mmvq((int) L.u_type, up.w[j], up.x[j], up.y[j], n_embd_, n_ff_exp_, 1, st_);
            }
            ExpertScales es = expert_scales(L);
            for (int j = 0; j < m && (es.gate || es.up); ++j) es.e[j] = cached[(size_t) (i0 + j)].e;
            if (situ_beta_ > 0) situ_rows(g_, h_, n_ff_exp_, m, situ_beta_, situ_lb_, st_, nullptr, &es);
            else if (gelu_) geglu_rows(g_, h_, n_ff_exp_, m, st_, &es);
            else swiglu_clamp_rows(g_, h_, n_ff_exp_, m, limit, st_, &es);
            kernels::native_quantize_q8_1(h_, q8_, n_ff_exp_, m, st_);
            if (!(m > 1 && kernels::native_mmvq_slots((int) L.d_type, down, m, n_ff_exp_, n_embd_, st_)))
                for (int j = 0; j < m; ++j)
                    kernels::native_mmvq((int) L.d_type, down.w[j], down.x[j], down.y[j], n_ff_exp_, n_embd_, 1, st_);
            for (int j = 0; j < m; ++j) {
                const Cached& c = cached[(size_t) (i0 + j)];
                const int k = (i0 + j) % kSumRows;
                sum.x[k] = down.y[j];
                sum.acc[k] = fo_ + (size_t) c.row * e_row;
                sum.w[k] = c.w;
                if (k == kSumRows - 1 || i0 + j == n_cached - 1) add_scaled(sum, k + 1, n_embd_, st_);
            }
        }
#if defined(STRATA_GPU_METAL)
        if (opt_.metal_optimize && (n_imm > 0 || n_def > 0))
            ck(gpu::metal::submit(static_cast<gpu::Stream>(st_)), "submitting cached experts");
#endif
        if (ahead_j >= 0) {
            for (int h = 0; h < kAheadGroups; ++h)
                if (read >> h & 1u) ck(cudaEventRecord((cudaEvent_t) ahead_[h].read, cs(st_)), "upload ahead");
            vram_ahead(ahead_j, n, ahead_part);
        }
    };

    // Launch GPU cached experts first when a previous deferred batch is still finishing on workers_, overlapping both.
    bool launched_gpu = false;
    if (pending.active) {
        launch();
        launched_gpu = true;
        defer_finish(pending);
    }

    bool any_imm = false;
    if (n_imm > 0) {
        any_imm = true;
        if (pool_) pool_take(L, il, host_imm.data(), n_imm);
        t0 = Clock::now();
        std::vector<uint8_t> late((size_t) n_imm, 0);
        bool any_late = false;
        if (pool_) {
            pool_queue_reads(L);
            for (int i = 0; i < n_imm; ++i) {
                const size_t v = pool_slot_of(il, host_imm[(size_t) i].gate);
                late[(size_t) i] = v != SIZE_MAX && pool_state_[v].load(std::memory_order_acquire) != 0;
                any_late = any_late || late[(size_t) i];
            }
        }
        const std::function<void(int)> wait = make_pool_wait(L, il, host_imm.data());
        const std::function<void()>* meanwhile =
            (!launched_gpu && (n_cached > 0 || ahead_j >= 0)) ? &launch : nullptr;
        const bool aside = meanwhile && aside_;
        if (aside) aside_->start(*meanwhile);
        try {
            cpu_experts(*workers_, host_imm.data(), n_imm, n, (int) L.gu_type, (int) L.u_type, (int) L.d_type, n_embd_,
                        n_ff_exp_, h_x_, limit, gelu_, h_cpu_, aside ? nullptr : meanwhile,
                        any_late ? late.data() : nullptr, &wait, situ_beta_, situ_lb_);
        } catch (...) {
            if (aside) try {
                    aside_->finish();
                } catch (...) {
                }
            throw;
        }
        if (aside) aside_->finish();
        if (meanwhile) launched_gpu = true;
        pool_reads_.clear();
        stats_.cpu_ms += ms_since(t0);
    }
    if (!launched_gpu) launch();
#if !defined(STRATA_GPU_METAL)
    if (n_far > 0) {
        if (!any_imm) std::fill(h_cpu_, h_cpu_ + (size_t) n * e_row, 0.f);
        ecard_->finish_into(h_cpu_);
        any_imm = true;
    }
#endif
    if (any_imm) moe_add(n);

    // Merge previous layer's deferred sum (now finished and resident in h_cpu_def_[pending.slot]).
    if (pending.active) {
        if (apply_prev) (*apply_prev)();
        else apply_deferred(pending.prev_il, pending.prev_pass, il, h_cpu_def_[pending.slot], pending.rows);
        pending.active = false;
    }

    // Submit current layer's deferred CPU experts asynchronously into the alternate ping-pong buffer.
    if (n_def > 0) {
        if (pool_) {
            pool_take(L, il, host_def.data(), n_def);
            pool_queue_reads(L);
            pool_reads_.clear();
            pending.pinned_slots.clear();
            pending.late.assign((size_t) n_def, 0);
            for (int i = 0; i < n_def; ++i) {
                const size_t v = pool_slot_of(il, host_def[(size_t) i].gate);
                if (v != SIZE_MAX) {
                    if (!pool_pin_[v]) {
                        pool_pin_[v] = 1;
                        pending.pinned_slots.push_back(v);
                    }
                    pending.late[(size_t) i] = pool_state_[v].load(std::memory_order_acquire) != 0;
                }
            }
        } else {
            pending.late.clear();
        }
        const int next_slot = defer_slot_ ^= 1;
        pending.prev_il = il;
        pending.prev_pass = current_pass();
        pending.rows = n;
        pending.slot = next_slot;
        pending.gu_type = (int) L.gu_type;
        pending.u_type = (int) L.u_type;
        pending.d_type = (int) L.d_type;
        pending.limit = limit;
        pending.cpu_ms = 0.0;
        pending.jobs = std::move(host_def);
        pending.x_copy.assign(h_x_, h_x_ + (size_t) n * e_row);
        const bool any_late = std::any_of(pending.late.begin(), pending.late.end(), [](uint8_t v) { return v != 0; });
        if (any_late) pending.wait = make_pool_wait(L, il, pending.jobs.data());
        else pending.wait = nullptr;
        float* const out_buf = h_cpu_def_[next_slot];
        pending.task = [this, &pending, out_buf, any_late] {
            const Clock::time_point ts = Clock::now();
            cpu_experts(*workers_, pending.jobs.data(), (int) pending.jobs.size(), pending.rows, pending.gu_type,
                        pending.u_type, pending.d_type, n_embd_, n_ff_exp_, pending.x_copy.data(), pending.limit,
                        gelu_, out_buf, nullptr, any_late ? pending.late.data() : nullptr,
                        any_late ? &pending.wait : nullptr, situ_beta_, situ_lb_);
            pending.cpu_ms = ms_since(ts);
        };
        pending.active = true;
        stats_.cpu_experts += n_def;
        stats_.deferred_experts += n_def;
        defer_aside_->start(pending.task);
    }

    for (int h = 0; read; ++h, read >>= 1)
        if (read & 1u) ck(cudaEventRecord((cudaEvent_t) ahead_[h].read, cs(st_)), "upload ahead");
    return false;   // immediate share already added via moe_add() above
}

// With every routed expert in VRAM, a few tokens' experts are routed on the card and found there by its picks
// (moe_card()), so a layer never waits for the host.  The cache's slots go to the card again when they changed.
bool Engine::card_moe(int n) {
    const bool bell = bell_on(n);
    if (!(card_routes() || bell) || !d_slots_ || n * n_used_ > card_rows() || opt_.dump) return false;
#if !defined(STRATA_GPU_METAL)
    if (ecard_ && !bell) return false;
#endif
    const bool mirrored = !all_cached() && !bell;   // with the doorbell the misses are the host's, not the mirror's
    const auto far_of = [&](int il, int e) -> void* {
        return layers_[(size_t) il].slot[(size_t) e] ? nullptr : (void*) mirror(il, e);
    };
    const bool include_draft =
        draft_ && !mirrored && (size_t) n_layer_ < layers_.size() && layers_[(size_t) n_layer_].moe;
    const size_t slot_layers = include_draft ? layers_.size() : (size_t) n_layer_;
    bool same = h_slots_.size() == slot_layers * (size_t) n_expert_ && (!mirrored || !h_far_.empty());
    for (int il = lo_; il < hi_ && same; ++il) {
        const Layer& L = layers_[(size_t) il];
        for (int e = 0; e < n_expert_ && same && L.moe; ++e) {
            const size_t i = (size_t) il * n_expert_ + e;
            same = h_slots_[i] == L.slot[(size_t) e] && (!mirrored || h_far_[i] == far_of(il, e));
        }
    }
    if (include_draft && same) {
        const Layer& L = layers_[(size_t) n_layer_];
        for (int e = 0; e < n_expert_ && same; ++e)
            same = h_slots_[(size_t) n_layer_ * n_expert_ + e] == L.slot[(size_t) e];
    }
    if (!same) {
        h_slots_.assign(slot_layers * (size_t) n_expert_, nullptr);
        if (mirrored) h_far_.assign((size_t) n_layer_ * n_expert_, nullptr);
        for (int il = lo_; il < hi_; ++il) {
            if (!layers_[(size_t) il].moe) continue;
            std::copy(layers_[(size_t) il].slot.begin(), layers_[(size_t) il].slot.end(),
                      h_slots_.begin() + (ptrdiff_t) il * n_expert_);
            for (int e = 0; e < n_expert_ && mirrored; ++e) {
                const size_t i = (size_t) il * n_expert_ + e;
                if (!h_slots_[i] && !(h_far_[i] = far_of(il, e))) {   // in neither VRAM nor the mirror
                    h_slots_.clear();
                    h_far_.clear();
                    return false;
                }
            }
        }
        if (include_draft) {
            const Layer& L = layers_[(size_t) n_layer_];
            std::copy(L.slot.begin(), L.slot.end(), h_slots_.begin() + (ptrdiff_t) n_layer_ * n_expert_);
        }
        h2d(d_slots_, h_slots_.data(), h_slots_.size() * sizeof(void*));
        std::vector<void*> z;
        if (d_zslots_) {   // the doorbell's table: a miss reads the expert of zeros (+1 trailing sentinel slot)
            z = h_slots_;
            for (void*& p : z)
                if (!p) p = zero_slot_;
            z.push_back(zero_slot_);
            h2d(d_zslots_, z.data(), z.size() * sizeof(void*));
        }
        if (mirrored) h2d(d_far_, h_far_.data(), h_far_.size() * sizeof(void*));
        sync_st("expert slots");
        slots_moved();
#if defined(STRATA_GPU_METAL)
        ck(gpu::metal::register_indirect(d_slots_, h_slots_.data(), h_slots_.size()), "expert dependencies");
#endif
    }
    return true;
}

// Route and ring the doorbell ahead of moe_shared() so CPU cold experts overlap both moe_shared() and GPU routed
// experts.  Returns true when route_card() + bell_ring() were launched; caller passes pre_rung=true into moe_card().
bool Engine::moe_card_ring(Layer& L, int il, int n, bool defer_active, bool defer_cur) {
#if defined(STRATA_GPU_METAL)
    (void) L, (void) il, (void) n, (void) defer_active, (void) defer_cur;
    return false;
#else
    if (!bell_ || n < 1 || L.card == 0) return false;
    if (!kernels::native_mmvq_ids_supported((int) L.gu_type) || !kernels::native_mmvq_ids_supported((int) L.u_type) ||
        !kernels::native_mmvq_ids_supported((int) L.d_type) || !route_card(il, n, d_ids_, d_wts_)) {
        L.card = 0;
        return false;
    }
    L.card = 1;
    const int rr = n * n_used_;
    const void* const* table = d_slots_ + (size_t) il * n_expert_;
    if (!block_pass_) count_picks(d_ids_, rr, n_expert_, d_use_ + (size_t) il * n_expert_, st_);
    const int skip_from = opt_.tail_skip > 0 ? opt_.tail_skip : n_used_;
    if (defer_active) {
        const int defer_from = defer_cur ? std::min(opt_.defer_rank, n_used_) : n_used_;
        bell_ring_defer(table, d_ids_, d_wts_, n_expert_, n_used_, skip_from, defer_from, il, xn_, h_x_def_[0],
                        h_x_def_[1], n_embd_, h_bell_, d_bell_seq_, st_, n);
    } else if (bell_chunk_rows_ > 0 && n > bell_chunk_rows_ && h_bell2_ && d_bell_seq2_) {
        const int c0 = bell_chunk_rows_, c1 = n - c0;
        bell_ring(table, d_ids_, d_wts_, n_expert_, n_used_, skip_from, il, xn_, h_x_, n_embd_, h_bell_, d_bell_seq_,
                  st_, c0);
        bell_ring(table, d_ids_ + (size_t) c0 * n_used_, d_wts_ + (size_t) c0 * n_used_, n_expert_, n_used_, skip_from,
                  il, xn_ + (size_t) c0 * n_embd_, h_x_ + (size_t) c0 * n_embd_, n_embd_, h_bell2_, d_bell_seq2_, st_,
                  c1);
    } else {
        bell_ring(table, d_ids_, d_wts_, n_expert_, n_used_, skip_from, il, xn_, h_x_, n_embd_, h_bell_, d_bell_seq_,
                  st_, n);
    }
    if (!recording_ || direct_) bell_pending_ = true;
    return true;
#endif
}

// moe()'s launches for a few tokens whose experts are all in VRAM, with the card's picks for the host's: routed on
// the card, an expert's slot read from d_slots_ by its pick.  False, with nothing launched: this layer is routed
// on the host, or its formats have no kernel for picks on the card.
bool Engine::moe_card(Layer& L, int il, int n, bool defer_active, int prev_il, int prev_pass, bool defer_cur,
                      bool pre_rung) {
    if (!pre_rung) {
        if (L.card == 0) return false;
        if (!kernels::native_mmvq_ids_supported((int) L.gu_type) ||
            !kernels::native_mmvq_ids_supported((int) L.u_type) ||
            !kernels::native_mmvq_ids_supported((int) L.d_type) || !route_card(il, n, d_ids_, d_wts_)) {
            L.card = 0;
            return false;
        }
        L.card = 1;
    }
    const int rr = n * n_used_;
    const void* const* table = d_slots_ + (size_t) il * n_expert_;
    [[maybe_unused]] const bool rings = bell_ && n >= 1;
#if !defined(STRATA_GPU_METAL)
    if (rings) {   // the doorbell: the misses to the host / second card, a token's place under --tail-skip's
        if (!pre_rung) {
            if (!block_pass_) count_picks(d_ids_, rr, n_expert_, d_use_ + (size_t) il * n_expert_, st_);
            const int skip_from = opt_.tail_skip > 0 ? opt_.tail_skip : n_used_;
            if (defer_active) {
                const int defer_from = defer_cur ? std::min(opt_.defer_rank, n_used_) : n_used_;
                bell_ring_defer(table, d_ids_, d_wts_, n_expert_, n_used_, skip_from, defer_from, il, xn_, h_x_def_[0],
                                h_x_def_[1], n_embd_, h_bell_, d_bell_seq_, st_, n);
            } else if (bell_chunk_rows_ > 0 && n > bell_chunk_rows_ && h_bell2_ && d_bell_seq2_) {
                const int c0 = bell_chunk_rows_, c1 = n - c0;
                bell_ring(table, d_ids_, d_wts_, n_expert_, n_used_, skip_from, il, xn_, h_x_, n_embd_, h_bell_,
                          d_bell_seq_, st_, c0);
                bell_ring(table, d_ids_ + (size_t) c0 * n_used_, d_wts_ + (size_t) c0 * n_used_, n_expert_, n_used_,
                          skip_from, il, xn_ + (size_t) c0 * n_embd_, h_x_ + (size_t) c0 * n_embd_, n_embd_, h_bell2_,
                          d_bell_seq2_, st_, c1);
            } else {
                bell_ring(table, d_ids_, d_wts_, n_expert_, n_used_, skip_from, il, xn_, h_x_, n_embd_, h_bell_,
                          d_bell_seq_, st_, n);
            }
            if (!recording_ || direct_) bell_pending_ = true;
        }
        table = d_zslots_ + (size_t) il * n_expert_;
    } else if (!all_cached()) {   // card_far_: the experts it lacks, from the mirror into the staging buffer first
        staged_il_ = -1;
        ring_il_ = -1;
        if (!recording_) drop_ring_next();
        else {
            ring_next_il_ = -1;
            next_up_il_ = -1;
        }
        far_plan(table, d_far_ + (size_t) il * n_expert_, d_ids_, rr, n_expert_, stage_, ahead_stride_, d_tab_,
                 d_fetch_, d_nfetch_, st_);
        far_pull(d_fetch_, d_nfetch_, rr, (L.gu2() + L.d_bytes + 15) / 16 * 16, st_);
        if (!block_pass_) count_picks(d_ids_, rr, n_expert_, d_use_ + (size_t) il * n_expert_, st_);   // follow()
        table = d_tab_;
    }
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    bool fused_done = false;
    if (L.mxfp8_slots && !(situ_beta_ > 0) && n >= 1 && n <= 16 && mxfp8_dec_x_ && mxfp8_dec_h_) {
        moe_mxfp8::quantize_act_f32(xn_, n, n_embd_, n_embd_, mxfp8_dec_x_, st_);
        moe_mxfp8::DecodeArgs gu{};
        gu.table = table;
        gu.ids = d_ids_;
        gu.w_off = 0;
        gu.up_off = L.mxfp8_gu_bytes;
        gu.act = mxfp8_dec_x_;
        gu.act_rows = n;
        gu.dst = h_;
        gu.ld_dst = n_ff_exp_;
        gu.n_tok = n;
        gu.n_used = n_used_;
        gu.w_rows = n_ff_exp_;
        gu.w_cols = n_embd_;
        gu.per_tok_act = true;
        gu.swiglu = true;
        gu.gelu = gelu_;
        gu.clamp_limit = clamp_exp_[(size_t) il];
        if (moe_mxfp8::run_decode(gu, st_)) {
            moe_mxfp8::quantize_act_f32(h_, rr, n_ff_exp_, n_ff_exp_, mxfp8_dec_h_, st_);
            moe_mxfp8::DecodeArgs dn{};
            dn.table = table;
            dn.ids = d_ids_;
            dn.w_off = 2 * L.mxfp8_gu_bytes;
            dn.act = mxfp8_dec_h_;
            dn.act_rows = rr;
            dn.dst = d_;
            dn.ld_dst = n_embd_;
            dn.n_tok = n;
            dn.n_used = n_used_;
            dn.w_rows = n_embd_;
            dn.w_cols = n_ff_exp_;
            dn.per_tok_act = false;
            dn.swiglu = false;
            fused_done = moe_mxfp8::run_decode(dn, st_);
            moe_left_scale_ = nullptr;
        }
    }
    if (!fused_done && poly_moe_fused_enabled() && !L.mixed() && !(situ_beta_ > 0) && !gelu_ &&
        poly_moe_fused_supported((int) L.gu_type, (int) L.d_type, n_embd_, n_ff_exp_)) {
        const ExpertScales es = expert_scales(L, d_ids_);
        moe_left_scale_ = moe_sum_later(n) && !L.h_s_down.empty() ? fp(L.s_down) : nullptr;
        if (!L.h_s_down.empty() && !moe_left_scale_) expert_weights(d_wts_, fp(L.s_down), d_ids_, rr, st_);
        PolyMoeFusedArgs fa;
        fa.table = table;
        fa.ids = d_ids_;
        fa.up_off = L.gu_bytes;
        fa.down_off = L.gu2();
        fa.xq = xq_;
        fa.hq = q8_;
        fa.out = d_;
        fa.grp_buf = d_grp_;
        fa.gate_scale = es.gate;
        fa.up_scale = es.up;
        fa.clamp_limit = clamp_exp_[(size_t) il];
        fa.n_tok = n;
        fa.n_used = n_used_;
        fa.n_embd = n_embd_;
        fa.n_ff = n_ff_exp_;
        fused_done = poly_moe_fused_run((int) L.gu_type, (int) L.d_type, fa, st_);
    }
    if (!fused_done)
#endif
    {
    const size_t xq_row = kernels::native_q8_1_bytes(n_embd_), ff = (size_t) n_ff_exp_;
#if defined(STRATA_GPU_METAL)
    // On Metal with 256-expert MoE, n<=2 has <3% duplicate experts (not worth the extra group pass + barrier).
    void* const grp = (n > 2 && rr <= 64 && d_grp_) ? d_grp_ : nullptr;
#else
    void* const grp = (n > 1 && rr <= 64 && d_grp_) ? d_grp_ : nullptr;
#endif
    if (grp) kernels::native_mmvq_ids_group(d_ids_, rr, grp, st_);
    // a mixed layer's gate and up are each a matrix of n_ff rows of its own type, up's into the second half
    const kernels::MmvqIds gate_up{table, d_ids_, 0, xq_, xq_row, n_used_, g_, 2 * ff, lane_slots_, grp, grp != nullptr};
    kernels::native_mmvq_ids((int) L.gu_type, gate_up, rr, n_embd_, L.mixed() ? n_ff_exp_ : 2 * n_ff_exp_, st_);
    if (L.mixed()) {
        const kernels::MmvqIds up{table, d_ids_, L.gu_bytes, xq_, xq_row, n_used_, g_ + ff, 2 * ff, lane_slots_, grp,
                                  grp != nullptr};
        kernels::native_mmvq_ids((int) L.u_type, up, rr, n_embd_, n_ff_exp_, st_);
    }
    const ExpertScales es = expert_scales(L, d_ids_);
#if !defined(STRATA_GPU_METAL)
    const bool fused_swiglu_q8 = swiglu_q8_ && !(situ_beta_ > 0) && !gelu_ && (n_ff_exp_ % 32 == 0);
#endif
    // SiTU's rows come out quantized too (situ_rows()), the bytes native_quantize_q8_1() gives them
    bool fused_q8 = false;
    if (situ_beta_ > 0) {
        situ_rows(g_, h_, n_ff_exp_, rr, situ_beta_, situ_lb_, st_, q8_, &es);
        fused_q8 = true;
    } else if (gelu_) {
        geglu_rows(g_, h_, n_ff_exp_, rr, st_, &es);
    } else {
#if defined(STRATA_GPU_METAL)
        if ((!std::isfinite(clamp_exp_[(size_t) il]) || clamp_exp_[(size_t) il] <= 0.f) &&
            L.h_s_gate.empty() && L.h_s_up.empty() && (n_ff_exp_ % 32 == 0)) {
            swiglu_rows_quantize_q8_1(g_, q8_, n_ff_exp_, rr, st_);
            fused_q8 = true;
        } else
#else
        if (fused_swiglu_q8) {
            swiglu_clamp_q8_rows(g_, q8_, n_ff_exp_, rr, clamp_exp_[(size_t) il], st_, &es);
            fused_q8 = true;
        } else
#endif
        swiglu_clamp_rows(g_, h_, n_ff_exp_, rr, clamp_exp_[(size_t) il], st_, &es);
    }
    // the down product's scales on the weights; a family that sums the experts later multiplies them there
    moe_left_scale_ = moe_sum_later(n) && !L.h_s_down.empty() ? fp(L.s_down) : nullptr;
    if (!L.h_s_down.empty() && !moe_left_scale_) expert_weights(d_wts_, fp(L.s_down), d_ids_, rr, st_);
    if (!fused_q8) kernels::native_quantize_q8_1(h_, q8_, n_ff_exp_ * rr, 1, st_);   // the rows back to back, as one vector
    const kernels::MmvqIds down{table, d_ids_, L.gu2(), q8_, kernels::native_q8_1_bytes(n_ff_exp_), 1, d_,
                                (size_t) n_embd_, lane_slots_, grp, grp != nullptr};
    kernels::native_mmvq_ids((int) L.d_type, down, rr, n_ff_exp_, n_embd_, st_);
    }
    if (moe_sum_later(n)) moe_left_ = true;
    else moe_sum(d_, d_wts_, fo_, n_embd_, n_used_, n, st_);
#if !defined(STRATA_GPU_METAL)
    if (rings) {
        if (defer_active) {
            bell_apply_deferred(prev_il, prev_pass, il, n);
        } else if (bell_chunk_rows_ > 0 && n > bell_chunk_rows_ && h_bell2_ && d_bell_seq2_) {
            const int c0 = bell_chunk_rows_, c1 = n - c0;
            bell_add(h_bell_, d_bell_seq_, h_cpu_, fo_, c0 * n_embd_, st_);
            bell_add(h_bell2_, d_bell_seq2_, h_cpu_ + (size_t) c0 * n_embd_, fo_ + (size_t) c0 * n_embd_,
                     c1 * n_embd_, st_);
        } else {
            bell_add(h_bell_, d_bell_seq_, h_cpu_, fo_, n * n_embd_, st_);   // (bells(): no sum later then)
        }
    }
#endif
    return true;
}

bool Engine::bell_on(int n) const {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    (void) n;
    return false;
#else
    if (!bell_retain_ && started_all_cached_) return false;
    const char* v = std::getenv("STRATA_POLY_BELL");
    const bool bell_pool_force = v && std::strcmp(v, "pool") == 0;
    const bool bell_pool_off = v && std::strcmp(v, "nopool") == 0;
    const int max_rows = bell_multi_ ? std::min(kBellMaxRows, kStageRows - 1) : kCpuRows;
    const int max_jobs = bell_multi_ ? bell_cap_jobs_ : std::min(kBellJobs, card_rows());
    const bool multi_ok = (in_step_ || ecard_ || bell_multi_) && n >= 1 && n <= max_rows;
    const bool optin = bell_multi_ || bell_optin();
    const bool pool_ok = !pool_ || ecard_ || optin || bell_pool_force || (!pool_uncached_ && !bell_pool_off);
    const bool filter_ok = !optin || (opt_.skip_weight == 0.f && opt_.route_top == 0);
    const int chunk_rows = std::max(1, kBellJobs / std::max(1, n_used_));
    const bool dual_ok = (n * n_used_ <= kBellJobs) || (h_bell2_ != nullptr && !ecard_ && n <= 2 * chunk_rows);
    return (n == 1 || multi_ok) && n * n_used_ <= max_jobs && dual_ok && h_bell_ && !all_cached() && !card_far_ &&
           pool_ok && filter_ok && (!split_ || split_elastic_) && !block_pass_ && !opt_.dump &&
           (opt_.cache_bias <= 0.f || card_cache_bias());
#endif
}

// card_moe(1)'s test without its side effects: the doorbell, the card's slot table, no --expert-gpu.  With
// --cache-bias, only architectures whose route_card() applies the cache bias (card_cache_bias()).
bool Engine::picks_like_alone() const {
    bool on = h_wts_ && bell_on(1) && d_slots_ && n_used_ <= card_rows() && !opt_.dump &&
              (opt_.cache_bias <= 0.f || card_cache_bias());
#if !defined(STRATA_GPU_METAL)
    on = on && !ecard_;
#endif
    return on;
}

// A layer that card_moe() found it cannot route (L.card == 0) is routed on the host alone too.  One it has not tried
// yet (L.card == -1) counts as the card's only where its types have the card's pick kernels, as moe_card() would find.
bool Engine::picks_like_alone(const Layer& L) const {
    return L.card == 1 || (L.card == -1 && kernels::native_mmvq_ids_supported((int) L.gu_type) &&
                           kernels::native_mmvq_ids_supported((int) L.u_type) &&
                           kernels::native_mmvq_ids_supported((int) L.d_type));
}

// The doorbell's host side, after a token's launches: each ring is a layer's experts that the card lacks, computed by
// the workers as moe() computes its CPU experts (the token's input in h_x_, their sum into h_cpu_) and answered, until
// the card is past the token's last launch.  Here, not on threads of its own: the token's launches are all handed
// over by then, and this thread would wait for the card anyway.
void Engine::bell_serve() {
#if !defined(STRATA_GPU_METAL)
    ck(cudaEventRecord((cudaEvent_t) ev_bell_, cs(st_)), "the doorbell");
#if defined(STRATA_USE_HIP)
    // Under WSL2 (dxg) HIP may hold launches back until the host makes another HIP call: a launch followed only by
    // a look at host memory was not submitted within 2 s in 32 of 40 tries on an RX 9070 XT, and one hipStreamQuery
    // after it was enough.  This query is that call; the loop's queries go on making them.
    (void) cudaStreamQuery(cs(st_));
#endif
    // A minute with neither a ring nor the card's end (a ring this thread never sees, a launch never submitted): the
    // card's waits end as on a failed job, and the call throws, where the process hung before.
    Clock::time_point moved = Clock::now();
    for (unsigned spins = 0;; ++spins) {
        const uint32_t r = h_bell_->ring;
        if (r != bell_seen_) {
            std::atomic_thread_fence(std::memory_order_acquire);
            if (bell_defer_) {
                uint32_t next_r = bell_seen_ + 1;
                if (next_r == 0) next_r = 1;
                bell_seen_ = next_r;
                try {
                    bell_job_defer(next_r);
                } catch (...) {
                    bell_unwind();
                    throw;
                }
                moved = Clock::now();
                continue;
            }
            bell_seen_ = r;
            bool async_ack = false;
            try {
                async_ack = bell_job(r);
            } catch (...) {
                bell_unwind();   // the card's waits end; what it adds is spoiled, and the call throws
                throw;
            }
            if (!async_ack) {
                std::atomic_thread_fence(std::memory_order_release);
                h_bell_->ack = r;
            }
            moved = Clock::now();
            continue;
        }
        if (h_bell2_) {
            const uint32_t r2 = h_bell2_->ring;
            if (r2 != bell_seen2_) {
                std::atomic_thread_fence(std::memory_order_acquire);
                bell_seen2_ = r2;
                const size_t off = (size_t) bell_chunk_rows_ * (size_t) n_embd_;
                bool async_ack = false;
                try {
                    async_ack = bell_job_one(h_bell2_, r2, h_x_ + off, h_cpu_ + off);
                } catch (...) {
                    bell_unwind();
                    throw;
                }
                if (!async_ack) {
                    std::atomic_thread_fence(std::memory_order_release);
                    h_bell2_->ack = r2;
                }
                moved = Clock::now();
                continue;
            }
        }
        const cudaError_t q = cudaEventQuery((cudaEvent_t) ev_bell_);
        if (q == cudaSuccess) {
            bell_pending_ = false;
            return;
        }
        if (q != cudaErrorNotReady) {
            bell_pending_ = false;
            ck(q, "the doorbell");
        }
        if (spins % 4096 == 0 && Clock::now() - moved > std::chrono::seconds(60)) {
            bell_unwind();
            throw std::runtime_error("the doorbell: no ring and no end from the card in 60 s");
        }
        strata_cpu_pause();
    }
#endif
}

// The card's waits on the bell end at once (abort): what it adds is spoiled.  Then the bell as the card left it.
void Engine::bell_unwind() {
#if !defined(STRATA_GPU_METAL)
    if (!h_bell_) {
        bell_pending_ = false;
        return;
    }
    h_bell_->abort = 1;
    if (h_bell2_) h_bell2_->abort = 1;
    std::atomic_thread_fence(std::memory_order_release);
    if (st_) cudaStreamSynchronize(cs(st_));
    if (ecard_) ecard_->sync();
    if (d_bell_seq_) {
        if (st_) {
            cudaMemsetAsync(d_bell_seq_ + 1, 0, 3 * sizeof(uint32_t), cs(st_));
            if (d_bell_seq2_) cudaMemsetAsync(d_bell_seq2_ + 1, 0, 3 * sizeof(uint32_t), cs(st_));
            cudaStreamSynchronize(cs(st_));
        } else {
            cudaMemset(d_bell_seq_ + 1, 0, 3 * sizeof(uint32_t));
            if (d_bell_seq2_) cudaMemset(d_bell_seq2_ + 1, 0, 3 * sizeof(uint32_t));
        }
    }
    h_bell_->abort = 0;
    if (h_bell2_) h_bell2_->abort = 0;
    std::atomic_thread_fence(std::memory_order_release);
    bell_seen_ = h_bell_->ring;
    h_bell_->ack = bell_seen_;
    h_bell_->ack_def = bell_seen_;
    if (h_bell2_) {
        bell_seen2_ = h_bell2_->ring;
        h_bell2_->ack = bell_seen2_;
        h_bell2_->ack_def = bell_seen2_;
    }
    bell_pending_ = false;
#endif
}

std::function<void(int)> Engine::make_pool_wait(const Layer& WL, int wil, const CpuExpert* jobs) {
    return [this, &WL, wil, jobs](int j) {
        const size_t v = pool_slot_of(wil, jobs[j].gate);
        if (v == SIZE_MAX) return;
        uint8_t st;
        while ((st = pool_state_[v].load(std::memory_order_acquire)) != 0) {
            if (st == 2 && pool_state_[v].compare_exchange_strong(st, 3)) {
                const size_t x = (size_t) pool_who_[v], e = x % (size_t) n_expert_;
                PoolRead r{e, (int32_t) v, false};
                pool_read(WL, r);
                if (!r.ok) {
                    uint8_t* p = pool_at(v);
                    std::memcpy(p, WL.exp_gate + e * WL.gu_stride, WL.gu_bytes);
                    std::memcpy(p + WL.gu_bytes, WL.exp_up + e * WL.u_stride, WL.u_bytes);
                    std::memcpy(p + WL.gu2(), WL.exp_down + e * WL.d_bytes, WL.d_bytes);
                }
                pool_state_[v].store(0, std::memory_order_release);
                break;
            }
            if (!pool_help()) std::this_thread::yield();
        }
    };
}

void Engine::run_cpu_experts_pool(const Layer& L, int il, CpuExpert* host, int n_host, int rows, const float* hx,
                                  float* out) {
    uint8_t late[kBellJobs];
    bool any_late = false;
    std::function<void(int)> wait;
    if (pool_) {
        pool_take(L, il, host, n_host);
        pool_queue_reads(L);
        pool_reads_.clear();
        for (int i = 0; i < n_host; ++i) {
            const size_t v = pool_slot_of(il, host[i].gate);
            late[i] = v != SIZE_MAX && pool_state_[v].load(std::memory_order_acquire) != 0;
            any_late = any_late || late[i];
        }
        if (any_late) wait = make_pool_wait(L, il, host);
    }
    cpu_experts(*workers_, host, n_host, rows, (int) L.gu_type, (int) L.u_type, (int) L.d_type, n_embd_, n_ff_exp_, hx,
                clamp_exp_[(size_t) il], gelu_, out, nullptr, any_late ? late : nullptr, any_late ? &wait : nullptr,
                situ_beta_, situ_lb_);
}

void Engine::sync_st(const char* what) {
    if (bell_pending_) bell_serve();
    if (st_) ck(cudaStreamSynchronize(cs(st_)), what);
}

void Engine::bell_job_defer(uint32_t seq) {
#if !defined(STRATA_GPU_METAL)
    const BellDeferSlot& ds = h_bell_->dslot[seq & 1u];
    const int il = ds.layer;
    const int n_imm = std::clamp<int>(ds.n_imm, 0, kBellJobs);
    const int n_def = std::clamp<int>(ds.n_def, 0, kBellJobs - n_imm);
    const int rows = std::clamp<int>(ds.rows, 1, std::min(rows_, kStageRows));
    if (il < 0 || (size_t) il >= layers_.size()) {
        if (n_imm > 0) std::memset(h_cpu_, 0, (size_t) rows * n_embd_ * sizeof(float));
        std::atomic_thread_fence(std::memory_order_release);
        h_bell_->ack = seq;
        if (n_def > 0) std::memset(h_cpu_def_[seq & 1u], 0, (size_t) rows * n_embd_ * sizeof(float));
        std::atomic_thread_fence(std::memory_order_release);
        h_bell_->ack_def = seq;
        return;
    }
    const Layer& L = layers_[(size_t) il];
    const float* const hx = h_x_def_[seq & 1u];
    // Defensive guard against any out-of-range/sentinel expert id (e.g. n_expert_): indexing mirror()/h_s_*/exp_*
    // past n_expert_ would read out of bounds (#418, #483).
    const auto fill_job = [&](int j, CpuExpert& out) -> bool {
        const int id = ds.e[j];
        const int row = ds.row[j];
        if (id < 0 || id >= n_expert_ || row < 0 || row >= rows) return false;
        const size_t e = (size_t) id;
        const float w = L.h_s_down.empty() ? ds.w[j] : ds.w[j] * L.h_s_down[e];
        const float gs = L.h_s_gate.empty() ? 1.f : L.h_s_gate[e], us = L.h_s_up.empty() ? 1.f : L.h_s_up[e];
        if (const uint8_t* m = mirror(il, (int) e))
            out = {m, m + L.gu_bytes, m + L.gu2(), w, row, gs, us};
        else
            out = {L.exp_gate + e * L.gu_stride, L.exp_up + e * L.u_stride, L.exp_down + e * L.d_bytes, w, row, gs, us};
        if (cold_lut_active() && attach_cold_lut(il, (int) e, out)) ++stats_.tmac_cpu_experts;
        clear_host_dropped(il, e);
        return true;
    };
    if (n_imm > 0) {
        CpuExpert imm[kBellJobs];
        int n_imm_ok = 0;
        for (int j = 0; j < n_imm; ++j) {
            CpuExpert c{};
            if (fill_job(j, c)) imm[n_imm_ok++] = c;
        }
        if (n_imm_ok > 0) {
            const Clock::time_point t0 = Clock::now();
            run_cpu_experts_pool(L, il, imm, n_imm_ok, rows, hx, h_cpu_);
            stats_.cpu_ms += ms_since(t0);
            stats_.cpu_experts += n_imm_ok;
            stats_.gpu_experts -= n_imm_ok;
        } else {
            // The GPU will still add h_cpu_ when seq[1] != 0: zero it so stale output from an earlier layer is not added.
            std::memset(h_cpu_, 0, (size_t) rows * n_embd_ * sizeof(float));
        }
    }
    // Release the GPU immediately so it advances to layer_tail(il) + layer_head(il+1) while we compute n_def below.
    std::atomic_thread_fence(std::memory_order_release);
    h_bell_->ack = seq;
    if (n_def > 0) {
        CpuExpert def[kBellJobs];
        int n_def_ok = 0;
        for (int j = 0; j < n_def; ++j) {
            CpuExpert c{};
            if (fill_job(n_imm + j, c)) def[n_def_ok++] = c;
        }
        if (n_def_ok > 0) {
            const Clock::time_point t1 = Clock::now();
            run_cpu_experts_pool(L, il, def, n_def_ok, rows, hx, h_cpu_def_[seq & 1u]);
            stats_.cpu_ms += ms_since(t1);
            stats_.cpu_experts += n_def_ok;
            stats_.gpu_experts -= n_def_ok;
            stats_.deferred_experts += n_def_ok;
        } else {
            std::memset(h_cpu_def_[seq & 1u], 0, (size_t) rows * n_embd_ * sizeof(float));
        }
    }
    std::atomic_thread_fence(std::memory_order_release);
    h_bell_->ack_def = seq;
#else
    (void) seq;
#endif
}

bool Engine::bell_job(uint32_t seq) { return bell_job_one(h_bell_, seq, h_x_, h_cpu_); }

bool Engine::bell_job_one(ExpertBell* bell, uint32_t seq, const float* hx, float* hcpu) {
    const int il = bell->layer, n = std::clamp<int>(bell->n, 0, kBellJobs);
    const int rows = std::clamp<int>(bell->rows, 1, rows_);
    if (il < 0 || (size_t) il >= layers_.size()) {
        std::memset(hcpu, 0, (size_t) rows * n_embd_ * sizeof(float));
        return false;
    }
    const Layer& L = layers_[(size_t) il];
    CpuExpert host[kBellJobs];
    int n_host = 0;
#if !defined(STRATA_GPU_METAL)
    ExpertCard::Job card2[kBellJobs];
    int n_far = 0;
#endif
    for (int j = 0; j < n; ++j) {
        const int id = bell->e[j];
        const int row = bell->row[j];
        if (id < 0 || id >= n_expert_ || row < 0 || row >= rows) continue;
        const size_t e = (size_t) id;
        const float w = L.h_s_down.empty() ? bell->w[j] : bell->w[j] * L.h_s_down[e];   // NVFP4's down scale
#if !defined(STRATA_GPU_METAL)
        if (const uint8_t* s = ecard_ ? ecard_->slot(il, (int) e) : nullptr) {
            card2[n_far++] = {s, w, row, (int) e};
            continue;
        }
#endif
        const float gs = L.h_s_gate.empty() ? 1.f : L.h_s_gate[e], us = L.h_s_up.empty() ? 1.f : L.h_s_up[e];
        if (const uint8_t* m = mirror(il, (int) e))
            host[n_host++] = {m, m + L.gu_bytes, m + L.gu2(), w, row, gs, us};
        else
            host[n_host++] = {L.exp_gate + e * L.gu_stride, L.exp_up + e * L.u_stride, L.exp_down + e * L.d_bytes, w,
                              row, gs, us};
        if (cold_lut_active() && attach_cold_lut(il, (int) e, host[n_host - 1])) ++stats_.tmac_cpu_experts;
        clear_host_dropped(il, e);
    }
#if !defined(STRATA_GPU_METAL)
    if (n_far > 0 && n_host == 0) {
        ecard_->start(L, il, hx, rows, card2, n_far, clamp_exp_[(size_t) il], gelu_, situ_beta_, situ_lb_, hcpu, bell,
                      seq);
        return true;
    }
    if (n_far > 0)
        ecard_->start(L, il, hx, rows, card2, n_far, clamp_exp_[(size_t) il], gelu_, situ_beta_, situ_lb_);
#else
    (void) seq;
#endif
    const Clock::time_point t0 = Clock::now();
    if (n_host > 0) {
        run_cpu_experts_pool(L, il, host, n_host, rows, hx, hcpu);
        stats_.cpu_ms += ms_since(t0);
        stats_.cpu_experts += n_host;
        stats_.gpu_experts -= n_host;   // run() counted every pick of the token as the card's
    } else {
        std::memset(hcpu, 0, (size_t) rows * n_embd_ * sizeof(float));
    }
#if !defined(STRATA_GPU_METAL)
    if (n_far > 0) ecard_->finish_into(hcpu);
#endif
    return false;
}

bool Engine::mapped_expert(int il, size_t e) const {
    return (!pool_ && (!pool_uncached_ || opt_.ram_experts_mib < 0)) ||
           (!kept_.empty() && kept_[(size_t) il * n_expert_ + e]);
}

// m experts from the mapped file into the staging buffer: gate and up of each back to back from the start, the
// downs after them.  The two pinned buffers take turns, so the workers fill one while the other uploads.  `alone`:
// stagers_ fill them, while the workers compute experts.
void Engine::stage(const Layer& L, const int32_t* experts, int m, void* stream, bool alone, size_t at) {
    uint8_t* const sb = stage_ + at;   // stage_ring: the half of the buffer the round goes to
    staged_il_ = -1;   // whatever the buffer held
    if (!ring_staging_) {   // (the ring's own copies keep what the halves hold)
        ring_il_ = -1;
        if (ring_next_il_ >= 0) {   // STRATA_POLY_STAGE_NEXT: the next layer's copies are in before this one overwrites them
            for (int k = 0; k < ring_next_rounds_; ++k)
                ck(cudaStreamWaitEvent(cs(stream),
                                       (cudaEvent_t) ev_slot_ready_[(ring_next_base_ + (unsigned) k) & 1u], 0),
                   "expert staging");
            ring_next_il_ = -1;
        }
        if (next_up_il_ >= 0) {
            if (stream != up_ && ev_ahead_)
                ck(cudaStreamWaitEvent(cs(stream), (cudaEvent_t) ev_ahead_, 0), "expert staging");
            next_up_il_ = -1;
        }
    }
    for (Ahead& g : ahead_) {   // vram_ahead()'s groups go, once their uploads and calls that read them are done
        if (g.il < 0) continue;
        if (stream != up_ && g.up) ck(cudaStreamWaitEvent(cs(stream), (cudaEvent_t) g.up, 0), "expert staging");
        if (g.read) ck(cudaStreamWaitEvent(cs(stream), (cudaEvent_t) g.read, 0), "expert staging");
        g.il = -1;
    }
    const size_t step = L.gu_step, down_at = pad((size_t) m * step);
#if defined(STRATA_GPU_METAL)
    if (uint8_t* const dst = static_cast<uint8_t*>(gpu::host_view(sb))) {
        ck(cudaStreamSynchronize(cs(stream)), "expert staging");
        const int il = (int) (&L - layers_.data());
        if (!host_dropped_.empty())
            for (int j = 0; j < m; ++j) clear_host_dropped(il, (size_t) experts[j]);
        const auto put = [&](void* to, const void* src, size_t bytes) {
            if (stream_stage_) stage_copy_streaming(to, src, bytes);
            else std::memcpy(to, src, bytes);
        };
        const auto copy = [&](int i) {
            const size_t j = (size_t) i / 3, e = (size_t) experts[j];
            const uint8_t* in = pool_has(il, (int) e);
            const bool mapped = (!pool_ && opt_.ram_experts_mib < 0 && !bounded_pinned_) ||
                                (!kept_.empty() && kept_[(size_t) il * n_expert_ + e]);
            const auto get = [&](uint8_t* to, const uint8_t* src, size_t n, size_t off) {
                if (in) put(to, in + off, n);
                else if (mapped || !read_file(to, src, n)) put(to, src, n);
            };
            if (i % 3 == 0) get(dst + j * step, L.exp_gate + e * L.gu_stride, L.gu_bytes, 0);
            else if (i % 3 == 1) get(dst + j * step + L.gu_bytes, L.exp_up + e * L.u_stride, L.u_bytes, L.gu_bytes);
            else get(dst + down_at + j * L.d_bytes, L.exp_down + e * L.d_bytes, L.d_bytes, L.gu2());
        };
        if (m > 0) (alone ? *stagers_ : *workers_).run(3 * m, copy);
        std::memset(dst + down_at + (size_t) m * L.d_bytes, 0, kTail);
        std::atomic_thread_fence(std::memory_order_release);
        return;
    }
#else
    if (!mirror_of_.empty()) {
        const int il = (int) (&L - layers_.data());
        // The copy ahead of the routing runs beside the layer's work, where the gather's blocks, waiting on the bus,
        // held SMs that work needed (DeepSeek V4 Flash's moe_sum took 9 times as long beside it): the copy engines
        // take that one.
        const bool dma = stream == up_;
        GatherPiece* q = dma ? nullptr : gather_slot();
        int k = 0;
        const auto piece = [&](const void* src, void* dst, size_t n) {
            if (!dma && (((uintptr_t) src | (uintptr_t) dst) % 16) == 0 && n % 16 == 0) q[k++] = {src, dst, n, 0};
            else ck(cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, cs(stream)), "expert staging");
            stats_.htod_bytes += (int64_t) n;
            ++stats_.htod_count;
        };
        stage_rest_.clear();
        for (int j = 0; j < m; ++j) {
            const uint8_t* src = mirror(il, experts[j]);
            if (!src) {
                stage_rest_.push_back(j);
                continue;
            }
            piece(src, sb + (size_t) j * step, L.gu2());
            piece(src + L.gu2(), sb + down_at + (size_t) j * L.d_bytes, L.d_bytes);
        }
        if (!dma) {
            gather_pieces(q, k, stream);
            ck(cudaGetLastError(), "expert staging");
            ck(cudaEventRecord((cudaEvent_t) gather_ev_[gather_at_], cs(stream)), "expert staging");
        }
        if (!stage_rest_.empty()) stage_rest(L, experts, stage_rest_, m, stream, alone, at);
        ck(cudaMemsetAsync(sb + down_at + (size_t) m * L.d_bytes, 0, kTail, cs(stream)), "expert staging");
        return;
    }
#endif
    if (!host_dropped_.empty()) {
        const int il = (int) (&L - layers_.data());
        for (int j = 0; j < m; ++j) clear_host_dropped(il, (size_t) experts[j]);
    }
    stage_pins();
    const int per = (int) (chunk_bytes_ / (step + L.d_bytes));
    for (int j0 = 0; j0 < m; j0 += per) {
        const size_t c = (size_t) std::min(per, m - j0);
        stage_turn_ ^= 1;
        uint8_t* h = h_stage_[stage_turn_];
        const cudaEvent_t left = (cudaEvent_t) ev_stage_[stage_turn_];
        const Clock::time_point tw = Clock::now();
        ck(cudaEventSynchronize(left), "expert staging");
        stats_.stage_wait_ms += ms_since(tw);
        // A pool slot stays stable throughout a prompt batch. Soft budgets copy from the mapping.
        const int il = (int) (&L - layers_.data());
        const auto put = [&](void* dst, const void* src, size_t bytes) {
            if (stream_stage_) stage_copy_streaming(dst, src, bytes);
            else std::memcpy(dst, src, bytes);
        };
        const auto copy = [&](int i) {
            const size_t j = (size_t) i / 3, e = (size_t) experts[(size_t) j0 + j];
            const uint8_t* in = pool_has(il, (int) e);
            const bool mapped = mapped_expert(il, e);
            const auto get = [&](uint8_t* dst, const uint8_t* src, size_t n, size_t at) {
                if (in) put(dst, in + at, n);
                else if (mapped || !read_file(dst, src, n)) put(dst, src, n);
            };
            if (i % 3 == 0) get(h + j * step, L.exp_gate + e * L.gu_stride, L.gu_bytes, 0);
            else if (i % 3 == 1) get(h + j * step + L.gu_bytes, L.exp_up + e * L.u_stride, L.u_bytes, L.gu_bytes);
            else get(h + c * step + j * L.d_bytes, L.exp_down + e * L.d_bytes, L.d_bytes, L.gu2());
        };
        (alone ? *stagers_ : *workers_).run((int) (3 * c), copy);
        ck(cudaMemcpyAsync(sb + (size_t) j0 * step, h, c * step, cudaMemcpyHostToDevice, cs(stream)),
           "expert staging");
        ck(cudaMemcpyAsync(sb + down_at + (size_t) j0 * L.d_bytes, h + c * step, c * L.d_bytes,
                           cudaMemcpyHostToDevice, cs(stream)),
           "expert staging");
        stats_.htod_bytes += (int64_t) (c * (step + L.d_bytes));
        stats_.htod_count += 2;
        ck(cudaEventRecord(left, cs(stream)), "expert staging");
    }
    ck(cudaMemsetAsync(sb + down_at + (size_t) m * L.d_bytes, 0, kTail, cs(stream)), "expert staging");
}

// stage()'s experts `which` (their places in experts[0..m)) that the mirror lacks: through the pinned buffers one by
// one, each to its place.
void Engine::stage_rest(const Layer& L, const int32_t* experts, const std::vector<int>& which, int m, void* stream,
                        bool alone, size_t at) {
    uint8_t* const sb = stage_ + at;
    const size_t step = L.gu_step, down_at = pad((size_t) m * step), one = L.gu2() + L.d_bytes;
    if (!host_dropped_.empty()) {
        const int il = (int) (&L - layers_.data());
        for (int idx : which) clear_host_dropped(il, (size_t) experts[idx]);
    }
    stage_pins();
    const int per = (int) std::max<size_t>(chunk_bytes_ / one, 1);
    for (size_t i0 = 0; i0 < which.size(); i0 += (size_t) per) {
        const size_t c = std::min((size_t) per, which.size() - i0);
        stage_turn_ ^= 1;
        uint8_t* h = h_stage_[stage_turn_];
        const Clock::time_point tw = Clock::now();
        ck(cudaEventSynchronize((cudaEvent_t) ev_stage_[stage_turn_]), "expert staging");
        stats_.stage_wait_ms += ms_since(tw);
        (alone ? *stagers_ : *workers_).run((int) c, [&](int i) {
            const size_t e = (size_t) experts[which[i0 + (size_t) i]];
            uint8_t* d = h + (size_t) i * one;
            std::memcpy(d, L.exp_gate + e * L.gu_stride, L.gu_bytes);
            std::memcpy(d + L.gu_bytes, L.exp_up + e * L.u_stride, L.u_bytes);
            std::memcpy(d + L.gu2(), L.exp_down + e * L.d_bytes, L.d_bytes);
        });
        for (size_t i = 0; i < c; ++i) {
            const size_t j = (size_t) which[i0 + i];
            ck(cudaMemcpyAsync(sb + j * step, h + i * one, L.gu2(), cudaMemcpyHostToDevice, cs(stream)), "expert staging");
            ck(cudaMemcpyAsync(sb + down_at + j * L.d_bytes, h + i * one + L.gu2(), L.d_bytes, cudaMemcpyHostToDevice,
                               cs(stream)),
               "expert staging");
        }
        stats_.htod_bytes += (int64_t) (c * one);
        stats_.htod_count += (int64_t) (2 * c);
        ck(cudaEventRecord((cudaEvent_t) ev_stage_[stage_turn_], cs(stream)), "expert staging");
    }
}

// The next of the gathers' piece lists, once the card has read it for the gather before (they take turns).
GatherPiece* Engine::gather_slot() {
    constexpr int kRing = (int) (sizeof(gather_ev_) / sizeof(gather_ev_[0]));
    const size_t per = 2 * (size_t) n_expert_;
    if (!gather_ring_) {
        gather_ring_ = (GatherPiece*) hmalloc(kRing * per * sizeof(GatherPiece), "pinned memory");
        for (void*& e : gather_ev_) {
            cudaEvent_t ev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
            e = ev;
        }
    }
    gather_at_ = (gather_at_ + 1) % kRing;
    ck(cudaEventSynchronize((cudaEvent_t) gather_ev_[gather_at_]), "expert staging");
    return gather_ring_ + (size_t) gather_at_ * per;
}

// ---- the pinned mirror
// With every routed expert outside VRAM in RAM (no RAM budget) on an NVIDIA card, those experts get a copy in pinned
// host memory, in a card slot's layout (gate | up | down; a slot's bytes rounded up to 64), made at the end of the
// load.  A read then stages them by one gather on the card a call, which reads them over the bus itself, where the
// copy was the CPU's into a pinned buffer and an upload from there; a swap uploads one with no copy of the CPU's; the
// CPU experts read them there.  The mapping's pages of the routed experts then leave the working set: the RAM the
// process holds for its experts is the mirror, the ones the card does not have.
//
// Qwen3.6 UD-Q3_K_M on lab-pro6000 (GPU2, shared), the card held to its budget by --vram-pool, a prompt of 4,833
// tokens read first and second after the load, two runs each, tokens/s, and the process's RAM after them:
//   card held to   6 GB: 3,629-3,664 / 3,768-3,809 -> 4,324-4,434 / 4,381-4,659, 13.8 -> 13.3 GB
//                8.9 GB: 3,403-3,446 / 3,478-3,486 -> 4,810-5,082 / 4,507-4,678, 12.2 -> 10.3 GB
//                 12 GB: 4,059-4,535 / 4,114-4,293 -> 5,820-5,852 / 5,217-5,499, 10.6 ->  7.1 GB
//                 16 GB: 5,765 / 6,285-6,295 -> 5,785-6,199 / 6,608-7,212, 8.0 -> 2.9 GB
// The answers write as fast as before, and the load takes 1.4-2 s more.  Made on a thread of its own after the
// load, the mirror held the first answer to 91-123 tokens/s where 145-245.
//
// An expert that leaves the card (shrink_cache(), a swap's outgoing one) is copied back into a spare slot, so that it
// needs no read of the file; one that comes onto it gives its slot back.  64 spares, for the swaps; one a wider
// staging buffer takes from the cache goes back to the mapping.  STRATA_POLY_MIRROR=0 makes none; on Windows there is
// none unless STRATA_POLY_MIRROR=1 or --lock-experts.
//
// Options::lock_experts takes the mirror as its copy of the experts outside VRAM: pinned pages are never paged out
// or dropped, and the NVIDIA driver pins them past RLIMIT_MEMLOCK, which is 8 MiB on many Linux desktops and kept
// mlock() of the mapping (lock_outside()) from holding anything there (issue #79).  An expert that leaves the card
// with no spare left is copied into the mirror too, by lock_loop()'s thread, so it comes to stay in RAM as well.
// Where there is no mirror, the mapping's pages are locked as before.
void Engine::build_cold_lut(size_t budget_bytes, const std::vector<std::pair<int, int>>* only_experts) {
    cold_lut_buf_.reset();
    cold_lut_entries_.clear();
    cold_lut_count_ = 0;
    cold_lut_bytes_ = 0;
    cold_lut_orig_bytes_ = 0;
    cold_lut_repack_s_ = 0.0;
    if ((!opt_.cold_lut && !opt_.cold_q2_lut) || all_cached() || budget_bytes <= kColdLutAlignBytes) return;

    namespace Q = strata::quant;
    const bool force_q2 = opt_.cold_q2_lut;
    const Clock::time_point t0 = Clock::now();

    struct Job {
        int il = 0, e = 0;
        Q::TmacFormat g_fmt{}, u_fmt{}, d_fmt{};
        size_t g_off = 0, u_off = 0, d_off = 0;
    };
    std::vector<std::vector<Job>> layer_jobs(layers_.size());
    size_t total_bytes = 0;
    size_t orig_bytes = 0;
    size_t total_jobs = 0;
    auto align64 = [](size_t n) { return (n + 63u) & ~size_t(63); };

    std::vector<uint8_t> allowed;
    if (only_experts) {
        allowed.assign(layers_.size() * (size_t) n_expert_, 0);
        for (const auto& [il, e] : *only_experts) {
            if (il >= 0 && il < (int) layers_.size() && e >= 0 && e < n_expert_) {
                allowed[(size_t) il * (size_t) n_expert_ + (size_t) e] = 1;
            }
        }
    } else if (budget_bytes < SIZE_MAX) {
        std::vector<ColdExpertCand> cands;
        for (int il = 0; il < (int) layers_.size(); ++il) {
            const Layer& L = layers_[(size_t) il];
            if (!L.moe) continue;
            const Q::TmacFormat g_fmt = Q::tmac_format_for((Q::Type) L.gu_type, force_q2);
            const Q::TmacFormat u_fmt = Q::tmac_format_for((Q::Type) L.u_type, force_q2);
            const Q::TmacFormat d_fmt = Q::tmac_format_for((Q::Type) L.d_type, force_q2);
            const size_t gb = Q::tmac_packed_bytes(n_ff_exp_, n_embd_, g_fmt);
            const size_t ub = Q::tmac_packed_bytes(n_ff_exp_, n_embd_, u_fmt);
            const size_t db = Q::tmac_packed_bytes(n_embd_, n_ff_exp_, d_fmt);
            if (gb == 0 || ub == 0 || db == 0) continue;
            const size_t lb = align64(gb) + align64(ub) + align64(db);
            for (int e = 0; e < n_expert_; ++e) {
                if (L.slot[(size_t) e]) continue;
                const size_t x = (size_t) il * (size_t) n_expert_ + (size_t) e;
                cands.push_back({il, e, L.gu2() + L.d_bytes, lb, recent_.empty() ? 0.0f : recent_[x],
                                 (prior_.empty() ? 0 : prior_[x]) + use_[x]});
            }
        }
        sort_cold_experts_by_hotness(cands);
        allowed.assign(layers_.size() * (size_t) n_expert_, 0);
        const size_t data_budget = budget_bytes - kColdLutAlignBytes;
        size_t acc = 0;
        for (const ColdExpertCand& c : cands) {
            if (acc + c.lut_bytes > data_budget) break;
            acc += c.lut_bytes;
            allowed[(size_t) c.layer * (size_t) n_expert_ + (size_t) c.expert] = 1;
        }
    }

    const size_t data_limit = budget_bytes < SIZE_MAX ? (budget_bytes - kColdLutAlignBytes) : SIZE_MAX;
    for (int il = 0; il < (int) layers_.size(); ++il) {
        const Layer& L = layers_[(size_t) il];
        if (!L.moe) continue;
        const Q::TmacFormat g_fmt = Q::tmac_format_for((Q::Type) L.gu_type, force_q2);
        const Q::TmacFormat u_fmt = Q::tmac_format_for((Q::Type) L.u_type, force_q2);
        const Q::TmacFormat d_fmt = Q::tmac_format_for((Q::Type) L.d_type, force_q2);
        const size_t gb = Q::tmac_packed_bytes(n_ff_exp_, n_embd_, g_fmt);
        const size_t ub = Q::tmac_packed_bytes(n_ff_exp_, n_embd_, u_fmt);
        const size_t db = Q::tmac_packed_bytes(n_embd_, n_ff_exp_, d_fmt);
        if (gb == 0 || ub == 0 || db == 0) continue;
        const size_t expert_lut_bytes = align64(gb) + align64(ub) + align64(db);
        auto& ljobs = layer_jobs[(size_t) il];
        for (int e = 0; e < n_expert_; ++e) {
            if (L.slot[(size_t) e]) continue;
            if (!allowed.empty() && !allowed[(size_t) il * (size_t) n_expert_ + (size_t) e]) continue;
            if (total_bytes + expert_lut_bytes > data_limit) continue;
            Job j{};
            j.il = il;
            j.e = e;
            j.g_fmt = g_fmt;
            j.u_fmt = u_fmt;
            j.d_fmt = d_fmt;
            j.g_off = total_bytes;
            total_bytes = align64(total_bytes + gb);
            j.u_off = total_bytes;
            total_bytes = align64(total_bytes + ub);
            j.d_off = total_bytes;
            total_bytes = align64(total_bytes + db);
            orig_bytes += L.gu2() + L.d_bytes;
            ljobs.push_back(j);
            ++total_jobs;
        }
    }
    if (total_jobs == 0) return;

    // Populate views_ so swap uploads can pread() straight from kernel page cache without faulting mmap PTEs.
    if (views_.empty()) {
        for (const Shards* sh : {gg_.get(), dg_.get()}) {
            if (!sh) continue;
            const auto v = sh->views();
            for (size_t i = 0; i < v.size(); ++i)
                if (v[i].first) views_.push_back({v[i].first, v[i].second, sh->paths()[i]});
        }
    }

    // Uninitialized allocation: pages fault in lazily layer-by-layer while raw mmap pages are dropped right behind.
    cold_lut_buf_.reset(new uint8_t[total_bytes + 64u]);
    uintptr_t raw = (uintptr_t) cold_lut_buf_.get();
    uint8_t* base = (uint8_t*) ((raw + 63u) & ~uintptr_t(63));
    cold_lut_entries_.assign(layers_.size() * (size_t) n_expert_, ColdLutEntry{});

    // Repack layer-by-layer and immediately release that layer's raw mmap pages to keep peak RSS low.
    for (int il = 0; il < (int) layers_.size(); ++il) {
        const auto& ljobs = layer_jobs[(size_t) il];
        if (ljobs.empty()) continue;
        const Layer& L = layers_[(size_t) il];
        const size_t g_row = L.gu_bytes / (size_t) n_ff_exp_;
        const size_t u_row = L.u_bytes / (size_t) n_ff_exp_;
        const size_t d_row = L.d_bytes / (size_t) n_embd_;
        auto pack_one = [&](int idx) {
            const Job& j = ljobs[(size_t) idx];
            const size_t e = (size_t) j.e;
            const bool ok_g = Q::tmac_pack_matrix((Q::Type) L.gu_type, L.exp_gate + e * L.gu_stride, g_row, n_ff_exp_,
                                                  n_embd_, j.g_fmt, base + j.g_off);
            const bool ok_u = Q::tmac_pack_matrix((Q::Type) L.u_type, L.exp_up + e * L.u_stride, u_row, n_ff_exp_,
                                                  n_embd_, j.u_fmt, base + j.u_off);
            const bool ok_d = Q::tmac_pack_matrix((Q::Type) L.d_type, L.exp_down + e * L.d_bytes, d_row, n_embd_,
                                                  n_ff_exp_, j.d_fmt, base + j.d_off);
            if (ok_g && ok_u && ok_d) {
                cold_lut_entries_[(size_t) il * (size_t) n_expert_ + e] = {
                    base + j.g_off, base + j.u_off, base + j.d_off, j.g_fmt, j.u_fmt, j.d_fmt};
            }
        };
        if (workers_) workers_->run((int) ljobs.size(), pack_one);
        else for (int i = 0; i < (int) ljobs.size(); ++i) pack_one(i);

        expert_runs(
            L, n_expert_,
            [&](int e) { return cold_lut_entries_[(size_t) il * (size_t) n_expert_ + (size_t) e].gate != nullptr; },
            [&](const uint8_t* p, size_t n) { drop_pages(p, n); });
    }

    int packed_n = 0;
    for (const ColdLutEntry& c : cold_lut_entries_) packed_n += (c.gate != nullptr);
    cold_lut_count_ = packed_n;
    cold_lut_bytes_ = total_bytes;
    cold_lut_orig_bytes_ = orig_bytes;
    cold_lut_repack_s_ = ms_since(t0) / 1000.0;
}

bool Engine::attach_cold_lut(int il, int e, CpuExpert& ce) const {
    if (cold_lut_entries_.empty()) return false;
    const ColdLutEntry& c = cold_lut_entries_[(size_t) il * (size_t) n_expert_ + (size_t) e];
    if (!c.gate || !c.up || !c.down) return false;
    ce.tmac_gate = c.gate;
    ce.tmac_up = c.up;
    ce.tmac_down = c.down;
    ce.tmac_gu_fmt = c.gu_fmt;
    ce.tmac_u_fmt = c.u_fmt;
    ce.tmac_d_fmt = c.d_fmt;
    return true;
}

void Engine::build_mirror() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP)
    return;
#else
    const char* asked = std::getenv("STRATA_POLY_MIRROR");
    int unified = 0;   // the card reads host memory at the host's addresses (the gather)
    cudaDeviceGetAttribute(&unified, cudaDevAttrUnifiedAddressing, device_);
    if ((asked && asked[0] == '0') || !unified || opt_.ram_experts_mib != -1 || pool_ || !mmq_ || !stage_ ||
        all_cached() || split_ || n_trade_ < 1 || (cold_lut_active() && !(asked && asked[0] == '1') && !opt_.lock_experts)) {
        if (opt_.lock_experts && !all_cached() && !bounded_pinned_ && !cold_lut_active())
            std::fprintf(stderr, "strata-poly: --lock-experts: no pinned copy of the experts outside VRAM in this setup, "
                                 "so their pages in the model file are locked\n");
        return;
    }
#ifdef _WIN32
    const bool win_direct = should_win_direct_mirror();
    // On Windows, auto-enable cache-less IOCP pinned mirror when host RAM headroom allows (>= expert_bytes + 2 GiB),
    // with STRATA_POLY_WIN_DIRECT=0 rolling back 100% to mapped files.
    if (!(asked && asked[0] == '1') && !opt_.lock_experts && !prefill_fast_enabled() && !win_direct) {
        std::fprintf(stderr, "strata-poly: the experts outside VRAM stay in the mapped files: no pinned copy of them on "
                             "Windows (STRATA_POLY_MIRROR=1 or STRATA_POLY_WIN_DIRECT=1 makes one)\n");
        return;
    }
#else
    const bool win_direct = false;
#endif
    const size_t ne = (size_t) n_expert_;
    struct Want {
        int il, e;
    };
    std::vector<std::vector<Want>> want((size_t) n_trade_);
    std::vector<size_t> stride((size_t) n_trade_, 0), cached((size_t) n_trade_, 0), spares((size_t) n_trade_, 0);
    size_t cached_all = 0;
    std::vector<size_t> added((size_t) n_trade_, 0);   // the cached experts given a pinned copy for the prompt (below)
    const size_t slot_align = win_direct_enabled() ? size_t(4096) : size_t(64);
    for (int il = 0; il < (int) layers_.size(); ++il) {
        const Layer& L = layers_[(size_t) il];
        if (L.trade < 0) continue;
        stride[(size_t) L.trade] = (L.slot_bytes + slot_align - 1) / slot_align * slot_align;
        for (int e = 0; e < n_expert_; ++e) {
            if (L.slot[(size_t) e]) {
                ++cached[(size_t) L.trade];
                ++cached_all;
            } else {
                want[(size_t) L.trade].push_back({il, e});
            }
        }
    }
    // A prompt takes VRAM from the cache's end for its buffers (lend_prompt()) and for a wider staging buffer
    // (widen_stage()): shrink_cache() sends the cached experts of the least value out, and an expert that leaves with
    // no spare slot to be copied into has no pinned copy.  Every batch of the prompt then stages it from the mapped
    // file, through a host copy, where a mirrored one goes by the card's own copy.  Inkling 2 Mini UD-Q4_K_XL on an
    // 8 GB card: 30 to 41 of the 64 experts of a staging round in each of its last three layers, and three calls of
    // 160 to 300 ms with the card idle (513 MB in the longest).  So those experts get a pinned copy now, as the ones
    // outside VRAM do, ranked as shrink_cache() ranks them; they keep it when they leave, with no copy from the card.
    // The RAM it takes is about the VRAM the prompt takes.  STRATA_POLY_MIRROR_LENT=0 leaves it out.
    {
        const char* off = std::getenv("STRATA_POLY_MIRROR_LENT");
        const size_t lent = !(off && off[0] == '0')
                                ? (prompt_lends_ ? prompt_bytes_ + work_bytes_ : 0) + (stage_wide_ > stage_narrow_ ? stage_wide_ - stage_narrow_ : 0)
                                : 0;
        if (lent > 0) {
            struct Low {
                float recent;
                int64_t prior;
                int il, e;
            };
            std::vector<Low> low;
            for (int il = 0; il < (int) layers_.size(); ++il) {
                const Layer& L = layers_[(size_t) il];
                if (L.trade < 0) continue;
                for (int e = 0; e < n_expert_; ++e) {
                    if (!L.slot[(size_t) e]) continue;
                    const size_t i = (size_t) il * (size_t) n_expert_ + (size_t) e;
                    low.push_back({recent_.empty() ? 0.f : recent_[i], (prior_.empty() ? 0 : prior_[i]) + use_[i], il, e});
                }
            }
            std::sort(low.begin(), low.end(), [](const Low& a, const Low& b) {
                return a.recent != b.recent ? a.recent < b.recent : a.prior < b.prior;
            });
            // the cut takes whole pieces of the arena, a little more than the bytes asked
            const size_t need = lent + lent / 4;
            size_t bytes = 0;
            for (const Low& x : low) {
                if (bytes >= need) break;
                const Layer& L = layers_[(size_t) x.il];
                want[(size_t) L.trade].push_back({x.il, x.e});
                ++added[(size_t) L.trade];
                bytes += L.slot_bytes;
            }
        }
    }
    size_t total = 0;
    const auto count_total = [&] {
        total = 0;
        for (size_t c = 0; c < (size_t) n_trade_; ++c) {
            if (!stride[c]) continue;
            spares[c] = 1 + (size_t) ((double) kSwapTrades * (cached_all ? (double) cached[c] / (double) cached_all : 1.0));
            total += (want[c].size() + spares[c]) * stride[c];
        }
    };
    count_total();
    const bool relaxed_headroom = prefill_fast_enabled() || win_direct;
    const size_t kHeadroom = relaxed_headroom ? (size_t(2) << 30) : (size_t(4) << 30);   // as the RAM budget's (load())
    size_t avail = ram_available();
#ifdef _WIN32
    if (avail && !relaxed_headroom) avail -= std::min(avail, cached_file_bytes());   // as the budget counts them (load())
#endif
    if (avail && total + kHeadroom > avail) {   // the copies of the experts that leave for the prompt do not fit: without them, as before
        for (size_t c = 0; c < (size_t) n_trade_; ++c) want[c].resize(want[c].size() - added[c]);
        count_total();
    }
    if (!avail || total + kHeadroom > avail) {
        std::fprintf(stderr, "strata-poly: %.1f GiB of RAM available for a %.1f GiB pinned copy of the experts outside VRAM: "
                             "prompts are staged from the mapped files%s\n",
                     (double) avail / (1 << 30), (double) total / (1 << 30),
                     opt_.lock_experts ? ", and --lock-experts locks their pages in the model file" : "");
        return;
    }
    // the copies are read from the files (read_file()), through the file cache, or past it under a cgroup's limit:
    // through the mapping every page of them would be faulted in, and on Windows a fault reads a few pages at a
    // time (map_pages())
    if (views_.empty())
        for (const Shards* sh : {gg_.get(), dg_.get()}) {
            if (!sh) continue;
            const auto v = sh->views();
            for (size_t i = 0; i < v.size(); ++i)
                if (v[i].first) views_.push_back({v[i].first, v[i].second, sh->paths()[i]});
        }
#ifdef __linux__
    // Under a cgroup's limit the file cache is the container's: the pages the load read from the files stay charged
    // to it beside the copy.  On an RTX 5090 pod held to 90 GiB, GLM 5.3 Flash's load left 54 GiB of them, its
    // 80.9 GiB copy took the container to its limit, and the pod ended the engine with SIGKILL while the copy was
    // made or while the next long prompt was read.  A page still mapped stays in the cache, so the mapping lets
    // them go first; what is read from it later is read again.
    if (pool_uncached_ && !opt_.lock_experts)
        for (const FileView& f : views_) {
            drop_pages(f.base, f.bytes);
            if (const int fd = ::open(f.path.c_str(), O_RDONLY | O_CLOEXEC); fd >= 0) {
                posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
                ::close(fd);
            }
        }
#endif
    const Clock::time_point t0 = Clock::now();
    // The memory is the process's own, its pages placed by the threads that fill it and then pinned
    // (cudaHostRegister()): cudaMallocHost()'s came from the card's NUMA node, and the CPU experts, read there by
    // threads on both of lab-pro6000's nodes, wrote 80-102 tokens/s where 127-149 through the mapping.  Where the
    // card cannot read registered memory at the host's addresses, cudaMallocHost() it is.
    int same = 0;
    cudaDeviceGetAttribute(&same, cudaDevAttrCanUseHostPointerForRegisteredMem, device_);
    // Pieces of at most 256 MiB, each allocated, filled and pinned by one of the CPU experts' threads.
    constexpr size_t kPiece = size_t(256) << 20;
    struct Piece {
        size_t c, first, n;   // class c's slots [first, first + n): its experts, then its spares
    };
    std::vector<Piece> pieces;
    for (size_t c = 0; c < want.size(); ++c) {
        if (!stride[c]) continue;
        const size_t all = want[c].size() + spares[c], per = std::max<size_t>(1, kPiece / stride[c]);
        for (size_t i = 0; i < all; i += per) pieces.push_back({c, i, std::min(per, all - i)});
    }
    std::vector<MirrorPiece> got(pieces.size());
    std::atomic<bool> failed{false};
    // Cache-less depth-32 direct I/O batch load:
    //   - Windows: active whenever STRATA_POLY_WIN_DIRECT != 0 (avoids standby cache double-charge + depth-32 NVMe).
    //   - Linux: active under cgroup memory limit (pool_uncached_) or explicit STRATA_POLY_WIN_DIRECT=1.
#ifdef _WIN32
    const bool use_direct_batch = win_direct_enabled() && !views_.empty();
#else
    const bool use_direct_batch = win_direct_enabled() && (pool_uncached_ || win_direct_env_mode() == 1) && !views_.empty();
#endif
    DirectReadStats dir_stats{};
    bool used_direct_io = false;
    if (use_direct_batch) {
        // Drop mapped cold-expert pages first so unbuffered reads never double-charge working set / standby cache.
        for (const Layer& L : layers_)
            if (L.moe) expert_runs(L, n_expert_, [&](int e) { return !L.slot[(size_t) e]; }, drop_pages);
        // 1) Allocate mirror blocks in parallel across workers.
        workers_->run((int) pieces.size(), [&](int k) {
            const Piece& p = pieces[(size_t) k];
            MirrorPiece m{nullptr, p.n * stride[p.c], same != 0};
            if (m.registered) m.base = host_alloc(m.bytes);
            else if (cudaMallocHost((void**) &m.base, m.bytes) != cudaSuccess) m.base = nullptr;
            if (!m.base) {
                failed = true;
                return;
            }
            got[(size_t) k] = m;
        });
        if (!failed.load()) {
            // 2) Group all cold-expert spans by shard file and sort by offset for sequential depth-32 NVMe I/O.
            struct SpanItem {
                DirectReadSpan span;
                const uint8_t* src;
            };
            std::vector<std::vector<SpanItem>> per_file(views_.size());
            std::vector<std::pair<uint8_t*, std::pair<const uint8_t*, size_t>>> unmapped_copies;
            for (size_t k = 0; k < pieces.size(); ++k) {
                const Piece& p = pieces[k];
                for (size_t i = p.first; i < p.first + p.n && i < want[p.c].size(); ++i) {
                    const Layer& L = layers_[(size_t) want[p.c][i].il];
                    const size_t e = (size_t) want[p.c][i].e;
                    uint8_t* to = got[k].base + (i - p.first) * stride[p.c];
                    const std::pair<uint8_t*, const uint8_t*> parts[3] = {
                        {to, L.exp_gate + e * L.gu_stride},
                        {to + L.gu_bytes, L.exp_up + e * L.u_stride},
                        {to + L.gu2(), L.exp_down + e * L.d_bytes},
                    };
                    const size_t lens[3] = {L.gu_bytes, L.u_bytes, L.d_bytes};
                    for (int q = 0; q < 3; ++q) {
                        if (lens[q] == 0) continue;
                        size_t fv = views_.size();
                        for (size_t fi = 0; fi < views_.size(); ++fi) {
                            if (parts[q].second >= views_[fi].base &&
                                parts[q].second + lens[q] <= views_[fi].base + views_[fi].bytes) {
                                fv = fi;
                                break;
                            }
                        }
                        if (fv < views_.size()) {
                            per_file[fv].push_back({{(uint64_t) (parts[q].second - views_[fv].base), (uint64_t) lens[q],
                                                     parts[q].first},
                                                    parts[q].second});
                        } else {
                            unmapped_copies.push_back({parts[q].first, {parts[q].second, lens[q]}});
                        }
                    }
                }
            }
            for (size_t fi = 0; fi < views_.size(); ++fi) {
                auto& items = per_file[fi];
                if (items.empty()) continue;
                std::sort(items.begin(), items.end(),
                          [](const SpanItem& a, const SpanItem& b) { return a.span.offset < b.span.offset; });
                std::vector<DirectReadSpan> spans;
                spans.reserve(items.size());
                for (const SpanItem& it : items) spans.push_back(it.span);
                DirectIoReader reader;
                std::string err;
                DirectReadStats st{};
                if (reader.open(views_[fi].path, err, /*workers=*/0, /*mapped_elsewhere=*/false,
                                DirectAccessHint::kSequential) &&
                    reader.read_batch(spans.data(), spans.size(), err, &st)) {
                    dir_stats.total_bytes += st.total_bytes;
                    dir_stats.direct_bytes += st.direct_bytes;
                    dir_stats.bounce_bytes += st.bounce_bytes;
                    dir_stats.fallback_bytes += st.fallback_bytes;
                    dir_stats.direct_pieces += st.direct_pieces;
                    dir_stats.bounce_pieces += st.bounce_pieces;
                    dir_stats.unbuffered = dir_stats.unbuffered || st.unbuffered;
                    used_direct_io = true;
                } else {
                    for (const SpanItem& it : items) unmapped_copies.push_back({it.span.dst, {it.src, (size_t) it.span.length}});
                }
            }
            if (!unmapped_copies.empty()) {
                workers_->run((int) unmapped_copies.size(), [&](int idx) {
                    const auto& c = unmapped_copies[(size_t) idx];
                    if (!read_file(c.first, c.second.first, c.second.second, true))
                        std::memcpy(c.first, c.second.first, c.second.second);
                });
            }
            // 3) Pin all mirror pieces in parallel.
            if (same != 0) {
                workers_->run((int) pieces.size(), [&](int k) {
                    MirrorPiece& m = got[(size_t) k];
                    if (!m.base) return;
                    if (cudaHostRegister(m.base, m.bytes, cudaHostRegisterPortable | cudaHostRegisterMapped) !=
                        cudaSuccess) {
                        cudaGetLastError();
                        host_free(m.base);
                        m.base = nullptr;
                        failed = true;
                    }
                });
            }
        }
    } else {
        workers_->run((int) pieces.size(), [&](int k) {
            const Piece& p = pieces[(size_t) k];
            MirrorPiece m{nullptr, p.n * stride[p.c], same != 0};
            if (m.registered) m.base = host_alloc(m.bytes);
            else if (cudaMallocHost((void**) &m.base, m.bytes) != cudaSuccess) m.base = nullptr;
            if (!m.base) {
                failed = true;
                return;
            }
            for (size_t i = p.first; i < p.first + p.n && i < want[p.c].size(); ++i) {
                const Layer& L = layers_[(size_t) want[p.c][i].il];
                const size_t e = (size_t) want[p.c][i].e;
                uint8_t* to = m.base + (i - p.first) * stride[p.c];
                const auto get = [&](uint8_t* dst, const uint8_t* src, size_t n) {
                    if (!read_file(dst, src, n, true)) std::memcpy(dst, src, n);
                };
                get(to, L.exp_gate + e * L.gu_stride, L.gu_bytes);
                get(to + L.gu_bytes, L.exp_up + e * L.u_stride, L.u_bytes);
                get(to + L.gu2(), L.exp_down + e * L.d_bytes, L.d_bytes);
            }
            // portable: a worker has no card of its own (cudaSetDevice())
            if (m.registered && cudaHostRegister(m.base, m.bytes, cudaHostRegisterPortable | cudaHostRegisterMapped) !=
                                    cudaSuccess) {
                cudaGetLastError();
                host_free(m.base);
                failed = true;
                return;
            }
            got[(size_t) k] = m;
        });
    }
    if (failed.load()) {
        cudaGetLastError();
        free_pieces(got);
        std::fprintf(stderr, "strata-poly: no pinned copy of the experts outside VRAM: no memory for it%s\n",
                     opt_.lock_experts ? ", so --lock-experts locks their pages in the model file" : "");
        return;
    }
    std::vector<uint8_t*> table(layers_.size() * ne, nullptr);
    std::vector<std::vector<uint8_t*>> spare((size_t) n_trade_);
    size_t n = 0;
    for (size_t k = 0; k < pieces.size(); ++k) {
        const Piece& p = pieces[k];
        for (size_t i = p.first; i < p.first + p.n; ++i) {
            uint8_t* s = got[k].base + (i - p.first) * stride[p.c];
            if (i < want[p.c].size()) {
                table[(size_t) want[p.c][i].il * ne + (size_t) want[p.c][i].e] = s;
                ++n;
            } else {
                spare[p.c].push_back(s);
            }
        }
    }
    // the mapping's pages of every routed expert leave the working set: the mirror has the ones outside VRAM
    for (const Layer& L : layers_)
        if (L.moe) expert_bytes(L, 0, n_expert_, drop_pages);
    mirror_blocks_ = std::move(got);
    mirror_of_ = std::move(table);
    mirror_spare_ = std::move(spare);
    mirror_stride_ = std::move(stride);
    mirror_registered_ = same != 0;
    win_direct_mirror_ = win_direct && used_direct_io;
    if (used_direct_io) {
        std::fprintf(stderr,
                     "strata-poly: the %zu experts outside VRAM in %.1f GiB of pinned memory in %.1f s "
                     "(direct I/O %s, direct=%.1f MiB, bounce=%.1f MiB)\n",
                     n, (double) total / (1 << 30), ms_since(t0) / 1000.0,
                     dir_stats.unbuffered ? "cache-less" : "buffered", (double) dir_stats.direct_bytes / (1 << 20),
                     (double) dir_stats.bounce_bytes / (1 << 20));
    } else {
        std::fprintf(stderr, "strata-poly: the %zu experts outside VRAM in %.1f GiB of pinned memory in %.1f s\n", n,
                     (double) total / (1 << 30), ms_since(t0) / 1000.0);
    }
    if (opt_.lock_experts) {
        std::fprintf(stderr, "strata-poly: --lock-experts: copied the %zu experts outside VRAM into %.1f GiB of RAM and "
                             "locked all of it: pinned for the card, which the system does not page out%s; one that "
                             "leaves VRAM later is copied in too, from the model file, between requests\n",
                     n, (double) total / (1 << 30), memlock_note().c_str());
        lock_asked_.assign(layers_.size() * ne, 0);
        lock_thread_ = std::thread([this] { lock_loop(); });
    }

    // card_far_: an answer's few tokens route on the card as with every expert cached, and the card copies the
    // picks it lacks from the mirror itself: a layer does not wait for the host, and a window is one recording.  The
    // staging buffer holds a call's picks.  Its answers are the ones every expert in VRAM gives.
    //
    // A token routed on the card copies what the cache lacks of its picks over the bus; routed on the host, it costs
    // each MoE layer a round trip: the router's scores to the host, the card waiting for the host's launches.  Both
    // are measured here, the copy as far_pull() makes it, the round trip as moe_router() and moe() make it, and the
    // way that takes less a token is the one taken.  The bytes are the profile's: each layer's picks times the share
    // of its picks the cache lacks.  With no profile, nothing to say what an answer misses: on the host.  On lab-241's
    // RTX 4090 D (PCIe 4.0 x8: 12.6 GB/s, round trips of 11-12 us) Qwen3.6 UD-Q3_K_M goes to the host with 95% and
    // 97% of the profile's picks cached, where the card wrote 10-25% slower, and to the card with 99%, where it wrote
    // as fast or faster.  STRATA_POLY_CARD_FAR=1 takes the card, any other value the host.
    ahead_stride_ = (slot_max_ + 4095) / 4096 * 4096;
    {
        double far_bytes = 0;   // a token's, by the profile
        int moe_layers = 0, il_moe = -1;
        size_t bytes = 0;       // a far_pull() of the measure's: the largest slot's
        for (int il = 0; il < n_layer_; ++il) {
            const Layer& L = layers_[(size_t) il];
            if (!L.moe) continue;
            ++moe_layers;
            if (il_moe < 0) il_moe = il;
            bytes = std::max(bytes, (L.gu2() + L.d_bytes + 15) / 16 * 16);
            double all = 0, lacks = 0;
            for (int e = 0; e < n_expert_; ++e) {
                const double u = prior_.empty() ? 0.0 : (double) prior_[(size_t) il * n_expert_ + e];
                all += u;
                if (!L.slot[(size_t) e]) lacks += u;
            }
            if (all > 0) far_bytes += n_used_ * lacks / all * (double) (L.gu2() + L.d_bytes);
        }
        // the copy's picks: experts of the mirror of that size, each once, so that no copy reads what one before it read
        constexpr int kPicks = 4;   // a call's misses, as a layer of an answer has them
        std::vector<FarFetch> fetch;
        for (int il = 0; il < n_layer_ && (int) fetch.size() < card_rows(); ++il) {
            const Layer& L = layers_[(size_t) il];
            for (int e = 0; L.moe && (L.gu2() + L.d_bytes + 15) / 16 * 16 == bytes && e < n_expert_ &&
                            (int) fetch.size() < card_rows(); ++e)
                if (const uint8_t* m = !L.slot[(size_t) e] ? mirror(il, e) : nullptr)
                    fetch.push_back({m, stage_ + (fetch.size() % kPicks) * ahead_stride_});
        }
        const char* cf = std::getenv("STRATA_POLY_CARD_FAR");
        const bool fits = d_far_ && opt_.batch == 0 && (size_t) card_rows() * ahead_stride_ <= stage_narrow_;
        const int groups = (int) fetch.size() / kPicks;
        if (fits && !cf && !prior_.empty() && groups >= 2) {
            // each group of kPicks timed on its own, after one that wakes the bus; the median
            h2d(d_fetch_, fetch.data(), fetch.size() * sizeof(fetch[0]));
            h2d(d_nfetch_, &kPicks, sizeof(int));
            sync_st("far copy");
            std::vector<cudaEvent_t> ev((size_t) groups);
            for (cudaEvent_t& e : ev) ck(cudaEventCreate(&e), "cudaEventCreate");
            far_pull(d_fetch_, d_nfetch_, kPicks, bytes, st_);
            ck(cudaEventRecord(ev[0], cs(st_)), "far copy");
            for (int g = 1; g < groups; ++g) {
                far_pull(d_fetch_ + (size_t) g * kPicks, d_nfetch_, kPicks, bytes, st_);
                ck(cudaEventRecord(ev[(size_t) g], cs(st_)), "far copy");
            }
            ck(cudaEventSynchronize(ev.back()), "far copy");
            std::vector<float> copy;
            for (int g = 1; g < groups; ++g) {
                float ms = 0.f;
                ck(cudaEventElapsedTime(&ms, ev[(size_t) g - 1], ev[(size_t) g]), "far copy");
                copy.push_back(ms);
            }
            std::sort(copy.begin(), copy.end());
            const float copy_ms = copy[copy.size() / 2];
            // the round trip: the router's copy to the host, the host waiting for it, routing the token, and on to the
            // next launch
            ck(cudaMemsetAsync(rl_, 0, (size_t) n_expert_ * sizeof(float), cs(st_)), "round trip");
            std::vector<float> tmp(2 * (size_t) n_expert_);
            int ids[kMaxUsed];
            float w[kMaxUsed];
            std::vector<double> trip;
            for (int k = 0; k < 36; ++k) {
                const Clock::time_point t0 = Clock::now();
                copy2(rl_, h_rl_, n_expert_, xn_, h_x_, n_embd_, st_);
                ck(cudaEventRecord(ev[0], cs(st_)), "round trip");
                ck(cudaEventSynchronize(ev[0]), "round trip");
                route(il_moe, h_rl_, -1, ids, w, tmp.data());
                if (k >= 4) trip.push_back(ms_since(t0));
            }
            for (cudaEvent_t e : ev) cudaEventDestroy(e);
            std::sort(trip.begin(), trip.end());
            const double gbs = copy_ms > 0.f ? (double) kPicks * (double) bytes / copy_ms / 1e6 : 0.0;
            const double far_ms = gbs > 0 ? far_bytes / gbs / 1e6 : 0.0, host_ms = moe_layers * trip[trip.size() / 2];
            card_far_ = gbs > 0 && far_ms < host_ms;
            std::fprintf(stderr, "strata-poly: a token's experts the card lacks: %.1f MiB by the profile, %.2f ms at "
                                 "%.1f GB/s; routed on the host, %d round trips of %.0f us, %.2f ms: routed on the %s\n",
                         far_bytes / (1 << 20), far_ms, gbs, moe_layers, 1000.0 * trip[trip.size() / 2], host_ms,
                         card_far_ ? "card" : "host");
        } else {
            card_far_ = fits && cf && cf[0] == '1';
            if (card_far_)
                std::fprintf(stderr, "strata-poly: experts the card lacks: copied by the card from the mirror "
                                     "(STRATA_POLY_CARD_FAR=1)\n");
        }
    }

    // vram_ahead(): one sequence's answer (step() mixes the staging buffer with other sequences' prompt reads).
    // Whether an upload has arrived decides where an expert is computed, so a cache asked to stay as it is
    // (--expert-swaps 0, the regression tests' way to get the same answer twice) gets none.  STRATA_POLY_AHEAD=0
    // turns it off.
    const char* ahead = std::getenv("STRATA_POLY_AHEAD");
#ifdef _WIN32
    // On Windows WDDM, vram_ahead()'s per-layer cross-stream H2D + event syncs and loss of fuse_sh_gate()
    // measured ~15-20% slower on AR decode and ~6% slower on DFlash2 than keeping the pinned mirror for
    // prompt staging + cache swaps alone; require explicit STRATA_POLY_AHEAD=1 when PREFILL_FAST or WIN_DIRECT enables the mirror.
    const bool win_skip_ahead = (prefill_fast_enabled() || win_direct_mirror_) && !(ahead && ahead[0] == '1');
#else
    const bool win_skip_ahead = false;
#endif
    ahead_slots_ = std::min<int>(Ahead::kSlots, (int) (stage_narrow_ / ahead_stride_ / (kAheadGroups + 1)));
    if ((ahead && ahead[0] == '0') || win_skip_ahead || opt_.batch > 0 || opt_.expert_swaps == 0 || card_far_ ||
        !up_ || !ahead_dev_ || ahead_slots_ < 4) {
        ahead_slots_ = 0;
        return;
    }
    for (Ahead& g : ahead_) {
        for (void** e : {&g.up, &g.read}) {
            cudaEvent_t ev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
            *e = ev;
        }
        for (void*& e : g.arrived) {
            cudaEvent_t ev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
            e = ev;
        }
    }
    prefetch_k_ = kAheadGuesses;   // moe_router() scores the next layer's router
#endif
}

uint8_t* Engine::mirror_take(int il) {
    const int c = layers_[(size_t) il].trade;
    if (mirror_spare_.empty() || c < 0 || mirror_spare_[(size_t) c].empty()) return nullptr;
    uint8_t* s = mirror_spare_[(size_t) c].back();
    mirror_spare_[(size_t) c].pop_back();
    return s;
}

// Options::lock_experts: an expert that leaves the card with no spare slot goes back to the mapping, as without the
// option, and lock_loop() copies it from the files into a slot of its own; lock_settle() makes the copy the mirror's.
// Made where the expert left, the pinned memory for it and the copy back from the card took the read that took the
// cache's VRAM: on a 4090 held to 12 GiB the first reads of Qwen3.6 UD-Q3_K_M were 5-30% slower than the default's.
void Engine::lock_queue(int il, int e) {
    const size_t k = (size_t) il * (size_t) n_expert_ + (size_t) e;
    if (!lock_thread_.joinable() || lock_asked_[k]) return;
    lock_asked_[k] = 1;
    {
        std::lock_guard<std::mutex> l(lock_m_);
        lock_want_.push_back((int64_t) k);
    }
    lock_cv_.notify_one();
}

// The experts lock_queue() asks for, read from the files into slots of pieces of 32 MiB, pinned as the mirror's own
// are, between requests only: from trim() to the next read() or run().  cudaHostRegister() holds the CUDA calls of
// every other thread while it pins: a launch and a sync on another thread waited out all of it, 80-100 ms for 256
// MiB on lab-pro6000 and 128-130 ms on lab-241, 11-14 ms for 32 MiB.  A piece begun as a request comes holds the
// request up no longer than that.  Only this thread touches lock_blocks_ until the engine joins it; it reads none
// of what the main thread changes (the slots, mirror_of_).
void Engine::lock_loop() {
    lower_background_thread_priority();
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    cudaSetDevice(device_);
    const size_t ne = (size_t) n_expert_;
    std::vector<std::vector<uint8_t*>> slots((size_t) n_trade_);
    size_t grown = 0, copied = 0, left = 0;
    bool failed = false;
    for (;;) {
        int64_t k = -1;
        {
            std::unique_lock<std::mutex> l(lock_m_);
            if ((copied || left) && (lock_want_.empty() || !lock_idle_.load(std::memory_order_relaxed))) {
                size_t wait = 0;
                for (const int64_t w : lock_want_) wait += mirror_stride_[(size_t) layers_[(size_t) w / ne].trade];
                std::fprintf(stderr, "strata-poly: --lock-experts: %.0f MiB of experts that left VRAM copied from the "
                                     "model file into locked RAM (%.1f GiB more in all)%s%s\n",
                             (double) copied / (1 << 20), (double) grown / (1 << 30),
                             left ? ("; " + std::to_string(left >> 20) + " MiB of them stay in the model file, with no "
                                     "more pinned memory for them").c_str() : "",
                             wait ? ("; " + std::to_string(wait >> 20) + " MiB more wait for the end of the request "
                                     "under way").c_str() : "");
                copied = left = 0;
            }
            lock_cv_.wait(l, [&] {
                return lock_quit_ || (lock_idle_.load(std::memory_order_relaxed) && !lock_want_.empty());
            });
            if (lock_quit_) return;
            k = lock_want_.back();
            lock_want_.pop_back();
        }
        {
            const Layer& L = layers_[(size_t) k / ne];
            const size_t e = (size_t) k % ne, c = (size_t) L.trade, stride = mirror_stride_[c];
            if (slots[c].empty() && !failed) {
                const size_t n = std::max<size_t>(1, (size_t(32) << 20) / stride);
                MirrorPiece m{nullptr, n * stride, mirror_registered_};
                constexpr size_t kLockLoopHeadroom = size_t(4) << 30;
                const size_t floor_bytes = std::max<size_t>((size_t) host_min_free_bytes_, kLockLoopHeadroom);
                if (lock_loop_has_headroom(ram_available(), floor_bytes, m.bytes)) {
                    if (m.registered) {
                        m.base = host_alloc(m.bytes);
                        if (m.base) {
                            const bool overlaps = host_range_overlaps_registered(mirror_blocks_, m.base, m.bytes) ||
                                                  host_range_overlaps_registered(lock_blocks_, m.base, m.bytes);
                            if (overlaps ||
                                cudaHostRegister(m.base, m.bytes, cudaHostRegisterPortable | cudaHostRegisterMapped) !=
                                    cudaSuccess) {
                                cudaGetLastError();
                                host_free(m.base);
                                m.base = nullptr;
                            }
                        }
                    } else if (cudaMallocHost((void**) &m.base, m.bytes) != cudaSuccess) {
                        cudaGetLastError();
                        m.base = nullptr;
                    }
                    if (m.base) {
                        lock_blocks_.push_back(m);
                        for (size_t i = n; i > 0; --i) slots[c].push_back(m.base + (i - 1) * stride);
                        grown += m.bytes;
                    } else {
                        cudaGetLastError();
                        failed = true;
                    }
                }
            }
            if (slots[c].empty()) {
                left += stride;
                continue;
            }
            uint8_t* to = slots[c].back();
            slots[c].pop_back();
            const auto get = [&](uint8_t* dst, const uint8_t* src, size_t n) {
                if (!read_file(dst, src, n, true)) std::memcpy(dst, src, n);
            };
            get(to, L.exp_gate + e * L.gu_stride, L.gu_bytes);
            get(to + L.gu_bytes, L.exp_up + e * L.u_stride, L.u_bytes);
            get(to + L.gu2(), L.exp_down + e * L.d_bytes, L.d_bytes);
            copied += stride;
            std::lock_guard<std::mutex> l(lock_m_);
            lock_done_.emplace_back(k, to);
            lock_done_n_.store((int) lock_done_.size(), std::memory_order_release);
        }
    }
#endif
}

// On the main thread, between calls, where the mirror is read: each copy lock_loop() made is its expert's slot in the
// mirror, on the card again or not (refills_mirror()), unless it got one meanwhile (a spare when it left the card
// again), and then a spare, for the next one that leaves.
void Engine::lock_settle() {
    if (lock_done_n_.load(std::memory_order_acquire) == 0) return;
    std::vector<std::pair<int64_t, uint8_t*>> done;
    {
        std::lock_guard<std::mutex> l(lock_m_);
        done.swap(lock_done_);
        lock_done_n_.store(0, std::memory_order_relaxed);
    }
    for (const auto& [k, s] : done) {
        lock_asked_[(size_t) k] = 0;
        if (!mirror_of_[(size_t) k]) mirror_of_[(size_t) k] = s;
        else mirror_spare_[(size_t) layers_[(size_t) k / (size_t) n_expert_].trade].push_back(s);
    }
}

void Engine::mirror_give(int il, int e) {
    uint8_t*& m = mirror_of_[(size_t) il * (size_t) n_expert_ + (size_t) e];
    const int c = layers_[(size_t) il].trade;
    if (m && c >= 0) {
        if (up_) ck(cudaStreamSynchronize(cs(up_)), "the expert cache");
        mirror_spare_[(size_t) c].push_back(m);
    }
    m = nullptr;
}

// Queued on the main stream before what takes the VRAM slot.
void Engine::mirror_keep(int il, int e, const uint8_t* vram) {
    if (mirror_of_.empty() || mirror(il, e) || layers_[(size_t) il].mxfp8_slots) return;
    uint8_t* s = mirror_take(il);
    if (!s) return lock_queue(il, e);
    ck(cudaMemcpyAsync(s, vram, layers_[(size_t) il].slot_bytes, cudaMemcpyDeviceToHost, cs(st_)), "the expert cache");
    mirror_of_[(size_t) il * (size_t) n_expert_ + (size_t) e] = s;
}

// A MoE layer for a prompt batch: the experts on the GPU, by llama.cpp's MMQ.  A row is a token and one
// of the experts it routes to.  The rows are sorted by expert, the experts of the VRAM cache first; the other
// experts pass through the staging buffer, as many at a time as it holds.  A full batch starts the copy of
// L.ahead before it knows the routing, on a stream of its own, so the upload runs under the layer's attention.
// A call that copies only the experts it routes to leaves a share of them to the CPU, which computes them while
// the others are copied: the share that had the two take about as long (Options::cpu_share).
// --stage-next without the ring: buffer b gets layer il's experts that go ahead (next_ex_[b]), from the mapped file
// or the RAM pool, laid out as stage() lays them out in the staging buffer, on threads of their own while the layer
// before is multiplied.  On an RX 5700 XT (HIP, Windows, no pinned copy of the experts) stage() took the engine's
// thread about 45 ms a layer for Qwen4-35B-A3B's 200 experts, and the card waited for it.
void Engine::next_gather(int b, int il) {
    next_join(b);
    next_ok_[b] = false;
    const Layer& L = layers_[(size_t) il];
    const int m = (int) next_ex_[b].size();
    const size_t down_at = pad((size_t) m * L.gu_step);
    if (m <= 0 || !next_pin_[b] || down_at + (size_t) m * L.d_bytes > next_pin_bytes_) {
        next_il_[b] = -1;
        return;
    }
    next_il_[b] = il;
    next_th_[b] = std::thread([this, b, il] {
        try {
            lower_background_thread_priority();
            if (cudaSetDevice(device_) != cudaSuccess) {   // a thread starts on card 0
                cudaGetLastError();
                return;
            }
            if (next_ev_[b] && cudaEventSynchronize((cudaEvent_t) next_ev_[b]) != cudaSuccess) {
                cudaGetLastError();
                return;
            }
            const Layer& LL = layers_[(size_t) il];
            const std::vector<int32_t>& ex = next_ex_[b];
            const int cnt = (int) ex.size();
            const size_t step = LL.gu_step, d_at = pad((size_t) cnt * step);
            uint8_t* const h = next_pin_[b];
            const auto put = [&](void* dst, const void* src, size_t bytes) {
                if (stream_stage_) stage_copy_streaming(dst, src, bytes);
                else std::memcpy(dst, src, bytes);
            };
            const auto one = [&](int j) {   // (as stage()'s copy)
                const size_t e = (size_t) ex[(size_t) j];
                const uint8_t* in = pool_has(il, (int) e);
                const bool mapped = mapped_expert(il, e);
                const auto get = [&](uint8_t* dst, const uint8_t* src, size_t bytes, size_t at) {
                    if (in) put(dst, in + at, bytes);
                    else if (mapped || !read_file(dst, src, bytes)) put(dst, src, bytes);
                };
                get(h + (size_t) j * step, LL.exp_gate + e * LL.gu_stride, LL.gu_bytes, 0);
                get(h + (size_t) j * step + LL.gu_bytes, LL.exp_up + e * LL.u_stride, LL.u_bytes, LL.gu_bytes);
                get(h + d_at + (size_t) j * LL.d_bytes, LL.exp_down + e * LL.d_bytes, LL.d_bytes, LL.gu2());
            };
            // Up to 3 workers total (the engine's workers route and run the CPU's share meanwhile);
            // this thread runs slice 0 and spawns at most 2 helpers, joined via RAII on all exits.
            const int nt = std::min(3, cnt);
            std::atomic<bool> helper_err{false};
            std::thread helpers[2];
            struct JoinHelpers {
                std::thread* hs;
                int n;
                ~JoinHelpers() {
                    for (int k = 0; k < n; ++k)
                        if (hs[k].joinable()) hs[k].join();
                }
            } join_helpers{helpers, nt - 1};
            for (int k = 1; k < nt; ++k)
                helpers[k - 1] = std::thread([&, k, nt] {
                    try {
                        for (int j = k; j < cnt; j += nt) one(j);
                    } catch (...) {
                        helper_err.store(true, std::memory_order_relaxed);
                    }
                });
            for (int j = 0; j < cnt; j += nt) one(j);
            for (int k = 0; k < nt - 1; ++k)
                if (helpers[k].joinable()) helpers[k].join();
            next_ok_[b] = !helper_err.load(std::memory_order_relaxed);
        } catch (...) {
            next_ok_[b] = false;
        }
    });
}

// --stage-next without the ring, at layer il's last call of a read: layer j's experts that go ahead into the staging
// buffer on the upload stream once il's call is done with it, so that j's first call finds them (staged_, mine) and
// the copy runs while j's attention or recurrent part is computed.  With a pinned copy of the experts stage() is the
// card's own copy; without one they come from the buffer next_gather() filled.
void Engine::next_copy(int il, int j) {
    (void) il;
    if (!up_ || !ev_ahead_ || !ev_free_) return;
    Layer& LJ = layers_[(size_t) j];
    const int b = j & 1;
    std::vector<int32_t> ex;
    if (mirror_of_.empty()) {
        if (next_il_[b] != j) return;   // (not gathered: j's call copies them as before)
        next_join(b);
        if (!next_ok_[b] || next_ex_[b].empty() || !next_pin_[b]) {
            next_il_[b] = -1;
            next_ex_[b].clear();
            next_ok_[b] = false;
            return;
        }
        ex = next_ex_[b];
        const int m = (int) ex.size();
        const size_t down_at = pad((size_t) m * LJ.gu_step);
        if (down_at + (size_t) m * LJ.d_bytes + kTail > stage_bytes_ + 256 + kTail ||
            down_at + (size_t) m * LJ.d_bytes > next_pin_bytes_) {
            next_il_[b] = -1;
            next_ex_[b].clear();
            next_ok_[b] = false;
            return;
        }
        ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) ev_free_, 0), "expert staging");
        staged_il_ = -1;
        ring_il_ = -1;
        ck(cudaMemcpyAsync(stage_, next_pin_[b], (size_t) m * LJ.gu_step, cudaMemcpyHostToDevice, cs(up_)), "expert staging");
        ck(cudaMemcpyAsync(stage_ + down_at, next_pin_[b] + down_at, (size_t) m * LJ.d_bytes, cudaMemcpyHostToDevice,
                           cs(up_)),
           "expert staging");
        ck(cudaMemsetAsync(stage_ + down_at + (size_t) m * LJ.d_bytes, 0, kTail, cs(up_)), "expert staging");
        ck(cudaEventRecord((cudaEvent_t) next_ev_[b], cs(up_)), "expert staging");
        next_il_[b] = -1;   // (a read after this one gathers them again)
        next_ok_[b] = false;
    } else {
        plan_ahead(LJ, j);
        if (LJ.ahead.empty()) return;
        ex.assign(LJ.ahead.begin(), LJ.ahead.end());
        ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) ev_free_, 0), "expert staging");
        stage(LJ, ex.data(), (int) ex.size(), up_);
    }
    ck(cudaEventRecord((cudaEvent_t) ev_ahead_, cs(up_)), "expert staging");
    staged_ = std::move(ex);
    staged_il_ = j;
    next_up_il_ = j;
}

void Engine::moe_rows(Layer& L, int il, int n) {
    if (prompt_lent_ || work_lent_)
        throw std::logic_error("a prompt's experts with their buffers lent to the expert cache");
    const int rr = n * n_used_;
    if (soft_mmap_ && host_min_free_bytes_ && !all_cached()) {
        // A long prefill can fault in many GiB before it returns to the server's pressure poll.
        // Leave room for this layer's distinct experts. Only sacrifice hot pages below the floor itself.
        const size_t layer_bytes = saturating_mul_sz((size_t) std::min(n_expert_, rr), L.gu2() + L.d_bytes);
        trim_soft_budget(saturating_add_sz(host_min_free_bytes_, layer_bytes));
    }
    const size_t cap = (size_t) rows_ * n_used_;
    const bool ahead = opt_.stage_ahead > 0 && (n >= opt_.stage_ahead || shared_ahead_);
    // STRATA_POLY_STAGE_RING: the staged rounds go through the buffer's two halves in turn, each copied on the upload
    // stream once the half is free and multiplied once it has arrived, so that the copy of a round goes on under the
    // multiplication of the one before it, the next layer's first rounds' under this layer's last.
    int ring_n = 0;
#if defined(STRATA_GPU_METAL)
    const bool split_ok = false;
#else
    const bool split_ok = Mmq::split_exact((int) L.gu_type, L.mixed() ? n_ff_exp_ : 2 * n_ff_exp_) &&
                          (!L.mixed() || Mmq::split_exact((int) L.u_type, n_ff_exp_)) &&
                          Mmq::split_exact((int) L.d_type, n_embd_);
#endif
    const bool ring = opt_.stage_ring && (ahead || split_ok) && ring_plan(&ring_n);
    unsigned ring_base = ring_seq_;   // (a call that finds its experts in the halves keeps their places: below)
    const auto ring_copy = [&](Layer& LL, const int32_t* ex, int m, unsigned slot, bool alone) {
        if (ring_next_il_ >= 0) {
            for (int k = 0; k < ring_next_rounds_; ++k) {
                if (slot == ((ring_next_base_ + (unsigned) k) & 1u)) {
                    ring_next_il_ = -1;
                    break;
                }
            }
        }
        if (!ahead && ev_free_) ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) ev_free_, 0), "expert staging");
        ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) ev_slot_free_[slot], 0), "expert staging");
        ring_staging_ = true;
        stage(LL, ex, m, up_, alone, (size_t) slot * ring_stride_);
        ring_staging_ = false;
        ck(cudaEventRecord((cudaEvent_t) ev_slot_ready_[slot], cs(up_)), "expert staging");
    };
    const bool spare = !ahead && opt_.cpu_share != 0 && !all_cached();   // the CPU may take some (below)
    // The layer's tables.  tok and place: a row's token, and its place among that token's experts.  bounds: each
    // expert's first row.  rel: the same for the experts of a staging round, counted from the round's first row.
    // w: the weight of each place.
    int32_t* tok = h_tab_;
    int32_t* place = tok + cap;
    int32_t* bounds = place + cap;
    int32_t* rel = bounds + n_expert_ + 1;
    float* w = (float*) (rel + 2 * n_expert_ + 2);
    int32_t* cb = (int32_t*) (w + cap);   // per class: the cached experts' first rows, in the order of the slots
    // STRATA_POLY_STAGED_TILES: per size class and round, the staged experts' first rows (tb), and the same counted
    // from the round's first row (tb + n_tile * tile_row)
    int32_t* tb = cb + kClasses * ((size_t) n_expert_ + 1);
    router_scores(L, n);
    // Routed on the card, a batch hands the host its picks: the host took longer to route a batch of 1,024 tokens
    // than the card took for its experts.
    const bool on_card = route_card(il, n, d_ids_, d_wts_);
    if (on_card) {
        copy2(d_ids_, h_ids_, rr, d_wts_, w, rr, st_);
        if (spare) copy2(xn_, h_x_, n * n_embd_, nullptr, nullptr, 0, st_);
    } else if (spare) {
        copy2(rl_, h_rl_, n * n_expert_, xn_, h_x_, n * n_embd_, st_);
    } else {
        ck(cudaMemcpyAsync(h_rl_, rl_, (size_t) n * n_expert_ * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
           "router");
    }
    ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");

    moe_shared(L, il, n);

    // read() takes a layer's calls one after the other, so the buffer may hold this layer's experts from the
    // call before (staged_).  The ones copied ahead do not depend on the routing and are this call's too.  A
    // later round is this call's only if it routes to the same experts, and waiting to see means nothing is
    // copied ahead meanwhile.  That pays when the card gets to the routing in under half the time the copy
    // ahead takes: most of that copy then holds the card up.
    //
    // A small call on its own copies only the experts it routes to.  With another launch's experts the batched
    // kernels would split its sums another way, so it cannot take what a call before it left.  In a read of
    // several calls it copies ahead as the others do, and the copy is theirs too.
    if (ahead) plan_ahead(L, il);
    const int n_ahead = ahead ? (int) L.ahead.size() : 0;
    // Under a freeze the staging decisions are the measured times', and those are the machine's, not the
    // request's: a frozen answer takes the staging as it finds it, which is what the first token saw.
    // A layer's next call, in a read of several, finds its experts where the call before left them, as `mine` does for the
    // one buffer: when that call copied them all ahead (its rounds are the ahead rounds and no others) and they are the
    // same, nothing is copied and the rounds keep their halves.
    const bool ring_mine = ring && n_ahead > 0 && ring_il_ == il && ring_ahead_.size() == (size_t) n_ahead &&
                           std::equal(L.ahead.begin(), L.ahead.begin() + n_ahead, ring_ahead_.begin());
    if (ring_mine) ring_base = ring_held_base_;
    // STRATA_POLY_STAGE_NEXT: the last call of the layer before copied this layer's rounds into the halves as its own
    // rounds left them (card() below); they are this call's when they are the same
    const bool ring_next_mine = ring && !ring_mine && n_ahead > 0 && ring_next_il_ == il &&
                                ring_next_ahead_.size() == (size_t) n_ahead &&
                                std::equal(L.ahead.begin(), L.ahead.begin() + n_ahead, ring_next_ahead_.begin());
    if (ring_next_mine) ring_base = ring_next_base_;
    if (ring_next_il_ == il) ring_next_il_ = -1;   // taken, or a copy the up stream orders before this call's own
    const bool ring_have = ring_mine || ring_next_mine;
    const bool mine = !ring && ahead && staged_il_ == il &&
                      (staged_ == L.ahead || (freeze_experts_ ? true : 2 * route_ms_ < ahead_ms_));
    const bool early = n_ahead > 0 && !mine;
    if (mine && next_up_il_ == il) {   // the layer before copied them on the upload stream (next_copy())
        ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_ahead_, 0), "expert staging");
        next_up_il_ = -1;
    }
    // --stage-next without the ring: the next MoE layer of the read, whose experts that go ahead this layer's last call
    // copies (next_copy()); without a pinned copy of them, gathered meanwhile (next_gather())
    int next_j = -1;
    if (opt_.stage_next && !opt_.stage_ring && !ring && ahead && next_read_ && up_ && ev_ahead_ && ev_free_) {
        int j = il + 1;
        while (j < hi_ && !layers_[(size_t) j].moe) ++j;
        if (j < hi_) next_j = j;
        const int b = j & 1;
        if (next_j >= 0 && mirror_of_.empty() && next_il_[b] != j) {
            Layer& LJ = layers_[(size_t) j];
            plan_ahead(LJ, j);
            if (!LJ.ahead.empty()) {
                next_join(b);
                const size_t need = stage_bytes_ + 256 + kTail;
                if (next_pin_bytes_ < need || !next_pin_[0] || !next_pin_[1]) {
                    drop_next_gather();
                    for (int k = 0; k < 2; ++k) {
                        if (next_ev_[k]) ck(cudaEventSynchronize((cudaEvent_t) next_ev_[k]), "expert staging");
                        hfree(next_pin_[k]);
                        next_pin_[k] = nullptr;
                    }
                    next_pin_bytes_ = 0;
                    for (int k = 0; k < 2; ++k) {
                        next_pin_[k] = (uint8_t*) hmalloc(need, "pinned memory");
                        if (!next_ev_[k]) {
                            cudaEvent_t ev = nullptr;
                            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
                            next_ev_[k] = ev;
                        }
                    }
                    next_pin_bytes_ = need;
                }
                next_ex_[b].assign(LJ.ahead.begin(), LJ.ahead.end());
                next_gather(b, j);
            }
        }
    }
    int n_early = 0;   // the ring's rounds copied already
    if (early && ring) {
        for (int c = 0; c * ring_n < n_ahead; ++c, ++n_early)
            if (!ring_have)
                ring_copy(L, L.ahead.data() + (size_t) c * ring_n, std::min(ring_n, n_ahead - c * ring_n),
                          (ring_base + (unsigned) c) & 1u, false);
    } else if (early) {
        const Clock::time_point t = Clock::now();
        // the buffer is free once the layer before has read it
        ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) ev_free_, 0), "expert staging");
        stage(L, L.ahead.data(), n_ahead, up_);
        ck(cudaEventRecord((cudaEvent_t) ev_ahead_, cs(up_)), "expert staging");
        if (!freeze_experts_) {   // the measured times are the machine's, not the request's: keep them out of a freeze
            ahead_ms_ = ms_since(t);
            // out already: how long before is not known until a call waits for it
            route_ms_ = cudaEventQuery((cudaEvent_t) ev_) == cudaSuccess ? 0 : ahead_ms_;
        }
    }

    const Clock::time_point t0 = Clock::now();
    ck(cudaEventSynchronize((cudaEvent_t) ev_), "router");
    if (ahead && !early && !freeze_experts_) route_ms_ = ms_since(t0);
    stats_.route_wait_ms += ms_since(t0);

    const size_t cb_row = (size_t) n_expert_ + 1;
    const int32_t* d_tok = tab_;
    const int32_t* d_place = d_tok + cap;
    const int32_t* d_bounds = d_place + cap;
    const int32_t* d_rel = d_bounds + n_expert_ + 1;
    const float* d_w = (const float*) (d_rel + 2 * n_expert_ + 2);
    const int32_t* d_cb = (const int32_t*) (d_w + cap);
    const int32_t* d_tb = d_cb + kClasses * cb_row;

    // A token's routing is a softmax over every expert and a search for the largest few.  On one thread it was
    // 0.9 s of the 2.4 s a 7,709-token prompt took with 40 layers of 256 experts, so the host's threads take a
    // stretch of tokens each.
    const int parts = on_card ? 0 : std::min(workers_->threads(), (n + kStageRows - 1) / kStageRows);
    if (on_card) std::copy(h_ids_, h_ids_ + rr, ids_.begin());
    if (parts > 0) workers_->run(parts, [&](int p) {
        float* tmp = route_tmp_.data() + (size_t) p * 2 * n_expert_;
        const int end = (int) ((int64_t) n * (p + 1) / parts);
        for (int t = (int) ((int64_t) n * p / parts); t < end; ++t)
            route(il, h_rl_ + (size_t) t * n_expert_, tok_ ? tok_[t] : -1, ids_.data() + (size_t) t * n_used_,
                  w + (size_t) t * n_used_, tmp);
    });
    count_.assign((size_t) n_expert_, 0);
    for (int i = 0; i < rr; ++i) {
        const int32_t id = ids_[(size_t) i];
        if (id < 0 || id >= n_expert_) continue;
        ++count_[(size_t) id];
        ++use_[(size_t) il * n_expert_ + (size_t) id];
        if (pool_) prompt_use_[(size_t) il * n_expert_ + (size_t) id] += 1.f;
    }
    if (pool_ && il == first_moe_layer()) prompt_rows_ += n;
    // The CPU computes some of the routed experts outside VRAM while the others are copied: the ones the fewest
    // tokens chose, whose copy costs as much as any other's and which cost the CPU about as much as their tokens.
    int n_spare = 0, n_cpu = 0;
    const int size = std::clamp((int) std::bit_width((unsigned) n) - 6, 0, 4);   // which of share_
    on_cpu_.assign((size_t) n_expert_, 0);
    if (spare) {
        spare_.clear();
        // under the RAM budget, the ones in kept_, pool_, or cold_lut only: the card gets the others through the staging buffer
        const uint8_t* kept = kept_.empty() ? nullptr : kept_.data() + (size_t) il * n_expert_;
        for (int e = 0; e < n_expert_; ++e)
            if (count_[(size_t) e] > 0 && !L.slot[(size_t) e] &&
                ((!pool_ && opt_.ram_experts_mib < 0 && !bounded_pinned_) || (kept && kept[e]) ||
                 pool_has(il, e) || has_cold_lut(il, e)))
                spare_.push_back(e);
        std::stable_sort(spare_.begin(), spare_.end(),
                         [&](int32_t a, int32_t b) { return count_[(size_t) a] < count_[(size_t) b]; });
        n_spare = (int) spare_.size();
        const double s = opt_.cpu_share > 0 ? std::min(opt_.cpu_share, 1.f) : share_[size];
        n_cpu = (int) std::lround(s * n_spare);
        for (int j = 0; j < n_cpu; ++j) on_cpu_[(size_t) spare_[(size_t) j]] = 1;
    }
    // The cached experts that have rows, class after class and a class's in the order of the slots (chan_ has
    // every cached expert in that order); the experts already on their way; then the others that have rows.
    chan_.clear();
    for (int e = 0; e < n_expert_; ++e)
        if (L.slot[(size_t) e]) chan_.push_back(e);
    std::sort(chan_.begin(), chan_.end(),
              [&](int32_t a, int32_t b) { return L.slot[(size_t) a] < L.slot[(size_t) b]; });
    const int n_chan = (int) chan_.size();
    group_.clear();
    for (int c = 0; c < kClasses; ++c)
        for (const int32_t e : chan_)
            if (count_[(size_t) e] > 0 && tile_class(count_[(size_t) e]) == c) group_.push_back(e);
    const int n_cached = (int) group_.size();
    group_.insert(group_.end(), L.ahead.begin(), L.ahead.begin() + n_ahead);
    sent_.assign((size_t) n_expert_, 0);
    for (int j = 0; j < n_ahead; ++j) sent_[(size_t) L.ahead[(size_t) j]] = 1;
    for (int e = 0; e < n_expert_; ++e)
        if (count_[(size_t) e] > 0 && !L.slot[(size_t) e] && !sent_[(size_t) e] && !on_cpu_[(size_t) e])
            group_.push_back(e);
    const int n_group = (int) group_.size();
    auto rows_of = [&](int g) { return count_[(size_t) group_[(size_t) g]]; };

    const size_t gu2 = L.gu2(), step = L.gu_step;   // a slot's down is gu2 in; staged experts are step apart
    // a round is what the staging buffer holds at a time; round_ has the first group of each, and the end
    const int per_round = ring ? ring_n : (int) (stage_bytes_ / (step + L.d_bytes));
    round_.assign(1, n_cached);
    if (n_ahead > 0 && ring) {   // a half each: the rounds copied ahead are the first
        for (int a = 0; a < n_ahead; a += ring_n) round_.push_back(n_cached + std::min(a + ring_n, n_ahead));
    } else if (n_ahead > 0) {
        round_.push_back(n_cached + n_ahead);
    }
    while (round_.back() < n_group) round_.push_back(std::min(round_.back() + per_round, n_group));
    const int n_round = (int) round_.size() - 1;
    const int n_tile = (int) staged_tiles_.size() + 1;   // the size classes of a round's experts
    const size_t tile_row = (size_t) 2 * n_expert_ + 2;
    const auto tile_of = [&](int rows) {
        int t = 0;
        while (t < n_tile - 1 && rows > staged_tiles_[(size_t) t]) ++t;
        return t;
    };
    std::fill(first_.begin(), first_.end(), 0);
    int at = 0;
    for (int g = 0; g < n_cached; ++g) {
        bounds[g] = at;
        first_[(size_t) group_[(size_t) g]] = at;
        at += rows_of(g);
    }
    bounds[n_cached] = at;
    round_row_.assign((size_t) n_round + 1, 0);
    if (n_tile == 1) {
        for (int g = n_cached; g < n_group; ++g) {
            bounds[g] = at;
            first_[(size_t) group_[(size_t) g]] = at;
            at += rows_of(g);
        }
        bounds[n_group] = at;
        for (int r = 0; r <= n_round; ++r) round_row_[(size_t) r] = bounds[round_[(size_t) r]];
    } else {
        // A round's rows lie class after class, and a class has bounds in which the other classes' experts have none
        // (as the cached experts' cb below), so that a launch's tile is as wide as its class's largest expert needs.
        // A row's product does not depend on the tile it is in, so the results are one launch's (within rounding
        // where MMQ uses stream-k).
        for (int r = 0; r < n_round; ++r) {
            const int g0 = round_[(size_t) r], m = round_[(size_t) r + 1] - g0;
            round_row_[(size_t) r] = at;
            for (int k = 0; k < n_tile; ++k) {
                int32_t* ta = tb + (size_t) k * tile_row + (size_t) (g0 - n_cached + r);
                int32_t* tr = ta + (size_t) n_tile * tile_row;
                for (int j = 0; j < m; ++j) {
                    ta[j] = at;
                    tr[j] = at - round_row_[(size_t) r];
                    if (tile_of(rows_of(g0 + j)) == k) {
                        first_[(size_t) group_[(size_t) (g0 + j)]] = at;
                        at += rows_of(g0 + j);
                    }
                }
                ta[m] = at;
                tr[m] = at - round_row_[(size_t) r];
            }
        }
        round_row_[(size_t) n_round] = at;
        bounds[n_group] = at;
    }
    const int rg = at;   // the card's rows
    host_.clear();
    const ExpertScales es = expert_scales(L, d_ex_);
    for (int i = 0; i < rr; ++i) {
        const int32_t id = ids_[(size_t) i];
        if (id < 0 || id >= n_expert_) {
            w[i] = 0.f;
            continue;
        }
        const size_t e = (size_t) id;
        if (!L.h_s_down.empty()) w[i] *= L.h_s_down[e];   // NVFP4's down scale goes on the weight (ExpertScales)
        if (on_cpu_[e]) {   // by token, as cpu_experts() takes them, and nothing of it in the card's sum
            const float gs = es.gate ? L.h_s_gate[e] : 1.f, us = es.up ? L.h_s_up[e] : 1.f;
            if (const uint8_t* p = pool_has(il, (int) e))
                host_.push_back({p, p + L.gu_bytes, p + L.gu2(), w[i], i / n_used_, gs, us});
            else if (const uint8_t* m = mirror(il, (int) e))
                host_.push_back({m, m + L.gu_bytes, m + L.gu2(), w[i], i / n_used_, gs, us});
            else {
                host_.push_back({L.exp_gate + e * L.gu_stride, L.exp_up + e * L.u_stride, L.exp_down + e * L.d_bytes,
                                 w[i], i / n_used_, gs, us});
                clear_host_dropped(il, e);
            }
            if (cold_lut_active() && attach_cold_lut(il, (int) e, host_.back())) ++stats_.tmac_cpu_experts;
            w[i] = 0.f;
            continue;
        }
        const int row = first_[e]++;
        tok[row] = i / n_used_;
        place[row] = i;
        h_ex_[row] = (int32_t) e;
    }
    for (int r = 0; n_tile == 1 && r < n_round; ++r)
        for (int g = round_[(size_t) r]; g <= round_[(size_t) r + 1]; ++g)
            rel[g - n_cached + r] = bounds[g] - bounds[round_[(size_t) r]];
    // A class's launch runs over every cached expert of a run of slots, and the others must have no rows in it:
    // cb has, for each class, where an expert's rows start when only that class's experts have any.
    for (int c = 0, at = 0; c < kClasses; ++c) {
        int32_t* b = cb + (size_t) c * cb_row;
        for (int j = 0; j < n_chan; ++j) {
            b[j] = at;
            const int rows = count_[(size_t) chan_[(size_t) j]];
            if (rows > 0 && tile_class(rows) == c) at += rows;
        }
        b[n_chan] = at;
    }
    const size_t n_tab =
        3 * cap + 3 * (size_t) n_expert_ + 3 + kClasses * cb_row + 2 * n_tile * tile_row * (n_tile > 1);
    const int n_ex = (es.gate || es.up) && rg > 0 ? rg : 0;
    // A read of several calls copies each layer's experts outside the cache ahead (up_), and a copy of the tables
    // would wait behind them: there a kernel reads them from pinned memory.  A call alone keeps the copy.
    if (kernel_tables_ && opt_.stage_ahead > 0 && shared_ahead_) {
        copy2(h_tab_, tab_, (int) n_tab, h_ex_, d_ex_, n_ex, st_);
    } else {
        ck(cudaMemcpyAsync(tab_, h_tab_, n_tab * sizeof(int32_t), cudaMemcpyHostToDevice, cs(st_)), "expert rows");
        if (n_ex > 0)
            ck(cudaMemcpyAsync(d_ex_, h_ex_, (size_t) n_ex * sizeof(int32_t), cudaMemcpyHostToDevice, cs(st_)),
               "expert rows");
    }

    const int rc = bounds[n_cached];   // the rows of the cached experts
    stats_.batch_cached += rc;
    stats_.batch_staged += rg - rc;

    const float limit = clamp_exp_[(size_t) il];
    const int gt = (int) L.gu_type, ut = (int) L.u_type, dt = (int) L.d_type;
    const bool guard = half_sum_guard_ && Mmq::half_sums(dt);   // the down rows keep their sums in halves
    const int64_t ff = n_ff_exp_, ff2 = 2 * ff;
    // swiglu's rows quantized for down as they are made, where down takes them as int8 (the same numbers, and
    // neither the floats between the two kernels nor a launch: a 2,048-token batch of LFM2.5 writes and reads 50 MB)
    const bool fused = !gelu_ && situ_beta_ <= 0 && !guard && Mmq::int8(dt, ff);
    // A mixed layer multiplies gate and up apart, n_ff rows each, up's into the second half of a row: its rows
    // quantized for up's type too, since quantize() writes them for the matrix type they meet.
    const int64_t gu_rows = L.mixed() ? ff : ff2;
    // Gate and up read each token's row once for every expert it chose: where the product can read rows by index,
    // the call's n rows are quantized once and each expert's rows read by token, where they were quantized once an
    // expert (rg rows), 8 times the work for Qwen3.6.
    const bool by_token = Mmq::reads_by_index(gt, n_embd_) && (!L.mixed() || Mmq::reads_by_index(ut, n_embd_));
    const int32_t* tok_of = by_token ? d_tok : nullptr;
    const int64_t q_rows = by_token ? n : rg;
    const auto up_mul = [&](const uint8_t* w, size_t stride, int m, const int32_t* bounds, int64_t most) {
        if (L.mixed())
            mmq_->mul(w + L.gu_bytes, ut, ff, n_embd_, stride, m, mqu_, bounds, iota_, q_rows, most, gu_ + ff, ff2, st_,
                      tok_of);
    };
    // expert_tiles_: the cached experts' slots as offsets from the lowest one, for a launch a class (Mmq::mul_at())
    const uint8_t* slot0 = nullptr;
    const bool nv4_at = Mmq::nvfp4_fast();
    const auto takes_at = [&](int t, int64_t cols) { return Mmq::int8(t, cols) || (nv4_at && Mmq::nvfp4(t, cols)); };
    bool by_at = d_slot_at_ && n_cached > 0 && !L.mixed() && takes_at(gt, n_embd_) && takes_at(dt, ff);
    if (by_at) {
        for (int g = 0; g < n_cached; ++g) {
            const uint8_t* p = L.slot[(size_t) group_[(size_t) g]];
            if (!slot0 || p < slot0) slot0 = p;
        }
        by_at = by_at && ((uintptr_t) slot0 % 16 == 0) && (gu2 % 16 == 0);
        for (int g = 0; g < n_cached; ++g) {
            h_slot_at_[g] = L.slot[(size_t) group_[(size_t) g]] - slot0;
            by_at = by_at && h_slot_at_[g] % 16 == 0;
        }
        // by a kernel that reads them from pinned memory, as the tables: a copy would wait behind the experts the
        // copy engine is taking to the card, and the cached experts' launches behind it
        if (by_at) copy2(h_slot_at_, d_slot_at_, 2 * n_cached, nullptr, nullptr, 0, st_);
    }
    // the cached experts lie class after class in group_: a launch for each class with rows, over all of its experts
    // (Metal's Mmq has no mul_at(): by_at is never set there)
    const auto mul_at = [&](const uint8_t* w, int g0, int t, int64_t w_rows, int64_t w_cols, int m, const void* xq,
                            const int32_t* ids, int64_t total, int most, float* dst, int64_t ld, const int32_t* from) {
#if !defined(STRATA_GPU_METAL)
        mmq_->mul_at(w, d_slot_at_ + g0, t, w_rows, w_cols, m, xq, d_bounds + g0, ids, total, most, dst, ld, st_, from);
#else
        (void) w, (void) g0, (void) t, (void) w_rows, (void) w_cols, (void) m, (void) xq, (void) ids, (void) total,
            (void) most, (void) dst, (void) ld, (void) from;
#endif
    };
    const auto each_class_at = [&](auto&& launch) {
        for (int g0 = 0; g0 < n_cached;) {
            const int c = tile_class(rows_of(g0));
            int g1 = g0, most = 0;
            for (; g1 < n_cached && tile_class(rows_of(g1)) == c; ++g1) most = std::max(most, rows_of(g1));
            launch(g0, g1 - g0, most);
            g0 = g1;
        }
    };
    int holds = -1;   // the round in the buffer when this call is done
    // The card's part.  With the CPU's beside it, the rows of its experts' places are left at nothing.
    const auto card = [&] {
        std::vector<char> ring_sent;
        const auto round_rows = [&](int r) { return round_row_[(size_t) r + 1] - round_row_[(size_t) r]; };
        if (ring) {
            ring_sent.assign((size_t) n_round, 0);
            for (int c = 0; c < n_early && c < n_round; ++c) ring_sent[(size_t) c] = 1;
            for (int c = n_early; c < std::min(2, n_round); ++c)
                if (round_rows(c) > 0) {
                    ring_copy(L, group_.data() + round_[(size_t) c], round_[(size_t) c + 1] - round_[(size_t) c],
                              (ring_base + (unsigned) c) & 1u, n_cpu > 0);
                    ring_sent[(size_t) c] = 1;
                }
        }
        if (n_cpu > 0) ck(cudaMemsetAsync(dx_, 0, (size_t) rr * n_embd_ * sizeof(float), cs(st_)), "expert rows");
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
        const bool mxfp8_cached =
            L.mxfp8_slots && n_cached > 0 && n_cached <= moe_mxfp8::kMaxExperts && !(situ_beta_ > 0) &&
            mxfp8_blk_off_ != nullptr && mxfp8_blobs_ != nullptr && h_mxfp8_blobs_ != nullptr;
        if (mxfp8_cached) {
            for (int g = 0; g < n_cached; ++g)
                h_mxfp8_blobs_[g] = (unsigned long long) (uintptr_t) L.slot[(size_t) group_[(size_t) g]];
            copy2(h_mxfp8_blobs_, mxfp8_blobs_, 2 * n_cached, nullptr, nullptr, 0, st_);
            moe_mxfp8::plan_blocks(d_bounds, n_cached, mxfp8_blk_off_, st_);
            moe_mxfp8::quantize_act_f32(xn_, n, n_embd_, n_embd_, mq_, st_);
            const int64_t blocks = moe_mxfp8::max_prefill_blocks(rc, n_cached);
            moe_mxfp8::PrefillArgs gu{};
            gu.blobs = mxfp8_blobs_;
            gu.w_off = 0;
            gu.w_rows = ff2;
            gu.w_cols = n_embd_;
            gu.n = n_cached;
            gu.act = mq_;
            gu.act_rows = n;
            gu.bounds = d_bounds;
            gu.blk_off = mxfp8_blk_off_;
            gu.blocks = blocks;
            gu.ids = d_tok;
            gu.dst = hx_;
            gu.ld_dst = ff;
            gu.swiglu = true;
            gu.gelu = gelu_;
            gu.clamp_limit = limit;
            moe_mxfp8::run_prefill(gu, st_);
            if (rc > 0) {
                moe_mxfp8::quantize_act_f32(hx_, rc, ff, ff, mq2_, st_);
                moe_mxfp8::PrefillArgs dn{};
                dn.blobs = mxfp8_blobs_;
                dn.w_off = 2 * L.mxfp8_gu_bytes;
                dn.w_rows = n_embd_;
                dn.w_cols = ff;
                dn.n = n_cached;
                dn.act = mq2_;
                dn.act_rows = rc;
                dn.bounds = d_bounds;
                dn.blk_off = mxfp8_blk_off_;
                dn.blocks = blocks;
                dn.dst_ids = d_place;
                dn.dst = dx_;
                dn.ld_dst = n_embd_;
                dn.swiglu = false;
                moe_mxfp8::run_prefill(dn, st_);
            }
            // If staged Q8_0 experts follow, quantize xn_ into mq_ for MMQ now.
            if (rg > rc) Mmq::quantize(xn_, tok_of ? nullptr : d_tok, mq_, gt, n_embd_, n_embd_, q_rows, st_);
        } else
#endif
        {
        if (rg > 0) Mmq::quantize(xn_, tok_of ? nullptr : d_tok, mq_, gt, n_embd_, n_embd_, q_rows, st_);
        if (rg > 0 && L.mixed()) Mmq::quantize(xn_, tok_of ? nullptr : d_tok, mqu_, ut, n_embd_, n_embd_, q_rows, st_);

        // The cached experts whose slots lie one behind the other are the matrices of one launch, as the experts of
        // a staging round are; a launch for each class that has rows among them.  The cache is filled a layer's
        // experts side by side, so that is the whole layer until experts trade slots (follow()).  A launch for each
        // expert was a sixth of a long prompt's time in a model with 256 experts a layer.
        auto slot_of = [&](int j) { return L.slot[(size_t) chan_[(size_t) j]]; };
        runs_.clear();
        for (int j = 0; j < n_chan;) {
            int m = 1, most[kClasses] = {}, first_c[kClasses], last_c[kClasses];
            for (int c = 0; c < kClasses; ++c) { first_c[c] = j + n_chan; last_c[c] = -1; }
            while (j + m < n_chan && slot_of(j + m) == slot_of(j + m - 1) + L.slot_bytes) ++m;
            for (int i = j; i < j + m; ++i) {
                const int rows = count_[(size_t) chan_[(size_t) i]];
                if (rows > 0) {
                    const int c = tile_class(rows);
                    most[c] = std::max(most[c], rows);
                    first_c[c] = std::min(first_c[c], i);
                    last_c[c] = std::max(last_c[c], i);
                }
            }
            for (int c = 0; c < kClasses; ++c) {
                if (most[c] <= 0) continue;
#if defined(STRATA_GPU_METAL)
                if (opt_.metal_optimize) {
                    runs_.push_back({c, first_c[c], last_c[c] - first_c[c] + 1, most[c]});
                    continue;
                }
#endif
                runs_.push_back({c, j, m, most[c]});
            }
            j += m;
        }
        if (by_at) {
            each_class_at([&](int g0, int m, int most) {
                mul_at(slot0, g0, gt, gu_rows, n_embd_, m, mq_, iota_, q_rows, most, gu_, ff2, tok_of);
            });
        } else {
            for (const Run& r : runs_) {
                mmq_->mul(slot_of(r.j), gt, gu_rows, n_embd_, L.slot_bytes, r.m, mq_, d_cb + (size_t) r.c * cb_row + r.j,
                          iota_, q_rows, r.most, gu_, ff2, st_, tok_of);
                up_mul(slot_of(r.j), L.slot_bytes, r.m, d_cb + (size_t) r.c * cb_row + r.j, r.most);
            }
        }
        if (rc > 0) {
            if (fused) {
                swiglu_clamp_i8_rows(gu_, mq2_, n_ff_exp_, rc, limit, st_, &es);
            } else {
                bool act_half = false;
                if (!guard) {
                    if (situ_beta_ > 0) act_half = situ_half_rows(gu_, mq2_, n_ff_exp_, rc, situ_beta_, situ_lb_, st_, &es);
                    else if (gelu_) act_half = geglu_half_rows(gu_, mq2_, n_ff_exp_, rc, st_, &es);
                    else act_half = swiglu_clamp_half_rows(gu_, mq2_, n_ff_exp_, rc, limit, st_, &es);
                }
                if (!act_half) {
                    if (situ_beta_ > 0) situ_rows(gu_, hx_, n_ff_exp_, rc, situ_beta_, situ_lb_, st_, nullptr, &es);
                    else if (gelu_) geglu_rows(gu_, hx_, n_ff_exp_, rc, st_, &es);
                    else swiglu_clamp_rows(gu_, hx_, n_ff_exp_, rc, limit, st_, &es);
                    if (guard) guard_half_sums(hx_, ff, n_ff_exp_, rc, hf_, st_);
                    Mmq::quantize(hx_, nullptr, mq2_, dt, ff, ff, rc, st_);
                }
            }
        }
        if (by_at) {
            each_class_at([&](int g0, int m, int most) {
                mul_at(slot0 + gu2, g0, dt, n_embd_, ff, m, mq2_, d_place, rc, most, dx_, n_embd_, nullptr);
            });
        } else {
            for (const Run& r : runs_)
                mmq_->mul(slot_of(r.j) + gu2, dt, n_embd_, ff, L.slot_bytes, r.m, mq2_,
                          d_cb + (size_t) r.c * cb_row + r.j, d_place, rc, r.most, dx_, n_embd_, st_);
        }
        if (guard && rc > 0) scale_rows(dx_, n_embd_, n_embd_, rc, d_place, hf_, false, st_);
        }

        // The round the buffer holds goes first and is not copied.  If it holds none of this call's, the experts
        // that go ahead are copied last, so the next call finds them.  The order does not change a round's launches.
        int kept = -1;
        for (int r = 0; r < n_round && mine && kept < 0; ++r) {
            const auto first = group_.begin() + round_[(size_t) r], last = group_.begin() + round_[(size_t) r + 1];
            if ((size_t) (last - first) == staged_.size() && std::equal(first, last, staged_.begin())) kept = r;
        }
        const int from = mine && kept < 0 ? 1 : 0;
        holds = ring ? -1 : early ? 0 : kept;
        // The ring: the rounds whose copy is enqueued.  Those of the first two rounds that were not copied before the
        // routing went at the top of card() so up_ overlaps with the cached experts' launches on st_, and each round's
        // multiplications are followed by the copy of the round two on, into the half it has just left.
        // STRATA_POLY_STAGE_NEXT: the last call of this layer in a read goes on into the next MoE layer's rounds, the
        // ones copied ahead of its routing (plan_ahead() does not depend on it): round k of that layer is "round
        // n_round + k" of this one, copied into the half this call's round n_round + k - 2 leaves, or at once where
        // that half is free already.  The bus then copies the next layer's experts while this one multiplies and
        // the next one's attention runs, where it waited for the host to reach the next layer.  Only where every
        // round of both layers is one copied ahead, so no later round of either takes a half the other holds.
        Layer* LN = nullptr;
        int nx_il = -1, nx_n = 0, nx_rounds = 0;
        if (ring && opt_.stage_next && ring_next_read_ && ring_next_il_ < 0 && n_early == n_round && n_round <= 2) {
            int j = il + 1;
            while (j < hi_ && !layers_[(size_t) j].moe) ++j;
            if (j < hi_) {
                Layer& LJ = layers_[(size_t) j];
                plan_ahead(LJ, j);
                int outside = 0;
                for (int e = 0; e < n_expert_; ++e) outside += LJ.slot[(size_t) e] ? 0 : 1;
                const int nj = (int) LJ.ahead.size(), rj = (nj + ring_n - 1) / ring_n;
                // a round of the next layer into a half this layer's later calls read only after the last of them
                const bool safe = ring_last_call_ || (n_round == 1 && rj == 1);
                if (nj > 0 && nj == outside && rj <= 2 && safe) {
                    LN = &LJ;
                    nx_il = j;
                    nx_n = nj;
                    nx_rounds = rj;
                }
            }
        }
        const auto next_copy = [&](int k) {   // the next layer's round k
            const int a = k * ring_n;
            ring_copy(*LN, LN->ahead.data() + a, std::min(ring_n, nx_n - a),
                      (ring_base + (unsigned) (n_round + k)) & 1u, n_cpu > 0);
        };
        const auto ring_after = [&](int r) {
            if (round_rows(r) > 0)
                ck(cudaEventRecord((cudaEvent_t) ev_slot_free_[(ring_base + (unsigned) r) & 1u], cs(st_)), "expert staging");
            const int nx = r + 2;
            if (nx < n_round && round_rows(nx) > 0 && !ring_sent[(size_t) nx]) {
                ring_copy(L, group_.data() + round_[(size_t) nx], round_[(size_t) nx + 1] - round_[(size_t) nx],
                          (ring_base + (unsigned) nx) & 1u, n_cpu > 0);
                ring_sent[(size_t) nx] = 1;
            }
            if (LN && nx >= n_round && nx - n_round < nx_rounds) next_copy(nx - n_round);
        };
        if (LN)   // the next layer's rounds whose half no round of this call takes
            for (int k = 0; k < nx_rounds && n_round + k - 2 < 0; ++k) next_copy(k);
        for (int turn = 0; turn < n_round; ++turn) {
            const int r = kept < 0 ? (turn + from) % n_round : turn == 0 ? kept : turn - (turn <= kept ? 1 : 0);
            const int g0 = round_[(size_t) r], m = round_[(size_t) r + 1] - g0;
            const size_t down_at = pad((size_t) m * step);
            const int r0 = round_row_[(size_t) r], rows = round_row_[(size_t) r + 1] - r0;
            const unsigned slot = (ring_base + (unsigned) r) & 1u;
            const uint8_t* const sb = stage_ + (ring ? (size_t) slot * ring_stride_ : 0);   // this round's staged experts
            if (ring) {
                if (rows > 0) ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_slot_ready_[slot], 0), "expert staging");
            } else if (r == kept) {
                // the buffer has it
            } else if (r == 0 && early) {
                ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_ahead_, 0), "expert staging");
            } else if (rows > 0) {
                stage(L, group_.data() + g0, m, st_, n_cpu > 0);
                holds = r;
            }
            if (rows == 0) {   // nothing routed to the experts that go ahead
                if (ring) ring_after(r);
                continue;
            }
            int most = 0;
            for (int g = g0; g < g0 + m; ++g) most = std::max(most, rows_of(g));
            // with size classes, a launch for each class that has rows in the round, as wide a tile as its experts need
            const auto each_class = [&](auto&& launch) {
                if (n_tile == 1) return launch(0, most);
                for (int k = 0; k < n_tile; ++k) {
                    int top = 0;
                    for (int g = g0; g < g0 + m; ++g)
                        if (tile_of(rows_of(g)) == k) top = std::max(top, rows_of(g));
                    if (top > 0) launch(k, top);
                }
            };
            each_class([&](int k, int top) {
                const int32_t* b = n_tile == 1 ? d_bounds + g0 : d_tb + (size_t) k * tile_row + (size_t) (g0 - n_cached + r);
                mmq_->mul(sb, gt, gu_rows, n_embd_, step, m, mq_, b, iota_, q_rows, top, gu_, ff2, st_, tok_of);
                up_mul(sb, step, m, b, top);
            });
            ExpertScales er = es;
            if (er.ids) er.ids += r0;
            if (fused) {
                swiglu_clamp_i8_rows(gu_ + (size_t) r0 * ff2, mq2_, n_ff_exp_, rows, limit, st_, &er);
            } else {
                bool act_half = false;
                if (!guard) {
                    if (situ_beta_ > 0)
                        act_half = situ_half_rows(gu_ + (size_t) r0 * ff2, mq2_, n_ff_exp_, rows, situ_beta_, situ_lb_, st_, &er);
                    else if (gelu_)
                        act_half = geglu_half_rows(gu_ + (size_t) r0 * ff2, mq2_, n_ff_exp_, rows, st_, &er);
                    else
                        act_half = swiglu_clamp_half_rows(gu_ + (size_t) r0 * ff2, mq2_, n_ff_exp_, rows, limit, st_, &er);
                }
                if (!act_half) {
                    if (situ_beta_ > 0)
                        situ_rows(gu_ + (size_t) r0 * ff2, hx_ + (size_t) r0 * ff, n_ff_exp_, rows, situ_beta_, situ_lb_, st_, nullptr,
                                  &er);
                    else if (gelu_) geglu_rows(gu_ + (size_t) r0 * ff2, hx_ + (size_t) r0 * ff, n_ff_exp_, rows, st_, &er);
                    else swiglu_clamp_rows(gu_ + (size_t) r0 * ff2, hx_ + (size_t) r0 * ff, n_ff_exp_, rows, limit, st_, &er);
                    if (guard) guard_half_sums(hx_ + (size_t) r0 * ff, ff, n_ff_exp_, rows, hf_ + r0, st_);
                    Mmq::quantize(hx_ + (size_t) r0 * ff, nullptr, mq2_, dt, ff, ff, rows, st_);
                }
            }
            each_class([&](int k, int top) {
                const int32_t* b = (n_tile == 1 ? d_rel + (g0 - n_cached + r)
                                                : d_tb + (size_t) (n_tile + k) * tile_row + (size_t) (g0 - n_cached + r));
                mmq_->mul(sb + down_at, dt, n_embd_, ff, L.d_bytes, m, mq2_, b, d_place + r0, rows, top, dx_, n_embd_,
                          st_);
            });
            if (guard) scale_rows(dx_, n_embd_, n_embd_, rows, d_place + r0, hf_ + r0, false, st_);
            if (ring) ring_after(r);
        }
        if (LN) {   // the next layer's call finds its rounds in the halves (moe_rows(): ring_next_mine)
            ring_next_il_ = nx_il;
            ring_next_ahead_.assign(LN->ahead.begin(), LN->ahead.end());
            ring_next_base_ = ring_base + (unsigned) n_round;
            ring_next_rounds_ = nx_rounds;
        }
        if (ring) {   // whatever the call copied is in before anything else reads or writes the buffer
            const bool all_ahead = n_ahead > 0 && n_round == n_early;
            // (with the next layer's rounds on their way into a half of this one's, the halves are not this layer's)
            if (all_ahead && (ring_next_il_ < 0 || n_round + ring_next_rounds_ <= 2)) {
                ring_il_ = il;
                ring_ahead_.assign(L.ahead.begin(), L.ahead.begin() + n_ahead);
                ring_held_base_ = ring_base;
            } else if (n_round > 0 || n_ahead > 0) {
                ring_il_ = -1;
            }
            ring_seq_ = ring_base + (unsigned) n_round;
            if (n_round > 0 || ring_have || LN) {
                for (int h = 0; h < 2; ++h) {   // (not the next layer's halves: its call waits for them, STRATA_POLY_STAGE_NEXT)
                    bool next = false;
                    for (int k = 0; k < (ring_next_il_ >= 0 ? ring_next_rounds_ : 0); ++k)
                        next = next || (unsigned) h == ((ring_next_base_ + (unsigned) k) & 1u);
                    if (!next) ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_slot_ready_[h], 0), "expert staging");
                }
            }
        }
        ck(cudaEventRecord((cudaEvent_t) ev_free_, cs(st_)), "expert staging");
    };
    if (n_cpu == 0) {
        card();
    } else {   // the card's part on a thread of its own, and the CPU's on the workers
        if (!stagers_) stagers_ = std::make_unique<Workers>(4);   // one thread copied slower than the bus
        Clock::time_point done;
        Behind behind;
        const Clock::time_point start = Clock::now();
        behind.go([&] {
            cudaSetDevice(device_);   // a thread starts on card 0
            card();
            sync_st("expert staging");
            done = Clock::now();
        });
        cpu_experts(*workers_, host_.data(), (int) host_.size(), n, gt, ut, dt, n_embd_, n_ff_exp_, h_x_, limit, gelu_,
                    h_cpu_, nullptr, nullptr, nullptr, situ_beta_, situ_lb_);
        const double cpu = ms_since(start);
        behind.wait();
        const double gpu = std::chrono::duration<double, std::milli>(done - start).count();
        stats_.cpu_ms += cpu;
        stats_.cpu_experts += (int64_t) host_.size();
        // the share that would have had both done at once, if each one's time grows with its share
        if (opt_.cpu_share < 0 && n_cpu < n_spare && !freeze_experts_) {
            const double s = (double) n_cpu / n_spare, c = cpu / s, g = gpu / (1 - s);
            share_[size] = std::clamp(0.5 * share_[size] + 0.5 * g / (c + g), 0.05, 0.95);
        }
    }
    moe_sum(dx_, d_w, fo_, n_embd_, n_used_, n, st_);
    if (n_cpu > 0) moe_add(n);
    if (ahead && holds >= 0) {
        staged_.assign(group_.begin() + round_[(size_t) holds], group_.begin() + round_[(size_t) holds + 1]);
        staged_il_ = il;
    }
    if (next_j >= 0 && ring_last_call_) next_copy(il, next_j);
}

// The rows a recorded attention launch is sized for, for n tokens from pos(): the power of two from 1024 that
// holds their rows and the ones before them, or the context if that is less.  room_key() numbers the sizes.
int Engine::room(int n) const { return (int) std::min<int64_t>(int64_t(1024) << room_key(n), opt_.max_context); }

int Engine::room_key(int n) const {
    int key = 0;
    for (int64_t r = 1024; r < pos_ + n; r *= 2) ++key;
    return key;
}

// Records what `work` hands to the stream, as a graph that is launched with one call from then on.  Null when the card
// has no VRAM for it (instantiate()): `work` has then run unrecorded (run_direct(), unless `run_if_not` is false), and
// the caller launches nothing.  Its host side runs twice then, as record_step()'s does: recorded, then run.
// STRATA_POLY_RECORD_FAIL=N (tests) fails every Nth recording that way; STRATA_POLY_RECORD_DROP=N drops the recordings
// made before this call (drop_recordings()) before every Nth recording, and at the start of every Nth call.
#if !defined(STRATA_GPU_METAL)
namespace {
int env_every(const char* name) {
    const char* v = std::getenv(name);
    return v ? std::max(0, std::atoi(v)) : 0;
}
}   // namespace
#endif

template <class F>
void* Engine::record(F&& work, bool run_if_not) {
    if (rec_off_ > 0 || rec_short_) {   // no VRAM: for the rest of this call, or a while (graph_room())
        if (run_if_not) run_direct(work);
        return nullptr;
    }
#if !defined(STRATA_GPU_METAL)
    const bool left = moe_left_;
    const float* const left_scale = moe_left_scale_;
#endif
    cudaGraph_t g = nullptr;
    on_before_capture();
    ck(cudaStreamBeginCapture(cs(st_), cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
    recording_ = recorded_ = true;
    try {
        work();
    } catch (...) {
        recording_ = false;
        try { on_end_capture(); } catch (...) {}
        if (cudaStreamEndCapture(cs(st_), &g) == cudaSuccess && g) cudaGraphDestroy(g);
        cudaGetLastError();   // a capture the failure broke does not end cleanly: the work's exception says why
        throw;
    }
    on_end_capture();
    recording_ = false;
    ck(cudaStreamEndCapture(cs(st_), &g), "cudaStreamEndCapture");
    void* exec = nullptr;
#if defined(STRATA_GPU_METAL)
    cudaGraphExec_t made = nullptr;
    const cudaError_t e = cudaGraphInstantiateWithFlags(&made, g, 0);
    cudaGraphDestroy(g);
    ck(e, "cudaGraphInstantiate");
    exec = made;
#else
    static const int fail_every = env_every("STRATA_POLY_RECORD_FAIL"), drop_every = env_every("STRATA_POLY_RECORD_DROP");
    ++rec_tries_;
    if (drop_every > 0 && rec_tries_ % (uint64_t) drop_every == 0) drop_recordings();
    if (!(fail_every > 0 && rec_tries_ % (uint64_t) fail_every == 0)) exec = instantiate(g);
    cudaGraphDestroy(g);
    if (!exec) {
        ++rec_unrecorded_;
        moe_left_ = left;   // as the recording found them
        moe_left_scale_ = left_scale;
        if (run_if_not) run_direct(work);
        return nullptr;
    }
#endif
    graphs_.push_back(exec);
    rec_made_[exec] = rec_call_;
    return exec;
}

// What a recording of `work` holds, launched one by one: the same launches, reading their positions from at_.
// (direct_: a whole pass answers the doorbell layer by layer then, as run()'s layer by layer path does: the card waits
// for each layer's answer, and a pass's launches would fill the queue the host hands them to before it answered)
template <class F>
void Engine::run_direct(F&& work) {
    struct Off {
        bool& on;
        bool& direct;
        ~Off() { on = direct = false; }
    } off{recording_, direct_};
    recording_ = direct_ = true;
    work();
}

// cudaGraphInstantiate.  A card with no VRAM for it gives the recordings it holds their place: Inkling 2's step
// recordings (step_replay(): only where tail_by_rows()) but this step's, then record()'s made before this call, which
// are made again where they are next needed.  Null when it has none still: the next call's graph_room() makes room.
// The VRAM a recording takes is not in the reserve the expert cache keeps free (fill_expert_cache()) but out of it,
// and 8 GB cards ran out of it in the middle of an answer: a context grown past a room() size, a window or the
// drafter's blocks of a length not seen yet.
void* Engine::instantiate(void* graph) {
    const cudaGraph_t g = (cudaGraph_t) graph;
    cudaGraphExec_t exec = nullptr;
    cudaError_t made = cudaGraphInstantiateWithFlags(&exec, g, 0);
    if (made == cudaErrorMemoryAllocation && !step_used_.empty()) {
        cudaGetLastError();
        trim_step_graphs(0, !in_step_);
        exec = nullptr;
        made = cudaGraphInstantiateWithFlags(&exec, g, 0);
    }
#if !defined(STRATA_GPU_METAL)
    if (made == cudaErrorMemoryAllocation && drop_recordings() > 0) {
        cudaGetLastError();
        exec = nullptr;
        made = cudaGraphInstantiateWithFlags(&exec, g, 0);
    }
    if (made == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        if (!rec_short_)
            std::fprintf(stderr, "strata-poly: no VRAM for a recording (%lld MiB free): its launches run unrecorded\n",
                         (long long) vram_free_mib());
        rec_short_ = true;
        return nullptr;
    }
#endif
    ck(made, "cudaGraphInstantiate");
    return exec;
}

// record()'s recordings made before this call go, wherever they are held: the layers', the passes', the logits', and
// the parked sequences'.  The places hold null then (map entries stay: callers hold references to them), which
// records again.  One still in flight is freed when it is done (cudaGraphExecDestroy()).  The step recordings are
// trim_step_graphs()'s, and a family's own (Inkling 2's drafter blocks) are not record()'s.
size_t Engine::drop_recordings() {
    std::set<void*> gone;
    for (const auto& [g, call] : rec_made_)
        if (call != rec_call_) gone.insert(g);
    if (gone.empty()) return 0;
    const auto drop = [&](void*& g) {
        if (g && gone.count(g)) g = nullptr;
    };
    const auto drop_all = [&](std::vector<void*>& in) {
        for (void*& g : in) drop(g);
    };
    const auto drop_map = [&](std::map<std::vector<int>, void*>& in) {
        for (auto& kv : in) drop(kv.second);
    };
    for (Layer& L : layers_) {
        drop_all(L.heads);
        drop_all(L.shared);
        drop_all(L.tail);
        drop_all(L.card_moe);
        drop_map(L.rows_heads);
        drop_map(L.rows_tails);
    }
    drop_map(passes_);
    pass_used_.clear();
    drop_map(full_eval_passes_);
    drop_map(step_passes_);
    drop(tail_);
    drop(tail_picks_);
    for (Seq& q : seqs_) {
        for (std::vector<void*>& h : q.heads) drop_all(h);
        drop_map(q.passes);
        q.pass_used.clear();
        drop_map(q.full_eval_passes);
        drop(q.tail);
        drop(q.tail_picks);
    }
    graphs_.erase(std::remove_if(graphs_.begin(), graphs_.end(), [&](void* g) { return gone.count(g) > 0; }),
                  graphs_.end());
#if defined(STRATA_USE_HIP)
    // (CUDA frees a recording still in flight when it is done; HIP is not documented to: none is, after this.  HIP
    // has no doorbell, so nothing on the stream waits for this thread.)
    sync_st("a recording");
#endif
    for (void* g : gone) {
        ck(cudaGraphExecDestroy((cudaGraphExec_t) g), "a recording");
        rec_made_.erase(g);
    }
    rec_dropped_ += gone.size();
    std::fprintf(stderr, "strata-poly: recordings: dropped %zu made before this call, %zu held; %zu dropped, %zu runs "
                         "unrecorded in all\n",
                 gone.size(), rec_made_.size(), rec_dropped_, rec_unrecorded_);
    return gone.size();
}

// A call's start (run(), step()).  After a recording the card had no VRAM for, even with the older ones dropped, the
// expert cache gives up its last piece (kArenaPiece: shrink_cache(), its least used experts), and mind_card_vram()
// keeps that much more free from then on.  The cache changes there, as cover() changes it when the attention caches
// grow: which experts the card computes, and so the sums' last bits, are those of a smaller cache.  Where it cannot
// change (a frozen answer, a cache in one allocation, the pool, none left), the next 256 calls record nothing.
void Engine::graph_room() {
    ++rec_call_;
    if (rec_off_ > 0) --rec_off_;
#if !defined(STRATA_GPU_METAL)
    static const int drop_every = env_every("STRATA_POLY_RECORD_DROP");
    if (drop_every > 0 && rec_call_ % (uint64_t) drop_every == 0) drop_recordings();
#endif
    if (!std::exchange(rec_short_, false)) return;
    const int64_t before = vram_free_mib();
    const int had = cached_;
    if (exp_ && vmm_ && !pool_on_ && !freeze_experts_ && cached_ > 0 && rec_room_mib_ < 1024) {
        shrink_cache(kArenaPiece);
        held_is_budget();
        rec_room_mib_ += (int) (kArenaPiece >> 20);
        std::fprintf(stderr, "strata-poly: VRAM for recordings: the expert cache %d -> %d experts, %lld -> %lld MiB "
                             "free (%d MiB more kept free from now on)\n",
                     had, cached_, (long long) before, (long long) vram_free_mib(), rec_room_mib_);
    } else {
        rec_off_ = 256;
        std::fprintf(stderr, "strata-poly: no VRAM for recordings (%lld MiB free): the next %d calls run unrecorded\n",
                     (long long) before, rec_off_);
    }
}

// step()'s recording `in[key]` launched, made first if it is not there; false when `work` ran unrecorded instead.  A
// recording that fails for memory has already run `work` on the host once (its launches captured, nothing run on the
// card), so `work` runs again unrecorded: a step's host side is the same each time it is recorded or run (layer_head()
// and layer_tail() keep no host state across a call: moe_left_ is never set in step(), whose whole_rec_ is false, and
// next_layer() brings pass_ back to 0).  STRATA_POLY_STEP_RECORD_FAIL=N (tests) fails every Nth recording that way.
bool Engine::step_replay(std::map<std::vector<int>, void*>& in, const std::vector<int>& key,
                         const std::function<void()>& work) {
    const auto it = in.find(key);
    void* g = it != in.end() ? it->second : nullptr;
    if (!g && step_no_ >= step_rec_retry_) {
        g = record_step(work);
        if (g) in[key] = g;
    }
    if (!g) {
        work();
        ++step_unrecorded_;
        return false;
    }
    on_graph_launch();
    ck(cudaGraphLaunch((cudaGraphExec_t) g, cs(st_)), "layer graph");
    step_used_[g] = step_no_;
    return true;
}

// record() for step_replay(), with the step recordings held to a count (step_cap_).  The count, not the VRAM they
// seem to take: cudaGraphExecDestroy() gives the driver's memory back to no cudaMemGetInfo(), and the recordings
// made after a drop take the memory it kept, so a fixed number held keeps the VRAM flat where a sum of what
// cudaMemGetInfo() showed would not.  A recording the card has no memory for drops every step recording but this
// step's and tries again; failing still, it is not made (null), and no step records for the next 256 steps.
void* Engine::record_step(const std::function<void()>& work) {
    if (step_cap_ == 0) {
        // the cap: a recording is 220-250 KiB (an Inkling 2 layer's head or tail, RTX 2070 and 2080 Ti); 4 a MiB of a
        // 64th of the card, 256 to 1,024 recordings (512, 128 MiB, on an 8 GB card), or STRATA_POLY_STEP_GRAPHS
        size_t free_b = 0, total_b = 0;
        ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        step_cap_ = std::clamp<size_t>((total_b >> 26) * 4, 256, 1024);
        if (const char* v = std::getenv("STRATA_POLY_STEP_GRAPHS"); v && std::atoi(v) > 0) step_cap_ = (size_t) std::atoi(v);
    }
    static const int fail_every = [] {
        const char* v = std::getenv("STRATA_POLY_STEP_RECORD_FAIL");
        return v ? std::max(0, std::atoi(v)) : 0;
    }();
    cudaGraph_t g = nullptr;
    on_before_capture();
    ck(cudaStreamBeginCapture(cs(st_), cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
    recording_ = recorded_ = true;
    try {
        work();
    } catch (...) {
        recording_ = false;
        try { on_end_capture(); } catch (...) {}
        if (cudaStreamEndCapture(cs(st_), &g) == cudaSuccess && g) cudaGraphDestroy(g);
        cudaGetLastError();
        throw;
    }
    on_end_capture();
    recording_ = false;
    ck(cudaStreamEndCapture(cs(st_), &g), "cudaStreamEndCapture");
    const bool forced = fail_every > 0 && ++step_tries_ % (uint64_t) fail_every == 0;
    size_t f0 = 0, f1 = 0, total = 0;
    ck(cudaMemGetInfo(&f0, &total), "cudaMemGetInfo");
    cudaGraphExec_t exec = nullptr;
    cudaError_t made = forced ? cudaErrorMemoryAllocation : cudaGraphInstantiateWithFlags(&exec, g, 0);
    if (made == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        trim_step_graphs(0, false);
        ck(cudaMemGetInfo(&f0, &total), "cudaMemGetInfo");
        exec = nullptr;
        made = forced ? cudaErrorMemoryAllocation : cudaGraphInstantiateWithFlags(&exec, g, 0);
    }
    cudaGraphDestroy(g);
    if (made == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        step_rec_retry_ = step_no_ + (forced ? 1 : 256);
        if (!forced)
            std::fprintf(stderr, "strata-poly: no VRAM for a step's recording: the steps run unrecorded for a while\n");
        return nullptr;
    }
    ck(made, "cudaGraphInstantiate");
    ck(cudaMemGetInfo(&f1, &total), "cudaMemGetInfo");
    if (step_dropped_ == 0) step_bytes_ += f0 > f1 ? f0 - f1 : 0;   // (for the log: right only until the first drop)
    graphs_.push_back(exec);
    step_used_[exec] = step_no_;
    ++step_made_;
    if (step_used_.size() > step_cap_) trim_step_graphs(step_cap_ / 4 * 3, false);
    if (step_dropped_ == 0 && step_used_.size() >= 2 * std::max<size_t>(step_logged_, 128)) {   // the size, for the cap
        step_logged_ = step_used_.size();
        std::fprintf(stderr, "strata-poly: step recordings: %zu held, %.1f MiB (%.0f KiB each), cap %zu\n",
                     step_used_.size(), step_bytes_ / 1048576.0, step_bytes_ / 1024.0 / (double) step_used_.size(),
                     step_cap_);
    }
    return exec;
}

// The step recordings launched longest ago go until `keep` are held: never this step's own (`all`: every one, from
// outside step(), where none is under way).  Those are done on the card: step() waits for the step before it first.
void Engine::trim_step_graphs(size_t keep, bool all) {
    if (step_used_.size() <= keep) return;
    std::vector<std::pair<uint64_t, void*>> old;
    for (const auto& [g, used] : step_used_)
        if (all || used != step_no_) old.push_back({used, g});
    std::sort(old.begin(), old.end());
    std::set<void*> gone;
    for (const auto& [used, g] : old) {
        if (step_used_.size() - gone.size() <= keep) break;
        gone.insert(g);
    }
    if (gone.empty()) return;
    const auto drop = [&](std::map<std::vector<int>, void*>& in) {
        for (auto it = in.begin(); it != in.end();) it = gone.count(it->second) ? in.erase(it) : std::next(it);
    };
    for (Layer& L : layers_) {
        drop(L.rows_heads);
        drop(L.rows_tails);
    }
    drop(step_passes_);
    graphs_.erase(std::remove_if(graphs_.begin(), graphs_.end(), [&](void* g) { return gone.count(g) > 0; }),
                  graphs_.end());
    for (void* g : gone) {
        ck(cudaGraphExecDestroy((cudaGraphExec_t) g), "a step's recording");
        step_used_.erase(g);
    }
    step_dropped_ += gone.size();
    std::fprintf(stderr, "strata-poly: step recordings: dropped %zu, %zu held (cap %zu); %zu made, %zu dropped, %zu runs "
                         "unrecorded in all\n",
                 gone.size(), step_used_.size(), step_cap_, step_made_, step_dropped_, step_unrecorded_);
}

// n tokens from pos() through every layer.  The sequence is not longer for it: the caller says by how much.
void Engine::run(const int32_t* tokens, int n) {
    full_graph_synced_ = false;
    if (n < 1 || n > rows_) throw std::logic_error("eval takes 1 to max_rows() tokens");
    lock_idle_.store(false, std::memory_order_relaxed);
    if (!block_pass_) mind_card_vram(/*allow_grow=*/false);
    if (n >= kStageRows) take_prompt(n);
    if (pos_ + n > opt_.max_context)
        throw std::runtime_error("the context is full (" + std::to_string(opt_.max_context) + " tokens)");
    cover(pos_ + n);
    graph_room();

    // h_r_ and h_cpu_ may still be the source of the previous call's copies
    sync_st("eval");
    moe_left_ = false;
    moe_left_scale_ = nullptr;
    reset_call();
    // Greedy answers have to be a function of the request alone: which experts take the GPU path and which the
    // CPU one decides a layer's sums to the last bit (the two paths add in different orders), so the cache's
    // state at the first layer may not depend on whether an upload happened to have finished.  Every expert on
    // its way arrives here, and the followers' arrivals are claimed, before the first token reads the cache.
    // The cost is the upload a window still waits for, a millisecond or so of a token: under 5% of one.
    // STRATA_FREEZE_EXPERTS holds the split still for the whole request instead: the request's first token
    // claims the arrivals and asks for the trades, and the tokens after it see the cache as it was then.
    // follow() above takes the arrivals it finds, so the freeze only has to keep the later ones from asking.
    // lock_loop()'s copies are not waited for: until one is the mirror's, its expert is read from the mapping, and a
    // card_far_ call that routes to it goes to the host.
    lock_settle();
    if (n_swap_ > 0) {
        settle_swaps();
        follow(n < kStageRows ? n : 0);
    }
    tok_ = tokens;
    const size_t e_row = (size_t) n_embd_, r_row = (size_t) streams() * e_row;
    if (pass_)   // a later card: the card before it left the rows
        std::memcpy(h_r_, pass_ + (size_t) (pos_ - pass_at_) * r_row, (size_t) n * r_row * sizeof(float));
    else
        embed_rows(tokens, pos_, n, h_r_);
    if (n < kStageRows) copy2(h_r_, r_, n * (int) r_row, nullptr, nullptr, 0, st_);
    else ck(cudaMemcpyAsync(r_, h_r_, (size_t) n * r_row * sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "embed");
    carry_in(pos_ - pass_at_, n);
    begin_step(tokens, n);

    // A token alone, or a window of guessed ones, hands the card the same launches every time, some thirty a
    // layer up to the router, and they cost this thread more than the card.  They are recorded once, a graph a
    // layer and a number of tokens, and replayed with one call.  Only for the layers that can be (Layer::fixed).
    // What a launch needs of the position it reads at at_; an attention over the rows so far is recorded again
    // when the rows outgrow what it was sized for (head_key()).  A prompt's few tokens are not a window: they
    // leave no snapshots of the recurrent state, so their launches are others.
    // (never with the scratch in a prompt batch's layout: the recordings hold the few tokens' buffers)
    bool replay = opt_.graphs && can_record(n) && n <= opt_.window && (windowed_ || block_pass_ || n == 1) &&
                  !opt_.dump && !prompt_scratch_;
    for (int t = 0; t < n && replay; ++t) replay = !image_at(pos_ + t);
    if (replay && n == 1 && !layer_records() && !card_routes() && !bell_on(n)) replay = false;   // a token's own launches
    const auto replayed = [&](std::vector<void*>& made, size_t key, auto&& work) -> bool {
        if (made.size() <= key) made.resize(key + 1, nullptr);
        if (!made[key]) made[key] = record(work);
        if (made[key]) {
            on_graph_launch();
            ck(cudaGraphLaunch((cudaGraphExec_t) made[key], cs(st_)), "layer graph");   // null: run
            return true;
        }
        return false;
    };
    if (replay) {   // a pair a token: a window's tokens may go one by one, each from its own
        for (int t = 0; t < n; ++t) {
            h_at_[2 * t] = pos_ + t;
            h_at_[2 * t + 1] = turn(pos_ + t);
        }
        copy2(h_at_, at_, n * 2 * (int) (sizeof(long long) / 4), nullptr, nullptr, 0, st_);
    }
    // A layer's launches around its routed experts.  up(): to its router's copy, with the shared expert behind it.
    // tail(): what the layer does with the experts' sum.  `rec` numbers the recording of m tokens' launches: a
    // call's tokens together are [0, window) by their number, and a half of a window comes after those, by the
    // window's tokens and which half it is.  Which tokens leave their state is the window's, so its halves' too.
    const size_t wn = (size_t) opt_.window, recs = 3 * wn + (size_t) opt_.batch + 1;   // step()'s rows after
    // A window's tokens together, where a token alone is routed on the card (the doorbell): moe() takes the card's
    // picks for them, as step() does for its rows, so each token gets the weights and experts it gets alone.
    // (picks_like_alone() implies the window is not on the card: card_moe(n) has neither the doorbell nor
    // card_routes() for it.  Not in halves, whose two halves would share h_ids_: they need reads_by_layer(), which
    // no family with the doorbell has.)
    const bool defer_call = opt_.defer_rank >= 0 && !all_cached() && !block_pass_ && !opt_.dump && !split_ &&
                            (windowed_ || (n == 1 && eval_wants_logits_));
    const bool will_bell = bell_on(n);
    const bool halves = !defer_call && n > 1 && windowed_ && !card_routes() && !will_bell && halves_;
    const bool like_alone = n > 1 && windowed_ && !halves && !will_bell && picks_like_alone();
    bool card_picks = false;   // the layer up() took last is routed on the card for moe()
    const auto up = [&](int il, int m, size_t rec) {
        Layer& L = layers_[(size_t) il];
        prefetch_layer(il, m);
        const size_t head = (size_t) head_key(il, m) * recs + rec;
        if (replay && L.fixed) replayed(L.heads, head, [&] { layer_head(L, il, m); });
        else layer_head(L, il, m);
        card_picks = false;
        if (!L.moe || batched(L, m)) return;
        // the picks straight into the pinned memory moe() reads: a launch less than d_ids_ and copy2()
        card_picks = like_alone && picks_like_alone(L) && route_card(il, m, h_ids_, h_wts_);
        ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
        if (replay && shared_recorded()) replayed(L.shared, rec, [&] { moe_shared(L, il, m); });
        else moe_shared(L, il, m);
    };
    const auto tail = [&](int il, int m, size_t rec) {
        Layer& L = layers_[(size_t) il];
        dbg("ffn", il, fo_, n_embd_);
        if (replay && L.fixed) replayed(L.tail, (size_t) tail_key(il, m) * recs + rec, [&] { layer_tail(L, il, m); });
        else layer_tail(L, il, m);
    };

    // A window's tokens, with experts on the CPU, go through the layers together or in two halves, one behind
    // the other (halves_, which window() sets).  Together, the card's part of a layer and the CPU's take turns:
    // the card waits out the CPU's experts and the CPU the card's layer.  In halves each has work while the
    // other is busy: this thread does nothing but route a half and compute its experts, half after half, and
    // while it does, one of the experts' threads hands the card the other half: its experts' sum, the rest of
    // its layer and the next layer up to the router.  That half's scores are there when its turn comes again.
    //
    // The card's part of a layer takes about as long for two tokens as for one: it reads the layer's dense
    // weights once for all of them, and its launches are the same.  So a window is two halves and not a part a
    // token, which had the card read every layer once for each token.  Halves have the card read it twice where
    // the tokens together have it read once, and that is what the choice between the two turns on.
    //
    // A half's launches are the ones its tokens have in a call of their own, at their rows of the buffers
    // (shift_rows()), so each token comes out as it would alone.
    if (halves) {
        const int first[3] = {0, (n + 1) / 2, n};   // half k is the tokens [first[k], first[k + 1])
        const unsigned bits = snap_bits_;           // the window's tokens that leave the recurrent state
        int at = 0;
        // The buffers at half k's rows, and its share of the window's states.  Returns the half's tokens.
        const auto half = [&](int k) {
            shift_rows(first[k] - at);
            at = first[k];
            const int m = first[k + 1] - at;
            snap_bits_ = bits >> at & ((1u << m) - 1u);
            snap_at_ = snap_ + size_t(std::popcount(bits & ((1u << at) - 1u))) * rec_n_;
            ev_ = ev_row_[k];
            return m;
        };
        // Half k on from layer il, whose experts it has (-1: from its start), to the next router's copy.
        const auto go_on = [&](int k, int il, bool add) {
            const int m = half(k);
            const size_t rec = wn + 2 * (size_t) (n - 1) + (size_t) k;
            if (il >= 0) {
                if (add) moe_add(m);
                tail(il, m, rec);
            }
            for (int j = il < 0 ? lo_ : il + 1; j < hi_; ++j) {
                up(j, m, rec);
                if (layers_[(size_t) j].moe) break;
            }
        };
        const auto back = [&] {
            shift_rows(-at);
            at = 0;
            ev_ = ev_row_[0];
            snap_bits_ = bits;
            snap_at_ = snap_;
        };
        struct {
            int k = -1, il = -1;
            bool add = false;
        } late;   // the half whose experts are computed and that has not gone on
        std::exception_ptr failed;
        try {
            for (int k = 0; k < 2; ++k) go_on(k, -1, false);
            for (int il = lo_; il < hi_; ++il) {
                Layer& L = layers_[(size_t) il];
                if (!L.moe) continue;
                for (int k = 0; k < 2; ++k) {
                    // by another thread while this one computes: it must leave the rows as it found them
                    const std::function<void()> other = [&] {
                        try {
                            if (split_) cudaSetDevice(device_);
                            go_on(late.k, late.il, late.add);
                            half(k);
                        } catch (...) {
                            failed = std::current_exception();
                        }
                    };
                    const int m = half(k);
                    const bool add = moe(L, il, m, late.k >= 0 ? &other : nullptr);
                    if (failed) std::rethrow_exception(failed);
                    late = {k, il, add};
                }
            }
            if (late.k >= 0) go_on(late.k, late.il, late.add);
        } catch (...) {
            back();
            throw;
        }
        back();
        return;
    }
    // The routed experts on the card alone, when every one of them is in VRAM: recorded too, once a layer has
    // shown it routes there (Layer::card).  With the doorbell (bells()) a token's misses go to this thread's
    // workers from inside the launches, which bell_serve() answers once they are all handed to the card.
    finish_async_loan_return(false);
    bell_ = bell_on(n);
    bell_chunk_rows_ = (bell_ && n * n_used_ > kBellJobs) ? std::max(1, kBellJobs / std::max(1, n_used_)) : 0;
    bell_counts_ |= bell_;
    if (bell_ && pool_ && prompt_rows_ >= 4096 && !block_pass_) {
        rekeep();
        pool_reseed();
    }
#if !defined(STRATA_GPU_METAL)
    bell_defer_ = bell_ && defer_call && !ecard_ && bell_chunk_rows_ == 0;
#else
    bell_defer_ = false;
#endif
    // a throw after a ring was launched and before bell_serve() answers it: the card's waits end (bell_unwind())
    struct BellOff {
        Engine& e;
        const int unwinding = std::uncaught_exceptions();
        ~BellOff() {
            if (e.bell_pending_ || (e.bell_ && std::uncaught_exceptions() > unwinding)) e.bell_unwind();
            e.bell_ = false;
            e.bell_defer_ = false;
            e.bell_chunk_rows_ = 0;
        }
    } bell_off{*this};
    const bool card = n < kStageRows && card_moe(n);
    if (!card && like_alone && opt_.cache_bias > 0.f) (void) card_moe(1);
    int prev_il = -1, prev_pass = 0;
    const auto on_card = [&](int il, int m, size_t rec) {
        Layer& L = layers_[(size_t) il];
        if (!card) return false;
        if (bell_defer_) {
            if (!moe_card(L, il, m, true, prev_il, prev_pass, can_defer_step(il))) return false;
        } else if (replay && L.card == 1) {
            if (replayed(L.card_moe, rec, [&] { moe_card(L, il, m); }) && bell_) bell_pending_ = true;
        } else if (!moe_card(L, il, m)) {
            return false;
        }
        stats_.gpu_experts += m * n_used_;
        return true;
    };
    // Once every layer has shown that, a call's layers are one recording: on an RTX 5090 the card waited 2 to 4
    // microseconds from one layer's recording to the next, four of them a layer.
    // Under STRATA_POLY_FULL_GRAPH=1, pre-arm Layer::card=1 for architectures with guaranteed card routing so
    // token 0 captures the whole-pass graph directly without recording throwaway per-layer graphs.
    if (full_graph_enabled() && card && replay && !bell_ && card_route_supported()) {
        for (int il = lo_; il < hi_; ++il) {
            Layer& L = layers_[(size_t) il];
            if (L.moe && L.card == -1 &&
                kernels::native_mmvq_ids_supported((int) L.gu_type) &&
                kernels::native_mmvq_ids_supported((int) L.u_type) &&
                kernels::native_mmvq_ids_supported((int) L.d_type)) {
                L.card = 1;
            }
        }
    }
    bool whole = card && replay;
    for (int il = lo_; il < hi_ && whole; ++il) {
        const Layer& L = layers_[(size_t) il];
        whole = L.fixed && (!L.moe || L.card == 1);
    }
    // A block of guesses is recorded whole or not at all: a layer's own recordings are a window's, of other kernels.
    if (block_pass_ && !whole) replay = false;
    if (whole) {
        std::vector<int> key{block_pass_ ? -n : n, bell_ ? (bell_defer_ ? 2 : (bell_chunk_rows_ > 0 ? 3 : 1)) : 0};
        for (int il = lo_; il < hi_; ++il) key.push_back(head_key(il, n));
        // Two recordings where the family asks for it: the card starts on the first few layers while this thread
        // still hands it the rest (a launch takes this thread about 0.1 us a kernel).
#if defined(STRATA_GPU_METAL)
        const int first = metal_whole_chunk_ > 0 ? metal_whole_chunk_ : whole_first_layers();
#else
        const int first = whole_first_layers();
#endif
        int il = lo_;
        prev_il = -1;
        prev_pass = 0;
        // (from the layer il is at when it is made: run again unrecorded, a part starts where it started)
        const auto layers = [&](int count) {
            return [&, count, from = il, from_prev_il = prev_il, from_prev_pass = prev_pass] {
                il = from;
                prev_il = from_prev_il;
                prev_pass = from_prev_pass;
                struct Whole {
                    bool& on;
                    bool& chunk_end;
                    bool pdl;
                    ~Whole() { on = false, chunk_end = false, whole_pdl_scope() = pdl; }
                } whole_rec{whole_rec_, whole_chunk_end_, whole_pdl_scope()};
                whole_rec_ = true;
                whole_chunk_end_ = false;
                whole_pdl_scope() = whole_pdl();
                for (int done = 0; il < hi_ && done < count; il = next_layer(il), ++done) {
                    whole_chunk_end_ = count < INT_MAX && done + 1 == count;
                    Layer& L = layers_[(size_t) il];
                    layer_head(L, il, n);
                    if (!L.moe) continue;
                    const bool pre_rung = bell_ && bell_early_ring() &&
                                          moe_card_ring(L, il, n, bell_defer_, bell_defer_ && can_defer_step(il));
                    moe_shared(L, il, n);
                    moe_card(L, il, n, bell_defer_, prev_il, prev_pass, bell_defer_ && can_defer_step(il), pre_rung);
                    prev_il = il;
                    prev_pass = current_pass();
                    if (direct_ && bell_) bell_serve();   // unrecorded (run_direct())
                    layer_tail(L, il, n);
                }
            };
        };
        const auto runs_done = [&] {   // a run of a layer each (a looped core's layers run several times a token)
            for (int at = lo_; at < hi_; at = next_layer(at)) stats_.gpu_experts += layers_[(size_t) at].moe ? n * n_used_ : 0;
        };
#if defined(STRATA_GPU_METAL)
        // Metal encodes a replay into the stream's command buffer, and the card starts on it when it is committed: in
        // recordings of `first` layer runs each, committed one after the other, the card runs one while this thread
        // encodes the next.  Two recordings left the card idle while the second, 44 of Inkling 2's 48 runs, was
        // encoded, and a token took 1.4 times as long as without recordings.
        if (first > 0) {
            const auto part = [&](int c) {
                std::vector<int> k = key;
                k.push_back(INT_MIN + c);
                return k;
            };
            if (!passes_.count(part(0)) || !passes_[part(0)]) {
                std::vector<void*> made;
                std::vector<std::vector<int>> part_keys;
                size_t inserted = 0;
                struct MadeCleanup {
                    Engine* self;
                    std::vector<void*>& made;
                    std::vector<std::vector<int>>& part_keys;
                    size_t& inserted;
                    bool committed = false;
                    void rollback() noexcept {
                        for (size_t i = 0; i < inserted; ++i) self->passes_.erase(part_keys[i]);
                        inserted = 0;
                        for (void* g : made) {
                            if (!g) continue;
                            self->graphs_.erase(std::remove(self->graphs_.begin(), self->graphs_.end(), g),
                                                self->graphs_.end());
                            self->rec_made_.erase(g);
                            (void) cudaGraphExecDestroy((cudaGraphExec_t) g);
                        }
                        made.clear();
                        self->moe_left_ = false;
                        self->moe_left_scale_ = nullptr;
                        try {
                            self->reset_call();
                        } catch (...) {
                        }
                    }
                    ~MadeCleanup() noexcept {
                        if (!committed) rollback();
                    }
                } cleanup{this, made, part_keys, inserted};
                bool ok = true;
                for (int c = 0; il < hi_; ++c) {
                    void* g = record(layers(first), false);
                    if (!g) {
                        ok = false;
                        break;
                    }
                    made.push_back(g);
                }
                if (!ok) {
                    cleanup.rollback();
                    cleanup.committed = true;
                    il = lo_;
                    prev_il = -1;
                    prev_pass = 0;
                    run_direct(layers(INT_MAX));
                    runs_done();
                    return;
                }
                part_keys.reserve(made.size());
                for (size_t c = 0; c < made.size(); ++c) part_keys.push_back(part((int) c));
                for (size_t c = 0; c < made.size(); ++c) {
                    passes_[part_keys[c]] = made[c];
                    inserted = c + 1;
                }
                cleanup.committed = true;
            }
            for (int c = 0;; ++c) {
                const auto it = passes_.find(part(c));
                if (it == passes_.end() || !it->second) break;
                ck(cudaGraphLaunch((cudaGraphExec_t) it->second, cs(st_)), "layer graph");
                ck(gpu::metal::submit(static_cast<gpu::Stream>(st_)), "layer graph");
            }
            runs_done();
            return;
        }
#endif
        auto it_pass = passes_.find(key);
        std::vector<int> rest_key;
        auto it_rest = passes_.end();
        if (first > 0) {
            rest_key = key;
            rest_key.push_back(INT_MIN);
            it_rest = passes_.find(rest_key);
        }
        const bool hit = it_pass != passes_.end() && it_pass->second != nullptr &&
                         (first <= 0 || (it_rest != passes_.end() && it_rest->second != nullptr));
        if (hit) {
            ++pass_hits_;
            void* pass = it_pass->second;
            if (pass_graph_cap_ > 0) pass_used_[key] = ++pass_clock_;
            on_graph_launch();
            ck(cudaGraphLaunch((cudaGraphExec_t) pass, cs(st_)), "layer graph");
            if (bell_) bell_pending_ = true;
            if (first > 0) {
                void* rest_g = it_rest->second;
                if (pass_graph_cap_ > 0) pass_used_[rest_key] = ++pass_clock_;
                on_graph_launch();
                ck(cudaGraphLaunch((cudaGraphExec_t) rest_g, cs(st_)), "layer graph");
                if (bell_) bell_pending_ = true;
            }
            runs_done();
            if (bell_) bell_serve();
            return;
        }
        if (pass_graph_cap_ > 0) {
            const size_t need_slots = first > 0 ? 2 : 1;
            evict_pass_graphs(pass_graph_cap_ > need_slots ? pass_graph_cap_ - need_slots : 0);
        }
        void*& pass = passes_[key];
        void** rest = first > 0 ? &passes_[rest_key] : nullptr;
        // A part the card has no VRAM for runs unrecorded (record()): the rest's after the first part is launched.
        std::function<void()> rest_work;
        if (!pass || (rest && !*rest)) {
            // the part that is there goes: both are made again (the stream is idle: synchronized above)
            const auto forget = [&](void*& g) {
                if (!g) return;
                graphs_.erase(std::remove(graphs_.begin(), graphs_.end(), g), graphs_.end());
                rec_made_.erase(g);
                ck(cudaGraphExecDestroy((cudaGraphExec_t) g), "a recording");
                g = nullptr;
            };
            forget(pass);
            if (rest) forget(*rest);
            const Clock::time_point tc = Clock::now();
            pass = record(layers(rest ? first : INT_MAX));
            if (rest) {
                rest_work = layers(INT_MAX);
                *rest = record(rest_work, false);
            }
            ++pass_captures_;
            pass_capture_ms_ += ms_since(tc);
        }
        if (pass) {
            if (pass_graph_cap_ > 0) pass_used_[key] = ++pass_clock_;
            on_graph_launch();
            ck(cudaGraphLaunch((cudaGraphExec_t) pass, cs(st_)), "layer graph");
            if (bell_) bell_pending_ = true;
        }
        if (rest && *rest) {
            if (pass_graph_cap_ > 0) pass_used_[rest_key] = ++pass_clock_;
            on_graph_launch();
            ck(cudaGraphLaunch((cudaGraphExec_t) *rest, cs(st_)), "layer graph");
            if (bell_) bell_pending_ = true;
        } else if (rest) {
            run_direct(rest_work);
        }
        runs_done();
        if (bell_) bell_serve();
        return;
    }
    DeferState pending;
    struct DeferGuard {
        Engine& e;
        DeferState& p;
        ~DeferGuard() {
            if (p.active) try { e.defer_finish(p); } catch (...) {}
        }
    } defer_guard{*this, pending};
    for (int il = lo_; il < hi_; il = next_layer(il)) {
        Layer& L = layers_[(size_t) il];
        const bool early_bell = bell_ && bell_early_ring() && card && L.moe && !batched(L, n);
        if (early_bell) {
            prefetch_layer(il, n);
            const size_t rec = (size_t) n - 1;
            const size_t head = (size_t) head_key(il, n) * recs + rec;
            if (replay && L.fixed) replayed(L.heads, head, [&] { layer_head(L, il, n); });
            else layer_head(L, il, n);
            card_picks = false;
            bool ok_card = false;
            if (bell_defer_) {
                const bool defer_cur = can_defer_step(il);
                const bool pre_rung = moe_card_ring(L, il, n, true, defer_cur);
                if (!pre_rung) ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
                if (replay && shared_recorded()) replayed(L.shared, rec, [&] { moe_shared(L, il, n); });
                else moe_shared(L, il, n);
                ok_card = pre_rung && moe_card(L, il, n, true, prev_il, prev_pass, defer_cur, true);
            } else if (replay && L.card == 1) {
                if (replayed(L.card_moe, recs + rec, [&] {
                        moe_card_ring(L, il, n, false, false);
                        moe_shared(L, il, n);
                        moe_card(L, il, n, false, -1, 0, false, true);
                    }))
                    bell_pending_ = true;
                ok_card = true;
            } else {
                const bool pre_rung = moe_card_ring(L, il, n, false, false);
                if (!pre_rung) ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
                if (replay && shared_recorded()) replayed(L.shared, rec, [&] { moe_shared(L, il, n); });
                else moe_shared(L, il, n);
                ok_card = pre_rung && moe_card(L, il, n, false, -1, 0, false, true);
            }
            if (ok_card) {
                stats_.gpu_experts += n * n_used_;
                if (bell_defer_) {
                    prev_il = il;
                    prev_pass = current_pass();
                }
                bell_serve();
            } else {
                struct Picks {
                    const int32_t*& ids;
                    ~Picks() { ids = nullptr; }
                } picks_off{step_ids_};
                step_ids_ = nullptr;
                if (defer_call) moe_defer(L, il, n, can_defer_step(il), pending);
                else if (moe(L, il, n)) moe_add(n);
            }
            tail(il, n, rec);
            continue;
        }
        up(il, n, (size_t) n - 1);
        if (!L.moe) continue;
        if (batched(L, n)) {
            if (pending.active) {
                defer_finish(pending);
                apply_deferred(pending.prev_il, pending.prev_pass, il, h_cpu_def_[pending.slot], pending.rows);
                pending.active = false;
            }
            moe_rows(L, il, n);
        } else if (!on_card(il, n, (size_t) n - 1)) {
            struct Picks {
                const int32_t*& ids;
                ~Picks() { ids = nullptr; }
            } picks_off{step_ids_};
            step_ids_ = card_picks ? h_ids_ : nullptr;
            if (defer_call) {
                moe_defer(L, il, n, can_defer_step(il), pending);
            } else if (moe(L, il, n)) {
                moe_add(n);
            }
        } else {
            if (bell_defer_) {
                prev_il = il;
                prev_pass = current_pass();
            }
            if (bell_) {
                // Layer by layer (the first tokens, before the whole pass is recorded): the ring is answered here, since
                // what this thread does next (a recording, a moe() that waits for the router) may wait for the card.
                bell_serve();
            }
        }
        tail(il, n, (size_t) n - 1);
    }
    if (pending.active) {
        defer_finish(pending);
        apply_deferred(pending.prev_il, pending.prev_pass, hi_ - 1, h_cpu_def_[pending.slot], pending.rows);
        pending.active = false;
    }
}

// A row a sequence.  A layer's head is the sequence's own: its row of the buffers (shift_rows()) with the sequence
// bound, recorded and replayed by sequence and row (the sequence's Layer::heads).  The router's copy, the experts
// and the layer's tail take the rows together, as a call of n tokens does: an expert two sequences route to is
// read once for both.  The draft block is not run: a sequence that guesses again later finds its block's rows of
// these tokens missing, which makes its guesses worse and its tokens no different.  On several cards each takes the
// rows from the one before it, a row a sequence in the same order (pass_ from its start), and the last one gives the
// logits.
void Engine::step(const int* seqs, const int32_t* tokens, int n) { step(seqs, tokens, n, nullptr); }

bool Engine::steps_guesses() const {
    return opt_.batch_mtp && draft_ && block_layer_ && step_h_ && !block_guess_ && !own_blocks() && !next_ &&
           !pass_ && batch_heads() && (rec_n_ == 0 || (rows_snaps() && step_snap_));
}

int Engine::step_rows_alone() const { return std::min(rows_, kStageRows - 1); }

void Engine::step(const int* seqs, const int32_t* tokens, int n, const int32_t* guesses) {
    full_graph_synced_ = false;
    // step_picks() asks this step only: taken first, so a step that throws (KvFull below) leaves no ask for the next
    const bool picks = std::exchange(step_picks_, false) && d_picks_;
    ++step_no_;   // (step_replay()'s clock)
    struct InStep {
        bool& on;
        ~InStep() { on = false; }
    } in_step{in_step_ = true};
    if (n < 1 || n > std::min(rows_, sequences())) throw std::logic_error("step takes 1 to sequences() tokens");
    if (guesses && !steps_guesses()) throw std::logic_error("step: guesses need --batch-mtp, a draft block and one card");
    if (!step_seqs_.empty()) throw std::logic_error("step: the rows of the step before are not kept yet (keep_step())");
    OnCard here(device_, split_);
    // Keep prompt_map_/work_map_ mapped when step() runs inside a BYIELD between() callback during a multi-piece
    // prompt read (avoiding synchronous VMM unmap/remap + ~200 MiB PCIe cache re-upload churn every 512-token piece;
    // main.cpp calls end_read() as soon as the prompt completes).
    for (Engine* e = this; e; e = e->next_.get()) {
        OnCard ec(e->device_, e->split_);
        if (e->stage_lent_ || e->stage_cut_ > 0) e->narrow_stage();
        if (e->carry_lent_ || e->carry_cut_ > 0) e->carry_give();
        if (e->two_scratch_ && e->prompt_scratch_) e->use_scratch(false);
    }
    mind_card_vram(/*allow_grow=*/false);
    // Validate sequence IDs, context bounds, and aggregate multi-seq KV headroom before mutating any state.
    for (int i = 0; i < n; ++i) {
        if (seqs[i] < 0 || seqs[i] >= sequences() || std::count(seqs, seqs + i, seqs[i]))
            throw std::logic_error("step: no such sequence, or one twice");
        const int64_t s_pos = (seqs[i] == bound_) ? pos_ : seqs_[(size_t) seqs[i]].pos;
        const int m = guesses && guesses[i] >= 0 ? 2 : 1;
        if (s_pos + m > opt_.max_context)
            throw std::runtime_error("the context is full (" + std::to_string(opt_.max_context) + " tokens)");
    }
    const size_t total_kv_more = projected_step_kv_bytes(seqs, n, guesses);
    if (total_kv_more > 0 && !ensure_vram_for_kv(total_kv_more, /*allow_reclaim=*/true)) {
        end_read();
        if (!ensure_vram_for_kv(total_kv_more, /*allow_reclaim=*/true))
            throw KvFull("not enough VRAM for concurrent batch attention caches; existing rows are preserved");
    }
    const int home = bound_;
    const auto use = [&](int s) { hold(s); };
    struct RestoreBound {
        Engine& e;
        int home;
        ~RestoreBound() {
            if (e.bound_ != home) {
                try { e.hold(home); } catch (...) {}
            }
        }
    } restore_bound{*this, home};
    // the rows: each sequence's token, then its guess when it has one
    if (!pass_ && next_ && split_elastic_) {
        for (int i = 0; i < n; ++i) {
            const int s = seqs[i];
            const int m = guesses && guesses[i] >= 0 ? 2 : 1;
            for (Engine* e = this; e; e = e->next_.get()) {
                OnCard c(e->device_, e->split_);
                e->hold(s);
            }
            try {
                cover_all(pos_ + m);
            } catch (...) {
                for (Engine* e = this; e; e = e->next_.get()) {
                    OnCard c(e->device_, e->split_);
                    e->hold(home);
                }
                throw;
            }
        }
        for (Engine* e = this; e; e = e->next_.get()) {
            OnCard c(e->device_, e->split_);
            e->hold(home);
        }
    }
    std::vector<int> rseq;
    std::vector<int32_t> rtok;
    std::vector<int64_t> at;
    std::vector<float*> rsnap;
    for (int i = 0; i < n; ++i) {
        use(seqs[i]);
        const int m = guesses && guesses[i] >= 0 ? 2 : 1;
        if (pos_ + m > opt_.max_context)
            throw std::runtime_error("the context is full (" + std::to_string(opt_.max_context) + " tokens)");
        cover(pos_ + m);
        for (int j = 0; j < m; ++j) {
            rseq.push_back(seqs[i]);
            rtok.push_back(j ? guesses[i] : tokens[i]);
            at.push_back(pos_ + j);
            rsnap.push_back(m == 2 && j == 0 && step_snap_ ? step_snap_ + (size_t) seqs[i] * rec_n_ : nullptr);
        }
    }
    const int R = (int) rseq.size();
    if (R > rows_) throw std::logic_error("step: more rows than a call takes");
    picks_ = picks;
    graph_room();

    sync_st("step");
    moe_left_ = false;
    moe_left_scale_ = nullptr;
    reset_call();
    if (n_swap_ > 0) follow(R);
    tok_ = rtok.data();
    windowed_ = false;
    snap_bits_ = 0;
    const size_t e_row = (size_t) n_embd_, r_row = (size_t) streams() * e_row;
    const float scale = embed_scale();
    if (pass_) std::memcpy(h_r_, pass_, (size_t) R * r_row * sizeof(float));   // a later card
    for (int i = 0; i < R; ++i) {
        use(rseq[(size_t) i]);
        float* r = h_r_ + (size_t) i * r_row;
        if (!pass_) {
            if (!input(rtok[(size_t) i], at[(size_t) i], r) && scale != 1.f)
                for (size_t k = 0; k < e_row; ++k) r[k] *= scale;
            for (int h = 1; h < streams(); ++h) std::memcpy(r + (size_t) h * e_row, r, e_row * sizeof(float));
        }
        h_at_[2 * i] = at[(size_t) i];
        h_at_[2 * i + 1] = turn(at[(size_t) i]);
    }
    copy2(h_r_, r_, R * (int) r_row, nullptr, nullptr, 0, st_);
    carry_in(0, R);
    copy2(h_at_, at_, R * 2 * (int) (sizeof(long long) / 4), nullptr, nullptr, 0, st_);

    const size_t wn = (size_t) opt_.window, recs = 3 * wn + (size_t) opt_.batch + 1, rec = (size_t) R - 1;
    const bool replay = opt_.graphs && can_record(guesses ? 2 : 1) && !opt_.dump && !prompt_scratch_;
    const auto replayed = [&](std::vector<void*>& made, size_t key, auto&& work) -> bool {
        if (made.size() <= key) made.resize(key + 1, nullptr);
        if (!made[key]) made[key] = record(work);
        if (made[key]) {
            on_graph_launch();
            ck(cudaGraphLaunch((cudaGraphExec_t) made[key], cs(st_)), "layer graph");   // null: run
            return true;
        }
        return false;
    };
    // A step of one row rings the doorbell as run() rings it for a token (bell_on(): card_moe() routes such a row on
    // the card for it): its misses go to this thread's workers from inside the launches, which bell_serve() answers
    // once they are handed to the card.  Without the ring, moe_card() would read the mirror's table that card_moe()
    // did not fill for it.
    const bool defer_call = opt_.defer_rank >= 0 && !all_cached() && !guesses && !opt_.dump && !split_ && R < kStageRows;
    finish_async_loan_return(false);
    bell_ = bell_on(R);
    bell_chunk_rows_ = (bell_ && R * n_used_ > kBellJobs) ? std::max(1, kBellJobs / std::max(1, n_used_)) : 0;
    bell_counts_ |= bell_;
    if (bell_ && pool_ && prompt_rows_ >= 4096) {
        rekeep();
        pool_reseed();
    }
#if !defined(STRATA_GPU_METAL)
    bell_defer_ = bell_ && defer_call && !ecard_ && bell_chunk_rows_ == 0;
#else
    bell_defer_ = false;
#endif
    // a throw after a ring was launched and before bell_serve() answers it: the card's waits end (bell_unwind())
    struct BellOff {
        Engine& e;
        const int unwinding = std::uncaught_exceptions();
        ~BellOff() {
            if (e.bell_pending_ || (e.bell_ && std::uncaught_exceptions() > unwinding)) e.bell_unwind();
            e.bell_ = false;
            e.bell_defer_ = false;
            e.bell_chunk_rows_ = 0;
        }
    } bell_off{*this};
    const bool card = R < kStageRows && card_moe(R);
    // a token alone is routed on the card (the doorbell, bell_on()), so the rows the host takes are too (below)
    const bool like_alone = R > 1 && R < kStageRows && !guesses && picks_like_alone();
    if (!card && like_alone && opt_.cache_bias > 0.f) (void) card_moe(1);
    // an architecture that takes the rows in one head: their sequences and positions while it does
    std::vector<Row> rows;
    if (batch_heads())
        for (int i = 0; i < R; ++i) rows.push_back({rseq[(size_t) i], at[(size_t) i], rsnap[(size_t) i]});
    struct Clear {
        const Row*& p;
        ~Clear() { p = nullptr; }
    } clear{rows_of_};
    if (batch_heads()) {
        rows_of_ = rows.data();
        n_rows_of_ = R;
    }
    begin_step(rtok.data(), R);
    rows_of_ = nullptr;
    std::vector<int> key;
    // The output of rows [r0, r0 + m), whose rows of the buffers are at xn_ (shift_rows()), into their logits
    const auto logits_rows = [&](int r0, int m) {
        float* lg = wlogits_ + (size_t) r0 * n_vocab_;
        output_rows(0, m, xn_);
        if (picks && try_bitplane_picks(xn_, m, d_picks_ + r0)) {
            ck(cudaMemcpyAsync(h_picks_ + r0, d_picks_ + r0, (size_t) m * sizeof(Likeliest), cudaMemcpyDeviceToHost,
                               cs(st_)),
               "logits");
        } else {
            lin(output_, xn_, lg, m);
            finish_logits(lg, m);
            if (picks) {
                likeliest_rows(lg, n_vocab_, m, d_picks_ + r0, st_);
                ck(cudaMemcpyAsync(h_picks_ + r0, d_picks_ + r0, (size_t) m * sizeof(Likeliest), cudaMemcpyDeviceToHost,
                                   cs(st_)),
                   "logits");
            } else {
                ck(cudaMemcpyAsync(h_wlogits_ + (size_t) r0 * n_vocab_, lg, (size_t) m * n_vocab_ * sizeof(float),
                                   cudaMemcpyDeviceToHost, cs(st_)),
                   "logits");
            }
        }
        // with guesses: each row's output (or raw trunk residual) for its sequence's draft block, in its rows after
        // the first, as window() leaves them (draft_rows())
        if (guesses) {
            const size_t dh = (size_t) draft_h_floats();
            const float* src = draft_h_from_residual() ? r_ : xn_;
            for (int i = r0, j = 0; i < r0 + m; ++i, ++j) {
                if (i > r0 && rseq[(size_t) i] != rseq[(size_t) i - 1]) j = 0;
                ck(cudaMemcpyAsync(seq_state(rseq[(size_t) i], hn_) + (size_t) (1 + j) * dh,
                                   src + (size_t) (i - r0) * dh, dh * sizeof(float), cudaMemcpyDeviceToDevice,
                                   cs(st_)),
                   "step");
            }
        }
    };
    bool out_done[2] = {false, false};   // the halves whose logits are on their way
    // Once every layer has shown it routes on the card, the step's layers and its logits are one recording, as
    // run()'s are: the card waited 2 to 4 microseconds from one recording to the next, four of them a layer, and
    // after the last for the host's launch of the logits.  The same launches as the layer by layer replays.
    bool whole = replay && card && batch_heads() && !next_;
    for (int il = lo_; il < hi_ && whole; ++il) {
        const Layer& L = layers_[(size_t) il];
        whole = L.fixed && (!L.moe || (L.card == 1 && !batched(L, R)));
    }
    if (whole) {
        const int64_t keep = pos_;
        std::vector<int> wkey{R, picks ? 1 : 0, bell_ ? (bell_defer_ ? 2 : (bell_chunk_rows_ > 0 ? 3 : 1)) : 0};
        for (int i = 0; i < R; ++i) {
            pos_ = at[(size_t) i];
            wkey.push_back(rseq[(size_t) i]);
            wkey.push_back(rsnap[(size_t) i] ? 1 : 0);
            wkey.push_back(guesses ? 1 : 0);
            for (int il = lo_; il < hi_; ++il) wkey.push_back(head_key(il, 1));
        }
        pos_ = keep;
        const auto whole_work = [&] {
                struct Whole {
                    bool& on;
                    bool pdl;
                    ~Whole() { on = false, whole_pdl_scope() = pdl; }
                } whole_rec{whole_rec_, whole_pdl_scope()};
                whole_rec_ = tail_by_rows();
                whole_pdl_scope() = whole_pdl();
                // the layers' runs in next_layer()'s order (a looped core's layers run more than once a token)
                int prev_il = -1, prev_pass = 0;
                for (int il = lo_; il < hi_; il = next_layer(il)) {
                    Layer& L = layers_[(size_t) il];
                    rows_of_ = rows.data();
                    n_rows_of_ = R;
                    layer_head(L, il, R);
                    if (!tail_by_rows() || !L.moe) rows_of_ = nullptr;
                    if (!L.moe) continue;
                    const bool pre_rung = bell_ && bell_early_ring() &&
                                          moe_card_ring(L, il, R, bell_defer_, bell_defer_ && can_defer_step(il));
                    moe_shared(L, il, R);
                    moe_card(L, il, R, bell_defer_, prev_il, prev_pass, bell_defer_ && can_defer_step(il), pre_rung);
                    prev_il = il;
                    prev_pass = current_pass();
                    // unrecorded (run_direct(), record_step()'s fallback): the doorbell layer by layer, as in run()
                    if (bell_ && (direct_ || !recording_)) bell_serve();
                    layer_tail(L, il, R);
                    rows_of_ = nullptr;
                }
                logits_rows(0, R);
            };
        constexpr size_t kMaxWholeStepGraphs = 16;
        if (!step_passes_.count(wkey) && step_passes_.size() >= kMaxWholeStepGraphs) {
            auto victim_it = step_passes_.end();
            uint64_t oldest = UINT64_MAX;
            for (auto it = step_passes_.begin(); it != step_passes_.end(); ++it) {
                const auto u = step_used_.find(it->second);
                const uint64_t seen = u != step_used_.end() ? u->second : 0;
                if (seen < oldest) {
                    oldest = seen;
                    victim_it = it;
                }
            }
            if (victim_it != step_passes_.end()) {
                void* g = victim_it->second;
                step_passes_.erase(victim_it);
                graphs_.erase(std::remove(graphs_.begin(), graphs_.end(), g), graphs_.end());
                step_used_.erase(g);
                rec_made_.erase(g);
                ck(cudaGraphExecDestroy((cudaGraphExec_t) g), "a step's recording");
                ++step_dropped_;
            }
        }
        if (tail_by_rows()) {
            if (step_replay(step_passes_, wkey, whole_work) && bell_) bell_pending_ = true;
        } else {
            void*& pass = step_passes_[wkey];
            if (!pass) pass = record(whole_work);
            if (pass) {
                step_used_[pass] = step_no_;
                on_graph_launch();
                ck(cudaGraphLaunch((cudaGraphExec_t) pass, cs(st_)), "layer graph");
                if (bell_) bell_pending_ = true;
            }
        }
        for (int il = lo_; il < hi_; il = next_layer(il))
            stats_.gpu_experts += layers_[(size_t) il].moe ? R * n_used_ : 0;
        out_done[0] = out_done[1] = true;
        if (bell_) bell_serve();
    }
    // With experts on the CPU, the rows go through the layers in two halves, a sequence's rows in one, as a window's
    // tokens do (run()): this thread routes a half and computes its CPU experts, and meanwhile the thread that hands
    // the card its cached experts hands it first the other half's sum, the rest of its layer and the next layer up to
    // its router.  The card's layer and the CPU's experts overlap instead of taking turns.  A half's recordings are
    // its own (its rows' place in the buffers is in them).  STRATA_POLY_STEP_HALVES=0 keeps the rows together.
    const int halves_mode = [] {
        const char* v = std::getenv("STRATA_POLY_STEP_HALVES");
        if (!v || !v[0]) return -1;   // default: R >= 4 always, R in {2, 3} adaptive timed bandit
        if (v[0] == '0') return 0;    // off
        if (v[0] == '4') return 4;    // R >= 4 only
        return 1;                     // force R >= 2
    }();
    int mid = R / 2;
    while (mid < R && mid > 0 && rseq[(size_t) mid] == rseq[(size_t) mid - 1]) ++mid;
    // (not where the tails take the rows: a half's tail is recorded by its place in the buffers, not by sequence)
    const bool can_halve = !whole && !defer_call && halves_mode != 0 && !card && batch_heads() && !tail_by_rows() &&
                           !all_cached() && mid > 0 && mid < R && !batched(layers_[(size_t) first_moe_layer()], R);
    const bool timed_step_way = can_halve && halves_mode < 0 && R >= 2 && R < 4 && !next_;
    const bool prev_recorded = std::exchange(recorded_, false);
    const Clock::time_point step_way_t0 = Clock::now();
    const bool halved = can_halve && (R >= 4 || halves_mode == 1 || (timed_step_way && step_way_pick(this, R, freeze_experts_)));
    if (halved) {
        const int first[3] = {0, mid, R};
        bool half_picks[2] = {false, false};
        int at0 = 0;
        const auto half = [&](int k) {
            shift_rows(first[k] - at0);
            at0 = first[k];
            ev_ = ev_row_[k];
            return first[k + 1] - first[k];
        };
        const auto rec_of = [&](int k) { return recs + 64 * (size_t) first[k] + (size_t) (first[k + 1] - first[k]); };
        const auto head_half = [&](Layer& L, int il, int k) {
            const int r0 = first[k], m = first[k + 1] - first[k];
            const int64_t keep = pos_;
            std::vector<int> hkey{m, 1000 + r0};
            for (int i = r0; i < r0 + m; ++i) {
                pos_ = at[(size_t) i];
                hkey.push_back(rseq[(size_t) i]);
                hkey.push_back(head_key(il, 1));
                if (guesses) hkey.push_back(rsnap[(size_t) i] ? 1 : 0);
            }
            pos_ = keep;
            rows_of_ = rows.data() + r0;
            n_rows_of_ = m;
            if (replay && L.fixed) {
                void*& made = L.rows_heads[hkey];
                if (!made) made = record([&] { layer_head(L, il, m); });
                if (made) {
                    on_graph_launch();
                    ck(cudaGraphLaunch((cudaGraphExec_t) made, cs(st_)), "layer graph");
                }
            } else {
                layer_head(L, il, m);
            }
            rows_of_ = nullptr;
        };
        // half k on from layer il, whose experts it has (-1: from the start), to the next router's copy, or through
        // its logits: the first half's are made while the CPU computes the other's last experts
        const auto go_on = [&](int k, int il, bool add) {
            const int m = half(k);
            const size_t rk = rec_of(k);
            if (il >= 0) {
                Layer& L = layers_[(size_t) il];
                if (add) moe_add(m);
                if (replay && L.fixed) replayed(L.tail, rk, [&] { layer_tail(L, il, m); });
                else layer_tail(L, il, m);
            }
            int j = il < 0 ? lo_ : il + 1;
            for (; j < hi_; ++j) {
                Layer& J = layers_[(size_t) j];
                head_half(J, j, k);
                if (!J.moe) continue;
                const int off = first[k] * n_used_;
                half_picks[k] = !card && like_alone && picks_like_alone(J) && route_card(j, m, d_ids_ + off, d_wts_ + off);
                if (half_picks[k])
                    copy2(d_ids_ + off, h_ids_ + off, m * n_used_, d_wts_ + off, h_wts_ + off, m * n_used_, st_);
                ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
                if (replay && shared_recorded()) replayed(J.shared, rk, [&] { moe_shared(J, j, m); });
                else moe_shared(J, j, m);
                break;
            }
            if (j == hi_ && !next_) {
                logits_rows(first[k], m);
                out_done[k] = true;
            }
        };
        const auto back = [&] {
            shift_rows(-at0);
            at0 = 0;
            ev_ = ev_row_[0];
            rows_of_ = nullptr;
        };
        struct {
            int k = -1, il = -1;
            bool add = false;
        } late;
        std::exception_ptr failed;
        try {
            for (int k = 0; k < 2; ++k) go_on(k, -1, false);
            for (int il = lo_; il < hi_; ++il) {
                Layer& L = layers_[(size_t) il];
                if (!L.moe) continue;
                for (int k = 0; k < 2; ++k) {
                    const std::function<void()> other = [&] {
                        try {
                            if (split_) cudaSetDevice(device_);
                            go_on(late.k, late.il, late.add);
                            half(k);
                        } catch (...) {
                            failed = std::current_exception();
                        }
                    };
                    const int m = half(k);
                    struct Picks {
                        const int32_t*& ids;
                        ~Picks() { ids = nullptr; }
                    } picks_off{step_ids_};
                    step_ids_ = half_picks[k] ? (h_ids_ + first[k] * n_used_) : nullptr;
                    const bool add = moe(L, il, m, late.k >= 0 ? &other : nullptr);
                    if (failed) std::rethrow_exception(failed);
                    late = {k, il, add};
                }
            }
            if (late.k >= 0) go_on(late.k, late.il, late.add);
        } catch (...) {
            back();
            throw;
        }
        back();
    }
    DeferState step_pending;
    struct StepDeferGuard {
        Engine& e;
        DeferState& p;
        ~StepDeferGuard() {
            if (p.active) try { e.defer_finish(p); } catch (...) {}
        }
    } step_defer_guard{*this, step_pending};
    int step_prev_il = -1, step_prev_pass = 0;
    for (int il = lo_; il < hi_ && !halved && !whole; il = next_layer(il)) {
        Layer& L = layers_[(size_t) il];
        if (batch_heads()) {
            const int64_t keep = pos_;
            key.assign(1, R);
            for (int i = 0; i < R; ++i) {
                pos_ = at[(size_t) i];
                key.push_back(rseq[(size_t) i]);
                key.push_back(head_key(il, 1));
                if (guesses) key.push_back(rsnap[(size_t) i] ? 1 : 0);   // a recording that leaves the state
            }
            pos_ = keep;
            rows_of_ = rows.data();
            n_rows_of_ = R;
            if (replay && L.fixed && tail_by_rows()) {
                step_replay(L.rows_heads, key, [&] { layer_head(L, il, R); });
            } else if (replay && L.fixed) {
                void*& made = L.rows_heads[key];
                if (!made) made = record([&] { layer_head(L, il, R); });
                if (made) {
                    on_graph_launch();
                    ck(cudaGraphLaunch((cudaGraphExec_t) made, cs(st_)), "layer graph");
                }
            } else {
                layer_head(L, il, R);
            }
            rows_of_ = nullptr;
        } else {
            for (int i = 0; i < R; ++i) {
                use(rseq[(size_t) i]);
                shift_rows(i);
                pos_ = at[(size_t) i];
                const size_t head = (size_t) head_key(il, 1) * recs + 3 * wn + (size_t) i;
                if (replay && L.fixed) replayed(L.heads, head, [&] { layer_head(L, il, 1); });
                else layer_head(L, il, 1);
                shift_rows(-i);
                pos_ = at[(size_t) i];
            }
        }
        if (!L.moe) continue;
        if (batched(L, R)) {
            if (step_pending.active) {
                defer_finish(step_pending);
                if (batch_heads()) rows_of_ = rows.data(), n_rows_of_ = R;
                apply_deferred(step_pending.prev_il, step_pending.prev_pass, il, h_cpu_def_[step_pending.slot],
                               step_pending.rows);
                rows_of_ = nullptr;
                step_pending.active = false;
            }
            moe_rows(L, il, R);
        } else {
            // Rows the host takes, where a token alone is routed on the card (the doorbell's route_card()): they take
            // the card's picks too (moe(), step_ids_).  The host's route() computes the gates' sigmoid with its own
            // exp, which can differ from the card's in the last bit, and a row would not get the weights, or now
            // and then the experts, it gets alone.
            const bool early_bell = bell_ && bell_early_ring() && card;
            const bool card_picks =
                !early_bell && !card && like_alone && picks_like_alone(L) && route_card(il, R, d_ids_, d_wts_);
            if (card_picks) copy2(d_ids_, h_ids_, R * n_used_, d_wts_, h_wts_, R * n_used_, st_);
            bool on_card = true;
            if (early_bell) {
                if (bell_defer_) {
                    const bool defer_cur = can_defer_step(il);
                    const bool pre_rung = moe_card_ring(L, il, R, true, defer_cur);
                    if (!pre_rung) ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
                    if (replay && shared_recorded()) replayed(L.shared, rec, [&] { moe_shared(L, il, R); });
                    else moe_shared(L, il, R);
                    if (tail_by_rows()) rows_of_ = rows.data(), n_rows_of_ = R;
                    on_card = pre_rung && moe_card(L, il, R, true, step_prev_il, step_prev_pass, defer_cur, true);
                    rows_of_ = nullptr;
                } else if (L.card == 1 && replay) {
                    if (replayed(L.card_moe, recs + rec, [&] {
                            moe_card_ring(L, il, R, false, false);
                            moe_shared(L, il, R);
                            moe_card(L, il, R, false, -1, 0, false, true);
                        }))
                        bell_pending_ = true;
                } else {
                    const bool pre_rung = moe_card_ring(L, il, R, false, false);
                    if (!pre_rung) ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
                    if (replay && shared_recorded()) replayed(L.shared, rec, [&] { moe_shared(L, il, R); });
                    else moe_shared(L, il, R);
                    on_card = pre_rung && moe_card(L, il, R, false, -1, 0, false, true);
                }
            } else {
                ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
                if (replay && shared_recorded()) replayed(L.shared, rec, [&] { moe_shared(L, il, R); });
                else moe_shared(L, il, R);
                if (bell_defer_) {
                    if (tail_by_rows()) rows_of_ = rows.data(), n_rows_of_ = R;
                    on_card = card && moe_card(L, il, R, true, step_prev_il, step_prev_pass, can_defer_step(il));
                    rows_of_ = nullptr;
                } else if (card && L.card == 1 && replay) {
                    if (replayed(L.card_moe, rec, [&] { moe_card(L, il, R); }) && bell_) bell_pending_ = true;
                } else {
                    on_card = card && moe_card(L, il, R);
                }
            }
            if (on_card) {
                if (bell_defer_) step_prev_il = il, step_prev_pass = current_pass();
                stats_.gpu_experts += R * n_used_;
                if (bell_) bell_serve();   // as run() layer by layer: what this thread does next may wait for the card
            } else {
                struct Picks {
                    const int32_t*& ids;
                    ~Picks() { ids = nullptr; }
                } picks_off{step_ids_};
                step_ids_ = card_picks ? h_ids_ : nullptr;
                if (defer_call) {
                    const std::function<void()> apply_prev = [&] {
                        if (batch_heads()) rows_of_ = rows.data(), n_rows_of_ = R;
                        apply_deferred(step_pending.prev_il, step_pending.prev_pass, il, h_cpu_def_[step_pending.slot],
                                       step_pending.rows);
                        rows_of_ = nullptr;
                    };
                    moe_defer(L, il, R, can_defer_step(il), step_pending, &apply_prev);
                } else if (moe(L, il, R)) {
                    moe_add(R);
                }
            }
        }
        if (tail_by_rows()) {   // the rows' own states: recorded by their sequences
            std::vector<int> tkey{R, tail_key(il, R)};
            for (int i = 0; i < R; ++i) tkey.push_back(rseq[(size_t) i]);
            rows_of_ = rows.data();
            n_rows_of_ = R;
            if (replay && L.fixed) {
                step_replay(L.rows_tails, tkey, [&] { layer_tail(L, il, R); });
            } else {
                layer_tail(L, il, R);
            }
            rows_of_ = nullptr;
        } else if (replay && L.fixed) {
            replayed(L.tail, rec, [&] { layer_tail(L, il, R); });
        } else {
            layer_tail(L, il, R);
        }
    }
    if (step_pending.active) {
        defer_finish(step_pending);
        if (batch_heads()) rows_of_ = rows.data(), n_rows_of_ = R;
        apply_deferred(step_pending.prev_il, step_pending.prev_pass, hi_ - 1, h_cpu_def_[step_pending.slot],
                       step_pending.rows);
        rows_of_ = nullptr;
        step_pending.active = false;
    }

    if (next_) {
        float* h = pass_rows_for(R, /*mtp_window=*/false);
        ck(cudaMemcpyAsync(h, r_, (size_t) R * r_row * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)), "the next card");
        carry_out(h, R);
        sync_st("the next card");
        if (split_elastic_) fold_stage_use_and_rank(R);
        next_->pass_ = h;
        next_->step(seqs, tokens, n);
    } else {
        if (!(out_done[0] && out_done[1])) logits_rows(0, R);
        sync_st("step");
        if (timed_step_way && !recorded_ && !freeze_experts_) step_way_took(this, R, halved, ms_since(step_way_t0));
    }
    recorded_ = recorded_ || prev_recorded;
    if (guesses) {   // keep_step() settles the positions
        step_seqs_.assign(seqs, seqs + n);
        step_rows_.assign((size_t) n, 1);
        step_tok_.assign((size_t) 2 * n, 0);
        for (int i = 0; i < n; ++i) {
            step_rows_[(size_t) i] = guesses[i] >= 0 ? 2 : 1;
            step_tok_[(size_t) 2 * i] = tokens[i];
            step_tok_[(size_t) 2 * i + 1] = guesses[i];
        }
        use(home);
        return;
    }
    for (int i = 0; i < n; ++i) {
        use(seqs[i]);
        pos_ = at[(size_t) i] + 1;
        if (!draft_) draft_pos_ = pos_;
        ahead_pos_ = -1;
    }
    use(home);
    stats_.tokens += n;
}

int32_t Engine::picked(int i) const {
    if (next_) return next_->picked(i);   // a layer split: the last card's pick, or its logits
    return picks_ ? h_picks_[i].token : most_likely(logits_of(i), n_vocab_);
}

void Engine::keep_step(const int* kept) {
    if (step_seqs_.empty()) throw std::logic_error("keep_step: no step with guesses to keep");
    OnCard here(device_, split_);
    const int home = bound_;
    struct RestoreBound {
        Engine& e;
        int home;
        ~RestoreBound() {
            if (e.bound_ != home) {
                try { e.hold(home); } catch (...) {}
            }
        }
    } restore_bound{*this, home};
    const size_t dh = (size_t) draft_h_floats();
    // The draft block's rows of the kept tokens, every sequence's in one pass: token j at the sequence's position
    // + j, with the model's output for the token before it (hn_'s row j).  draft() wrote the first token's already
    // where it guessed from it.
    std::vector<Row> rows;
    std::vector<int32_t> toks;
    for (size_t i = 0; i < step_seqs_.size(); ++i) {
        const int k = kept[i], m = step_rows_[i];
        if (k < 1 || k > m) throw std::logic_error("keep_step keeps 1 to the sequence's rows");
        if (!draft_) continue;
        hold(step_seqs_[i]);
        if (draft_pos_ < pos_) {
            zero_draft_gap(draft_pos_, pos_ + k);
            continue;
        }
        const int32_t* t = step_tok_.data() + 2 * i;
        for (int j = ahead_pos_ == pos_ && t[0] == ahead_tok_ ? 1 : 0; j < k; ++j) {
            ck(cudaMemcpyAsync(step_h_ + rows.size() * dh, hn_ + (size_t) j * dh, dh * sizeof(float),
                               cudaMemcpyDeviceToDevice, cs(st_)),
               "keep_step");
            rows.push_back({step_seqs_[i], pos_ + j});
            toks.push_back(t[j]);
        }
    }
    if (!rows.empty()) draft_rows_of(rows.data(), toks.data(), (int) rows.size(), nullptr);
    for (size_t i = 0; i < step_seqs_.size(); ++i) {
        const int k = kept[i], m = step_rows_[i];
        hold(step_seqs_[i]);
        // a guess that was wrong: the state after the sequence's first row, which that row left
        if (k < m && rec_n_ > 0)
            ck(cudaMemcpyAsync(state_, step_snap_ + (size_t) step_seqs_[i] * rec_n_, rec_n_ * sizeof(float),
                               cudaMemcpyDeviceToDevice, cs(st_)),
               "keep_step");
        if (k < m) on_keep_truncate(pos_ + k, k, m);
        on_after_keep(pos_ + k);
        // the output the next token pairs with
        if (draft_) copy2(hn_ + (size_t) k * dh, hn_, (int) dh, nullptr, nullptr, 0, st_);
        pos_ += k;
        draft_pos_ = pos_;
        ahead_pos_ = -1;
        stats_.tokens += k;
    }
    step_seqs_.clear();
    hold(home);
}

// The draft block over rows of different sequences, as draft_step() and draft_rows() run it for one: row i takes
// tokens[i] at rows[i].pos, with step_h_'s row i (the model's output for the token before it), and keeps its rows
// in its own sequence's caches (the architecture's step() rows, rows_of_).  With `out` the rows go through the
// rest of the block too and out[i] gets row i's guess.  The card is left working.
void Engine::draft_rows_of(const Row* rows, const int32_t* tokens, int n, Likeliest* out) {
    Layer& L = layers_[(size_t) n_layer_];
    const size_t e = (size_t) n_embd_;
    for (int i = 0; i < n; ++i) {
        hold(rows[i].seq);
        h_at_[2 * i] = rows[i].pos;
        h_at_[2 * i + 1] = turn(rows[i].pos);
    }
    copy2(h_at_, at_, n * 2 * (int) (sizeof(long long) / 4), nullptr, nullptr, 0, st_);
    // draft_input()'s, with each row's own sequence for its embedding (a picture's rows are a sequence's)
    if (!ev_hr_) {
        cudaEvent_t ev = nullptr;
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
        ev_hr_ = ev;
    } else {
        ck(cudaEventSynchronize((cudaEvent_t) ev_hr_), "embed");
    }
    for (int i = 0; i < n; ++i) {
        hold(rows[i].seq);
        input(tokens[i], rows[i].pos, h_r_ + (size_t) i * e);
    }
    copy2(h_r_, cur_, n * n_embd_, nullptr, nullptr, 0, st_);
    ck(cudaEventRecord((cudaEvent_t) ev_hr_, cs(st_)), "embed");
    rms_norm(cur_, fp(d_enorm_), r_, n_embd_, n, rms_eps_, st_, 2 * n_embd_);
    rms_norm(step_h_, fp(d_hnorm_), r_ + e, n_embd_, n, rms_eps_, st_, 2 * n_embd_);
    float* x = r_ + 2 * (size_t) n * e;
    lin(d_proj_, r_, x, n);
    rms_norm(x, fp(L.attn_norm), xn_, n_embd_, n, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
    struct Clear {
        const Row*& p;
        ~Clear() { p = nullptr; }
    } clear{rows_of_};
    rows_of_ = rows;
    n_rows_of_ = n;
    block_attend(rows[0].pos, n);
    rows_of_ = nullptr;
    if (!out) return;
    axpy(ao_, 1.f, x, n * n_embd_, true, st_);
    rms_norm(x, fp(L.ffn_norm), xn_, n_embd_, n, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
    moe_router(L, n);
    ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
    moe_shared(L, n_layer_, n);
    tok_ = nullptr;   // a guess's row has no token of the sequence
    if (moe(L, n_layer_, n)) moe_add(n);
    axpy(fo_, 1.f, x, n * n_embd_, true, st_);
    rms_norm(x, fp(d_head_), step_h_, n_embd_, n, rms_eps_, st_);
    Dev head = output_;   // the matrix's first rows are the common tokens'
    head.n_out = draft_rows();
    lin(head, step_h_, wlogits_, n);
    finish_logits(wlogits_, n);
    for (int r = 0; r < n; ++r) likeliest(wlogits_ + (size_t) r * head.n_out, head.n_out, out + r, st_);
}

void Engine::draft_many(const int* seqs, const int32_t* tokens, int n, int32_t* guesses) {
    if (!steps_guesses() || !step_h_ || n < 1 || n > opt_.batch + 1)
        throw std::logic_error("draft_many: guesses need --batch-mtp and a draft block");
    if (!step_seqs_.empty()) throw std::logic_error("draft_many: the rows of the step before are not kept yet");
    OnCard here(device_, split_);
    for (Engine* e = this; e; e = e->next_.get()) {
        OnCard ec(e->device_, e->split_);
        if (e->stage_lent_ || e->stage_cut_ > 0) e->narrow_stage();
        if (e->carry_lent_ || e->carry_cut_ > 0) e->carry_give();
        if (e->two_scratch_ && e->prompt_scratch_) e->use_scratch(false);
    }
    const int home = bound_;
    const size_t dh = (size_t) draft_h_floats();
    // a sequence with no room for its token and a guess after it gets no guess
    std::vector<Row> rows;
    std::vector<int32_t> toks;
    std::vector<int> of;
    for (int i = 0; i < n; ++i) {
        guesses[i] = -1;
        hold(seqs[i]);
        if (pos_ + 2 > opt_.max_context || draft_pos_ < pos_) continue;
        cover(pos_ + 1);
        ck(cudaMemcpyAsync(step_h_ + rows.size() * dh, hn_, dh * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
           "draft");
        rows.push_back({seqs[i], pos_});
        toks.push_back(tokens[i]);
        of.push_back(i);
    }
    if (!rows.empty()) {
        draft_rows_of(rows.data(), toks.data(), (int) rows.size(), h_guesses_);
        sync_st("draft");
        for (size_t r = 0; r < rows.size(); ++r) {
            hold(rows[r].seq);
            ahead_pos_ = rows[r].pos;
            ahead_tok_ = toks[r];
            guesses[of[r]] = h_guesses_[r].token;
        }
    }
    hold(home);
}

void Engine::shift_rows(ptrdiff_t by) {
    const ptrdiff_t e = n_embd_;
    r_ += by * streams() * e;
    xn_ += by * e;
    fo_ += by * e;
    rl_ += by * n_expert_;
    xq_ = (uint8_t*) xq_ + by * (ptrdiff_t) kernels::native_q8_1_bytes(n_embd_);
    h_rl_ += by * n_expert_;
    h_x_ += by * e;
    h_cpu_ += by * e;
    at_ += by * 2;
    pos_ += by;
    if (tok_) tok_ += by;
}

// Pinned memory for n rows of the residual on their way to the next card.
float* Engine::pass_rows(int n) {
    if (h_pass_rows_ < n) {
        hfree(h_pass_);
        h_pass_ = nullptr;
        h_pass_rows_ = 0;
        const int want = std::max(n, rows_);
        h_pass_ = (float*) hmalloc((size_t) want * (streams() + carry_rows()) * n_embd_ * sizeof(float),
                                   "pinned memory");
        h_pass_rows_ = want;
    }
    return h_pass_;
}

bool Engine::has_draft_stage() const {
    for (const Engine* e = this; e; e = e->next_.get())
        if (e->draft_) return true;
    return false;
}

// Pinned MTP row bounce: when --layer-split runs with MTP (or a short decode/window hand-off), bounce only the active
// window rows through a small dedicated pinned host buffer instead of allocating full max_rows() hidden staging.
float* Engine::pass_rows_for(int n, bool mtp_window) {
    if (!split_elastic_) return pass_rows(n);
    const int cap = std::max(opt_.window, 16);
    const bool use_bounce = (mtp_window || (has_draft_stage() && n <= cap)) && n > 0 && n <= std::max(cap, 64);
    if (!use_bounce) return pass_rows(n);
    if (h_mtp_bounce_rows_ < n) {
        if (h_mtp_bounce_) hfree(h_mtp_bounce_);
        h_mtp_bounce_ = nullptr;
        h_mtp_bounce_rows_ = 0;
        const int want = std::max(n, std::min(cap, std::max(rows_, 1)));
        h_mtp_bounce_ = (float*) hmalloc(
            (size_t) want * (streams() + carry_rows()) * n_embd_ * sizeof(float),
            "pinned MTP row bounce");
        h_mtp_bounce_rows_ = want;
    }
    if (mtp_window) {
        mtp_bounce_last_rows_ = n;
        mtp_bounce_total_rows_ += n;
    }
    return h_mtp_bounce_;
}

void Engine::fold_stage_use_and_rank(int written) {
#if !defined(STRATA_GPU_METAL)
    if (async_swap_ && n_swap_ > 0 && !freeze_experts_ && !all_cached() && (card_far_ || bell_counts_) && d_use_) {
        const size_t count = layers_.size() * (size_t) n_expert_;
        h_use_.resize(count);
        ck(cudaMemcpyAsync(h_use_.data(), d_use_, count * sizeof(int32_t), cudaMemcpyDeviceToHost, cs(st_)),
           "expert uses");
        ck(cudaMemsetAsync(d_use_, 0, count * sizeof(int32_t), cs(st_)), "expert uses");
        sync_st("expert uses");
        bell_counts_ = false;
        for (size_t i = 0; i < count; ++i) {
            if (!h_use_[i]) continue;
            use_[i] += h_use_[i];
            if (n_swap_ > 0 && i < recent_.size()) recent_[i] += (float) h_use_[i];
        }
    }
#endif
    if (written > 0) kick_async_rank(written);
}

// The n rows of the residual a call from `pos` leaves in r_, to the next card, which reads them for its layers.
void Engine::hand_on(int64_t pos, int n, float* h) {
    ck(cudaMemcpyAsync(h, r_, (size_t) n * streams() * n_embd_ * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
       "the next card");
    carry_out(h, n);
    sync_st("the next card");
    next_->pass_ = h;
    next_->pass_at_ = pos;
}

// Inkling 2's residual streams and the loop's bank, which its calls keep beside r_ (carry_rows()): after the n rows of
// r_ at h, block after block, n rows each.
void Engine::carry_out(float* h, int n) {
    const size_t e = (size_t) n_embd_, at = (size_t) n * streams() * e;
    for (int i = 0; i < carry_rows(); ++i)
        ck(cudaMemcpyAsync(h + at + (size_t) i * n * e, carried(i), (size_t) n * e * sizeof(float),
                           cudaMemcpyDeviceToHost, cs(st_)),
           "the next card");
    next_->pass_n_ = n;
}

// A later card's carried rows for its call of n tokens, from row `from` of the card before's hand-off; the hand-off's
// memory is that card's again when this returns.
void Engine::carry_in(int64_t from, int n) {
    if (!pass_ || carry_rows() == 0) return;
    const size_t e = (size_t) n_embd_;
    const float* c = pass_ + (size_t) pass_n_ * streams() * e;
    for (int i = 0; i < carry_rows(); ++i)
        ck(cudaMemcpyAsync(carried(i), c + ((size_t) i * pass_n_ + (size_t) from) * e, (size_t) n * e * sizeof(float),
                           cudaMemcpyHostToDevice, cs(st_)),
           "the card before");
    sync_st("the card before");
}

bool Engine::full_graph_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_POLY_FULL_GRAPH");
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
        return !(v && v[0] == '0');
#else
        return v && v[0] == '1';
#endif
    }();
    return on;
}

bool Engine::prefill_fast_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_POLY_PREFILL_FAST");
        return v && v[0] == '1';
    }();
    return on;
}

bool Engine::try_eval_full_graph(const int32_t* tokens, bool picks) {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    (void) tokens;
    (void) picks;
    return false;
#else
    const bool was_synced = std::exchange(full_graph_synced_, false);
    if (!full_graph_enabled() || next_ || pass_ || draft_ || own_blocks() || block_pass_ || !opt_.graphs ||
        !can_record(1) || opt_.dump || prompt_scratch_ || !all_cached() || image_at(pos_) || bell_on(1)) {
        return false;
    }
    if (pos_ + 1 > opt_.max_context)
        throw std::runtime_error("the context is full (" + std::to_string(opt_.max_context) + " tokens)");
    lock_idle_.store(false, std::memory_order_relaxed);
    mind_card_vram(/*allow_grow=*/false);
    cover(pos_ + 1);
    graph_room();
    if (!all_cached() || rec_off_ > 0 || rec_short_) return false;
    if (!was_synced) sync_st("eval");
    moe_left_ = false;
    moe_left_scale_ = nullptr;
    reset_call();
    lock_settle();
    if (!card_moe(1)) return false;

    for (int il = lo_; il < hi_; ++il) {
        Layer& L = layers_[(size_t) il];
        if (!L.fixed) return false;
        if (!L.moe) continue;
        if (L.card == -1 && card_route_supported() &&
            kernels::native_mmvq_ids_supported((int) L.gu_type) &&
            kernels::native_mmvq_ids_supported((int) L.u_type) &&
            kernels::native_mmvq_ids_supported((int) L.d_type)) {
            L.card = 1;
        }
        if (L.card != 1) return false;
    }

    const void* h_extra = nullptr;
    void* d_extra = nullptr;
    int extra_words = 0;
    if (!prepare_step_host_only(tokens, 1, &h_extra, &d_extra, &extra_words)) return false;

    tok_ = tokens;
    const size_t r_words = (size_t) streams() * (size_t) n_embd_;
    embed_rows(tokens, pos_, 1, h_r_);
    h_at_[0] = pos_;
    h_at_[1] = turn(pos_);

    std::vector<int> key{picks ? 1 : 0};
    for (int il = lo_; il < hi_; ++il) key.push_back(head_key(il, 1));

    auto it = full_eval_passes_.find(key);
    void* g = it != full_eval_passes_.end() ? it->second : nullptr;
    if (!g) {
        const int at_words = 2 * (int) (sizeof(long long) / 4);
        auto work = [&] {
            struct Whole {
                bool& on;
                bool pdl;
                ~Whole() {
                    on = false;
                    whole_pdl_scope() = pdl;
                }
            } whole_rec{whole_rec_, whole_pdl_scope()};
            whole_rec_ = true;
            whole_pdl_scope() = whole_pdl();
            if (h_extra && d_extra && extra_words > 0) {
                copy3(h_r_, r_, (int) r_words, h_at_, at_, at_words, h_extra, d_extra, extra_words, st_);
            } else {
                copy2(h_r_, r_, (int) r_words, h_at_, at_, at_words, st_);
            }
            for (int il = lo_; il < hi_; il = next_layer(il)) {
                Layer& L = layers_[(size_t) il];
                layer_head(L, il, 1);
                if (!L.moe) continue;
                moe_shared(L, il, 1);
                moe_card(L, il, 1);
                layer_tail(L, il, 1);
            }
            output_rows(0, 1, xn_);
            if (picks && try_bitplane_picks(xn_, 1, d_picks_)) {
                ck(cudaMemcpyAsync(h_picks_, d_picks_, sizeof(Likeliest), cudaMemcpyDeviceToHost, cs(st_)), "logits");
            } else {
                lin(output_, xn_, logits_, 1);
                finish_logits(logits_, 1);
                if (picks) {
                    likeliest(logits_, n_vocab_, d_picks_, st_);
                    ck(cudaMemcpyAsync(h_picks_, d_picks_, sizeof(Likeliest), cudaMemcpyDeviceToHost, cs(st_)), "logits");
                } else {
                    ck(cudaMemcpyAsync(h_logits_, logits_, (size_t) n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost,
                                       cs(st_)),
                       "logits");
                }
            }
        };
        g = record(work);
        if (g) full_eval_passes_[key] = g;
    }
    if (g) {
        on_graph_launch();
        ck(cudaGraphLaunch((cudaGraphExec_t) g, cs(st_)), "full eval graph");
    }
    picks_ = picks;
    sync_st("eval");
    for (int il = lo_; il < hi_; il = next_layer(il))
        stats_.gpu_experts += layers_[(size_t) il].moe ? n_used_ : 0;
    on_eval_done(pos_, 1);
    pos_ += 1;
    draft_pos_ = pos_;
    stats_.tokens += 1;
    full_graph_synced_ = true;
    return true;
#endif
}

void Engine::eval(const int32_t* tokens, int n, bool want_logits) {
    const bool picks = !next_ && std::exchange(eval_picks_, false) && want_logits && n == 1 && d_picks_;
    OnCard here(device_, split_);
    struct WantsLogits {
        bool& flag;
        bool prev;
        ~WantsLogits() { flag = prev; }
    } wants_logits{eval_wants_logits_, eval_wants_logits_};
    eval_wants_logits_ = want_logits;
    if (n == 1 && want_logits && try_eval_full_graph(tokens, picks)) return;
    full_graph_synced_ = false;
    try {
        if (!pass_ && next_ && split_elastic_) cover_all(pos_ + n);
        run(tokens, n);
    } catch (...) {
        for (Engine* e = next_.get(); e; e = e->next_.get()) e->eval_picks_ = false;
        throw;
    }
    if (next_) {
        hand_on(pos_, n, pass_rows_for(n, /*mtp_window=*/false));
        if (split_elastic_) fold_stage_use_and_rank(want_logits && n == 1 ? 1 : 0);
        next_->eval(tokens, n, want_logits);
        pos_ += n;
        draft_pos_ = pos_;
        stats_.tokens += n;
        return;
    }
    // The model's output: the last token's for the logits, and every token's for the draft block.
    picks_ = picks;
    if (want_logits || draft_) {
        const bool replay = opt_.graphs && n == 1 && want_logits && !opt_.dump && !prompt_scratch_;
        const bool raw_h = draft_ && draft_h_from_residual();
        const int m = draft_ && !raw_h ? n : 1;
        float* h = draft_ && !raw_h ? hn_ + n_embd_ : xn_;
        const auto tail = [&] {
            if (raw_h) {
                const size_t dh = (size_t) draft_h_floats();
                if (n < kStageRows) copy2(r_, hn_ + dh, n * (int) dh, nullptr, nullptr, 0, st_);
                else ck(cudaMemcpyAsync(hn_ + dh, r_, (size_t) n * dh * sizeof(float), cudaMemcpyDeviceToDevice,
                                        cs(st_)),
                        "draft");
                if (!want_logits) return;
            }
            output_rows(n - m, m, h);
            dbg("out_norm", n_layer_, h, n_embd_);
            if (!want_logits) return;
            if (picks && try_bitplane_picks(h + (size_t) (m - 1) * n_embd_, 1, d_picks_)) {
                ck(cudaMemcpyAsync(h_picks_, d_picks_, sizeof(Likeliest), cudaMemcpyDeviceToHost, cs(st_)), "logits");
                return;
            }
            lin(output_, h + (size_t) (m - 1) * n_embd_, logits_, 1);
            finish_logits(logits_, 1);
            if (picks) {   // the lowest id of the largest score, as most_likely() picks it
                likeliest(logits_, n_vocab_, d_picks_, st_);
                ck(cudaMemcpyAsync(h_picks_, d_picks_, sizeof(Likeliest), cudaMemcpyDeviceToHost, cs(st_)), "logits");
                return;
            }
            ck(cudaMemcpyAsync(h_logits_, logits_, (size_t) n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost,
                               cs(st_)),
               "logits");
        };
        if (replay) {
            void*& graph = picks ? tail_picks_ : tail_;
            if (!graph) graph = record(tail);
            if (graph) ck(cudaGraphLaunch((cudaGraphExec_t) graph, cs(st_)), "logits graph");
        } else {
            tail();
        }
        bool folded_use = false;
#if !defined(STRATA_GPU_METAL)
        if (want_logits && n == 1 && async_swap_ && n_swap_ > 0 && !freeze_experts_ && !all_cached() &&
            (card_far_ || bell_counts_) && d_use_) {
            const size_t count = layers_.size() * (size_t) n_expert_;
            h_use_.resize(count);
            ck(cudaMemcpyAsync(h_use_.data(), d_use_, count * sizeof(int32_t), cudaMemcpyDeviceToHost, cs(st_)),
               "expert uses");
            ck(cudaMemsetAsync(d_use_, 0, count * sizeof(int32_t), cs(st_)), "expert uses");
            folded_use = true;
        }
#endif
        if (want_logits) sync_st("eval");
#if !defined(STRATA_GPU_METAL)
        if (folded_use) {
            bell_counts_ = false;
            const size_t count = layers_.size() * (size_t) n_expert_;
            for (size_t i = 0; i < count; ++i) {
                if (!h_use_[i]) continue;
                use_[i] += h_use_[i];
                if (n_swap_ > 0 && i < recent_.size()) recent_[i] += (float) h_use_[i];
            }
        }
#endif
        if (want_logits && n == 1) kick_async_rank(1);
    }
    // behind the logits: the caller has them while the card does this
    if (draft_) draft_rows(tokens, ahead_pos_ == pos_ && tokens[0] == ahead_tok_ ? 1 : 0, n);
    on_eval_done(pos_, n);
    pos_ += n;
    if (!draft_) draft_pos_ = pos_;
    stats_.tokens += n;
}

void Engine::eval_all_logits(const int32_t* tokens, int n,
                             const std::function<void(int off, int count, const float* block)>& on_slice) {
    if (n <= 0) return;
    if (!opt_.all_logits) throw std::logic_error("eval_all_logits requires Options::all_logits");
    if (n > rows_) throw std::logic_error("eval_all_logits takes 1 to max_rows() tokens");
    OnCard here(device_, split_);
    struct WantsLogits {
        bool& flag;
        bool prev;
        ~WantsLogits() { flag = prev; }
    } wants_logits{eval_wants_logits_, eval_wants_logits_};
    eval_wants_logits_ = (n == 1);
    if (!pass_ && next_ && split_elastic_) cover_all(pos_ + n);
    run(tokens, n);
    if (next_) {
        hand_on(pos_, n, pass_rows_for(n, /*mtp_window=*/false));
        if (split_elastic_) fold_stage_use_and_rank(n == 1 ? 1 : 0);
        next_->eval_all_logits(tokens, n, on_slice);
        pos_ += n;
        draft_pos_ = pos_;
        stats_.tokens += n;
        return;
    }
    const bool raw_h = draft_ && draft_h_from_residual();
    if (raw_h) {
        const size_t dh = (size_t) draft_h_floats();
        ck(cudaMemcpyAsync(hn_ + dh, r_, (size_t) n * dh * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)), "draft");
    }
    float* const h = draft_ && !raw_h ? hn_ + n_embd_ : xn_;
    output_rows(0, n, h);
    const int slice_cap = std::max(1, std::min(wlogits_rows_, 32));
    for (int off = 0; off < n; off += slice_cap) {
        const int m = std::min(slice_cap, n - off);
        lin(output_, h + (size_t) off * (size_t) n_embd_, wlogits_, m);
        finish_logits(wlogits_, m);
        ck(cudaMemcpyAsync(h_wlogits_, wlogits_, (size_t) m * (size_t) n_vocab_ * sizeof(float),
                           cudaMemcpyDeviceToHost, cs(st_)),
           "logits");
        sync_st("eval_all_logits");
        if (on_slice) on_slice(off, m, h_wlogits_);
    }
    if (draft_) draft_rows(tokens, ahead_pos_ == pos_ && tokens[0] == ahead_tok_ ? 1 : 0, n);
    on_eval_done(pos_, n);
    pos_ += n;
    if (!draft_) draft_pos_ = pos_;
    stats_.tokens += n;
}

// A layer for n tokens, as run() hands it to the card when nothing is replayed or printed.
void Engine::layer(int il, int n) {
    Layer& L = layers_[(size_t) il];
    layer_head(L, il, n);
    if (!L.moe) return;
    if (batched(L, n)) {
        moe_rows(L, il, n);
    } else {
        ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
        moe_shared(L, il, n);
        if (moe(L, il, n)) moe_add(n);
    }
    layer_tail(L, il, n);
}

// A pack of read()'s calls through layer il, its rows at `rows`: each call's head at its rows of the buffers
// (shift_rows()) with its sequence bound, as step() takes a row a sequence, and then the routed experts and the tail
// of all the rows at once.  Sixteen co-reads of 100 tokens were 17 calls a layer of Qwen3.6, each its own router
// wait and its own copies of the experts it routes to outside the cache: 1.2 s, where a prompt of 1,600 tokens takes
// 0.3.  Leaves the last call's sequence bound and pos_ where that call starts.
void Engine::layer_pack(int il, const Pack& p, float* rows) {
    Layer& L = layers_[(size_t) il];
    for (int c = p.first; c < p.first + p.n; ++c) {
        const Call& call = calls_[(size_t) c];
        const ptrdiff_t by = call.at - p.at;
        if (call.seq != bound_) hold(call.seq);
        r_ = rows;
        tok_ = nullptr;
        pos_ = call.pos - by;
        shift_rows(by);
        tok_ = call.tok;
        layer_head(L, il, call.m);
        tok_ = nullptr;
        shift_rows(-by);
    }
    const Call& last = calls_[(size_t) (p.first + p.n - 1)];
    r_ = rows;
    pos_ = last.pos;
    if (L.moe) {
        tok_ = pack_tok_.data() + p.at;
        if (batched(L, p.m)) {
            moe_rows(L, il, p.m);
        } else {
            ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
            moe_shared(L, il, p.m);
            if (moe(L, il, p.m)) moe_add(p.m);
        }
        layer_tail(L, il, p.m);
    }
    tok_ = last.tok;
}

// A prompt's tokens in the calls eval() would get, max_rows() at a time.  With experts outside the cache, each
// call copies every layer's through the staging buffer, which is most of what reading a prompt takes.  So the
// calls go through a layer one after the other before any goes on to the next, and the second one finds the
// layer's experts where the first one's copy left them (moe_rows()).  A call's tokens meet what they met in a
// call of their own, in the same order, so the result is eval()'s.  But a call under stage_ahead tokens takes
// those experts too, which on its own it would not, and its sums are split as a larger call's.  A read of fewer
// than stage_ahead tokens is the calls themselves: the copy of every layer's experts took a second, where its
// calls copy the experts they route to.
//
// All a call needs kept from one layer to the next is its rows of the residual.  r_ holds two calls' rows.  With
// more calls, a call's rows go to host memory when the card is done with them and come back before the call's
// turn at the next layer, in the half of r_ the call two before it has left: both copies are on a stream of
// their own, beside the card's work on the call between.
//
// A checkpoint inside the read (a mark) is taken a layer at a time: when a layer has run the tokens before it,
// the layer's state is what save_state() would find there, and it is copied before the next call changes it.
bool Engine::read(const int32_t* tokens, int n, const Mark* marks, int n_marks,
                  const std::function<bool(int, int)>* turn, const CoRead* co, int n_co) {
    full_graph_synced_ = false;
    finish_async_loan_return(true);
    struct InReadGuard {
        bool& flag;
        bool prev;
        explicit InReadGuard(bool& f) : flag(f), prev(f) { flag = true; }
        ~InReadGuard() { flag = prev; }
        InReadGuard(const InReadGuard&) = delete;
        InReadGuard& operator=(const InReadGuard&) = delete;
    } in_read_guard(in_read_);
    const int lead = bound_;
    int all = n;   // the rows of the read and its co-reads
    for (int j = 0; j < n_co; ++j) {
        if (co[j].seq < 0 || co[j].seq >= sequences() || co[j].seq == lead || co[j].n < 1 ||
            co[j].n > opt_.max_context)
            throw std::logic_error("read: a co-read is of another sequence, 1 to max_context() tokens");
        for (int i = 0; i < j; ++i)
            if (co[i].seq == co[j].seq) throw std::logic_error("read: two co-reads of one sequence");
        all += co[j].n;
    }
    if (n_co > 0 && !co_reads()) throw std::logic_error("read: co-reads are one card's, where a read is several calls");
    // (a read of no tokens of its own takes co-reads: a request whose prompt the conversation holds but its last token)
    if (n < (n_co > 0 ? 0 : 1) || all > read_rows_)
        throw std::logic_error("read takes 1 to max_read() tokens, co-reads among them");
    lock_idle_.store(false, std::memory_order_relaxed);
    if (all >= kStageRows) take_prompt((n_marks > 0 || n_co > 0 || all > rows_) ? rows_ : all);
    for (const Image& im : images_)
        if (im.at < pos_ + n && im.at + im.n > pos_)
            throw std::logic_error("read takes no rows of a picture: eval() does, a picture a call");
    for (int k = 0; k < n_marks; ++k)
        if (marks[k].at <= (k ? marks[k - 1].at : 0) || marks[k].at >= n)
            throw std::logic_error("read: the marks rise, above 0 and below the tokens read");

    // the calls: up to max_rows() tokens each, and none across a mark; then each co-read's, from its row 0
    calls_.clear();
    for (int at = 0, k = 0; at < n;) {
        const int m = std::min(rows_, (k < n_marks ? marks[k].at : n) - at);
        const bool ends = k < n_marks && at + m == marks[k].at;
        calls_.push_back({at, m, ends ? k : -1, lead, pos_ + at, tokens + at});
        at += m;
        k += ends;
    }
    for (int j = 0, row = n; j < n_co; row += co[j].n, ++j)
        for (int at = 0; at < co[j].n;) {
            const int m = std::min(rows_, co[j].n - at);
            calls_.push_back({row + at, m, -1, co[j].seq, at, co[j].tokens + at});
            at += m;
        }
    const int n_calls = (int) calls_.size();
    // Without co-reads a pack is a call, so the read's sums are split as before.  A call with a mark ends its pack:
    // the layer's state is copied after the pack.
    packs_.clear();
    pack_tok_.clear();
    for (const Call& call : calls_) {
        Pack* p = packs_.empty() ? nullptr : &packs_.back();
        if (n_co > 0 && p && p->m + call.m <= rows_ && calls_[(size_t) (p->first + p->n - 1)].mark < 0) {
            ++p->n;
            p->m += call.m;
        } else {
            packs_.push_back({(int) (&call - calls_.data()), 1, call.at, call.m});
        }
        if (n_co > 0) pack_tok_.insert(pack_tok_.end(), call.tok, call.tok + call.m);
    }
    const int n_packs = (int) packs_.size();
    OnCard here(device_, split_);
    // the co-reads' sequences at the end of them, and the read's own bound again, however the read ends
    struct Rebind {
        Engine& e;
        int lead;
        const CoRead* co;
        int n_co;
        bool done = false;
        void now(bool read) {
            if (std::exchange(done, true)) return;
            for (int j = 0; j < n_co && read; ++j) {
                e.hold(co[j].seq);
                e.pos_ = co[j].n;
                if (!e.draft_) e.draft_pos_ = e.pos_;
            }
            if (n_co > 0) e.hold(lead);
        }
        ~Rebind() {
            try {
                now(false);
            } catch (...) {
            }
        }
    } rebind{*this, lead, co, n_co};
    for (int j = 0; j < n_co; ++j) {   // each co-read's rows, from 0
        hold(co[j].seq);
        if (images_.size()) throw std::logic_error("read: a co-read's sequence holds a picture");
        if (pos_ != 0) throw std::logic_error("read: a co-read's sequence is not at its start (reset it)");
        cover(co[j].n);
    }
    hold(lead);
    if (!pass_ && next_ && split_elastic_) cover_all(pos_ + n);
    else cover(pos_ + n);
    if (n_co == 0) read_begins(tokens, n);
    // On several cards, each reads through its own layers and hands the rows on, and `turn` hears of a card's
    // turns as its share of the model's layers: [lo_, to).
    const std::function<bool(int, int)>* asked = turn;
    std::function<bool(int, int)> share;
    const auto share_to = [&](int to) {
        if (!asked || (lo_ == 0 && to == n_layer_)) return asked;   // all of them
        share = [&, to](int done, int of) { return (*asked)(lo_ * of + done * (to - lo_), n_layer_ * of); };
        return (const std::function<bool(int, int)>*) &share;
    };
    // An architecture whose calls keep rows of their own between layer runs takes them through the runs a group at a
    // time (read_groups()), where the staging buffer can grow for the read.
    const bool groups = carry_rows() > 0 && n_co == 0 && !next_ && !draft_ && stage_wide_ > stage_narrow_;
    // a call's carried rows reach a later card through eval(), which the card before takes such calls through below
    if (pass_ && carry_rows() > 0) throw std::logic_error("read: a later card's carried rows come through eval()");
    // co-reads go through the layers in packs whatever the experts: one by one their calls would wait as long
    if (n_co == 0 &&
        (n_calls == 1 || !mmq_ || all_cached() || all < opt_.stage_ahead || !(reads_by_layer() || groups))) {
        turn = share_to(n_layer_);   // eval() takes the calls through the cards after this one
        // On several cards the next one takes a call on a thread of its own, while this one runs the call after
        // it.  Each card runs the calls as eval() does, in the same order.
        Behind behind;
        // On one card a checkpoint's state goes to pinned memory in the stream, behind its call, and from there to
        // the checkpoint on aside_ while the card reads the next call.  As save_state() it held the card 8 ms a
        // checkpoint of Qwen3.6 (66 MB), most of it the copy into the checkpoint's fresh pageable memory.
        const bool behind_states = !next_ && aside_ && ev_saved_ && h_state_bytes_ >= card_state_bytes();
        uint8_t* stage = h_state_;
        uint8_t* stage_to = nullptr;
        const std::function<void()> state_copy = [&] {
            ck(cudaEventSynchronize((cudaEvent_t) ev_saved_), "read");
            std::memcpy(stage_to, stage, card_state_bytes());
        };
        struct Settle {   // the copy is done before the checkpoint is anyone's, however the read ends
            Aside* a;
            bool on = false;
            void now() {
                if (std::exchange(on, false)) a->finish();
            }
            ~Settle() {
                try {
                    now();
                } catch (...) {
                }
            }
        } settle{aside_.get()};
        for (int c = 0; c < n_calls; ++c) {
            const Call& call = calls_[(size_t) c];
            if (next_) {
                run(tokens + call.at, call.m);
                behind.wait();
                hand_on(pos_, call.m, pass_rows_for(call.m, /*mtp_window=*/false));
                if (split_elastic_) fold_stage_use_and_rank(0);
                behind.go([this, t = tokens + call.at, m = call.m] { next_->eval(t, m, false); });
                pos_ += call.m;
                draft_pos_ = pos_;
                stats_.tokens += call.m;
            } else {
                eval(tokens + call.at, call.m, false);
            }
            if (call.mark >= 0 && marks[call.mark].state && behind_states) {
                settle.now();   // the copy before is done: h_state_ is free
                stage_to = marks[call.mark].state;
                for (int il = 0; il < (int) layers_.size(); ++il)
                    if (runs(il)) save_layer(il, pos_, stage);
                save_last(stage);
                ck(cudaEventRecord((cudaEvent_t) ev_saved_, cs(st_)), "read");
                aside_->start(state_copy);
                settle.on = true;
            } else if (call.mark >= 0 && marks[call.mark].state) {
                behind.wait();
                save_state(marks[call.mark].state);
            }
            if (turn && c + 1 < n_calls && !(*turn)(c + 1, n_calls)) {
                behind.wait();
                settle.now();
                return false;
            }
        }
        behind.wait();
        settle.now();
        return true;
    }
    // STRATA_POLY_STAGE_NEXT: where a call's row tables go to the card by a kernel (kernel_tables_): a copy of them
    // would wait behind the next layer's experts on the card's one upload copy engine
    widen_stage(opt_.stage_ring && opt_.stage_next && kernel_tables_ && !groups && n_packs <= 2);
    turn = share_to(hi_);
    if (pos_ + n > opt_.max_context)
        throw std::runtime_error("the context is full (" + std::to_string(opt_.max_context) + " tokens)");

    if (up_) ck(cudaStreamSynchronize(cs(up_)), "read");
    sync_st("read");
    struct ResetCallGuard {
        Engine& e;
        explicit ResetCallGuard(Engine& eng) : e(eng) { e.reset_call(); }
        ~ResetCallGuard() { e.reset_call(); }
    } reset_call_guard(*this);
    lock_settle();
    settle_swaps();
    if (groups) return read_groups(marks, n_marks, turn, n);
    const size_t e_row = (size_t) n_embd_, r_row = (size_t) streams() * e_row, r_bytes = r_row * sizeof(float);
    const size_t part = (size_t) std::max(streams(), draft_ ? 3 : 1) * rows_ * e_row;   // a call's rows of r_
    float* const r0 = r_;
    const int64_t pos0 = pos_;
    const bool host = n_packs > 2;
    if (host && (!h_res_buf_.ptr || h_res_buf_.rows < all))
        alloc_h_res(all, r_bytes);
    const auto home = [&](int p) { return h_res_buf_.ptr + (size_t) packs_[(size_t) p].at * r_row; };
    const auto half = [&](int p) { return r0 + (size_t) (host ? p % 2 : p) * part; };
    // pack p's rows back into its half of r_, behind whatever the stream has there of the half's last pack
    const auto fetch = [&](int p) {
        ck(cudaMemcpyAsync(half(p), home(p), (size_t) packs_[(size_t) p].m * r_bytes, cudaMemcpyHostToDevice,
                           cs(rs_)),
           "read");
        ck(cudaEventRecord((cudaEvent_t) ev_in_[p % 2], cs(rs_)), "read");
    };
    for (int p = 0; p < n_packs; ++p) {
        const Pack& pk = packs_[(size_t) p];
        float* const rows = host ? home(p) : h_r_;
        for (int c = pk.first; c < pk.first + pk.n; ++c) {
            const Call& call = calls_[(size_t) c];
            float* const at = rows + (size_t) (call.at - pk.at) * r_row;
            if (pass_)
                std::memcpy(at, pass_ + (size_t) (pos0 + call.at - pass_at_) * r_row, (size_t) call.m * r_bytes);
            if (!pass_) {
                if (call.seq != bound_) hold(call.seq);   // its pictures, none for a co-read
                embed_rows(call.tok, call.pos, call.m, at);
            }
        }
        if (host) continue;
        ck(cudaMemcpyAsync(half(p), h_r_, (size_t) pk.m * r_bytes, cudaMemcpyHostToDevice, cs(st_)), "embed");
        sync_st("embed");   // h_r_ is filled again
    }
    if (bound_ != lead) hold(lead);
    if (host) {
        fetch(0);
        fetch(1);
    }
    // a turn for each layer, and one for the model's output, which the draft block keeps a row of
    const int turns = hi_ - lo_ + (draft_ ? 1 : 0);
    // A checkpoint's layers are copied in the stream, behind the call before it and ahead of the next one's turn
    // at the layer, so the card goes on.  They go to pinned memory, at the card's speed, and to their states after
    // the read (stage_marks()).
    const std::vector<uint8_t*> staged = stage_marks(marks, n_marks);
    shared_ahead_ = all >= opt_.stage_ahead;   // (co-reads of fewer tokens: one pack, its own experts)
    // STRATA_POLY_STAGE_NEXT: not where the packs' rows come from pinned memory (host): those copies would wait behind
    // the next layer's experts on the card's one copy engine for uploads (6,000 tokens read 35% slower)
    ring_next_read_ = !host && stage_two_;
    // --stage-next without the ring: every read, also where the packs' rows come from pinned memory (the ring's copies
    // waited behind its next layer's experts there)
    next_read_ = opt_.stage_next && !opt_.stage_ring;
    struct NextOff {
        Engine& e;
        ~NextOff() {
            e.ring_next_read_ = false;
            e.next_read_ = false;
            e.ring_last_call_ = false;
            try {
                e.drop_ring_next();
            } catch (...) {
                e.ring_next_il_ = -1;
                e.next_up_il_ = -1;
                e.drop_next_gather();
            }
        }
    } next_off{*this};
    try {
        for (int k = 0; k < turns; ++k) {
            const int il = lo_ + k;
            // Between two turns the caller may give the read up.  The layers so far have the read's tokens in
            // their state and the others have not: the sequence cannot go on from here, nor from where it was.
            if (turn && k > 0 && !(*turn)(k, turns)) {
                if (host) ck(cudaStreamSynchronize(cs(rs_)), "read");
                if (up_) ck(cudaStreamSynchronize(cs(up_)), "read");
                sync_st("read");
                shared_ahead_ = false;
                rebind.now(false);
                r_ = r0;
                pos_ = pos0;
                return false;
            }
            for (int p = 0; p < n_packs; ++p) {
                const Pack& pk = packs_[(size_t) p];
                if (host) ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_in_[p % 2], 0), "read");
                if (il < n_layer_ && pk.n > 1) {
                    ring_last_call_ = p == n_packs - 1;   // (STRATA_POLY_STAGE_NEXT: the layer's last call)
                    layer_pack(il, pk, half(p));
                    ring_last_call_ = false;
                } else {
                    for (int c = pk.first; c < pk.first + pk.n; ++c) {
                        const Call& call = calls_[(size_t) c];
                        if (call.seq != bound_) hold(call.seq);   // its caches, state and draft rows
                        r_ = half(p) + (size_t) (call.at - pk.at) * r_row;
                        pos_ = call.pos;
                        tok_ = call.tok;
                        if (il < n_layer_) {
                            ring_last_call_ = p == n_packs - 1 && c == pk.first + pk.n - 1;
                            layer(il, call.m);
                            ring_last_call_ = false;
                        } else {
                            if (draft_h_from_residual()) {
                                const size_t dh = (size_t) draft_h_floats();
                                ck(cudaMemcpyAsync(hn_ + dh, r_, (size_t) call.m * dh * sizeof(float),
                                                   cudaMemcpyDeviceToDevice, cs(st_)),
                                   "draft");
                            } else {
                                output_rows(0, call.m, hn_ + n_embd_);
                            }
                            draft_rows(call.tok, ahead_pos_ == pos_ && call.tok[0] == ahead_tok_ ? 1 : 0, call.m);
                            ++read_draft_calls_;
                        }
                    }
                }
                const Call& call = calls_[(size_t) (pk.first + pk.n - 1)];   // (a mark ends its pack)
                if (uint8_t* state = call.mark >= 0 ? marks[call.mark].state : nullptr) {
                    uint8_t* const to = staged[(size_t) call.mark] ? staged[(size_t) call.mark] : state;
                    const int64_t pos = pos_ + call.m;
                    if (il < n_layer_) save_layer(il, pos, to);
                    if (k == turns - 1) {   // what no turn is for: a layer behind the model's, the last output
                        for (int j = n_layer_; j < (int) layers_.size(); ++j) save_layer(j, pos, to);
                        save_last(to);
                    }
                }
                // The card's work on the next pack starts now.  This pack's rows leave beside it, unless this was
                // the last turn, and the half is the next pack's that uses it: the one two on, or the one with
                // this half at the next turn.  After the last turn the next card reads them.
                const bool last = k == turns - 1, out = last && next_;
                if (!host || (last && p + 2 >= n_packs && !out)) continue;
                ck(cudaEventRecord((cudaEvent_t) ev_out_[p % 2], cs(st_)), "read");
                ck(cudaStreamWaitEvent(cs(rs_), (cudaEvent_t) ev_out_[p % 2], 0), "read");
                if (!last || out)
                    ck(cudaMemcpyAsync(home(p), half(p), (size_t) pk.m * r_bytes, cudaMemcpyDeviceToHost,
                                       cs(rs_)),
                       "read");
                if (!last || p + 2 < n_packs) fetch(p + 2 < n_packs ? p + 2 : p % 2);
            }
        }
        if (host) ck(cudaStreamSynchronize(cs(rs_)), "read");
        if (up_) ck(cudaStreamSynchronize(cs(up_)), "read");
        sync_st("read");
        for (int m = 0; m < n_marks; ++m)
            if (staged[(size_t) m]) state_out(staged[(size_t) m], marks[m].state);
        if (next_ && !host) {   // the rows are in r_, a pack's in each half
            float* h = pass_rows(n);
            for (int p = 0; p < n_packs; ++p)
                ck(cudaMemcpyAsync(h + (size_t) packs_[(size_t) p].at * r_row, half(p), packs_[(size_t) p].m * r_bytes,
                                   cudaMemcpyDeviceToHost, cs(st_)),
                   "the next card");
            sync_st("the next card");
        }
    } catch (...) {
        if (host) cudaStreamSynchronize(cs(rs_));
        shared_ahead_ = false;
        try {
            rebind.now(false);
        } catch (...) {
        }
        r_ = r0;
        pos_ = pos0;
        throw;
    }
    shared_ahead_ = false;
    rebind.now(true);   // each co-read's sequence at its end
    for (int j = 0; j < n_co; ++j) stats_.tokens += co[j].n;
    r_ = r0;
    pos_ = pos0;
    if (next_) {
        next_->pass_ = host ? h_res_buf_.ptr : h_pass_;
        next_->pass_at_ = pos0;
        std::vector<Mark> on(marks, marks + n_marks);   // the next card's part of each state is after this one's
        for (Mark& m : on)
            if (m.state) m.state += card_state_bytes();
        if (!next_->read(tokens, n, on.data(), n_marks, asked)) return false;
    }
    if (n_co == 0 && n > 0) on_read_done(pos0, n);
    pos_ = pos0 + n;
    if (!draft_) draft_pos_ = pos_;
    stats_.tokens += n;
    return true;
}

// read()'s calls where a call keeps rows of its own from one layer run to the next (carry_rows()): a group of calls
// at a time through every layer run, in the order next_layer() gives, the group's rows of r_ and its carried rows
// on the card.  A run's experts outside VRAM are copied once a group, where a call at a time through all the runs
// copied them once a call.  Inkling 2 Mini UD-Q3_K_XL on the RTX 4070 Laptop, 1,144 of 3,072 experts in VRAM: a
// 30,954-token read copied 15.2 GB a call that way, 472 GB in all, and the card waited 27 of its 71 s for the bus.
// A group is as many calls as the card has VRAM for, the expert cache's among it (66 MB a call of 1,024 tokens
// there); with room for none, a call at a time in the engine's own buffers.  Each call meets the layer runs in the
// order it would alone, and each run's state takes the group's calls in their order.  A mark's state is copied run
// by run behind the mark's call (save_run()), as read() copies a layer's.
bool Engine::read_groups(const Mark* marks, int n_marks, const std::function<bool(int, int)>* turn, int n) {
    struct InReadGuard {
        bool& flag;
        bool prev;
        explicit InReadGuard(bool& f) : flag(f), prev(f) { flag = true; }
        ~InReadGuard() { flag = prev; }
        InReadGuard(const InReadGuard&) = delete;
        InReadGuard& operator=(const InReadGuard&) = delete;
    } in_read_guard(in_read_);
    const size_t e_row = (size_t) n_embd_, r_row = (size_t) streams() * e_row;
    const size_t per = (size_t) rows_ * (r_row + (size_t) carry_rows() * e_row);   // a call's floats
    const int n_calls = (int) calls_.size();
    float* const r0 = r_;
    const int64_t pos0 = pos_;
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    if (vram_physical_) free_b = sizing_free_bytes(free_b);   // --vram-physical: the card's own free VRAM (NVML)
    if (pool_on_) free_b = vpool_bytes();
    const size_t quarter = pool_on_ ? 0 : (size_t(std::max(reserve_mib_, 0)) << 20) / 4;
    const size_t room = (free_b > quarter ? free_b - quarter : 0) +
                        (exp_ && arena_.mapped > kArenaPiece ? arena_.mapped - kArenaPiece : 0);
    int g = (int) std::min<size_t>((size_t) n_calls, room / (per * sizeof(float)));
    float* base = nullptr;
    const size_t most = (size_t) ((read_rows_ + rows_ - 1) / rows_) * per * sizeof(float);
    for (; g > 1 && !(base = carry_take((size_t) g * per * sizeof(float), most)); g = (g + 1) / 2) {
    }
    g = std::max(g, 1);
    moe_left_ = false;
    moe_left_scale_ = nullptr;
    reset_call();
    int visits = 0;
    for (int il = lo_; il < hi_; il = next_layer(il)) ++visits;
    const int groups = (n_calls + g - 1) / g, steps = groups * visits;
    const std::vector<uint8_t*> staged = stage_marks(marks, n_marks);   // pinned buffers of the marks' states
    shared_ahead_ = n >= opt_.stage_ahead;
    const auto restore = [&] {
        r_ = r0;
        carry_at(nullptr);
        pos_ = pos0;
        shared_ahead_ = false;
        moe_left_ = false;
        moe_left_scale_ = nullptr;
        reset_call();
    };
    try {
        for (int k = 0; k < groups; ++k) {
            const int c0 = k * g, c1 = std::min(n_calls, c0 + g);
            const auto rows_of = [&](int c) { return base ? base + (size_t) (c - c0) * per : r0; };
            for (int c = c0; c < c1; ++c) {
                const Call& call = calls_[(size_t) c];
                embed_rows(call.tok, call.pos, call.m, h_r_);
                ck(cudaMemcpyAsync(rows_of(c), h_r_, (size_t) call.m * r_row * sizeof(float), cudaMemcpyHostToDevice,
                                   cs(st_)),
                   "embed");
                sync_st("embed");   // h_r_ is filled again
            }
            int il = lo_;
            for (int v = 0; v < visits; ++v, il = next_layer(il)) {
                const int step = k * visits + v;
                if (turn && step > 0 && !(*turn)(step, steps)) {
                    if (up_) ck(cudaStreamSynchronize(cs(up_)), "read");
                    sync_st("read");
                    restore();
                    return false;
                }
                for (int c = c0; c < c1; ++c) {
                    const Call& call = calls_[(size_t) c];
                    r_ = rows_of(c);
                    carry_at(base ? r_ + (size_t) rows_ * r_row : nullptr);
                    pos_ = call.pos;
                    tok_ = call.tok;
                    layer(il, call.m);
                    if (uint8_t* state = call.mark >= 0 ? marks[call.mark].state : nullptr)
                        save_run(il, call.pos + call.m, staged[(size_t) call.mark] ? staged[(size_t) call.mark] : state);
                }
            }
            for (int c = c0; c < c1; ++c) {   // what no run is for: a layer behind the model's
                const Call& call = calls_[(size_t) c];
                uint8_t* state = call.mark >= 0 ? marks[call.mark].state : nullptr;
                if (!state) continue;
                uint8_t* to = staged[(size_t) call.mark] ? staged[(size_t) call.mark] : state;
                for (int j = n_layer_; j < (int) layers_.size(); ++j) save_layer(j, call.pos + call.m, to);
                save_last(to);
            }
        }
        if (up_) ck(cudaStreamSynchronize(cs(up_)), "read");
        sync_st("read");
        for (int m = 0; m < n_marks; ++m)
            if (staged[(size_t) m]) state_out(staged[(size_t) m], marks[m].state);
    } catch (...) {
        restore();
        throw;
    }
    restore();
    if (n > 0) on_read_done(pos0, n);
    pos_ = pos0 + n;
    draft_pos_ = pos_;
    stats_.tokens += n;
    return true;
}

// read_groups()'s rows: `bytes` of VRAM at carry_map_ (addresses for `most`), out of the expert cache where the card
// has not that much free, until end_read() gives it back (carry_give()).  Null where it cannot be mapped.
float* Engine::carry_take(size_t bytes, size_t most) {
    if (!carry_map_.base) vmm_reserve(carry_map_, most);
    if (bytes > carry_map_.reserved) return nullptr;
    if (carry_map_.mapped >= bytes) return (float*) carry_map_.base;
    if (up_) ck(cudaStreamSynchronize(cs(up_)), "a read's rows");
    sync_st("a read's rows");
    const size_t want = up_to(bytes, pool_on_ ? pg_ : grain_) - carry_map_.mapped;
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    if (vram_physical_) free_b = sizing_free_bytes(free_b);   // --vram-physical: the card's own free VRAM (NVML)
    if (pool_on_) free_b = vpool_bytes();
    const size_t quarter = pool_on_ ? 0 : (size_t(std::max(reserve_mib_, 0)) << 20) / 4;
    if (exp_ && free_b < want + quarter) {
        const size_t had = arena_.mapped;
        shrink_cache(want + quarter - free_b);
        held_is_budget();
        carry_cut_ += had - arena_.mapped;
    }
    const size_t prev_carry = carry_map_.mapped;
    carry_lent_ = true;   // carry_give() gives back what was cut even if the map below fails
    try {
        vmm_map(carry_map_, bytes, SIZE_MAX, "a read's rows");
    } catch (const std::runtime_error&) {
        carry_give();
        return nullptr;
    }
    if ((!pool_on_ || !pool_claimed_) && carry_map_.mapped > prev_carry)
        dxgi_reclaim_.note_alloc(carry_map_.mapped - prev_carry);
    return (float*) carry_map_.base;
}

void Engine::carry_give() {
    finish_async_loan_return(true);
    if (!carry_lent_ && carry_cut_ == 0) return;
    if (carry_lent_) {
        if (up_) ck(cudaStreamSynchronize(cs(up_)), "a read's rows");
        sync_st("a read's rows");
        vmm_unmap(carry_map_, 0);
        carry_lent_ = false;
    }
    if (exp_ && carry_cut_ > 0) {
        const size_t grow = std::min(carry_cut_, reclaimable_cache_headroom());
        if (grow > 0) {
            const size_t before_grow = arena_.mapped;
            grow_cache(grow, true);
            if ((!pool_on_ || !pool_claimed_) && arena_.mapped > before_grow) dxgi_reclaim_.note_alloc(arena_.mapped - before_grow);
        } else held_is_budget();
    }
    carry_cut_ = 0;
}

// The tokens of a window of t that leave the recurrent state as it is after them: each but the last when there
// is a place for each, else as many as there are places, the first token among them and the others spread over
// the window.
unsigned Engine::snap_tokens(int t) const {
    const int most = t - 1;
    if (most <= snap_places_) return (1u << most) - 1u;
    unsigned bits = 0;
    for (int i = 0; i < snap_places_; ++i) bits |= 1u << (i * most / snap_places_);
    return bits;
}

// The recurrent layers are the only ones a wrong guess would spoil: every other layer's row of a position is
// written again when the position gets its real token.  So they leave the state as it was after tokens of the
// window (snap_, snap_tokens()), and keep() puts back the one after the last token that was right.
void Engine::window(const int32_t* tokens, int t) {
    full_graph_synced_ = false;
    const bool picks = !next_ && std::exchange(eval_picks_, false) && d_picks_;
    const bool want_fuse = !next_ && std::exchange(fuse_draft_, false);
    fused_draft_ready_ = false;
    if (t < 1 || t > opt_.window) {
        for (Engine* e = next_.get(); e; e = e->next_.get()) e->eval_picks_ = false;
        throw std::logic_error("a window takes 1 to max_window() tokens");
    }
    OnCard here(device_, split_);
    end_read();
    // the two ways are a choice only with experts on the CPU; a call that records launches says nothing of them
    const bool timed = t > 1 && !card_routes() && !bell_on(t);
    const bool recorded = std::exchange(recorded_, false);
    // Under a freeze the way is the measured times', not the request's: a frozen answer's sums are the ones its
    // first token's way gives, whichever way that was.
    //
    // With the next layer's experts uploaded ahead (vram_ahead()) the tokens go together: halves overlap the CPU's
    // experts with the card's layer, and there is little of the CPU's left to overlap, while each half reads the
    // layer's weights again and guesses ahead for fewer tokens.  At 6 GB the tokens together wrote 181 tokens/s
    // where the timed choice wrote 172 (12 GB: 275 and 252), four runs each.
    //
    // The halves go through the layers one after the other in order, each at its own rows of r_ (run()), so not
    // where the layers keep rows of their own or do not run in order (reads_by_layer()): Inkling 2's looped core
    // ran once a token in halves, and its answers lost words.
    if (timed && !freeze_experts_) halves_ = ahead_slots_ == 0 && reads_by_layer() && pick_way(t);
    const Clock::time_point t0 = Clock::now();
    windowed_ = true;
    snap_bits_ = snap_tokens(t);
    snap_at_ = snap_;
    if (want_fuse && block_guess_)
        cover(std::min<int64_t>(opt_.max_context, pos_ + t + draft_block_cap()));
    try {
        if (!pass_ && next_ && split_elastic_) cover_all(pos_ + t);
        run(tokens, t);
    } catch (...) {
        for (Engine* e = next_.get(); e; e = e->next_.get()) e->eval_picks_ = false;
        windowed_ = false;
        snap_bits_ = 0;
        recorded_ = recorded_ || recorded;
        throw;
    }
    windowed_ = false;
    snap_bits_ = 0;
    std::copy(tokens, tokens + t, win_tok_);
    if (next_) {   // a card's way is timed by its own layers
        hand_on(pos_, t, pass_rows_for(t, /*mtp_window=*/true));
        if (split_elastic_) fold_stage_use_and_rank(t);
        if (timed && !recorded_ && !freeze_experts_) took_way(t, ms_since(t0));
        recorded_ = recorded_ || recorded;
        win_ = t;
        next_->window(tokens, t);
        return;
    }
    on_trunk_done(pos_, t);
    picks_ = picks;
    const bool raw_h = draft_ && draft_h_from_residual();
    if (raw_h) {
        const size_t dh = (size_t) draft_h_floats();
        if (t < kStageRows) copy2(r_, hn_ + dh, t * (int) dh, nullptr, nullptr, 0, st_);
        else ck(cudaMemcpyAsync(hn_ + dh, r_, (size_t) t * dh * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
                "draft");
    }
    float* h = draft_ && !raw_h ? hn_ + n_embd_ : xn_;
    output_rows(0, t, h);
    if (picks && try_bitplane_picks(h, t, d_picks_)) {
        ck(cudaMemcpyAsync(h_picks_, d_picks_, (size_t) t * sizeof(Likeliest), cudaMemcpyDeviceToHost, cs(st_)),
           "logits");
        if (want_fuse) fused_draft_ready_ = fuse_draft_after_window(tokens, t);
    } else {
        lin(output_, h, wlogits_, t);
        finish_logits(wlogits_, t);
        if (picks) {
            likeliest_rows(wlogits_, n_vocab_, t, d_picks_, st_);
            ck(cudaMemcpyAsync(h_picks_, d_picks_, (size_t) t * sizeof(Likeliest), cudaMemcpyDeviceToHost, cs(st_)),
               "logits");
            if (want_fuse) fused_draft_ready_ = fuse_draft_after_window(tokens, t);
        } else {
            ck(cudaMemcpyAsync(h_wlogits_, wlogits_, (size_t) t * n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
               "logits");
        }
    }
    bool folded_use = false;
#if !defined(STRATA_GPU_METAL)
    if (async_swap_ && n_swap_ > 0 && !freeze_experts_ && !all_cached() && (card_far_ || bell_counts_) && d_use_) {
        const size_t count = layers_.size() * (size_t) n_expert_;
        h_use_.resize(count);
        ck(cudaMemcpyAsync(h_use_.data(), d_use_, count * sizeof(int32_t), cudaMemcpyDeviceToHost, cs(st_)),
           "expert uses");
        ck(cudaMemsetAsync(d_use_, 0, count * sizeof(int32_t), cs(st_)), "expert uses");
        folded_use = true;
    }
#endif
    sync_st("window");
#if !defined(STRATA_GPU_METAL)
    if (folded_use) {
        bell_counts_ = false;
        const size_t count = layers_.size() * (size_t) n_expert_;
        for (size_t i = 0; i < count; ++i) {
            if (!h_use_[i]) continue;
            use_[i] += h_use_[i];
            if (n_swap_ > 0 && i < recent_.size()) recent_[i] += (float) h_use_[i];
        }
    }
#endif
    kick_async_rank(t);
    if (timed && !recorded_ && !freeze_experts_) took_way(t, ms_since(t0));
    recorded_ = recorded_ || recorded;
    win_ = t;
}

// How a window of t tokens goes through the layers: in halves, or its tokens together.  Each way is timed a few
// times, then the one that took less is taken.  The other still gets a window now and then: what each takes
// moves with the experts the cache holds and with what else the machine is doing.
bool Engine::pick_way(int t) {
    const Way& whole = way_[0][t];
    const Way& split = way_[1][t];
    if (split.n < kWayFirst || whole.n < kWayFirst) return split.n < whole.n;   // in turn, the whole way first
    const bool halves = split.ms < whole.ms;
    if (++way_calls_[t] < std::min(kWayAgain << way_backoff_[t], kWayAgainMost)) return halves;
    way_calls_[t] = 0;
    if ((kWayAgain << way_backoff_[t]) < kWayAgainMost) ++way_backoff_[t];
    return !halves;
}

void Engine::took_way(int t, double ms) {
    Way& w = way_[halves_ ? 1 : 0][t];
    const Way& other = way_[halves_ ? 0 : 1][t];
    const bool behind = other.n >= kWayFirst && w.ms > other.ms;
    w.ms = w.n < kWayFirst ? (w.ms * w.n + ms) / (w.n + 1) : w.ms + (behind ? kWayBehind : kWayWeight) * (ms - w.ms);
    ++w.n;
    if (behind && w.ms < other.ms) way_calls_[t] = way_backoff_[t] = 0;   // the other way is behind now
}

void Engine::keep(int n) {
    full_graph_synced_ = false;
    if (n < 1 || n > win_) throw std::logic_error("keep takes 1 to the window's tokens");
    OnCard here(device_, split_);
    // The next card reads the window's rows again for the tokens it puts through its layers again: a right token's
    // row is the same, whatever came after it.
    if (n < win_) {
        // The state after the last right token, when that token left it.  Else the one of the last token before
        // it that did, and the right tokens after that one go through the layers again: they come out as they
        // did, and the state with them.
        const unsigned left = snap_tokens(win_) & ((1u << n) - 1u);   // the right tokens that left their state
        const int from = (int) std::bit_width(left);                  // the tokens the state at hand is after
        ck(cudaMemcpyAsync(state_, snap_ + size_t(std::popcount(left) - 1) * rec_n_, rec_n_ * sizeof(float),
                           cudaMemcpyDeviceToDevice, cs(st_)),
           "keep");
        on_keep_truncate(pos_ + from, n, win_);
        if (from < n) {
            pos_ += from;
            on_keep_replay(true);
            try {
                run(win_tok_ + from, n - from);
            } catch (...) {
                on_keep_replay(false);
                pos_ -= from;
                throw;
            }
            on_keep_replay(false);
            pos_ -= from;
        }
    }
    if (draft_) draft_rows(win_tok_, ahead_pos_ == pos_ && win_tok_[0] == ahead_tok_ ? 1 : 0, n);
    on_keep(pos_, n);
    on_after_keep(pos_ + n);
    if (next_) next_->keep(n);
    pos_ += n;
    if (!draft_) draft_pos_ = pos_;
    stats_.tokens += n;
    win_ = 0;
}

int Engine::max_burst_window() const {
    if (next_ || split_ || opt_.dump || !h_wlogits_ || wlogits_rows_ < 1 || !can_burst_window())
        return opt_.window;
    if (rec_n_ > 0 && (!snap_ || snap_places_ < 1)) return opt_.window;
    // Keep partial-VRAM cards below kStageRows (16) so burst verify never triggers moe_rows() staging or cache eviction.
    if (!all_cached()) return std::max(opt_.window, std::min(15, rows_));
    return std::max(opt_.window, std::min(64, rows_));
}

void Engine::burst_window(const int32_t* tokens, int t, bool picks,
                          const std::function<bool(int off, int count)>& on_slice) {
    full_graph_synced_ = false;
    clear_fused_draft();
    const int cap = max_burst_window();
    if (t < 1 || t > cap) throw std::logic_error("burst_window: t out of range");
    if (next_ || split_) throw std::logic_error("burst_window: single-card only");
    OnCard here(device_, split_);
    if (t < kStageRows) end_read();

    burst_tok_.assign(tokens, tokens + t);
    burst_n_ = t;
    if (rec_n_ > 0) {
        ck(cudaMemcpyAsync(snap_, state_, rec_n_ * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)), "burst snap");
    }
    const size_t eb = extra_bytes();
    if (eb > 0) {
        burst_extra_.resize(eb);
        save_extra_only(burst_extra_.data());
    } else {
        burst_extra_.clear();
    }

    run(tokens, t);

    const bool raw_h = draft_ && draft_h_from_residual();
    if (raw_h) {
        const size_t dh = (size_t) draft_h_floats();
        ck(cudaMemcpyAsync(hn_ + dh, r_, (size_t) t * dh * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)), "draft");
    }
    float* const h = draft_ && !raw_h ? hn_ + n_embd_ : xn_;
    output_rows(0, t, h);

    const int slice_cap = std::max(1, std::min({wlogits_rows_, opt_.window, 8}));
    const bool use_picks = picks && d_picks_ != nullptr;
    for (int off = 0; off < t; off += slice_cap) {
        const int m = std::min(slice_cap, t - off);
        if (use_picks && try_bitplane_picks(h + (size_t) off * (size_t) n_embd_, m, d_picks_)) {
            ck(cudaMemcpyAsync(h_picks_, d_picks_, (size_t) m * sizeof(Likeliest), cudaMemcpyDeviceToHost, cs(st_)),
               "burst logits");
        } else {
            lin(output_, h + (size_t) off * (size_t) n_embd_, wlogits_, m);
            finish_logits(wlogits_, m);
            if (use_picks) {
                likeliest_rows(wlogits_, n_vocab_, m, d_picks_, st_);
                ck(cudaMemcpyAsync(h_picks_, d_picks_, (size_t) m * sizeof(Likeliest), cudaMemcpyDeviceToHost, cs(st_)),
                   "burst logits");
            } else {
                ck(cudaMemcpyAsync(h_wlogits_, wlogits_, (size_t) m * (size_t) n_vocab_ * sizeof(float),
                                   cudaMemcpyDeviceToHost, cs(st_)),
                   "burst logits");
            }
        }
        picks_ = use_picks;
        sync_st("burst slice");
        if (on_slice && !on_slice(off, m)) break;
    }
}

void Engine::burst_keep(int n) {
    full_graph_synced_ = false;
    if (n < 1 || n > burst_n_) throw std::logic_error("burst_keep: n out of range");
    OnCard here(device_, split_);
    if (n < burst_n_) {
        if (rec_n_ > 0) {
            ck(cudaMemcpyAsync(state_, snap_, rec_n_ * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
               "burst restore");
        }
        if (!burst_extra_.empty()) restore_extra_only(burst_extra_.data(), pos_);
        on_burst_rollback();
        run(burst_tok_.data(), n);
        if (draft_) {
            const bool raw_h = draft_h_from_residual();
            if (raw_h) {
                const size_t dh = (size_t) draft_h_floats();
                ck(cudaMemcpyAsync(hn_ + dh, r_, (size_t) n * dh * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
                   "draft");
            } else {
                output_rows(0, n, hn_ + n_embd_);
            }
        }
    }
    if (draft_) draft_rows(burst_tok_.data(), ahead_pos_ == pos_ && burst_tok_[0] == ahead_tok_ ? 1 : 0, n);
    on_eval_done(pos_, n);
    if (prompt_scratch_) end_read();
    pos_ += n;
    stats_.tokens += n;
    burst_n_ = 0;
}

// The draft block's input for n tokens: each token's embedding and the model's output for the token before it
// (h, a row a token), each normed, the two side by side through the block's projection.  Returns the block's
// residual, and leaves its normed attention input in xn_ and xq_.  r_ is free between the model's calls, and the
// block works in it: n rows of the two halves, then the residual.
//
// h_r_ is written once the card has read the last copy out of it (ev_hr_): read()'s draft turn calls this for one
// call after another without waiting for the card in between.
float* Engine::draft_input(const int32_t* tokens, int64_t row, const float* h, int n) {
    const size_t e = (size_t) n_embd_, rows = (size_t) n;
    // read()'s draft turn calls this for one call after another without waiting for the card: the copy of the call
    // before may still be reading h_r_, so the host waits for it before writing the next call's rows
    if (!ev_hr_) {
        cudaEvent_t ev = nullptr;
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
        ev_hr_ = ev;
    } else {
        ck(cudaEventSynchronize((cudaEvent_t) ev_hr_), "embed");
    }
    // a call's rows on the CPU threads, as embed_rows() makes them: on this thread a prompt's call of 2,048 held the
    // card up between its draft turns
    const auto one = [&](int t) { input(tokens[t], row + t, h_r_ + (size_t) t * e); };
    if (n >= 64 && workers_) {
        for (int t = 0; t < n; ++t)
            if ((tokens[t] < 0 || tokens[t] >= n_vocab_) && !image_at(row + t))
                throw std::runtime_error("a token id is outside the vocabulary");
        workers_->run(n, one);
    } else {
        for (int t = 0; t < n; ++t) one(t);
    }
    if (n < kStageRows) copy2(h_r_, cur_, n * n_embd_, nullptr, nullptr, 0, st_);
    else ck(cudaMemcpyAsync(cur_, h_r_, rows * e * sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "embed");
    ck(cudaEventRecord((cudaEvent_t) ev_hr_, cs(st_)), "embed");
    rms_norm(cur_, fp(d_enorm_), r_, n_embd_, n, rms_eps_, st_, 2 * n_embd_);
    rms_norm(h, fp(d_hnorm_), r_ + e, n_embd_, n, rms_eps_, st_, 2 * n_embd_);
    float* x = r_ + 2 * rows * e;
    lin(d_proj_, r_, x, n);
    rms_norm(x, fp(layers_[(size_t) n_layer_].attn_norm), xn_, n_embd_, n, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
    return x;
}

void Engine::zero_draft_gap(int64_t from, int64_t to) {
    from = std::max<int64_t>(0, from);
    to = std::min<int64_t>(to, opt_.max_context);
    if (!draft_ || to <= from) return;
    cover(to);
    for (const Buf& b : bufs_) {
        if (!b.draft || !b.p) continue;
        if (b.per > 0) {
            const size_t first_slot = (size_t) (from / b.per);
            const size_t end_slot = (size_t) ((to + b.per - 1) / b.per);
            if (end_slot <= first_slot) continue;
            const size_t off = first_slot * b.bytes;
            const size_t len = (end_slot - first_slot) * b.bytes;
            zero_vram((uint8_t*) b.p + off, len);
        } else if (b.bytes) {
            zero_vram(b.p, b.bytes);
        }
    }
    on_zero_draft_gap(from, to);
}

void Engine::heal_draft_gap() {
    if (!draft_ || draft_pos_ >= pos_) return;
    zero_draft_gap(draft_pos_, pos_);
    if (hn_) zero_vram(hn_, (size_t) draft_h_floats() * sizeof(float));
    draft_pos_ = pos_;
    ahead_pos_ = -1;
}

// The rows the draft block's attention keeps for tokens [first, n) of a call that has run: token i is at pos() + i,
// and hn_'s row i is the model's output for the token before it.  A row is all a later guess reads of a token, so
// the rest of the block is not computed for it.  Then the call's last output is the one the next token pairs with.
void Engine::draft_rows(const int32_t* tokens, int first, int n) {
    const size_t e = (size_t) n_embd_;
    if (draft_pos_ < pos_) {
        zero_draft_gap(draft_pos_, pos_ + n);
    } else if (block_layer_ && first < n) {
        draft_input(tokens + first, pos_ + first, hn_ + (size_t) first * e, n - first);
        block_rows(pos_ + first, n - first);
    }
    copy2(hn_ + (size_t) n * e, hn_, n_embd_, nullptr, nullptr, 0, st_);
    draft_pos_ = pos_ + n;
    ahead_pos_ = -1;
}

// One token through the draft block, at pos() + i.  The first token's row is then what draft_rows() would leave
// for it, and eval() and keep() skip it; the rows of the guesses after it are written again when the positions get
// their real tokens.
void Engine::draft_step(int32_t token, int i) {
    Layer& L = layers_[(size_t) n_layer_];
    float* own = hn_ + n_embd_;   // the block's output, which stands in for the model's from the second guess on
    float* x = draft_input(&token, pos_ + i, i == 0 ? hn_ : own, 1);
    block_attend(pos_ + i, 1);
    axpy(ao_, 1.f, x, n_embd_, true, st_);
    rms_norm(x, fp(L.ffn_norm), xn_, n_embd_, 1, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_, 1, st_);
    moe_router(L, 1);
    ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
    moe_shared(L, n_layer_, 1);
    tok_ = nullptr;   // a guess's row has no token of the sequence
    if (moe(L, n_layer_, 1)) moe_add(1);
    axpy(fo_, 1.f, x, n_embd_, true, st_);
    rms_norm(x, fp(d_head_), own, n_embd_, 1, rms_eps_, st_);
    Dev head = output_;   // the matrix's first rows are the common tokens'
    head.n_out = draft_rows();
    lin(head, own, logits_, 1);
    finish_logits(logits_, 1);
}

// The model's own guesses at what follows `token`, a block at once (block_mask()): the token at pos() and masks
// after it to the window's end, through every layer together and seeing each other, and each mask's own row of
// the output picks the token at its place.  The block changes no recurrent state; the rows it leaves in the
// attention caches are the window's places, which the window writes again.
void Engine::guess_block(int32_t token) {
    const int n = (int) std::min<int64_t>(opt_.window, opt_.max_context - pos_);
    block_n_ = 0;
    if (n < 2) return;
    int32_t tokens[8];
    tokens[0] = token;
    std::fill(tokens + 1, tokens + n, (int32_t) block_mask());
    block_pass_ = true;
    try {
        run(tokens, n);
    } catch (...) {
        block_pass_ = false;
        throw;
    }
    block_pass_ = false;
    Dev head = output_;   // the matrix's first rows are the common tokens'
    head.n_out = draft_rows();
    output_rows(1, n - 1, xn_);
    lin(head, xn_, wlogits_, n - 1);
    finish_logits(wlogits_, n - 1);
    for (int r = 0; r < n - 1; ++r) likeliest(wlogits_ + (size_t) r * head.n_out, head.n_out, h_block_ + r, st_);
    sync_st("draft");
    block_n_ = n - 1;
}

int32_t Engine::draft(int32_t token, int i, float* prob) {
    full_graph_synced_ = false;
    if (next_) return next_->draft(token, i, prob);   // the last card has the draft block
    OnCard here(device_, split_);
    if (!draft_ && !block_guess_) throw std::logic_error("draft: this model has no block that guesses ahead");
    if (token < 0 || token >= n_vocab_) throw std::runtime_error("a token id is outside the vocabulary");
    if (i < 0 || pos_ + i >= opt_.max_context) throw std::logic_error("draft: the position is outside the context");
    if (block_guess_) {
        if (i == 0) guess_block(token);
        *prob = i < block_n_ ? h_block_[i].prob : 0.f;
        return i < block_n_ ? h_block_[i].token : 0;
    }
    cover(pos_ + i + 1);
    sync_st("draft");
    draft_step(token, i);
    // The guess and its probability are found on the card.  On the host a vocabulary's softmax takes up to 2 ms
    // where the block is unsure, four times what the block takes.  An architecture may pick it its own way.
    if (!pick_guess(h_guess_)) likeliest(logits_, draft_rows(), h_guess_, st_);
    sync_st("draft");
    on_draft_picked(i);
    if (i == 0) {
        ahead_pos_ = pos_;
        ahead_tok_ = token;
    }
    *prob = h_guess_->prob;
    return h_guess_->token;
}

int most_likely(const float* logits, int n) {
    const float* at = std::find(logits, logits + n, largest(logits, n));
    return at == logits + n ? 0 : (int) (at - logits);
}

}  // namespace strata::poly
