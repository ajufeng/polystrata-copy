// src/poly/cli_options.cpp - strata-poly command-line option parsing, validation,
// usage text, control-vector loading, and post-load startup summary/config finalization.
#include "cli_options.hpp"
#include "auto_profile.hpp"
#include "basinkv.hpp"
#include "batch_df2_buckets.hpp"
#include "canon_wkey.hpp"
#include "cuda_hw_topo.hpp"
#include "dflash2_poly.hpp"
#include "host_ram_reclaim_policy.hpp"
#include "mmq_nvfp4_ada.hpp"
#include "model_probe.hpp"
#include "poly_env.hpp"
#include "poly_memory_defaults.hpp"
#include "prefill_nvfp4_gemm.hpp"
#include "prefill_slice.hpp"
#include "qwen4_hk_prefill.hpp"
#include "solo_tree16_leviathan.hpp"
#include "ttrace.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/poly/cpu_topology.hpp"
#if defined(STRATA_GPU_METAL)
#include "../../metal/src/poly/hw_topo.hpp"
#elif !defined(STRATA_GPU_SYCL) && !defined(STRATA_NO_GPU)
#include <cuda_runtime.h>
#if defined(STRATA_USE_HIP)
#include "device_pick.hpp"
#endif
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sys/prctl.h>
#endif
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#ifdef far
#undef far   // Windows SDK macro; `far` is a local variable in log_loaded_summary()
#endif

namespace strata::poly::cli {

namespace {

constexpr int kDefaultBlockCache = 4096;   // --kv-block-cache without a size: blocks a layer
constexpr int kDefaultStageAbove = 1024;   // --kv-block-cache: cut the cache when a prompt ends at this many tokens or more
constexpr int kBlockRing = 4096;           // the block cache's own ring, rows

bool env_flag_truthy(const char* name) {
    return strata::poly::env::env_tri(name) == 1;
}

}  // namespace

bool parse_batch_mtp_mode(const std::string& raw, BatchMtpMode& out) {
    std::string s = raw;
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    if (s == "on" || s == "1" || s == "true") {
        out = BatchMtpMode::kOn;
        return true;
    }
    if (s == "off" || s == "0" || s == "false") {
        out = BatchMtpMode::kOff;
        return true;
    }
    if (s == "auto") {
        out = BatchMtpMode::kAuto;
        return true;
    }
    return false;
}

bool parse_snap_dtype(const std::string& raw, SnapDtype& out) {
    std::string s = raw;
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    if (s == "f32" || s == "fp32") {
        out = SnapDtype::kF32;
        return true;
    }
    if (s == "fp16" || s == "f16") {
        out = SnapDtype::kFP16;
        return true;
    }
    if (s == "bf16") {
        out = SnapDtype::kBF16;
        return true;
    }
    return false;
}

bool parse_checkpoint_dtype(const std::string& raw, CheckpointDtype& out) {
    std::string s = raw;
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    if (s == "f32" || s == "fp32") {
        out = CheckpointDtype::kF32;
        return true;
    }
    if (s == "bf16") {
        out = CheckpointDtype::kBF16;
        return true;
    }
    if (s == "q8_0" || s == "q8") {
        out = CheckpointDtype::kQ8_0;
        return true;
    }
    return false;
}

bool parse_bool_flag(const std::string& raw, bool& out) {
    std::string s = raw;
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    if (s == "1" || s == "true" || s == "on" || s == "yes") {
        out = true;
        return true;
    }
    if (s == "0" || s == "false" || s == "off" || s == "no") {
        out = false;
        return true;
    }
    return false;
}

bool parse_gtrig(const char* s, int32_t& open_id, int32_t& end_id) {
    open_id = -1;
    end_id = -1;
    if (!s || *s == '\0') return false;
    char* end = nullptr;
    const long long a = std::strtoll(s, &end, 10);
    if (end == s || a < 0 || a > INT32_MAX) return false;
    if (*end == '\0') {
        end_id = (int32_t) a;
        return true;
    }
    if (*end == ':') {
        const char* p2 = end + 1;
        char* end2 = nullptr;
        const long long b = std::strtoll(p2, &end2, 10);
        if (end2 == p2 || *end2 != '\0' || b < 0 || b > INT32_MAX) return false;
        open_id = (int32_t) a;
        end_id = (int32_t) b;
        return true;
    }
    return false;
}

bool parse_gtool(const char* s, int32_t& open_id, int32_t& close_id) {
    open_id = -1;
    close_id = -1;
    if (!s || !std::isdigit((unsigned char) *s)) return false;
    errno = 0;
    char* end = nullptr;
    const long long a = std::strtoll(s, &end, 10);
    if (errno == ERANGE || end == s || *end != ':' || a < 0 || a > INT32_MAX) return false;
    const char* p2 = end + 1;
    if (!std::isdigit((unsigned char) *p2)) return false;
    errno = 0;
    char* end2 = nullptr;
    const long long b = std::strtoll(p2, &end2, 10);
    if (errno == ERANGE || end2 == p2 || *end2 != '\0' || b < 0 || b > INT32_MAX) return false;
    if (a == b) return false;
    open_id = (int32_t) a;
    close_id = (int32_t) b;
    return true;
}

bool parse_ids(const char* s, std::vector<int32_t>& out) {
    out.clear();
    while (*s == ' ') ++s;
    while (*s != '\0') {
        char* end = nullptr;
        const long long v = std::strtoll(s, &end, 10);
        if (end == s || v < 0 || v > INT32_MAX) return false;
        out.push_back((int32_t) v);
        s = end;
        while (*s == ' ') ++s;
        if (*s == ',') ++s;
        else if (*s != '\0') return false;
    }
    return !out.empty();
}

void usage() {
#if defined(STRATA_GPU_METAL)
    std::fprintf(stderr, "Metal defaults: optimized expert overlap and compact MMQ (disable: --no-metal-optimize), "
                         "--metal-memory legacy|balanced (default balanced)\n");
#endif
    std::fprintf(stderr,
                 "usage: strata-poly --model FILE.gguf (--serve | --tokens ID,ID,... [--max-new N])\n"
                 "       strata-poly --probe-model FILE.gguf [--json] [--shard PATH] [--ple-gguf PATH]\n"
                 "  --probe-model PATH     header-only read-only GGUF inspection before GPU init (add --json for\n"
                 "                         versioned single-object JSON output on stdout)\n"
                 "  --auto-profile NAME    opt-in safe runtime defaults profile (supported: linger; explicit CLI\n"
                 "                         flags always take precedence; omitted = unchanged legacy defaults)\n"
                 "  --shard PATH           further GGUF file of the model, repeatable: a renamed or\n"
                 "                         metadata-stripped split the loader cannot derive from the\n"
                 "                         split metadata (each named file is opened as a shard)\n"
                 "  --max-context N        tokens the attention caches hold (default 8192)\n"
                 "  --threads N            CPU threads for the experts that are not in VRAM (default: 70%% of the usable\n"
                 "                         CPUs; all of them in a container with a CPU quota)\n"
                 "  --vram-reserve-mib N   VRAM left free beside the expert cache, 256 at least (default: a\n"
                 "                         thirty-second of the card, 256 to 768, or a sixteenth, 512 to 1024,\n"
                 "                         when the PC's free RAM is within 4 GiB of the model's files, and then\n"
                 "                         kept whole; else half of it after the first request)\n"
                 "  --max-vram-mib N       opt-in per-model VRAM ceiling in MiB (0 disables; also\n"
                 "                         STRATA_MAX_VRAM_MIB; CLI overrides env)\n"
                 "  --vram-pool            claim the card's VRAM once at load (what is free but for the reserve above,\n"
                 "                         which is then the margin left outside), keep it for the whole run and move\n"
                 "                         it between the expert cache and the attention caches as the context grows\n"
                 "                         and shrinks, in 2 MiB pieces; nothing is given back to the card (needs VMM)\n"
                 "  --vram-physical        opt-in: size the expert cache (and --vram-pool) and the runtime pressure\n"
                 "                         guard from the card's physical free VRAM (NVML on Windows NVIDIA) rather\n"
                 "                         than the Windows DXGI budget, which keeps about 1 GB of an 8 GB card unused\n"
                 "                         (also STRATA_VRAM_PHYSICAL=1; --vram-pool-physical is the same); only for a\n"
                 "                         GPU that drives no display (default off)\n"
                 "  --disable-wddm-cliff-cap opt-in (Windows CUDA): do not learn or apply the persistent WDDM VRAM cliff cap;\n"
                 "                         live DXGI/CUDA budget checks and allocation rollback stay enabled; see\n"
                 "                         docs/DETAILS.md: Disabling the learned WDDM cliff cap\n"
                 "  --layer-split S        the model's layers across the CUDA devices this process sees, in their\n"
                 "                         order: S is auto (by each card's free VRAM) or the first layer of each\n"
                 "                         later card, as 20 or 20,30 (default: the first card alone)\n"
                 "  --expert-gpu N         Inkling 2: CUDA device N holds the routed experts the first card has no room\n"
                 "                         for, as many as fit, and computes them for an answer's tokens; the CPU\n"
                 "                         takes the rest (default: none)\n"
                 "  --expert-gpu-reserve-mib N  VRAM that device keeps free beside them (default 512)\n"
                 "  --expert-profile FILE  expert use counts: read to choose the cached experts, written back on\n"
                 "                         exit and by --serve after an answer, every 10 s at most\n"
                 "  --no-gpu-experts       keep every routed expert on the CPU\n"
                 "  --any-node             on a PC with several NUMA nodes, let the CPU threads run on any of them\n"
                 "                         (default: on the node whose memory holds most of the experts)\n"
                 "  --pin-workers MODE     Linux: keep each CPU thread on one CPU.  auto: one thread a performance\n"
                 "                         core but the first, then the efficiency cores; or a list such as 2,4,6-9\n"
                 "                         (default off: the system places them; also STRATA_POLY_PIN_WORKERS)\n"
                 "  --window N             the most tokens that go through the model at once while an answer is\n"
                 "                         written: the one that is known and guesses at the ones after it, which\n"
                 "                         count when they turn out right (1 = no guesses; default 8, of which\n"
                 "                         the block guesses 3, and 4 for GLM 5.3 Flash)\n"
                 "  --lookup N             guess what followed an earlier repeat of the last N or more tokens\n"
                 "                         (default 3, 0 = never)\n"
                 "  --partial-window N     Metal, when not every expert fits in memory and --window is not given:\n"
                 "                         a window of N (3 to 8) in place of the automatic 2.  The draft block's\n"
                 "                         guesses start at 2 tokens an answer and widen while they are right; a\n"
                 "                         repeat of the conversation may fill all N.  Costs two more snapshots of\n"
                 "                         the recurrent state (Qwen4 35B: +126 MiB, +63 with --snap-dtype fp16)\n"
                 "                         (default 0 = off)\n"
                 "  --no-draft             do not run the block that guesses ahead\n"
                 "  --draft-model PATH     external draft block (.gguf), Gemma 4 assistant (.gguf), or Qwen4 DFlash2\n"
                 "                         drafter (directory with config.json + model.safetensors, or .safetensors)\n"
                 "  --dflash2 PATH         alias for --draft-model PATH (Qwen4 DFlash2 speculative drafter)\n"
                 "  --dmtp DIR             opt-in Qwen4 DMTP cascade drafter directory (config.json + model.safetensors;\n"
                 "                         co-loads with native MTP; also STRATA_POLY_DMTP_DIR; strictly opt-in)\n"
                 "  --dmtp-weights FMT     DMTP projection weight format: auto (default: nvfp4 on sm_120+, q8 on sm_80/89\n"
                 "                         and HIP), nvfp4, q8, or bf16 (also STRATA_POLY_DMTP_WEIGHTS)\n"
                 "  --dmtp-full-window N   DMTP layer-4 full-attention window cap: auto (default), 0 (uncapped), or N >= 1\n"
                 "                         (also STRATA_POLY_DMTP_FULL_WINDOW)\n"
                 "  --dmtp-conf-cut F      DMTP cumulative confidence cutoff base in [0, 1] (default auto = 0.35 with 0.65x\n"
                 "                         adaptive scale; 0 or off = disabled; also STRATA_POLY_DMTP_CONF_CUT)\n"
                 "  --dflash2-conf-cut F   opt-in DFlash2 cumulative confidence cutoff: off (default), auto, on, or a float\n"
                 "                         in [0, 1] (also STRATA_POLY_DF2_CONF_CUT)\n"
                 "  --draft-vocab N        the block guesses among the vocabulary's first N tokens (default:\n"
                 "                         131072 for Qwen3.6, Ornith and Tiel, all of it for the others; 0 = all)\n"
                 "  --draft-vocab-file PATH  opt-in curated draft vocabulary file of raw int32 token ids (e.g.\n"
                 "                         terminal/data/draft_vocab.bin, 106K EN+CJK; qwen4exp DFlash2/MTP;\n"
                 "                         also STRATA_QWEN4_DRAFT_VOCAB_FILE; target head untouched)\n"
                 "  --draft-head-q4        opt-in 4-bit (Q4_0) draft LM head copy for qwen4exp DFlash2/MTP\n"
                 "                         (CUDA/HIP; also STRATA_QWEN4_DRAFT_HEAD_Q4=1; target head untouched)\n"
                 "  --hc-fp8               opt-in Qwen4 row-scaled FP8 E4M3 Hyper-Connection rows on CUDA SM89+\n"
                 "                         (quantizes eligible HC weights at load before expert cache; also\n"
                 "                         STRATA_POLY_HC_FP8=1; default off)\n"
                 "  --draft-screen         opt-in universal 2-bit shortlist + exact rescoring draft head\n"
                 "                         (CUDA/HIP; DFlash2, DMTP & MTP; also STRATA_POLY_DRAFT_SCREEN=1;\n"
                 "                         full 248K vocab, target head untouched)\n"
                 "  --mtp-window N         MTP draft block window size (1..--window; default: 8 on Qwen4 when --window>=8,\n"
                 "                         else 4; also STRATA_POLY_MTP_WINDOW; 4 = legacy rollback)\n"
                 "  --leviathan            opt-in exact Leviathan lossless rejection sampling for temperature > 0\n"
                 "                         speculative decode (DFlash2, DMTP & MTP; also STRATA_POLY_LEVIATHAN=1)\n"
                 "  --stochastic-mtp       enable stochastic top-16 MTP drafting under --leviathan (implies --leviathan;\n"
                 "                         --no-stochastic-mtp or STRATA_POLY_STOCHASTIC_MTP=0 rolls back to one-hot MTP)\n"
                 "  --draw-temp F          draft draw temperature scale under --leviathan (default 0.4;\n"
                 "                         also STRATA_POLY_DRAW_TEMP; STRATA_POLY_MTP_DRAW_TEMP overrides MTP)\n"
                 "  --batch-mtp-cap N      cap drafted slots per --batch-mtp step (0 = auto row budget; also\n"
                 "                         STRATA_POLY_BATCH_MTP_CAP)\n"
                 "  --no-graphs            launch a token's kernels one by one (default: a layer's are recorded once\n"
                 "                         as a CUDA graph and replayed)\n"
                 "  --kv-whole             give the attention caches VRAM for the whole context at load (default: as\n"
                 "                         the conversation grows, the expert cache having the rest until then)\n"
                 "  --kv-resident N        attention-cache cells kept resident in VRAM, streaming the rest from host\n"
                 "                         RAM (default: 0 = all of them in VRAM; with --kv-whole, fully resident)\n"
                 "  --kv-block-cache [N]   Qwen4 (CUDA/HIP: --kv fp16, q8_0, q4_0, k8v4 or nvfp4; Metal: --kv fp16, q8_0 or nvfp4):\n"
                 "                         keep the attention cache in pinned RAM (file-backed on Metal) behind a VRAM/GPU cache of\n"
                 "                         N 4-cell blocks a layer (a multiple of 32, default 4096; the ring is 4096 rows). A\n"
                 "                         prompt is read with the whole cache in VRAM and the cache is cut when it ends, so decode\n"
                 "                         leaves VRAM to the experts: the same bits as the same --kv format without it\n"
                 "                         (with the default-on fused kernels rolled back; see docs). Not with --kv-resident or --basinkv\n"
                 "  --kv-block-stage-above N  with --kv-block-cache: cut the cache only when a prompt ends at N tokens or more\n"
                 "                         (default 1024; 0 = never stage: the block cache is used from the start)\n"
                 "  --basinkv              opt-in BasinKV sparse KV offload + lookahead prefetch (qwen35moe / clover_moe / qwen4exp /\n"
                 "                         inkling2, CUDA/HIP/Metal; alias: --kv-sparse). Keeps a fixed FP16 hot slab in VRAM and\n"
                 "                         offloads full history to pinned RAM with GPU block summary index\n"
                 "  --basinkv-resident N   BasinKV hot-slab tokens per layer, multiple of 256 >= 256 (default 2048)\n"
                 "  --basinkv-cap N        BasinKV max cold blocks admitted per KV head per step, 1..64 (default 8)\n"
                 "  --basinkv-index M      BasinKV GPU block index: quest (INT8 shrunk-box, default) or sphere (INT4 WHT)\n"
                 "  --basinkv-kv-quant Q   BasinKV host KV storage format: int8 (default) or wht_int4\n"
                 "  --basinkv-hot-quant Q  opt-in BasinKV GPU hot-slab format: fp16 (default) or q8_0 (~47%% less hot VRAM)\n"
                 "  --basinkv-qsa          pick BasinKV's blocks with the model's own QSA indexer instead of the quest /\n"
                 "                         sphere index (qwen4exp; keeps trunk indexers resident; eager decode, no CUDA graph)\n"
                 "  --basinkv-pool-mib X   opt-in, CUDA/Metal: one shared pool of BasinKV cold blocks for all sequences,\n"
                 "                         X MiB, auto, or 0/off (default off: each sequence keeps its own full cold area)\n"
                 "  --basinkv-paged        the same as --basinkv-pool-mib auto\n"
                 "  --basinkv-alpha F      BasinKV Quest shrunk-box radius weight in [0, 1] (default -1 = auto:\n"
                 "                         0.25 for head_dim >= 256, 1.0 below)\n"
                 "  --basinkv-beta F       BasinKV SphereIndex subspace radius weight >= 0 (default 0.10)\n"
                 "  --ple-direct           opt-in: read a qwen4exp PLE n-gram table's rows straight from disk through the\n"
                 "                         Direct n-gram row reader the Flash Next engine uses (unbuffered reads / F_NOCACHE\n"
                 "                         on macOS, a ~100 MB row cache sized by STRATA_PLE_CACHE_ROWS, SSD keep-alive) in\n"
                 "                         place of a host map of its file (also STRATA_PLE_DIRECT=1)\n"
                 "  --ple-mmap             map the qwen4exp PLE table on host (the default, except on SYCL, where\n"
                 "                         --ple-direct is; also STRATA_PLE_DIRECT=0).\n"
                 "                         STRATA_PLE_DIRECT=auto: the direct reader when host RAM is under the\n"
                 "                         table plus 8 GiB, else the map.  A flag overrides the variable\n"
                 "  --ple-gguf PATH        opt-in: take a qwen4exp PLE n-gram table (per_layer_token_embd.weight) from\n"
                 "                         this GGUF instead of the model shards (format and width read from the file)\n"
                 "  --kv fmt               the K and V attention caches' format, opt-in: fp16 (default,\n"
                 "                         unchanged); q8_0 (ggml Q8_0 blocks: half the KV VRAM, slightly\n"
                 "                         different answers; qwen35moe's, kolibri1's, Flint's and Inkling 2's,\n"
                 "                         which takes it on CUDA and HIP, not Metal); q4_0 (ggml Q4_0\n"
                 "                         blocks: 4-bit KV cache, 47%% smaller Host/PCIe footprint with --kv-resident);\n"
                 "                         k8v4 (Qwen4: asymmetric K=Q8_0, V=Q4_0, 832 B/cell host/card; whole-cache works on\n"
                 "                         CUDA, HIP and Metal; --kv-block-cache / --kv-resident with k8v4 is CUDA/HIP only;\n"
                 "                         --kv-block-cache on Metal supports nvfp4, q8_0 or fp16 only);\n"
                 "                         nvfp4 (alias fp4, Qwen4 on CUDA SM80+ and Apple Silicon Metal: native unrotated\n"
                 "                         E2M1 + UE4M3 per 16 values, 576 B/cell, ~47%% smaller KV VRAM than q8_0);\n"
                 "                         int8 / int8k (Gemma 4's:\n"
                 "                         the same Q8_0 rule with the codes and their deltas in two arrays, so a\n"
                 "                         reader takes four codes to a load; int8k keeps the keys' side\n"
                 "                         quantized and the values' in fp16); fp8 (Inkling 2's: the caches in\n"
                 "                         8 bits, about 0.7 GB less VRAM at a 32K context)\n"
#if defined(STRATA_GPU_METAL)
                 "                         Metal default: q8_0 for a compatible Qwen35MoE geometry, else fp16\n"
#endif
                 "  --expert-swaps N       while an answer is written, up to N experts it keeps using are on their way\n"
                 "                         into VRAM, in place of cached ones it uses less (default 64, Inkling 2: 128;\n"
                 "                         up to 256; 0 = the cache stays as it was loaded)\n"
                 "  --swap-adaptive        opt-in: throttle follow() expert swap bursts by available host RAM to avoid\n"
                 "                         unified-memory swap stalls (default off; STRATA_METAL_SWAP_ADAPTIVE=1)\n"
                 "  --ram-experts-mib N    hold N MiB of RAM for the experts outside VRAM, during answers too: the ones\n"
                 "                         used most lately; the rest stay in the file cache for other programs to take,\n"
                 "                         and are read back when a token needs them (default: all of them when they\n"
                 "                         fit in the RAM that is free, else what is free less 4 GiB; -1: all of them)\n"
                 "  --pool-uncached        opt-in: read cold experts outside VRAM into the bounded RAM pool bypassing\n"
                 "                         the OS file cache (F_NOCACHE on macOS, O_DIRECT on Linux). The pool uses\n"
                 "                         the RAM budget left after any cold LUT reservation. Pair with\n"
                 "                         --ram-experts-mib N. --no-pool-uncached turns the opt-in off;\n"
                 "                         STRATA_POOL_UNCACHED overrides both flags\n"
                 "  --lock-experts         keep the experts outside VRAM in RAM, so the system cannot give it to other\n"
                 "                         programs: with --ram-experts-mib N, pins up to N MiB (clamped to safe RAM)\n"
                 "                         into --cold-lut / pool; else pins into pinned memory or locked file pages\n"
                 "  --cold-lut-cache MODE  auto caches beside the GGUF (default), off uses heap, PATH selects a cache file\n"
                 "                         STRATA_COLD_LUT_CACHE sets the default for both cold LUT modes\n"
                 "  --cold-lut             use native-tier T-MAC bit-plane weights for CPU experts\n"
                 "  --cold-q2-lut          use 2-bit T-MAC weights for CPU experts\n"
                 "  --prompt-batch N       prompt tokens read at a time (default 1024); about 1.4 MiB of VRAM each\n"
                 "  --stage-mib N          VRAM the experts outside the cache pass through in a prompt batch (default\n"
                 "                         128 on an NVIDIA card where a longer read widens it, else 2048; never more\n"
                 "                         than a layer's experts take); with less, more of them are copied after the\n"
                 "                         layer has routed\n"
                 "  --stage-fit            fit cold trunk experts in the Metal balanced staging buffer. A positive\n"
                 "                         --stage-mib overrides this. Use --no-stage-fit to disable it.\n"
                 "  --moe-agg              group prompt batches by expert on Metal. Use --no-moe-agg to disable it.\n"
                 "                         Both default on with Metal optimization and autotuning.\n"
                 "  --stage-ahead N        from N tokens, a batch copies those experts before it routes (default 1024,\n"
                 "                         0 = never)\n"
                 "  --stage-ring 0|1       a batch's staged experts go through the staging buffer's two halves in turn,\n"
                 "                         each round copied while the one before it is multiplied. On Metal the CLI\n"
                 "                         overrides STRATA_METAL_STAGE_RING, then STRATA_POLY_STAGE_RING, then\n"
                 "                         --metal-optimize. Other backends require --stage-ahead.\n"
                 "  --stage-next 0|1       with --stage-ring 1, a read of one or two batches widens the staging buffer\n"
                 "                         to two layers' experts, and the next layer's are copied while a layer is\n"
                 "                         multiplied; without it, a read's layer copies the next layer's experts\n"
                 "                         behind its last batch, gathered meanwhile into pinned memory where there is\n"
                 "                         no pinned copy of them (about 2x the staging buffer of RAM) (default 0;\n"
                 "                         also STRATA_POLY_STAGE_NEXT=1)\n"
                 "  --stage-read-mib N     a prompt read of several batches grows the staging buffer to N MiB (at\n"
                 "                         most a layer's experts, two with --stage-next 1) with VRAM the expert cache\n"
                 "                         lends it until the answer starts (default 2048 with the 128 MiB --stage-mib\n"
                 "                         default; 0 = never)\n"
                 "  --cpu-share F          under that, the share of those experts the CPU computes meanwhile, the\n"
                 "                         ones the fewest tokens chose (default: as the times say; 0 = none)\n"
                 "  --prompt-cache N       checkpoints kept of a conversation, about 150 MB of RAM each (default 6;\n"
                 "                         0 = a prompt is read from its start unless it goes on from the last token)\n"
                 "  --prompt-cache-every N a checkpoint every N prompt tokens, besides the one at a prompt's end\n"
                 "                         (default 2048, 0 = none)\n"
                 "  --conversation-cache-mib N   RAM for parked conversations, so that several can take turns\n"
                 "                         without being read again (default 0 = off; auto: 40%% of the RAM free\n"
                 "                         once loaded, above the floor below, at most 8192)\n"
                 "  --conversation-cache-slots N        parked conversations at most (default 4)\n"
                 "  --conversation-cache-min-tokens N   a conversation shorter than this is not parked (default 1024)\n"
                 "  --conversation-cache-min-free-mib N park only while this much physical RAM stays free (default\n"
                 "                         2560 MiB, or 1/16 of RAM with a 512 MiB minimum on Apple Silicon\n"
                 "                         Macs with less than 32 GiB of unified memory)\n"
                 "  --conversation-cache-disk-dir DIR   opt-in directory for non-blocking async 4096-cell disk-tier\n"
                 "                         conversation parking (default off; also STRATA_POLY_CONV_DISK_DIR)\n"
                 "  --conversation-cache-dir DIR --serve: disk spill directory for evicted parked conversations\n"
                 "                         (default off; writes conversation token IDs and KV/checkpoint state to\n"
                 "                         0600 files in a 0700 single-owner locked directory, cleared by LRU or\n"
                 "                         manual deletion; requires --conversation-cache-mib > 0)\n"
                 "  --conversation-cache-disk-mib N     on-disk conversation cache budget in MiB (also\n"
                 "                         STRATA_POLY_CONV_DISK_MIB; default 16384 for --conversation-cache-disk-dir,\n"
                 "                         2048 for --conversation-cache-dir)\n"
                 "  --conversation-cache-disk-queue-mib N max RAM in MiB held by in-flight async disk writes (default 4096;\n"
                 "                         also STRATA_POLY_CONV_DISK_QUEUE_MIB)\n"
                 "  --conversation-cache-disk-min-tokens N minimum tokens before parking to disk (default 1024;\n"
                 "                         also STRATA_POLY_CONV_DISK_MIN_TOKENS)\n"
                 "  --conversation-cache-prefault-mib N opt-in prefaulted host buffer pool in MiB for async disk parking\n"
                 "                         (default 0 = off; also STRATA_POLY_CONV_PREFAULT_MIB)\n"
                 "  --checkpoint-dtype FMT host checkpoint recurrent-state dtype: f32 (default, byte-identical),\n"
                 "                         bf16 (lossy, 2 bytes per float), or q8_0 (lossy, 32 signed INT8\n"
                 "                         values and a BF16 scale per block). Extra state bytes stay unchanged.\n"
                 "  --park-checkpoints N   non-shared checkpoints kept per parked conversation (default 0 = keep all;\n"
                 "                         valid 0 or 2..64; always preserves tip, last turn, and shared prefixes)\n"
                 "  --pinned-session FILE  --serve: a session file (SAVE) whose conversation stays for the whole run,\n"
                 "                         a system prompt read once: a prompt that starts with it goes on from\n"
                 "                         its end, whatever took the engine since; it is never pushed out\n"
                 "  --pin-dir DIR          --serve: directory for named <name>.bin prefix pins persisted by PIN_CUR\n"
                 "                         and auto-reloaded at startup\n"
                 "  --pin-cache-mib N      RAM limit in MiB for named pinned prefixes (default 0 = unlimited)\n"
                 "  --shared-prefix-mib N  --serve: RAM/spill budget in MiB for automatically captured shared prefixes\n"
                 "                         across single-seq and --batch requests (default 0 = off)\n"
                 "  --shared-prefix-slots N --serve: max automatically captured shared prefixes kept (1..256, default 4)\n"
                 "  --shared-prefix-dir DIR --serve: persistent disk cache directory for auto-captured shared prefixes\n"
                 "                         (requires --shared-prefix-mib > 0; lazy reload on restart; default off)\n"
                 "  --radix-prefix         --serve: opt-in dynamic Radix fork-point checkpointing, hot-node shared-prefix\n"
                 "                         promotion, and multi-breakpoint extra_marks honoring (--no-radix-prefix turns\n"
                 "                         it off; default off; STRATA_RADIX_PREFIX=0|1)\n"
                 "  --radix-fork-min N     --serve: minimum additional matched tokens beyond resumed_at to arm a dynamic\n"
                 "                         Radix fork-point checkpoint (>= 1, default 128)\n"
                 "  --batch N              N answers written together, each in a sequence of its own with its own\n"
                 "                         state and attention rows (default 0 = one at a time; at most 16);\n"
                 "                         --slots N is the same\n"
                 "  --gpu-resident-slots N max simultaneous GPU-resident conversations under --batch (auto [default],\n"
                 "                         or 1..batch+1; 1 disables multi-resident GPU pool; STRATA_POLY_GPU_RESIDENT_SLOTS)\n"
                 "  --batch-mtp [MODE]     with --batch and a draft block: each answer written together guesses its\n"
                 "                         next token and the step checks it, a guess right gives two tokens\n"
                 "                         (MODE: off [default], on [bare --batch-mtp], or auto [hit-rate-gated\n"
                 "                         partial-cache speculation]; STRATA_BATCH_MTP=0|1|on|off|auto)\n"
                 "  --batch-mtp-max-seqs N max active sequences speculating in partial-cache --batch-mtp auto\n"
                 "                         (1..16, default 2; STRATA_BATCH_MTP_MAX_SEQS)\n"
                 "  --batch-mtp-min-hit F  minimum decode VRAM expert hit rate for partial-cache --batch-mtp auto\n"
                 "                         (0..1, default 0.60; STRATA_BATCH_MTP_MIN_HIT)\n"
                 "  --snap-dtype FMT       recurrent rollback snapshot dtype for speculative decoding: f32\n"
                 "                         (default, byte-identical), fp16 (half VRAM, auto-switches to bf16 on\n"
                 "                         overflow), or bf16 (half VRAM, full F32 range; STRATA_SNAP_DTYPE)\n"
                 "  --draft-cache-boost F  VRAM expert cache priority multiplier for the MTP draft layer\n"
                 "                         (1.0..16.0, default 1.0, or 2.0 auto on Metal; STRATA_DRAFT_CACHE_BOOST)\n"
                 "  --check-batch K        with --tokens and --batch K or more: K prompts answered on their own and\n"
                 "                         then together, compared token by token (takes --kv-whole and\n"
                 "                         --cpu-share 0 and freezes the experts' split, so the expert cache stays as\n"
                 "                         it is)\n"
                 "  --check-stagger        with --check-batch: prompts of different lengths (the first n >> 3 (K-1-j)\n"
                 "                         tokens), read while the others write, and answers of different lengths\n"
                 "  --eos-ids ID,ID,...    tokens that end a reply (default: the GGUF's eos, eot and eom)\n"
                 "  --no-grammar           disable XGrammar constrained decoding (also STRATA_POLY_GRAMMAR=0)\n"
                 "  --json-schema S|@FILE  with --tokens: constrain generation to a JSON Schema (inline JSON or @FILE)\n"
                 "  --json-object          with --tokens: constrain generation to any valid JSON object\n"
                 "  --grammar-trigger ID   with --json-schema/--json-object: thinking gate <end_id> or <open_id>:<end_id>\n"
                 "  --temperature F --top-k N --top-p F --min-p F --seed N   sampling for --tokens (default greedy)\n"
                 "  --images FILE          with --tokens: the prompt's pictures, as strata-vision writes them\n"
                 "  --image-pad ID         the token whose runs in --tokens are the pictures' places, a token a row\n"
                 "  --dump-layers          print a checksum of every layer's stages to stderr\n"
                 "  --top-probs N          with --tokens: print the N most likely ids of every step to stderr\n"
                 "  --follow ID,ID,...     with --tokens: write these tokens in place of the ones picked, for\n"
                 "                         --top-probs of the same answer under other settings (--tokens, --follow\n"
                 "                         and --eos-ids also take @FILE: the list in that file)\n"
                 "  --tail-skip N          an expert outside VRAM that every token of a window ranks at place N+1\n"
                 "                         or later among its experts is left out: faster, and the answers move a\n"
                 "                         little (default 0 = none is; setup gives Qwen3.6 6)\n"
                 "  --defer-rank N         opt-in Expert Deferral: a CPU-missed expert whose min rank in a decode /\n"
                 "                         verify call is >= N overlaps asynchronously with the next layer (-1 = off,\n"
                 "                         byte-identical; >= 0 is approximate overlap: N = 0 defers all CPU misses and at\n"
                 "                         low VRAM may alter strict JSON/tool formatting; STRATA_DEFER_RANK=N overrides)\n"
                 "  --route-top N          a token's experts from place N+1 on are left out, in VRAM or not, where\n"
                 "                         the host routes (default 0 = none is)\n"
                 "  --attn-requant TYPE    Inkling 2: its attention's matrices quantized again to TYPE (q5_k, q6_k,\n"
                 "                         q5_0, q4_0 or iq4_nl) at load: fewer bytes a token, and the answers move\n"
                 "                         a little (default: the file's types; setup gives an 8 GB card q5_k); off\n"
                 "                         or none says the default (the last --attn-requant counts)\n"
                 "  --dense-requant SPEC   Qwen4: opt-in load-time dense weight requantization to SPEC (q4_k, q4_0,\n"
                 "                         q5_0, q5_k or iq4_nl, with optional +head suffix for output.weight): lower\n"
                 "                         per-token memory traffic and more VRAM for routed experts (never upsizes\n"
                 "                         smaller tensors; default: off; off or none disables it)\n"
                 "  --loop-bf16            Inkling 2: its loop controllers' matrices in BF16, not F32;\n"
                 "                         --no-loop-bf16 says the default (F32; the last one counts)\n"
                 "  --loopcd-hidden F      Inkling 2 & Looped Qwen4: optional LoopCD-Hidden extrapolation weight at loop exit\n"
                 "                         (0 to 1, default 0 = off; Inkling 2: STRATA_INK_LOOPCD_HIDDEN=F overrides it)\n"
                 "  --loop-adapter PATH    Qwen4 (opt-in): Looped Qwen4 pure-recurrence sidecar (dir with\n"
                 "                         loop_adapter_mlx.json + loop_adapter_mlx.safetensors, or .safetensors)\n"
                 "  --loop-passes N        Qwen4: override loop pass count T (alias --loop-depth N; 1 = stock T=1 control)\n"
                 "  --loopcd-ref MODE      Qwen4: LoopCD-Hidden reference state ('first' = s_0 or 'prev' = s_{T-2})\n"
                 "  --prompt-int8          Inkling 2, Gemma 4, or Qwen4 on an RTX 20 (Turing): prompt products on the\n"
                 "                         int8 tensor cores as on RTX 30 and newer, not as halves and cuBLAS (default\n"
                 "                         OFF on Turing): faster prompts, activations int8 per 32 values;\n"
                 "                         32 values; --no-prompt-int8 says the default (on an AMD RDNA3 / RDNA4\n"
                 "                         card the int8 kernel is the default and --no-prompt-int8 turns it off);\n"
                 "                         STRATA_PF_I8MMA=0 turns the int8 kernel off on every card; on\n"
                 "                         Turing with it, a prompt batch's experts in VRAM go in one launch a class\n"
                 "                         of rows, the same numbers in fewer launches\n"
                 "                         (STRATA_POLY_EXPERT_TILES=0: a launch a run of slots again)\n"
                 "  --skip-weight F        in place of --tail-skip: an expert outside VRAM that every token of a\n"
                 "                         window weighs under F of its experts' weight is left out (default 0 = off)\n"
                 "  --prefill-skip-weight F opt-in prefill tail-cold pruning threshold in [0, 1) (default -1:\n"
                 "                         inherit --skip-weight only while --prefill-cache-bias is active; 0: off;\n"
                 "                         >0: prune cold rank >= 2 on all batched prefills)\n"
                 "  --gpu-skip-weight F    opt-in GPU-native pruning: drop experts whose normalized routing weight\n"
                 "                         is under F (subject to --gpu-skip-min; range [0, 1), default 0 = off;\n"
                 "                         STRATA_GPU_SKIP_WEIGHT=F overrides)\n"
                 "  --gpu-route-top N      opt-in GPU-native pruning: cap kept experts to top N in GPU routing\n"
                 "                         (0 = off; STRATA_GPU_ROUTE_TOP=N overrides)\n"
                 "  --gpu-skip-min K       minimum experts kept per token when --gpu-skip-weight > 0 (default 2;\n"
                 "                         >= 1; STRATA_GPU_SKIP_MIN=K overrides)\n"
                 "  --tail-renorm          renormalize remaining kept experts' weights after pruning to preserve\n"
                 "                         original routing energy (--no-tail-renorm turns it off; STRATA_TAIL_RENORM=1)\n"
                 "  --cache-bias F         qwen35moe, qwen4exp and Inkling 2: a token's router scores (Inkling 2: its gate\n"
                 "                         plus bias) get F added for each expert in VRAM before it picks, as it\n"
                 "                         comes a few at a time; the weights stay the router's own: fewer\n"
                 "                         experts on the CPU, and the answers move (default 0 = off)\n"
                 "  --prefill-cache-bias F qwen35moe and qwen4exp: opt-in short-increment prefill cache bias in [0, 16]\n"
                 "                         added to VRAM-resident experts when a request's total unread prompt tokens\n"
                 "                         are <= --prefill-cache-bias-max; weights stay unbiased (default 0 = off)\n"
                 "  --prefill-cache-bias-max N  max unread prompt tokens for --prefill-cache-bias, 0 (unlimited) or 32..1048576 (default 256)\n"
                 "  --prefill-prefetch     opt-in async page prefetch advisory (macOS F_RDADVISE / POSIX madvise) for\n"
                 "                         the first upcoming cold-expert staging round in prefill (default off)\n"
                 "  --cache-bias-from-rank K  qwen35moe and qwen4exp: keep the top K expert slots (0..K-1) completely\n"
                 "                         unbiased and apply --cache-bias / --consensus-bias only to tail slots k >= K\n"
                 "                         (recommended: 2; default 0 = legacy flat --cache-bias on all slots)\n"
                 "  --consensus-bias F     qwen35moe and qwen4exp: opt-in two-pass batch-consensus routing in multi-row\n"
                 "                         step() (R >= 2, non-speculative): tail slots k >= K bias VRAM by --cache-bias\n"
                 "                         and cold experts forced by any row's unbiased Top-K (C_forced) by F;\n"
                 "                         requires --cache-bias-from-rank K >= 1 (default 0 = off)\n"
                 "environment: STRATA_ROUTE_TAIL_SKIP=N  in place of --tail-skip (0 turns it off)\n"
                 "environment: STRATA_FREEZE_EXPERTS=1  hold the split of the routed experts between the card\n"
                 "                         and the CPU still, so the same request gives the same greedy answer\n"
                 "                         bit for bit; with guesses on, add --window 1 for a repeat everywhere\n");
}

// Load llama.cpp-compatible control vectors (--control-vector*) and upload them to the kernel tables.
// Called after the model is opened, before any CUDA graph is captured.
bool load_control_vectors(const Options& o, std::string& err, uint64_t* out_fingerprint) {
    if (out_fingerprint) *out_fingerprint = 0;
    if (o.cvec_files.empty()) return true;
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    err = "--control-vector is supported on CUDA and HIP builds only";
    return false;
#else
    int64_t L = 0, N = 0, hc = 4;
    try {
        strata::GgufFile mg(o.model);
        const strata::MetaValue* nb = mg.get("qwen4exp.block_count");
        const strata::MetaValue* ne = mg.get("qwen4exp.embedding_length");
        const strata::MetaValue* nh = mg.get("qwen4exp.hyper_connection.count");
        if (!nb || !ne) { err = "cannot read qwen4exp.block_count / embedding_length from the model GGUF"; return false; }
        L = (int64_t) nb->u;
        N = (int64_t) ne->u;
        if (nh) hc = (int64_t) nh->u;
    } catch (const std::exception& e) { err = e.what(); return false; }
    if (L <= 1 || N <= 0) { err = "bad qwen4exp geometry (layers/embedding)"; return false; }

    std::vector<float> data((size_t) (L * N), 0.0f);
    std::vector<bool> have((size_t) L, false);
    for (const auto& [path, scale] : o.cvec_files) {
        try {
            strata::GgufFile f(path);
            const strata::MetaValue* arch = f.get("general.architecture");
            if (!arch || arch->s != "controlvector") {
                err = path + ": general.architecture is not 'controlvector'"; return false;
            }
            const strata::MetaValue* hint = f.get("controlvector.model_hint");
            if (hint && hint->s != "qwen4exp")
                std::fprintf(stderr, "strata-poly: %s was made for '%s', not qwen4exp\n", path.c_str(), hint->s.c_str());
            int found = 0;
            for (const strata::TensorInfo& t : f.tensors()) {
                if (t.name.rfind("direction.", 0) != 0) continue;
                const long l = std::strtol(t.name.c_str() + 10, nullptr, 10);
                if (l < 1 || l >= L) continue;   // layer 0 has no vector; past the model is ignored
                if (t.type != 0 || t.elements() != (uint64_t) N) {
                    err = path + ": " + t.name + " must be " + std::to_string((long long) N) + " f32"; return false;
                }
                const uint64_t need = (uint64_t) N * sizeof(float);
                const uint64_t payload = f.file_size() >= f.data_start() ? f.file_size() - f.data_start() : 0;
                if (t.offset > payload || need > payload - t.offset) {
                    err = path + ": " + t.name + " is truncated"; return false;
                }
                const float* src = reinterpret_cast<const float*>(f.tensor_data(t));
                for (int64_t j = 0; j < N; ++j) data[(size_t) (l * N + j)] += scale * src[j];
                have[(size_t) l] = true;
                ++found;
            }
            if (!found) { err = path + ": no direction.<layer> tensors"; return false; }
        } catch (const std::exception& e) { err = e.what(); return false; }
    }
    const int first = o.cvec_first <= 0 ? 1 : o.cvec_first;
    const int last = (o.cvec_last <= 0 || o.cvec_last >= L) ? (int) L - 1 : o.cvec_last;
    const int single = o.cvec_mode == 0 ? o.cvec_single : -1;
    if (single >= 0 && (single >= L || !have[(size_t) single])) {
        err = "--cvec-dir single:" + std::to_string(single) + ": no direction for that layer"; return false;
    }
    std::vector<float> dir((size_t) (L * N), 0.0f), s((size_t) L, 0.0f);
    int steered = 0;
    for (int64_t l = first; l <= last; ++l) {
        const int64_t src = single >= 0 ? single : l;
        if (!have[(size_t) src]) continue;
        const float* d = data.data() + (size_t) (src * N);
        if (o.cvec_mode == 0) {
            double nrm = 0.0;
            for (int64_t j = 0; j < N; ++j) nrm += (double) d[j] * d[j];
            nrm = std::sqrt(nrm);
            if (nrm <= 0.0) continue;
            s[(size_t) l] = (float) nrm;
            for (int64_t j = 0; j < N; ++j) dir[(size_t) (l * N + j)] = (float) (d[j] / nrm);
        } else {
            s[(size_t) l] = 1.0f;
            std::copy(d, d + N, dir.begin() + (size_t) (l * N));
        }
        ++steered;
    }
    if (!steered) { err = "no direction in layers " + std::to_string(first) + ".." + std::to_string(last); return false; }
    if (!strata::kernels::cvec_upload(dir, s, o.cvec_mode, first, last, N, hc, err)) return false;
    if (!strata::kernels::cvec_replicate(err)) return false;
    if (out_fingerprint) {
        strata::core::SessionIdentityBuilder b(0x504f4c5943564543ull);  // "POLYCVEC"
        b.i64("mode", o.cvec_mode);
        b.i64("first", first);
        b.i64("last", last);
        b.i64("L", L);
        b.i64("N", N);
        b.i64("hc", hc);
        b.bytes("dir", dir.data(), dir.size() * sizeof(float));
        b.bytes("s", s.data(), s.size() * sizeof(float));
        uint64_t fp = b.digest();
        if (fp == 0) fp = 1;
        *out_fingerprint = fp;
    }
    std::fprintf(stderr, "strata-poly: control vector mode = %s, dir = %s, layers %d..%d (%d steered)\n",
                 o.cvec_mode == 0 ? "project" : "add", single >= 0 ? "single" : "per-layer",
                 first, last, steered);
    return true;
#endif
}

void apply_startup_env_defaults() {
#if defined(__aarch64__) || defined(_M_ARM64)
    // Enable ARM64 NEON multi-row dot kernels by default unless the caller explicitly sets STRATA_NEON_DOT_ROWS (e.g. =0).
#ifdef _WIN32
    if (!strata::poly::env::env_str("STRATA_NEON_DOT_ROWS")) _putenv_s("STRATA_NEON_DOT_ROWS", "1");
#else
    setenv("STRATA_NEON_DOT_ROWS", "1", 0);
#endif
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    // The cached experts' warp kernel and 32 of them a launch (native_mmvq_slots_wide()), the HIP build's default,
    // here too unless STRATA_SLOTS_WARP says otherwise: the same bits, and on lab-pro6000 (RTX PRO 6000) Qwen3.6
    // UD-Q3_K_M wrote 380-391 tokens/s where 353-360 with every expert in VRAM, 267-269 where 232-238 held to 12 GB.
    if (!strata::poly::env::env_str("STRATA_SLOTS_WARP")) {
#ifdef _WIN32
        _putenv_s("STRATA_SLOTS_WARP", "1");
#else
        setenv("STRATA_SLOTS_WARP", "1", 0);
#endif
    }
    // STRATA_POLY_TRIM_STACK (default ON on CUDA; set =0 to roll back): shrink cuBLAS default workspace pool before
    // any handle is created (every strata-poly cuBLAS handle attaches an explicit workspace after cublasSetStream).
    if (strata::poly::env::env_flag_default("STRATA_POLY_TRIM_STACK", true) &&
        !strata::poly::env::env_str("CUBLAS_WORKSPACE_CONFIG")) {
#ifdef _WIN32
        _putenv_s("CUBLAS_WORKSPACE_CONFIG", ":16:8");
#else
        setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8", 0);
#endif
    }
#endif
}

int parse_cli_options(int argc, char** argv, CliConfig& out) {
    out = CliConfig{};
    Options& o = out.opt;
    CacheFlags& cache = out.cache;
    bool& prompt_cache_explicit = out.prompt_cache_explicit;
    bool& prompt_cache_every_explicit = out.prompt_cache_every_explicit;
    Sampling& s = out.sampling;
    bool& want_serve = out.want_serve;
    bool& want_grammar = out.want_grammar;
    std::string& cli_json_schema = out.json_schema;
    bool& cli_json_object = out.json_object;
    std::string& cli_grammar_trigger = out.grammar_trigger;
    long long& max_new = out.max_new;
    int& top_probs = out.top_probs;
    int& lookup = out.lookup;
    int& image_pad = out.image_pad;
    int& check = out.check_batch;
    bool& stagger = out.check_stagger;
    bool& want_trace_events = out.want_trace_events;
    double& want_slow_step_ms = out.want_slow_step_ms;
    bool& want_draft_screen = out.want_draft_screen;
    bool& want_leviathan = out.want_leviathan;
    bool& want_stochastic_mtp = out.want_stochastic_mtp;
    int& req_mtp_window = out.req_mtp_window;
    float& draw_temp_scale = out.draw_temp_scale;
    bool& draw_temp_explicit = out.draw_temp_explicit;
    float& mtp_draw_temp_scale = out.mtp_draw_temp_scale;
    bool& want_lookup_aimd = out.want_lookup_aimd;
    int& batch_mtp_cap = out.batch_mtp_cap;
    std::string& images = out.images;
    std::string& pinned = out.pinned;
    std::string& pin_dir = out.pin_dir;
    std::vector<int32_t>& ids = out.ids;
    std::vector<int32_t>& eos = out.eos;
    std::vector<int32_t>& follow = out.follow;
#if defined(STRATA_GPU_METAL) && defined(__APPLE__) && defined(__aarch64__)
    // Set the default before option parsing so an explicit floor, including zero, always wins.
    cache.min_free_mib = strata::poly::poly_default_conversation_min_free_mib(Engine::metal_system_ram_bytes(), true);
#elif defined(_WIN32) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    // Set the low-RAM default before option parsing so an explicit floor, including zero, always wins.
    cache.min_free_mib = strata::poly::cuda_win8g_low_ram_default_min_free_mib(
        strata::poly::cuda_detail::cuda_autotune_enabled(),
        strata::poly::cuda_detail::cuda_win8g_low_ram_enabled(),
        strata::poly::cuda_detail::cuda_host_total_ram_bytes(),
        cache.min_free_mib);
#endif
    want_grammar =
        strata::poly::env::env_flag_default("STRATA_POLY_GRAMMAR", true, strata::poly::env::BoolParse::WordBool);
    want_trace_events = env_flag_truthy("STRATA_TRACE_EVENTS");
    want_slow_step_ms = strata::poly::parse_trace_slow_step_ms(strata::poly::env::env_str("STRATA_TRACE_SLOW_STEP_MS"));
    want_draft_screen = env_flag_truthy("STRATA_POLY_DRAFT_SCREEN");
    const int lev_env = strata::poly::env::env_tri("STRATA_POLY_LEVIATHAN");
    want_leviathan = (lev_env == 1);
    want_stochastic_mtp = true;
    bool stoch_mtp_forces_lev = false;
    if (const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_STOCHASTIC_MTP")) {
        want_stochastic_mtp = !(v[0] == '0' && v[1] == '\0') && std::strcmp(v, "false") != 0 &&
                              std::strcmp(v, "off") != 0;
        if (want_stochastic_mtp) {
            want_leviathan = true;
            stoch_mtp_forces_lev = true;
        }
    }
    req_mtp_window = strata::poly::env::env_int_atoi_clamped("STRATA_POLY_MTP_WINDOW", -1, INT_MIN, INT_MAX);
    draw_temp_scale = 0.4f;
    draw_temp_explicit = false;
    bool draw_temp_env_present = false;
    bool draw_temp_env_valid = false;
    float draw_temp_env_val = 0.4f;
    if (const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_DRAW_TEMP")) {
        draw_temp_env_present = true;
        const float x = std::strtof(v, nullptr);
        if (std::isfinite(x) && x >= 0.f) {
            draw_temp_scale = x;
            draw_temp_explicit = true;
            draw_temp_env_valid = true;
            draw_temp_env_val = x;
        }
    }
#if defined(STRATA_GPU_METAL)
    {
        const auto mspec = strata::poly::metal_detail::resolve_metal_cli_spec_defaults(
            lev_env, stoch_mtp_forces_lev, strata::poly::metal_tree_verify_residual_active(),
            draw_temp_env_present, draw_temp_env_valid, draw_temp_env_val,
            strata::poly::metal_detail::metal_force_m3_enabled(),
            strata::poly::metal_detail::metal_tier_defaults_now());
        want_leviathan = mspec.want_leviathan;
        draw_temp_scale = mspec.draw_temp_scale;
        draw_temp_explicit = mspec.draw_temp_explicit;
    }
#else
    (void) stoch_mtp_forces_lev;
    (void) draw_temp_env_present;
    (void) draw_temp_env_valid;
    (void) draw_temp_env_val;
#endif
    mtp_draw_temp_scale = -1.f;
    if (const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_MTP_DRAW_TEMP")) {
        const float x = std::strtof(v, nullptr);
        if (std::isfinite(x) && x >= 0.f) mtp_draw_temp_scale = x;
    }
    want_lookup_aimd = env_flag_truthy("STRATA_POLY_LOOKUP_AIMD");
    batch_mtp_cap = strata::poly::env::env_int_atoi_clamped("STRATA_POLY_BATCH_MTP_CAP", 0, 0, INT_MAX);
    if (const char* v = strata::poly::env::env_nonempty_str("STRATA_BATCH_MTP")) {
        BatchMtpMode m = BatchMtpMode::kOff;
        if (!parse_batch_mtp_mode(v, m)) {
            std::fprintf(stderr, "strata-poly: STRATA_BATCH_MTP=%s: expected off, on, auto, 0, or 1\n", v);
            return 2;
        }
        o.batch_mtp_mode = m;
        o.batch_mtp = m != BatchMtpMode::kOff;
    }
    if (const char* v = strata::poly::env::env_nonempty_str("STRATA_MAX_VRAM_MIB")) {   // --max-vram-mib overrides it
        int parsed_mib = 0;
        if (!strata::poly::parse_max_vram_mib(v, parsed_mib)) {
            std::fprintf(stderr, "strata-poly: STRATA_MAX_VRAM_MIB=%s: expected a non-negative integer MiB\n", v);
            return 2;
        }
        o.max_vram_mib = parsed_mib;
    }
    if (const char* v = strata::poly::env::env_nonempty_str("STRATA_PLE_DIRECT")) {   // --ple-direct / --ple-mmap override it
        o.ple_direct_explicit = true;
        std::string m(v);
        for (char& c : m) c = (char) std::tolower((unsigned char) c);
        if (m == "1" || m == "on" || m == "true") o.ple_direct = 1;
        else if (m == "0" || m == "off" || m == "false") o.ple_direct = 0;
        else if (m == "auto") o.ple_direct = -1;
        else std::fprintf(stderr, "strata-poly: STRATA_PLE_DIRECT=%s: expected 0, 1 or auto; the table is mapped\n", v);
    }
    if (const char* v = strata::poly::env::env_nonempty_str("STRATA_BATCH_MTP_MAX_SEQS")) {
        char* end = nullptr;
        const long n = std::strtol(v, &end, 10);
        if (end == v || *end != '\0' || n < 1 || n > 16) {
            std::fprintf(stderr, "strata-poly: STRATA_BATCH_MTP_MAX_SEQS=%s: expected integer in 1..16\n", v);
            return 2;
        }
        o.batch_mtp_max_seqs = (int) n;
    }
    if (const char* v = strata::poly::env::env_nonempty_str("STRATA_BATCH_MTP_MIN_HIT")) {
        char* end = nullptr;
        const float x = std::strtof(v, &end);
        if (end == v || *end != '\0' || !std::isfinite(x) || x < 0.f || x > 1.f) {
            std::fprintf(stderr, "strata-poly: STRATA_BATCH_MTP_MIN_HIT=%s: expected finite float in [0, 1]\n", v);
            return 2;
        }
        o.batch_mtp_min_hit = x;
    }
    if (const char* v = strata::poly::env::env_nonempty_str("STRATA_SNAP_DTYPE")) {
        SnapDtype dt = SnapDtype::kF32;
        if (!parse_snap_dtype(v, dt)) {
            std::fprintf(stderr, "strata-poly: STRATA_SNAP_DTYPE=%s: expected f32, fp16, or bf16\n", v);
            return 2;
        }
        o.snap_dtype = dt;
    }
    if (const char* v = strata::poly::env::env_nonempty_str("STRATA_DRAFT_CACHE_BOOST")) {
        char* end = nullptr;
        const float x = std::strtof(v, &end);
        if (end == v || *end != '\0' || !std::isfinite(x) || x < 1.f || x > 16.f) {
            std::fprintf(stderr, "strata-poly: STRATA_DRAFT_CACHE_BOOST=%s: expected finite float in [1, 16]\n", v);
            return 2;
        }
        o.draft_cache_boost = x;
        o.draft_cache_boost_explicit = true;
    }
    if (const char* v = strata::poly::env::env_nonempty_str("STRATA_RADIX_PREFIX")) {
        bool on = false;
        if (!parse_bool_flag(v, on)) {
            std::fprintf(stderr, "strata-poly: STRATA_RADIX_PREFIX=%s: expected 0, 1, false, true, off, on, no, or yes\n",
                         v);
            return 2;
        }
        cache.o.radix_prefix = on;
    }
    if (const char* v = strata::poly::env::env_nonempty_str("STRATA_COALESCE_SHARED_PREFIX")) {
        bool on = false;
        if (!parse_bool_flag(v, on)) {
            std::fprintf(stderr,
                         "strata-poly: STRATA_COALESCE_SHARED_PREFIX=%s: expected 0, 1, false, true, off, on, no, or yes\n",
                         v);
            return 2;
        }
        cache.coalesce_shared_prefix = on ? 1 : 0;
    }
    if (const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_GPU_RESIDENT_SLOTS")) {
        if (std::strcmp(v, "auto") == 0) {
            cache.gpu_resident_slots = -1;
        } else {
            char* end = nullptr;
            const long x = std::strtol(v, &end, 10);
            if (end == v || *end != '\0' || x < 1 || x > 17) {
                std::fprintf(stderr, "strata-poly: STRATA_POLY_GPU_RESIDENT_SLOTS=%s: expected auto or an integer in 1..17\n",
                             v);
                return 2;
            }
            cache.gpu_resident_slots = (int) x;
        }
    }
    int kv_block_stage_arg = -1;   // --kv-block-stage-above N; -1 = not given (then the cache is cut when a prompt ends)
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "strata-poly: %s needs a value\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        bool cli_handled = true;
        if (a == "--model") o.model = val();
        else if (a == "--shard") o.shards.push_back(val());
        else if (a == "--control-vector") o.cvec_files.push_back({val(), 1.0f});
        else if (a == "--control-vector-scaled") {
            std::stringstream list(val());
            std::string item;
            while (std::getline(list, item, ',')) {
                const size_t colon = item.rfind(':');
                char* end = nullptr;
                const float sc = colon == std::string::npos ? 0.0f
                                 : std::strtof(item.c_str() + colon + 1, &end);
                if (colon == std::string::npos || colon == 0 ||
                    end == item.c_str() + colon + 1 || *end != '\0') {
                    std::fprintf(stderr, "strata-poly: --control-vector-scaled: expected FILE:SCALE, got '%s'\n", item.c_str());
                    return 2;
                }
                o.cvec_files.push_back({item.substr(0, colon), sc});
            }
        }
        else if (a == "--control-vector-layer-range") {
            o.cvec_first = std::atoi(val());
            o.cvec_last = std::atoi(val());
        }
        else if (a == "--cvec-mode") {
            const std::string m = val();
            if (m == "project") o.cvec_mode = 0;
            else if (m == "add") o.cvec_mode = 1;
            else { std::fprintf(stderr, "strata-poly: --cvec-mode: add or project\n"); return 2; }
        }
        else if (a == "--cvec-dir") {
            const std::string d = val();
            if (d == "per-layer") o.cvec_single = -1;
            else if (d.rfind("single:", 0) == 0) o.cvec_single = std::atoi(d.c_str() + 7);
            else { std::fprintf(stderr, "strata-poly: --cvec-dir: per-layer or single:L\n"); return 2; }
        }
        else if (a == "--auto-profile" || a.rfind("--auto-profile=", 0) == 0) {
            const std::string raw =
                (a == "--auto-profile") ? std::string(val()) : a.substr(sizeof("--auto-profile=") - 1);
            if (!strata::poly::is_known_auto_profile(raw)) {
                std::fprintf(stderr, "strata-poly: unknown --auto-profile '%s' (supported: linger)\n", raw.c_str());
                return 2;
            }
            out.auto_profile = raw;
        }
        else if (a == "--serve") want_serve = true;
#if defined(STRATA_GPU_METAL)
        else if (a == "--metal-optimize") o.metal_optimize = true;
        else if (a == "--no-metal-optimize") o.metal_optimize = false;
        else if (a == "--metal-memory") {
            const std::string policy = val();
            if (policy != "legacy" && policy != "balanced") {
                std::fprintf(stderr, "strata-poly: --metal-memory requires legacy or balanced\n");
                return 2;
            }
            o.metal_balanced = policy == "balanced";
            out.metal_memory_explicit = true;
        }
#endif
        else if (a == "--max-context") o.max_context = std::atoi(val());
        else if (a == "--threads") o.threads = std::atoi(val());
        else if (a == "--vram-reserve-mib") { o.vram_reserve_mib = std::atoi(val()); out.vram_reserve_explicit = true; }
        else if (a == "--max-vram-mib") {
            const char* raw = val();
            int parsed_mib = 0;
            if (!strata::poly::parse_max_vram_mib(raw, parsed_mib)) {
                std::fprintf(stderr, "strata-poly: --max-vram-mib %s: expected a non-negative integer MiB\n", raw);
                return 2;
            }
            o.max_vram_mib = parsed_mib;
        }
        else if (a == "--vram-pool") o.vram_pool = true;
        else if (a == "--vram-physical" || a == "--vram-pool-physical") o.vram_physical = true;
        else if (a == "--disable-wddm-cliff-cap") o.disable_wddm_cliff_cap = true;
        else if (a == "--expert-profile") o.profile = val();
        else if (a == "--pinned-session") pinned = val();
        else if (a == "--pin-dir") pin_dir = val();
        else if (a == "--pin-cache-mib") cache.o.pin_mib = std::atoll(val());
        else if (a == "--shared-prefix-mib") {
            const char* raw = val();
            char* end = nullptr;
            const long long x = std::strtoll(raw, &end, 10);
            if (end == raw || *end != '\0' || x < 0 || x > (1LL << 24)) {
                std::fprintf(stderr, "strata-poly: --shared-prefix-mib %s: expected a non-negative integer MiB\n", raw);
                return 2;
            }
            cache.o.auto_prefix_mib = x;
        }
        else if (a == "--shared-prefix-slots" || a.rfind("--shared-prefix-slots=", 0) == 0) {
            constexpr size_t kSlotsEqLen = sizeof("--shared-prefix-slots=") - 1;
            const char* raw = (a == "--shared-prefix-slots") ? val() : (a.c_str() + kSlotsEqLen);
            char* end = nullptr;
            errno = 0;
            const long long x = std::strtoll(raw, &end, 10);
            if (raw[0] == '\0' || std::isspace((unsigned char) raw[0]) || errno != 0 || end == raw || *end != '\0' ||
                x < 1 || x > 256) {
                std::fprintf(stderr, "strata-poly: --shared-prefix-slots %s: expected an integer in 1..256\n", raw);
                return 2;
            }
            cache.o.auto_prefix_slots = (int) x;
        }
        else if (a == "--shared-prefix-dir") cache.shared_prefix_dir = val();
        else if (a == "--radix-prefix") cache.o.radix_prefix = true;
        else if (a == "--no-radix-prefix") cache.o.radix_prefix = false;
        else if (a == "--radix-fork-min") {
            const char* raw = val();
            char* end = nullptr;
            errno = 0;
            const long long x = std::strtoll(raw, &end, 10);
            if (errno != 0 || end == raw || *end != '\0' || x < 1 || x > (1LL << 24)) {
                std::fprintf(stderr, "strata-poly: --radix-fork-min %s: expected a positive integer >= 1\n", raw);
                return 2;
            }
            cache.o.radix_fork_min = x;
        }
        else if (a == "--no-gpu-experts") o.gpu_experts = false;
        else if (a == "--any-node") o.stay_near = false;
        else if (a == "--pin-workers") o.pin_workers = val();
        else if (a == "--lock-experts") o.lock_experts = true;
        else if (a == "--cold-lut") o.cold_lut = true;
        else if (a == "--cold-lut-cache") o.cold_lut_cache = val();
        else if (a == "--cold-q2-lut") o.cold_q2_lut = true;
        else if (a == "--trace-events") want_trace_events = true;
        else if (a == "--no-graphs") o.graphs = false;
        else if (a == "--kv-whole") o.kv_grow = false;
        else if (a == "--kv-resident") o.kv_resident = std::atoi(val());
        else if (a == "--kv-block-cache") {   // a switch; the size is optional: --kv-block-cache or --kv-block-cache 8192
            o.kv_block_cache = kDefaultBlockCache;
            if (i + 1 < argc && argv[i + 1][0] >= '0' && argv[i + 1][0] <= '9') o.kv_block_cache = std::atoi(argv[++i]);
        }
        else if (a == "--kv-block-stage-above") {
            const char* v = val();
            char* end = nullptr;
            const long n = std::strtol(v, &end, 10);
            if (end == v || *end != 0 || n < 0 || n > 0x7fffffff) {
                std::fprintf(stderr, "strata-poly: --kv-block-stage-above N needs N >= 0 (tokens), got '%s'\n", v);
                return 2;
            }
            kv_block_stage_arg = (int) n;
        }
        else if (a == "--basinkv" || a == "--kv-sparse") o.basinkv = true;
        else if (a == "--basinkv-resident") o.basinkv_resident = std::atoi(val());
        else if (a == "--basinkv-cap") o.basinkv_cap = std::atoi(val());
        else if (a == "--basinkv-index") o.basinkv_index = val();
        else if (a == "--basinkv-kv-quant") o.basinkv_kv_quant = val();
        else if (a == "--basinkv-hot-quant") o.basinkv_hot_quant = val();
        else if (a == "--basinkv-qsa") o.basinkv_qsa = true;
        else if (a == "--basinkv-paged") o.basinkv_pool_mib = -1;
        else if (a == "--basinkv-pool-mib") {
            try {
                o.basinkv_pool_mib = strata::poly::basinkv_parse_pool_mib(val());
            } catch (const std::invalid_argument& e) {
                std::fprintf(stderr, "strata-poly: %s\n", e.what());
                return 2;
            }
        }
        else if (a == "--basinkv-alpha") {
            const char* raw = val();
            char* end = nullptr;
            const float x = std::strtof(raw, &end);
            if (end == raw || *end != '\0' || !std::isfinite(x) || (x >= 0.f && x > 1.f)) {
                std::fprintf(stderr, "strata-poly: --basinkv-alpha %s: expected < 0 (auto) or [0, 1]\n", raw);
                return 2;
            }
            o.basinkv_alpha = x;
        }
        else if (a == "--basinkv-beta") {
            const char* raw = val();
            char* end = nullptr;
            const float x = std::strtof(raw, &end);
            if (end == raw || *end != '\0' || !std::isfinite(x) || x < 0.f) {
                std::fprintf(stderr, "strata-poly: --basinkv-beta %s: expected a finite number >= 0\n", raw);
                return 2;
            }
            o.basinkv_beta = x;
        }
        else if (a == "--ple-direct") { o.ple_direct = 1; o.ple_direct_explicit = true; }
        else if (a == "--ple-mmap") { o.ple_direct = 0; o.ple_direct_explicit = true; }
        else if (a == "--ple-gguf") o.ple_gguf = val();
        else if (a == "--kv") {
            const std::string fmt = val();
            if (fmt == "fp16") o.kv_format = KvFmt::kFp16;
            else if (fmt == "q8_0") o.kv_format = KvFmt::kQ8_0;
            else if (fmt == "q4_0") o.kv_format = KvFmt::kQ4_0;
            else if (fmt == "int8") o.kv_format = KvFmt::kInt8;
            else if (fmt == "int8k") o.kv_format = KvFmt::kInt8K;
            else if (fmt == "fp8") o.kv_format = KvFmt::kFp8;
            else if (fmt == "nvfp4" || fmt == "fp4") o.kv_format = KvFmt::kNvfp4;
            else if (fmt == "k8v4") o.kv_format = KvFmt::kK8V4;
            else {
                std::fprintf(stderr, "strata-poly: --kv %s: unknown format (use fp16, q8_0, q4_0, k8v4, nvfp4, int8, int8k or fp8)\n",
                             fmt.c_str());
                std::exit(2);
            }
            out.kv_explicit = true;
        }
        else if (a == "--window") o.window = std::atoi(val());
        else if (a == "--lookup") lookup = std::atoi(val());
        else if (a == "--partial-window") o.partial_window = std::atoi(val());
        else if (a == "--no-draft") o.draft = false;
        else if (a == "--draft-model" || a == "--dflash2") o.draft_model = val();
        else if (a == "--dmtp") o.dmtp_dir = val();
        else if (a == "--dmtp-weights") {
            std::string wf = val();
            for (char& c : wf) c = (char) std::tolower((unsigned char) c);
            if (wf != "auto" && wf != "nvfp4" && wf != "q8" && wf != "bf16") {
                std::fprintf(stderr, "strata-poly: --dmtp-weights %s: expected auto, nvfp4, q8, or bf16\n", wf.c_str());
                return 2;
            }
            o.dmtp_weights = wf;
        }
        else if (a == "--dmtp-full-window") {
            const char* raw = val();
            if (std::strcmp(raw, "auto") == 0) {
                o.dmtp_full_window = -1;
            } else {
                char* end = nullptr;
                const long n = std::strtol(raw, &end, 10);
                if (end == raw || *end != '\0' || n < 0 || n > (1L << 24)) {
                    std::fprintf(stderr, "strata-poly: --dmtp-full-window %s: expected auto or an integer >= 0\n", raw);
                    return 2;
                }
                o.dmtp_full_window = (int) n;
            }
        }
        else if (a == "--dmtp-conf-cut") {
            const char* raw = val();
            if (std::strcmp(raw, "auto") == 0) {
                o.dmtp_conf_cut = -1.f;
            } else if (std::strcmp(raw, "off") == 0 || std::strcmp(raw, "none") == 0) {
                o.dmtp_conf_cut = 0.f;
            } else {
                char* end = nullptr;
                const float x = std::strtof(raw, &end);
                if (end == raw || *end != '\0' || !std::isfinite(x) || x < 0.f || x > 1.f) {
                    std::fprintf(stderr, "strata-poly: --dmtp-conf-cut %s: expected auto, off, or a float in [0, 1]\n",
                                 raw);
                    return 2;
                }
                o.dmtp_conf_cut = x;
            }
        }
        else if (a == "--dflash2-conf-cut") {
            const char* raw = val();
            std::string lo(raw);
            for (char& c : lo) c = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
            if (lo == "auto" || lo == "on") {
                o.dflash2_conf_cut = -1.f;
            } else if (lo == "off" || lo == "0") {
                o.dflash2_conf_cut = 0.f;
            } else {
                char* end = nullptr;
                const float x = std::strtof(raw, &end);
                if (end == raw || *end != '\0' || !std::isfinite(x) || std::signbit(x) || x < 0.f || x > 1.f) {
                    std::fprintf(stderr,
                                 "strata-poly: --dflash2-conf-cut %s: expected auto, on, off, or a float in [0, 1]\n",
                                 raw);
                    return 2;
                }
                o.dflash2_conf_cut = (x == 0.f) ? 0.f : x;
            }
        }
        else if (a == "--expert-swaps") o.expert_swaps = std::atoi(val());
        else if (a == "--swap-adaptive") o.swap_adaptive = true;
        else if (a == "--ram-experts-mib") { o.ram_experts_mib = std::atoll(val()); out.ram_experts_explicit = true; }
        else if (a == "--pool-uncached") { o.pool_uncached = true; o.pool_uncached_explicit = true; }
        else if (a == "--no-pool-uncached") { o.pool_uncached = false; o.pool_uncached_explicit = true; }
        else if (a == "--tail-skip") o.tail_skip = std::atoi(val());
        else if (a == "--defer-rank") {
            const std::string v = val();
            o.defer_rank = (v == "off" || v == "none") ? -1 : std::atoi(v.c_str());
        }
        else if (a == "--route-top") o.route_top = std::atoi(val());
        else if (a == "--attn-requant") {
            // off / none: the file's types, so a flag appended to a run config can undo setup's q5_k
            std::string t = val(), low = t;
            for (char& c : low) c = (char) std::tolower((unsigned char) c);
            o.attn_requant = (low == "off" || low == "none") ? std::string() : t;
        }
        else if (a == "--dense-requant") {
            std::string low = val();
            for (char& c : low) c = (char) std::tolower((unsigned char) c);
            o.dense_requant = (low == "off" || low == "none") ? std::string() : low;
        }
        else if (a == "--loop-bf16") o.loop_bf16 = true;
        else if (a == "--no-loop-bf16") o.loop_bf16 = false;
        else if (a == "--loopcd-hidden") {
            const char* raw = val();
            char* end = nullptr;
            const float x = std::strtof(raw, &end);
            if (end == raw || *end != '\0' || !std::isfinite(x) || x < 0.f || x > 1.f) {
                std::fprintf(stderr, "strata-poly: --loopcd-hidden %s: expected a number from 0 to 1\n", raw);
                std::exit(2);
            }
            o.loopcd_hidden = x;
            o.loopcd_set = true;
        }
        else if (a == "--loop-adapter") o.loop_adapter = val();
        else if (a == "--loop-passes" || a == "--loop-depth") o.loop_passes = std::atoi(val());
        else if (a == "--loopcd-ref") o.loopcd_ref = val();
        else if (a == "--prompt-int8") o.prompt_int8 = 1;
        else if (a == "--no-prompt-int8") o.prompt_int8 = 0;
        else if (a == "--skip-weight") o.skip_weight = (float) std::atof(val());
        else if (a == "--prefill-skip-weight") {
            const char* raw = val();
            char* end = nullptr;
            const float x = std::strtof(raw, &end);
            if (end == raw || *end != '\0' || !std::isfinite(x) ||
                !(x == -1.f || (x >= 0.f && x < 1.f))) {
                std::fprintf(stderr,
                             "strata-poly: --prefill-skip-weight %s: expected -1 (default) or a finite number in [0, 1)\n",
                             raw);
                return 2;
            }
            o.prefill_skip_weight = x;
        }
        else if (a == "--gpu-skip-weight") {
            const char* raw = val();
            char* end = nullptr;
            const float x = std::strtof(raw, &end);
            if (end == raw || *end != '\0' || !std::isfinite(x) || x < 0.f || x >= 1.f) {
                std::fprintf(stderr, "strata-poly: --gpu-skip-weight %s: expected a number in [0, 1)\n", raw);
                std::exit(2);
            }
            o.gpu_skip_weight = x;
        }
        else if (a == "--gpu-route-top") {
            const char* raw = val();
            char* end = nullptr;
            const long x = std::strtol(raw, &end, 10);
            if (end == raw || *end != '\0' || x < 0 || x > INT_MAX) {
                std::fprintf(stderr, "strata-poly: --gpu-route-top %s: expected a non-negative integer\n", raw);
                std::exit(2);
            }
            o.gpu_route_top = (int) x;
        }
        else if (a == "--gpu-skip-min") {
            const char* raw = val();
            char* end = nullptr;
            const long x = std::strtol(raw, &end, 10);
            if (end == raw || *end != '\0' || x < 1 || x > INT_MAX) {
                std::fprintf(stderr, "strata-poly: --gpu-skip-min %s: expected an integer >= 1\n", raw);
                std::exit(2);
            }
            o.gpu_skip_min = (int) x;
        }
        else if (a == "--tail-renorm") o.tail_renorm = true;
        else if (a == "--no-tail-renorm") o.tail_renorm = false;
        else if (a == "--cache-bias") o.cache_bias = (float) std::atof(val());
        else if (a == "--cache-bias-from-rank") o.cache_bias_from_rank = std::atoi(val());
        else if (a == "--consensus-bias") o.consensus_bias = (float) std::atof(val());
        else if (a == "--prefill-cache-bias") {
            const char* raw = val();
            char* end = nullptr;
            const float x = std::strtof(raw, &end);
            if (end == raw || *end != '\0' || !std::isfinite(x) || x < 0.f || x > 16.f) {
                std::fprintf(stderr, "strata-poly: --prefill-cache-bias %s: expected a finite number in [0, 16]\n", raw);
                return 2;
            }
            o.prefill_cache_bias = x;
        }
        else if (a == "--prefill-cache-bias-max") {
            const char* raw = val();
            char* end = nullptr;
            const long x = std::strtol(raw, &end, 10);
            if (end == raw || *end != '\0' ||
                (x != 0 && (x < Engine::kPrefillBiasMinTokens || x > Engine::kPrefillBiasMaxTokens))) {
                std::fprintf(stderr,
                             "strata-poly: --prefill-cache-bias-max %s: expected 0 (unlimited) or an integer in %d..%d\n",
                             raw, Engine::kPrefillBiasMinTokens, Engine::kPrefillBiasMaxTokens);
                return 2;
            }
            o.prefill_cache_bias_max = (int) x;
        }
        else if (a == "--prefill-prefetch") o.prefill_prefetch = true;
        else if (a == "--layer-split") o.layer_split = val();
        else if (a == "--expert-gpu") o.expert_gpu = std::atoi(val());
        else if (a == "--expert-gpu-reserve-mib") o.expert_gpu_reserve_mib = std::atoi(val());
        else if (a == "--batch" || a == "--slots") o.batch = std::atoi(val());
        else if (a == "--gpu-resident-slots") {
            const char* raw = val();
            if (std::strcmp(raw, "auto") == 0) {
                cache.gpu_resident_slots = -1;
            } else {
                char* end = nullptr;
                const long x = std::strtol(raw, &end, 10);
                if (end == raw || *end != '\0' || x < 1 || x > 17) {
                    std::fprintf(stderr, "strata-poly: --gpu-resident-slots %s: expected auto or an integer in 1..17\n",
                                 raw);
                    return 2;
                }
                cache.gpu_resident_slots = (int) x;
            }
        }
        else if (a == "--batch-mtp") {
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                const char* raw = argv[++i];
                BatchMtpMode m = BatchMtpMode::kOff;
                if (!parse_batch_mtp_mode(raw, m)) {
                    std::fprintf(stderr, "strata-poly: --batch-mtp %s: expected off, on, or auto\n", raw);
                    return 2;
                }
                o.batch_mtp_mode = m;
                o.batch_mtp = m != BatchMtpMode::kOff;
            } else {
                o.batch_mtp_mode = BatchMtpMode::kOn;
                o.batch_mtp = true;
            }
        } else if (a.rfind("--batch-mtp=", 0) == 0) {
            const std::string raw = a.substr(12);
            BatchMtpMode m = BatchMtpMode::kOff;
            if (!parse_batch_mtp_mode(raw, m)) {
                std::fprintf(stderr, "strata-poly: --batch-mtp=%s: expected off, on, or auto\n", raw.c_str());
                return 2;
            }
            o.batch_mtp_mode = m;
            o.batch_mtp = m != BatchMtpMode::kOff;
        } else if (a == "--batch-mtp-max-seqs") {
            const char* raw = val();
            char* end = nullptr;
            const long n = std::strtol(raw, &end, 10);
            if (end == raw || *end != '\0' || n < 1 || n > 16) {
                std::fprintf(stderr, "strata-poly: --batch-mtp-max-seqs %s: expected integer in 1..16\n", raw);
                return 2;
            }
            o.batch_mtp_max_seqs = (int) n;
        } else if (a == "--batch-mtp-min-hit") {
            const char* raw = val();
            char* end = nullptr;
            const float x = std::strtof(raw, &end);
            if (end == raw || *end != '\0' || !std::isfinite(x) || x < 0.f || x > 1.f) {
                std::fprintf(stderr, "strata-poly: --batch-mtp-min-hit %s: expected finite float in [0, 1]\n", raw);
                return 2;
            }
            o.batch_mtp_min_hit = x;
        } else if (a == "--snap-dtype") {
            const char* raw = val();
            SnapDtype dt = SnapDtype::kF32;
            if (!parse_snap_dtype(raw, dt)) {
                std::fprintf(stderr, "strata-poly: --snap-dtype %s: expected f32, fp16, or bf16\n", raw);
                return 2;
            }
            o.snap_dtype = dt;
        } else if (a == "--draft-cache-boost") {
            const char* raw = val();
            char* end = nullptr;
            const float x = std::strtof(raw, &end);
            if (end == raw || *end != '\0' || !std::isfinite(x) || x < 1.f || x > 16.f) {
                std::fprintf(stderr, "strata-poly: --draft-cache-boost %s: expected finite float in [1, 16]\n", raw);
                return 2;
            }
            o.draft_cache_boost = x;
            o.draft_cache_boost_explicit = true;
        } else {
            cli_handled = false;
        }
        if (cli_handled) continue;
        if (a == "--check-batch") check = std::atoi(val());
        else if (a == "--check-stagger") stagger = true;
        else if (a == "--draft-vocab") o.draft_vocab = std::atoi(val());
        else if (a == "--draft-vocab-file") o.draft_vocab_file = val();
        else if (a == "--draft-head-q4") o.draft_head_q4 = true;
        else if (a == "--hc-fp8") o.hc_fp8 = true;
        else if (a == "--no-hc-fp8") o.hc_fp8 = false;
        else if (a == "--draft-screen") want_draft_screen = true;
        else if (a == "--mtp-window") req_mtp_window = std::atoi(val());
        else if (a == "--leviathan") want_leviathan = true;
        else if (a == "--stochastic-mtp") {
            want_stochastic_mtp = true;
            want_leviathan = true;
        }
        else if (a == "--no-stochastic-mtp") want_stochastic_mtp = false;
        else if (a == "--draw-temp") {
            const char* raw = val();
            char* end = nullptr;
            const float x = std::strtof(raw, &end);
            if (end == raw || *end != '\0' || !std::isfinite(x) || x < 0.f) {
                std::fprintf(stderr, "strata-poly: --draw-temp %s: expected a finite number >= 0\n", raw);
                return 2;
            }
            draw_temp_scale = x;
            draw_temp_explicit = true;
        }
        else if (a == "--batch-mtp-cap") batch_mtp_cap = std::max(0, std::atoi(val()));
        else if (a == "--prompt-batch") { o.prompt_batch = std::atoi(val()); o.prompt_batch_explicit = true; }
        else if (a == "--stage-mib") o.stage_mib = std::atoi(val());
        else if (a == "--stage-fit") { o.stage_fit = true; o.stage_fit_explicit = true; }
        else if (a == "--no-stage-fit") { o.stage_fit = false; o.stage_fit_explicit = true; }
        else if (a == "--moe-agg") { o.moe_agg = true; o.moe_agg_explicit = true; }
        else if (a == "--no-moe-agg") { o.moe_agg = false; o.moe_agg_explicit = true; }
        else if (a == "--stage-ahead") o.stage_ahead = std::atoi(val());
        else if (a == "--stage-ring") {
            o.stage_ring = std::atoi(val()) != 0;
            o.stage_ring_explicit = true;
        }
        else if (a == "--stage-next") o.stage_next = std::atoi(val()) != 0;
        else if (a == "--stage-read-mib") o.stage_read_mib = std::atoi(val());
        else if (a == "--cpu-share") o.cpu_share = (float) std::atof(val());
        else if (a == "--prompt-cache") {
            cache.o.checkpoints = std::atoi(val());
            prompt_cache_explicit = true;
        }
        else if (a == "--prompt-cache-every") {
            cache.o.every = std::atoll(val());
            prompt_cache_every_explicit = true;
        }
        else if (a == "--conversation-cache-mib") {
            const std::string v = val();
            cache.park_auto = v == "auto";
            cache.o.park_mib = cache.park_auto ? 0 : std::atoll(v.c_str());
        }
        else if (a == "--conversation-cache-slots") cache.o.park_slots = std::atoi(val());
        else if (a == "--conversation-cache-min-tokens") cache.o.park_min = std::atoll(val());
        else if (a == "--conversation-cache-min-free-mib") cache.min_free_mib = std::atoll(val());
        else if (a == "--conversation-cache-disk-dir") cache.o.disk_dir = val();
        else if (a == "--conversation-cache-disk-mib") {
            const int64_t m = std::atoll(val());
            cache.o.disk_mib = m;
            cache.conv_cache_disk_mib = m;
        }
        else if (a == "--conversation-cache-disk-queue-mib") cache.o.disk_queue_mib = std::atoll(val());
        else if (a == "--conversation-cache-disk-min-tokens") cache.o.disk_min_tokens = std::atoll(val());
        else if (a == "--conversation-cache-prefault-mib") cache.o.prefault_mib = std::atoll(val());
        else if (a == "--checkpoint-dtype") {
            const char* raw = val();
            CheckpointDtype dt = CheckpointDtype::kF32;
            if (!parse_checkpoint_dtype(raw, dt)) {
                std::fprintf(stderr, "strata-poly: --checkpoint-dtype %s: expected f32, bf16, or q8_0\n", raw);
                return 2;
            }
            o.checkpoint_dtype = dt;
        }
        else if (a == "--park-checkpoints") cache.o.park_checkpoints = std::atoi(val());
        else if (a == "--conversation-cache-dir") cache.conv_cache_dir = val();
        else if (a == "--dump-layers") o.dump = true;
        else if (a == "--images") images = val();
        else if (a == "--image-pad") image_pad = std::atoi(val());
        else if (a == "--top-probs") top_probs = std::atoi(val());
        else if (a == "--max-new") max_new = std::atoll(val());
        else if (a == "--no-grammar") want_grammar = false;
        else if (a == "--json-schema") cli_json_schema = val();
        else if (a == "--json-object") cli_json_object = true;
        else if (a == "--grammar-trigger") cli_grammar_trigger = val();
        else if (a == "--temperature") s.temperature = std::strtof(val(), nullptr);
        else if (a == "--top-k") s.top_k = std::atoi(val());
        else if (a == "--top-p") s.top_p = std::strtof(val(), nullptr);
        else if (a == "--min-p") s.min_p = std::strtof(val(), nullptr);
        else if (a == "--seed") s.seed = std::strtoull(val(), nullptr, 10);
        else if (a == "--tokens" || a == "--eos-ids" || a == "--follow") {
            // @FILE: the list is that file's text (a long prompt's list outgrows Windows' 32K command line)
            std::string v = val();
            if (v.size() > 1 && v[0] == '@') {
                std::ifstream f(v.substr(1));
                v.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
                while (!v.empty() && (v.back() == '\n' || v.back() == '\r' || v.back() == ' ')) v.pop_back();
            }
            if (!parse_ids(v.c_str(), a == "--tokens" ? ids : a == "--eos-ids" ? eos : follow)) {
                std::fprintf(stderr, "strata-poly: %s takes token ids separated by commas\n", a.c_str());
                return 2;
            }
        } else {
            if (a == "--help" || a == "-h") {
                usage();
                return 2;
            }
            std::fprintf(stderr, "strata-poly: unknown option %s (run with --help to list supported options)\n", a.c_str());
            return 2;
        }
    }
    if (o.model.empty() || (!want_serve && ids.empty()) || max_new < 1) {
        if (argc <= 1) {
            usage();
            return 2;
        }
        if (o.model.empty()) {
            std::fprintf(stderr, "strata-poly: missing --model FILE.gguf (run with --help for usage)\n");
        } else if (!want_serve && ids.empty()) {
            std::fprintf(stderr, "strata-poly: pass --serve or --tokens ID,ID,... (run with --help for usage)\n");
        } else {
            std::fprintf(stderr, "strata-poly: --max-new must be at least 1\n");
        }
        return 2;
    }
    if (o.batch < 0 || o.batch > 64 || check < 0 || check > o.batch || (check > 0 && (int) ids.size() <= check)) {
        std::fprintf(stderr, "strata-poly: --batch takes 0 to 64, and --check-batch at most --batch prompts, each "
                             "with tokens left of --tokens\n");
        return 2;
    }
    if (!o.draft) {
        o.draft_model.clear();
        o.dmtp_dir.clear();
    }
    if (want_draft_screen) {
#ifdef _WIN32
        _putenv_s("STRATA_POLY_DRAFT_SCREEN", "1");
#else
        setenv("STRATA_POLY_DRAFT_SCREEN", "1", 1);
#endif
        // Under the universal 2-bit shortlist head, bind the full target vocab (248K) automatically for DFlash2
        // unless the user explicitly passed --draft-vocab / --draft-vocab-file / --draft-head-q4.
        auto ends_gguf = [](const std::string& p) {
            if (p.size() < 5) return false;
            std::string tail = p.substr(p.size() - 5);
            for (char& c : tail) c = (char) std::tolower((unsigned char) c);
            return tail == ".gguf";
        };
        if (!o.draft_model.empty() && o.dmtp_dir.empty() && !ends_gguf(o.draft_model) && !o.draft_head_q4 &&
            o.draft_vocab < 0 && o.draft_vocab_file.empty()) {
            o.draft_vocab = 0;
        }
    }
#if defined(__linux__) && defined(PR_SET_PTRACER) && defined(PR_SET_PTRACER_ANY)
    if (want_trace_events) (void) prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY, 0, 0, 0);
#endif
    // --check-batch: K sequences growing together would take VRAM from the expert cache that the single runs had,
    // and an expert moved to the CPU rounds differently (issue 55).  Their attention rows get VRAM at load instead.
    // The cache moves between prompts too, --expert-swaps 0 or not: it takes a prompt's buffers between reads
    // (Engine::lend_prompt()), and a long read takes them and a wider staging buffer back.  So the split is frozen
    // for the run, and a prompt's experts go to the CPU by no share of the time it took (--cpu-share 0): with them,
    // Qwen3.6 UD-Q3_K_M at 12 GiB wrote 1 to 47 of 64 tokens as alone, poly.10 64 of 64; frozen, 64 of 64.
    if (check > 0) {
        o.kv_grow = false;
        o.freeze_experts = true;
        o.cpu_share = 0;
    }
    if (o.kv_block_cache > 0 || kv_block_stage_arg >= 0) {
        // The block cache has its own ring, like --basinkv has its own hot slab: --kv-resident keeps its meaning, so the two
        // are not combined.
        if (o.kv_resident > 0) {
            std::fprintf(stderr, "strata-poly: --kv-block-cache and --kv-block-stage-above cannot be combined with --kv-resident "
                                 "(the block cache has its own ring)\n");
            return 2;
        }
        if (o.basinkv) {
            std::fprintf(stderr, "strata-poly: --kv-block-cache and --kv-block-stage-above cannot be combined with --basinkv "
                                 "(both manage the attention cache)\n");
            return 2;
        }
        if (o.kv_block_cache <= 0) {
            std::fprintf(stderr, "strata-poly: --kv-block-stage-above N needs --kv-block-cache\n");
            return 2;
        }
        if (o.kv_block_cache < 1024 || o.kv_block_cache % 32 != 0 || o.kv_block_cache > (1 << 20)) {
            std::fprintf(stderr, "strata-poly: --kv-block-cache N needs N to be a multiple of 32, at least 1,024 and at most 1,048,576 (default %d)\n",
                         kDefaultBlockCache);
            return 2;
        }
        o.kv_stage_above = kv_block_stage_arg >= 0 ? kv_block_stage_arg : kDefaultStageAbove;
        if (!o.kv_grow) {
            std::fprintf(stderr, "strata-poly: --kv-whole takes precedence over --kv-block-cache (caches fully resident in VRAM); "
                                 "--kv-block-cache and --kv-block-stage-above are off\n");
            o.kv_block_cache = o.kv_stage_above = 0;
        } else {
#if defined(STRATA_GPU_METAL)
            const bool metal_fmt_ok =
                o.kv_format == KvFmt::kNvfp4 || o.kv_format == KvFmt::kQ8_0 || o.kv_format == KvFmt::kFp16 ||
                (o.batch > 0 && o.kv_format == KvFmt::kAuto) ||
                (!out.auto_profile.empty() && o.kv_format == KvFmt::kAuto);
            if (!metal_fmt_ok) {
                if (o.kv_format == KvFmt::kAuto) {
                    std::fprintf(stderr, "strata-poly: --kv-block-cache on Metal requires an explicit --kv format (fp16, q8_0 or nvfp4)\n");
                } else if (o.kv_format == KvFmt::kK8V4 || o.kv_format == KvFmt::kQ4_0) {
                    std::fprintf(stderr, "strata-poly: --kv-block-cache on Metal needs --kv nvfp4, q8_0 or fp16 "
                                         "(k8v4 and q4_0 block-cache offload are CUDA/HIP only)\n");
                } else {
                    std::fprintf(stderr, "strata-poly: --kv-block-cache on Metal needs --kv nvfp4, q8_0 or fp16 "
                                         "(the other KV formats are not supported)\n");
                }
                return 2;
            }
#else
            if (o.kv_format != KvFmt::kQ8_0 && o.kv_format != KvFmt::kQ4_0 && o.kv_format != KvFmt::kK8V4 &&
                o.kv_format != KvFmt::kFp16 && o.kv_format != KvFmt::kNvfp4) {
                std::fprintf(stderr, "strata-poly: --kv-block-cache needs --kv fp16, q8_0, q4_0, k8v4 or nvfp4 (the other KV formats are not supported)\n");
                return 2;
            }
#endif
#if defined(STRATA_GPU_METAL)
            o.kv_block_bypass = strata::poly::parse_qwen4_hk_bypass_env(
                strata::poly::env::env_str("STRATA_QWEN4_HK_BYPASS"), o.kv_block_bypass);
#endif
            if (o.batch > 0) {
                // Multi-sequence host-KV runs permanently in ring + shared block cache mode (no staged demote/promote);
                // Engine::load() validates architecture/backend support via supports_batch_hostkv().
                o.kv_stage_above = 0;
                o.kv_resident = Engine::kBatchBlockRing;
            } else {
                // kv_resident counts every row the attention arrays hold in VRAM: the ring, then the cache and its bypass
                o.kv_resident = kBlockRing + 4 * (o.kv_block_cache + o.kv_block_bypass);
            }
        }
    }
    if (!o.kv_grow && o.kv_resident > 0) {
        std::fprintf(stderr, "strata-poly: --kv-whole takes precedence over --kv-resident (caches fully resident in VRAM)\n");
        o.kv_resident = 0;
    }
    if (o.batch > 0 && o.kv_resident > 0 && o.kv_block_cache == 0) {
        std::fprintf(stderr, "strata-poly: --batch takes precedence over --kv-resident (caches resident in VRAM)\n");
        o.kv_resident = 0;
    }
#if defined(STRATA_GPU_METAL)
    if (o.kv_resident > 0 && o.kv_block_cache <= 0) {
        std::fprintf(stderr, "strata-poly: --kv-resident without --kv-block-cache is not supported on Metal unified memory\n");
        return 2;
    }
#endif
    // over --tail-skip, as Strata's engine reads it: =0 turns a model's default off
    if (const char* v = strata::poly::env::env_str("STRATA_ROUTE_TAIL_SKIP")) o.tail_skip = std::atoi(v);
    if (const char* v = strata::poly::env::env_nonempty_str("STRATA_DEFER_RANK")) {
        const std::string s(v);
        o.defer_rank = (s == "off" || s == "none") ? -1 : std::atoi(v);
    }
    const long long most = 1LL << 24;   // MiB: 16 TiB
    if (cache.o.checkpoints < 0 || cache.o.every < 0 || cache.o.park_mib < 0 || cache.o.park_mib > most ||
        cache.o.pin_mib < 0 || cache.o.pin_mib > most || cache.o.auto_prefix_mib < 0 || cache.o.auto_prefix_mib > most ||
        cache.o.radix_fork_min < 1 || cache.o.radix_fork_min > most ||
        cache.o.park_slots < 0 || cache.o.park_slots > 1024 || cache.o.park_min < 0 || cache.min_free_mib < 0 ||
        cache.min_free_mib > most || cache.o.disk_mib < 0 || cache.o.disk_mib > most ||
        cache.o.disk_queue_mib < 0 || cache.o.disk_queue_mib > most || cache.o.disk_min_tokens < 0 ||
        cache.o.prefault_mib < 0 || cache.o.prefault_mib > most) {
        std::fprintf(stderr, "strata-poly: a cache option is negative or too large\n");
        return 2;
    }
    if (cache.o.park_checkpoints < 0 || cache.o.park_checkpoints == 1 || cache.o.park_checkpoints > 64) {
        std::fprintf(stderr, "strata-poly: --park-checkpoints must be 0 (keep all) or 2..64\n");
        return 2;
    }
    if (!cache.shared_prefix_dir.empty() && cache.o.auto_prefix_mib <= 0) {
        std::fprintf(stderr, "strata-poly: --shared-prefix-dir requires --shared-prefix-mib > 0\n");
        return 2;
    }
    if (cache.conv_cache_dir.empty() && cache.o.disk_dir.empty() && cache.conv_cache_disk_mib > 0) {
        std::fprintf(stderr,
                     "strata-poly: --conversation-cache-disk-mib requires --conversation-cache-dir or "
                     "--conversation-cache-disk-dir\n");
        return 2;
    }
    if (cache.conv_cache_disk_mib < -1 || cache.conv_cache_disk_mib > most ||
        (!cache.conv_cache_dir.empty() && cache.conv_cache_disk_mib == 0)) {
        std::fprintf(stderr, "strata-poly: --conversation-cache-disk-mib must be positive (1..%lld)\n", most);
        return 2;
    }
    if (!cache.conv_cache_dir.empty() && cache.o.park_mib <= 0 && !cache.park_auto) {
        std::fprintf(stderr, "strata-poly: --conversation-cache-dir requires --conversation-cache-mib > 0 (or auto)\n");
        return 2;
    }

    if (want_serve && cache.o.checkpoints > 0 && cache.o.park_slots > 0 && cache.o.park_mib > 0) {
        o.conversation_cache_mib = cache.o.park_mib;
    }
    return 0;
}

static_assert(static_cast<int>(KvFmt::kAuto) == strata::poly::kAutoProfileKvAuto, "KvFmt::kAuto mismatch");
static_assert(static_cast<int>(KvFmt::kFp16) == strata::poly::kAutoProfileKvFp16, "KvFmt::kFp16 mismatch");
static_assert(static_cast<int>(KvFmt::kQ8_0) == strata::poly::kAutoProfileKvQ8_0, "KvFmt::kQ8_0 mismatch");
static_assert(static_cast<int>(KvFmt::kInt8) == strata::poly::kAutoProfileKvInt8, "KvFmt::kInt8 mismatch");
static_assert(static_cast<int>(KvFmt::kInt8K) == strata::poly::kAutoProfileKvInt8K, "KvFmt::kInt8K mismatch");
static_assert(static_cast<int>(KvFmt::kQ4_0) == strata::poly::kAutoProfileKvQ4_0, "KvFmt::kQ4_0 mismatch");
static_assert(static_cast<int>(KvFmt::kFp8) == strata::poly::kAutoProfileKvFp8, "KvFmt::kFp8 mismatch");
static_assert(static_cast<int>(KvFmt::kNvfp4) == strata::poly::kAutoProfileKvNvfp4, "KvFmt::kNvfp4 mismatch");
static_assert(static_cast<int>(KvFmt::kK8V4) == strata::poly::kAutoProfileKvK8V4, "KvFmt::kK8V4 mismatch");

int apply_cli_auto_profile(CliConfig& cli) {
    if (cli.auto_profile.empty()) return 0;
    Options& o = cli.opt;
    const strata::poly::ModelProbeResult probe =
        strata::poly::probe_model_file(o.model, o.shards, o.ple_gguf, strata::poly::compile_time_backend_name());
    if (!probe.valid_gguf) return 0;

    strata::poly::AutoProfileHostInfo host{};
    host.backend = strata::poly::compile_time_backend_name();
#if defined(_WIN32)
    host.is_windows = true;
#else
    host.is_windows = false;
#endif
    host.total_ram_bytes = strata::poly::probe_host_total_ram_bytes();
#if defined(STRATA_GPU_METAL)
    if (host.total_ram_bytes == 0) host.total_ram_bytes = Engine::metal_system_ram_bytes();
#endif
    if (const std::optional<uint64_t> avail = strata::core::available_host_bytes(); avail.has_value()) {
        host.avail_ram_bytes = *avail;
    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_NO_GPU)
    {
#if defined(STRATA_USE_HIP)
        // Skip integrated Ryzen iGPUs listed ahead of discrete cards (mirrors engine.cpp::device_ids()).
        int n_dev = 0;
        if (cudaGetDeviceCount(&n_dev) == cudaSuccess && n_dev > 0) {
            std::vector<strata::poly::device_pick::Dev> devs(static_cast<size_t>(n_dev));
            for (int di = 0; di < n_dev; ++di) {
                cudaDeviceProp prop{};
                if (cudaGetDeviceProperties(&prop, di) == cudaSuccess) {
                    devs[static_cast<size_t>(di)].arch = prop.gcnArchName;
                    devs[static_cast<size_t>(di)].integrated = prop.integrated != 0;
                } else {
                    (void) cudaGetLastError();
                }
            }
            const auto pk = strata::poly::device_pick::pick(devs, strata::poly::device_pick::env_selects_devices());
            if (!pk.ids.empty()) {
                if (cudaSetDevice(pk.ids[0]) != cudaSuccess) (void) cudaGetLastError();
            }
        } else {
            (void) cudaGetLastError();
        }
#endif
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            host.free_vram_bytes = static_cast<uint64_t>(free_b);
            host.total_vram_bytes = static_cast<uint64_t>(total_b);
        } else {
            (void) cudaGetLastError();
        }
    }
#endif

    strata::poly::AutoProfileExplicitFlags flags{};
    flags.kv_explicit = cli.kv_explicit;
    flags.metal_memory_explicit = cli.metal_memory_explicit;
    flags.ple_direct_explicit = o.ple_direct_explicit;
    flags.vram_reserve_explicit = cli.vram_reserve_explicit;
    flags.ram_experts_explicit = cli.ram_experts_explicit;

    strata::poly::AutoProfileOptions ap_opt{};
#if defined(STRATA_GPU_METAL)
    ap_opt.metal_balanced = o.metal_balanced;
#endif
    ap_opt.kv_format = static_cast<int>(o.kv_format);
    ap_opt.ple_direct = o.ple_direct;
    ap_opt.vram_reserve_mib = o.vram_reserve_mib;
    ap_opt.ram_experts_mib = o.ram_experts_mib;
    ap_opt.batch = o.batch;
    ap_opt.basinkv = o.basinkv;
    ap_opt.kv_grow = o.kv_grow;
    ap_opt.kv_block_cache = o.kv_block_cache;

    const strata::poly::AutoProfileDecision dec =
        strata::poly::apply_auto_profile(cli.auto_profile, probe, host, flags, ap_opt);
    if (!dec.ok) {
        std::fprintf(stderr, "strata-poly: %s\n", dec.error.c_str());
        return 2;
    }
    if (dec.applied) {
#if defined(STRATA_GPU_METAL)
        o.metal_balanced = ap_opt.metal_balanced;
#endif
        o.kv_format = static_cast<KvFmt>(ap_opt.kv_format);
        o.ple_direct = ap_opt.ple_direct;
        o.vram_reserve_mib = ap_opt.vram_reserve_mib;
        o.ram_experts_mib = ap_opt.ram_experts_mib;
        std::string note_str;
        for (size_t ni = 0; ni < dec.notes.size(); ++ni) {
            if (ni > 0) note_str += ", ";
            note_str += dec.notes[ni];
        }
        std::fprintf(stderr, "strata-poly: --auto-profile %s (%s/%s): %s\n",
                     cli.auto_profile.c_str(), probe.arch.empty() ? "unknown" : probe.arch.c_str(),
                     host.backend.c_str(), note_str.empty() ? "defaults unchanged" : note_str.c_str());
    }
    return 0;
}

void log_loaded_summary(const Engine& engine, const Options& o, double load_ms) {
    std::fprintf(stderr, "strata-poly: loaded in %.1f s; %d of %d routed experts in VRAM (%.1f GiB), %d CPU threads\n",
                 load_ms / 1000.0, engine.cached_experts(), engine.total_experts(), engine.cached_gib(),
                 engine.threads());
    if (engine.ram_experts_mib() >= 0) {
        if (engine.pool_uncached()) {
            std::fprintf(stderr,
                         "strata-poly: %lld MiB of RAM for the %.1f GiB of experts outside VRAM "
                         "(uncached pool=%zu MiB, kept=0 MiB; GGUF pool reads use %s when available)\n",
                         (long long) engine.ram_experts_mib(), engine.outside_gib(), engine.pool_mib(),
#if defined(__APPLE__)
                         "F_NOCACHE"
#else
                         "O_DIRECT"
#endif
            );
        } else {
            std::fprintf(stderr, "strata-poly: %lld MiB of RAM for the %.1f GiB of experts outside VRAM; the others "
                                 "come from the file cache when a token needs them (--ram-experts-mib, -1 for all)\n",
                         (long long) engine.ram_experts_mib(), engine.outside_gib());
        }
    }
    if (o.cache_bias > 0) {
        if (o.cache_bias_from_rank > 0)
            std::fprintf(stderr, "strata-poly: cache bias %.2f from rank %d: Top-%d experts stay unbiased; "
                                 "tail slots k >= %d add %.2f for VRAM experts; weights stay unbiased softmax\n",
                         o.cache_bias, o.cache_bias_from_rank, o.cache_bias_from_rank, o.cache_bias_from_rank,
                         o.cache_bias);
        else
            std::fprintf(stderr, "strata-poly: cache bias %.2f: a token that comes a few at a time routes with %.2f "
                                 "added to the score of each expert in VRAM; the weights stay the router's own\n",
                         o.cache_bias, o.cache_bias);
    }
    if (o.consensus_bias > 0) {
        std::fprintf(stderr, "strata-poly: batch-consensus routing %.2f (from rank %d): in multi-row step() "
                             "(R >= 2, non-speculative), tail slots k >= %d bias C_forced cold experts by %.2f\n",
                     o.consensus_bias, o.cache_bias_from_rank, o.cache_bias_from_rank, o.consensus_bias);
    }
    if (o.skip_weight > 0)
        std::fprintf(stderr, "strata-poly: skip weight %.3f: an expert outside VRAM that every token of a window "
                             "weighs under %.1f%% of its experts' weight is left out (in place of --tail-skip)%s\n",
                     o.skip_weight, 100.0 * o.skip_weight, engine.tail_renorm() ? "; tail-renorm on" : "");
    if (o.prefill_skip_weight >= 0.f) {
        if (o.prefill_skip_weight > 0.f)
            std::fprintf(stderr,
                         "strata-poly: prefill skip weight %.3f: cold experts at rank >= 2 under %.1f%% weight "
                         "pruned on all batched prefills%s\n",
                         o.prefill_skip_weight, 100.0 * o.prefill_skip_weight,
                         o.tail_renorm ? "; tail-renorm on" : "");
        else
            std::fprintf(stderr, "strata-poly: prefill skip weight 0: prefill tail cold pruning disabled\n");
    }
    if (o.tail_skip > 0)
        std::fprintf(stderr, "strata-poly: tail skip %d: an expert outside VRAM that every token of a window ranks "
                             "at place %d or later among its experts is left out; STRATA_ROUTE_TAIL_SKIP=0 turns "
                             "it off%s\n",
                     o.tail_skip, o.tail_skip + 1, engine.tail_renorm() ? "; tail-renorm on" : "");
    else if (engine.tail_renorm() && o.route_top > 0)
        std::fprintf(stderr, "strata-poly: route top %d with tail-renorm on\n", o.route_top);
    if (o.defer_rank >= 0) {
        std::fprintf(stderr, "strata-poly: expert deferral rank %d: CPU-missed experts ranked >= %d in decode/"
                             "verify overlap asynchronously with the next layer (STRATA_DEFER_RANK=-1 turns it off)\n",
                     o.defer_rank, o.defer_rank);
        if (o.defer_rank == 0 && engine.cached_experts() < engine.total_experts())
            std::fprintf(stderr, "strata-poly: note: --defer-rank 0 omits rank-0 CPU expert output until the "
                                 "next layer; at low VRAM coverage this can alter strict tool/JSON formatting "
                                 "(prefer --defer-rank 1 for exact rank-0 routing)\n");
    }
    // Pages on another node than the threads are read at about two thirds of the speed.  The file cache puts a
    // page on the node of whatever read it first, so a file read back by something else lands on any.
    const bool far = engine.numa_share() > 0.0 && engine.numa_share() < 0.95;
    if (engine.numa_node() >= 0 && engine.numa_reason() == strata::poly::LinuxNumaReason::kGpuNode) {
        if (far)
            std::fprintf(stderr, "strata-poly: the CPU threads stay on NUMA node %d (the GPU's node; the experts' "
                                 "pages are spread across nodes, %.0f%% on the fullest)\n",
                         engine.numa_node(), 100.0 * engine.numa_share());
        else
            std::fprintf(stderr, "strata-poly: the CPU threads stay on NUMA node %d (the GPU's node)\n",
                         engine.numa_node());
    } else if (engine.numa_node() >= 0 && engine.numa_reason() == strata::poly::LinuxNumaReason::kPageCache) {
        std::fprintf(stderr, "strata-poly: the CPU threads stay on NUMA node %d, which has %.0f%% of the experts' "
                             "pages%s\n", engine.numa_node(), 100.0 * engine.numa_share(),
                     far ? "; the rest is read from another node, more slowly" : "");
    } else if (far) {
        std::fprintf(stderr, "strata-poly: the experts' pages are on several NUMA nodes, %.0f%% on the fullest; "
                             "the CPU reads the ones far from it more slowly\n", 100.0 * engine.numa_share());
    }
}

void finalize_post_load_config(const Engine& engine, CliConfig& cfg) {
    const Options& o = cfg.opt;
    CacheFlags& cache = cfg.cache;
    const bool want_serve = cfg.want_serve;
    const bool prompt_cache_explicit = cfg.prompt_cache_explicit;
    const bool prompt_cache_every_explicit = cfg.prompt_cache_every_explicit;
    std::vector<int32_t>& eos = cfg.eos;
    if (eos.empty())
        for (const char* key : {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id",
                                "tokenizer.ggml.eom_token_id"}) {
            const int64_t id = engine.meta_u(key, -1);
            if (id >= 0 && std::find(eos.begin(), eos.end(), (int32_t) id) == eos.end()) eos.push_back((int32_t) id);
        }
    // A fixed 8 GiB on a PC whose RAM the model's file already fills pushed that file out of the file cache.
    // Sized as Strata's engine sizes it (#3493); admit() still keeps min_free_mib free at every park.
    if (cache.park_auto && want_serve && cache.o.checkpoints > 0 && cache.o.park_slots > 0) {
        std::optional<uint64_t> free_b = strata::core::available_host_bytes();
#ifdef _WIN32
        // the card's experts' pages, let go to the standby list, as the RAM budget counts them (Engine::load())
        if (free_b) free_b = *free_b - std::min<uint64_t>(*free_b, engine.cached_file_bytes());
#endif
        cache.o.park_mib = strata::core::auto_conversation_cache_mib(free_b, cache.min_free_mib);
        if (cache.o.park_mib > 0)
            std::fprintf(stderr, "strata-poly: conversation cache sized from the free RAM: %lld MiB for up to %d "
                                 "parked conversations (--conversation-cache-mib N sets it, 0 turns it off)\n",
                         (long long) cache.o.park_mib, cache.o.park_slots);
        else
            std::fprintf(stderr, "strata-poly: conversation cache off: not enough free RAM to park conversations "
                                 "(--conversation-cache-mib N asks for one anyway)\n");
    }
#if defined(STRATA_GPU_METAL)
    const bool align_cache_every_default =
        strata::poly::metal_detail::metal_tier_defaults_now().align_cache_every;
#elif !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_HIP_GFX906) && \
    !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    const bool align_cache_every_default =
        strata::poly::cuda_detail::active_cuda_tier_defaults().align_cache_every ||
        ((strata::poly::nvfp4_prefill::enabled() || strata::poly::nvfp4_ada::active()) &&
         (o.prompt_batch > 2048 || engine.max_rows() > 2048));
#else
    const bool align_cache_every_default = false;
#endif
    cache.o.every = strata::poly::align_cache_every_for_max_rows(
        cache.o.every, engine.max_rows(), prompt_cache_every_explicit,
        strata::poly::PrefillSliceConfig::env_truthy("STRATA_POLY_ALIGN_CACHE_EVERY", align_cache_every_default));
#if defined(STRATA_GPU_METAL)
    const int radix_checkpoints_min_default =
        o.metal_optimize ? strata::poly::metal_detail::metal_tier_defaults_now().radix_checkpoints_min : 0;
#else
    const int radix_checkpoints_min_default = 0;
#endif
    cache.o.checkpoints = strata::poly::align_radix_checkpoints(
        cache.o.checkpoints, prompt_cache_explicit, cache.o.radix_prefix, radix_checkpoints_min_default);
    if (engine.sequences() <= 1 || !want_serve) {
        cache.o.gpu_resident_max = 1;
    } else if (cache.gpu_resident_slots >= 1) {
        cache.o.gpu_resident_max = std::clamp(cache.gpu_resident_slots, 1, engine.sequences());
    } else {
        const bool all_cached = engine.total_experts() == 0 || engine.cached_experts() >= engine.total_experts();
        bool auto_multi = false;
#if defined(__APPLE__)
        uint64_t total_ram_b = 0;
        size_t ram_len = sizeof(total_ram_b);
        if (sysctlbyname("hw.memsize", &total_ram_b, &ram_len, nullptr, 0) != 0) total_ram_b = 0;
        if (total_ram_b > (uint64_t(24) << 30) && (o.basinkv || !o.kv_grow || all_cached)) {
            auto_multi = true;
        }
#else
        const uint64_t vram_total_b = (uint64_t) std::max<int64_t>(engine.vram_total_mib(), 0) << 20;
        // 30 GiB threshold admits 32 GB discrete GPUs (which report ~31.8 GiB via cudaMemGetInfo) while excluding 24 GB GPUs.
        if (o.basinkv || !o.kv_grow || (all_cached && vram_total_b >= (uint64_t(30) << 30))) {
            auto_multi = true;
        }
#endif
        cache.o.gpu_resident_max = auto_multi ? engine.sequences() : 1;
    }
    if (cache.o.gpu_resident_max > 1) {
        std::fprintf(stderr,
                     "strata-poly: multi-resident GPU sequences: up to %d of %d sequences kept resident "
                     "(--gpu-resident-slots 1 disables)\n",
                     cache.o.gpu_resident_max, engine.sequences());
    }
#if defined(STRATA_GPU_METAL)
    {
        const auto tier_d = strata::poly::metal_detail::metal_tier_defaults_now();
        const char* rtm = strata::poly::env::env_nonempty_str("STRATA_POLY_RADIX_TAIL_MARK");
        if (!rtm && tier_d.radix_tail_mark) cache.o.radix_tail_mark = true;
        if (tier_d.prefix_zero_copy) cache.o.prefix_zero_copy = true;
    }
#endif
}

// --check-batch K: K prompts, the --tokens one without its first 0, 1, ... K-1 tokens, each answered greedily on
// its own and then all of them together in their own sequences (Engine::step()).  With --check-stagger the
// sequences differ in all but the model: sequence j's prompt is the first n >> 3 (K - 1 - j) tokens of --tokens' n
// (at least 16), it is read once the others have taken j * max_new / (2K) steps, and it writes max_new - j * max_new
// / K tokens, so that the last steps are the first sequence's alone.  Returns 1 when a token differs.
int check_batch(Engine& engine, const std::vector<int32_t>& ids, int k, long long max_new, bool stagger,
                int batch_mtp_cap) {
    using Clock = std::chrono::steady_clock;
    const auto ms_since = [](Clock::time_point t) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
    };
    const auto read = [&](const std::vector<int32_t>& p) {
        engine.reset();
        for (size_t i = 0; i < p.size(); i += (size_t) engine.max_rows()) {
            const int m = (int) std::min(p.size() - i, (size_t) engine.max_rows());
            engine.eval(p.data() + i, m, i + (size_t) m == p.size());
        }
        return (int32_t) strata::poly::most_likely(engine.logits(), engine.n_vocab());
    };
    std::vector<std::vector<int32_t>> want((size_t) k), got((size_t) k), prompt((size_t) k);
    std::vector<long long> wants((size_t) k, max_new), joins((size_t) k, 0);
    for (int j = 0; j < k; ++j) {
        if (!stagger) {
            prompt[(size_t) j].assign(ids.begin() + j, ids.end());
            continue;
        }
        const int shift = std::min(3 * (k - 1 - j), 63);   // (k of 23 or more would shift by 64 or more)
        const size_t n = std::min(ids.size(), std::max<size_t>(16, ids.size() >> shift));
        prompt[(size_t) j].assign(ids.begin(), ids.begin() + (std::ptrdiff_t) n);
        wants[(size_t) j] = max_new - j * max_new / k;
        joins[(size_t) j] = j * max_new / (2 * k);
    }
    std::vector<int32_t> next((size_t) k);
    for (int j = 0; j < k; ++j) {
        engine.bind(0);
        int32_t t = read(prompt[(size_t) j]);
        for (long long n = 0; n < wants[(size_t) j]; ++n) {
            want[(size_t) j].push_back(t);
            engine.eval(&t, 1, true);
            t = (int32_t) strata::poly::most_likely(engine.logits(), engine.n_vocab());
        }
    }
    // a sequence's prompt is read on its own sequence when it joins: before the first step, or between two steps of
    // the others
    double read_ms = 0;
    std::vector<bool> joined((size_t) k, false);
    const auto join = [&](long long step) {
        const Clock::time_point t0 = Clock::now();
        for (int j = 0; j < k; ++j)
            if (!joined[(size_t) j] && joins[(size_t) j] <= step) {
                engine.bind(j + 1);
                next[(size_t) j] = read(prompt[(size_t) j]);
                joined[(size_t) j] = true;
            }
        engine.bind(0);
        read_ms += ms_since(t0);
    };
    join(0);
    const Clock::time_point t1 = Clock::now();
    // --batch-mtp: each sequence guesses the token after its next one, a step checks the guesses, and a sequence
    // that has its max_new tokens leaves the steps.
    // Native batched DFlash2: multi-slot draft_slots() + fixed-graph {2,4,6,8} bucketing + RO verify.
    const bool guessing = engine.steps_guesses();
    const bool use_batch_df2 = !guessing && engine.batch_df2_active();
    const strata::poly::PolyDf2BucketConfig df2_cfg = [&] {
        const char* env_v = strata::poly::env::env_nonempty_str("STRATA_POLY_BATCH_DF2_BUCKETS");
#if defined(STRATA_USE_HIP)
        if (!env_v) env_v = "7,7,5,4,3,3,2,2";
#elif !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
        if (!env_v && engine.batch_df2_max_rows() > 31) env_v = "5,5,4,4,3,3,3,3";
#endif
        return strata::poly::parse_poly_df2_buckets(env_v, /*default_on=*/true);
    }();
    const bool use_fixed_graph = strata::poly::poly_batch_fixed_graph_enabled();
    long long steps = 0, offered = 0, right = 0;
    std::vector<int> live, kept, draft_live;
    std::vector<int32_t> feed, guess, draft_feed, draft_out;
    std::vector<size_t> draft_idx;
    std::vector<std::array<int32_t, strata::poly::DFlash2Drafter::kMaxBlockDrafts>> slot_df2_d((size_t) k);
    std::vector<int> slot_df2_n((size_t) k, 0);
    std::vector<int64_t> slot_pos((size_t) k, 0);
    for (int j = 0; j < k; ++j) slot_pos[(size_t) j] = (int64_t) prompt[(size_t) j].size();
    size_t rr = 0;
    long long tokens = 0;
    while (true) {
        if (stagger) join(steps);
        live.clear();
        feed.clear();
        guess.clear();
        for (int j = 0; j < k; ++j)
            if (joined[(size_t) j] && (long long) got[(size_t) j].size() < wants[(size_t) j]) {
                live.push_back(j + 1);
                feed.push_back(next[(size_t) j]);
            }
        if (live.empty()) break;
        const int max_batch_slots = engine.batch_df2_max_slots();
        if (use_batch_df2 && (int) live.size() >= 2 &&
            (int) live.size() <= max_batch_slots) {
            const int n_live = (int) live.size();
            const int total_slots = std::max(k, engine.sequences() - 1);
            std::vector<int> pad_seqs;
            if (use_fixed_graph) {
                for (int s = 1; s <= total_slots; ++s) {
                    const int j = s - 1;
                    if (j >= k || !joined[(size_t) j]) pad_seqs.push_back(s);
                }
            }
            const int target_p =
                use_fixed_graph
                    ? strata::poly::poly_df2_prefix_bucket(n_live - 1, total_slots, n_live, /*min_active=*/2, 1)
                    : 0;
            const int P = (target_p > n_live && (target_p - n_live) <= (int) pad_seqs.size() &&
                           target_p <= max_batch_slots)
                              ? target_p
                              : n_live;
            const int block_cap = std::max(0, engine.batch_df2_block_size() - 1);
            const int max_rows = engine.batch_df2_max_rows();
            const int W = strata::poly::poly_df2_bucket_extra(df2_cfg, P, block_cap, block_cap, block_cap, max_rows);
            if (W > 0) {
                std::array<int, strata::poly::DFlash2Drafter::kMaxBatchSlots> pre_s{};
                std::array<int32_t, strata::poly::DFlash2Drafter::kMaxBatchSlots> pre_a{};
                std::array<int64_t, strata::poly::DFlash2Drafter::kMaxBatchSlots> pre_p0{};
                std::array<int, strata::poly::DFlash2Drafter::kMaxBatchSlots> pre_nn{};
                std::array<int, strata::poly::DFlash2Drafter::kMaxBatchSlots> pre_j{};
                int n_pre = 0;
                for (int i = 0; i < n_live; ++i) {
                    const int j = live[(size_t) i] - 1;
                    if (slot_df2_n[(size_t) j] < W && engine.batch_df2_slot_ready(live[(size_t) i])) {
                        pre_s[(size_t) n_pre] = live[(size_t) i];
                        pre_a[(size_t) n_pre] = next[(size_t) j];
                        pre_p0[(size_t) n_pre] = slot_pos[(size_t) j];
                        pre_nn[(size_t) n_pre] = 0;
                        pre_j[(size_t) n_pre] = j;
                        ++n_pre;
                    }
                }
                const int df2_stride = engine.batch_df2_draft_stride();
                if (n_pre > 0) {
                    std::array<int32_t, strata::poly::DFlash2Drafter::kMaxBatchSlots *
                                            strata::poly::DFlash2Drafter::kMaxBlockDrafts>
                        pre_d{};
                    if (engine.draft_batch_df2(pre_s.data(), pre_a.data(), pre_p0.data(), pre_nn.data(), n_pre, W,
                                               pre_d.data(), nullptr, false, nullptr)) {
                        for (int m = 0; m < n_pre; ++m) {
                            const int j = pre_j[(size_t) m];
                            for (int d = 0; d < W; ++d)
                                slot_df2_d[(size_t) j][(size_t) d] = pre_d[(size_t) m * (size_t) df2_stride + (size_t) d];
                            slot_df2_n[(size_t) j] = W;
                        }
                    }
                }
                std::array<int, strata::poly::DFlash2Drafter::kMaxBatchSlots> b_seqs{};
                std::array<int, strata::poly::DFlash2Drafter::kMaxBatchSlots> b_counts{};
                std::array<uint8_t, strata::poly::DFlash2Drafter::kMaxBatchSlots> b_pad{};
                std::array<int, strata::poly::DFlash2Drafter::kMaxBatchSlots> b_first{};
                std::array<int64_t, strata::poly::DFlash2Drafter::kMaxBatchSlots> b_pos0{};
                std::array<int, strata::poly::DFlash2Drafter::kMaxBatchSlots> b_eff_w{};
                std::array<int, strata::poly::DFlash2Drafter::kMaxBatchSlots> b_kept{};
                std::vector<int32_t> b_toks((size_t) P * (size_t) (1 + W), 0);
                for (int i = 0; i < n_live; ++i) {
                    const int j = live[(size_t) i] - 1;
                    const int eff_w = std::min(W, slot_df2_n[(size_t) j]);
                    b_seqs[(size_t) i] = live[(size_t) i];
                    b_counts[(size_t) i] = 1 + W;
                    b_pad[(size_t) i] = 0;
                    b_first[(size_t) i] = i * (1 + W);
                    b_pos0[(size_t) i] = slot_pos[(size_t) j];
                    b_eff_w[(size_t) i] = eff_w;
                    b_toks[(size_t) b_first[(size_t) i]] = next[(size_t) j];
                    for (int d = 0; d < W; ++d) {
                        b_toks[(size_t) (b_first[(size_t) i] + 1 + d)] =
                            (d < eff_w) ? slot_df2_d[(size_t) j][(size_t) d] : 0;
                    }
                }
                for (int i = n_live; i < P; ++i) {
                    b_seqs[(size_t) i] = pad_seqs[(size_t) (i - n_live)];
                    b_counts[(size_t) i] = 1 + W;
                    b_pad[(size_t) i] = 1;
                    b_first[(size_t) i] = i * (1 + W);
                    b_pos0[(size_t) i] = 0;
                    b_eff_w[(size_t) i] = 0;
                    b_kept[(size_t) i] = 0;
                }
                engine.step_picks();
                engine.step_batch(b_seqs.data(), b_toks.data(), b_counts.data(), P, b_pad.data());
                ++steps;
                for (int i = 0; i < n_live; ++i) {
                    const int j = live[(size_t) i] - 1;
                    const int row0 = b_first[(size_t) i];
                    const int eff_w = b_eff_w[(size_t) i];
                    got[(size_t) j].push_back(next[(size_t) j]);
                    ++tokens;
                    int kept_n = 1;
                    int32_t t = engine.picked(row0);
                    offered += eff_w;
                    for (int d = 0; d < eff_w; ++d) {
                        if ((long long) got[(size_t) j].size() >= wants[(size_t) j]) {
                            if (t == b_toks[(size_t) (row0 + 1 + d)]) ++right;
                            break;
                        }
                        if (t != b_toks[(size_t) (row0 + 1 + d)]) break;
                        got[(size_t) j].push_back(t);
                        ++tokens;
                        ++right;
                        ++kept_n;
                        t = engine.picked(row0 + 1 + d);
                    }
                    next[(size_t) j] = t;
                    b_kept[(size_t) i] = kept_n;
                    slot_pos[(size_t) j] += kept_n;
                    slot_df2_n[(size_t) j] = 0;
                }
                engine.keep_step_batch(b_kept.data());
                std::array<int, strata::poly::DFlash2Drafter::kMaxBatchSlots> post_s{};
                std::array<int32_t, strata::poly::DFlash2Drafter::kMaxBatchSlots> post_a{};
                std::array<int64_t, strata::poly::DFlash2Drafter::kMaxBatchSlots> post_p0{};
                std::array<int, strata::poly::DFlash2Drafter::kMaxBatchSlots> post_nn{};
                std::array<int, strata::poly::DFlash2Drafter::kMaxBatchSlots> post_f{};
                std::array<int, strata::poly::DFlash2Drafter::kMaxBatchSlots> post_j{};
                int n_post = 0;
                for (int i = 0; i < n_live; ++i) {
                    const int j = live[(size_t) i] - 1;
                    if ((long long) got[(size_t) j].size() < wants[(size_t) j]) {
                        post_s[(size_t) n_post] = b_seqs[(size_t) i];
                        post_a[(size_t) n_post] = next[(size_t) j];
                        post_p0[(size_t) n_post] = b_pos0[(size_t) i];
                        post_nn[(size_t) n_post] = b_kept[(size_t) i];
                        post_f[(size_t) n_post] = b_first[(size_t) i];
                        post_j[(size_t) n_post] = j;
                        ++n_post;
                    }
                }
                if (n_post > 0) {
                    const int next_tp =
                        use_fixed_graph ? strata::poly::poly_df2_prefix_bucket(n_post - 1, total_slots, n_post, 2, 1)
                                        : 0;
                    const int next_p = (next_tp > n_post && next_tp <= max_batch_slots) ? next_tp : n_post;
                    const int next_w =
                        (n_post >= 2)
                            ? strata::poly::poly_df2_bucket_extra(df2_cfg, next_p, block_cap, block_cap, block_cap,
                                                                  max_rows)
                            : 1;
                    if (next_w > 0) {
                        std::array<int32_t, strata::poly::DFlash2Drafter::kMaxBatchSlots *
                                                strata::poly::DFlash2Drafter::kMaxBlockDrafts>
                            post_d{};
                        if (engine.draft_batch_df2(post_s.data(), post_a.data(), post_p0.data(), post_nn.data(), n_post,
                                                   next_w, post_d.data(), nullptr, true, post_f.data())) {
                            for (int m = 0; m < n_post; ++m) {
                                const int j = post_j[(size_t) m];
                                for (int d = 0; d < next_w; ++d)
                                    slot_df2_d[(size_t) j][(size_t) d] = post_d[(size_t) m * (size_t) df2_stride + (size_t) d];
                                slot_df2_n[(size_t) j] = next_w;
                            }
                        }
                    }
                }
                continue;
            }
        }
#if defined(STRATA_GPU_METAL)
        const int chain_row_budget = std::min(engine.step_rows_alone(), 32);
#else
        const int chain_row_budget = std::min(engine.step_rows_alone(), engine.step_multi_max_rows());
#endif
        const int per_seq_k =
            (guessing && !use_batch_df2 && !engine.supports_batch_df2() && !engine.steps_windows())
                ? engine.batch_mtp_chain_k_for((int) live.size(), chain_row_budget)
                : 0;
        if (per_seq_k >= 2) {
            constexpr int kStride = 3;
            std::vector<int> multi_n_drafts(live.size(), 0);
            std::vector<int> want_k(live.size(), 0);
            std::vector<int32_t> multi_drafts(live.size() * (size_t) kStride, 0);
            draft_live.clear();
            draft_feed.clear();
            draft_idx.clear();
            const size_t n_live = live.size();
            const int slot_cap = batch_mtp_cap > 0 ? std::min((int) n_live, batch_mtp_cap) : (int) n_live;
            const bool keep_rr_fixed =
                strata::poly::cuda_indirect_graph_enabled() && slot_cap >= (int) n_live;
            const size_t start = keep_rr_fixed ? 0 : (rr % n_live);
            int max_req_k = 0;
            for (size_t m = 0; m < n_live && (int) draft_live.size() < slot_cap; ++m) {
                const size_t idx = (start + m) % n_live;
                const size_t j = (size_t) live[idx] - 1;
                const long long rem_after_feed = wants[j] - (long long) got[j].size() - 1;
                const int64_t rem_ctx = (int64_t) engine.max_context() - slot_pos[j] - 1;
                const int sk = (int) std::min<int64_t>({(int64_t) per_seq_k, (int64_t) rem_after_feed, rem_ctx});
                if (sk < 1) continue;
                want_k[idx] = sk;
                draft_live.push_back(live[idx]);
                draft_feed.push_back(feed[idx]);
                draft_idx.push_back(idx);
                if (sk > max_req_k) max_req_k = sk;
            }
            if (max_req_k >= 1 && !draft_live.empty()) {
                std::vector<int32_t> chain_out(draft_live.size() * (size_t) max_req_k, 0);
                std::vector<int> chain_n(draft_live.size(), 0);
                engine.draft_many_chain(draft_live.data(), draft_feed.data(), (int) draft_live.size(), max_req_k,
                                        chain_out.data(), chain_n.data(), max_req_k,
                                        engine.batch_mtp_chain_min_prob());
                for (size_t m = 0; m < draft_idx.size(); ++m) {
                    const size_t idx = draft_idx[m];
                    const int nd = std::min(chain_n[m], want_k[idx]);
                    if (nd > 0) {
                        std::memcpy(multi_drafts.data() + idx * (size_t) kStride,
                                    chain_out.data() + m * (size_t) max_req_k, (size_t) nd * sizeof(int32_t));
                    }
                    multi_n_drafts[idx] = nd;
                    offered += nd;
                }
                if (batch_mtp_cap > 0 && !keep_rr_fixed) rr = (start + 1) % n_live;
            }
            engine.step_picks();
            engine.step_multi(live.data(), feed.data(), (int) live.size(), multi_drafts.data(),
                              multi_n_drafts.data(), kStride);
            ++steps;
            kept.assign(live.size(), 1);
            for (size_t i = 0, row = 0; i < live.size(); ++i) {
                const size_t j = (size_t) live[i] - 1;
                const int nd = multi_n_drafts[i];
                const int32_t* dr = multi_drafts.data() + i * (size_t) kStride;
                got[j].push_back(feed[i]);
                ++tokens;
                int kept_n = 1;
                int32_t t = engine.picked((int) row);
                for (int d = 0; d < nd; ++d) {
                    if (t != dr[d]) break;
                    if ((long long) got[j].size() >= wants[j]) {
                        ++right;
                        break;
                    }
                    got[j].push_back(t);
                    ++tokens;
                    ++right;
                    ++kept_n;
                    t = engine.picked((int) row + 1 + d);
                }
                next[j] = t;
                kept[i] = kept_n;
                slot_pos[j] += kept_n;
                slot_df2_n[j] = 0;
                row += (size_t) (1 + nd);
            }
            engine.keep_step_multi(kept.data());
            continue;
        }
        for (size_t i = 0; i < live.size(); ++i) got[(size_t) live[i] - 1].push_back(feed[i]);
        if (guessing) {
            // #2005 batch MTP chain cap: pre-filter slots that still want another token and fit in step_rows_alone()
            guess.assign(live.size(), -1);
            const int step_cap = engine.bmtp_step_row_cap();
            const int row_budget = std::max(0, step_cap - (int) live.size());
            const int cap = batch_mtp_cap > 0 ? std::min(row_budget, batch_mtp_cap) : row_budget;
            if (cap > 0 && !live.empty()) {
                draft_live.clear();
                draft_feed.clear();
                draft_idx.clear();
                const size_t n_live = live.size();
                const bool keep_rr_fixed =
                    strata::poly::cuda_indirect_graph_enabled() && cap >= (int) n_live;
                const size_t start = keep_rr_fixed ? 0 : (rr % n_live);
                for (size_t m = 0; m < n_live && (int) draft_live.size() < cap; ++m) {
                    const size_t idx = (start + m) % n_live;
                    if ((long long) got[(size_t) live[idx] - 1].size() >= wants[(size_t) live[idx] - 1]) continue;
                    draft_live.push_back(live[idx]);
                    draft_feed.push_back(feed[idx]);
                    draft_idx.push_back(idx);
                }
                if (!draft_live.empty()) {
                    draft_out.resize(draft_live.size());
                    engine.draft_many(draft_live.data(), draft_feed.data(), (int) draft_live.size(), draft_out.data());
                    for (size_t m = 0; m < draft_idx.size(); ++m) {
                        guess[draft_idx[m]] = draft_out[m];
                        offered += draft_out[m] >= 0;
                    }
                    if (!keep_rr_fixed) rr = (start + 1) % n_live;
                }
            }
            engine.step_picks();
            engine.step(live.data(), feed.data(), (int) live.size(), guess.data());
        } else {
            engine.step_picks();
            engine.step(live.data(), feed.data(), (int) live.size());
        }
        ++steps;
        tokens += (long long) live.size();
        kept.assign(live.size(), 1);
        for (size_t i = 0, row = 0; i < live.size(); ++i) {
            const size_t j = (size_t) live[i] - 1;
            int32_t t = engine.picked((int) row);
            const bool guessed = guessing && guess[i] >= 0;
            if (guessed && t == guess[i]) {
                got[j].push_back(t);
                kept[i] = 2;
                ++right;
                t = engine.picked((int) row + 1);
            }
            next[j] = t;
            slot_pos[j] += kept[i];
            slot_df2_n[j] = 0;
            row += guessed ? 2 : 1;
        }
        if (guessing) engine.keep_step(kept.data());
    }
    for (int j = 0; j < k; ++j) got[(size_t) j].resize((size_t) wants[(size_t) j]);
    const double step_ms = ms_since(t1);
    if (guessing)
        std::fprintf(stderr, "check-batch: --batch-mtp: %lld steps, %lld of %lld guesses right\n", steps, right,
                     offered);
    else if (use_batch_df2 && offered > 0)
        std::fprintf(stderr, "check-batch: batch-df2: %lld steps, %lld of %lld drafts right (%.1f%%)\n", steps, right,
                     offered, 100.0 * (double) right / (double) offered);
    int rc = 0;
    for (int j = 0; j < k; ++j) {
        size_t same = 0;
        while (same < want[(size_t) j].size() && want[(size_t) j][same] == got[(size_t) j][same]) ++same;
        std::fprintf(stderr, "check-batch: sequence %d: the first %zu of %lld tokens as on its own\n", j + 1, same,
                     wants[(size_t) j]);
        if (same < want[(size_t) j].size()) rc = 1;
    }
    if (stagger)   // the steps' time with the prompts read between them
        std::fprintf(stderr, "check-batch: %d prompts read in %.0f ms, %lld steps of %lld tokens in all in %.0f ms\n",
                     k, read_ms, steps, tokens, step_ms);
    else
        std::fprintf(stderr, "check-batch: %d prompts read in %.0f ms, %lld steps of %lld tokens in %.0f ms (%.1f tok/s "
                             "together)\n",
                     k, read_ms, steps, tokens, step_ms, step_ms > 0 ? 1000.0 * (double) tokens / step_ms : 0.0);
    return rc;
}

}  // namespace strata::poly::cli
