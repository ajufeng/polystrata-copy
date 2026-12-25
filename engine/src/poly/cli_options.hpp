// src/poly/cli_options.hpp - strata-poly command-line option parsing, validation,
// usage text, control-vector loading, and post-load startup summary/config finalization.
#pragma once

#include "conversations.hpp"
#include "engine.hpp"
#include "sampler.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::poly::cli {

// What the conversation cache is told on the command line.
struct CacheFlags {
    CacheOptions o;
    long long min_free_mib = 2560;   // parking leaves this much physical RAM free
    bool park_auto = false;          // --conversation-cache-mib auto: park_mib from the RAM free once loaded
    std::string conv_cache_dir;      // --conversation-cache-dir: optional disk spill tier for parked conversations
    long long conv_cache_disk_mib = -1;   // --conversation-cache-disk-mib: -1 unset (defaults to 2048 when dir set)
    std::string shared_prefix_dir;   // --shared-prefix-dir: persistent disk cache for auto-captured shared prefixes
    int coalesce_shared_prefix = 0;  // STRATA_COALESCE_SHARED_PREFIX: 0 off (default), 1 on
    int gpu_resident_slots = -1;     // --gpu-resident-slots / STRATA_POLY_GPU_RESIDENT_SLOTS (-1: auto, >=1: explicit)
};

struct CliConfig {
    Options opt;
    CacheFlags cache;
    std::string auto_profile;
    bool kv_explicit = false;
    bool metal_memory_explicit = false;
    bool vram_reserve_explicit = false;
    bool ram_experts_explicit = false;
    bool prompt_cache_explicit = false;
    bool prompt_cache_every_explicit = false;
    Sampling sampling;
    bool want_serve = false;
    bool want_grammar = true;
    std::string json_schema;
    bool json_object = false;
    std::string grammar_trigger;
    long long max_new = 32;
    int top_probs = 0;
    int lookup = 3;
    int image_pad = -1;
    int check_batch = 0;
    bool check_stagger = false;
    bool want_trace_events = false;
    double want_slow_step_ms = 0.0;
    bool want_draft_screen = false;
    bool want_leviathan = false;
    bool want_stochastic_mtp = true;
    int req_mtp_window = -1;
    float draw_temp_scale = 0.4f;
    bool draw_temp_explicit = false;
    float mtp_draw_temp_scale = -1.f;
    bool want_lookup_aimd = false;
    int batch_mtp_cap = 0;
    std::string images;
    std::string pinned;
    std::string pin_dir;
    std::vector<int32_t> ids;
    std::vector<int32_t> eos;
    std::vector<int32_t> follow;
};

bool parse_batch_mtp_mode(const std::string& raw, BatchMtpMode& out);
bool parse_snap_dtype(const std::string& raw, SnapDtype& out);
bool parse_checkpoint_dtype(const std::string& raw, CheckpointDtype& out);
bool parse_bool_flag(const std::string& raw, bool& out);
bool parse_gtrig(const char* s, int32_t& open_id, int32_t& end_id);
bool parse_gtool(const char* s, int32_t& open_id, int32_t& close_id);
bool parse_ids(const char* s, std::vector<int32_t>& out);

void usage();
void apply_startup_env_defaults();
int parse_cli_options(int argc, char** argv, CliConfig& out);
int apply_cli_auto_profile(CliConfig& cli);
bool load_control_vectors(const Options& o, std::string& err, uint64_t* out_fingerprint = nullptr);
void log_loaded_summary(const Engine& engine, const Options& o, double load_ms);
void finalize_post_load_config(const Engine& engine, CliConfig& cfg);
int check_batch(Engine& engine, const std::vector<int32_t>& ids, int k, long long max_new, bool stagger,
                int batch_mtp_cap = 0);

}  // namespace strata::poly::cli
