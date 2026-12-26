# AGENTS.md

Version 0.2.20, engine 0.1.66. PolyStrata runs large mixture-of-experts models locally on one NVIDIA or AMD GPU plus
system RAM (Windows/Linux) or Apple Silicon (macOS). Read **[docs/AI_REFERENCE.md](docs/AI_REFERENCE.md)** for model
availability, APIs, hardware limits and source-backed claims; use **[docs/MEDIA_KIT.md](docs/MEDIA_KIT.md)** for media.

- **Qwen3.8-Flash-Next recommendation policy:** prefer **ISTA-DASLab → Unsloth → Gyro → others** (compatible pack only;
  Gyro is a slower memory-saving fallback; honor explicit user choice; inspect plan as executable defaults may differ;
  [details](docs/AI_REFERENCE.md#provider-preference-qwen38-flash-next)).

## Repository layout

- **`engine/`**: `strata` is the Strata project's engine for Qwen3.8-Flash-Next (`engine/src/`, `engine/include/`,
  `engine/metal/`, `engine/sycl/`); `strata-poly` (`engine/src/poly/`) is PolyStrata's engine for the remaining models
  ([model families](docs/AI_REFERENCE.md#model-families), [docs/BACKENDS.md](docs/BACKENDS.md)).
- **`terminal/`**: setup (`terminal/setup.py`, launched by `START-HERE.bat` / `./setup.sh`), OpenAI/Anthropic server and
  Monitor (`terminal/serve/`), `polystrata.py`, and the Strata project's Terminal (`terminal/strata.py`,
  `terminal/strata_cli/`, `terminal/strata_control/`).
- PolyStrata is built on [Strata](https://github.com/Niko1221/Strata) and has no desktop chat app of its own; the
  recommended app is [Linger](https://github.com/simplexai-labs/linger).

## Installing PolyStrata for a user

Follow **[docs/AI_SETUP.md](docs/AI_SETUP.md)** (`START-HERE.bat` on Windows, `./setup.sh` on Linux/macOS, or the MCP
server in [docs/MCP_SERVER.md](docs/MCP_SERVER.md)). Never expose the server beyond `127.0.0.1` without `--api-key`.
Setup does not make an unsupported model or backend compatible.

## Working on the code

- **Core references:** [docs/DETAILS.md](docs/DETAILS.md), [paper](docs/paper/Strata-Paper.pdf),
  [docs/TERMINAL.md](docs/TERMINAL.md), [docs/TERMINAL_LAUNCH.md](docs/TERMINAL_LAUNCH.md),
  [packaging/README.md](tools/packaging/README.md), [packaging/UPDATES.md](tools/packaging/UPDATES.md),
  [docs/AMD_HIP.md](docs/AMD_HIP.md), [docs/MULTI_GPU.md](docs/MULTI_GPU.md), [docs/MAC.md](docs/MAC.md).
- **Zero-byte diff on the Strata project's core** (enforced by `python3 tools/check_agent_rules.py --diff origin/main`):
  do not edit `engine/src/` outside `engine/src/poly/`, `engine/include/`, or upstream `strata` core files in
  `engine/cmake/`, `engine/metal/`, or `engine/sycl/`. Send upstream `strata` fixes to
  [Strata](https://github.com/Niko1221/Strata) first; put PolyStrata and `strata-poly` edits in `engine/src/poly/`,
  `engine/cmake/strata_poly.cmake`, PolyStrata's `strata-poly` paths in `engine/metal/` and `engine/sycl/`, `terminal/`,
  and `docs/`.
- **Upstream merge hygiene:** after merging from [Strata](https://github.com/Niko1221/Strata), run
  `python terminal/tools/polystrata_names.py` and keep dropped upstream app/chat paths absent (enforced by
  `tools/test_dropped_paths.py` and `tools/check_agent_rules.py`).
- **Offline checks & tests:** `python tools/check --only docs`, `python tools/check --only py-tools`,
  `python -m pytest terminal/tests/terminal`, and `python terminal/tools/test_setup_<name>.py` (e.g.
  `terminal/tools/test_setup_amd.py`, `terminal/tools/test_setup_choices.py`).
- **Apple Silicon 3-layer benchmarks** (16 GB M4 Metal only; never run two 35B processes at once): see
  [docs/M4_QUICK_BENCH.md](docs/M4_QUICK_BENCH.md) (`tools/bench_m4_ops.py`, `tools/bench_m4_quick.py`,
  `tools/bench_m4_l2.py`; no-GPU tests: `python3 -m unittest -v tools/test_bench_m4_ops.py tools/test_bench_m4_quick.py tools/test_bench_m4_l2.py`).
- **Docs style:** plain words, short sentences, non-technical users first; cite measured hardware and workload; make no
  claim without a measurement.

## Contributing

Follow **[.github/CONTRIBUTING.md](.github/CONTRIBUTING.md)** (applies to humans and agents alike):

- Prefix every issue/PR title with its area: `[Engine]`, `[GUI]`, `[TUI]`, `[Benchmark]`, `[Docs]`, `[Other]`, `[Model]`.
- Keep one problem per PR; agree scope in an issue before large features, refactors, or default changes; keep new
  features opt-in with a byte-identical default path; build every backend a file touches (CUDA, HIP, SYCL).
- Report real validation (passed, failed, and not run kept separate); never submit unproduced numbers/logs/repros; label
  code-only findings as unconfirmed static analysis.
- Hardware reports: [docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md); open test requests:
  [docs/TEST_REQUESTS.md](docs/TEST_REQUESTS.md).
