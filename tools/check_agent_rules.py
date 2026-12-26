#!/usr/bin/env python3
"""Offline static gate enforcing PolyStrata agent and repository rules.

    python3 tools/check_agent_rules.py                      # run all 5 rules on the repository
    python3 tools/check_agent_rules.py --only strata_boundary,entry_links
    python3 tools/check_agent_rules.py --diff origin/main   # also check diff against a git ref
    python3 tools/check_agent_rules.py --json               # print machine-readable JSON summary

Rules enforced (Python 3.8+ standard library only, no GPU, no network, < 1 s):
  1. strata_boundary     0-byte upstream core boundary for the Strata project's engine files
                         plus allowlist existence and AGENTS.md boundary documentation check.
  2. entry_links         Local links, #anchors, repo paths, and command targets in AGENTS.md
                         (and CLAUDE.md if present).
  3. entry_budget        Line/byte context budget and version-contract line for entry docs.
  4. weights_and_secrets Model weight / oversized binary guard and redacted secret scan.
  5. doc_sync            Sync checks across AGENTS.md, docs/data/release.json,
                         .github/CONTRIBUTING.md, and dropped upstream paths.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent

ENTRY_DOCS = ("AGENTS.md", "CLAUDE.md")
MAX_ENTRY_LINES = 100
MAX_ENTRY_BYTES = 8192

PROTECTED_UPSTREAM_PREFIXES = (
    "engine/src/",
    "engine/include/",
    "engine/cmake/",
    "engine/metal/",
    "engine/sycl/",
)

POLY_ALLOWED_PREFIXES = (
    "engine/src/poly/",
    "engine/metal/src/poly/",
    "engine/metal/include/strata/poly/",
    "engine/metal/poly_tests/",
    "engine/sycl/src/poly/",
    "engine/sycl/include/poly_compat/",
    "engine/sycl/poly_tests/",
)

POLY_ALLOWED_FILES = (
    "engine/cmake/strata_poly.cmake",
    "engine/cmake/poly_kernel_stack.cmake",
    "engine/sycl/cmake/strata_poly_sycl.cmake",
    "engine/sycl/tools/gen_poly_unported.py",
)

REQUIRED_BOUNDARY_TOKENS = (
    "engine/src/poly/",
    "engine/include/",
    "engine/cmake/strata_poly.cmake",
)

REQUIRED_PR_AREAS = (
    "[Engine]",
    "[GUI]",
    "[TUI]",
    "[Benchmark]",
    "[Docs]",
    "[Other]",
    "[Model]",
)

DROPPED_UPSTREAM_PATHS = (
    "app",
    "terminal/serve/web/chats-ui.js",
    "terminal/serve/web/chatstore.js",
    "terminal/serve/web/history.js",
    "terminal/serve/web/preview.js",
    "terminal/serve/web/math.js",
    "terminal/serve/web/math-adapter.js",
    "terminal/serve/web/ime.js",
    "terminal/serve/web/vendor",
    "terminal/strata_control/app_policy.py",
    "terminal/tests/snapshot/app_driver.mjs",
)

FORBIDDEN_WEIGHT_EXTS = (
    ".safetensors",
    ".ckpt",
    ".pt",
    ".pth",
    ".onnx",
    ".mlmodel",
    ".strata",
    ".ggml",
)
FIXTURE_WEIGHT_EXTS = (".gguf", ".bin")
ALLOWED_GGUF_PREFIXES = ("terminal/data/", "terminal/tests/")
MAX_FIXTURE_BYTES = 1 * 1024 * 1024
MAX_TRACKED_FILE_BYTES = 10 * 1024 * 1024

SKIP_WALK_DIRS = {
    ".git",
    "node_modules",
    "build",
    "dist",
    "target",
    "__pycache__",
    ".venv",
    "venv",
}
SECRET_SKIP_PREFIXES = (
    "engine/third_party/",
    "docs/history/",
    "docs/bench-results/",
    "docs/media/",
)
SECRET_TEXT_EXTS = {
    ".md",
    ".py",
    ".sh",
    ".bat",
    ".ps1",
    ".yml",
    ".yaml",
    ".json",
    ".toml",
    ".txt",
    ".cmake",
    ".cfg",
    ".ini",
    ".env",
    ".js",
    ".ts",
    ".mjs",
    ".html",
    ".css",
    ".c",
    ".cc",
    ".cpp",
    ".cu",
    ".cuh",
    ".h",
    ".hpp",
    ".metal",
}
SECRET_TEXT_NAMES = {"check", "Dockerfile", ".gitignore", ".gitattributes"}

SECRET_NEEDLES = (
    b"PRIVATE KEY-----",
    b"ghp_",
    b"gho_",
    b"ghu_",
    b"ghs_",
    b"ghr_",
    b"github_pat_",
    b"AKIA",
    b"ASIA",
    b"sk-ant-api03-",
    b"sk-proj-",
    b"hf_",
    b"xoxb-",
    b"xoxp-",
    b"xoxa-",
    b"xoxr-",
    b"xoxs-",
)

SECRET_REGEX = re.compile(
    rb"(?P<private_key>-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----)"
    rb"|(?P<github_pat>\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,}\b|\bgithub_pat_[A-Za-z0-9_]{60,}\b)"
    rb"|(?P<aws_access_key>\b(?:AKIA|ASIA)[0-9A-Z]{16}\b)"
    rb"|(?P<anthropic_api_key>\bsk-ant-api03-[A-Za-z0-9_-]{20,}\b)"
    rb"|(?P<openai_project_key>\bsk-proj-[A-Za-z0-9_-]{20,}\b)"
    rb"|(?P<huggingface_token>\bhf_[A-Za-z0-9]{30,}\b)"
    rb"|(?P<slack_token>\bxox[baprs]-[0-9A-Za-z-]{20,}\b)"
)

VERSION_LINE_RE = re.compile(r"^Version (\d+\.\d+(?:\.\d+)*), engine (\d+\.\d+(?:\.\d+)*)\.", re.M)
FENCE_RE = re.compile(r"^(\s*)(`{3,}|~{3,})")
INLINE_CODE_RE = re.compile(r"`([^`\n]+(?:\n(?!\s*\n)[^`\n]+)*)`")
MD_LINK_RE = re.compile(
    r"!?\[(?:[^\[\]]|\[[^\]]*\])*\]\(\s*(<[^>]*>|[^)\s]*(?:\([^)\s]*\)[^)\s]*)*)(?:\s+(?:\"[^\"]*\"|'[^']*'))?\s*\)"
)
MD_REFDEF_RE = re.compile(r"^\s{0,3}\[[^\]]+\]:\s*(<[^>]*>|\S+)")
SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
REPO_ROOT_PREFIXES = ("engine/", "terminal/", "tools/", "docs/", ".github/", ".agents/")
ROOT_ENTRY_SCRIPTS = ("START-HERE.bat", "UPDATE.bat", "setup.sh", "polystrata.py")


def normalize_relpath(path: str) -> str:
    norm = path.replace("\\", "/").strip()
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


def _run_git(root: Path, *args: str):
    try:
        r = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode not in (0, 1):
        return None
    return r


def is_git_repo(root: Path) -> bool:
    r = _run_git(root, "rev-parse", "--is-inside-work-tree")
    return r is not None and r.returncode == 0 and r.stdout.strip() == "true"


def _list_git_repo_files(root: Path, include_untracked: bool = True):
    """Return (all_files, untracked_files) using git, or None outside a git repo."""
    if not is_git_repo(root):
        return None
    r = _run_git(root, "ls-files", "-z", "-c")
    if r is None or r.returncode != 0:
        return None
    tracked = [p for p in r.stdout.split("\0") if p]
    untracked = []
    if include_untracked:
        u = _run_git(root, "ls-files", "-z", "-o", "--exclude-standard")
        if u is not None and u.returncode == 0:
            untracked = [p for p in u.stdout.split("\0") if p]
    return sorted(set(tracked + untracked)), untracked


def list_repo_files(root: Path, include_untracked: bool = True):
    """Return sorted repo-relative POSIX paths (tracked + non-ignored untracked in git, else os.walk)."""
    git_res = _list_git_repo_files(root, include_untracked=include_untracked)
    if git_res is not None:
        return git_res[0]
    root_str = str(root)
    files = []
    for base, dirs, names in os.walk(root_str):
        dirs[:] = [d for d in dirs if d not in SKIP_WALK_DIRS]
        for name in names:
            full = os.path.join(base, name)
            if os.path.isfile(full):
                files.append(os.path.relpath(full, root_str).replace(os.sep, "/"))
    return sorted(files)


def is_protected_upstream_path(rel_path: str) -> bool:
    """True when rel_path lies inside the Strata project's protected core engine zones."""
    norm = normalize_relpath(rel_path)
    if norm in POLY_ALLOWED_FILES:
        return False
    if any(norm.startswith(pfx) for pfx in POLY_ALLOWED_PREFIXES):
        return False
    return any(norm.startswith(pfx) for pfx in PROTECTED_UPSTREAM_PREFIXES)


def check_changed_paths(paths) -> list:
    violations = []
    for raw in sorted({normalize_relpath(p) for p in paths if p and p.strip()}):
        if is_protected_upstream_path(raw):
            violations.append(
                f"strata_boundary: protected upstream core path modified: {raw} "
                "(keep 0-byte diff against the Strata project's core; put PolyStrata changes under engine/src/poly/ or allowlisted poly paths)"
            )
    return violations


def git_changed_paths(root: Path, diff_base: str = None) -> list:
    if not is_git_repo(root):
        return []
    paths = set()
    if diff_base:
        r = _run_git(root, "diff", "--name-only", diff_base)
        if r is not None and r.returncode == 0:
            paths.update(ln.strip() for ln in r.stdout.splitlines() if ln.strip())
    else:
        for cmd in (("diff", "--name-only", "HEAD"), ("diff", "--cached", "--name-only")):
            r = _run_git(root, *cmd)
            if r is not None and r.returncode == 0:
                paths.update(ln.strip() for ln in r.stdout.splitlines() if ln.strip())
    return sorted(paths)


def check_strata_boundary(root: Path, diff_base: str = None, changed_paths=None) -> list:
    """Rule 1: Enforce the 0-byte upstream core boundary and allowlist consistency."""
    problems = []
    for rel in POLY_ALLOWED_PREFIXES:
        target = root / rel.rstrip("/")
        if not target.is_dir():
            problems.append(f"strata_boundary: allowlisted poly directory is missing: {rel}")
    for rel in POLY_ALLOWED_FILES:
        target = root / rel
        if not target.is_file():
            problems.append(f"strata_boundary: allowlisted poly file is missing: {rel}")

    agents = root / "AGENTS.md"
    if agents.is_file():
        text = agents.read_text(encoding="utf-8", errors="replace")
        for tok in REQUIRED_BOUNDARY_TOKENS:
            if tok not in text:
                problems.append(f"strata_boundary: AGENTS.md does not name required boundary path `{tok}`")

    effective_changed = list(changed_paths) if changed_paths is not None else git_changed_paths(root, diff_base)
    problems.extend(check_changed_paths(effective_changed))
    return problems


def _slug(heading: str) -> str:
    parts = re.split(r"(`+[^`]*`+)", heading)
    h = "".join(p if p.startswith("`") else re.sub(r"<[^>]+>", "", p) for p in parts).strip().lower()
    h = re.sub(r"[`*~]", "", h)
    h = re.sub(r"[^\w\- ]", "", h, flags=re.U)
    return h.replace(" ", "-")


def _strip_fences(text: str) -> list:
    out, fence = [], None
    for line in text.split("\n"):
        m = FENCE_RE.match(line)
        if m:
            if fence is None:
                fence = m.group(2)[0]
            elif m.group(2)[0] == fence:
                fence = None
            out.append("")
            continue
        out.append("" if fence else line)
    return out


def _md_anchors(path: Path) -> set:
    seen, out = {}, set()
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return out
    for line in _strip_fences(text):
        m = re.match(r"^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$", line)
        if m:
            s = _slug(m.group(1))
            k = seen.get(s, 0)
            seen[s] = k + 1
            out.add(s if k == 0 else f"{s}-{k}")
    for m in re.finditer(r"""<a\s+[^>]*?(?:id|name)\s*=\s*["']([^"']+)["']""", text, re.I):
        out.add(m.group(1))
    return out


def _tools_check_steps(root: Path) -> set:
    check_path = root / "tools" / "check"
    if not check_path.is_file():
        return set()
    text = check_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"TIMEOUTS\s*=\s*\{([^}]+)\}", text, re.S)
    if not m:
        return set()
    return set(re.findall(r'"([a-zA-Z0-9_-]+)"\s*:', m.group(1)))


def _extract_code_spans_and_blocks(text: str):
    """Return list of (line_no, snippet, is_block) for inline code spans and fenced blocks."""
    results = []
    lines = text.split("\n")
    in_fence = None
    non_fence_chunks = []
    chunk_start_line = 1
    for idx, line in enumerate(lines, 1):
        m = FENCE_RE.match(line)
        if m:
            if in_fence is None:
                in_fence = m.group(2)[0]
                non_fence_chunks.append((chunk_start_line, "\n".join(lines[chunk_start_line - 1 : idx - 1])))
            elif m.group(2)[0] == in_fence:
                in_fence = None
                chunk_start_line = idx + 1
            continue
        if in_fence is not None:
            results.append((idx, line, True))
    if in_fence is None and chunk_start_line <= len(lines):
        non_fence_chunks.append((chunk_start_line, "\n".join(lines[chunk_start_line - 1 :])))

    for start_line, chunk in non_fence_chunks:
        for m in INLINE_CODE_RE.finditer(chunk):
            line_no = start_line + chunk.count("\n", 0, m.start())
            results.append((line_no, " ".join(m.group(1).split()), False))
    return results


def _check_entry_doc_links_and_paths(root: Path, rel_doc: str, check_steps: set) -> list:
    problems = []
    doc_path = root / rel_doc
    text = doc_path.read_text(encoding="utf-8", errors="replace")
    anchor_cache = {}

    # 1. Markdown links and reference definitions (excluding fenced/inline code and HTML comments).
    in_comment = False
    for line_no, raw_line in enumerate(_strip_fences(text), 1):
        line = re.sub(r"`+[^`\n]*`+", lambda m: " " * len(m.group(0)), raw_line)
        if in_comment:
            if "-->" in line:
                in_comment, line = False, line.split("-->", 1)[1]
            else:
                continue
        line = re.sub(r"<!--.*?-->", lambda m: " " * len(m.group(0)), line)
        if "<!--" in line:
            in_comment, line = True, line.split("<!--", 1)[0]
        for rx in (MD_LINK_RE, MD_REFDEF_RE):
            for m in rx.finditer(line):
                target = m.group(1).strip()
                if target.startswith("<") and target.endswith(">"):
                    target = target[1:-1]
                if not target or SCHEME_RE.match(target) or target.startswith("//"):
                    continue
                frag = unquote(target.split("#", 1)[1]) if "#" in target else ""
                path_part = unquote(target.split("#", 1)[0].split("?", 1)[0])
                dest = doc_path if target.startswith("#") else (
                    (root / path_part.lstrip("/")).resolve()
                    if path_part.startswith("/")
                    else (doc_path.parent / path_part).resolve()
                )
                if not dest.exists():
                    problems.append(f"entry_links: {rel_doc}:{line_no}: broken link target `{target}`")
                elif frag and dest.suffix.lower() == ".md" and dest.is_file():
                    if dest not in anchor_cache:
                        anchor_cache[dest] = {a.lower() for a in _md_anchors(dest)}
                    if frag.lower() not in anchor_cache[dest] and not re.match(r"^L\d+", frag):
                        problems.append(f"entry_links: {rel_doc}:{line_no}: broken anchor `{target}`")

    # 2. Inline code spans and fenced code blocks: repo-root paths and command targets.
    for line_no, snippet, _is_block in _extract_code_spans_and_blocks(text):
        if not snippet:
            continue
        tokens = [t.strip(".,;:()[]\"'") for t in snippet.split()]
        # Check `tools/check --only <step1,step2>` step names
        if check_steps and "tools/check" in tokens and "--only" in tokens:
            idx = tokens.index("--only")
            if idx + 1 < len(tokens):
                for step in tokens[idx + 1].split(","):
                    step = step.strip()
                    if step and not any(c in step for c in "<>*") and step not in check_steps:
                        problems.append(
                            f"entry_links: {rel_doc}:{line_no}: unknown tools/check step `{step}` in `{snippet}`"
                        )

        # Check explicit repo-root paths and top-level scripts
        for tok in tokens:
            if not tok or tok.startswith("-") or SCHEME_RE.match(tok) or tok.startswith("//"):
                continue
            if any(c in tok for c in "<>*{}$"):
                continue
            norm = normalize_relpath(tok)
            check_target = False
            if norm.startswith(REPO_ROOT_PREFIXES):
                check_target = True
            elif norm in ROOT_ENTRY_SCRIPTS or tok.startswith("./"):
                check_target = True
            if check_target:
                candidate = root / norm.rstrip("/")
                if not candidate.exists():
                    problems.append(
                        f"entry_links: {rel_doc}:{line_no}: missing path `{tok}` referenced in `{snippet}`"
                    )

        # Check python script targets (`python3 <script.py>`)
        for i, tok in enumerate(tokens):
            if tok in ("python", "python3") and i + 1 < len(tokens):
                nxt = tokens[i + 1]
                if nxt == "-m" and i + 3 < len(tokens) and tokens[i + 2] in ("unittest", "pytest"):
                    for arg in tokens[i + 3 :]:
                        if arg.startswith("-") or any(c in arg for c in "<>*"):
                            continue
                        if "/" in arg or arg.endswith(".py"):
                            cand = root / normalize_relpath(arg).rstrip("/")
                            if not cand.exists():
                                problems.append(
                                    f"entry_links: {rel_doc}:{line_no}: missing test target `{arg}` in `{snippet}`"
                                )
                elif not nxt.startswith("-") and not any(c in nxt for c in "<>*") and (
                    "/" in nxt or nxt.endswith(".py")
                ):
                    cand = root / normalize_relpath(nxt).rstrip("/")
                    if not cand.exists():
                        problems.append(
                            f"entry_links: {rel_doc}:{line_no}: missing script `{nxt}` in `{snippet}`"
                        )

    return problems


def check_entry_links(root: Path) -> list:
    """Rule 2: Verify local links, anchors, repo paths, and command targets in entry docs."""
    problems = []
    check_steps = _tools_check_steps(root)
    found_any = False
    for name in ENTRY_DOCS:
        if (root / name).is_file():
            found_any = True
            problems.extend(_check_entry_doc_links_and_paths(root, name, check_steps))
    if not found_any:
        problems.append("entry_links: no entry doc found (expected AGENTS.md)")
    return problems


def check_entry_budget(root: Path, max_lines: int = MAX_ENTRY_LINES, max_bytes: int = MAX_ENTRY_BYTES) -> list:
    """Rule 3: Enforce context size caps and required version contract on entry docs."""
    problems = []
    agents = root / "AGENTS.md"
    if not agents.is_file():
        return ["entry_budget: AGENTS.md is missing"]

    for name in ENTRY_DOCS:
        p = root / name
        if not p.is_file():
            continue
        raw = p.read_bytes()
        text = raw.decode("utf-8", errors="replace")
        line_count = len(text.splitlines())
        byte_count = len(raw)
        if line_count > max_lines:
            problems.append(
                f"entry_budget: {name} has {line_count} lines (limit {max_lines}); move detail into docs/ and keep entry concise"
            )
        if byte_count > max_bytes:
            problems.append(
                f"entry_budget: {name} is {byte_count} bytes (limit {max_bytes}); move detail into docs/ and keep entry concise"
            )

    agents_text = agents.read_text(encoding="utf-8", errors="replace")
    if not VERSION_LINE_RE.search(agents_text):
        problems.append(
            "entry_budget: AGENTS.md must keep a `Version X.Y.Z, engine A.B.C.` line for tools/release_manifest.py"
        )
    return problems


def _is_secret_candidate_path(rel_path: str) -> bool:
    if any(rel_path.startswith(pfx) for pfx in SECRET_SKIP_PREFIXES):
        return False
    base = os.path.basename(rel_path)
    ext = os.path.splitext(base)[1].lower()
    return ext in SECRET_TEXT_EXTS or base in SECRET_TEXT_NAMES


def _scan_file_for_secrets(root: Path, rel_path: str, max_scan_bytes: int = 1_500_000) -> list:
    p = root / rel_path
    try:
        st = p.stat()
    except OSError:
        return []
    if st.st_size > max_scan_bytes:
        return []
    try:
        data = p.read_bytes()
    except OSError:
        return []
    if b"\x00" in data[:1024]:
        return []
    if not any(needle in data for needle in SECRET_NEEDLES):
        return []
    hits = []
    for line_no, line in enumerate(data.splitlines(), 1):
        if not any(needle in line for needle in SECRET_NEEDLES):
            continue
        for m in SECRET_REGEX.finditer(line):
            rule_name = m.lastgroup or "secret"
            # Never print matched secret plaintext.
            hits.append(
                f"weights_and_secrets: {rel_path}:{line_no}: potential {rule_name} detected (value redacted)"
            )
    return hits


def _secret_candidate_files(root: Path, files=None, git_untracked=None) -> list:
    if files is not None:
        return [normalize_relpath(f) for f in files if _is_secret_candidate_path(normalize_relpath(f))]
    if git_untracked is not None:
        cmd = ["grep", "-lI", "-F"]
        for needle in SECRET_NEEDLES:
            cmd += ["-e", needle.decode("ascii")]
        cmd.append("--")
        for pfx in SECRET_SKIP_PREFIXES:
            cmd.append(f":!{pfx}")
        r = _run_git(root, *cmd)
        if r is not None and r.returncode in (0, 1):
            cands = {ln.strip() for ln in r.stdout.splitlines() if ln.strip() and _is_secret_candidate_path(ln.strip())}
            for rel in git_untracked:
                if rel and _is_secret_candidate_path(rel):
                    cands.add(rel)
            return sorted(cands)
    return [f for f in list_repo_files(root) if _is_secret_candidate_path(f)]


def check_weights_and_secrets(
    root: Path,
    files=None,
    max_file_bytes: int = MAX_TRACKED_FILE_BYTES,
    max_fixture_bytes: int = MAX_FIXTURE_BYTES,
) -> list:
    """Rule 4: Block model weights, oversized binaries, and credential leaks (redacted output)."""
    problems = []
    git_untracked = None
    if files is not None:
        target_files = [normalize_relpath(f) for f in files]
    else:
        git_res = _list_git_repo_files(root, include_untracked=True)
        if git_res is not None:
            target_files, git_untracked = git_res
        else:
            target_files = list_repo_files(root)

    root_str = str(root)
    for rel in target_files:
        full = os.path.join(root_str, rel)
        try:
            st = os.stat(full)
        except OSError:
            continue
        size = st.st_size
        ext = os.path.splitext(rel)[1].lower()
        if ext in FORBIDDEN_WEIGHT_EXTS:
            problems.append(
                f"weights_and_secrets: forbidden model weight/checkpoint file `{rel}` ({size} bytes)"
            )
            continue
        if ext in FIXTURE_WEIGHT_EXTS:
            if ext == ".gguf" and not any(rel.startswith(pfx) for pfx in ALLOWED_GGUF_PREFIXES):
                problems.append(
                    f"weights_and_secrets: .gguf file outside fixture paths `{rel}` ({size} bytes)"
                )
            if size > max_fixture_bytes:
                problems.append(
                    f"weights_and_secrets: binary weight/fixture `{rel}` is {size} bytes (limit {max_fixture_bytes})"
                )
        if size > max_file_bytes:
            problems.append(
                f"weights_and_secrets: oversized file `{rel}` is {size} bytes (limit {max_file_bytes})"
            )

    for rel in _secret_candidate_files(root, files=files, git_untracked=git_untracked):
        problems.extend(_scan_file_for_secrets(root, rel))
    return problems


def check_doc_sync(root: Path) -> list:
    """Rule 5: Verify structural consistency across AGENTS.md, release manifest, CONTRIBUTING.md, and dropped paths."""
    problems = []
    agents = root / "AGENTS.md"
    manifest_path = root / "docs" / "data" / "release.json"
    if agents.is_file() and manifest_path.is_file():
        agents_text = agents.read_text(encoding="utf-8", errors="replace")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            problems.append(f"doc_sync: could not parse docs/data/release.json: {exc}")
            manifest = None
        if isinstance(manifest, dict):
            m = VERSION_LINE_RE.search(agents_text)
            if not m:
                problems.append("doc_sync: AGENTS.md missing `Version X.Y.Z, engine A.B.C.` line")
            else:
                want_prod = manifest.get("product_version")
                want_eng = manifest.get("engine_version")
                if want_prod and m.group(1) != want_prod:
                    problems.append(
                        f"doc_sync: AGENTS.md product version {m.group(1)} differs from docs/data/release.json ({want_prod})"
                    )
                if want_eng and m.group(2) != want_eng:
                    problems.append(
                        f"doc_sync: AGENTS.md engine version {m.group(2)} differs from docs/data/release.json ({want_eng})"
                    )

    contributing = root / ".github" / "CONTRIBUTING.md"
    if agents.is_file() and contributing.is_file():
        agents_text = agents.read_text(encoding="utf-8", errors="replace")
        contrib_text = contributing.read_text(encoding="utf-8", errors="replace")
        for area in REQUIRED_PR_AREAS:
            if area not in contrib_text:
                problems.append(f"doc_sync: .github/CONTRIBUTING.md missing PR title area `{area}`")
            if area not in agents_text:
                problems.append(f"doc_sync: AGENTS.md missing PR title area `{area}`")

    for rel in DROPPED_UPSTREAM_PATHS:
        target = root / rel
        if target.exists():
            problems.append(
                f"doc_sync: dropped upstream path returned: `{rel}` (remove before merge; see tools/test_dropped_paths.py)"
            )
    return problems


RULES = {
    "strata_boundary": check_strata_boundary,
    "entry_links": check_entry_links,
    "entry_budget": check_entry_budget,
    "weights_and_secrets": check_weights_and_secrets,
    "doc_sync": check_doc_sync,
}


def run_all(root: Path = ROOT, only=None, diff_base: str = None, changed_paths=None, files=None) -> dict:
    selected = list(RULES) if not only else list(only)
    results = {}
    t_total = time.perf_counter()
    for name in selected:
        if name not in RULES:
            raise ValueError(f"unknown rule: {name}")
        t0 = time.perf_counter()
        if name == "strata_boundary":
            probs = check_strata_boundary(root, diff_base=diff_base, changed_paths=changed_paths)
        elif name == "weights_and_secrets":
            probs = check_weights_and_secrets(root, files=files)
        else:
            probs = RULES[name](root)
        results[name] = {
            "passed": len(probs) == 0,
            "problems": probs,
            "ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
    return {
        "passed": all(v["passed"] for v in results.values()),
        "total_ms": round((time.perf_counter() - t_total) * 1000.0, 1),
        "rules": results,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Offline gate for PolyStrata agent and repository rules.")
    ap.add_argument("--root", default=str(ROOT), help="repository root to check")
    ap.add_argument("--only", help="comma-separated list of rules to run")
    ap.add_argument("--diff", dest="diff_base", default=None, help="git base ref for strata_boundary diff check")
    ap.add_argument("--json", action="store_true", help="output JSON report")
    args = ap.parse_args(argv)

    only = [s.strip() for s in args.only.split(",") if s.strip()] if args.only else None
    if only:
        bad = [s for s in only if s not in RULES]
        if bad:
            ap.error(f"unknown rule(s): {', '.join(bad)} (valid: {', '.join(RULES)})")

    report = run_all(Path(args.root).resolve(), only=only, diff_base=args.diff_base)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for name, info in report["rules"].items():
            status = "PASS" if info["passed"] else "FAIL"
            print(f"[{status}] {name} ({info['ms']:.1f} ms)")
            for prob in info["problems"]:
                print(f"  - {prob}")
        total_probs = sum(len(v["problems"]) for v in report["rules"].values())
        print(
            f"agent rules: {len(report['rules'])} rules, "
            f"{'ok' if report['passed'] else f'{total_probs} problem(s)'} ({report['total_ms']:.1f} ms)"
        )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
