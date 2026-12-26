#!/bin/sh
# Strata Terminal: one-line installer for Linux (x86_64, and ARM64 on the NVIDIA DGX Spark) and macOS (Apple silicon).
#
#     curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
#
# What it does, in order (and nothing else):
#   1. finds out which computer this is (system, processor, graphics card) so it can fetch the right archive;
#   2. fetches install-manifest.txt and the signed feed (strata-feed.json + .sig), verifies the feed's Ed25519 signature
#      against the pinned release public key BEFORE downloading or unpacking anything, downloads the Terminal archive and
#      checks its SHA-256 against the signed feed;
#   3. unpacks it into  ${XDG_DATA_HOME:-~/.local/share}/strata/terminal/<version>  (no administrator rights, nothing outside your home);
#   4. runs `strata update --check` from the verified Terminal to enforce local anti-downgrade and feed policy checks; if that
#      check fails, it removes what it unpacked and stops;
#   5. puts a `strata` link in ~/.local/bin and prints:  Installed. Run: strata launch
#
# The engine (the part that talks to your graphics card) and the model are NOT part of this: `strata launch` fetches the engine for
# your card the first time you choose a model, from the same release folder, signed.
#
# <feed> is where the release folder is hosted: GitHub Releases of Niko1221/Strata (the "latest" release's files), built in as the default.
# Set STRATA_FEED to another folder (a URL) to use that instead, for example a local test feed:  STRATA_FEED=http://127.0.0.1:8099 sh install.sh
#
# Settings (all optional): STRATA_FEED, STRATA_DATA_DIR (default ~/.local/share/strata), STRATA_BIN_DIR (default ~/.local/bin),
# STRATA_INSTALL_TEST_TRUST=1 (a test feed: also fetch <feed>/test-trust.json and trust only that key for the check in step 4).
set -eu

FEED="${STRATA_FEED:-https://github.com/Niko1221/Strata/releases/latest/download}"
FEED="${FEED%/}"
DATA_DIR="${STRATA_DATA_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/strata}"
BIN_DIR="${STRATA_BIN_DIR:-$HOME/.local/bin}"

# Pinned Ed25519 release feed public key (matches terminal/strata_control/update_keys.json).
RELEASE_KEY_ID="5d1bc23abbeffd0d"
RELEASE_KEY_PUB="KjnXZB0T1r3dmBNot8h+c4rTicRtllg1LH9fUlTw4ZY="

say() { printf '%s\n' "$*"; }
die() { printf 'strata installer: %s\n' "$*" >&2; exit 1; }

[ -n "$FEED" ] || die "this installer does not know where the Strata release folder is. Set STRATA_FEED to its address and run it again, for example: STRATA_FEED=https://example.org/strata sh install.sh"

# Everything below is one function, called on the last line: a download that stops half-way is a syntax error (nothing runs), not a half installer.
main() {
  # ---- tools
  # Enforce transport security BEFORE any network request: require https://, allowing plaintext http://
  # only for loopback hosts (127.0.0.1, localhost, [::1]) used by local test feeds.
  validate_feed_url() {
    [ -n "$1" ] || return 1
    case "$1" in
      *[[:space:]]*|*[[:cntrl:]]*) return 1 ;;
    esac
    if printf '%s\n' "$1" | LC_ALL=C grep -Eq '^[Hh][Tt][Tt][Pp][Ss]://[^/@?#]+(/.*)?$'; then
      return 0
    fi
    if printf '%s\n' "$1" | LC_ALL=C grep -Eq '^[Hh][Tt][Tt][Pp]://(127\.0\.0\.1|[Ll][Oo][Cc][Aa][Ll][Hh][Oo][Ss][Tt]|\[::1\])(:[0-9]+)?(/.*)?$'; then
      return 0
    fi
    return 1
  }
  validate_feed_url "$FEED" || die "refusing unsafe STRATA_FEED URL ($FEED): only https:// URLs (or http:// on loopback 127.0.0.1, localhost, [::1]) are allowed. Nothing was installed."

  # The network rule (strata_control/netpolicy.py): a server that does not answer is given up after 15 s and one more try, and a download stops
  # only when no data comes for 60 s (a slow line that works is never cut). A refused connection or no DNS answer fails at once.
  if command -v curl >/dev/null 2>&1; then
    fetch() { curl -fsSL --connect-timeout 15 --speed-limit 1 --speed-time 60 --retry 1 --retry-delay 2 --proto '=http,https' --proto-redir "$(case "$1" in [Hh][Tt][Tt][Pp][Ss]://*) printf %s =https ;; *) printf %s =http,https ;; esac)" -o "$2" "$1"; }
  elif command -v wget >/dev/null 2>&1; then
    if wget --help 2>&1 | grep -q -- '--connect-timeout'; then      # GNU wget
      fetch() {
        case "$1" in
          [Hh][Tt][Tt][Pp][Ss]://*) wget -q --https-only --dns-timeout=15 --connect-timeout=15 --read-timeout=60 --tries=2 --waitretry=2 -O "$2" "$1" ;;
          *) wget -q --dns-timeout=15 --connect-timeout=15 --read-timeout=60 --tries=2 --waitretry=2 -O "$2" "$1" ;;
        esac
      }
    else                                                            # BusyBox wget: one read timeout only
      fetch() { wget -q -T 60 -O "$2" "$1"; }
    fi
  else
    die "neither curl nor wget is installed, so nothing can be downloaded. Install one (for example: sudo apt install curl) and run this again."
  fi
  if command -v sha256sum >/dev/null 2>&1; then
    sha() { sha256sum "$1" | cut -d' ' -f1; }
  elif command -v shasum >/dev/null 2>&1; then
    sha() { shasum -a 256 "$1" | cut -d' ' -f1; }
  else
    die "no sha256sum or shasum was found, so the download cannot be checked. Install coreutils and run this again."
  fi
  command -v tar >/dev/null 2>&1 || die "tar is not installed; install it and run this again."

  # ---- 1. this computer
  os=$(uname -s); arch=$(uname -m)
  case "$os-$arch" in
    Linux-x86_64|Linux-amd64) platform=linux-x86_64 ;;
    Darwin-arm64|Darwin-aarch64) platform=macos-arm64 ;;
    Linux-aarch64|Linux-arm64) platform=linux-aarch64 ;;      # the NVIDIA DGX Spark (GB10); the note below says so for any other ARM computer
    Darwin-x86_64) die "this Mac has an Intel processor. Strata for Mac needs Apple silicon (M1 or newer), so it could not run a model here." ;;
    *) die "this computer ($os $arch) has no Strata Terminal. Supported: Linux x86_64 with an NVIDIA or AMD card, Linux ARM64 on an NVIDIA DGX Spark, macOS on Apple silicon (Windows: use install.ps1)." ;;
  esac
  # The cards, for the person to read (nothing here decides which engine is used). Every card is named, with its count when several are the
  # same ("2 x NVIDIA RTX A4000"); a name carries its maker once ("NVIDIA RTX A4000", not "NVIDIA NVIDIA RTX A4000").
  # <cards>
  with_maker() {     # $1 maker, $2 name: the name with the maker in front unless it already starts with it
    case "$2" in "$1"*) printf '%s\n' "$2" ;; *) printf '%s %s\n' "$1" "$2" ;; esac
  }
  pci_card() {       # $1 an lspci line after the class (maker, chip, [product], (rev xx)): a plain name; nothing for a maker that is not ours
    s=$(printf '%s' "$1" | sed -e 's/ *(rev [0-9A-Fa-f]*)//' -e 's/^ *//' -e 's/ *$//')
    case "$s" in
      "Advanced Micro Devices, Inc. [AMD/ATI]"*) maker=AMD; rest=${s#"Advanced Micro Devices, Inc. [AMD/ATI]"} ;;
      "NVIDIA Corporation"*) maker=NVIDIA; rest=${s#"NVIDIA Corporation"} ;;
      "Intel Corporation"*) maker=Intel; rest=${s#"Intel Corporation"} ;;
      *) return 0 ;;
    esac
    rest=$(printf '%s' "$rest" | sed 's/^ *//')
    case "$rest" in
      "Device "*)    # a pciutils that does not know the id yet (a new card): the ids Strata's engines cover are named here
        id=$(printf '%s' "${rest#Device }" | tr 'A-F' 'a-f' | cut -c1-4)
        case "$maker:$id" in
          AMD:7550) printf '%s\n' "AMD Radeon RX 9070 series" ;;
          AMD:7551) printf '%s\n' "AMD Radeon AI PRO R9700" ;;
          AMD:7590) printf '%s\n' "AMD Radeon RX 9060 XT" ;;
          AMD:1586) printf '%s\n' "AMD Radeon 8060S (Strix Halo)" ;;
          AMD:150e) printf '%s\n' "AMD Radeon 890M / 880M (Strix Point)" ;;
          AMD:15bf|AMD:15c8|AMD:1900|AMD:1901) printf '%s\n' "AMD Radeon 780M" ;;
          *) printf '%s\n' "$maker graphics card (PCI device $id)" ;;
        esac ;;
      *"["*"]"*)     # the product name in brackets ("Navi 48 [Radeon RX 9070/9070 XT]", "DG2 [Arc A750]") is the name a person knows
        with_maker "$maker" "$(printf '%s' "$rest" | sed 's/^[^[]*\[\(.*\)\]$/\1/')" ;;
      *) with_maker "$maker" "$rest" ;;
    esac
  }
  list_cards() {     # stdin: one card name per line; stdout: "A, 2 x B"
    awk 'NF { c[$0]++; if (!($0 in o)) { o[$0] = ++n; k[n] = $0 } } END { for (i = 1; i <= n; i++) printf "%s%s%s", (i > 1 ? ", " : ""), (c[k[i]] > 1 ? c[k[i]] " x " : ""), k[i]; printf "\n" }'
  }
  # </cards>
  gpu=""
  if command -v nvidia-smi >/dev/null 2>&1; then
    # only a clean answer is a card name: a driver that is not loaded prints an error sentence (on stdout, exit status 9)
    names=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null) || names=""
    case "$names" in *[Ff]ailed*|*NVIDIA-SMI*|*"couldn't communicate"*|*"No devices"*) names="" ;; esac
    if [ -n "$names" ]; then
      gpu=$(printf '%s\n' "$names" | sed 's/^ *//; s/ *$//' | while IFS= read -r n; do if [ -n "$n" ]; then with_maker NVIDIA "$n"; fi; done | list_cards)
    fi
  fi
  if [ -z "$gpu" ] && [ "$os" = Linux ] && command -v lspci >/dev/null 2>&1; then
    # the PCI class decides, not a word anywhere in the line (an SSD sold as "3D NAND" is not a graphics card); only NVIDIA, AMD and Intel
    # cards are named (a server board's ASPEED management chip is not a card to run a model on)
    gpu=$(lspci 2>/dev/null | grep -iE '^[^ ]+ (vga compatible controller|3d controller|display controller)[^:]*:' | sed 's/^[^ ]* [^:]*: *//' \
          | while IFS= read -r line; do pci_card "$line"; done | list_cards || true)
  fi
  if [ -z "$gpu" ] && [ "$os" = Darwin ]; then
    gpu=$(system_profiler SPDisplaysDataType 2>/dev/null | sed -n 's/^ *Chipset Model: //p' | head -1 || true)
  fi
  say "Strata Terminal installer"
  say "  This computer: $os $arch ($platform)${gpu:+, graphics: $gpu}"
  if [ "$platform" = linux-aarch64 ]; then      # recommend, never force: the Terminal installs on any ARM Linux, its engine is for one machine
    case "$gpu" in
      *GB10*) ;;
      *) say "  Note: Strata's engine for ARM Linux is built and tested on the NVIDIA DGX Spark (GB10) only. This computer reports ${gpu:-no NVIDIA graphics}: the Terminal installs, but 'strata launch' may find no engine for it." ;;
    esac
  fi
  say "  Release folder: $FEED"

  # ---- 2. download and verify before unpacking
  validate_version() {
    case "$1" in
      ""|*..*|*/*|*\\*) return 1 ;;
    esac
    printf '%s\n' "$1" | LC_ALL=C grep -Eq '^[0-9A-Za-z][0-9A-Za-z._-]*$'
  }
  validate_rel() {
    case "$1" in
      ""|/*|*\\*|*://*|..|../*|*/..|*/../*|*//*) return 1 ;;
    esac
    printf '%s\n' "$1" | LC_ALL=C grep -Eq '^[A-Za-z0-9._/@%+-]+$'
  }
  find_python3() {
    if command -v python3 >/dev/null 2>&1; then
      p3=$(command -v python3)
      if [ "$os" != Darwin ] || [ "$p3" != /usr/bin/python3 ] || xcode-select -p >/dev/null 2>&1; then
        if "$p3" -c 'import base64, hashlib, json, sys; sys.exit(0 if sys.version_info >= (3, 6) else 1)' >/dev/null 2>&1; then
          printf '%s\n' "$p3"
          return 0
        fi
      fi
    fi
    return 1
  }
  verify_feed_python() {
    "$1" - "$2" "$3" "$4" "$5" "$6" "$7" "$8" "$RELEASE_KEY_ID" "$RELEASE_KEY_PUB" "${STRATA_UPDATE_TRUSTED_KEYS:-}" <<'PYEOF'
import base64, hashlib, json, sys

feed_path, sig_path, plat, ver, rel_url, want_sha, want_size_s, rel_kid, rel_pub_b64, extra_path = sys.argv[1:11]
P = 2 ** 255 - 19
L = 2 ** 252 + 27742317777372353535851937790883648493
D = -121665 * pow(121666, P - 2, P) % P
I = pow(2, (P - 1) // 4, P)

def inv(x):
    return pow(x, P - 2, P)

def recover_x(y, sign):
    if y >= P:
        return None
    xx = (y * y - 1) * inv(D * y * y + 1) % P
    x = pow(xx, (P + 3) // 8, P)
    if (x * x - xx) % P != 0:
        x = x * I % P
    if (x * x - xx) % P != 0:
        return None
    if x == 0 and sign:
        return None
    if x & 1 != sign:
        x = P - x
    return x

GY = 4 * inv(5) % P
GX = recover_x(GY, 0)
G = (GX, GY, 1, GX * GY % P)

def pt_add(a, b):
    a1 = (a[1] - a[0]) * (b[1] - b[0]) % P
    b1 = (a[1] + a[0]) * (b[1] + b[0]) % P
    c1 = 2 * a[3] * b[3] * D % P
    d1 = 2 * a[2] * b[2] % P
    e, f, g, h = b1 - a1, d1 - c1, d1 + c1, b1 + a1
    return (e * f % P, g * h % P, f * g % P, e * h % P)

def pt_mul(scalar, point):
    res = (0, 1, 1, 0)
    while scalar > 0:
        if scalar & 1:
            res = pt_add(res, point)
        point = pt_add(point, point)
        scalar >>= 1
    return res

def decompress(data):
    if len(data) != 32:
        return None
    val = int.from_bytes(data, "little")
    y, sign = val & ((1 << 255) - 1), val >> 255
    x = recover_x(y, sign)
    if x is None:
        return None
    return (x, y, 1, x * y % P)

def verify_ed25519(pub, msg, sig):
    if len(pub) != 32 or len(sig) != 64:
        return False
    pt_a = decompress(pub)
    pt_r = decompress(sig[:32])
    if pt_a is None or pt_r is None:
        return False
    s = int.from_bytes(sig[32:], "little")
    if s >= L:
        return False
    h = int.from_bytes(hashlib.sha512(sig[:32] + pub + msg).digest(), "little") % L
    lhs = pt_mul(s, G)
    rhs = pt_add(pt_r, pt_mul(h, pt_a))
    return (lhs[0] * rhs[2] - rhs[0] * lhs[2]) % P == 0 and (lhs[1] * rhs[2] - rhs[1] * lhs[2]) % P == 0

def key_id_of(pub):
    return hashlib.sha256(pub).digest()[:8].hex()

def fail(msg):
    sys.stderr.write(msg + "\n")
    sys.exit(1)

trusted = {}
rel_pub = base64.b64decode(rel_pub_b64, validate=True)
if len(rel_pub) != 32 or key_id_of(rel_pub) != rel_kid:
    fail("internal error: pinned release key is invalid")
trusted[rel_kid] = rel_pub

if extra_path:
    try:
        with open(extra_path, "r", encoding="utf-8-sig") as fh:
            data = json.load(fh)
    except Exception as exc:
        fail(f"trusted key file cannot be read: {exc}")
    entries = data.get("keys") if isinstance(data, dict) else data
    if not isinstance(entries, list):
        fail("trusted key file has no list of keys")
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("alg") != "ed25519":
            fail("trusted key entry must have alg ed25519")
        try:
            pub = base64.b64decode(str(entry.get("public", "")), validate=True)
        except Exception:
            fail("trusted key entry has invalid base64 public key")
        if len(pub) != 32 or entry.get("key_id") != key_id_of(pub):
            fail("trusted key entry key_id does not match public key")
        trusted[entry["key_id"]] = pub

try:
    with open(feed_path, "rb") as fh:
        payload = fh.read()
    with open(sig_path, "r", encoding="utf-8-sig") as fh:
        sig_obj = json.load(fh)
except Exception as exc:
    fail(f"could not read signed feed files: {exc}")

if not isinstance(sig_obj, dict) or sig_obj.get("alg") != "ed25519":
    fail("the feed signature is not an ed25519 signature")
kid = sig_obj.get("key_id")
pub = trusted.get(kid) if isinstance(kid, str) else None
if pub is None:
    fail(f"the feed signature was made by an untrusted key ({kid!r})")
try:
    sig_raw = base64.b64decode(str(sig_obj.get("value", "")), validate=True)
except Exception:
    fail("the feed signature value is not valid base64")
if len(sig_raw) != 64 or not verify_ed25519(pub, payload, sig_raw):
    fail("the feed signature does not match the signed feed")

try:
    feed_obj = json.loads(payload.decode("utf-8-sig"))
except Exception as exc:
    fail(f"the signed feed is not valid JSON: {exc}")
if not isinstance(feed_obj, dict) or feed_obj.get("schema_version") != 1:
    fail("the signed feed has an unsupported schema_version")
ctrl = feed_obj.get("control")
if not isinstance(ctrl, dict) or ctrl.get("version") != ver or not isinstance(ctrl.get("packages"), list):
    fail("the signed feed does not match the version in install-manifest.txt")
want_size = int(want_size_s)
matched = False
for pkg in ctrl["packages"]:
    if not isinstance(pkg, dict):
        continue
    if (pkg.get("platform") == plat and pkg.get("format") == "tar.gz"
            and pkg.get("url") == rel_url
            and str(pkg.get("sha256", "")).lower() == want_sha
            and pkg.get("size") == want_size):
        matched = True
        break
if not matched:
    fail(f"install-manifest.txt does not match the signed feed entry for {plat}")
PYEOF
  }
  verify_feed_openssl() {
    vf_feed=$1; vf_sig=$2; vf_plat=$3; vf_ver=$4; vf_rel=$5; vf_want=$6; vf_size=$7
    command -v openssl >/dev/null 2>&1 || return 127
    if command -v jq >/dev/null 2>&1; then
      sig_alg=$(jq -r '.alg // empty' "$vf_sig" 2>/dev/null) || return 1
      sig_kid=$(jq -r '.key_id // empty' "$vf_sig" 2>/dev/null) || return 1
      sig_val=$(jq -r '.value // empty' "$vf_sig" 2>/dev/null) || return 1
    else
      sig_alg=$(awk '{ if (match($0, /"alg"[[:space:]]*:[[:space:]]*"[^"]*"/)) { s=substr($0, RSTART, RLENGTH); sub(/^"alg"[[:space:]]*:[[:space:]]*"/, "", s); sub(/"$/, "", s); print s; exit } }' "$vf_sig")
      sig_kid=$(awk '{ if (match($0, /"key_id"[[:space:]]*:[[:space:]]*"[^"]*"/)) { s=substr($0, RSTART, RLENGTH); sub(/^"key_id"[[:space:]]*:[[:space:]]*"/, "", s); sub(/"$/, "", s); print s; exit } }' "$vf_sig")
      sig_val=$(awk '{ if (match($0, /"value"[[:space:]]*:[[:space:]]*"[^"]*"/)) { s=substr($0, RSTART, RLENGTH); sub(/^"value"[[:space:]]*:[[:space:]]*"/, "", s); sub(/"$/, "", s); print s; exit } }' "$vf_sig")
    fi
    if [ "$sig_alg" != "ed25519" ] || [ -z "$sig_kid" ] || [ -z "$sig_val" ]; then
      printf '%s\n' "the feed signature is not a valid ed25519 signature" >&2
      return 1
    fi
    pub_b64=""
    if [ "$sig_kid" = "$RELEASE_KEY_ID" ]; then
      pub_b64="$RELEASE_KEY_PUB"
    elif [ -n "${STRATA_UPDATE_TRUSTED_KEYS:-}" ] && [ -f "$STRATA_UPDATE_TRUSTED_KEYS" ]; then
      if command -v jq >/dev/null 2>&1; then
        pub_b64=$(jq -r --arg kid "$sig_kid" '(if type=="object" then .keys else . end)[]? | select(.alg=="ed25519" and .key_id==$kid) | .public' "$STRATA_UPDATE_TRUSTED_KEYS" 2>/dev/null | head -1)
      else
        pub_b64=$(awk -v kid="$sig_kid" '
          BEGIN { alg=""; k=""; p="" }
          /"alg"[[:space:]]*:/ { s=$0; if (match(s, /"alg"[[:space:]]*:[[:space:]]*"[^"]*"/)) { s=substr(s, RSTART, RLENGTH); sub(/^"alg"[[:space:]]*:[[:space:]]*"/, "", s); sub(/"$/, "", s); alg=s } }
          /"key_id"[[:space:]]*:/ { s=$0; if (match(s, /"key_id"[[:space:]]*:[[:space:]]*"[^"]*"/)) { s=substr(s, RSTART, RLENGTH); sub(/^"key_id"[[:space:]]*:[[:space:]]*"/, "", s); sub(/"$/, "", s); k=s } }
          /"public"[[:space:]]*:/ { s=$0; if (match(s, /"public"[[:space:]]*:[[:space:]]*"[^"]*"/)) { s=substr(s, RSTART, RLENGTH); sub(/^"public"[[:space:]]*:[[:space:]]*"/, "", s); sub(/"$/, "", s); p=s } }
          /\}/ { if (alg == "ed25519" && k == kid && p != "") { print p; exit } alg=""; k=""; p="" }
        ' "$STRATA_UPDATE_TRUSTED_KEYS")
      fi
      if [ -n "$pub_b64" ]; then
        printf '%s' "$pub_b64" | openssl base64 -d -A >"$work/pub.bin" 2>/dev/null || { printf '%s\n' "trusted key public value is not valid base64" >&2; return 1; }
        pub_len=$(wc -c <"$work/pub.bin" | tr -d ' ')
        pub_kid=$(sha "$work/pub.bin" | cut -c1-16)
        if [ "$pub_len" -ne 32 ] || [ "$pub_kid" != "$sig_kid" ]; then
          printf '%s\n' "trusted key key_id does not match public key" >&2
          return 1
        fi
      fi
    fi
    if [ -z "$pub_b64" ]; then
      printf '%s\n' "the feed signature was made by an untrusted key ($sig_kid)" >&2
      return 1
    fi
    printf '%s\n' "-----BEGIN PUBLIC KEY-----" "MCowBQYDK2VwAyEA$pub_b64" "-----END PUBLIC KEY-----" >"$work/pub.pem"
    printf '%s' "$sig_val" | openssl base64 -d -A >"$work/feed.sig.bin" 2>/dev/null || { printf '%s\n' "the feed signature value is not valid base64" >&2; return 1; }
    sig_len=$(wc -c <"$work/feed.sig.bin" | tr -d ' ')
    if [ "$sig_len" -ne 64 ]; then
      printf '%s\n' "the feed signature value must be 64 bytes" >&2
      return 1
    fi
    if ! openssl pkeyutl -verify -pubin -inkey "$work/pub.pem" -rawin -in "$vf_feed" -sigfile "$work/feed.sig.bin" >/dev/null 2>&1; then
      printf '%s\n' "the feed signature does not match the signed feed" >&2
      return 1
    fi
    if command -v jq >/dev/null 2>&1; then
      if ! jq -e --arg p "$vf_plat" --arg v "$vf_ver" --arg u "$vf_rel" --arg s "$vf_want" --argjson sz "$vf_size" \
        '.schema_version == 1 and .control.version == $v and any(.control.packages[]?; .platform == $p and .format == "tar.gz" and .url == $u and ((.sha256 | ascii_downcase) == $s) and .size == $sz)' \
        "$vf_feed" >/dev/null 2>&1; then
        printf '%s\n' "install-manifest.txt does not match the signed feed entry for $vf_plat" >&2
        return 1
      fi
    else
      if ! awk -v plat="$vf_plat" -v ver="$vf_ver" -v url="$vf_rel" -v want="$vf_want" -v sz="$vf_size" '
        BEGIN { schema_ok=0; in_ctrl=0; ctrl_depth=0; ver_ok=0; in_pkgs=0; pkg_depth=0; matched=0; p=""; f=""; u=""; s=""; z="" }
        /"schema_version"[[:space:]]*:[[:space:]]*1([,[:space:]]|$)/ { schema_ok=1 }
        /"control"[[:space:]]*:[[:space:]]*\{/ { in_ctrl=1; ctrl_depth=0 }
        in_ctrl {
          if ($0 ~ /"version"[[:space:]]*:[[:space:]]*"/) {
            tmp=$0; if (match(tmp, /"version"[[:space:]]*:[[:space:]]*"[^"]*"/)) {
              tmp=substr(tmp, RSTART, RLENGTH); sub(/^"version"[[:space:]]*:[[:space:]]*"/, "", tmp); sub(/"$/, "", tmp)
              if (tmp == ver && !in_pkgs) ver_ok=1
            }
          }
          if ($0 ~ /"packages"[[:space:]]*:[[:space:]]*\[/) { in_pkgs=1 }
          if (in_pkgs) {
            if ($0 ~ /\{/) { pkg_depth++; if (pkg_depth == 1) { p=""; f=""; u=""; s=""; z="" } }
            if (pkg_depth == 1) {
              if (match($0, /"platform"[[:space:]]*:[[:space:]]*"[^"]*"/)) { t=substr($0, RSTART, RLENGTH); sub(/^"platform"[[:space:]]*:[[:space:]]*"/, "", t); sub(/"$/, "", t); p=t }
              if (match($0, /"format"[[:space:]]*:[[:space:]]*"[^"]*"/)) { t=substr($0, RSTART, RLENGTH); sub(/^"format"[[:space:]]*:[[:space:]]*"/, "", t); sub(/"$/, "", t); f=t }
              if (match($0, /"url"[[:space:]]*:[[:space:]]*"[^"]*"/)) { t=substr($0, RSTART, RLENGTH); sub(/^"url"[[:space:]]*:[[:space:]]*"/, "", t); sub(/"$/, "", t); u=t }
              if (match($0, /"sha256"[[:space:]]*:[[:space:]]*"[^"]*"/)) { t=substr($0, RSTART, RLENGTH); sub(/^"sha256"[[:space:]]*:[[:space:]]*"/, "", t); sub(/"$/, "", t); s=tolower(t) }
              if (match($0, /"size"[[:space:]]*:[[:space:]]*[0-9]+/)) { t=substr($0, RSTART, RLENGTH); sub(/^"size"[[:space:]]*:[[:space:]]*/, "", t); z=t }
            }
            if ($0 ~ /\}/) {
              if (pkg_depth == 1 && p == plat && f == "tar.gz" && u == url && s == want && z == sz) matched=1
              pkg_depth--
            }
            if ($0 ~ /\]/) { in_pkgs=0 }
          }
          opens = gsub(/\{/, "{"); closes = gsub(/\}/, "}")
          ctrl_depth += opens - closes
          if (ctrl_depth <= 0) in_ctrl=0
        }
        END { exit !(schema_ok && ver_ok && matched) }
      ' "$vf_feed"; then
        printf '%s\n' "install-manifest.txt does not match the signed feed entry for $vf_plat" >&2
        return 1
      fi
    fi
    return 0
  }

  work=$(mktemp -d "${TMPDIR:-/tmp}/strata-install.XXXXXX") || die "cannot make a temporary folder"
  trap 'rm -rf "$work"' EXIT INT TERM
  host=$(printf '%s' "$FEED" | sed -n 's#^[A-Za-z][A-Za-z0-9+.-]*://\([^/:]*\).*#\1#p')
  host=${host:-$FEED}
  fetch "$FEED/install-manifest.txt" "$work/manifest.txt" || die "$host did not answer (or this computer is offline), so the installer could not start. Check that this computer can open https://$host, then run the same line again. Nothing was installed."
  line=$(awk -v p="$platform" '{ sub(/\r$/, "") } $1 == p { print; exit }' "$work/manifest.txt")   # a manifest saved with CRLF line ends reads the same
  [ -n "$line" ] || die "this release has no Terminal for $platform."
  # Parse fields without pathname expansion (globbing) or unquoted word splitting.
  manifest_plat=""; version=""; rel=""; want=""; size=""; extra=""
  set -f
  IFS=$(printf ' \t') read -r manifest_plat version rel want size extra <<EOF
$line
EOF
  set +f
  [ "$manifest_plat" = "$platform" ] && [ -z "$extra" ] || die "install-manifest.txt has a malformed entry for $platform. Nothing was installed."
  validate_version "$version" || die "install-manifest.txt names an invalid version ($version). Nothing was installed."
  validate_rel "$rel" || die "install-manifest.txt names an invalid archive path ($rel). Nothing was installed."
  want=$(printf '%s' "$want" | tr 'A-F' 'a-f')
  printf '%s\n' "$want" | LC_ALL=C grep -Eq '^[0-9a-f]{64}$' || die "install-manifest.txt has an invalid SHA-256 checksum. Nothing was installed."
  printf '%s\n' "$size" | LC_ALL=C grep -Eq '^[0-9]+$' || die "install-manifest.txt has an invalid archive size. Nothing was installed."

  # Verify the signed feed independently BEFORE downloading or unpacking any archive.
  if [ "${STRATA_INSTALL_TEST_TRUST:-}" = 1 ]; then
    fetch "$FEED/test-trust.json" "$work/test-trust.json" || die "the test feed has no test-trust.json"
    STRATA_UPDATE_TRUSTED_KEYS="$work/test-trust.json"; export STRATA_UPDATE_TRUSTED_KEYS
  fi
  feed_file="strata-feed.json"
  if [ "$platform" = linux-aarch64 ]; then
    feed_file="strata-feed-linux-aarch64.json"
  fi
  say "Checking the release's signature…"
  fetch "$FEED/$feed_file" "$work/feed.json" || die "the release folder has no signed feed ($feed_file), so nothing was installed."
  fetch "$FEED/$feed_file.sig" "$work/feed.json.sig" || die "the release folder has no feed signature ($feed_file.sig), so nothing was installed."
  if py3=$(find_python3); then
    if ! verify_feed_python "$py3" "$work/feed.json" "$work/feed.json.sig" "$platform" "$version" "$rel" "$want" "$size" 2>"$work/sig.err"; then
      sed -e 's/^/    /' "$work/sig.err" >&2
      die "the release folder's signed feed could not be verified before unpacking, so nothing was installed."
    fi
  elif command -v openssl >/dev/null 2>&1; then
    if ! verify_feed_openssl "$work/feed.json" "$work/feed.json.sig" "$platform" "$version" "$rel" "$want" "$size" 2>"$work/sig.err"; then
      sed -e 's/^/    /' "$work/sig.err" >&2
      die "the release folder's signed feed could not be verified before unpacking, so nothing was installed."
    fi
  else
    die "cannot verify the release signature before unpacking: install python3 or OpenSSL 1.1.1+ and run this again. Nothing was installed."
  fi

  say "  Terminal $version ($(( size / 1048576 )) MB)"
  say "Downloading…"
  fetch "$FEED/$rel" "$work/terminal.tar.gz" || die "the download stopped: $host did not answer, or no data came for 60 seconds. Run the same line again; nothing was installed."
  got=$(sha "$work/terminal.tar.gz")
  [ "$got" = "$want" ] || die "the download does not match the release's checksum (got $got, wanted $want). It was not installed; try again, and if it repeats the release folder is damaged."
  say "  Checksum ok."

  # ---- 3. unpack
  mkdir -p "$DATA_DIR/terminal" "$BIN_DIR"
  terminal_root=$(cd "$DATA_DIR/terminal" && pwd -P) || die "cannot access install directory: $DATA_DIR/terminal"
  dest="$terminal_root/$version"
  case "$dest" in
    "$terminal_root"/*)
      rel_dest=${dest#"$terminal_root"/}
      case "$rel_dest" in ""|.|..|*/*) die "refusing unsafe install destination: $dest" ;; esac ;;
    *) die "refusing unsafe install destination: $dest" ;;
  esac
  rm -rf "$dest.incoming"; mkdir -p "$dest.incoming"
  tar -xzf "$work/terminal.tar.gz" -C "$dest.incoming" || { rm -rf "$dest.incoming"; die "the archive could not be unpacked (is the disk full?). Nothing was installed."; }
  if [ ! -f "$dest.incoming/bin/strata" ]; then                  # an archive with one top folder (a terminal archive instead of the feed's control package)
    inner=""
    for d in "$dest.incoming"/*/; do
      if [ -f "${d}bin/strata" ]; then inner=$d; break; fi
    done
    if [ -n "$inner" ]; then
      mv "${inner%/}" "$dest.inner" && rm -rf "$dest.incoming" && mv "$dest.inner" "$dest.incoming"
    fi
  fi
  [ -f "$dest.incoming/bin/strata" ] || { rm -rf "$dest.incoming"; die "the archive does not look like a Strata Terminal (no bin/strata). Nothing was installed."; }
  chmod +x "$dest.incoming/bin/strata" 2>/dev/null || true

  # ---- 4. enforce local feed policy & anti-downgrade with the verified Terminal
  if ! "$dest.incoming/bin/strata" update --check --no-engine --feed "$FEED" >"$work/check.txt" 2>&1; then
    sed -e 's/^/    /' "$work/check.txt" >&2
    rm -rf "$dest.incoming"
    die "the release folder's signed feed could not be verified, so nothing was installed. The reason is printed above; if it names a newer feed already accepted here, use the newest release folder, or follow the step it gives. If you trust this source and see no such reason, ask its owner to publish a signed feed."
  fi
  say "  Signature ok."

  # ---- 5. in place
  rm -rf "$dest"
  mv "$dest.incoming" "$dest"
  ln -sfn "$dest" "$DATA_DIR/terminal/current"
  ln -sf "$DATA_DIR/terminal/current/bin/strata" "$BIN_DIR/strata"
  case ":$PATH:" in
    *":$BIN_DIR:"*) say "Installed. Run: strata launch" ;;
    *) say "Installed. Run: $BIN_DIR/strata launch"
       say "  (To type just 'strata', add this line to your shell profile: export PATH=\"$BIN_DIR:\$PATH\")" ;;
  esac
}

main "$@"
