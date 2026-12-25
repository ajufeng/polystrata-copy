// src/poly/session_file_io_test.cpp - Regression tests for hardened session file I/O.
//
// Verifies:
// - Roundtrip SAVE/RESTORE across small and multi-buffer (>64 KiB) payloads.
// - Stale regular .part replacement, target overwrite, and abort() cleanup.
// - POSIX: .part is created directly with mode 0600 (zero 0644 -> 0600 window)
//   even under umask 0022; final file keeps mode 0600; symlinks at .part, at the
//   target (before open and before commit), and on RESTORE are rejected with
//   SessionError::invalid; directories and FIFOs are rejected without hanging.
// - Windows: saved files carry a protected owner-only DACL, directories are
//   rejected, and symlinks/reparse points are rejected when symlink creation is
//   permitted in the test environment.
#include "session_file_io.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <aclapi.h>
#include <process.h>
#else
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using strata::core::SessionError;
using strata::poly::SessionFileReader;
using strata::poly::SessionFileWriter;

namespace {

int g_failures = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

struct TempDir {
    fs::path path;

    TempDir() {
        const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
#ifdef _WIN32
        const unsigned long pid = (unsigned long) _getpid();
#else
        const unsigned long pid = (unsigned long) ::getpid();
#endif
        path = fs::temp_directory_path() /
               ("polystrata-session-io-test-" + std::to_string(pid) + "-" + std::to_string((long long) now));
        std::error_code ec;
        fs::create_directories(path, ec);
    }

    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

std::string read_text_file(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

void write_text_file(const fs::path& p, const std::string& content) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out.write(content.data(), (std::streamsize) content.size());
}

void test_roundtrip_and_lifecycle(const fs::path& root) {
    // 1. Multi-buffer (> 64 KiB) roundtrip
    std::vector<uint8_t> payload(200000);
    for (size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xffu);

    const fs::path snap = root / "roundtrip.bin";
    {
        SessionFileWriter w;
        check(w.open(snap), "open new session snapshot");
        check(w.write(payload.data(), 13), "write small header chunk");
        check(w.write(payload.data() + 13, 100000), "write large (>buf) middle chunk");
        check(w.write(payload.data() + 100013, payload.size() - 100013), "write trailing chunk");
        check(w.commit(), "commit new session snapshot");
    }
    check(fs::exists(snap), "committed snapshot exists");
    check(!fs::exists(fs::path(snap).concat(".part")), "no .part file left after commit");

    {
        SessionFileReader r;
        uint64_t sz = 0;
        check(r.open(snap, sz), "open committed snapshot for restore");
        check(sz == payload.size(), "reported file size matches written payload");
        std::vector<uint8_t> got(payload.size(), 0);
        check(r.read_exact(got.data(), 17), "read small prefix");
        check(r.read_exact(got.data() + 17, 100000), "read large (>buf) chunk");
        check(r.read_exact(got.data() + 100017, got.size() - 100017), "read tail");
        check(got == payload, "restored bytes match saved bytes exactly");
        uint8_t extra = 0;
        check(!r.read_exact(&extra, 1), "read past EOF returns false");
    }

    // 2. Stale regular .part file is replaced cleanly; existing target is overwritten atomically
    const fs::path stale_part = fs::path(snap).concat(".part");
    write_text_file(stale_part, "stale-part-data");
    const std::string updated = "updated-session-body";
    {
        SessionFileWriter w;
        check(w.open(snap), "open overwrites stale regular .part and existing regular target");
        check(w.write(updated.data(), updated.size()), "write updated payload");
        check(w.commit(), "commit updated payload");
    }
    check(read_text_file(snap) == updated, "target contains updated payload");
    check(!fs::exists(stale_part), "no .part left after overwrite commit");

    // 3. abort() / destructor removes .part and leaves existing target intact
    {
        SessionFileWriter w;
        check(w.open(snap), "open for abort test");
        check(w.write("partial", 7), "write partial bytes");
        check(fs::exists(stale_part), ".part exists while writer is open");
    }
    check(!fs::exists(stale_part), "destructor removed uncommitted .part");
    check(read_text_file(snap) == updated, "existing target untouched after aborted save");

    // 4. Directory rejection on both SAVE and RESTORE, and missing file on RESTORE
    const fs::path subdir = root / "subdir";
    std::error_code ec;
    fs::create_directory(subdir, ec);
    {
        SessionFileWriter w;
        check(!w.open(subdir), "SAVE rejects directory target");
        check(w.error_kind() == SessionError::invalid, "SAVE directory target reports SessionError::invalid");
    }
    {
        SessionFileReader r;
        uint64_t sz = 0;
        check(!r.open(subdir, sz), "RESTORE rejects directory");
        check(r.error_kind() == SessionError::invalid, "RESTORE directory reports SessionError::invalid");
    }
    {
        SessionFileReader r;
        uint64_t sz = 0;
        check(!r.open(root / "does-not-exist.bin", sz), "RESTORE missing file fails");
        check(r.error_kind() == SessionError::io, "RESTORE missing file reports SessionError::io");
    }
}

#ifndef _WIN32
void test_posix_permissions_and_symlinks(const fs::path& root) {
    // Set permissive umask (0022) to prove .part is born 0600 with zero 0644 -> 0600 window.
    const mode_t old_umask = ::umask(0022);
    struct UmaskRestore {
        mode_t prev;
        ~UmaskRestore() { (void) ::umask(prev); }
    } restore_umask{old_umask};

    // 1. Verify .part mode is 0600 immediately upon open() and final file mode is 0600 after commit().
    const fs::path priv = root / "private.bin";
    const fs::path priv_part = fs::path(priv).concat(".part");
    {
        SessionFileWriter w;
        check(w.open(priv), "POSIX: open private session");
        struct stat st {};
        check(::lstat(priv_part.c_str(), &st) == 0, "POSIX: lstat open .part succeeds");
        check(S_ISREG(st.st_mode), "POSIX: .part is a regular file");
        check((st.st_mode & 0777) == 0600, "POSIX: .part is born mode 0600 (zero group/world exposure)");
        check(w.write("secret-session", 14), "POSIX: write private payload");
        check(w.commit(), "POSIX: commit private session");
    }
    {
        struct stat st {};
        check(::lstat(priv.c_str(), &st) == 0, "POSIX: lstat committed file succeeds");
        check((st.st_mode & 0777) == 0600, "POSIX: committed snapshot retains mode 0600");
    }

    // 2. SAVE refuses a symlink at <path>.part (existing target) and leaves victim untouched.
    const fs::path victim = root / "victim.txt";
    write_text_file(victim, "DO-NOT-OVERWRITE");
    const fs::path part_attack = root / "part_attack.bin";
    const fs::path part_attack_link = fs::path(part_attack).concat(".part");
    check(::symlink(victim.c_str(), part_attack_link.c_str()) == 0, "POSIX: create .part symlink");
    {
        SessionFileWriter w;
        check(!w.open(part_attack), "POSIX: SAVE rejects symlink at .part");
        check(w.error_kind() == SessionError::invalid, "POSIX: SAVE .part symlink returns SessionError::invalid");
    }
    check(read_text_file(victim) == "DO-NOT-OVERWRITE", "POSIX: .part symlink victim untouched");
    check(fs::is_symlink(part_attack_link), "POSIX: pre-existing .part symlink not removed");

    // 3. SAVE refuses a dangling symlink at <path>.part without creating target.
    const fs::path dangling_target = root / "must_not_exist.txt";
    const fs::path dangling_save = root / "dangling_part.bin";
    const fs::path dangling_part_link = fs::path(dangling_save).concat(".part");
    check(::symlink(dangling_target.c_str(), dangling_part_link.c_str()) == 0, "POSIX: create dangling .part symlink");
    {
        SessionFileWriter w;
        check(!w.open(dangling_save), "POSIX: SAVE rejects dangling symlink at .part");
        check(w.error_kind() == SessionError::invalid, "POSIX: dangling .part symlink returns SessionError::invalid");
    }
    check(!fs::exists(dangling_target), "POSIX: dangling .part symlink target was never created");

    // 4. SAVE refuses a symlink at the destination <path> before writing.
    const fs::path dst_link = root / "dst_symlink.bin";
    check(::symlink(victim.c_str(), dst_link.c_str()) == 0, "POSIX: create target symlink");
    {
        SessionFileWriter w;
        check(!w.open(dst_link), "POSIX: SAVE rejects symlink at target path");
        check(w.error_kind() == SessionError::invalid, "POSIX: target symlink returns SessionError::invalid");
    }
    check(read_text_file(victim) == "DO-NOT-OVERWRITE", "POSIX: target symlink victim untouched");
    check(!fs::exists(fs::path(dst_link).concat(".part")), "POSIX: target symlink refusal leaves no .part");

    // 5. SAVE refuses a symlink planted at destination <path> between open() and commit().
    const fs::path race_dst = root / "race_dst.bin";
    {
        SessionFileWriter w;
        check(w.open(race_dst), "POSIX: open for commit-time symlink check");
        check(w.write("new-data", 8), "POSIX: write before commit-time symlink check");
        check(::symlink(victim.c_str(), race_dst.c_str()) == 0, "POSIX: plant target symlink before commit");
        check(!w.commit(), "POSIX: commit rejects symlink planted at destination");
        check(w.error_kind() == SessionError::invalid, "POSIX: commit-time symlink returns SessionError::invalid");
    }
    check(read_text_file(victim) == "DO-NOT-OVERWRITE", "POSIX: commit-time symlink victim untouched");
    check(!fs::exists(fs::path(race_dst).concat(".part")), "POSIX: commit-time refusal removes .part");

    // 6. RESTORE refuses a symlink (valid and dangling) with O_NOFOLLOW.
    const fs::path restore_link = root / "restore_link.bin";
    check(::symlink(priv.c_str(), restore_link.c_str()) == 0, "POSIX: create RESTORE symlink");
    {
        SessionFileReader r;
        uint64_t sz = 0;
        check(!r.open(restore_link, sz), "POSIX: RESTORE rejects symlink to regular file");
        check(r.error_kind() == SessionError::invalid, "POSIX: RESTORE symlink returns SessionError::invalid");
    }
    const fs::path restore_dangling = root / "restore_dangling.bin";
    check(::symlink(dangling_target.c_str(), restore_dangling.c_str()) == 0, "POSIX: create dangling RESTORE symlink");
    {
        SessionFileReader r;
        uint64_t sz = 0;
        check(!r.open(restore_dangling, sz), "POSIX: RESTORE rejects dangling symlink");
        check(r.error_kind() == SessionError::invalid, "POSIX: RESTORE dangling symlink returns SessionError::invalid");
    }

    // 7. RESTORE refuses a FIFO without hanging (O_NONBLOCK + S_ISREG).
    const fs::path fifo = root / "not_a_file.fifo";
    if (::mkfifo(fifo.c_str(), 0600) == 0) {
        SessionFileReader r;
        uint64_t sz = 0;
        check(!r.open(fifo, sz), "POSIX: RESTORE rejects FIFO without hanging");
        check(r.error_kind() == SessionError::invalid, "POSIX: RESTORE FIFO returns SessionError::invalid");
    }
}
#else
void test_windows_dacl_and_reparse_points(const fs::path& root) {
    // 1. Verify saved file has a protected DACL granting access only to the current user SID.
    const fs::path priv = root / "win_private.bin";
    {
        SessionFileWriter w;
        check(w.open(priv), "Win32: open private session");
        check(w.write("win-secret", 10), "Win32: write private payload");
        check(w.commit(), "Win32: commit private session");
    }

    HANDLE token = nullptr;
    check(::OpenProcessToken(::GetCurrentProcess(), TOKEN_QUERY, &token) != 0, "Win32: OpenProcessToken");
    if (token) {
        DWORD needed = 0;
        (void) ::GetTokenInformation(token, TokenUser, nullptr, 0, &needed);
        std::vector<uint8_t> buf(needed);
        if (needed > 0 && ::GetTokenInformation(token, TokenUser, buf.data(), needed, &needed)) {
            PSID my_sid = reinterpret_cast<const TOKEN_USER*>(buf.data())->User.Sid;
            PACL dacl = nullptr;
            PSECURITY_DESCRIPTOR sd = nullptr;
            const DWORD rc = ::GetNamedSecurityInfoW(priv.c_str(), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION, nullptr,
                                                     nullptr, &dacl, nullptr, &sd);
            check(rc == ERROR_SUCCESS && dacl != nullptr && sd != nullptr, "Win32: GetNamedSecurityInfoW succeeded");
            if (rc == ERROR_SUCCESS && dacl != nullptr && sd != nullptr) {
                SECURITY_DESCRIPTOR_CONTROL ctrl = 0;
                DWORD rev = 0;
                check(::GetSecurityDescriptorControl(sd, &ctrl, &rev) != 0 && (ctrl & SE_DACL_PROTECTED) != 0,
                      "Win32: saved session file DACL is protected (no inherited ACEs)");
                ACL_SIZE_INFORMATION asi{};
                check(::GetAclInformation(dacl, &asi, sizeof(asi), AclSizeInformation) != 0 && asi.AceCount == 1,
                      "Win32: saved session file DACL contains exactly 1 ACE (owner only)");
                LPVOID raw_ace = nullptr;
                if (asi.AceCount == 1 && ::GetAce(dacl, 0, &raw_ace)) {
                    const auto* ace = static_cast<const ACCESS_ALLOWED_ACE*>(raw_ace);
                    check(ace->Header.AceType == ACCESS_ALLOWED_ACE_TYPE, "Win32: ACE is ACCESS_ALLOWED");
                    check(::EqualSid(const_cast<DWORD*>(&ace->SidStart), my_sid) != 0,
                          "Win32: sole ACE belongs to current user SID");
                }
            }
            if (sd) ::LocalFree(sd);
        }
        ::CloseHandle(token);
    }

    // 2. Test symlink rejection when the environment permits creating file symlinks.
    const fs::path victim = root / "victim.txt";
    write_text_file(victim, "DO-NOT-OVERWRITE");
    const fs::path restore_link = root / "restore_link.bin";
    const DWORD flags = 0x2;  // SYMBOLIC_LINK_FLAG_ALLOW_UNPRIVILEGED_CREATE
    if (::CreateSymbolicLinkW(restore_link.c_str(), priv.c_str(), flags) != 0 ||
        ::CreateSymbolicLinkW(restore_link.c_str(), priv.c_str(), 0) != 0) {
        {
            SessionFileReader r;
            uint64_t sz = 0;
            check(!r.open(restore_link, sz), "Win32: RESTORE rejects file symlink");
            check(r.error_kind() == SessionError::invalid, "Win32: RESTORE symlink returns SessionError::invalid");
        }
        const fs::path part_attack = root / "part_attack.bin";
        const fs::path part_link = fs::path(part_attack).concat(".part");
        if (::CreateSymbolicLinkW(part_link.c_str(), victim.c_str(), flags) != 0 ||
            ::CreateSymbolicLinkW(part_link.c_str(), victim.c_str(), 0) != 0) {
            SessionFileWriter w;
            check(!w.open(part_attack), "Win32: SAVE rejects .part symlink");
            check(w.error_kind() == SessionError::invalid, "Win32: SAVE .part symlink returns SessionError::invalid");
            check(read_text_file(victim) == "DO-NOT-OVERWRITE", "Win32: .part symlink victim untouched");
        }
        const fs::path dst_link = root / "dst_link.bin";
        if (::CreateSymbolicLinkW(dst_link.c_str(), victim.c_str(), flags) != 0 ||
            ::CreateSymbolicLinkW(dst_link.c_str(), victim.c_str(), 0) != 0) {
            SessionFileWriter w;
            check(!w.open(dst_link), "Win32: SAVE rejects destination symlink");
            check(w.error_kind() == SessionError::invalid, "Win32: SAVE target symlink returns SessionError::invalid");
            check(read_text_file(victim) == "DO-NOT-OVERWRITE", "Win32: target symlink victim untouched");
        }
    } else {
        std::printf("poly_session_file_io_test: Win32 symlink creation not permitted (err=%lu); skipped symlink subtests\n",
                    (unsigned long) ::GetLastError());
    }
}
#endif

}  // namespace

int main() {
    TempDir tmp;
    check(fs::is_directory(tmp.path), "created temporary test directory");
    test_roundtrip_and_lifecycle(tmp.path);
#ifndef _WIN32
    test_posix_permissions_and_symlinks(tmp.path);
#else
    test_windows_dacl_and_reparse_points(tmp.path);
#endif
    if (g_failures != 0) {
        std::fprintf(stderr, "poly_session_file_io_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("poly_session_file_io_test: OK\n");
    return 0;
}
