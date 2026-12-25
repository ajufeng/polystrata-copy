// src/poly/session_file_io.hpp - Hardened session snapshot file I/O for strata-poly.
//
// Enforces symlink / reparse-point rejection on both SAVE (.part and target) and
// RESTORE, and creates staging .part files directly with owner-only permissions
// (POSIX mode 0600 via openat(..., O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
// Windows owner-only protected DACL via CreateFileW + SECURITY_ATTRIBUTES) so no
// 0644 -> 0600 exposure window exists.
#pragma once

#include "strata/core/conversation_file.hpp"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <sddl.h>
#ifdef _MSC_VER
#pragma comment(lib, "advapi32.lib")
#endif
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::poly {

namespace session_io_detail {

using strata::core::SessionError;

inline constexpr size_t kIoChunkCap = size_t(1) << 30;  // <= INT_MAX for macOS/Windows I/O calls

#ifdef _WIN32
struct LocalFreeDeleter {
    void operator()(void* p) const noexcept {
        if (p) ::LocalFree(p);
    }
};

inline SessionError win_error_kind(DWORD code) noexcept {
    switch (code) {
        case ERROR_DISK_FULL:
        case ERROR_HANDLE_DISK_FULL:
        case ERROR_FILE_TOO_LARGE:
            return SessionError::storage;
        case ERROR_NOT_ENOUGH_MEMORY:
        case ERROR_OUTOFMEMORY:
            return SessionError::memory;
        default:
            return SessionError::io;
    }
}

inline std::string win_error_msg(DWORD code) {
    char msg[256] = {};
    const DWORD n = ::FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, code, 0, msg,
                                     (DWORD) sizeof(msg), nullptr);
    std::string s(msg, n);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '.')) s.pop_back();
    return s.empty() ? ("Windows error " + std::to_string((unsigned long) code)) : s;
}

inline bool build_owner_only_sd(std::unique_ptr<void, LocalFreeDeleter>& sd_out, std::string& err_out) {
    HANDLE token = nullptr;
    if (!::OpenProcessToken(::GetCurrentProcess(), TOKEN_QUERY, &token)) {
        err_out = "OpenProcessToken failed: " + win_error_msg(::GetLastError());
        return false;
    }
    struct TokenCloser {
        HANDLE h;
        ~TokenCloser() noexcept {
            if (h) ::CloseHandle(h);
        }
    } token_guard{token};

    DWORD needed = 0;
    (void) ::GetTokenInformation(token, TokenUser, nullptr, 0, &needed);
    const DWORD size_err = ::GetLastError();
    if (needed == 0 || size_err != ERROR_INSUFFICIENT_BUFFER) {
        err_out = "GetTokenInformation size query failed: " + win_error_msg(size_err);
        return false;
    }
    std::vector<uint8_t> buf(needed);
    if (!::GetTokenInformation(token, TokenUser, buf.data(), needed, &needed)) {
        err_out = "GetTokenInformation failed: " + win_error_msg(::GetLastError());
        return false;
    }
    const TOKEN_USER* tu = reinterpret_cast<const TOKEN_USER*>(buf.data());
    LPWSTR sid_raw = nullptr;
    if (!::ConvertSidToStringSidW(tu->User.Sid, &sid_raw) || !sid_raw) {
        err_out = "ConvertSidToStringSidW failed: " + win_error_msg(::GetLastError());
        return false;
    }
    std::unique_ptr<void, LocalFreeDeleter> sid_guard(sid_raw);

    // D:P protects the DACL from parent-directory inheritance; grant full access only to the current user SID.
    std::wstring sddl = L"D:P(A;;FA;;;";
    sddl += sid_raw;
    sddl += L")";
    PSECURITY_DESCRIPTOR sd = nullptr;
    if (!::ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl.c_str(), SDDL_REVISION_1, &sd, nullptr) || !sd) {
        err_out = "ConvertStringSecurityDescriptorToSecurityDescriptorW failed: " + win_error_msg(::GetLastError());
        return false;
    }
    sd_out.reset(sd);
    return true;
}
#else
inline SessionError errno_kind(int e) noexcept {
    switch (e) {
        case ENOSPC:
#ifdef EDQUOT
        case EDQUOT:
#endif
        case EFBIG:
            return SessionError::storage;
        case ENOMEM:
            return SessionError::memory;
        default:
            return SessionError::io;
    }
}
#endif

}  // namespace session_io_detail

// Atomic owner-private writer for strata-poly session and pin files.
// Writes to `<path>.part` created exclusively with owner-only permissions and
// without following symlinks/reparse points, then renames over `<path>`.
class SessionFileWriter {
public:
    static constexpr size_t kBufBytes = 64u << 10;

    SessionFileWriter() = default;
    SessionFileWriter(const SessionFileWriter&) = delete;
    SessionFileWriter& operator=(const SessionFileWriter&) = delete;
    ~SessionFileWriter() noexcept { abort(); }

    bool open(const std::filesystem::path& target_path) {
        abort();
        kind_ = strata::core::SessionError::none;
        error_.clear();

        const std::filesystem::path leaf = target_path.filename();
        if (leaf.empty() || leaf == "." || leaf == "..") {
            return fail(strata::core::SessionError::invalid, "session path names no file");
        }
        target_path_ = target_path;
        part_path_ = target_path;
        part_path_ += ".part";

#ifdef _WIN32
        const DWORD dst_attr = ::GetFileAttributesW(target_path_.c_str());
        if (dst_attr != INVALID_FILE_ATTRIBUTES) {
            if (dst_attr & FILE_ATTRIBUTE_REPARSE_POINT)
                return fail(strata::core::SessionError::invalid, "destination path is a link or reparse point, not a file");
            if (dst_attr & FILE_ATTRIBUTE_DIRECTORY)
                return fail(strata::core::SessionError::invalid, "destination path is not a regular file");
        } else {
            const DWORD gle = ::GetLastError();
            if (gle != ERROR_FILE_NOT_FOUND && gle != ERROR_PATH_NOT_FOUND)
                return fail(session_io_detail::win_error_kind(gle), session_io_detail::win_error_msg(gle));
        }

        const DWORD part_attr = ::GetFileAttributesW(part_path_.c_str());
        if (part_attr != INVALID_FILE_ATTRIBUTES) {
            if (part_attr & FILE_ATTRIBUTE_REPARSE_POINT)
                return fail(strata::core::SessionError::invalid, "staging path is a link or reparse point, not a file");
            if (part_attr & FILE_ATTRIBUTE_DIRECTORY)
                return fail(strata::core::SessionError::invalid, "staging path is not a regular file");
            if (!::DeleteFileW(part_path_.c_str())) {
                const DWORD gle = ::GetLastError();
                if (gle != ERROR_FILE_NOT_FOUND)
                    return fail(session_io_detail::win_error_kind(gle), session_io_detail::win_error_msg(gle));
            }
        } else {
            const DWORD gle = ::GetLastError();
            if (gle != ERROR_FILE_NOT_FOUND && gle != ERROR_PATH_NOT_FOUND)
                return fail(session_io_detail::win_error_kind(gle), session_io_detail::win_error_msg(gle));
        }

        std::unique_ptr<void, session_io_detail::LocalFreeDeleter> sd;
        std::string sd_err;
        if (!session_io_detail::build_owner_only_sd(sd, sd_err))
            return fail(strata::core::SessionError::io, sd_err);

        SECURITY_ATTRIBUTES sa{};
        sa.nLength = sizeof(sa);
        sa.lpSecurityDescriptor = sd.get();
        sa.bInheritHandle = FALSE;

        h_ = ::CreateFileW(part_path_.c_str(), GENERIC_WRITE, 0, &sa, CREATE_NEW,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h_ == INVALID_HANDLE_VALUE) {
            const DWORD gle = ::GetLastError();
            const DWORD after_attr = ::GetFileAttributesW(part_path_.c_str());
            if (after_attr != INVALID_FILE_ATTRIBUTES && (after_attr & FILE_ATTRIBUTE_REPARSE_POINT))
                return fail(strata::core::SessionError::invalid, "staging path is a link or reparse point, not a file");
            return fail(session_io_detail::win_error_kind(gle), session_io_detail::win_error_msg(gle));
        }
        owns_part_ = true;

        BY_HANDLE_FILE_INFORMATION info{};
        if (!::GetFileInformationByHandle(h_, &info)) {
            const DWORD gle = ::GetLastError();
            abort();
            return fail(session_io_detail::win_error_kind(gle), session_io_detail::win_error_msg(gle));
        }
        if (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) {
            abort();
            return fail(strata::core::SessionError::invalid, "staging path is a link or reparse point, not a file");
        }
        if ((info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || ::GetFileType(h_) != FILE_TYPE_DISK) {
            abort();
            return fail(strata::core::SessionError::invalid, "staging file is not a regular file");
        }
#else
        const std::filesystem::path dir =
            target_path_.has_parent_path() ? target_path_.parent_path() : std::filesystem::path(".");
        dirfd_ = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (dirfd_ < 0) {
            const int e = errno;
            return fail(session_io_detail::errno_kind(e),
                        std::string("the folder of the file: ") + std::strerror(e));
        }
        leaf_ = leaf.native();
        part_leaf_ = leaf_ + ".part";

        struct stat dst_st {};
        if (::fstatat(dirfd_, leaf_.c_str(), &dst_st, AT_SYMLINK_NOFOLLOW) == 0) {
            if (S_ISLNK(dst_st.st_mode)) {
                abort();
                return fail(strata::core::SessionError::invalid, "destination path is a symbolic link, not a file");
            }
            if (!S_ISREG(dst_st.st_mode)) {
                abort();
                return fail(strata::core::SessionError::invalid, "destination path is not a regular file");
            }
        } else if (errno != ENOENT) {
            const int e = errno;
            abort();
            return fail(session_io_detail::errno_kind(e),
                        std::string("cannot inspect destination path: ") + std::strerror(e));
        }

        struct stat part_st {};
        if (::fstatat(dirfd_, part_leaf_.c_str(), &part_st, AT_SYMLINK_NOFOLLOW) == 0) {
            if (S_ISLNK(part_st.st_mode)) {
                abort();
                return fail(strata::core::SessionError::invalid, "staging path is a symbolic link, not a file");
            }
            if (!S_ISREG(part_st.st_mode)) {
                abort();
                return fail(strata::core::SessionError::invalid, "staging path is not a regular file");
            }
            if (::unlinkat(dirfd_, part_leaf_.c_str(), 0) != 0 && errno != ENOENT) {
                const int e = errno;
                abort();
                return fail(session_io_detail::errno_kind(e),
                            std::string("cannot remove stale staging file: ") + std::strerror(e));
            }
        } else if (errno != ENOENT) {
            const int e = errno;
            abort();
            return fail(session_io_detail::errno_kind(e),
                        std::string("cannot inspect staging path: ") + std::strerror(e));
        }

        fd_ = ::openat(dirfd_, part_leaf_.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (fd_ < 0) {
            const int e = errno;
            if (e == ELOOP) {
                abort();
                return fail(strata::core::SessionError::invalid, "staging path is a symbolic link, not a file");
            }
            if (e == EEXIST) {
                struct stat race_st {};
                if (::fstatat(dirfd_, part_leaf_.c_str(), &race_st, AT_SYMLINK_NOFOLLOW) == 0 &&
                    S_ISLNK(race_st.st_mode)) {
                    abort();
                    return fail(strata::core::SessionError::invalid, "staging path is a symbolic link, not a file");
                }
            }
            abort();
            return fail(session_io_detail::errno_kind(e),
                        std::string("cannot create staging file: ") + std::strerror(e));
        }
        owns_part_ = true;

        struct stat created_st {};
        if (::fstat(fd_, &created_st) != 0) {
            const int e = errno;
            abort();
            return fail(session_io_detail::errno_kind(e),
                        std::string("cannot stat staging file: ") + std::strerror(e));
        }
        if (!S_ISREG(created_st.st_mode)) {
            abort();
            return fail(strata::core::SessionError::invalid, "staging file is not a regular file");
        }
        if ((created_st.st_mode & 0777) != 0600) {
            (void) ::fchmod(fd_, 0600);
        }
#endif

        buf_.resize(kBufBytes);
        buf_used_ = 0;
        return true;
    }

    bool write(const void* data, size_t n) {
        if (!is_open()) return false;
        if (n == 0) return true;
        const uint8_t* p = static_cast<const uint8_t*>(data);
        if (buf_used_ + n <= buf_.size()) {
            std::memcpy(buf_.data() + buf_used_, p, n);
            buf_used_ += n;
            return true;
        }
        if (!flush_buffer()) return false;
        if (n >= buf_.size()) return write_raw(p, n);
        std::memcpy(buf_.data(), p, n);
        buf_used_ = n;
        return true;
    }

    bool commit() {
        if (!is_open()) return false;
        if (!flush_buffer()) {
            abort();
            return false;
        }
#ifdef _WIN32
        const BOOL closed = ::CloseHandle(h_);
        h_ = INVALID_HANDLE_VALUE;
        if (!closed) {
            const DWORD gle = ::GetLastError();
            abort();
            return fail(session_io_detail::win_error_kind(gle), session_io_detail::win_error_msg(gle));
        }
        const DWORD dst_attr = ::GetFileAttributesW(target_path_.c_str());
        if (dst_attr != INVALID_FILE_ATTRIBUTES) {
            if (dst_attr & FILE_ATTRIBUTE_REPARSE_POINT) {
                abort();
                return fail(strata::core::SessionError::invalid, "destination path is a link or reparse point, not a file");
            }
            if (dst_attr & FILE_ATTRIBUTE_DIRECTORY) {
                abort();
                return fail(strata::core::SessionError::invalid, "destination path is not a regular file");
            }
        }
        if (!::MoveFileExW(part_path_.c_str(), target_path_.c_str(),
                           MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            const DWORD gle = ::GetLastError();
            abort();
            return fail(session_io_detail::win_error_kind(gle), session_io_detail::win_error_msg(gle));
        }
        owns_part_ = false;
        return true;
#else
        const int close_rc = ::close(fd_);
        fd_ = -1;
        if (close_rc != 0) {
            const int e = errno;
            abort();
            return fail(session_io_detail::errno_kind(e), std::strerror(e));
        }
        struct stat dst_st {};
        if (::fstatat(dirfd_, leaf_.c_str(), &dst_st, AT_SYMLINK_NOFOLLOW) == 0) {
            if (S_ISLNK(dst_st.st_mode)) {
                abort();
                return fail(strata::core::SessionError::invalid, "destination path is a symbolic link, not a file");
            }
            if (!S_ISREG(dst_st.st_mode)) {
                abort();
                return fail(strata::core::SessionError::invalid, "destination path is not a regular file");
            }
        } else if (errno != ENOENT) {
            const int e = errno;
            abort();
            return fail(session_io_detail::errno_kind(e),
                        std::string("cannot inspect destination path: ") + std::strerror(e));
        }
        if (::renameat(dirfd_, part_leaf_.c_str(), dirfd_, leaf_.c_str()) != 0) {
            const int e = errno;
            abort();
            return fail(session_io_detail::errno_kind(e), std::strerror(e));
        }
        owns_part_ = false;
        (void) ::close(dirfd_);
        dirfd_ = -1;
        return true;
#endif
    }

    // Closes handles and removes any uncommitted staging file without clearing error_.
    void abort() noexcept {
        buf_used_ = 0;
#ifdef _WIN32
        if (h_ != INVALID_HANDLE_VALUE) {
            (void) ::CloseHandle(h_);
            h_ = INVALID_HANDLE_VALUE;
        }
        if (owns_part_) {
            (void) ::DeleteFileW(part_path_.c_str());
            owns_part_ = false;
        }
#else
        if (fd_ >= 0) {
            (void) ::close(fd_);
            fd_ = -1;
        }
        if (owns_part_) {
            if (dirfd_ >= 0) (void) ::unlinkat(dirfd_, part_leaf_.c_str(), 0);
            owns_part_ = false;
        }
        if (dirfd_ >= 0) {
            (void) ::close(dirfd_);
            dirfd_ = -1;
        }
#endif
    }

    bool is_open() const noexcept {
#ifdef _WIN32
        return h_ != INVALID_HANDLE_VALUE;
#else
        return fd_ >= 0;
#endif
    }

    const std::filesystem::path& part_path() const noexcept { return part_path_; }
    strata::core::SessionError error_kind() const noexcept { return kind_; }
    const std::string& error() const noexcept { return error_; }

private:
    bool fail(strata::core::SessionError k, std::string msg) {
        kind_ = k;
        error_ = std::move(msg);
        return false;
    }

    bool flush_buffer() {
        if (buf_used_ == 0) return true;
        const size_t n = buf_used_;
        buf_used_ = 0;
        return write_raw(buf_.data(), n);
    }

    bool write_raw(const uint8_t* p, size_t n) {
        while (n > 0) {
            const size_t want = std::min(n, session_io_detail::kIoChunkCap);
#ifdef _WIN32
            DWORD written = 0;
            if (!::WriteFile(h_, p, (DWORD) want, &written, nullptr) || written == 0) {
                const DWORD gle = ::GetLastError();
                return fail(session_io_detail::win_error_kind(gle), session_io_detail::win_error_msg(gle));
            }
            p += written;
            n -= (size_t) written;
#else
            const ssize_t w = ::write(fd_, p, want);
            if (w < 0 && errno == EINTR) continue;
            if (w <= 0) {
                const int e = w < 0 ? errno : EIO;
                return fail(session_io_detail::errno_kind(e), w < 0 ? std::strerror(e) : "short write");
            }
            p += (size_t) w;
            n -= (size_t) w;
#endif
        }
        return true;
    }

    std::filesystem::path target_path_;
    std::filesystem::path part_path_;
#ifdef _WIN32
    HANDLE h_ = INVALID_HANDLE_VALUE;
#else
    int dirfd_ = -1;
    int fd_ = -1;
    std::string leaf_;
    std::string part_leaf_;
#endif
    bool owns_part_ = false;
    std::vector<uint8_t> buf_;
    size_t buf_used_ = 0;
    strata::core::SessionError kind_ = strata::core::SessionError::none;
    std::string error_;
};

// Symlink-refusing regular-file reader for strata-poly session and pin files.
class SessionFileReader {
public:
    static constexpr size_t kBufBytes = 64u << 10;

    SessionFileReader() = default;
    SessionFileReader(const SessionFileReader&) = delete;
    SessionFileReader& operator=(const SessionFileReader&) = delete;
    ~SessionFileReader() noexcept { close(); }

    bool open(const std::filesystem::path& path, uint64_t& size_out) {
        close();
        kind_ = strata::core::SessionError::none;
        error_.clear();
        size_out = 0;

#ifdef _WIN32
        h_ = ::CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h_ == INVALID_HANDLE_VALUE) {
            const DWORD gle = ::GetLastError();
            if (gle == ERROR_ACCESS_DENIED) {
                const DWORD attr = ::GetFileAttributesW(path.c_str());
                if (attr != INVALID_FILE_ATTRIBUTES) {
                    if (attr & FILE_ATTRIBUTE_REPARSE_POINT)
                        return fail(strata::core::SessionError::invalid,
                                    "the file is a link or reparse point, not a file");
                    if (attr & FILE_ATTRIBUTE_DIRECTORY)
                        return fail(strata::core::SessionError::invalid, "not a regular file");
                }
            }
            return fail(session_io_detail::win_error_kind(gle),
                        "the file cannot be opened: " + session_io_detail::win_error_msg(gle));
        }
        BY_HANDLE_FILE_INFORMATION info{};
        if (!::GetFileInformationByHandle(h_, &info)) {
            const DWORD gle = ::GetLastError();
            close();
            return fail(session_io_detail::win_error_kind(gle),
                        "the file cannot be read: " + session_io_detail::win_error_msg(gle));
        }
        if (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) {
            close();
            return fail(strata::core::SessionError::invalid, "the file is a link or reparse point, not a file");
        }
        if ((info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || ::GetFileType(h_) != FILE_TYPE_DISK) {
            close();
            return fail(strata::core::SessionError::invalid, "not a regular file");
        }
        size_out = (uint64_t(info.nFileSizeHigh) << 32) | info.nFileSizeLow;
#else
        // O_NONBLOCK ensures a FIFO cannot hang open(); cleared once fstat confirms S_ISREG.
        fd_ = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
        if (fd_ < 0) {
            const int e = errno;
            if (e == ELOOP)
                return fail(strata::core::SessionError::invalid, "the file is a symbolic link, not a file");
            return fail(session_io_detail::errno_kind(e),
                        std::string("the file cannot be opened: ") + std::strerror(e));
        }
        struct stat st {};
        if (::fstat(fd_, &st) != 0) {
            const int e = errno;
            close();
            return fail(session_io_detail::errno_kind(e),
                        std::string("the file cannot be read: ") + std::strerror(e));
        }
        if (!S_ISREG(st.st_mode)) {
            close();
            return fail(strata::core::SessionError::invalid, "not a regular file");
        }
        if (st.st_size < 0) {
            close();
            return fail(strata::core::SessionError::io, "invalid file size");
        }
        const int fl = ::fcntl(fd_, F_GETFL);
        if (fl >= 0) (void) ::fcntl(fd_, F_SETFL, fl & ~O_NONBLOCK);
        size_out = (uint64_t) st.st_size;
#endif

        buf_.resize(kBufBytes);
        buf_pos_ = 0;
        buf_end_ = 0;
        return true;
    }

    bool read_exact(void* dst, size_t n) {
        if (!is_open()) return false;
        if (n == 0) return true;
        uint8_t* out = static_cast<uint8_t*>(dst);
        while (n > 0) {
            const size_t avail = buf_end_ - buf_pos_;
            if (avail > 0) {
                const size_t take = std::min(avail, n);
                std::memcpy(out, buf_.data() + buf_pos_, take);
                buf_pos_ += take;
                out += take;
                n -= take;
                continue;
            }
            if (n >= buf_.size()) {
                const long long got = read_some_raw(out, n);
                if (got <= 0) return false;
                out += (size_t) got;
                n -= (size_t) got;
                continue;
            }
            const long long got = read_some_raw(buf_.data(), buf_.size());
            if (got <= 0) return false;
            buf_pos_ = 0;
            buf_end_ = (size_t) got;
        }
        return true;
    }

    void close() noexcept {
        buf_pos_ = 0;
        buf_end_ = 0;
#ifdef _WIN32
        if (h_ != INVALID_HANDLE_VALUE) {
            (void) ::CloseHandle(h_);
            h_ = INVALID_HANDLE_VALUE;
        }
#else
        if (fd_ >= 0) {
            (void) ::close(fd_);
            fd_ = -1;
        }
#endif
    }

    bool is_open() const noexcept {
#ifdef _WIN32
        return h_ != INVALID_HANDLE_VALUE;
#else
        return fd_ >= 0;
#endif
    }

    strata::core::SessionError error_kind() const noexcept { return kind_; }
    const std::string& error() const noexcept { return error_; }

private:
    bool fail(strata::core::SessionError k, std::string msg) {
        kind_ = k;
        error_ = std::move(msg);
        return false;
    }

    long long read_some_raw(uint8_t* p, size_t n) {
        const size_t want = std::min(n, session_io_detail::kIoChunkCap);
#ifdef _WIN32
        DWORD got = 0;
        if (!::ReadFile(h_, p, (DWORD) want, &got, nullptr)) {
            const DWORD gle = ::GetLastError();
            fail(session_io_detail::win_error_kind(gle), session_io_detail::win_error_msg(gle));
            return -1;
        }
        return (long long) got;
#else
        for (;;) {
            const ssize_t r = ::read(fd_, p, want);
            if (r < 0 && errno == EINTR) continue;
            if (r < 0) {
                const int e = errno;
                fail(session_io_detail::errno_kind(e), std::strerror(e));
                return -1;
            }
            return (long long) r;
        }
#endif
    }

#ifdef _WIN32
    HANDLE h_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
    std::vector<uint8_t> buf_;
    size_t buf_pos_ = 0;
    size_t buf_end_ = 0;
    strata::core::SessionError kind_ = strata::core::SessionError::none;
    std::string error_;
};

}  // namespace strata::poly
