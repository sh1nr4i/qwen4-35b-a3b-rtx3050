#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <dxgi1_4.h>
#include <malloc.h>
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#endif
#include <chrono>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ik2::tier {

inline void* aligned_alloc_bytes(size_t align, size_t bytes) {
    if (bytes == 0) return nullptr;
#ifdef _WIN32
    return _aligned_malloc(bytes, align);
#else
    void* p = nullptr;
    if (::posix_memalign(&p, align, bytes) != 0) return nullptr;
    return p;
#endif
}

inline void aligned_free_bytes(void* p) {
    if (!p) return;
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

struct HostRamInfo {
    size_t total = 0;
    size_t avail = 0;
};

inline HostRamInfo query_host_ram() {
    HostRamInfo info{};
#ifdef _WIN32
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) {
        info.total = (size_t)st.ullTotalPhys;
        info.avail = (size_t)st.ullAvailPhys;
    }
#else
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (f) {
        char line[256];
        while (std::fgets(line, sizeof(line), f)) {
            unsigned long long kb = 0;
            if (std::sscanf(line, "MemTotal: %llu kB", &kb) == 1) info.total = (size_t)kb * 1024;
            else if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) info.avail = (size_t)kb * 1024;
        }
        std::fclose(f);
    }
    if (info.total == 0) {
        const long pages = ::sysconf(_SC_PHYS_PAGES);
        const long pg = ::sysconf(_SC_PAGESIZE);
        if (pages > 0 && pg > 0) info.total = (size_t)pages * (size_t)pg;
    }
    if (info.avail == 0) info.avail = info.total / 2;
#endif
    return info;
}

// Default RAM budget for experts when auto-sizing: leave OS & desktop headroom so the machine stays responsive.
inline size_t default_host_ram_budget(const HostRamInfo& info = query_host_ram()) {
    if (info.avail == 0) return 0;
#ifdef _WIN32
    const size_t min_headroom = 4ULL << 30;
    const size_t pct_headroom = (info.total / 100) * 15;
#else
    const size_t min_headroom = 2ULL << 30;
    const size_t pct_headroom = (info.total / 100) * 10;
#endif
    const size_t headroom = std::max(min_headroom, pct_headroom);
    return info.avail > headroom ? info.avail - headroom : 0;
}

// Query real GPU-wide physical free VRAM via NVML on Windows WDDM (where cudaMemGetInfo can omit
// VRAM held by other desktop processes like browsers/compositors). Returns 0 if NVML is unavailable.
inline size_t query_win32_nvml_free_vram(const char* pci_bus_id, unsigned int fallback_index = 0) {
#ifdef _WIN32
    struct NvmlMem {
        unsigned long long total;
        unsigned long long free;
        unsigned long long used;
    };
    using InitFn = int (*)(void);
    using ShutFn = int (*)(void);
    using ByPciFn = int (*)(const char*, void**);
    using ByIdxFn = int (*)(unsigned int, void**);
    using MemFn = int (*)(void*, NvmlMem*);

    HMODULE lib = LoadLibraryA("nvml.dll");
    if (!lib) lib = LoadLibraryA("C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvml.dll");
    if (!lib) return 0;

    size_t free_bytes = 0;
    auto init_fn = reinterpret_cast<InitFn>(GetProcAddress(lib, "nvmlInit_v2"));
    auto shut_fn = reinterpret_cast<ShutFn>(GetProcAddress(lib, "nvmlShutdown"));
    auto by_pci = reinterpret_cast<ByPciFn>(GetProcAddress(lib, "nvmlDeviceGetHandleByPciBusId_v2"));
    auto by_idx = reinterpret_cast<ByIdxFn>(GetProcAddress(lib, "nvmlDeviceGetHandleByIndex_v2"));
    auto mem_fn = reinterpret_cast<MemFn>(GetProcAddress(lib, "nvmlDeviceGetMemoryInfo"));
    if (init_fn && shut_fn && mem_fn && init_fn() == 0) {
        void* dev = nullptr;
        int rc = (pci_bus_id && pci_bus_id[0] && by_pci) ? by_pci(pci_bus_id, &dev) : -1;
        if ((rc != 0 || !dev) && by_idx) rc = by_idx(fallback_index, &dev);
        if (rc == 0 && dev) {
            NvmlMem m{};
            if (mem_fn(dev, &m) == 0 && m.free > 0) free_bytes = static_cast<size_t>(m.free);
        }
        shut_fn();
    }
    FreeLibrary(lib);
    return free_bytes;
#else
    (void)pci_bus_id;
    (void)fallback_index;
    return 0;
#endif
}

struct Win32DxgiVramInfo {
    size_t dedicated = 0;
    size_t budget = 0;
    size_t usage = 0;
    size_t avail = 0;
};

// Query real GPU-wide local VRAM budget and process usage via DXGI on Windows WDDM (where hipMemGetInfo
// can omit VRAM held by dwm.exe, browsers, and other desktop apps). Uses dynamic LoadLibraryA("dxgi.dll")
// so no extra link library is needed, and caches the IDXGIAdapter3 handle after first init (<10 us per call).
inline Win32DxgiVramInfo query_win32_dxgi_vram(unsigned int preferred_vendor_id = 0x1002u) {
    Win32DxgiVramInfo out{};
#ifdef _WIN32
    struct CachedAdapter {
        IDXGIAdapter3* ad3 = nullptr;
        size_t dedicated = 0;
        bool initialized = false;
        unsigned int vendor_id = 0;
    };
    static std::mutex mu;
    static CachedAdapter cache;
    std::lock_guard<std::mutex> lk(mu);
    if (!cache.initialized || cache.vendor_id != preferred_vendor_id) {
        if (cache.ad3) {
            cache.ad3->Release();
            cache.ad3 = nullptr;
        }
        cache.dedicated = 0;
        cache.vendor_id = preferred_vendor_id;
        cache.initialized = true;
        HMODULE lib = LoadLibraryA("dxgi.dll");
        if (lib) {
            using CreateFactoryFn = HRESULT(WINAPI*)(REFIID, void**);
            auto create_factory = reinterpret_cast<CreateFactoryFn>(GetProcAddress(lib, "CreateDXGIFactory1"));
            if (create_factory) {
                static const GUID kIID_IDXGIFactory1 = {
                    0x770aae78u, 0xf26fu, 0x4dbau, {0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87}};
                static const GUID kIID_IDXGIAdapter3 = {
                    0x645967a4u, 0x1392u, 0x4310u, {0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd}};
                IDXGIFactory1* factory = nullptr;
                if (SUCCEEDED(create_factory(kIID_IDXGIFactory1, reinterpret_cast<void**>(&factory))) && factory) {
                    IDXGIAdapter1* best = nullptr;
                    size_t best_mem = 0;
                    bool best_vendor = false;
                    for (UINT i = 0;; ++i) {
                        IDXGIAdapter1* ad = nullptr;
                        if (factory->EnumAdapters1(i, &ad) == DXGI_ERROR_NOT_FOUND) break;
                        if (!ad) continue;
                        DXGI_ADAPTER_DESC1 desc{};
                        if (SUCCEEDED(ad->GetDesc1(&desc)) && !(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
                            const bool match = (preferred_vendor_id != 0 && desc.VendorId == preferred_vendor_id);
                            const size_t mem = static_cast<size_t>(desc.DedicatedVideoMemory);
                            const bool better =
                                !best || (match && !best_vendor) || (match == best_vendor && mem > best_mem);
                            if (better) {
                                if (best) best->Release();
                                best = ad;
                                best_mem = mem;
                                best_vendor = match;
                                ad = nullptr;
                            }
                        }
                        if (ad) ad->Release();
                    }
                    if (best) {
                        IDXGIAdapter3* ad3 = nullptr;
                        if (SUCCEEDED(best->QueryInterface(kIID_IDXGIAdapter3, reinterpret_cast<void**>(&ad3))) && ad3) {
                            cache.ad3 = ad3;
                            cache.dedicated = best_mem;
                        }
                        best->Release();
                    }
                    factory->Release();
                }
            }
            // Keep dxgi.dll loaded while cache.ad3 is alive (process lifetime).
            if (!cache.ad3) FreeLibrary(lib);
        }
    }
    if (cache.ad3) {
        DXGI_QUERY_VIDEO_MEMORY_INFO info{};
        if (SUCCEEDED(cache.ad3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) {
            out.dedicated = cache.dedicated;
            out.budget = static_cast<size_t>(info.Budget);
            out.usage = static_cast<size_t>(info.CurrentUsage);
            out.avail = info.Budget > info.CurrentUsage ? static_cast<size_t>(info.Budget - info.CurrentUsage) : 0;
        }
    }
#else
    (void)preferred_vendor_id;
#endif
    return out;
}

// Thread-safe random-access file reader that bypasses the OS page cache when supported
// (FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED on Windows, O_DIRECT on Linux).
class DirectFile {
public:
    DirectFile() = default;
    ~DirectFile() { close(); }
    DirectFile(const DirectFile&) = delete;
    DirectFile& operator=(const DirectFile&) = delete;
    DirectFile(DirectFile&& o) noexcept { move_from(std::move(o)); }
    DirectFile& operator=(DirectFile&& o) noexcept {
        if (this != &o) {
            close();
            move_from(std::move(o));
        }
        return *this;
    }

    void open(const std::string& path, bool prefer_direct = true) {
        close();
        path_ = path;
        direct_ = false;
        sector_ = 4096;
#ifdef _WIN32
        DWORD flags = FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS;
        HANDLE h = INVALID_HANDLE_VALUE;
        if (prefer_direct) {
            h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            flags | FILE_FLAG_NO_BUFFERING, nullptr);
            if (h != INVALID_HANDLE_VALUE) direct_ = true;
        }
        if (h == INVALID_HANDLE_VALUE) {
            h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, flags, nullptr);
        }
        if (h == INVALID_HANDLE_VALUE) throw std::runtime_error("DirectFile: cannot open " + path);
        LARGE_INTEGER li{};
        if (!GetFileSizeEx(h, &li)) {
            CloseHandle(h);
            throw std::runtime_error("DirectFile: GetFileSizeEx failed for " + path);
        }
        size_ = (uint64_t)li.QuadPart;
        if (direct_) {
            // Query logical sector size for the volume; fall back to 4096 if unavailable.
            char root[4] = {};
            if (path.size() >= 3 && path[1] == ':' && (path[2] == '\\' || path[2] == '/')) {
                root[0] = path[0];
                root[1] = ':';
                root[2] = '\\';
                DWORD spc = 0, bps = 0, fc = 0, tc = 0;
                if (GetDiskFreeSpaceA(root, &spc, &bps, &fc, &tc) && bps >= 512 && (bps & (bps - 1)) == 0)
                    sector_ = std::max<size_t>(4096, bps);
            }
        }
        handle_ = h;
#else
        int fd = -1;
#ifdef O_DIRECT
        if (prefer_direct) {
            fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
            if (fd >= 0) direct_ = true;
        }
#endif
        if (fd < 0) fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("DirectFile: cannot open " + path);
        struct stat st{};
        if (::fstat(fd, &st) != 0) {
            ::close(fd);
            throw std::runtime_error("DirectFile: fstat failed for " + path);
        }
        size_ = (uint64_t)st.st_size;
        fd_ = fd;
#endif
    }

    void close() {
#ifdef _WIN32
        if (handle_ != INVALID_HANDLE_VALUE) {
            CloseHandle(handle_);
            handle_ = INVALID_HANDLE_VALUE;
        }
#else
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
        size_ = 0;
        direct_ = false;
    }

    bool is_open() const {
#ifdef _WIN32
        return handle_ != INVALID_HANDLE_VALUE;
#else
        return fd_ >= 0;
#endif
    }
    bool is_direct() const { return direct_; }
    size_t sector_size() const { return sector_; }
    uint64_t file_size() const { return size_; }
    const std::string& path() const { return path_; }

    // Thread-safe exact read of `bytes` at 64-bit `offset` into `dst` (arbitrary alignment).
    void pread_exact(uint64_t offset, size_t bytes, uint8_t* dst) const {
        if (bytes == 0) return;
        if (offset + bytes > size_) throw std::runtime_error("DirectFile: read past EOF in " + path_);

        // Max single OS read chunk (64 MiB keeps Win32 DWORD and bounce memory bounded).
        constexpr size_t kMaxChunk = 16ULL << 20;
        if (!direct_) {
            size_t done = 0;
            while (done < bytes) {
                const size_t n = std::min(kMaxChunk, bytes - done);
                const size_t got = raw_pread(offset + done, n, dst + done);
                if (got == 0) throw std::runtime_error("DirectFile: unexpected EOF in " + path_);
                done += got;
            }
#ifndef _WIN32
            ::posix_fadvise(fd_, (off_t)offset, (off_t)bytes, POSIX_FADV_DONTNEED);
#endif
            return;
        }

        // Direct unbuffered read: align file offset down and length up to sector_ boundaries.
        const size_t align = sector_;
        const uint64_t a_off = offset & ~(uint64_t(align) - 1);
        const size_t head = (size_t)(offset - a_off);
        const uint64_t end = offset + bytes;
        const uint64_t a_end = (end + align - 1) & ~(uint64_t(align) - 1);

        // Thread-local aligned bounce buffer avoids per-read heap churn and stays page-aligned.
        struct Bounce {
            uint8_t* ptr = nullptr;
            size_t cap = 0;
            ~Bounce() { aligned_free_bytes(ptr); }
            uint8_t* ensure(size_t align_b, size_t need) {
                if (cap < need) {
                    aligned_free_bytes(ptr);
                    ptr = static_cast<uint8_t*>(aligned_alloc_bytes(align_b, need));
                    if (!ptr) throw std::bad_alloc();
                    cap = need;
                }
                return ptr;
            }
        };
        thread_local Bounce bounce;

        size_t copied = 0;
        uint64_t cur_a = a_off;
        while (copied < bytes) {
            const size_t rem_a = (size_t)(a_end - cur_a);
            const size_t chunk_a = std::min(kMaxChunk, rem_a);
            uint8_t* buf = bounce.ensure(align, chunk_a);
            size_t got_total = 0;
            // On the final chunk, EOF may be unaligned if file_size() is not a multiple of sector_.
            const uint64_t max_possible = cur_a < size_ ? std::min<uint64_t>(chunk_a, size_ - cur_a) : 0;
            while (got_total < max_possible) {
                const size_t req = chunk_a - got_total;
                const size_t got = raw_pread(cur_a + got_total, req, buf + got_total);
                if (got == 0) break;
                got_total += got;
            }
            const size_t slice_off = (cur_a == a_off) ? head : 0;
            const size_t avail_in_chunk = got_total > slice_off ? got_total - slice_off : 0;
            const size_t take = std::min(bytes - copied, avail_in_chunk);
            if (take == 0) throw std::runtime_error("DirectFile: short direct read in " + path_);
            std::memcpy(dst + copied, buf + slice_off, take);
            copied += take;
            cur_a += chunk_a;
        }
    }

private:
    size_t raw_pread(uint64_t offset, size_t bytes, uint8_t* dst) const {
#ifdef _WIN32
        struct EventHolder {
            HANDLE ev = nullptr;
            EventHolder() : ev(CreateEventA(nullptr, TRUE, FALSE, nullptr)) {}
            ~EventHolder() {
                if (ev) CloseHandle(ev);
            }
        };
        thread_local EventHolder holder;
        if (!holder.ev) throw std::runtime_error("DirectFile: CreateEvent failed");
        ResetEvent(holder.ev);
        OVERLAPPED ov{};
        ov.Offset = (DWORD)(offset & 0xFFFFFFFFULL);
        ov.OffsetHigh = (DWORD)(offset >> 32);
        ov.hEvent = holder.ev;
        DWORD got = 0;
        const DWORD req = (DWORD)std::min<size_t>(bytes, 0x7FFFF000ULL);
        BOOL ok = ReadFile(handle_, dst, req, &got, &ov);
        if (!ok) {
            const DWORD err = GetLastError();
            if (err == ERROR_IO_PENDING) {
                if (!GetOverlappedResult(handle_, &ov, &got, TRUE)) {
                    const DWORD err2 = GetLastError();
                    if (err2 == ERROR_HANDLE_EOF) return 0;
                    throw std::runtime_error("DirectFile: GetOverlappedResult error " + std::to_string(err2) +
                                             " on " + path_);
                }
            } else if (err == ERROR_HANDLE_EOF) {
                return 0;
            } else {
                throw std::runtime_error("DirectFile: ReadFile error " + std::to_string(err) + " on " + path_);
            }
        }
        return (size_t)got;
#else
        for (;;) {
            const ssize_t r = ::pread(fd_, dst, bytes, (off_t)offset);
            if (r >= 0) return (size_t)r;
            if (errno == EINTR) continue;
            throw std::runtime_error("DirectFile: pread error " + std::to_string(errno) + " on " + path_);
        }
#endif
    }

    void move_from(DirectFile&& o) noexcept {
        path_ = std::move(o.path_);
        size_ = o.size_;
        sector_ = o.sector_;
        direct_ = o.direct_;
#ifdef _WIN32
        handle_ = o.handle_;
        o.handle_ = INVALID_HANDLE_VALUE;
#else
        fd_ = o.fd_;
        o.fd_ = -1;
#endif
        o.size_ = 0;
        o.direct_ = false;
    }

    std::string path_;
    uint64_t size_ = 0;
    size_t sector_ = 4096;
    bool direct_ = false;
#ifdef _WIN32
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
};

// Simple persistent worker pool for parallel disk expert reads without per-token thread creation overhead.
class IoPool {
public:
    explicit IoPool(int n_threads = 0) { start(n_threads); }
    ~IoPool() { stop(); }
    IoPool(const IoPool&) = delete;
    IoPool& operator=(const IoPool&) = delete;

    static void pin_io_thread() {
#if defined(__linux__)
        const int hw = int(std::thread::hardware_concurrency());
        if (hw < 12) return; // i5-12450HX: ColdMoeWorkerPool spins on {2,4,6,8,9,10,11}; keep IO on {0,1,3,5,7}
        cpu_set_t set;
        CPU_ZERO(&set);
        static constexpr int kIoCores[] = {0, 1, 3, 5, 7};
        for (int c : kIoCores) {
            if (c < hw) CPU_SET(c, &set);
        }
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#endif
    }

    void start(int n_threads) {
        stop();
        if (n_threads <= 1) return;
        stop_ = false;
        workers_.reserve(n_threads);
        for (int i = 0; i < n_threads; ++i) {
            workers_.emplace_back([this]() {
                pin_io_thread();
                for (;;) {
                    std::function<void()> task;
                    {
                        std::unique_lock<std::mutex> lk(mu_);
                        cv_.wait(lk, [this]() { return stop_ || !q_.empty(); });
                        if (stop_ && q_.empty()) return;
                        task = std::move(q_.front());
                        q_.pop_front();
                    }
                    try {
                        task();
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(err_mu_);
                        if (!err_) err_ = std::current_exception();
                    }
                    if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        std::lock_guard<std::mutex> lk(mu_);
                        done_cv_.notify_all();
                    }
                }
            });
        }
    }

    void stop() {
        if (workers_.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& w : workers_)
            if (w.joinable()) w.join();
        workers_.clear();
    }

    int size() const { return (int)workers_.size(); }

    template <typename Fn>
    void submit_batch(int n, Fn&& fn) {
        if (n <= 0) return;
        err_ = nullptr;
        pending_.store(n, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (int i = 0; i < n; ++i) q_.emplace_back([fn, i]() mutable { fn(i); });
        }
        cv_.notify_all();
    }

    void wait_batch_nothrow() noexcept {
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [this]() { return pending_.load(std::memory_order_acquire) == 0; });
    }

    void wait_batch() {
        wait_batch_nothrow();
        if (err_) {
            auto e = err_;
            err_ = nullptr;
            std::rethrow_exception(e);
        }
    }

    template <typename Fn>
    void parallel_for(int n, Fn&& fn) {
        if (n <= 0) return;
        if (n == 1 || workers_.empty()) {
            for (int i = 0; i < n; ++i) fn(i);
            return;
        }
        submit_batch(n, [&fn](int i) { fn(i); });
        wait_batch();
    }

private:
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::deque<std::function<void()>> q_;
    std::atomic<int> pending_{0};
    bool stop_ = false;
    std::mutex err_mu_;
    std::exception_ptr err_;
};

// Immutable on-disk location of one expert's three tensors (gate, up, down) in a GGUF shard.
struct DiskExpertLoc {
    int file_idx[3] = {-1, -1, -1};
    uint64_t off[3] = {0, 0, 0};
    size_t bytes[3] = {0, 0, 0};
    size_t slot_bytes() const { return bytes[0] + bytes[1] + bytes[2]; }
};

// Host RAM cache + Direct-I/O Disk tier for experts (Tier 2 + Tier 3 beneath VRAM Tier 1).
// Memory allocation and DMA fence synchronization are injected via callbacks so this class
// is 100% unit-testable without CUDA and works identically with cudaHostAlloc / mmap+register.
struct HostExpertStore {
    using AllocFn = std::function<uint8_t*(size_t)>;
    using FreeFn = std::function<void(uint8_t*)>;
    using WaitFenceFn = std::function<void(uint64_t)>;
    using RegisterFn = std::function<bool(void*, size_t)>;
    using UnregisterFn = std::function<void(void*)>;
    // Optional callback returning >= 0 (VRAM hotness score) if expert (l, e) is currently resident
    // in VRAM and safe to reclaim from RAM, or -1 if it is not in VRAM.
    using VramScoreFn = std::function<int(int, int)>;

    static constexpr int kReservedOwner = -2;

    struct Pool {
        static constexpr int kSlabSlots = 64; // ~90-110 MiB per dynamic CUDA-pinned slab
        size_t slot_bytes = 0;
        int n_slots = 0;
        int n_layers = 0;
        int n_slabs = 0;
        int clock_hand = 0;
        int vram_reclaim_hand = 0;
        int free_slots = 0;
        int free_pinned_slots = 0;    // free slots inside currently pinned slabs
        int resident_slots = 0;       // total slots across currently pinned slabs
        uint8_t* data = nullptr;
        size_t data_bytes = 0;
        bool mmap_backed = false;
        std::vector<int> owner;       // slot -> expert idx (l * E + e), -1 if free, kReservedOwner if uncommitted
        std::vector<uint8_t> freq;    // clock / LFU score [0..7]
        std::vector<uint64_t> stamp;  // last access tick (protects current-batch slots)
        std::vector<uint64_t> fence;  // DMA fence sequence (must wait before overwriting)
        std::vector<uint16_t> pin;    // active async CPU-reader pin refcount (blocks eviction)
        std::vector<uint8_t> slab_pinned; // 1 if slab is cudaHostRegister'd & resident, 0 if MADV_DONTNEED'd

        int slab_begin(int b) const { return b * kSlabSlots; }
        int slab_end(int b) const { return std::min(n_slots, (b + 1) * kSlabSlots); }
        uint8_t* slab_ptr(int b) const { return data + (size_t)slab_begin(b) * slot_bytes; }
        size_t slab_bytes(int b) const { return (size_t)(slab_end(b) - slab_begin(b)) * slot_bytes; }
        bool slot_is_pinned(int s) const {
            return !mmap_backed || (s >= 0 && (s / kSlabSlots) < n_slabs && slab_pinned[s / kSlabSlots] != 0);
        }
    };

    int n_layers = 0;
    int E = 0;
    bool active = false;
    bool all_in_ram = false;
    bool elastic_slabs = false;       // true when Pool::data uses on-demand cudaHostRegister/Unregister + MADV_DONTNEED slabs
    size_t ram_headroom_bytes = 0;    // target OS MemAvailable floor (0 = disabled)
    size_t cached_avail_bytes = 0;
    std::chrono::steady_clock::time_point last_mem_check{};
    uint64_t tick = 0;
    uint64_t ram_hits = 0;
    uint64_t disk_hits = 0;
    uint64_t disk_bytes = 0;
    uint64_t demotes = 0;
    uint64_t trimmed_slots = 0;

    std::vector<DirectFile> files;
    std::vector<DiskExpertLoc> disk;   // [n_layers * E]
    std::vector<int> layer_pool;       // [n_layers]
    std::vector<int> loc;              // [n_layers * E] -> slot in pool, -1 if disk-only
    std::vector<Pool> pools;
    // Small fallback staging buffer used only when a pool has 0 RAM slots (pure VRAM + Disk).
    std::vector<uint8_t*> stage_bufs;
    size_t stage_bytes = 0;
    IoPool io_pool;

    AllocFn alloc_fn;
    FreeFn free_fn;
    WaitFenceFn wait_fence_fn;
    RegisterFn register_fn;
    UnregisterFn unregister_fn;

    HostExpertStore() = default;
    ~HostExpertStore() { release(); }
    HostExpertStore(const HostExpertStore&) = delete;
    HostExpertStore& operator=(const HostExpertStore&) = delete;

    void release() {
        io_pool.stop();
        for (auto& p : pools) {
            if (p.data) {
#if defined(__linux__)
                if (p.mmap_backed) {
                    if (unregister_fn) {
                        for (int b = 0; b < p.n_slabs; ++b) {
                            if (p.slab_pinned[b]) {
                                unregister_fn(p.slab_ptr(b));
                                p.slab_pinned[b] = 0;
                            }
                        }
                    }
                    ::munmap(p.data, p.data_bytes);
                } else
#endif
                if (free_fn) {
                    free_fn(p.data);
                }
                p.data = nullptr;
                p.data_bytes = 0;
                p.mmap_backed = false;
            }
        }
        if (free_fn) {
            for (auto* b : stage_bufs)
                if (b) free_fn(b);
        }
        pools.clear();
        stage_bufs.clear();
        files.clear();
        disk.clear();
        layer_pool.clear();
        loc.clear();
        active = false;
        all_in_ram = false;
        elastic_slabs = false;
    }

    size_t total_ram_bytes() const {
        size_t b = 0;
        for (const auto& p : pools) b += (size_t)p.n_slots * p.slot_bytes;
        return b;
    }
    size_t resident_ram_bytes() const {
        size_t b = 0;
        for (const auto& p : pools) {
            b += (size_t)(p.mmap_backed ? p.resident_slots : p.n_slots) * p.slot_bytes;
        }
        return b;
    }
    int total_ram_slots() const {
        int s = 0;
        for (const auto& p : pools) s += p.n_slots;
        return s;
    }
    int resident_ram_slots() const {
        int s = 0;
        for (const auto& p : pools) s += p.mmap_backed ? p.resident_slots : p.n_slots;
        return s;
    }

    bool is_stage_ptr(const uint8_t* ptr) const {
        for (const auto* b : stage_bufs) {
            if (b == ptr) return true;
        }
        return false;
    }

    size_t refresh_avail_ram(bool force = false) {
        const auto now = std::chrono::steady_clock::now();
        if (!force && last_mem_check.time_since_epoch().count() != 0 &&
            std::chrono::duration_cast<std::chrono::milliseconds>(now - last_mem_check).count() < 1000) {
            return cached_avail_bytes;
        }
        last_mem_check = now;
        cached_avail_bytes = query_host_ram().avail;
        return cached_avail_bytes;
    }

    bool can_grow_new_page(size_t extra_margin = (size_t(256) << 20)) {
        if (!elastic_slabs || ram_headroom_bytes == 0) return true;
        const size_t avail = refresh_avail_ram(false);
        return avail > ram_headroom_bytes + extra_margin;
    }

    bool pin_slab(Pool& P, int b) {
#if defined(__linux__)
        if (!P.mmap_backed || b < 0 || b >= P.n_slabs) return false;
        if (P.slab_pinned[b]) return true;
        const size_t sb = P.slab_bytes(b);
        if (!register_fn || !register_fn(P.slab_ptr(b), sb)) return false;
        P.slab_pinned[b] = 1;
        const int cnt = P.slab_end(b) - P.slab_begin(b);
        P.resident_slots += cnt;
        P.free_pinned_slots += cnt;
        cached_avail_bytes = (cached_avail_bytes > sb) ? (cached_avail_bytes - sb) : 0;
        return true;
#else
        (void)P;
        (void)b;
        return false;
#endif
    }

    void unpin_slab(Pool& P, int b) {
#if defined(__linux__)
        if (!P.mmap_backed || b < 0 || b >= P.n_slabs || !P.slab_pinned[b]) return;
        const size_t sb = P.slab_bytes(b);
        if (unregister_fn) unregister_fn(P.slab_ptr(b));
        ::madvise(P.slab_ptr(b), sb, MADV_DONTNEED);
        P.slab_pinned[b] = 0;
        const int cnt = P.slab_end(b) - P.slab_begin(b);
        P.resident_slots = (P.resident_slots >= cnt) ? (P.resident_slots - cnt) : 0;
        P.free_pinned_slots = (P.free_pinned_slots >= cnt) ? (P.free_pinned_slots - cnt) : 0;
        trimmed_slots += (uint64_t)cnt;
#else
        (void)P;
        (void)b;
#endif
    }

    // Reclaim coldest pinned slabs back to the OS via hot-expert compaction + cudaHostUnregister
    // + MADV_DONTNEED until resident bytes <= target_bytes.
    size_t trim_cold_bytes(size_t target_resident_bytes, uint8_t max_freq_cap = 7, uint64_t protect_tick = 0) {
        (void)max_freq_cap;
        if (!active || !elastic_slabs) return 0;
        size_t freed = 0;
        while (resident_ram_bytes() > target_resident_bytes) {
            int best_pi = -1;
            int best_b = -1;
            int64_t best_score = std::numeric_limits<int64_t>::max();
            for (int pi = 0; pi < (int)pools.size(); ++pi) {
                const Pool& P = pools[pi];
                if (!P.mmap_backed) continue;
                for (int b = 0; b < P.n_slabs; ++b) {
                    if (!P.slab_pinned[b]) continue;
                    const int beg = P.slab_begin(b);
                    const int end = P.slab_end(b);
                    bool blocked = false;
                    int64_t score = 0;
                    for (int s = beg; s < end; ++s) {
                        if (P.pin[s] > 0 || P.owner[s] == kReservedOwner ||
                            (protect_tick != 0 && P.stamp[s] == protect_tick)) {
                            blocked = true;
                            break;
                        }
                        if (P.owner[s] >= 0) score += 1 + int64_t(P.freq[s]) * 4;
                    }
                    if (!blocked && score < best_score) {
                        best_score = score;
                        best_pi = pi;
                        best_b = b;
                    }
                }
            }
            if (best_pi < 0 || best_b < 0) break;

            Pool& P = pools[best_pi];
            const int beg = P.slab_begin(best_b);
            const int end = P.slab_end(best_b);
            const size_t sb = P.slab_bytes(best_b);

            // Rescue hot experts (freq >= 2) from the doomed slab into empty or colder slots
            // in surviving pinned slabs so idle trim / pressure shrink preserves the hot core.
            for (int s = beg; s < end; ++s) {
                const int own = P.owner[s];
                if (own < 0 || P.freq[s] < 2) continue;
                int dst_s = -1;
                int dst_freq = int(P.freq[s]);
                for (int b2 = 0; b2 < P.n_slabs; ++b2) {
                    if (b2 == best_b || !P.slab_pinned[b2]) continue;
                    const int b2_beg = P.slab_begin(b2);
                    const int b2_end = P.slab_end(b2);
                    for (int s2 = b2_beg; s2 < b2_end; ++s2) {
                        if (P.owner[s2] == -1) {
                            dst_s = s2;
                            dst_freq = -1;
                            break;
                        }
                        if (P.owner[s2] >= 0 && P.pin[s2] == 0 &&
                            (protect_tick == 0 || P.stamp[s2] != protect_tick) &&
                            int(P.freq[s2]) < dst_freq) {
                            dst_s = s2;
                            dst_freq = int(P.freq[s2]);
                        }
                    }
                    if (dst_freq == -1) break;
                }
                if (dst_s >= 0) {
                    if (P.fence[s] != 0 && wait_fence_fn) {
                        wait_fence_fn(P.fence[s]);
                        P.fence[s] = 0;
                    }
                    if (P.fence[dst_s] != 0 && wait_fence_fn) {
                        wait_fence_fn(P.fence[dst_s]);
                        P.fence[dst_s] = 0;
                    }
                    if (P.owner[dst_s] >= 0) {
                        loc[P.owner[dst_s]] = -1;
                    } else {
                        if (P.free_pinned_slots > 0) --P.free_pinned_slots;
                        if (P.free_slots > 0) --P.free_slots;
                    }
                    std::memcpy(P.data + (size_t)dst_s * P.slot_bytes,
                                P.data + (size_t)s * P.slot_bytes,
                                disk[own].slot_bytes());
                    P.owner[dst_s] = own;
                    P.freq[dst_s] = P.freq[s];
                    P.stamp[dst_s] = P.stamp[s];
                    P.fence[dst_s] = 0;
                    loc[own] = dst_s;

                    P.owner[s] = -1;
                    P.freq[s] = 0;
                    P.stamp[s] = 0;
                    P.fence[s] = 0;
                    ++P.free_pinned_slots;
                    ++P.free_slots;
                }
            }

            // Evict any remaining cold slots in the doomed slab and wait on in-flight DMA.
            for (int s = beg; s < end; ++s) {
                if (P.fence[s] != 0 && wait_fence_fn) {
                    wait_fence_fn(P.fence[s]);
                    P.fence[s] = 0;
                }
                if (P.owner[s] >= 0) {
                    loc[P.owner[s]] = -1;
                    P.owner[s] = -1;
                    P.freq[s] = 0;
                    P.stamp[s] = 0;
                    ++P.free_pinned_slots;
                    ++P.free_slots;
                }
            }
            unpin_slab(P, best_b);
            freed += sb;
        }
        if (freed > 0) refresh_avail_ram(true);
        return freed;
    }

    // Real-time OS MemAvailable headroom governor with 256 MiB hysteresis dead-band so normal
    // desktop/browser RAM jitter never triggers pin/unpin thrashing mid-decode.
    size_t enforce_headroom(bool force_check = false, uint64_t protect_tick = 0) {
        if (!active || !elastic_slabs || ram_headroom_bytes == 0) return 0;
        const size_t avail = refresh_avail_ram(force_check);
        const size_t hyst = force_check ? 0 : (size_t(256) << 20);
        const size_t trigger = (ram_headroom_bytes > hyst) ? (ram_headroom_bytes - hyst) : 0;
        if (avail >= trigger) return 0;
        const size_t deficit = (ram_headroom_bytes - avail) + (size_t(128) << 20);
        const size_t cur = resident_ram_bytes();
        // Always keep at least 512 MiB of hottest experts so decode never stalls completely.
        const size_t floor_b = std::min(cur, size_t(512) << 20);
        const size_t target = (cur > deficit + floor_b) ? (cur - deficit) : floor_b;
        if (target >= cur) return 0;
        return trim_cold_bytes(target, 7, protect_tick);
    }

    bool has_in_ram(int l, int e) const { return active && loc[(size_t)l * E + e] >= 0; }

    // Zero-alloc direct RAM lookup + LFU touch for CPU-side MoE fast path (P18).
    const uint8_t* get_ram_ptr_touch(int l, int e, bool allow_evict) {
        if (!active) return nullptr;
        const int idx = l * E + e;
        const int s = loc[idx];
        if (s < 0) return nullptr;
        Pool& P = pools[layer_pool[l]];
        ++ram_hits;
        P.stamp[s] = ++tick;
        if (allow_evict && P.freq[s] < 7) ++P.freq[s];
        return P.data + (size_t)s * P.slot_bytes;
    }

    // P21-C: Pin-protected RAM lookup for async CPU MoE overlapped with fetch_batch/reserve_demote.
    struct PinHandle {
        int pool_idx = -1;
        int slot = -1;
    };
    const uint8_t* get_ram_ptr_touch_pin(int l, int e, bool allow_evict, PinHandle* pin_out) {
        if (!active) return nullptr;
        const int idx = l * E + e;
        const int s = loc[idx];
        if (s < 0) return nullptr;
        const int p = layer_pool[l];
        Pool& P = pools[p];
        ++ram_hits;
        P.stamp[s] = ++tick;
        if (allow_evict && P.freq[s] < 7) ++P.freq[s];
        if (pin_out) {
            ++P.pin[s];
            *pin_out = {p, s};
        }
        return P.data + (size_t)s * P.slot_bytes;
    }
    void unpin_ram_slot(const PinHandle& h) {
        if (h.pool_idx < 0 || h.slot < 0) return;
        Pool& P = pools[h.pool_idx];
        if (P.pin[h.slot] > 0) --P.pin[h.slot];
    }

    // Configure per-size-class RAM pools to fit within `ram_budget`, open DirectFile handles,
    // and start the parallel disk I/O worker pool.
    void init(const std::vector<std::string>& shard_paths, int n_layers_in, int E_in,
              std::vector<DiskExpertLoc> disk_locs, size_t ram_budget, int io_threads, bool prefer_direct,
              AllocFn alloc_cb, FreeFn free_cb, WaitFenceFn wait_fence_cb = nullptr, int max_stage = 32,
              bool always_stage = false, bool use_elastic_slabs = false, size_t headroom_bytes = 0,
              RegisterFn reg_cb = nullptr, UnregisterFn unreg_cb = nullptr) {
        release();
        n_layers = n_layers_in;
        E = E_in;
        disk = std::move(disk_locs);
        alloc_fn = std::move(alloc_cb);
        free_fn = std::move(free_cb);
        wait_fence_fn = std::move(wait_fence_cb);
        register_fn = std::move(reg_cb);
        unregister_fn = std::move(unreg_cb);
#if defined(__linux__)
        elastic_slabs = use_elastic_slabs && static_cast<bool>(register_fn) && static_cast<bool>(unregister_fn);
#else
        elastic_slabs = false;
#endif
        ram_headroom_bytes = headroom_bytes;
        layer_pool.assign(n_layers, -1);
        loc.assign((size_t)n_layers * E, -1);

        files.resize(shard_paths.size());
        for (size_t i = 0; i < shard_paths.size(); ++i) files[i].open(shard_paths[i], prefer_direct);

        // Group layers by exact expert byte size (rounded up to 4096 B under elastic pinned slabs
        // so per-slab cudaHostRegister/Unregister + MADV_DONTNEED is 100% page-aligned, or 256 B under static pinned).
        const size_t align_b = elastic_slabs ? 4096u : 256u;
        std::map<size_t, std::vector<int>> by_sb;
        size_t max_sb = 0;
        size_t total_model_exp = 0;
        for (int l = 0; l < n_layers; ++l) {
            const size_t raw = disk[(size_t)l * E].slot_bytes();
            const size_t sb = (raw + align_b - 1) / align_b * align_b;
            by_sb[sb].push_back(l);
            max_sb = std::max(max_sb, sb);
            total_model_exp += (size_t)E * sb;
        }

        pools.resize(by_sb.size());
        std::vector<int> pmax(pools.size(), 0);
        size_t pi = 0;
        for (const auto& kv : by_sb) {
            pools[pi].slot_bytes = kv.first;
            pools[pi].n_layers = (int)kv.second.size();
            for (int l : kv.second) layer_pool[l] = (int)pi;
            pmax[pi] = pools[pi].n_layers * E;
            ++pi;
        }

        all_in_ram = !elastic_slabs && (ram_budget >= total_model_exp);
        if (all_in_ram) {
            for (size_t p = 0; p < pools.size(); ++p) pools[p].n_slots = pmax[p];
        } else {
            // Distribute RAM slots proportionally across layer size classes.
            auto used_for = [&](double spl) {
                size_t u = 0;
                for (size_t p = 0; p < pools.size(); ++p) {
                    const int ns = std::clamp((int)std::floor(pools[p].n_layers * spl), 0, pmax[p]);
                    u += (size_t)ns * pools[p].slot_bytes;
                }
                return u;
            };
            double lo = 0.0, hi = (double)E;
            for (int it = 0; it < 60; ++it) {
                const double mid = 0.5 * (lo + hi);
                if (used_for(mid) <= ram_budget) lo = mid;
                else hi = mid;
            }
            size_t used = 0;
            for (size_t p = 0; p < pools.size(); ++p) {
                pools[p].n_slots = std::clamp((int)std::floor(pools[p].n_layers * lo), 0, pmax[p]);
                used += (size_t)pools[p].n_slots * pools[p].slot_bytes;
            }
            size_t rem = ram_budget > used ? ram_budget - used : 0;
            bool grew = true;
            while (grew) {
                grew = false;
                for (size_t p = 0; p < pools.size(); ++p) {
                    if (pools[p].n_slots < pmax[p] && pools[p].slot_bytes <= rem) {
                        ++pools[p].n_slots;
                        rem -= pools[p].slot_bytes;
                        grew = true;
                    }
                }
            }
        }

        // Allocate host buffers per pool (on-demand pinned mmap slabs when elastic_slabs is active, else static pinned).
        for (auto& P : pools) {
            if (P.n_slots <= 0) continue;
            const size_t nbytes = (size_t)P.n_slots * P.slot_bytes;
#if defined(__linux__)
            if (elastic_slabs) {
                void* p = ::mmap(nullptr, nbytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (p == MAP_FAILED) throw std::bad_alloc();
                P.data = static_cast<uint8_t*>(p);
                P.data_bytes = nbytes;
                P.mmap_backed = true;
            } else
#endif
            {
                P.data = alloc_fn(nbytes);
                if (!P.data) throw std::bad_alloc();
                P.data_bytes = nbytes;
                P.mmap_backed = false;
            }
            P.n_slabs = (P.n_slots + Pool::kSlabSlots - 1) / Pool::kSlabSlots;
            P.owner.assign(P.n_slots, -1);
            P.freq.assign(P.n_slots, 0);
            P.stamp.assign(P.n_slots, 0);
            P.fence.assign(P.n_slots, 0);
            P.pin.assign(P.n_slots, 0);
            P.slab_pinned.assign(P.n_slabs, P.mmap_backed ? 0 : 1);
            P.free_slots = P.n_slots;
            P.free_pinned_slots = P.mmap_backed ? 0 : P.n_slots;
            P.resident_slots = P.mmap_backed ? 0 : P.n_slots;
            P.vram_reclaim_hand = 0;
        }

        // Allocate small pinned staging ring for disk streaming overflow when pools are full/non-evicting.
        bool need_stage = always_stage && !all_in_ram;
        for (const auto& P : pools)
            if (P.n_slots < max_stage) need_stage = true;
        if (need_stage && max_stage > 0 && max_sb > 0) {
            stage_bytes = max_sb;
            stage_bufs.resize(max_stage, nullptr);
            for (int i = 0; i < max_stage; ++i) {
                stage_bufs[i] = alloc_fn(stage_bytes);
                if (!stage_bufs[i]) throw std::bad_alloc();
            }
        }

        io_pool.start(std::max(1, io_threads));
        active = true;
    }

    // Read one expert's 3 tensors contiguously into `dst` (gate | up | down).
    // Coalesces adjacent same-file roles (such as fused gate_up GGUF tensors) into one direct read.
    void read_expert_from_disk(int l, int e, uint8_t* dst) const {
        const auto& d = disk[(size_t)l * E + e];
        if (d.file_idx[0] == d.file_idx[1] && d.off[1] == d.off[0] + d.bytes[0]) {
            const size_t gu = d.bytes[0] + d.bytes[1];
            files[d.file_idx[0]].pread_exact(d.off[0], gu, dst);
            files[d.file_idx[2]].pread_exact(d.off[2], d.bytes[2], dst + gu);
            return;
        }
        size_t off = 0;
        for (int r = 0; r < 3; ++r) {
            files[d.file_idx[r]].pread_exact(d.off[r], d.bytes[r], dst + off);
            off += d.bytes[r];
        }
    }

    // Copy an already-read expert buffer into a free RAM slot (used during VRAM warmup to back
    // eviction-candidate VRAM experts in surplus RAM slots at zero extra disk I/O).
    bool insert_free_ram(int l, int e, const uint8_t* src, uint8_t init_freq = 1) {
        if (!active || l < 0 || l >= n_layers || e < 0 || e >= E) return false;
        const int idx = l * E + e;
        if (loc[idx] >= 0) return true;
        const int p = layer_pool[l];
        Pool& P = pools[p];
        for (int s = 0; s < P.n_slots; ++s) {
            if (P.owner[s] == -1 && P.slot_is_pinned(s)) {
                std::memcpy(P.data + (size_t)s * P.slot_bytes, src, disk[idx].slot_bytes());
                P.owner[s] = idx;
                P.freq[s] = init_freq;
                P.stamp[s] = 0;
                P.fence[s] = 0;
                loc[idx] = s;
                if (P.free_slots > 0) --P.free_slots;
                if (P.free_pinned_slots > 0) --P.free_pinned_slots;
                return true;
            }
        }
        return false;
    }

    int surplus_ram_slots_for_layer(int l, int vram_count_in_pool) const {
        if (!active || l < 0 || l >= n_layers) return 0;
        const Pool& P = pools[layer_pool[l]];
        const int total_in_pool = P.n_layers * E;
        const int non_vram = std::max(0, total_in_pool - vram_count_in_pool);
        return std::max(0, P.n_slots - non_vram);
    }

    // Pre-populate the RAM pools in parallel with the highest-priority experts not already in VRAM.
    // `skip_in_vram(l, e)` returns true if the expert is already warm in VRAM so we maximize the
    // disjoint union (VRAM U RAM) and never read VRAM experts twice from disk at startup.
    // When `preserve_existing` is true, experts already backed in RAM (e.g. surplus VRAM-eviction
    // backups inserted during VRAM warmup) are kept in their slots and only free slots are filled.
    // Returns {experts_loaded, bytes_loaded}.
    struct WarmResult {
        int loaded = 0;
        size_t bytes = 0;
    };
    WarmResult warm_ram(const std::vector<uint64_t>& counts, const std::function<bool(int, int)>& skip_in_vram = nullptr,
                        bool preserve_existing = false) {
        WarmResult res;
        if (!active) return res;
        struct LoadJob {
            int l, e, p, slot;
            uint8_t* dst;
            size_t bytes;
        };
        std::vector<LoadJob> jobs;
        for (size_t p = 0; p < pools.size(); ++p) {
            Pool& P = pools[p];
            if (P.n_slots <= 0) continue;
            if (!preserve_existing) {
                // Clear any pre-existing RAM slot mappings cleanly so `loc` can never go stale.
                for (int s = 0; s < P.n_slots; ++s) {
                    if (P.owner[s] >= 0) {
                        if (P.fence[s] != 0 && wait_fence_fn) {
                            wait_fence_fn(P.fence[s]);
                            P.fence[s] = 0;
                        }
                        loc[P.owner[s]] = -1;
                        P.owner[s] = -1;
                        P.freq[s] = 0;
                        P.stamp[s] = 0;
                        P.pin[s] = 0;
                    }
                }
                P.clock_hand = 0;
                P.vram_reclaim_hand = 0;
                P.free_slots = P.n_slots;
                P.free_pinned_slots = P.mmap_backed ? P.resident_slots : P.n_slots;
            }

            std::vector<int> free_slots;
            free_slots.reserve(P.n_slots);
            for (int s = 0; s < P.n_slots; ++s)
                if (P.owner[s] == -1) free_slots.push_back(s);
            if (free_slots.empty()) continue;

            std::vector<int> cand;
            cand.reserve(P.n_layers * E);
            for (int l = 0; l < n_layers; ++l) {
                if (layer_pool[l] != (int)p) continue;
                for (int e = 0; e < E; ++e) {
                    const int idx = l * E + e;
                    if (loc[idx] >= 0) continue;
                    if (!all_in_ram && skip_in_vram && skip_in_vram(l, e)) continue;
                    cand.push_back(idx);
                }
            }
            if (!counts.empty()) {
                std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return counts[a] > counts[b]; });
            }
            const int take = std::min((int)cand.size(), (int)free_slots.size());
            for (int i = 0; i < take; ++i) {
                const int s = free_slots[i];
                const int idx = cand[i];
                const int l = idx / E, e = idx % E;
                P.owner[s] = idx;
                if (P.mmap_backed && !pin_slab(P, s / Pool::kSlabSlots)) {
                    P.owner[s] = -1;
                    continue;
                }
                P.freq[s] = (!counts.empty() && counts[idx] > 0) ? 2 : 1;
                P.stamp[s] = 0;
                P.fence[s] = 0;
                loc[idx] = s;
                if (P.free_slots > 0) --P.free_slots;
                if (P.free_pinned_slots > 0) --P.free_pinned_slots;
                const size_t sb = disk[idx].slot_bytes();
                jobs.push_back({l, e, (int)p, s, P.data + (size_t)s * P.slot_bytes, sb});
                res.bytes += sb;
            }
        }
        // Sort by on-disk offset so startup reads sweep sequentially across each GGUF shard.
        std::sort(jobs.begin(), jobs.end(), [&](const LoadJob& a, const LoadJob& b) {
            const auto& da = disk[(size_t)a.l * E + a.e];
            const auto& db = disk[(size_t)b.l * E + b.e];
            if (da.file_idx[0] != db.file_idx[0]) return da.file_idx[0] < db.file_idx[0];
            return da.off[0] < db.off[0];
        });
        io_pool.parallel_for((int)jobs.size(), [&](int i) {
            const auto& J = jobs[i];
            read_expert_from_disk(J.l, J.e, J.dst);
        });
        res.loaded = (int)jobs.size();
        return res;
    }

    // Stream `n` experts directly from disk in file-offset order through temporary pinned bounce
    // buffers without touching RAM cache pools (used for fast parallel VRAM warmup).
    template <typename ReadyFn, typename SyncFn>
    void stream_from_disk(const std::vector<std::pair<int, int>>& items, ReadyFn&& on_ready, SyncFn&& on_chunk_done) {
        const int n = (int)items.size();
        if (n <= 0) return;
        const int chunk = std::max(1, std::min(n, 16));
        size_t max_b = 0;
        for (int i = 0; i < n; ++i)
            max_b = std::max(max_b, disk[(size_t)items[i].first * E + items[i].second].slot_bytes());
        std::vector<uint8_t*> bufs(chunk, nullptr);
        for (int c = 0; c < chunk; ++c) {
            bufs[c] = alloc_fn(max_b);
            if (!bufs[c]) {
                for (int k = 0; k < c; ++k) free_fn(bufs[k]);
                throw std::bad_alloc();
            }
        }
        try {
            std::vector<int> order(n);
            for (int i = 0; i < n; ++i) order[i] = i;
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                const auto& da = disk[(size_t)items[a].first * E + items[a].second];
                const auto& db = disk[(size_t)items[b].first * E + items[b].second];
                if (da.file_idx[0] != db.file_idx[0]) return da.file_idx[0] < db.file_idx[0];
                return da.off[0] < db.off[0];
            });
            for (int base = 0; base < n; base += chunk) {
                const int m = std::min(chunk, n - base);
                io_pool.parallel_for(m, [&](int j) {
                    const auto& it = items[order[base + j]];
                    read_expert_from_disk(it.first, it.second, bufs[j]);
                });
                for (int j = 0; j < m; ++j) {
                    const int orig = order[base + j];
                    const auto& it = items[orig];
                    on_ready(orig, bufs[j], disk[(size_t)it.first * E + it.second].slot_bytes());
                }
                on_chunk_done();
            }
        } catch (...) {
            for (auto* b : bufs)
                if (b) free_fn(b);
            throw;
        }
        for (auto* b : bufs)
            if (b) free_fn(b);
    }

    int max_stage_batch() const { return stage_bufs.empty() ? 0 : (int)stage_bufs.size(); }
    bool pool_needs_stage(int l, int batch_n) const {
        if (!active || l < 0 || l >= n_layers) return false;
        return pools[layer_pool[l]].n_slots < batch_n;
    }

    uint64_t next_tick() { return ++tick; }

    // Allocate or evict a RAM slot in pool `p` (never evicts slots touched in current `cur_tick`
    // or slots currently reserved with kReservedOwner).
    // When `vram_score` is supplied, prefers reclaiming RAM copies of experts currently resident
    // in VRAM (favoring the hottest VRAM experts, which are least likely to be evicted back out)
    // before touching any non-VRAM RAM expert. When `vram_dup_only` is true, stops if neither a
    // free slot nor a VRAM-duplicated slot is available.
    int alloc_ram_slot(Pool& P, uint64_t cur_tick, bool allow_evict = true,
                       const VramScoreFn& vram_score = nullptr, bool vram_dup_only = false) {
        if (P.n_slots <= 0) return -1;
        if (P.mmap_backed) {
            // Fast path 1: claim an empty slot inside an already-pinned slab (0 syscalls, 0 page faults).
            if (P.free_pinned_slots > 0) {
                for (int step = 0; step < P.n_slots; ++step) {
                    const int s = P.clock_hand;
                    P.clock_hand = (P.clock_hand + 1) % P.n_slots;
                    if (P.owner[s] == -1 && P.slot_is_pinned(s)) {
                        --P.free_pinned_slots;
                        if (P.free_slots > 0) --P.free_slots;
                        return s;
                    }
                }
                P.free_pinned_slots = 0;
            }
            // Fast path 2: pin one fresh ~110 MiB slab on demand if OS MemAvailable headroom allows
            // (with 256-384 MiB hysteresis buffer above headroom to prevent pin/unpin oscillation).
            const size_t grow_margin = (allow_evict ? (size_t(256) << 20) : (size_t(384) << 20));
            for (int b = 0; b < P.n_slabs; ++b) {
                if (!P.slab_pinned[b]) {
                    if (can_grow_new_page(P.slab_bytes(b) + grow_margin) && pin_slab(P, b)) {
                        const int s = P.slab_begin(b);
                        --P.free_pinned_slots;
                        if (P.free_slots > 0) --P.free_slots;
                        P.clock_hand = (s + 1) % P.n_slots;
                        return s;
                    }
                    break;
                }
            }
        } else if (P.free_slots > 0) {
            for (int step = 0; step < P.n_slots; ++step) {
                const int s = P.clock_hand;
                P.clock_hand = (P.clock_hand + 1) % P.n_slots;
                if (P.owner[s] == -1) {
                    --P.free_slots;
                    if (P.free_pinned_slots > 0) --P.free_pinned_slots;
                    return s;
                }
            }
            P.free_slots = 0;
        }
        if (vram_score && (allow_evict || vram_dup_only)) {
            int best_s = -1;
            int best_vs = -1;
            const int window = std::min(P.n_slots, 64);
            for (int step = 0; step < P.n_slots; ++step) {
                const int s = P.vram_reclaim_hand;
                P.vram_reclaim_hand = (P.vram_reclaim_hand + 1) % P.n_slots;
                if (!P.slot_is_pinned(s)) continue;
                const int own = P.owner[s];
                if (own == -1) {
                    if (P.free_slots > 0) --P.free_slots;
                    if (P.free_pinned_slots > 0) --P.free_pinned_slots;
                    return s;
                }
                if (own < 0 || P.pin[s] > 0 || P.stamp[s] == cur_tick) continue;
                const int vs = vram_score(own / E, own % E);
                if (vs > best_vs) {
                    best_vs = vs;
                    best_s = s;
                    if (best_vs >= 256) break;
                }
                if (step + 1 >= window && best_s >= 0) break;
            }
            if (best_s >= 0) {
                if (P.fence[best_s] != 0 && wait_fence_fn) {
                    wait_fence_fn(P.fence[best_s]);
                    P.fence[best_s] = 0;
                }
                loc[P.owner[best_s]] = -1;
                P.owner[best_s] = -1;
                return best_s;
            }
        }
        if (!allow_evict || vram_dup_only) return -1;
        // Fallback: LFU-clock scan across already-pinned non-VRAM RAM slots (0 syscalls, 0 page faults).
        for (int pass = 0; pass < 9; ++pass) {
            for (int step = 0; step < P.n_slots; ++step) {
                const int s = P.clock_hand;
                P.clock_hand = (P.clock_hand + 1) % P.n_slots;
                if (!P.slot_is_pinned(s)) continue;
                if (P.owner[s] == -1) {
                    if (P.free_slots > 0) --P.free_slots;
                    if (P.free_pinned_slots > 0) --P.free_pinned_slots;
                    return s;
                }
                if (P.owner[s] < 0 || P.pin[s] > 0 || P.stamp[s] == cur_tick) continue;
                if (P.freq[s] == 0) {
                    if (P.fence[s] != 0 && wait_fence_fn) {
                        wait_fence_fn(P.fence[s]);
                        P.fence[s] = 0;
                    }
                    loc[P.owner[s]] = -1;
                    P.owner[s] = -1;
                    return s;
                }
                --P.freq[s];
            }
        }
        return -1;
    }

    // Two-phase transactional demotion: reserve_demote() claims a RAM slot (marked kReservedOwner)
    // WITHOUT publishing loc[idx] so no reader can observe an incomplete copy. The caller must
    // call commit_demote(r, fence_seq) only after the D2H copy and fence/sync succeed, or
    // abort_demote(r) after draining the stream on failure.
    struct DemoteReservation {
        int pool_idx = -1;
        int slot = -1;
        int expert_idx = -1;
        uint8_t init_freq = 1;
        uint64_t cur_tick = 0;
        uint8_t* dst = nullptr;
        size_t bytes = 0;
    };

    DemoteReservation reserve_demote(int l, int e, const VramScoreFn& vram_score,
                                     uint8_t init_freq = 1, bool allow_non_vram_evict = false,
                                     uint64_t batch_tick = 0) {
        if (!active || all_in_ram || l < 0 || l >= n_layers || e < 0 || e >= E) return {};
        const int idx = l * E + e;
        if (loc[idx] >= 0) return {};
        const int p = layer_pool[l];
        Pool& P = pools[p];
        const uint64_t cur_tick = (batch_tick != 0) ? batch_tick : ++tick;
        const int s = alloc_ram_slot(P, cur_tick, allow_non_vram_evict, vram_score, !allow_non_vram_evict);
        if (s < 0) return {};
        P.owner[s] = kReservedOwner;
        P.stamp[s] = cur_tick;
        P.freq[s] = 0;
        P.fence[s] = 0;
        return {p, s, idx, init_freq, cur_tick, P.data + (size_t)s * P.slot_bytes, disk[idx].slot_bytes()};
    }

    void commit_demote(const DemoteReservation& r, uint64_t fence_seq) {
        if (r.pool_idx < 0 || r.slot < 0 || r.expert_idx < 0) return;
        Pool& P = pools[r.pool_idx];
        if (P.owner[r.slot] != kReservedOwner) return;
        if (loc[r.expert_idx] >= 0) {
            abort_demote(r);
            return;
        }
        P.owner[r.slot] = r.expert_idx;
        P.stamp[r.slot] = r.cur_tick;
        P.freq[r.slot] = r.init_freq;
        P.fence[r.slot] = fence_seq;
        loc[r.expert_idx] = r.slot;
        ++demotes;
    }

    void abort_demote(const DemoteReservation& r) {
        if (r.pool_idx < 0 || r.slot < 0) return;
        Pool& P = pools[r.pool_idx];
        if (P.owner[r.slot] == kReservedOwner) {
            P.owner[r.slot] = -1;
            P.freq[r.slot] = 0;
            P.fence[r.slot] = 0;
            P.stamp[r.slot] = 0;
            ++P.free_slots;
            if (P.slot_is_pinned(r.slot)) ++P.free_pinned_slots;
        }
    }

    // Batch fetch `n` experts (all VRAM misses) into host buffers and invoke `on_ready(i, host_ptr, slot_bytes)`
    // for each item so the caller can issue `cudaMemcpyAsync` immediately.
    // RAM hits are dispatched first without waiting for disk; disk misses are read in parallel!
    // Returns true if any temporary staging buffer was used (caller must synchronize stream before next batch).
    struct BatchItem {
        int l = 0;
        int e = 0;
    };

    static bool stream_h2d_enabled() {
        static const bool enabled = []() {
            const char* v = std::getenv("TINTERO_QWEN4_STREAM_H2D");
            if (!v || !*v) return true;
            return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
        }();
        return enabled;
    }

    template <typename ReadyFn>
    bool fetch_batch(const BatchItem* items, int n, uint64_t fence_seq, ReadyFn&& on_ready,
                     bool allow_evict = true, int stage_offset = 0, uint8_t init_freq = 1,
                     const VramScoreFn& vram_score = nullptr) {
        if (n <= 0) return false;
        const uint64_t cur_tick = ++tick;

        struct DiskJob {
            int item_idx;
            int l, e;
            int pool_idx;
            int slot;        // >= 0 if placed in RAM pool, < 0 if using staging buffer
            bool dup;        // duplicate of an earlier job in the same batch (already read)
            uint8_t* dst;
            size_t bytes;
            int dup_head = -1;
            int dup_next = -1;
        };
        std::vector<DiskJob> disk_jobs;
        disk_jobs.reserve(n);
        int stage_next = stage_offset;

        // Periodically enforce OS MemAvailable headroom floor via slab unpin + MADV_DONTNEED.
        if (elastic_slabs && ram_headroom_bytes > 0) {
            enforce_headroom(false, cur_tick);
        }
        // Pass 1: Serve RAM hits immediately and mark them protected for cur_tick.
        for (int i = 0; i < n; ++i) {
            const int l = items[i].l, e = items[i].e;
            const int idx = l * E + e;
            const int p = layer_pool[l];
            Pool& P = pools[p];
            const int s = loc[idx];
            if (s >= 0) {
                ++ram_hits;
                P.stamp[s] = cur_tick;
                if (allow_evict && P.freq[s] < 7) ++P.freq[s];
                P.fence[s] = fence_seq;
                on_ready(i, P.data + (size_t)s * P.slot_bytes, disk[idx].slot_bytes());
            } else {
                disk_jobs.push_back({i, l, e, p, -1, false, nullptr, disk[idx].slot_bytes(), -1, -1});
            }
        }
        if (disk_jobs.empty()) return false;

        // Pass 2: Assign RAM slots (or staging buffers if pool has 0/saturated slots) for all disk misses.
        bool used_stage = false;
        auto rollback_ram = [&]() {
            for (const auto& J : disk_jobs) {
                if (!J.dup && J.slot >= 0) {
                    Pool& P = pools[J.pool_idx];
                    const int idx = J.l * E + J.e;
                    if (loc[idx] == J.slot) loc[idx] = -1;
                    if (P.owner[J.slot] == idx) {
                        P.owner[J.slot] = -1;
                        P.freq[J.slot] = 0;
                        P.fence[J.slot] = 0;
                        P.stamp[J.slot] = 0;
                        ++P.free_slots;
                        if (P.slot_is_pinned(J.slot)) ++P.free_pinned_slots;
                    }
                }
            }
        };
        try {
            for (int j = 0; j < (int)disk_jobs.size(); ++j) {
                auto& J = disk_jobs[j];
                Pool& P = pools[J.pool_idx];
                const int idx = J.l * E + J.e;
                // Deduplicate if the same expert appears twice in one batch.
                if (loc[idx] >= 0) {
                    J.slot = loc[idx];
                    J.dup = true;
                    J.dst = P.data + (size_t)J.slot * P.slot_bytes;
                    for (int p = 0; p < j; ++p) {
                        if (!disk_jobs[p].dup && disk_jobs[p].l == J.l && disk_jobs[p].e == J.e) {
                            J.dup_next = disk_jobs[p].dup_head;
                            disk_jobs[p].dup_head = j;
                            break;
                        }
                    }
                    continue;
                }
                const int s = alloc_ram_slot(P, cur_tick, allow_evict, vram_score, false);
                if (s >= 0) {
                    P.owner[s] = idx;
                    P.stamp[s] = cur_tick;
                    P.freq[s] = init_freq;
                    P.fence[s] = fence_seq;
                    loc[idx] = s;
                    J.slot = s;
                    J.dst = P.data + (size_t)s * P.slot_bytes;
                } else {
                    if (stage_bufs.empty() || stage_next >= (int)stage_bufs.size())
                        throw std::runtime_error("HostExpertStore: staging buffer exhausted (chunk batch <= max_stage)");
                    J.slot = -1;
                    J.dst = stage_bufs[stage_next++];
                    used_stage = true;
                }
            }

            // Pass 3 (P15 / P22-A): Flatten unique disk-cold experts into per-tensor DirectFile reads
            // and stream completed experts immediately into on_ready() on the calling (CUDA) thread.
            struct TensorRead {
                int file_idx;
                uint64_t off;
                size_t bytes;
                uint8_t* dst;
                int job_idx;
            };
            std::vector<TensorRead> treads;
            treads.reserve(disk_jobs.size() * 3);
            std::vector<int> uniq_jobs;
            uniq_jobs.reserve(disk_jobs.size());
            for (int j = 0; j < (int)disk_jobs.size(); ++j) {
                if (!disk_jobs[j].dup) uniq_jobs.push_back(j);
            }
            const bool stream_h2d = stream_h2d_enabled();
            if (stream_h2d) {
                // Group reads by expert (ordered by gate offset) so early experts finish and start H2D immediately.
                std::sort(uniq_jobs.begin(), uniq_jobs.end(), [&](int a, int b) {
                    const auto& da = disk[(size_t)disk_jobs[a].l * E + disk_jobs[a].e];
                    const auto& db = disk[(size_t)disk_jobs[b].l * E + disk_jobs[b].e];
                    if (da.file_idx[0] != db.file_idx[0]) return da.file_idx[0] < db.file_idx[0];
                    return da.off[0] < db.off[0];
                });
            }

            std::unique_ptr<std::atomic<int>[]> rem_reads;
            if (stream_h2d) {
                rem_reads.reset(new std::atomic<int>[disk_jobs.size()]);
                for (size_t j = 0; j < disk_jobs.size(); ++j) rem_reads[j].store(0, std::memory_order_relaxed);
            }

            for (int j : uniq_jobs) {
                const auto& J = disk_jobs[j];
                const auto& d = disk[(size_t)J.l * E + J.e];
                int cnt = 0;
                if (d.file_idx[0] == d.file_idx[1] && d.off[1] == d.off[0] + d.bytes[0]) {
                    const size_t gu = d.bytes[0] + d.bytes[1];
                    treads.push_back({d.file_idx[0], d.off[0], gu, J.dst, j});
                    treads.push_back({d.file_idx[2], d.off[2], d.bytes[2], J.dst + gu, j});
                    cnt = 2;
                } else {
                    size_t off = 0;
                    for (int r = 0; r < 3; ++r) {
                        treads.push_back({d.file_idx[r], d.off[r], d.bytes[r], J.dst + off, j});
                        off += d.bytes[r];
                    }
                    cnt = 3;
                }
                if (stream_h2d) rem_reads[j].store(cnt, std::memory_order_relaxed);
            }

            auto dispatch_job = [&](int pj) {
                const auto& J = disk_jobs[pj];
                ++disk_hits;
                disk_bytes += J.bytes;
                on_ready(J.item_idx, J.dst, J.bytes);
                for (int dj = J.dup_head; dj >= 0; dj = disk_jobs[dj].dup_next) {
                    const auto& D = disk_jobs[dj];
                    ++ram_hits;
                    on_ready(D.item_idx, D.dst, D.bytes);
                }
            };

            if (!stream_h2d) {
                std::sort(treads.begin(), treads.end(), [](const TensorRead& a, const TensorRead& b) {
                    if (a.file_idx != b.file_idx) return a.file_idx < b.file_idx;
                    return a.off < b.off;
                });
                io_pool.parallel_for((int)treads.size(), [&](int k) {
                    const auto& tr = treads[k];
                    files[tr.file_idx].pread_exact(tr.off, tr.bytes, tr.dst);
                });
                for (const auto& J : disk_jobs) {
                    if (!J.dup) {
                        ++disk_hits;
                        disk_bytes += J.bytes;
                    } else {
                        ++ram_hits;
                    }
                    on_ready(J.item_idx, J.dst, J.bytes);
                }
            } else if (io_pool.size() == 0 || treads.size() <= 1) {
                for (const auto& tr : treads) {
                    files[tr.file_idx].pread_exact(tr.off, tr.bytes, tr.dst);
                    if (rem_reads[tr.job_idx].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        dispatch_job(tr.job_idx);
                    }
                }
            } else {
                struct StreamState {
                    std::mutex mu;
                    std::condition_variable cv;
                    std::vector<int> ready_q;
                    int remaining_jobs = 0;
                    bool failed = false;
                } st;
                st.ready_q.reserve(uniq_jobs.size());
                st.remaining_jobs = (int)uniq_jobs.size();

                struct BatchGuard {
                    IoPool& pool;
                    bool armed = true;
                    ~BatchGuard() { if (armed) pool.wait_batch_nothrow(); }
                } guard{io_pool, true};

                io_pool.submit_batch((int)treads.size(), [&](int k) {
                    try {
                        const auto& tr = treads[k];
                        files[tr.file_idx].pread_exact(tr.off, tr.bytes, tr.dst);
                        if (rem_reads[tr.job_idx].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                            {
                                std::lock_guard<std::mutex> lk(st.mu);
                                st.ready_q.push_back(tr.job_idx);
                                --st.remaining_jobs;
                            }
                            st.cv.notify_one();
                        }
                    } catch (...) {
                        {
                            std::lock_guard<std::mutex> lk(st.mu);
                            st.failed = true;
                        }
                        st.cv.notify_one();
                        throw;
                    }
                });

                std::vector<int> batch;
                batch.reserve(uniq_jobs.size());
                for (;;) {
                    batch.clear();
                    bool failed_now = false;
                    bool stop = false;
                    {
                        std::unique_lock<std::mutex> lk(st.mu);
                        st.cv.wait(lk, [&]() {
                            return !st.ready_q.empty() || st.remaining_jobs == 0 || st.failed;
                        });
                        batch.swap(st.ready_q);
                        failed_now = st.failed;
                        stop = (st.remaining_jobs == 0 || failed_now);
                    }
                    if (!failed_now) {
                        for (int pj : batch) dispatch_job(pj);
                    }
                    if (stop) break;
                }
                guard.armed = false;
                io_pool.wait_batch();
            }
        } catch (...) {
            rollback_ram();
            throw;
        }
        return used_stage;
    }
};

} // namespace ik2::tier
