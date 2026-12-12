#pragma once

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwen4 {

// Elastic CUDA Virtual Memory Management (VMM) buffer.
//
// Reserves a contiguous virtual address range up front so base pointers never change,
// then maps and unmaps physical VRAM chunks on demand (e.g., growing KV cache as context
// increases and shrinking/growing the VRAM expert cache pool in tandem).
//
// Also supports a static fallback mode (regular cudaMalloc) when VMM is disabled or
// unsupported by the device/driver.
struct ElasticBuf {
    void* ptr = nullptr;
    size_t reserved = 0;
    size_t mapped = 0;
    size_t chunk = 0;
    int dev_id = 0;
    bool vmm = false;
    bool host_mapped = false;
    void* host_ptr = nullptr;
    std::vector<CUmemGenericAllocationHandle> handles;

    ElasticBuf() = default;
    ElasticBuf(const ElasticBuf&) = delete;
    ElasticBuf& operator=(const ElasticBuf&) = delete;
    ElasticBuf(ElasticBuf&& o) noexcept
        : ptr(o.ptr), reserved(o.reserved), mapped(o.mapped), chunk(o.chunk),
          dev_id(o.dev_id), vmm(o.vmm), host_mapped(o.host_mapped), host_ptr(o.host_ptr),
          handles(std::move(o.handles)) {
        o.ptr = nullptr;
        o.host_ptr = nullptr;
        o.reserved = o.mapped = o.chunk = 0;
        o.vmm = false;
        o.host_mapped = false;
    }
    ElasticBuf& operator=(ElasticBuf&& o) noexcept {
        if (this != &o) {
            release();
            ptr = o.ptr;
            reserved = o.reserved;
            mapped = o.mapped;
            chunk = o.chunk;
            dev_id = o.dev_id;
            vmm = o.vmm;
            host_mapped = o.host_mapped;
            host_ptr = o.host_ptr;
            handles = std::move(o.handles);
            o.ptr = nullptr;
            o.host_ptr = nullptr;
            o.reserved = o.mapped = o.chunk = 0;
            o.vmm = false;
            o.host_mapped = false;
        }
        return *this;
    }
    ~ElasticBuf() { release(); }

    static CUmemAllocationProp make_prop(int device_id) {
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device_id;
        return prop;
    }

    static void check_cu(CUresult r, const char* what) {
        if (r == CUDA_SUCCESS) return;
        const char* msg = nullptr;
        cuGetErrorString(r, &msg);
        throw std::runtime_error(std::string("Qwen4 VMM ") + what + ": " + (msg ? msg : "unknown error"));
    }

    static bool supported(int device_id = -1) {
        if (device_id < 0) {
            if (cudaGetDevice(&device_id) != cudaSuccess) return false;
        }
        CUdevice dev = 0;
        CUresult r = cuDeviceGet(&dev, device_id);
        if (r == CUDA_ERROR_NOT_INITIALIZED) {
            if (cuInit(0) != CUDA_SUCCESS) return false;
            r = cuDeviceGet(&dev, device_id);
        }
        int on = 0;
        return r == CUDA_SUCCESS &&
               cuDeviceGetAttribute(&on, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev) == CUDA_SUCCESS &&
               on != 0;
    }

    static size_t min_granularity(int device_id = -1) {
        if (device_id < 0) {
            if (cudaGetDevice(&device_id) != cudaSuccess) return size_t(2) << 20;
        }
        const CUmemAllocationProp prop = make_prop(device_id);
        size_t gran = 0;
        if (cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || gran == 0) {
            return size_t(2) << 20;
        }
        return gran;
    }

    // Reserve a contiguous virtual address range without backing physical memory.
    void reserve_vmm(size_t max_bytes, size_t chunk_bytes = size_t(2) << 20, int device_id = -1) {
        release();
        if (max_bytes == 0) return;
        if (device_id < 0) {
            cudaError_t err = cudaGetDevice(&device_id);
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string("Qwen4 VMM cudaGetDevice: ") + cudaGetErrorString(err));
            }
        }
        dev_id = device_id;
        const CUmemAllocationProp prop = make_prop(dev_id);
        size_t step = 0;
        check_cu(cuMemGetAllocationGranularity(&step, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
                 "cuMemGetAllocationGranularity");
        if (step == 0) step = size_t(2) << 20;
        chunk = ((std::max(chunk_bytes, step) + step - 1) / step) * step;
        reserved = ((max_bytes + chunk - 1) / chunk) * chunk;
        CUdeviceptr va = 0;
        check_cu(cuMemAddressReserve(&va, reserved, 0, 0, 0), "cuMemAddressReserve");
        ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(va));
        mapped = 0;
        vmm = true;
    }

    // Zero-copy pinned host RAM mapped into GPU address space (for 256K KV on 6GB VRAM).
    // Supports elastic growth/shrink from `init_bytes` up to `max_bytes` so idle/short-context
    // sessions only lock ~22 MiB instead of 1.44 GiB of pinned RAM.
    void alloc_host_mapped(size_t init_bytes, size_t max_bytes = 0) {
        const size_t cap = std::max(init_bytes, max_bytes);
        if (host_mapped && ptr && init_bytes <= mapped && cap <= reserved) return;
        release();
        if (cap == 0) return;
        const size_t alloc_b = std::max<size_t>(4096, init_bytes);
        cudaError_t err = cudaHostAlloc(&host_ptr, alloc_b, cudaHostAllocMapped);
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("Qwen4 cudaHostAllocMapped: ") + cudaGetErrorString(err));
        }
        err = cudaHostGetDevicePointer(&ptr, host_ptr, 0);
        if (err != cudaSuccess) {
            cudaFreeHost(host_ptr);
            host_ptr = nullptr;
            throw std::runtime_error(std::string("Qwen4 cudaHostGetDevicePointer: ") + cudaGetErrorString(err));
        }
        reserved = cap;
        mapped = alloc_b;
        chunk = 4096;
        vmm = false;
        host_mapped = true;
    }

    // Resize a host-mapped buffer to `new_bytes` (clamped to `reserved`), preserving the first
    // `keep_bytes` bytes. Caller must ensure no GPU work accesses this buffer concurrently
    // (or pass the active stream to synchronize before swapping).
    bool resize_host_mapped(size_t new_bytes, size_t keep_bytes, cudaStream_t s = nullptr) {
        if (!host_mapped) return new_bytes <= mapped;
        const size_t want = std::max<size_t>(4096, std::min(reserved, new_bytes));
        if (want == mapped) return true;
        if (s) {
            if (cudaStreamSynchronize(s) != cudaSuccess) return false;
        }
        void* new_host = nullptr;
        void* new_dev = nullptr;
        if (cudaHostAlloc(&new_host, want, cudaHostAllocMapped) != cudaSuccess) return false;
        if (cudaHostGetDevicePointer(&new_dev, new_host, 0) != cudaSuccess) {
            cudaFreeHost(new_host);
            return false;
        }
        const size_t copy_n = std::min({keep_bytes, mapped, want});
        if (copy_n > 0 && host_ptr) {
            std::memcpy(new_host, host_ptr, copy_n);
        }
        if (host_ptr) cudaFreeHost(host_ptr);
        host_ptr = new_host;
        ptr = new_dev;
        mapped = want;
        return true;
    }

    // Static fallback using regular cudaMalloc.
    void alloc_static(size_t bytes) {
        if (!vmm && ptr && bytes <= mapped) return;
        release();
        if (bytes == 0) return;
        cudaError_t err = cudaMalloc(&ptr, bytes);
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("Qwen4 cudaMalloc: ") + cudaGetErrorString(err));
        }
        reserved = bytes;
        mapped = bytes;
        chunk = bytes;
        vmm = false;
    }

    size_t rounded_size(size_t bytes) const {
        if (!vmm || chunk == 0) return std::min(reserved, bytes);
        if (bytes == 0) return 0;
        return std::min(reserved, ((bytes + chunk - 1) / chunk) * chunk);
    }

    size_t short_of(size_t bytes) const {
        if (!vmm || chunk == 0) return 0;
        const size_t want = rounded_size(bytes);
        return want > mapped ? (want - mapped) : 0;
    }

    // Grow or shrink mapped physical memory to cover `bytes`.
    // Returns false cleanly without leaking handles if physical allocation fails (OOM).
    bool resize(size_t bytes) {
        if (!vmm) return bytes <= mapped;
        if (!ptr || chunk == 0) return bytes == 0;
        const size_t want = rounded_size(bytes);
        const CUmemAllocationProp prop = make_prop(dev_id);
        CUmemAccessDesc access{};
        access.location = prop.location;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

        while (mapped < want) {
            const CUdeviceptr at = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(ptr)) + mapped;
            CUmemGenericAllocationHandle h = 0;
            if (cuMemCreate(&h, chunk, &prop, 0) != CUDA_SUCCESS) {
                return false;
            }
            if (cuMemMap(at, chunk, 0, h, 0) != CUDA_SUCCESS) {
                cuMemRelease(h);
                return false;
            }
            if (cuMemSetAccess(at, chunk, &access, 1) != CUDA_SUCCESS) {
                cuMemUnmap(at, chunk);
                cuMemRelease(h);
                return false;
            }
            handles.push_back(h);
            mapped += chunk;
        }
        while (mapped > want) {
            mapped -= chunk;
            const CUdeviceptr at = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(ptr)) + mapped;
            check_cu(cuMemUnmap(at, chunk), "cuMemUnmap");
            check_cu(cuMemRelease(handles.back()), "cuMemRelease");
            handles.pop_back();
        }
        return true;
    }

    bool ensure_mapped(size_t bytes) {
        if (!vmm) return bytes <= mapped;
        if (bytes <= mapped) return true;
        return resize(bytes);
    }

    void zero(cudaStream_t s = nullptr) {
        if (host_mapped && host_ptr && mapped) {
            std::memset(host_ptr, 0, mapped);
            return;
        }
        if (ptr && mapped) {
            cudaError_t err = cudaMemsetAsync(ptr, 0, mapped, s);
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string("Qwen4 VMM cudaMemsetAsync: ") + cudaGetErrorString(err));
            }
        }
    }

    void release() {
        if (!ptr) return;
        if (host_mapped) {
            if (host_ptr) cudaFreeHost(host_ptr);
        } else if (vmm) {
            const CUdeviceptr base = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(ptr));
            while (mapped > 0 && !handles.empty()) {
                mapped -= chunk;
                cuMemUnmap(base + mapped, chunk);
                cuMemRelease(handles.back());
                handles.pop_back();
            }
            cuMemAddressFree(base, reserved);
        } else {
            cudaFree(ptr);
        }
        ptr = nullptr;
        host_ptr = nullptr;
        reserved = mapped = chunk = 0;
        vmm = false;
        host_mapped = false;
        handles.clear();
    }

    template <typename T>
    T* as() const {
        return static_cast<T*>(ptr);
    }
};

} // namespace qwen4
