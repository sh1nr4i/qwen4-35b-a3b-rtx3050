#include "weights.hpp"
#include "lora.hpp"
#include "../ik2/gguf_reader.hpp"
#include "../ik2/ik2_host_store.hpp"
#include "../ik2/ik2_iq_tables.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <regex>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace qwen4 {
namespace {

__device__ const uint32_t d_q4_iq3xxs_grid[256] = {IK2_IQ3XXS_GRID};
[[maybe_unused]] static const uint32_t h_q4_iq3xxs_grid[256] = {IK2_IQ3XXS_GRID};

__host__ __device__ __forceinline__ uint32_t q4_iq3xxs_grid_at(int idx) {
#if defined(__CUDA_ARCH__)
    return __ldg(d_q4_iq3xxs_grid + idx);
#else
    return h_q4_iq3xxs_grid[idx];
#endif
}

__host__ __device__ __forceinline__ uint32_t q4_iq_signs8(uint32_t s7) {
#if defined(__CUDA_ARCH__)
    return s7 | (static_cast<uint32_t>(__popc(s7) & 1) << 7);
#else
    uint32_t p = s7 ^ (s7 >> 4);
    p ^= p >> 2;
    p ^= p >> 1;
    return s7 | ((p & 1u) << 7);
#endif
}

__device__ const uint32_t d_q4_iq3s_grid[512] = {IK2_IQ3S_GRID};
[[maybe_unused]] static const uint32_t h_q4_iq3s_grid[512] = {IK2_IQ3S_GRID};

__host__ __device__ __forceinline__ uint32_t q4_iq3s_grid_at(int idx) {
#if defined(__CUDA_ARCH__)
    return __ldg(d_q4_iq3s_grid + idx);
#else
    return h_q4_iq3s_grid[idx];
#endif
}

// One weight of an IQ3_S 256-weight block: lane is the position inside the 32-weight group ib.
__host__ __device__ __forceinline__ float iq3s_at(const uint8_t* block, int lane, int ib, float d) {
    const int l = lane >> 3, j = lane & 7;
    const uint8_t qs = block[2 + 8 * ib + 2 * l + (j >> 2)];
    const int grid = qs | ((block[66 + ib] << (8 - 2 * l - (j >> 2))) & 256);
    const int sc = (block[106 + (ib >> 1)] >> (4 * (ib & 1))) & 15;
    const float w = d * static_cast<float>(1 + 2 * sc) *
                    static_cast<float>((q4_iq3s_grid_at(grid) >> (8 * (j & 3))) & 0xFFu);
    return ((block[74 + 4 * ib + l] >> j) & 1) ? -w : w;
}

__host__ __device__ float half_at(const uint8_t* p) {
    return __half2float(__ushort_as_half(static_cast<uint16_t>(p[0] | p[1] << 8)));
}

template <Quant type>
__host__ __device__ float unpack(const uint8_t* row, int i) {
    if constexpr (type == QUANT_F32) {
        float value;
        memcpy(&value, row + size_t(i) * sizeof(float), sizeof(value));
        return value;
    } else if constexpr (type == QUANT_F16) {
        return half_at(row + size_t(i) * 2);
    } else if constexpr (type == QUANT_BF16) {
        const auto* p = row + size_t(i) * 2;
        uint32_t bits = uint32_t(p[0] | p[1] << 8) << 16;
        float value;
        memcpy(&value, &bits, sizeof(value));
        return value;
    } else if constexpr (type == QUANT_Q8_0) {
        const auto* block = row + size_t(i / 32) * 34;
        return half_at(block) * static_cast<int8_t>(block[2 + i % 32]);
    } else if constexpr (type == QUANT_Q4_0) {
        const auto* block = row + size_t(i / 32) * 18;
        const int j = i % 32;
        const int q = (block[2 + (j & 15)] >> (4 * (j >> 4))) & 15;
        return half_at(block) * static_cast<float>(q - 8);
    } else if constexpr (type == QUANT_Q5_0) {
        const auto* block = row + size_t(i / 32) * 22;
        const int j = i % 32;
        const int low = block[6 + j % 16] >> (4 * (j / 16)) & 15;
        const int high = block[2 + j / 8] >> (j % 8) & 1;
        return half_at(block) * ((low | high << 4) - 16);
    } else if constexpr (type == QUANT_IQ4_NL) {
        static constexpr int8_t kvalues_iq4nl[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10,
               1,   13,  25,  38,  53,  69,  89, 113
        };
        const auto* block = row + size_t(i / 32) * 18;
        const int j = i % 32;
        const int idx = (j < 16) ? (block[2 + j] & 15) : (block[2 + (j - 16)] >> 4);
        return half_at(block) * static_cast<float>(kvalues_iq4nl[idx]);
    } else if constexpr (type == QUANT_IQ4_XS) {
        static constexpr int8_t kvalues_iq4nl[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10,
               1,   13,  25,  38,  53,  69,  89, 113
        };
        const auto* block = row + size_t(i / 256) * 136;
        const int loc = i % 256;
        const int ib = loc / 32;
        const int j = loc % 32;
        const float d = half_at(block);
        const uint32_t sh = uint32_t(block[2]) | (uint32_t(block[3]) << 8);
        const int ls = ((block[4 + ib / 2] >> (4 * (ib % 2))) & 15) | (int((sh >> (2 * ib)) & 3u) << 4);
        const uint8_t q = block[8 + 16 * ib + (j & 15)];
        return d * static_cast<float>(ls - 32) * static_cast<float>(kvalues_iq4nl[j < 16 ? (q & 15) : (q >> 4)]);
    } else if constexpr (type == QUANT_IQ3_XXS) {
        const auto* block = row + size_t(i / 256) * 98;
        const int loc = i % 256;
        const int ib32 = loc / 32;
        const int l = (loc % 32) / 8;
        const int j = loc % 8;
        const float d = half_at(block);
        const auto* q = block + 2 + 64 + 4 * ib32;
        const uint32_t aux = uint32_t(q[0]) | (uint32_t(q[1]) << 8) | (uint32_t(q[2]) << 16) | (uint32_t(q[3]) << 24);
        const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        const uint32_t signs = q4_iq_signs8((aux >> (7 * l)) & 127u);
        const uint32_t g = q4_iq3xxs_grid_at(block[2 + 8 * ib32 + 2 * l + (j >> 2)]);
        const float w = static_cast<float>((g >> (8 * (j & 3))) & 0xFFu);
        return db * w * (((signs >> j) & 1u) ? -1.0f : 1.0f);
    } else if constexpr (type == QUANT_IQ3_S) {
        const auto* block = row + size_t(i / 256) * 110;
        return iq3s_at(block, i % 32, i % 256 / 32, half_at(block));
    } else if constexpr (type == QUANT_Q2_K) {
        const auto* block = row + size_t(i / 256) * 84;
        const int loc = i % 256;
        const int n = loc / 128;
        const int sub = (loc % 128) / 32;
        const int l = loc % 32;
        const int is = 8 * n + 2 * sub + (l / 16);
        const uint8_t sc = block[is];
        const int q = (block[16 + 32 * n + l] >> (2 * sub)) & 3;
        return half_at(block + 80) * static_cast<float>(sc & 15) * static_cast<float>(q) -
               half_at(block + 82) * static_cast<float>(sc >> 4);
    } else if constexpr (type == QUANT_Q3_K) {
        const auto* block = row + size_t(i / 256) * 110;
        const int loc = i % 256;
        const int n = loc / 128;
        const int sub = (loc % 128) / 32;
        const int l = loc % 32;
        const int is = loc / 16;
        const uint8_t* scales = block + 96;
        int sc;
        if (is < 4) sc = (scales[is] & 15) | ((scales[8 + is] & 3) << 4);
        else if (is < 8) sc = (scales[is] & 15) | (((scales[8 + is - 4] >> 2) & 3) << 4);
        else if (is < 12) sc = (scales[is - 8] >> 4) | (((scales[8 + is - 8] >> 4) & 3) << 4);
        else sc = (scales[is - 8] >> 4) | (((scales[8 + is - 12] >> 6) & 3) << 4);
        const int q2 = (block[32 + 32 * n + l] >> (2 * sub)) & 3;
        const int hbit = (block[l] >> (loc / 32)) & 1;
        return half_at(block + 108) * static_cast<float>(sc - 32) * static_cast<float>(q2 - (hbit ? 0 : 4));
    } else if constexpr (type == QUANT_Q4_K || type == QUANT_Q5_K) {
        constexpr int block_bytes = type == QUANT_Q4_K ? 144 : 176;
        constexpr int quant_offset = type == QUANT_Q4_K ? 16 : 48;
        const auto* block = row + size_t(i / 256) * block_bytes;
        const auto* scales = block + 4;
        const int group = i % 256 / 32;
        const int lane = i % 32;
        int scale, minimum;
        if (group < 4) {
            scale = scales[group] & 63;
            minimum = scales[group + 4] & 63;
        } else {
            scale = (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4);
            minimum = (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4);
        }
        int q = block[quant_offset + 32 * (group / 2) + lane] >> (4 * (group % 2)) & 15;
        if constexpr (type == QUANT_Q5_K) q |= ((block[16 + lane] >> group) & 1) << 4;
        return half_at(block) * scale * q - half_at(block + 2) * minimum;
    } else {
        static_assert(type == QUANT_Q6_K);
        const auto* block = row + size_t(i / 256) * 210;
        const int group = i % 256 / 32;
        const int lane = i % 32;
        const int packed = block[64 * (group / 4) + 32 * (group % 2) + lane];
        const int low = (packed >> (4 * (group % 4 / 2))) & 15;
        const int high = (block[128 + 32 * (group / 4) + lane] >> (2 * (group % 4))) & 3;
        const auto scale = static_cast<int8_t>(block[192 + 2 * group + lane / 16]);
        return half_at(block + 208) * scale * ((low | high << 4) - 32);
    }
}

template <Quant type>
__global__ void matvec(const uint8_t* weights, size_t row_bytes, const float* x, float* y,
                       int columns, int rows) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    const auto* data = weights + size_t(row) * row_bytes;
    float sum = 0;
    for (int i = threadIdx.x; i < columns; i += 32) {
        sum = fmaf(unpack<type>(data, i), x[i], sum);
    }
    for (int offset = 16; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if (!threadIdx.x) y[row] = sum;
}

template <Quant type> struct Format { static constexpr Quant value = type; };

template <typename F> void dispatch(uint32_t type, F&& f) {
    switch (type) {
        case QUANT_F32: return f(Format<QUANT_F32>{});
        case QUANT_F16: return f(Format<QUANT_F16>{});
        case QUANT_BF16: return f(Format<QUANT_BF16>{});
        case QUANT_Q4_0: return f(Format<QUANT_Q4_0>{});
        case QUANT_Q5_0: return f(Format<QUANT_Q5_0>{});
        case QUANT_Q8_0: return f(Format<QUANT_Q8_0>{});
        case QUANT_Q2_K: return f(Format<QUANT_Q2_K>{});
        case QUANT_Q3_K: return f(Format<QUANT_Q3_K>{});
        case QUANT_Q4_K: return f(Format<QUANT_Q4_K>{});
        case QUANT_Q5_K: return f(Format<QUANT_Q5_K>{});
        case QUANT_Q6_K: return f(Format<QUANT_Q6_K>{});
        case QUANT_IQ3_XXS: return f(Format<QUANT_IQ3_XXS>{});
        case QUANT_IQ3_S: return f(Format<QUANT_IQ3_S>{});
        case QUANT_IQ4_NL: return f(Format<QUANT_IQ4_NL>{});
        case QUANT_IQ4_XS: return f(Format<QUANT_IQ4_XS>{});
        default: throw std::runtime_error("Qwen4: unsupported GGUF weight type " + std::to_string(type));
    }
}

void check(cudaError_t status, const char* op) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("Qwen4: ") + op + ": " + cudaGetErrorString(status));
    }
}

class DeviceBuffer {
public:
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { if (data) cudaFree(data); }
    void reserve(size_t n) {
        if (n <= size_) return;
        if (data) {
            check(cudaFree(data), "free workspace");
            data = nullptr;
            size_ = 0;
        }
        check(cudaMalloc(&data, n), "allocate GPU weights or workspace");
        size_ = n;
    }
    size_t size() const { return size_; }
    void* data = nullptr;
private:
    size_t size_ = 0;
};

size_t product(size_t a, uint64_t b, const std::string& name) {
    if (b == 0 || a > std::numeric_limits<size_t>::max() / b) {
        throw std::runtime_error("Qwen4: invalid tensor dimensions for " + name);
    }
    return a * b;
}

struct Tensor {
    const strata::TensorInfo* info;
    const uint8_t* data;
    int width;
    size_t rows;
    size_t row_bytes;
    int shape1;
    int shape2;
    size_t total_bytes;
    int file_idx = -1;
    uint64_t file_offset = 0;
    const uint8_t* gpu_data = nullptr;
};

int64_t as_integer(const strata::MetaValue& v, const std::string& key) {
    using M = strata::MetaType;
    if (!v.is_num() || v.type == M::F32 || v.type == M::F64 ||
        (v.type == M::U64 && v.u > uint64_t(INT64_MAX))) {
        throw std::runtime_error("Qwen4: expected integer metadata for " + key);
    }
    return static_cast<int64_t>(v.u);
}

void unpack_rows(const Tensor& t, size_t start, size_t count, Vec& values) {
    const auto* data = t.data + start * t.row_bytes;
    if (t.info->type == QUANT_F32) {
        std::memcpy(values.data(), data, values.size() * sizeof(float));
        return;
    }
    dispatch(t.info->type, [&](auto format) {
        for (size_t r = 0; r < count; ++r) {
            for (int i = 0; i < t.width; ++i) {
                values[r * t.width + i] = unpack<decltype(format)::value>(data + r * t.row_bytes, i);
            }
        }
    });
}

// Discover split GGUF paths when given *-00001-of-NNNNN.gguf or split.count > 1.
std::vector<std::string> resolve_shard_paths(const std::string& first_path, const strata::GgufFile& first_file) {
    std::vector<std::string> out;
    const auto* split_cnt = first_file.get("split.count");
    if (!split_cnt || !split_cnt->is_num() || split_cnt->u <= 1) {
        return out;
    }
    const int total = static_cast<int>(split_cnt->u);
    static const std::regex split_re(R"(^(.*)-(\d{5})-of-(\d{5})\.gguf$)");
    std::smatch m;
    if (!std::regex_match(first_path, m, split_re)) {
        throw std::runtime_error("Qwen4: split GGUF metadata present but filename does not match *-00001-of-NNNNN.gguf: " + first_path);
    }
    const std::string prefix = m[1].str();
    const int idx0 = std::stoi(m[2].str());
    const int of_n = std::stoi(m[3].str());
    if (idx0 != 1 || of_n != total) {
        throw std::runtime_error("Qwen4: pass the first shard (-00001-of-NNNNN.gguf) for split GGUF models");
    }
    for (int i = 2; i <= total; ++i) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "-%05d-of-%05d.gguf", i, total);
        out.push_back(prefix + buf);
    }
    return out;
}

int parse_block_index(const std::string& name) {
    if (name.rfind("blk.", 0) != 0) return -1;
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos) return -1;
    try {
        return std::stoi(name.substr(4, dot - 4));
    } catch (...) {
        return -1;
    }
}

bool is_routed_expert_tensor(const std::string& name) {
    return name.find("_exps.weight") != std::string::npos;
}

} // namespace

struct Weights::Impl {
    Impl(const std::string& path, const std::string& draft_path, const std::vector<std::string>& lora_args) {
        files.push_back(std::make_unique<strata::GgufFile>(path));
        const auto* arch = files[0]->get("general.architecture");
        if (!arch || arch->s != "qwen4exp") throw std::runtime_error("Qwen4: expected qwen4exp GGUF");

        for (const auto& shard_path : resolve_shard_paths(path, *files[0])) {
            files.push_back(std::make_unique<strata::GgufFile>(shard_path));
        }

        // The draft head ships as a GGUF of its own: either an MTP head (qwen4exp, one extra block
        // numbered after the main ones) or a DFlash2 drafter (dflash, prefixed with "dflash.").
        const strata::GgufFile* draft_file = nullptr;
        if (!draft_path.empty()) {
            files.push_back(std::make_unique<strata::GgufFile>(draft_path));
            draft_file = files.back().get();
            const auto* draft_arch = draft_file->get("general.architecture");
            if (draft_arch && draft_arch->s == "qwen4exp") {
                draft_blocks = 1;
            } else if (draft_arch && draft_arch->s == "dflash") {
                dflash_file = draft_file;
            } else {
                throw std::runtime_error("Qwen4: expected a qwen4exp MTP or dflash DFlash2 GGUF");
            }
        }

        for (size_t fi = 0; fi < files.size(); ++fi) {
            const auto& f = files[fi];
            file_paths.push_back(f->path());
            const size_t available = f->file_size() - f->data_start();
            for (const auto& t : f->tensors()) {
                int block_elems = 0, block_bytes = 0;
                if (!strata::block_geometry(t.type, block_elems, block_bytes)) {
                    throw std::runtime_error("Qwen4: unsupported type for " + t.name + ": " + t.type_name());
                }
                const auto width = t.shape.front();
                if (!width || width > uint64_t(INT32_MAX) || width % block_elems != 0) {
                    throw std::runtime_error("Qwen4: invalid row width for " + t.name);
                }
                const auto row_bytes = product(width / block_elems, block_bytes, t.name);
                size_t rows = 1;
                for (size_t i = 1; i < t.shape.size(); ++i) rows = product(rows, t.shape[i], t.name);
                const auto bytes = product(row_bytes, rows, t.name);
                if (t.offset > available || bytes > available - t.offset) {
                    throw std::runtime_error("Qwen4: tensor extends past end of GGUF: " + t.name);
                }
                const int s1 = t.shape.size() > 1 ? static_cast<int>(t.shape[1]) : 1;
                const int s2 = t.shape.size() > 2 ? static_cast<int>(t.shape[2]) : 1;
                std::string name = t.name;
                if (f.get() == dflash_file) {
                    name = "dflash." + t.name;
                } else if (f.get() == draft_file && t.name.rfind("blk.", 0) != 0) {
                    name = "mtp." + t.name;
                }
                const uint64_t f_off = f->data_start() + t.offset;
                if (!tensors.emplace(name, Tensor{&t, f->tensor_data(t), static_cast<int>(width), rows, row_bytes, s1, s2, bytes, static_cast<int>(fi), f_off, nullptr}).second) {
                    throw std::runtime_error("Qwen4: tensor appears twice: " + name);
                }
            }
        }
        if (dflash_file && tensors.count("dflash.selector_hidden.weight") == 0) {
            throw std::runtime_error("Qwen4: DFlash drafter is missing selector_hidden.weight (DFlash2 required)");
        }
        if (!lora_args.empty()) startup_lora.host = read_lora(lora_args);
        cudaFuncAttributes attributes{};
        check(cudaFuncGetAttributes(&attributes, matvec<QUANT_F32>), "load native CUDA kernel for this GPU");
    }

    struct Adapter {
        LoraAdapters host;
        std::map<std::string, std::vector<LoraPair>> device;
        std::vector<std::unique_ptr<DeviceBuffer>> buffers;
    };

    LoraAdapters read_lora(const std::vector<std::string>& lora_args) const {
        const auto* auxiliary = files[0]->get("qwen4exp.nextn_predict_layers");
        const int64_t blocks = as_integer(metadata("qwen4exp.block_count"), "qwen4exp.block_count");
        const int64_t draft = auxiliary ? as_integer(*auxiliary, "qwen4exp.nextn_predict_layers") : 0;
        if (draft < 0 || draft >= blocks) throw std::runtime_error("Qwen4: invalid number of prediction layers");
        return load_lora_adapters(lora_args, blocks - draft, [&](const std::string& name) -> const std::vector<uint64_t>* {
            if (name.ends_with(".ffn_gate_exps.weight") || name.ends_with(".ffn_up_exps.weight")) {
                const auto prefix = name.substr(0, name.find('.', 4) + 1);
                if (tensors.count(prefix + "ffn_gate_up_exps.weight"))
                    throw std::runtime_error("target " + name + " requires separate gate and up base tensors");
            }
            const auto it = tensors.find(name);
            return it == tensors.end() ? nullptr : &it->second.info->shape;
        });
    }

    const Tensor& get(const std::string& name) const {
        const auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Qwen4: missing tensor " + name);
        return it->second;
    }
    Tensor& get_mut(const std::string& name) {
        const auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Qwen4: missing tensor " + name);
        return it->second;
    }
    const strata::MetaValue& metadata(const std::string& key) const {
        const auto* value = files[0]->get(key);
        if (!value) throw std::runtime_error("Qwen4: missing metadata " + key);
        return *value;
    }
    const strata::MetaValue& draft_metadata(const std::string& key) const {
        if (!dflash_file) throw std::runtime_error("Qwen4: no DFlash2 draft model loaded");
        const auto* value = dflash_file->get(key);
        if (!value) throw std::runtime_error("Qwen4: missing DFlash2 metadata " + key);
        return *value;
    }

    // The tensors left in the file mapping are read on demand: a few table rows per token and
    // every expert the cache misses. Cold, each read waits for the disk. Two threads read them
    // through once in the background, the embedding table and the experts.
    std::vector<std::thread> warmers;
    std::atomic<bool> stop_warming{false};

    void warm_host_tensors() {
        // Never speculatively touch the 13+ GiB PLE embedding table: tokens read tiny random
        // slices of it, and scanning the whole table thrashes memory-constrained cgroups.
        // Only warm mmap routed experts when the user explicitly disabled the tiered host store
        // (TINTERO_QWEN4_HOST_CACHE_MIB=0) and opted into warming via TINTERO_QWEN4_WARM_EXPERTS=1.
        const char* warm_env = std::getenv("TINTERO_QWEN4_WARM_EXPERTS");
        if (!warm_env || warm_env[0] == '\0' || std::strcmp(warm_env, "0") == 0) return;
        std::vector<const Tensor*> experts;
        for (const auto& [name, t] : tensors) {
            if (t.gpu_data) continue;
            if (is_routed_expert_tensor(name)) experts.push_back(&t);
        }
        if (experts.empty()) return;
        std::sort(experts.begin(), experts.end(), [](const Tensor* a, const Tensor* b) { return a->data < b->data; });
        warmers.emplace_back([this, list = std::move(experts)] {
            constexpr size_t kPage = 4096;
            unsigned sum = 0;
            for (const Tensor* t : list) {
                for (size_t offset = 0; offset < t->total_bytes; offset += kPage) {
                    if ((offset & ((size_t(1) << 20) - 1)) == 0 && stop_warming.load(std::memory_order_relaxed)) return;
                    sum += static_cast<const volatile uint8_t*>(t->data)[offset];
                }
            }
            (void)sum;
        });
    }

    ~Impl() {
        stop_warming = true;
        for (auto& t : warmers) t.join();
    }

    struct Upload {
        uint8_t* dst;
        const uint8_t* src;
        size_t bytes;
        int file_idx;
        uint64_t file_offset;
    };
    std::vector<Upload> uploads;
    size_t expert_cache = 0;
    int draft_blocks = 0;
    const strata::GgufFile* dflash_file = nullptr;

    // cudaMemcpy from the file mapping runs at about 100 MB/s. Workers read pieces in
    // file-offset order through DirectFile (O_DIRECT / FILE_FLAG_NO_BUFFERING when available,
    // avoiding OS/cgroup page-cache bloat for weights that stay GPU-resident) into pinned
    // staging buffers and upload them to the GPU.
    void flush_uploads() {
        constexpr size_t kChunk = size_t(32) << 20;
        struct Piece {
            uint8_t* dst;
            const uint8_t* src;
            size_t bytes;
            int file_idx;
            uint64_t file_offset;
        };
        std::vector<Piece> pieces;
        for (const Upload& u : uploads) {
            for (size_t off = 0; off < u.bytes; off += kChunk) {
                pieces.push_back({u.dst + off, u.src + off, std::min(kChunk, u.bytes - off),
                                  u.file_idx, u.file_offset + off});
            }
        }
        uploads.clear();
        if (pieces.empty()) return;
        std::sort(pieces.begin(), pieces.end(), [](const Piece& a, const Piece& b) {
            if (a.file_idx != b.file_idx) return a.file_idx < b.file_idx;
            return a.file_offset < b.file_offset;
        });

        // Open DirectFile handles so GPU-resident dense weights bypass the OS page cache.
        std::vector<ik2::tier::DirectFile> direct_files(file_paths.size());
        for (size_t fi = 0; fi < file_paths.size(); ++fi) {
            try {
                direct_files[fi].open(file_paths[fi], true);
            } catch (...) {
                direct_files[fi].close();
            }
        }

        const unsigned hw = std::thread::hardware_concurrency();
        const size_t workers = std::min<size_t>(pieces.size(), std::clamp<unsigned>(hw, 2, 12));
        std::atomic<size_t> next{0};
        std::atomic<int> failed{cudaSuccess};
        auto work = [&] {
            void* staging = nullptr;
            cudaStream_t stream = nullptr;
            cudaError_t status = cudaMallocHost(&staging, kChunk);
            if (status == cudaSuccess) status = cudaStreamCreate(&stream);
            while (status == cudaSuccess && failed.load() == cudaSuccess) {
                const size_t i = next.fetch_add(1);
                if (i >= pieces.size()) break;
                const Piece& p = pieces[i];
                bool read_ok = false;
                if (p.file_idx >= 0 && static_cast<size_t>(p.file_idx) < direct_files.size() &&
                    direct_files[p.file_idx].is_open()) {
                    try {
                        direct_files[p.file_idx].pread_exact(p.file_offset, p.bytes, static_cast<uint8_t*>(staging));
                        read_ok = true;
                    } catch (...) {
                        read_ok = false;
                    }
                }
                if (!read_ok) {
                    std::memcpy(staging, p.src, p.bytes);
                }
                status = cudaMemcpyAsync(p.dst, staging, p.bytes, cudaMemcpyHostToDevice, stream);
                if (status == cudaSuccess) status = cudaStreamSynchronize(stream);
            }
            if (status != cudaSuccess) failed.store(status);
            if (stream) cudaStreamDestroy(stream);
            if (staging) cudaFreeHost(staging);
        };
        std::vector<std::thread> pool;
        for (size_t i = 1; i < workers; ++i) pool.emplace_back(work);
        work();
        for (auto& t : pool) t.join();
        check(static_cast<cudaError_t>(failed.load()), "upload Qwen4 tensors to GPU");
    }

    bool try_upload_tensor(Tensor& t, size_t& budget) {
        if (t.gpu_data != nullptr) return true;
        if (t.total_bytes > budget) return false;
        auto buf = std::make_unique<DeviceBuffer>();
        buf->reserve(t.total_bytes);
        uploads.push_back({static_cast<uint8_t*>(buf->data), t.data, t.total_bytes, t.file_idx, t.file_offset});
        t.gpu_data = static_cast<const uint8_t*>(buf->data);
        gpu_bytes += t.total_bytes;
        budget -= t.total_bytes;
        gpu_buffers.push_back(std::move(buf));
        return true;
    }

    static void upload_lora(Adapter& adapter, size_t& budget) {
        for (const auto& [name, stack] : adapter.host.projections) {
            auto& device_stack = adapter.device[name];
            for (auto pair : stack) {
                for (auto* factor : {&pair.a, &pair.b}) {
                    if (factor->bytes > budget)
                        throw std::runtime_error("Qwen4: LoRA factors exceed VRAM budget at " + name);
                    auto buf = std::make_unique<DeviceBuffer>();
                    buf->reserve(factor->bytes);
                    check(cudaMemcpy(buf->data, factor->data, factor->bytes, cudaMemcpyHostToDevice), "upload LoRA factor");
                    factor->data = static_cast<const uint8_t*>(buf->data);
                    budget -= factor->bytes;
                    adapter.buffers.push_back(std::move(buf));
                }
                device_stack.push_back(pair);
            }
        }
    }

    void prepare_gpu(size_t reserve_bytes, size_t resident_extra) {
        if (gpu_prepared) return;
        size_t free_mem = 0, total_mem = 0;
        check(cudaMemGetInfo(&free_mem, &total_mem), "query available GPU memory");
        size_t budget = free_mem > reserve_bytes ? (free_mem - reserve_bytes) : 0;

        const size_t initial_budget = budget;
        upload_lora(startup_lora, budget);
        gpu_bytes += initial_budget - budget;

        const int n_blocks = static_cast<int>(as_integer(metadata("qwen4exp.block_count"), "qwen4exp.block_count")) + draft_blocks;
        total_exp_layers = n_blocks;

        // Priority 1: all dense 2D weights, norms, biases, attention, recurrent, shared experts, output head, token_embd,
        // and the experts of the MTP block, which every round uses and which may differ in size from the rest.
        // Skip routed experts and the large PLE embedding table for later priority passes.
        std::vector<std::string> dense_names;
        std::vector<std::vector<std::string>> expert_by_layer(n_blocks);
        std::string ple_embd_name;

        const bool host_embd = []() {
            const char* v = std::getenv("TINTERO_QWEN4_HOST_EMBD");
            return v && v[0] != '\0' && std::strcmp(v, "0") != 0;
        }();
        for (auto& kv : tensors) {
            const std::string& name = kv.first;
            if (name == "per_layer_token_embd.weight") {
                ple_embd_name = name;
            } else if (host_embd && name == "token_embd.weight") {
                continue;
            } else if (is_routed_expert_tensor(name) && parse_block_index(name) < n_blocks - draft_blocks) {
                const int blk = parse_block_index(name);
                if (blk >= 0) {
                    expert_by_layer[blk].push_back(name);
                }
            } else {
                // Skip auxiliary MTP/vision tensors not needed by the text transformer
                if (name.rfind("v.", 0) == 0 || name.rfind("mm.", 0) == 0) continue;
                const int blk = parse_block_index(name);
                if (blk >= n_blocks) continue;
                dense_names.push_back(name);
            }
        }
        std::sort(dense_names.begin(), dense_names.end(), [&](const std::string& a, const std::string& b) {
            const Tensor& ta = get(a);
            const Tensor& tb = get(b);
            if (ta.file_idx != tb.file_idx) return ta.file_idx < tb.file_idx;
            return ta.file_offset < tb.file_offset;
        });
        for (const auto& name : dense_names) {
            try_upload_tensor(get_mut(name), budget);
        }

        // Priority 2: the routed experts, when all of them fit. Otherwise they stay in the file
        // mapping and the engine keeps the ones in use in a cache of `expert_cache_bytes`.
        size_t expert_bytes = 0;
        for (const auto& layer : expert_by_layer) {
            for (const auto& name : layer) expert_bytes += get(name).total_bytes;
        }
        size_t cache_limit = std::numeric_limits<size_t>::max();
        if (const char* mib = std::getenv("TINTERO_QWEN4_EXPERT_CACHE_MIB")) {
            cache_limit = static_cast<size_t>(std::strtod(mib, nullptr) * double(1 << 20));
        }
        gpu_exp_layers = 0;
        const size_t resident_budget = budget > resident_extra ? budget - resident_extra : 0;
        if (expert_bytes <= std::min(resident_budget, cache_limit)) {
            for (int blk = 0; blk < n_blocks; ++blk) {
                for (const auto& name : expert_by_layer[blk]) try_upload_tensor(get_mut(name), budget);
                if (!expert_by_layer[blk].empty()) ++gpu_exp_layers;
            }
        } else {
            expert_cache = std::min(budget, cache_limit);
            budget -= expert_cache;
        }

        // Priority 3: upload the PLE table only if plenty of headroom (> 8 GiB) remains.
        if (!ple_embd_name.empty()) {
            const size_t ple_bytes = get(ple_embd_name).total_bytes;
            if (!expert_cache && budget > ple_bytes + (size_t(8) << 30)) {
                try_upload_tensor(get_mut(ple_embd_name), budget);
            }
        }

        flush_uploads();
        warm_host_tensors();
        gpu_prepared = true;
        std::fprintf(stderr, "tintero: Qwen4 GPU weights loaded: %.2f GiB on GPU (%d/%d MoE expert layers GPU-resident, PLE on %s)\n",
                     double(gpu_bytes) / (1024.0 * 1024.0 * 1024.0),
                     gpu_exp_layers, total_exp_layers,
                     (!ple_embd_name.empty() && get(ple_embd_name).gpu_data != nullptr) ? "GPU" : "host-mmap");
    }

    const float* device_f32(const std::string& name) {
        auto it = f32_cache.find(name);
        if (it != f32_cache.end()) return static_cast<const float*>(it->second->data);
        const Tensor& t = get(name);
        const size_t elems = product(t.width, t.rows, name);
        Vec host(elems);
        unpack_rows(t, 0, t.rows, host);
        auto buf = std::make_unique<DeviceBuffer>();
        buf->reserve(elems * sizeof(float));
        check(cudaMemcpy(buf->data, host.data(), elems * sizeof(float), cudaMemcpyHostToDevice), "upload F32 tensor");
        const float* ptr = static_cast<const float*>(buf->data);
        gpu_bytes += elems * sizeof(float);
        f32_cache.emplace(name, std::move(buf));
        return ptr;
    }

    const uint8_t* on_device_legacy(const Tensor& t, const uint8_t* host, size_t bytes, bool dense) {
        if (t.gpu_data != nullptr) {
            return t.gpu_data + (host - t.data);
        }
        if (!initialized) {
            size_t free, total;
            check(cudaMemGetInfo(&free, &total), "query available GPU memory");
            cache_left = std::min<size_t>(free / 2, size_t(4) << 30);
            initialized = true;
        }
        const auto found = dense_buffers.find(t.info);
        if (found != dense_buffers.end()) return static_cast<const uint8_t*>(found->second->data);
        DeviceBuffer* dest = &staging;
        if (dense && bytes <= cache_left) {
            auto buffer = std::make_unique<DeviceBuffer>();
            buffer->reserve(bytes);
            check(cudaMemcpy(buffer->data, host, bytes, cudaMemcpyHostToDevice), "cache dense matrix");
            dest = buffer.get();
            dense_buffers.emplace(t.info, std::move(buffer));
            cache_left -= bytes;
        } else {
            dest->reserve(bytes);
            check(cudaMemcpy(dest->data, host, bytes, cudaMemcpyHostToDevice), "stage matrix");
        }
        return static_cast<const uint8_t*>(dest->data);
    }

    std::vector<std::unique_ptr<strata::GgufFile>> files;
    std::vector<std::string> file_paths;
    std::unordered_map<std::string, Tensor> tensors;
    Adapter startup_lora;
    std::map<uint64_t, Adapter> live_loras;
    const Adapter* active_lora = &startup_lora;
    std::vector<std::unique_ptr<DeviceBuffer>> gpu_buffers;
    std::unordered_map<std::string, std::unique_ptr<DeviceBuffer>> f32_cache;
    std::unordered_map<const strata::TensorInfo*, std::unique_ptr<DeviceBuffer>> dense_buffers;
    DeviceBuffer staging, input, output;
    bool initialized = false;
    bool gpu_prepared = false;
    size_t cache_left = 0;
    size_t gpu_bytes = 0;
    int gpu_exp_layers = 0;
    int total_exp_layers = 0;
};

Weights::Weights(const std::string& path, const std::string& draft_path, const std::vector<std::string>& lora_args)
    : impl_(std::make_unique<Impl>(path, draft_path, lora_args)) {}
Weights::~Weights() = default;

bool Weights::has(const std::string& name) const {
    return impl_->tensors.count(name) != 0 || impl_->files[0]->get(name) != nullptr;
}

std::vector<int64_t> Weights::dims(const std::string& name) const {
    const auto& shape = impl_->get(name).info->shape;
    return {shape.begin(), shape.end()};
}

int64_t Weights::integer(const std::string& key) const {
    return as_integer(impl_->metadata(key), key);
}

float Weights::number(const std::string& key) const {
    const auto& value = impl_->metadata(key);
    if (!value.is_num()) throw std::runtime_error("Qwen4: expected number for " + key);
    if (value.type == strata::MetaType::F32 || value.type == strata::MetaType::F64) return value.f;
    return static_cast<float>(as_integer(value, key));
}

std::vector<int64_t> Weights::integers(const std::string& key) const {
    const auto& meta = impl_->metadata(key);
    if (meta.type != strata::MetaType::ARRAY) throw std::runtime_error("Qwen4: expected array for " + key);
    strata::MetaValue full;
    const auto* array = &meta;
    if (meta.items.size() != meta.count) {
        impl_->files[0]->get_full(key, full);
        array = &full;
    }
    std::vector<int64_t> out;
    out.reserve(array->items.size());
    const bool bool_flags = array->elem == strata::MetaType::BOOL && key == "qwen4exp.attention.recurrent_layers";
    for (const auto& item : array->items) out.push_back(bool_flags ? int64_t(item.u != 0) : as_integer(item, key));
    return out;
}

bool Weights::has_dflash() const {
    return impl_->dflash_file != nullptr;
}

bool Weights::draft_has(const std::string& key) const {
    return impl_->dflash_file && impl_->dflash_file->get(key) != nullptr;
}

int64_t Weights::draft_integer(const std::string& key) const {
    return as_integer(impl_->draft_metadata(key), key);
}

float Weights::draft_number(const std::string& key) const {
    const auto& value = impl_->draft_metadata(key);
    if (!value.is_num()) throw std::runtime_error("Qwen4: expected number for " + key);
    if (value.type == strata::MetaType::F32 || value.type == strata::MetaType::F64) return value.f;
    return static_cast<float>(as_integer(value, key));
}

bool Weights::draft_bool(const std::string& key, bool fallback) const {
    if (!impl_->dflash_file) return fallback;
    const auto* value = impl_->dflash_file->get(key);
    if (!value) return fallback;
    if (value->type == strata::MetaType::BOOL) return value->u != 0;
    return as_integer(*value, key) != 0;
}

std::vector<int64_t> Weights::draft_integers(const std::string& key) const {
    const auto& meta = impl_->draft_metadata(key);
    if (meta.type != strata::MetaType::ARRAY) throw std::runtime_error("Qwen4: expected array for " + key);
    strata::MetaValue full;
    const auto* array = &meta;
    if (meta.items.size() != meta.count) {
        impl_->dflash_file->get_full(key, full);
        array = &full;
    }
    std::vector<int64_t> out;
    out.reserve(array->items.size());
    const bool is_bool = array->elem == strata::MetaType::BOOL;
    for (const auto& item : array->items) out.push_back(is_bool ? int64_t(item.u != 0) : as_integer(item, key));
    return out;
}

Vec Weights::row(const std::string& name, int64_t index) {
    const auto& t = impl_->get(name);
    if (index < 0 || uint64_t(index) >= t.rows) throw std::out_of_range("Qwen4: row outside " + name);
    Vec result(t.width);
    unpack_rows(t, index, 1, result);
    return result;
}

Vec Weights::tensor(const std::string& name) {
    const auto& t = impl_->get(name);
    const auto elements = product(t.width, t.rows, name);
    if (elements > 16 * 1024 * 1024) throw std::runtime_error("Qwen4: host tensor too large: " + name);
    Vec result(elements);
    unpack_rows(t, 0, t.rows, result);
    return result;
}

Vec Weights::mul(const std::string& name, const Vec& x, int expert) {
    const auto& t = impl_->get(name);
    const auto& shape = t.info->shape;
    if (x.size() != size_t(t.width)) throw std::runtime_error("Qwen4: input width mismatch for " + name);
    if ((expert == -1 && shape.size() > 2) ||
        (expert != -1 && (expert < 0 || shape.size() != 3 || uint64_t(expert) >= shape[2]))) {
        throw std::runtime_error("Qwen4: invalid expert selection for " + name);
    }
    const auto rows = shape.size() > 1 ? shape[1] : 1;
    if (rows > uint64_t(INT32_MAX)) throw std::runtime_error("Qwen4: too many output rows for " + name);
    const size_t bytes = rows * t.row_bytes;
    const auto* host = t.data + (expert < 0 ? 0 : size_t(expert) * bytes);
    const auto* device = impl_->on_device_legacy(t, host, bytes, expert == -1);
    Vec result(rows);
    impl_->input.reserve(x.size() * sizeof(float));
    impl_->output.reserve(rows * sizeof(float));
    auto* dx = static_cast<float*>(impl_->input.data);
    auto* dy = static_cast<float*>(impl_->output.data);
    check(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "copy matvec input");
    dispatch(t.info->type, [&](auto format) {
        matvec<decltype(format)::value><<<(rows + 3) / 4, dim3(32, 4)>>>(
            device, t.row_bytes, dx, dy, t.width, static_cast<int>(rows));
    });
    check(cudaGetLastError(), "launch matvec");
    check(cudaMemcpy(result.data(), dy, rows * sizeof(float), cudaMemcpyDeviceToHost), "read matvec output");
    if (const auto it = impl_->active_lora->host.projections.find(name); it != impl_->active_lora->host.projections.end()) {
        add_lora_reference(it->second, x, result, expert, [](uint32_t type, const uint8_t* row, const Vec& input) {
            float val = 0.0f;
            dispatch(type, [&](auto format) {
                for (size_t i = 0; i < input.size(); ++i)
                    val = std::fma(unpack<decltype(format)::value>(row, static_cast<int>(i)), input[i], val);
            });
            return val;
        });
    }
    return result;
}

void Weights::prepare_gpu(size_t reserve_bytes, size_t resident_extra) {
    impl_->prepare_gpu(reserve_bytes, resident_extra);
}

TensorView Weights::view(const std::string& name) const {
    const Tensor& t = impl_->get(name);
    TensorView tv;
    tv.host = t.data;
    tv.data = t.gpu_data ? t.gpu_data : t.data;
    tv.type = t.info->type;
    tv.width = t.width;
    tv.rows = t.shape1;
    tv.experts = t.shape2;
    tv.row_bytes = t.row_bytes;
    tv.expert_bytes = static_cast<size_t>(t.shape1) * t.row_bytes;
    tv.total_bytes = t.total_bytes;
    tv.file_idx = t.file_idx;
    tv.file_offset = t.file_offset;
    tv.on_gpu = (t.gpu_data != nullptr);
    if (const auto it = impl_->active_lora->device.find(name); it != impl_->active_lora->device.end()) tv.lora = &it->second;
    return tv;
}

const float* Weights::device_f32(const std::string& name) {
    return impl_->device_f32(name);
}

void Weights::load_lora(uint64_t generation, const std::string& spec) {
    if (!generation || impl_->live_loras.count(generation))
        throw std::invalid_argument("invalid or duplicate LoRA generation");
    Impl::Adapter adapter;
    adapter.host = impl_->read_lora({spec});
    if (impl_->gpu_prepared) {
        size_t free = 0, total = 0;
        check(cudaMemGetInfo(&free, &total), "query LoRA memory");
        Impl::upload_lora(adapter, free);
    }
    impl_->live_loras.emplace(generation, std::move(adapter));
}

void Weights::select_lora(uint64_t generation) {
    impl_->active_lora = generation ? &impl_->live_loras.at(generation) : &impl_->startup_lora;
}

size_t Weights::unload_lora(uint64_t generation) {
    const auto found = impl_->live_loras.find(generation);
    if (found == impl_->live_loras.end()) return 0;
    if (&found->second == impl_->active_lora) throw std::logic_error("cannot unload the active LoRA");
    size_t bytes = 0;
    for (const auto& buffer : found->second.buffers) bytes += buffer->size();
    impl_->live_loras.erase(found);
    return bytes;
}

std::pair<int, int> Weights::lora_ranks(uint64_t generation) const {
    const auto& host = impl_->live_loras.at(generation).host;
    return {host.dense_rank, host.expert_rank};
}

size_t Weights::gpu_bytes_used() const { return impl_->gpu_bytes; }
int Weights::dense_lora_rank() const { return impl_->active_lora->host.dense_rank; }
int Weights::expert_lora_rank() const { return impl_->active_lora->host.expert_rank; }
size_t Weights::expert_cache_bytes() const { return impl_->expert_cache; }
int Weights::gpu_expert_layers() const { return impl_->gpu_exp_layers; }
int Weights::total_expert_layers() const { return impl_->total_exp_layers; }
const std::vector<std::string>& Weights::shard_paths() const { return impl_->file_paths; }

} // namespace qwen4
