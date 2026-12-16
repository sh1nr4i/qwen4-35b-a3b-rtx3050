#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace qwen4 {

using Vec = std::vector<float>;
struct LoraPair;

// GGUF quant type IDs supported by native Qwen4 CUDA kernels.
enum Quant : uint32_t {
    QUANT_F32     = 0,
    QUANT_F16     = 1,
    QUANT_Q4_0    = 2,
    QUANT_Q5_0    = 6,
    QUANT_Q8_0    = 8,
    QUANT_Q2_K    = 10,
    QUANT_Q3_K    = 11,
    QUANT_Q4_K    = 12,
    QUANT_Q5_K    = 13,
    QUANT_Q6_K    = 14,
    QUANT_IQ3_XXS = 18,
    QUANT_IQ4_NL  = 20,
    QUANT_IQ3_S   = 21,
    QUANT_IQ4_XS  = 23,
    QUANT_BF16    = 30,
};

struct TensorView {
    const uint8_t* data = nullptr; // Device pointer if on_gpu == true, else host mmap pointer
    const uint8_t* host = nullptr; // Always valid host mmap pointer
    uint32_t type = 0;
    int width = 0;                 // shape[0] (columns / K)
    int rows = 0;                  // shape[1] (rows / N) or 1 for 1D
    int experts = 1;               // shape[2] (E) if 3D, else 1
    size_t row_bytes = 0;          // bytes per row
    size_t expert_bytes = 0;       // rows * row_bytes
    size_t total_bytes = 0;        // experts * expert_bytes
    int file_idx = -1;             // index into Weights::shard_paths()
    uint64_t file_offset = 0;      // absolute byte offset inside shard_paths()[file_idx]
    bool on_gpu = false;
    const std::vector<LoraPair>* lora = nullptr;
};

// GGUF dimensions are returned in file order. Dimension zero varies fastest.
class Weights {
public:
    // draft_path: the MTP head or DFlash2 drafter GGUF, or empty. An MTP head's block keeps its
    // name (blk.N after the main blocks) and its other tensors get the prefix "mtp.". A DFlash2
    // drafter's tensors all get the prefix "dflash.".
    explicit Weights(const std::string& path, const std::string& draft_path = "",
                     const std::vector<std::string>& lora_args = {});
    ~Weights();
    Weights(const Weights&) = delete;
    Weights& operator=(const Weights&) = delete;

    bool has(const std::string& name) const;
    std::vector<int64_t> dims(const std::string& name) const;
    int64_t integer(const std::string& key) const;
    float number(const std::string& key) const;
    std::vector<int64_t> integers(const std::string& key) const;

    bool has_dflash() const;
    bool draft_has(const std::string& key) const;
    int64_t draft_integer(const std::string& key) const;
    float draft_number(const std::string& key) const;
    bool draft_bool(const std::string& key, bool fallback = false) const;
    std::vector<int64_t> draft_integers(const std::string& key) const;

    // Host reference accessors (kept for CPU reference verification & metadata).
    Vec row(const std::string& name, int64_t index);
    Vec tensor(const std::string& name);
    Vec mul(const std::string& name, const Vec& x, int expert = -1);

    // GPU-resident engine accessors.
    // Uploads model weights to VRAM in priority order, leaving at least `reserve_bytes` free.
    // `resident_extra`: memory that must stay free beside fully resident routed experts (the elastic KV growth up to
    // the context limit); when it does not fit, the experts go to the VRAM expert cache, which can give memory back.
    void prepare_gpu(size_t reserve_bytes, size_t resident_extra = 0);
    // Returns descriptor for a tensor (data is a GPU pointer when on_gpu is true).
    TensorView view(const std::string& name) const;
    // Uploads a small tensor unpacked to FP32 on GPU (cached by name).
    const float* device_f32(const std::string& name);

    size_t gpu_bytes_used() const;
    void load_lora(uint64_t generation, const std::string& spec);
    void select_lora(uint64_t generation);
    size_t unload_lora(uint64_t generation);
    std::pair<int, int> lora_ranks(uint64_t generation) const;
    int dense_lora_rank() const;
    int expert_lora_rank() const;
    // Nonzero when the routed experts did not fit: the GPU memory left for a cache of them.
    size_t expert_cache_bytes() const;
    int gpu_expert_layers() const;
    int total_expert_layers() const;
    const std::vector<std::string>& shard_paths() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace qwen4
