#pragma once

#include "weights.hpp"
#include "vision.hpp"

#include <functional>
#include <memory>
#include <vector>

namespace qwen4 {

// Configure CUDA host sync scheduling (TINTERO_QWEN4_CUDA_SYNC=blocking|yield|spin) before first CUDA context creation.
void configure_cuda_sync_mode();

using CandidateRows = std::vector<std::vector<std::pair<float, int>>>;

struct DraftStep {
    static constexpr int kMaxCandidates = 16;
    int token = -1;
    int n_candidates = 0;
    int cand_ids[kMaxCandidates] = {};
    double cand_probs[kMaxCandidates] = {};
    double surv_prob = 1.0;
};

struct DraftBatch {
    std::vector<DraftStep> steps;
    bool probabilistic = false;
};

class GpuModel {
public:
    explicit GpuModel(Weights& weights, int max_context = 0, bool enable_mtp = true);
    ~GpuModel();
    GpuModel(const GpuModel&) = delete;
    GpuModel& operator=(const GpuModel&) = delete;

    struct DecodeRow {
        int slot;
        int token;
        Vec* logits;
        CandidateRows* candidates;
    };
    int configure_slots(int requested);
    void select_slot(int slot);
    void decode_batch(const std::vector<DecodeRow>& rows);
    static constexpr uint8_t kParkPromptEnd     = 1u << 0;
    static constexpr uint8_t kParkChunkBoundary = 1u << 1;
    static constexpr uint8_t kParkGenEnd        = 1u << 2;
    static constexpr uint8_t kParkAll           = kParkPromptEnd | kParkChunkBoundary | kParkGenEnd;

    size_t parked_prefix_bytes(uint8_t point_mask = kParkAll) const;
    std::vector<uint8_t> park_prefix(uint8_t point_mask = kParkAll, bool keep_live = false);
    void unpark_prefix(const std::vector<uint8_t>& data);
    void forget_prefix();
    uint64_t prefix_compat_signature() const;

    void reset();
    bool supports_ablate() const;
    // Set before preparing a prompt. A change invalidates both saved checkpoints.
    void set_ablate(bool enabled);
    // Checkpoints of a prompt / turn: after the prompt, at a chunk boundary before it,
    // and optionally after generated tokens for multi-turn conversation reuse.
    enum class PrefixPoint { PromptEnd, ChunkBoundary, GenEnd };
    size_t save_prefix(PrefixPoint point);
    int restore_prefix(PrefixPoint point);
    void invalidate_prefix_point(PrefixPoint point);
    struct PrefixSnapshot {
        std::vector<uint8_t> data;
        int position = 0;
        int boundary = 0;
    };
    size_t snapshot_bytes(int boundary);
    PrefixSnapshot snapshot_prefix(int boundary);
    void import_prefix(const PrefixSnapshot& snapshot);
    void load_lora(uint64_t generation, const std::string& spec);
    void select_lora(uint64_t generation);
    void unload_lora(uint64_t generation);
    bool supports_images() const;
    void set_image_prompt(VisionPrompt prompt);
    size_t release_vram_for_helper(size_t target_free_bytes);
    size_t reclaim_vram_after_helper();
    size_t trim_host_ram(size_t keep_bytes);
    size_t host_ram_resident_bytes() const;
    Vec step(int token, bool logits = true, CandidateRows* top20 = nullptr);
    Vec prefill_chunk(const int* tokens, int count, bool logits = true, int checkpoint_at = -1, CandidateRows* top20 = nullptr, bool skip_dflash = false, const std::function<void(int)>& on_progress = nullptr);
    Vec prefill(const std::vector<int>& tokens, bool logits = true);

    // Drafting with the MTP head or DFlash2 drafter, when the weights include one.
    // Each generated token goes through draft() / draft_multi() / draft_block() and then
    // verify() with the proposals appended. keep() says how many of the verified tokens stand.
    bool has_draft() const;
    bool has_dflash() const;
    int dflash_window_size() const;
    int draft_max_tokens() const;
    int draft_steps() const;
    int draft(int token);
    std::vector<int> draft_multi(int token, int count);
    DraftBatch draft_block(int token, int max_draft, double temperature = 0.0, const double* uniforms = nullptr);
    Vec verify(const int* tokens, int count, CandidateRows* top20 = nullptr);
    void keep(int kept);

    int max_context() const;
    int position() const;
    int prefill_chunk_size() const;
    int prefill_window_size(bool allow_dflash = false) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace qwen4
