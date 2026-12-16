#pragma once

#include <cstddef>
#include <cstdint>

namespace qwen4 {

// Computes Q4_K MoE experts on CPU using AVX2 + FMA + AVX-VNNI.
// - M: number of tokens (1 <= M <= 8)
// - width: hidden dimension (must be multiple of 256, e.g. 2048)
// - ff_dim: expert intermediate dimension (must be multiple of 256, e.g. 512)
// - k_used: active experts per token (e.g. 8)
// - x_host: [M, width] float32 input hidden states
// - exp_ids: [M, k_used] int32 expert ids
// - exp_w: [M, k_used] float32 original router weights
// - expert_ptrs: [M * k_used] host pointers to [gate, up, down] Q4_K bytes,
//                or nullptr for slots handled on GPU or pruned.
// - out_host: [M, width] float32 accumulated output (caller zeros or passes accumulate=true)
void cpu_moe_q4k_forward(
    int M, int width, int ff_dim, int k_used,
    const float* x_host,
    const int* exp_ids,
    const float* exp_w,
    const uint8_t* const* expert_ptrs,
    float* out_host,
    bool accumulate = false);

// P21-C: Non-blocking dispatch on worker threads (keeps caller/core 0 free for NVMe O_DIRECT).
bool cpu_moe_q4k_forward_async(
    int M, int width, int ff_dim, int k_used,
    const float* x_host,
    const int* exp_ids,
    const float* exp_w,
    const uint8_t* const* expert_ptrs,
    float* out_host,
    bool accumulate = false);

// Waits for in-flight async MoE work (helping steal tail tiles if still running) and reduces to out_host.
void cpu_moe_q4k_wait();

// Q3_K variants (same interface, expert_ptrs point to contiguous [gate, up, down] Q3_K bytes).
void cpu_moe_q3k_forward(
    int M, int width, int ff_dim, int k_used,
    const float* x_host,
    const int* exp_ids,
    const float* exp_w,
    const uint8_t* const* expert_ptrs,
    float* out_host,
    bool accumulate = false);

bool cpu_moe_q3k_forward_async(
    int M, int width, int ff_dim, int k_used,
    const float* x_host,
    const int* exp_ids,
    const float* exp_w,
    const uint8_t* const* expert_ptrs,
    float* out_host,
    bool accumulate = false);

// Mixed-quant experts: gate/up share one type; down has its own type.
// Supported: QUANT_Q4_K, QUANT_Q3_K, QUANT_IQ3_S, QUANT_IQ4_XS.
void cpu_moe_mixed_forward(
    int M, int width, int ff_dim, int k_used,
    const float* x_host,
    const int* exp_ids,
    const float* exp_w,
    const uint8_t* const* expert_ptrs,
    float* out_host,
    uint32_t gate_up_type,
    uint32_t down_type,
    bool accumulate = false);

bool cpu_moe_mixed_forward_async(
    int M, int width, int ff_dim, int k_used,
    const float* x_host,
    const int* exp_ids,
    const float* exp_w,
    const uint8_t* const* expert_ptrs,
    float* out_host,
    uint32_t gate_up_type,
    uint32_t down_type,
    bool accumulate = false);

} // namespace qwen4
