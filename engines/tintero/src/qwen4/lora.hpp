#pragma once

#include "../ik2/gguf_reader.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <limits>
#include <memory>
#include <string_view>
#include <vector>

namespace qwen4 {

struct LoraSpec {
    std::string path;
    float scale = 1.0f;
};

inline LoraSpec parse_lora_spec(const std::string& arg) {
    if (arg.empty()) throw std::runtime_error("expected a LoRA file path");
    const size_t colon = arg.rfind(':');
    // Keep an existing literal filename, and leave the drive separator in C:relative and C:\absolute paths.
    if (colon == std::string::npos || colon == 1) return {arg};
    std::error_code ec;
    if (std::filesystem::exists(arg, ec)) return {arg};

    const std::string_view path(arg.data(), colon);
    const std::string_view suffix(arg.data() + colon + 1, arg.size() - colon - 1);
    auto number = suffix;
    if (number.starts_with('+') && !number.starts_with("+-")) number.remove_prefix(1);
    float scale = 0.0f;
    const auto parsed = std::from_chars(number.data(), number.data() + number.size(), scale);
    if (!number.empty() && parsed.ptr == number.data() + number.size()) {
        if (parsed.ec != std::errc{} || !std::isfinite(scale) || path.empty())
            throw std::runtime_error("expected a file path and finite LoRA scale in " + arg);
        return {std::string(path), scale};
    }
    const bool gguf_prefix = path.ends_with(".gguf") || path.ends_with(".GGUF");
    if (gguf_prefix && suffix.find_first_of("/\\") == std::string_view::npos)
        throw std::runtime_error("invalid LoRA scale in " + arg);
    return {arg};
}

struct LoraFactor {
    const uint8_t* data = nullptr;
    size_t bytes = 0;
    size_t row_bytes = 0;
    uint32_t type = 0;
};

struct LoraPair {
    LoraFactor a, b;
    int rank = 0;
    float scale = 0.0f;
};

template <class Dot>
void add_lora_reference(const std::vector<LoraPair>& stack, const std::vector<float>& input,
                        std::vector<float>& output, int expert, Dot dot) {
    const auto row = [expert](const LoraFactor& factor, size_t rows, size_t i) {
        return factor.data + (size_t(std::max(0, expert)) * rows + i) * factor.row_bytes;
    };
    for (const auto& pair : stack) {
        std::vector<float> low(pair.rank);
        for (size_t r = 0; r < low.size(); ++r)
            low[r] = dot(pair.a.type, row(pair.a, low.size(), r), input);
        for (size_t r = 0; r < output.size(); ++r)
            output[r] = std::fma(pair.scale, dot(pair.b.type, row(pair.b, output.size(), r), low), output[r]);
    }
}

struct LoraAdapters {
    std::vector<std::unique_ptr<strata::GgufFile>> files;
    std::map<std::string, std::vector<LoraPair>> projections;
    int dense_rank = 0;
    int expert_rank = 0;
};

inline int lora_target_dims(std::string_view name, int64_t blocks) {
    if (!name.starts_with("blk.")) return 0;
    name.remove_prefix(4);
    const auto dot = name.find('.');
    if (dot == std::string_view::npos) return 0;
    const auto layer = name.substr(0, dot);
    int index = -1;
    const auto parsed = std::from_chars(layer.data(), layer.data() + layer.size(), index);
    if (parsed.ec != std::errc{} || parsed.ptr != layer.data() + layer.size() || index < 0 || index >= blocks)
        return 0;
    const auto tensor = name.substr(dot + 1);
    for (const auto* target : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                               "attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight",
                               "ssm_out.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"}) {
        if (tensor == target) return 2;
    }
    for (const auto* target : {"ffn_gate_exps.weight", "ffn_up_exps.weight",
                               "ffn_gate_up_exps.weight", "ffn_down_exps.weight"}) {
        if (tensor == target) return 3;
    }
    return 0;
}

inline LoraFactor lora_factor(const strata::GgufFile& file, const strata::TensorInfo& t) {
    constexpr uint32_t f32 = 0, f16 = 1, bf16 = 30;
    if (t.type != f32 && t.type != f16 && t.type != bf16)
        throw std::runtime_error("expected F32, F16 or BF16 for " + t.name);
    const uint64_t available = file.file_size() - file.data_start();
    if (t.offset > available) throw std::runtime_error("truncated tensor " + t.name);
    uint64_t bytes = t.type == f32 ? 4 : 2;
    const uint64_t row_bytes = bytes * t.shape[0];
    for (const uint64_t dim : t.shape) {
        if (!dim || bytes > (available - t.offset) / dim) throw std::runtime_error("truncated tensor " + t.name);
        bytes *= dim;
    }
    return {file.tensor_data(t), size_t(bytes), size_t(row_bytes), t.type};
}

// base_shape resolves consumed target tensors from the model's shard index. Validate the entire stack
// before exposing any of it to the caller, including files with a zero startup scale.
template <class BaseShape>
LoraAdapters load_lora_adapters(const std::vector<std::string>& args, int64_t blocks, BaseShape base_shape) {
    using strata::MetaType;
    LoraAdapters adapters;
    for (const auto& arg : args) {
        try {
            const auto spec = parse_lora_spec(arg);
            auto file = std::make_unique<strata::GgufFile>(spec.path);
            const auto expect = [&](const char* key, const char* value) {
                const auto* meta = file->get(key);
                if (!meta || meta->type != MetaType::STRING || meta->s != value)
                    throw std::runtime_error(std::string("expected ") + key + " = " + value);
            };
            expect("general.type", "adapter");
            expect("general.architecture", "qwen4exp");
            expect("adapter.type", "lora");
            if (file->get("adapter.alora.invocation_tokens"))
                throw std::runtime_error("aLoRA invocation tokens are unsupported");
            const auto* alpha = file->get("adapter.lora.alpha");
            if (alpha && (alpha->type != MetaType::F32 || !std::isfinite(alpha->f)))
                throw std::runtime_error("expected a finite F32 adapter.lora.alpha");

            struct Factors { const strata::TensorInfo* a = nullptr; const strata::TensorInfo* b = nullptr; };
            std::map<std::string, Factors> factors;
            for (const auto& t : file->tensors()) {
                const auto name = std::string_view(t.name);
                if (!name.ends_with(".lora_a") && !name.ends_with(".lora_b"))
                    throw std::runtime_error("unexpected tensor " + t.name);
                auto& pair = factors[t.name.substr(0, name.size() - 7)];
                (name.back() == 'a' ? pair.a : pair.b) = &t;
            }
            if (factors.empty()) throw std::runtime_error("no LoRA pairs");

            std::vector<std::pair<uint64_t, uint64_t>> ranges;
            for (const auto& [name, pair] : factors) {
                const int dims = lora_target_dims(name, blocks);
                if (!dims) throw std::runtime_error("unsupported LoRA target " + name);
                const auto* base = base_shape(name);
                if (!base) throw std::runtime_error("missing base tensor " + name);
                if (!pair.a || !pair.b) throw std::runtime_error("missing LoRA factor for " + name);
                const auto& raw_a = pair.a->shape;
                const auto& raw_b = pair.b->shape;
                const auto valid_dim = [](uint64_t n) { return n > 0 && n <= uint64_t(std::numeric_limits<int>::max()); };
                // Rank-1 GGUF adapters (e.g. hierophant) omit trailing 1 on 2D lora_a vectors [in].
                uint64_t a0 = raw_a.size() >= 1 ? raw_a[0] : 0;
                uint64_t a1 = raw_a.size() >= 2 ? raw_a[1] : (dims == 2 && raw_a.size() == 1 ? 1 : 0);
                uint64_t b0 = raw_b.size() >= 1 ? raw_b[0] : 0;
                uint64_t b1 = raw_b.size() >= 2 ? raw_b[1] : (dims == 2 && raw_b.size() == 1 ? 1 : 0);
                const bool a_dim_ok = (dims == 2 && raw_a.size() == 1) || (raw_a.size() == size_t(dims));
                const bool b_dim_ok = (dims == 2 && raw_b.size() == 1) || (raw_b.size() == size_t(dims));
                if (base->size() != size_t(dims) || !a_dim_ok || !b_dim_ok ||
                    !std::all_of(base->begin(), base->end(), valid_dim) ||
                    a0 != (*base)[0] || b1 != (*base)[1] || !valid_dim(a1) || a1 != b0 ||
                    (dims == 3 && (raw_a[2] != (*base)[2] || raw_b[2] != (*base)[2])))
                    throw std::runtime_error("incompatible LoRA shape for " + name);
                const int rank = static_cast<int>(a1);
                const auto af = lora_factor(*file, *pair.a);
                const auto bf = lora_factor(*file, *pair.b);
                ranges.emplace_back(pair.a->offset, pair.a->offset + af.bytes);
                ranges.emplace_back(pair.b->offset, pair.b->offset + bf.bytes);
                // llama.cpp uses the user scale directly when alpha is absent or zero.
                const double scaled = alpha && alpha->f != 0.0 ? double(spec.scale) * alpha->f / rank : spec.scale;
                if (std::abs(scaled) > std::numeric_limits<float>::max())
                    throw std::runtime_error("effective LoRA scale overflows for " + name);
                const float scale = static_cast<float>(scaled);
                if (scale == 0.0f) continue;
                adapters.projections[name].push_back({af, bf, rank, scale});
                int& max_rank = dims == 3 ? adapters.expert_rank : adapters.dense_rank;
                max_rank = std::max(max_rank, rank);
            }
            std::sort(ranges.begin(), ranges.end());
            for (size_t i = 1; i < ranges.size(); ++i)
                if (ranges[i].first < ranges[i - 1].second) throw std::runtime_error("overlapping LoRA tensors");
            adapters.files.push_back(std::move(file));
        } catch (const std::exception& e) {
            throw std::runtime_error("--lora " + arg + ": " + e.what());
        }
    }
    return adapters;
}

} // namespace qwen4
