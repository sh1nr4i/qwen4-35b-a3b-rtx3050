#include <iomanip>
#include "protocol.hpp"
#include "gpu_engine.hpp"
#include "model.hpp"
#include "../ik2/ik2_metal_dispatch.h"
#include "../ik2/ik2_sampler.hpp"
#include "../spec_metrics.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <coroutine>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#if defined(__linux__)
#include <malloc.h>
#endif
#include <iostream>
#include <list>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace qwen4 {
namespace {

using Clock = std::chrono::steady_clock;
using ik2::engine::PenaltyHistory;
using ik2::engine::SampleCfg;

bool env_flag(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] != '\0' && std::string_view(v) != "0";
}

bool env_flag_default_on(const char* name) {
    const char* v = std::getenv(name);
    return !v || v[0] == '\0' || std::string_view(v) != "0";
}

int parse_int(std::string_view text) {
    int value;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size())
        throw std::invalid_argument("invalid integer in Qwen4 request");
    return value;
}

int env_int(const char* name, int fallback, int maximum) {
    const char* value = std::getenv(name);
    if (!value || !*value) return fallback;
    const int parsed = parse_int(value);
    if (parsed < 0 || parsed > maximum || (fallback > 0 && parsed == 0))
        throw std::invalid_argument(std::string("invalid value for ") + name);
    return parsed;
}

uint64_t parse_generation(std::string_view text) {
    uint64_t value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size())
        throw std::invalid_argument("invalid LoRA generation");
    return value;
}

std::string decode_lora_spec(std::string_view hex) {
    if (hex.empty() || hex.size() % 2) throw std::invalid_argument("invalid LoRA path encoding");
    std::string spec;
    for (size_t i = 0; i < hex.size(); i += 2) {
        unsigned value = 0;
        const auto* end = hex.data() + i + 2;
        const auto parsed = std::from_chars(end - 2, end, value, 16);
        if (parsed.ec != std::errc{} || parsed.ptr != end || value < 32)
            throw std::invalid_argument("invalid LoRA path encoding");
        spec.push_back(static_cast<char>(value));
    }
    return spec;
}

std::vector<int> token_ids(std::string_view csv) {
    std::vector<int> tokens;
    for (;;) {
        const auto comma = csv.find(',');
        tokens.push_back(parse_int(csv.substr(0, comma)));
        if (comma == std::string_view::npos) return tokens;
        csv.remove_prefix(comma + 1);
    }
}

// A picture as a prefix checkpoint tells it apart: where its rows go and a hash of them.
struct ImageKey {
    int first, count;
    size_t hash;
    bool operator==(const ImageKey& o) const { return first == o.first && count == o.count && hash == o.hash; }
};

ImageKey image_key(const ImageRows& image) {
    const std::string_view bytes(reinterpret_cast<const char*>(image.values.data()), image.values.size() * sizeof(float));
    return {image.first, image.count, std::hash<std::string_view>{}(bytes)};
}

struct Request {
    bool ablate = false;
    uint64_t lora_generation = 0;
    std::string image_file;
    int limit = 0;
    std::vector<int> prompt, stops, ban_tokens, ban_first_tokens;
    SampleCfg sampling;
    int64_t seed = -1;
    int logprobs = -1;
    VisionPrompt vision;
    std::vector<ImageKey> images;
};

struct Generation {
    struct promise_type {
        GpuModel::DecodeRow row{-1, -1, nullptr, nullptr};
        std::exception_ptr failure;
        Generation get_return_object() {
            return Generation{std::coroutine_handle<promise_type>::from_promise(*this)};
        }
        std::suspend_always initial_suspend() noexcept { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        std::suspend_always yield_value(GpuModel::DecodeRow next) noexcept {
            row = next;
            return {};
        }
        void return_void() noexcept {}
        void unhandled_exception() noexcept { failure = std::current_exception(); }
    };
    using Handle = std::coroutine_handle<promise_type>;
    explicit Generation(Handle h) : task(h) {}
    Generation(Generation&& other) noexcept : task(std::exchange(other.task, {})) {}
    ~Generation() { if (task) task.destroy(); }

    void advance() {
        task.resume();
        if (task.promise().failure) std::rethrow_exception(task.promise().failure);
    }
    Handle task;
};

template<class... Args>
void write_line(const char* type, const std::string& rid, const char* format, Args... args) {
    std::printf("%s ", type);
    if (!rid.empty()) std::printf("%s ", rid.c_str());
    std::printf(format, args...);
    std::putchar('\n');
    std::fflush(stdout);
}

struct Session {
    Weights& weights;
    GpuModel* gpu_model;
    Model* cpu_model;
    int context;
    std::vector<int> eos;
    std::mt19937_64 rng{std::random_device{}()};
    std::mt19937_64 draft_rng{std::random_device{}()};

    // TINTERO_QWEN4_PREFIX=1: the tokens of the last text prompt read in full. The model keeps
    // its state at the end of that prompt and at `prefix.boundary`, the last chunk boundary
    // before the end (0 when the prompt is a single chunk). Empty when nothing can be restored.
    struct Prefix {
        std::vector<int> tokens;
        std::vector<int> gen_tokens;
        size_t boundary = 0;
        bool has_prompt_end = true;
        Vec logits;
        std::vector<std::array<int, 3>> positions;
        std::vector<std::array<int, 3>> gen_positions;
        std::vector<ImageKey> images;
        GpuModel::PrefixSnapshot snapshot;

        size_t bytes() const {
            return sizeof(Prefix) + tokens.capacity() * sizeof(int) + gen_tokens.capacity() * sizeof(int) +
                   logits.capacity() * sizeof(float) +
                   positions.capacity() * sizeof(positions[0]) +
                   gen_positions.capacity() * sizeof(gen_positions[0]) +
                   images.capacity() * sizeof(ImageKey) +
                   snapshot.data.capacity();
        }
    };
    Prefix prefix;
    bool live_lora = false;
    size_t lora_cache_budget = 0;
    struct Variant {
        uint64_t generation;
        bool ablate;
        bool operator==(const Variant&) const = default;
    };
    bool prefix_ablate = false;
    std::list<std::pair<Variant, Prefix>> saved_prefixes;
    std::optional<Variant> resident_prefix;
    uint64_t cpu_lora_generation = 0;

    // Multi-conversation host-RAM prefix archive for serial serve mode:
    // prevents short side requests (e.g. chat UI auto-title) from wiping a long conversation's KV+SSM cache,
    // and pins reusable system-prompt anchors so every New Chat gets an instant ~99% cache hit.
    struct ParkedPrefix {
        Prefix prefix;
        std::shared_ptr<const std::vector<uint8_t>> parked;
        bool ablate = false;
        uint64_t used = 0;
        bool is_anchor = false;
        size_t bytes() const { return prefix.bytes() + (parked ? parked->capacity() : 0); }
    };
    std::vector<ParkedPrefix> parked_prefixes;
    size_t prefix_park_budget = size_t(2048) << 20;
    uint64_t prefix_park_clock = 0;
    std::string anchor_disk_dir;
    uint64_t anchor_disk_sig = 0;
    size_t anchor_disk_max = 6;
    static constexpr size_t kMaxParkedPrefixes = 8;
    static constexpr size_t kMaxAnchorPrefixes = 5;
    static constexpr size_t kMinParkTokens = 512;
    static constexpr size_t kMinAnchorTokens = 128;
    static constexpr size_t kMaxAnchorTokens = 32768;

    struct DiskAnchorHeader {
        uint64_t magic = 0x5134414E43483031ULL; // "Q4ANCH01"
        uint32_t version = 1;
        uint32_t ablate = 0;
        uint64_t engine_sig = 0;
        uint64_t tokens_hash = 0;
        uint64_t n_tokens = 0;
        uint64_t parked_bytes = 0;
    };

    static uint64_t hash_tokens_fnv1a(const int* toks, size_t n) {
        uint64_t h = 14695981039346656037ULL;
        for (size_t i = 0; i < n; ++i) {
            h ^= uint64_t(uint32_t(toks[i]));
            h *= 1099511628211ULL;
        }
        return h;
    }

    std::string disk_anchor_path(uint64_t tok_hash, bool ablate) const {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "anchor_%016llx_%016llx_%d.bin",
                      static_cast<unsigned long long>(anchor_disk_sig),
                      static_cast<unsigned long long>(tok_hash),
                      ablate ? 1 : 0);
        return (std::filesystem::path(anchor_disk_dir) / buf).string();
    }

    void evict_for_anchor(size_t total_need) {
        // When persistent disk anchors are enabled, keep at most 1 hot anchor in RAM (other efforts
        // live on NVMe SSD at 0 MiB RAM and reload in ~80 ms) so multiple effort modes don't pin ~800 MiB RAM.
        const size_t max_ram_anchors = (!anchor_disk_dir.empty() && anchor_disk_max > 0) ? 1 : kMaxAnchorPrefixes;
        auto count_anchors = [&]() {
            size_t c = 0;
            for (const auto& e : parked_prefixes) if (e.is_anchor) ++c;
            return c;
        };
        while (count_anchors() >= max_ram_anchors) {
            auto oldest = parked_prefixes.end();
            for (auto it = parked_prefixes.begin(); it != parked_prefixes.end(); ++it) {
                if (it->is_anchor && (oldest == parked_prefixes.end() || it->used < oldest->used)) oldest = it;
            }
            if (oldest == parked_prefixes.end()) break;
            parked_prefixes.erase(oldest);
        }
        while (!parked_prefixes.empty() &&
               (parked_prefixes.size() >= kMaxParkedPrefixes ||
                parked_prefixes_bytes() + total_need > prefix_park_budget)) {
            auto victim = parked_prefixes.end();
            for (auto it = parked_prefixes.begin(); it != parked_prefixes.end(); ++it) {
                if (it->is_anchor) continue;
                const size_t lt = std::max(it->prefix.tokens.size(), it->prefix.gen_tokens.size());
                if (lt > 32768) continue;
                if (victim == parked_prefixes.end() || it->used < victim->used) victim = it;
            }
            if (victim == parked_prefixes.end()) break;
            parked_prefixes.erase(victim);
        }
    }

    void persist_disk_anchor(const std::vector<int>& tokens, const std::vector<uint8_t>& data, bool ablate) const {
        if (anchor_disk_dir.empty() || !anchor_disk_sig || anchor_disk_max == 0 || tokens.empty() || data.empty()) return;
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::create_directories(anchor_disk_dir, ec);
        if (ec) return;
        const uint64_t tok_hash = hash_tokens_fnv1a(tokens.data(), tokens.size());
        const fs::path final_path = disk_anchor_path(tok_hash, ablate);
        const fs::path tmp_path = final_path.string() + ".tmp";
        DiskAnchorHeader hdr;
        hdr.ablate = ablate ? 1u : 0u;
        hdr.engine_sig = anchor_disk_sig;
        hdr.tokens_hash = tok_hash;
        hdr.n_tokens = tokens.size();
        hdr.parked_bytes = data.size();
        std::vector<int32_t> tok32(tokens.size());
        for (size_t i = 0; i < tokens.size(); ++i) tok32[i] = static_cast<int32_t>(tokens[i]);
        {
            std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
            if (!out) return;
            out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            out.write(reinterpret_cast<const char*>(tok32.data()), static_cast<std::streamsize>(tok32.size() * sizeof(int32_t)));
            out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
            if (!out.good()) {
                out.close();
                fs::remove(tmp_path, ec);
                return;
            }
        }
        fs::rename(tmp_path, final_path, ec);
        if (ec) {
            fs::remove(tmp_path, ec);
            return;
        }
        // Prune oldest anchor files beyond anchor_disk_max.
        std::vector<std::pair<fs::file_time_type, fs::path>> files;
        for (const auto& entry : fs::directory_iterator(anchor_disk_dir, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            const auto name = entry.path().filename().string();
            if (name.starts_with("anchor_") && name.ends_with(".bin")) {
                files.push_back({entry.last_write_time(ec), entry.path()});
            }
        }
        if (files.size() > anchor_disk_max) {
            std::sort(files.begin(), files.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            for (size_t i = 0; i + anchor_disk_max < files.size(); ++i) {
                fs::remove(files[i].second, ec);
            }
        }
    }

    bool load_disk_anchor(const std::vector<int>& prompt, size_t sys_end, bool ablate) {
        if (anchor_disk_dir.empty() || !anchor_disk_sig || anchor_disk_max == 0 ||
            sys_end < kMinAnchorTokens || sys_end > kMaxAnchorTokens || sys_end >= prompt.size()) return false;
        if (has_matching_anchor(prompt, sys_end, ablate)) return false;
        namespace fs = std::filesystem;
        const uint64_t tok_hash = hash_tokens_fnv1a(prompt.data(), sys_end);
        const fs::path fpath = disk_anchor_path(tok_hash, ablate);
        std::error_code ec;
        if (!fs::is_regular_file(fpath, ec)) return false;
        const auto fsize = fs::file_size(fpath, ec);
        if (ec || fsize <= sizeof(DiskAnchorHeader)) return false;
        const auto t0 = Clock::now();
        std::ifstream in(fpath, std::ios::binary);
        if (!in) return false;
        DiskAnchorHeader hdr{};
        if (!in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) return false;
        if (hdr.magic != 0x5134414E43483031ULL || hdr.version != 1 ||
            hdr.ablate != (ablate ? 1u : 0u) || hdr.engine_sig != anchor_disk_sig ||
            hdr.tokens_hash != tok_hash || hdr.n_tokens != sys_end || hdr.parked_bytes == 0) {
            return false;
        }
        const uint64_t expected_size = sizeof(DiskAnchorHeader) + hdr.n_tokens * sizeof(int32_t) + hdr.parked_bytes;
        if (fsize != expected_size) return false;
        const size_t meta_bytes = sizeof(Prefix) + sys_end * sizeof(int);
        const size_t total_need = static_cast<size_t>(hdr.parked_bytes) + meta_bytes;
        if (prefix_park_budget == 0 || total_need > prefix_park_budget / 2) return false;
        std::vector<int32_t> tok32(sys_end);
        if (!in.read(reinterpret_cast<char*>(tok32.data()), static_cast<std::streamsize>(tok32.size() * sizeof(int32_t)))) return false;
        for (size_t i = 0; i < sys_end; ++i) {
            if (tok32[i] != prompt[i]) return false;
        }
        auto data = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(hdr.parked_bytes));
        if (!in.read(reinterpret_cast<char*>(data->data()), static_cast<std::streamsize>(hdr.parked_bytes))) return false;
        evict_for_anchor(total_need);
        if (parked_prefixes.size() >= kMaxParkedPrefixes || parked_prefixes_bytes() + total_need > prefix_park_budget) {
            return false;
        }
        Prefix ap;
        ap.tokens.assign(prompt.begin(), prompt.begin() + sys_end);
        ap.has_prompt_end = true;
        ap.boundary = 0;
        const size_t parked_b = data->size();
        parked_prefixes.push_back({std::move(ap), std::move(data), ablate, ++prefix_park_clock, true});
        fs::last_write_time(fpath, fs::file_time_type::clock::now(), ec);
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        std::fprintf(stderr, "qwen4 prefix: loaded disk anchor %zu tokens (%.1f MiB in %.0f ms, %zu slots)\n",
                     sys_end, double(parked_b) / double(size_t(1) << 20), ms, parked_prefixes.size());
        return true;
    }

    static size_t find_system_prompt_end(const std::vector<int>& prompt) {
        // Qwen4 chat template marks the start of the first user turn with `<|im_start|>user\n` = {248045, 846, 198}.
        if (prompt.size() <= kMinAnchorTokens + 3) return 0;
        const size_t limit = std::min(prompt.size() - 3, kMaxAnchorTokens);
        for (size_t i = kMinAnchorTokens; i <= limit; ++i) {
            if (prompt[i] == 248045 && prompt[i + 1] == 846 && prompt[i + 2] == 198) {
                return i;
            }
        }
        return 0;
    }

    bool has_matching_anchor(const std::vector<int>& prompt, size_t sys_end, bool ablate) const {
        for (const auto& entry : parked_prefixes) {
            if (entry.is_anchor && entry.ablate == ablate && entry.prefix.tokens.size() == sys_end &&
                std::equal(entry.prefix.tokens.begin(), entry.prefix.tokens.end(), prompt.begin())) {
                return true;
            }
        }
        return false;
    }

    size_t parked_prefixes_bytes() const {
        size_t bytes = 0;
        for (const auto& entry : parked_prefixes) bytes += entry.bytes();
        return bytes;
    }

    size_t shared_prefix_for(const Prefix& p, const VisionPrompt& plan, const std::vector<ImageKey>& images,
                             const std::vector<int>& prompt) const {
        size_t shared = static_cast<size_t>(
            std::mismatch(p.tokens.begin(), p.tokens.end(), prompt.begin(), prompt.end()).first - p.tokens.begin());
        auto coordinates = [](const std::vector<std::array<int, 3>>& positions, size_t i) {
            const int at = static_cast<int>(i);
            return positions.empty() ? std::array<int, 3>{at, at, at} : positions[i];
        };
        for (size_t i = 0; i < shared; ++i) {
            if (coordinates(p.positions, i) != coordinates(plan.positions, i)) {
                shared = i;
                break;
            }
        }
        for (size_t k = 0; k < std::max(p.images.size(), images.size()); ++k) {
            const ImageKey* a = k < p.images.size() ? &p.images[k] : nullptr;
            const ImageKey* b = k < images.size() ? &images[k] : nullptr;
            const size_t first = std::min(a ? size_t(a->first) : shared, b ? size_t(b->first) : shared);
            if (first >= shared) break;
            if (!a || !b || !(*a == *b)) {
                shared = first;
                break;
            }
        }
        return shared;
    }

    size_t shared_gen_for(const Prefix& p, const VisionPrompt& plan, const std::vector<ImageKey>& images,
                          const std::vector<int>& prompt) const {
        if (p.gen_tokens.empty()) return 0;
        size_t shared = static_cast<size_t>(
            std::mismatch(p.gen_tokens.begin(), p.gen_tokens.end(), prompt.begin(), prompt.end()).first -
            p.gen_tokens.begin());
        auto coordinates = [](const std::vector<std::array<int, 3>>& positions, size_t i) {
            const int at = static_cast<int>(i);
            return positions.empty() ? std::array<int, 3>{at, at, at} : positions[i];
        };
        for (size_t i = 0; i < shared; ++i) {
            if (coordinates(p.gen_positions, i) != coordinates(plan.positions, i)) {
                shared = i;
                break;
            }
        }
        for (size_t k = 0; k < std::max(p.images.size(), images.size()); ++k) {
            const ImageKey* a = k < p.images.size() ? &p.images[k] : nullptr;
            const ImageKey* b = k < images.size() ? &images[k] : nullptr;
            const size_t first = std::min(a ? size_t(a->first) : shared, b ? size_t(b->first) : shared);
            if (first >= shared) break;
            if (!a || !b || !(*a == *b)) {
                shared = first;
                break;
            }
        }
        return shared;
    }

    size_t reusable_prefix_len(const Prefix& p, bool p_ablate, const Request& req, bool allow_boundary) const {
        if ((p.tokens.empty() && p.gen_tokens.empty()) || p_ablate != req.ablate) return 0;
        const size_t total = req.prompt.size();
        const size_t shared = p.tokens.empty() ? 0 : shared_prefix_for(p, req.vision, req.images, req.prompt);
        if (p.has_prompt_end && !p.logits.empty() && shared == total && p.tokens.size() == total) return total;
        if (!p.gen_tokens.empty()) {
            const size_t sg = shared_gen_for(p, req.vision, req.images, req.prompt);
            if (sg && sg == p.gen_tokens.size() && total > sg) return sg;
        }
        if (p.has_prompt_end && shared && shared == p.tokens.size() && total > shared) return shared;
        if (allow_boundary && p.boundary && shared >= p.boundary && total > p.boundary) return p.boundary;
        return 0;
    }

    void park_live_prefix_if_worthy(bool keep_live = false) {
        const size_t cur_toks = std::max(prefix.tokens.size(), prefix.gen_tokens.size());
        if (!gpu_model || prefix_park_budget == 0 || cur_toks < kMinParkTokens) return;
        // Tiered packing: prefer all checkpoints (PromptEnd + ChunkBoundary + GenEnd);
        // if tight on budget for 100K-250K contexts, drop ChunkBoundary (-64 MiB), then drop PromptEnd (-128 MiB).
        uint8_t masks[4] = {};
        int n_masks = 0;
        const uint8_t base_mask = (prefix.has_prompt_end ? GpuModel::kParkPromptEnd : 0) |
                                  (!prefix.gen_tokens.empty() ? GpuModel::kParkGenEnd : 0);
        if (prefix.boundary > 0) masks[n_masks++] = base_mask | GpuModel::kParkChunkBoundary;
        if (base_mask) masks[n_masks++] = base_mask;
        if (!prefix.gen_tokens.empty() && prefix.has_prompt_end) masks[n_masks++] = GpuModel::kParkGenEnd;
        if (prefix.has_prompt_end && !prefix.gen_tokens.empty()) masks[n_masks++] = GpuModel::kParkPromptEnd;

        uint8_t chosen_mask = 0;
        size_t kv_bytes = 0;
        size_t min_bytes = SIZE_MAX;
        for (int mi = 0; mi < n_masks; ++mi) {
            const size_t b = gpu_model->parked_prefix_bytes(masks[mi]);
            if (!b) continue;
            if (b < min_bytes) min_bytes = b;
            if (b + prefix.bytes() <= prefix_park_budget) {
                chosen_mask = masks[mi];
                kv_bytes = b;
                break;
            }
        }
        if (!chosen_mask || !kv_bytes) {
            if (min_bytes != SIZE_MAX) {
                std::fprintf(stderr, "qwen4 prefix: skipped parking %zu tokens (need %.1f MiB > budget %.1f MiB)\n",
                             cur_toks, double(min_bytes + prefix.bytes()) / double(size_t(1) << 20),
                             double(prefix_park_budget) / double(size_t(1) << 20));
            }
            return;
        }
        const size_t total_need = kv_bytes + prefix.bytes();
        // Evict short non-anchor prefixes first, then LRU non-anchors; protect pinned system-prompt anchors
        // unless no non-anchor entries remain and a huge active conversation (>=8192 tok) needs the RAM.
        while (!parked_prefixes.empty() &&
               (parked_prefixes.size() >= kMaxParkedPrefixes ||
                parked_prefixes_bytes() + total_need > prefix_park_budget)) {
            auto victim = parked_prefixes.end();
            for (auto it = parked_prefixes.begin(); it != parked_prefixes.end(); ++it) {
                if (it->is_anchor) continue;
                if (victim == parked_prefixes.end()) { victim = it; continue; }
                const size_t la = std::max(it->prefix.tokens.size(), it->prefix.gen_tokens.size());
                const size_t lb = std::max(victim->prefix.tokens.size(), victim->prefix.gen_tokens.size());
                const bool short_a = la < 2048;
                const bool short_b = lb < 2048;
                if (short_a != short_b ? short_a : (it->used < victim->used)) victim = it;
            }
            if (victim == parked_prefixes.end()) {
                if (cur_toks < 8192) return;
                victim = std::min_element(parked_prefixes.begin(), parked_prefixes.end(),
                    [](const ParkedPrefix& a, const ParkedPrefix& b) { return a.used < b.used; });
            }
            const size_t victim_toks = std::max(victim->prefix.tokens.size(), victim->prefix.gen_tokens.size());
            if (!victim->is_anchor && cur_toks < 2048 && victim_toks > cur_toks) return;
            parked_prefixes.erase(victim);
        }
        auto data = gpu_model->park_prefix(chosen_mask, keep_live);
        if (data.empty()) return;
        Prefix moved = keep_live ? prefix : std::move(prefix);
        if (!(chosen_mask & GpuModel::kParkChunkBoundary)) moved.boundary = 0;
        if (!(chosen_mask & GpuModel::kParkPromptEnd)) {
            moved.has_prompt_end = false;
            moved.logits.clear();
        }
        if (!(chosen_mask & GpuModel::kParkGenEnd)) {
            moved.gen_tokens.clear();
            moved.gen_positions.clear();
        }
        const size_t parked_mib_b = data.size();
        const size_t n_toks = std::max(moved.tokens.size(), moved.gen_tokens.size());
        parked_prefixes.push_back({std::move(moved),
                                   std::make_shared<const std::vector<uint8_t>>(std::move(data)),
                                   prefix_ablate, ++prefix_park_clock, false});
        if (!keep_live) prefix = {};
        std::fprintf(stderr, "qwen4 prefix: parked %zu tokens (%.1f MiB, mask=0x%x, boundary=%zu, %zu slots)\n",
                     n_toks, double(parked_mib_b) / double(size_t(1) << 20), unsigned(chosen_mask),
                     parked_prefixes.back().prefix.boundary, parked_prefixes.size());
    }

    void save_system_anchor(const std::vector<int>& prompt, size_t anchor_end, bool ablate) {
        if (!gpu_model || prefix_park_budget == 0 || anchor_end < kMinAnchorTokens || anchor_end > kMaxAnchorTokens) return;
        if (has_matching_anchor(prompt, anchor_end, ablate)) return;
        gpu_model->save_prefix(GpuModel::PrefixPoint::PromptEnd);
        const size_t kv_bytes = gpu_model->parked_prefix_bytes(GpuModel::kParkPromptEnd);
        const size_t meta_bytes = sizeof(Prefix) + anchor_end * sizeof(int);
        const size_t total_need = kv_bytes + meta_bytes;
        if (!kv_bytes || total_need > prefix_park_budget / 2) return;
        evict_for_anchor(total_need);
        if (parked_prefixes.size() >= kMaxParkedPrefixes || parked_prefixes_bytes() + total_need > prefix_park_budget) {
            return;
        }
        auto data = gpu_model->park_prefix(GpuModel::kParkPromptEnd, /*keep_live=*/true);
        if (data.empty()) return;
        Prefix ap;
        ap.tokens.assign(prompt.begin(), prompt.begin() + anchor_end);
        ap.has_prompt_end = true;
        ap.boundary = 0;
        const size_t parked_b = data.size();
        persist_disk_anchor(ap.tokens, data, ablate);
        parked_prefixes.push_back({std::move(ap),
                                   std::make_shared<const std::vector<uint8_t>>(std::move(data)),
                                   ablate, ++prefix_park_clock, true});
        std::fprintf(stderr, "qwen4 prefix: saved system anchor %zu tokens (%.1f MiB, %zu slots)\n",
                     anchor_end, double(parked_b) / double(size_t(1) << 20), parked_prefixes.size());
    }

    size_t saved_prefix_bytes() const {
        size_t bytes = 0;
        for (const auto& entry : saved_prefixes) bytes += entry.second.bytes();
        return bytes;
    }

    void select_lora(uint64_t generation) {
        if (gpu_model) gpu_model->select_lora(generation);
        else {
            weights.select_lora(generation);
            cpu_lora_generation = generation;
        }
    }

    void lora_control(const std::string& line) {
        try {
            if (!live_lora) throw std::invalid_argument("live LoRA is disabled");
            std::istringstream input(line);
            std::string command, id, encoded, extra;
            input >> command >> id;
            const auto generation = parse_generation(id);
            if (!generation) throw std::invalid_argument("LoRA generation 0 is reserved");
            if (command == "LORA_LOAD") {
                if (!(input >> encoded) || (input >> extra)) throw std::invalid_argument("expected an encoded LoRA path");
                const auto spec = decode_lora_spec(encoded);
                if (gpu_model) gpu_model->load_lora(generation, spec);
                else weights.load_lora(generation, spec);
            } else {
                if (input >> extra) throw std::invalid_argument("unexpected LoRA unload argument");
                if (gpu_model) gpu_model->unload_lora(generation);
                else {
                    if (cpu_lora_generation == generation) select_lora(0);
                    weights.unload_lora(generation);
                }
                if (resident_prefix && resident_prefix->generation == generation) resident_prefix.reset();
                saved_prefixes.remove_if([&](const auto& entry) { return entry.first.generation == generation; });
            }
            std::printf("LORA_OK %zu\n", saved_prefix_bytes());
        } catch (const std::exception& e) {
            std::string message(e.what());
            std::replace(message.begin(), message.end(), '\n', ' ');
            std::replace(message.begin(), message.end(), '\r', ' ');
            std::printf("LORA_ERR %s\n", message.c_str());
        }
        std::fflush(stdout);
    }

    // How many leading tokens of `prompt`, read with `plan`, give the model the same state as
    // the saved prompt, after the caller has checked its projection mode. Image pads are
    // one token ID for every picture, and a grid's shape moves the coordinates of the text
    // after it, so both are compared up to the first difference.
    size_t shared_prefix(const VisionPrompt& plan, const std::vector<ImageKey>& images,
                         const std::vector<int>& prompt) const {
        return shared_prefix_for(prefix, plan, images, prompt);
    }

    bool image_input_enabled() const { return gpu_model && gpu_model->supports_images(); }

    void ready(int active = 1, int cached = 1, int park_mib = 0, bool multi = false) const {
        const int is_dflash = (gpu_model && gpu_model->has_dflash()) ? 1 : 0;
        const int is_mtp = (gpu_model && gpu_model->has_draft() && !is_dflash) ? 1 : 0;
        const int has_ablate = gpu_model && gpu_model->supports_ablate();
        std::printf("INFO engine=qwen4-native engine_kind=qwen4 model=Qwen4 gpus=1 cache_slots=%d active_slots=%d slot_park_mib=%d image_input=%s dflash=%d mtp=%d ablate=%d ablate_per_request=%d live_lora=%d logprobs=20 ctx=%d\n",
                    cached, active, park_mib, image_input_enabled() ? "sve1" : "off", is_dflash, is_mtp, has_ablate, has_ablate, int(live_lora), context);
        std::printf("READY %d stop", context);
        if (multi) std::printf(" multi=%d", active);
        std::putchar('\n');
        std::fflush(stdout);
    }

    void reset_model() {
        if (gpu_model) gpu_model->reset();
        else cpu_model->reset();
    }

    Vec step_model(int token, bool need_logits, CandidateRows* compact = nullptr) {
        if (gpu_model) return gpu_model->step(token, need_logits, compact);
        return cpu_model->step(token, need_logits);
    }

    void prepare(Request& req) const {
        if (req.prompt.empty() || req.limit < 0 ||
            req.prompt.size() + static_cast<size_t>(req.limit) > static_cast<size_t>(context))
            throw std::invalid_argument("invalid prompt or generation length for this context");
        const auto vocab = weights.dims("token_embd.weight").at(1);
        for (int id : req.prompt) {
            if (id < 0 || id >= vocab) throw std::invalid_argument("prompt token outside Qwen4 vocabulary");
        }
        if (req.ablate && (!gpu_model || !gpu_model->supports_ablate()))
            throw std::invalid_argument("Qwen4 ablate: no block direction loaded");
        if (!req.image_file.empty()) {
            if (!image_input_enabled())
                throw std::invalid_argument("Qwen4 images require native 35B-A3B CUDA without MTP");
            std::ifstream in(req.image_file, std::ios::binary);
            if (!in) throw std::invalid_argument("cannot open image embeddings");
            req.vision = read_images(in, req.prompt, req.limit, static_cast<int>(weights.dims("token_embd.weight")[0]));
            for (const ImageRows& image : req.vision.images) req.images.push_back(image_key(image));
        }
    }

    Generation generate(Request req, const std::atomic_bool& stop, bool stream, std::string rid = {}, int slot = -1) {
        const auto vocab = weights.dims("token_embd.weight").at(1);
        const auto start = Clock::now();
        const size_t total = req.prompt.size();
        const size_t chunk_sz = gpu_model ? static_cast<size_t>(gpu_model->prefill_chunk_size()) : 1;
        const bool archive = live_lora && lora_cache_budget > 0;
        const bool cache = stream && gpu_model && (live_lora ? archive : env_flag("TINTERO_QWEN4_PREFIX"));
        auto& plan = req.vision;
        auto& images = req.images;
        if (gpu_model) gpu_model->set_ablate(req.ablate);
        if (live_lora) select_lora(req.lora_generation);
        const Variant variant{req.lora_generation, req.ablate};
        if (cache && archive) {
            const auto found = std::find_if(saved_prefixes.begin(), saved_prefixes.end(),
                                             [&](const auto& entry) { return entry.first == variant; });
            if (found != saved_prefixes.end()) {
                prefix = std::move(found->second);
                saved_prefixes.erase(found);
            }
        } else if (cache && !archive && rid.empty() && prefix_park_budget > 0) {
            // Check whether a parked conversation or pinned system-prompt anchor matches strictly deeper
            // than the currently resident prefix.
            const size_t live_match = reusable_prefix_len(prefix, prefix_ablate, req, true);
            auto best_it = parked_prefixes.end();
            size_t best_match = live_match;
            for (auto it = parked_prefixes.begin(); it != parked_prefixes.end(); ++it) {
                const size_t m = reusable_prefix_len(it->prefix, it->ablate, req, true);
                if (m > best_match) {
                    best_match = m;
                    best_it = it;
                }
            }
            // If no RAM cache beats the prompt's system-prompt prefix, try loading a persisted disk anchor
            // (instant ~0.1s NVMe reload after server restart or idle auto-unload).
            const size_t disk_sys_end = find_system_prompt_end(req.prompt);
            const bool disk_imgs_ok = std::all_of(req.images.begin(), req.images.end(),
                [&](const ImageKey& ik) { return size_t(ik.first) >= disk_sys_end; });
            if (disk_sys_end > best_match && disk_imgs_ok && load_disk_anchor(req.prompt, disk_sys_end, req.ablate)) {
                // Re-scan parked_prefixes since load_disk_anchor may have reallocated the vector.
                best_it = parked_prefixes.end();
                best_match = live_match;
                for (auto it = parked_prefixes.begin(); it != parked_prefixes.end(); ++it) {
                    const size_t m = reusable_prefix_len(it->prefix, it->ablate, req, true);
                    if (m > best_match) {
                        best_match = m;
                        best_it = it;
                    }
                }
            }
            if (best_it != parked_prefixes.end()) {
                const bool was_anchor = best_it->is_anchor;
                auto restored_parked = best_it->parked;
                Prefix restored_prefix = was_anchor ? best_it->prefix : std::move(best_it->prefix);
                const bool restored_ablate = best_it->ablate;
                if (was_anchor) {
                    best_it->used = ++prefix_park_clock;
                } else {
                    parked_prefixes.erase(best_it);
                }
                park_live_prefix_if_worthy(/*keep_live=*/false);
                const size_t bytes_restored = restored_parked ? restored_parked->size() : 0;
                if (restored_parked && !restored_parked->empty()) {
                    gpu_model->unpark_prefix(*restored_parked);
                    prefix = std::move(restored_prefix);
                    prefix_ablate = restored_ablate;
                    std::fprintf(stderr, "qwen4 prefix: restored %s %zu tokens (%.1f MiB, %zu slots)\n",
                                 was_anchor ? "anchor" : "parked",
                                 best_match, double(bytes_restored) / double(size_t(1) << 20), parked_prefixes.size());
                }
            } else {
                const size_t live_toks = std::max(prefix.tokens.size(), prefix.gen_tokens.size());
                if (live_toks >= kMinParkTokens) {
                    if (live_match == 0) {
                        // Save the current long conversation before an unrelated (e.g. short auto-title) prompt wipes it.
                        park_live_prefix_if_worthy(/*keep_live=*/false);
                    } else if (live_match + 1024 < live_toks && total < live_toks) {
                        // Divergent shorter branch sharing a ChunkBoundary: park the longer chat while keeping live GPU state.
                        park_live_prefix_if_worthy(/*keep_live=*/true);
                    }
                }
            }
        }
        CandidateRows candidates;
        const bool use_top20 = gpu_model && env_flag_default_on("TINTERO_QWEN4_TOP20") && req.logprobs < 0 &&
                               !req.sampling.penalizes() && (req.sampling.temp <= 0 ||
                               (req.sampling.top_k > 0 && req.sampling.top_k <= 20));
        auto* compact = use_top20 ? &candidates : nullptr;
        const char* dump_path = std::getenv("TINTERO_QWEN4_DUMP_LOGITS");
        // A checkpoint can be used later with different penalties. Keep its full last row.
        auto* prompt_candidates = cache || (dump_path && *dump_path) ? nullptr : compact;
        using Point = GpuModel::PrefixPoint;
        size_t reused = 0;
        size_t preserved_boundary = 0;
        Vec logits;
        const size_t shared = cache && (archive || prefix_ablate == req.ablate) ? shared_prefix(plan, images, req.prompt) : 0;
        const size_t shared_gen = (cache && !archive && prefix_ablate == req.ablate && !prefix.gen_tokens.empty())
            ? shared_gen_for(prefix, plan, images, req.prompt)
            : 0;
        // The coordinates of a checkpoint saved by this request. The rows go to the model.
        std::vector<std::array<int, 3>> positions;
        if (cache && !images.empty()) positions.assign(plan.positions.begin(), plan.positions.begin() + total);
        if (cache && prefix.has_prompt_end && !prefix.logits.empty() && shared == total && prefix.tokens.size() == total) {
            if (archive && resident_prefix != variant) gpu_model->import_prefix(prefix.snapshot);
            reused = gpu_model->restore_prefix(Point::PromptEnd);
            preserved_boundary = prefix.boundary;
            logits = prefix.logits;
        } else {
            // Prefer the deepest valid checkpoint:
            // 1) GenEnd: full prompt + generated tokens from the previous turn (95%+ hit in multi-turn chat/agent loops).
            // 2) PromptEnd: exact previous prompt (hit when prior turn's thinking was stripped by template).
            // 3) ChunkBoundary: aligned fallback when prompt diverged in its final chunk.
            const bool from_gen = !archive && shared_gen && shared_gen == prefix.gen_tokens.size() && total > shared_gen;
            const bool from_end = !from_gen && prefix.has_prompt_end && shared && shared == prefix.tokens.size() && total > shared &&
                                  (!archive || shared % chunk_sz == 0);
            const bool from_boundary = !from_gen && !from_end && prefix.boundary && shared >= prefix.boundary && total > prefix.boundary;
            const size_t old_boundary = prefix.boundary;
            // Reading on overwrites KV rows and saved states. Forget the old prompt first,
            // so a request that fails or is cancelled part-way leaves nothing to restore.
            if (archive && (from_end || from_boundary) && resident_prefix != variant)
                gpu_model->import_prefix(prefix.snapshot);
            resident_prefix.reset();
            prefix = {};
            if (from_gen) { reused = gpu_model->restore_prefix(Point::GenEnd); preserved_boundary = old_boundary; }
            else if (from_end) { reused = gpu_model->restore_prefix(Point::PromptEnd); preserved_boundary = old_boundary; }
            else if (from_boundary) { reused = gpu_model->restore_prefix(Point::ChunkBoundary); preserved_boundary = old_boundary; }
            else {
                if (gpu_model) gpu_model->forget_prefix();
                reset_model();
            }
        }
        if (env_flag("TINTERO_QWEN4_PREFIX_DEBUG")) {
            std::fprintf(stderr,
                         "qwen4 prefix debug: total=%zu cache=%d reused=%zu live=%zu gen=%zu boundary=%zu parked=%zu\n",
                         total, cache ? 1 : 0, reused, prefix.tokens.size(), prefix.gen_tokens.size(),
                         prefix.boundary, parked_prefixes.size());
        }
        if (!plan.images.empty()) gpu_model->set_image_prompt(std::move(plan));
        if (req.seed >= 0) {
            rng.seed(static_cast<uint64_t>(req.seed));
            draft_rng.seed(static_cast<uint64_t>(req.seed) ^ 0x9e3779b97f4a7c15ULL);
        }
        PenaltyHistory history;
        history.reset(req.sampling, req.prompt);
        if (gpu_model) {
            const size_t anchor_end = (cache && !archive && rid.empty() && prefix_park_budget > 0)
                ? find_system_prompt_end(req.prompt) : 0;
            const bool imgs_after_anchor = std::all_of(images.begin(), images.end(),
                [&](const ImageKey& ik) { return size_t(ik.first) >= anchor_end; });
            bool want_anchor = anchor_end > reused && anchor_end < total && imgs_after_anchor &&
                               !has_matching_anchor(req.prompt, anchor_end, req.ablate);
            // The last chunk-aligned boundary (relative to `boundary_base`) before the end of the prompt.
            // If this continuation adds fewer than `chunk_sz` tokens (e.g. thinking-budget close or a short
            // user follow-up), preserve the existing ChunkBoundary checkpoint instead of resetting it to 0!
            const size_t boundary_base = want_anchor ? anchor_end : reused;
            const bool save_new_boundary = (total > boundary_base + chunk_sz);
            const size_t boundary = save_new_boundary
                ? (boundary_base + ((total - 1 - boundary_base) / chunk_sz) * chunk_sz)
                : (want_anchor ? 0 : preserved_boundary);
            const size_t df_tail = static_cast<size_t>(gpu_model->dflash_window_size());
            const size_t step_w = static_cast<size_t>(gpu_model->prefill_window_size(true));
            size_t read = reused;
            for (size_t off = reused; off < total && !stop; ) {
                if (cache && save_new_boundary && boundary && off == boundary) gpu_model->save_prefix(Point::ChunkBoundary);
                size_t n = std::min(step_w, total - off);
                if (want_anchor && off < anchor_end && off + n > anchor_end) {
                    n = anchor_end - off;
                }
                const bool is_last = (off + n == total);
                const bool need_anchor_df = want_anchor && off < anchor_end &&
                    (off + n > (anchor_end > df_tail ? anchor_end - df_tail : 0));
                const bool skip_df = (df_tail > 0 && off + n <= total - df_tail && !need_anchor_df);
                const int ckpt_at = (cache && save_new_boundary && boundary > off && boundary < off + n && ((boundary - off) % chunk_sz == 0))
                    ? static_cast<int>(boundary - off) : -1;
                auto pp_cb = stream ? std::function<void(int)>([&](int done) {
                    const size_t cur = std::min(total - 1, off + static_cast<size_t>(done));
                    const double ms = std::max(1e-3, std::chrono::duration<double, std::milli>(Clock::now() - start).count());
                    write_line("PP", rid, "%zu %zu %.3f %.1f %zu", cur, total, ms,
                               1000. * (cur > reused ? (cur - reused) : 0) / ms, reused);
                }) : std::function<void(int)>{};
                logits = gpu_model->prefill_chunk(req.prompt.data() + off, static_cast<int>(n),
                                                  is_last && (req.limit > 0 || cache), ckpt_at, prompt_candidates, skip_df, pp_cb);
                off += n;
                read = off;
                if (want_anchor && off == anchor_end && !stop) {
                    save_system_anchor(req.prompt, anchor_end, req.ablate);
                    want_anchor = false;
                }
                if (stream) {
                    const double ms = std::max(1e-3, std::chrono::duration<double, std::milli>(Clock::now() - start).count());
                    write_line("PP", rid, "%zu %zu %.3f %.1f %zu", read, total, ms, 1000. * (read - reused) / ms, reused);
                }
                if (!rid.empty() && !is_last && !stop) co_yield GpuModel::DecodeRow{slot, -1, nullptr, nullptr};
            }
            if (stream && reused == total) write_line("PP", rid, "%zu %zu 0 0 %zu", total, total, reused);
            if (stop && !archive) {
                // A cancel used to throw away every token read so far. Keep the full prompt when prefill
                // finished, otherwise the last chunk-aligned checkpoint, so a retry resumes from it.
                try {
                if (cache && gpu_model && read == total && reused < total) {
                    gpu_model->save_prefix(Point::PromptEnd);
                    const size_t park_need = gpu_model->parked_prefix_bytes(GpuModel::kParkPromptEnd);
                    if (park_need) {
                        evict_for_anchor(park_need + sizeof(Prefix) + total * sizeof(int));
                        auto data = gpu_model->park_prefix(GpuModel::kParkPromptEnd, /*keep_live=*/false);
                        if (!data.empty()) {
                            Prefix ap;
                            ap.tokens = req.prompt;
                            ap.has_prompt_end = true;
                            ap.boundary = 0;
                            ap.logits = logits;
                            ap.positions = std::move(positions);
                            ap.images = std::move(images);
                            parked_prefixes.push_back({std::move(ap),
                                                       std::make_shared<const std::vector<uint8_t>>(std::move(data)),
                                                       req.ablate, ++prefix_park_clock, false});
                            std::fprintf(stderr, "qwen4 prefix: kept full prompt %zu tokens after cancel (%.1f MiB, %zu slots)\n",
                                         total, double(park_need) / double(size_t(1) << 20), parked_prefixes.size());
                        }
                    }
                } else if (cache && gpu_model && boundary > 0 && boundary <= read) {
                    const size_t park_need = gpu_model->parked_prefix_bytes(GpuModel::kParkChunkBoundary);
                    if (park_need) {
                        evict_for_anchor(park_need + sizeof(Prefix) + boundary * sizeof(int));
                        auto data = gpu_model->park_prefix(GpuModel::kParkChunkBoundary, /*keep_live=*/false);
                        if (!data.empty()) {
                            Prefix ap;
                            ap.tokens.assign(req.prompt.begin(), req.prompt.begin() + boundary);
                            ap.has_prompt_end = false;
                            ap.boundary = boundary;
                            parked_prefixes.push_back({std::move(ap),
                                                       std::make_shared<const std::vector<uint8_t>>(std::move(data)),
                                                       req.ablate, ++prefix_park_clock, false});
                            std::fprintf(stderr, "qwen4 prefix: kept %zu tokens after cancel (%.1f MiB, %zu slots)\n",
                                         boundary, double(park_need) / double(size_t(1) << 20), parked_prefixes.size());
                        }
                    }
                }
                } catch (const std::exception&) {
                    // A cancelled request must not fail because its checkpoint could not be parked.
                }
                prefix = {};
                gpu_model->forget_prefix();
            } else if (cache && reused < total && read == total && !stop) {
                const size_t bytes = gpu_model->save_prefix(Point::PromptEnd);
                gpu_model->invalidate_prefix_point(Point::GenEnd);
                if (boundary == 0) gpu_model->invalidate_prefix_point(Point::ChunkBoundary);
                prefix.tokens = req.prompt;
                prefix.gen_tokens.clear();
                prefix.gen_positions.clear();
                prefix.has_prompt_end = true;
                prefix_ablate = req.ablate;
                prefix.positions = std::move(positions);
                prefix.images = std::move(images);
                prefix.boundary = boundary;
                prefix.logits = logits;
                std::fprintf(stderr, "qwen4 prefix: %zu tokens, %zu reused, %zu images, %zu host bytes\n", total, reused,
                             prefix.images.size(), bytes);
            }
            if (cache && archive && !prefix.tokens.empty()) {
                const size_t snapshot = prefix.snapshot.data.empty() ? gpu_model->snapshot_bytes(prefix.boundary) : 0;
                const size_t bytes = prefix.bytes() + snapshot;
                if (bytes <= lora_cache_budget) {
                    size_t used = saved_prefix_bytes();
                    while (used > lora_cache_budget - bytes) {
                        used -= saved_prefixes.back().second.bytes();
                        saved_prefixes.pop_back();
                    }
                    try {
                        if (snapshot) prefix.snapshot = gpu_model->snapshot_prefix(prefix.boundary);
                        saved_prefixes.emplace_front(variant, std::move(prefix));
                        resident_prefix = variant;
                    } catch (const std::bad_alloc&) {
                        // This request can still decode from the live prompt.
                    }
                }
                prefix = {};
                std::fprintf(stderr, "qwen4 live prefix: %zu reused, %zu/%zu host bytes\n",
                             reused, saved_prefix_bytes(), lora_cache_budget);
            }
        } else {
            for (size_t i = 0; i < req.prompt.size() && !stop; ++i) {
                logits = cpu_model->step(req.prompt[i], i + 1 == req.prompt.size() && req.limit > 0);
                if (stream && ((i + 1) % 16 == 0 || i + 1 == req.prompt.size())) {
                    const double ms = std::max(1e-3, std::chrono::duration<double, std::milli>(Clock::now() - start).count());
                    std::printf("PP %zu %zu %.3f %.1f 0\n", i + 1, req.prompt.size(), ms, 1000. * (i + 1) / ms);
                    std::fflush(stdout);
                }
            }
        }
        const auto prefilled = Clock::now();
        if (dump_path && dump_path[0] != '\0' && !logits.empty()) {
            std::ofstream out_f(dump_path, std::ios::binary);
            out_f.write(reinterpret_cast<const char*>(logits.data()), static_cast<std::streamsize>(logits.size() * sizeof(float)));
        }
        std::vector<int> out;
        const char* reason = "length";
        const bool drafting = gpu_model && gpu_model->has_draft();
        const bool dflash_drafting = gpu_model && gpu_model->has_dflash();
        const int draft_steps = (drafting && !dflash_drafting) ? std::max(1, gpu_model->draft_steps()) : 0;
        int drafted = 0, accepted = 0;
        int spec_rounds = 0;
        const bool draft_n_fixed = std::getenv("TINTERO_QWEN4_DRAFT_N") != nullptr;
        const bool adaptive_draft = !draft_n_fixed && env_flag_default_on("TINTERO_QWEN4_ADAPTIVE_DRAFT");
        const int adapt_min = []() {
            const char* v = std::getenv("TINTERO_QWEN4_DRAFT_MIN");
            return (v && *v) ? std::clamp(std::atoi(v), 1, 7) : 1;
        }();
        const int adapt_max = [&]() {
            const int cap = gpu_model ? gpu_model->draft_max_tokens() : 7;
            const char* v = std::getenv("TINTERO_QWEN4_DRAFT_MAX");
            return (v && *v) ? std::clamp(std::atoi(v), adapt_min, cap) : cap;
        }();
        int adapt_n = std::clamp(5, adapt_min, adapt_max);
        double adapt_ema = 3.0;
        int adapt_full_streak = 0;
        const bool cost_draft = []() {
            const char* v = std::getenv("TINTERO_QWEN4_COST_DRAFT");
            return !(v && *v && std::string_view(v) == "0");
        }();
        const bool copy_draft = []() {
            const char* v = std::getenv("TINTERO_QWEN4_COPY_DRAFT");
            return !(v && *v && std::string_view(v) == "0");
        }();
        // P23: cumulative DFlash2 survival-probability truncation before verify()
        const double survival_tau = []() {
            const char* v = std::getenv("TINTERO_QWEN4_DFLASH_SURVIVAL_TAU");
            return (v && *v) ? std::clamp(std::atof(v), 0.0, 0.99) : 0.0;
        }();
        const int survival_min = []() {
            const char* v = std::getenv("TINTERO_QWEN4_DFLASH_SURVIVAL_MIN");
            return (v && *v) ? std::clamp(std::atoi(v), 1, 7) : 2;
        }();
        // P11: per-depth empirical committed tokens / cycle ms (EWMA) for D in [1..7].
        // Calibrated to amortized DFlash2 verify cost (fixed dense+draft ~36 ms + ~4 ms/draft token)
        // so the controller naturally explores K=4..7 instead of getting trapped at K=1..2.
        double cost_commit[8] = {};
        double cost_ms[8] = {};
        int cost_cnt[8] = {};
        for (int d = 1; d <= 7; ++d) {
            cost_commit[d] = 1.0 + 0.65 * double(d);
            cost_ms[d] = 36.0 + 4.0 * double(d);
        }
        int cost_rounds = 0;
        int copy_cooldown = 0;
        int cost_max_acc = 0;
        // P12: rolling token history (prompt + emitted) for zero-cost suffix-copy drafting
        std::vector<int> copy_ctx;
        if (copy_draft) {
            copy_ctx.reserve(req.prompt.size() + static_cast<size_t>(std::min(req.limit, 16384)));
            copy_ctx.insert(copy_ctx.end(), req.prompt.begin(), req.prompt.end());
        }
        int copy_rounds = 0, copy_accepted = 0;
        int acc_hist[8] = {};
        double spec_draft_ms = 0.0, spec_verify_ms = 0.0, spec_keep_ms = 0.0;
        const char* metrics_env = std::getenv("TINTERO_SPEC_METRICS");
        const bool spec_metrics_on = metrics_env && std::atoi(metrics_env) != 0;
        tintero::SpecMetrics metrics;
        tintero::PendingSpecEmission pending_metrics;
        auto record_window = [&](const tintero::SpecWindow& window, bool finished) {
            metrics.record(window);
            metrics.emit_prefix(window, window.accepted);
            if (!finished) pending_metrics.set(metrics, window, window.accepted);
        };
        std::string pending_lp;
        auto record_lp = [&](const float* ptr, int chosen) {
            double mx = -std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < vocab; ++i) mx = std::max(mx, double(ptr[i]));
            double sum_exp = 0.0;
            for (size_t i = 0; i < vocab; ++i) sum_exp += std::exp(double(ptr[i]) - mx);
            const double lse = mx + std::log(sum_exp);
            const double chosen_lp = double(ptr[chosen]) - lse;
            std::ostringstream oss;
            oss << std::setprecision(6) << chosen_lp;
            if (req.logprobs > 0) {
                std::vector<std::pair<float, int>> top;
                top.reserve(static_cast<size_t>(req.logprobs) + 1);
                for (size_t i = 0; i < vocab; ++i) {
                    const float v = ptr[i];
                    if (static_cast<int>(top.size()) < req.logprobs) {
                        top.push_back({v, int(i)});
                        if (static_cast<int>(top.size()) == req.logprobs) {
                            std::sort(top.begin(), top.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
                        }
                    } else if (v > top.back().first) {
                        top.back() = {v, int(i)};
                        for (int k = req.logprobs - 1; k > 0 && top[k].first > top[k - 1].first; --k)
                            std::swap(top[k], top[k - 1]);
                    }
                }
                if (static_cast<int>(top.size()) < req.logprobs) {
                    std::sort(top.begin(), top.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
                }
                for (const auto& [v, tid] : top) {
                    oss << ' ' << tid << ':' << (double(v) - lse);
                }
            }
            pending_lp = oss.str();
        };
        auto apply_bans = [&](std::vector<std::pair<float, int>>& cands) {
            const bool ban_first = out.empty() && !req.ban_first_tokens.empty();
            if ((req.ban_tokens.empty() && !ban_first) || cands.size() <= 1) return;
            std::vector<std::pair<float, int>> filtered;
            filtered.reserve(cands.size());
            for (const auto& item : cands) {
                const bool banned =
                    std::find(req.ban_tokens.begin(), req.ban_tokens.end(), item.second) != req.ban_tokens.end() ||
                    (ban_first && std::find(req.ban_first_tokens.begin(), req.ban_first_tokens.end(), item.second) != req.ban_first_tokens.end());
                if (!banned) {
                    filtered.push_back(item);
                }
            }
            if (!filtered.empty()) cands = std::move(filtered);
        };
        auto pick = [&](const float* row) {
            if (!std::all_of(row, row + vocab, [](float x) { return std::isfinite(x); }))
                throw std::runtime_error("invalid Qwen4 output logits");
            auto cands = ik2::engine::logit_candidates(row, static_cast<int>(vocab), req.sampling, history);
            apply_bans(cands);
            const int chosen = ik2::engine::pick_weighted(cands, req.sampling, rng);
            if (req.logprobs >= 0) {
                record_lp(row, chosen);
            }
            return chosen;
        };
        auto pick_row = [&](const Vec& full, int row) {
            if (!compact) return pick(full.data() + size_t(row) * vocab);
            auto available = candidates.at(row);
            if (available.empty()) throw std::runtime_error("invalid Qwen4 output logits");
            apply_bans(available);
            return ik2::engine::pick_weighted(available, req.sampling, rng);
        };
        auto dist_row = [&](const Vec& full, int row) {
            if (!compact) {
                const float* ptr = full.data() + size_t(row) * vocab;
                if (!std::all_of(ptr, ptr + vocab, [](float x) { return std::isfinite(x); }))
                    throw std::runtime_error("invalid Qwen4 output logits");
                auto cands = ik2::engine::logit_candidates(ptr, static_cast<int>(vocab), req.sampling, history);
                apply_bans(cands);
                return ik2::engine::sample_dist(cands, req.sampling);
            }
            auto available = candidates.at(row);
            if (available.empty()) throw std::runtime_error("invalid Qwen4 output logits");
            apply_bans(available);
            return ik2::engine::sample_dist(available, req.sampling);
        };
        auto sample_from_dist = [](const std::vector<std::pair<int, double>>& dist, std::mt19937_64& gen) {
            double total = 0.0;
            for (const auto& [tid, pr] : dist) if (pr > 0.0) total += pr;
            if (total <= 0.0) return dist.front().first;
            double draw = std::uniform_real_distribution<double>(0.0, total)(gen);
            for (const auto& [tid, pr] : dist) {
                if (pr <= 0.0) continue;
                draw -= pr;
                if (draw <= 0.0) return tid;
            }
            for (auto it = dist.rbegin(); it != dist.rend(); ++it) {
                if (it->second > 0.0) return it->first;
            }
            return dist.front().first;
        };
        // Returns false when the token ends the reply.
        auto emit = [&](int id) {
            out.push_back(id);
            if (copy_draft) copy_ctx.push_back(id);
            if (stream) {
                if (req.logprobs >= 0 && !pending_lp.empty()) {
                    write_line("LP", rid, "%s", pending_lp.c_str());
                    pending_lp.clear();
                }
                write_line("T", rid, "%d", id);
            }
            if (std::find(req.stops.begin(), req.stops.end(), id) != req.stops.end()) {
                reason = "stop";
                return false;
            }
            history.push(id);
            return true;
        };
        const int limit = req.limit;
        int id = -1;
        if (limit > 0 && !stop) {
            if (prompt_candidates) id = pick_row(logits, 0);
            else {
                if (logits.size() != static_cast<size_t>(vocab)) throw std::runtime_error("invalid Qwen4 output logits");
                id = pick(logits.data());
            }
        }
        while (id >= 0 && !stop) {
            if (spec_metrics_on) pending_metrics.emit();
            if (!emit(id) || static_cast<int>(out.size()) >= limit) break;
            if (!drafting) {
                if (rid.empty()) logits = step_model(id, true, compact);
                else co_yield GpuModel::DecodeRow{slot, id, &logits, compact};
                if (stop) break;
                id = pick_row(logits, 0);
                continue;
            }
            if (dflash_drafting) {
                const size_t read = req.prompt.size() + out.size() - 1;
                const int ctx_room = static_cast<int>(static_cast<size_t>(context) - read) - 1;
                const int lim_room = limit - static_cast<int>(out.size()) - 1;
                const int default_n = (survival_tau > 0.0)
                    ? adapt_max
                    : (adaptive_draft
                        ? adapt_n
                        : ((!draft_n_fixed && req.sampling.temp > 0.0)
                               ? std::min(gpu_model->draft_max_tokens(), 5)
                               : gpu_model->draft_max_tokens()));
                const int n_draft = std::min({default_n, ctx_room, lim_room});
                if (n_draft <= 0) {
                    const int one[1] = {id};
                    const auto t_v0 = spec_metrics_on ? Clock::now() : Clock::time_point{};
                    const Vec rows = gpu_model->verify(one, 1, compact);
                    if (spec_metrics_on)
                        record_window({0, 0, false, 0.0,
                                       std::chrono::duration<double, std::milli>(Clock::now() - t_v0).count()}, false);
                    gpu_model->keep(1);
                    id = pick_row(rows, 0);
                    continue;
                }
                const bool sample_draft = (req.sampling.temp > 0.0) && !env_flag("TINTERO_QWEN4_DFLASH_GREEDY");
                double uniforms[8] = {};
                if (sample_draft) {
                    std::uniform_real_distribution<double> udist(0.0, 1.0);
                    for (int k = 0; k < n_draft; ++k) uniforms[k] = udist(draft_rng);
                }
                const auto t_d0 = Clock::now();
                int seq[9];
                seq[0] = id;
                int got = 0;
                bool used_copy = false;
                DraftBatch batch;
                if (copy_cooldown > 0) --copy_cooldown;
                if (copy_draft && copy_cooldown == 0 && copy_ctx.size() >= 8) {
                    const int max_copy = std::min({7, ctx_room, lim_room});
                    if (max_copy >= 3) {
                        const size_t n_ctx = copy_ctx.size();
                        const size_t scan_lo = (n_ctx > 16384) ? (n_ctx - 16384) : 0;
                        // Require >=5-token suffix match (or >=6 when sampling at temp > 0) so
                        // novel prose never false-fires while exact lossless rejection sampling
                        // accelerates code, JSON, tool calls, and edits at zero draft cost.
                        const int min_mlen = (req.sampling.temp > 0.0) ? 6 : 5;
                        for (int mlen = 6; mlen >= min_mlen && !used_copy; --mlen) {
                            if (n_ctx <= static_cast<size_t>(mlen + 2)) continue;
                            const size_t tail_start = n_ctx - static_cast<size_t>(mlen);
                            const int last_tok = copy_ctx[n_ctx - 1];
                            for (size_t pos = n_ctx - 2; pos >= scan_lo + static_cast<size_t>(mlen - 1); --pos) {
                                if (copy_ctx[pos] != last_tok) {
                                    if (pos == 0) break;
                                    continue;
                                }
                                bool match = true;
                                for (int k = 1; k < mlen; ++k) {
                                    if (copy_ctx[pos - k] != copy_ctx[n_ctx - 1 - k]) { match = false; break; }
                                }
                                if (match) {
                                    const size_t avail = (n_ctx - 1) - pos;
                                    if (avail >= 3) {
                                        got = std::min(max_copy, static_cast<int>(avail));
                                        for (int k = 0; k < got; ++k) seq[k + 1] = copy_ctx[pos + 1 + k];
                                        used_copy = true;
                                        ++copy_rounds;
                                        break;
                                    }
                                }
                                if (pos == 0) break;
                            }
                        }
                    }
                }
                if (!used_copy) {
                    batch = gpu_model->draft_block(
                        id, n_draft, sample_draft ? req.sampling.temp : 0.0, sample_draft ? uniforms : nullptr);
                    got = static_cast<int>(batch.steps.size());
                    if (survival_tau > 0.0 && got > survival_min) {
                        double cum_surv = 1.0;
                        int keep_n = got;
                        for (int k = 0; k < got; ++k) {
                            cum_surv *= batch.steps[k].surv_prob;
                            if (cum_surv < survival_tau) {
                                keep_n = std::max(survival_min, k + 1);
                                break;
                            }
                        }
                        got = std::min(got, keep_n);
                    }
                    for (int k = 0; k < got; ++k) seq[k + 1] = batch.steps[k].token;
                }
                const auto t_d1 = Clock::now();
                const Vec rows = gpu_model->verify(seq, got + 1, compact);
                const auto t_v1 = Clock::now();

                int kept = 1;
                int next_id = -1;
                bool finished = false;
                int acc_this = 0;
                if (req.sampling.temp <= 0.0) {
                    for (int j = 0; j < got; ++j) {
                        const int target_tok = pick_row(rows, j);
                        ++drafted;
                        if (target_tok != seq[j + 1]) {
                            next_id = target_tok;
                            break;
                        }
                        ++accepted;
                        ++acc_this;
                        kept = j + 2;
                        if (!emit(target_tok) || static_cast<int>(out.size()) >= limit) {
                            finished = true;
                            break;
                        }
                    }
                    if (!finished && next_id < 0) next_id = pick_row(rows, got);
                } else {
                    for (int j = 0; j < got; ++j) {
                        auto p = dist_row(rows, j);
                        ++drafted;
                        const int d_tok = seq[j + 1];
                        double pd = 0.0;
                        for (const auto& [tid, pr] : p) {
                            if (tid == d_tok) { pd = pr; break; }
                        }
                        bool ok = false;
                        if (batch.probabilistic) {
                            const auto& st = batch.steps[j];
                            double qd = 0.0;
                            for (int k = 0; k < st.n_candidates; ++k) {
                                if (st.cand_ids[k] == d_tok) { qd = st.cand_probs[k]; break; }
                            }
                            if (qd > 0.0 && (pd >= qd || std::uniform_real_distribution<double>(0.0, 1.0)(rng) * qd < pd)) {
                                ok = true;
                            } else {
                                for (auto& [tid, pr] : p) {
                                    for (int k = 0; k < st.n_candidates; ++k) {
                                        if (st.cand_ids[k] == tid) {
                                            pr = std::max(0.0, pr - st.cand_probs[k]);
                                            break;
                                        }
                                    }
                                }
                                next_id = sample_from_dist(p, rng);
                            }
                        } else {
                            if (std::uniform_real_distribution<double>(0.0, 1.0)(rng) < pd) {
                                ok = true;
                            } else {
                                for (auto& [tid, pr] : p) {
                                    if (tid == d_tok) { pr = 0.0; break; }
                                }
                                next_id = sample_from_dist(p, rng);
                            }
                        }
                        if (!ok) break;
                        ++accepted;
                        ++acc_this;
                        kept = j + 2;
                        if (req.logprobs >= 0) record_lp(rows.data() + size_t(j) * vocab, d_tok);
                        if (!emit(d_tok) || static_cast<int>(out.size()) >= limit) {
                            finished = true;
                            break;
                        }
                    }
                    if (!finished && next_id < 0) {
                        auto p_bonus = dist_row(rows, got);
                        next_id = sample_from_dist(p_bonus, rng);
                    }
                }
                const auto t_k0 = Clock::now();
                gpu_model->keep(kept);
                const auto t_k1 = Clock::now();
                ++spec_rounds;
                if (acc_this < 8) ++acc_hist[acc_this];
                const double draft_ms = std::chrono::duration<double, std::milli>(t_d1 - t_d0).count();
                const double verify_ms = std::chrono::duration<double, std::milli>(t_v1 - t_d1).count();
                spec_draft_ms += draft_ms;
                spec_verify_ms += verify_ms;
                spec_keep_ms += std::chrono::duration<double, std::milli>(t_k1 - t_k0).count();
                if (used_copy) {
                    copy_accepted += acc_this;
                    if (acc_this < 2) copy_cooldown = 8;
                } else if (adaptive_draft && got > 0 && got <= 7) {
                    if (cost_draft) {
                        const double cyc_ms = std::max(1.0, draft_ms + verify_ms);
                        const double comm = 1.0 + double(acc_this);
                        if (acc_this > cost_max_acc) cost_max_acc = acc_this;
                        // Skip cold-cache warmup rounds (< 4) from permanently poisoning high-K latency,
                        // and use faster initial EWMA adaptation (0.50/0.50 for first 3 samples).
                        if (spec_rounds > 3) {
                            if (cost_cnt[got] == 0) {
                                cost_commit[got] = comm;
                                cost_ms[got] = cyc_ms;
                            } else {
                                const double alpha = (cost_cnt[got] < 3) ? 0.50 : 0.25;
                                cost_commit[got] = (1.0 - alpha) * cost_commit[got] + alpha * comm;
                                cost_ms[got] = (1.0 - alpha) * cost_ms[got] + alpha * cyc_ms;
                            }
                            ++cost_cnt[got];
                        }
                        ++cost_rounds;
                        const int hi = (cost_rounds < 8)
                            ? adapt_max
                            : std::min(adapt_max, std::max(4, std::min(7, cost_max_acc + 2)));
                        int best_d = std::clamp(adapt_n, adapt_min, hi);
                        double best_tps = -1.0;
                        for (int d = adapt_min; d <= hi; ++d) {
                            const double tps_d = cost_commit[d] / std::max(1.0, cost_ms[d]);
                            const double bonus = (cost_cnt[d] == 0) ? 0.008 : 0.0;
                            if (tps_d + bonus > best_tps) {
                                best_tps = tps_d + bonus;
                                best_d = d;
                            }
                        }
                        // P20c: gated fast-promote + 12-round probe cadence.
                        if (acc_this == got && got < adapt_max) {
                            ++adapt_full_streak;
                        } else {
                            adapt_full_streak = 0;
                        }
                        const int next_d = std::min(adapt_max, got + 2);
                        const double next_tps = (cost_cnt[next_d] > 0)
                            ? (cost_commit[next_d] / std::max(1.0, cost_ms[next_d]))
                            : 0.0;
                        const bool next_viable = (cost_cnt[next_d] < 2) || (next_tps >= 0.88 * best_tps);
                        if (adapt_full_streak >= 2 && got < adapt_max && next_viable) {
                            adapt_n = next_d;
                            adapt_full_streak = 0;
                        } else if ((cost_rounds % 12) == 0) {
                            const int probe = ((cost_rounds / 12) % 2 == 0)
                                ? std::min(hi, best_d + 1)
                                : std::max(adapt_min, best_d - 1);
                            adapt_n = probe;
                        } else {
                            adapt_n = best_d;
                        }
                    } else {
                        adapt_ema = 0.65 * adapt_ema + 0.35 * double(acc_this);
                        if (acc_this == got) {
                            ++adapt_full_streak;
                            if (adapt_full_streak >= 2) {
                                adapt_n = std::min(adapt_max, adapt_n + 1);
                                adapt_full_streak = 0;
                            }
                        } else if (got - acc_this >= 2) {
                            adapt_full_streak = 0;
                            adapt_n = std::max(adapt_min, std::min(adapt_n - 1, std::max(adapt_min, acc_this + 1)));
                        } else {
                            adapt_full_streak = 0;
                            adapt_n = std::clamp(static_cast<int>(std::lround(adapt_ema)) + 1, adapt_min, std::min(adapt_max, std::max(3, adapt_n)));
                        }
                    }
                }
                if (spec_metrics_on)
                    record_window({got, acc_this, !finished && acc_this < got, draft_ms, verify_ms}, finished);
                if (finished) break;
                id = next_id;
                continue;
            }
            // The MTP head proposes up to `draft_steps` tokens after `id`. The model reads them
            // together, and every matching prefix stands.
            const size_t read = req.prompt.size() + out.size() - 1;
            const int max_ctx_drafts = static_cast<int>(std::min<size_t>(
                static_cast<size_t>(draft_steps),
                (static_cast<size_t>(context) > read + 1) ? (static_cast<size_t>(context) - read - 1) : 0));
            const int max_lim_drafts = std::max(0, limit - static_cast<int>(out.size()) - 1);
            const int want_drafts = std::min(max_ctx_drafts, max_lim_drafts);
            const auto t_d0 = Clock::now();
            const std::vector<int> proposed = gpu_model->draft_multi(id, std::max(1, want_drafts));
            const auto t_d1 = Clock::now();
            int batch[4];
            batch[0] = id;
            int usable_drafts = 0;
            for (int j = 0; j < want_drafts && j < static_cast<int>(proposed.size()) && usable_drafts < 3; ++j) {
                const int d = proposed[j];
                if (d < 0 || d >= vocab) break;
                batch[1 + usable_drafts++] = d;
            }
            const Vec rows = gpu_model->verify(batch, 1 + usable_drafts, compact);
            const auto t_v1 = Clock::now();
            int acc = 0;
            int next = pick_row(rows, 0);
            bool stopped = false;
            while (acc < usable_drafts && next == batch[1 + acc]) {
                ++acc;
                if (!emit(next) || static_cast<int>(out.size()) >= limit) {
                    stopped = true;
                    break;
                }
                next = pick_row(rows, acc);
            }
            drafted += usable_drafts;
            accepted += acc;
            const auto t_k0 = Clock::now();
            gpu_model->keep(1 + acc);
            const auto t_k1 = Clock::now();
            ++spec_rounds;
            if (acc < 8) ++acc_hist[acc];
            const double draft_ms = std::chrono::duration<double, std::milli>(t_d1 - t_d0).count();
            const double verify_ms = std::chrono::duration<double, std::milli>(t_v1 - t_d1).count();
            spec_draft_ms += draft_ms;
            spec_verify_ms += verify_ms;
            spec_keep_ms += std::chrono::duration<double, std::milli>(t_k1 - t_k0).count();
            if (spec_metrics_on)
                record_window({usable_drafts, acc, !stopped && acc < usable_drafts, draft_ms, verify_ms}, stopped);
            if (stopped) break;
            id = next;
        }
        if (stop) reason = "cancel";
        // Save post-generation checkpoint in host RAM (0 MiB VRAM) so multi-turn follow-ups,
        // thinking-budget closes, fair slices, and cancels reuse both prompt and generated tokens.
        // (If stopped mid-prefill, prefix.tokens was already cleared above so this is skipped.)
        if (cache && !archive && gpu_model && !out.empty() && !prefix.tokens.empty() &&
            gpu_model->draft_steps() == 0) {
            const int gpos = gpu_model->position();
            if (gpos > static_cast<int>(req.prompt.size())) {
                const size_t n_gen = static_cast<size_t>(gpos) - req.prompt.size();
                if (n_gen <= out.size()) {
                    gpu_model->save_prefix(Point::GenEnd);
                    prefix.gen_tokens = req.prompt;
                    prefix.gen_tokens.insert(prefix.gen_tokens.end(), out.begin(), out.begin() + n_gen);
                    prefix.gen_positions.clear();
                    if (!prefix.positions.empty()) {
                        prefix.gen_positions = prefix.positions;
                        int next_p = prefix.positions.back()[0] + 1;
                        prefix.gen_positions.reserve(prefix.positions.size() + n_gen);
                        for (size_t k = 0; k < n_gen; ++k, ++next_p) {
                            prefix.gen_positions.push_back({next_p, next_p, next_p});
                        }
                    }
                }
            }
        }
        if (spec_rounds > 0 && (env_flag("TINTERO_QWEN4_SPEC_STATS") || env_flag("TINTERO_QWEN4_PROFILE"))) {
            std::fprintf(stderr,
                         "qwen4 spec: mode=%s rounds=%d drafted=%d accepted=%d acc_per_step=%.3f "
                         "t_draft_ms=%.3f t_verify_ms=%.3f t_keep_ms=%.3f hist=%d,%d,%d,%d,%d,%d,%d,%d\n",
                         dflash_drafting ? "dflash2" : "mtp", spec_rounds, drafted, accepted,
                         double(accepted) / double(spec_rounds),
                         spec_draft_ms / double(spec_rounds),
                         spec_verify_ms / double(spec_rounds),
                         spec_keep_ms / double(spec_rounds),
                         acc_hist[0], acc_hist[1], acc_hist[2], acc_hist[3],
                         acc_hist[4], acc_hist[5], acc_hist[6], acc_hist[7]);
            std::fflush(stderr);
        }
        const double prompt_ms = std::chrono::duration<double, std::milli>(prefilled - start).count();
        const double decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - prefilled).count();
        if (spec_metrics_on)
            tintero::write_spec_metrics(stderr, "qwen4", stream ? "serve" : "cli", out.size(),
                                       {{dflash_drafting ? "dflash2" : "mtp", &metrics}});
        if (stream) {
            write_line("DONE", rid, "%zu %zu %.3f %.3f %s %d %d %zu", out.size(), req.prompt.size(),
                       prompt_ms, decode_ms, reason, accepted, drafted, reused);
        } else {
            const double pp_tps = prompt_ms > 0 ? 1000.0 * req.prompt.size() / prompt_ms : 0.0;
            const double dec_steps = out.size() > 1 ? static_cast<double>(out.size() - 1) : 0.0;
            const double dec_tps = (decode_ms > 0 && dec_steps > 0) ? 1000.0 * dec_steps / decode_ms : 0.0;
            std::printf("prompt: %zu tokens in %.3f s (%.1f tok/s)\n", req.prompt.size(), prompt_ms / 1000., pp_tps);
            if (out.size() > 1) {
                std::printf("decode: %zu tokens in %.3f s (%.1f tok/s)\n", out.size() - 1, decode_ms / 1000., dec_tps);
            }
            if (drafted) std::printf("draft: %d of %d accepted\n", accepted, drafted);
            std::printf("generated:");
            for (int id : out) std::printf(" %d", id);
            std::printf("\n");
        }
        std::fflush(stdout);
    }

    Request parse(const std::string& line) const {
        const auto end = line.find_last_not_of(" \t\r");
        const auto last = line.find_last_of(" \t", end);
        if (last == std::string::npos) throw std::invalid_argument("missing Qwen4 prompt");
        std::istringstream input(line.substr(0, last));
        std::string word;
        Request req;
        if (!(input >> word) || (word != "GEN" && word != "GENI") || !(input >> req.limit))
            throw std::invalid_argument("expected GEN or GENI with a generation limit");
        const bool image = word == "GENI";
        req.stops = eos;
        while (input >> std::ws && input.peek() != std::char_traits<char>::eof()) {
            const auto offset = input.tellg();
            input >> word;
            const auto eq = word.find('=');
            if (eq == std::string::npos || word.find_first_of("/\\") < eq) {
                if (!image) throw std::invalid_argument("unexpected argument in GEN");
                input.seekg(offset);
                std::getline(input, req.image_file);
                break;
            }
            const auto key = word.substr(0, eq), value = word.substr(eq + 1);
            if (key == "stop_token") req.stops.push_back(parse_int(value));
            else if (key == "ban_token") req.ban_tokens.push_back(parse_int(value));
            else if (key == "ban_first_token") req.ban_first_tokens.push_back(parse_int(value));
            else if (key == "seed") req.seed = std::stoll(value);
            else if (key == "logprobs") req.logprobs = std::clamp(parse_int(value), 0, 20);
            else if (key == "lora_generation" && live_lora) req.lora_generation = parse_generation(value);
            else if (key == "ablate") {
                if (value != "0" && value != "1")
                    throw std::invalid_argument("Qwen4 ablate: expected 0 or 1");
                req.ablate = value == "1";
            } else req.sampling.read_key(key, value.c_str());
        }
        if (image && req.image_file.empty()) throw std::invalid_argument("GENI requires an SVE1 file");
        req.prompt = token_ids(std::string_view(line).substr(last + 1, end - last));
        return req;
    }

    void respond(const std::string& line, const std::atomic_bool& stop) {
        if (line.starts_with("LORA_LOAD ") || line.starts_with("LORA_UNLOAD ")) {
            lora_control(line);
            return;
        }
        if (line.starts_with("VRAM_RELEASE")) {
            size_t target_mib = 1050;
            std::istringstream iss(line);
            std::string cmd;
            if (iss >> cmd >> target_mib) target_mib = std::min<size_t>(target_mib, 4096);
            const size_t free_b = gpu_model ? gpu_model->release_vram_for_helper(target_mib << 20) : 0;
            std::printf("VRAM_OK %zu\n", free_b >> 20);
            std::fflush(stdout);
            return;
        }
        if (line == "VRAM_RECLAIM") {
            const size_t free_b = gpu_model ? gpu_model->reclaim_vram_after_helper() : 0;
            std::printf("VRAM_OK %zu\n", free_b >> 20);
            std::fflush(stdout);
            return;
        }
        if (line.starts_with("TRIM_RAM")) {
            size_t keep_mib = 2560;
            std::istringstream iss(line);
            std::string cmd;
            if (iss >> cmd >> keep_mib) keep_mib = std::min<size_t>(keep_mib, 32768);
            size_t freed_b = gpu_model ? gpu_model->trim_host_ram(keep_mib << 20) : 0;
            // Drop disk-backed system anchors from RAM during idle trim (they reload from NVMe in ~80 ms).
            if (!anchor_disk_dir.empty() && anchor_disk_max > 0) {
                for (auto it = parked_prefixes.begin(); it != parked_prefixes.end(); ) {
                    if (it->is_anchor) {
                        freed_b += it->bytes();
                        it = parked_prefixes.erase(it);
                    } else {
                        ++it;
                    }
                }
            }
            const size_t res_b = gpu_model ? gpu_model->host_ram_resident_bytes() : 0;
#if defined(__linux__)
            ::malloc_trim(0);
#endif
            std::printf("RAM_OK %zu %zu\n", freed_b >> 20, res_b >> 20);
            std::fflush(stdout);
            return;
        }
        try {
            auto req = parse(line);
            prepare(req);
            auto generation = generate(std::move(req), stop, true);
            generation.advance();
        } catch (const std::exception& e) {
            prefix = {};
            if (gpu_model) gpu_model->forget_prefix();
            resident_prefix.reset();
            write_line("ERR", {}, "%s", e.what());
            write_line("DONE", {}, "0 0 0 0 cancel 0 0 0");
        }
    }

};

// The input thread handles STOP immediately. Only the scheduler touches CUDA and prefix slots.
void serve_batch(const Session& prototype, std::istream& input, int active, int cached, int park_mib) {
    using Stop = std::shared_ptr<std::atomic_bool>;
    struct Command {
        std::string rid, line;
        Stop stop;
    };
    struct Slot {
        std::unique_ptr<Session> session;
        std::vector<uint8_t> parked;
        uint64_t used = 0;
    };
    struct Job {
        Command command;
        Generation generation;
    };
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<Command> pending;
    std::map<std::string, Stop> stops;
    bool closed = false;
    std::vector<Slot> resident(active);
    std::vector<Slot> parked;
    std::vector<std::optional<Job>> running(active);
    GpuModel& gpu = *prototype.gpu_model;
    const size_t budget = size_t(park_mib) << 20;
    size_t parked_bytes = 0;
    uint64_t clock = 0;
    auto forget = [&](int slot) {
        gpu.select_slot(slot);
        gpu.forget_prefix();
        resident[slot] = {};
    };
    auto park = [&](int slot) {
        gpu.select_slot(slot);
        auto& current = resident[slot];
        const size_t need = current.session && !current.session->prefix.tokens.empty() ? gpu.parked_prefix_bytes() : 0;
        if (need && need <= budget && cached > active) {
            while (parked.size() >= size_t(cached - active) || parked_bytes > budget - need) {
                auto oldest = std::min_element(parked.begin(), parked.end(),
                                               [](const Slot& a, const Slot& b) { return a.used < b.used; });
                parked_bytes -= oldest->parked.size();
                parked.erase(oldest);
            }
            auto data = gpu.park_prefix();
            parked_bytes += data.size();
            parked.push_back({std::move(current.session), std::move(data), current.used});
            if (env_flag("TINTERO_QWEN4_BATCH_TRACE"))
                std::fprintf(stderr, "qwen4 prefix: parked_bytes=%zu total_parked_bytes=%zu\n", need, parked_bytes);
        }
        forget(slot);
    };
    auto bind = [&](const Request& req) {
        auto shared = [&](const Slot& slot) -> size_t {
            if (!slot.session || slot.session->prefix_ablate != req.ablate) return 0;
            const auto& prefix = slot.session->prefix;
            const size_t same = slot.session->shared_prefix(req.vision, req.images, req.prompt);
            if (same == prefix.tokens.size() && same == req.prompt.size()) return same;
            const size_t chunk = gpu.prefill_chunk_size();
            if (same && same == prefix.tokens.size() && same % chunk == 0) return same;
            return same >= slot.session->prefix.boundary ? slot.session->prefix.boundary : 0;
        };
        int target = -1;
        size_t best = 0;
        for (int i = 0; i < active; ++i) {
            if (running[i]) continue;
            const size_t match = shared(resident[i]);
            if (target < 0 || match > best || (match == best && resident[i].used < resident[target].used)) {
                target = i;
                best = match;
            }
        }
        auto restore = parked.end();
        for (auto it = parked.begin(); it != parked.end(); ++it) {
            const size_t match = shared(*it);
            if (match > best) {
                best = match;
                restore = it;
            }
        }
        try {
            if (restore != parked.end()) {
                Slot saved = std::move(*restore);
                parked.erase(restore);
                parked_bytes -= saved.parked.size();
                park(target);
                gpu.unpark_prefix(saved.parked);
                if (env_flag("TINTERO_QWEN4_BATCH_TRACE"))
                    std::fprintf(stderr, "qwen4 prefix: restored_bytes=%zu total_parked_bytes=%zu\n",
                                 saved.parked.size(), parked_bytes);
                std::vector<uint8_t>().swap(saved.parked);
                resident[target] = std::move(saved);
            } else if (!best) {
                park(target);
            }
            if (!resident[target].session)
                resident[target].session = std::make_unique<Session>(
                    prototype.weights, prototype.gpu_model, nullptr, prototype.context, prototype.eos);
            resident[target].used = ++clock;
            return target;
        } catch (...) {
            forget(target);
            throw;
        }
    };
    std::vector<GpuModel::DecodeRow> rows;
    rows.reserve(active);
    prototype.ready(active, cached, park_mib, true);
    std::thread reader([&] {
        try {
            std::string line;
            while (std::getline(input, line)) {
                std::istringstream words(line);
                std::string op, rid, word;
                words >> op;
                std::lock_guard lock(mutex);
                if (op == "QUIT") break;
                if (op == "STOP") {
                    if (words >> rid) {
                        auto found = stops.find(rid);
                        if (found != stops.end()) found->second->store(true);
                    } else {
                        for (auto& [id, stop] : stops) stop->store(true);
                    }
                } else if (op == "GEN" || op == "GENI") {
                    words >> word;  // generation limit
                    while (words >> word && word.find('=') != std::string::npos && word.find_first_of("/\\") > word.find('=')) {
                        if (word.starts_with("rid=")) {
                            rid = word.substr(4);
                            const auto end = static_cast<size_t>(words.tellg());
                            if (end != std::string::npos) line.erase(end - word.size(), word.size() + 1);
                            break;
                        }
                    }
                    if (rid.empty() || rid.find_first_not_of("0123456789") != std::string::npos || stops.contains(rid)) {
                        std::fprintf(stderr, "qwen4: batched GEN requires a unique numeric rid\n");
                        continue;
                    }
                    auto stop = std::make_shared<std::atomic_bool>(false);
                    stops.emplace(rid, stop);
                    pending.push_back({std::move(rid), std::move(line), std::move(stop)});
                    changed.notify_one();
                }
            }
        } catch (...) {
            std::fprintf(stderr, "qwen4: batch input failed\n");
        }
        std::lock_guard lock(mutex);
        closed = true;
        for (auto& [id, stop] : stops) stop->store(true);
        changed.notify_one();
    });

    auto release = [&](const std::string& rid) {
        std::lock_guard lock(mutex);
        stops.erase(rid);
    };
    int jobs = 0;
    int prefill_cursor = 0;
    for (;;) {
        while (jobs < active) {
            Command cmd;
            {
                std::unique_lock lock(mutex);
                if (!jobs) changed.wait(lock, [&] { return closed || !pending.empty(); });
                if (closed || pending.empty()) break;
                cmd = std::move(pending.front());
                pending.pop_front();
            }
            if (*cmd.stop) {
                write_line("DONE", cmd.rid, "0 0 0 0 cancel 0 0 0");
                release(cmd.rid);
                continue;
            }
            try {
                auto req = prototype.parse(cmd.line);
                prototype.prepare(req);
                const int slot = bind(req);
                auto generation = resident[slot].session->generate(std::move(req), *cmd.stop, true, cmd.rid, slot);
                running[slot].emplace(Job{std::move(cmd), std::move(generation)});
                ++jobs;
            } catch (const std::exception& e) {
                write_line("ERR", cmd.rid, "%s", e.what());
                release(cmd.rid);
            }
        }
        if (!jobs) break;
        rows.clear();
        bool prefilled = false;
        for (int offset = 0; offset < active; ++offset) {
            const int slot = (prefill_cursor + offset) % active;
            auto& job = running[slot];
            if (!job) continue;
            const auto before = job->generation.task.promise().row;
            if (before.token < 0 && prefilled && !*job->command.stop) continue;
            try {
                gpu.select_slot(slot);
                job->generation.advance();
                if (job->generation.task.done()) {
                    release(job->command.rid);
                    job.reset();
                    --jobs;
                } else {
                    if (before.token < 0) prefilled = true;
                    auto row = job->generation.task.promise().row;
                    if (row.token >= 0) rows.push_back(row);
                }
            } catch (const std::exception& e) {
                write_line("ERR", job->command.rid, "%s", e.what());
                release(job->command.rid);
                job.reset();
                forget(slot);
                --jobs;
            }
        }
        prefill_cursor = (prefill_cursor + 1) % active;
        rows.erase(std::remove_if(rows.begin(), rows.end(), [&](const auto& row) {
            return running[row.slot]->command.stop->load();
        }), rows.end());
        if (!rows.empty()) {
            try {
                gpu.decode_batch(rows);
            } catch (const std::exception& e) {
                // A failed layer can have advanced mutable state in any row of this step.
                for (const auto& row : rows) {
                    auto& job = running[row.slot];
                    write_line("ERR", job->command.rid, "%s", e.what());
                    release(job->command.rid);
                    job.reset();
                    forget(row.slot);
                    --jobs;
                }
            }
        }
    }
    reader.join();
}

} // namespace

int run(const std::string& path, const std::string& draft_path, const std::string& tokens, int generate,
        int context, bool serve, const std::vector<int>& eos, const std::vector<std::string>& lora_args) {
    try {
        if (!env_flag("TINTERO_QWEN4_CPU_REF")) {
            configure_cuda_sync_mode();
        }
        const bool live_lora = serve && env_flag("TINTERO_QWEN4_LIVE_LORA");
        if (live_lora && !lora_args.empty())
            throw std::invalid_argument("live LoRA requires a base model without startup --lora");
        size_t lora_cache_budget = size_t(256) << 20;
        if (live_lora) {
            if (const char* value = std::getenv("TINTERO_QWEN4_LORA_CACHE_MIB")) {
                const int mib = parse_int(value);
                if (mib < 0 || mib > 16384) throw std::invalid_argument("LoRA cache budget must be 0..16384 MiB");
                lora_cache_budget = size_t(mib) << 20;
            }
        }
        Weights weights(path, draft_path, lora_args);
        const int64_t trained_context = weights.integer("qwen4exp.context_length");
        if (context > trained_context) throw std::invalid_argument("requested context exceeds Qwen4 model context");
        const int requested = env_int("TINTERO_QWEN4_BATCH", 1, 8);
        const int park_mib = env_int("TINTERO_QWEN4_SLOT_PARK_MIB", 0, 65536);
        const int slots = env_int("TINTERO_QWEN4_CACHE_SLOTS", requested, 32);
        const char* projection = std::getenv("QWEN4_ABLATE_VEC");
        const bool multi_requested = serve && (requested > 1 || (park_mib && slots > 1));
        const bool batch_enabled = multi_requested && !live_lora && !(projection && *projection);
        const bool enable_mtp = !draft_path.empty() ||
            (!batch_enabled && env_flag_default_on("TINTERO_QWEN4_MTP"));
        const bool use_cpu_ref = env_flag("TINTERO_QWEN4_CPU_REF");
        std::unique_ptr<GpuModel> gpu_model;
        std::unique_ptr<Model> cpu_model;
        if (use_cpu_ref) {
            cpu_model = std::make_unique<Model>(weights);
        } else {
            gpu_model = std::make_unique<GpuModel>(weights, context, enable_mtp);
        }
        Session session{weights, gpu_model.get(), cpu_model.get(), context, eos};
        session.live_lora = live_lora;
        session.lora_cache_budget = lora_cache_budget;
        if (const char* v = std::getenv("TINTERO_QWEN4_PREFIX_PARK_MIB")) {
            const int mib = parse_int(v);
            if (mib < 0 || mib > 16384) throw std::invalid_argument("TINTERO_QWEN4_PREFIX_PARK_MIB must be 0..16384");
            session.prefix_park_budget = size_t(mib) << 20;
        }
        if (const char* adir = std::getenv("TINTERO_QWEN4_ANCHOR_DIR"); adir && adir[0] != '\0' && gpu_model) {
            session.anchor_disk_dir = adir;
            if (const char* amax = std::getenv("TINTERO_QWEN4_ANCHOR_DISK_MAX"); amax && amax[0] != '\0') {
                const int n = parse_int(amax);
                if (n >= 0 && n <= 64) session.anchor_disk_max = static_cast<size_t>(n);
            }
            auto hash_file_ends = [](const std::string& fpath, uint64_t& h) {
                auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
                std::error_code ec;
                const auto fsz = std::filesystem::file_size(fpath, ec);
                if (ec) return;
                mix(uint64_t(fsz));
                std::ifstream f(fpath, std::ios::binary);
                if (!f) return;
                char buf[65536];
                const size_t head_n = static_cast<size_t>(std::min<uint64_t>(fsz, sizeof(buf)));
                if (head_n && f.read(buf, static_cast<std::streamsize>(head_n))) {
                    for (size_t i = 0; i < head_n; i += 8) {
                        uint64_t w = 0;
                        std::memcpy(&w, buf + i, std::min<size_t>(8, head_n - i));
                        mix(w);
                    }
                }
                if (fsz > sizeof(buf)) {
                    f.seekg(static_cast<std::streamoff>(fsz - sizeof(buf)), std::ios::beg);
                    if (f.read(buf, sizeof(buf))) {
                        for (size_t i = 0; i < sizeof(buf); i += 8) {
                            uint64_t w = 0;
                            std::memcpy(&w, buf + i, 8);
                            mix(w);
                        }
                    }
                }
            };
            uint64_t sig = gpu_model->prefix_compat_signature();
            hash_file_ends(path, sig);
            if (!draft_path.empty()) hash_file_ends(draft_path, sig);
            for (const auto& la : lora_args) {
                for (unsigned char ch : la) { sig ^= ch; sig *= 1099511628211ULL; }
            }
            session.anchor_disk_sig = sig;
        }
        std::fprintf(stderr, "tintero: native Qwen4 CUDA (%s), %lld transformer blocks, ctx=%d\n",
                     use_cpu_ref ? "cpu-ref" : "gpu-resident",
                     static_cast<long long>(weights.integer("qwen4exp.block_count")), context);
        if (serve) {
            if (session.eos.empty()) session.eos.push_back(static_cast<int>(weights.integer("tokenizer.ggml.eos_token_id")));
            if (batch_enabled && gpu_model && !gpu_model->has_draft()) {
                const int active = gpu_model->configure_slots(requested);
                const int cached = env_flag("TINTERO_QWEN4_PREFIX") && park_mib ? std::max(active, slots) : active;
                std::fprintf(stderr, "qwen4: active_slots=%d requested=%d cache_slots=%d slot_park_mib=%d; embedded MTP disabled\n",
                             active, requested, cached, cached > active ? park_mib : 0);
                serve_batch(session, std::cin, active, cached, cached > active ? park_mib : 0);
            } else {
                if (multi_requested)
                    std::fprintf(stderr, "qwen4: active_slots=1; CPU reference, live LoRA, block projection and explicit drafters use serial generation\n");
                ik2_metal::serve(session, std::cin);
            }
        } else {
            Request req;
            req.prompt = token_ids(tokens);
            req.limit = generate;
            req.stops = eos;
            const std::atomic_bool stop{false};
            session.prepare(req);
            auto generation = session.generate(std::move(req), stop, false);
            generation.advance();
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "tintero: %s\n", e.what());
        return 1;
    }
}

} // namespace qwen4
