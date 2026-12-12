#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <istream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace qwen4 {

struct ImageRows {
    int first, count;
    std::vector<float> values;
};

struct VisionPrompt {
    std::vector<ImageRows> images;
    std::vector<std::array<int, 3>> positions;
};

// SVE1 stores one rectangular, spatially merged grid per picture in prompt order.
// Token offsets index KV and PLE history; only the rotary coordinates compress.
inline VisionPrompt read_images(std::istream& in, const std::vector<int>& ids, int limit, int width) {
    constexpr int start = 248053, end = 248054, pad = 248056;
    VisionPrompt plan;
    int pos = 0;
    for (size_t i = 0; i < ids.size();) {
        if (ids[i] != pad) {
            plan.positions.push_back({pos, pos, pos});
            ++i;
            ++pos;
            continue;
        }
        std::array<int32_t, 5> h{};
        if (!in.read(reinterpret_cast<char*>(h.data()), sizeof(h)) || h[0] != 0x31455653 ||
            h[1] <= 0 || h[2] <= 0 || h[3] <= 0 || int64_t(h[2]) * h[3] != h[1] || h[4] != width)
            throw std::invalid_argument("invalid Qwen4 SVE1 image grid or embedding width");
        const size_t count = h[1];
        if (!i || ids[i - 1] != start || count >= ids.size() - i || ids[i + count] != end ||
            !std::all_of(ids.begin() + i, ids.begin() + i + count, [](int id) { return id == pad; }))
            throw std::invalid_argument("image grid does not match Qwen4 image tokens");
        ImageRows image{static_cast<int>(i), h[1], std::vector<float>(count * width)};
        if (!in.read(reinterpret_cast<char*>(image.values.data()), image.values.size() * sizeof(float)) ||
            !std::all_of(image.values.begin(), image.values.end(), [](float v) { return std::isfinite(v); }))
            throw std::invalid_argument("invalid Qwen4 image embeddings");
        for (int y = 0; y < h[3]; ++y)
            for (int x = 0; x < h[2]; ++x)
                plan.positions.push_back({pos, pos + y, pos + x});
        pos += std::max(h[2], h[3]);
        i += count;
        plan.images.push_back(std::move(image));
    }
    if (plan.images.empty() || in.peek() != std::char_traits<char>::eof())
        throw std::invalid_argument("image record count does not match prompt");
    for (int i = 0; i < limit + 16; ++i, ++pos)
        plan.positions.push_back({pos, pos, pos});
    return plan;
}

} // namespace qwen4
