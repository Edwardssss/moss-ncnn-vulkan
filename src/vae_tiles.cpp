// SPDX-License-Identifier: Apache-2.0
#include "vae_tiles.h"

#include <mat.h>

#include <algorithm>
#include <cmath>

namespace moss
{
namespace
{
constexpr float kPi = 3.14159265358979323846f;

float tile_feather_weight(int pos, int tile_len, bool blend_start, bool blend_end, int blend_px)
{
    if (blend_px <= 0)
        return 1.0f;

    float w = 1.0f;
    if (blend_start && pos < blend_px)
    {
        const float t = (static_cast<float>(pos) + 0.5f) / static_cast<float>(blend_px);
        w *= 0.5f * (1.0f - std::cos(kPi * t));
    }
    if (blend_end && pos >= tile_len - blend_px)
    {
        const float t = (static_cast<float>(tile_len - pos) - 0.5f) / static_cast<float>(blend_px);
        w *= 0.5f * (1.0f - std::cos(kPi * t));
    }
    return std::max(w, 1e-4f);
}
}

std::vector<TileRect> plan_vae_tiles(int latent_width, int latent_height, int tile_size, int overlap)
{
    std::vector<TileRect> tiles;
    if (latent_width <= 0 || latent_height <= 0 || tile_size <= 0)
        return tiles;

    const int stride = std::max(1, tile_size - overlap);
    for (int y = 0; y < latent_height; y += stride)
    {
        const int y1 = std::min(latent_height, y + tile_size);
        const int y0 = std::max(0, y1 - tile_size);
        for (int x = 0; x < latent_width; x += stride)
        {
            const int x1 = std::min(latent_width, x + tile_size);
            const int x0 = std::max(0, x1 - tile_size);
            tiles.push_back({x0, y0, x1, y1});
            if (x1 == latent_width)
                break;
        }
        if (y1 == latent_height)
            break;
    }
    return tiles;
}

void blend_vae_tile(ncnn::Mat& accum, ncnn::Mat& weight_accum, const ncnn::Mat& tile_rgb,
    const TileRect& rect, int latent_width, int latent_height, int overlap, int scale)
{
    const int tile_w = (rect.x1 - rect.x0) * scale;
    const int tile_h = (rect.y1 - rect.y0) * scale;
    const int dst_x0 = rect.x0 * scale;
    const int dst_y0 = rect.y0 * scale;
    const int blend_px = overlap * scale;
    const bool blend_left = rect.x0 > 0;
    const bool blend_right = rect.x1 < latent_width;
    const bool blend_top = rect.y0 > 0;
    const bool blend_bottom = rect.y1 < latent_height;

    std::vector<float> wx(static_cast<size_t>(tile_w));
    for (int tx = 0; tx < tile_w; tx++)
        wx[static_cast<size_t>(tx)] = tile_feather_weight(tx, tile_w, blend_left, blend_right, blend_px);

    for (int ty = 0; ty < tile_h; ty++)
    {
        const float wy = tile_feather_weight(ty, tile_h, blend_top, blend_bottom, blend_px);
        const int py = dst_y0 + ty;
        float* w_row = weight_accum.row(py) + dst_x0;
        const float* src0 = tile_rgb.channel(0).row(ty);
        const float* src1 = tile_rgb.channel(1).row(ty);
        const float* src2 = tile_rgb.channel(2).row(ty);
        float* dst0 = accum.channel(0).row(py) + dst_x0;
        float* dst1 = accum.channel(1).row(py) + dst_x0;
        float* dst2 = accum.channel(2).row(py) + dst_x0;
        for (int tx = 0; tx < tile_w; tx++)
        {
            const float w = wx[static_cast<size_t>(tx)] * wy;
            w_row[tx] += w;
            dst0[tx] += src0[tx] * w;
            dst1[tx] += src1[tx] * w;
            dst2[tx] += src2[tx] * w;
        }
    }
}

bool finalize_vae_tiles(const ncnn::Mat& accum, const ncnn::Mat& weight_accum, ncnn::Mat& rgb_image)
{
    if (accum.empty() || weight_accum.empty() || accum.c != 3 || accum.w != weight_accum.w || accum.h != weight_accum.h)
        return false;

    rgb_image.create(accum.w, accum.h, 3, static_cast<size_t>(4u));
    if (rgb_image.empty())
        return false;

    for (int y = 0; y < accum.h; y++)
    {
        const float* w_row = weight_accum.row(y);
        for (int c = 0; c < 3; c++)
        {
            const float* src = accum.channel(c).row(y);
            float* dst = rgb_image.channel(c).row(y);
            for (int x = 0; x < accum.w; x++)
            {
                const float w = w_row[x];
                if (w <= 0.0f || !std::isfinite(src[x]))
                    return false;
                const float v = (src[x] / w) * 0.5f + 0.5f;
                dst[x] = std::max(0.0f, std::min(1.0f, v));
            }
        }
    }
    return true;
}
}
