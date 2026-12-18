// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <vector>

namespace ncnn
{
class Mat;
}

namespace moss
{
struct TileRect
{
    int x0 = 0;
    int y0 = 0;
    int x1 = 0;
    int y1 = 0;
};

std::vector<TileRect> plan_vae_tiles(int latent_width, int latent_height, int tile_size, int overlap);

void blend_vae_tile(ncnn::Mat& accum, ncnn::Mat& weight_accum, const ncnn::Mat& tile_rgb,
    const TileRect& rect, int latent_width, int latent_height, int overlap, int scale);

bool finalize_vae_tiles(const ncnn::Mat& accum, const ncnn::Mat& weight_accum, ncnn::Mat& rgb_image);
}
