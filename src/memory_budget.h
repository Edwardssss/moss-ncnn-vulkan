// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "runtime.h"

#include <cstdint>
#include <string>

namespace moss
{
struct MemoryPlan
{
    uint64_t text_encoder_ram = 0;
    uint64_t text_encoder_vram = 0;
    uint64_t text_encoder_vram_weight_limit = 0;
    uint64_t dit_ram = 0;
    uint64_t dit_vram = 0;
    uint64_t dit_vram_weight_limit = 0;
    uint64_t vae_ram = 0;
    uint64_t vae_vram = 0;
    uint64_t ram_budget = 0;
    uint64_t vram_budget = 0;
    bool stream_text_encoder_weights = true;
    bool stream_dit_weights = true;
    bool tile_vae = true;
};

bool build_memory_plan(std::string& error, const RuntimeConfig& config, const MemorySnapshot& memory,
    int width, int height, MemoryPlan& plan);
}
