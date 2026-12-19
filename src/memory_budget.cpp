// SPDX-License-Identifier: Apache-2.0
#include "memory_budget.h"

#include <algorithm>

namespace moss
{
namespace
{
constexpr uint64_t kKiB = 1024ULL;
constexpr uint64_t kMiB = 1024ULL * 1024ULL;

struct PrecisionProfile
{
    uint64_t te_weights;
    uint64_t te_layer_bytes;
    uint64_t dit_weights;
    uint64_t dit_layer_bytes;
};

PrecisionProfile profile_for(PrecisionMode precision)
{
    switch (precision)
    {
    case PrecisionMode::BF16:
        return { 18432ULL * kMiB, 576ULL * kMiB, 10445ULL * kMiB, 249ULL * kMiB };
    case PrecisionMode::INT8:
        return { 10035ULL * kMiB, 314ULL * kMiB, 5530ULL * kMiB, 132ULL * kMiB };
    case PrecisionMode::Q4:
        return { 6144ULL * kMiB, 192ULL * kMiB, 3072ULL * kMiB, 73ULL * kMiB };
    }
    return { 18432ULL * kMiB, 576ULL * kMiB, 10445ULL * kMiB, 249ULL * kMiB };
}
}

bool build_memory_plan(std::string& error, const RuntimeConfig& config, const MemorySnapshot& memory,
    int width, int height, MemoryPlan& plan)
{
    if (width <= 0 || height <= 0 || (width % 16) != 0 || (height % 16) != 0)
    {
        error = "output dimensions must be positive multiples of 16";
        return false;
    }

    plan = {};
    plan.ram_budget = config.ram_budget > 0
        ? config.ram_budget
        : (memory.ram_available > 0 ? (memory.ram_available * 9) / 10 : 0);
    plan.vram_budget = config.vram_budget > 0
        ? config.vram_budget
        : (memory.vram_available > 0 ? (memory.vram_available * 9) / 10 : 0);

    const uint64_t planning_vram = plan.vram_budget > 0 ? plan.vram_budget : 4608ULL * kMiB;
    const PrecisionProfile prof = profile_for(config.precision);

    // Stage 1: Qwen3.5-9B Text Encoder (32 layers, serial prefill, released before DiT)
    const uint64_t te_workspace_vram = 1024ULL * kMiB;
    const uint64_t te_min_weight_vram = prof.te_layer_bytes * 2;
    plan.text_encoder_ram = prof.te_weights + 1024ULL * kMiB;
    if (plan.ram_budget > 0 && plan.text_encoder_ram > plan.ram_budget && config.ram_budget == 0)
        plan.text_encoder_ram = std::max<uint64_t>(te_min_weight_vram + uint64_t(1024) * kMiB, plan.ram_budget);

    if (prof.te_weights + te_workspace_vram <= planning_vram)
    {
        plan.stream_text_encoder_weights = false;
        plan.text_encoder_vram_weight_limit = prof.te_weights;
        plan.text_encoder_vram = prof.te_weights + te_workspace_vram;
    }
    else
    {
        plan.stream_text_encoder_weights = true;
        const uint64_t avail = planning_vram > te_workspace_vram ? planning_vram - te_workspace_vram : 0;
        plan.text_encoder_vram_weight_limit = std::min(prof.te_weights, std::max(avail, te_min_weight_vram));
        plan.text_encoder_vram = plan.text_encoder_vram_weight_limit + te_workspace_vram;
    }

    // Stage 2: MOSS-Image 5B DiT (42 layers, single-stream)
    const uint64_t latent_tokens = static_cast<uint64_t>(width / 16) * static_cast<uint64_t>(height / 16);
    const uint64_t dit_workspace_vram = 512ULL * kMiB + latent_tokens * 256ULL * kKiB;
    const uint64_t dit_min_weight_vram = prof.dit_layer_bytes * 2;
    plan.dit_ram = prof.dit_weights + 512ULL * kMiB + latent_tokens * 64ULL * kKiB;

    if (prof.dit_weights + dit_workspace_vram <= planning_vram)
    {
        plan.stream_dit_weights = false;
        plan.dit_vram_weight_limit = prof.dit_weights;
        plan.dit_vram = prof.dit_weights + dit_workspace_vram;
    }
    else
    {
        plan.stream_dit_weights = true;
        const uint64_t avail = planning_vram > dit_workspace_vram ? planning_vram - dit_workspace_vram : 0;
        plan.dit_vram_weight_limit = std::min(prof.dit_weights, std::max(avail, dit_min_weight_vram));
        plan.dit_vram = plan.dit_vram_weight_limit + dit_workspace_vram;
    }

    // Stage 3: FLUX.2 VAE Decoder (~340 MiB weights, stride 16)
    const uint64_t pixels = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
    const uint64_t vae_weights = 340ULL * kMiB;
    const uint64_t untiled_workspace = 256ULL * kMiB + pixels * 512ULL;
    const uint64_t tiled_workspace = 1280ULL * kMiB;

    plan.vae_ram = 384ULL * kMiB + pixels * 3ULL * sizeof(float);
    plan.tile_vae = (width > 512 || height > 512) || (vae_weights + untiled_workspace > planning_vram);
    plan.vae_vram = vae_weights + (plan.tile_vae ? tiled_workspace : untiled_workspace);

    if (!check_ram_headroom(error, config.ram_budget, plan.dit_ram, "DiT"))
        return false;

    if (config.vram_budget > 0 && plan.dit_vram > config.vram_budget)
    {
        error = "DiT minimum streaming workspace exceeds configured VRAM budget";
        return false;
    }

    return true;
}
}
