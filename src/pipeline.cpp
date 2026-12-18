// SPDX-License-Identifier: Apache-2.0
#include "pipeline.h"

#include "image_io.h"
#include "layout_compiler.h"
#include "memory_budget.h"
#include "text_encoder.h"
#include "tokenizer.h"
#include "transformer.h"
#include "vae.h"

#include <mat.h>

#include <chrono>
#include <cstdio>

namespace moss
{
bool generate(std::string& error, const RuntimeConfig& config, const GenerateRequest& request)
{
    MemorySnapshot memory = query_memory(error, nullptr);
    if (!error.empty())
        return false;

    MemoryPlan plan;
    if (!build_memory_plan(error, config, memory, request.width, request.height, plan))
        return false;

    if (config.estimate_memory)
    {
        std::fprintf(stdout,
            "Memory plan (%dx%d):\n"
            "  Text Encoder: RAM %.2f GiB, VRAM %.2f GiB\n"
            "  DiT (5B):     RAM %.2f GiB, VRAM %.2f GiB (streaming=%s)\n"
            "  VAE (FLUX.2): RAM %.2f GiB, VRAM %.2f GiB (tiled=%s)\n",
            request.width, request.height,
            static_cast<double>(plan.text_encoder_ram) / (1024.0 * 1024.0 * 1024.0),
            static_cast<double>(plan.text_encoder_vram) / (1024.0 * 1024.0 * 1024.0),
            static_cast<double>(plan.dit_ram) / (1024.0 * 1024.0 * 1024.0),
            static_cast<double>(plan.dit_vram) / (1024.0 * 1024.0 * 1024.0),
            plan.stream_dit_weights ? "on" : "off",
            static_cast<double>(plan.vae_ram) / (1024.0 * 1024.0 * 1024.0),
            static_cast<double>(plan.vae_vram) / (1024.0 * 1024.0 * 1024.0),
            plan.tile_vae ? "on" : "off");
        return true;
    }

    std::string compiled_prompt;
    if (!compile_layout_prompt(error, request.prompt, request.layout_json, compiled_prompt))
        return false;

    Tokenizer tokenizer;
    if (!tokenizer.load(error, config.model))
        return false;

    std::vector<int32_t> cond_ids;
    if (!tokenizer.encode_chat(error, compiled_prompt, true, cond_ids, kTextEncoderMaxTokens))
        return false;

    std::vector<int32_t> uncond_ids;
    if (request.guidance_scale != 1.0f)
    {
        if (!tokenizer.encode_chat(error, request.negative_prompt, true, uncond_ids, kTextEncoderMaxTokens))
            return false;
    }

    ncnn::Mat cond_embeddings;
    ncnn::Mat uncond_embeddings;
    {
        const auto t0 = std::chrono::steady_clock::now();
        TextEncoder encoder;
        if (!uncond_ids.empty())
        {
            std::vector<ncnn::Mat> batch_embeddings;
            if (!encoder.encode_batch(error, config, { cond_ids, uncond_ids }, batch_embeddings)
                || batch_embeddings.size() != 2)
                return false;
            cond_embeddings = std::move(batch_embeddings[0]);
            uncond_embeddings = std::move(batch_embeddings[1]);
        }
        else
        {
            if (!encoder.encode(error, config, cond_ids, cond_embeddings))
                return false;
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stdout, "Stage 1 (Text Encoder) completed in %.2fs (PeakRAM=%.2f GiB)\n",
            sec, static_cast<double>(process_peak_ram()) / (1024.0 * 1024.0 * 1024.0));
        std::fflush(stdout);
    }

    ncnn::Mat latents;
    {
        const auto t0 = std::chrono::steady_clock::now();
        DitRunner dit;
        if (!dit.denoise(error, config, request, cond_embeddings, uncond_embeddings, latents))
            return false;
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stdout, "Stage 2 (DiT) completed in %.2fs (PeakRAM=%.2f GiB)\n",
            sec, static_cast<double>(process_peak_ram()) / (1024.0 * 1024.0 * 1024.0));
        std::fflush(stdout);
    }

    ncnn::Mat rgb_image;
    {
        const auto t0 = std::chrono::steady_clock::now();
        if (!decode_image(error, config, latents, rgb_image))
            return false;
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stdout, "Stage 3 (FLUX.2 VAE) completed in %.2fs (PeakRAM=%.2f GiB)\n",
            sec, static_cast<double>(process_peak_ram()) / (1024.0 * 1024.0 * 1024.0));
        std::fflush(stdout);
    }

    return write_image(error, request.output, rgb_image);
}
}
