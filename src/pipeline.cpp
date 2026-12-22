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
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>

namespace moss
{
namespace
{
constexpr uint32_t kUncondCacheMagic = 0x4D535445u; // "MSTE"
constexpr uint32_t kUncondCacheVersion = 1u;

uint64_t hash_uncond_key(const std::string& model_dir, const std::vector<int32_t>& token_ids)
{
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](const void* data, size_t len) {
        const auto* bytes = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < len; ++i)
        {
            h ^= static_cast<uint64_t>(bytes[i]);
            h *= 1099511628211ULL;
        }
    };
    mix(model_dir.data(), model_dir.size());
    mix(token_ids.data(), token_ids.size() * sizeof(int32_t));
    return h;
}

std::string uncond_cache_path(const std::string& model_dir, uint64_t hash)
{
    std::ostringstream oss;
    oss << model_dir << "/.moss_uncond_" << std::hex << hash << ".bin";
    return oss.str();
}

bool load_uncond_cache(const std::string& path, uint64_t expected_hash, ncnn::Mat& out)
{
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open())
        return false;
    uint32_t magic = 0;
    uint32_t version = 0;
    uint64_t hash = 0;
    int32_t w = 0;
    int32_t h = 0;
    if (!in.read(reinterpret_cast<char*>(&magic), sizeof(magic))
        || !in.read(reinterpret_cast<char*>(&version), sizeof(version))
        || !in.read(reinterpret_cast<char*>(&hash), sizeof(hash))
        || !in.read(reinterpret_cast<char*>(&w), sizeof(w))
        || !in.read(reinterpret_cast<char*>(&h), sizeof(h)))
        return false;
    if (magic != kUncondCacheMagic || version != kUncondCacheVersion || hash != expected_hash || w <= 0 || h <= 0)
        return false;
    out.create(w, h, sizeof(float));
    if (out.empty())
        return false;
    const size_t bytes = static_cast<size_t>(w) * static_cast<size_t>(h) * sizeof(float);
    if (!in.read(static_cast<char*>(out.data), static_cast<std::streamsize>(bytes)))
    {
        out.release();
        return false;
    }
    return true;
}

void save_uncond_cache(const std::string& path, uint64_t hash, const ncnn::Mat& mat)
{
    if (mat.empty() || mat.dims != 2 || mat.elemsize != sizeof(float))
        return;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.is_open())
        return;
    const uint32_t magic = kUncondCacheMagic;
    const uint32_t version = kUncondCacheVersion;
    const int32_t w = mat.w;
    const int32_t h = mat.h;
    const size_t bytes = static_cast<size_t>(w) * static_cast<size_t>(h) * sizeof(float);
    out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    out.write(reinterpret_cast<const char*>(&version), sizeof(version));
    out.write(reinterpret_cast<const char*>(&hash), sizeof(hash));
    out.write(reinterpret_cast<const char*>(&w), sizeof(w));
    out.write(reinterpret_cast<const char*>(&h), sizeof(h));
    out.write(static_cast<const char*>(mat.data), static_cast<std::streamsize>(bytes));
}
} // namespace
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
            const uint64_t uncond_hash = hash_uncond_key(config.model, uncond_ids);
            const std::string cache_file = uncond_cache_path(config.model, uncond_hash);
            if (load_uncond_cache(cache_file, uncond_hash, uncond_embeddings))
            {
                std::fprintf(stdout, "Stage 1: uncond embedding cache hit\n");
                std::fflush(stdout);
                if (!encoder.encode(error, config, cond_ids, cond_embeddings))
                    return false;
            }
            else
            {
                std::vector<ncnn::Mat> batch_embeddings;
                if (!encoder.encode_batch(error, config, { cond_ids, uncond_ids }, batch_embeddings)
                    || batch_embeddings.size() != 2)
                    return false;
                cond_embeddings = std::move(batch_embeddings[0]);
                uncond_embeddings = std::move(batch_embeddings[1]);
                save_uncond_cache(cache_file, uncond_hash, uncond_embeddings);
            }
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
