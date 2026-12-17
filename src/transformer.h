// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "pipeline.h"
#include "runtime.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ncnn
{
class Mat;
class VulkanDevice;
}

namespace moss
{
struct DitBlockWeights
{
    std::vector<float> norm1;
    std::vector<float> norm2;
    std::vector<float> q_norm;
    std::vector<float> k_norm;
    std::vector<uint16_t> q;
    std::vector<uint16_t> k;
    std::vector<uint16_t> v;
    std::vector<uint16_t> o;
    std::vector<uint16_t> ffn_up_gate;
    std::vector<uint16_t> ffn_down;
};

// Unit-testable operator helpers matching pipeline_moss_image.py.
void rmsnorm_cpu(const float* x, const float* weight, float* y, int rows, int dim, float eps = 1e-6f);
void situ_cpu(const float* hidden, const float* gate, float* out, size_t count);
void compute_rope_4d(int height, int width, int text_length, int head_dim, float rope_base, ncnn::Mat& cos_cache,
    ncnn::Mat& sin_cache);
bool single_block_forward(std::string& error, ncnn::VulkanDevice* vkdev, bool use_bf16,
    const DitBlockWeights& weights, const ncnn::Mat& x, const ncnn::Mat& cos_cache, const ncnn::Mat& sin_cache,
    const ncnn::Mat& modulation, ncnn::Mat& out);
bool bench_dit_layer_2k(std::string& error, const std::string& model_dir);

class DitRunner
{
public:
    bool denoise(std::string& error, const RuntimeConfig& config, const GenerateRequest& request,
        const ncnn::Mat& cond_embeddings, const ncnn::Mat& uncond_embeddings, ncnn::Mat& latents);

    bool forward_single(std::string& error, const RuntimeConfig& config, const ncnn::Mat& hidden_states,
        float timestep, const ncnn::Mat& encoder_hidden_states, const std::vector<int>& skip_layers,
        ncnn::Mat& out_velocity);
};
}
