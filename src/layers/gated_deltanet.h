// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <layer.h>

#include <string>

namespace moss
{
// Standalone RMSNorm for unit testing and direct CPU execution.
// When add_one is true, applies Qwen3.5-style (1.0f + weight) scaling.
bool rms_norm_forward(std::string& error, const ncnn::Mat& input, const ncnn::Mat& weight, float eps, bool add_one,
    ncnn::Mat& output);

// Standalone RMSNormGated: rms_norm(input, weight, eps) * silu(gate).
bool rms_norm_gated_forward(std::string& error, const ncnn::Mat& input, const ncnn::Mat& gate,
    const ncnn::Mat& weight, float eps, ncnn::Mat& output);

// Standalone GatedDeltaNet forward pass for unit testing and direct CPU execution.
// Shapes (ncnn::Mat w = inner/feature dim, h = seq_len):
//   qkv:         (qkv_dim, seq_len) where qkv_dim = (2 * num_qk_heads + num_v_heads) * head_dim
//   z:           (num_v_heads * head_dim, seq_len)
//   a:           (num_v_heads, seq_len)
//   b:           (num_v_heads, seq_len)
//   conv_weight: (conv_kernel, qkv_dim)
//   a_log:       (num_v_heads)
//   dt_bias:     (num_v_heads)
//   norm_weight: (head_dim)
//   output:      (num_v_heads * head_dim, seq_len)
bool gated_deltanet_forward(std::string& error, const ncnn::Mat& qkv, const ncnn::Mat& z, const ncnn::Mat& a,
    const ncnn::Mat& b, const ncnn::Mat& conv_weight, const ncnn::Mat& a_log, const ncnn::Mat& dt_bias,
    const ncnn::Mat& norm_weight, int num_qk_heads, int num_v_heads, int head_dim, int conv_kernel,
    float rms_norm_eps, ncnn::Mat& output);

// Custom ncnn layer for Qwen3.5-9B Gated DeltaNet linear recurrent attention.
class GatedDeltaNet : public ncnn::Layer
{
public:
    GatedDeltaNet();

    int load_param(const ncnn::ParamDict& pd) override;
    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs,
        const ncnn::Option& opt) const override;

    int num_qk_heads = 16;
    int num_v_heads = 32;
    int head_dim = 128;
    int conv_kernel = 4;
    float rms_norm_eps = 1e-6f;
};
}
