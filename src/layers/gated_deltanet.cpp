// SPDX-License-Identifier: Apache-2.0
#include "layers/gated_deltanet.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace moss
{
namespace
{
inline float silu_f32(float x)
{
    return x / (1.0f + std::exp(-x));
}

inline float sigmoid_f32(float x)
{
    return 1.0f / (1.0f + std::exp(-x));
}

inline float softplus_f32(float x)
{
    if (x > 20.0f)
        return x;
    return std::log1p(std::exp(x));
}
}

bool rms_norm_forward(std::string& error, const ncnn::Mat& input, const ncnn::Mat& weight, float eps, bool add_one,
    ncnn::Mat& output)
{
    if (input.empty() || input.dims != 2 || input.elemsize != sizeof(float))
    {
        error = "rms_norm_forward: input must be a non-empty 2D FP32 Mat";
        return false;
    }
    if (weight.empty() || weight.w != input.w || weight.elemsize != sizeof(float))
    {
        error = "rms_norm_forward: weight must be FP32 with size matching input.w";
        return false;
    }

    const int dim = input.w;
    const int rows = input.h;
    output.create(dim, rows, sizeof(float));
    if (output.empty())
    {
        error = "rms_norm_forward: failed to allocate output Mat";
        return false;
    }

    const float* w_ptr = weight;
    for (int r = 0; r < rows; r++)
    {
        const float* in_row = input.row(r);
        float* out_row = output.row(r);

        double sq_sum = 0.0;
        for (int i = 0; i < dim; i++)
            sq_sum += static_cast<double>(in_row[i]) * static_cast<double>(in_row[i]);

        const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq_sum / static_cast<double>(dim)) + eps);
        if (add_one)
        {
            for (int i = 0; i < dim; i++)
                out_row[i] = in_row[i] * inv_rms * (1.0f + w_ptr[i]);
        }
        else
        {
            for (int i = 0; i < dim; i++)
                out_row[i] = in_row[i] * inv_rms * w_ptr[i];
        }
    }

    return true;
}

bool rms_norm_gated_forward(std::string& error, const ncnn::Mat& input, const ncnn::Mat& gate,
    const ncnn::Mat& weight, float eps, ncnn::Mat& output)
{
    if (input.empty() || input.dims != 2 || input.elemsize != sizeof(float))
    {
        error = "rms_norm_gated_forward: input must be a non-empty 2D FP32 Mat";
        return false;
    }
    if (gate.empty() || gate.w != input.w || gate.h != input.h || gate.elemsize != sizeof(float))
    {
        error = "rms_norm_gated_forward: gate shape must match input";
        return false;
    }
    if (weight.empty() || weight.w <= 0 || (input.w % weight.w) != 0 || weight.elemsize != sizeof(float))
    {
        error = "rms_norm_gated_forward: weight size must divide input.w";
        return false;
    }

    const int total_dim = input.w;
    const int head_dim = weight.w;
    const int num_heads = total_dim / head_dim;
    const int rows = input.h;

    output.create(total_dim, rows, sizeof(float));
    if (output.empty())
    {
        error = "rms_norm_gated_forward: failed to allocate output Mat";
        return false;
    }

    const float* w_ptr = weight;
    for (int r = 0; r < rows; r++)
    {
        const float* in_row = input.row(r);
        const float* g_row = gate.row(r);
        float* out_row = output.row(r);

        for (int h = 0; h < num_heads; h++)
        {
            const float* in_h = in_row + h * head_dim;
            const float* g_h = g_row + h * head_dim;
            float* out_h = out_row + h * head_dim;

            double sq_sum = 0.0;
            for (int d = 0; d < head_dim; d++)
                sq_sum += static_cast<double>(in_h[d]) * static_cast<double>(in_h[d]);

            const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq_sum / static_cast<double>(head_dim)) + eps);
            for (int d = 0; d < head_dim; d++)
                out_h[d] = in_h[d] * inv_rms * w_ptr[d] * silu_f32(g_h[d]);
        }
    }

    return true;
}

bool gated_deltanet_forward(std::string& error, const ncnn::Mat& qkv, const ncnn::Mat& z, const ncnn::Mat& a,
    const ncnn::Mat& b, const ncnn::Mat& conv_weight, const ncnn::Mat& a_log, const ncnn::Mat& dt_bias,
    const ncnn::Mat& norm_weight, int num_qk_heads, int num_v_heads, int head_dim, int conv_kernel,
    float rms_norm_eps, ncnn::Mat& output)
{
    if (num_qk_heads <= 0 || num_v_heads <= 0 || head_dim <= 0 || conv_kernel <= 0)
    {
        error = "gated_deltanet_forward: invalid layer hyperparameters";
        return false;
    }
    if ((num_v_heads % num_qk_heads) != 0)
    {
        error = "gated_deltanet_forward: num_v_heads must be divisible by num_qk_heads";
        return false;
    }

    const int qk_dim = num_qk_heads * head_dim;
    const int v_dim = num_v_heads * head_dim;
    const int qkv_dim = 2 * qk_dim + v_dim;
    const int seq_len = qkv.h;

    if (qkv.empty() || qkv.dims != 2 || qkv.w != qkv_dim || seq_len <= 0 || qkv.elemsize != sizeof(float))
    {
        error = "gated_deltanet_forward: invalid qkv shape";
        return false;
    }
    if (z.empty() || z.dims != 2 || z.w != v_dim || z.h != seq_len || z.elemsize != sizeof(float))
    {
        error = "gated_deltanet_forward: invalid z shape";
        return false;
    }
    if (a.empty() || a.dims != 2 || a.w != num_v_heads || a.h != seq_len || a.elemsize != sizeof(float))
    {
        error = "gated_deltanet_forward: invalid a shape";
        return false;
    }
    if (b.empty() || b.dims != 2 || b.w != num_v_heads || b.h != seq_len || b.elemsize != sizeof(float))
    {
        error = "gated_deltanet_forward: invalid b shape";
        return false;
    }
    if (conv_weight.empty() || conv_weight.dims != 2 || conv_weight.w != conv_kernel || conv_weight.h != qkv_dim
        || conv_weight.elemsize != sizeof(float))
    {
        error = "gated_deltanet_forward: invalid conv_weight shape";
        return false;
    }
    if (a_log.empty() || a_log.w != num_v_heads || a_log.elemsize != sizeof(float))
    {
        error = "gated_deltanet_forward: invalid a_log shape";
        return false;
    }
    if (dt_bias.empty() || dt_bias.w != num_v_heads || dt_bias.elemsize != sizeof(float))
    {
        error = "gated_deltanet_forward: invalid dt_bias shape";
        return false;
    }
    if (norm_weight.empty() || norm_weight.w != head_dim || norm_weight.elemsize != sizeof(float))
    {
        error = "gated_deltanet_forward: invalid norm_weight shape";
        return false;
    }

    // 1. Causal depthwise 1D convolution + SiLU on qkv.
    ncnn::Mat conv_out(qkv_dim, seq_len, sizeof(float));
    if (conv_out.empty())
    {
        error = "gated_deltanet_forward: failed to allocate conv_out";
        return false;
    }

    for (int t = 0; t < seq_len; t++)
    {
        float* dst = conv_out.row(t);
        for (int c = 0; c < qkv_dim; c++)
        {
            const float* w_c = conv_weight.row(c);
            float sum = 0.0f;
            for (int k = 0; k < conv_kernel; k++)
            {
                const int src_t = t - (conv_kernel - 1 - k);
                if (src_t >= 0)
                    sum += qkv.row(src_t)[c] * w_c[k];
            }
            dst[c] = silu_f32(sum);
        }
    }

    // 2. L2-normalize q and k per head (eps = 1e-6) and scale q by 1 / sqrt(head_dim).
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const float l2_eps = 1e-6f;
    for (int t = 0; t < seq_len; t++)
    {
        float* row = conv_out.row(t);
        float* q_base = row;
        float* k_base = row + qk_dim;

        for (int h = 0; h < num_qk_heads; h++)
        {
            float* q_h = q_base + h * head_dim;
            float* k_h = k_base + h * head_dim;

            double q_sq = 0.0;
            double k_sq = 0.0;
            for (int d = 0; d < head_dim; d++)
            {
                q_sq += static_cast<double>(q_h[d]) * static_cast<double>(q_h[d]);
                k_sq += static_cast<double>(k_h[d]) * static_cast<double>(k_h[d]);
            }

            const float q_inv = (1.0f / std::sqrt(static_cast<float>(q_sq) + l2_eps)) * q_scale;
            const float k_inv = 1.0f / std::sqrt(static_cast<float>(k_sq) + l2_eps);
            for (int d = 0; d < head_dim; d++)
            {
                q_h[d] *= q_inv;
                k_h[d] *= k_inv;
            }
        }
    }

    // 3. Recurrent Delta-Rule state update in FP32, with GQA head expansion.
    ncnn::Mat attn_out(v_dim, seq_len, sizeof(float));
    if (attn_out.empty())
    {
        error = "gated_deltanet_forward: failed to allocate attn_out";
        return false;
    }

    const int head_repeat = num_v_heads / num_qk_heads;
    const float* a_log_ptr = a_log;
    const float* dt_bias_ptr = dt_bias;

    std::vector<float> a_exp(static_cast<size_t>(num_v_heads));
    for (int vh = 0; vh < num_v_heads; vh++)
        a_exp[vh] = std::exp(a_log_ptr[vh]);

    #pragma omp parallel for schedule(static)
    for (int vh = 0; vh < num_v_heads; vh++)
    {
        const int qkh = vh / head_repeat;
        std::vector<float> state(static_cast<size_t>(head_dim) * static_cast<size_t>(head_dim), 0.0f);
        std::vector<float> v_pred(static_cast<size_t>(head_dim), 0.0f);
        std::vector<float> delta(static_cast<size_t>(head_dim), 0.0f);

        for (int t = 0; t < seq_len; t++)
        {
            const float* row = conv_out.row(t);
            const float* q_h = row + qkh * head_dim;
            const float* k_h = row + qk_dim + qkh * head_dim;
            const float* v_h = row + 2 * qk_dim + vh * head_dim;
            float* o_h = attn_out.row(t) + vh * head_dim;

            const float g = -a_exp[vh] * softplus_f32(a.row(t)[vh] + dt_bias_ptr[vh]);
            const float decay = std::exp(g);
            const float beta = sigmoid_f32(b.row(t)[vh]);

            // Decay state: S *= exp(g)
            const size_t state_size = state.size();
            for (size_t idx = 0; idx < state_size; idx++)
                state[idx] *= decay;

            // v_pred = S^T @ k
            std::fill(v_pred.begin(), v_pred.end(), 0.0f);
            for (int dk = 0; dk < head_dim; dk++)
            {
                const float k_val = k_h[dk];
                const float* s_row = state.data() + static_cast<size_t>(dk) * head_dim;
                for (int dv = 0; dv < head_dim; dv++)
                    v_pred[dv] += s_row[dv] * k_val;
            }

            // delta = beta * (v - v_pred)
            for (int dv = 0; dv < head_dim; dv++)
                delta[dv] = (v_h[dv] - v_pred[dv]) * beta;

            // S += outer(k, delta)
            for (int dk = 0; dk < head_dim; dk++)
            {
                const float k_val = k_h[dk];
                float* s_row = state.data() + static_cast<size_t>(dk) * head_dim;
                for (int dv = 0; dv < head_dim; dv++)
                    s_row[dv] += k_val * delta[dv];
            }

            // o = S^T @ q
            std::fill(o_h, o_h + head_dim, 0.0f);
            for (int dk = 0; dk < head_dim; dk++)
            {
                const float q_val = q_h[dk];
                const float* s_row = state.data() + static_cast<size_t>(dk) * head_dim;
                for (int dv = 0; dv < head_dim; dv++)
                    o_h[dv] += s_row[dv] * q_val;
            }
        }
    }

    // 4. RMSNormGated: rms_norm(attn_out, norm_weight, eps) * silu(z).
    return rms_norm_gated_forward(error, attn_out, z, norm_weight, rms_norm_eps, output);
}

GatedDeltaNet::GatedDeltaNet()
{
    one_blob_only = false;
    support_inplace = false;
}

int GatedDeltaNet::load_param(const ncnn::ParamDict& pd)
{
    num_qk_heads = pd.get(0, 16);
    num_v_heads = pd.get(1, 32);
    head_dim = pd.get(2, 128);
    conv_kernel = pd.get(3, 4);
    rms_norm_eps = pd.get(4, 1e-6f);
    return 0;
}

int GatedDeltaNet::forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs,
    const ncnn::Option& /*opt*/) const
{
    if (bottom_blobs.size() < 8 || top_blobs.empty())
        return -1;

    std::string error;
    if (!gated_deltanet_forward(error, bottom_blobs[0], bottom_blobs[1], bottom_blobs[2], bottom_blobs[3],
            bottom_blobs[4], bottom_blobs[5], bottom_blobs[6], bottom_blobs[7], num_qk_heads, num_v_heads,
            head_dim, conv_kernel, rms_norm_eps, top_blobs[0]))
    {
        return -1;
    }

    return 0;
}
}
