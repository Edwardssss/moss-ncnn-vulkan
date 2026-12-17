// SPDX-License-Identifier: Apache-2.0
#include "image_io.h"
#include "layers/gated_deltanet.h"
#include "memory_budget.h"
#include "moss_config.h"
#include "runtime.h"
#include "safetensors.h"
#include "scheduler.h"
#include "tokenizer.h"
#include "transformer.h"
#include "vae.h"
#include "vae_tiles.h"

#include <mat.h>
#include <gpu.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace
{
constexpr const char* kModelDir = "e:/moss-ncnn-vulkan/models/MOSS-Image-SFT";

bool check(bool cond, const char* msg)
{
    if (!cond)
    {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        return false;
    }
    return true;
}

bool test_safetensors()
{
    std::string error;
    moss::SafeTensors vae_st(error, std::string(kModelDir) + "/vae/diffusion_pytorch_model.safetensors");
    if (!check(error.empty(), error.c_str()))
        return false;
    const moss::SafeTensor* mean = vae_st.tensor(error, "bn.running_mean", {128});
    if (!check(mean != nullptr && error.empty(), error.c_str()))
        return false;
    std::vector<float> mean_vals(128);
    if (!check(vae_st.read(*mean, 0, 128, mean_vals.data()), "failed to read bn.running_mean"))
        return false;
    for (float v : mean_vals)
    {
        if (!check(std::isfinite(v), "non-finite bn.running_mean"))
            return false;
    }

    moss::ShardedSafeTensors dit_st(error, std::string(kModelDir) + "/transformer/diffusion_pytorch_model.safetensors.index.json", 1);
    if (!check(error.empty(), error.c_str()))
        return false;
    if (!check(dit_st.has_tensor("layers.0.proj.q.weight"), "missing layers.0.proj.q.weight"))
        return false;
    if (!check(dit_st.has_tensor("layers.41.proj.ffn_down.weight"), "missing layers.41.proj.ffn_down.weight"))
        return false;

    std::vector<uint16_t> q_norm;
    if (!check(dit_st.read_bf16(error, "layers.0.q_norm.weight", q_norm), error.c_str()))
        return false;
    if (!check(q_norm.size() == 128, "unexpected layers.0.q_norm.weight size"))
        return false;

    moss::ShardedSafeTensors te_st(error, std::string(kModelDir) + "/text_encoder/model.safetensors.index.json", 1);
    if (!check(error.empty(), error.c_str()))
        return false;
    if (!check(te_st.has_tensor("language_model.embed_tokens.weight"), "missing embed_tokens"))
        return false;
    if (!check(te_st.has_tensor("language_model.layers.0.linear_attn.A_log"), "missing layer 0 A_log"))
        return false;

    std::fprintf(stdout, "PASS: test_safetensors (VAE + Sharded DiT + Sharded TextEncoder)\n");
    return true;
}

bool test_scheduler()
{
    std::string error;
    moss::MOSSImageScheduler sched;
    if (!check(sched.set_timesteps(error, 10), error.c_str()))
        return false;
    const std::vector<float>& sigmas = sched.sigmas();
    if (!check(sigmas.size() == 11, "expected 11 sigmas for 10 steps"))
        return false;
    if (!check(std::fabs(sigmas.front() - 1.0f) < 1e-5f, "first sigma must be 1.0"))
        return false;
    if (!check(std::fabs(sigmas.back() - 0.0f) < 1e-6f, "last sigma must be 0.0"))
        return false;
    for (size_t i = 1; i < sigmas.size(); i++)
    {
        if (!check(sigmas[i] <= sigmas[i - 1], "sigmas must be non-increasing"))
            return false;
    }
    std::fprintf(stdout, "PASS: test_scheduler (steps=10, sigma[0]=%.4f, sigma[1]=%.4f)\n",
        sigmas[0], sigmas[1]);
    return true;
}

bool test_tokenizer()
{
    std::string error;
    moss::Tokenizer tok;
    if (!check(tok.load(error, kModelDir), error.c_str()))
        return false;
    std::vector<int32_t> ids;
    if (!check(tok.encode_chat(error, "A red apple on a wooden table. \xE7\xBA\xA2\xE8\x89\xB2\xE8\x8B\xB9\xE6\x9E\x9C\xE3\x80\x82", true, ids),
            error.c_str()))
        return false;
    if (!check(ids.size() > 8, "expected >8 tokens from chat prompt"))
        return false;
    std::fprintf(stdout, "PASS: test_tokenizer (encoded %zu tokens)\n", ids.size());
    return true;
}

bool test_dit_ops()
{
    // RMSNorm test
    const float x[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float w[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float y[4] = {};
    moss::rmsnorm_cpu(x, w, y, 1, 4, 1e-6f);
    const float inv_rms = 1.0f / std::sqrt((1.0f + 4.0f + 9.0f + 16.0f) / 4.0f + 1e-6f);
    for (int i = 0; i < 4; i++)
    {
        if (!check(std::fabs(y[i] - x[i] * inv_rms) < 1e-5f, "rmsnorm_cpu mismatch"))
            return false;
    }

    // situ test: (4*tanh(g/4)*sigmoid(g)) * (25*tanh(h/25))
    const float h[2] = {0.5f, -1.5f};
    const float g[2] = {1.0f, -0.5f};
    float so[2] = {};
    moss::situ_cpu(h, g, so, 2);
    for (int i = 0; i < 2; i++)
    {
        const float sig = 1.0f / (1.0f + std::exp(-g[i]));
        const float ref = (4.0f * std::tanh(g[i] / 4.0f) * sig) * (25.0f * std::tanh(h[i] / 25.0f));
        if (!check(std::fabs(so[i] - ref) < 1e-5f, "situ_cpu mismatch"))
            return false;
    }

    // RoPE 4D test
    ncnn::Mat cos_c, sin_c;
    moss::compute_rope_4d(4, 4, 3, 128, 10000.0f, cos_c, sin_c);
    if (!check(cos_c.w == 64 && cos_c.h == 19, "unexpected 4D RoPE shape"))
        return false;

    // Single DiT block Vulkan test
    {
        std::string error;
        moss::DitBlockWeights bw;
        bw.norm1.assign(moss::kDitHiddenSize, 1.0f);
        bw.norm2.assign(moss::kDitHiddenSize, 1.0f);
        bw.q_norm.assign(128, 1.0f);
        bw.k_norm.assign(128, 1.0f);
        const uint16_t zero_bf16 = 0;
        bw.q.assign(static_cast<size_t>(moss::kDitHiddenSize) * moss::kDitHiddenSize, zero_bf16);
        bw.k.assign(static_cast<size_t>(moss::kDitHiddenSize) * moss::kDitHiddenSize, zero_bf16);
        bw.v.assign(static_cast<size_t>(moss::kDitHiddenSize) * moss::kDitHiddenSize, zero_bf16);
        bw.o.assign(static_cast<size_t>(moss::kDitHiddenSize) * moss::kDitHiddenSize, zero_bf16);
        bw.ffn_up_gate.assign(static_cast<size_t>(2 * moss::kDitFfnSize) * moss::kDitHiddenSize, zero_bf16);
        bw.ffn_down.assign(static_cast<size_t>(moss::kDitHiddenSize) * moss::kDitFfnSize, zero_bf16);

        ncnn::Mat x_in(moss::kDitHiddenSize, 19);
        x_in.fill(0.1f);
        ncnn::Mat mod_in(moss::kDitHiddenSize, 6);
        mod_in.fill(0.0f);
        ncnn::Mat out_block;
        ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device(0);
        if (!check(moss::single_block_forward(error, vkdev, true, bw, x_in, cos_c, sin_c, mod_in, out_block),
                error.c_str()))
            return false;
        if (!check(out_block.w == moss::kDitHiddenSize && out_block.h == 19, "unexpected single_block_forward shape"))
            return false;
    }

    std::fprintf(stdout, "PASS: test_dit_ops (RMSNorm, situ, 4D RoPE, single_block_forward)\n");
    return true;
}

bool test_gated_deltanet()
{
    std::string error;
    const int seq_len = 4;
    const int num_qk = 2;
    const int num_v = 4;
    const int head_dim = 4;
    const int conv_k = 4;
    const int qkv_dim = (2 * num_qk + num_v) * head_dim; // 32

    ncnn::Mat qkv(qkv_dim, seq_len);
    ncnn::Mat z(num_v * head_dim, seq_len);
    ncnn::Mat a(num_v, seq_len);
    ncnn::Mat b(num_v, seq_len);
    ncnn::Mat conv_w(conv_k, qkv_dim);
    ncnn::Mat a_log(num_v);
    ncnn::Mat dt_bias(num_v);
    ncnn::Mat norm_w(head_dim);

    qkv.fill(0.1f);
    z.fill(0.2f);
    a.fill(0.0f);
    b.fill(0.0f);
    conv_w.fill(0.25f);
    a_log.fill(-1.0f);
    dt_bias.fill(0.0f);
    norm_w.fill(1.0f);

    ncnn::Mat out;
    if (!check(moss::gated_deltanet_forward(error, qkv, z, a, b, conv_w, a_log, dt_bias, norm_w,
            num_qk, num_v, head_dim, conv_k, 1e-6f, out), error.c_str()))
        return false;
    if (!check(out.w == num_v * head_dim && out.h == seq_len, "unexpected GatedDeltaNet output shape"))
        return false;
    for (int i = 0; i < out.w * out.h; i++)
    {
        if (!check(std::isfinite(out[i]), "non-finite GatedDeltaNet output"))
            return false;
    }

    std::fprintf(stdout, "PASS: test_gated_deltanet\n");
    return true;
}

bool test_dit_layer0_alignment()
{
    std::ifstream f("e:/moss-ncnn-vulkan/scratch_dit_ref.bin", std::ios::binary);
    if (!f)
    {
        std::fprintf(stderr, "SKIP: scratch_dit_ref.bin not found\n");
        return true;
    }
    int h = 0, w = 0, text_len = 0;
    f.read(reinterpret_cast<char*>(&h), sizeof(int));
    f.read(reinterpret_cast<char*>(&w), sizeof(int));
    f.read(reinterpret_cast<char*>(&text_len), sizeof(int));
    const int seq_len = h * w + text_len;
    const int dim = moss::kDitHiddenSize;

    ncnn::Mat x_in(dim, seq_len);
    ncnn::Mat mod_in(dim, 6);
    std::vector<float> ref_out(static_cast<size_t>(seq_len) * dim);
    std::vector<float> ref_mid(static_cast<size_t>(seq_len) * dim);
    std::vector<float> ref_ya(static_cast<size_t>(seq_len) * dim);
    std::vector<float> ref_attn(static_cast<size_t>(seq_len) * dim);
    f.read(reinterpret_cast<char*>(x_in.data), static_cast<size_t>(seq_len) * dim * sizeof(float));
    f.read(reinterpret_cast<char*>(mod_in.data), static_cast<size_t>(6) * dim * sizeof(float));
    f.read(reinterpret_cast<char*>(ref_out.data()), ref_out.size() * sizeof(float));
    f.read(reinterpret_cast<char*>(ref_mid.data()), ref_mid.size() * sizeof(float));
    f.read(reinterpret_cast<char*>(ref_ya.data()), ref_ya.size() * sizeof(float));
    f.read(reinterpret_cast<char*>(ref_attn.data()), ref_attn.size() * sizeof(float));

    std::string error;
    moss::ShardedSafeTensors st(error, std::string(kModelDir) + "/transformer/diffusion_pytorch_model.safetensors.index.json", 1);
    if (!check(error.empty(), error.c_str()))
        return false;

    moss::DitBlockWeights bw;
    if (!check(st.read_f32(error, "layers.0.norm1.weight", bw.norm1)
            && st.read_f32(error, "layers.0.norm2.weight", bw.norm2)
            && st.read_f32(error, "layers.0.q_norm.weight", bw.q_norm)
            && st.read_f32(error, "layers.0.k_norm.weight", bw.k_norm)
            && st.read_bf16(error, "layers.0.proj.q.weight", bw.q)
            && st.read_bf16(error, "layers.0.proj.k.weight", bw.k)
            && st.read_bf16(error, "layers.0.proj.v.weight", bw.v)
            && st.read_bf16(error, "layers.0.proj.o.weight", bw.o)
            && st.read_bf16(error, "layers.0.proj.ffn_up_gate.weight", bw.ffn_up_gate)
            && st.read_bf16(error, "layers.0.proj.ffn_down.weight", bw.ffn_down),
            error.c_str()))
        return false;

    ncnn::Mat cos_c, sin_c;
    moss::compute_rope_4d(h, w, text_len, 128, 10000.0f, cos_c, sin_c);

    auto eval_cosine = [&](const char* label, const ncnn::Mat& out) {
        double dot = 0.0, na = 0.0, nb = 0.0, max_diff = 0.0;
        const float* p = out;
        for (size_t i = 0; i < ref_out.size(); ++i)
        {
            const double a = p[i];
            const double b = ref_out[i];
            dot += a * b;
            na += a * a;
            nb += b * b;
            max_diff = std::max(max_diff, std::fabs(a - b));
        }
        const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
        std::fprintf(stdout, "  DiT Layer 0 [%s]: cosine=%.6f, max_diff=%.6f, p[0..3]=(%.4f,%.4f,%.4f,%.4f) ref=(%.4f,%.4f,%.4f,%.4f)\n",
            label, cos_sim, max_diff, p[0], p[1], p[2], p[3], ref_out[0], ref_out[1], ref_out[2], ref_out[3]);
        return cos_sim;
    };

    ncnn::Mat out_vk;
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device(0);
    if (!check(moss::single_block_forward(error, vkdev, true, bw, x_in, cos_c, sin_c, mod_in, out_vk), error.c_str()))
        return false;
    const double cos_vk = eval_cosine("Vulkan BF16", out_vk);
    std::fflush(stdout);

    ncnn::Mat out_vk_fp32;
    if (!check(moss::single_block_forward(error, vkdev, false, bw, x_in, cos_c, sin_c, mod_in, out_vk_fp32), error.c_str()))
        return false;
    const double cos_vk_fp32 = eval_cosine("Vulkan FP32", out_vk_fp32);
    std::fflush(stdout);

    return check(cos_vk_fp32 > 0.9999 && cos_vk > 0.999, "DiT Layer 0 alignment failed");
}

bool test_gdn_layer0_alignment()
{
    std::ifstream f("e:/moss-ncnn-vulkan/scratch_gdn_ref.bin", std::ios::binary);
    if (!f)
    {
        std::fprintf(stderr, "SKIP: scratch_gdn_ref.bin not found\n");
        return true;
    }
    const int seq_len = 4, num_qk = 16, num_v = 32, head_dim = 128, conv_k = 4;
    const int qkv_dim = 8192, v_dim = 4096;
    ncnn::Mat qkv(qkv_dim, seq_len), z(v_dim, seq_len), a(num_v, seq_len), b(num_v, seq_len);
    ncnn::Mat conv_w(conv_k, qkv_dim), a_log(num_v), dt_bias(num_v), norm_w(head_dim);
    std::vector<float> ref(static_cast<size_t>(seq_len) * v_dim);
    f.read(reinterpret_cast<char*>(qkv.data), static_cast<size_t>(seq_len) * qkv_dim * sizeof(float));
    f.read(reinterpret_cast<char*>(z.data), static_cast<size_t>(seq_len) * v_dim * sizeof(float));
    f.read(reinterpret_cast<char*>(a.data), static_cast<size_t>(seq_len) * num_v * sizeof(float));
    f.read(reinterpret_cast<char*>(b.data), static_cast<size_t>(seq_len) * num_v * sizeof(float));
    f.read(reinterpret_cast<char*>(conv_w.data), static_cast<size_t>(qkv_dim) * conv_k * sizeof(float));
    f.read(reinterpret_cast<char*>(a_log.data), num_v * sizeof(float));
    f.read(reinterpret_cast<char*>(dt_bias.data), num_v * sizeof(float));
    f.read(reinterpret_cast<char*>(norm_w.data), head_dim * sizeof(float));
    f.read(reinterpret_cast<char*>(ref.data()), ref.size() * sizeof(float));

    std::string error;
    ncnn::Mat out;
    if (!check(moss::gated_deltanet_forward(error, qkv, z, a, b, conv_w, a_log, dt_bias, norm_w,
            num_qk, num_v, head_dim, conv_k, 1e-6f, out), error.c_str()))
        return false;

    double dot = 0.0, na = 0.0, nb = 0.0, max_diff = 0.0;
    const float* p = out;
    for (size_t i = 0; i < ref.size(); ++i)
    {
        const double x = p[i], y = ref[i];
        dot += x * y; na += x * x; nb += y * y;
        max_diff = std::max(max_diff, std::fabs(x - y));
    }
    const double cs = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    std::fprintf(stdout, "  GDN Layer 0: cosine=%.6f, max_diff=%.6f\n", cs, max_diff);
    return check(cs > 0.9999, "GDN Layer 0 alignment failed");
}

bool test_vae_real_weights()
{
    std::string error;
    moss::RuntimeConfig cfg;
    cfg.model = kModelDir;
    cfg.gpu = 0;

    // 512x512 output -> 32x32 packed latents -> 128 channels
    ncnn::Mat latents(32, 32, 128);
    moss::GaussianNoise noise(42);
    noise.fill(latents, static_cast<size_t>(32) * 32 * 128);

    ncnn::Mat rgb;
    if (!check(moss::decode_image(error, cfg, latents, rgb), error.c_str()))
        return false;
    if (!check(rgb.w == 512 && rgb.h == 512 && rgb.c == 3, "unexpected VAE decoded shape"))
        return false;
    if (!check(moss::write_image(error, "e:/moss-ncnn-vulkan/test_vae_output.png", rgb), error.c_str()))
        return false;

    std::fprintf(stdout, "PASS: test_vae_real_weights (512x512 PNG written)\n");
    return true;
}
}

int main(int argc, char** argv)
{
    if (argc >= 2 && std::strcmp(argv[1], "--bench-dit-2k") == 0)
    {
        std::string error;
        if (!moss::bench_dit_layer_2k(error, kModelDir))
        {
            std::fprintf(stderr, "BENCH FAIL: %s\n", error.c_str());
            return 1;
        }
        return 0;
    }
    if (!test_safetensors())
        return 1;
    if (!test_scheduler())
        return 1;
    if (!test_tokenizer())
        return 1;
    if (!test_dit_ops())
        return 1;
    if (!test_gated_deltanet())
        return 1;
    if (!test_dit_layer0_alignment())
        return 1;
    if (!test_gdn_layer0_alignment())
        return 1;
    if (!test_vae_real_weights())
        return 1;

    std::fprintf(stdout, "ALL UNIT TESTS PASSED\n");
    return 0;
}
