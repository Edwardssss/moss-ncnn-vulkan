// SPDX-License-Identifier: Apache-2.0
#include "layers/dit_fused_ops.h"
#include "moss_attention_shaders.h"
#include "moss_ffn_shaders.h"

#include <layer.h>
#include <layer_type.h>
#include <mat.h>
#include <modelbin.h>
#include <net.h>

#if NCNN_VULKAN
#include <command.h>
#include <gpu.h>
#include <pipeline.h>
#endif

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace moss
{
namespace
{
#if NCNN_VULKAN
int spirv_cache_key(const ncnn::Option& opt)
{
    return (opt.use_bf16_storage ? 1 : 0) | (opt.use_bf16_packed ? 2 : 0) | (opt.use_fp16_storage ? 4 : 0)
        | (opt.use_fp16_packed ? 8 : 0);
}

std::shared_ptr<ncnn::Pipeline> create_cached_pipeline(const ncnn::VulkanDevice* vkdev, const ncnn::Option& opt,
    const char* glsl_source, int local_x, int local_y, int local_z, std::vector<uint32_t> (&spirv_cache)[16],
    std::map<std::pair<const ncnn::VulkanDevice*, int>, std::weak_ptr<ncnn::Pipeline>>& pipe_cache,
    std::mutex& cache_mutex)
{
    if (vkdev == nullptr)
        return {};
    const int key = spirv_cache_key(opt);
    std::lock_guard<std::mutex> lock(cache_mutex);
    const auto pipe_key = std::make_pair(vkdev, key);
    if (auto existing = pipe_cache[pipe_key].lock())
        return existing;

    if (spirv_cache[key].empty())
    {
        if (ncnn::compile_spirv_module(glsl_source, opt, spirv_cache[key]) != 0)
            return {};
    }
    const auto& spirv = spirv_cache[key];
    auto pipeline = std::make_shared<ncnn::Pipeline>(vkdev);
    pipeline->set_local_size_xyz(local_x, local_y, local_z);
    if (pipeline->create(spirv.data(), spirv.size() * sizeof(uint32_t), {}) != 0)
        return {};
    pipe_cache[pipe_key] = pipeline;
    return pipeline;
}
#endif // NCNN_VULKAN

// 1. MossAdaRMSNorm: fuses RMSNorm(x, gamma) * scale1 + shift in a single pass.
// Inputs: bottom_blobs[0] = x [D, S], bottom_blobs[1] = scale1 [D, 1], bottom_blobs[2] = shift [D, 1]
// Weight: gamma [D] (raw float32, no tag)
// Params: 0 = dim, 1 = eps
class MossAdaRMSNorm : public ncnn::Layer
{
public:
    MossAdaRMSNorm()
    {
        one_blob_only = false;
        support_inplace = false;
        support_vulkan = true;
        support_vulkan_packing = false;
        support_vulkan_any_packing = false;
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
        dim_ = pd.get(0, 0);
        eps_ = pd.get(1, 1e-6f);
        return dim_ > 0 ? 0 : -1;
    }

    int load_model(const ncnn::ModelBin& mb) override
    {
        gamma_ = mb.load(dim_, 1);
        return gamma_.empty() ? -100 : 0;
    }

    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs,
        const ncnn::Option& opt) const override
    {
        const ncnn::Mat& x = bottom_blobs[0];
        const ncnn::Mat& scale1 = bottom_blobs[1];
        const ncnn::Mat& shift = bottom_blobs[2];
        const int seq_len = x.h;
        ncnn::Mat& out = top_blobs[0];
        out.create(dim_, seq_len, static_cast<size_t>(4u), opt.blob_allocator);
        if (out.empty())
            return -100;

        const float* g = gamma_;
        const float* sc = scale1;
        const float* sh = shift;
        for (int r = 0; r < seq_len; ++r)
        {
            const float* xr = x.row(r);
            float* yr = out.row(r);
            double sq = 0.0;
            for (int j = 0; j < dim_; ++j)
            {
                const double v = static_cast<double>(xr[j]);
                sq += v * v;
            }
            const float inv = 1.0f / std::sqrt(static_cast<float>(sq / dim_) + eps_);
            for (int j = 0; j < dim_; ++j)
                yr[j] = (xr[j] * inv * g[j]) * sc[j] + sh[j];
        }
        return 0;
    }

#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override
    {
        static std::vector<uint32_t> spirv_cache[16];
        static std::map<std::pair<const ncnn::VulkanDevice*, int>, std::weak_ptr<ncnn::Pipeline>> pipe_cache;
        static std::mutex cache_mutex;
        static const char* kShader = R"glsl(
#version 450
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
layout(binding = 0) readonly buffer XBlob { sfp x_data[]; };
layout(binding = 1) readonly buffer ScaleBlob { sfp scale_data[]; };
layout(binding = 2) readonly buffer ShiftBlob { sfp shift_data[]; };
layout(binding = 3) readonly buffer GammaBlob { sfp gamma_data[]; };
layout(binding = 4) writeonly buffer OutBlob { sfp out_data[]; };
layout(push_constant) uniform parameter
{
    int dim;
    int seq_len;
    float eps;
} p;
shared float smem[128];
void main()
{
    const int r = int(gl_WorkGroupID.y);
    const int tid = int(gl_LocalInvocationID.x);
    if (r >= p.seq_len)
        return;

    const int base = r * p.dim;
    float sq = 0.0;
    for (int j = tid; j < p.dim; j += 128)
    {
        const float v = float(buffer_ld1(x_data, base + j));
        sq += v * v;
    }
    smem[tid] = sq;
    barrier();

    for (int stride = 64; stride > 0; stride >>= 1)
    {
        if (tid < stride)
            smem[tid] += smem[tid + stride];
        barrier();
    }

    const float inv_rms = inversesqrt(smem[0] / float(p.dim) + p.eps);
    for (int j = tid; j < p.dim; j += 128)
    {
        const float v = float(buffer_ld1(x_data, base + j));
        const float g = float(buffer_ld1(gamma_data, j));
        const float sc = float(buffer_ld1(scale_data, j));
        const float sh = float(buffer_ld1(shift_data, j));
        const float y = (v * inv_rms * g) * sc + sh;
        buffer_st1(out_data, base + j, afp(y));
    }
}
)glsl";
        pipeline_ = create_cached_pipeline(vkdev, opt, kShader, 128, 1, 1, spirv_cache, pipe_cache, cache_mutex);
        return pipeline_ ? 0 : -1;
    }

    int destroy_pipeline(const ncnn::Option&) override
    {
        pipeline_.reset();
        return 0;
    }

    int upload_model(ncnn::VkTransfer& cmd, const ncnn::Option& opt) override
    {
        cmd.record_upload(gamma_, gamma_gpu_, opt);
        return 0;
    }

    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs,
        ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        const ncnn::VkMat& x = bottom_blobs[0];
        const ncnn::VkMat& scale1 = bottom_blobs[1];
        const ncnn::VkMat& shift = bottom_blobs[2];
        const int seq_len = x.h;

        ncnn::VkMat& out = top_blobs[0];
        out.create(dim_, seq_len, x.elemsize, opt.blob_vkallocator);
        if (out.empty())
            return -100;

        std::vector<ncnn::VkMat> bindings(5);
        bindings[0] = x;
        bindings[1] = scale1;
        bindings[2] = shift;
        bindings[3] = gamma_gpu_;
        bindings[4] = out;

        std::vector<ncnn::vk_constant_type> constants(3);
        constants[0].i = dim_;
        constants[1].i = seq_len;
        constants[2].f = eps_;

        ncnn::VkMat dispatcher;
        dispatcher.w = 128;
        dispatcher.h = seq_len;
        dispatcher.c = 1;
        cmd.record_pipeline(pipeline_.get(), bindings, constants, dispatcher);
        return 0;
    }
#endif // NCNN_VULKAN

#if NCNN_VULKAN
    const ncnn::VkMat& gamma_gpu() const { return gamma_gpu_; }
    ncnn::VkMat& gamma_gpu() { return gamma_gpu_; }
#endif

private:
    int dim_ = 0;
    float eps_ = 1e-6f;
    ncnn::Mat gamma_;
#if NCNN_VULKAN
    ncnn::VkMat gamma_gpu_;
    std::shared_ptr<ncnn::Pipeline> pipeline_;
#endif
};

// 2. MossGatedResidual: fuses res + x * gate in a single pass.
// Inputs: bottom_blobs[0] = res [D, S], bottom_blobs[1] = x [D, S], bottom_blobs[2] = gate [D, 1]
class MossGatedResidual : public ncnn::Layer
{
public:
    MossGatedResidual()
    {
        one_blob_only = false;
        support_inplace = false;
        support_vulkan = true;
        support_vulkan_packing = false;
        support_vulkan_any_packing = false;
    }

    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs,
        const ncnn::Option& opt) const override
    {
        const ncnn::Mat& res = bottom_blobs[0];
        const ncnn::Mat& x = bottom_blobs[1];
        const ncnn::Mat& gate = bottom_blobs[2];
        const int dim = res.w;
        const int seq_len = res.h;

        ncnn::Mat& out = top_blobs[0];
        out.create(dim, seq_len, static_cast<size_t>(4u), opt.blob_allocator);
        if (out.empty())
            return -100;

        const float* g = gate;
        for (int r = 0; r < seq_len; ++r)
        {
            const float* rr = res.row(r);
            const float* xr = x.row(r);
            float* yr = out.row(r);
            for (int j = 0; j < dim; ++j)
                yr[j] = rr[j] + xr[j] * g[j];
        }
        return 0;
    }

#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override
    {
        static std::vector<uint32_t> spirv_cache[16];
        static std::map<std::pair<const ncnn::VulkanDevice*, int>, std::weak_ptr<ncnn::Pipeline>> pipe_cache;
        static std::mutex cache_mutex;
        static const char* kShader = R"glsl(
#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(binding = 0) readonly buffer ResBlob { sfp res_data[]; };
layout(binding = 1) readonly buffer XBlob { sfp x_data[]; };
layout(binding = 2) readonly buffer GateBlob { sfp gate_data[]; };
layout(binding = 3) writeonly buffer OutBlob { sfp out_data[]; };
layout(push_constant) uniform parameter
{
    int dim;
    int seq_len;
} p;
void main()
{
    const int c = int(gl_GlobalInvocationID.x);
    const int r = int(gl_GlobalInvocationID.y);
    if (c >= p.dim || r >= p.seq_len)
        return;

    const int idx = r * p.dim + c;
    const float res_v = float(buffer_ld1(res_data, idx));
    const float x_v = float(buffer_ld1(x_data, idx));
    const float g_v = float(buffer_ld1(gate_data, c));
    buffer_st1(out_data, idx, afp(res_v + x_v * g_v));
}
)glsl";
        pipeline_ = create_cached_pipeline(vkdev, opt, kShader, 256, 1, 1, spirv_cache, pipe_cache, cache_mutex);
        return pipeline_ ? 0 : -1;
    }

    int destroy_pipeline(const ncnn::Option&) override
    {
        pipeline_.reset();
        return 0;
    }

    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs,
        ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        const ncnn::VkMat& res = bottom_blobs[0];
        const ncnn::VkMat& x = bottom_blobs[1];
        const ncnn::VkMat& gate = bottom_blobs[2];
        const int dim = res.w;
        const int seq_len = res.h;

        ncnn::VkMat& out = top_blobs[0];
        out.create(dim, seq_len, res.elemsize, opt.blob_vkallocator);
        if (out.empty())
            return -100;

        std::vector<ncnn::VkMat> bindings(4);
        bindings[0] = res;
        bindings[1] = x;
        bindings[2] = gate;
        bindings[3] = out;

        std::vector<ncnn::vk_constant_type> constants(2);
        constants[0].i = dim;
        constants[1].i = seq_len;

        ncnn::VkMat dispatcher;
        dispatcher.w = dim;
        dispatcher.h = seq_len;
        dispatcher.c = 1;
        cmd.record_pipeline(pipeline_.get(), bindings, constants, dispatcher);
        return 0;
    }
#endif // NCNN_VULKAN

private:
#if NCNN_VULKAN
    std::shared_ptr<ncnn::Pipeline> pipeline_;
#endif
};

// 3. MossSitu: fuses Slice(hidden, gate) + 10-op SiTU activation in a single pass.
// Input: bottom_blob = ffn_ug [2*F, S]
// Output: top_blob = situ_out [F, S]
// Param: 0 = ffn_dim
class MossSitu : public ncnn::Layer
{
public:
    MossSitu()
    {
        one_blob_only = true;
        support_inplace = false;
        support_vulkan = true;
        support_vulkan_packing = false;
        support_vulkan_any_packing = false;
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
        ffn_dim_ = pd.get(0, 0);
        return ffn_dim_ > 0 ? 0 : -1;
    }

    int forward(const ncnn::Mat& bottom_blob, ncnn::Mat& top_blob, const ncnn::Option& opt) const override
    {
        const int seq_len = bottom_blob.h;
        top_blob.create(ffn_dim_, seq_len, static_cast<size_t>(4u), opt.blob_allocator);
        if (top_blob.empty())
            return -100;

        for (int r = 0; r < seq_len; ++r)
        {
            const float* hr = bottom_blob.row(r);
            const float* gr = hr + ffn_dim_;
            float* yr = top_blob.row(r);
            for (int c = 0; c < ffn_dim_; ++c)
            {
                const float g = gr[c];
                const float h = hr[c];
                const float sig = 1.0f / (1.0f + std::exp(-g));
                const float gate_term = 4.0f * std::tanh(g / 4.0f) * sig;
                const float hid_term = 25.0f * std::tanh(h / 25.0f);
                yr[c] = gate_term * hid_term;
            }
        }
        return 0;
    }

#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override
    {
        static std::vector<uint32_t> spirv_cache[16];
        static std::map<std::pair<const ncnn::VulkanDevice*, int>, std::weak_ptr<ncnn::Pipeline>> pipe_cache;
        static std::mutex cache_mutex;
        static const char* kShader = R"glsl(
#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(binding = 0) readonly buffer InBlob { sfp in_data[]; };
layout(binding = 1) writeonly buffer OutBlob { sfp out_data[]; };
layout(push_constant) uniform parameter
{
    int ffn_dim;
    int seq_len;
} p;
void main()
{
    const int c = int(gl_GlobalInvocationID.x);
    const int r = int(gl_GlobalInvocationID.y);
    if (c >= p.ffn_dim || r >= p.seq_len)
        return;

    const int in_base = r * (2 * p.ffn_dim);
    const float h = float(buffer_ld1(in_data, in_base + c));
    const float g = float(buffer_ld1(in_data, in_base + p.ffn_dim + c));
    const float sig = 1.0 / (1.0 + exp(-g));
    const float gate_term = 4.0 * tanh(g * 0.25) * sig;
    const float hid_term = 25.0 * tanh(h * 0.04);
    buffer_st1(out_data, r * p.ffn_dim + c, afp(gate_term * hid_term));
}
)glsl";
        pipeline_ = create_cached_pipeline(vkdev, opt, kShader, 256, 1, 1, spirv_cache, pipe_cache, cache_mutex);
        return pipeline_ ? 0 : -1;
    }

    int destroy_pipeline(const ncnn::Option&) override
    {
        pipeline_.reset();
        return 0;
    }

    int forward(const ncnn::VkMat& bottom_blob, ncnn::VkMat& top_blob, ncnn::VkCompute& cmd,
        const ncnn::Option& opt) const override
    {
        const int seq_len = bottom_blob.h;
        top_blob.create(ffn_dim_, seq_len, bottom_blob.elemsize, opt.blob_vkallocator);
        if (top_blob.empty())
            return -100;

        std::vector<ncnn::VkMat> bindings(2);
        bindings[0] = bottom_blob;
        bindings[1] = top_blob;

        std::vector<ncnn::vk_constant_type> constants(2);
        constants[0].i = ffn_dim_;
        constants[1].i = seq_len;

        ncnn::VkMat dispatcher;
        dispatcher.w = ffn_dim_;
        dispatcher.h = seq_len;
        dispatcher.c = 1;
        cmd.record_pipeline(pipeline_.get(), bindings, constants, dispatcher);
        return 0;
    }
#endif // NCNN_VULKAN

private:
    int ffn_dim_ = 0;
#if NCNN_VULKAN
    std::shared_ptr<ncnn::Pipeline> pipeline_;
#endif
};

// 4. MossQKRopeNorm: fuses Reshape[D,H,S] + Permute[D,S,H] + RMSNorm(D) + RotaryEmbed(split-half) in one pass.
// Inputs: bottom_blobs[0] = qk_lin [H*D, S], bottom_blobs[1] = cos [D/2, S], bottom_blobs[2] = sin [D/2, S]
// Output: top_blobs[0] = qk_rot [D, S, H]
// Weight: gamma [D] (raw float32, no tag)
// Params: 0 = num_heads, 1 = head_dim, 2 = eps
class MossQKRopeNorm : public ncnn::Layer
{
public:
    MossQKRopeNorm()
    {
        one_blob_only = false;
        support_inplace = false;
        support_vulkan = true;
        support_vulkan_packing = false;
        support_vulkan_any_packing = false;
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
        num_heads_ = pd.get(0, 0);
        head_dim_ = pd.get(1, 0);
        eps_ = pd.get(2, 1e-6f);
        col_offset_ = pd.get(3, 0);
        return (num_heads_ > 0 && head_dim_ > 0 && (head_dim_ % 2) == 0 && head_dim_ <= 128 && col_offset_ >= 0) ? 0
                                                                                                                  : -1;
    }

    int load_model(const ncnn::ModelBin& mb) override
    {
        gamma_ = mb.load(head_dim_, 1);
        return gamma_.empty() ? -100 : 0;
    }

    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs,
        const ncnn::Option& opt) const override
    {
        const ncnn::Mat& qk_lin = bottom_blobs[0];
        const ncnn::Mat& cos_cache = bottom_blobs[1];
        const ncnn::Mat& sin_cache = bottom_blobs[2];
        const int seq_len = qk_lin.h;
        const int half = head_dim_ / 2;

        ncnn::Mat& out = top_blobs[0];
        out.create(head_dim_, seq_len, num_heads_, static_cast<size_t>(4u), opt.blob_allocator);
        if (out.empty())
            return -100;

        const float* g = gamma_;
        for (int h = 0; h < num_heads_; ++h)
        {
            ncnn::Mat out_head = out.channel(h);
            for (int s = 0; s < seq_len; ++s)
            {
                const float* src = qk_lin.row(s) + static_cast<size_t>(col_offset_) + static_cast<size_t>(h) * head_dim_;
                const float* cp = cos_cache.row(s);
                const float* sp = sin_cache.row(s);
                float* dst = out_head.row(s);

                double sq = 0.0;
                for (int i = 0; i < head_dim_; ++i)
                {
                    const double v = static_cast<double>(src[i]);
                    sq += v * v;
                }
                const float inv = 1.0f / std::sqrt(static_cast<float>(sq / head_dim_) + eps_);
                for (int t = 0; t < half; ++t)
                {
                    const float n0 = src[t] * inv * g[t];
                    const float n1 = src[t + half] * inv * g[t + half];
                    const float cv = cp[t];
                    const float sv = sp[t];
                    dst[t] = n0 * cv - n1 * sv;
                    dst[t + half] = n0 * sv + n1 * cv;
                }
            }
        }
        return 0;
    }

#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override
    {
        static std::vector<uint32_t> spirv_cache[16];
        static std::map<std::pair<const ncnn::VulkanDevice*, int>, std::weak_ptr<ncnn::Pipeline>> pipe_cache;
        static std::mutex cache_mutex;
        static const char* kShader = R"glsl(
#version 450
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(binding = 0) readonly buffer InBlob { sfp in_data[]; };
layout(binding = 1) readonly buffer CosBlob { sfp cos_data[]; };
layout(binding = 2) readonly buffer SinBlob { sfp sin_data[]; };
layout(binding = 3) readonly buffer GammaBlob { sfp gamma_data[]; };
layout(binding = 4) writeonly buffer OutBlob { sfp out_data[]; };
layout(push_constant) uniform parameter
{
    int num_heads;
    int head_dim;
    int seq_len;
    int in_stride;
    int out_cstep;
    float eps;
    int col_offset;
} p;
shared float smem[64];
void main()
{
    const int s = int(gl_WorkGroupID.y);
    const int h = int(gl_WorkGroupID.z);
    const int t = int(gl_LocalInvocationID.x);
    if (s >= p.seq_len || h >= p.num_heads)
        return;

    const int half_dim = p.head_dim / 2;
    float v0 = 0.0;
    float v1 = 0.0;
    float sq = 0.0;
    if (t < half_dim)
    {
        const int in_idx = s * p.in_stride + p.col_offset + h * p.head_dim + t;
        v0 = float(buffer_ld1(in_data, in_idx));
        v1 = float(buffer_ld1(in_data, in_idx + half_dim));
        sq = v0 * v0 + v1 * v1;
    }
    smem[t] = sq;
    barrier();

    for (int stride = 32; stride > 0; stride >>= 1)
    {
        if (t < stride)
            smem[t] += smem[t + stride];
        barrier();
    }

    if (t < half_dim)
    {
        const float inv_rms = inversesqrt(smem[0] / float(p.head_dim) + p.eps);
        const float n0 = v0 * inv_rms * float(buffer_ld1(gamma_data, t));
        const float n1 = v1 * inv_rms * float(buffer_ld1(gamma_data, t + half_dim));
        const float c = float(buffer_ld1(cos_data, s * half_dim + t));
        const float sn = float(buffer_ld1(sin_data, s * half_dim + t));
        const int out_idx = h * p.out_cstep + s * p.head_dim + t;
        buffer_st1(out_data, out_idx, afp(n0 * c - n1 * sn));
        buffer_st1(out_data, out_idx + half_dim, afp(n0 * sn + n1 * c));
    }
}
)glsl";
        pipeline_ = create_cached_pipeline(vkdev, opt, kShader, 64, 1, 1, spirv_cache, pipe_cache, cache_mutex);
        return pipeline_ ? 0 : -1;
    }

    int destroy_pipeline(const ncnn::Option&) override
    {
        pipeline_.reset();
        return 0;
    }

    int upload_model(ncnn::VkTransfer& cmd, const ncnn::Option& opt) override
    {
        cmd.record_upload(gamma_, gamma_gpu_, opt);
        return 0;
    }

    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs,
        ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        const ncnn::VkMat& qk_lin = bottom_blobs[0];
        const ncnn::VkMat& cos_cache = bottom_blobs[1];
        const ncnn::VkMat& sin_cache = bottom_blobs[2];
        const int seq_len = qk_lin.h;

        ncnn::VkMat& out = top_blobs[0];
        out.create(head_dim_, seq_len, num_heads_, qk_lin.elemsize, opt.blob_vkallocator);
        if (out.empty())
            return -100;

        std::vector<ncnn::VkMat> bindings(5);
        bindings[0] = qk_lin;
        bindings[1] = cos_cache;
        bindings[2] = sin_cache;
        bindings[3] = gamma_gpu_;
        bindings[4] = out;

        std::vector<ncnn::vk_constant_type> constants(7);
        constants[0].i = num_heads_;
        constants[1].i = head_dim_;
        constants[2].i = seq_len;
        constants[3].i = qk_lin.w;
        constants[4].i = static_cast<int>(out.cstep);
        constants[5].f = eps_;
        constants[6].i = col_offset_;

        ncnn::VkMat dispatcher;
        dispatcher.w = 64;
        dispatcher.h = seq_len;
        dispatcher.c = num_heads_;
        cmd.record_pipeline(pipeline_.get(), bindings, constants, dispatcher);
        return 0;
    }
#endif // NCNN_VULKAN

#if NCNN_VULKAN
    const ncnn::VkMat& gamma_gpu() const { return gamma_gpu_; }
    ncnn::VkMat& gamma_gpu() { return gamma_gpu_; }
#endif

private:
    int num_heads_ = 0;
    int head_dim_ = 0;
    float eps_ = 1e-6f;
    int col_offset_ = 0;
    ncnn::Mat gamma_;
#if NCNN_VULKAN
    ncnn::VkMat gamma_gpu_;
    std::shared_ptr<ncnn::Pipeline> pipeline_;
#endif
};

// 5. MossVPermute: extracts V slice from [in_stride, S] at col_offset and transposes to [D, S, H].
class MossVPermute : public ncnn::Layer
{
public:
    MossVPermute()
    {
        one_blob_only = true;
        support_inplace = false;
        support_vulkan = true;
        support_vulkan_packing = false;
        support_vulkan_any_packing = false;
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
        num_heads_ = pd.get(0, 0);
        head_dim_ = pd.get(1, 0);
        col_offset_ = pd.get(2, 0);
        return (num_heads_ > 0 && head_dim_ > 0 && col_offset_ >= 0) ? 0 : -1;
    }

    int forward(const ncnn::Mat& bottom_blob, ncnn::Mat& top_blob, const ncnn::Option& opt) const override
    {
        const int seq_len = bottom_blob.h;
        top_blob.create(head_dim_, seq_len, num_heads_, static_cast<size_t>(4u), opt.blob_allocator);
        if (top_blob.empty())
            return -100;

        for (int h = 0; h < num_heads_; ++h)
        {
            ncnn::Mat out_head = top_blob.channel(h);
            for (int s = 0; s < seq_len; ++s)
            {
                const float* src = bottom_blob.row(s) + static_cast<size_t>(col_offset_) + static_cast<size_t>(h) * head_dim_;
                float* dst = out_head.row(s);
                for (int d = 0; d < head_dim_; ++d)
                    dst[d] = src[d];
            }
        }
        return 0;
    }

#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override
    {
        static std::vector<uint32_t> spirv_cache[16];
        static std::map<std::pair<const ncnn::VulkanDevice*, int>, std::weak_ptr<ncnn::Pipeline>> pipe_cache;
        static std::mutex cache_mutex;
        static const char* kShader = R"glsl(
#version 450
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
layout(binding = 0) readonly buffer InBlob { sfp in_data[]; };
layout(binding = 1) writeonly buffer OutBlob { sfp out_data[]; };
layout(push_constant) uniform parameter
{
    int num_heads;
    int head_dim;
    int seq_len;
    int in_stride;
    int out_cstep;
    int col_offset;
} p;
void main()
{
    const int d = int(gl_GlobalInvocationID.x);
    const int s = int(gl_WorkGroupID.y);
    const int h = int(gl_WorkGroupID.z);
    if (d >= p.head_dim || s >= p.seq_len || h >= p.num_heads)
        return;

    const float v = float(buffer_ld1(in_data, s * p.in_stride + p.col_offset + h * p.head_dim + d));
    buffer_st1(out_data, h * p.out_cstep + s * p.head_dim + d, afp(v));
}
)glsl";
        pipeline_ = create_cached_pipeline(vkdev, opt, kShader, 128, 1, 1, spirv_cache, pipe_cache, cache_mutex);
        return pipeline_ ? 0 : -1;
    }

    int destroy_pipeline(const ncnn::Option&) override
    {
        pipeline_.reset();
        return 0;
    }

    int forward(const ncnn::VkMat& bottom_blob, ncnn::VkMat& top_blob, ncnn::VkCompute& cmd,
        const ncnn::Option& opt) const override
    {
        const int seq_len = bottom_blob.h;
        top_blob.create(head_dim_, seq_len, num_heads_, bottom_blob.elemsize, opt.blob_vkallocator);
        if (top_blob.empty())
            return -100;

        std::vector<ncnn::VkMat> bindings(2);
        bindings[0] = bottom_blob;
        bindings[1] = top_blob;

        std::vector<ncnn::vk_constant_type> constants(6);
        constants[0].i = num_heads_;
        constants[1].i = head_dim_;
        constants[2].i = seq_len;
        constants[3].i = bottom_blob.w;
        constants[4].i = static_cast<int>(top_blob.cstep);
        constants[5].i = col_offset_;

        ncnn::VkMat dispatcher;
        dispatcher.w = head_dim_;
        dispatcher.h = seq_len;
        dispatcher.c = num_heads_;
        cmd.record_pipeline(pipeline_.get(), bindings, constants, dispatcher);
        return 0;
    }
#endif // NCNN_VULKAN

private:
    int num_heads_ = 0;
    int head_dim_ = 0;
    int col_offset_ = 0;
#if NCNN_VULKAN
    std::shared_ptr<ncnn::Pipeline> pipeline_;
#endif
};

ncnn::Layer* create_moss_ada_rmsnorm(void*)
{
    return new MossAdaRMSNorm();
}

ncnn::Layer* create_moss_gated_residual(void*)
{
    return new MossGatedResidual();
}

ncnn::Layer* create_moss_situ(void*)
{
    return new MossSitu();
}

ncnn::Layer* create_moss_qk_rope_norm(void*)
{
    return new MossQKRopeNorm();
}

ncnn::Layer* create_moss_v_permute(void*)
{
    return new MossVPermute();
}

// 6. MossFlashAttention: Cached-Q + Prefetch-K cooperative BF16 FlashAttention for long-sequence DiT.
// Falls back to stock ncnn::SDPA when preconditions or hardware capabilities do not match.
class MossFlashAttention : public ncnn::Layer
{
public:
    MossFlashAttention()
    {
        one_blob_only = false;
        support_inplace = false;
        support_vulkan = true;
        support_vulkan_packing = false;
        support_vulkan_any_packing = false;
    }

    ~MossFlashAttention() override
    {
        if (sdpa_fallback_ != nullptr)
        {
            delete sdpa_fallback_;
            sdpa_fallback_ = nullptr;
        }
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
        scale_ = pd.get(0, 0.08838834764831845f);
        return 0;
    }

    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs,
        const ncnn::Option& opt) const override
    {
        if (sdpa_fallback_ == nullptr)
            return -1;
        return sdpa_fallback_->forward(bottom_blobs, top_blobs, opt);
    }

#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override
    {
        if (sdpa_fallback_ != nullptr)
        {
            sdpa_fallback_->destroy_pipeline(opt);
            delete sdpa_fallback_;
            sdpa_fallback_ = nullptr;
        }

        sdpa_fallback_ = (vkdev != nullptr) ? ncnn::create_layer_vulkan(ncnn::LayerType::SDPA)
                                            : ncnn::create_layer(ncnn::LayerType::SDPA);
        if (sdpa_fallback_ == nullptr)
            return -1;
        sdpa_fallback_->vkdev = vkdev;
        ncnn::ParamDict pd;
        pd.set(5, 0);
        pd.set(6, scale_);
        pd.set(7, 0);
        if (sdpa_fallback_->load_param(pd) != 0
            || sdpa_fallback_->load_model(ncnn::ModelBinFromMatArray(nullptr)) != 0
            || sdpa_fallback_->create_pipeline(opt) != 0)
            return -1;

        pipeline_.reset();
        if (vkdev == nullptr || !opt.use_bf16_storage || !opt.use_cooperative_matrix)
            return 0;

        const auto& info = vkdev->info;
        const uint32_t ops = info.support_subgroup_ops();
        const uint32_t shuffle = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
        const bool compute_subgroups = (info.querySubgroupProperties().supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
        if (!compute_subgroups || (ops & shuffle) != shuffle || !info.support_VK_KHR_cooperative_matrix()
            || !info.queryMaintenance4Features().maintenance4
            || !info.queryVulkanMemoryModelFeatures().vulkanMemoryModel
            || !info.queryShaderBfloat16Features().shaderBFloat16CooperativeMatrix
            || info.vendor_id() == 0x5143)
            return 0;

        int cm_m = 0, cm_n = 0, cm_k = 0, cm_sg = 0;
        info.get_optimal_cooperative_matrix_mnk(1024, 1024, 1024, VK_COMPONENT_TYPE_BFLOAT16_KHR,
            VK_COMPONENT_TYPE_FLOAT32_KHR, VK_SCOPE_SUBGROUP_KHR, cm_m, cm_n, cm_k, cm_sg);
        if (cm_m <= 0 || cm_n <= 0 || cm_k <= 0 || cm_sg <= 0 || (cm_n % 8) != 0 || (cm_k % 8) != 0
            || (128 % cm_n) != 0)
            return 0;

        bool conversions = false, matrix_reductions = false;
        if (info.support_VK_EXT_cooperative_matrix_maintenance1())
        {
            const auto& f = info.queryCooperativeMatrixMaintenance1Features();
            conversions = f.cooperativeMatrixConversions;
            matrix_reductions = f.cooperativeMatrixReductions && f.cooperativeMatrixPerElementOperations;
        }
        else if (info.support_VK_NV_cooperative_matrix2())
        {
            const auto& f = info.queryCooperativeMatrix2FeaturesNV();
            conversions = f.cooperativeMatrixConversions;
            matrix_reductions = f.cooperativeMatrixReductions && f.cooperativeMatrixPerElementOperations;
        }

        const bool convert_p = (cm_n == cm_k) && conversions;
        const uint32_t out_tiles = static_cast<uint32_t>(128 / cm_n);
        const int p_n = 2;
        const bool unroll_v = info.support_VK_EXT_cooperative_matrix_maintenance1() && matrix_reductions
            && convert_p && (static_cast<uint64_t>(cm_m) * cm_n <= 8ull * cm_sg) && ((out_tiles % 2) == 0);
        const int wg_m = unroll_v ? 4 : 2;
        const int v_n = unroll_v ? 2 : 1;
        const bool stage_keys = unroll_v && (wg_m == 4);
        const bool cache_q_reg = stage_keys || (!matrix_reductions && static_cast<uint64_t>(cm_m) * 128 <= 64ull * cm_sg);
        const int cache_q = cache_q_reg ? 1 : 0;
        const int prefetch_k = stage_keys ? 2 : 0;
        const int sg_m = 1;
        const int threads = cm_sg * wg_m;
        const auto& limits = info.physicalDeviceProperties().limits;
        if (static_cast<uint32_t>(wg_m) > info.max_compute_workgroup_subgroups()
            || static_cast<uint32_t>(threads) > limits.maxComputeWorkGroupInvocations
            || static_cast<uint32_t>(threads) > limits.maxComputeWorkGroupSize[0])
            return 0;

        static std::vector<uint32_t> spirv_cache[2][16];
        static std::map<std::pair<const ncnn::VulkanDevice*, int>, std::weak_ptr<ncnn::Pipeline>> pipe_cache[2];
        static std::mutex cache_mutex;

        const int cvt_idx = convert_p ? 1 : 0;
        const int key = spirv_cache_key(opt);
        const char* shader_src = get_moss_attention_cm_shader(convert_p).c_str();

        std::lock_guard<std::mutex> lock(cache_mutex);
        const auto pipe_key = std::make_pair(vkdev, key);
        if (auto existing = pipe_cache[cvt_idx][pipe_key].lock())
        {
            pipeline_ = existing;
            tile_rows_ = cm_m * sg_m * wg_m;
            threads_ = threads;
            return 0;
        }

        if (spirv_cache[cvt_idx][key].empty())
        {
            if (ncnn::compile_spirv_module(shader_src, opt, spirv_cache[cvt_idx][key]) != 0)
                return 0;
        }
        const auto& spirv = spirv_cache[cvt_idx][key];
        std::vector<ncnn::vk_specialization_type> specs(13);
        specs[0].i = cm_m;
        specs[1].i = cm_n;
        specs[2].i = cm_k;
        specs[3].i = cm_sg;
        specs[4].i = sg_m;
        specs[5].i = wg_m;
        specs[6].i = p_n;
        specs[7].i = v_n;
        specs[8].i = cache_q;
        specs[9].i = prefetch_k;
        specs[10].i = 128;
        specs[11].i = static_cast<int>(out_tiles);
        specs[12].i = 1;

        auto pipe = std::make_shared<ncnn::Pipeline>(vkdev);
        pipe->set_subgroup_size(cm_sg);
        pipe->set_local_size_xyz(threads, 1, 1);
        if (pipe->create(spirv.data(), spirv.size() * sizeof(uint32_t), specs) != 0
            || pipe->shader_info().binding_count != 4 || pipe->shader_info().push_constant_count != 13)
            return 0;

        pipe_cache[cvt_idx][pipe_key] = pipe;
        pipeline_ = std::move(pipe);
        tile_rows_ = cm_m * sg_m * wg_m;
        threads_ = threads;
        return 0;
    }

    int destroy_pipeline(const ncnn::Option& opt) override
    {
        pipeline_.reset();
        if (sdpa_fallback_ != nullptr)
        {
            sdpa_fallback_->destroy_pipeline(opt);
            delete sdpa_fallback_;
            sdpa_fallback_ = nullptr;
        }
        return 0;
    }

    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs,
        ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        const ncnn::VkMat& query = bottom_blobs[0];
        const ncnn::VkMat& key = bottom_blobs[1];
        const ncnn::VkMat& value = bottom_blobs[2];
        if (pipeline_ && query.w == 128 && key.w == 128 && value.w == 128 && (query.cstep % 8) == 0
            && (key.cstep % 8) == 0 && (value.cstep % 8) == 0)
        {
            ncnn::VkMat& top_blob = top_blobs[0];
            top_blob.create(128, query.h, query.c, query.elemsize, opt.blob_vkallocator);
            if (top_blob.empty())
                return -100;
            if ((top_blob.cstep % 8) == 0)
            {
                std::vector<ncnn::VkMat> bindings(4);
                bindings[0] = query;
                bindings[1] = key;
                bindings[2] = value;
                bindings[3] = top_blob;

                std::vector<ncnn::vk_constant_type> constants(13);
                constants[0].f = scale_;
                constants[1].i = query.h;
                constants[2].i = key.h;
                constants[3].i = query.c;
                constants[4].i = static_cast<int>(query.cstep);
                constants[5].i = static_cast<int>(key.cstep);
                constants[6].i = static_cast<int>(value.cstep);
                constants[7].i = static_cast<int>(top_blob.cstep);
                constants[8].u32 = 0u;
                constants[9].u32 = 0u;
                constants[10].u32 = 0u;
                constants[11].u32 = 0u;
                constants[12].u32 = 0u;

                const int blocks_y = (query.h + tile_rows_ - 1) / tile_rows_;
                ncnn::VkMat dispatcher;
                dispatcher.w = blocks_y * threads_;
                dispatcher.h = 1;
                dispatcher.c = query.c;
                cmd.record_pipeline(pipeline_.get(), bindings, constants, dispatcher);
                return 0;
            }
            top_blob.release();
        }
        return sdpa_fallback_->forward(bottom_blobs, top_blobs, cmd, opt);
    }
#endif // NCNN_VULKAN

private:
    float scale_ = 0.08838834764831845f;
    ncnn::Layer* sdpa_fallback_ = nullptr;
#if NCNN_VULKAN
    std::shared_ptr<ncnn::Pipeline> pipeline_;
    int tile_rows_ = 0;
    int threads_ = 0;
#endif
};

// 7. MossFusedFfnUpGate: L2-swizzled Cooperative Matrix GEMM + SiTU epilogue for DiT FFN.
// Falls back to Gemm + MossSitu when BF16 cooperative matrix is not active (e.g. FP32 mode).
class MossFusedFfnUpGate : public ncnn::Layer
{
public:
    MossFusedFfnUpGate()
    {
        one_blob_only = true;
        support_inplace = false;
        support_vulkan = true;
        support_vulkan_packing = false;
        support_vulkan_any_packing = false;
    }

    ~MossFusedFfnUpGate() override
    {
        delete gemm_fallback_;
        delete situ_fallback_;
        gemm_fallback_ = nullptr;
        situ_fallback_ = nullptr;
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
        in_dim_ = pd.get(0, 0);
        ffn_dim_ = pd.get(1, 0);
        return (in_dim_ > 0 && ffn_dim_ > 0 && (in_dim_ % 4) == 0 && (ffn_dim_ % 4) == 0) ? 0 : -1;
    }

    int load_model(const ncnn::ModelBin& mb) override
    {
        if ((in_dim_ % 2) != 0)
            return -100;
        // Load raw untagged BF16 bytes (2 bytes/elem) to avoid BF16->FP32->BF16 roundtrip.
        weight_bf16_ = mb.load(in_dim_ / 2, 2 * ffn_dim_, 1);
        weight_raw_.release();
        return weight_bf16_.empty() ? -100 : 0;
    }

    bool ensure_weight_raw() const
    {
        if (!weight_raw_.empty())
            return true;
        if (weight_bf16_.empty())
            return false;
        weight_raw_.create(in_dim_, 2 * ffn_dim_, static_cast<size_t>(4u));
        if (weight_raw_.empty())
            return false;
        const uint16_t* src = reinterpret_cast<const uint16_t*>(weight_bf16_.data);
        float* dst = weight_raw_;
        const size_t total = static_cast<size_t>(in_dim_) * static_cast<size_t>(2 * ffn_dim_);
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < static_cast<int64_t>(total); ++i)
            dst[i] = ncnn::bfloat16_to_float32(src[i]);
        return true;
    }

    int forward(const ncnn::Mat& bottom_blob, ncnn::Mat& top_blob, const ncnn::Option& opt) const override
    {
        if (!ensure_weight_raw())
            return -100;
        const int seq_len = bottom_blob.h;
        top_blob.create(ffn_dim_, seq_len, static_cast<size_t>(4u), opt.blob_allocator);
        if (top_blob.empty())
            return -100;

        const float* w = weight_raw_;
        for (int r = 0; r < seq_len; ++r)
        {
            const float* xr = bottom_blob.row(r);
            float* yr = top_blob.row(r);
            for (int o = 0; o < ffn_dim_; ++o)
            {
                const float* wu = w + static_cast<size_t>(o) * in_dim_;
                const float* wg = w + static_cast<size_t>(ffn_dim_ + o) * in_dim_;
                double su = 0.0, sg = 0.0;
                for (int i = 0; i < in_dim_; ++i)
                {
                    const double xv = static_cast<double>(xr[i]);
                    su += xv * static_cast<double>(wu[i]);
                    sg += xv * static_cast<double>(wg[i]);
                }
                const float h = static_cast<float>(su);
                const float g = static_cast<float>(sg);
                const float sig = 1.0f / (1.0f + std::exp(-g));
                yr[o] = (4.0f * std::tanh(g * 0.25f) * sig) * (25.0f * std::tanh(h * 0.04f));
            }
        }
        return 0;
    }

#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override
    {
        pipeline_.reset();
        weight_packed_.release();
        if (gemm_fallback_ != nullptr)
        {
            gemm_fallback_->destroy_pipeline(opt);
            delete gemm_fallback_;
            gemm_fallback_ = nullptr;
        }
        if (situ_fallback_ != nullptr)
        {
            situ_fallback_->destroy_pipeline(opt);
            delete situ_fallback_;
            situ_fallback_ = nullptr;
        }

        const bool try_bf16_cm = (vkdev != nullptr && opt.use_bf16_storage && opt.use_cooperative_matrix
            && vkdev->info.support_VK_KHR_cooperative_matrix()
            && vkdev->info.queryShaderBfloat16Features().shaderBFloat16CooperativeMatrix
            && vkdev->info.queryMaintenance4Features().maintenance4
            && vkdev->info.queryVulkanMemoryModelFeatures().vulkanMemoryModel);

        if (try_bf16_cm)
        {
            const auto& info = vkdev->info;
            int cm_m = 0, cm_n = 0, cm_k = 0, cm_sg = 0;
            info.get_optimal_cooperative_matrix_mnk(1024, ffn_dim_, in_dim_, VK_COMPONENT_TYPE_BFLOAT16_KHR,
                VK_COMPONENT_TYPE_FLOAT32_KHR, VK_SCOPE_SUBGROUP_KHR, cm_m, cm_n, cm_k, cm_sg);
            if (cm_m > 0 && cm_n > 0 && cm_k > 0 && cm_sg > 0 && (cm_m % 4) == 0 && (cm_n % 4) == 0
                && (cm_k % 4) == 0 && (in_dim_ % cm_k) == 0)
            {
                int sg_m = 2, sg_n = 2, sg_k = 2, wg_m = 2, wg_n = 2;
                const auto& limits = info.physicalDeviceProperties().limits;
                auto fits_limits = [&](int sm, int sn, int sk, int wm, int wn) {
                    const uint32_t threads = static_cast<uint32_t>(cm_sg * wm * wn);
                    if (threads > limits.maxComputeWorkGroupInvocations || threads > limits.maxComputeWorkGroupSize[0]
                        || static_cast<uint32_t>(wm * wn) > info.max_compute_workgroup_subgroups())
                        return false;
                    const size_t block_nd4 = static_cast<size_t>(cm_n / 4) * sn * wn;
                    const size_t block_k = static_cast<size_t>(cm_k) * sk;
                    const size_t smem_a = static_cast<size_t>(wm) * sm * sk * cm_m * (cm_k / 4) * 8u;
                    const size_t smem_b = info.prefer_shader_local_memory() ? (block_k * block_nd4 * 2u * 8u) : 0u;
                    const size_t smem_o = static_cast<size_t>(wm * wn) * cm_m * (cm_n / 4) * 8u * 2u;
                    return (smem_a + smem_b + smem_o) <= limits.maxComputeSharedMemorySize;
                };
                while (!fits_limits(sg_m, sg_n, sg_k, wg_m, wg_n))
                {
                    if (sg_k > 1)
                        sg_k = 1;
                    else if (wg_n > 1)
                        wg_n = 1;
                    else if (wg_m > 1)
                        wg_m = 1;
                    else if (sg_n > 1)
                        sg_n = 1;
                    else if (sg_m > 1)
                        sg_m = 1;
                    else
                        break;
                }
                if (fits_limits(sg_m, sg_n, sg_k, wg_m, wg_n))
                {
                    const int bn = cm_n * sg_n * wg_n;
                    const int padded_n = (ffn_dim_ + bn - 1) / bn * bn;
                    weight_packed_.create(2 * padded_n * in_dim_, static_cast<size_t>(2u));
                    if (!weight_packed_.empty())
                    {
                        const uint16_t* src = reinterpret_cast<const uint16_t*>(weight_bf16_.data);
                        uint16_t* dst = weight_packed_;
                        const int num_col_blocks = padded_n / bn;
#pragma omp parallel for schedule(static)
                        for (int col_idx = 0; col_idx < num_col_blocks; ++col_idx)
                        {
                            const int col = col_idx * bn;
                            uint16_t* panel = dst + static_cast<size_t>(col) * in_dim_ * 2u;
                            for (int kb = 0; kb < in_dim_; kb += cm_k)
                            {
                                for (int bank = 0; bank < 2; ++bank)
                                {
                                    for (int nb = 0; nb < bn; nb += cm_n)
                                    {
                                        for (int i = 0; i < cm_k; ++i)
                                        {
                                            for (int j = 0; j < cm_n; ++j)
                                            {
                                                const int out = col + nb + j;
                                                uint16_t val = 0;
                                                if (out < ffn_dim_)
                                                    val = src[static_cast<size_t>(bank * ffn_dim_ + out) * in_dim_ + kb + i];
                                                *panel++ = val;
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        static std::vector<uint32_t> spirv_cache[16];
                        static std::map<std::pair<const ncnn::VulkanDevice*, int>, std::weak_ptr<ncnn::Pipeline>>
                            pipe_cache;
                        static std::mutex cache_mutex;

                        const int key = spirv_cache_key(opt);
                        std::lock_guard<std::mutex> lock(cache_mutex);
                        const auto pipe_key = std::make_pair(vkdev, key);
                        if (auto existing = pipe_cache[pipe_key].lock())
                        {
                            pipeline_ = existing;
                            tile_m_ = cm_m * sg_m * wg_m;
                            tile_n_ = bn;
                            local_x_ = cm_sg * wg_m * wg_n;
                            weight_bf16_.release();
                            weight_raw_.release();
                            return 0;
                        }

                        if (spirv_cache[key].empty())
                        {
                            if (ncnn::compile_spirv_module(kMossFfnCmGateShader, opt, spirv_cache[key]) != 0)
                                spirv_cache[key].clear();
                        }
                        if (!spirv_cache[key].empty())
                        {
                            std::vector<ncnn::vk_specialization_type> specs(9);
                            specs[0].i = cm_m;
                            specs[1].i = cm_n;
                            specs[2].i = cm_k;
                            specs[3].i = cm_sg;
                            specs[4].i = sg_m;
                            specs[5].i = sg_n;
                            specs[6].i = sg_k;
                            specs[7].i = wg_m;
                            specs[8].i = wg_n;

                            auto pipe = std::make_shared<ncnn::Pipeline>(vkdev);
                            pipe->set_subgroup_size(cm_sg);
                            pipe->set_local_size_xyz(cm_sg * wg_m * wg_n, 1, 1);
                            if (pipe->create(spirv_cache[key].data(), spirv_cache[key].size() * sizeof(uint32_t), specs) == 0)
                            {
                                pipe_cache[pipe_key] = pipe;
                                pipeline_ = std::move(pipe);
                                tile_m_ = cm_m * sg_m * wg_m;
                                tile_n_ = bn;
                                local_x_ = cm_sg * wg_m * wg_n;
                                weight_bf16_.release();
                                weight_raw_.release();
                                return 0;
                            }
                        }
                        weight_packed_.release();
                    }
                }
            }
        }

        // Fallback: Gemm + MossSitu (for FP32 verification or non-BF16-CM GPUs)
        if (!ensure_weight_raw())
            return -1;
        gemm_fallback_ = (vkdev != nullptr) ? ncnn::create_layer_vulkan(ncnn::LayerType::Gemm)
                                            : ncnn::create_layer(ncnn::LayerType::Gemm);
        situ_fallback_ = new MossSitu();
        if (gemm_fallback_ == nullptr || situ_fallback_ == nullptr)
            return -1;
        gemm_fallback_->vkdev = vkdev;
        situ_fallback_->vkdev = vkdev;

        ncnn::ParamDict gpd;
        gpd.set(3, 1);
        gpd.set(5, 1);
        gpd.set(8, 2 * ffn_dim_);
        gpd.set(9, in_dim_);
        ncnn::ParamDict spd;
        spd.set(0, ffn_dim_);
        ncnn::Mat wb[1] = { weight_raw_ };
        ncnn::ModelBinFromMatArray mb_gemm(wb);
        ncnn::ModelBinFromMatArray mb_empty(nullptr);
        if (gemm_fallback_->load_param(gpd) != 0 || gemm_fallback_->load_model(mb_gemm) != 0
            || gemm_fallback_->create_pipeline(opt) != 0 || situ_fallback_->load_param(spd) != 0
            || situ_fallback_->load_model(mb_empty) != 0 || situ_fallback_->create_pipeline(opt) != 0)
            return -1;
        return 0;
    }

    int destroy_pipeline(const ncnn::Option& opt) override
    {
        pipeline_.reset();
        if (gemm_fallback_ != nullptr)
        {
            gemm_fallback_->destroy_pipeline(opt);
            delete gemm_fallback_;
            gemm_fallback_ = nullptr;
        }
        if (situ_fallback_ != nullptr)
        {
            situ_fallback_->destroy_pipeline(opt);
            delete situ_fallback_;
            situ_fallback_ = nullptr;
        }
        return 0;
    }

    int upload_model(ncnn::VkTransfer& cmd, const ncnn::Option& opt) override
    {
        if (pipeline_)
        {
            cmd.record_upload(weight_packed_, weight_gpu_, opt);
            weight_packed_.release();
            return 0;
        }
        if (gemm_fallback_ != nullptr)
            return gemm_fallback_->upload_model(cmd, opt);
        return 0;
    }

    int forward(const ncnn::VkMat& bottom_blob, ncnn::VkMat& top_blob, ncnn::VkCompute& cmd,
        const ncnn::Option& opt) const override
    {
        if (pipeline_)
        {
            const int seq_len = bottom_blob.h;
            top_blob.create(ffn_dim_, seq_len, bottom_blob.elemsize, opt.blob_vkallocator);
            if (top_blob.empty())
                return -100;

            std::vector<ncnn::VkMat> bindings(3);
            bindings[0] = bottom_blob;
            bindings[1] = weight_gpu_;
            bindings[2] = top_blob;

            std::vector<ncnn::vk_constant_type> constants(7);
            constants[0].i = in_dim_;
            constants[1].i = ffn_dim_;
            constants[2].i = seq_len;
            constants[3].i = 0;
            constants[4].i = 0;
            constants[5].i = 1;
            constants[6].i = 1;

            ncnn::VkMat dispatcher;
            dispatcher.w = ((ffn_dim_ + tile_n_ - 1) / tile_n_) * local_x_;
            dispatcher.h = (seq_len + tile_m_ - 1) / tile_m_;
            dispatcher.c = 1;
            cmd.record_pipeline(pipeline_.get(), bindings, constants, dispatcher);
            return 0;
        }

        std::vector<ncnn::VkMat> g_in(1, bottom_blob);
        std::vector<ncnn::VkMat> g_out(1);
        if (gemm_fallback_->forward(g_in, g_out, cmd, opt) != 0)
            return -1;
        ncnn::VkMat g_unpacked = g_out[0];
        if (g_unpacked.elempack != 1)
        {
            ncnn::VkMat tmp;
            vkdev->convert_packing(g_unpacked, tmp, 1, cmd, opt);
            g_unpacked = tmp;
        }
        return situ_fallback_->forward(g_unpacked, top_blob, cmd, opt);
    }

    const ncnn::VkMat& weight_gpu() const { return weight_gpu_; }
    ncnn::VkMat& weight_gpu() { return weight_gpu_; }
    bool is_fused_active() const { return pipeline_ != nullptr; }
#endif // NCNN_VULKAN

private:
    int in_dim_ = 0;
    int ffn_dim_ = 0;
    ncnn::Mat weight_bf16_;
    mutable ncnn::Mat weight_raw_;
    ncnn::Mat weight_packed_;
    ncnn::Layer* gemm_fallback_ = nullptr;
    ncnn::Layer* situ_fallback_ = nullptr;
#if NCNN_VULKAN
    ncnn::VkMat weight_gpu_;
    std::shared_ptr<ncnn::Pipeline> pipeline_;
    int tile_m_ = 64;
    int tile_n_ = 64;
    int local_x_ = 128;
#endif
};
} // namespace

void register_dit_fused_layers(ncnn::Net& net)
{
    net.register_custom_layer("MossAdaRMSNorm", create_moss_ada_rmsnorm);
    net.register_custom_layer("MossGatedResidual", create_moss_gated_residual);
    net.register_custom_layer("MossSitu", create_moss_situ);
    net.register_custom_layer("MossQKRopeNorm", create_moss_qk_rope_norm);
    net.register_custom_layer("MossVPermute", create_moss_v_permute);
    net.register_custom_layer("MossFlashAttention",
        [](void*) -> ncnn::Layer* { return new MossFlashAttention(); });
    net.register_custom_layer("MossFusedFfnUpGate",
        [](void*) -> ncnn::Layer* { return new MossFusedFfnUpGate(); });
}

#if NCNN_VULKAN
bool clone_dit_fused_layer_weights(const ncnn::Layer* src, ncnn::Layer* dst, ncnn::VkCompute& cmd,
    const ncnn::Option& opt)
{
    if (src == nullptr || dst == nullptr || src->type != dst->type)
        return false;
    if (src->type == "MossAdaRMSNorm")
    {
        const auto* s = static_cast<const MossAdaRMSNorm*>(src);
        auto* d = static_cast<MossAdaRMSNorm*>(dst);
        d->gamma_gpu().release();
        cmd.record_clone(s->gamma_gpu(), d->gamma_gpu(), opt);
        return true;
    }
    if (src->type == "MossQKRopeNorm")
    {
        const auto* s = static_cast<const MossQKRopeNorm*>(src);
        auto* d = static_cast<MossQKRopeNorm*>(dst);
        d->gamma_gpu().release();
        cmd.record_clone(s->gamma_gpu(), d->gamma_gpu(), opt);
        return true;
    }
    if (src->type == "MossFusedFfnUpGate")
    {
        const auto* s = static_cast<const MossFusedFfnUpGate*>(src);
        auto* d = static_cast<MossFusedFfnUpGate*>(dst);
        if (s->is_fused_active())
        {
            d->weight_gpu().release();
            cmd.record_clone(s->weight_gpu(), d->weight_gpu(), opt);
            return true;
        }
        return false;
    }
    return false;
}
#endif
} // namespace moss
