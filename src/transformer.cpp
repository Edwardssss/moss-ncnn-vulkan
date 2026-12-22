// SPDX-License-Identifier: Apache-2.0
#include "transformer.h"

#include "layers/dit_fused_ops.h"
#include "moss_config.h"
#include "safetensors.h"
#include "scheduler.h"

#include <datareader.h>
#include <gpu.h>
#include <mat.h>
#include <net.h>
#include <pipelinecache.h>
#if NCNN_VULKAN
#include <command.h>
#include <layer/vulkan/gemm_vulkan.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <thread>
#include <unordered_set>
#include <vector>

namespace moss
{
namespace
{
constexpr int kDitHeadDim = kDitHiddenSize / kDitNumHeads; // 128
constexpr int kDitTextDim = 4096;
constexpr int kDitFreqDim = 256;
constexpr float kDitRopeBase = 10000.0f;

inline float bf16_to_f32(uint16_t v)
{
    const uint32_t bits = static_cast<uint32_t>(v) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

struct WeightEntry
{
    const float* f32_data = nullptr;
    const uint16_t* bf16_data = nullptr;
    size_t count = 0;
    bool has_tag = false;
    bool raw_bf16 = false;
};

class MemoryDataReader : public ncnn::DataReader
{
public:
    explicit MemoryDataReader(std::vector<WeightEntry> entries)
        : entries_(std::move(entries))
    {
    }

    size_t read(void* buf, size_t size) const override
    {
        uint8_t* dst = static_cast<uint8_t*>(buf);
        size_t total_read = 0;

        while (total_read < size && entry_idx_ < entries_.size())
        {
            const WeightEntry& e = entries_[entry_idx_];
            const size_t tag_bytes = e.has_tag ? 4u : 0u;
            const bool is_bf16_raw = (e.bf16_data != nullptr && (e.has_tag || e.raw_bf16));
            const size_t raw_bytes = is_bf16_raw ? (e.count * sizeof(uint16_t)) : (e.count * sizeof(float));
            const size_t data_bytes = is_bf16_raw ? ((raw_bytes + 3u) & ~size_t(3u)) : raw_bytes;
            const size_t entry_bytes = tag_bytes + data_bytes;

            if (entry_offset_ < tag_bytes)
            {
                const uint32_t tag = is_bf16_raw ? 0x01348B83u : 0u;
                uint8_t tag_buf[4];
                std::memcpy(tag_buf, &tag, sizeof(tag));
                const size_t avail = tag_bytes - entry_offset_;
                const size_t chunk = std::min(size - total_read, avail);
                std::memcpy(dst + total_read, tag_buf + entry_offset_, chunk);
                total_read += chunk;
                entry_offset_ += chunk;
            }
            else if (entry_offset_ < entry_bytes)
            {
                const size_t data_off = entry_offset_ - tag_bytes;
                const size_t avail = entry_bytes - entry_offset_;
                const size_t chunk = std::min(size - total_read, avail);

                if (e.f32_data != nullptr)
                {
                    std::memcpy(dst + total_read,
                        reinterpret_cast<const uint8_t*>(e.f32_data) + data_off, chunk);
                }
                else if (e.bf16_data != nullptr)
                {
                    if (is_bf16_raw)
                    {
                        const uint8_t* src = reinterpret_cast<const uint8_t*>(e.bf16_data);
                        const size_t copy_bytes = (data_off < raw_bytes)
                            ? std::min(chunk, raw_bytes - data_off)
                            : 0u;
                        if (copy_bytes > 0)
                            std::memcpy(dst + total_read, src + data_off, copy_bytes);
                        if (copy_bytes < chunk)
                            std::memset(dst + total_read + copy_bytes, 0, chunk - copy_bytes);
                    }
                    else if ((data_off % sizeof(float)) == 0 && (chunk % sizeof(float)) == 0)
                    {
                        const size_t first_idx = data_off / sizeof(float);
                        const size_t n_floats = chunk / sizeof(float);
                        float* out = reinterpret_cast<float*>(dst + total_read);
                        for (size_t i = 0; i < n_floats; ++i)
                            out[i] = bf16_to_f32(e.bf16_data[first_idx + i]);
                    }
                    else
                    {
                        for (size_t b = 0; b < chunk; ++b)
                        {
                            const size_t byte_pos = data_off + b;
                            const float val = bf16_to_f32(e.bf16_data[byte_pos / sizeof(float)]);
                            uint8_t raw[sizeof(float)];
                            std::memcpy(raw, &val, sizeof(float));
                            dst[total_read + b] = raw[byte_pos % sizeof(float)];
                        }
                    }
                }

                total_read += chunk;
                entry_offset_ += chunk;
            }

            if (entry_offset_ >= entry_bytes)
            {
                ++entry_idx_;
                entry_offset_ = 0;
            }
        }

        return total_read;
    }

private:
    std::vector<WeightEntry> entries_;
    mutable size_t entry_idx_ = 0;
    mutable size_t entry_offset_ = 0;
};

WeightEntry f32_entry(const std::vector<float>& vec, bool has_tag)
{
    return WeightEntry { vec.data(), nullptr, vec.size(), has_tag };
}

WeightEntry bf16_entry(const std::vector<uint16_t>& vec, bool has_tag)
{
    return WeightEntry { nullptr, vec.data(), vec.size(), has_tag, false };
}

WeightEntry bf16_raw_entry(const std::vector<uint16_t>& vec)
{
    return WeightEntry { nullptr, vec.data(), vec.size(), false, true };
}

bool parse_index_json(std::string& error, const std::string& path, std::map<std::string, std::string>& weight_map)
{
    std::ifstream file(path, std::ios::binary);
    if (!file)
        return false;

    std::ostringstream ss;
    ss << file.rdbuf();
    const std::string data = ss.str();

    const size_t wm = data.find("\"weight_map\"");
    if (wm == std::string::npos)
    {
        error = "missing weight_map in " + path;
        return false;
    }
    const size_t open_brace = data.find('{', wm);
    if (open_brace == std::string::npos)
    {
        error = "malformed weight_map in " + path;
        return false;
    }

    size_t pos = open_brace + 1;
    auto skip_ws = [&]() {
        while (pos < data.size()
            && (data[pos] == ' ' || data[pos] == '\t' || data[pos] == '\n' || data[pos] == '\r'))
            ++pos;
    };
    auto read_str = [&](std::string& out) -> bool {
        skip_ws();
        if (pos >= data.size() || data[pos] != '"')
            return false;
        ++pos;
        out.clear();
        while (pos < data.size())
        {
            const char c = data[pos++];
            if (c == '"')
                return true;
            if (c == '\\' && pos < data.size())
                out.push_back(data[pos++]);
            else
                out.push_back(c);
        }
        return false;
    };

    while (pos < data.size())
    {
        skip_ws();
        if (pos < data.size() && data[pos] == '}')
            return true;
        std::string key;
        std::string val;
        if (!read_str(key))
            break;
        skip_ws();
        if (pos >= data.size() || data[pos] != ':')
            break;
        ++pos;
        if (!read_str(val))
            break;
        weight_map[key] = val;
        skip_ws();
        if (pos < data.size() && data[pos] == ',')
            ++pos;
    }

    error = "failed parsing weight_map in " + path;
    return false;
}

class ShardedTransformerWeights
{
public:
    bool open(std::string& error, const std::string& model_dir)
    {
        dir_ = model_dir + "/transformer";
        const std::string index_path = dir_ + "/diffusion_pytorch_model.safetensors.index.json";
        std::ifstream test_index(index_path, std::ios::binary);
        if (test_index)
        {
            test_index.close();
            if (!parse_index_json(error, index_path, weight_map_))
                return false;
        }
        else
        {
            single_file_ = dir_ + "/diffusion_pytorch_model.safetensors";
        }
        return true;
    }

    bool read_f32(std::string& error, const std::string& name, const std::vector<int>& shape,
        std::vector<float>& out) const
    {
        const SafeTensors* st = nullptr;
        const SafeTensor* t = resolve(error, name, shape, st);
        if (!t)
            return false;
        out.resize(static_cast<size_t>(t->elements));
        if (!st->read(*t, 0, out.size(), out.data()))
        {
            error = "failed reading float32 tensor: " + name;
            return false;
        }
        return true;
    }

    bool read_bf16(std::string& error, const std::string& name, const std::vector<int>& shape,
        std::vector<uint16_t>& out) const
    {
        const SafeTensors* st = nullptr;
        const SafeTensor* t = resolve(error, name, shape, st);
        if (!t)
            return false;
        out.resize(static_cast<size_t>(t->elements));
        if (t->type == SafeTensor::BF16)
        {
            if (!st->read_bf16(*t, 0, out.size(), out.data()))
            {
                error = "failed reading bf16 tensor: " + name;
                return false;
            }
            return true;
        }
        std::vector<float> tmp(out.size());
        if (!st->read(*t, 0, tmp.size(), tmp.data()))
        {
            error = "failed reading float tensor for bf16 conversion: " + name;
            return false;
        }
        for (size_t i = 0; i < tmp.size(); ++i)
        {
            uint32_t bits = 0;
            std::memcpy(&bits, &tmp[i], sizeof(bits));
            out[i] = static_cast<uint16_t>(bits >> 16);
        }
        return true;
    }

private:
    const SafeTensor* resolve(std::string& error, const std::string& name, const std::vector<int>& shape,
        const SafeTensors*& out_st) const
    {
        std::string file_path = single_file_;
        if (file_path.empty())
        {
            const auto it = weight_map_.find(name);
            if (it == weight_map_.end())
            {
                error = "tensor not found in safetensors index: " + name;
                return nullptr;
            }
            file_path = dir_ + "/" + it->second;
        }

        auto shard_it = shards_.find(file_path);
        if (shard_it == shards_.end())
        {
            std::string open_err;
            auto st = std::make_unique<SafeTensors>(open_err, file_path);
            if (!open_err.empty())
            {
                error = open_err;
                return nullptr;
            }
            shard_it = shards_.emplace(file_path, std::move(st)).first;
        }
        out_st = shard_it->second.get();
        return out_st->tensor(error, name, shape);
    }

    std::string dir_;
    std::string single_file_;
    std::map<std::string, std::string> weight_map_;
    mutable std::map<std::string, std::unique_ptr<SafeTensors>> shards_;
};

struct VulkanRuntimeContext
{
#if NCNN_VULKAN
    ncnn::VulkanDevice* vkdev = nullptr;
    std::unique_ptr<ncnn::PipelineCache> pipeline_cache;
    ncnn::VkAllocator* blob_vkallocator = nullptr;
    ncnn::VkAllocator* staging_vkallocator = nullptr;

    ~VulkanRuntimeContext()
    {
        if (vkdev != nullptr)
        {
            if (blob_vkallocator != nullptr)
                vkdev->reclaim_blob_allocator(blob_vkallocator);
            if (staging_vkallocator != nullptr)
                vkdev->reclaim_staging_allocator(staging_vkallocator);
        }
    }

    bool init(int gpu_index)
    {
        if (gpu_index >= 0)
            vkdev = ncnn::get_gpu_device(gpu_index);
        else if (ncnn::get_gpu_count() > 0)
            vkdev = ncnn::get_gpu_device(ncnn::get_default_gpu_index());
        if (!vkdev)
            return false;

        pipeline_cache = std::make_unique<ncnn::PipelineCache>(vkdev);
        blob_vkallocator = vkdev->acquire_blob_allocator();
        staging_vkallocator = vkdev->acquire_staging_allocator();
        return blob_vkallocator != nullptr && staging_vkallocator != nullptr;
    }
#else
    ncnn::VulkanDevice* vkdev = nullptr;
    bool init(int) { return false; }
#endif
};

void configure_net_options(ncnn::Net& net, ncnn::VulkanDevice* vkdev, bool use_bf16,
    const VulkanRuntimeContext* vk_ctx = nullptr, bool weights_in_host_memory = false,
    ncnn::VkAllocator* override_blob_allocator = nullptr)
{
    register_dit_fused_layers(net);
    net.opt.use_vulkan_compute = (vkdev != nullptr);
#if NCNN_VULKAN
    if (vkdev != nullptr)
    {
        net.set_vulkan_device(vkdev);
        if (vk_ctx != nullptr && vk_ctx->vkdev == vkdev)
        {
            if (vk_ctx->pipeline_cache)
                net.opt.pipeline_cache = vk_ctx->pipeline_cache.get();
            ncnn::VkAllocator* blob_alloc = override_blob_allocator ? override_blob_allocator : vk_ctx->blob_vkallocator;
            if (blob_alloc)
            {
                net.opt.blob_vkallocator = blob_alloc;
                net.opt.workspace_vkallocator = blob_alloc;
            }
            if (vk_ctx->staging_vkallocator)
                net.opt.staging_vkallocator = vk_ctx->staging_vkallocator;
        }
    }
#else
    (void)vk_ctx;
    (void)override_blob_allocator;
#endif
    bool can_bf16_storage = use_bf16;
    bool can_bf16_packed = use_bf16;
    bool can_cm = false;
#if NCNN_VULKAN
    if (vkdev != nullptr)
    {
        can_bf16_storage = use_bf16 && vkdev->info.support_bf16_storage();
        can_bf16_packed = use_bf16 && vkdev->info.support_bf16_packed();
        can_cm = vkdev->info.support_VK_KHR_cooperative_matrix();
    }
#endif
    net.opt.use_bf16_storage = can_bf16_storage;
    net.opt.use_bf16_packed = can_bf16_packed;
    net.opt.use_cooperative_matrix = can_cm;
    net.opt.use_fp16_packed = false;
    net.opt.use_fp16_storage = false;
    net.opt.use_fp16_arithmetic = false;
    net.opt.use_packing_layout = false;
    net.opt.use_local_pool_allocator = false;
    net.opt.use_weights_in_host_memory = weights_in_host_memory;
}

std::string build_single_block_param()
{
    std::ostringstream p;
    p << "7767517\n"
      << "28 34\n"
      << "Input x 0 1 x\n"
      << "Input cos 0 1 cos\n"
      << "Input sin 0 1 sin\n"
      << "Input scale_a1 0 1 scale_a1\n"
      << "Input shift_a 0 1 shift_a\n"
      << "Input gate_a 0 1 gate_a\n"
      << "Input scale_f1 0 1 scale_f1\n"
      << "Input shift_f 0 1 shift_f\n"
      << "Input gate_f 0 1 gate_f\n"
      << "Split sp_x 1 2 x x_res x_norm\n"
      << "MossAdaRMSNorm norm1 3 1 x_norm scale_a1 shift_a y_a 0=" << kDitHiddenSize << " 1=1e-6\n"
      << "Gemm proj_qkv 1 1 y_a qkv_lin 3=1 5=1 8=" << (3 * kDitHiddenSize) << " 9=" << kDitHiddenSize << "\n"
      << "Split sp_qkv 1 3 qkv_lin qkv_q qkv_k qkv_v\n"
      << "Split sp_cos 1 2 cos cos_q cos_k\n"
      << "Split sp_sin 1 2 sin sin_q sin_k\n"
      << "MossQKRopeNorm q_norm 3 1 qkv_q cos_q sin_q q_rot 0=" << kDitNumHeads << " 1=" << kDitHeadDim << " 2=1e-6 3=0\n"
      << "MossQKRopeNorm k_norm 3 1 qkv_k cos_k sin_k k_rot 0=" << kDitNumHeads << " 1=" << kDitHeadDim << " 2=1e-6 3=" << kDitHiddenSize << "\n"
      << "MossVPermute v_prep 1 1 qkv_v v_h 0=" << kDitNumHeads << " 1=" << kDitHeadDim << " 2=" << (2 * kDitHiddenSize) << "\n"
      << "MossFlashAttention sdpa 3 1 q_rot k_rot v_h attn_h 0=0.08838834764831845\n"
      << "Permute pm_attn 1 1 attn_h attn_r 0=2\n"
      << "Reshape rs_attn 1 1 attn_r attn_flat 0=" << kDitHiddenSize << " 1=-1\n"
      << "Gemm proj_o 1 1 attn_flat o_out 3=1 5=1 8=" << kDitHiddenSize << " 9=" << kDitHiddenSize << "\n"
      << "MossGatedResidual res_a 3 1 x_res o_out gate_a x_mid\n"
      << "Split sp_xm 1 2 x_mid xm_res xm_norm\n"
      << "MossAdaRMSNorm norm2 3 1 xm_norm scale_f1 shift_f y_f 0=" << kDitHiddenSize << " 1=1e-6\n"
      << "MossFusedFfnUpGate ffn_up_gate 1 1 y_f situ_out 0=" << kDitHiddenSize << " 1=" << kDitFfnSize << "\n"
      << "Gemm ffn_down 1 1 situ_out ffn_out 3=1 5=1 8=" << kDitHiddenSize << " 9=" << kDitFfnSize << "\n"
      << "MossGatedResidual res_f 3 1 xm_res ffn_out gate_f out\n";
    return p.str();
}

std::string build_text_block_param()
{
    std::ostringstream p;
    p << "7767517\n"
      << "41 49\n"
      << "Input x 0 1 x\n"
      << "Input cos 0 1 cos\n"
      << "Input sin 0 1 sin\n"
      << "Split sp_x 1 2 x x_res x_norm\n"
      << "RMSNorm norm1 1 1 x_norm n1 0=" << kDitHiddenSize << " 1=1e-6 2=1\n"
      << "InnerProduct qkv 1 1 n1 qkv_out 0=" << (3 * kDitHiddenSize) << " 1=1 2=" << (3 * kDitHiddenSize * kDitHiddenSize) << "\n"
      << "Slice sl_qkv 1 3 qkv_out q_lin k_lin v_lin -23300=3," << kDitHiddenSize << "," << kDitHiddenSize << "," << kDitHiddenSize << " 1=1\n"
      << "Reshape rs_q 1 1 q_lin q_r 0=" << kDitHeadDim << " 1=" << kDitNumHeads << " 2=-1\n"
      << "Permute pm_q 1 1 q_r q_h 0=2\n"
      << "RMSNorm q_norm 1 1 q_h q_hn 0=" << kDitHeadDim << " 1=1e-6 2=1\n"
      << "Reshape rs_k 1 1 k_lin k_r 0=" << kDitHeadDim << " 1=" << kDitNumHeads << " 2=-1\n"
      << "Permute pm_k 1 1 k_r k_h 0=2\n"
      << "RMSNorm k_norm 1 1 k_h k_hn 0=" << kDitHeadDim << " 1=1e-6 2=1\n"
      << "Reshape rs_v 1 1 v_lin v_r 0=" << kDitHeadDim << " 1=" << kDitNumHeads << " 2=-1\n"
      << "Permute pm_v 1 1 v_r v_h 0=2\n"
      << "Split sp_cos 1 2 cos cos_q cos_k\n"
      << "Split sp_sin 1 2 sin sin_q sin_k\n"
      << "RotaryEmbed rope_q 3 1 q_hn cos_q sin_q q_rot 0=0\n"
      << "RotaryEmbed rope_k 3 1 k_hn cos_k sin_k k_rot 0=0\n"
      << "MossFlashAttention sdpa 3 1 q_rot k_rot v_h attn_h 0=0.08838834764831845\n"
      << "Permute pm_attn 1 1 attn_h attn_r 0=2\n"
      << "Reshape rs_attn 1 1 attn_r attn_flat 0=" << kDitHiddenSize << " 1=-1\n"
      << "InnerProduct proj 1 1 attn_flat o_out 0=" << kDitHiddenSize << " 1=1 2=" << (kDitHiddenSize * kDitHiddenSize) << "\n"
      << "BinaryOp add_xa 2 1 x_res o_out x_mid 0=0\n"
      << "Split sp_xm 1 2 x_mid xm_res xm_norm\n"
      << "RMSNorm norm2 1 1 xm_norm n2 0=" << kDitHiddenSize << " 1=1e-6 2=1\n"
      << "Split sp_n2 1 2 n2 n2_up n2_gate\n"
      << "InnerProduct ffn_up 1 1 n2_up hidden 0=" << kDitFfnSize << " 1=1 2=" << (kDitFfnSize * kDitHiddenSize) << "\n"
      << "InnerProduct ffn_gate 1 1 n2_gate gate 0=" << kDitFfnSize << " 1=1 2=" << (kDitFfnSize * kDitHiddenSize) << "\n"
      << "Split sp_gate 1 2 gate gate_a1 gate_a2\n"
      << "BinaryOp gate_div4 1 1 gate_a1 gate_d4 0=3 1=1 2=4.0\n"
      << "UnaryOp gate_tanh 1 1 gate_d4 gate_th 0=16\n"
      << "Sigmoid gate_sig 1 1 gate_a2 gate_sg\n"
      << "BinaryOp gate_mul 2 1 gate_th gate_sg gate_m 0=2\n"
      << "BinaryOp gate_sc4 1 1 gate_m gate_final 0=2 1=1 2=4.0\n"
      << "BinaryOp hid_div25 1 1 hidden hid_d25 0=3 1=1 2=25.0\n"
      << "UnaryOp hid_tanh 1 1 hid_d25 hid_th 0=16\n"
      << "BinaryOp hid_sc25 1 1 hid_th hid_final 0=2 1=1 2=25.0\n"
      << "BinaryOp situ_mul 2 1 gate_final hid_final situ_out 0=2\n"
      << "InnerProduct ffn_down 1 1 situ_out ffn_out 0=" << kDitHiddenSize << " 1=1 2=" << (kDitHiddenSize * kDitFfnSize) << "\n"
      << "BinaryOp add_xf 2 1 xm_res ffn_out out 0=0\n";
    return p.str();
}

void linear_cpu(const float* x, int rows, int in_dim, int out_dim, const float* weight, const float* bias, float* y)
{
    for (int r = 0; r < rows; ++r)
    {
        const float* xr = x + static_cast<size_t>(r) * in_dim;
        float* yr = y + static_cast<size_t>(r) * out_dim;
        for (int o = 0; o < out_dim; ++o)
        {
            const float* wr = weight + static_cast<size_t>(o) * in_dim;
            double sum = bias ? static_cast<double>(bias[o]) : 0.0;
            for (int i = 0; i < in_dim; ++i)
                sum += static_cast<double>(xr[i]) * static_cast<double>(wr[i]);
            yr[o] = static_cast<float>(sum);
        }
    }
}

bool run_linear_net(std::string& error, ncnn::VulkanDevice* vkdev, bool use_bf16, int in_dim, int out_dim,
    const std::vector<float>& weight, const std::vector<float>* bias, const ncnn::Mat& input, ncnn::Mat& output)
{
    std::ostringstream p;
    p << "7767517\n2 2\n"
      << "Input in 0 1 in\n"
      << "InnerProduct fc 1 1 in out 0=" << out_dim << " 1=" << (bias ? 1 : 0)
      << " 2=" << (static_cast<size_t>(in_dim) * out_dim) << "\n";

    std::vector<WeightEntry> entries;
    entries.push_back(f32_entry(weight, true));
    if (bias)
        entries.push_back(f32_entry(*bias, false));
    MemoryDataReader dr(std::move(entries));

    ncnn::Net net;
    configure_net_options(net, vkdev, use_bf16);
    if (net.load_param_mem(p.str().c_str()) != 0 || net.load_model(dr) != 0)
    {
        error = "failed to build linear net";
        return false;
    }

    ncnn::Extractor ex = net.create_extractor();
    ex.input("in", input);
    if (ex.extract("out", output) != 0)
    {
        error = "failed to execute linear net";
        return false;
    }
    return true;
}

struct TextBlockWeights
{
    std::vector<float> norm1;
    std::vector<float> norm2;
    std::vector<float> q_norm;
    std::vector<float> k_norm;
    std::vector<float> qkv_w;
    std::vector<float> qkv_b;
    std::vector<float> proj_w;
    std::vector<float> proj_b;
    std::vector<float> ffn_up_w;
    std::vector<float> ffn_up_b;
    std::vector<float> ffn_gate_w;
    std::vector<float> ffn_gate_b;
    std::vector<float> ffn_down_w;
    std::vector<float> ffn_down_b;
};

bool run_text_block(std::string& error, ncnn::VulkanDevice* vkdev, bool use_bf16, const TextBlockWeights& w,
    const ncnn::Mat& x, const ncnn::Mat& cos_cache, const ncnn::Mat& sin_cache, ncnn::Mat& out)
{
    std::vector<WeightEntry> entries;
    entries.reserve(14);
    entries.push_back(f32_entry(w.norm1, false));
    entries.push_back(f32_entry(w.qkv_w, true));
    entries.push_back(f32_entry(w.qkv_b, false));
    entries.push_back(f32_entry(w.q_norm, false));
    entries.push_back(f32_entry(w.k_norm, false));
    entries.push_back(f32_entry(w.proj_w, true));
    entries.push_back(f32_entry(w.proj_b, false));
    entries.push_back(f32_entry(w.norm2, false));
    entries.push_back(f32_entry(w.ffn_up_w, true));
    entries.push_back(f32_entry(w.ffn_up_b, false));
    entries.push_back(f32_entry(w.ffn_gate_w, true));
    entries.push_back(f32_entry(w.ffn_gate_b, false));
    entries.push_back(f32_entry(w.ffn_down_w, true));
    entries.push_back(f32_entry(w.ffn_down_b, false));

    MemoryDataReader dr(std::move(entries));
    ncnn::Net net;
    configure_net_options(net, vkdev, use_bf16);
    const std::string param = build_text_block_param();
    if (net.load_param_mem(param.c_str()) != 0 || net.load_model(dr) != 0)
    {
        error = "failed to load text block net";
        return false;
    }

    ncnn::Extractor ex = net.create_extractor();
    ex.input("x", x);
    ex.input("cos", cos_cache);
    ex.input("sin", sin_cache);
    if (ex.extract("out", out) != 0)
    {
        error = "failed executing text block net";
        return false;
    }
    return true;
}

bool load_layer_weights(std::string& error, const ShardedTransformerWeights& store, int layer_idx,
    DitBlockWeights& out)
{
    const std::string prefix = "layers." + std::to_string(layer_idx) + ".";
    return store.read_f32(error, prefix + "norm1.weight", { kDitHiddenSize }, out.norm1)
        && store.read_f32(error, prefix + "norm2.weight", { kDitHiddenSize }, out.norm2)
        && store.read_f32(error, prefix + "q_norm.weight", { kDitHeadDim }, out.q_norm)
        && store.read_f32(error, prefix + "k_norm.weight", { kDitHeadDim }, out.k_norm)
        && store.read_bf16(error, prefix + "proj.q.weight", { kDitHiddenSize, kDitHiddenSize }, out.q)
        && store.read_bf16(error, prefix + "proj.k.weight", { kDitHiddenSize, kDitHiddenSize }, out.k)
        && store.read_bf16(error, prefix + "proj.v.weight", { kDitHiddenSize, kDitHiddenSize }, out.v)
        && store.read_bf16(error, prefix + "proj.o.weight", { kDitHiddenSize, kDitHiddenSize }, out.o)
        && store.read_bf16(error, prefix + "proj.ffn_up_gate.weight", { 2 * kDitFfnSize, kDitHiddenSize },
            out.ffn_up_gate)
        && store.read_bf16(error, prefix + "proj.ffn_down.weight", { kDitHiddenSize, kDitFfnSize }, out.ffn_down);
}
} // namespace

void rmsnorm_cpu(const float* x, const float* weight, float* y, int rows, int dim, float eps)
{
    for (int r = 0; r < rows; ++r)
    {
        const float* xr = x + static_cast<size_t>(r) * dim;
        float* yr = y + static_cast<size_t>(r) * dim;
        double sq = 0.0;
        for (int i = 0; i < dim; ++i)
        {
            const double v = static_cast<double>(xr[i]);
            sq += v * v;
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(sq / dim) + eps);
        for (int i = 0; i < dim; ++i)
            yr[i] = (xr[i] * inv) * weight[i];
    }
}

void situ_cpu(const float* hidden, const float* gate, float* out, size_t count)
{
    for (size_t i = 0; i < count; ++i)
    {
        const float g = gate[i];
        const float h = hidden[i];
        const float sig = 1.0f / (1.0f + std::exp(-g));
        const float gate_term = 4.0f * std::tanh(g / 4.0f) * sig;
        const float hid_term = 25.0f * std::tanh(h / 25.0f);
        out[i] = gate_term * hid_term;
    }
}

void compute_rope_4d(int height, int width, int text_length, int head_dim, float rope_base, ncnn::Mat& cos_cache,
    ncnn::Mat& sin_cache)
{
    const int num_bands = head_dim / 8;
    const int half_dim = head_dim / 2;
    const int video_len = height * width;
    const int total_len = video_len + text_length;

    std::vector<float> bands(static_cast<size_t>(num_bands));
    for (int j = 0; j < num_bands; ++j)
    {
        const float exp_val = static_cast<float>(j) / static_cast<float>(num_bands);
        bands[static_cast<size_t>(j)] = 1.0f / std::pow(rope_base, exp_val);
    }

    cos_cache.create(half_dim, total_len, 1);
    sin_cache.create(half_dim, total_len, 1);

    const float h_center = (static_cast<float>(height) - 1.0f) * 0.5f;
    const float w_center = (static_cast<float>(width) - 1.0f) * 0.5f;

    for (int y = 0; y < height; ++y)
    {
        for (int x = 0; x < width; ++x)
        {
            const int row = y * width + x;
            const float coords[4] = {
                0.0f,
                static_cast<float>(text_length),
                static_cast<float>(y) - h_center,
                static_cast<float>(x) - w_center
            };
            float* cos_row = cos_cache.row(row);
            float* sin_row = sin_cache.row(row);
            for (int axis = 0; axis < 4; ++axis)
            {
                for (int j = 0; j < num_bands; ++j)
                {
                    const float phase = coords[axis] * bands[static_cast<size_t>(j)];
                    const int idx = axis * num_bands + j;
                    cos_row[idx] = std::cos(phase);
                    sin_row[idx] = std::sin(phase);
                }
            }
        }
    }

    for (int t = 0; t < text_length; ++t)
    {
        const int row = video_len + t;
        const float coords[4] = { 0.0f, static_cast<float>(t), 0.0f, 0.0f };
        float* cos_row = cos_cache.row(row);
        float* sin_row = sin_cache.row(row);
        for (int axis = 0; axis < 4; ++axis)
        {
            for (int j = 0; j < num_bands; ++j)
            {
                const float phase = coords[axis] * bands[static_cast<size_t>(j)];
                const int idx = axis * num_bands + j;
                cos_row[idx] = std::cos(phase);
                sin_row[idx] = std::sin(phase);
            }
        }
    }
}

bool single_block_forward_with_ctx(std::string& error, ncnn::VulkanDevice* vkdev, bool use_bf16,
    const VulkanRuntimeContext* vk_ctx, const DitBlockWeights& weights, const ncnn::Mat& x,
    const ncnn::Mat& cos_cache, const ncnn::Mat& sin_cache, const ncnn::Mat& modulation, ncnn::Mat& out)
{
    if (modulation.w != kDitHiddenSize || modulation.h != 6)
    {
        error = "modulation must have shape (3072, 6)";
        return false;
    }

    auto make_row_mat = [&](int row_idx, float add_val) {
        ncnn::Mat m(kDitHiddenSize, 1);
        const float* src = modulation.row(row_idx);
        float* dst = m;
        for (int i = 0; i < kDitHiddenSize; ++i)
            dst[i] = src[i] + add_val;
        return m;
    };

    const ncnn::Mat shift_a = make_row_mat(0, 0.0f);
    const ncnn::Mat scale_a1 = make_row_mat(1, 1.0f);
    const ncnn::Mat gate_a = make_row_mat(2, 0.0f);
    const ncnn::Mat shift_f = make_row_mat(3, 0.0f);
    const ncnn::Mat scale_f1 = make_row_mat(4, 1.0f);
    const ncnn::Mat gate_f = make_row_mat(5, 0.0f);

    std::vector<uint16_t> qkv_w;
    qkv_w.reserve(weights.q.size() + weights.k.size() + weights.v.size());
    qkv_w.insert(qkv_w.end(), weights.q.begin(), weights.q.end());
    qkv_w.insert(qkv_w.end(), weights.k.begin(), weights.k.end());
    qkv_w.insert(qkv_w.end(), weights.v.begin(), weights.v.end());

    std::vector<WeightEntry> entries;
    entries.reserve(8);
    entries.push_back(f32_entry(weights.norm1, false));
    entries.push_back(bf16_entry(qkv_w, true));
    entries.push_back(f32_entry(weights.q_norm, false));
    entries.push_back(f32_entry(weights.k_norm, false));
    entries.push_back(bf16_entry(weights.o, true));
    entries.push_back(f32_entry(weights.norm2, false));
    entries.push_back(bf16_raw_entry(weights.ffn_up_gate));
    entries.push_back(bf16_entry(weights.ffn_down, true));

    MemoryDataReader dr(std::move(entries));
    ncnn::Net net;
    configure_net_options(net, vkdev, use_bf16, vk_ctx);
    static const std::string kParam = build_single_block_param();
    if (net.load_param_mem(kParam.c_str()) != 0 || net.load_model(dr) != 0)
    {
        error = "failed to load DiT block net";
        return false;
    }

    ncnn::Extractor ex = net.create_extractor();
    ex.input("x", x);
    ex.input("cos", cos_cache);
    ex.input("sin", sin_cache);
    ex.input("scale_a1", scale_a1);
    ex.input("shift_a", shift_a);
    ex.input("gate_a", gate_a);
    ex.input("scale_f1", scale_f1);
    ex.input("shift_f", shift_f);
    ex.input("gate_f", gate_f);
    if (ex.extract("out", out) != 0)
    {
        error = "failed executing DiT block net";
        return false;
    }
    return true;
}

class DitBlockNet
{
public:
    bool load(std::string& error, ncnn::VulkanDevice* vkdev, bool use_bf16, const VulkanRuntimeContext* vk_ctx,
        const DitBlockWeights& weights, bool weights_in_host_memory = false,
        ncnn::VkAllocator* override_blob_allocator = nullptr)
    {
        std::vector<uint16_t> qkv_w;
        qkv_w.reserve(weights.q.size() + weights.k.size() + weights.v.size());
        qkv_w.insert(qkv_w.end(), weights.q.begin(), weights.q.end());
        qkv_w.insert(qkv_w.end(), weights.k.begin(), weights.k.end());
        qkv_w.insert(qkv_w.end(), weights.v.begin(), weights.v.end());

        std::vector<WeightEntry> entries;
        entries.reserve(8);
        entries.push_back(f32_entry(weights.norm1, false));
        entries.push_back(bf16_entry(qkv_w, true));
        entries.push_back(f32_entry(weights.q_norm, false));
        entries.push_back(f32_entry(weights.k_norm, false));
        entries.push_back(bf16_entry(weights.o, true));
        entries.push_back(f32_entry(weights.norm2, false));
        entries.push_back(bf16_raw_entry(weights.ffn_up_gate));
        entries.push_back(bf16_entry(weights.ffn_down, true));

        MemoryDataReader dr(std::move(entries));
        auto net = std::make_unique<ncnn::Net>();
        configure_net_options(*net, vkdev, use_bf16, vk_ctx, weights_in_host_memory, override_blob_allocator);
        static const std::string kParam = build_single_block_param();
        if (net->load_param_mem(kParam.c_str()) != 0 || net->load_model(dr) != 0)
        {
            error = "failed to load resident DiT block net";
            return false;
        }
#if NCNN_VULKAN
        if (override_blob_allocator != nullptr && vk_ctx != nullptr && vk_ctx->blob_vkallocator != nullptr)
        {
            net->opt.blob_vkallocator = vk_ctx->blob_vkallocator;
            net->opt.workspace_vkallocator = vk_ctx->blob_vkallocator;
        }
#endif
        net_ = std::move(net);
        is_host_visible_ = weights_in_host_memory;
        return true;
    }

    bool run(std::string& error, const ncnn::Mat& x, const ncnn::Mat& cos_cache, const ncnn::Mat& sin_cache,
        const ncnn::Mat& modulation, ncnn::Mat& out) const
    {
        if (!net_)
        {
            error = "resident DiT block net is not loaded";
            return false;
        }
        auto make_row_mat = [&](int row_idx, float add_val) {
            ncnn::Mat m(kDitHiddenSize, 1);
            const float* src = modulation.row(row_idx);
            float* dst = m;
            for (int i = 0; i < kDitHiddenSize; ++i)
                dst[i] = src[i] + add_val;
            return m;
        };

        const ncnn::Mat shift_a = make_row_mat(0, 0.0f);
        const ncnn::Mat scale_a1 = make_row_mat(1, 1.0f);
        const ncnn::Mat gate_a = make_row_mat(2, 0.0f);
        const ncnn::Mat shift_f = make_row_mat(3, 0.0f);
        const ncnn::Mat scale_f1 = make_row_mat(4, 1.0f);
        const ncnn::Mat gate_f = make_row_mat(5, 0.0f);

        ncnn::Extractor ex = net_->create_extractor();
        ex.input("x", x);
        ex.input("cos", cos_cache);
        ex.input("sin", sin_cache);
        ex.input("scale_a1", scale_a1);
        ex.input("shift_a", shift_a);
        ex.input("gate_a", gate_a);
        ex.input("scale_f1", scale_f1);
        ex.input("shift_f", shift_f);
        ex.input("gate_f", gate_f);
        if (ex.extract("out", out) != 0)
        {
            error = "failed executing resident DiT block net";
            return false;
        }
        return true;
    }

#if NCNN_VULKAN
    bool record_run_gpu(std::string& error, ncnn::VkCompute& cmd, const ncnn::VkMat& x_gpu,
        const ncnn::VkMat& cos_gpu, const ncnn::VkMat& sin_gpu, const ncnn::VkMat& scale_a1_gpu,
        const ncnn::VkMat& shift_a_gpu, const ncnn::VkMat& gate_a_gpu, const ncnn::VkMat& scale_f1_gpu,
        const ncnn::VkMat& shift_f_gpu, const ncnn::VkMat& gate_f_gpu, ncnn::VkMat& out_gpu) const
    {
        if (!net_)
        {
            error = "resident DiT block net is not ready";
            return false;
        }
        ncnn::Extractor ex = net_->create_extractor();
        ex.input("x", x_gpu);
        ex.input("cos", cos_gpu);
        ex.input("sin", sin_gpu);
        ex.input("scale_a1", scale_a1_gpu);
        ex.input("shift_a", shift_a_gpu);
        ex.input("gate_a", gate_a_gpu);
        ex.input("scale_f1", scale_f1_gpu);
        ex.input("shift_f", shift_f_gpu);
        ex.input("gate_f", gate_f_gpu);
        if (ex.extract("out", out_gpu, cmd) != 0)
        {
            error = "failed recording resident DiT block net on GPU";
            return false;
        }
        return true;
    }

    bool run_gpu(std::string& error, ncnn::VulkanDevice* vkdev, const ncnn::VkMat& x_gpu,
        const ncnn::VkMat& cos_gpu, const ncnn::VkMat& sin_gpu, const ncnn::VkMat& scale_a1_gpu,
        const ncnn::VkMat& shift_a_gpu, const ncnn::VkMat& gate_a_gpu, const ncnn::VkMat& scale_f1_gpu,
        const ncnn::VkMat& shift_f_gpu, const ncnn::VkMat& gate_f_gpu, ncnn::VkMat& out_gpu) const
    {
        if (vkdev == nullptr)
        {
            error = "Vulkan device is not ready";
            return false;
        }
        ncnn::VkCompute cmd(vkdev);
        if (!record_run_gpu(error, cmd, x_gpu, cos_gpu, sin_gpu, scale_a1_gpu, shift_a_gpu, gate_a_gpu,
                scale_f1_gpu, shift_f_gpu, gate_f_gpu, out_gpu)
            || cmd.submit_and_wait() != 0)
        {
            if (error.empty())
                error = "failed executing resident DiT block net on GPU";
            return false;
        }
        return true;
    }

    bool record_stage_weights_from(const DitBlockNet& src, ncnn::VkCompute& cmd, const ncnn::Option& vram_opt)
    {
        if (!net_ || !src.net_)
            return false;
        const auto& src_layers = src.net_->layers();
        const auto& dst_layers = net_->layers();
        if (src_layers.size() != dst_layers.size())
            return false;

        for (size_t i = 0; i < src_layers.size(); ++i)
        {
            ncnn::Layer* sl = src_layers[i];
            ncnn::Layer* dl = dst_layers[i];
            if (sl->type == "Gemm" && dl->type == "Gemm")
            {
                const auto* sg = static_cast<const ncnn::Gemm_vulkan*>(sl);
                auto* dg = static_cast<ncnn::Gemm_vulkan*>(dl);
                dg->B_data_gpu.release();
                cmd.record_clone(sg->B_data_gpu, dg->B_data_gpu, vram_opt);
                if (!sg->B_data_bf16_scales_gpu.empty())
                {
                    dg->B_data_bf16_scales_gpu.release();
                    cmd.record_clone(sg->B_data_bf16_scales_gpu, dg->B_data_bf16_scales_gpu, vram_opt);
                }
                if (!sg->B_data_bf16_fallback_gpu.empty())
                {
                    dg->B_data_bf16_fallback_gpu.release();
                    cmd.record_clone(sg->B_data_bf16_fallback_gpu, dg->B_data_bf16_fallback_gpu, vram_opt);
                }
            }
            else if (sl->type == "MossAdaRMSNorm" || sl->type == "MossQKRopeNorm" || sl->type == "MossFusedFfnUpGate")
            {
                if (!clone_dit_fused_layer_weights(sl, dl, cmd, vram_opt))
                    return false;
            }
        }
        return true;
    }

    bool stage_weights_from(const DitBlockNet& src, ncnn::VulkanDevice* vkdev, const ncnn::Option& vram_opt)
    {
        if (vkdev == nullptr)
            return false;
        ncnn::VkCompute cmd(vkdev);
        if (!record_stage_weights_from(src, cmd, vram_opt))
            return false;
        return cmd.submit_and_wait() == 0;
    }
#endif

    bool is_loaded() const { return net_ != nullptr; }
    bool is_host_visible() const { return is_host_visible_; }

private:
    std::unique_ptr<ncnn::Net> net_;
    bool is_host_visible_ = false;
};

struct DitSharedWeights
{
    std::vector<float> te0_w, te0_b, te2_w, te2_b;
    std::vector<float> mod_w, mod_b, head_w, head_b;
    std::vector<float> ve_w, ve_b;
    std::vector<float> final_norm_w, final_lin_w;
    std::unique_ptr<ncnn::Net> ve_net;
    std::unique_ptr<ncnn::Net> final_lin_net;

    bool load(std::string& error, const ShardedTransformerWeights& store, ncnn::VulkanDevice* vkdev, bool use_bf16,
        const VulkanRuntimeContext* vk_ctx)
    {
        if (!store.read_f32(error, "time_embedding.0.weight", { kDitHiddenSize, kDitFreqDim }, te0_w)
            || !store.read_f32(error, "time_embedding.0.bias", { kDitHiddenSize }, te0_b)
            || !store.read_f32(error, "time_embedding.2.weight", { kDitHiddenSize, kDitHiddenSize }, te2_w)
            || !store.read_f32(error, "time_embedding.2.bias", { kDitHiddenSize }, te2_b)
            || !store.read_f32(error, "shared_block_modulation.weight", { 6 * kDitHiddenSize, kDitHiddenSize }, mod_w)
            || !store.read_f32(error, "shared_block_modulation.bias", { 6 * kDitHiddenSize }, mod_b)
            || !store.read_f32(error, "video_head_modulation.weight", { 2 * kDitHiddenSize, kDitHiddenSize }, head_w)
            || !store.read_f32(error, "video_head_modulation.bias", { 2 * kDitHiddenSize }, head_b)
            || !store.read_f32(error, "video_embedder.weight", { kDitHiddenSize, kVaeLatentChannels }, ve_w)
            || !store.read_f32(error, "video_embedder.bias", { kDitHiddenSize }, ve_b)
            || !store.read_f32(error, "final_norm_video.weight", { kDitHiddenSize }, final_norm_w)
            || !store.read_f32(error, "final_linear_video.weight", { kVaeLatentChannels, kDitHiddenSize }, final_lin_w))
            return false;

        auto build_linear = [&](int in_dim, int out_dim, const std::vector<float>& w, const std::vector<float>* b,
                                std::unique_ptr<ncnn::Net>& out_net) {
            std::ostringstream p;
            p << "7767517\n2 2\n"
              << "Input in 0 1 in\n"
              << "InnerProduct fc 1 1 in out 0=" << out_dim << " 1=" << (b ? 1 : 0)
              << " 2=" << (static_cast<size_t>(in_dim) * out_dim) << "\n";
            std::vector<WeightEntry> entries;
            entries.push_back(f32_entry(w, true));
            if (b)
                entries.push_back(f32_entry(*b, false));
            MemoryDataReader dr(std::move(entries));
            auto net = std::make_unique<ncnn::Net>();
            configure_net_options(*net, vkdev, use_bf16, vk_ctx);
            if (net->load_param_mem(p.str().c_str()) != 0 || net->load_model(dr) != 0)
            {
                error = "failed to build cached linear net";
                return false;
            }
            out_net = std::move(net);
            return true;
        };

        return build_linear(kVaeLatentChannels, kDitHiddenSize, ve_w, &ve_b, ve_net)
            && build_linear(kDitHiddenSize, kVaeLatentChannels, final_lin_w, nullptr, final_lin_net);
    }
};

struct DitPreparedCondition
{
    ncnn::Mat cos_all;
    ncnn::Mat sin_all;
    ncnn::Mat text_tokens;
    int text_len = 0;
};

bool prepare_dit_condition(std::string& error, const ShardedTransformerWeights& store, ncnn::VulkanDevice* vkdev,
    bool use_bf16, const VulkanRuntimeContext* vk_ctx, int height, int width,
    const ncnn::Mat& encoder_hidden_states, DitPreparedCondition& out)
{
    if (encoder_hidden_states.dims != 2 || encoder_hidden_states.w != kDitTextDim || encoder_hidden_states.h < 1)
    {
        error = "encoder_hidden_states must be [S, 4096] with S >= 1";
        return false;
    }
    const int video_len = height * width;
    out.text_len = encoder_hidden_states.h;
    compute_rope_4d(height, width, out.text_len, kDitHeadDim, kDitRopeBase, out.cos_all, out.sin_all);

    std::vector<float> te_proj_w, te_proj_b;
    if (!store.read_f32(error, "text_embedder.proj.weight", { kDitHiddenSize, kDitTextDim }, te_proj_w)
        || !store.read_f32(error, "text_embedder.proj.bias", { kDitHiddenSize }, te_proj_b))
        return false;

    if (!run_linear_net(error, vkdev, use_bf16, kDitTextDim, kDitHiddenSize, te_proj_w, &te_proj_b,
            encoder_hidden_states, out.text_tokens))
        return false;

    ncnn::Mat cos_text(out.cos_all.w, out.text_len);
    ncnn::Mat sin_text(out.sin_all.w, out.text_len);
    std::memcpy(cos_text.data, out.cos_all.row(video_len),
        static_cast<size_t>(out.cos_all.w) * out.text_len * sizeof(float));
    std::memcpy(sin_text.data, out.sin_all.row(video_len),
        static_cast<size_t>(out.sin_all.w) * out.text_len * sizeof(float));

    for (int tb = 0; tb < 2; ++tb)
    {
        const std::string p = "text_embedder.blocks." + std::to_string(tb) + ".";
        TextBlockWeights tw;
        if (!store.read_f32(error, p + "norm1.weight", { kDitHiddenSize }, tw.norm1)
            || !store.read_f32(error, p + "norm2.weight", { kDitHiddenSize }, tw.norm2)
            || !store.read_f32(error, p + "q_norm.weight", { kDitHeadDim }, tw.q_norm)
            || !store.read_f32(error, p + "k_norm.weight", { kDitHeadDim }, tw.k_norm)
            || !store.read_f32(error, p + "qkv.weight", { 3 * kDitHiddenSize, kDitHiddenSize }, tw.qkv_w)
            || !store.read_f32(error, p + "qkv.bias", { 3 * kDitHiddenSize }, tw.qkv_b)
            || !store.read_f32(error, p + "proj.weight", { kDitHiddenSize, kDitHiddenSize }, tw.proj_w)
            || !store.read_f32(error, p + "proj.bias", { kDitHiddenSize }, tw.proj_b)
            || !store.read_f32(error, p + "ffn_up.weight", { kDitFfnSize, kDitHiddenSize }, tw.ffn_up_w)
            || !store.read_f32(error, p + "ffn_up.bias", { kDitFfnSize }, tw.ffn_up_b)
            || !store.read_f32(error, p + "ffn_gate.weight", { kDitFfnSize, kDitHiddenSize }, tw.ffn_gate_w)
            || !store.read_f32(error, p + "ffn_gate.bias", { kDitFfnSize }, tw.ffn_gate_b)
            || !store.read_f32(error, p + "ffn_down.weight", { kDitHiddenSize, kDitFfnSize }, tw.ffn_down_w)
            || !store.read_f32(error, p + "ffn_down.bias", { kDitHiddenSize }, tw.ffn_down_b))
            return false;

        ncnn::Mat next_text;
        if (!run_text_block(error, vkdev, use_bf16, tw, out.text_tokens, cos_text, sin_text, next_text))
            return false;
        out.text_tokens = std::move(next_text);
    }
    (void)vk_ctx;
    return true;
}

struct DitTierProfile
{
    double tier1_ms = 0.0;
    int tier1_count = 0;
    double tier2_ms = 0.0;
    int tier2_count = 0;
    double tier3_ms = 0.0;
    int tier3_count = 0;
};

bool prepare_dit_step_inputs(std::string& error, const DitSharedWeights& shared, const DitPreparedCondition& cond,
    const ncnn::Mat& hidden_states, float timestep, ncnn::Mat& out_x, ncnn::Mat& out_mod,
    std::vector<float>& out_head_mod)
{
    if (hidden_states.dims != 3 || hidden_states.c != kVaeLatentChannels)
    {
        error = "hidden_states must be [128, H, W]";
        return false;
    }
    const int height = hidden_states.h;
    const int width = hidden_states.w;
    const int video_len = height * width;
    const int text_len = cond.text_len;

    std::vector<float> time_emb_in(kDitFreqDim);
    const int half = kDitFreqDim / 2;
    for (int i = 0; i < half; ++i)
    {
        const double freq = std::pow(10000.0, -static_cast<double>(i) / static_cast<double>(half));
        const double phase = static_cast<double>(timestep) * freq;
        time_emb_in[static_cast<size_t>(i)] = static_cast<float>(std::cos(phase));
        time_emb_in[static_cast<size_t>(i + half)] = static_cast<float>(std::sin(phase));
    }

    std::vector<float> t_hidden(kDitHiddenSize);
    linear_cpu(time_emb_in.data(), 1, kDitFreqDim, kDitHiddenSize, shared.te0_w.data(), shared.te0_b.data(),
        t_hidden.data());
    for (float& v : t_hidden)
        v = v / (1.0f + std::exp(-v));
    std::vector<float> t_vec(kDitHiddenSize);
    linear_cpu(t_hidden.data(), 1, kDitHiddenSize, kDitHiddenSize, shared.te2_w.data(), shared.te2_b.data(),
        t_vec.data());

    out_mod.create(kDitHiddenSize, 6);
    linear_cpu(t_vec.data(), 1, kDitHiddenSize, 6 * kDitHiddenSize, shared.mod_w.data(), shared.mod_b.data(), out_mod);

    out_head_mod.resize(2 * kDitHiddenSize);
    linear_cpu(t_vec.data(), 1, kDitHiddenSize, 2 * kDitHiddenSize, shared.head_w.data(), shared.head_b.data(),
        out_head_mod.data());

    ncnn::Mat video_flat(kVaeLatentChannels, video_len);
    for (int c = 0; c < kVaeLatentChannels; ++c)
    {
        const ncnn::Mat ch = hidden_states.channel(c);
        for (int y = 0; y < height; ++y)
        {
            const float* src = ch.row(y);
            for (int x = 0; x < width; ++x)
                video_flat.row(y * width + x)[c] = src[x];
        }
    }

    ncnn::Mat video_tokens;
    {
        ncnn::Extractor ex = shared.ve_net->create_extractor();
        ex.input("in", video_flat);
        if (ex.extract("out", video_tokens) != 0)
        {
            error = "failed executing video_embedder net";
            return false;
        }
    }

    out_x.create(kDitHiddenSize, video_len + text_len);
    std::memcpy(out_x.data, video_tokens.data, static_cast<size_t>(kDitHiddenSize) * video_len * sizeof(float));
    std::memcpy(out_x.row(video_len), cond.text_tokens.data,
        static_cast<size_t>(kDitHiddenSize) * text_len * sizeof(float));
    return true;
}

bool finalize_dit_velocity(std::string& error, const DitSharedWeights& shared, const ncnn::Mat& x,
    const std::vector<float>& head_mod, int width, int height, ncnn::Mat& out_velocity)
{
    const int video_len = width * height;
    ncnn::Mat video_out(kDitHiddenSize, video_len);
    rmsnorm_cpu(x, shared.final_norm_w.data(), video_out, video_len, kDitHiddenSize, 1e-6f);

    const float* shift_h = head_mod.data();
    const float* scale_h = head_mod.data() + kDitHiddenSize;
    for (int r = 0; r < video_len; ++r)
    {
        float* row = video_out.row(r);
        for (int i = 0; i < kDitHiddenSize; ++i)
            row[i] = row[i] * (1.0f + scale_h[i]) + shift_h[i];
    }

    ncnn::Mat flat_vel;
    {
        ncnn::Extractor ex = shared.final_lin_net->create_extractor();
        ex.input("in", video_out);
        if (ex.extract("out", flat_vel) != 0)
        {
            error = "failed executing final_linear_video net";
            return false;
        }
    }

    out_velocity.create(width, height, kVaeLatentChannels);
    for (int c = 0; c < kVaeLatentChannels; ++c)
    {
        ncnn::Mat ch = out_velocity.channel(c);
        for (int y = 0; y < height; ++y)
        {
            float* dst = ch.row(y);
            for (int px = 0; px < width; ++px)
                dst[px] = flat_vel.row(y * width + px)[c];
        }
    }
    return true;
}

#if NCNN_VULKAN
struct DitGpuStepState
{
    ncnn::Option xfer_opt;
    ncnn::VkMat x_gpu, cos_gpu, sin_gpu;
    ncnn::VkMat shift_a_gpu, scale_a1_gpu, gate_a_gpu, shift_f_gpu, scale_f1_gpu, gate_f_gpu;
    bool x_on_gpu = false;

    bool upload(std::string& error, ncnn::VulkanDevice* vkdev, const VulkanRuntimeContext* vk_ctx, bool use_bf16,
        const ncnn::Mat& x, const ncnn::Mat& cos_all, const ncnn::Mat& sin_all, const ncnn::Mat& modulation)
    {
        xfer_opt.use_vulkan_compute = true;
        xfer_opt.blob_vkallocator = vk_ctx->blob_vkallocator;
        xfer_opt.workspace_vkallocator = vk_ctx->blob_vkallocator;
        xfer_opt.staging_vkallocator = vk_ctx->staging_vkallocator;
        xfer_opt.use_bf16_storage = use_bf16;
        xfer_opt.use_bf16_packed = use_bf16;
        xfer_opt.use_fp16_packed = false;
        xfer_opt.use_fp16_storage = false;
        xfer_opt.use_fp16_arithmetic = false;
        xfer_opt.use_packing_layout = false;

        auto make_row_mat = [&](int row_idx, float add_val) {
            ncnn::Mat m(kDitHiddenSize, 1);
            const float* src = modulation.row(row_idx);
            float* dst = m;
            for (int i = 0; i < kDitHiddenSize; ++i)
                dst[i] = src[i] + add_val;
            return m;
        };

        ncnn::VkCompute cmd(vkdev);
        cmd.record_upload(x, x_gpu, xfer_opt);
        cmd.record_upload(cos_all, cos_gpu, xfer_opt);
        cmd.record_upload(sin_all, sin_gpu, xfer_opt);
        cmd.record_upload(make_row_mat(0, 0.0f), shift_a_gpu, xfer_opt);
        cmd.record_upload(make_row_mat(1, 1.0f), scale_a1_gpu, xfer_opt);
        cmd.record_upload(make_row_mat(2, 0.0f), gate_a_gpu, xfer_opt);
        cmd.record_upload(make_row_mat(3, 0.0f), shift_f_gpu, xfer_opt);
        cmd.record_upload(make_row_mat(4, 1.0f), scale_f1_gpu, xfer_opt);
        cmd.record_upload(make_row_mat(5, 0.0f), gate_f_gpu, xfer_opt);
        if (cmd.submit_and_wait() != 0)
        {
            error = "failed uploading DiT activations to GPU";
            return false;
        }
        x_on_gpu = true;
        return true;
    }

    bool sync_to_cpu(std::string& error, ncnn::VulkanDevice* vkdev, ncnn::Mat& x)
    {
        if (!x_on_gpu)
            return true;
        ncnn::VkCompute cmd(vkdev);
        ncnn::Mat dl_mat;
        cmd.record_download(x_gpu, dl_mat, xfer_opt);
        if (cmd.submit_and_wait() != 0)
        {
            error = "failed downloading DiT activations from GPU";
            return false;
        }
        x = std::move(dl_mat);
        x_gpu.release();
        x_on_gpu = false;
        return true;
    }

    bool ensure_on_gpu(std::string& error, ncnn::VulkanDevice* vkdev, const ncnn::Mat& x_cpu)
    {
        if (x_on_gpu)
            return true;
        ncnn::VkCompute cmd(vkdev);
        cmd.record_upload(x_cpu, x_gpu, xfer_opt);
        if (cmd.submit_and_wait() != 0)
        {
            error = "failed re-uploading DiT activations to GPU";
            return false;
        }
        x_on_gpu = true;
        return true;
    }

    bool record_layer(std::string& error, ncnn::VkCompute& cmd, const DitBlockNet& bnet)
    {
        ncnn::VkMat next_x_gpu;
        if (!bnet.record_run_gpu(error, cmd, x_gpu, cos_gpu, sin_gpu, scale_a1_gpu, shift_a_gpu, gate_a_gpu,
                scale_f1_gpu, shift_f_gpu, gate_f_gpu, next_x_gpu))
            return false;
        x_gpu = std::move(next_x_gpu);
        return true;
    }

    bool run_layer(std::string& error, ncnn::VulkanDevice* vkdev, const DitBlockNet& bnet, const ncnn::Mat& x_cpu)
    {
        if (!ensure_on_gpu(error, vkdev, x_cpu))
            return false;
        ncnn::VkMat next_x_gpu;
        if (!bnet.run_gpu(error, vkdev, x_gpu, cos_gpu, sin_gpu, scale_a1_gpu, shift_a_gpu, gate_a_gpu,
                scale_f1_gpu, shift_f_gpu, gate_f_gpu, next_x_gpu))
            return false;
        x_gpu = std::move(next_x_gpu);
        return true;
    }
};
#endif

bool forward_prepared(std::string& error, const RuntimeConfig& config, const ShardedTransformerWeights& store,
    const VulkanRuntimeContext* vk_ctx, const DitSharedWeights& shared, const DitPreparedCondition& cond,
    const std::vector<DitBlockNet>* resident_nets, const std::vector<DitBlockWeights>* cached_blocks,
    const ncnn::Mat& hidden_states, float timestep, const std::vector<int>& skip_layers, ncnn::Mat& out_velocity,
    DitTierProfile* profile = nullptr)
{
    ncnn::Mat x, modulation;
    std::vector<float> head_mod;
    if (!prepare_dit_step_inputs(error, shared, cond, hidden_states, timestep, x, modulation, head_mod))
        return false;

    const int height = hidden_states.h;
    const int width = hidden_states.w;
    std::unordered_set<int> skip_set(skip_layers.begin(), skip_layers.end());
    ncnn::VulkanDevice* vkdev = vk_ctx ? vk_ctx->vkdev : nullptr;
    bool use_bf16 = (config.precision == PrecisionMode::BF16);
#if NCNN_VULKAN
    if (vkdev != nullptr && !vkdev->info.support_bf16_storage())
        use_bf16 = false;
#endif
    // Keep activations and modulation tensors on GPU across all resident layers to avoid per-layer CPU<->GPU copies.
#if NCNN_VULKAN
    const bool use_gpu_chain = (vkdev != nullptr && vk_ctx != nullptr && vk_ctx->blob_vkallocator != nullptr
        && vk_ctx->staging_vkallocator != nullptr && resident_nets != nullptr);
    ncnn::Option xfer_opt;
    ncnn::VkMat x_gpu, cos_gpu, sin_gpu;
    ncnn::VkMat shift_a_gpu, scale_a1_gpu, gate_a_gpu, shift_f_gpu, scale_f1_gpu, gate_f_gpu;
    bool x_on_gpu = false;

    if (use_gpu_chain)
    {
        xfer_opt.use_vulkan_compute = true;
        xfer_opt.blob_vkallocator = vk_ctx->blob_vkallocator;
        xfer_opt.workspace_vkallocator = vk_ctx->blob_vkallocator;
        xfer_opt.staging_vkallocator = vk_ctx->staging_vkallocator;
        xfer_opt.use_bf16_storage = use_bf16;
        xfer_opt.use_bf16_packed = use_bf16;
        xfer_opt.use_fp16_packed = false;
        xfer_opt.use_fp16_storage = false;
        xfer_opt.use_fp16_arithmetic = false;
        xfer_opt.use_packing_layout = false;

        auto make_row_mat = [&](int row_idx, float add_val) {
            ncnn::Mat m(kDitHiddenSize, 1);
            const float* src = modulation.row(row_idx);
            float* dst = m;
            for (int i = 0; i < kDitHiddenSize; ++i)
                dst[i] = src[i] + add_val;
            return m;
        };

        ncnn::VkCompute upload_cmd(vkdev);
        upload_cmd.record_upload(x, x_gpu, xfer_opt);
        upload_cmd.record_upload(cond.cos_all, cos_gpu, xfer_opt);
        upload_cmd.record_upload(cond.sin_all, sin_gpu, xfer_opt);
        upload_cmd.record_upload(make_row_mat(0, 0.0f), shift_a_gpu, xfer_opt);
        upload_cmd.record_upload(make_row_mat(1, 1.0f), scale_a1_gpu, xfer_opt);
        upload_cmd.record_upload(make_row_mat(2, 0.0f), gate_a_gpu, xfer_opt);
        upload_cmd.record_upload(make_row_mat(3, 0.0f), shift_f_gpu, xfer_opt);
        upload_cmd.record_upload(make_row_mat(4, 1.0f), scale_f1_gpu, xfer_opt);
        upload_cmd.record_upload(make_row_mat(5, 0.0f), gate_f_gpu, xfer_opt);
        if (upload_cmd.submit_and_wait() != 0)
        {
            error = "failed uploading DiT activations to GPU";
            return false;
        }
        x_on_gpu = true;
    }

    auto sync_x_to_cpu = [&]() -> bool {
        if (!x_on_gpu)
            return true;
        ncnn::VkCompute dl_cmd(vkdev);
        ncnn::Mat dl_mat;
        dl_cmd.record_download(x_gpu, dl_mat, xfer_opt);
        if (dl_cmd.submit_and_wait() != 0)
        {
            error = "failed downloading DiT activations from GPU";
            return false;
        }
        if (xfer_opt.use_packing_layout && dl_mat.elempack != 1)
        {
            ncnn::Mat unpacked;
            ncnn::convert_packing(dl_mat, unpacked, 1, xfer_opt);
            dl_mat = std::move(unpacked);
        }
        x = std::move(dl_mat);
        x_gpu.release();
        x_on_gpu = false;
        return true;
    };
#endif

    for (int layer_idx = 0; layer_idx < kDitLayers; ++layer_idx)
    {
        if (skip_set.count(layer_idx))
            continue;
        const auto layer_t0 = std::chrono::steady_clock::now();
        if (resident_nets != nullptr && static_cast<size_t>(layer_idx) < resident_nets->size()
            && (*resident_nets)[static_cast<size_t>(layer_idx)].is_loaded())
        {
            const DitBlockNet& bnet = (*resident_nets)[static_cast<size_t>(layer_idx)];
#if NCNN_VULKAN
            if (use_gpu_chain)
            {
                if (!x_on_gpu)
                {
                    ncnn::VkCompute reup_cmd(vkdev);
                    reup_cmd.record_upload(x, x_gpu, xfer_opt);
                    if (reup_cmd.submit_and_wait() != 0)
                    {
                        error = "failed re-uploading DiT activations to GPU";
                        return false;
                    }
                    x_on_gpu = true;
                }
                ncnn::VkMat next_x_gpu;
                if (!bnet.run_gpu(error, vkdev, x_gpu, cos_gpu, sin_gpu, scale_a1_gpu, shift_a_gpu, gate_a_gpu,
                        scale_f1_gpu, shift_f_gpu, gate_f_gpu, next_x_gpu))
                    return false;
                x_gpu = std::move(next_x_gpu);
            }
            else
#endif
            {
                ncnn::Mat next_x;
                if (!bnet.run(error, x, cond.cos_all, cond.sin_all, modulation, next_x))
                    return false;
                x = std::move(next_x);
            }
            if (profile != nullptr)
            {
                const double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - layer_t0).count();
                if (bnet.is_host_visible())
                {
                    profile->tier2_ms += ms;
                    profile->tier2_count++;
                }
                else
                {
                    profile->tier1_ms += ms;
                    profile->tier1_count++;
                }
            }
        }
        else if (cached_blocks != nullptr && static_cast<size_t>(layer_idx) < cached_blocks->size())
        {
#if NCNN_VULKAN
            if (!sync_x_to_cpu())
                return false;
#endif
            ncnn::Mat next_x;
            if (!single_block_forward_with_ctx(error, vkdev, use_bf16, vk_ctx,
                    (*cached_blocks)[static_cast<size_t>(layer_idx)], x, cond.cos_all, cond.sin_all, modulation,
                    next_x))
                return false;
            x = std::move(next_x);
            if (profile != nullptr)
            {
                profile->tier3_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - layer_t0).count();
                profile->tier3_count++;
            }
        }
        else
        {
#if NCNN_VULKAN
            if (!sync_x_to_cpu())
                return false;
#endif
            DitBlockWeights lw;
            if (!load_layer_weights(error, store, layer_idx, lw))
                return false;
            ncnn::Mat next_x;
            if (!single_block_forward_with_ctx(error, vkdev, use_bf16, vk_ctx, lw, x, cond.cos_all, cond.sin_all,
                    modulation, next_x))
                return false;
            x = std::move(next_x);
            if (profile != nullptr)
            {
                profile->tier3_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - layer_t0).count();
                profile->tier3_count++;
            }
        }
    }

#if NCNN_VULKAN
    if (!sync_x_to_cpu())
        return false;
#endif

    // 5. Final video norm + head modulation + final linear projection.
    return finalize_dit_velocity(error, shared, x, head_mod, width, height, out_velocity);
}

bool single_block_forward(std::string& error, ncnn::VulkanDevice* vkdev, bool use_bf16,
    const DitBlockWeights& weights, const ncnn::Mat& x, const ncnn::Mat& cos_cache, const ncnn::Mat& sin_cache,
    const ncnn::Mat& modulation, ncnn::Mat& out)
{
    return single_block_forward_with_ctx(error, vkdev, use_bf16, nullptr, weights, x, cos_cache, sin_cache,
        modulation, out);
}

bool bench_dit_layer_2k(std::string& error, const std::string& model_dir)
{
#if !NCNN_VULKAN
    error = "Vulkan is disabled";
    return false;
#else
    ShardedTransformerWeights store;
    if (!store.open(error, model_dir))
        return false;
    DitBlockWeights lw;
    if (!load_layer_weights(error, store, 0, lw))
        return false;

    VulkanRuntimeContext vk_ctx;
    if (!vk_ctx.init(0))
    {
        error = "failed to init VulkanRuntimeContext";
        return false;
    }

    ncnn::Option xfer_opt;
    xfer_opt.use_vulkan_compute = true;
    xfer_opt.blob_vkallocator = vk_ctx.blob_vkallocator;
    xfer_opt.workspace_vkallocator = vk_ctx.blob_vkallocator;
    xfer_opt.staging_vkallocator = vk_ctx.staging_vkallocator;
    const bool bench_bf16 = vk_ctx.vkdev->info.support_bf16_storage();
    xfer_opt.use_bf16_storage = bench_bf16;
    xfer_opt.use_bf16_packed = bench_bf16 && vk_ctx.vkdev->info.support_bf16_packed();
    xfer_opt.use_fp16_packed = false;
    xfer_opt.use_fp16_storage = false;
    xfer_opt.use_fp16_arithmetic = false;
    xfer_opt.use_packing_layout = false;

    {
        DitBlockNet bnet;
        if (!bnet.load(error, vk_ctx.vkdev, true, &vk_ctx, lw, false))
            return false;

        auto bench_seq = [&](int seq_len, const char* tag) -> bool {
        ncnn::Mat x(kDitHiddenSize, seq_len);
        x.fill(0.01f);
        ncnn::Mat cos_m(kDitHeadDim / 2, seq_len), sin_m(kDitHeadDim / 2, seq_len);
        cos_m.fill(1.0f);
        sin_m.fill(0.0f);
        ncnn::Mat row1(kDitHiddenSize, 1);
        row1.fill(1.0f);
        ncnn::Mat row0(kDitHiddenSize, 1);
        row0.fill(0.0f);

        ncnn::VkMat x_g, cos_g, sin_g, s_a, sh_a, g_a, s_f, sh_f, g_f;
        ncnn::VkCompute up(vk_ctx.vkdev);
        up.record_upload(x, x_g, xfer_opt);
        up.record_upload(cos_m, cos_g, xfer_opt);
        up.record_upload(sin_m, sin_g, xfer_opt);
        up.record_upload(row1, s_a, xfer_opt);
        up.record_upload(row0, sh_a, xfer_opt);
        up.record_upload(row1, g_a, xfer_opt);
        up.record_upload(row1, s_f, xfer_opt);
        up.record_upload(row0, sh_f, xfer_opt);
        up.record_upload(row1, g_f, xfer_opt);
        if (up.submit_and_wait() != 0)
        {
            error = "upload failed in bench_dit_layer_2k";
            return false;
        }

        ncnn::VkMat out_g;
        if (!bnet.run_gpu(error, vk_ctx.vkdev, x_g, cos_g, sin_g, s_a, sh_a, g_a, s_f, sh_f, g_f, out_g))
            return false;
        out_g.release();

        double total_ms = 0.0;
        for (int it = 0; it < 2; ++it)
        {
            const auto t0 = std::chrono::steady_clock::now();
            if (!bnet.run_gpu(error, vk_ctx.vkdev, x_g, cos_g, sin_g, s_a, sh_a, g_a, s_f, sh_f, g_f, out_g))
                return false;
            total_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            out_g.release();
        }
        const MemorySnapshot mem = query_memory(error, vk_ctx.vkdev);
        error.clear();
        std::fprintf(stdout, "  [BENCH] DiT Layer 0 (%s, S=%d): %.2f ms/layer | VRAM=%llu MiB\n",
            tag, seq_len, total_ms * 0.5,
            static_cast<unsigned long long>(mem.device_usage / (1024ULL * 1024ULL)));
        return true;
    };

        if (!bench_seq(1050, "512x512") || !bench_seq(16400, "2048x2048"))
            return false;
    }
    vk_ctx.blob_vkallocator->clear();

    // Standalone SDPA vs MossFlashAttention benchmark at S=16400, H=24, D=128
    for (int mode = 0; mode < 2; ++mode)
    {
        ncnn::Net sdpa_net;
        configure_net_options(sdpa_net, vk_ctx.vkdev, true, &vk_ctx);
        const char* sdpa_param = (mode == 0)
            ? "7767517\n4 4\nInput q 0 1 q\nInput k 0 1 k\nInput v 0 1 v\n"
              "SDPA sdpa 3 1 q k v out 5=0 6=0.08838834764831845 7=0\n"
            : "7767517\n4 4\nInput q 0 1 q\nInput k 0 1 k\nInput v 0 1 v\n"
              "MossFlashAttention sdpa 3 1 q k v out 0=0.08838834764831845\n";
        MemoryDataReader empty_dr({});
        if (sdpa_net.load_param_mem(sdpa_param) != 0 || sdpa_net.load_model(empty_dr) != 0)
        {
            error = "failed to load standalone attention param";
            return false;
        }
        {
            ncnn::Mat q(128, 16400, 24);
            q.fill(0.01f);
            ncnn::VkMat q_g, k_g, v_g;
        ncnn::VkCompute up(vk_ctx.vkdev);
        up.record_upload(q, q_g, xfer_opt);
        up.record_upload(q, k_g, xfer_opt);
        up.record_upload(q, v_g, xfer_opt);
        if (up.submit_and_wait() != 0)
        {
            error = "failed uploading attention bench tensors";
            return false;
        }
        auto run_sdpa = [&](double& out_ms) -> bool {
            const auto t0 = std::chrono::steady_clock::now();
            ncnn::VkCompute cmd(vk_ctx.vkdev);
            ncnn::Extractor ex = sdpa_net.create_extractor();
            ex.input("q", q_g);
            ex.input("k", k_g);
            ex.input("v", v_g);
            ncnn::VkMat out_g;
            if (ex.extract("out", out_g, cmd) != 0 || cmd.submit_and_wait() != 0)
                return false;
            out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return true;
        };
        double ms = 0.0;
        if (!run_sdpa(ms))
        {
            error = "attention warmup failed";
            return false;
        }
        double sum_ms = 0.0;
        for (int it = 0; it < 2; ++it)
        {
            if (!run_sdpa(ms))
            {
                error = "attention bench failed";
                return false;
            }
            sum_ms += ms;
        }
            std::fprintf(stdout, "  [BENCH] Standalone %s (S=16400, H=24, D=128): %.2f ms\n",
                (mode == 0) ? "SDPA" : "MossFlashAttention", sum_ms * 0.5);
        }
        vk_ctx.blob_vkallocator->clear();
    }
    return true;
#endif
}

bool DitRunner::forward_single(std::string& error, const RuntimeConfig& config, const ncnn::Mat& hidden_states,
    float timestep, const ncnn::Mat& encoder_hidden_states, const std::vector<int>& skip_layers,
    ncnn::Mat& out_velocity)
{
    ShardedTransformerWeights store;
    if (!store.open(error, config.model))
        return false;
    VulkanRuntimeContext vk_ctx;
    vk_ctx.init(config.gpu);
    bool use_bf16 = (config.precision == PrecisionMode::BF16);
#if NCNN_VULKAN
    if (vk_ctx.vkdev != nullptr && !vk_ctx.vkdev->info.support_bf16_storage())
        use_bf16 = false;
#endif
    DitSharedWeights shared;
    if (!shared.load(error, store, vk_ctx.vkdev, use_bf16, &vk_ctx))
        return false;
    DitPreparedCondition cond;
    if (!prepare_dit_condition(error, store, vk_ctx.vkdev, use_bf16, &vk_ctx, hidden_states.h, hidden_states.w,
            encoder_hidden_states, cond))
        return false;
    return forward_prepared(error, config, store, &vk_ctx, shared, cond, nullptr, nullptr, hidden_states, timestep,
        skip_layers, out_velocity);
}

bool DitRunner::denoise(std::string& error, const RuntimeConfig& config, const GenerateRequest& request,
    const ncnn::Mat& cond_embeddings, const ncnn::Mat& uncond_embeddings, ncnn::Mat& latents)
{
    if (request.width <= 0 || request.height <= 0 || (request.width % kVaeSpatialStride) != 0
        || (request.height % kVaeSpatialStride) != 0)
    {
        error = "width and height must be positive multiples of 16";
        return false;
    }

    const int latent_w = request.width / kVaeSpatialStride;
    const int latent_h = request.height / kVaeSpatialStride;

    if (latents.empty())
    {
        latents.create(latent_w, latent_h, kVaeLatentChannels);
        if (latents.empty())
        {
            error = "failed to allocate initial latents";
            return false;
        }
        GaussianNoise noise(request.seed);
        for (int c = 0; c < kVaeLatentChannels; ++c)
        {
            ncnn::Mat ch = latents.channel(c);
            for (int y = 0; y < latent_h; ++y)
                noise.fill(ch.row(y), static_cast<size_t>(latent_w));
        }
    }

    MOSSImageScheduler scheduler(1000, request.flow_shift, 1.0f);
    if (!scheduler.set_timesteps(error, request.steps))
        return false;

    ShardedTransformerWeights store;
    if (!store.open(error, config.model))
        return false;

    VulkanRuntimeContext vk_ctx;
    vk_ctx.init(config.gpu);
    bool use_bf16 = (config.precision == PrecisionMode::BF16);
#if NCNN_VULKAN
    if (vk_ctx.vkdev != nullptr && !vk_ctx.vkdev->info.support_bf16_storage())
        use_bf16 = false;
#endif

    DitSharedWeights shared;
    if (!shared.load(error, store, vk_ctx.vkdev, use_bf16, &vk_ctx))
        return false;

    DitPreparedCondition cond_prep;
    if (!prepare_dit_condition(error, store, vk_ctx.vkdev, use_bf16, &vk_ctx, latent_h, latent_w,
            cond_embeddings, cond_prep))
        return false;

    const bool do_cfg = (request.guidance_scale != 1.0f);
    DitPreparedCondition uncond_prep;
    if (do_cfg)
    {
        if (!prepare_dit_condition(error, store, vk_ctx.vkdev, use_bf16, &vk_ctx, latent_h, latent_w,
                uncond_embeddings, uncond_prep))
            return false;
    }

    // 3-tier adaptive weight placement:
    //   Tier 1: Device-local VRAM (fastest, zero PCIe)
    //   Tier 2: Host-visible Vulkan memory (pre-packed once, zero load_model/repack per step)
    //   Tier 3: On-demand streaming (fallback if host-visible memory is also tight)
    const MemorySnapshot mem = query_memory(error, vk_ctx.vkdev);
    error.clear();
    int target_vram_resident = 0;
    int target_host_resident = 0;
    uint64_t effective_vram = 0;
    const uint64_t pixels = static_cast<uint64_t>(request.width) * static_cast<uint64_t>(request.height);
    const uint64_t layer_bytes = use_bf16 ? (260ULL * 1024ULL * 1024ULL) : (512ULL * 1024ULL * 1024ULL);

    if (vk_ctx.vkdev != nullptr)
    {
        if (config.vram_budget > 0 && mem.vram_available > 0)
            effective_vram = std::min(config.vram_budget, mem.vram_available);
        else if (config.vram_budget > 0)
            effective_vram = config.vram_budget;
        else
            effective_vram = mem.vram_available;

        if (pixels > 1024ULL * 1024ULL && effective_vram < 12ULL * 1024ULL * 1024ULL * 1024ULL)
        {
            target_vram_resident = 0;
        }
        else
        {
            const uint64_t reserve_bytes = (pixels > 1024ULL * 1024ULL)
                ? (4500ULL * 1024ULL * 1024ULL)
                : ((pixels > 512ULL * 512ULL) ? (2100ULL * 1024ULL * 1024ULL) : (1580ULL * 1024ULL * 1024ULL));
            if (effective_vram > reserve_bytes)
                target_vram_resident = std::min<int>(kDitLayers,
                    static_cast<int>((effective_vram - reserve_bytes) / layer_bytes));
        }

        const uint64_t host_limit = mem.shared_heap ? mem.ram_available
                                                    : std::min(mem.ram_available, mem.host_visible_available);
        const uint64_t ram_reserve = 4096ULL * 1024ULL * 1024ULL;
        if (host_limit > ram_reserve)
            target_host_resident = std::min<int>(kDitLayers - target_vram_resident,
                static_cast<int>((host_limit - ram_reserve) / layer_bytes));
    }

    const auto dit_load_t0 = std::chrono::steady_clock::now();
    std::vector<DitBlockNet> resident_nets(kDitLayers);
    std::vector<DitBlockWeights> cached_blocks;

    auto load_range_prefetched = [&](int begin_idx, int end_idx, bool host_visible, int& loaded_count) -> bool {
        if (begin_idx >= end_idx)
            return true;
        DitBlockWeights cur_lw, next_lw;
        std::string pf_err;
        bool pf_ok = false;
        std::thread pf_thr;
        if (!load_layer_weights(error, store, begin_idx, cur_lw))
            return false;
        for (int layer_idx = begin_idx; layer_idx < end_idx; ++layer_idx)
        {
            const bool has_next = (layer_idx + 1 < end_idx);
            if (has_next)
            {
                pf_ok = false;
                pf_err.clear();
                pf_thr = std::thread([&, next_idx = layer_idx + 1]() {
                    pf_ok = load_layer_weights(pf_err, store, next_idx, next_lw);
                });
            }
            std::string load_err;
            const bool ok = resident_nets[static_cast<size_t>(layer_idx)].load(
                load_err, vk_ctx.vkdev, use_bf16, &vk_ctx, cur_lw, host_visible);
            if (has_next && pf_thr.joinable())
                pf_thr.join();
            if (!ok)
                break;
            loaded_count++;
            if (has_next)
            {
                if (!pf_ok)
                {
                    error = pf_err;
                    return false;
                }
                cur_lw = std::move(next_lw);
                next_lw = DitBlockWeights();
            }
        }
        return true;
    };

    int actual_vram = 0;
    if (!load_range_prefetched(0, target_vram_resident, false, actual_vram))
        return false;

    int actual_host = 0;
    const int host_end = std::min(kDitLayers, actual_vram + target_host_resident);
    if (!load_range_prefetched(actual_vram, host_end, true, actual_host))
        return false;

    const double dit_load_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - dit_load_t0).count();

    const int placed_total = actual_vram + actual_host;
    const int streamed_total = kDitLayers - placed_total;
    if (streamed_total > 0)
    {
        const MemorySnapshot mem_after = query_memory(error, nullptr);
        error.clear();
        if (mem_after.ram_available >= static_cast<uint64_t>(streamed_total) * 260ULL * 1024ULL * 1024ULL
                + 2048ULL * 1024ULL * 1024ULL)
        {
            cached_blocks.resize(kDitLayers);
            for (int layer_idx = placed_total; layer_idx < kDitLayers; ++layer_idx)
            {
                if (!load_layer_weights(error, store, layer_idx, cached_blocks[static_cast<size_t>(layer_idx)]))
                    return false;
            }
        }
    }
    const std::vector<DitBlockWeights>* cache_ptr = cached_blocks.empty() ? nullptr : &cached_blocks;

    std::fprintf(stdout,
        "DiT runtime plan: VRAM avail=%llu MiB, Tier1(VRAM)=%d/%d, Tier2(HostVis)=%d/%d, Tier3(Streamed)=%d/%d (load=%.2fs)\n",
        static_cast<unsigned long long>(effective_vram / (1024ULL * 1024ULL)),
        actual_vram, kDitLayers, actual_host, kDitLayers, streamed_total, kDitLayers, dit_load_sec);
    std::fflush(stdout);

#if NCNN_VULKAN
    // Single Device-Local VRAM staging slot for Tier 2 (Host-Visible) layers:
    // synchronous DMA (~42 ms) + Layer-Major CFG (cond + uncond) avoids WDDM queue contention
    // and cuts peak VRAM well below 3 GiB with zero precision loss.
    struct VramStagingSlot
    {
        ncnn::VulkanDevice* vkdev = nullptr;
        ncnn::VkAllocator* alloc = nullptr;
        DitBlockNet net;
        bool active = false;

        ~VramStagingSlot()
        {
            net = DitBlockNet();
            if (vkdev != nullptr && alloc != nullptr)
                vkdev->reclaim_blob_allocator(alloc);
        }
    } staging_slot;

    if (vk_ctx.vkdev != nullptr && actual_host > 0)
    {
        staging_slot.vkdev = vk_ctx.vkdev;
        staging_slot.alloc = vk_ctx.vkdev->acquire_blob_allocator();
        DitBlockWeights init_lw;
        std::string st_err;
        if (staging_slot.alloc != nullptr
            && load_layer_weights(st_err, store, actual_vram, init_lw)
            && staging_slot.net.load(st_err, vk_ctx.vkdev, use_bf16, &vk_ctx, init_lw, false, staging_slot.alloc))
        {
            staging_slot.active = true;
            std::fprintf(stdout, "DiT VRAM staging: enabled (1x Device-Local slot, Layer-Major CFG)\n");
            std::fflush(stdout);
        }
    }
#endif

    const std::unordered_set<int> uncond_skip_set = { 22 };
    const auto& timesteps = scheduler.timesteps();
    const auto& sigmas = scheduler.sigmas();
    for (size_t step_idx = 0; step_idx < timesteps.size(); ++step_idx)
    {
        const auto step_t0 = std::chrono::steady_clock::now();
        DitTierProfile step_profile;
        DitTierProfile* prof_ptr = (step_idx == 0) ? &step_profile : nullptr;
        const float t = timesteps[step_idx];
        ncnn::Mat pred_cond;

#if NCNN_VULKAN
        if (vk_ctx.vkdev != nullptr && vk_ctx.blob_vkallocator != nullptr && vk_ctx.staging_vkallocator != nullptr)
        {
            ncnn::Mat x_cond, mod_cond, x_uncond, mod_uncond;
            std::vector<float> head_cond, head_uncond;
            if (!prepare_dit_step_inputs(error, shared, cond_prep, latents, t, x_cond, mod_cond, head_cond))
                return false;
            if (do_cfg && !prepare_dit_step_inputs(error, shared, uncond_prep, latents, t, x_uncond, mod_uncond, head_uncond))
                return false;

            DitGpuStepState cond_gpu, uncond_gpu;
            if (!cond_gpu.upload(error, vk_ctx.vkdev, &vk_ctx, use_bf16, x_cond, cond_prep.cos_all, cond_prep.sin_all, mod_cond))
                return false;
            if (do_cfg && !uncond_gpu.upload(error, vk_ctx.vkdev, &vk_ctx, use_bf16, x_uncond, uncond_prep.cos_all, uncond_prep.sin_all, mod_uncond))
                return false;

            ncnn::Option stage_opt;
            stage_opt.use_vulkan_compute = true;
            stage_opt.blob_vkallocator = staging_slot.alloc;
            stage_opt.workspace_vkallocator = staging_slot.alloc;
            stage_opt.staging_vkallocator = vk_ctx.staging_vkallocator;
            stage_opt.use_bf16_storage = use_bf16;
            stage_opt.use_bf16_packed = use_bf16;
            stage_opt.use_fp16_packed = false;
            stage_opt.use_fp16_storage = false;
            stage_opt.use_fp16_arithmetic = false;
            stage_opt.use_packing_layout = false;

            for (int layer_idx = 0; layer_idx < kDitLayers; )
            {
                const bool run_uncond = do_cfg && (uncond_skip_set.count(layer_idx) == 0);
                if (layer_idx < placed_total && resident_nets[static_cast<size_t>(layer_idx)].is_loaded())
                {
                    const bool is_host = resident_nets[static_cast<size_t>(layer_idx)].is_host_visible();
                    if (is_host && staging_slot.active)
                    {
                        // Fused Tier 2 command buffer: 1 submit_and_wait for DMA stage + cond + uncond.
                        if (!cond_gpu.ensure_on_gpu(error, vk_ctx.vkdev, x_cond))
                            return false;
                        if (run_uncond && !uncond_gpu.ensure_on_gpu(error, vk_ctx.vkdev, x_uncond))
                            return false;
                        const auto t_l0 = std::chrono::steady_clock::now();
                        ncnn::VkCompute cmd(vk_ctx.vkdev);
                        if (!staging_slot.net.record_stage_weights_from(
                                resident_nets[static_cast<size_t>(layer_idx)], cmd, stage_opt))
                        {
                            error = "failed staging DiT layer weights to VRAM";
                            return false;
                        }
                        if (!cond_gpu.record_layer(error, cmd, staging_slot.net))
                            return false;
                        if (run_uncond && !uncond_gpu.record_layer(error, cmd, staging_slot.net))
                            return false;
                        if (cmd.submit_and_wait() != 0)
                        {
                            error = "failed executing fused Tier 2 DiT layer on GPU";
                            return false;
                        }
                        if (prof_ptr != nullptr)
                        {
                            const int fwds = run_uncond ? 2 : 1;
                            const double ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t_l0).count();
                            prof_ptr->tier2_ms += ms;
                            prof_ptr->tier2_count += fwds;
                        }
                        ++layer_idx;
                    }
                    else if (!is_host)
                    {
                        // Batch up to 4 consecutive Tier 1 (VRAM-resident) layers into one VkCompute submission.
                        constexpr int kTier1Batch = 4;
                        int batch_end = layer_idx;
                        int fwds = 0;
                        while (batch_end < placed_total && batch_end < layer_idx + kTier1Batch
                            && resident_nets[static_cast<size_t>(batch_end)].is_loaded()
                            && !resident_nets[static_cast<size_t>(batch_end)].is_host_visible())
                        {
                            ++batch_end;
                        }
                        if (!cond_gpu.ensure_on_gpu(error, vk_ctx.vkdev, x_cond))
                            return false;
                        if (do_cfg && !uncond_gpu.ensure_on_gpu(error, vk_ctx.vkdev, x_uncond))
                            return false;

                        const auto t_b0 = std::chrono::steady_clock::now();
                        ncnn::VkCompute cmd(vk_ctx.vkdev);
                        for (int bi = layer_idx; bi < batch_end; ++bi)
                        {
                            const bool bi_uncond = do_cfg && (uncond_skip_set.count(bi) == 0);
                            if (!cond_gpu.record_layer(error, cmd, resident_nets[static_cast<size_t>(bi)]))
                                return false;
                            ++fwds;
                            if (bi_uncond)
                            {
                                if (!uncond_gpu.record_layer(error, cmd, resident_nets[static_cast<size_t>(bi)]))
                                    return false;
                                ++fwds;
                            }
                        }
                        if (cmd.submit_and_wait() != 0)
                        {
                            error = "failed executing batched Tier 1 DiT layers on GPU";
                            return false;
                        }
                        if (prof_ptr != nullptr)
                        {
                            const double ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t_b0).count();
                            prof_ptr->tier1_ms += ms;
                            prof_ptr->tier1_count += fwds;
                        }
                        layer_idx = batch_end;
                    }
                    else
                    {
                        const DitBlockNet& active_net = resident_nets[static_cast<size_t>(layer_idx)];
                        const auto t_c0 = std::chrono::steady_clock::now();
                        if (!cond_gpu.run_layer(error, vk_ctx.vkdev, active_net, x_cond))
                            return false;
                        if (prof_ptr != nullptr)
                        {
                            prof_ptr->tier2_ms += std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t_c0).count();
                            prof_ptr->tier2_count++;
                        }
                        if (run_uncond)
                        {
                            const auto t_u0 = std::chrono::steady_clock::now();
                            if (!uncond_gpu.run_layer(error, vk_ctx.vkdev, active_net, x_uncond))
                                return false;
                            if (prof_ptr != nullptr)
                            {
                                prof_ptr->tier2_ms += std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - t_u0).count();
                                prof_ptr->tier2_count++;
                            }
                        }
                        ++layer_idx;
                    }
                }
                else
                {
                    if (!cond_gpu.sync_to_cpu(error, vk_ctx.vkdev, x_cond))
                        return false;
                    if (run_uncond && !uncond_gpu.sync_to_cpu(error, vk_ctx.vkdev, x_uncond))
                        return false;

                    DitBlockWeights local_lw;
                    const DitBlockWeights* lw_ptr = nullptr;
                    if (cache_ptr != nullptr && static_cast<size_t>(layer_idx) < cache_ptr->size())
                        lw_ptr = &(*cache_ptr)[static_cast<size_t>(layer_idx)];
                    else
                    {
                        if (!load_layer_weights(error, store, layer_idx, local_lw))
                            return false;
                        lw_ptr = &local_lw;
                    }

                    const auto t_c0 = std::chrono::steady_clock::now();
                    ncnn::Mat next_xc;
                    if (!single_block_forward_with_ctx(error, vk_ctx.vkdev, use_bf16, &vk_ctx, *lw_ptr, x_cond,
                            cond_prep.cos_all, cond_prep.sin_all, mod_cond, next_xc))
                        return false;
                    x_cond = std::move(next_xc);
                    if (prof_ptr != nullptr)
                    {
                        prof_ptr->tier3_ms += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_c0).count();
                        prof_ptr->tier3_count++;
                    }
                    if (run_uncond)
                    {
                        const auto t_u0 = std::chrono::steady_clock::now();
                        ncnn::Mat next_xu;
                        if (!single_block_forward_with_ctx(error, vk_ctx.vkdev, use_bf16, &vk_ctx, *lw_ptr, x_uncond,
                                uncond_prep.cos_all, uncond_prep.sin_all, mod_uncond, next_xu))
                            return false;
                        x_uncond = std::move(next_xu);
                        if (prof_ptr != nullptr)
                        {
                            prof_ptr->tier3_ms += std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t_u0).count();
                            prof_ptr->tier3_count++;
                        }
                    }
                    ++layer_idx;
                }
            }

            if (!cond_gpu.sync_to_cpu(error, vk_ctx.vkdev, x_cond))
                return false;
            if (!finalize_dit_velocity(error, shared, x_cond, head_cond, latent_w, latent_h, pred_cond))
                return false;

            if (do_cfg)
            {
                if (!uncond_gpu.sync_to_cpu(error, vk_ctx.vkdev, x_uncond))
                    return false;
                ncnn::Mat pred_uncond;
                if (!finalize_dit_velocity(error, shared, x_uncond, head_uncond, latent_w, latent_h, pred_uncond))
                    return false;

                for (int c = 0; c < kVaeLatentChannels; ++c)
                {
                    ncnn::Mat cond_ch = pred_cond.channel(c);
                    const ncnn::Mat uncond_ch = pred_uncond.channel(c);
                    for (int y = 0; y < latent_h; ++y)
                    {
                        float* cr = cond_ch.row(y);
                        const float* ur = uncond_ch.row(y);
                        for (int x = 0; x < latent_w; ++x)
                            cr[x] = ur[x] + request.guidance_scale * (cr[x] - ur[x]);
                    }
                }
            }
        }
        else
#endif
        {
            const std::vector<int> uncond_skip_layers = { 22 };
            if (!forward_prepared(error, config, store, &vk_ctx, shared, cond_prep, &resident_nets, cache_ptr, latents,
                    t, {}, pred_cond, prof_ptr))
                return false;

            if (do_cfg)
            {
                ncnn::Mat pred_uncond;
                if (!forward_prepared(error, config, store, &vk_ctx, shared, uncond_prep, &resident_nets, cache_ptr,
                        latents, t, uncond_skip_layers, pred_uncond, prof_ptr))
                    return false;

                for (int c = 0; c < kVaeLatentChannels; ++c)
                {
                    ncnn::Mat cond_ch = pred_cond.channel(c);
                    const ncnn::Mat uncond_ch = pred_uncond.channel(c);
                    for (int y = 0; y < latent_h; ++y)
                    {
                        float* cr = cond_ch.row(y);
                        const float* ur = uncond_ch.row(y);
                        for (int x = 0; x < latent_w; ++x)
                            cr[x] = ur[x] + request.guidance_scale * (cr[x] - ur[x]);
                    }
                }
            }
        }

        const float dt = sigmas[step_idx + 1] - sigmas[step_idx];
        for (int c = 0; c < kVaeLatentChannels; ++c)
        {
            ncnn::Mat dst_ch = latents.channel(c);
            const ncnn::Mat vel_ch = pred_cond.channel(c);
            for (int y = 0; y < latent_h; ++y)
            {
                float* dst = dst_ch.row(y);
                const float* vel = vel_ch.row(y);
                for (int x = 0; x < latent_w; ++x)
                    dst[x] += dt * vel[x];
            }
        }
        const double step_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - step_t0).count();
        std::fprintf(stdout, "  DiT step %zu/%zu (%.2fs)\n", step_idx + 1, timesteps.size(), step_sec);
        if (step_idx == 0)
        {
            const MemorySnapshot live_mem = query_memory(error, vk_ctx.vkdev);
            error.clear();
            const double t1_avg = step_profile.tier1_count ? (step_profile.tier1_ms / step_profile.tier1_count) : 0.0;
            const double t2_avg = step_profile.tier2_count ? (step_profile.tier2_ms / step_profile.tier2_count) : 0.0;
            const double t3_avg = step_profile.tier3_count ? (step_profile.tier3_ms / step_profile.tier3_count) : 0.0;
            std::fprintf(stdout,
                "  Hotspot profile (step 1): Tier1=%.1f ms/layer, Tier2=%.1f ms/layer, Tier3=%.1f ms/layer | "
                "VRAM usage=%llu MiB, PeakRAM=%.2f GiB\n",
                t1_avg, t2_avg, t3_avg,
                static_cast<unsigned long long>(live_mem.device_usage / (1024ULL * 1024ULL)),
                static_cast<double>(process_peak_ram()) / (1024.0 * 1024.0 * 1024.0));
        }
        std::fflush(stdout);
    }

    return true;
}
}
