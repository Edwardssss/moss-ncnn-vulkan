// SPDX-License-Identifier: Apache-2.0
#include "text_encoder.h"

#include "layers/gated_deltanet.h"
#include "moss_config.h"
#include "safetensors.h"

#include <command.h>
#include <gpu.h>
#include <layer.h>
#include <layer_type.h>
#include <mat.h>
#include <option.h>
#include <pipelinecache.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace moss
{
namespace
{
constexpr int kVocabSize = 248320;
constexpr int kHiddenSize = 4096;
constexpr int kIntermediateSize = 12288;
constexpr float kRmsNormEps = 1e-6f;
constexpr int kFullAttnRotaryDim = 64;
constexpr float kRopeTheta = 10000000.0f;

inline float silu_f32(float x)
{
    return x / (1.0f + std::exp(-x));
}

inline float sigmoid_f32(float x)
{
    return 1.0f / (1.0f + std::exp(-x));
}

bool read_text_file(std::string& error, const std::string& path, std::string& content)
{
    std::ifstream file(path, std::ios::binary);
    if (!file)
    {
        error = "failed to open file: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << file.rdbuf();
    content = ss.str();
    return true;
}

bool parse_json_string(const char*& p, const char* end, std::string& out)
{
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n'))
        ++p;
    if (p >= end || *p != '"')
        return false;
    ++p;
    out.clear();
    while (p < end)
    {
        const char c = *p++;
        if (c == '"')
            return true;
        if (c == '\\')
        {
            if (p >= end)
                return false;
            const char esc = *p++;
            switch (esc)
            {
            case '"':
            case '\\':
            case '/':
                out.push_back(esc);
                break;
            case 'b':
                out.push_back('\b');
                break;
            case 'f':
                out.push_back('\f');
                break;
            case 'n':
                out.push_back('\n');
                break;
            case 'r':
                out.push_back('\r');
                break;
            case 't':
                out.push_back('\t');
                break;
            default:
                out.push_back(esc);
                break;
            }
        }
        else
        {
            out.push_back(c);
        }
    }
    return false;
}

bool parse_weight_map_json(std::string& error, const std::string& json_text,
    std::map<std::string, std::string>& weight_map)
{
    const size_t wm_pos = json_text.find("\"weight_map\"");
    if (wm_pos == std::string::npos)
    {
        error = "missing weight_map in model.safetensors.index.json";
        return false;
    }
    const size_t brace_pos = json_text.find('{', wm_pos);
    if (brace_pos == std::string::npos)
    {
        error = "invalid weight_map object in model.safetensors.index.json";
        return false;
    }

    const char* p = json_text.data() + brace_pos + 1;
    const char* end = json_text.data() + json_text.size();

    auto skip_ws = [&]() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n'))
            ++p;
    };

    skip_ws();
    if (p < end && *p == '}')
        return true;

    while (p < end)
    {
        std::string key;
        if (!parse_json_string(p, end, key))
        {
            error = "invalid key in weight_map";
            return false;
        }
        skip_ws();
        if (p >= end || *p != ':')
        {
            error = "expected ':' in weight_map";
            return false;
        }
        ++p;
        std::string val;
        if (!parse_json_string(p, end, val))
        {
            error = "invalid value in weight_map";
            return false;
        }
        weight_map.emplace(std::move(key), std::move(val));
        skip_ws();
        if (p < end && *p == ',')
        {
            ++p;
            continue;
        }
        if (p < end && *p == '}')
            return true;
        error = "unexpected character in weight_map";
        return false;
    }

    error = "unterminated weight_map in model.safetensors.index.json";
    return false;
}

class ShardReader
{
public:
    bool init(std::string& error, const std::string& text_encoder_dir)
    {
        dir_ = text_encoder_dir;
        const std::string index_path = dir_ + "/model.safetensors.index.json";
        std::ifstream index_probe(index_path, std::ios::binary);
        if (index_probe)
        {
            index_probe.close();
            std::string json_text;
            if (!read_text_file(error, index_path, json_text))
                return false;
            return parse_weight_map_json(error, json_text, weight_map_);
        }

        // Single-file fallback
        single_file_ = "model.safetensors";
        return true;
    }

    const SafeTensor* open_tensor(std::string& error, const std::string& name, const std::vector<int>& shape,
        const SafeTensors*& out_reader)
    {
        std::string shard_name = single_file_;
        if (shard_name.empty())
        {
            const auto it = weight_map_.find(name);
            if (it == weight_map_.end())
            {
                error = "tensor not found in weight_map: " + name;
                return nullptr;
            }
            shard_name = it->second;
        }

        if (!active_ || active_shard_ != shard_name)
        {
            active_.reset();
            active_shard_ = shard_name;
            active_.reset(new SafeTensors(error, dir_ + "/" + shard_name));
            if (!error.empty())
            {
                active_.reset();
                active_shard_.clear();
                return nullptr;
            }
        }

        out_reader = active_.get();
        return active_->tensor(error, name, shape);
    }

    bool load_mat(std::string& error, const std::string& name, const std::vector<int>& shape, ncnn::Mat& out)
    {
        const SafeTensors* reader = nullptr;
        const SafeTensor* st = open_tensor(error, name, shape, reader);
        if (!st)
            return false;

        if (shape.size() == 1)
            out.create(shape[0], sizeof(float));
        else if (shape.size() == 2)
            out.create(shape[1], shape[0], sizeof(float));
        else if (shape.size() == 3)
            out.create(shape[2], shape[1], shape[0], sizeof(float));
        else
        {
            error = "unsupported tensor rank for " + name;
            return false;
        }

        if (out.empty())
        {
            error = "failed to allocate tensor " + name;
            return false;
        }

        if (!reader->read(*st, 0, static_cast<size_t>(st->elements), static_cast<float*>(out.data)))
        {
            error = "failed to read tensor " + name;
            return false;
        }
        return true;
    }

    bool load_mat_bf16(std::string& error, const std::string& name, const std::vector<int>& shape, ncnn::Mat& out)
    {
        if (shape.size() != 2)
        {
            error = "load_mat_bf16 requires rank-2 tensor: " + name;
            return false;
        }
        const SafeTensors* reader = nullptr;
        const SafeTensor* st = open_tensor(error, name, shape, reader);
        if (!st)
            return false;

        out.create(shape[1], shape[0], static_cast<size_t>(2u), 1);
        if (out.empty())
        {
            error = "failed to allocate bf16 tensor " + name;
            return false;
        }
        if (st->type == SafeTensor::BF16)
        {
            if (!reader->read_bf16(*st, 0, static_cast<size_t>(st->elements), static_cast<uint16_t*>(out.data)))
            {
                error = "failed to read bf16 tensor " + name;
                return false;
            }
            return true;
        }
        std::vector<float> tmp(static_cast<size_t>(st->elements));
        if (!reader->read(*st, 0, static_cast<size_t>(st->elements), tmp.data()))
        {
            error = "failed to read float tensor for bf16: " + name;
            return false;
        }
        uint16_t* dst = static_cast<uint16_t*>(out.data);
        for (size_t i = 0; i < tmp.size(); ++i)
            dst[i] = ncnn::float32_to_bfloat16(tmp[i]);
        return true;
    }

    void reset()
    {
        active_.reset();
        active_shard_.clear();
    }

private:
    std::string dir_;
    std::string single_file_;
    std::map<std::string, std::string> weight_map_;
    std::string active_shard_;
    std::unique_ptr<SafeTensors> active_;
};

#if NCNN_VULKAN
struct VulkanSession
{
    bool active = false;
    ncnn::VulkanDevice* vkdev = nullptr;
    ncnn::VkAllocator* blob_vkallocator = nullptr;
    ncnn::VkAllocator* staging_vkallocator = nullptr;
    std::unique_ptr<ncnn::PipelineCache> pipeline_cache;
    std::unique_ptr<ncnn::Layer> gemm;
    ncnn::Option vk_opt;
    bool gemm_ready = false;

    ~VulkanSession()
    {
        if (gemm_ready && gemm)
            gemm->destroy_pipeline(vk_opt);
        gemm.reset();
        pipeline_cache.reset();
        if (vkdev)
        {
            if (blob_vkallocator)
                vkdev->reclaim_blob_allocator(blob_vkallocator);
            if (staging_vkallocator)
                vkdev->reclaim_staging_allocator(staging_vkallocator);
        }
        if (active)
            ncnn::destroy_gpu_instance();
    }

    bool try_init(int gpu_index)
    {
        if (ncnn::create_gpu_instance() != 0)
            return false;
        active = true;

        const int gpu_count = ncnn::get_gpu_count();
        if (gpu_count <= 0)
            return false;

        const int idx = (gpu_index >= 0 && gpu_index < gpu_count) ? gpu_index : ncnn::get_default_gpu_index();
        vkdev = ncnn::get_gpu_device(idx);
        if (!vkdev)
            return false;

        blob_vkallocator = vkdev->acquire_blob_allocator();
        staging_vkallocator = vkdev->acquire_staging_allocator();
        if (!blob_vkallocator || !staging_vkallocator)
            return false;

        pipeline_cache = std::make_unique<ncnn::PipelineCache>(vkdev);
        vk_opt.num_threads = 4;
        vk_opt.use_vulkan_compute = true;
        vk_opt.use_fp16_packed = false;
        vk_opt.use_fp16_storage = false;
        vk_opt.use_fp16_arithmetic = false;
        vk_opt.use_bf16_storage = vkdev->info.support_bf16_storage();
        vk_opt.use_bf16_packed = vkdev->info.support_bf16_packed();
        vk_opt.use_cooperative_matrix = vkdev->info.support_VK_KHR_cooperative_matrix();
        vk_opt.use_packing_layout = false;
        vk_opt.use_local_pool_allocator = false;
        vk_opt.pipeline_cache = pipeline_cache.get();
        vk_opt.blob_vkallocator = blob_vkallocator;
        vk_opt.workspace_vkallocator = blob_vkallocator;
        vk_opt.staging_vkallocator = staging_vkallocator;

        gemm.reset(ncnn::create_layer_vulkan(ncnn::LayerType::Gemm));
        if (gemm)
        {
            gemm->vkdev = vkdev;
            ncnn::ParamDict pd;
            pd.set(0, 1.0f);
            pd.set(1, 0.0f);
            pd.set(2, 0);
            pd.set(3, 1);
            pd.set(4, 0);
            pd.set(5, 0);
            pd.set(6, 0);
            pd.set(13, 1);
            if (gemm->load_param(pd) == 0 && gemm->create_pipeline(vk_opt) == 0)
                gemm_ready = true;
            else
                gemm.reset();
        }
        return true;
    }
};
#endif

bool gemm_cpu(std::string& error, const ncnn::Mat& a, const ncnn::Mat& b, const ncnn::Option& opt, ncnn::Mat& c)
{
    std::unique_ptr<ncnn::Layer> gemm(ncnn::create_layer_cpu(ncnn::LayerType::Gemm));
    if (!gemm)
    {
        error = "failed to create CPU Gemm layer";
        return false;
    }

    ncnn::ParamDict pd;
    pd.set(0, 1.0f);
    pd.set(1, 0.0f);
    pd.set(2, 0);
    pd.set(3, 1);
    pd.set(4, 0);
    pd.set(5, 0);
    pd.set(6, 0);
    pd.set(13, 1);

    if (gemm->load_param(pd) != 0 || gemm->create_pipeline(opt) != 0)
    {
        error = "failed to initialize CPU Gemm layer";
        return false;
    }

    std::vector<ncnn::Mat> bottoms = { a, b };
    std::vector<ncnn::Mat> tops(1);
    if (gemm->forward(bottoms, tops, opt) != 0)
    {
        gemm->destroy_pipeline(opt);
        error = "CPU Gemm forward failed";
        return false;
    }

    gemm->destroy_pipeline(opt);
    c = tops[0];
    return true;
}

bool linear_forward_batch(std::string& error, const std::vector<ncnn::Mat>& xs, const ncnn::Mat& weight_bf16,
    const ncnn::Option& cpu_opt,
#if NCNN_VULKAN
    const VulkanSession& vk_session,
#endif
    std::vector<ncnn::Mat>& outs)
{
    outs.resize(xs.size());
#if NCNN_VULKAN
    if (vk_session.vkdev && vk_session.gemm_ready && vk_session.gemm)
    {
        ncnn::VkCompute cmd(vk_session.vkdev);
        ncnn::VkMat w_gpu;
        cmd.record_upload(weight_bf16, w_gpu, vk_session.vk_opt);

        bool ok = true;
        for (size_t b = 0; b < xs.size(); ++b)
        {
            ncnn::VkMat x_gpu;
            cmd.record_upload(xs[b], x_gpu, vk_session.vk_opt);
            std::vector<ncnn::VkMat> bottoms = { x_gpu, w_gpu };
            std::vector<ncnn::VkMat> tops(1);
            if (vk_session.gemm->forward(bottoms, tops, cmd, vk_session.vk_opt) != 0)
            {
                ok = false;
                break;
            }
            cmd.record_download(tops[0], outs[b], vk_session.vk_opt);
        }
        if (ok && cmd.submit_and_wait() == 0)
            return true;
    }
#endif
    ncnn::Mat weight_f32(weight_bf16.w, weight_bf16.h, sizeof(float));
    if (weight_f32.empty())
    {
        error = "failed to allocate CPU fallback weight";
        return false;
    }
    const uint16_t* src = static_cast<const uint16_t*>(weight_bf16.data);
    float* dst = static_cast<float*>(weight_f32.data);
    const size_t total = static_cast<size_t>(weight_bf16.w) * static_cast<size_t>(weight_bf16.h);
    for (size_t i = 0; i < total; ++i)
        dst[i] = ncnn::bfloat16_to_float32(src[i]);

    for (size_t b = 0; b < xs.size(); ++b)
    {
        if (!gemm_cpu(error, xs[b], weight_f32, cpu_opt, outs[b]))
            return false;
    }
    return true;
}

void residual_add(ncnn::Mat& dst, const ncnn::Mat& src)
{
    const int n = dst.w * dst.h;
    float* d = dst;
    const float* s = src;
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++)
        d[i] += s[i];
}

void apply_head_rms_norm(ncnn::Mat& mat, int num_heads, int head_dim, const ncnn::Mat& weight, float eps)
{
    const int seq_len = mat.h;
    const float* w_ptr = weight;
    for (int t = 0; t < seq_len; t++)
    {
        float* row = mat.row(t);
        for (int h = 0; h < num_heads; h++)
        {
            float* head_ptr = row + h * head_dim;
            double sq_sum = 0.0;
            for (int d = 0; d < head_dim; d++)
                sq_sum += static_cast<double>(head_ptr[d]) * static_cast<double>(head_ptr[d]);
            const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq_sum / static_cast<double>(head_dim)) + eps);
            for (int d = 0; d < head_dim; d++)
                head_ptr[d] = head_ptr[d] * inv_rms * (1.0f + w_ptr[d]);
        }
    }
}

void apply_partial_rope(ncnn::Mat& q, ncnn::Mat& k, int num_q_heads, int num_kv_heads, int head_dim, int rotary_dim,
    float theta)
{
    const int seq_len = q.h;
    const int half_rot = rotary_dim / 2;

    std::vector<float> inv_freq(static_cast<size_t>(half_rot));
    for (int d = 0; d < half_rot; d++)
        inv_freq[d] = 1.0f / std::pow(theta, static_cast<float>(2 * d) / static_cast<float>(rotary_dim));

    for (int t = 0; t < seq_len; t++)
    {
        float* q_row = q.row(t);
        float* k_row = k.row(t);
        for (int d = 0; d < half_rot; d++)
        {
            const float angle = static_cast<float>(t) * inv_freq[d];
            const float c = std::cos(angle);
            const float s = std::sin(angle);

            for (int h = 0; h < num_q_heads; h++)
            {
                float* q_h = q_row + h * head_dim;
                const float x0 = q_h[d];
                const float x1 = q_h[d + half_rot];
                q_h[d] = x0 * c - x1 * s;
                q_h[d + half_rot] = x1 * c + x0 * s;
            }
            for (int h = 0; h < num_kv_heads; h++)
            {
                float* k_h = k_row + h * head_dim;
                const float x0 = k_h[d];
                const float x1 = k_h[d + half_rot];
                k_h[d] = x0 * c - x1 * s;
                k_h[d + half_rot] = x1 * c + x0 * s;
            }
        }
    }
}

bool gqa_causal_sdpa_gated(std::string& error, const ncnn::Mat& q, const ncnn::Mat& k, const ncnn::Mat& v,
    const ncnn::Mat& gate, int num_q_heads, int num_kv_heads, int head_dim, ncnn::Mat& output)
{
    const int seq_len = q.h;
    const int q_dim = num_q_heads * head_dim;
    output.create(q_dim, seq_len, sizeof(float));
    if (output.empty())
    {
        error = "failed to allocate full_attention output";
        return false;
    }

    const int group_size = num_q_heads / num_kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    #pragma omp parallel for schedule(static)
    for (int qh = 0; qh < num_q_heads; qh++)
    {
        const int kvh = qh / group_size;
        std::vector<float> scores(static_cast<size_t>(seq_len));

        for (int tq = 0; tq < seq_len; tq++)
        {
            const float* q_vec = q.row(tq) + qh * head_dim;
            float max_score = -std::numeric_limits<float>::infinity();

            for (int tk = 0; tk <= tq; tk++)
            {
                const float* k_vec = k.row(tk) + kvh * head_dim;
                double dot = 0.0;
                for (int d = 0; d < head_dim; d++)
                    dot += static_cast<double>(q_vec[d]) * static_cast<double>(k_vec[d]);
                const float s = static_cast<float>(dot) * scale;
                scores[tk] = s;
                if (s > max_score)
                    max_score = s;
            }

            double sum_exp = 0.0;
            for (int tk = 0; tk <= tq; tk++)
            {
                scores[tk] = std::exp(scores[tk] - max_score);
                sum_exp += static_cast<double>(scores[tk]);
            }

            const float inv_sum = 1.0f / static_cast<float>(sum_exp);
            float* out_vec = output.row(tq) + qh * head_dim;
            const float* gate_vec = gate.row(tq) + qh * head_dim;
            std::fill(out_vec, out_vec + head_dim, 0.0f);

            for (int tk = 0; tk <= tq; tk++)
            {
                const float prob = scores[tk] * inv_sum;
                const float* v_vec = v.row(tk) + kvh * head_dim;
                for (int d = 0; d < head_dim; d++)
                    out_vec[d] += prob * v_vec[d];
            }

            for (int d = 0; d < head_dim; d++)
                out_vec[d] *= sigmoid_f32(gate_vec[d]);
        }
    }

    return true;
}
}

bool TextEncoder::encode(std::string& error, const RuntimeConfig& config, const std::vector<int32_t>& token_ids,
    ncnn::Mat& embeddings)
{
    std::vector<ncnn::Mat> batch_out;
    if (!encode_batch(error, config, { token_ids }, batch_out) || batch_out.empty())
        return false;
    embeddings = std::move(batch_out[0]);
    return true;
}

bool TextEncoder::encode_batch(std::string& error, const RuntimeConfig& config,
    const std::vector<std::vector<int32_t>>& token_id_batches, std::vector<ncnn::Mat>& embeddings_out)
{
    if (token_id_batches.empty())
    {
        error = "token_id_batches must not be empty";
        return false;
    }

    const size_t batch_size = token_id_batches.size();
    for (size_t b = 0; b < batch_size; ++b)
    {
        const auto& ids = token_id_batches[b];
        if (ids.empty() || static_cast<int>(ids.size()) > kTextEncoderMaxTokens)
        {
            error = "token_ids length must be in [1, 4000]";
            return false;
        }
        for (size_t t = 0; t < ids.size(); ++t)
        {
            if (ids[t] < 0 || ids[t] >= kVocabSize)
            {
                error = "token_id out of range [0, 248320)";
                return false;
            }
        }
    }

    ShardReader reader;
    if (!reader.init(error, config.model + "/text_encoder"))
        return false;

    std::vector<ncnn::Mat> hiddens(batch_size);
    {
        const SafeTensors* st_reader = nullptr;
        const SafeTensor* embed_st = reader.open_tensor(error, "language_model.embed_tokens.weight",
            { kVocabSize, kHiddenSize }, st_reader);
        if (!embed_st)
            return false;

        for (size_t b = 0; b < batch_size; ++b)
        {
            const auto& ids = token_id_batches[b];
            const int seq_len = static_cast<int>(ids.size());
            hiddens[b].create(kHiddenSize, seq_len, sizeof(float));
            if (hiddens[b].empty())
            {
                error = "failed to allocate text encoder hidden states";
                return false;
            }
            for (int t = 0; t < seq_len; ++t)
            {
                const uint64_t row_offset = static_cast<uint64_t>(ids[t]) * static_cast<uint64_t>(kHiddenSize);
                if (!st_reader->read(*embed_st, row_offset, kHiddenSize, hiddens[b].row(t)))
                {
                    error = "failed to read embed_tokens row";
                    return false;
                }
            }
        }
    }

    ncnn::Option cpu_opt;
    cpu_opt.num_threads = 4;
    cpu_opt.use_vulkan_compute = false;

#if NCNN_VULKAN
    VulkanSession vk_session;
    vk_session.try_init(config.gpu);
    auto run_linear_batch = [&](const std::vector<ncnn::Mat>& xs, const ncnn::Mat& w_bf16,
                                std::vector<ncnn::Mat>& ys) {
        return linear_forward_batch(error, xs, w_bf16, cpu_opt, vk_session, ys);
    };
#else
    auto run_linear_batch = [&](const std::vector<ncnn::Mat>& xs, const ncnn::Mat& w_bf16,
                                std::vector<ncnn::Mat>& ys) {
        return linear_forward_batch(error, xs, w_bf16, cpu_opt, ys);
    };
#endif

    const int qk_dim = kDeltaNetQkHeads * kDeltaNetHeadDim;
    const int v_dim = kDeltaNetVHeads * kDeltaNetHeadDim;
    const int qkv_dim = 2 * qk_dim + v_dim;
    const int full_q_dim = kFullAttnQHeads * kFullAttnHeadDim;
    const int full_kv_dim = kFullAttnKvHeads * kFullAttnHeadDim;

    for (int layer = 0; layer < kTextEncoderLayers; layer++)
    {
        const std::string prefix = "language_model.layers." + std::to_string(layer);

        // Input RMSNorm
        std::vector<ncnn::Mat> norm_xs(batch_size);
        {
            ncnn::Mat in_ln_w;
            if (!reader.load_mat(error, prefix + ".input_layernorm.weight", { kHiddenSize }, in_ln_w))
                return false;
            for (size_t b = 0; b < batch_size; ++b)
            {
                if (!rms_norm_forward(error, hiddens[b], in_ln_w, kRmsNormEps, true, norm_xs[b]))
                    return false;
            }
        }

        if ((layer % 4) != 3)
        {
            // Linear Attention: Gated DeltaNet with 1-ahead async weight prefetch
            struct PrefetchMat
            {
                std::thread worker;
                std::string err;
                ncnn::Mat mat;
                bool ok = false;
                bool active = false;

                void start(ShardReader& r, const std::string& name, std::vector<int32_t> shape)
                {
                    join();
                    active = true;
                    ok = false;
                    err.clear();
                    worker = std::thread([this, &r, name, shape]() {
                        ok = r.load_mat_bf16(err, name, shape, mat);
                    });
                }

                bool finish(std::string& out_err, ncnn::Mat& out_mat)
                {
                    if (!active)
                        return false;
                    if (worker.joinable())
                        worker.join();
                    active = false;
                    if (!ok)
                    {
                        out_err = err;
                        return false;
                    }
                    out_mat = std::move(mat);
                    return true;
                }

                void join()
                {
                    if (worker.joinable())
                        worker.join();
                    active = false;
                }

                ~PrefetchMat() { join(); }
            };

            std::vector<ncnn::Mat> qkvs, zs, as, bs;
            PrefetchMat pf;
            ncnn::Mat w_qkv, w_z, w_a, w_b;
            if (!reader.load_mat_bf16(error, prefix + ".linear_attn.in_proj_qkv.weight",
                    { qkv_dim, kHiddenSize }, w_qkv))
                return false;
            pf.start(reader, prefix + ".linear_attn.in_proj_z.weight", { v_dim, kHiddenSize });
            if (!run_linear_batch(norm_xs, w_qkv, qkvs))
                return false;
            w_qkv.release();

            if (!pf.finish(error, w_z))
                return false;
            pf.start(reader, prefix + ".linear_attn.in_proj_a.weight", { kDeltaNetVHeads, kHiddenSize });
            if (!run_linear_batch(norm_xs, w_z, zs))
                return false;
            w_z.release();

            if (!pf.finish(error, w_a))
                return false;
            pf.start(reader, prefix + ".linear_attn.in_proj_b.weight", { kDeltaNetVHeads, kHiddenSize });
            if (!run_linear_batch(norm_xs, w_a, as))
                return false;
            w_a.release();

            if (!pf.finish(error, w_b))
                return false;
            if (!run_linear_batch(norm_xs, w_b, bs))
                return false;
            w_b.release();
            norm_xs.clear();

            std::vector<ncnn::Mat> gdn_outs(batch_size);
            {
                const SafeTensors* st_reader = nullptr;
                const SafeTensor* conv_st = reader.open_tensor(error, prefix + ".linear_attn.conv1d.weight",
                    { qkv_dim, 1, 4 }, st_reader);
                if (!conv_st)
                    return false;
                ncnn::Mat conv_w(4, qkv_dim, sizeof(float));
                if (conv_w.empty()
                    || !st_reader->read(*conv_st, 0, static_cast<size_t>(conv_st->elements),
                        static_cast<float*>(conv_w.data)))
                {
                    error = "failed to read conv1d.weight";
                    return false;
                }

                ncnn::Mat a_log;
                ncnn::Mat dt_bias;
                ncnn::Mat norm_w;
                if (!reader.load_mat(error, prefix + ".linear_attn.A_log", { kDeltaNetVHeads }, a_log)
                    || !reader.load_mat(error, prefix + ".linear_attn.dt_bias", { kDeltaNetVHeads }, dt_bias)
                    || !reader.load_mat(error, prefix + ".linear_attn.norm.weight", { kDeltaNetHeadDim }, norm_w))
                {
                    return false;
                }

                pf.start(reader, prefix + ".linear_attn.out_proj.weight", { kHiddenSize, v_dim });
                for (size_t b = 0; b < batch_size; ++b)
                {
                    if (!gated_deltanet_forward(error, qkvs[b], zs[b], as[b], bs[b], conv_w, a_log, dt_bias, norm_w,
                            kDeltaNetQkHeads, kDeltaNetVHeads, kDeltaNetHeadDim, 4, kRmsNormEps, gdn_outs[b]))
                        return false;
                }
            }

            std::vector<ncnn::Mat> proj_outs;
            {
                ncnn::Mat w_out;
                if (!pf.finish(error, w_out))
                    return false;
                if (!run_linear_batch(gdn_outs, w_out, proj_outs))
                    return false;
            }
            for (size_t b = 0; b < batch_size; ++b)
                residual_add(hiddens[b], proj_outs[b]);
        }
        else
        {
            // Full Attention: Gated GQA with partial RoPE + QK norm + 1-ahead async weight prefetch
            struct PrefetchMat
            {
                std::thread worker;
                std::string err;
                ncnn::Mat mat;
                bool ok = false;
                bool active = false;

                void start(ShardReader& r, const std::string& name, std::vector<int32_t> shape)
                {
                    join();
                    active = true;
                    ok = false;
                    err.clear();
                    worker = std::thread([this, &r, name, shape]() {
                        ok = r.load_mat_bf16(err, name, shape, mat);
                    });
                }

                bool finish(std::string& out_err, ncnn::Mat& out_mat)
                {
                    if (!active)
                        return false;
                    if (worker.joinable())
                        worker.join();
                    active = false;
                    if (!ok)
                    {
                        out_err = err;
                        return false;
                    }
                    out_mat = std::move(mat);
                    return true;
                }

                void join()
                {
                    if (worker.joinable())
                        worker.join();
                    active = false;
                }

                ~PrefetchMat() { join(); }
            };

            std::vector<ncnn::Mat> qgs, ks, vs;
            PrefetchMat pf;
            ncnn::Mat w_q, w_k, w_v;
            if (!reader.load_mat_bf16(error, prefix + ".self_attn.q_proj.weight",
                    { 2 * full_q_dim, kHiddenSize }, w_q))
                return false;
            pf.start(reader, prefix + ".self_attn.k_proj.weight", { full_kv_dim, kHiddenSize });
            if (!run_linear_batch(norm_xs, w_q, qgs))
                return false;
            w_q.release();

            if (!pf.finish(error, w_k))
                return false;
            pf.start(reader, prefix + ".self_attn.v_proj.weight", { full_kv_dim, kHiddenSize });
            if (!run_linear_batch(norm_xs, w_k, ks))
                return false;
            w_k.release();

            if (!pf.finish(error, w_v))
                return false;
            if (!run_linear_batch(norm_xs, w_v, vs))
                return false;
            w_v.release();
            norm_xs.clear();

            ncnn::Mat q_norm_w;
            ncnn::Mat k_norm_w;
            if (!reader.load_mat(error, prefix + ".self_attn.q_norm.weight", { kFullAttnHeadDim }, q_norm_w)
                || !reader.load_mat(error, prefix + ".self_attn.k_norm.weight", { kFullAttnHeadDim }, k_norm_w))
            {
                return false;
            }

            pf.start(reader, prefix + ".self_attn.o_proj.weight", { kHiddenSize, full_q_dim });
            std::vector<ncnn::Mat> attn_outs(batch_size);
            for (size_t b = 0; b < batch_size; ++b)
            {
                const int seq_len = qgs[b].h;
                ncnn::Mat q(full_q_dim, seq_len, sizeof(float));
                ncnn::Mat gate(full_q_dim, seq_len, sizeof(float));
                if (q.empty() || gate.empty())
                {
                    error = "failed to allocate q and gate";
                    return false;
                }
                for (int t = 0; t < seq_len; t++)
                {
                    const float* src = qgs[b].row(t);
                    float* q_dst = q.row(t);
                    float* g_dst = gate.row(t);
                    for (int h = 0; h < kFullAttnQHeads; h++)
                    {
                        const float* head_src = src + h * (2 * kFullAttnHeadDim);
                        std::copy(head_src, head_src + kFullAttnHeadDim, q_dst + h * kFullAttnHeadDim);
                        std::copy(head_src + kFullAttnHeadDim, head_src + 2 * kFullAttnHeadDim,
                            g_dst + h * kFullAttnHeadDim);
                    }
                }
                qgs[b].release();

                apply_head_rms_norm(q, kFullAttnQHeads, kFullAttnHeadDim, q_norm_w, kRmsNormEps);
                apply_head_rms_norm(ks[b], kFullAttnKvHeads, kFullAttnHeadDim, k_norm_w, kRmsNormEps);
                apply_partial_rope(q, ks[b], kFullAttnQHeads, kFullAttnKvHeads, kFullAttnHeadDim, kFullAttnRotaryDim,
                    kRopeTheta);

                if (!gqa_causal_sdpa_gated(error, q, ks[b], vs[b], gate, kFullAttnQHeads, kFullAttnKvHeads,
                        kFullAttnHeadDim, attn_outs[b]))
                    return false;
            }

            std::vector<ncnn::Mat> proj_outs;
            {
                ncnn::Mat w_o;
                if (!pf.finish(error, w_o))
                    return false;
                if (!run_linear_batch(attn_outs, w_o, proj_outs))
                    return false;
            }
            for (size_t b = 0; b < batch_size; ++b)
                residual_add(hiddens[b], proj_outs[b]);
        }

        // Post-attention RMSNorm + SwiGLU MLP with 1-ahead async weight prefetch
        std::vector<ncnn::Mat> mlp_ins(batch_size);
        {
            ncnn::Mat post_ln_w;
            if (!reader.load_mat(error, prefix + ".post_attention_layernorm.weight", { kHiddenSize }, post_ln_w))
                return false;
            for (size_t b = 0; b < batch_size; ++b)
            {
                if (!rms_norm_forward(error, hiddens[b], post_ln_w, kRmsNormEps, true, mlp_ins[b]))
                    return false;
            }
        }

        std::vector<ncnn::Mat> mlp_gates, mlp_ups;
        {
            ncnn::Mat w_gate, w_up;
            std::thread up_thr;
            std::string up_err;
            bool up_ok = false;

            if (!reader.load_mat_bf16(error, prefix + ".mlp.gate_proj.weight",
                    { kIntermediateSize, kHiddenSize }, w_gate))
                return false;
            up_thr = std::thread([&]() {
                up_ok = reader.load_mat_bf16(up_err, prefix + ".mlp.up_proj.weight",
                    { kIntermediateSize, kHiddenSize }, w_up);
            });
            const bool gate_ok = run_linear_batch(mlp_ins, w_gate, mlp_gates);
            up_thr.join();
            w_gate.release();
            if (!gate_ok)
                return false;
            if (!up_ok)
            {
                error = up_err;
                return false;
            }
            if (!run_linear_batch(mlp_ins, w_up, mlp_ups))
                return false;
        }
        mlp_ins.clear();

        ncnn::Mat w_down;
        std::thread down_thr;
        std::string down_err;
        bool down_ok = false;
        down_thr = std::thread([&]() {
            down_ok = reader.load_mat_bf16(down_err, prefix + ".mlp.down_proj.weight",
                { kHiddenSize, kIntermediateSize }, w_down);
        });
        for (size_t b = 0; b < batch_size; ++b)
        {
            const int mlp_elems = mlp_gates[b].w * mlp_gates[b].h;
            float* g_ptr = mlp_gates[b];
            const float* u_ptr = mlp_ups[b];
#pragma omp parallel for schedule(static)
            for (int idx = 0; idx < mlp_elems; idx++)
                g_ptr[idx] = silu_f32(g_ptr[idx]) * u_ptr[idx];
            mlp_ups[b].release();
        }
        down_thr.join();
        if (!down_ok)
        {
            error = down_err;
            return false;
        }

        std::vector<ncnn::Mat> mlp_downs;
        if (!run_linear_batch(mlp_gates, w_down, mlp_downs))
            return false;
        for (size_t b = 0; b < batch_size; ++b)
            residual_add(hiddens[b], mlp_downs[b]);
    }

    // Final RMSNorm
    ncnn::Mat final_norm_w;
    if (!reader.load_mat(error, "language_model.norm.weight", { kHiddenSize }, final_norm_w))
        return false;

    reader.reset();

    embeddings_out.resize(batch_size);
    for (size_t b = 0; b < batch_size; ++b)
    {
        if (!rms_norm_forward(error, hiddens[b], final_norm_w, kRmsNormEps, true, embeddings_out[b]))
            return false;
    }
    return true;
}
}
