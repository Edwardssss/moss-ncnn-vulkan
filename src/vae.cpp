// SPDX-License-Identifier: Apache-2.0
#include "vae.h"

#include "runtime.h"
#include "safetensors.h"
#include "vae_tiles.h"

#include <datareader.h>
#include <gpu.h>
#include <mat.h>
#include <net.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace moss
{
namespace
{
class MemoryDataReader : public ncnn::DataReader
{
public:
    MemoryDataReader(const uint8_t* data, size_t size)
        : data_(data), size_(size)
    {
    }

    size_t read(void* buf, size_t size) const override
    {
        if (pos_ >= size_)
            return 0;
        const size_t avail = std::min(size, size_ - pos_);
        std::memcpy(buf, data_ + pos_, avail);
        pos_ += avail;
        return avail;
    }

private:
    const uint8_t* data_;
    size_t size_;
    mutable size_t pos_ = 0;
};

struct DecoderBuilder
{
    const SafeTensors& st;
    std::string& error;
    std::ostringstream layers;
    std::set<std::string> blobs;
    std::vector<uint8_t> weights;
    int layer_count = 0;
    int next_id = 0;

    std::string unique_name(const char* prefix)
    {
        return std::string(prefix) + "_" + std::to_string(next_id++);
    }

    void register_blob(const std::string& name)
    {
        blobs.insert(name);
    }

    void append_u32(uint32_t v)
    {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
        weights.insert(weights.end(), p, p + sizeof(v));
    }

    bool append_floats(const std::string& name, const std::vector<int>& shape)
    {
        const SafeTensor* t = st.tensor(error, name, shape);
        if (!t)
            return false;

        const size_t old_size = weights.size();
        const size_t byte_count = static_cast<size_t>(t->elements) * sizeof(float);
        weights.resize(old_size + byte_count);
        if (!st.read(*t, 0, static_cast<size_t>(t->elements),
                reinterpret_cast<float*>(weights.data() + old_size)))
        {
            error = "failed to read tensor: " + name;
            return false;
        }
        return true;
    }

    void add_input(const std::string& out)
    {
        register_blob(out);
        layers << "Input " << unique_name("input") << " 0 1 " << out << "\n";
        layer_count++;
    }

    void add_split(const std::string& in, const std::vector<std::string>& outs)
    {
        for (const auto& o : outs)
            register_blob(o);
        layers << "Split " << unique_name("split") << " 1 " << outs.size() << " " << in;
        for (const auto& o : outs)
            layers << " " << o;
        layers << "\n";
        layer_count++;
    }

    bool add_conv(const std::string& in, const std::string& out, int out_ch, int in_ch, int k, int pad,
        const std::string& prefix, bool linear_2d = false)
    {
        register_blob(out);
        const int weight_size = out_ch * in_ch * k * k;
        layers << "Convolution " << unique_name("conv") << " 1 1 " << in << " " << out
               << " 0=" << out_ch << " 1=" << k << " 2=1 3=1 4=" << pad << " 5=1 6=" << weight_size << "\n";
        layer_count++;

        append_u32(0u);
        const std::vector<int> w_shape = linear_2d ? std::vector<int>{out_ch, in_ch}
                                                   : std::vector<int>{out_ch, in_ch, k, k};
        if (!append_floats(prefix + ".weight", w_shape))
            return false;
        return append_floats(prefix + ".bias", {out_ch});
    }

    bool add_groupnorm(const std::string& in, const std::string& out, int ch, const std::string& prefix)
    {
        register_blob(out);
        layers << "GroupNorm " << unique_name("gn") << " 1 1 " << in << " " << out
               << " 0=32 1=" << ch << " 2=1e-6 3=1\n";
        layer_count++;

        if (!append_floats(prefix + ".weight", {ch}))
            return false;
        return append_floats(prefix + ".bias", {ch});
    }

    void add_swish(const std::string& in, const std::string& out)
    {
        register_blob(out);
        layers << "Swish " << unique_name("swish") << " 1 1 " << in << " " << out << "\n";
        layer_count++;
    }

    void add_binary_add(const std::string& in0, const std::string& in1, const std::string& out)
    {
        register_blob(out);
        layers << "BinaryOp " << unique_name("add") << " 2 1 " << in0 << " " << in1 << " " << out << " 0=0\n";
        layer_count++;
    }

    void add_interp_2x(const std::string& in, const std::string& out)
    {
        register_blob(out);
        layers << "Interp " << unique_name("interp") << " 1 1 " << in << " " << out << " 0=1 1=2.0 2=2.0\n";
        layer_count++;
    }

    void add_reshape_2d(const std::string& in, const std::string& out, int w, int h)
    {
        register_blob(out);
        layers << "Reshape " << unique_name("reshape") << " 1 1 " << in << " " << out
               << " 0=" << w << " 1=" << h << "\n";
        layer_count++;
    }

    void add_reshape_3d(const std::string& in, const std::string& out, int w, int h, int c)
    {
        register_blob(out);
        layers << "Reshape " << unique_name("reshape") << " 1 1 " << in << " " << out
               << " 0=" << w << " 1=" << h << " 2=" << c << "\n";
        layer_count++;
    }

    void add_reshape_ref(const std::string& in, const std::string& ref, const std::string& out, int c)
    {
        register_blob(out);
        layers << "Reshape " << unique_name("reshape") << " 2 1 " << in << " " << ref << " " << out
               << " 6=\"1w,1h," << c << "\"\n";
        layer_count++;
    }

    void add_permute_2d(const std::string& in, const std::string& out)
    {
        register_blob(out);
        layers << "Permute " << unique_name("permute") << " 1 1 " << in << " " << out << " 0=1\n";
        layer_count++;
    }

    void add_sdpa(const std::string& q, const std::string& k, const std::string& v, const std::string& out)
    {
        register_blob(out);
        layers << "SDPA " << unique_name("sdpa") << " 3 1 " << q << " " << k << " " << v << " " << out
               << " 5=0 6=0.0 7=0\n";
        layer_count++;
    }

    bool add_resnet(const std::string& in, const std::string& out, int in_ch, int out_ch, const std::string& prefix)
    {
        const std::string res_in = unique_name("res_in");
        const std::string main_in = unique_name("main_in");
        add_split(in, {res_in, main_in});

        const std::string gn1 = unique_name("gn1");
        const std::string act1 = unique_name("act1");
        const std::string c1 = unique_name("c1");
        const std::string gn2 = unique_name("gn2");
        const std::string act2 = unique_name("act2");
        const std::string c2 = unique_name("c2");

        if (!add_groupnorm(main_in, gn1, in_ch, prefix + ".norm1"))
            return false;
        add_swish(gn1, act1);
        if (!add_conv(act1, c1, out_ch, in_ch, 3, 1, prefix + ".conv1"))
            return false;
        if (!add_groupnorm(c1, gn2, out_ch, prefix + ".norm2"))
            return false;
        add_swish(gn2, act2);
        if (!add_conv(act2, c2, out_ch, out_ch, 3, 1, prefix + ".conv2"))
            return false;

        std::string skip = res_in;
        if (in_ch != out_ch)
        {
            skip = unique_name("skip");
            if (!add_conv(res_in, skip, out_ch, in_ch, 1, 0, prefix + ".conv_shortcut"))
                return false;
        }
        add_binary_add(skip, c2, out);
        return true;
    }

    bool add_attention(const std::string& in, const std::string& out, int ch, const std::string& prefix)
    {
        const std::string res_in = unique_name("attn_res");
        const std::string main_in = unique_name("attn_in");
        add_split(in, {res_in, main_in});

        const std::string gn = unique_name("attn_gn");
        if (!add_groupnorm(main_in, gn, ch, prefix + ".group_norm"))
            return false;

        const std::string gn_q = unique_name("gn_q");
        const std::string gn_k = unique_name("gn_k");
        const std::string gn_v = unique_name("gn_v");
        const std::string gn_ref = unique_name("gn_ref");
        add_split(gn, {gn_q, gn_k, gn_v, gn_ref});

        auto project_qkv = [&](const std::string& src, const std::string& suffix, std::string& seq_out) -> bool {
            const std::string sp = unique_name("sp");
            const std::string d2 = unique_name("d2");
            const std::string d2t = unique_name("d2t");
            seq_out = unique_name("seq");
            if (!add_conv(src, sp, ch, ch, 1, 0, prefix + suffix, true))
                return false;
            add_reshape_2d(sp, d2, -1, ch);
            add_permute_2d(d2, d2t);
            add_reshape_3d(d2t, seq_out, ch, -1, 1);
            return true;
        };

        std::string q_seq;
        std::string k_seq;
        std::string v_seq;
        if (!project_qkv(gn_q, ".to_q", q_seq))
            return false;
        if (!project_qkv(gn_k, ".to_k", k_seq))
            return false;
        if (!project_qkv(gn_v, ".to_v", v_seq))
            return false;

        const std::string sdpa_out = unique_name("sdpa_out");
        add_sdpa(q_seq, k_seq, v_seq, sdpa_out);

        const std::string out_2dt = unique_name("out_2dt");
        const std::string out_2d = unique_name("out_2d");
        const std::string out_sp = unique_name("out_sp");
        const std::string proj = unique_name("proj");

        add_reshape_2d(sdpa_out, out_2dt, ch, -1);
        add_permute_2d(out_2dt, out_2d);
        add_reshape_ref(out_2d, gn_ref, out_sp, ch);
        if (!add_conv(out_sp, proj, ch, ch, 1, 0, prefix + ".to_out.0", true))
            return false;

        add_binary_add(res_in, proj, out);
        return true;
    }

    std::string build_param() const
    {
        std::ostringstream header;
        header << "7767517\n" << layer_count << " " << blobs.size() << "\n";
        return header.str() + layers.str();
    }
};

bool build_flux2_decoder(std::string& error, const SafeTensors& st, const ncnn::VulkanDevice* vkdev,
    ncnn::Net& net)
{
    DecoderBuilder b{st, error};
    b.add_input("in0");

    std::string cur = "post_quant";
    if (!b.add_conv("in0", cur, 32, 32, 1, 0, "post_quant_conv"))
        return false;

    std::string next = "conv_in";
    if (!b.add_conv(cur, next, 384, 32, 3, 1, "decoder.conv_in"))
        return false;
    cur = next;

    // Mid block
    next = b.unique_name("mid_r0");
    if (!b.add_resnet(cur, next, 384, 384, "decoder.mid_block.resnets.0"))
        return false;
    cur = next;

    next = b.unique_name("mid_attn");
    if (!b.add_attention(cur, next, 384, "decoder.mid_block.attentions.0"))
        return false;
    cur = next;

    next = b.unique_name("mid_r1");
    if (!b.add_resnet(cur, next, 384, 384, "decoder.mid_block.resnets.1"))
        return false;
    cur = next;

    // Up blocks (decoder_block_out_channels in decoder order: 384, 384, 192, 96)
    const int up_channels[4] = {384, 384, 192, 96};
    int in_ch = 384;
    for (int block = 0; block < 4; block++)
    {
        const int out_ch = up_channels[block];
        const std::string block_prefix = "decoder.up_blocks." + std::to_string(block);
        for (int r = 0; r < 3; r++)
        {
            next = b.unique_name("up_r");
            if (!b.add_resnet(cur, next, in_ch, out_ch, block_prefix + ".resnets." + std::to_string(r)))
                return false;
            cur = next;
            in_ch = out_ch;
        }
        if (block < 3)
        {
            const std::string up = b.unique_name("up_nn");
            b.add_interp_2x(cur, up);
            next = b.unique_name("up_conv");
            if (!b.add_conv(up, next, out_ch, out_ch, 3, 1, block_prefix + ".upsamplers.0.conv"))
                return false;
            cur = next;
        }
    }

    const std::string norm_out = b.unique_name("norm_out");
    const std::string act_out = b.unique_name("act_out");
    if (!b.add_groupnorm(cur, norm_out, 96, "decoder.conv_norm_out"))
        return false;
    b.add_swish(norm_out, act_out);
    if (!b.add_conv(act_out, "out0", 3, 96, 3, 1, "decoder.conv_out"))
        return false;

    net.opt.use_vulkan_compute = (vkdev != nullptr);
#if NCNN_VULKAN
    if (vkdev)
        net.set_vulkan_device(vkdev);
#endif
    net.opt.use_fp16_packed = false;
    net.opt.use_fp16_storage = false;
    net.opt.use_fp16_arithmetic = false;

    const std::string param_text = b.build_param();
    if (net.load_param_mem(param_text.c_str()) != 0)
    {
        error = "failed to load FLUX.2 VAE param graph";
        return false;
    }

    MemoryDataReader dr(b.weights.data(), b.weights.size());
    if (net.load_model(dr) != 0)
    {
        error = "failed to load FLUX.2 VAE model weights";
        return false;
    }
    return true;
}

bool prepare_tile_input(std::string& error, const ncnn::Mat& latents, const TileRect& rect,
    const std::vector<float>& bn_mean, const std::vector<float>& bn_var, ncnn::Mat& tile_in)
{
    const int tw = rect.x1 - rect.x0;
    const int th = rect.y1 - rect.y0;
    tile_in.create(tw * 2, th * 2, 32, static_cast<size_t>(4u));
    if (tile_in.empty())
    {
        error = "cannot allocate VAE tile input";
        return false;
    }

    constexpr float kBnEps = 1e-4f;
    for (int c_out = 0; c_out < 32; c_out++)
    {
        ncnn::Mat dst_ch = tile_in.channel(c_out);
        for (int py = 0; py < 2; py++)
        {
            for (int px = 0; px < 2; px++)
            {
                const int c_in = c_out * 4 + py * 2 + px;
                const float std_val = std::sqrt(bn_var[static_cast<size_t>(c_in)] + kBnEps);
                const float mean_val = bn_mean[static_cast<size_t>(c_in)];
                const ncnn::Mat src_ch = latents.channel(c_in);
                for (int y = 0; y < th; y++)
                {
                    const float* src_row = src_ch.row(rect.y0 + y) + rect.x0;
                    float* dst_row = dst_ch.row(y * 2 + py);
                    for (int x = 0; x < tw; x++)
                        dst_row[x * 2 + px] = src_row[x] * std_val + mean_val;
                }
            }
        }
    }
    return true;
}
}

bool decode_image(std::string& error, const RuntimeConfig& config, const ncnn::Mat& latents, ncnn::Mat& rgb_image)
{
    if (latents.empty() || latents.dims != 3 || latents.c != 128 || latents.w <= 0 || latents.h <= 0)
    {
        error = "invalid latent tensor shape for FLUX.2 VAE decoder";
        return false;
    }

    const std::string model_path = config.model + "/vae/diffusion_pytorch_model.safetensors";
    SafeTensors st(error, model_path);
    if (!error.empty())
        return false;

    std::vector<float> bn_mean(128);
    std::vector<float> bn_var(128);
    {
        const SafeTensor* t_mean = st.tensor(error, "bn.running_mean", {128});
        if (!t_mean || !st.read(*t_mean, 0, 128, bn_mean.data()))
        {
            if (error.empty())
                error = "failed to read bn.running_mean";
            return false;
        }
        const SafeTensor* t_var = st.tensor(error, "bn.running_var", {128});
        if (!t_var || !st.read(*t_var, 0, 128, bn_var.data()))
        {
            if (error.empty())
                error = "failed to read bn.running_var";
            return false;
        }
    }

    const ncnn::VulkanDevice* vkdev = nullptr;
#if NCNN_VULKAN
    if (config.gpu >= -1)
    {
        if (ncnn::get_gpu_count() == 0)
            ncnn::create_gpu_instance();
        const int gpu_count = ncnn::get_gpu_count();
        if (gpu_count > 0)
        {
            const int gpu_index = (config.gpu >= 0 && config.gpu < gpu_count)
                ? config.gpu
                : ncnn::get_default_gpu_index();
            vkdev = ncnn::get_gpu_device(gpu_index);
        }
    }
#endif

    ncnn::Net net;
    if (!build_flux2_decoder(error, st, vkdev, net))
        return false;

    constexpr int kTileOverlap = 8;
    constexpr int kScale = 16;
    int tile_latents = 32;
    {
        std::string mem_err;
        const MemorySnapshot mem = query_memory(mem_err, vkdev);
        if (vkdev != nullptr && mem.vram_available >= 3500ULL * 1024ULL * 1024ULL)
            tile_latents = 48;
    }

    const std::vector<TileRect> tiles = plan_vae_tiles(latents.w, latents.h, tile_latents, kTileOverlap);
    if (tiles.empty())
    {
        error = "failed to plan VAE tiles";
        return false;
    }
    std::fprintf(stdout, "VAE tile plan: tile=%d overlap=%d (%zu tiles)\n", tile_latents, kTileOverlap, tiles.size());
    std::fflush(stdout);

    if (tiles.size() == 1)
    {
        ncnn::Mat tile_in;
        if (!prepare_tile_input(error, latents, tiles[0], bn_mean, bn_var, tile_in))
            return false;

        ncnn::Mat tile_out;
        ncnn::Extractor ex = net.create_extractor();
        if (ex.input("in0", tile_in) != 0 || ex.extract("out0", tile_out) != 0)
        {
            error = "FLUX.2 VAE forward pass failed";
            return false;
        }
        if (tile_out.empty() || tile_out.dims != 3 || tile_out.c != 3)
        {
            error = "unexpected FLUX.2 VAE output shape";
            return false;
        }

        rgb_image.create(tile_out.w, tile_out.h, 3, static_cast<size_t>(4u));
        if (rgb_image.empty())
        {
            error = "cannot allocate decoded RGB image";
            return false;
        }
        for (int c = 0; c < 3; c++)
        {
            for (int y = 0; y < tile_out.h; y++)
            {
                const float* src = tile_out.channel(c).row(y);
                float* dst = rgb_image.channel(c).row(y);
                for (int x = 0; x < tile_out.w; x++)
                {
                    if (!std::isfinite(src[x]))
                    {
                        error = "non-finite FLUX.2 VAE output";
                        return false;
                    }
                    const float v = src[x] * 0.5f + 0.5f;
                    dst[x] = std::max(0.0f, std::min(1.0f, v));
                }
            }
        }
        return true;
    }

    const int out_w = latents.w * kScale;
    const int out_h = latents.h * kScale;
    ncnn::Mat accum(out_w, out_h, 3, static_cast<size_t>(4u));
    ncnn::Mat weight_accum(out_w, out_h, 1, static_cast<size_t>(4u));
    if (accum.empty() || weight_accum.empty())
    {
        error = "cannot allocate VAE tile accumulators";
        return false;
    }
    accum.fill(0.0f);
    weight_accum.fill(0.0f);

    for (const TileRect& rect : tiles)
    {
        ncnn::Mat tile_in;
        if (!prepare_tile_input(error, latents, rect, bn_mean, bn_var, tile_in))
            return false;

        ncnn::Mat tile_out;
        ncnn::Extractor ex = net.create_extractor();
        if (ex.input("in0", tile_in) != 0 || ex.extract("out0", tile_out) != 0)
        {
            error = "FLUX.2 VAE tiled forward pass failed";
            return false;
        }
        if (tile_out.empty() || tile_out.dims != 3 || tile_out.c != 3
            || tile_out.w != (rect.x1 - rect.x0) * kScale || tile_out.h != (rect.y1 - rect.y0) * kScale)
        {
            error = "unexpected FLUX.2 VAE tile output shape";
            return false;
        }

        blend_vae_tile(accum, weight_accum, tile_out, rect, latents.w, latents.h, kTileOverlap, kScale);
    }

    if (!finalize_vae_tiles(accum, weight_accum, rgb_image))
    {
        error = "failed to finalize tiled VAE output";
        return false;
    }
    return true;
}
}
