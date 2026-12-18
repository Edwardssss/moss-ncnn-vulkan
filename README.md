# MOSS-Image ncnn Vulkan

Standalone C++ / Vulkan inference engine for [MOSS-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) built on [ncnn](https://github.com/Tencent/ncnn).

`moss-ncnn-vulkan` runs the unquantized **MOSS-Image-SFT** pipeline locally with zero Python, PyTorch, or CUDA runtime dependencies, loading official Hugging Face `.safetensors` weights directly.

## Features

<table>
<tr>
<td>

- **Native Precision**: Unquantized **BF16** `Qwen3.5-9B` text encoder & 5B DiT, **FP32** `FLUX.2 VAE`
- **Vendor-Agnostic Vulkan**: Works across NVIDIA, AMD, Intel, and Apple Silicon via `VK_KHR_cooperative_matrix`
- **Fused Cooperative Kernels**: `MossFlashAttention` (cached-Q / prefetch-K), `MossFusedFfnUpGate` (`SiTU`), and fused QK-Norm/RoPE/AdaRMSNorm
- **Lossless VRAM Staging**: Layer-Major CFG with 1-slot Device-Local VRAM DMA staging runs unquantized 2K in ~2.1 GiB VRAM

</td>
<td>

- **Strict 3-Stage Isolation**: Text Encoder -> DiT -> Tiled VAE executed sequentially and released between stages
- **Bilingual Text Rendering**: Native support for dense Chinese and English text rendering
- **JSON Layout Control**: Supports MOSS-Image `yxyx` `abs_centralized` spatial layout specifications
- **Zero-Dep Image Output**: Built-in 24-bit `.png` and `.ppm` writers

</td>
</tr>
</table>

## Benchmarks

Measured locally on **NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM, 32 GB DDR4, Windows 10)** using unquantized BF16 DiT & Text Encoder weights (`--cfg 4.0`, `seed 42`):

| Resolution | Configuration | Stage 1 (Text) | Stage 2 (DiT) | Stage 3 (VAE) | Total Time | Vulkan VRAM |
|---|---|---:|---:|---:|---:|---:|
| `512×512` (4 steps) | Fused DiT + Batched BF16 Text Encoder | `54.43s` | `111.76s` (`3.08–3.80s/step`) | `2.63s` | `168.82s` | `3,495 MiB` |
| `2048×2048` (10 steps) | Initial Baseline (`InnerProduct`) | `126.71s` | `11,907.83s` (`~1,178s/step`) | `22.99s` | `12,058.96s` | `4,061 MiB` |
| `2048×2048` (10 steps) | **Current (`MossFlashAttention` + `MossFusedFfnUpGate` + Staging)** | **`69.33s`** | **`861.94s` (`47.07s` step 1)** | **`8.03s`** | **`939.30s` (`15m 46s`)** | **`2,118 MiB`** |

## Prepare Model Files

Download the official `OpenMOSS-Team/MOSS-Image-SFT` weights (~25.4 GiB) into `models/MOSS-Image-SFT` (or pass `-m <path>`):

```shell
hf download OpenMOSS-Team/MOSS-Image-SFT --local-dir models/MOSS-Image-SFT
```

Expected directory structure:

```text
models/
    MOSS-Image-SFT/
        model_index.json
        scheduler/
            scheduler_config.json
        text_encoder/
            config.json
            model.safetensors.index.json
            model-00001-of-00004.safetensors ...
        tokenizer/
            tokenizer.json
            tokenizer_config.json
            chat_template.jinja
        transformer/
            config.json
            diffusion_pytorch_model.safetensors.index.json
            diffusion_pytorch_model-00001-of-00003.safetensors ...
        vae/
            config.json
            diffusion_pytorch_model.safetensors
```

## Architecture

1. **Stage 1 — Text Encoder (`Qwen3.5-9B`)**: 32 layers in a 3:1 hybrid layout (24 `GatedDeltaNet` linear recurrent attention layers + 8 `Gated Full Attention` layers with partial RoPE), streamed layer-by-layer in native BF16 with batched `cond`/`uncond` Vulkan `Gemm` projections.
2. **Stage 2 — Diffusion Transformer (5B Single-Stream DiT)**: 42 joint image/text blocks (`hidden_size = 3072`, `num_heads = 24`, `ffn_size = 8192`) with fused `Gemm_qkv`, `MossQKRopeNorm`, `MossFlashAttention` (cached-Q cooperative BF16 FlashAttention), `MossFusedFfnUpGate` (`SiTU` epilogue), `uncond_skip_layers = {22}` Layer-Major CFG, and nearest-grid Flow-Matching Euler scheduling (`shift = 5.0`).
3. **Stage 3 — Image Decoder (`FLUX.2 VAE`)**: 128-channel packed latents (spatial stride 16) with batch-norm denormalization, 2×2 unpatchify, and adaptive overlapped cosine-feathered tiled decoding (`tile = 32` or `48` latents, `overlap = 8`).

## Usage

### CLI Options

| Option | Description | Default |
|---|---|---|
| `-h`, `--help` | Show help message | — |
| `-p`, `--prompt TEXT` | Text prompt | — |
| `--negative TEXT` | Negative prompt for CFG | `""` |
| `--layout PATH` | UTF-8 prompt or JSON layout file | — |
| `-o`, `--output PATH` | Output image path (`.png` or `.ppm`) | `output.png` |
| `-s`, `--size W,H` | Output dimensions (positive multiples of 16) | `1024,1024` |
| `-l`, `--steps N` | Denoising steps | `50` |
| `--cfg VALUE` | Classifier-free guidance scale | `3.0` |
| `--shift VALUE` | Flow-matching schedule shift | `5.0` |
| `-r`, `--seed N` | Sampling seed | `42` |
| `-m`, `--model DIR` | Model directory | `models/MOSS-Image-SFT` |
| `-g`, `--gpu N` | Vulkan device index (`-1` = auto) | `-1` |
| `--precision MODE` | Precision mode (`bf16`, `int8`, `q4`) | `bf16` |
| `--ram-budget MiB` | Process RAM budget (`0` = auto) | `0` |
| `--vram-budget MiB` | Vulkan memory budget (`0` = auto) | `0` |
| `--estimate-memory` | Print memory plan without running inference | `false` |

### Example Commands

Natural-language generation:

```shell
moss-ncnn-vulkan -p "A red apple on a wooden table" -s 512,512 -l 15 -r 42 -m models/MOSS-Image-SFT -o apple.png
```

Chinese / multiline UTF-8 prompt via `--layout` (recommended on Windows to avoid CP936 console encoding issues):

```shell
moss-ncnn-vulkan -s 512,512 -l 15 -r 42 --layout prompt_zh.txt -m models/MOSS-Image-SFT -o note.png
```

JSON Layout generation (`bbox_format: "yxyx"`, `bbox_coord_space: "abs_centralized"`):

```shell
moss-ncnn-vulkan -s 512,512 -l 15 -r 7 --layout poster_layout.json -m models/MOSS-Image-SFT -o poster.png
```

Memory estimation:

```shell
moss-ncnn-vulkan -s 1024,1024 --estimate-memory
```

## Memory & Resolution Notes

- **6 GB VRAM + 32 GB RAM**: Stage 1 (`Qwen3.5-9B`) streams 1 layer at a time in native BF16 (`PeakRAM ~0.48 GiB`). Stage 2 (`5B DiT`) caches the 42 pre-packed BF16 blocks in Host-Visible Vulkan memory (~10.6 GiB RAM) and either pins layers directly in VRAM (512×512 / 1024×1024) or stages them through a 1-slot Device-Local VRAM buffer with Layer-Major CFG (2048×2048 in `2,118 MiB` VRAM). Stage 3 (`FLUX.2 VAE`) uses adaptive overlapped tiled decoding.
- **2K / 4K Scaling**: Increasing resolution scales DiT token count quadratically (`4,096` tokens at 1024×1024, `16,384` at 2048×2048, `65,536` at 4096×4096), increasing DiT activation memory (`O(N)`) and attention compute (`O(N^2)`). Note that MOSS-Image's native scheduler prior is `max_image_seq_len = 4096` (1024×1024).

## Build from Source

Clone with submodules:

```shell
git clone --recursive https://github.com/Edwardssss/moss-ncnn-vulkan.git
cd moss-ncnn-vulkan
```

### Linux / macOS

```shell
cmake -S src -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j 4
```

### Windows (MSVC)

```powershell
cmake -S src -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
```

### Unit Tests

```shell
cmake --build build --config Release --target moss_unit_tests --parallel
./build/Release/moss_unit_tests
```

## Acknowledgements

- [OpenMOSS/MOSS-Image](https://github.com/OpenMOSS/MOSS-Image) — MOSS-Image model weights and reference pipeline
- [Tencent/ncnn](https://github.com/Tencent/ncnn) — Neural network inference and Vulkan compute backend
- [nihui/h3-ncnn-vulkan](https://github.com/nihui/h3-ncnn-vulkan) — Engineering conventions, streaming architecture, and Vulkan/ncnn patterns

## License

Source code in this repository is licensed under the [Apache License, Version 2.0](LICENSE).
Model weights are governed by the [OpenMOSS-Team/MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) license.
