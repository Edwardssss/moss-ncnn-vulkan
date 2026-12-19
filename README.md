# MOSS-Image ncnn Vulkan

ncnn implementation of [MOSS-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) for text-to-image generation and spatial JSON layout control.

moss-ncnn-vulkan uses [ncnn project](https://github.com/Tencent/ncnn) as the universal neural network inference framework, running the unquantized **MOSS-Image-SFT** pipeline locally with zero Python, PyTorch, or CUDA runtime dependencies.

## Features

<table>
<tr>
<td>

- **Native Precision**: Unquantized **BF16** `Qwen3.5-9B` text encoder & 5B DiT, **FP32** `FLUX.2 VAE`
- **Vendor-Agnostic Vulkan**: Cooperative matrix acceleration (`VK_KHR_cooperative_matrix`) across NVIDIA, AMD, Intel, and Apple Silicon
- **Fused Cooperative Kernels**: `MossFlashAttention` (cached-Q / prefetch-K), `MossFusedFfnUpGate` (`SiTU`), and fused QK-Norm/RoPE/AdaRMSNorm
- **Lossless VRAM Staging**: Layer-Major CFG with 1-slot Device-Local VRAM DMA staging runs unquantized 2K in ~2.1 GiB VRAM

</td>
<td>

- **Strict 3-Stage Isolation**: Text Encoder -> DiT -> Tiled VAE executed sequentially and released between stages
- **Direct Safetensors Loading**: Reads official Hugging Face `.safetensors` shards without offline conversion
- **Bilingual & JSON Layout Control**: Native support for dense Chinese/English typography and `yxyx` `abs_centralized` layouts
- **Portable Executable**: Built-in 24-bit `.png` and `.ppm` writers

</td>
</tr>
</table>

## Benchmarks

Measured locally on **NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM, 32 GB DDR4, Windows 10)** using unquantized BF16 DiT & Text Encoder weights (`seed 42`):

| Resolution | Configuration | Stage 1 (Text) | Stage 2 (DiT) | Stage 3 (VAE) | Total Time | Vulkan VRAM | Peak RAM |
|---|---|---:|---:|---:|---:|---:|---:|
| `512×512` (25 steps, `--cfg 3.0`) | Fused DiT + Batched BF16 Text Encoder | `62.82–65.53s` | `194.08–203.00s` (`~3.28s/step`) | `2.92–3.44s` | `262.92–271.00s` | `3,497 MiB` | `7.61 GiB` |
| `2048×2048` (10 steps, `--cfg 4.0`) | Initial Baseline (`InnerProduct`) | `126.71s` | `11,907.83s` (`~1,178s/step`) | `22.99s` | `12,058.96s` | `4,061 MiB` | — |
| `2048×2048` (10 steps, `--cfg 4.0`) | **Current (`MossFlashAttention` + `MossFusedFfnUpGate` + Staging)** | **`69.33s`** | **`861.94s` (`47.07s` step 1)** | **`8.03s`** | **`939.30s` (`15m 46s`)** | **`2,118 MiB`** | — |

## Prepare Model Files

Place the downloaded `models/` directory next to `moss-ncnn-vulkan` (`moss-ncnn-vulkan.exe` on Windows). The default model path is `models/MOSS-Image-SFT`. Set `-m` to use a different model directory.

```text
moss-ncnn-vulkan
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

Download the official `OpenMOSS-Team/MOSS-Image-SFT` weights (~25.4 GiB):

```shell
hf download OpenMOSS-Team/MOSS-Image-SFT --local-dir models/MOSS-Image-SFT
```

## Architecture

1. **Stage 1 — Text Encoder (`Qwen3.5-9B`)**: 32 layers in a 3:1 hybrid layout (24 `GatedDeltaNet` linear recurrent attention layers + 8 `Gated Full Attention` layers with partial RoPE), streamed layer-by-layer in native BF16 with batched `cond`/`uncond` Vulkan `Gemm` projections.
2. **Stage 2 — Diffusion Transformer (5B Single-Stream DiT)**: 42 joint image/text blocks (`hidden_size = 3072`, `num_heads = 24`, `ffn_size = 8192`) with fused `Gemm_qkv`, `MossQKRopeNorm`, `MossFlashAttention` (cached-Q cooperative BF16 FlashAttention), `MossFusedFfnUpGate` (`SiTU` epilogue), `uncond_skip_layers = {22}` Layer-Major CFG, and nearest-grid Flow-Matching Euler scheduling (`shift = 5.0`).
3. **Stage 3 — Image Decoder (`FLUX.2 VAE`)**: 128-channel packed latents (spatial stride 16) with batch-norm denormalization, 2×2 unpatchify, and adaptive overlapped cosine-feathered tiled decoding (`tile = 32` or `48` latents, `overlap = 8`).

## Usages

### Requirements

- A Vulkan-capable GPU and driver.
- Disk space for `models/MOSS-Image-SFT` (~25.4 GiB).
- **6 GB VRAM + 32 GB RAM**: Stage 1 (`Qwen3.5-9B`) streams 1 layer at a time in native BF16 (`PeakRAM ~0.49 GiB`). Stage 2 (`5B DiT`) caches the 42 pre-packed BF16 blocks in Host-Visible Vulkan memory (~10.6 GiB RAM) and either pins layers directly in VRAM (`512×512` / `1024×1024`) or stages them through a 1-slot Device-Local VRAM buffer with Layer-Major CFG (`2048×2048` in `2,118 MiB` VRAM). Stage 3 (`FLUX.2 VAE`) uses adaptive overlapped tiled decoding.
- **2K / 4K Scaling**: Increasing resolution scales DiT token count quadratically (`4,096` tokens at `1024×1024`, `16,384` at `2048×2048`, `65,536` at `4096×4096`), increasing DiT activation memory (`O(N)`) and attention compute (`O(N^2)`).

### Example Commands

Natural-language generation:

```shell
moss-ncnn-vulkan -p "A cute orange cat wearing glasses" -s 512,512 -l 25 --cfg 3.0 --shift 5.0 -r 42 -o cute_cat.png
```

Multiline or Chinese UTF-8 prompt via `--layout` (recommended on Windows to avoid CP936 console encoding issues):

```shell
moss-ncnn-vulkan --layout prompt.txt -s 512,512 -l 25 --cfg 3.0 --shift 5.0 -r 42 -o output.png
```

JSON layout generation (`bbox_format: "yxyx"`, `bbox_coord_space: "abs_centralized"`):

```shell
moss-ncnn-vulkan --layout poster_layout.json -s 512,512 -l 25 --cfg 3.0 --shift 5.0 -r 42 -o poster.png
```

Estimate memory without loading model weights:

```shell
moss-ncnn-vulkan -s 1024,1024 --estimate-memory
```

### Full Usages

```console
Usage: moss-ncnn-vulkan [options]

  -h                 show this help
  -p TEXT            text prompt
  --negative TEXT    negative prompt for CFG
  --layout PATH      optional JSON layout specification file
  -o PATH            output image path (default: output.png)
  -s WIDTH,HEIGHT    output dimensions, multiples of 16 (default: 1024,1024)
  -l N               denoising steps (default: 50)
  --cfg VALUE        classifier-free guidance scale (default: 3.0)
  --shift VALUE      flow-matching shift (default: 5.0)
  -r N               sampling seed (default: 42)
  -m DIR             model directory (default: models/MOSS-Image-SFT)
  -g N               Vulkan device index (default: automatic)
  --precision MODE   bf16, int8, or q4 (default: bf16)
  --ram-budget MiB   process RAM budget (0=auto, default)
  --vram-budget MiB  Vulkan memory budget (0=auto, default)
  --estimate-memory  calculate the memory plan without running inference
```

## Build from Source

1. Clone with submodules:

```shell
git clone --recursive https://github.com/Edwardssss/moss-ncnn-vulkan.git
cd moss-ncnn-vulkan
```

2. Build with CMake:

- **Linux / macOS**:

```shell
cmake -S src -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j 4
```

- **Windows (MSVC)**:

```powershell
cmake -S src -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
```

- **Unit Tests**:

```shell
cmake --build build --config Release --target moss_unit_tests --parallel
./build/Release/moss_unit_tests
```

## Sample Images

The examples below compare the official `moss-image-sft-1.0` cloud API (`512 × 512`, `seed: 42`) against `moss-ncnn-vulkan` running locally in unquantized BF16/FP32 (`512 × 512`, `25` steps, `--cfg 3.0`, `--shift 5.0`, `-r 42`). Expand any example for the full prompt and command.

### Landscape

Alpine Lake at Sunrise · 512 × 512 · 25 steps

<table width="100%">
<tr>
<td colspan="2">

<details>
<summary>expand for full prompt and command</summary>

```shell
moss-ncnn-vulkan \
    -s 512,512 -l 25 --cfg 3.0 --shift 5.0 -r 42 \
    -p "A serene alpine lake at sunrise with snow-capped mountains, pine trees, golden reflections on crystal clear water, photorealistic, 8k" \
    -o images/landscape.png
```

</details>

</td>
</tr>
<tr>
<td width="50%" valign="middle" align="center"><a href="images/landscape_official.png">Official MOSS-Image-SFT-1.0</a><br><img src="images/landscape_official.png" width="100%" alt="Official MOSS-Image-SFT-1.0 landscape"></td>
<td width="50%" valign="middle" align="center"><a href="images/landscape.png">moss-ncnn-vulkan (Local Vulkan BF16)</a><br><img src="images/landscape.png" width="100%" alt="moss-ncnn-vulkan landscape"></td>
</tr>
</table>

### Abstract

Bauhaus Abstract Expressionism · 512 × 512 · 25 steps

<table width="100%">
<tr>
<td colspan="2">

<details>
<summary>expand for full prompt and command</summary>

```shell
moss-ncnn-vulkan \
    -s 512,512 -l 25 --cfg 3.0 --shift 5.0 -r 42 \
    -p "Dynamic abstract expressionist painting combining bold cobalt blue, burnt sienna, and luminous gold leaf strokes with crisp geometric Bauhaus circles and intersecting black ink lines on textured raw linen canvas, museum lighting, rich impasto texture." \
    -o images/abstract.png
```

</details>

</td>
</tr>
<tr>
<td width="50%" valign="middle" align="center"><a href="images/abstract_official.png">Official MOSS-Image-SFT-1.0</a><br><img src="images/abstract_official.png" width="100%" alt="Official MOSS-Image-SFT-1.0 abstract"></td>
<td width="50%" valign="middle" align="center"><a href="images/abstract.png">moss-ncnn-vulkan (Local Vulkan BF16)</a><br><img src="images/abstract.png" width="100%" alt="moss-ncnn-vulkan abstract"></td>
</tr>
</table>

### Ink Wash Painting

Song Dynasty Ink Wash Painting · 512 × 512 · 25 steps

<table width="100%">
<tr>
<td colspan="2">

<details>
<summary>expand for full prompt and command</summary>

```shell
moss-ncnn-vulkan \
    -s 512,512 -l 25 --cfg 3.0 --shift 5.0 -r 42 \
    -p "Traditional Chinese ink wash painting of misty mountain peaks at sunrise, a lone wooden boat floating on a calm river, delicate pine trees on steep cliffs, soft ink gradients on aged rice paper, minimalist Song dynasty aesthetic, small red artist seal stamp in the upper right corner." \
    -o images/ink_painting.png
```

</details>

</td>
</tr>
<tr>
<td width="50%" valign="middle" align="center"><a href="images/ink_painting_official.png">Official MOSS-Image-SFT-1.0</a><br><img src="images/ink_painting_official.png" width="100%" alt="Official MOSS-Image-SFT-1.0 ink painting"></td>
<td width="50%" valign="middle" align="center"><a href="images/ink_painting.png">moss-ncnn-vulkan (Local Vulkan BF16)</a><br><img src="images/ink_painting.png" width="100%" alt="moss-ncnn-vulkan ink painting"></td>
</tr>
</table>

### Cute Cat

Orange Cat Wearing Glasses · 512 × 512 · 25 steps

<table width="100%">
<tr>
<td colspan="2">

<details>
<summary>expand for full prompt and command</summary>

```shell
moss-ncnn-vulkan \
    -s 512,512 -l 25 --cfg 3.0 --shift 5.0 -r 42 \
    -p "A cute orange cat wearing glasses" \
    -o images/cute_cat.png
```

</details>

</td>
</tr>
<tr>
<td width="50%" valign="middle" align="center"><a href="images/cute_cat_official.png">Official MOSS-Image-SFT-1.0</a><br><img src="images/cute_cat_official.png" width="100%" alt="Official MOSS-Image-SFT-1.0 cute cat"></td>
<td width="50%" valign="middle" align="center"><a href="images/cute_cat.png">moss-ncnn-vulkan (Local Vulkan BF16)</a><br><img src="images/cute_cat.png" width="100%" alt="moss-ncnn-vulkan cute cat"></td>
</tr>
</table>

## Original MOSS-Image Project

- [OpenMOSS/MOSS-Image](https://github.com/OpenMOSS/MOSS-Image) — MOSS-Image model architecture and reference implementation
- [OpenMOSS-Team/MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) — Official model checkpoint

## Other Open-Source Code Used

- Neural network inference and Vulkan shader compilation: [ncnn](https://github.com/Tencent/ncnn), [glslang](https://github.com/KhronosGroup/glslang)
- Project structure, streaming architecture, and Vulkan/ncnn patterns: [nihui/h3-ncnn-vulkan](https://github.com/nihui/h3-ncnn-vulkan)

## License

Source code in this repository is licensed under Apache-2.0. [Project license](LICENSE)

Model weights are governed by the [OpenMOSS-Team/MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) license.
