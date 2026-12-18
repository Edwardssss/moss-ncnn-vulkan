// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace moss
{
// Qwen3.5-9B Text Encoder parameters (3:1 hybrid Gated DeltaNet / Gated Full Attention).
inline constexpr int kTextEncoderLayers = 32;
inline constexpr int kTextEncoderMaxTokens = 4000;
inline constexpr int kDeltaNetQkHeads = 16;
inline constexpr int kDeltaNetVHeads = 32;
inline constexpr int kDeltaNetHeadDim = 128;
inline constexpr int kFullAttnQHeads = 16;
inline constexpr int kFullAttnKvHeads = 4;
inline constexpr int kFullAttnHeadDim = 256;

// MOSS-Image 5B single-stream DiT parameters.
inline constexpr int kDitLayers = 42;
inline constexpr int kDitHiddenSize = 3072;
inline constexpr int kDitNumHeads = 24;
inline constexpr int kDitFfnSize = 8192;

// FLUX.2 VAE parameters.
inline constexpr int kVaeLatentChannels = 128;
inline constexpr int kVaeSpatialStride = 16;

// Default sampling parameters.
inline constexpr int kDefaultWidth = 1024;
inline constexpr int kDefaultHeight = 1024;
inline constexpr int kDefaultSteps = 50;
inline constexpr float kDefaultFlowShift = 5.0f;
inline constexpr float kDefaultGuidanceScale = 3.0f;
}
