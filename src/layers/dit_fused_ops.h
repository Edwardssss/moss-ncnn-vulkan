// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <platform.h>

namespace ncnn
{
class Layer;
class Net;
class Option;
class VkCompute;
}

namespace moss
{
void register_dit_fused_layers(ncnn::Net& net);

#if NCNN_VULKAN
bool clone_dit_fused_layer_weights(const ncnn::Layer* src, ncnn::Layer* dst, ncnn::VkCompute& cmd,
    const ncnn::Option& opt);
#endif
} // namespace moss
