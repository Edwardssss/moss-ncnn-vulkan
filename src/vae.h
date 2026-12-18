// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "runtime.h"

#include <string>

namespace ncnn
{
class Mat;
}

namespace moss
{
bool decode_image(std::string& error, const RuntimeConfig& config, const ncnn::Mat& latents, ncnn::Mat& rgb_image);
}
