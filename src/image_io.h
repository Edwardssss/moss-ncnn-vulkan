// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <string>

namespace ncnn
{
class Mat;
}

namespace moss
{
bool write_image(std::string& error, const std::string& path, const ncnn::Mat& rgb_image);
}
