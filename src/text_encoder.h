// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "runtime.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ncnn
{
class Mat;
}

namespace moss
{
class TextEncoder
{
public:
    bool encode(std::string& error, const RuntimeConfig& config, const std::vector<int32_t>& token_ids,
        ncnn::Mat& embeddings);
    bool encode_batch(std::string& error, const RuntimeConfig& config,
        const std::vector<std::vector<int32_t>>& token_id_batches, std::vector<ncnn::Mat>& embeddings_out);
};
}
