// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "moss_config.h"
#include "runtime.h"

#include <cstdint>
#include <string>

namespace moss
{
struct GenerateRequest
{
    std::string prompt;
    std::string negative_prompt;
    std::string layout_json;
    std::string output = "output.png";
    int width = kDefaultWidth;
    int height = kDefaultHeight;
    int steps = kDefaultSteps;
    float flow_shift = kDefaultFlowShift;
    float guidance_scale = kDefaultGuidanceScale;
    uint64_t seed = 42;
};

bool generate(std::string& error, const RuntimeConfig& config, const GenerateRequest& request);
}
