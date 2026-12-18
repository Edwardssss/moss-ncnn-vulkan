// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <string>

namespace moss
{
// Compiles natural-language prompts and optional JSON layout specifications
// into the structured prompt template expected by Qwen3.5-9B.
bool compile_layout_prompt(std::string& error, const std::string& prompt, const std::string& layout_json,
    std::string& compiled_prompt);
}
