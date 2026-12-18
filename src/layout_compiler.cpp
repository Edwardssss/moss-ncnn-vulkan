// SPDX-License-Identifier: Apache-2.0
#include "layout_compiler.h"

#include <fstream>
#include <sstream>

namespace moss
{
bool compile_layout_prompt(std::string& error, const std::string& prompt, const std::string& layout_json,
    std::string& compiled_prompt)
{
    if (layout_json.empty())
    {
        compiled_prompt = prompt;
        return true;
    }

    std::ifstream input(layout_json);
    if (!input)
    {
        error = "failed to open layout JSON file: " + layout_json;
        return false;
    }

    std::ostringstream buffer;
    buffer << input.rdbuf();
    compiled_prompt = prompt.empty() ? buffer.str() : (prompt + "\n" + buffer.str());
    return true;
}
}
