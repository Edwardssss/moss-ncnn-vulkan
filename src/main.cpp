// SPDX-License-Identifier: Apache-2.0
#include "pipeline.h"

#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>

namespace
{
void print_usage()
{
    std::fprintf(stderr,
        "Usage: moss-ncnn-vulkan [options]\n\n"
        "  -h                 show this help\n"
        "  -p TEXT            text prompt\n"
        "  --negative TEXT    negative prompt for CFG\n"
        "  --layout PATH      optional JSON layout specification file\n"
        "  -o PATH            output image path (default: output.png)\n"
        "  -s WIDTH,HEIGHT    output dimensions, multiples of 16 (default: 1024,1024)\n"
        "  -l N               denoising steps (default: 50)\n"
        "  --cfg VALUE        classifier-free guidance scale (default: 3.0)\n"
        "  --shift VALUE      flow-matching shift (default: 5.0)\n"
        "  -r N               sampling seed (default: 42)\n"
        "  -m DIR             model directory (default: models/MOSS-Image-SFT)\n"
        "  -g N               Vulkan device index (default: automatic)\n"
        "  --precision MODE   bf16, int8, or q4 (default: bf16)\n"
        "  --ram-budget MiB   process RAM budget (0=auto, default)\n"
        "  --vram-budget MiB  Vulkan memory budget (0=auto, default)\n"
        "  --estimate-memory  calculate the memory plan without running inference\n");
}

template <class T>
T parse_int(std::string& error, std::string_view value, std::string_view name)
{
    T result = 0;
    const auto status = std::from_chars(value.data(), value.data() + value.size(), result);
    if (status.ec != std::errc() || status.ptr != value.data() + value.size())
        error = "invalid integer value for " + std::string(name);
    return result;
}

bool parse_float(std::string_view value, float& out)
{
    std::string buffer(value);
    char* end = nullptr;
    out = std::strtof(buffer.c_str(), &end);
    return end != buffer.c_str() && *end == '\0';
}

bool parse_args(std::string& error, int argc, char** argv, moss::RuntimeConfig& config, moss::GenerateRequest& request)
{
    const auto fail = [&](std::string message) {
        error = std::move(message);
        return false;
    };

    for (int i = 1; i < argc; i++)
    {
        const std::string_view option = argv[i];
        if (option == "--estimate-memory")
        {
            config.estimate_memory = true;
            continue;
        }
        if (i + 1 == argc)
            return fail("missing value for " + std::string(option));
        const std::string_view value = argv[++i];

        if (option == "-p" || option == "--prompt")
            request.prompt = value;
        else if (option == "--negative")
            request.negative_prompt = value;
        else if (option == "--layout")
            request.layout_json = value;
        else if (option == "-o" || option == "--output")
            request.output = value;
        else if (option == "-s" || option == "--size")
        {
            const auto comma = value.find(',');
            if (comma == std::string_view::npos)
                return fail("-s expects WIDTH,HEIGHT");
            request.width = parse_int<int>(error, value.substr(0, comma), option);
            request.height = parse_int<int>(error, value.substr(comma + 1), option);
        }
        else if (option == "-l" || option == "--steps")
            request.steps = parse_int<int>(error, value, option);
        else if (option == "--cfg")
        {
            if (!parse_float(value, request.guidance_scale))
                return fail("invalid value for --cfg");
        }
        else if (option == "--shift")
        {
            if (!parse_float(value, request.flow_shift))
                return fail("invalid value for --shift");
        }
        else if (option == "-r" || option == "--seed")
            request.seed = parse_int<uint64_t>(error, value, option);
        else if (option == "-m" || option == "--model")
            config.model = value;
        else if (option == "-g" || option == "--gpu")
            config.gpu = parse_int<int>(error, value, option);
        else if (option == "--precision")
        {
            if (value == "bf16")
                config.precision = moss::PrecisionMode::BF16;
            else if (value == "int8")
                config.precision = moss::PrecisionMode::INT8;
            else if (value == "q4")
                config.precision = moss::PrecisionMode::Q4;
            else
                return fail("invalid --precision value (expected bf16, int8, or q4)");
        }
        else if (option == "--ram-budget" || option == "--vram-budget")
        {
            const uint64_t mib = parse_int<uint64_t>(error, value, option);
            if (mib > std::numeric_limits<uint64_t>::max() / (1024 * 1024))
                return fail("budget is out of range");
            (option == "--ram-budget" ? config.ram_budget : config.vram_budget) = mib * 1024 * 1024;
        }
        else
            return fail("unknown option " + std::string(option));

        if (!error.empty())
            return false;
    }

    if (request.width <= 0 || request.height <= 0 || (request.width % 16) != 0 || (request.height % 16) != 0)
        return fail("dimensions must be positive multiples of 16");
    if (request.steps <= 0)
        return fail("steps must be positive");
    if (!config.estimate_memory && request.prompt.empty() && request.layout_json.empty())
        return fail("prompt or layout JSON is required");
    return true;
}
}

int main(int argc, char** argv)
{
    for (int i = 1; i < argc; i++)
    {
        const std::string_view arg = argv[i];
        if (arg == "-h" || arg == "--help")
        {
            print_usage();
            return 0;
        }
    }

    moss::RuntimeConfig config;
    moss::GenerateRequest request;
    std::string error;
    if (!parse_args(error, argc, argv, config, request))
    {
        std::fprintf(stderr, "Error: %s\n", error.c_str());
        print_usage();
        return 1;
    }

    if (!moss::generate(error, config, request))
    {
        std::fprintf(stderr, "Error: %s\n", error.c_str());
        return 1;
    }
    return 0;
}
