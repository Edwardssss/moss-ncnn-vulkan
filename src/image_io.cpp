// SPDX-License-Identifier: Apache-2.0
#include "image_io.h"

#include <mat.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <vector>

namespace moss
{
namespace
{
bool ends_with_icase(const std::string& s, const std::string& suffix)
{
    if (s.size() < suffix.size())
        return false;
    const size_t offset = s.size() - suffix.size();
    for (size_t i = 0; i < suffix.size(); i++)
    {
        if (std::tolower(static_cast<unsigned char>(s[offset + i]))
            != std::tolower(static_cast<unsigned char>(suffix[i])))
            return false;
    }
    return true;
}

void append_be32(std::vector<uint8_t>& dst, uint32_t v)
{
    dst.push_back(static_cast<uint8_t>((v >> 24) & 0xff));
    dst.push_back(static_cast<uint8_t>((v >> 16) & 0xff));
    dst.push_back(static_cast<uint8_t>((v >> 8) & 0xff));
    dst.push_back(static_cast<uint8_t>(v & 0xff));
}

uint32_t update_crc32(uint32_t crc, const uint8_t* data, size_t len)
{
    crc = ~crc;
    for (size_t i = 0; i < len; i++)
    {
        crc ^= data[i];
        for (int b = 0; b < 8; b++)
            crc = (crc >> 1) ^ (0xedb88320u & (~(crc & 1u) + 1u));
    }
    return ~crc;
}

uint32_t compute_adler32(const uint8_t* data, size_t len)
{
    uint32_t s1 = 1;
    uint32_t s2 = 0;
    for (size_t i = 0; i < len; i++)
    {
        s1 = (s1 + data[i]) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }
    return (s2 << 16) | s1;
}

void append_png_chunk(std::vector<uint8_t>& dst, const char type[4], const uint8_t* data, size_t len)
{
    append_be32(dst, static_cast<uint32_t>(len));
    dst.insert(dst.end(), type, type + 4);
    if (len > 0)
        dst.insert(dst.end(), data, data + len);

    uint32_t crc = update_crc32(0u, reinterpret_cast<const uint8_t*>(type), 4);
    if (len > 0)
        crc = update_crc32(crc, data, len);
    append_be32(dst, crc);
}

bool extract_rgb_u8(std::string& error, const ncnn::Mat& rgb_image, int& width, int& height,
    std::vector<uint8_t>& rgb)
{
    if (rgb_image.empty())
    {
        error = "cannot write empty image";
        return false;
    }

    width = rgb_image.w;
    height = rgb_image.h;
    if (width <= 0 || height <= 0)
    {
        error = "invalid image dimensions";
        return false;
    }

    rgb.resize(static_cast<size_t>(width) * static_cast<size_t>(height) * 3u);

    if (rgb_image.dims == 3 && rgb_image.c == 3 && rgb_image.elemsize == 4u)
    {
        for (int y = 0; y < height; y++)
        {
            const float* r_row = rgb_image.channel(0).row(y);
            const float* g_row = rgb_image.channel(1).row(y);
            const float* b_row = rgb_image.channel(2).row(y);
            uint8_t* dst = rgb.data() + static_cast<size_t>(y) * width * 3u;
            for (int x = 0; x < width; x++)
            {
                const float r = std::max(0.0f, std::min(1.0f, r_row[x]));
                const float g = std::max(0.0f, std::min(1.0f, g_row[x]));
                const float b = std::max(0.0f, std::min(1.0f, b_row[x]));
                dst[x * 3 + 0] = static_cast<uint8_t>(std::lround(r * 255.0f));
                dst[x * 3 + 1] = static_cast<uint8_t>(std::lround(g * 255.0f));
                dst[x * 3 + 2] = static_cast<uint8_t>(std::lround(b * 255.0f));
            }
        }
        return true;
    }

    if (rgb_image.elemsize == 3u && rgb_image.elempack == 3)
    {
        for (int y = 0; y < height; y++)
        {
            const uint8_t* src = rgb_image.row<const uint8_t>(y);
            uint8_t* dst = rgb.data() + static_cast<size_t>(y) * width * 3u;
            std::copy(src, src + static_cast<size_t>(width) * 3u, dst);
        }
        return true;
    }

    error = "unsupported rgb_image Mat layout";
    return false;
}

bool write_ppm(std::string& error, const std::string& path, int width, int height, const std::vector<uint8_t>& rgb)
{
    std::ofstream out(path, std::ios::binary);
    if (!out)
    {
        error = "failed to open output image for writing: " + path;
        return false;
    }

    const std::string header = "P6\n" + std::to_string(width) + " " + std::to_string(height) + "\n255\n";
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.write(reinterpret_cast<const char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
    if (!out)
    {
        error = "failed to write PPM image: " + path;
        return false;
    }
    return true;
}

bool write_png(std::string& error, const std::string& path, int width, int height, const std::vector<uint8_t>& rgb)
{
    const size_t stride = static_cast<size_t>(width) * 3u + 1u;
    std::vector<uint8_t> raw(stride * static_cast<size_t>(height));
    for (int y = 0; y < height; y++)
    {
        uint8_t* row = raw.data() + static_cast<size_t>(y) * stride;
        row[0] = 0;
        const uint8_t* src = rgb.data() + static_cast<size_t>(y) * width * 3u;
        std::copy(src, src + static_cast<size_t>(width) * 3u, row + 1);
    }

    std::vector<uint8_t> zlib;
    zlib.reserve(raw.size() + (raw.size() / 65535u + 1u) * 5u + 6u);
    zlib.push_back(0x78);
    zlib.push_back(0x01);

    size_t offset = 0;
    while (offset < raw.size())
    {
        const size_t chunk_len = std::min<size_t>(65535u, raw.size() - offset);
        const bool is_last = (offset + chunk_len) == raw.size();
        zlib.push_back(is_last ? 0x01 : 0x00);
        const uint16_t len16 = static_cast<uint16_t>(chunk_len);
        const uint16_t nlen16 = static_cast<uint16_t>(~len16);
        zlib.push_back(static_cast<uint8_t>(len16 & 0xff));
        zlib.push_back(static_cast<uint8_t>((len16 >> 8) & 0xff));
        zlib.push_back(static_cast<uint8_t>(nlen16 & 0xff));
        zlib.push_back(static_cast<uint8_t>((nlen16 >> 8) & 0xff));
        zlib.insert(zlib.end(), raw.begin() + static_cast<std::ptrdiff_t>(offset),
            raw.begin() + static_cast<std::ptrdiff_t>(offset + chunk_len));
        offset += chunk_len;
    }

    append_be32(zlib, compute_adler32(raw.data(), raw.size()));

    std::vector<uint8_t> png;
    png.reserve(zlib.size() + 64u);
    const uint8_t sig[8] = {0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a};
    png.insert(png.end(), sig, sig + 8);

    std::vector<uint8_t> ihdr;
    append_be32(ihdr, static_cast<uint32_t>(width));
    append_be32(ihdr, static_cast<uint32_t>(height));
    ihdr.push_back(8);
    ihdr.push_back(2);
    ihdr.push_back(0);
    ihdr.push_back(0);
    ihdr.push_back(0);
    append_png_chunk(png, "IHDR", ihdr.data(), ihdr.size());
    append_png_chunk(png, "IDAT", zlib.data(), zlib.size());
    append_png_chunk(png, "IEND", nullptr, 0);

    std::ofstream out(path, std::ios::binary);
    if (!out)
    {
        error = "failed to open output image for writing: " + path;
        return false;
    }
    out.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
    if (!out)
    {
        error = "failed to write PNG image: " + path;
        return false;
    }
    return true;
}
}

bool write_image(std::string& error, const std::string& path, const ncnn::Mat& rgb_image)
{
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;
    if (!extract_rgb_u8(error, rgb_image, width, height, rgb))
        return false;

    if (ends_with_icase(path, ".ppm"))
        return write_ppm(error, path, width, height, rgb);

    return write_png(error, path, width, height, rgb);
}
}
