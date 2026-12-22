// SPDX-License-Identifier: Apache-2.0
#include "safetensors.h"

#include <mat.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string_view>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace moss
{
namespace
{
size_t element_size(SafeTensor::Type type)
{
    switch (type)
    {
    case SafeTensor::F32: return 4;
    case SafeTensor::F16:
    case SafeTensor::BF16: return 2;
    case SafeTensor::I8:
    case SafeTensor::U8: return 1;
    case SafeTensor::I64: return 8;
    }
    return 0;
}

class JsonReader
{
public:
    JsonReader(std::string& error, const std::string& json, const std::string& path)
        : p_(json.data())
        , end_(p_ + json.size())
        , error_(error)
        , path_(path)
    {
        if (json.compare(0, 3, "\xef\xbb\xbf") == 0)
            p_ += 3;
    }

protected:
    bool fail(std::string message)
    {
        error_ = std::move(message);
        return false;
    }

    virtual bool fail()
    {
        return fail("invalid JSON in " + path_);
    }

    char peek() const { return p_ == end_ ? '\0' : *p_; }
    static bool digit(char c) { return c >= '0' && c <= '9'; }

    void skip_space()
    {
        while (peek() == ' ' || peek() == '\t' || peek() == '\r' || peek() == '\n')
            ++p_;
    }

    bool consume(char c)
    {
        skip_space();
        if (peek() != c)
            return false;
        ++p_;
        return true;
    }

    bool at_end()
    {
        skip_space();
        return p_ == end_;
    }

    template <class Read>
    bool list(char begin, char end, const Read& read)
    {
        if (!consume(begin))
            return fail();
        if (consume(end))
            return true;
        do
        {
            if (!read())
                return false;
            if (consume(end))
                return true;
        } while (consume(','));
        return fail();
    }

    template <class Read>
    bool object(const Read& read)
    {
        return list('{', '}', [&] {
            std::string key;
            if (!string(key))
                return false;
            if (!consume(':'))
                return fail();
            return read(std::move(key));
        });
    }

    bool hex4(unsigned& value)
    {
        if (end_ - p_ < 4)
            return fail();
        value = 0;
        for (int i = 0; i < 4; i++)
        {
            const char c = *p_++;
            value <<= 4;
            if (digit(c))
                value |= c - '0';
            else if (c >= 'a' && c <= 'f')
                value |= c - 'a' + 10;
            else if (c >= 'A' && c <= 'F')
                value |= c - 'A' + 10;
            else
                return fail();
        }
        return true;
    }

    bool unicode(std::string& out)
    {
        unsigned value = 0;
        if (!hex4(value))
            return false;
        if (value >= 0xd800 && value <= 0xdbff)
        {
            if (end_ - p_ < 2 || p_[0] != '\\' || p_[1] != 'u')
                return fail();
            p_ += 2;
            unsigned low = 0;
            if (!hex4(low))
                return false;
            if (low < 0xdc00 || low > 0xdfff)
                return fail();
            value = 0x10000 + ((value - 0xd800) << 10) + (low - 0xdc00);
        }
        else if (value >= 0xdc00 && value <= 0xdfff)
        {
            return fail();
        }

        if (value <= 0x7f)
        {
            out.push_back(static_cast<char>(value));
        }
        else
        {
            constexpr unsigned prefixes[] = { 0, 0xc0, 0xe0, 0xf0 };
            const int tails = value <= 0x7ff ? 1 : value <= 0xffff ? 2 : 3;
            out.push_back(static_cast<char>(prefixes[tails] | (value >> (6 * tails))));
            for (int i = tails - 1; i >= 0; --i)
                out.push_back(static_cast<char>(0x80 | ((value >> (6 * i)) & 0x3f)));
        }
        return true;
    }

    bool utf8(std::string& out, unsigned lead)
    {
        if (lead < 0xc2 || lead > 0xf4)
            return fail();
        const auto start = p_ - 1;
        const int tails = lead < 0xe0 ? 1 : lead < 0xf0 ? 2 : 3;
        if (end_ - p_ < tails)
            return fail();
        const auto first = static_cast<unsigned char>(*p_);
        if ((lead == 0xe0 && first < 0xa0) || (lead == 0xed && first >= 0xa0)
            || (lead == 0xf0 && first < 0x90) || (lead == 0xf4 && first >= 0x90))
            return fail();
        for (int i = 0; i < tails; ++i)
            if ((static_cast<unsigned char>(*p_++) & 0xc0) != 0x80)
                return fail();
        out.append(start, p_);
        return true;
    }

    bool string(std::string& out)
    {
        if (!consume('"'))
            return fail();
        out.clear();
        while (p_ != end_)
        {
            const auto c = static_cast<unsigned char>(*p_++);
            if (c == '"')
                return true;
            if (c < 0x20)
                return fail();
            if (c >= 0x80)
            {
                if (!utf8(out, c))
                    return false;
            }
            else if (c != '\\')
            {
                out.push_back(static_cast<char>(c));
            }
            else
            {
                if (p_ == end_)
                    return fail();
                switch (*p_++)
                {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u':
                    if (!unicode(out))
                        return false;
                    break;
                default:
                    return fail();
                }
            }
        }
        return fail();
    }

    bool integer(uint64_t& value)
    {
        skip_space();
        const auto parsed = std::from_chars(p_, end_, value);
        if (parsed.ec != std::errc() || (*p_ == '0' && parsed.ptr - p_ > 1))
            return fail();
        p_ = parsed.ptr;
        return true;
    }

    bool digits()
    {
        if (!digit(peek()))
            return fail();
        do
            ++p_;
        while (digit(peek()));
        return true;
    }

    bool skip_value(int depth = 0)
    {
        if (depth == 64)
            return fail();
        skip_space();
        switch (peek())
        {
        case '{': return object([&](const std::string&) { return skip_value(depth + 1); });
        case '[': return list('[', ']', [&] { return skip_value(depth + 1); });
        case '"':
        {
            std::string value;
            return string(value);
        }
        case 't':
        case 'f':
        case 'n':
        {
            const std::string_view literal = peek() == 't' ? "true" : peek() == 'f' ? "false" : "null";
            if (std::string_view(p_, end_ - p_).substr(0, literal.size()) != literal)
                return fail();
            p_ += literal.size();
            return true;
        }
        default:
            if (peek() == '-')
                ++p_;
            if (peek() == '0')
                ++p_;
            else if (!digits())
                return false;
            if (peek() == '.')
            {
                ++p_;
                if (!digits())
                    return false;
            }
            if (peek() == 'e' || peek() == 'E')
            {
                ++p_;
                if (peek() == '+' || peek() == '-')
                    ++p_;
                return digits();
            }
            return true;
        }
    }

    const char* p_;
    const char* end_;
    std::string& error_;
    const std::string& path_;
};

class HeaderParser : public JsonReader
{
public:
    using JsonReader::JsonReader;

    bool parse(std::map<std::string, SafeTensor>& tensors, std::map<std::string, std::string>& metadata,
        std::vector<std::pair<uint64_t, uint64_t>>& ranges, uint64_t data_offset, uint64_t payload_size)
    {
        if (!object([&](std::string name) {
                if (name == "__metadata__")
                {
                    return object([&](std::string key) {
                        std::string value;
                        if (!string(value))
                            return false;
                        metadata.insert_or_assign(std::move(key), std::move(value));
                        return true;
                    });
                }

                SafeTensor value;
                if (!tensor(name, payload_size, ranges, value))
                    return false;
                value.offset += data_offset;
                return tensors.emplace(std::move(name), std::move(value)).second || fail();
            }))
        {
            return false;
        }
        return at_end() || fail();
    }

private:
    bool fail() override
    {
        return JsonReader::fail("invalid safetensors JSON header in " + path_);
    }

    bool tensor(const std::string& name, uint64_t payload_size,
        std::vector<std::pair<uint64_t, uint64_t>>& ranges, SafeTensor& value)
    {
        std::string dtype;
        std::vector<uint64_t> offsets;
        bool has_shape = false;
        if (!object([&](const std::string& field) {
                if (field == "dtype")
                    return string(dtype);
                if (field == "shape")
                {
                    has_shape = true;
                    value.shape.clear();
                    return list('[', ']', [&] {
                        uint64_t dim = 0;
                        if (!integer(dim))
                            return false;
                        if (dim > static_cast<uint64_t>(std::numeric_limits<int>::max()))
                            return JsonReader::fail("invalid safetensors shape for " + name);
                        value.shape.push_back(static_cast<int>(dim));
                        return true;
                    });
                }
                if (field == "data_offsets")
                {
                    offsets.clear();
                    return list('[', ']', [&] {
                        uint64_t offset = 0;
                        if (!integer(offset))
                            return false;
                        offsets.push_back(offset);
                        return true;
                    });
                }
                return skip_value();
            }))
        {
            return false;
        }

        if (dtype == "F32")
            value.type = SafeTensor::F32;
        else if (dtype == "F16")
            value.type = SafeTensor::F16;
        else if (dtype == "BF16")
            value.type = SafeTensor::BF16;
        else if (dtype == "I8")
            value.type = SafeTensor::I8;
        else if (dtype == "U8")
            value.type = SafeTensor::U8;
        else if (dtype == "I64")
            value.type = SafeTensor::I64;
        else
            return JsonReader::fail("unsupported safetensors dtype " + dtype + " in " + name);

        if (!has_shape)
            return fail();

        value.elements = 1;
        for (int dim : value.shape)
        {
            if (dim == 0)
            {
                value.elements = 0;
                break;
            }
            if (value.elements > payload_size / static_cast<uint64_t>(dim))
                return JsonReader::fail("invalid safetensors shape for " + name);
            value.elements *= static_cast<uint64_t>(dim);
        }

        const uint64_t stride = element_size(value.type);
        if (offsets.size() != 2 || offsets[0] > offsets[1] || offsets[1] > payload_size
            || (offsets[1] - offsets[0]) % stride != 0
            || (offsets[1] - offsets[0]) / stride != value.elements)
        {
            return JsonReader::fail("invalid safetensors offsets for " + name);
        }
        value.offset = offsets[0];
        ranges.emplace_back(offsets[0], offsets[1]);
        return true;
    }
};

class IndexParser : public JsonReader
{
public:
    using JsonReader::JsonReader;

    bool parse(std::map<std::string, std::string>& metadata, std::vector<std::pair<std::string, std::string>>& weight_map)
    {
        bool has_weight_map = false;
        if (!object([&](std::string key) {
                if (key == "metadata")
                {
                    skip_space();
                    if (peek() != '{')
                        return skip_value();
                    return object([&](std::string meta_key) {
                        skip_space();
                        if (peek() == '"')
                        {
                            std::string value;
                            if (!string(value))
                                return false;
                            metadata.insert_or_assign(std::move(meta_key), std::move(value));
                            return true;
                        }
                        return skip_value();
                    });
                }
                if (key == "weight_map")
                {
                    has_weight_map = true;
                    return object([&](std::string tensor_name) {
                        std::string shard_file;
                        if (!string(shard_file))
                            return false;
                        weight_map.emplace_back(std::move(tensor_name), std::move(shard_file));
                        return true;
                    });
                }
                return skip_value();
            }))
        {
            return false;
        }
        if (!at_end())
            return fail();
        if (!has_weight_map)
            return JsonReader::fail("missing weight_map in safetensors index " + path_);
        return true;
    }

private:
    bool fail() override
    {
        return JsonReader::fail("invalid safetensors index JSON in " + path_);
    }
};

template <class T>
bool read_and_convert_to_f32(std::ifstream& stream, size_t count, float* values)
{
    std::array<T, 4096> chunk {};
    for (size_t i = 0; i < count;)
    {
        const size_t n = std::min(chunk.size(), count - i);
        if (!stream.read(reinterpret_cast<char*>(chunk.data()), static_cast<std::streamsize>(n * sizeof(T))))
            return false;
        for (size_t j = 0; j < n; j++)
            values[i + j] = static_cast<float>(chunk[j]);
        i += n;
    }
    return true;
}
}

SafeTensors::SafeTensors(std::string& error, const std::string& path)
    : path_(path)
{
    uint64_t file_size = 0;
#if defined(_WIN32)
    HANDLE fh = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (fh != INVALID_HANDLE_VALUE)
    {
        LARGE_INTEGER li = {};
        if (GetFileSizeEx(fh, &li) && li.QuadPart >= 8)
        {
            HANDLE mh = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
            if (mh != nullptr)
            {
                void* view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
                if (view != nullptr)
                {
                    map_file_handle_ = fh;
                    map_object_handle_ = mh;
                    mapped_data_ = static_cast<const uint8_t*>(view);
                    mapped_size_ = static_cast<uint64_t>(li.QuadPart);
                    file_size = mapped_size_;
                }
                else
                {
                    CloseHandle(mh);
                    CloseHandle(fh);
                }
            }
            else
            {
                CloseHandle(fh);
            }
        }
        else
        {
            CloseHandle(fh);
        }
    }
#elif defined(__linux__) || defined(__APPLE__)
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd >= 0)
    {
        struct stat st = {};
        if (fstat(fd, &st) == 0 && st.st_size >= 8)
        {
            void* view = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
            if (view != MAP_FAILED)
            {
                madvise(view, static_cast<size_t>(st.st_size), MADV_SEQUENTIAL);
                map_fd_ = fd;
                mapped_data_ = static_cast<const uint8_t*>(view);
                mapped_size_ = static_cast<uint64_t>(st.st_size);
                file_size = mapped_size_;
            }
            else
            {
                close(fd);
            }
        }
        else
        {
            close(fd);
        }
    }
#endif

    if (mapped_data_ == nullptr)
    {
        stream_.open(path, std::ios::binary | std::ios::ate);
        if (!stream_.is_open())
        {
            error = "cannot open safetensors file " + path;
            return;
        }
        const auto size = stream_.tellg();
        if (size < 8)
        {
            error = "invalid safetensors file " + path;
            return;
        }
        file_size = static_cast<uint64_t>(size);
    }

    std::array<unsigned char, 8> prefix {};
    if (mapped_data_ != nullptr)
    {
        std::memcpy(prefix.data(), mapped_data_, prefix.size());
    }
    else
    {
        stream_.seekg(0);
        if (!stream_.read(reinterpret_cast<char*>(prefix.data()), prefix.size()))
        {
            error = "cannot read safetensors file " + path;
            return;
        }
    }
    uint64_t header_size = 0;
    for (size_t i = 0; i < prefix.size(); i++)
        header_size |= static_cast<uint64_t>(prefix[i]) << (i * 8);
    if (header_size > 100000000 || header_size + prefix.size() > file_size)
    {
        error = "invalid safetensors header in " + path;
        return;
    }
    const uint64_t data_offset = prefix.size() + header_size;
    std::string header(header_size, '\0');
    if (mapped_data_ != nullptr)
    {
        std::memcpy(header.data(), mapped_data_ + prefix.size(), header.size());
    }
    else
    {
        if (!stream_.read(header.data(), static_cast<std::streamsize>(header.size())))
        {
            error = "truncated safetensors header in " + path;
            return;
        }
    }

    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    if (!HeaderParser(error, header, path).parse(tensors, metadata, ranges, data_offset, file_size - data_offset))
        return;
    std::sort(ranges.begin(), ranges.end());
    uint64_t expected = 0;
    for (const auto& range : ranges)
    {
        if (range.first != expected)
        {
            error = "invalid safetensors tensor layout in " + path;
            return;
        }
        expected = range.second;
    }
    if (data_offset + expected != file_size || tensors.empty())
        error = "invalid safetensors payload in " + path;
}

SafeTensors::~SafeTensors()
{
#if defined(_WIN32)
    if (mapped_data_ != nullptr)
        UnmapViewOfFile(mapped_data_);
    if (map_object_handle_ != nullptr)
        CloseHandle(static_cast<HANDLE>(map_object_handle_));
    if (map_file_handle_ != nullptr)
        CloseHandle(static_cast<HANDLE>(map_file_handle_));
#elif defined(__linux__) || defined(__APPLE__)
    if (mapped_data_ != nullptr)
        munmap(const_cast<uint8_t*>(mapped_data_), static_cast<size_t>(mapped_size_));
    if (map_fd_ >= 0)
        close(map_fd_);
#endif
}

const SafeTensor* SafeTensors::tensor(std::string& error, const std::string& name) const
{
    const auto it = tensors.find(name);
    if (it != tensors.end())
        return &it->second;
    error = "missing tensor " + name + " in " + path_;
    return nullptr;
}

const SafeTensor* SafeTensors::tensor(std::string& error, const std::string& name, const std::vector<int>& shape) const
{
    const auto it = tensors.find(name);
    if (it != tensors.end() && it->second.shape == shape)
        return &it->second;
    error = "missing or incompatible tensor " + name + " in " + path_;
    return nullptr;
}

bool SafeTensors::read(const SafeTensor& tensor, uint64_t offset, size_t count, float* values) const
{
    if ((mapped_data_ == nullptr && !stream_.is_open()) || offset > tensor.elements || count > tensor.elements - offset)
        return false;
    if (count == 0)
        return true;

    const size_t stride = element_size(tensor.type);
    if (mapped_data_ != nullptr)
    {
        const uint8_t* src = mapped_data_ + tensor.offset + offset * stride;
        if (tensor.type == SafeTensor::F32)
        {
            std::memcpy(values, src, count * stride);
            return true;
        }
        if (tensor.type == SafeTensor::F16 || tensor.type == SafeTensor::BF16)
        {
            const uint16_t* packed = reinterpret_cast<const uint16_t*>(src);
            const bool is_f16 = (tensor.type == SafeTensor::F16);
#pragma omp parallel for schedule(static) if (count >= 65536)
            for (int64_t i = 0; i < static_cast<int64_t>(count); ++i)
                values[i] = is_f16 ? ncnn::float16_to_float32(packed[i])
                                   : ncnn::bfloat16_to_float32(packed[i]);
            return true;
        }
        if (tensor.type == SafeTensor::I8)
        {
            const int8_t* p = reinterpret_cast<const int8_t*>(src);
            for (size_t i = 0; i < count; ++i)
                values[i] = static_cast<float>(p[i]);
            return true;
        }
        if (tensor.type == SafeTensor::U8)
        {
            const uint8_t* p = src;
            for (size_t i = 0; i < count; ++i)
                values[i] = static_cast<float>(p[i]);
            return true;
        }
        if (tensor.type == SafeTensor::I64)
        {
            const int64_t* p = reinterpret_cast<const int64_t*>(src);
            for (size_t i = 0; i < count; ++i)
                values[i] = static_cast<float>(p[i]);
            return true;
        }
        return false;
    }

    stream_.clear();
    stream_.seekg(static_cast<std::streamoff>(tensor.offset + offset * stride));
    if (!stream_)
        return false;

    if (tensor.type == SafeTensor::F32)
        return static_cast<bool>(stream_.read(reinterpret_cast<char*>(values), static_cast<std::streamsize>(count * stride)));

    if (tensor.type == SafeTensor::F16 || tensor.type == SafeTensor::BF16)
    {
        std::array<uint16_t, 4096> packed {};
        for (size_t i = 0; i < count;)
        {
            const size_t n = std::min(packed.size(), count - i);
            if (!stream_.read(reinterpret_cast<char*>(packed.data()), static_cast<std::streamsize>(n * stride)))
                return false;
            for (size_t j = 0; j < n; j++)
                values[i + j] = tensor.type == SafeTensor::F16 ? ncnn::float16_to_float32(packed[j])
                                                               : ncnn::bfloat16_to_float32(packed[j]);
            i += n;
        }
        return true;
    }

    if (tensor.type == SafeTensor::I8)
        return read_and_convert_to_f32<int8_t>(stream_, count, values);
    if (tensor.type == SafeTensor::U8)
        return read_and_convert_to_f32<uint8_t>(stream_, count, values);
    if (tensor.type == SafeTensor::I64)
        return read_and_convert_to_f32<int64_t>(stream_, count, values);

    return false;
}

bool SafeTensors::read_bf16(const SafeTensor& tensor, uint64_t offset, size_t count, uint16_t* values) const
{
    if ((mapped_data_ == nullptr && !stream_.is_open()) || offset > tensor.elements || count > tensor.elements - offset)
        return false;
    if (count == 0)
        return true;

    if (tensor.type == SafeTensor::BF16)
    {
        if (mapped_data_ != nullptr)
        {
            std::memcpy(values, mapped_data_ + tensor.offset + offset * sizeof(uint16_t), count * sizeof(uint16_t));
            return true;
        }
        stream_.clear();
        stream_.seekg(static_cast<std::streamoff>(tensor.offset + offset * sizeof(uint16_t)));
        return static_cast<bool>(stream_.read(reinterpret_cast<char*>(values),
            static_cast<std::streamsize>(count * sizeof(uint16_t))));
    }

    std::array<float, 4096> chunk {};
    for (size_t i = 0; i < count;)
    {
        const size_t n = std::min(chunk.size(), count - i);
        if (!read(tensor, offset + i, n, chunk.data()))
            return false;
        for (size_t j = 0; j < n; j++)
            values[i + j] = ncnn::float32_to_bfloat16(chunk[j]);
        i += n;
    }
    return true;
}

bool SafeTensors::read_i64(const SafeTensor& tensor, uint64_t offset, size_t count, int64_t* values) const
{
    if (tensor.type != SafeTensor::I64)
        return false;
    return read_raw(tensor, offset, count, values);
}

bool SafeTensors::read_raw(const SafeTensor& tensor, uint64_t offset, size_t count, void* values) const
{
    if ((mapped_data_ == nullptr && !stream_.is_open()) || offset > tensor.elements || count > tensor.elements - offset)
        return false;
    if (count == 0)
        return true;

    const size_t stride = element_size(tensor.type);
    if (mapped_data_ != nullptr)
    {
        std::memcpy(values, mapped_data_ + tensor.offset + offset * stride, count * stride);
        return true;
    }
    stream_.clear();
    stream_.seekg(static_cast<std::streamoff>(tensor.offset + offset * stride));
    return static_cast<bool>(stream_.read(reinterpret_cast<char*>(values), static_cast<std::streamsize>(count * stride)));
}

ShardedSafeTensors::ShardedSafeTensors(std::string& error, const std::string& path, size_t max_cached_shards)
{
    load(error, path, max_cached_shards);
}

bool ShardedSafeTensors::load(std::string& error, const std::string& path, size_t max_cached_shards)
{
    shard_paths_.clear();
    tensor_to_shard_.clear();
    metadata_.clear();
    cache_.clear();
    max_cached_shards_ = max_cached_shards;

    const std::filesystem::path fs_path(path);
    if (fs_path.extension() == ".safetensors")
    {
        auto shard = std::make_unique<SafeTensors>(error, path);
        if (!error.empty())
            return false;
        shard_paths_.push_back(path);
        metadata_ = shard->metadata;
        for (const auto& kv : shard->tensors)
            tensor_to_shard_.emplace(kv.first, 0);
        cache_.emplace_front(0, std::move(shard));
        return true;
    }

    std::ifstream index_file(path, std::ios::binary | std::ios::ate);
    if (!index_file.is_open())
    {
        error = "cannot open safetensors index " + path;
        return false;
    }
    const auto size = index_file.tellg();
    if (size <= 0 || static_cast<uint64_t>(size) > 100000000)
    {
        error = "invalid safetensors index size in " + path;
        return false;
    }
    index_file.seekg(0);
    std::string json(static_cast<size_t>(size), '\0');
    if (!index_file.read(json.data(), static_cast<std::streamsize>(json.size())))
    {
        error = "cannot read safetensors index " + path;
        return false;
    }

    std::vector<std::pair<std::string, std::string>> weight_map;
    if (!IndexParser(error, json, path).parse(metadata_, weight_map))
        return false;
    if (weight_map.empty())
    {
        error = "empty weight_map in safetensors index " + path;
        return false;
    }

    const std::filesystem::path base_dir = fs_path.parent_path();
    std::unordered_map<std::string, size_t> shard_index_by_path;
    for (auto& entry : weight_map)
    {
        const std::string resolved = (base_dir / entry.second).string();
        auto it = shard_index_by_path.find(resolved);
        size_t shard_idx = 0;
        if (it == shard_index_by_path.end())
        {
            shard_idx = shard_paths_.size();
            shard_paths_.push_back(resolved);
            shard_index_by_path.emplace(resolved, shard_idx);
        }
        else
        {
            shard_idx = it->second;
        }
        tensor_to_shard_.insert_or_assign(std::move(entry.first), shard_idx);
    }
    return true;
}

void ShardedSafeTensors::set_max_cached_shards(size_t max_cached_shards)
{
    max_cached_shards_ = max_cached_shards;
    if (max_cached_shards_ > 0)
    {
        while (cache_.size() > max_cached_shards_)
            cache_.pop_back();
    }
}

void ShardedSafeTensors::evict_all()
{
    cache_.clear();
}

bool ShardedSafeTensors::has_tensor(const std::string& name) const
{
    return tensor_to_shard_.find(name) != tensor_to_shard_.end();
}

const SafeTensors* ShardedSafeTensors::get_shard(std::string& error, size_t shard_index) const
{
    for (auto it = cache_.begin(); it != cache_.end(); ++it)
    {
        if (it->first == shard_index)
        {
            if (it != cache_.begin())
                cache_.splice(cache_.begin(), cache_, it);
            return it->second.get();
        }
    }

    if (max_cached_shards_ > 0)
    {
        while (cache_.size() >= max_cached_shards_)
            cache_.pop_back();
    }

    auto shard = std::make_unique<SafeTensors>(error, shard_paths_[shard_index]);
    if (!error.empty())
        return nullptr;

    cache_.emplace_front(shard_index, std::move(shard));
    return cache_.front().second.get();
}

bool ShardedSafeTensors::tensor_info(const std::string& name, std::vector<int>& shape_out, SafeTensor::Type& type_out) const
{
    const auto map_it = tensor_to_shard_.find(name);
    if (map_it == tensor_to_shard_.end())
        return false;

    std::string error;
    const SafeTensors* shard = get_shard(error, map_it->second);
    if (!shard)
        return false;

    const auto it = shard->tensors.find(name);
    if (it == shard->tensors.end())
        return false;

    shape_out = it->second.shape;
    type_out = it->second.type;
    return true;
}

bool ShardedSafeTensors::read_f32(std::string& error, const std::string& name, std::vector<float>& out_vec) const
{
    const auto map_it = tensor_to_shard_.find(name);
    if (map_it == tensor_to_shard_.end())
    {
        error = "missing tensor: " + name;
        return false;
    }

    const SafeTensors* shard = get_shard(error, map_it->second);
    if (!shard)
        return false;

    const SafeTensor* t = shard->tensor(error, name);
    if (!t)
        return false;

    out_vec.resize(static_cast<size_t>(t->elements));
    if (!shard->read(*t, 0, out_vec.size(), out_vec.data()))
    {
        error = "failed to read tensor as F32: " + name;
        return false;
    }
    return true;
}

bool ShardedSafeTensors::read_bf16(std::string& error, const std::string& name, std::vector<uint16_t>& out_vec) const
{
    const auto map_it = tensor_to_shard_.find(name);
    if (map_it == tensor_to_shard_.end())
    {
        error = "missing tensor: " + name;
        return false;
    }

    const SafeTensors* shard = get_shard(error, map_it->second);
    if (!shard)
        return false;

    const SafeTensor* t = shard->tensor(error, name);
    if (!t)
        return false;

    out_vec.resize(static_cast<size_t>(t->elements));
    if (!shard->read_bf16(*t, 0, out_vec.size(), out_vec.data()))
    {
        error = "failed to read tensor as BF16: " + name;
        return false;
    }
    return true;
}

bool ShardedSafeTensors::read_i64(std::string& error, const std::string& name, std::vector<int64_t>& out_vec) const
{
    const auto map_it = tensor_to_shard_.find(name);
    if (map_it == tensor_to_shard_.end())
    {
        error = "missing tensor: " + name;
        return false;
    }

    const SafeTensors* shard = get_shard(error, map_it->second);
    if (!shard)
        return false;

    const SafeTensor* t = shard->tensor(error, name);
    if (!t)
        return false;

    out_vec.resize(static_cast<size_t>(t->elements));
    if (!shard->read_i64(*t, 0, out_vec.size(), out_vec.data()))
    {
        error = "failed to read tensor as I64: " + name;
        return false;
    }
    return true;
}
}
