// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <list>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace moss
{
struct SafeTensor
{
    std::vector<int> shape;
    uint64_t offset = 0;
    uint64_t elements = 0;
    enum Type
    {
        F32,
        F16,
        BF16,
        I8,
        U8,
        I64
    } type = F32;
};

class SafeTensors
{
public:
    SafeTensors(std::string& error, const std::string& path);
    ~SafeTensors();
    SafeTensors(const SafeTensors&) = delete;
    SafeTensors& operator=(const SafeTensors&) = delete;

    const SafeTensor* tensor(std::string& error, const std::string& name) const;
    const SafeTensor* tensor(std::string& error, const std::string& name, const std::vector<int>& shape) const;
    bool read(const SafeTensor& tensor, uint64_t offset, size_t count, float* values) const;
    bool read_bf16(const SafeTensor& tensor, uint64_t offset, size_t count, uint16_t* values) const;
    bool read_i64(const SafeTensor& tensor, uint64_t offset, size_t count, int64_t* values) const;
    bool read_raw(const SafeTensor& tensor, uint64_t offset, size_t count, void* values) const;

    std::map<std::string, SafeTensor> tensors;
    std::map<std::string, std::string> metadata;

private:
    std::string path_;
    mutable std::ifstream stream_;
    const uint8_t* mapped_data_ = nullptr;
    uint64_t mapped_size_ = 0;
    void* map_file_handle_ = nullptr;
    void* map_object_handle_ = nullptr;
    int map_fd_ = -1;
};

class ShardedSafeTensors
{
public:
    ShardedSafeTensors() = default;
    ShardedSafeTensors(std::string& error, const std::string& path, size_t max_cached_shards = 2);

    bool load(std::string& error, const std::string& path, size_t max_cached_shards = 2);
    void set_max_cached_shards(size_t max_cached_shards);
    void evict_all();

    bool has_tensor(const std::string& name) const;
    bool tensor_info(const std::string& name, std::vector<int>& shape_out, SafeTensor::Type& type_out) const;
    bool read_f32(std::string& error, const std::string& name, std::vector<float>& out_vec) const;
    bool read_bf16(std::string& error, const std::string& name, std::vector<uint16_t>& out_vec) const;
    bool read_i64(std::string& error, const std::string& name, std::vector<int64_t>& out_vec) const;

    const std::map<std::string, std::string>& metadata() const { return metadata_; }
    size_t shard_count() const { return shard_paths_.size(); }
    size_t cached_shard_count() const { return cache_.size(); }

private:
    const SafeTensors* get_shard(std::string& error, size_t shard_index) const;

    std::vector<std::string> shard_paths_;
    std::unordered_map<std::string, size_t> tensor_to_shard_;
    std::map<std::string, std::string> metadata_;
    size_t max_cached_shards_ = 2;
    mutable std::list<std::pair<size_t, std::unique_ptr<SafeTensors>>> cache_;
};
}
