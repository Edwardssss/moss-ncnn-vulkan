// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace moss
{
class Tokenizer
{
public:
    bool load(std::string& error, const std::string& model_dir);
    bool encode(std::string& error, const std::string& text, std::vector<int32_t>& token_ids) const;
    bool encode_chat(std::string& error, const std::string& prompt, bool enable_thinking,
        std::vector<int32_t>& token_ids, int max_length = 4096) const;

    int32_t token_id(const std::string& token) const;
    bool is_loaded() const;

private:
    static bool is_ascii_space(unsigned char c);
    static bool is_unicode_space(uint32_t cp);
    static bool next_utf8(const std::string& s, size_t& i, uint32_t& cp, size_t& cp_len);
    static std::vector<std::string> utf8_chars(const std::string& s);
    static std::vector<std::string> pretokenize_byte_level(const std::string& text);
    static std::string pair_key(const std::string& a, const std::string& b);
    static std::string trim_whitespace(const std::string& s);

    void init_byte_maps();
    std::string byte_encode(const std::string& text) const;
    std::vector<std::string> bpe_for_piece(const std::string& piece) const;

    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int32_t> merges_rank_;
    std::vector<std::pair<std::string, int32_t>> additional_tokens_;
    std::array<uint32_t, 256> byte_encoder_ {};
    bool loaded_ = false;
};
}
