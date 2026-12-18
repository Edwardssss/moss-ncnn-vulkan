// SPDX-License-Identifier: Apache-2.0
// Byte-level BPE tokenizer for Qwen3.5 / Qwen2 tokenizer.json, adapted from h3-ncnn-vulkan.

#include "tokenizer.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

namespace moss
{
namespace
{
void append_utf8(std::string& out, uint32_t cp)
{
    if (cp < 0x80)
    {
        out += static_cast<char>(cp);
    }
    else if (cp < 0x800)
    {
        out += static_cast<char>((cp >> 6) | 0xC0);
        out += static_cast<char>((cp & 0x3F) | 0x80);
    }
    else if (cp < 0x10000)
    {
        out += static_cast<char>((cp >> 12) | 0xE0);
        out += static_cast<char>(((cp >> 6) & 0x3F) | 0x80);
        out += static_cast<char>((cp & 0x3F) | 0x80);
    }
    else
    {
        out += static_cast<char>((cp >> 18) | 0xF0);
        out += static_cast<char>(((cp >> 12) & 0x3F) | 0x80);
        out += static_cast<char>(((cp >> 6) & 0x3F) | 0x80);
        out += static_cast<char>((cp & 0x3F) | 0x80);
    }
}

class JsonCursor
{
public:
    explicit JsonCursor(const std::string& data)
        : data_(data)
    {
    }

    void skip_ws()
    {
        while (pos_ < data_.size())
        {
            const unsigned char c = static_cast<unsigned char>(data_[pos_]);
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r')
                ++pos_;
            else
                break;
        }
    }

    bool eof() const
    {
        return pos_ >= data_.size();
    }

    char peek()
    {
        skip_ws();
        return pos_ < data_.size() ? data_[pos_] : '\0';
    }

    bool consume(char expected)
    {
        skip_ws();
        if (pos_ >= data_.size() || data_[pos_] != expected)
            return false;
        ++pos_;
        return true;
    }

    bool parse_string(std::string& out, std::string& error)
    {
        skip_ws();
        if (pos_ >= data_.size() || data_[pos_] != '"')
        {
            error = "expected JSON string";
            return false;
        }
        ++pos_;
        out.clear();

        auto parse_hex4 = [&](uint32_t& value) -> bool {
            if (pos_ + 4 > data_.size())
                return false;
            value = 0;
            for (int i = 0; i < 4; ++i)
            {
                const char ch = data_[pos_++];
                value <<= 4;
                if (ch >= '0' && ch <= '9')
                    value |= static_cast<uint32_t>(ch - '0');
                else if (ch >= 'a' && ch <= 'f')
                    value |= static_cast<uint32_t>(ch - 'a' + 10);
                else if (ch >= 'A' && ch <= 'F')
                    value |= static_cast<uint32_t>(ch - 'A' + 10);
                else
                    return false;
            }
            return true;
        };

        while (pos_ < data_.size())
        {
            const char c = data_[pos_++];
            if (c == '"')
                return true;
            if (c != '\\')
            {
                out.push_back(c);
                continue;
            }
            if (pos_ >= data_.size())
            {
                error = "unterminated JSON escape";
                return false;
            }
            const char esc = data_[pos_++];
            switch (esc)
            {
            case '"':
                out.push_back('"');
                break;
            case '\\':
                out.push_back('\\');
                break;
            case '/':
                out.push_back('/');
                break;
            case 'b':
                out.push_back('\b');
                break;
            case 'f':
                out.push_back('\f');
                break;
            case 'n':
                out.push_back('\n');
                break;
            case 'r':
                out.push_back('\r');
                break;
            case 't':
                out.push_back('\t');
                break;
            case 'u':
            {
                uint32_t cp = 0;
                if (!parse_hex4(cp))
                {
                    error = "invalid \\u escape in JSON";
                    return false;
                }
                if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 2 <= data_.size() && data_[pos_] == '\\'
                    && data_[pos_ + 1] == 'u')
                {
                    const size_t saved = pos_;
                    pos_ += 2;
                    uint32_t low = 0;
                    if (parse_hex4(low) && low >= 0xDC00 && low <= 0xDFFF)
                    {
                        cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                    }
                    else
                    {
                        pos_ = saved;
                    }
                }
                append_utf8(out, cp);
                break;
            }
            default:
                error = "unknown JSON escape";
                return false;
            }
        }
        error = "unterminated JSON string";
        return false;
    }

    bool parse_int(int64_t& out, std::string& error)
    {
        skip_ws();
        if (pos_ >= data_.size())
        {
            error = "expected JSON integer";
            return false;
        }
        bool neg = false;
        if (data_[pos_] == '-')
        {
            neg = true;
            ++pos_;
        }
        if (pos_ >= data_.size() || data_[pos_] < '0' || data_[pos_] > '9')
        {
            error = "invalid JSON integer";
            return false;
        }
        uint64_t val = 0;
        while (pos_ < data_.size() && data_[pos_] >= '0' && data_[pos_] <= '9')
        {
            val = val * 10 + static_cast<uint64_t>(data_[pos_] - '0');
            ++pos_;
        }
        out = neg ? -static_cast<int64_t>(val) : static_cast<int64_t>(val);
        return true;
    }

    bool skip_value(std::string& error)
    {
        skip_ws();
        if (pos_ >= data_.size())
        {
            error = "unexpected EOF in JSON";
            return false;
        }
        const char c = data_[pos_];
        if (c == '"')
        {
            std::string dummy;
            return parse_string(dummy, error);
        }
        if (c == '{')
        {
            ++pos_;
            if (peek() == '}')
            {
                ++pos_;
                return true;
            }
            while (true)
            {
                std::string key;
                if (!parse_string(key, error) || !consume(':'))
                {
                    if (error.empty())
                        error = "expected ':' in JSON object";
                    return false;
                }
                if (!skip_value(error))
                    return false;
                if (consume(','))
                    continue;
                if (consume('}'))
                    return true;
                error = "expected ',' or '}' in JSON object";
                return false;
            }
        }
        if (c == '[')
        {
            ++pos_;
            if (peek() == ']')
            {
                ++pos_;
                return true;
            }
            while (true)
            {
                if (!skip_value(error))
                    return false;
                if (consume(','))
                    continue;
                if (consume(']'))
                    return true;
                error = "expected ',' or ']' in JSON array";
                return false;
            }
        }
        if (c == 't' && data_.compare(pos_, 4, "true") == 0)
        {
            pos_ += 4;
            return true;
        }
        if (c == 'f' && data_.compare(pos_, 5, "false") == 0)
        {
            pos_ += 5;
            return true;
        }
        if (c == 'n' && data_.compare(pos_, 4, "null") == 0)
        {
            pos_ += 4;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9'))
        {
            while (pos_ < data_.size())
            {
                const char n = data_[pos_];
                if ((n >= '0' && n <= '9') || n == '-' || n == '+' || n == '.' || n == 'e' || n == 'E')
                    ++pos_;
                else
                    break;
            }
            return true;
        }
        error = "unexpected character in JSON";
        return false;
    }

private:
    const std::string& data_;
    size_t pos_ = 0;
};
} // namespace

bool Tokenizer::is_ascii_space(unsigned char c)
{
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

bool Tokenizer::is_unicode_space(uint32_t cp)
{
    if (cp <= 0x7F)
        return is_ascii_space(static_cast<unsigned char>(cp));
    switch (cp)
    {
    case 0x00A0:
    case 0x1680:
    case 0x2000:
    case 0x2001:
    case 0x2002:
    case 0x2003:
    case 0x2004:
    case 0x2005:
    case 0x2006:
    case 0x2007:
    case 0x2008:
    case 0x2009:
    case 0x200A:
    case 0x2028:
    case 0x2029:
    case 0x202F:
    case 0x205F:
    case 0x3000:
        return true;
    default:
        return false;
    }
}

bool Tokenizer::next_utf8(const std::string& s, size_t& i, uint32_t& cp, size_t& cp_len)
{
    if (i >= s.size())
        return false;
    const unsigned char c0 = static_cast<unsigned char>(s[i]);
    if (c0 < 0x80)
    {
        cp = c0;
        cp_len = 1;
        ++i;
        return true;
    }
    if ((c0 >> 5) == 0x6)
    {
        if (i + 1 >= s.size())
            return false;
        const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
        if ((c1 & 0xC0) != 0x80)
            return false;
        cp = ((c0 & 0x1F) << 6) | (c1 & 0x3F);
        cp_len = 2;
        i += 2;
        return true;
    }
    if ((c0 >> 4) == 0xE)
    {
        if (i + 2 >= s.size())
            return false;
        const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
        const unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
        if (((c1 & 0xC0) != 0x80) || ((c2 & 0xC0) != 0x80))
            return false;
        cp = ((c0 & 0x0F) << 12) | ((c1 & 0x3F) << 6) | (c2 & 0x3F);
        cp_len = 3;
        i += 3;
        return true;
    }
    if ((c0 >> 3) == 0x1E)
    {
        if (i + 3 >= s.size())
            return false;
        const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
        const unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
        const unsigned char c3 = static_cast<unsigned char>(s[i + 3]);
        if (((c1 & 0xC0) != 0x80) || ((c2 & 0xC0) != 0x80) || ((c3 & 0xC0) != 0x80))
            return false;
        cp = ((c0 & 0x07) << 18) | ((c1 & 0x3F) << 12) | ((c2 & 0x3F) << 6) | (c3 & 0x3F);
        cp_len = 4;
        i += 4;
        return true;
    }
    return false;
}

std::vector<std::string> Tokenizer::utf8_chars(const std::string& s)
{
    std::vector<std::string> chars;
    chars.reserve(s.size());
    size_t i = 0;
    while (i < s.size())
    {
        const size_t start = i;
        uint32_t cp = 0;
        size_t cp_len = 0;
        if (!next_utf8(s, i, cp, cp_len))
            break;
        chars.emplace_back(s.substr(start, i - start));
    }
    return chars;
}

void Tokenizer::init_byte_maps()
{
    auto is_printable = [](int b) {
        return (b >= '!' && b <= '~')
            || (b >= 161 && b <= 172)
            || (b >= 174 && b <= 255);
    };

    int n = 0;
    for (int b = 0; b < 256; ++b)
    {
        if (is_printable(b))
        {
            byte_encoder_[b] = static_cast<uint32_t>(b);
        }
        else
        {
            byte_encoder_[b] = static_cast<uint32_t>(256 + n);
            n++;
        }
    }
}

std::string Tokenizer::byte_encode(const std::string& text) const
{
    std::string out;
    out.reserve(text.size() * 2);
    for (unsigned char b : text)
        append_utf8(out, byte_encoder_[b]);
    return out;
}

std::vector<std::string> Tokenizer::pretokenize_byte_level(const std::string& text)
{
    auto is_letter = [](uint32_t cp) {
        return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z') || (cp >= 0x00c0 && cp <= 0x02ff)
            || (cp >= 0x0370 && cp <= 0x052f) || (cp >= 0x1e00 && cp <= 0x1eff) || (cp >= 0x3040 && cp <= 0x30ff)
            || (cp >= 0x3400 && cp <= 0x4dbf) || (cp >= 0x4e00 && cp <= 0x9fff) || (cp >= 0xa000 && cp <= 0xa4cf)
            || (cp >= 0xac00 && cp <= 0xd7af) || (cp >= 0xf900 && cp <= 0xfaff) || (cp >= 0x10000 && cp <= 0x1efff);
    };
    auto is_number = [](uint32_t cp) {
        return (cp >= '0' && cp <= '9') || (cp >= 0x0660 && cp <= 0x0669) || (cp >= 0x06f0 && cp <= 0x06f9)
            || (cp >= 0x0966 && cp <= 0x096f) || (cp >= 0xff10 && cp <= 0xff19);
    };
    auto is_newline = [](uint32_t cp) { return cp == '\r' || cp == '\n'; };
    auto lower_ascii = [](char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; };
    auto next_cp = [&](size_t p, uint32_t& cp, size_t& end) {
        size_t q = p;
        size_t len = 0;
        if (!next_utf8(text, q, cp, len))
            return false;
        end = q;
        return true;
    };
    auto append_range = [&](std::vector<std::string>& out, size_t a, size_t b) {
        if (b > a)
            out.emplace_back(text.substr(a, b - a));
    };

    std::vector<std::string> out;
    size_t pos = 0;
    while (pos < text.size())
    {
        bool contraction = false;
        if (text[pos] == '\'')
        {
            static const char* suffixes[] = { "'s", "'t", "'re", "'ve", "'m", "'ll", "'d" };
            for (const char* suffix : suffixes)
            {
                const size_t n = std::strlen(suffix);
                if (pos + n > text.size())
                    continue;
                bool match = true;
                for (size_t i = 0; i < n; i++)
                {
                    if (lower_ascii(text[pos + i]) != lower_ascii(suffix[i]))
                        match = false;
                }
                if (match)
                {
                    append_range(out, pos, pos + n);
                    pos += n;
                    contraction = true;
                    break;
                }
            }
        }
        if (contraction)
            continue;

        uint32_t cp = 0;
        size_t next = pos;
        if (!next_cp(pos, cp, next))
            break;

        // [^\r\n\p{L}\p{N}]?\p{L}+
        uint32_t qcp = cp;
        size_t qnext = next;
        if (!is_newline(cp) && !is_letter(cp) && !is_number(cp))
        {
            size_t after = qnext;
            uint32_t next_letter = 0;
            if (next_cp(qnext, next_letter, after) && is_letter(next_letter))
            {
                qcp = next_letter;
                qnext = after;
            }
        }
        if (is_letter(qcp))
        {
            size_t end = qnext;
            while (end < text.size())
            {
                uint32_t c = 0;
                size_t e = end;
                if (!next_cp(end, c, e) || !is_letter(c))
                    break;
                end = e;
            }
            append_range(out, pos, end);
            pos = end;
            continue;
        }

        // \p{N}
        if (is_number(cp))
        {
            append_range(out, pos, next);
            pos = next;
            continue;
        }

        //  ?[^\s\p{L}\p{N}]+[\r\n]*
        const size_t punct_begin = pos;
        size_t punct = pos;
        if (cp == ' ')
        {
            uint32_t after_space = 0;
            size_t after = next;
            if (next_cp(next, after_space, after) && !is_unicode_space(after_space) && !is_letter(after_space)
                && !is_number(after_space))
                punct = next;
        }
        uint32_t pc = 0;
        size_t pe = punct;
        if (next_cp(punct, pc, pe) && !is_unicode_space(pc) && !is_letter(pc) && !is_number(pc) && !is_newline(pc))
        {
            size_t end = pe;
            while (end < text.size())
            {
                uint32_t c = 0;
                size_t e = end;
                if (!next_cp(end, c, e) || is_unicode_space(c) || is_letter(c) || is_number(c) || is_newline(c))
                    break;
                end = e;
            }
            while (end < text.size())
            {
                uint32_t c = 0;
                size_t e = end;
                if (!next_cp(end, c, e) || !is_newline(c))
                    break;
                end = e;
            }
            append_range(out, punct_begin, end);
            pos = end;
            continue;
        }

        // \s*[\r\n]+|\s+(?!\S)|\s+
        if (is_unicode_space(cp))
        {
            size_t end = pos;
            size_t last_start = pos;
            bool has_newline = false;
            size_t last_newline_end = pos;
            while (end < text.size())
            {
                uint32_t c = 0;
                size_t e = end;
                if (!next_cp(end, c, e) || !is_unicode_space(c))
                    break;
                last_start = end;
                if (is_newline(c))
                {
                    has_newline = true;
                    last_newline_end = e;
                }
                end = e;
            }
            if (has_newline)
            {
                end = last_newline_end;
            }
            else if (end < text.size() && last_start > pos)
            {
                // Leave a single space before a non-number token so " ?..." rules can attach it.
                uint32_t next_non_ws = 0;
                size_t dummy = end;
                if (next_cp(end, next_non_ws, dummy) && !is_number(next_non_ws) && text[last_start] == ' ')
                    end = last_start;
            }
            append_range(out, pos, end);
            pos = end;
            continue;
        }

        append_range(out, pos, next);
        pos = next;
    }
    return out;
}

std::string Tokenizer::pair_key(const std::string& a, const std::string& b)
{
    std::string key;
    key.reserve(a.size() + 1 + b.size());
    key.append(a);
    key.push_back('\t');
    key.append(b);
    return key;
}

std::string Tokenizer::trim_whitespace(const std::string& s)
{
    size_t start = 0;
    while (start < s.size() && is_ascii_space(static_cast<unsigned char>(s[start])))
        ++start;
    size_t end = s.size();
    while (end > start && is_ascii_space(static_cast<unsigned char>(s[end - 1])))
        --end;
    return s.substr(start, end - start);
}

std::vector<std::string> Tokenizer::bpe_for_piece(const std::string& piece) const
{
    std::vector<std::string> symbols = utf8_chars(piece);
    if (symbols.size() <= 1)
        return symbols;

    while (symbols.size() >= 2)
    {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        int best_i = -1;

        for (int i = 0; i + 1 < static_cast<int>(symbols.size()); ++i)
        {
            const std::string key = pair_key(symbols[i], symbols[i + 1]);
            const auto it = merges_rank_.find(key);
            if (it != merges_rank_.end() && it->second < best_rank)
            {
                best_rank = it->second;
                best_i = i;
            }
        }
        if (best_i < 0)
            break;

        symbols[best_i] += symbols[best_i + 1];
        symbols.erase(symbols.begin() + best_i + 1);
    }
    return symbols;
}

bool Tokenizer::load(std::string& error, const std::string& model_dir)
{
    loaded_ = false;
    token_to_id_.clear();
    merges_rank_.clear();
    additional_tokens_.clear();

    std::string json_path = model_dir + "/tokenizer/tokenizer.json";
    std::ifstream file(json_path, std::ios::binary);
    if (!file)
    {
        json_path = model_dir + "/tokenizer.json";
        file.open(json_path, std::ios::binary);
    }
    if (!file)
    {
        error = "cannot open tokenizer.json under " + model_dir;
        return false;
    }

    std::ostringstream buffer;
    buffer << file.rdbuf();
    const std::string content = buffer.str();

    JsonCursor cursor(content);
    if (!cursor.consume('{'))
    {
        error = "invalid JSON root in " + json_path;
        return false;
    }

    bool got_vocab = false;
    bool got_merges = false;

    if (cursor.peek() != '}')
    {
        while (true)
        {
            std::string root_key;
            if (!cursor.parse_string(root_key, error) || !cursor.consume(':'))
            {
                if (error.empty())
                    error = "expected ':' in " + json_path;
                return false;
            }

            if (root_key == "added_tokens")
            {
                if (!cursor.consume('['))
                {
                    error = "expected array for added_tokens in " + json_path;
                    return false;
                }
                if (!cursor.consume(']'))
                {
                    while (true)
                    {
                        if (!cursor.consume('{'))
                        {
                            error = "expected object in added_tokens";
                            return false;
                        }
                        int64_t id = -1;
                        std::string tok;
                        bool has_id = false;
                        bool has_content = false;
                        if (cursor.peek() != '}')
                        {
                            while (true)
                            {
                                std::string k;
                                if (!cursor.parse_string(k, error) || !cursor.consume(':'))
                                    return false;
                                if (k == "id")
                                {
                                    if (!cursor.parse_int(id, error))
                                        return false;
                                    has_id = true;
                                }
                                else if (k == "content")
                                {
                                    if (!cursor.parse_string(tok, error))
                                        return false;
                                    has_content = true;
                                }
                                else
                                {
                                    if (!cursor.skip_value(error))
                                        return false;
                                }
                                if (cursor.consume(','))
                                    continue;
                                if (cursor.consume('}'))
                                    break;
                                error = "expected ',' or '}' in added_tokens item";
                                return false;
                            }
                        }
                        else
                        {
                            cursor.consume('}');
                        }
                        if (has_id && has_content)
                        {
                            const int32_t tid = static_cast<int32_t>(id);
                            token_to_id_[tok] = tid;
                            additional_tokens_.emplace_back(tok, tid);
                        }
                        if (cursor.consume(','))
                            continue;
                        if (cursor.consume(']'))
                            break;
                        error = "expected ',' or ']' in added_tokens";
                        return false;
                    }
                }
            }
            else if (root_key == "model")
            {
                if (!cursor.consume('{'))
                {
                    error = "expected object for model in " + json_path;
                    return false;
                }
                if (cursor.peek() != '}')
                {
                    while (true)
                    {
                        std::string mk;
                        if (!cursor.parse_string(mk, error) || !cursor.consume(':'))
                            return false;
                        if (mk == "vocab")
                        {
                            if (!cursor.consume('{'))
                            {
                                error = "expected object for model.vocab";
                                return false;
                            }
                            token_to_id_.reserve(260000);
                            if (cursor.peek() != '}')
                            {
                                while (true)
                                {
                                    std::string tok;
                                    int64_t tid = 0;
                                    if (!cursor.parse_string(tok, error) || !cursor.consume(':')
                                        || !cursor.parse_int(tid, error))
                                        return false;
                                    token_to_id_[tok] = static_cast<int32_t>(tid);
                                    if (cursor.consume(','))
                                        continue;
                                    if (cursor.consume('}'))
                                        break;
                                    error = "expected ',' or '}' in model.vocab";
                                    return false;
                                }
                            }
                            else
                            {
                                cursor.consume('}');
                            }
                            got_vocab = true;
                        }
                        else if (mk == "merges")
                        {
                            if (!cursor.consume('['))
                            {
                                error = "expected array for model.merges";
                                return false;
                            }
                            merges_rank_.reserve(260000);
                            int32_t rank = 0;
                            if (cursor.peek() != ']')
                            {
                                while (true)
                                {
                                    if (cursor.peek() == '[')
                                    {
                                        cursor.consume('[');
                                        std::string a;
                                        std::string b;
                                        if (!cursor.parse_string(a, error) || !cursor.consume(',')
                                            || !cursor.parse_string(b, error) || !cursor.consume(']'))
                                        {
                                            if (error.empty())
                                                error = "invalid pair in model.merges";
                                            return false;
                                        }
                                        merges_rank_.emplace(pair_key(a, b), rank++);
                                    }
                                    else
                                    {
                                        std::string line;
                                        if (!cursor.parse_string(line, error))
                                            return false;
                                        const size_t sp = line.find(' ');
                                        if (sp == std::string::npos || sp == 0 || sp + 1 == line.size())
                                        {
                                            error = "invalid merge string in model.merges";
                                            return false;
                                        }
                                        merges_rank_.emplace(
                                            pair_key(line.substr(0, sp), line.substr(sp + 1)), rank++);
                                    }
                                    if (cursor.consume(','))
                                        continue;
                                    if (cursor.consume(']'))
                                        break;
                                    error = "expected ',' or ']' in model.merges";
                                    return false;
                                }
                            }
                            else
                            {
                                cursor.consume(']');
                            }
                            got_merges = true;
                        }
                        else
                        {
                            if (!cursor.skip_value(error))
                                return false;
                        }
                        if (cursor.consume(','))
                            continue;
                        if (cursor.consume('}'))
                            break;
                        error = "expected ',' or '}' in model";
                        return false;
                    }
                }
                else
                {
                    cursor.consume('}');
                }
            }
            else
            {
                if (!cursor.skip_value(error))
                    return false;
            }

            if (cursor.consume(','))
                continue;
            if (cursor.consume('}'))
                break;
            error = "expected ',' or '}' in " + json_path;
            return false;
        }
    }

    if (!got_vocab || !got_merges || token_to_id_.empty() || merges_rank_.empty())
    {
        error = "incomplete BPE vocabulary or merges in " + json_path;
        return false;
    }

    std::stable_sort(additional_tokens_.begin(), additional_tokens_.end(),
        [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    init_byte_maps();
    loaded_ = true;
    return true;
}

int32_t Tokenizer::token_id(const std::string& token) const
{
    const auto it = token_to_id_.find(token);
    return it == token_to_id_.end() ? -1 : it->second;
}

bool Tokenizer::is_loaded() const
{
    return loaded_;
}

bool Tokenizer::encode(std::string& error, const std::string& text, std::vector<int32_t>& token_ids) const
{
    if (!loaded_)
    {
        error = "tokenizer is not loaded";
        return false;
    }

    token_ids.clear();
    token_ids.reserve(text.size() / 2 + 8);

    const auto append_text = [&](size_t start, size_t length) -> bool {
        if (length == 0)
            return true;
        for (const auto& piece : pretokenize_byte_level(text.substr(start, length)))
        {
            for (const auto& token : bpe_for_piece(byte_encode(piece)))
            {
                const int32_t id = token_id(token);
                if (id < 0)
                {
                    error = "token missing from Qwen3.5 vocabulary: " + token;
                    return false;
                }
                token_ids.push_back(id);
            }
        }
        return true;
    };

    size_t start = 0;
    for (size_t i = 0; i < text.size();)
    {
        const auto match = std::find_if(additional_tokens_.begin(), additional_tokens_.end(),
            [&](const auto& item) { return text.compare(i, item.first.size(), item.first) == 0; });
        if (match == additional_tokens_.end())
        {
            ++i;
            continue;
        }
        if (!append_text(start, i - start))
            return false;
        token_ids.push_back(match->second);
        i += match->first.size();
        start = i;
    }

    return append_text(start, text.size() - start);
}

bool Tokenizer::encode_chat(std::string& error, const std::string& prompt, bool enable_thinking,
    std::vector<int32_t>& token_ids, int max_length) const
{
    const std::string trimmed = trim_whitespace(prompt);
    std::string formatted;
    formatted.reserve(trimmed.size() + 64);
    formatted += "<|im_start|>user\n";
    formatted += trimmed;
    formatted += "<|im_end|>\n<|im_start|>assistant\n";
    formatted += enable_thinking ? "<think>\n" : "<think>\n\n</think>\n\n";

    if (!encode(error, formatted, token_ids))
        return false;

    if (max_length > 0 && token_ids.size() > static_cast<size_t>(max_length))
        token_ids.resize(static_cast<size_t>(max_length));
    return true;
}
}
