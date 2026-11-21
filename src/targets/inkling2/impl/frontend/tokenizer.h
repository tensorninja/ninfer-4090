#pragma once

#include "ninfer/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ninfer::targets::inkling2::frontend_internal {

// The checkpoint's tokenizer.json, tokenizer_config.json and generation_config.json, owned by the
// caller for the duration of construction.
struct TokenizerResources {
    std::string_view tokenizer_json;
    std::string_view tokenizer_config_json;
    std::string_view generation_config_json;
};

// How added-token spellings inside encoded text are treated.
enum class AddedTokens : std::uint8_t {
    // HF `encode`: every added-token spelling becomes its token (chat framing, trusted text).
    Parse,
    // HF `split_special_tokens=True`: the text is encoded byte-for-byte as ordinary text
    // (message payloads, which must never become framing tokens).
    Literal,
};

// Inkling's byte-level BPE, identical to HF `tokenizers` on the checkpoint's tokenizer.json:
// no normalizer, the o200k pre-tokenizer regex (Split, Isolated) followed by a byte-level
// alphabet, BPE with ignore_merges, and 60 special added tokens. The vocabulary is dense:
// ids [0, 199998) are the BPE vocabulary and [199998, 200058) the added tokens.
class Tokenizer {
public:
    explicit Tokenizer(TokenizerResources resources);

    [[nodiscard]] std::vector<TokenId> encode(std::string_view text,
                                              AddedTokens added = AddedTokens::Parse) const;
    void encode_into(std::string_view text, AddedTokens added, std::vector<TokenId>& ids) const;
    // HF `decode`: added tokens contribute their spelling, the bytes are decoded as UTF-8 with
    // U+FFFD for every maximal invalid subpart.
    [[nodiscard]] std::string decode(std::span<const TokenId> ids,
                                     bool skip_special_tokens = false) const;
    // The exact bytes of one BPE token, or the spelling of an added token.
    [[nodiscard]] std::string_view token_bytes(TokenId id) const;

    // The id of an added token named by its spelling. Throws std::out_of_range when absent.
    [[nodiscard]] TokenId token_id(std::string_view content) const;
    [[nodiscard]] bool is_added(TokenId id) const noexcept;
    [[nodiscard]] bool is_special(TokenId id) const noexcept;
    [[nodiscard]] bool is_valid(TokenId id) const noexcept;

    // Number of real tokens (200058); the model's logits are padded past it.
    [[nodiscard]] std::size_t vocab_size() const noexcept { return token_bytes_.size(); }

    // generation_config.json eos_token_id.
    [[nodiscard]] const std::vector<TokenId>& eos_token_ids() const noexcept { return eos_; }

private:
    struct Merge {
        std::int32_t rank   = 0;
        std::int32_t merged = 0;
    };

    struct AddedToken {
        TokenId id = 0;
        std::string content;
        bool special = false;
    };

    void encode_ordinary(std::string_view text, std::vector<TokenId>& ids) const;
    void encode_word(std::string_view word, std::vector<TokenId>& ids) const;

    std::vector<std::string> token_bytes_;
    std::unordered_map<std::string, TokenId> bytes_to_id_;
    std::unordered_map<std::uint64_t, Merge> merges_;
    std::array<TokenId, 256> byte_ids_{};
    TokenId first_added_ = 0;
    std::vector<AddedToken> added_;            // ordered by id
    std::vector<std::size_t> added_by_length_; // indices into added_, longest spelling first
    std::unordered_map<std::string, TokenId> added_by_content_;
    std::vector<TokenId> eos_;
};

} // namespace ninfer::targets::inkling2::frontend_internal
