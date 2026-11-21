#include "targets/inkling2/impl/frontend/utf8.h"

#include <stdexcept>

namespace ninfer::targets::inkling2::frontend_internal {
namespace {

// The sequence starting at one byte: its expected length from the lead byte, and how many of
// its bytes form a valid prefix. A complete sequence has matched == length.
struct SequenceScan {
    std::size_t length  = 0; // expected length, 0 for an invalid lead
    std::size_t matched = 0; // bytes that form a valid prefix
};

SequenceScan scan(std::string_view bytes, std::size_t offset) noexcept {
    const auto lead = static_cast<unsigned char>(bytes[offset]);
    SequenceScan result;
    // The second byte's range; every later byte is 0x80..0xBF. The narrowed ranges exclude
    // overlong forms (E0, F0), surrogates (ED), and code points past U+10FFFF (F4).
    unsigned char lower = 0x80U;
    unsigned char upper = 0xBFU;
    if (lead <= 0x7FU) {
        result.length = 1;
    } else if (lead >= 0xC2U && lead <= 0xDFU) {
        result.length = 2;
    } else if (lead >= 0xE0U && lead <= 0xEFU) {
        result.length = 3;
        if (lead == 0xE0U) { lower = 0xA0U; }
        if (lead == 0xEDU) { upper = 0x9FU; }
    } else if (lead >= 0xF0U && lead <= 0xF4U) {
        result.length = 4;
        if (lead == 0xF0U) { lower = 0x90U; }
        if (lead == 0xF4U) { upper = 0x8FU; }
    } else {
        return result;
    }
    result.matched = 1;
    while (result.matched < result.length && offset + result.matched < bytes.size()) {
        const auto next = static_cast<unsigned char>(bytes[offset + result.matched]);
        if (next < lower || next > upper) { break; }
        lower = 0x80U;
        upper = 0xBFU;
        ++result.matched;
    }
    return result;
}

} // namespace

std::size_t append_lossy_utf8(std::string_view bytes, bool final, std::string& out) {
    std::size_t offset = 0;
    while (offset < bytes.size()) {
        const SequenceScan sequence = scan(bytes, offset);
        if (sequence.length == 0) {
            out.append(kReplacementCharacter);
            ++offset;
            continue;
        }
        if (sequence.matched == sequence.length) {
            out.append(bytes.substr(offset, sequence.length));
        } else if (offset + sequence.matched == bytes.size() && !final) {
            break;
        } else {
            // The byte that broke the sequence is not consumed: it starts the next one.
            out.append(kReplacementCharacter);
        }
        offset += sequence.matched;
    }
    return offset;
}

void decode_utf8(std::string_view text, std::string_view context, std::vector<Codepoint>& out) {
    out.clear();
    out.reserve(text.size());
    std::size_t offset = 0;
    while (offset < text.size()) {
        const SequenceScan sequence = scan(text, offset);
        if (sequence.length == 0 || sequence.matched != sequence.length) {
            throw std::invalid_argument("invalid UTF-8 in " + std::string(context) + " at byte " +
                                        std::to_string(offset));
        }
        std::uint32_t value = static_cast<unsigned char>(text[offset]);
        if (sequence.length > 1) {
            value &= 0x7FU >> sequence.length;
            for (std::size_t i = 1; i < sequence.length; ++i) {
                value = (value << 6U) | (static_cast<unsigned char>(text[offset + i]) & 0x3FU);
            }
        }
        out.push_back({value, offset});
        offset += sequence.length;
    }
}

} // namespace ninfer::targets::inkling2::frontend_internal
