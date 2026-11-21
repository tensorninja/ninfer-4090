#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::targets::inkling2::frontend_internal {

inline constexpr std::string_view kReplacementCharacter = "\xEF\xBF\xBD";

// Appends `bytes` decoded as UTF-8, one U+FFFD per maximal invalid subpart (Unicode's
// recommended substitution, as Rust's from_utf8_lossy and Python's errors="replace"). Unless
// `final`, an incomplete sequence at the end is left unconsumed so that the next bytes can
// complete it. Returns the number of bytes consumed.
std::size_t append_lossy_utf8(std::string_view bytes, bool final, std::string& out);

struct Codepoint {
    std::uint32_t value = 0;
    std::size_t offset  = 0;
};

// The code points of well-formed UTF-8 text with their byte offsets. Throws
// std::invalid_argument naming `context` on malformed input.
void decode_utf8(std::string_view text, std::string_view context, std::vector<Codepoint>& out);

} // namespace ninfer::targets::inkling2::frontend_internal
