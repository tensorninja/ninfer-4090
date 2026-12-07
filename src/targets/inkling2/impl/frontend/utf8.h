#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::targets::inkling2::frontend_internal {

struct Codepoint {
    std::uint32_t value = 0;
    std::size_t offset  = 0;
};

// The code points of well-formed UTF-8 text with their byte offsets. Throws
// std::invalid_argument naming `context` on malformed input.
void decode_utf8(std::string_view text, std::string_view context, std::vector<Codepoint>& out);

} // namespace ninfer::targets::inkling2::frontend_internal
