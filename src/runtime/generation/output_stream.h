#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace ninfer::runtime::generation {

inline constexpr std::string_view kReplacementCharacter = "\xEF\xBF\xBD";

// Appends `bytes` decoded as UTF-8, one U+FFFD per maximal invalid subpart (Unicode's
// recommended substitution, as Rust's from_utf8_lossy and Python's errors="replace"). Unless
// `final`, an incomplete sequence at the end is left unconsumed so that the next bytes can
// complete it. Returns the number of bytes consumed.
std::size_t append_lossy_utf8(std::string_view bytes, bool final, std::string& out);

// Longest suffix of text which is a prefix of marker (proper prefix by default).
std::size_t longest_suffix_prefix(std::string_view text, std::string_view marker,
                                  bool allow_complete = false);
} // namespace ninfer::runtime::generation
