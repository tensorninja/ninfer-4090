#include "targets/inkling2/impl/frontend/utf8.h"

#include <stdexcept>
#include <utf8proc/utf8proc.h>

namespace ninfer::targets::inkling2::frontend_internal {
void decode_utf8(std::string_view text, std::string_view context, std::vector<Codepoint>& out) {
    out.clear();
    out.reserve(text.size());
    std::size_t offset = 0;
    while (offset < text.size()) {
        utf8proc_int32_t value;
        const auto length =
            utf8proc_iterate(reinterpret_cast<const unsigned char*>(text.data() + offset),
                             text.size() - offset, &value);
        if (length < 0) {
            throw std::invalid_argument("invalid UTF-8 in " + std::string(context) + " at byte " +
                                        std::to_string(offset));
        }
        out.push_back({static_cast<std::uint32_t>(value), offset});
        offset += static_cast<std::size_t>(length);
    }
}
} // namespace ninfer::targets::inkling2::frontend_internal
