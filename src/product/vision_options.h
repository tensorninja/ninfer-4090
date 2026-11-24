#pragma once

#include "ninfer/types.h"

#include <stdexcept>
#include <string_view>

namespace ninfer::product {

inline VisionMode parse_vision_mode(std::string_view value) {
    if (value == "off") { return VisionMode::Off; }
    if (value == "on") { return VisionMode::On; }
    if (value == "dynamic") { return VisionMode::Dynamic; }
    throw std::invalid_argument("--vision expects off, on or dynamic");
}

inline const char* vision_mode_name(VisionMode mode) {
    switch (mode) {
    case VisionMode::Auto:
        return "auto";
    case VisionMode::Off:
        return "off";
    case VisionMode::On:
        return "on";
    case VisionMode::Dynamic:
        return "dynamic";
    }
    throw std::logic_error("unknown Vision mode");
}

} // namespace ninfer::product
