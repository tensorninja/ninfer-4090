#pragma once

#include "text/python_json.h"

#include <string_view>

namespace ninfer::targets::muse_glimmer::tools {

using text::pyjson::Value;

inline const Value& field(const Value& object, std::string_view name) {
    static const Value missing;
    const auto* value = object.find(name);
    return value ? *value : missing;
}

inline const Value& function(const Value& tool) {
    const auto* fn = tool.find("function");
    return fn ? *fn : tool;
}

} // namespace ninfer::targets::muse_glimmer::tools
