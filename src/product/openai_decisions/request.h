#pragma once

#include "ninfer/types.h"
#include "product/openai_request/validation.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::product::openai_decisions {

enum class QuestionType : std::uint8_t { Predicate, Choice, Score };

struct QuestionMeta {
    QuestionType type = QuestionType::Predicate;
    std::optional<std::string> name;
    std::vector<nlohmann::ordered_json> choices;
    std::vector<std::string> labels;
};

using openai_request::ImageSource;

// A validated decision whose image parts carry no bytes yet; `images` holds their sources in
// DecisionInput's image order (state items and parts, then each question's instructions).
struct Input {
    DecisionInput decision;
    std::vector<ImageSource> images;
};

struct Request {
    std::string model;
    Input input;
    std::vector<QuestionMeta> questions;
};

[[nodiscard]] Request parse_request(std::string_view body);
[[nodiscard]] DecisionInput
to_decision_input(Input input, const std::function<OwnedMedia(const ImageSource&)>& acquire);
}
