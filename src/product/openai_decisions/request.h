#pragma once

#include "ninfer/types.h"
#include "product/media_acquire/source.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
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

struct ImageSource {
    media_acquire::Source source;
    // The image_url's wire path, e.g. `input[2].content[0].image_url`.
    std::string param;
};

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

class RequestValidationError final : public std::runtime_error {
public:
    RequestValidationError(int status, std::string message, std::string param, std::string code);

    [[nodiscard]] int status() const noexcept { return status_; }

    [[nodiscard]] const std::string& param() const noexcept { return param_; }

    [[nodiscard]] const std::string& code() const noexcept { return code_; }

private:
    int status_;
    std::string param_;
    std::string code_;
};

[[nodiscard]] Request parse_request(std::string_view body);
[[nodiscard]] DecisionInput
to_decision_input(Input input, const std::function<OwnedMedia(const ImageSource&)>& acquire);
}
