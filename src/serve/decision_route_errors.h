#pragma once

// OpenAI-shaped errors of the Engine's decision route, which serves both /v1/decisions and
// /v1/embeddings: the input budget, an image's media failure, and a request error.

#include "ninfer/types.h"

#include <string>
#include <vector>

namespace ninfer::serve {

// 413 media_budget_exceeded or 400 invalid_media, naming the image's wire path in `params`.
[[noreturn]] void throw_decision_media_error(const DecisionMediaError& exception,
                                             const std::vector<std::string>& params);
// 400 context_length_exceeded on `instruction` for an embedding's instruction, else on `input`.
[[noreturn]] void throw_decision_input_error(const DecisionInputError& exception);
[[noreturn]] void throw_decision_request_error(const RequestError& exception);

} // namespace ninfer::serve
