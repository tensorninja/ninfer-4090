#pragma once

// Checks of a generation's token trace (GenerationResult::prompt_token_ids, generated_token_ids
// and generated_token_logprobs) shared by the real logprob tests of every family. Each returns an
// empty string when the trace holds, else what failed.

#include "ninfer/types.h"

#include <cmath>
#include <cstddef>
#include <string>

namespace ninfer::test {

struct TraceExpectation {
    bool token_ids = false; // the request asked for return_token_ids
    bool scored    = false; // the request asked for logprobs
    bool sampler   = false; // ... in sampler mode
    bool greedy    = false; // temperature <= 0
};

// The trace's shape and its agreement with the published entries: one finite score per committed
// token (every committed token was drawn from the scored distribution, so even a sampler score is
// finite), greedy sampler scores of exactly 0, and every published entry equal to the trace score
// of the token it names.
inline std::string check_token_trace(const GenerationResult& result, const TraceExpectation& e) {
    if (e.token_ids) {
        if (result.prompt_token_ids.empty() ||
            result.prompt_token_ids.size() != result.prompt.prompt_tokens) {
            return "prompt_token_ids holds " + std::to_string(result.prompt_token_ids.size()) +
                   " ids for a " + std::to_string(result.prompt.prompt_tokens) + "-token prompt";
        }
    } else if (!result.prompt_token_ids.empty()) {
        return "prompt_token_ids filled without return_token_ids";
    }
    const auto& ids    = result.generated_token_ids;
    const auto& scores = result.generated_token_logprobs;
    if (!e.scored) {
        return scores.empty() ? std::string() : "token scores filled without logprobs";
    }
    if (scores.size() != ids.size()) {
        return std::to_string(scores.size()) + " token scores for " + std::to_string(ids.size()) +
               " committed tokens";
    }
    for (std::size_t index = 0; index < scores.size(); ++index) {
        const float score = scores[index];
        if (!std::isfinite(score) || score > 1.0e-6F) {
            return "token " + std::to_string(index) + " scores " + std::to_string(score);
        }
        if (e.sampler && e.greedy && score != 0.0F) {
            return "greedy sampler-mode token " + std::to_string(index) + " scores " +
                   std::to_string(score);
        }
    }
    std::size_t position = 0;
    for (const TokenLogprob& entry : result.logprobs) {
        while (position < ids.size() && ids[position] != entry.id) { ++position; }
        if (position == ids.size()) { return "an entry names no committed token"; }
        if (entry.logprob != scores[position]) {
            return "entry for token " + std::to_string(position) + " scores " +
                   std::to_string(entry.logprob) + ", the trace " +
                   std::to_string(scores[position]);
        }
        ++position;
    }
    return {};
}

// `model` and `sampler` are one lane generated twice with the same tokens, scored in model mode
// with 20 alternatives and in sampler mode, at temperature 1 with no top-k, top-p or min-p. The
// sampler then draws from the model's 20 best tokens renormalized, so every sampler score is the
// model score minus the log of those 20 tokens' model mass.
inline std::string check_untruncated_sampler(const GenerationResult& model,
                                             const GenerationResult& sampler) {
    if (model.generated_token_ids != sampler.generated_token_ids) {
        return "the two scorings generated different tokens";
    }
    std::size_t position = 0;
    std::size_t checked  = 0;
    for (const TokenLogprob& entry : model.logprobs) {
        while (position < model.generated_token_ids.size() &&
               model.generated_token_ids[position] != entry.id) {
            ++position;
        }
        if (position == model.generated_token_ids.size()) { return "an entry names no token"; }
        if (entry.top.size() != 20) { return "the model-mode lane needs 20 alternatives"; }
        double mass   = 0.0;
        bool included = false;
        for (const TopLogprob& top : entry.top) {
            mass += std::exp(static_cast<double>(top.logprob));
            included = included || top.id == entry.id;
        }
        if (!included) {
            return "token " + std::to_string(position) + " was drawn outside the 20 candidates";
        }
        const double expected = static_cast<double>(entry.logprob) - std::log(mass);
        const double got      = sampler.generated_token_logprobs.at(position);
        if (std::abs(got - expected) > 2.0e-3) {
            return "sampler score " + std::to_string(got) + " of token " +
                   std::to_string(position) + ", expected " + std::to_string(expected);
        }
        ++checked;
        ++position;
    }
    return checked == 0 ? "no token was compared" : std::string();
}

} // namespace ninfer::test
