#include "serve/openai_decisions_service.h"

#include "product/openai_decisions/answers.h"
#include "serve/decision_route_errors.h"
#include "serve/request.h"

#include <chrono>
#include <utility>

namespace ninfer::serve {

OpenAIDecisionsService::OpenAIDecisionsService(GenerationService& generation,
                                               const AdapterModels& models)
    : generation_(generation), models_(models) {}

PreparedOpenAIDecision OpenAIDecisionsService::prepare(std::string_view body,
                                                       std::function<bool()> is_cancelled) const {
    namespace oa        = product::openai_decisions;
    const auto received = std::chrono::steady_clock::now();
    oa::Request request;
    try {
        request = oa::parse_request(body);
    } catch (const product::openai_request::RequestValidationError& error) {
        throw ApiException({.status  = error.status(),
                            .type    = "invalid_request_error",
                            .message = error.what(),
                            .param   = error.param(),
                            .code    = error.code()});
    }
    const LoraAdapterInfo* adapter = models_.find(request.model);
    if (adapter == nullptr) {
        throw ApiException({.status  = 404,
                            .type    = "invalid_request_error",
                            .message = "decision model '" + request.model + "' not found",
                            .param   = "model",
                            .code    = "model_not_found"});
    }
    PreparedOpenAIDecision prepared;
    prepared.model     = adapter->name;
    prepared.questions = std::move(request.questions);
    prepared.image_params.reserve(request.input.images.size());
    for (const auto& image : request.input.images) { prepared.image_params.push_back(image.param); }
    const double parse_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - received).count();
    try {
        prepared.decision = generation_.prepare_decision(std::move(request.input), adapter->name,
                                                         std::move(is_cancelled));
    } catch (const DecisionMediaError& error) {
        throw_decision_media_error(error, prepared.image_params);
    } catch (const DecisionInputError& error) {
        throw_decision_input_error(error);
    } catch (const RequestError& error) { throw_decision_request_error(error); }
    prepared.decision.prepare_seconds += parse_seconds;
    return prepared;
}

OpenAIDecisionOutcome OpenAIDecisionsService::run(PreparedOpenAIDecision& prepared,
                                                  std::function<bool()> is_cancelled) {
    OpenAIDecisionOutcome outcome;
    try {
        outcome.result = generation_.decide(prepared.decision, std::move(is_cancelled));
    } catch (const DecisionMediaError& error) {
        throw_decision_media_error(error, prepared.image_params);
    } catch (const DecisionInputError& error) {
        throw_decision_input_error(error);
    } catch (const RequestError& error) { throw_decision_request_error(error); }
    outcome.body = product::openai_decisions::response_body(prepared.model, outcome.result,
                                                            prepared.questions);
    return outcome;
}

} // namespace ninfer::serve
