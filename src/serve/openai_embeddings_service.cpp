#include "serve/openai_embeddings_service.h"

#include "product/openai_embeddings/response.h"
#include "serve/decision_route_errors.h"
#include "serve/request.h"

#include <algorithm>
#include <chrono>
#include <utility>

namespace ninfer::serve {

OpenAIEmbeddingsService::OpenAIEmbeddingsService(GenerationService& generation,
                                                 std::vector<std::string> other_models)
    : generation_(generation), other_models_(std::move(other_models)) {}

PreparedOpenAIEmbedding OpenAIEmbeddingsService::prepare(std::string_view body,
                                                         std::function<bool()> is_cancelled) const {
    namespace oe        = product::openai_embeddings;
    const auto received = std::chrono::steady_clock::now();
    PreparedOpenAIEmbedding prepared;
    oe::Request request;
    const AdapterModels current(generation_.load_summary().lora_adapters,
                                LoraAdapterKind::Embedding);
    const LoraAdapterInfo* adapter = nullptr;
    try {
        request = oe::parse_request(body);
        adapter = current.find(request.model);
        if (adapter == nullptr) {
            const bool elsewhere = std::find(other_models_.begin(), other_models_.end(),
                                             request.model) != other_models_.end();
            throw ApiException(
                {.status  = 404,
                 .type    = "invalid_request_error",
                 .message = elsewhere ? "model '" + request.model + "' does not serve embeddings"
                                      : "embedding model '" + request.model + "' not found",
                 .param   = "model",
                 .code    = "model_not_found"});
        }
        prepared.dimensions = oe::resolve_dimensions(request, *adapter);
    } catch (const product::openai_request::RequestValidationError& error) {
        throw ApiException({.status  = error.status(),
                            .type    = "invalid_request_error",
                            .message = error.what(),
                            .param   = error.param(),
                            .code    = error.code()});
    }
    prepared.model           = adapter->name;
    prepared.encoding_format = request.encoding_format;
    prepared.image_params.reserve(request.input.images.size());
    for (const auto& image : request.input.images) { prepared.image_params.push_back(image.param); }
    request.input.embedding.instruction =
        request.instruction ? std::move(*request.instruction) : adapter->default_instruction;
    const double parse_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - received).count();
    try {
        prepared.embedding = generation_.prepare_embedding(
            std::move(request.input), adapter->name, prepared.dimensions, std::move(is_cancelled));
    } catch (const DecisionMediaError& error) {
        throw_decision_media_error(error, prepared.image_params);
    } catch (const DecisionInputError& error) {
        throw_decision_input_error(error);
    } catch (const RequestError& error) { throw_decision_request_error(error); }
    prepared.embedding.prepare_seconds += parse_seconds;
    return prepared;
}

OpenAIEmbeddingOutcome OpenAIEmbeddingsService::run(PreparedOpenAIEmbedding& prepared,
                                                    std::function<bool()> is_cancelled) {
    OpenAIEmbeddingOutcome outcome;
    try {
        outcome.result = generation_.embed(prepared.embedding, std::move(is_cancelled));
    } catch (const DecisionMediaError& error) {
        throw_decision_media_error(error, prepared.image_params);
    } catch (const DecisionInputError& error) {
        throw_decision_input_error(error);
    } catch (const RequestError& error) { throw_decision_request_error(error); }
    outcome.body = product::openai_embeddings::response_body(prepared.model, outcome.result,
                                                             prepared.encoding_format);
    return outcome;
}

} // namespace ninfer::serve
