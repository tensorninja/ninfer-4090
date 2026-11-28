#pragma once

#include "product/openai_embeddings/request.h"
#include "serve/adapter_models.h"
#include "serve/generation_service.h"

#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::serve {

struct PreparedOpenAIEmbedding {
    std::string model;
    product::openai_embeddings::EncodingFormat encoding_format =
        product::openai_embeddings::EncodingFormat::Float;
    std::uint32_t dimensions = 0;
    std::vector<std::string> image_params;
    PreparedEmbeddingRequest embedding;
};

struct OpenAIEmbeddingOutcome {
    std::string body;
    EmbeddingResult result;
};

// OpenAI `POST /v1/embeddings` over the pool's embedding adapters.
class OpenAIEmbeddingsService {
public:
    // `other_models` are the ids other endpoints serve; naming one here is a 404 that says the
    // model does not serve embeddings.
    OpenAIEmbeddingsService(GenerationService& generation, const AdapterModels& models,
                            std::vector<std::string> other_models);
    [[nodiscard]] PreparedOpenAIEmbedding prepare(std::string_view body,
                                                  std::function<bool()> is_cancelled = {}) const;
    [[nodiscard]] OpenAIEmbeddingOutcome run(PreparedOpenAIEmbedding& prepared,
                                             std::function<bool()> is_cancelled);

private:
    GenerationService& generation_;
    const AdapterModels& models_;
    std::vector<std::string> other_models_;
};

} // namespace ninfer::serve
