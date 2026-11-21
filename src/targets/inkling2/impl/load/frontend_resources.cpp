#include <ninfer/targets/inkling2/frontend_resources.h>

#include "artifact/materializer.h"
#include "artifact/typed_binding.h"

#include <string>

namespace ninfer::targets::inkling2 {
namespace {

std::string take_string(artifact::MaterializedArtifact& materialized,
                        artifact::ObjectHandle handle) {
    const auto bytes = materialized.take_resource_bytes(handle);
    return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

} // namespace

FrontendResourcePlan bind_frontend_resources(artifact::Binder& binder) {
    return FrontendResourcePlan{
        .tokenizer_json = artifact::bind_raw_resource(binder, "frontend/tokenizer.json"),
        .tokenizer_config_json =
            artifact::bind_raw_resource(binder, "frontend/tokenizer_config.json"),
        .special_tokens_map_json =
            artifact::bind_raw_resource(binder, "frontend/special_tokens_map.json"),
        .chat_template_jinja = artifact::bind_raw_resource(binder, "frontend/chat_template.jinja"),
        .generation_config_json =
            artifact::bind_raw_resource(binder, "frontend/generation_config.json"),
        .processor_config_json =
            artifact::bind_raw_resource(binder, "frontend/processor_config.json"),
        .tiktoken_model = artifact::bind_raw_resource(binder, "frontend/tiktoken/tokenizer.model"),
    };
}

FrontendResources take_frontend_resources(artifact::MaterializedArtifact& materialized,
                                          const FrontendResourcePlan& plan) {
    return FrontendResources{
        .tokenizer_json          = take_string(materialized, plan.tokenizer_json),
        .tokenizer_config_json   = take_string(materialized, plan.tokenizer_config_json),
        .special_tokens_map_json = take_string(materialized, plan.special_tokens_map_json),
        .chat_template_jinja     = take_string(materialized, plan.chat_template_jinja),
        .generation_config_json  = take_string(materialized, plan.generation_config_json),
        .processor_config_json   = take_string(materialized, plan.processor_config_json),
        .tiktoken_model          = take_string(materialized, plan.tiktoken_model),
    };
}

} // namespace ninfer::targets::inkling2
