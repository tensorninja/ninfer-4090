#pragma once

#include "artifact/binder.h"

#include <string>

namespace ninfer::artifact {
class MaterializedArtifact;
}

namespace ninfer::targets::inkling2 {

// The seven host-resident frontend resources every Inkling2 artifact embeds, with the checkpoint's
// file names and original bytes.
struct FrontendResourcePlan {
    artifact::ObjectHandle tokenizer_json;
    artifact::ObjectHandle tokenizer_config_json;
    artifact::ObjectHandle special_tokens_map_json;
    artifact::ObjectHandle chat_template_jinja;
    artifact::ObjectHandle generation_config_json;
    artifact::ObjectHandle processor_config_json;
    artifact::ObjectHandle tiktoken_model;
};

struct FrontendResources {
    std::string tokenizer_json;
    std::string tokenizer_config_json;
    std::string special_tokens_map_json;
    std::string chat_template_jinja;
    std::string generation_config_json;
    std::string processor_config_json;
    std::string tiktoken_model;
};

[[nodiscard]] FrontendResourcePlan bind_frontend_resources(artifact::Binder& binder);
[[nodiscard]] FrontendResources take_frontend_resources(artifact::MaterializedArtifact& artifact,
                                                        const FrontendResourcePlan& plan);

} // namespace ninfer::targets::inkling2
