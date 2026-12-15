#include "serve/openai_schema.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

using namespace ninfer::serve;
using Json = nlohmann::json;

int main() {
    auto check = [](bool ok, const char* message) {
        if (!ok) { throw std::runtime_error(message); }
    };
    using Failure = ninfer::AdapterReloadFailure;
    for (const auto [reason, status] :
         {std::pair{Failure::UnknownAdapter, 404}, std::pair{Failure::ProfileMismatch, 409},
          std::pair{Failure::InvalidFile, 422}}) {
        check(adapter_reload_error({reason, "rejected"}).status == status,
              "adapter reload HTTP status");
    }
    const ninfer::LoraAdapterInfo adapter{
        .name = "policy", .rank = 8, .fingerprint = std::string(64, 'a'), .sites = {"q"}};
    const auto body = Json::parse(make_adapter_reload("base-policy", adapter));
    check(body.at("model") == "base-policy" && body.at("rank") == 8 &&
              body.at("sites") == adapter.sites && body.at("fingerprint") == adapter.fingerprint,
          "adapter reload response");
    const OpenAIModel card{.id = "base-policy", .fingerprint = adapter.fingerprint};
    check(Json::parse(make_model_object(card, 1)).at("fingerprint") == adapter.fingerprint,
          "adapter model fingerprint");
}
