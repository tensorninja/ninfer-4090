#include "runtime/engine/concurrent_executor.h"
#include "runtime/lora/bank.h"

#include <stdexcept>

using namespace ninfer;
using namespace ninfer::runtime;

int main() {
    lora::BankProfile profile;
    profile.rank             = 16;
    profile.inventory.groups = {true, true, false};
    lora::PoolEntry current;
    current.rank               = 8;
    current.inventory.groups   = {true, false, false};
    auto candidate             = current;
    candidate.rank             = 16;
    candidate.inventory.groups = {false, true, false};
    lora::require_reload_fit(profile, current, candidate);
    auto reject = [&] {
        try {
            lora::require_reload_fit(profile, current, candidate);
        } catch (const AdapterReloadError& error) {
            if (error.reason() == AdapterReloadFailure::ProfileMismatch) { return; }
            throw;
        }
        throw std::runtime_error("incompatible reload accepted");
    };
    candidate.rank = 32;
    reject();
    candidate.rank                = 8;
    candidate.inventory.groups[2] = true;
    reject();
    candidate      = current;
    candidate.kind = LoraAdapterKind::Decision;
    reject();
    current.kind = candidate.kind = LoraAdapterKind::Embedding;
    current.embedding.dim         = 512;
    candidate.embedding.dim       = 256;
    reject();
    // Embedding requests are framed and validated with the startup metadata.
    current.embedding.matryoshka_dims     = {64, 512};
    current.embedding.default_instruction = "Represent this text.";
    current.embedding.max_item_tokens     = 512;
    candidate                             = current;
    candidate.embedding.description       = "a retrain";
    lora::require_reload_fit(profile, current, candidate);
    candidate.embedding.matryoshka_dims = {128, 512};
    reject();
    candidate                               = current;
    candidate.embedding.default_instruction = "Represent this query.";
    reject();
    candidate                           = current;
    candidate.embedding.max_item_tokens = 256;
    reject();

    cache::ContinuationCache cache({});
    cache::ContinuationImage image;
    image.compatibility_key      = {1};
    image.prefix_identity        = {2};
    image.frontier_tokens        = 2;
    image.boundary_tokens        = 1;
    image.frontier_prefix_digest = cache::Bytes(32, 1);
    image.boundary_prefix_digest = cache::Bytes(32, 2);
    image.segments               = {{"kv", {1, 2}}};
    std::array<lora::Fingerprint, 1> fingerprints{};
    lora::BankView view{.fingerprints = fingerprints};
    const auto keys = [&] {
        const auto scope = lora::adapter_scope(view.fingerprints, 0);
        return std::array{adapter_scoped_alias(scope, "session"),
                          adapter_scoped_alias(scope, "prefix"),
                          adapter_scoped_alias(partitioned_scope(scope, "key"), "decision")};
    };
    const auto old = keys();
    (void)cache.publish_session_l2(image, old[0], std::nullopt);
    for (int i : {1, 2}) {
        image.prefix_identity[0]++;
        (void)cache.publish_stable_alias(cache::ContinuationImage(image), old[i]);
    }
    fingerprints[0][31] = 1;
    const auto fresh    = keys();
    for (int i : {0, 1, 2}) {
        if (!cache.session_current(old[i]) || cache.session_current(fresh[i])) {
            throw std::runtime_error("reload did not isolate the previous L2 namespace");
        }
    }
}
