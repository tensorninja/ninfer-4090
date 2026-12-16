#include "serve/generation_service.h"
#include "serve/serve_options.h"
#include "serve/translate.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ninfer::serve;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

ServeOptions parse(std::vector<std::string> arguments) {
    std::vector<char*> argv;
    argv.reserve(arguments.size());
    for (std::string& argument : arguments) { argv.push_back(argument.data()); }
    return parse_serve_options(static_cast<int>(argv.size()), argv.data());
}

} // namespace

int main() {
    int failures = 0;

    const ServeOptions defaults = parse({"ninfer-serve", "model.ninfer"});
    failures += check(parse({"ninfer-serve", "model.ninfer", "--systemone-truncate-states"})
                          .systemone_truncate_states,
                      "System One truncation flag not applied");
    failures += check(defaults.allow_prefix_reuse, "prefix reuse is not enabled by default");
    failures +=
        check(defaults.prefix_checkpoint_policy == ninfer::PrefixCheckpointPolicy::RollingTool,
              "rolling tool checkpoints are not enabled by default");
    failures += check(defaults.vision_mode == ninfer::VisionMode::Auto,
                      "Vision mode is not left to the Engine by default");
    failures += check(defaults.request_log_jsonl.empty(),
                      "request JSONL logging is not disabled by default");
    failures += check(defaults.slot_save_path.empty(),
                      "slot persistence is not disabled by default");
    failures += check(defaults.turn_checkpoint_ring == 0,
                      "turn checkpoint ring is not disabled by default");

    const ninfer::EngineOptions plain = engine_options(defaults);
    failures += check(!plain.releasable_weights && plain.suspended_admission_timeout_ms == 0,
                      "a plain server must keep immediate suspended rejection");
    const ServeOptions shared = parse({"ninfer-serve", "model.ninfer", "--releasable-weights",
                                       "--suspended-admission-timeout-ms", "120000"});
    const ninfer::EngineOptions shared_engine = engine_options(shared);
    failures += check(shared_engine.releasable_weights &&
                          shared_engine.suspended_admission_timeout_ms == 120000,
                      "shared-serving flags did not reach the Engine options");

    const ServeOptions ring =
        parse({"ninfer-serve", "model.ninfer", "--turn-checkpoints", "8"});
    failures += check(ring.turn_checkpoint_ring == 8, "--turn-checkpoints was not applied");
    failures += check(!ring.auto_save_evicted, "auto-save-evicted is not disabled by default");

    const ServeOptions auto_save = parse({"ninfer-serve", "model.ninfer", "--slot-save-path",
                                          "/tmp/slots", "--auto-save-evicted"});
    failures += check(auto_save.auto_save_evicted, "--auto-save-evicted was not applied");
    bool auto_save_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--auto-save-evicted"});
    } catch (const std::invalid_argument&) {
        auto_save_rejected = true;
    }
    failures += check(auto_save_rejected,
                      "--auto-save-evicted without --slot-save-path was not rejected");
    failures += check(defaults.log_stats_interval_ms == 5000,
                      "periodic throughput interval default mismatch");
    failures += check(defaults.kv_capacity.mode == ninfer::KvCapacityMode::Explicit &&
                          defaults.kv_capacity.explicit_tokens == defaults.max_context,
                      "default KV capacity does not follow max context");
    failures += check(defaults.speculative.backend == ninfer::SpeculativeBackend::None,
                      "speculative decoding is not disabled by default");
    failures += check(defaults.response_store_max_records == kDefaultResponseStoreRecords &&
                          defaults.response_store_max_bytes == kDefaultResponseStoreBytes,
                      "Responses store defaults mismatch");
    failures += check(!defaults.model_id_override.has_value(),
                       "model id override is unexpectedly configured by default");
    failures += check(defaults.continuation_cache.tiers == ninfer::ContinuationCacheTiers::L1L2 &&
                           defaults.continuation_cache.directory.empty(),
                       "continuation cache does not default to memory tiers");
    failures += check(defaults.continuation_cache.l1_capacity_mib == 768 &&
                          defaults.continuation_cache.l2_capacity_mib == 16384 &&
                           defaults.continuation_cache.l3_capacity_mib == 49152 &&
                           defaults.continuation_cache.cache_namespace == "local" &&
                           defaults.continuation_cache.l1_idle_ttl_seconds == 600 &&
                           defaults.continuation_cache.l2_idle_ttl_seconds == 7200 &&
                           defaults.continuation_cache.l3_idle_ttl_seconds == 86400 &&
                           defaults.continuation_cache.persist_interval_seconds == 60 &&
                           defaults.continuation_cache.persist_min_tokens == 8192 &&
                           defaults.continuation_cache.filesystem_reserve_mib == 0 &&
                           defaults.continuation_cache.prefix_checkpoint_history == 4,
                      "continuation cache defaults mismatch");
    for (const ninfer::SamplingMode mode :
         {ninfer::SamplingMode::Thinking, ninfer::SamplingMode::NonThinking}) {
        const ninfer::SamplingOverrides& unset = defaults.sampling_overrides.for_mode(mode);
        failures += check(!unset.temperature && !unset.top_p && !unset.top_k && !unset.min_p &&
                              !unset.presence_penalty && !unset.frequency_penalty && !unset.seed,
                          "server defaults unexpectedly override registered model sampling");
    }
    failures += check(defaults.preserve_thinking,
                      "closed-turn reasoning is not preserved by default as in the model template");
    failures += check(resolve_public_model_id(defaults, "artifact-model") == "artifact-model",
                      "artifact model id was not selected by default");

    const ServeOptions rotor =
        parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "rk8v4"});
    failures += check(
        rotor.kv_cache == ninfer::KvCacheStorage::RotatedInt8KeyInt4ValueGroup64,
        "--kv-dtype rk8v4 did not select rotated K8/V4 storage");
    failures += check(defaults.kv_cache == ninfer::KvCacheStorage::BFloat16,
                      "rk8v4 unexpectedly changed the default KV storage");

    const ServeOptions k4 =
        parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "rk4v4"});
    failures += check(
        k4.kv_cache == ninfer::KvCacheStorage::RotatedInt4KeyInt4ValueGroup64,
        "--kv-dtype rk4v4 did not select rotated K4/V4 storage");

    const ServeOptions k2e8 =
        parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "rk2v4-e8"});
    failures += check(
        k2e8.kv_cache == ninfer::KvCacheStorage::RK2V4E8,
        "--kv-dtype rk2v4-e8 did not select RK2V4E8 storage");

    const ServeOptions model_alias =
        parse({"ninfer-serve", "model.ninfer", "--model-id", "deployment-alias"});
    failures +=
        check(model_alias.model_id_override == "deployment-alias" &&
                  resolve_public_model_id(model_alias, "artifact-model") == "deployment-alias",
              "explicit model id did not override the artifact identity");

    bool empty_model_id_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--model-id", ""});
    } catch (const std::invalid_argument&) { empty_model_id_rejected = true; }
    failures += check(empty_model_id_rejected, "empty --model-id was accepted");

    const ServeOptions dflash = parse({"ninfer-serve", "model.ninfer", "--spec", "dflash",
                                       "--draft-tokens", "15", "--lm-head-draft"});
    failures += check(dflash.speculative.backend == ninfer::SpeculativeBackend::DFlash,
                      "--spec dflash did not select DFlash");
    failures += check(dflash.speculative.draft_tokens == 15,
                      "--draft-tokens did not preserve the DFlash window");
    failures += check(dflash.speculative.proposal_head == ninfer::ProposalHead::Optimized,
                      "--lm-head-draft did not select the optimized proposal head");
    failures += check(dflash.vision_mode == ninfer::VisionMode::Auto,
                      "DFlash without --vision did not leave Vision to the Engine");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--spec", "dflash", "--draft-tokens",
                             "7", "--vision", "off"})
                              .vision_mode == ninfer::VisionMode::Off,
                      "DFlash with --vision off was not accepted");
    bool auto_spelling_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--vision", "auto"});
    } catch (const std::invalid_argument&) { auto_spelling_rejected = true; }
    failures += check(auto_spelling_rejected, "--vision auto was accepted");

    failures += check(
        parse({"ninfer-serve", "model.ninfer", "--vision", "dynamic", "--vision-max-tokens", "32"})
                .vision_mode == ninfer::VisionMode::Dynamic,
        "Vision budget changed dynamic placement");
    bool dflash_vision_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--spec", "dflash", "--draft-tokens", "15",
                     "--vision", "on"});
    } catch (const std::invalid_argument&) { dflash_vision_rejected = true; }
    failures += check(dflash_vision_rejected, "DFlash and Vision were accepted together");
    bool dflash_dynamic_vision_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--spec", "dflash", "--draft-tokens", "7",
                     "--vision", "dynamic"});
    } catch (const std::invalid_argument&) { dflash_dynamic_vision_rejected = true; }
    failures +=
        check(dflash_dynamic_vision_rejected, "DFlash and dynamic Vision were accepted together");
    bool dflash_lora_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--spec", "dflash", "--draft-tokens", "7",
                     "--lora-dir", "adapters"});
    } catch (const std::invalid_argument&) { dflash_lora_rejected = true; }
    failures += check(dflash_lora_rejected, "DFlash and a LoRA directory were accepted together");

    const ServeOptions dspark =
        parse({"ninfer-serve", "model.ninfer", "--spec", "dspark", "--draft-tokens", "7"});
    failures += check(dspark.speculative.backend == ninfer::SpeculativeBackend::DSpark &&
                          dspark.speculative.draft_tokens == 7,
                      "--spec dspark --draft-tokens 7 did not select a 7-token DSpark window");
    for (const std::vector<std::string>& rejected :
         {std::vector<std::string>{"--spec", "dspark", "--draft-tokens", "8"},
          std::vector<std::string>{"--spec", "dspark", "--draft-tokens", "3", "--lm-head-draft"}}) {
        std::vector<std::string> args{"ninfer-serve", "model.ninfer"};
        args.insert(args.end(), rejected.begin(), rejected.end());
        bool thrown = false;
        try {
            (void)parse(args);
        } catch (const std::invalid_argument&) { thrown = true; }
        failures += check(thrown, "an invalid DSpark option was accepted");
    }

    bool implicit_backend_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--draft-tokens", "3"});
    } catch (const std::invalid_argument&) { implicit_backend_rejected = true; }
    failures += check(implicit_backend_rejected, "--draft-tokens selected a backend implicitly");

    const ServeOptions configured = parse({"ninfer-serve",
                                           "model.ninfer",
                                           "--no-prefix-reuse",
                                           "--vision",
                                           "on",
                                           "--max-concurrency",
                                           "4",
                                           "--max-pending-requests",
                                           "12",
                                           "--pending-timeout-ms",
                                           "2500",
                                           "--max-context",
                                           "4096",
                                           "--kv-capacity",
                                           "8192",
                                           "--log-stats-interval-ms",
                                           "0",
                                           "--no-preserve-thinking",
                                           "--prefix-checkpoint-policy",
                                           "stable-turn"});
    failures += check(!configured.allow_prefix_reuse,
                      "--no-prefix-reuse did not disable server prefix reuse");
    failures += check(configured.vision_mode == ninfer::VisionMode::On,
                      "--vision on did not select resident Vision");
    failures += check(!configured.preserve_thinking,
                      "--no-preserve-thinking did not reach serving options");
    failures +=
        check(configured.repetition_guard.enabled, "the repetition guard was not on by default");

    // Disabling is what a reference comparison needs, since a terminated cycle is a behavioral
    // difference from an engine that has no guard.
    const ServeOptions unguarded = parse({"ninfer-serve", "model.ninfer", "--no-repetition-guard"});
    failures += check(!unguarded.repetition_guard.enabled,
                      "--no-repetition-guard did not reach serving options");

    const ServeOptions tuned =
        parse({"ninfer-serve", "model.ninfer", "--repetition-guard-window", "1024",
               "--repetition-guard-ngram", "12", "--repetition-guard-cycles", "5",
               "--repetition-guard-min-tokens", "96"});
    failures +=
        check(tuned.repetition_guard.enabled && tuned.repetition_guard.window == 1024 &&
                  tuned.repetition_guard.ngram == 12 && tuned.repetition_guard.cycles == 5 &&
                  tuned.repetition_guard.min_tokens == 96,
              "repetition guard thresholds did not reach serving options");
    failures +=
        check(configured.prefix_checkpoint_policy == ninfer::PrefixCheckpointPolicy::StableTurn,
              "stable turn checkpoint policy did not reach serving options");
    failures +=
        check(configured.max_concurrency == 4, "--max-concurrency did not reach serving options");
    failures += check(configured.max_context == 4096 &&
                          configured.kv_capacity.mode == ninfer::KvCapacityMode::Explicit &&
                          configured.kv_capacity.explicit_tokens == 8192,
                      "context and KV capacity options were not kept distinct");
    failures += check(configured.max_pending_requests == 12,
                      "--max-pending-requests did not reach serving options");
    failures += check(configured.pending_timeout_ms == 2500,
                      "--pending-timeout-ms did not reach serving options");
    failures += check(configured.log_stats_interval_ms == 0,
                       "--log-stats-interval-ms did not disable periodic reporting");

    const ServeOptions merging = parse(
        {"ninfer-serve", "model.ninfer", "--merge-max-tokens", "0", "--merge-window-us", "500"});
    failures += check(merging.merging.max_tokens == 0 && merging.merging.window_us == 500,
                      "admission merging options did not reach serving options");

    const ServeOptions continuation = parse(
        {"ninfer-serve", "model.ninfer", "--continuation-cache-dir", "/var/cache/ninfer",
         "--continuation-cache-policy", "adaptive", "--continuation-cache-namespace", "tenant-a",
         "--continuation-cache-l1-mib", "100", "--continuation-cache-l2-mib", "200",
         "--continuation-cache-l3-mib", "300", "--continuation-cache-l1-idle-seconds", "0",
         "--continuation-cache-l2-idle-seconds", "20", "--continuation-cache-l3-ttl-seconds", "30",
         "--continuation-cache-persist-interval-seconds", "0",
         "--continuation-cache-persist-min-tokens", "512",
         "--continuation-cache-filesystem-reserve-mib", "4096", "--prefix-checkpoint-history", "7"});
    failures += check(
        continuation.continuation_cache.tiers == ninfer::ContinuationCacheTiers::L1L2L3 &&
            continuation.continuation_cache.directory == "/var/cache/ninfer" &&
            continuation.continuation_cache.cache_namespace == "tenant-a" &&
            continuation.continuation_cache.l1_capacity_mib == 100 &&
            continuation.continuation_cache.l2_capacity_mib == 200 &&
            continuation.continuation_cache.l3_capacity_mib == 300 &&
            continuation.continuation_cache.l1_idle_ttl_seconds == 0 &&
            continuation.continuation_cache.l2_idle_ttl_seconds == 20 &&
            continuation.continuation_cache.l3_idle_ttl_seconds == 30 &&
            continuation.continuation_cache.persist_interval_seconds == 0 &&
            continuation.continuation_cache.persist_min_tokens == 512 &&
            continuation.continuation_cache.filesystem_reserve_mib == 4096 &&
            continuation.continuation_cache.prefix_checkpoint_history == 7,
        "continuation cache flags did not reach serving options");
    const ServeOptions memory_only = parse(
        {"ninfer-serve", "model.ninfer", "--continuation-cache", "l1"});
    failures += check(memory_only.continuation_cache.tiers == ninfer::ContinuationCacheTiers::L1 &&
                          memory_only.continuation_cache.directory.empty(),
                      "memory-only continuation cache unexpectedly requires a directory");

    const ServeOptions memory_tiers =
        parse({"ninfer-serve", "model.ninfer", "--continuation-cache", "l1-l2"});
    failures += check(memory_tiers.continuation_cache.tiers ==
                          ninfer::ContinuationCacheTiers::L1L2 &&
                          memory_tiers.continuation_cache.directory.empty(),
                      "L2 continuation cache unexpectedly requires a directory");

    bool l3_without_directory_rejected = false;
    try {
        (void)parse(
            {"ninfer-serve", "model.ninfer", "--continuation-cache", "l1-l2-l3"});
    } catch (const std::invalid_argument&) { l3_without_directory_rejected = true; }
    failures += check(l3_without_directory_rejected,
                      "L3 continuation cache was accepted without a cache directory");

    const ServeOptions explicitly_off =
        parse({"ninfer-serve", "model.ninfer", "--continuation-cache", "off",
               "--continuation-cache-dir", "/var/cache/ninfer"});
    failures += check(explicitly_off.continuation_cache.tiers ==
                          ninfer::ContinuationCacheTiers::Off,
                      "cache directory overrode an explicit continuation-cache mode");

    const ServeOptions response_store =
        parse({"ninfer-serve", "model.ninfer", "--response-store-max-records", "42",
               "--response-store-max-mib", "8"});
    failures += check(response_store.response_store_max_records == 42 &&
                          response_store.response_store_max_bytes == (8ULL << 20),
                      "Responses store limits did not reach serving options");

    const ServeOptions sampling =
        parse({"ninfer-serve", "model.ninfer", "--temperature", "0", "--top-p", "0.9", "--top-k",
               "40", "--min-p", "0.1", "--presence-penalty", "1.25", "--frequency-penalty", "-0.5",
               "--seed", "0"});
    for (const ninfer::SamplingMode mode :
         {ninfer::SamplingMode::Thinking, ninfer::SamplingMode::NonThinking}) {
        const ninfer::SamplingOverrides& both = sampling.sampling_overrides.for_mode(mode);
        failures += check(both.temperature == 0.0F && both.top_p == 0.9F && both.top_k == 40 &&
                              both.min_p == 0.1F && both.presence_penalty == 1.25F &&
                              both.frequency_penalty == -0.5F && both.seed == 0,
                          "server sampling flags did not preserve explicit values and zeros");
    }

    // A mode-specific flag wins over the unprefixed flag in either argument order and leaves
    // the other mode alone.
    const ServeOptions per_mode = parse(
        {"ninfer-serve", "model.ninfer", "--thinking-temperature", "0.6", "--temperature", "0.9",
         "--non-thinking-presence-penalty", "0.5", "--non-thinking-top-p", "0.7", "--seed", "7"});
    const ninfer::SamplingOverrides& thinking_flags     = per_mode.sampling_overrides.thinking;
    const ninfer::SamplingOverrides& non_thinking_flags = per_mode.sampling_overrides.non_thinking;
    failures += check(thinking_flags.temperature == 0.6F && !thinking_flags.top_p &&
                          !thinking_flags.presence_penalty && thinking_flags.seed == 7,
                      "thinking sampling flags were not layered over the shared flags");
    failures +=
        check(non_thinking_flags.temperature == 0.9F && non_thinking_flags.top_p == 0.7F &&
                  non_thinking_flags.presence_penalty == 0.5F && non_thinking_flags.seed == 7,
              "non-thinking sampling flags were not layered over the shared flags");
    bool invalid_mode_flag_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--non-thinking-top-p", "1.5"});
    } catch (const std::invalid_argument&) { invalid_mode_flag_rejected = true; }
    failures += check(invalid_mode_flag_rejected, "out-of-range mode sampling flag was accepted");
    bool unknown_mode_flag_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--thinking-seed", "1"});
    } catch (const std::invalid_argument&) { unknown_mode_flag_rejected = true; }
    failures += check(unknown_mode_flag_rejected, "a mode-scoped seed flag was accepted");

    GenerationRequest request;
    request.max_tokens = 1;
    ninfer::PromptCapabilities prompt_capabilities;
    prompt_capabilities.enable_thinking = true;
    const ResolvedPromptSemantics thinking_semantics{.enable_thinking = true};
    const ResolvedPromptSemantics non_thinking_semantics{.enable_thinking = false};
    failures += check(
        to_request_options(request, defaults, thinking_semantics).execution.allow_prefix_reuse,
        "default server policy did not reach Engine options");
    failures += check(
        !to_request_options(request, configured, thinking_semantics).execution.allow_prefix_reuse,
        "disabled server policy did not reach Engine options");
    const ninfer::RequestOptions inherited_sampling =
        to_request_options(request, sampling, thinking_semantics);
    failures += check(inherited_sampling.execution.sampling.temperature == 0.0F &&
                          inherited_sampling.execution.sampling.top_p == 0.9F &&
                          inherited_sampling.execution.sampling.seed == 0,
                      "server sampling overrides did not reach Engine options");
    const ninfer::SamplingOverrides thinking_resolved =
        to_request_options(request, per_mode, thinking_semantics).execution.sampling;
    const ninfer::SamplingOverrides non_thinking_resolved =
        to_request_options(request, per_mode, non_thinking_semantics).execution.sampling;
    failures +=
        check(thinking_resolved.temperature == 0.6F && !thinking_resolved.top_p &&
                  non_thinking_resolved.temperature == 0.9F && non_thinking_resolved.top_p == 0.7F,
              "the resolved prompt mode did not select its server sampling overrides");
    request.sampling.temperature = 1.1;
    request.sampling.min_p       = 0.05;
    const ninfer::SamplingOverrides request_resolved =
        to_request_options(request, sampling, thinking_semantics).execution.sampling;
    failures += check(request_resolved.temperature == 1.1F && request_resolved.min_p == 0.05F,
                      "request sampling override did not win over the server override");
    request.sampling.min_p      = 1.5;
    bool invalid_min_p_rejected = false;
    try {
        (void)to_request_options(request, defaults, thinking_semantics);
    } catch (const ApiException&) { invalid_min_p_rejected = true; }
    failures += check(invalid_min_p_rejected, "out-of-range request min_p was accepted");
    request.sampling.min_p = std::nullopt;
    failures +=
        check(resolve_prompt_semantics(request, defaults, prompt_capabilities).preserve_thinking,
              "server preserve-thinking default was not resolved");
    failures +=
        check(!resolve_prompt_semantics(request, configured, prompt_capabilities).preserve_thinking,
              "--no-preserve-thinking was not resolved");
    request.preserve_thinking = true;
    failures +=
        check(resolve_prompt_semantics(request, configured, prompt_capabilities).preserve_thinking,
              "request preserve-thinking override did not win");

    failures +=
        check(serve_usage_text("ninfer-serve").find("--no-prefix-reuse") != std::string::npos,
              "serve help omits --no-prefix-reuse");
    failures += check(serve_usage_text("ninfer-serve").find("--prefix-checkpoint-policy") !=
                          std::string::npos,
                      "serve help omits --prefix-checkpoint-policy");
    failures +=
        check(serve_usage_text("ninfer-serve").find("--no-preserve-thinking") != std::string::npos,
              "serve help omits --no-preserve-thinking");
    failures += check(serve_usage_text("ninfer-serve").find("--vision") != std::string::npos,
                      "serve help omits --vision");
    failures +=
        check(serve_usage_text("ninfer-serve").find("--log-stats-interval-ms") != std::string::npos,
              "serve help omits --log-stats-interval-ms");
    failures += check(serve_usage_text("ninfer-serve").find("--kv-capacity") != std::string::npos,
                      "serve help omits --kv-capacity");
    failures += check(serve_usage_text("ninfer-serve").find("--response-store-max-mib") !=
                          std::string::npos,
                       "serve help omits Responses store limits");
    failures += check(serve_usage_text("ninfer-serve").find("--continuation-cache off|l1|l1-l2|") !=
                           std::string::npos &&
                           serve_usage_text("ninfer-serve").find("defaults to l1-l2") !=
                               std::string::npos,
                      "serve help omits continuation cache safe-default semantics");
    failures +=
        check(serve_usage_text("ninfer-serve").find("identity.model_id") != std::string::npos,
              "serve help omits the artifact-derived model id default");

    bool invalid_checkpoint_policy_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--prefix-checkpoint-policy", "latest"});
    } catch (const std::invalid_argument&) { invalid_checkpoint_policy_rejected = true; }
    failures +=
        check(invalid_checkpoint_policy_rejected, "invalid prefix checkpoint policy was accepted");

    const ServeOptions inherited =
        parse({"ninfer-serve", "model.ninfer", "--max-context", "16384"});
    failures += check(inherited.kv_capacity.mode == ninfer::KvCapacityMode::Explicit &&
                          inherited.kv_capacity.explicit_tokens == 16384,
                      "omitted --kv-capacity did not follow --max-context");

    const ServeOptions automatic = parse({"ninfer-serve", "model.ninfer", "--kv-capacity", "auto"});
    failures += check(automatic.kv_capacity.mode == ninfer::KvCapacityMode::Automatic &&
                          automatic.kv_capacity.explicit_tokens == 0 &&
                          !automatic.kv_capacity.automatic_headroom_bytes.has_value(),
                      "--kv-capacity auto did not select automatic sizing");

    const ServeOptions logged = parse({"ninfer-serve", "model.ninfer", "--request-log-jsonl",
                                       "requests.jsonl", "--api-key", "do-not-log"});
    failures += check(logged.request_log_jsonl == "requests.jsonl",
                      "--request-log-jsonl did not preserve its path");
    failures +=
        check(serve_usage_text("ninfer-serve").find("--request-log-jsonl") != std::string::npos,
              "serve help omits --request-log-jsonl");

    const ServeOptions slots =
        parse({"ninfer-serve", "model.ninfer", "--slot-save-path", "/var/lib/ninfer/slots"});
    failures += check(slots.slot_save_path == "/var/lib/ninfer/slots",
                      "--slot-save-path did not preserve its directory");
    failures +=
        check(serve_usage_text("ninfer-serve").find("--slot-save-path") != std::string::npos,
              "serve help omits --slot-save-path");
    bool secret_present    = false;
    bool redaction_present = false;
    for (const std::string& argument : logged.startup_argv) {
        secret_present    = secret_present || argument == "do-not-log";
        redaction_present = redaction_present || argument == "<redacted>";
    }
    failures += check(!secret_present, "startup argv retained the API key");
    failures += check(redaction_present, "startup argv omitted the API-key redaction marker");

    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
