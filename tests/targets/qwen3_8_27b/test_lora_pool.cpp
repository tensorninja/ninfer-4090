// LoRA pool discovery, union profile, and slot staging.
//
// This is the gate on the bytes a slot holds. Everything above it - routing, prefix isolation,
// serving - can be checked against a running model, but only here can the slab itself be read
// back and compared to the artifact. Three properties are silent when broken:
//
//   - a site the bank profile carries but the staged adapter never trained must be exactly zero,
//     because that is what makes the union of a narrow and a wide adapter exact rather than
//     approximate;
//   - the trailing rank rows of A and the trailing rank columns of every row of B must be exactly
//     zero when a lower-rank adapter is staged into a wider bank;
//   - restaging must leave no residue of the slot's previous occupant, since a slot is reused for
//     the lifetime of the process.
//
// All three produce plausible output when wrong, so a text-level check cannot see them. This test
// needs the adapters and about one slab of device memory; it never loads the base model.
//
// With a decision adapter it also gates the pointer-head region: planned only for a pool holding
// a decision adapter, verbatim head bytes for a decision occupant, zeros for a generative one.
// With two embedding adapters (NINFER_QWEN3_8_27B_LORA_EMBEDDING and _EMBEDDING_NARROW) it gates
// the embedding-head region the same way (tests/targets/lora_embedding_pool.h). With an adapter
// that trained every decoder linear (NINFER_QWEN3_8_27B_LORA_ALL_LINEAR) it gates the GDN input,
// GDN control and MLP gate/up sites: served and staged by the groupwise-int profile, refused with a
// reason by NVFP4. With a gate/up-only adapter (NINFER_QWEN3_8_27B_LORA_GATE_UP) it checks that
// NVFP4 refuses those sites on their own, and that staging refuses a copy holding a non-finite
// factor. With a GDN-control-only adapter (NINFER_QWEN3_8_27B_LORA_GDN_CONTROL) it checks that
// NVFP4 refuses those sites on their own and that groupwise-int stages them exactly. With an
// adapter that trained only lm_head and embed_tokens (NINFER_QWEN3_8_27B_LORA_VOCABULARY) it checks
// that the Q6-endpoint profile refuses the two vocabulary sites with the remedy, that both W8
// endpoint profiles stage them exactly, and, beside the all-linear adapter, that one bank serves
// the union of every site.
#include "targets/qwen3_8_27b/impl/load/lora_bindings.h"

#include "targets/lora_embedding_pool.h"

#include "runtime/lora/bank.h"

#include "artifact/reader.h"
#include "core/device.h"

#include <cuda_runtime.h>

#include <unistd.h> // getpid, for a per-process temporary pool directory

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace {

using namespace ninfer::runtime::lora;
using ninfer::targets::qwen3_8_27b::detail::WeightsProfile;

ninfer::runtime::lora::PoolSpec lora_pool_spec() {
    return ninfer::targets::qwen3_8_27b::detail::lora_pool_spec(
        WeightsProfile::GroupwiseIntW8Endpoints);
}

int failures = 0;

void check(bool condition, const std::string& what) {
    if (condition) { return; }
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
}

const char* env_or_null(const char* name) {
    const char* value = std::getenv(name);
    return (value != nullptr && *value != '\0') ? value : nullptr;
}

// A temporary pool directory of symlinks, so the fixtures stay where they are and the pool names
// are whatever this test wants them to be.
class PoolDirectory {
public:
    explicit PoolDirectory(const char* label) {
        root_ = std::filesystem::temp_directory_path() /
                ("ninfer_lora_pool_test_" + std::string(label) + "_" +
                 std::to_string(::getpid()));
        std::error_code error;
        std::filesystem::remove_all(root_, error);
        std::filesystem::create_directories(root_);
    }

    ~PoolDirectory() {
        std::error_code error;
        std::filesystem::remove_all(root_, error);
    }

    PoolDirectory(const PoolDirectory&)            = delete;
    PoolDirectory& operator=(const PoolDirectory&) = delete;

    PoolDirectory& add(const char* name, const char* path) {
        std::filesystem::create_symlink(std::filesystem::absolute(path),
                                        root_ / (std::string(name) + ".lora.ninfer"));
        return *this;
    }

    // A private copy, for a fixture the test edits.
    std::filesystem::path copy(const char* name, const char* path) {
        const std::filesystem::path target = root_ / (std::string(name) + ".lora.ninfer");
        std::filesystem::copy_file(path, target);
        return target;
    }

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return root_; }

private:
    std::filesystem::path root_;
};

std::vector<unsigned char> read_slot(const Bank& bank, std::uint32_t slot) {
    const std::uint64_t slab = bank.profile().slab_bytes;
    std::vector<unsigned char> host(static_cast<std::size_t>(slab));
    // The bank's first plane address is the base of slot 0; every slot is one slab further on.
    const unsigned char* base = nullptr;
    for (std::size_t index = 0; index < bank.profile().sites.size(); ++index) {
        const SitePlan& plan = bank.profile().sites[index];
        if (plan.present) {
            base = static_cast<const unsigned char*>(bank.site(index).a.data) - plan.a_offset;
            break;
        }
    }
    check(base != nullptr, "the bank exposes at least one present site");
    if (base == nullptr) { return host; }
    CUDA_CHECK(cudaMemcpy(host.data(), base + static_cast<std::uint64_t>(slot) * slab,
                          static_cast<std::size_t>(slab), cudaMemcpyDeviceToHost));
    return host;
}

bool all_zero(const unsigned char* data, std::size_t count) {
    for (std::size_t index = 0; index < count; ++index) {
        if (data[index] != 0) { return false; }
    }
    return true;
}

bool is_gdn_control(const SiteSpec& site) {
    return site.a.ends_with("/gdn/a/lora_a") || site.a.ends_with("/gdn/b/lora_a");
}

bool is_vocabulary(const SiteSpec& site) {
    return site.a == "text/output_head/lora_a" || site.a == "text/token_embedding/lora_a";
}

// Walks the profile against one staged adapter and checks every site against the artifact.
void verify_staged_slab(const Bank& bank, std::size_t pool_index,
                        const std::vector<unsigned char>& slab) {
    const PoolEntry& entry     = bank.pool()[pool_index];
    const BankProfile& profile = bank.profile();
    const SiteTable& table     = bank.spec().sites;
    ninfer::artifact::Reader reader(entry.path, {}, {});

    for (std::size_t index = 0; index < table.sites.size(); ++index) {
        const SiteSpec& site = table.sites[index];
        const SitePlan& plan = profile.sites[index];
        if (!plan.present) { continue; }
        const auto a_bytes =
            static_cast<std::size_t>(profile.rank) * static_cast<std::size_t>(site.columns) * 2U;
        const auto b_bytes =
            static_cast<std::size_t>(site.rows) * static_cast<std::size_t>(profile.rank) * 2U;
        if (!entry.inventory.groups[site.group]) {
            check(all_zero(slab.data() + plan.a_offset, a_bytes),
                  entry.name + ": untrained site " + site.a + " is not zero");
            check(all_zero(slab.data() + plan.b_offset, b_bytes),
                  entry.name + ": untrained site " + site.b + " is not zero");
            continue;
        }
        const ninfer::artifact::PayloadSpan a = reader.payload(site.a);
        const ninfer::artifact::PayloadSpan b = reader.payload(site.b);
        // A is row-major [rank, columns]: the artifact's rows first, then a zero tail.
        const auto a_stored =
            static_cast<std::size_t>(entry.rank) * static_cast<std::size_t>(site.columns) * 2U;
        check(std::memcmp(slab.data() + plan.a_offset, a.data.data(), a_stored) == 0,
              entry.name + ": " + site.a + " does not match the artifact");
        check(all_zero(slab.data() + plan.a_offset + a_stored, a_bytes - a_stored),
              entry.name + ": " + site.a + " rank padding is not zero");
        // B is row-major [rows, rank]: every row carries the artifact's columns then a zero tail.
        const auto stored_pitch = static_cast<std::size_t>(entry.rank) * 2U;
        const auto bank_pitch   = static_cast<std::size_t>(profile.rank) * 2U;
        bool rows_match = true;
        bool tails_zero = true;
        for (std::int32_t row = 0; row < site.rows; ++row) {
            const unsigned char* out =
                slab.data() + plan.b_offset + static_cast<std::size_t>(row) * bank_pitch;
            rows_match = rows_match &&
                         std::memcmp(out, b.data.data() + static_cast<std::size_t>(row) *
                                                              stored_pitch,
                                     stored_pitch) == 0;
            tails_zero = tails_zero && all_zero(out + stored_pitch, bank_pitch - stored_pitch);
        }
        check(rows_match, entry.name + ": " + site.b + " does not match the artifact");
        check(tails_zero, entry.name + ": " + site.b + " rank padding is not zero");
        check(b_bytes >= bank_pitch, entry.name + ": " + site.b + " is empty");
    }
}

// The pointer head of a staged slot: verbatim artifact bytes for a decision occupant, exact zeros
// for a generative one.
void verify_staged_head(const Bank& bank, std::size_t pool_index,
                        const std::vector<unsigned char>& slab) {
    const PoolEntry& entry             = bank.pool()[pool_index];
    const DecisionHeadPlan& head = *bank.profile().decision_head;
    constexpr std::size_t kWeightBytes = 256U * 5120U * 2U;
    constexpr std::size_t kBiasBytes   = 256U * 2U;
    const struct {
        const char* name;
        std::uint64_t offset;
        std::size_t bytes;
    } objects[] = {{"decision/head/query/weight", head.query_weight, kWeightBytes},
                   {"decision/head/query/bias", head.query_bias, kBiasBytes},
                   {"decision/head/key/weight", head.key_weight, kWeightBytes},
                   {"decision/head/key/bias", head.key_bias, kBiasBytes}};
    if (entry.kind != ninfer::LoraAdapterKind::Decision) {
        for (const auto& object : objects) {
            check(all_zero(slab.data() + object.offset, object.bytes),
                  entry.name + ": a generative occupant leaves " + object.name + " nonzero");
        }
        return;
    }
    ninfer::artifact::Reader reader(entry.path, {}, {});
    for (const auto& object : objects) {
        const ninfer::artifact::PayloadSpan payload = reader.payload(object.name);
        check(payload.data.size() == object.bytes,
              entry.name + ": " + object.name + " has the registered size");
        check(std::memcmp(slab.data() + object.offset, payload.data.data(), object.bytes) == 0,
              entry.name + ": " + object.name + " does not match the artifact");
    }
}

// A generative and a decision adapter share one slot. The head region exists because the pool
// holds a decision adapter; it carries the head only while the decision adapter occupies the slot,
// and restaging either occupant reproduces its slab byte for byte.
void check_decision_pool(const char* generative, const char* decision) {
    PoolDirectory pool("decision");
    pool.add("decider", decision).add("writer", generative);

    ninfer::LoraOptions options;
    options.directory = pool.path();
    options.slots     = 1;

    Discovery discovery = discover_pool(options, lora_pool_spec(), {});
    check(discovery.pool.size() == 2, "both decision-pool fixtures entered the pool");
    if (discovery.pool.size() != 2) { return; }
    const PoolEntry& decider = discovery.pool[0];
    check(decider.kind == ninfer::LoraAdapterKind::Decision,
          "the head-carrying adapter is a decision adapter");
    check(discovery.pool[1].kind == ninfer::LoraAdapterKind::Generative,
          "the factor-only adapter is generative");
    check(std::isfinite(decider.decision.temperature) && decider.decision.temperature > 0.0F,
          "the decision temperature is a positive finite value");
    check(decider.decision.release_date.size() == 10, "the release date is YYYY-MM-DD");
    check(discovery.profile.decision_head.has_value(), "a decision pool plans the head region");
    if (!discovery.profile.decision_head) { return; }

    const DecisionHeadPlan head = *discovery.profile.decision_head;
    const std::uint64_t slab    = discovery.profile.slab_bytes;
    const std::uint64_t head_end =
        std::max({head.query_weight + 256U * 5120U * 2U, head.key_weight + 256U * 5120U * 2U,
                  head.query_bias + 512U, head.key_bias + 512U});
    check(head_end <= slab, "the head region lies inside the slab");
    std::cout << "  decision pool: slab " << slab / (1024 * 1024) << " MiB, temperature "
              << decider.decision.temperature << '\n';

    ninfer::DeviceContext device(0);
    Bank bank(std::move(discovery), device);
    const BankView view = bank.view();
    check(view.kinds.size() == 2 && view.kinds[0] == ninfer::LoraAdapterKind::Decision &&
              view.kinds[1] == ninfer::LoraAdapterKind::Generative,
          "the bank view carries each adapter's kind");
    check(view.decision_temperatures.size() == 2 &&
              view.decision_temperatures[0] == bank.pool()[0].decision.temperature,
          "the bank view carries the decision temperature");
    check(view.decision_head.query_weight.data != nullptr &&
              view.decision_head.slot_stride == bank.profile().slab_bytes,
          "the bank view binds the head region per slot");

    bank.stage(0, 0, device);
    const std::vector<unsigned char> decision_first = read_slot(bank, 0);
    verify_staged_slab(bank, 0, decision_first);
    verify_staged_head(bank, 0, decision_first);

    bank.stage(0, 1, device);
    const std::vector<unsigned char> generative_slab = read_slot(bank, 0);
    verify_staged_slab(bank, 1, generative_slab);
    verify_staged_head(bank, 1, generative_slab);

    bank.stage(0, 0, device);
    const std::vector<unsigned char> decision_again = read_slot(bank, 0);
    check(decision_again == decision_first,
          "restaging the decision adapter leaves no residue of the generative occupant");
}

// An adapter that trained all twelve decoder linears, the GDN input and control projections and
// MLP gate/up included. The groupwise-int profile serves every one, so the adapter's whole
// inventory enters the profile and stages exactly. The NVFP4 profile does not serve those sites
// and must refuse the adapter by naming the object and the remedy, never as an unknown object.
void check_all_linear_pool(const char* all_linear) {
    PoolDirectory pool("all_linear");
    pool.add("all_linear", all_linear);

    ninfer::LoraOptions options;
    options.directory = pool.path();
    options.slots     = 1;

    try {
        (void)discover_pool(
            options, ninfer::targets::qwen3_8_27b::detail::lora_pool_spec(WeightsProfile::Nvfp4),
            {});
        check(false, "the NVFP4 profile refuses an all-linear adapter");
    } catch (const std::invalid_argument& error) {
        const std::string message = error.what();
        const bool gdn_input = message.find("/gdn/query_key_value/lora_") != std::string::npos ||
                               message.find("/gdn/z/lora_") != std::string::npos;
        const bool gate_up = message.find("/mlp/gate/lora_") != std::string::npos ||
                             message.find("/mlp/up/lora_") != std::string::npos;
        const bool gdn_control = message.find("/gdn/a/lora_") != std::string::npos ||
                                 message.find("/gdn/b/lora_") != std::string::npos;
        check(gdn_input || gate_up || gdn_control,
              "the NVFP4 refusal names a GDN input, GDN control or MLP gate/up object: " + message);
        const char* remedy = gdn_input ? "in_proj_qkv" : gate_up ? "gate_proj" : "in_proj_a";
        check(message.find("is not served here") != std::string::npos &&
                  message.find(remedy) != std::string::npos,
              "the NVFP4 refusal gives the reason and the remedy: " + message);
    }

    Discovery discovery = discover_pool(options, lora_pool_spec(), {});
    check(discovery.pool.size() == 1, "the all-linear adapter entered the groupwise-int pool");
    if (discovery.pool.size() != 1) { return; }
    const SiteTable& table = discovery.spec.sites;
    // all-linear names the decoder linears only; lm_head and embed_tokens are never implied.
    std::size_t control_sites = 0;
    for (const SiteSpec& site : table.sites) {
        check(discovery.pool[0].inventory.groups[site.group] != is_vocabulary(site),
              "the adapter trains every decoder-layer site and no vocabulary site: " + site.a);
        control_sites += is_gdn_control(site) ? 1U : 0U;
    }
    check(control_sites == 96, "the profile serves a and b in all 48 GDN layers");

    ninfer::DeviceContext device(0);
    Bank bank(std::move(discovery), device);
    bank.stage(0, 0, device);
    const std::vector<unsigned char> slab = read_slot(bank, 0);
    verify_staged_slab(bank, 0, slab);
    std::cout << "  all-linear pool: " << bank.spec().sites.sites.size() << " sites in a "
              << bank.profile().slab_bytes / (1024 * 1024) << " MiB slot\n";
}

// An adapter that trained only MLP gate and up. The NVFP4 profile must refuse it for those sites
// alone, so the refusal cannot be carried by a GDN input object. The groupwise-int profile stages
// exactly its 128 sites.
//
// A copy with one Inf in a gate/up B factor then checks the finite-factor admission: the fused
// kernels mask a base-only row by zeroing its shrink operand, so an Inf would reach that row as
// 0 * Inf = NaN. Staging must refuse the adapter and leave the slot untouched.
void check_gate_up_pool(const char* gate_up) {
    PoolDirectory pool("gate_up");
    pool.add("gate_up", gate_up);

    ninfer::LoraOptions options;
    options.directory = pool.path();
    options.slots     = 1;

    try {
        (void)discover_pool(
            options, ninfer::targets::qwen3_8_27b::detail::lora_pool_spec(WeightsProfile::Nvfp4),
            {});
        check(false, "the NVFP4 profile refuses a gate/up-only adapter");
    } catch (const std::invalid_argument& error) {
        const std::string message = error.what();
        check(message.find("/mlp/gate/lora_") != std::string::npos ||
                  message.find("/mlp/up/lora_") != std::string::npos,
              "the NVFP4 refusal names an MLP gate/up object: " + message);
        check(message.find("/gdn/") == std::string::npos,
              "the NVFP4 refusal of a gate/up-only adapter names no GDN object: " + message);
        check(message.find("is not served here") != std::string::npos &&
                  message.find("gate_proj and up_proj") != std::string::npos,
              "the NVFP4 refusal gives the reason and the remedy: " + message);
    }

    Discovery discovery = discover_pool(options, lora_pool_spec(), {});
    check(discovery.pool.size() == 1, "the gate/up adapter entered the groupwise-int pool");
    if (discovery.pool.size() != 1) { return; }
    const SiteTable& table    = discovery.spec.sites;
    std::size_t gate_up_sites = 0;
    for (const SiteSpec& site : table.sites) {
        const bool present = discovery.pool[0].inventory.groups[site.group];
        const bool mlp_gate_up =
            site.a.ends_with("/mlp/gate/lora_a") || site.a.ends_with("/mlp/up/lora_a");
        check(present == mlp_gate_up,
              "the adapter trains exactly the MLP gate/up sites: " + site.a);
        gate_up_sites += present ? 1U : 0U;
    }
    check(gate_up_sites == 128, "the adapter trains gate and up in all 64 layers");

    ninfer::DeviceContext device(0);
    {
        Bank bank(std::move(discovery), device);
        bank.stage(0, 0, device);
        verify_staged_slab(bank, 0, read_slot(bank, 0));
    }

    PoolDirectory poisoned_pool("gate_up_nonfinite");
    const std::filesystem::path poisoned = poisoned_pool.copy("poisoned", gate_up);
    const std::string object             = "text/layers/5/mlp/up/lora_b";
    {
        const ninfer::artifact::Reader reader(poisoned, {}, {});
        const ninfer::artifact::PayloadSpan payload = reader.payload(object);
        const std::uint64_t offset                  = payload.absolute_offset;
        // BF16 +Inf, little-endian.
        const unsigned char inf[2] = {0x80, 0x7F};
        std::FILE* file            = std::fopen(poisoned.c_str(), "r+b");
        check(file != nullptr, "the poisoned copy opens for writing");
        if (file == nullptr) { return; }
        check(std::fseek(file, static_cast<long>(offset), SEEK_SET) == 0 &&
                  std::fwrite(inf, 1, 2, file) == 2,
              "the poisoned copy takes the Inf");
        std::fclose(file);
    }
    ninfer::LoraOptions poisoned_options;
    poisoned_options.directory = poisoned_pool.path();
    poisoned_options.slots     = 1;
    Bank bank(discover_pool(poisoned_options, lora_pool_spec(), {}), device);
    try {
        bank.stage(0, 0, device);
        check(false, "staging refuses an adapter holding a non-finite factor");
    } catch (const std::runtime_error& error) {
        const std::string message = error.what();
        check(message.find("non-finite") != std::string::npos &&
                  message.find(object) != std::string::npos,
              "the non-finite refusal names the object: " + message);
    }
    const std::vector<unsigned char> slot = read_slot(bank, 0);
    check(all_zero(slot.data(), slot.size()), "a refused adapter leaves the slot untouched");
}

// An adapter that trained only the GDN control projections a and b. The NVFP4 profile must refuse
// it for those sites alone, so the refusal names a control object and the groupwise-int remedy
// rather than an older site. The groupwise-int profile stages exactly its 96 sites.
void check_gdn_control_pool(const char* control) {
    PoolDirectory pool("gdn_control");
    pool.add("gdn_control", control);

    ninfer::LoraOptions options;
    options.directory = pool.path();
    options.slots     = 1;

    try {
        (void)discover_pool(
            options, ninfer::targets::qwen3_8_27b::detail::lora_pool_spec(WeightsProfile::Nvfp4),
            {});
        check(false, "the NVFP4 profile refuses a GDN-control-only adapter");
    } catch (const std::invalid_argument& error) {
        const std::string message = error.what();
        check(message.find("/gdn/a/lora_") != std::string::npos ||
                  message.find("/gdn/b/lora_") != std::string::npos,
              "the NVFP4 refusal names a GDN control object: " + message);
        check(message.find("/gdn/query_key_value/") == std::string::npos &&
                  message.find("/gdn/z/") == std::string::npos &&
                  message.find("/mlp/") == std::string::npos,
              "the NVFP4 refusal of a GDN-control-only adapter names no older site: " + message);
        check(message.find("is not served here") != std::string::npos &&
                  message.find("in_proj_a and in_proj_b") != std::string::npos &&
                  message.find("groupwise-int") != std::string::npos,
              "the NVFP4 refusal gives the reason and the groupwise-int remedy: " + message);
    }

    Discovery discovery = discover_pool(options, lora_pool_spec(), {});
    check(discovery.pool.size() == 1, "the GDN control adapter entered the groupwise-int pool");
    if (discovery.pool.size() != 1) { return; }
    const SiteTable& table    = discovery.spec.sites;
    std::size_t control_sites = 0;
    for (const SiteSpec& site : table.sites) {
        const bool present = discovery.pool[0].inventory.groups[site.group];
        check(present == is_gdn_control(site),
              "the adapter trains exactly the GDN control sites: " + site.a);
        control_sites += present ? 1U : 0U;
    }
    check(control_sites == 96, "the adapter trains a and b in all 48 GDN layers");

    ninfer::DeviceContext device(0);
    Bank bank(std::move(discovery), device);
    bank.stage(0, 0, device);
    verify_staged_slab(bank, 0, read_slot(bank, 0));
}

// An adapter that trained only lm_head and embed_tokens, at a rank the converter zero-padded. The
// groupwise-int artifact binds Q6 endpoints, which have no LoRA form, so that profile must refuse
// it by naming a vocabulary object and the remedy. Both W8-endpoint profiles serve the two sites
// and stage them exactly, including the padded rank tail. Beside the all-linear adapter, the bank
// profile is the union of every site the target serves.
void check_vocabulary_pool(const char* vocabulary, const char* all_linear) {
    PoolDirectory pool("vocabulary");
    pool.add("vocabulary", vocabulary);

    ninfer::LoraOptions options;
    options.directory = pool.path();
    options.slots     = 1;

    try {
        (void)discover_pool(
            options,
            ninfer::targets::qwen3_8_27b::detail::lora_pool_spec(WeightsProfile::GroupwiseInt), {});
        check(false, "the Q6-endpoint profile refuses a vocabulary adapter");
    } catch (const std::invalid_argument& error) {
        const std::string message = error.what();
        check(message.find("text/output_head/lora_") != std::string::npos ||
                  message.find("text/token_embedding/lora_") != std::string::npos,
              "the Q6-endpoint refusal names a vocabulary object: " + message);
        check(message.find("is not served here") != std::string::npos &&
                  message.find("lm_head and embed_tokens") != std::string::npos,
              "the Q6-endpoint refusal gives the reason and the remedy: " + message);
    }

    ninfer::DeviceContext device(0);
    for (const WeightsProfile profile :
         {WeightsProfile::GroupwiseIntW8Endpoints, WeightsProfile::Nvfp4}) {
        Discovery discovery = discover_pool(
            options, ninfer::targets::qwen3_8_27b::detail::lora_pool_spec(profile), {});
        check(discovery.pool.size() == 1, "the vocabulary adapter entered a W8-endpoint pool");
        if (discovery.pool.size() != 1) { return; }
        std::size_t vocabulary_sites = 0;
        for (const SiteSpec& site : discovery.spec.sites.sites) {
            const bool present = discovery.pool[0].inventory.groups[site.group];
            check(present == is_vocabulary(site),
                  "the adapter trains exactly the vocabulary sites: " + site.a);
            vocabulary_sites += present ? 1U : 0U;
        }
        check(vocabulary_sites == 2, "the adapter trains output_head and token_embedding");
        Bank bank(std::move(discovery), device);
        bank.stage(0, 0, device);
        verify_staged_slab(bank, 0, read_slot(bank, 0));
        std::cout << "  vocabulary pool: rank " << bank.profile().rank << ", "
                  << bank.profile().slab_bytes / (1024 * 1024) << " MiB slot\n";
    }

    if (all_linear == nullptr) { return; }
    PoolDirectory both("vocabulary_all_linear");
    both.add("all_linear", all_linear).add("vocabulary", vocabulary);
    ninfer::LoraOptions both_options;
    both_options.directory = both.path();
    both_options.slots     = 1;
    Discovery discovery    = discover_pool(both_options, lora_pool_spec(), {});
    check(discovery.pool.size() == 2, "both adapters entered the groupwise-int W8 pool");
    if (discovery.pool.size() != 2) { return; }
    const SiteTable& table = discovery.spec.sites;
    check(discovery.profile.inventory.site_count(table) == table.sites.size(),
          "the profile is the union of every served site");
    Bank bank(std::move(discovery), device);
    bank.stage(0, 1, device);
    const std::vector<unsigned char> vocabulary_first = read_slot(bank, 0);
    verify_staged_slab(bank, 1, vocabulary_first);
    bank.stage(0, 0, device);
    verify_staged_slab(bank, 0, read_slot(bank, 0));
    bank.stage(0, 1, device);
    check(read_slot(bank, 0) == vocabulary_first,
          "restaging the vocabulary adapter leaves no residue of the all-linear one");
    std::cout << "  all-linear + vocabulary pool: " << bank.spec().sites.sites.size()
              << " sites in a " << bank.profile().slab_bytes / (1024 * 1024) << " MiB slot\n";
}

} // namespace

int main() {
    const char* wide     = env_or_null("NINFER_QWEN3_8_27B_LORA_ZERO");
    const char* narrow   = env_or_null("NINFER_QWEN3_8_27B_LORA_GDN_ONLY");
    const char* decision = env_or_null("NINFER_QWEN3_8_27B_LORA_DECISION");
    const char* embedding        = env_or_null("NINFER_QWEN3_8_27B_LORA_EMBEDDING");
    const char* embedding_narrow = env_or_null("NINFER_QWEN3_8_27B_LORA_EMBEDDING_NARROW");
    const char* all_linear       = env_or_null("NINFER_QWEN3_8_27B_LORA_ALL_LINEAR");
    const char* gate_up          = env_or_null("NINFER_QWEN3_8_27B_LORA_GATE_UP");
    const char* gdn_control      = env_or_null("NINFER_QWEN3_8_27B_LORA_GDN_CONTROL");
    const char* vocabulary       = env_or_null("NINFER_QWEN3_8_27B_LORA_VOCABULARY");
    const bool embeddings        = embedding != nullptr && embedding_narrow != nullptr;
    if (all_linear != nullptr) { check_all_linear_pool(all_linear); }
    if (gate_up != nullptr) { check_gate_up_pool(gate_up); }
    if (gdn_control != nullptr) { check_gdn_control_pool(gdn_control); }
    if (vocabulary != nullptr) { check_vocabulary_pool(vocabulary, all_linear); }
    if (wide == nullptr || (narrow == nullptr && decision == nullptr && !embeddings)) {
        if (all_linear != nullptr || gate_up != nullptr || gdn_control != nullptr ||
            vocabulary != nullptr) {
            if (failures != 0) {
                std::cerr << failures << " check(s) failed\n";
                return 1;
            }
            std::cout << "ok\n";
            return 0;
        }
        std::cout << "skip: NINFER_QWEN3_8_27B_LORA_ALL_LINEAR, _GATE_UP, _GDN_CONTROL or "
                     "_VOCABULARY, or "
                     "NINFER_QWEN3_8_27B_LORA_ZERO and "
                     "NINFER_QWEN3_8_27B_LORA_GDN_ONLY, NINFER_QWEN3_8_27B_LORA_DECISION or "
                     "NINFER_QWEN3_8_27B_LORA_EMBEDDING{,_NARROW} are required\n";
        return 77;
    }
    if (decision != nullptr) { check_decision_pool(wide, decision); }
    if (embeddings) {
        ninfer::test::check_embedding_pool(lora_pool_spec(), embedding, embedding_narrow, wide,
                                           check);
    }
    if (narrow == nullptr) {
        if (failures != 0) {
            std::cerr << failures << " check(s) failed\n";
            return 1;
        }
        std::cout << "ok\n";
        return 0;
    }

    // A seven-site adapter and a one-site adapter in one pool. The profile must be their union,
    // which is exactly the case that cannot arise from a single adapter's own inventory.
    PoolDirectory pool("union");
    pool.add("narrow", narrow).add("wide", wide);

    ninfer::LoraOptions options;
    options.directory = pool.path();
    options.slots     = 1;

    Discovery discovery = discover_pool(options, lora_pool_spec(), {});
    check(discovery.pool.size() == 2, "both fixtures entered the pool");
    if (discovery.pool.size() != 2) { return 1; }
    // Pool order is the sorted file name.
    check(discovery.pool[0].name == "narrow" && discovery.pool[1].name == "wide",
          "the pool is ordered by file name");
    check(discovery.pool[0].fingerprint != discovery.pool[1].fingerprint,
          "the two fixtures have distinct content fingerprints");

    const SiteTable& table         = discovery.spec.sites;
    const std::size_t narrow_sites = discovery.pool[0].inventory.site_count(table);
    const std::size_t wide_sites   = discovery.pool[1].inventory.site_count(table);
    const std::size_t union_sites  = discovery.profile.inventory.site_count(table);
    check(narrow_sites < wide_sites, "the fixtures carry different inventories");
    check(union_sites >= wide_sites && union_sites >= narrow_sites,
          "the profile is at least the union of both inventories");
    check(discovery.profile.rank >= discovery.pool[0].rank &&
              discovery.profile.rank >= discovery.pool[1].rank,
          "the bank rank covers every pool adapter");
    std::cout << "  discovery: pool of " << discovery.pool.size() << " at rank "
              << discovery.profile.rank << ", union of " << narrow_sites << " and " << wide_sites
              << " sites is " << union_sites << '\n';

    ninfer::DeviceContext device(0);
    Bank bank(std::move(discovery), device);
    check(bank.slots() == 1, "the bank committed one slot");
    check(bank.device_bytes() == bank.profile().slab_bytes, "one slot costs one slab");

    // An unstaged slot must read as an exact no-op, not as whatever the allocator returned.
    const std::vector<unsigned char> empty = read_slot(bank, 0);
    check(all_zero(empty.data(), empty.size()), "an unstaged slot is zero");

    bank.stage(0, 0, device);
    const std::vector<unsigned char> narrow_first = read_slot(bank, 0);
    verify_staged_slab(bank, 0, narrow_first);

    bank.stage(0, 1, device);
    const std::vector<unsigned char> wide_slab = read_slot(bank, 0);
    verify_staged_slab(bank, 1, wide_slab);
    check(narrow_first != wide_slab, "the two adapters occupy the slot differently");

    // Restaging the narrow adapter over the wide one must reproduce its first staging byte for
    // byte. Anything else is residue: the sites the narrow adapter never trained would carry the
    // wide adapter's weights and be applied as if they were its own.
    bank.stage(0, 0, device);
    const std::vector<unsigned char> narrow_again = read_slot(bank, 0);
    check(narrow_again == narrow_first, "restaging leaves no residue of the previous occupant");
    std::cout << "  staging: " << bank.stage_count() << " stages in " << bank.stage_seconds()
              << " s (" << (bank.stage_seconds() / static_cast<double>(bank.stage_count())) * 1e3
              << " ms each) over one " << bank.profile().slab_bytes / (1024 * 1024)
              << " MiB slot\n";

    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "ok\n";
    return 0;
}
