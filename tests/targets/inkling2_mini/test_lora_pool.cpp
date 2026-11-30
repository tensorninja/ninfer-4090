// Inkling 2 Mini LoRA pool identity, union profile, and slot staging.
//
// The slab is the one place the bank's bytes can be read back against the artifact. An
// attention-only and an expert-only adapter of different ranks share one slot, so the profile is
// the union of nine sites per layer at the higher rank. Each staging must reproduce the artifact
// factors with every untrained site and every rank pad exactly zero - per expert for the 3-D
// sites - and restaging must leave no residue of the previous occupant. Wrong bytes here still
// produce plausible text, so no generation check can see them.
//
// The pool identity is the base model: a Qwen adapter cannot enter an Inkling pool and an
// Inkling adapter cannot enter a Qwen pool. This test never loads a base model.
#include "targets/lora_embedding_pool.h"
#include "targets/inkling2_mini/impl/load/lora_bindings.h"

#if NINFER_BUILD_QWEN3_8_27B
#    include "targets/qwen3_8_27b/impl/load/lora_bindings.h"
#endif

#include "runtime/lora/bank.h"

#include "artifact/reader.h"
#include "core/device.h"

#include <cuda_runtime.h>

#include <unistd.h>

#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iostream>
#include <string>
#include <system_error>
#include <vector>

namespace {

using namespace ninfer::runtime::lora;
using ninfer::targets::inkling2_mini::detail::lora_pool_spec;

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

class PoolDirectory {
public:
    explicit PoolDirectory(const char* label) {
        root_ = std::filesystem::temp_directory_path() /
                ("ninfer_inkling_lora_pool_test_" + std::string(label) + "_" +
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

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return root_; }

private:
    std::filesystem::path root_;
};

ninfer::LoraOptions pool_options(const PoolDirectory& pool) {
    ninfer::LoraOptions options;
    options.directory = pool.path();
    options.slots     = 1;
    return options;
}

// Discovery against `spec` must refuse an adapter converted for another base model, naming the
// adapter's base model and the loaded one.
void check_refused(const char* adapter, const PoolSpec& spec, const std::string& foreign_model,
                   const std::string& what) {
    PoolDirectory pool("foreign");
    pool.add("foreign", adapter);
    try {
        (void)discover_pool(pool_options(pool), spec, {});
        check(false, what);
    } catch (const std::exception& error) {
        const std::string message = error.what();
        std::cout << "  refused: " << message << '\n';
        check(message.find("foreign.lora.ninfer: is an adapter for '" + foreign_model +
                           "', but the loaded model is '" + spec.model_id + "'") !=
                  std::string::npos,
              what + ": the error names both base models");
    }
}

std::vector<unsigned char> read_slot(const Bank& bank, std::uint32_t slot) {
    const std::uint64_t slab = bank.profile().slab_bytes;
    std::vector<unsigned char> host(static_cast<std::size_t>(slab));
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

// Every site of one staged adapter against its artifact. A plane is [rank, columns] for A and
// [rows, rank] for B, once per expert for an expert site.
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
        const std::size_t experts = site.experts > 0 ? static_cast<std::size_t>(site.experts) : 1U;
        const auto rows           = static_cast<std::size_t>(site.rows);
        const auto columns        = static_cast<std::size_t>(site.columns);
        const auto bank_rank      = static_cast<std::size_t>(profile.rank);
        const auto a_plane        = bank_rank * columns * 2U;
        const auto b_plane        = rows * bank_rank * 2U;
        if (!entry.inventory.groups[site.group]) {
            check(all_zero(slab.data() + plan.a_offset, a_plane * experts),
                  entry.name + ": untrained site " + site.a + " is not zero");
            check(all_zero(slab.data() + plan.b_offset, b_plane * experts),
                  entry.name + ": untrained site " + site.b + " is not zero");
            continue;
        }
        const ninfer::artifact::PayloadSpan a = reader.payload(site.a);
        const ninfer::artifact::PayloadSpan b = reader.payload(site.b);
        const auto stored_rank                = static_cast<std::size_t>(entry.rank);
        const auto a_stored                   = stored_rank * columns * 2U;
        const auto stored_pitch               = stored_rank * 2U;
        const auto bank_pitch                 = bank_rank * 2U;
        bool a_match                          = true;
        bool a_tail                           = true;
        bool b_match                          = true;
        bool b_tail                           = true;
        for (std::size_t expert = 0; expert < experts; ++expert) {
            const unsigned char* a_out = slab.data() + plan.a_offset + expert * a_plane;
            a_match =
                a_match && std::memcmp(a_out, a.data.data() + expert * a_stored, a_stored) == 0;
            a_tail           = a_tail && all_zero(a_out + a_stored, a_plane - a_stored);
            const auto* b_in = reinterpret_cast<const unsigned char*>(b.data.data()) +
                               expert * rows * stored_pitch;
            const unsigned char* b_out = slab.data() + plan.b_offset + expert * b_plane;
            for (std::size_t row = 0; row < rows; ++row) {
                b_match = b_match && std::memcmp(b_out + row * bank_pitch,
                                                 b_in + row * stored_pitch, stored_pitch) == 0;
                b_tail  = b_tail && all_zero(b_out + row * bank_pitch + stored_pitch,
                                             bank_pitch - stored_pitch);
            }
        }
        check(a.data.size() == a_stored * experts, entry.name + ": " + site.a + " size");
        check(b.data.size() == rows * stored_pitch * experts, entry.name + ": " + site.b + " size");
        check(a_match, entry.name + ": " + site.a + " does not match the artifact");
        check(a_tail, entry.name + ": " + site.a + " rank padding is not zero");
        check(b_match, entry.name + ": " + site.b + " does not match the artifact");
        check(b_tail, entry.name + ": " + site.b + " rank padding is not zero");
    }
}

} // namespace

int main() {
    const char* attention = env_or_null("NINFER_INKLING2_MINI_LORA_ATTN");
    const char* experts   = env_or_null("NINFER_INKLING2_MINI_LORA_EXPERTS");
    if (attention == nullptr || experts == nullptr) {
        std::cout << "skip: NINFER_INKLING2_MINI_LORA_ATTN and NINFER_INKLING2_MINI_LORA_EXPERTS "
                     "are required\n";
        return 77;
    }

#if NINFER_BUILD_QWEN3_8_27B
    const PoolSpec inkling = lora_pool_spec();
    const PoolSpec qwen    = ninfer::targets::qwen3_8_27b::detail::lora_pool_spec(
        ninfer::targets::qwen3_8_27b::detail::WeightsProfile::GroupwiseIntW8Endpoints);
    check_refused(attention, qwen, inkling.model_id, "a Qwen pool refuses an Inkling adapter");
    if (const char* qwen_adapter = env_or_null("NINFER_QWEN3_8_27B_LORA_ZERO")) {
        check_refused(qwen_adapter, inkling, qwen.model_id,
                      "an Inkling pool refuses a Qwen adapter");
    } else {
        std::cout << "  NINFER_QWEN3_8_27B_LORA_ZERO unset: an Inkling pool refusing a Qwen "
                     "adapter is not checked\n";
    }
#endif

    const char* embedding        = env_or_null("NINFER_INKLING2_MINI_LORA_EMBEDDING");
    const char* embedding_narrow = env_or_null("NINFER_INKLING2_MINI_LORA_EMBEDDING_NARROW");
    if (embedding != nullptr && embedding_narrow != nullptr) {
        ninfer::test::check_embedding_pool(lora_pool_spec(), embedding, embedding_narrow, attention,
                                           check);
    } else {
        std::cout << "  NINFER_INKLING2_MINI_LORA_EMBEDDING{,_NARROW} unset: the embedding-head "
                     "region is not checked\n";
    }

    PoolDirectory pool("union");
    pool.add("attention", attention).add("experts", experts);
    Discovery discovery = discover_pool(pool_options(pool), lora_pool_spec(), {});
    check(discovery.pool.size() == 2, "both fixtures entered the pool");
    if (discovery.pool.size() != 2) { return 1; }
    check(discovery.pool[0].name == "attention" && discovery.pool[1].name == "experts",
          "the pool is ordered by file name");
    check(discovery.pool[0].fingerprint != discovery.pool[1].fingerprint,
          "the two fixtures have distinct content fingerprints");

    const SiteTable& table            = discovery.spec.sites;
    const std::size_t attention_sites = discovery.pool[0].inventory.site_count(table);
    const std::size_t expert_sites    = discovery.pool[1].inventory.site_count(table);
    const std::size_t union_sites     = discovery.profile.inventory.site_count(table);
    check(table.sites.size() == 24U * 9U, "the table registers nine sites per stored layer");
    check(union_sites >= attention_sites && union_sites >= expert_sites,
          "the profile covers both inventories");
    check(discovery.profile.rank >= discovery.pool[0].rank &&
              discovery.profile.rank >= discovery.pool[1].rank,
          "the bank rank covers every pool adapter");
    std::cout << "  discovery: ranks " << discovery.pool[0].rank << " and "
              << discovery.pool[1].rank << ", bank rank " << discovery.profile.rank << ", "
              << attention_sites << " + " << expert_sites << " sites, slab "
              << discovery.profile.slab_bytes / (1024 * 1024) << " MiB\n";

    ninfer::DeviceContext device(0);
    Bank bank(std::move(discovery), device);
    check(bank.device_bytes() == bank.profile().slab_bytes, "one slot costs one slab");
    const std::vector<unsigned char> empty = read_slot(bank, 0);
    check(all_zero(empty.data(), empty.size()), "an unstaged slot is zero");

    bank.stage(0, 1, device);
    const std::vector<unsigned char> expert_first = read_slot(bank, 0);
    verify_staged_slab(bank, 1, expert_first);

    bank.stage(0, 0, device);
    const std::vector<unsigned char> attention_slab = read_slot(bank, 0);
    verify_staged_slab(bank, 0, attention_slab);

    bank.stage(0, 1, device);
    check(read_slot(bank, 0) == expert_first,
          "restaging leaves no residue of the previous occupant");
    std::cout << "  staging: " << bank.stage_count() << " stages in " << bank.stage_seconds()
              << " s\n";

    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "ok\n";
    return 0;
}
