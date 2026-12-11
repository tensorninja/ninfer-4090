// Qwen4-35B-A3B LoRA pool discovery, union profile, and slot staging.
//
// The site table is checked against its format contract without any adapter: 320 sites in
// layer-major order, QSA sites on layers 3, 7, ..., 39, GDN sites on the other 30, the shared
// expert on all 40, query and gate sharing one lora_a. With two converted adapters
// (NINFER_QWEN4_35B_A3B_LORA_WIDE, every site, and NINFER_QWEN4_35B_A3B_LORA_NARROW, fewer sites
// at a lower rank) it reads a staged slot back and compares it to the artifact byte for byte:
//
//   - a site the bank profile carries but the staged adapter never trained must be exactly zero;
//   - the trailing rank rows of A and the trailing rank columns of every row of B must be exactly
//     zero when a lower-rank adapter is staged into a wider bank;
//   - restaging must leave no residue of the slot's previous occupant.
//
// All three produce plausible output when wrong, so a text-level check cannot see them. With
// NINFER_QWEN4_35B_A3B_LORA_DECISION it also checks that a decision adapter is discovered with
// its pointer head. The test never loads the base
// model and needs about one slab of device memory.
#include "targets/qwen4_35b_a3b/impl/load/lora_bindings.h"

#include "runtime/lora/bank.h"

#include "artifact/reader.h"
#include "core/device.h"

#include <cuda_runtime.h>

#include <unistd.h> // getpid, for a per-process temporary pool directory

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace {

using namespace ninfer::runtime::lora;
using ninfer::targets::qwen4_35b_a3b::detail::WeightsProfile;

PoolSpec pool_spec() {
    return ninfer::targets::qwen4_35b_a3b::detail::lora_pool_spec(WeightsProfile::GroupwiseInt);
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

int finish() {
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "ok\n";
    return 0;
}

// A temporary pool directory of symlinks, so the fixtures stay where they are and the pool names
// are whatever this test wants them to be.
class PoolDirectory {
public:
    explicit PoolDirectory(const char* label) {
        root_ = std::filesystem::temp_directory_path() /
                ("ninfer_qwen4_lora_pool_test_" + std::string(label) + "_" +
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

bool is_qsa_layer(int layer) { return layer % 4 == 3; }

// The registered order: layer-major; QSA query, gate, key, value, output or GDN qkv, z, a, b,
// output; then the shared expert's gate, up and down.
void check_site_table() {
    const PoolSpec spec    = pool_spec();
    const SiteTable& table = spec.sites;
    check(spec.model_id == "qwen4-35b-a3b", "the pool admits the Qwen4 identity");
    check(spec.decision.has_value() && spec.decision->hidden == 2048 &&
              spec.decision->pointer_dim == 256 && spec.decision->readout == "final_mixer",
          "the package registers a 256 x 2048 pointer head read at the final mixer");
    check(spec.embedding.has_value() && spec.embedding->hidden == 2048 &&
              spec.embedding->max_dim == 2048 && spec.embedding->readout == "final_mixer" &&
              spec.embedding->pooling_token == "<|endoftext|>",
          "the package registers an embedding head of up to 2048 rows read at the final mixer");
    check(table.sites.size() == 10U * 8U + 30U * 8U, "320 registered sites");

    struct Expected {
        const char* key;
        int columns;
        int rows;
    };
    const Expected qsa[] = {{"attention/query", 2048, 4096}, {"attention/gate", 2048, 4096},
                            {"attention/key", 2048, 512},    {"attention/value", 2048, 512},
                            {"attention/output", 4096, 2048}};
    const Expected gdn[] = {{"gdn/query_key_value", 2048, 8192},
                            {"gdn/z", 2048, 4096},
                            {"gdn/a", 2048, 32},
                            {"gdn/b", 2048, 32},
                            {"gdn/output", 4096, 2048}};
    const Expected moe[] = {{"moe/shared_gate", 2048, 512},
                            {"moe/shared_up", 2048, 512},
                            {"moe/shared_down", 512, 2048}};
    std::size_t index = 0;
    std::set<std::uint32_t> groups;
    for (int layer = 0; layer < 40 && index < table.sites.size(); ++layer) {
        const std::string prefix = "text/layers/" + std::to_string(layer) + "/";
        std::vector<Expected> expected(is_qsa_layer(layer) ? std::begin(qsa) : std::begin(gdn),
                                       is_qsa_layer(layer) ? std::end(qsa) : std::end(gdn));
        expected.insert(expected.end(), std::begin(moe), std::end(moe));
        for (const Expected& site : expected) {
            if (index >= table.sites.size()) { break; }
            const SiteSpec& actual = table.sites[index++];
            const std::string key  = prefix + site.key;
            const bool shared_a    = key.ends_with("attention/query") ||
                                  key.ends_with("attention/gate");
            const std::string a =
                shared_a ? prefix + "attention/query_gate/lora_a" : key + "/lora_a";
            check(actual.a == a && actual.b == key + "/lora_b",
                  "site order at " + key + " (got " + actual.b + ")");
            check(actual.columns == site.columns && actual.rows == site.rows && actual.experts == 0,
                  "extents of " + key);
            groups.insert(actual.group);
        }
        if (is_qsa_layer(layer)) {
            const SiteSpec& query = table.sites[index - 8];
            const SiteSpec& gate  = table.sites[index - 7];
            check(query.group == gate.group, "query and gate share one group at layer " +
                                                 std::to_string(layer));
        }
    }
    check(index == table.sites.size(), "every site is in its registered position");
    check(groups.size() == table.groups.size() && table.groups.size() == 310U,
          "310 groups: one per site, query and gate together");
}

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
        check(a.data.size() == a_stored, entry.name + ": " + site.a + " has its registered size");
        check(std::memcmp(slab.data() + plan.a_offset, a.data.data(), a_stored) == 0,
              entry.name + ": " + site.a + " does not match the artifact");
        check(all_zero(slab.data() + plan.a_offset + a_stored, a_bytes - a_stored),
              entry.name + ": " + site.a + " rank padding is not zero");
        // B is row-major [rows, rank]: every row carries the artifact's columns then a zero tail.
        const auto stored_pitch = static_cast<std::size_t>(entry.rank) * 2U;
        const auto bank_pitch   = static_cast<std::size_t>(profile.rank) * 2U;
        check(b.data.size() == stored_pitch * static_cast<std::size_t>(site.rows),
              entry.name + ": " + site.b + " has its registered size");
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
    }
}

void check_decision_admitted(const char* decision) {
    PoolDirectory pool("decision");
    pool.add("decision", decision);
    ninfer::LoraOptions options;
    options.directory         = pool.path();
    options.slots             = 1;
    const Discovery discovery = discover_pool(options, pool_spec(), {});
    check(discovery.pool.size() == 1 && discovery.pool[0].kind == ninfer::LoraAdapterKind::Decision,
          "a decision adapter is discovered as a decision adapter");
    check(discovery.profile.decision_head.has_value(), "the bank profile carries a pointer head");
}

} // namespace

int main() {
    check_site_table();

    const char* wide     = env_or_null("NINFER_QWEN4_35B_A3B_LORA_WIDE");
    const char* narrow   = env_or_null("NINFER_QWEN4_35B_A3B_LORA_NARROW");
    const char* decision = env_or_null("NINFER_QWEN4_35B_A3B_LORA_DECISION");
    if (decision != nullptr) { check_decision_admitted(decision); }
    if (wide == nullptr || narrow == nullptr) {
        if (failures != 0) { return finish(); }
        std::cout << "site table ok; skip staging: NINFER_QWEN4_35B_A3B_LORA_WIDE and "
                     "NINFER_QWEN4_35B_A3B_LORA_NARROW are required\n";
        return 77;
    }

    // An every-site adapter and a narrower, lower-rank one in one pool: the profile is their
    // union at the wider rank.
    PoolDirectory pool("union");
    pool.add("narrow", narrow).add("wide", wide);
    ninfer::LoraOptions options;
    options.directory = pool.path();
    options.slots     = 2;

    Discovery discovery = discover_pool(options, pool_spec(), {});
    check(discovery.pool.size() == 2, "both fixtures entered the pool");
    if (discovery.pool.size() != 2) { return finish(); }
    check(discovery.pool[0].name == "narrow" && discovery.pool[1].name == "wide",
          "the pool is ordered by file name");
    const SiteTable& table         = discovery.spec.sites;
    const std::size_t narrow_sites = discovery.pool[0].inventory.site_count(table);
    const std::size_t wide_sites   = discovery.pool[1].inventory.site_count(table);
    const std::size_t union_sites  = discovery.profile.inventory.site_count(table);
    check(wide_sites == table.sites.size(), "the wide fixture trains every registered site");
    check(narrow_sites < wide_sites, "the fixtures carry different inventories");
    check(union_sites == wide_sites, "the profile is the union of both inventories");
    check(discovery.pool[0].rank < discovery.pool[1].rank,
          "the narrow fixture is stored at a lower rank");
    check(discovery.profile.rank == discovery.pool[1].rank, "the bank rank is the pool maximum");
    std::cout << "  discovery: pool of 2 at rank " << discovery.profile.rank << ", union of "
              << narrow_sites << " and " << wide_sites << " sites is " << union_sites << '\n';

    ninfer::DeviceContext device(0);
    Bank bank(std::move(discovery), device);
    check(bank.slots() == 2, "the bank committed two slots");
    check(bank.device_bytes() == 2U * bank.profile().slab_bytes, "each slot costs one slab");
    std::cout << "  slab: " << bank.profile().slab_bytes << " bytes ("
              << static_cast<double>(bank.profile().slab_bytes) / (1024.0 * 1024.0)
              << " MiB) per slot at rank " << bank.profile().rank << '\n';

    // An unstaged slot must read as an exact no-op.
    check(all_zero(read_slot(bank, 1).data(), bank.profile().slab_bytes), "an unstaged slot is zero");

    bank.stage(1, 0, device);
    const std::vector<unsigned char> narrow_first = read_slot(bank, 1);
    verify_staged_slab(bank, 0, narrow_first);
    check(all_zero(read_slot(bank, 0).data(), bank.profile().slab_bytes),
          "staging slot 1 leaves slot 0 untouched");

    bank.stage(1, 1, device);
    const std::vector<unsigned char> wide_slab = read_slot(bank, 1);
    verify_staged_slab(bank, 1, wide_slab);
    check(narrow_first != wide_slab, "the two adapters occupy the slot differently");

    bank.stage(1, 0, device);
    check(read_slot(bank, 1) == narrow_first,
          "restaging leaves no residue of the previous occupant");
    std::cout << "  staging: " << bank.stage_count() << " stages, "
              << (bank.stage_seconds() / static_cast<double>(bank.stage_count())) * 1e3
              << " ms each\n";
    return finish();
}
