#pragma once

// LoRA adapter pool discovery and the device slot bank, shared by every package that serves
// adapters. The package supplies its registered site table, its artifact model id and, when it
// serves decisions, its pointer-head geometry and delimiter names; everything here is
// independent of the model it corrects.
//
// An adapter artifact is a normal `.ninfer` container carrying only BF16 `contiguous-le-v1`
// factors under the identity `{<model id>, lora-bf16}`. It restates no frontend resource, so the
// base artifact remains the sole authority for tokenizer, template and preprocessor configs.
//
// The pool is every conforming adapter under one directory and is unbounded. The device bank is
// a fixed number of slots, each a slab of one adapter, laid out slot-major in a single
// allocation. Every site's slot stride is then the same constant and every plane address is
// deterministic, which is what lets the bank participate in a captured graph: capture freezes
// the bank base pointer, the slab stride and the site geometry, while the selected slot is a
// device-resident per-row value the graph re-reads on every replay. Overwriting a slot's bytes
// is therefore invisible to the captured graph.
//
// One rank and one site inventory describe the whole bank because both are frozen into that
// capture. The profile is the union of every pool adapter's sites at the pool's maximum rank; an
// adapter that trained fewer sites, or trained at a lower rank, stages zeros into the remainder.
// That is exact rather than approximate - a zero factor contributes nothing - and it is the
// padding contract `ninfer/ops/lora.h` already states.
//
// An adapter is of one of three kinds. A generative adapter carries only factors. A decision
// adapter additionally carries the pointer head - the four `decision/head/*` BF16 objects - and the
// `decision/metadata` JSON resource, all five together. An embedding adapter instead carries the
// embedding head - `embedding/head/weight` [D, hidden] and `embedding/head/bias` [D], both BF16 -
// and the `embedding/metadata` resource. When the pool holds any decision adapter every slab gains
// the pointer-head region after its sites, and when it holds any embedding adapter every slab
// gains an embedding-head region of the pool's largest D. Any other occupant stages zeros there,
// which nothing reads because decisions and embeddings select only adapters of their own kind.

#include "artifact/reader.h"
#include "core/arena.h"
#include "core/device.h"
#include "ninfer/types.h"
#include "runtime/decision/decision.h"
#include "runtime/lora/bank_view.h"
#include "runtime/lora/slot_residency.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::runtime::lora {

inline constexpr std::string_view kWeightsId = "lora-bf16";

// One registered correction site: the object names of its two factors and the extents they must
// carry. A plain site stores `a` as [rank, columns] and `b` as [rows, rank]. A per-expert site
// (`experts` > 0) stores one pair per expert, `a` as [experts, rank, columns] and `b` as
// [experts, rows, rank]. Two sites may name the same `a` object - one down-projection shared by
// several up-projections - and it is then placed once in the slab.
struct SiteSpec {
    std::string a;
    std::string b;
    std::int32_t rows    = 0; // N of the destination this site corrects
    std::int32_t columns = 0; // K of the activation this site reads
    std::int32_t experts = 0;
    // Inventory group: the sites an artifact carries or omits together.
    std::uint32_t group = 0;
};

// A package's registered site table. Site and group order are the package's; slab offsets follow
// site order.
struct SiteTable {
    std::vector<SiteSpec> sites;
    // One label per group, for diagnostics.
    std::vector<std::string> groups;
};

// The pointer head geometry, the hidden state it reads (`readout`, the metadata's name for it)
// and the delimiter names a decision adapter's metadata must declare.
struct DecisionHeadSpec {
    std::int32_t hidden      = 0;
    std::int32_t pointer_dim = 0;
    std::string_view readout;
    decision::DelimiterNames delimiters{};
};

// The embedding head geometry, the hidden state it reads (`readout`, the metadata's name for it)
// and the pooling token an embedding adapter's metadata must declare. An adapter's D lies in
// [1, max_dim].
struct EmbeddingHeadSpec {
    std::int32_t hidden  = 0;
    std::int32_t max_dim = 0;
    std::string_view readout;
    std::string_view pooling_token;
};

// A registered object the package recognizes but this weights profile cannot serve, with the
// reason the rejection names.
struct UnservedObject {
    std::string name;
    std::string reason;
};

struct PoolSpec {
    std::string model_id;
    SiteTable sites;
    // Objects of sites outside this weights profile. An artifact carrying one is rejected with its
    // reason rather than as an unknown object.
    std::vector<UnservedObject> unserved;
    // Absent for a package that serves no decisions: decision objects are then unregistered.
    std::optional<DecisionHeadSpec> decision;
    // Absent for a package that serves no embeddings: embedding objects are then unregistered.
    std::optional<EmbeddingHeadSpec> embedding;
};

// Which inventory groups one artifact carries, or the union over the pool.
struct Inventory {
    std::vector<bool> groups;

    [[nodiscard]] bool any() const noexcept;
    void merge(const Inventory& other);
    // Number of sites whose group is present, used only for diagnostics.
    [[nodiscard]] std::size_t site_count(const SiteTable& table) const noexcept;
};

// One site inside a slab. Offsets are byte positions inside one adapter slab, so the same plan
// describes every slot. `present` is a property of the bank profile, not of any single adapter:
// a profile site an adapter never trained is staged as zeros.
struct SitePlan {
    std::uint64_t a_offset = 0;
    std::uint64_t b_offset = 0;
    bool present           = false;
};

// Byte offsets of the pointer head inside one slab: BF16 [pointer_dim, hidden] weights and
// [pointer_dim] biases of the query and key projections.
struct DecisionHeadPlan {
    std::uint64_t query_weight = 0;
    std::uint64_t query_bias   = 0;
    std::uint64_t key_weight   = 0;
    std::uint64_t key_bias     = 0;
};

// Byte offsets of the embedding head inside one slab: BF16 [dim, hidden] weights and [dim] biases,
// where `dim` is the pool's largest embedding D. An adapter of smaller D fills the leading rows.
struct EmbeddingHeadPlan {
    std::int32_t dim     = 0;
    std::uint64_t weight = 0;
    std::uint64_t bias   = 0;
};

// The frozen bank geometry. Built once, before the first slot is staged.
struct BankProfile {
    std::int32_t rank        = 0;
    std::uint64_t slab_bytes = 0;
    Inventory inventory;
    // Parallel to the site table.
    std::vector<SitePlan> sites;
    // Present when the pool holds a decision adapter.
    std::optional<DecisionHeadPlan> decision_head;
    // Present when the pool holds an embedding adapter.
    std::optional<EmbeddingHeadPlan> embedding_head;
};

// Host metadata of a decision adapter, read from its `decision/metadata` resource.
struct DecisionAdapterMetadata {
    float temperature = 1.0F;
    std::string description;
    std::string release_date;
};

// Host metadata of an embedding adapter, read from its `embedding/metadata` resource.
struct EmbeddingAdapterMetadata {
    std::int32_t dim = 0;
    // Ascending; the last is `dim`.
    std::vector<std::uint32_t> matryoshka_dims;
    std::string default_instruction;
    // The longest item, in tokens of its branch, the adapter was trained for.
    std::uint32_t max_item_tokens = 0;
    std::string description;
    std::string release_date;
};

// One discovered adapter. `fingerprint` is the container's SHA-256 content identity and is what
// namespaces the adapter's continuation state; a pool position is a residency detail that must
// never reach a cache key or a persisted image. The fingerprint covers the head and its metadata,
// so a head-only retrain is a different adapter scope.
struct PoolEntry {
    std::string name;
    std::filesystem::path path;
    std::int32_t rank        = 0;
    std::uint64_t file_bytes = 0;
    Fingerprint fingerprint{};
    Inventory inventory;
    LoraAdapterKind kind = LoraAdapterKind::Generative;
    DecisionAdapterMetadata decision;
    EmbeddingAdapterMetadata embedding;
};

// The caller assembles an independent slab while the worker still stages other adapters.
struct Replacement {
    PoolEntry entry;
    std::vector<unsigned char> slab;
};

void require_reload_fit(const BankProfile& profile, const PoolEntry& current,
                        const PoolEntry& candidate);

struct Discovery {
    std::uint32_t slots = 0;

    [[nodiscard]] StartupSlots startup_slots() const noexcept {
        return {slots, static_cast<std::uint32_t>(profile.rank), profile.decision_head.has_value(),
                profile.embedding_head ? static_cast<std::uint32_t>(profile.embedding_head->dim)
                                       : 0U};
    }
    PoolSpec spec;
    std::vector<PoolEntry> pool;
    BankProfile profile;
    artifact::FingerprintCacheOptions fingerprint_cache;
};

// Scans `options.directory` for regular `*.ninfer` files, orders the pool by file name, names
// each adapter by its file name without `.ninfer` and then `.lora`, and builds the union profile.
// Rejects a foreign identity, an unregistered rank, a rank above `options.rank_ceiling`, an
// artifact carrying no registered site, an object outside the site table, a malformed factor,
// decision head or embedding head, and an artifact carrying both heads; any rejected file fails
// the whole discovery.
[[nodiscard]] Discovery discover_pool(const LoraOptions& options, PoolSpec spec,
                                      const artifact::FingerprintCacheOptions& fingerprint_cache);

// The device bank: `slots` slabs in one allocation, plus the pool that can occupy them and the
// pinned slab used to assemble one adapter for upload.
class Bank {
public:
    Bank(Discovery discovery, DeviceContext& device);

    [[nodiscard]] const std::vector<PoolEntry>& pool() const noexcept { return pool_; }

    [[nodiscard]] const PoolSpec& spec() const noexcept { return spec_; }

    [[nodiscard]] const BankProfile& profile() const noexcept { return profile_; }

    [[nodiscard]] SlotResidency& residency() noexcept { return residency_; }

    [[nodiscard]] std::uint32_t slots() const noexcept { return slots_; }

    [[nodiscard]] std::uint64_t device_bytes() const noexcept { return device_bytes_; }

    [[nodiscard]] std::uint64_t pool_file_bytes() const noexcept { return pool_file_bytes_; }

    // The family-independent view, with this bank as its staging mechanism.
    [[nodiscard]] BankView view() noexcept;

    // Slot 0's planes of site `index` of the site table; empty when the site is outside the
    // profile.
    [[nodiscard]] const SiteWeights& site(std::size_t index) const { return sites_.at(index); }

    // Overwrite `slot` with pool entry `index`. The slot's device address does not move, so a
    // captured graph replaying against the bank is unaffected; only the bytes change. The caller
    // owns the guarantee that no live continuation depends on the slot's previous occupant.
    void stage(std::uint32_t slot, std::size_t index, DeviceContext& device);
    // Two-phase form used by admission: all file access, fingerprint verification and host
    // assembly happen before retained lanes are displaced; commit is only the bounded upload.
    // A file that cannot be read or no longer matches the entry's fingerprint fails the
    // selecting request with RequestErrorKind::AdapterUnavailable.
    void prepare(std::size_t index);
    void commit(std::uint32_t slot, DeviceContext& device);
    [[nodiscard]] Replacement prepare_reload(std::size_t index) const;
    void replace(std::uint32_t slot, std::size_t index, Replacement& replacement,
                 DeviceContext& device);
    // Adopts a validated replacement while no Program executes against the bank (a suspended
    // Engine): the entry and its fingerprint change at once, and the slot that held the previous
    // bytes is emptied, so the next selection stages the new file.
    void replace_idle(std::size_t index, Replacement& replacement);
    [[nodiscard]] LoraAdapterInfo describe(const PoolEntry& entry) const;

    [[nodiscard]] std::uint64_t stage_count() const noexcept { return stage_count_; }

    [[nodiscard]] double stage_seconds() const noexcept { return stage_seconds_; }

private:
    void assemble(unsigned char* slab, const PoolEntry& entry,
                  const artifact::Reader& reader) const;
    void adopt(std::size_t index, PoolEntry&& entry);

    PoolSpec spec_;
    std::vector<PoolEntry> pool_;
    // BankView spans point here for the lifetime of the program, including across reloads.
    std::vector<Fingerprint> fingerprints_;
    std::vector<float> decision_temperatures_;
    BankProfile profile_;
    artifact::FingerprintCacheOptions fingerprint_cache_;
    SlotResidency residency_;
    std::uint32_t slots_           = 0;
    std::uint64_t device_bytes_    = 0;
    std::uint64_t pool_file_bytes_ = 0;
    std::unique_ptr<DeviceArena> arena_;
    unsigned char* base_ = nullptr;
    std::optional<PinnedHostBuffer> staging_;
    std::vector<SiteWeights> sites_;
    DecisionHeadWeights decision_head_;
    EmbeddingHeadWeights embedding_head_;
    std::optional<std::size_t> prepared_index_;
    std::chrono::steady_clock::time_point prepare_started_{};
    std::uint64_t stage_count_ = 0;
    double stage_seconds_      = 0.0;
};

// The public description of every pool adapter, in pool order.
[[nodiscard]] std::vector<LoraAdapterInfo> adapter_infos(const Bank& bank);

} // namespace ninfer::runtime::lora
