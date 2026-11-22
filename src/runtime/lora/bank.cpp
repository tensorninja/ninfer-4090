#include "runtime/lora/bank.h"
#include "runtime/decision/plan.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <map>
#include <set>
#include <span>
#include <stdexcept>
#include <system_error>
#include <utility>
#include <variant>

namespace ninfer::runtime::lora {
namespace {

using artifact::NumericFormat;

constexpr std::uint64_t kSlabAlignment = 256;

// The decision objects: the pointer head's four BF16 tensors and its metadata resource. A
// decision adapter carries all five; a generative adapter carries none.
constexpr std::string_view kHeadQueryWeight                = "decision/head/query/weight";
constexpr std::string_view kHeadQueryBias                  = "decision/head/query/bias";
constexpr std::string_view kHeadKeyWeight                  = "decision/head/key/weight";
constexpr std::string_view kHeadKeyBias                    = "decision/head/key/bias";
constexpr std::string_view kDecisionMetadata               = "decision/metadata";
constexpr std::array<std::string_view, 5> kDecisionObjects = {
    kHeadQueryWeight, kHeadQueryBias, kHeadKeyWeight, kHeadKeyBias, kDecisionMetadata};

// `decision/metadata` is one JSON object with exactly these members.
constexpr std::string_view kDecisionFormat               = "ninfer-decision-head";
constexpr std::int64_t kDecisionFormatVersion            = 1;
constexpr std::array<std::string_view, 5> kDelimiterKeys = {"state", "question", "option_open",
                                                            "option_close", "decide"};
constexpr std::array<std::string_view, 12> kDecisionMetadataKeys = {
    "format",  "format_version", "pointer_dim", "hidden_size", "logit_scale",  "temperature",
    "readout", "escape",         "delimiters",  "description", "release_date", "base_model"};

bool registered_rank(std::int32_t rank) {
    return rank == 8 || rank == 16 || rank == 32 || rank == 64;
}

std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

std::uint64_t expert_planes(const SiteSpec& site) {
    return site.experts > 0 ? static_cast<std::uint64_t>(site.experts) : 1U;
}

// Reads one factor's descriptor and checks it against the registered shape. Returns its rank,
// or nullopt when the object is absent. Shape errors are hard: an adapter that names a
// registered object must carry it at the registered extents.
std::optional<std::int32_t> factor_rank(const artifact::Reader& reader, const std::string& name,
                                        std::int32_t experts, std::int32_t expected_other,
                                        bool rank_is_leading) {
    const artifact::ObjectDescriptor* object = reader.find(name);
    if (object == nullptr) { return std::nullopt; }
    const auto* tensor     = std::get_if<artifact::TensorDescriptor>(object);
    const std::size_t dims = experts > 0 ? 3U : 2U;
    if (tensor == nullptr || tensor->shape.size() != dims) {
        throw artifact::ArtifactError(name + (experts > 0
                                                  ? ": a per-expert LoRA factor must be a "
                                                    "rank-three tensor"
                                                  : ": a LoRA factor must be a rank-two tensor"));
    }
    if (tensor->format != NumericFormat::BF16 ||
        tensor->layout != artifact::StorageLayout::ContiguousLeV1) {
        throw artifact::ArtifactError(name + ": a LoRA factor must be BF16 contiguous-le-v1");
    }
    if (experts > 0 && tensor->shape[0] != static_cast<std::uint64_t>(experts)) {
        throw artifact::ArtifactError(name + ": expected " + std::to_string(experts) +
                                      " experts, found " + std::to_string(tensor->shape[0]));
    }
    const std::size_t first   = dims - 2U;
    const std::uint64_t rank  = rank_is_leading ? tensor->shape[first] : tensor->shape[first + 1];
    const std::uint64_t other = rank_is_leading ? tensor->shape[first + 1] : tensor->shape[first];
    if (other != static_cast<std::uint64_t>(expected_other)) {
        throw artifact::ArtifactError(name + ": expected extent " + std::to_string(expected_other) +
                                      ", found " + std::to_string(other));
    }
    return static_cast<std::int32_t>(rank);
}

// Reads one inventory group: every distinct factor its sites name, all present or all absent, at
// one rank, which must be the artifact's single rank.
bool read_group(const artifact::Reader& reader, const SiteTable& table, std::uint32_t group,
                const std::vector<std::size_t>& sites, std::int32_t& rank) {
    std::set<std::string_view> read;
    std::optional<std::int32_t> group_rank;
    bool any         = false;
    bool complete    = true;
    bool same_rank   = true;
    const auto visit = [&](const std::string& name, std::int32_t experts, std::int32_t other,
                           bool rank_is_leading) {
        if (!read.insert(name).second) { return; }
        const std::optional<std::int32_t> found =
            factor_rank(reader, name, experts, other, rank_is_leading);
        if (!found) {
            complete = false;
            return;
        }
        any        = true;
        same_rank  = same_rank && (!group_rank || *group_rank == *found);
        group_rank = found;
    };
    for (const std::size_t index : sites) {
        const SiteSpec& site = table.sites[index];
        visit(site.a, site.experts, site.columns, true);
        visit(site.b, site.experts, site.rows, false);
    }
    const std::string& label = table.groups[group];
    if (!any) { return false; }
    if (!complete) {
        throw artifact::ArtifactError("LoRA site '" + label +
                                      "' is incomplete: every factor is required");
    }
    if (!same_rank) {
        throw artifact::ArtifactError("LoRA site '" + label +
                                      "' disagrees on rank between its "
                                      "factors");
    }
    if (rank != 0 && rank != *group_rank) {
        throw artifact::ArtifactError("LoRA site '" + label + "' has rank " +
                                      std::to_string(*group_rank) +
                                      ", but the artifact already uses " + std::to_string(rank) +
                                      "; one artifact carries exactly one rank");
    }
    rank = *group_rank;
    return true;
}

std::vector<std::vector<std::size_t>> group_sites(const SiteTable& table) {
    std::vector<std::vector<std::size_t>> groups(table.groups.size());
    for (std::size_t index = 0; index < table.sites.size(); ++index) {
        const SiteSpec& site = table.sites[index];
        if (site.group >= groups.size() || site.rows <= 0 || site.columns <= 0 ||
            site.experts < 0) {
            throw std::logic_error("LoRA site table entry '" + site.a + "' is malformed");
        }
        groups[site.group].push_back(index);
    }
    return groups;
}

// Walks the whole registered site table against one artifact, producing its inventory and rank.
void read_inventory(const artifact::Reader& reader, const PoolSpec& spec,
                    const std::vector<std::vector<std::size_t>>& groups, Inventory& inventory,
                    std::int32_t& rank) {
    std::set<std::string_view> registered;
    for (const SiteSpec& site : spec.sites.sites) {
        registered.insert(site.a);
        registered.insert(site.b);
    }
    if (spec.decision) { registered.insert(kDecisionObjects.begin(), kDecisionObjects.end()); }
    for (const artifact::ObjectDescriptor& object : reader.objects()) {
        const std::string_view name = artifact::object_name(object);
        if (!registered.contains(name)) {
            throw artifact::ArtifactError("unregistered LoRA object '" + std::string(name) + "'");
        }
    }
    inventory.groups.assign(groups.size(), false);
    for (std::uint32_t group = 0; group < groups.size(); ++group) {
        inventory.groups[group] = read_group(reader, spec.sites, group, groups[group], rank);
    }
}

std::vector<std::uint64_t> head_shape(const DecisionHeadSpec& head, std::string_view name) {
    if (name == kHeadQueryWeight || name == kHeadKeyWeight) {
        return {static_cast<std::uint64_t>(head.pointer_dim),
                static_cast<std::uint64_t>(head.hidden)};
    }
    return {static_cast<std::uint64_t>(head.pointer_dim)};
}

void require_head_tensor(const artifact::Reader& reader, const DecisionHeadSpec& head,
                         std::string_view name) {
    const auto* tensor = std::get_if<artifact::TensorDescriptor>(reader.find(name));
    if (tensor == nullptr) {
        throw artifact::ArtifactError(std::string(name) + ": a decision head object is a tensor");
    }
    if (tensor->format != NumericFormat::BF16 ||
        tensor->layout != artifact::StorageLayout::ContiguousLeV1) {
        throw artifact::ArtifactError(std::string(name) +
                                      ": a decision head tensor must be BF16 contiguous-le-v1");
    }
    if (tensor->shape != head_shape(head, name)) {
        throw artifact::ArtifactError(
            std::string(name) + ": decision head shape is not [" +
            std::to_string(head.pointer_dim) +
            (name.ends_with("/weight") ? ", " + std::to_string(head.hidden) : std::string()) + "]");
    }
}

// YYYY-MM-DD with a month and day in range. The converter checks the calendar.
bool valid_release_date(std::string_view date) {
    if (date.size() != 10 || date[4] != '-' || date[7] != '-') { return false; }
    for (const std::size_t index : {0U, 1U, 2U, 3U, 5U, 6U, 8U, 9U}) {
        if (date[index] < '0' || date[index] > '9') { return false; }
    }
    const int month = (date[5] - '0') * 10 + (date[6] - '0');
    const int day   = (date[8] - '0') * 10 + (date[9] - '0');
    return month >= 1 && month <= 12 && day >= 1 && day <= 31;
}

const nlohmann::json& metadata_member(const nlohmann::json& metadata, std::string_view key) {
    const auto found = metadata.find(key);
    if (found == metadata.end()) {
        throw artifact::ArtifactError("decision/metadata lacks '" + std::string(key) + "'");
    }
    return *found;
}

std::string metadata_string(const nlohmann::json& metadata, std::string_view key) {
    const nlohmann::json& value = metadata_member(metadata, key);
    if (!value.is_string()) {
        throw artifact::ArtifactError("decision/metadata '" + std::string(key) +
                                      "' is not a string");
    }
    return value.get<std::string>();
}

std::int64_t metadata_integer(const nlohmann::json& metadata, std::string_view key) {
    const nlohmann::json& value = metadata_member(metadata, key);
    if (!value.is_number_integer()) {
        throw artifact::ArtifactError("decision/metadata '" + std::string(key) +
                                      "' is not an integer");
    }
    return value.get<std::int64_t>();
}

double metadata_number(const nlohmann::json& metadata, std::string_view key) {
    const nlohmann::json& value = metadata_member(metadata, key);
    if (!value.is_number()) {
        throw artifact::ArtifactError("decision/metadata '" + std::string(key) +
                                      "' is not a number");
    }
    return value.get<double>();
}

// Validates the registered metadata contract: the head geometry and scale the package executes,
// kev's readout, escape rule and the package's delimiters, and the host metadata the product
// layer publishes.
DecisionAdapterMetadata parse_decision_metadata(std::span<const std::byte> bytes,
                                                const DecisionHeadSpec& head) {
    const std::string_view text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    nlohmann::json metadata;
    try {
        metadata = nlohmann::json::parse(text);
    } catch (const nlohmann::json::exception& error) {
        throw artifact::ArtifactError(std::string("decision/metadata is not JSON: ") +
                                      error.what());
    }
    if (!metadata.is_object()) {
        throw artifact::ArtifactError("decision/metadata is not a JSON object");
    }
    for (const auto& [key, value] : metadata.items()) {
        (void)value;
        if (std::find(kDecisionMetadataKeys.begin(), kDecisionMetadataKeys.end(), key) ==
            kDecisionMetadataKeys.end()) {
            throw artifact::ArtifactError("decision/metadata has unregistered member '" + key +
                                          "'");
        }
    }
    if (metadata_string(metadata, "format") != kDecisionFormat ||
        metadata_integer(metadata, "format_version") != kDecisionFormatVersion) {
        throw artifact::ArtifactError("decision/metadata is not " + std::string(kDecisionFormat) +
                                      " version " + std::to_string(kDecisionFormatVersion));
    }
    if (metadata_integer(metadata, "pointer_dim") != head.pointer_dim ||
        metadata_integer(metadata, "hidden_size") != head.hidden) {
        throw artifact::ArtifactError("decision/metadata head geometry is not [" +
                                      std::to_string(head.pointer_dim) + ", " +
                                      std::to_string(head.hidden) + "]");
    }
    // The pointer logit is (k . q) / sqrt(pointer_dim) / T; the scale is fixed by the geometry.
    if (metadata_number(metadata, "logit_scale") !=
        1.0 / std::sqrt(static_cast<double>(head.pointer_dim))) {
        throw artifact::ArtifactError("decision/metadata logit_scale is not 1/sqrt(pointer_dim)");
    }
    if (metadata_string(metadata, "readout") != "final_norm" ||
        metadata_string(metadata, "escape") != "kev-v1") {
        throw artifact::ArtifactError(
            "decision/metadata readout/escape is not the registered final_norm/kev-v1");
    }
    const nlohmann::json& delimiters = metadata_member(metadata, "delimiters");
    if (!delimiters.is_object() || delimiters.size() != kDelimiterKeys.size()) {
        throw artifact::ArtifactError("decision/metadata delimiters is not the five-member object");
    }
    for (std::size_t index = 0; index < kDelimiterKeys.size(); ++index) {
        const auto found = delimiters.find(kDelimiterKeys[index]);
        if (found == delimiters.end() || !found->is_string() ||
            found->get<std::string>() != head.delimiters[index]) {
            throw artifact::ArtifactError("decision/metadata delimiter '" +
                                          std::string(kDelimiterKeys[index]) + "' is not " +
                                          std::string(head.delimiters[index]));
        }
    }

    DecisionAdapterMetadata parsed;
    const double temperature = metadata_number(metadata, "temperature");
    parsed.temperature       = static_cast<float>(temperature);
    if (!std::isfinite(parsed.temperature) || parsed.temperature <= 0.0F ||
        static_cast<double>(parsed.temperature) != temperature) {
        throw artifact::ArtifactError(
            "decision/metadata temperature is not a positive finite FP32 value");
    }
    if (!std::isfinite(decision::pointer_logit_scale(head.pointer_dim, parsed.temperature))) {
        throw artifact::ArtifactError(
            "decision/metadata temperature overflows the FP32 pointer logit scale");
    }
    parsed.description  = metadata_string(metadata, "description");
    parsed.release_date = metadata_string(metadata, "release_date");
    if (!valid_release_date(parsed.release_date)) {
        throw artifact::ArtifactError("decision/metadata release_date is not YYYY-MM-DD");
    }
    (void)metadata_string(metadata, "base_model");
    return parsed;
}

// Reads the decision objects. Returns the adapter's kind; a partial set is malformed. A package
// without a head spec registers no decision object, so read_inventory has already rejected them.
LoraAdapterKind read_decision(const artifact::Reader& reader, const PoolSpec& spec,
                              DecisionAdapterMetadata& metadata) {
    if (!spec.decision) { return LoraAdapterKind::Generative; }
    std::size_t present = 0;
    for (const std::string_view name : kDecisionObjects) {
        present += reader.find(name) != nullptr ? 1U : 0U;
    }
    if (present == 0) { return LoraAdapterKind::Generative; }
    if (present != kDecisionObjects.size()) {
        throw artifact::ArtifactError(
            "decision adapter is incomplete: the four decision/head tensors and "
            "decision/metadata are required together");
    }
    for (const std::string_view name : kDecisionObjects) {
        if (name != kDecisionMetadata) { require_head_tensor(reader, *spec.decision, name); }
    }
    if (std::get_if<artifact::ResourceDescriptor>(reader.find(kDecisionMetadata)) == nullptr) {
        throw artifact::ArtifactError("decision/metadata is not a resource");
    }
    metadata = parse_decision_metadata(reader.payload(kDecisionMetadata).data, *spec.decision);
    return LoraAdapterKind::Decision;
}

// Assigns slab offsets. A factor named by two sites - a shared down-projection - is placed
// exactly once.
class SlabBuilder {
public:
    std::uint64_t place(const std::string& name, std::uint64_t bytes) {
        const auto existing = placed_.find(name);
        if (existing != placed_.end()) { return existing->second; }
        const std::uint64_t offset = cursor_;
        cursor_                    = align_up(cursor_ + bytes, kSlabAlignment);
        placed_.emplace(name, offset);
        return offset;
    }

    [[nodiscard]] std::uint64_t bytes() const noexcept { return cursor_; }

private:
    std::map<std::string, std::uint64_t> placed_;
    std::uint64_t cursor_ = 0;
};

BankProfile build_bank_profile(const PoolSpec& spec, const Inventory& inventory, std::int32_t rank,
                               bool decision_head) {
    BankProfile profile;
    profile.rank      = rank;
    profile.inventory = inventory;
    profile.sites.resize(spec.sites.sites.size());

    SlabBuilder slab;
    const auto rank_bytes = static_cast<std::uint64_t>(rank) * 2U;
    for (std::size_t index = 0; index < spec.sites.sites.size(); ++index) {
        const SiteSpec& site = spec.sites.sites[index];
        if (!inventory.groups[site.group]) { continue; }
        const std::uint64_t planes = expert_planes(site);
        profile.sites[index]       = SitePlan{
                  .a_offset =
                slab.place(site.a, planes * rank_bytes * static_cast<std::uint64_t>(site.columns)),
                  .b_offset =
                slab.place(site.b, planes * rank_bytes * static_cast<std::uint64_t>(site.rows)),
                  .present = true,
        };
    }
    if (decision_head) {
        const auto pointer    = static_cast<std::uint64_t>(spec.decision->pointer_dim);
        const auto weight     = pointer * static_cast<std::uint64_t>(spec.decision->hidden) * 2U;
        profile.decision_head = DecisionHeadPlan{
            .query_weight = slab.place(std::string(kHeadQueryWeight), weight),
            .query_bias   = slab.place(std::string(kHeadQueryBias), pointer * 2U),
            .key_weight   = slab.place(std::string(kHeadKeyWeight), weight),
            .key_bias     = slab.place(std::string(kHeadKeyBias), pointer * 2U),
        };
    }
    profile.slab_bytes = align_up(slab.bytes(), kSlabAlignment);
    return profile;
}

// Strips the conventional adapter suffixes so a pool name is the file's stem: a file named
// `math7.lora.ninfer` is selected as `math7`.
std::string pool_name(const std::filesystem::path& path) {
    std::string name                          = path.filename().string();
    static constexpr std::string_view kNinfer = ".ninfer";
    static constexpr std::string_view kLora   = ".lora";
    if (name.size() > kNinfer.size() &&
        name.compare(name.size() - kNinfer.size(), kNinfer.size(), kNinfer) == 0) {
        name.resize(name.size() - kNinfer.size());
    }
    if (name.size() > kLora.size() &&
        name.compare(name.size() - kLora.size(), kLora.size(), kLora) == 0) {
        name.resize(name.size() - kLora.size());
    }
    return name;
}

// Copies one A plane into the pinned slab, zero-padding the rank. `stored_rank` rows carry the
// artifact's values and the remainder is zero, which contributes nothing to the product and so
// reproduces the adapter's trained delta exactly at the bank rank. A is row-major
// [rank, columns], so the padding is a contiguous tail.
void stage_a_factor(unsigned char* destination, const std::byte* source, std::int32_t stored_rank,
                    std::int32_t bank_rank, std::int32_t columns) {
    const std::size_t stored =
        static_cast<std::size_t>(stored_rank) * static_cast<std::size_t>(columns) * 2U;
    const std::size_t total =
        static_cast<std::size_t>(bank_rank) * static_cast<std::size_t>(columns) * 2U;
    std::memcpy(destination, source, stored);
    if (total > stored) { std::memset(destination + stored, 0, total - stored); }
}

// B is row-major [rows, rank], so the padding is a tail inside every row.
void stage_b_factor(unsigned char* destination, const std::byte* source, std::int32_t stored_rank,
                    std::int32_t bank_rank, std::int32_t rows) {
    const std::size_t stored_pitch = static_cast<std::size_t>(stored_rank) * 2U;
    const std::size_t bank_pitch   = static_cast<std::size_t>(bank_rank) * 2U;
    if (stored_pitch == bank_pitch) {
        std::memcpy(destination, source, bank_pitch * static_cast<std::size_t>(rows));
        return;
    }
    for (std::int32_t row = 0; row < rows; ++row) {
        unsigned char* out = destination + static_cast<std::size_t>(row) * bank_pitch;
        std::memcpy(out, source + static_cast<std::size_t>(row) * stored_pitch, stored_pitch);
        std::memset(out + stored_pitch, 0, bank_pitch - stored_pitch);
    }
}

SiteWeights bind_site(const SiteSpec& site, const SitePlan& plan, unsigned char* slab_base,
                      std::uint64_t slab_bytes, std::int32_t rank) {
    if (!plan.present) { return {}; }
    SiteWeights view;
    if (site.experts > 0) {
        view.a = Tensor(slab_base + plan.a_offset, DType::BF16, {site.columns, rank, site.experts});
        view.b = Tensor(slab_base + plan.b_offset, DType::BF16, {rank, site.rows, site.experts});
    } else {
        view.a = Tensor(slab_base + plan.a_offset, DType::BF16, {site.columns, rank});
        view.b = Tensor(slab_base + plan.b_offset, DType::BF16, {rank, site.rows});
    }
    view.a_adapter_stride = slab_bytes;
    view.b_adapter_stride = slab_bytes;
    return view;
}

} // namespace

bool Inventory::any() const noexcept {
    return std::find(groups.begin(), groups.end(), true) != groups.end();
}

void Inventory::merge(const Inventory& other) {
    if (groups.size() < other.groups.size()) { groups.resize(other.groups.size(), false); }
    for (std::size_t index = 0; index < other.groups.size(); ++index) {
        groups[index] = groups[index] || other.groups[index];
    }
}

std::size_t Inventory::site_count(const SiteTable& table) const noexcept {
    std::size_t count = 0;
    for (const SiteSpec& site : table.sites) {
        count += site.group < groups.size() && groups[site.group] ? 1U : 0U;
    }
    return count;
}

DecisionHeadPlanes DecisionHeadWeights::slot(std::int32_t slot, std::uint32_t slots) const {
    if (!present() || slot < 0 || static_cast<std::uint32_t>(slot) >= slots) {
        throw std::logic_error("decision adapter slot holds no pointer head");
    }
    const auto at = [&](const Tensor& plane) {
        Tensor out = plane;
        out.data =
            static_cast<std::uint8_t*>(plane.data) + slot_stride * static_cast<std::size_t>(slot);
        return out;
    };
    return DecisionHeadPlanes{at(query_weight), at(query_bias), at(key_weight), at(key_bias)};
}

std::string adapter_scope(std::span<const Fingerprint> fingerprints, std::int32_t adapter) {
    if (adapter < 0) { return "base"; }
    if (static_cast<std::size_t>(adapter) >= fingerprints.size()) {
        throw std::invalid_argument("selected LoRA adapter is outside the pool");
    }
    static constexpr char kHex[]   = "0123456789abcdef";
    const Fingerprint& fingerprint = fingerprints[static_cast<std::size_t>(adapter)];
    std::string scope;
    scope.reserve(fingerprint.size() * 2U);
    for (const std::uint8_t byte : fingerprint) {
        scope.push_back(kHex[byte >> 4]);
        scope.push_back(kHex[byte & 0x0FU]);
    }
    return scope;
}

Discovery discover_pool(const LoraOptions& options, PoolSpec spec,
                        const artifact::FingerprintCacheOptions& fingerprint_cache) {
    Discovery discovery;
    discovery.fingerprint_cache = fingerprint_cache;
    discovery.spec              = std::move(spec);
    const PoolSpec& pool_spec   = discovery.spec;
    if (options.directory.empty()) { return discovery; }
    if (options.slots == 0) {
        throw std::invalid_argument("a LoRA adapter directory needs at least one resident slot");
    }

    std::error_code error;
    if (!std::filesystem::is_directory(options.directory, error)) {
        throw std::invalid_argument("LoRA adapter directory '" + options.directory.string() +
                                    "' is not a directory");
    }
    if (options.rank_ceiling != 0 && !registered_rank(options.rank_ceiling)) {
        throw std::invalid_argument("LoRA rank ceiling " + std::to_string(options.rank_ceiling) +
                                    " is not registered; supported ranks are 8, 16, 32, 64");
    }
    const std::vector<std::vector<std::size_t>> groups = group_sites(pool_spec.sites);

    std::vector<std::filesystem::path> candidates;
    for (const std::filesystem::directory_entry& entry :
         std::filesystem::directory_iterator(options.directory)) {
        if (!entry.is_regular_file()) { continue; }
        if (entry.path().extension() != ".ninfer") { continue; }
        candidates.push_back(entry.path());
    }
    // Pool order is the sorted file name, so a pool index is reproducible across processes even
    // though nothing persisted depends on it.
    std::sort(candidates.begin(), candidates.end());

    std::vector<std::string> rejected;
    std::set<std::string> seen;
    std::int32_t bank_rank = 0;
    bool any_decision      = false;
    Inventory united;
    united.groups.assign(groups.size(), false);
    for (const std::filesystem::path& path : candidates) {
        const std::string name = pool_name(path);
        try {
            if (name.empty()) { throw artifact::ArtifactError("empty adapter name"); }
            artifact::Reader reader(path, fingerprint_cache, artifact::FingerprintProgress{});
            const artifact::ArtifactIdentity& identity = reader.identity();
            if (identity.weights_id == std::string(kWeightsId) &&
                identity.model_id != pool_spec.model_id) {
                throw artifact::ArtifactError("is an adapter for '" + identity.model_id +
                                              "', but the loaded model is '" + pool_spec.model_id +
                                              "'");
            }
            if (identity.model_id != pool_spec.model_id ||
                identity.weights_id != std::string(kWeightsId)) {
                throw artifact::ArtifactError(
                    "identity is '" + identity.model_id + "/" + identity.weights_id + "', not '" +
                    pool_spec.model_id + "/" + std::string(kWeightsId) + "'");
            }
            PoolEntry entry;
            entry.name = name;
            entry.path = path;
            read_inventory(reader, pool_spec, groups, entry.inventory, entry.rank);
            if (!entry.inventory.any()) {
                throw artifact::ArtifactError("carries no registered site, so it corrects nothing");
            }
            entry.kind = read_decision(reader, pool_spec, entry.decision);
            if (!registered_rank(entry.rank)) {
                throw artifact::ArtifactError("rank " + std::to_string(entry.rank) +
                                              " is not registered; supported ranks are 8, 16, 32,"
                                              " 64");
            }
            if (options.rank_ceiling != 0 && entry.rank > options.rank_ceiling) {
                throw artifact::ArtifactError("rank " + std::to_string(entry.rank) +
                                              " exceeds the configured ceiling " +
                                              std::to_string(options.rank_ceiling));
            }
            if (!seen.insert(entry.name).second) {
                throw artifact::ArtifactError("adapter name '" + entry.name +
                                              "' is already in the pool");
            }
            entry.file_bytes  = reader.file_bytes();
            entry.fingerprint = reader.content_fingerprint();
            bank_rank         = std::max(bank_rank, entry.rank);
            any_decision      = any_decision || entry.kind == LoraAdapterKind::Decision;
            united.merge(entry.inventory);
            discovery.pool.push_back(std::move(entry));
        } catch (const std::exception& failure) {
            rejected.push_back(path.filename().string() + ": " + failure.what());
        }
    }

    // A foreign, corrupt or over-rank file fails the load rather than being silently absent.
    if (!rejected.empty()) {
        std::string detail;
        for (const std::string& reason : rejected) {
            detail += detail.empty() ? "" : "; ";
            detail += reason;
        }
        throw std::invalid_argument("LoRA adapter directory '" + options.directory.string() +
                                    "' contains an unusable adapter: " + detail);
    }
    if (discovery.pool.empty()) {
        throw std::invalid_argument("LoRA adapter directory '" + options.directory.string() +
                                    "' holds no '.ninfer' adapter");
    }

    discovery.slots =
        static_cast<std::uint32_t>(std::min<std::size_t>(options.slots, discovery.pool.size()));
    discovery.profile = build_bank_profile(pool_spec, united, bank_rank, any_decision);
    return discovery;
}

Bank::Bank(Discovery discovery, DeviceContext& device)
    : spec_(std::move(discovery.spec)), pool_(std::move(discovery.pool)),
      profile_(std::move(discovery.profile)),
      fingerprint_cache_(std::move(discovery.fingerprint_cache)) {
    if (pool_.empty()) { throw std::invalid_argument("a LoRA bank needs at least one adapter"); }
    if (discovery.slots == 0) {
        throw std::invalid_argument("a LoRA bank needs at least one slot");
    }
    slots_ = discovery.slots;

    for (const PoolEntry& entry : pool_) { pool_file_bytes_ += entry.file_bytes; }

    const std::uint64_t slab = profile_.slab_bytes;
    device_bytes_            = slab * slots_;
    arena_ =
        std::make_unique<DeviceArena>(static_cast<std::size_t>(device_bytes_) + kSlabAlignment);
    const DeviceSpan storage =
        arena_->alloc_bytes(static_cast<std::size_t>(device_bytes_), kSlabAlignment);
    base_ = static_cast<unsigned char*>(storage.data);
    // A slot the engine has not staged yet must read as an exact no-op rather than as whatever
    // the allocator handed back, because the captured graph reads every slot's geometry
    // unconditionally and only the per-row index decides which one contributes.
    CUDA_CHECK(cudaMemsetAsync(base_, 0, static_cast<std::size_t>(device_bytes_), device.stream));

    staging_.emplace(static_cast<std::size_t>(slab));

    sites_.reserve(spec_.sites.sites.size());
    for (std::size_t index = 0; index < spec_.sites.sites.size(); ++index) {
        sites_.push_back(
            bind_site(spec_.sites.sites[index], profile_.sites[index], base_, slab, profile_.rank));
    }
    if (profile_.decision_head) {
        // Weights are row-major [pointer_dim, hidden]; shapes list the contiguous extent first.
        const DecisionHeadPlan& head = *profile_.decision_head;
        const std::int32_t hidden    = spec_.decision->hidden;
        const std::int32_t pointer   = spec_.decision->pointer_dim;
        decision_head_.query_weight =
            Tensor(base_ + head.query_weight, DType::BF16, {hidden, pointer});
        decision_head_.query_bias = Tensor(base_ + head.query_bias, DType::BF16, {pointer});
        decision_head_.key_weight = Tensor(base_ + head.key_weight, DType::BF16, {hidden, pointer});
        decision_head_.key_bias   = Tensor(base_ + head.key_bias, DType::BF16, {pointer});
        decision_head_.slot_stride = static_cast<std::size_t>(slab);
    }
    device.synchronize();
}

BankView Bank::view() noexcept {
    BankView view;
    view.slots        = slots_;
    view.pool_size    = static_cast<std::uint32_t>(pool_.size());
    view.rank         = profile_.rank;
    view.bank         = this;
    view.device_bytes = device_bytes_;
    view.fingerprints.reserve(pool_.size());
    view.kinds.reserve(pool_.size());
    view.decision_temperatures.reserve(pool_.size());
    for (const PoolEntry& entry : pool_) {
        view.fingerprints.push_back(entry.fingerprint);
        view.kinds.push_back(entry.kind);
        view.decision_temperatures.push_back(
            entry.kind == LoraAdapterKind::Decision ? entry.decision.temperature : 1.0F);
    }
    view.decision_head = decision_head_;
    return view;
}

// Fills the pinned slab with one adapter at the bank profile. Every profile byte is written
// exactly once - either from the artifact or as zero - so no residue of the slot's previous
// occupant can survive into the upload.
void Bank::assemble(const PoolEntry& entry, const artifact::Reader& reader) {
    auto* slab = static_cast<unsigned char*>(staging_->data());
    std::memset(slab, 0, staging_->size());

    for (std::size_t index = 0; index < spec_.sites.sites.size(); ++index) {
        const SiteSpec& site = spec_.sites.sites[index];
        const SitePlan& plan = profile_.sites[index];
        // A shared factor is staged once per site naming it; that is harmless and keeps the walk
        // uniform.
        if (!plan.present || !entry.inventory.groups[site.group]) { continue; }
        const artifact::PayloadSpan a = reader.payload(site.a);
        const artifact::PayloadSpan b = reader.payload(site.b);
        const auto planes             = static_cast<std::size_t>(expert_planes(site));
        const auto stored_rank        = static_cast<std::size_t>(entry.rank);
        const auto bank_rank          = static_cast<std::size_t>(profile_.rank);
        const auto columns            = static_cast<std::size_t>(site.columns);
        const auto rows               = static_cast<std::size_t>(site.rows);
        for (std::size_t expert = 0; expert < planes; ++expert) {
            stage_a_factor(slab + plan.a_offset + expert * bank_rank * columns * 2U,
                           a.data.data() + expert * stored_rank * columns * 2U, entry.rank,
                           profile_.rank, site.columns);
            stage_b_factor(slab + plan.b_offset + expert * rows * bank_rank * 2U,
                           b.data.data() + expert * rows * stored_rank * 2U, entry.rank,
                           profile_.rank, site.rows);
        }
    }

    // The head is copied verbatim: its geometry is fixed, so it needs no padding.
    if (profile_.decision_head && entry.kind == LoraAdapterKind::Decision) {
        const DecisionHeadPlan& head = *profile_.decision_head;
        const auto copy_head         = [&](std::string_view name, std::uint64_t offset) {
            const artifact::PayloadSpan payload = reader.payload(name);
            std::memcpy(slab + offset, payload.data.data(), payload.data.size());
        };
        copy_head(kHeadQueryWeight, head.query_weight);
        copy_head(kHeadQueryBias, head.query_bias);
        copy_head(kHeadKeyWeight, head.key_weight);
        copy_head(kHeadKeyBias, head.key_bias);
    }
}

void Bank::prepare(std::size_t index) {
    if (index >= pool_.size()) { throw std::invalid_argument("LoRA adapter is outside the pool"); }
    prepared_index_.reset();
    prepare_started_ = std::chrono::steady_clock::now();

    // Reopen through the existing fingerprint cache and verify content identity before copying.
    // A long-lived mmap is not an immutable snapshot: same-inode writes can alter its pages, which
    // would make executed bytes disagree with the fingerprint used by continuation state.
    const PoolEntry& entry = pool_[index];
    artifact::Reader reader(entry.path, fingerprint_cache_, artifact::FingerprintProgress{});
    if (reader.content_fingerprint() != entry.fingerprint) {
        throw std::runtime_error("LoRA adapter '" + entry.name +
                                 "' changed on disk after discovery");
    }
    assemble(entry, reader);
    prepared_index_ = index;
}

void Bank::commit(std::uint32_t slot, DeviceContext& device) {
    if (slot >= slots_) { throw std::invalid_argument("LoRA slot is outside the bank"); }
    if (!prepared_index_) { throw std::logic_error("no LoRA adapter is prepared for staging"); }
    CUDA_CHECK(cudaMemcpyAsync(base_ + static_cast<std::uint64_t>(slot) * profile_.slab_bytes,
                               staging_->data(), static_cast<std::size_t>(profile_.slab_bytes),
                               cudaMemcpyHostToDevice, device.stream));
    device.synchronize();

    prepared_index_.reset();
    ++stage_count_;
    stage_seconds_ +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - prepare_started_).count();
}

void Bank::stage(std::uint32_t slot, std::size_t index, DeviceContext& device) {
    prepare(index);
    commit(slot, device);
}

} // namespace ninfer::runtime::lora
