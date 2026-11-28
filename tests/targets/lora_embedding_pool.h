#pragma once

// The embedding-head region of a LoRA pool, shared by the per-package pool tests. A pool holding
// two embedding adapters of different D and one generative adapter plans a region of the larger D
// in every slab; a staged embedding adapter fills its leading rows verbatim and leaves the rest
// zero, a generative occupant leaves it all zero, and restaging reproduces a slab byte for byte.

#include "runtime/lora/bank.h"

#include "artifact/reader.h"
#include "core/device.h"

#include <cuda_runtime.h>

#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <system_error>
#include <vector>

namespace ninfer::test {

template <class Check>
void check_embedding_pool(const runtime::lora::PoolSpec& spec, const char* wide, const char* narrow,
                          const char* generative, Check&& check) {
    namespace lora                   = runtime::lora;
    const std::filesystem::path root = std::filesystem::temp_directory_path() /
                                       ("ninfer_lora_embedding_pool_" + std::to_string(::getpid()));

    struct Directory {
        std::filesystem::path path;

        ~Directory() {
            std::error_code ignored;
            std::filesystem::remove_all(path, ignored);
        }
    } directory{root};

    std::error_code error;
    std::filesystem::remove_all(root, error);
    std::filesystem::create_directories(root);
    for (const auto& [name, path] :
         {std::pair{"embed-narrow", narrow}, {"embed-wide", wide}, {"writer", generative}}) {
        std::filesystem::create_symlink(std::filesystem::absolute(path),
                                        root / (std::string(name) + ".lora.ninfer"));
    }

    LoraOptions options;
    options.directory     = root;
    options.slots         = 1;
    lora::Discovery found = lora::discover_pool(options, spec, {});
    check(found.pool.size() == 3, "all three embedding-pool fixtures entered the pool");
    if (found.pool.size() != 3) { return; }
    const lora::PoolEntry& small = found.pool[0];
    const lora::PoolEntry& large = found.pool[1];
    check(small.kind == LoraAdapterKind::Embedding && large.kind == LoraAdapterKind::Embedding &&
              found.pool[2].kind == LoraAdapterKind::Generative,
          "head-carrying adapters are embedding adapters, the factor-only one generative");
    check(small.embedding.dim < large.embedding.dim, "the fixtures carry different D");
    for (const lora::PoolEntry* entry : {&small, &large}) {
        const lora::EmbeddingAdapterMetadata& head = entry->embedding;
        check(!head.matryoshka_dims.empty() &&
                  head.matryoshka_dims.back() == static_cast<std::uint32_t>(head.dim) &&
                  std::is_sorted(head.matryoshka_dims.begin(), head.matryoshka_dims.end()),
              entry->name + ": the Matryoshka widths ascend to D");
        check(head.max_item_tokens >= 2 && head.release_date.size() == 10,
              entry->name + ": the item limit and release date are parsed");
    }
    check(found.profile.embedding_head.has_value() &&
              found.profile.embedding_head->dim == large.embedding.dim,
          "the pool plans the embedding-head region at its largest D");
    check(!found.profile.decision_head.has_value(),
          "a pool without decisions plans no pointer head");
    check(found.startup_slots().embedding_head_dim ==
              static_cast<std::uint32_t>(large.embedding.dim),
          "the startup slots carry the head region's D");
    if (!found.profile.embedding_head) { return; }

    const lora::EmbeddingHeadPlan plan = *found.profile.embedding_head;
    const auto hidden                  = static_cast<std::size_t>(spec.embedding->hidden);
    const std::uint64_t slab           = found.profile.slab_bytes;
    check(plan.weight + static_cast<std::uint64_t>(plan.dim) * hidden * 2U <= slab &&
              plan.bias + static_cast<std::uint64_t>(plan.dim) * 2U <= slab,
          "the embedding-head region lies inside the slab");
    std::cout << "  embedding pool: D " << small.embedding.dim << " and " << large.embedding.dim
              << ", slab " << slab / (1024 * 1024) << " MiB\n";

    DeviceContext device(0);
    lora::Bank bank(std::move(found), device);
    const lora::BankView view = bank.view();
    check(view.embedding_dims ==
              std::vector<std::int32_t>{small.embedding.dim, large.embedding.dim, 0},
          "the bank view carries each adapter's D");
    check(view.embedding_head.max_dim() == plan.dim &&
              view.embedding_head.slot_stride == bank.profile().slab_bytes,
          "the bank view binds the embedding head per slot");
    const std::vector<LoraAdapterInfo> infos = lora::adapter_infos(bank);
    check(infos.size() == 3 &&
              infos[0].embedding_dim == static_cast<std::uint32_t>(small.embedding.dim) &&
              infos[1].matryoshka_dims == bank.pool()[1].embedding.matryoshka_dims &&
              infos[1].max_item_tokens == bank.pool()[1].embedding.max_item_tokens &&
              infos[2].embedding_dim == 0,
          "the public adapter description carries the embedding metadata");

    const auto* base =
        static_cast<const unsigned char*>(view.embedding_head.weight.data) - plan.weight;
    const auto read_slab = [&] {
        std::vector<unsigned char> host(static_cast<std::size_t>(slab));
        CUDA_CHECK(cudaMemcpy(host.data(), base, host.size(), cudaMemcpyDeviceToHost));
        return host;
    };
    const auto zero = [](const unsigned char* data, std::size_t count) {
        return std::all_of(data, data + count, [](unsigned char byte) { return byte == 0; });
    };
    const auto verify = [&](std::size_t index, const std::vector<unsigned char>& bytes) {
        const lora::PoolEntry& entry = bank.pool()[index];
        const auto dim               = static_cast<std::size_t>(entry.embedding.dim);
        const auto full              = static_cast<std::size_t>(plan.dim);
        std::size_t weight_rows      = 0;
        if (entry.kind == LoraAdapterKind::Embedding) {
            artifact::Reader reader(entry.path, {}, {});
            const artifact::PayloadSpan weight = reader.payload("embedding/head/weight");
            const artifact::PayloadSpan bias   = reader.payload("embedding/head/bias");
            check(weight.data.size() == dim * hidden * 2U && bias.data.size() == dim * 2U,
                  entry.name + ": the head has its declared D");
            check(std::memcmp(bytes.data() + plan.weight, weight.data.data(), weight.data.size()) ==
                          0 &&
                      std::memcmp(bytes.data() + plan.bias, bias.data.data(), bias.data.size()) ==
                          0,
                  entry.name + ": the staged head does not match the artifact");
            weight_rows = dim;
        }
        check(zero(bytes.data() + plan.weight + weight_rows * hidden * 2U,
                   (full - weight_rows) * hidden * 2U) &&
                  zero(bytes.data() + plan.bias + weight_rows * 2U, (full - weight_rows) * 2U),
              entry.name + ": the head region beyond its D is not zero");
    };

    bank.stage(0, 0, device);
    const std::vector<unsigned char> narrow_first = read_slab();
    verify(0, narrow_first);
    bank.stage(0, 1, device);
    verify(1, read_slab());
    bank.stage(0, 2, device);
    verify(2, read_slab());
    bank.stage(0, 0, device);
    check(read_slab() == narrow_first,
          "restaging the narrow embedding adapter leaves no residue of a previous occupant");
}

} // namespace ninfer::test
