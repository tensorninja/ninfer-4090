#include "targets/qwen_vl/decision_media.h"

#include "artifact/sha256.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::targets::qwen_vl {

namespace mq = media::qwen_vl;

mq::PreparedMedia prepare_decision_image(const ContentPart& part, std::size_t image_index,
                                         const mq::PreprocessOptions& options,
                                         const media::decode::Policy& policy,
                                         mq::PreprocessStats& stats) {
    if (part.image.kind != MediaKind::Image || part.image.media_type.starts_with("video/")) {
        throw DecisionMediaError(image_index, DecisionMediaErrorKind::InvalidMedia,
                                 "decision state supports images, not video");
    }
    switch (part.detail) {
    case ImageDetail::Auto:
    case ImageDetail::Low:
    case ImageDetail::High:
    case ImageDetail::Original:
        break;
    default:
        throw DecisionMediaError(image_index, DecisionMediaErrorKind::InvalidMedia,
                                 "unsupported decision image detail");
    }
    media::decode::Image decoded;
    try {
        decoded = media::decode::decode_image(part.image.bytes, policy);
    } catch (const media::decode::Error& error) {
        if (error.kind() == media::decode::ErrorKind::BudgetExceeded) {
            throw DecisionMediaError(image_index, DecisionMediaErrorKind::BudgetExceeded,
                                     error.what());
        }
        throw;
    } catch (const std::invalid_argument& error) {
        throw DecisionMediaError(image_index, DecisionMediaErrorKind::InvalidMedia, error.what());
    } catch (const std::runtime_error& error) {
        throw DecisionMediaError(image_index, DecisionMediaErrorKind::InvalidMedia, error.what());
    }
    try {
        return mq::prepare_image(std::move(decoded), part.detail, options, stats);
    } catch (const mq::PreprocessError& error) {
        if (error.kind() == mq::PreprocessErrorKind::BudgetExceeded) {
            throw DecisionMediaError(image_index, DecisionMediaErrorKind::BudgetExceeded,
                                     error.what());
        }
        throw;
    } catch (const std::invalid_argument& error) {
        throw DecisionMediaError(image_index, DecisionMediaErrorKind::InvalidMedia, error.what());
    }
}

DecisionBranchImages::DecisionBranchImages(const mq::PreprocessOptions& options,
                                           const PromptData& state)
    : options_(options), charged_(state.prepare) {
    // The request-wide image count is checked before any image is prepared, and question
    // images never count against the state's token limit.
    charged_.media_items   = 0;
    charged_.prompt_tokens = 0;
    state_.reserve(state.vision_items.size());
    for (const VisionItem& item : state.vision_items) {
        state_.emplace_back(item.content_digest, item.preprocessing_digest);
    }
}

runtime::decision::BranchImage DecisionBranchImages::add(const ContentPart& part,
                                                         std::size_t image_index) {
    const auto media_error = [&](DecisionMediaErrorKind kind, const char* message) {
        return DecisionMediaError(image_index, kind, message);
    };
    if (part.image.kind != MediaKind::Image || part.image.media_type.starts_with("video/")) {
        throw media_error(DecisionMediaErrorKind::InvalidMedia,
                          "decision questions support images, not video");
    }
    // Auto and High resolve to one preprocessing profile.
    const ImageDetail detail = part.detail == ImageDetail::Auto ? ImageDetail::High : part.detail;
    const artifact::Sha256Digest bytes = artifact::sha256(part.image.bytes);
    const auto source        = std::ranges::find_if(sources_, [&](const Source& known) {
        return known.bytes_digest == bytes && known.detail == detail;
    });
    std::uint32_t item       = 0;
    if (source != sources_.end()) {
        item = source->item;
    } else {
        media::decode::Image decoded;
        mq::ImageProfile profile;
        try {
            decoded = media::decode::decode_image(part.image.bytes, mq::decode_policy(options_));
            profile = mq::image_profile(decoded, detail, options_);
        } catch (const media::decode::Error& error) {
            throw media_error(error.kind() == media::decode::ErrorKind::BudgetExceeded
                                  ? DecisionMediaErrorKind::BudgetExceeded
                                  : DecisionMediaErrorKind::InvalidMedia,
                              error.what());
        } catch (const std::invalid_argument& error) {
            throw media_error(DecisionMediaErrorKind::InvalidMedia, error.what());
        } catch (const std::runtime_error& error) {
            throw media_error(DecisionMediaErrorKind::InvalidMedia, error.what());
        }
        const auto same = std::ranges::find_if(store_.vision_items, [&](const VisionItem& known) {
            return known.content_digest == bytes &&
                   known.preprocessing_digest == profile.preprocessing_digest;
        });
        if (same != store_.vision_items.end()) {
            item = static_cast<std::uint32_t>(same - store_.vision_items.begin());
        } else {
            const bool in_state =
                std::ranges::find(state_, std::pair{bytes, profile.preprocessing_digest}) !=
                state_.end();
            if (!in_state) {
                mq::add_budget(charged_, profile.grid);
                try {
                    mq::enforce_budget(charged_, options_);
                } catch (const mq::PreprocessError& error) {
                    throw media_error(DecisionMediaErrorKind::BudgetExceeded, error.what());
                }
            }
            mq::PreparedMedia media = mq::render_image(std::move(decoded), profile);
            const auto rows = static_cast<std::size_t>(mq::merged_frame_tokens(profile.grid));
            const TokenSpan span{store_.token_ids.size(), rows};
            store_.token_ids.insert(store_.token_ids.end(), rows, kVisionTokenIds.image_pad);
            mq::add_budget(store_.prepare, media.grid);
            item = static_cast<std::uint32_t>(store_.vision_items.size());
            append_media(store_, std::move(media), part.image.bytes);
            store_.vision_items.back().token_spans.push_back(span);
        }
        sources_.push_back(Source{.bytes_digest = bytes, .detail = detail, .item = item});
    }
    const VisionGrid grid = store_.vision_items[item].grid;
    const auto rows       = static_cast<std::uint32_t>(mq::merged_frame_tokens(grid));
    runtime::decision::BranchImage out;
    out.tokens.reserve(rows + 2);
    out.tokens.push_back(kVisionTokenIds.vision_start);
    out.tokens.insert(out.tokens.end(), rows, kVisionTokenIds.image_pad);
    out.tokens.push_back(kVisionTokenIds.vision_end);
    out.first = 1;
    out.count = rows;
    out.item  = item;
    return out;
}

PromptData DecisionBranchImages::finish() && {
    store_.token_types.assign(store_.token_ids.size(),
                              static_cast<std::uint8_t>(PromptModality::Image));
    store_.prepare.media_items   = store_.vision_items.size();
    store_.prepare.prompt_tokens = store_.token_ids.size();
    store_.prepare.patch_bytes   = store_.patches.size() * sizeof(float);
    return std::move(store_);
}

std::vector<std::int32_t> decision_branch_positions(const runtime::decision::DecisionLayout& layout,
                                                    const PromptData& store, std::int32_t origin) {
    if (!runtime::decision::has_branch_images(layout)) { return {}; }
    const std::size_t length = layout.branch_tokens.size();
    std::vector<std::int32_t> out(3 * length);
    const auto set = [&](std::size_t index, std::int32_t t, std::int32_t h, std::int32_t w) {
        out[index]              = t;
        out[length + index]     = h;
        out[2 * length + index] = w;
    };
    for (const DecisionBranch& branch : layout.branches) {
        std::int32_t current  = origin;
        std::uint32_t column  = 0;
        const auto text_until = [&](std::uint32_t end) {
            for (; column < end; ++column, ++current) {
                set(branch.begin + column, current, current, current);
            }
        };
        for (const DecisionBranchImage& image : branch.images) {
            text_until(image.offset);
            const VisionGrid grid = store.vision_items.at(image.item).grid;
            const int gh          = grid.height / mq::kMergeSize;
            const int gw          = grid.width / mq::kMergeSize;
            if (static_cast<std::uint64_t>(gh) * gw != image.count) {
                throw std::logic_error("question image span does not match its grid");
            }
            for (int y = 0; y < gh; ++y) {
                for (int x = 0; x < gw; ++x, ++column) {
                    set(branch.begin + column, current, current + y, current + x);
                }
            }
            current += std::max(gh, gw);
        }
        text_until(branch.length);
    }
    return out;
}

} // namespace ninfer::targets::qwen_vl
