#include "runtime/decision/plan.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <stdexcept>

namespace ninfer::runtime::decision {

void validate_layout(const DecisionLayout& layout) {
    std::uint64_t cursor = 0;
    for (const DecisionBranch& branch : layout.branches) {
        if (branch.begin != cursor || branch.length < 2 ||
            branch.length > layout.branch_tokens.size() - cursor) {
            throw std::invalid_argument("decision branches must tile their token buffer");
        }
        if (branch.option_readouts.empty() ||
            branch.option_readouts.size() > kMaximumDecisionOptions) {
            throw std::invalid_argument("decision question option count is outside [1, 255]");
        }
        const std::vector<std::uint32_t>& readouts = branch.option_readouts;
        for (std::size_t option = 0; option < readouts.size(); ++option) {
            if (readouts[option] >= branch.length - 1 ||
                (option != 0 && readouts[option] <= readouts[option - 1])) {
                throw std::invalid_argument(
                    "decision option readouts must ascend inside the branch");
            }
        }
        // Images lie inside the instructions: after the question delimiter, before the first
        // option's readout, in order and disjoint.
        std::uint64_t image_end = 1;
        for (const DecisionBranchImage& image : branch.images) {
            if (image.count == 0 || image.offset < image_end ||
                static_cast<std::uint64_t>(image.offset) + image.count > readouts.front()) {
                throw std::invalid_argument(
                    "decision question images must lie in order inside the instructions");
            }
            image_end = static_cast<std::uint64_t>(image.offset) + image.count;
        }
        cursor += branch.length;
    }
    if (cursor != layout.branch_tokens.size()) {
        throw std::invalid_argument("decision branches must end their token buffer");
    }
}

DecisionPlan plan_decision(const DecisionLayout& layout, std::uint32_t pass_columns) {
    DecisionPlan plan;
    plan.state_tokens = layout.state_tokens();
    plan.input_tokens =
        layout.state_tokens() + static_cast<std::uint32_t>(layout.branch_tokens.size());
    plan.pass_columns = pass_columns;
    for (std::uint32_t index = 0; index < layout.branches.size(); ++index) {
        const std::uint32_t length = layout.branches[index].length;
        if (length > pass_columns) {
            plan.long_branches.push_back(index);
            plan.branch_units += 1ULL + (static_cast<std::uint64_t>(length) - 1ULL) / pass_columns;
            plan.scratch_extent = std::max(plan.scratch_extent, length);
            continue;
        }
        auto pass = std::find_if(plan.passes.begin(), plan.passes.end(),
                                 [&](const DecisionPlan::Pass& candidate) {
                                     return candidate.columns + length <= pass_columns;
                                 });
        if (pass == plan.passes.end()) {
            plan.passes.emplace_back();
            pass = std::prev(plan.passes.end());
            ++plan.branch_units;
        }
        pass->branches.push_back(index);
        pass->columns += length;
    }
    return plan;
}

float pointer_logit_scale(std::int32_t pointer_dim, double temperature) {
    return static_cast<float>(1.0 / (std::sqrt(static_cast<double>(pointer_dim)) * temperature));
}

PassReadouts pass_readouts(const DecisionLayout& layout, const DecisionPlan::Pass& pass) {
    PassReadouts out;
    out.ids.reserve(pass.columns);
    out.segments.reserve(pass.branches.size());
    out.query_columns.reserve(pass.branches.size());
    out.questions.reserve(3 * pass.branches.size());
    for (const std::uint32_t index : pass.branches) {
        const DecisionBranch& branch = layout.branches[index];
        const auto column            = static_cast<std::int32_t>(out.ids.size());
        const auto length            = static_cast<std::int32_t>(branch.length);
        out.segments.push_back(Segment{.column = column, .length = length});
        const auto first = layout.branch_tokens.begin() + static_cast<std::ptrdiff_t>(branch.begin);
        out.ids.insert(out.ids.end(), first, first + length);
        out.questions.push_back(static_cast<std::int32_t>(out.query_columns.size()));
        out.questions.push_back(static_cast<std::int32_t>(out.key_columns.size()));
        out.questions.push_back(static_cast<std::int32_t>(branch.option_readouts.size()));
        out.query_columns.push_back(column + length - 1);
        for (const std::uint32_t readout : branch.option_readouts) {
            out.key_columns.push_back(column + static_cast<std::int32_t>(readout));
        }
        for (const DecisionBranchImage& image : branch.images) {
            out.images.push_back(
                ImageRun{.column = column + static_cast<std::int32_t>(image.offset),
                         .count  = static_cast<std::int32_t>(image.count),
                         .item   = image.item,
                         .first  = 0});
        }
    }
    if (out.ids.size() != pass.columns) {
        throw std::logic_error("decision pass does not hold its planned columns");
    }
    return out;
}

std::vector<ImageRun> chunk_image_runs(const DecisionBranch& branch, std::uint32_t begin,
                                       std::uint32_t end) {
    std::vector<ImageRun> runs;
    for (const DecisionBranchImage& image : branch.images) {
        const std::uint32_t first = std::max(image.offset, begin);
        const std::uint32_t last  = std::min(image.offset + image.count, end);
        if (first >= last) { continue; }
        runs.push_back(ImageRun{.column = static_cast<std::int32_t>(first - begin),
                                .count  = static_cast<std::int32_t>(last - first),
                                .item   = image.item,
                                .first  = first - image.offset});
    }
    return runs;
}

bool images_after(const DecisionLayout& layout, const DecisionPlan& plan, std::size_t next_pass,
                  std::size_t next_long) noexcept {
    const auto shows = [&](std::uint32_t index) { return !layout.branches[index].images.empty(); };
    for (std::size_t pass = next_pass; pass < plan.passes.size(); ++pass) {
        if (std::ranges::any_of(plan.passes[pass].branches, shows)) { return true; }
    }
    for (std::size_t index = next_long; index < plan.long_branches.size(); ++index) {
        if (shows(plan.long_branches[index])) { return true; }
    }
    return false;
}

void store_pass_probabilities(const DecisionPlan::Pass& pass, const PassReadouts& readouts,
                              std::span<const float> probabilities, DecisionOutcome& outcome) {
    if (probabilities.size() != readouts.key_columns.size()) {
        throw std::logic_error("decision pass probabilities do not match its option readouts");
    }
    for (std::size_t question = 0; question < pass.branches.size(); ++question) {
        const auto first = static_cast<std::size_t>(readouts.questions[3 * question + 1]);
        const auto count = static_cast<std::size_t>(readouts.questions[3 * question + 2]);
        outcome.probabilities[pass.branches[question]].assign(
            probabilities.begin() + static_cast<std::ptrdiff_t>(first),
            probabilities.begin() + static_cast<std::ptrdiff_t>(first + count));
    }
}

std::vector<std::int32_t> chunk_option_columns(const DecisionBranch& branch, std::uint32_t begin,
                                               std::uint32_t end) {
    std::vector<std::int32_t> columns;
    for (const std::uint32_t readout : branch.option_readouts) {
        if (readout >= begin && readout < end) {
            columns.push_back(static_cast<std::int32_t>(readout - begin));
        }
    }
    return columns;
}

} // namespace ninfer::runtime::decision
