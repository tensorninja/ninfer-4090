#include "core/decode_graph.h"
#include "ninfer/ops/ple.h"
#include "ops/op_tester.h"

#include <array>
#include <cstring>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::test;

namespace {
int hash_case(cudaStream_t stream) {
    constexpr int eos = 248044;
    const auto p      = make_ngram_parameters(248320, eos, 10000000, 0, 1234);
    // Two full lanes run through the pinned PyTorch class (embedding replaced by row IDs).
    // Also compare every row below against an independent unchunked segment-start oracle.
    std::vector<std::vector<int>> sequences{{1, 2, eos, 248319, 81, 3, 1},
                                            {9, eos, eos, 7, 9, 0, 248319}};
    std::vector<int> tail(4, eos), pos(2);
    auto history_device = to_device(tail);
    Tensor history(history_device.p, DType::I32, {2, 2});
    std::vector<std::vector<int>> full(2);
    for (auto lengths : {std::array{3, 1}, std::array{0, 1}, std::array{1, 1}, std::array{3, 4}}) {
        int n = lengths[0] + lengths[1];
        std::vector<int> ids, segments, expected;
        for (int b = 0; b < 2; ++b) {
            segments.insert(segments.end(), {int(ids.size()), lengths[b]});
            for (int j = 0; j < lengths[b]; ++j) {
                const int t     = pos[b]++;
                const auto& seq = sequences[b];
                ids.push_back(seq[t]);
                int start = 0;
                for (int i = 0; i < t; ++i)
                    if (seq[i] == eos) start = i + 1;
                for (int h = 0; h < 16; ++h) {
                    int64_t hash = 0;
                    for (int i = 0; i < (h < 8 ? 2 : 3); ++i)
                        hash ^= p.multipliers[i] * (t - i >= start ? seq[t - i] : eos);
                    expected.push_back(int(p.offsets[h] + hash % p.sizes[h]));
                }
            }
            for (int i = 0; i < 2; ++i)
                tail[2 * b + i] = pos[b] + i < 2 ? eos : sequences[b][pos[b] + i - 2];
        }
        auto x = to_device(ids), s = to_device(segments);
        DeviceBuffer r(n * 64);
        Tensor xv(x.p, DType::I32, {n}), sv(s.p, DType::I32, {2, 2}), rv(r.p, DType::I32, {16, n});
        DecodeGraphDefinition graph;
        DecodeGraphExecutable exec;
        graph.capture(stream, [&] { ngram_hash(xv, sv, history, p, rv, stream); });
        exec.instantiate(graph);
        exec.launch(stream);
        cuda_synchronize(stream);
        auto got = from_device<int>(r, expected.size());
        if (verify_exact("packed hashes", got, expected) ||
            verify_exact("raw history", from_device<int>(history_device, 4), tail))
            return 1;
        for (int b = 0; b < 2; ++b)
            full[b].insert(full[b].end(), got.begin() + 16 * segments[2 * b],
                           got.begin() + 16 * (segments[2 * b] + lengths[b]));
    }
    uint64_t digest = 14695981039346656037ULL;
    for (auto& lane : full)
        for (auto row : lane) digest = (digest ^ row) * 1099511628211ULL;
    if (digest != 0x7de02bb66e78b758ULL)
        throw std::runtime_error("transformers ngram row mismatch");
    return 0;
}

int shared_hash(cudaStream_t stream) {
    constexpr int eos = 248044;
    auto params       = make_ngram_parameters(248320, eos, 10000000, 0, 1234);
    std::vector<int> history{419, 716}, tokens, seg, expected, single;
    auto h = to_device(history);
    for (int len : {1, 7, 3, 2, 11, 5, 4, 1, 6, 9}) {
        std::vector<int> seq = history;
        seg.insert(seg.end(), {int(tokens.size()), len});
        for (int t = 0; t < len; ++t) {
            int x = t == 2 ? eos : int(tokens.size()) * 371;
            tokens.push_back(x);
            seq.push_back(x);
            for (int head = 0; head < 16; ++head) {
                int64_t hash = 0;
                for (int d = 0; d < (head < 8 ? 2 : 3); ++d) {
                    int id = seq[t + 2 - d];
                    if (d == 2 && seq[t + 1] == eos) id = eos;
                    hash ^= id * params.multipliers[d];
                }
                expected.push_back(params.offsets[head] + hash % params.sizes[head]);
            }
        }
        auto x   = to_device(std::vector<int>(seq.begin() + 2, seq.end())),
             one = to_device(std::vector<int>{0, len}), old = to_device(history);
        DeviceBuffer result(len * 64);
        Tensor hist(old.p, DType::I32, {2}), out(result.p, DType::I32, {16, len});
        ngram_hash({x.p, DType::I32, {len}}, {one.p, DType::I32, {2}}, hist, params, out, stream);
        cuda_synchronize(stream);
        auto rows = from_device<int>(result, len * 16);
        single.insert(single.end(), rows.begin(), rows.end());
    }
    auto x = to_device(tokens), s = to_device(seg);
    int n = tokens.size();
    DeviceBuffer result(n * 64);
    Tensor out(result.p, DType::I32, {16, n});
    ngram_hash_segmented({x.p, DType::I32, {n}}, {s.p, DType::I32, {2, int(seg.size() / 2)}},
                         {h.p, DType::I32, {2}}, params, out, stream);
    cuda_synchronize(stream);
    auto got = from_device<int>(result, n * 16);
    return verify_exact("shared hash oracle", got, expected) +
           verify_exact("single hash parity", got, single) +
           verify_exact("preserved hash tail", from_device<int>(h, 2), history);
}

int lookup_case(bool q4, cudaStream_t stream) {
    const int stride = q4 ? 68 : 136, group = q4 ? 64 : 32, rows = 73, n = 9;
    MappedPinnedHostBuffer table(stride * rows);
    auto* data = static_cast<uint8_t*>(table.data());
    std::vector<uint16_t> decoded(rows * 128);
    for (int r = 0; r < rows; ++r)
        for (int g = 0; g < 128 / group; ++g) {
            // Include positive subnormal/min/max normal, zero, and non-power-of-two scales.
            constexpr uint16_t scale_bits[]{1, 0x0400, 0x7bff, 0, 0x34a7, 0x3c00};
            const uint16_t scale = scale_bits[(r + g) % 6];
            float s              = std::ldexp(float((scale & 1023) + (scale >> 10 ? 1024 : 0)),
                                              std::max(1, scale >> 10) - 25);
            auto* record         = data + stride * r;
            std::memcpy(record + (q4 ? 64 : 128) + 2 * g, &scale, 2);
            for (int i = 0; i < group; ++i) {
                const int d = g * group + i;
                int q       = !scale ? 0 : (q4 ? (r + d) % 16 - 8 : (r * 11 + d * 19) % 255 - 127);
                if (q4) {
                    if (d % 2)
                        record[d / 2] |= uint8_t((q & 15) << 4);
                    else
                        record[d / 2] = q & 15;
                } else
                    record[d] = uint8_t(q);
                decoded[r * 128 + d] = f32_to_bf16(q * s);
            }
        }
    std::vector<int> ids(n * 16);
    std::vector<uint16_t> ref;
    for (int i = 0; i < n * 16; ++i) {
        int r = ids[i] = (i * 43 + 72) % rows;
        ref.insert(ref.end(), decoded.begin() + r * 128, decoded.begin() + (r + 1) * 128);
    }
    auto src = to_device(ids);
    DeviceBuffer dst(ref.size() * 2);
    Tensor x(src.p, DType::I32, {16, n}), out(dst.p, DType::BF16, {2048, n});
    PleRowTable view{table.device_data(), table.size(), rows,
                     q4 ? QType::Q4G64_F16S : QType::W8G32_F16S};
    DecodeGraphDefinition graph;
    DecodeGraphExecutable exec;
    graph.capture(stream, [&] { ple_lookup(view, x, out, stream); });
    exec.instantiate(graph);
    exec.launch(stream);
    cuda_synchronize(stream);
    return verify_exact("row decode", from_device<uint16_t>(dst, ref.size()), ref);
}
} // namespace

int main() {
    if (cuda_unavailable()) return 77;
    cudaStream_t stream;
    cuda_check(cudaStreamCreate(&stream), "stream");
    int result = (shared_hash(stream) || hash_case(stream)) | lookup_case(true, stream) |
                 lookup_case(false, stream);
    cuda_check(cudaStreamDestroy(stream), "stream");
    return result;
}
