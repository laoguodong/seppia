#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define SEPPIA_PLE_HD __host__ __device__ __forceinline__
#else
#define SEPPIA_PLE_HD inline
#endif

namespace seppia::models::qwen4 {

SEPPIA_PLE_HD int ple_prev_node(const int8_t* parents, int node) noexcept {
    if (parents == nullptr) return node - 1;
    const int p = static_cast<int>(parents[node]);
    return (p >= 0 && p < node) ? p : -1;
}

struct PleHashHistory {
    int node;
    int prev_idx;
    bool cut = false;

    SEPPIA_PLE_HD int32_t next(const int32_t* tokens, const int32_t* prev_tokens,
                             const int8_t* parents, int32_t eos) noexcept {
        int32_t t = -1;
        if (!cut) {
            if (node >= 0) node = ple_prev_node(parents, node);
            if (node >= 0) {
                t = tokens[node];
            } else if (prev_idx > 0) {
                t = prev_tokens[--prev_idx];
            }
            cut = t < 0 || t == eos;
        }
        return cut ? eos : t;
    }
};

SEPPIA_PLE_HD uint64_t ple_seed_hash(int32_t token, int32_t fallback_tok,
                                    uint64_t multiplier) noexcept {
    return static_cast<uint64_t>(token >= 0 ? token : fallback_tok) * multiplier;
}

SEPPIA_PLE_HD uint64_t ple_row_id(uint64_t mixed, uint32_t vocab_size, uint32_t offset) noexcept {
    return (mixed % static_cast<uint64_t>(vocab_size)) + static_cast<uint64_t>(offset);
}

template <class Params>
SEPPIA_PLE_HD uint64_t ple_hash_row(const Params& p, int32_t fallback_tok,
                                    const int32_t* tokens, const int32_t* prev_tokens, int n_prev,
                                    const int8_t* parents, int tok_idx, int head) noexcept {
    const int ngram_order = (head / p.heads_per_ngram) + 2;
    PleHashHistory history{tok_idx, n_prev};
    uint64_t mixed = ple_seed_hash(tokens[tok_idx], fallback_tok, p.multipliers[0]);
    for (int s = 1; s < ngram_order; ++s) {
        const auto token = history.next(tokens, prev_tokens, parents, p.eos_token_id);
        mixed ^= static_cast<uint64_t>(token) * p.multipliers[static_cast<std::size_t>(s)];
    }
    const auto h = static_cast<std::size_t>(head);
    return ple_row_id(mixed, p.head_vocab_sizes[h], p.head_offsets[h]);
}

template <class Params>
inline void ple_hash_rows(const Params& p, int32_t fallback_tok, const int32_t* tokens,
                          int n_tokens, const int8_t* parents, const int32_t* prev_tokens,
                          int n_prev, int32_t* out_rows) noexcept {
    for (int i = 0; i < n_tokens; ++i) {
        int32_t* row = out_rows + static_cast<std::size_t>(i) * p.n_heads;
        PleHashHistory history{i, n_prev};
        uint64_t mixed = ple_seed_hash(tokens[i], fallback_tok, p.multipliers[0]);
        std::size_t head = 0;
        for (int s = 1; s < p.ngram_size; ++s) {
            const auto token = history.next(tokens, prev_tokens, parents, p.eos_token_id);
            mixed ^= static_cast<uint64_t>(token) * p.multipliers[static_cast<std::size_t>(s)];
            for (int g = 0; g < p.heads_per_ngram; ++g, ++head) {
                row[head] = static_cast<int32_t>(
                    ple_row_id(mixed, p.head_vocab_sizes[head], p.head_offsets[head]));
            }
        }
    }
}

}  // namespace seppia::models::qwen4
