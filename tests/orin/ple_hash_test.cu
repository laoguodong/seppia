// Standalone PLE n-gram hash tests (no project build integration needed).
//   host:   g++-12 -std=c++20 -O2 -Wall -Wextra -Werror -I src -x c++ tests/orin/ple_hash_test.cu
//   device: nvcc -std=c++20 -O2 -arch=sm_87 -I src tests/orin/ple_hash_test.cu
// Checks the shared ple_hash_row()/ple_hash_rows() against verbatim copies of the pre-PR #2 host
// hash_tokens() (linear chunks) and device ple_hash_row_id() (tree chunks), plus malformed-parent
// boundaries. With nvcc, the same cases are also hashed on the GPU and compared bit for bit.
#include "models/qwen4/ple_hash.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

namespace {

using seppia::models::qwen4::ple_hash_row;
using seppia::models::qwen4::ple_hash_rows;

constexpr int k_max_ngram = 4;
constexpr int k_max_heads = 32;
constexpr int k_nodes = 8;

struct CParams {
    uint64_t multipliers[k_max_ngram];
    uint32_t head_vocab_sizes[k_max_heads];
    uint32_t head_offsets[k_max_heads];
    int ngram_size;
    int heads_per_ngram;
    int n_heads;
    int32_t eos_token_id;
};

// Same member types as PleParams (std::array), exercising the host instantiation path.
struct ArrayParams {
    int ngram_size = 0;
    int heads_per_ngram = 0;
    int n_heads = 0;
    int32_t eos_token_id = 0;
    std::array<uint64_t, k_max_ngram> multipliers{};
    std::array<uint32_t, k_max_heads> head_vocab_sizes{};
    std::array<uint32_t, k_max_heads> head_offsets{};
};

struct Case {
    int32_t tokens[k_nodes];
    int8_t parents[k_nodes];
    int32_t prev[k_max_ngram - 1];
    int n_prev;
    bool tree;
};

// Verbatim logic of upstream 5a16f30e hash_tokens() (host, linear chunks only).
void ref_host_linear(const CParams& p, int32_t fallback, const int32_t* tokens, int n_tokens,
                     const int32_t* prev_tokens, int n_prev, int32_t* out_rows) {
    const int n_gram = p.ngram_size;
    const int32_t eos = p.eos_token_id;
    for (int i = 0; i < n_tokens; ++i) {
        std::array<int64_t, k_max_ngram> ctx{};
        const int32_t cur = tokens[i];
        ctx[0] = cur >= 0 ? static_cast<int64_t>(cur) : static_cast<int64_t>(fallback);
        bool cut = false;
        for (int s = 1; s < n_gram; ++s) {
            int32_t t = -1;
            if (!cut) {
                if (i >= s) {
                    t = tokens[i - s];
                } else {
                    const int prev_idx = n_prev - (s - i);
                    if (prev_idx >= 0 && prev_idx < n_prev) t = prev_tokens[prev_idx];
                }
            }
            if (cut || t < 0 || t == eos) {
                cut = true;
                ctx[static_cast<std::size_t>(s)] = eos;
            } else {
                ctx[static_cast<std::size_t>(s)] = t;
            }
        }
        uint64_t mixed = static_cast<uint64_t>(ctx[0]) * p.multipliers[0];
        for (int n = 2; n <= n_gram; ++n) {
            mixed ^= static_cast<uint64_t>(ctx[static_cast<std::size_t>(n - 1)]) *
                     p.multipliers[n - 1];
            for (int g = 0; g < p.heads_per_ngram; ++g) {
                const int h = (n - 2) * p.heads_per_ngram + g;
                out_rows[i * p.n_heads + h] = static_cast<int32_t>(
                    (mixed % p.head_vocab_sizes[h]) + p.head_offsets[h]);
            }
        }
    }
}

// Verbatim logic of upstream 5a16f30e ple_hash_row_id() (device), run on the host. It does not
// validate parents, so it is only a reference for well-formed (parent < node) trees.
uint64_t ref_device_row(const CParams& p, int32_t fallback, const int32_t* tokens,
                        const int32_t* prev_tokens, const int8_t* tree_parent, int tok_idx,
                        int head) {
    const int n_prev = p.ngram_size - 1;
    const int target_n = (head / p.heads_per_ngram) + 2;
    const int32_t eos = p.eos_token_id;
    const int32_t cur = tokens[tok_idx];
    const uint64_t c0 = static_cast<uint64_t>(cur >= 0 ? static_cast<int64_t>(cur)
                                                       : static_cast<int64_t>(fallback));
    uint64_t mixed = c0 * p.multipliers[0];
    bool cut = false;
    int node = tok_idx;
    int prev_back = 0;
    for (int s = 1; s < target_n; ++s) {
        int32_t t = -1;
        if (!cut) {
            if (node >= 0) {
                node = (tree_parent != nullptr) ? static_cast<int>(tree_parent[node]) : (node - 1);
            }
            if (node >= 0) {
                t = tokens[node];
            } else {
                ++prev_back;
                const int pi = n_prev - prev_back;
                if (pi >= 0 && prev_tokens != nullptr) t = prev_tokens[pi];
            }
        }
        int64_t cs = eos;
        if (cut || t < 0 || t == eos) {
            cut = true;
            cs = eos;
        } else {
            cs = static_cast<int64_t>(t);
        }
        mixed ^= static_cast<uint64_t>(cs) * p.multipliers[s];
    }
    return (mixed % static_cast<uint64_t>(p.head_vocab_sizes[head])) +
           static_cast<uint64_t>(p.head_offsets[head]);
}

CParams make_params(std::mt19937_64& rng, int ngram, int per_gram, int32_t eos) {
    CParams p{};
    p.ngram_size = ngram;
    p.heads_per_ngram = per_gram;
    p.n_heads = (ngram - 1) * per_gram;
    p.eos_token_id = eos;
    for (int i = 0; i < k_max_ngram; ++i) p.multipliers[i] = rng() | 1u;
    uint32_t off = 0;
    for (int h = 0; h < p.n_heads; ++h) {
        p.head_vocab_sizes[h] = 1000003u + static_cast<uint32_t>(rng() % 9000000u);
        p.head_offsets[h] = off;
        off += p.head_vocab_sizes[h];
    }
    return p;
}

ArrayParams to_array_params(const CParams& c) {
    ArrayParams a{};
    a.ngram_size = c.ngram_size;
    a.heads_per_ngram = c.heads_per_ngram;
    a.n_heads = c.n_heads;
    a.eos_token_id = c.eos_token_id;
    for (int i = 0; i < k_max_ngram; ++i) a.multipliers[static_cast<std::size_t>(i)] = c.multipliers[i];
    for (int h = 0; h < k_max_heads; ++h) {
        a.head_vocab_sizes[static_cast<std::size_t>(h)] = c.head_vocab_sizes[h];
        a.head_offsets[static_cast<std::size_t>(h)] = c.head_offsets[h];
    }
    return a;
}

int32_t random_token(std::mt19937_64& rng, int32_t eos) {
    const uint64_t r = rng() % 100u;
    if (r < 4) return -1;
    if (r < 8) return eos;
    return static_cast<int32_t>(rng() % 248320u);
}

Case random_case(std::mt19937_64& rng, int ngram, int32_t eos, bool tree) {
    Case c{};
    c.tree = tree;
    for (int i = 0; i < k_nodes; ++i) c.tokens[i] = random_token(rng, eos);
    c.n_prev = static_cast<int>(rng() % static_cast<uint64_t>(ngram));
    for (int i = 0; i < c.n_prev; ++i) c.prev[i] = random_token(rng, eos);
    c.parents[0] = -1;
    for (int b = 1; b < k_nodes; ++b) {
        c.parents[b] =
            tree ? static_cast<int8_t>(rng() % static_cast<uint64_t>(b)) : static_cast<int8_t>(b - 1);
    }
    return c;
}

struct Failures {
    int count = 0;
    void check(bool ok, const char* what, int a, int b) {
        if (ok) return;
        if (count < 10) std::printf("FAIL %s (%d, %d)\n", what, a, b);
        ++count;
    }
};

// Device reference padding: the UVA kernel always sees ngram_size-1 history slots, -1 padded.
std::array<int32_t, k_max_ngram - 1> padded_prev(const Case& c, int ngram) {
    std::array<int32_t, k_max_ngram - 1> out{};
    out.fill(-1);
    const int n_slots = ngram - 1;
    for (int i = 0; i < c.n_prev; ++i) {
        out[static_cast<std::size_t>(n_slots - c.n_prev + i)] = c.prev[i];
    }
    return out;
}

void check_linear(const CParams& p, int32_t fallback, const Case& c, Failures& f) {
    std::array<int32_t, k_nodes * k_max_heads> ref{};
    std::array<int32_t, k_nodes * k_max_heads> got{};
    std::array<int32_t, k_nodes * k_max_heads> got_tree{};
    ref_host_linear(p, fallback, c.tokens, k_nodes, c.prev, c.n_prev, ref.data());
    const ArrayParams ap = to_array_params(p);
    ple_hash_rows(ap, fallback, c.tokens, k_nodes, nullptr, c.prev, c.n_prev,
                  got.data());
    ple_hash_rows(p, fallback, c.tokens, k_nodes, c.parents, c.prev, c.n_prev,
                  got_tree.data());
    for (int i = 0; i < k_nodes * p.n_heads; ++i) {
        f.check(got[static_cast<std::size_t>(i)] == ref[static_cast<std::size_t>(i)],
                "linear vs upstream host", i, c.n_prev);
        f.check(got_tree[static_cast<std::size_t>(i)] == ref[static_cast<std::size_t>(i)],
                "chain parents vs linear", i, c.n_prev);
    }
}

void check_tree(const CParams& p, int32_t fallback, const Case& c, Failures& f) {
    const auto dev_prev = padded_prev(c, p.ngram_size);
    std::array<int32_t, k_nodes * k_max_heads> batch{};
    const ArrayParams ap = to_array_params(p);
    ple_hash_rows(ap, fallback, c.tokens, k_nodes, c.parents, c.prev, c.n_prev, batch.data());
    for (int i = 0; i < k_nodes; ++i) {
        for (int h = 0; h < p.n_heads; ++h) {
            const uint64_t ref = ref_device_row(p, fallback, c.tokens, dev_prev.data(),
                                                c.parents, i, h);
            const uint64_t host = ple_hash_row(p, fallback, c.tokens, c.prev,
                                               c.n_prev, c.parents, i, h);
            const uint64_t dev_layout = ple_hash_row(p, fallback, c.tokens, dev_prev.data(),
                                                     p.ngram_size - 1, c.parents, i, h);
            f.check(host == ref, "tree vs upstream device", i, h);
            f.check(batch[static_cast<std::size_t>(i * p.n_heads + h)] ==
                        static_cast<int32_t>(ref),
                    "tree batch vs upstream device", i, h);
            f.check(dev_layout == ref, "tree padded history vs upstream device", i, h);
            f.check(host >= p.head_offsets[h] && host < p.head_offsets[h] + p.head_vocab_sizes[h],
                    "row within head range", i, h);
        }
    }
}

// Malformed parents (self loop, forward edge, 2-cycle, out of range, < -1) must hash exactly like
// the same tree with those entries replaced by -1 (walk falls back to history).
void check_malformed(const CParams& p, int32_t fallback, std::mt19937_64& rng, Failures& f) {
    for (int iter = 0; iter < 2000; ++iter) {
        Case c = random_case(rng, p.ngram_size, p.eos_token_id, true);
        std::array<int8_t, k_nodes> sanitized{};
        for (int i = 0; i < k_nodes; ++i) sanitized[static_cast<std::size_t>(i)] = c.parents[i];
        const int b = 1 + static_cast<int>(rng() % (k_nodes - 1));
        const int kind = static_cast<int>(rng() % 5);
        int8_t bad = 0;
        switch (kind) {
            case 0: bad = static_cast<int8_t>(b); break;
            case 1: bad = static_cast<int8_t>(b + 1 + static_cast<int>(rng() % static_cast<uint64_t>(k_nodes - b))); break;
            case 2: bad = static_cast<int8_t>(k_nodes + static_cast<int>(rng() % 100u)); break;
            case 3: bad = static_cast<int8_t>(-2 - static_cast<int>(rng() % 100u)); break;
            default:
                if (b + 1 < k_nodes) c.parents[b + 1] = static_cast<int8_t>(b);
                bad = static_cast<int8_t>(b + 1);
                if (b + 1 < k_nodes) sanitized[static_cast<std::size_t>(b + 1)] = static_cast<int8_t>(b);
                break;
        }
        c.parents[b] = bad;
        sanitized[static_cast<std::size_t>(b)] = -1;
        std::array<int32_t, k_nodes * k_max_heads> batch{};
        ple_hash_rows(p, fallback, c.tokens, k_nodes, c.parents, c.prev, c.n_prev, batch.data());
        for (int i = 0; i < k_nodes; ++i) {
            for (int h = 0; h < p.n_heads; ++h) {
                const uint64_t got = ple_hash_row(p, fallback, c.tokens, c.prev,
                                                  c.n_prev, c.parents, i, h);
                const uint64_t want = ple_hash_row(p, fallback, c.tokens, c.prev,
                                                   c.n_prev, sanitized.data(), i, h);
                f.check(got == want, "malformed parent treated as root", kind, i);
                f.check(batch[static_cast<std::size_t>(i * p.n_heads + h)] ==
                            static_cast<int32_t>(want),
                        "malformed batch parent treated as root", kind, i);
            }
        }
    }
}

// Hand-checked boundaries: empty history + EOS cut on a tree root.
void check_fixed(const CParams& p, int32_t fallback, Failures& f) {
    Case c{{100, 200, 300, p.eos_token_id, 500, -7, 700, 800}, {-1, 0, 0, 1, 3, 2, 5, 6}, {}, 0, true};
    const int h_last = p.n_heads - 1;
    // Root, no history: every higher-order context element is EOS.
    uint64_t mixed = static_cast<uint64_t>(100) * p.multipliers[0];
    for (int s = 1; s < p.ngram_size; ++s) {
        mixed ^= static_cast<uint64_t>(static_cast<int64_t>(p.eos_token_id)) * p.multipliers[s];
    }
    const uint64_t want_root = mixed % p.head_vocab_sizes[h_last] + p.head_offsets[h_last];
    f.check(ple_hash_row(p, fallback, c.tokens, nullptr, 0, c.parents, 0, h_last) ==
                want_root,
            "root without history", 0, h_last);
    // Node 4's parent (node 3) is EOS: the cut must hide node 1 and the history.
    std::array<int32_t, 3> prev{11, 12, 13};
    const uint64_t a = ple_hash_row(p, fallback, c.tokens, prev.data(), 3, c.parents, 4, h_last);
    c.tokens[1] = 999;
    const uint64_t b = ple_hash_row(p, fallback, c.tokens, prev.data(), 3, c.parents, 4, h_last);
    f.check(a == b, "EOS cut hides older context", 4, h_last);
    // Negative current token uses the fallback id.
    const uint64_t neg = ple_hash_row(p, fallback, c.tokens, prev.data(), 3, c.parents, 5, 0);
    c.tokens[5] = fallback;
    const uint64_t fb = ple_hash_row(p, fallback, c.tokens, prev.data(), 3, c.parents, 5, 0);
    f.check(neg == fb, "negative token uses fallback", 5, 0);
}

#if defined(__CUDACC__)
__global__ void device_hash_kernel(CParams p, int32_t fallback, const Case* cases, int n_cases,
                                   uint64_t* out) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int per_case = k_nodes * p.n_heads;
    if (idx >= n_cases * per_case) return;
    const Case& c = cases[idx / per_case];
    const int r = idx % per_case;
    out[idx] = ple_hash_row(p, fallback, c.tokens, c.prev, c.n_prev,
                            c.tree ? c.parents : nullptr, r / p.n_heads, r % p.n_heads);
}

void check_device(const CParams& p, int32_t fallback, const std::vector<Case>& cases, Failures& f) {
    const int per_case = k_nodes * p.n_heads;
    const std::size_t n_out = cases.size() * static_cast<std::size_t>(per_case);
    Case* d_cases = nullptr;
    uint64_t* d_out = nullptr;
    if (cudaMalloc(&d_cases, cases.size() * sizeof(Case)) != cudaSuccess ||
        cudaMalloc(&d_out, n_out * sizeof(uint64_t)) != cudaSuccess) {
        f.check(false, "cudaMalloc", 0, 0);
        return;
    }
    cudaMemcpy(d_cases, cases.data(), cases.size() * sizeof(Case), cudaMemcpyHostToDevice);
    const int n = static_cast<int>(n_out);
    device_hash_kernel<<<(n + 127) / 128, 128>>>(p, fallback, d_cases,
                                                 static_cast<int>(cases.size()), d_out);
    std::vector<uint64_t> got(n_out);
    f.check(cudaMemcpy(got.data(), d_out, n_out * sizeof(uint64_t), cudaMemcpyDeviceToHost) ==
                cudaSuccess,
            "device kernel", 0, 0);
    for (std::size_t ci = 0; ci < cases.size(); ++ci) {
        const Case& c = cases[ci];
        for (int r = 0; r < per_case; ++r) {
            const uint64_t want = ple_hash_row(p, fallback, c.tokens, c.prev, c.n_prev,
                                               c.tree ? c.parents : nullptr,
                                               r / p.n_heads, r % p.n_heads);
            f.check(got[ci * static_cast<std::size_t>(per_case) + static_cast<std::size_t>(r)] == want,
                    "device vs host", static_cast<int>(ci), r);
        }
    }
    cudaFree(d_cases);
    cudaFree(d_out);
}
#endif

}  // namespace

int main() {
    std::mt19937_64 rng(42);
    Failures f;
    const int32_t eos = 248044;
    const int32_t fallback = 248056;
    const std::array<std::array<int, 2>, 3> shapes{{{3, 8}, {4, 4}, {2, 16}}};
    for (const auto& shape : shapes) {
        const CParams p = make_params(rng, shape[0], shape[1], eos);
        std::vector<Case> all;
        for (int iter = 0; iter < 3000; ++iter) {
            const Case lin = random_case(rng, p.ngram_size, eos, false);
            const Case tree = random_case(rng, p.ngram_size, eos, true);
            check_linear(p, fallback, lin, f);
            check_tree(p, fallback, tree, f);
            if (iter < 256) {
                all.push_back(lin);
                all.push_back(tree);
            }
        }
        check_malformed(p, fallback, rng, f);
        check_fixed(p, fallback, f);
#if defined(__CUDACC__)
        check_device(p, fallback, all, f);
#endif
    }
    std::printf("%s: ple_hash_test (%d failures)\n", f.count == 0 ? "PASS" : "FAIL", f.count);
    return f.count == 0 ? 0 : 1;
}
