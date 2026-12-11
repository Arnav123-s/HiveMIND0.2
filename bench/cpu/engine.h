#pragma once
#include "kernel.h"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

enum class ExecBackend {
    Auto,
    AVX512,
    Scalar
};

struct LayerNormParams {
    std::vector<float> weight; // [dim]
    std::vector<float> bias;   // [dim]
};

struct BinaryLinearLayer {
    std::size_t out_features = 0; // N
    std::size_t in_features = 0;  // K
    std::vector<std::uint32_t> decode_words; // tiled 32-bit indices for subset sums
    Words packed_b;               // PR #36 NR=5, KB=512 packed {0,1} weights
    std::vector<std::uint32_t> row_popcnt; // [N] sum_c B[r, c]
    std::vector<float> alpha;     // [N] per-row scale
    std::vector<float> beta;      // [N] per-row offset (from p3_scales.json)
};

struct TransformerBlock {
    LayerNormParams ln1;
    LayerNormParams ln2;
    BinaryLinearLayer qkv;  // [3*dim, dim]
    BinaryLinearLayer proj; // [dim, dim]
    BinaryLinearLayer fc1;  // [4*dim, dim]
    BinaryLinearLayer fc2;  // [dim, 4*dim]
};

struct EngineConfig {
    std::size_t vocab = 256;
    std::size_t dim = 768;
    std::size_t layers = 12;
    std::size_t heads = 12;
    std::size_t ctx = 512;
    int bitplanes = 16; // 1..24 bit-planes for {0,1} binary GEMM decomposition
    int num_threads = 1;
    ExecBackend backend = ExecBackend::Auto;
    bool subset_sum = true; // decode only, subject to backend, shape and overflow checks
};

class BinaryTransformerEngine {
public:
    BinaryTransformerEngine() = default;

    void load(const std::string& packed_weights_path,
              const std::string& scales_json_path,
              const std::string& shared_fp32_path,
              const EngineConfig& cfg = EngineConfig{});

    void set_runtime(ExecBackend backend, int num_threads, int bitplanes);

    void reset_kv_cache();
    std::size_t cached_tokens() const { return cache_length_; }

    // Return only the last row. Reuse the common prefix, even on a branch or rewind.
    void decode_prefix(const std::uint8_t* tokens, std::size_t len, float* logits_out);

    // Single-token causal step using KV cache at pos <= cached_tokens(). Replacing a token truncates the suffix.
    // Writes `vocab` (256) logits into `logits_out`.
    void forward_step(std::uint8_t token, std::size_t pos, float* logits_out);

    // Full causal sequence forward pass for `seq_len` tokens (1 <= seq_len <= ctx).
    // Populates KV cache [0..seq_len-1] and writes `seq_len * vocab` logits.
    void forward_sequence(const std::uint8_t* tokens, std::size_t seq_len, float* all_logits_out);

    // Compute held-out bits-per-byte (BPB) over `n_blocks` contiguous 512-byte blocks.
    double evaluate_bpb(const std::uint8_t* blocks_512, std::size_t n_blocks,
                        double* total_nll_out = nullptr, std::string* logits_sha = nullptr,
                        bool decode = false);

    const EngineConfig& config() const { return cfg_; }
    bool using_subset_sum() const;
    bool using_avx512() const { return active_avx512_; }
    const std::string& packed_sha256() const { return packed_sha256_; }

private:
    void rotate_and_cache(std::size_t layer, std::size_t pos, float* qkv);
    void attend(std::size_t layer, std::size_t head, std::size_t pos, const float* q,
                float scale, float* scores, float* out) const;
    void qlinear_decode(const BinaryLinearLayer& layer, const float* x, float* y);
    void qlinear_forward(const BinaryLinearLayer& layer, const float* x,
                         std::size_t m, float* y);
    void layernorm_forward(const LayerNormParams& ln, const float* x,
                           std::size_t m, float* y) const;

    EngineConfig cfg_;
    bool active_avx512_ = false;
    std::string packed_sha256_;

    std::vector<float> tok_weight_; // [vocab * dim]
    std::vector<TransformerBlock> blocks_;
    LayerNormParams lnf_;

    std::vector<float> rope_cos_; // [ctx * (head_dim/2)]
    std::vector<float> rope_sin_; // [ctx * (head_dim/2)]

    // Each head scans contiguous positions. Only [0, cache_length_) is valid.
    std::size_t cache_length_ = 0;
    std::vector<std::uint8_t> cache_tokens_;
    std::vector<float> cache_logits_; // last-row lookup after any rewind
    std::vector<float> ws_scores_;    // one context per worker
    // KV cache: [layers, heads, ctx, head_dim]
    std::vector<float> k_cache_;
    std::vector<float> v_cache_;

    // Preallocated scratch workspaces (zero heap allocations during inference)
    static constexpr std::size_t MAX_CHUNK_M = 32;
    static constexpr int MAX_BITPLANES = 24;
    std::vector<std::uint32_t> ws_tables_;
    Words ws_packed_a_;
    std::vector<std::uint32_t> ws_gemm_c_;
    std::vector<TokenQuantMeta> ws_meta_;

    std::vector<float> ws_h_;
    std::vector<float> ws_ln_;
    std::vector<float> ws_qkv_;
    std::vector<float> ws_attn_;
    std::vector<float> ws_proj_;
    std::vector<float> ws_mlp_;
};

std::string sha256_bytes(const std::uint8_t* data, std::size_t len);
