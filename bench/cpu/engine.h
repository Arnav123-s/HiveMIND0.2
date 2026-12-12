#pragma once
#include "kernel.h"
#include "device_plan.h"
#include <cstddef>
#include <cstdint>
#include <string>
#include <iosfwd>
#include <vector>

struct LayerNormParams {
    std::vector<float> weight; // [dim]
    std::vector<float> bias;   // [dim]
};

struct BinaryLinearLayer {
    std::size_t out_features = 0; // N
    std::size_t in_features = 0;  // K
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
    int num_threads = 0; // 0 tunes prefill and decode independently
    ExecBackend backend = ExecBackend::Auto;
    std::uint64_t ram_cap_bytes = 2'000'000'000ULL;
};

class BinaryTransformerEngine {
public:
    BinaryTransformerEngine() = default;

    void load(const std::string& packed_weights_path,
              const std::string& scales_json_path,
              const std::string& shared_fp32_path,
              const EngineConfig& cfg = EngineConfig{});

    // Spans are borrowed only for load. The caller verifies the complete export.
    void load_spans(const std::uint8_t* packed, std::size_t packed_size,
                    const char* scales, std::size_t scales_size,
                    const char* shared, std::size_t shared_size, const EngineConfig& cfg);
    void set_choices(Choice prefill, Choice decode);

    void set_runtime(ExecBackend backend, int num_threads, int bitplanes);

    void reset_kv_cache();

    // Single-token causal step using KV cache at position `pos` (0 <= pos < ctx).
    // Writes `vocab` (256) logits into `logits_out`.
    void forward_step(std::uint8_t token, std::size_t pos, float* logits_out);

    // Full causal sequence forward pass for `seq_len` tokens (1 <= seq_len <= ctx).
    // Populates KV cache [0..seq_len-1] and writes `seq_len * vocab` logits.
    void forward_sequence(const std::uint8_t* tokens, std::size_t seq_len, float* all_logits_out,
                          const float* last_block_input_delta = nullptr);

    // Compute held-out bits-per-byte (BPB) over `n_blocks` contiguous 512-byte blocks.
    double evaluate_bpb(const std::uint8_t* blocks_512, std::size_t n_blocks,
                        double* total_nll_out = nullptr, std::string* logits_sha = nullptr);

    double evaluate_bpb(std::istream& input, std::size_t n_blocks,
                        double* total_nll_out = nullptr, std::string* logits_sha = nullptr);

    const EngineConfig& config() const { return cfg_; }
    const CpuLimits& cpu() const { return cpu_; }
    const DevicePlan& plan() const { return plan_; }
    const RamBudget& budget() const { return budget_; }
    bool using_avx512() const { return active_avx512_; }
    const std::string& packed_sha256() const { return packed_sha256_; }

private:
    friend class LastBlockOverlay;  // Optional W9b bridge, kept outside the inference core.
    double evaluate_blocks(const std::uint8_t* blocks, std::istream* input, std::size_t n_blocks,
                           double* total_nll_out, std::string* logits_sha);
    void qlinear_forward(const BinaryLinearLayer& layer, const float* x,
                         std::size_t m, float* y);
    void layernorm_forward(const LayerNormParams& ln, const float* x,
                           std::size_t m, float* y) const;

    void activate(Choice choice);
    void probe(Choice choice, bool prefill);
    void decode(std::uint8_t token, std::size_t pos, float* logits_out, bool write_kv);
    void configure(const EngineConfig& cfg);
    void import_weights(const std::uint8_t* raw, const std::string& json, std::istream& shared);
    void reserve_memory(std::uint64_t json_bytes);
    CpuLimits cpu_;
    DevicePlan plan_;
    RamBudget budget_;
    EngineConfig cfg_;
    bool active_avx512_ = false;
    std::string packed_sha256_;

    std::vector<float> tok_weight_; // [vocab * dim]
    std::vector<TransformerBlock> blocks_;
    LayerNormParams lnf_;

    std::vector<float> rope_cos_; // [ctx * (head_dim/2)]
    std::vector<float> rope_sin_; // [ctx * (head_dim/2)]

    // KV cache: [layers * ctx * dim]
    std::vector<float> k_cache_;
    std::vector<float> v_cache_;

    // Preallocated scratch workspaces (zero heap allocations during inference)
    static constexpr std::size_t MAX_CHUNK_M = 32;
    static constexpr int MAX_BITPLANES = 24;
    Words ws_packed_a_;
    std::vector<std::uint32_t> ws_gemm_c_;
    std::vector<TokenQuantMeta> ws_meta_;

    std::vector<float> ws_h_;
    std::vector<float> ws_ln_;
    std::vector<float> ws_qkv_;
    std::vector<float> ws_attn_;
    std::vector<float> ws_proj_;
    std::vector<float> ws_mlp_;
    std::vector<float> ws_scores_; // private row per OpenMP worker
    std::vector<float> ws_logits_; // evaluate one block at a time
};

std::string sha256_bytes(const std::uint8_t* data, std::size_t len);
