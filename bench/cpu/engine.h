#pragma once
#include "kernel.h"
#include "device_plan.h"
#include "native_workspace.h"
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
    std::vector<std::uint8_t> xnor16_weights; // lazy, 32 rows interleaved by byte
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
    int num_threads = 0; // 0 tunes prefill and decode independently
    ExecBackend backend = ExecBackend::Auto;
    std::uint64_t ram_cap_bytes = DEFAULT_RAM_CAP;
    bool v1_tuning = false; // bounded v1 shortlist for independent ISA requests
    bool subset_sum = true; // decode only, subject to backend, shape and overflow checks
};

class BinaryTransformerEngine {
public:
    BinaryTransformerEngine() = default;

    void load(const std::string& packed_weights_path,
              const std::string& scales_json_path,
              const std::string& shared_fp32_path,
              const EngineConfig& cfg = EngineConfig{});

    // Borrow authenticated spans only for the duration of the import.
    void load_spans(const std::uint8_t* packed, std::size_t packed_size,
                    const char* scales, std::size_t scales_size,
                    const char* shared, std::size_t shared_size, const EngineConfig& cfg);
    void set_choices(Choice prefill, Choice decode);
    void set_runtime(ExecBackend backend, int num_threads, int bitplanes);

    // Replace every projection from a verified full-model boundary. Packed
    // bits use export order, with alpha then beta per projection in levels.
    void swap_full(const std::uint8_t* packed, std::size_t bytes,
                   const float* levels, std::size_t count);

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
    bool using_subset_sum() const;
    const CpuLimits& cpu() const { return cpu_; }
    const DevicePlan& plan() const { return plan_; }
    const NativeWorkspace& workspace() const { return workspace_; }
    const RamBudget& budget() const { return budget_; }
    ExecBackend active_backend() const { return kernels_.backend; }
    bool using_avx512() const { return active_backend() == ExecBackend::AVX512; }
    const std::string& packed_sha256() const { return packed_sha256_; }

private:
    friend class LastBlockOverlay;  // Optional W9b bridge, kept outside the inference core.
    double evaluate_blocks(const std::uint8_t* blocks, std::istream* input, std::size_t n_blocks,
                           double* total_nll_out, std::string* logits_sha);
    void qlinear_decode(const BinaryLinearLayer& layer, const float* x, float* y);
    void qlinear_forward(const BinaryLinearLayer& layer, const float* x,
                         std::size_t m, float* y);
    void layernorm_forward(const LayerNormParams& ln, const float* x,
                           std::size_t m, float* y) const;

    void activate(Choice choice);
    void probe(Choice choice, bool prefill);
    void decode(std::uint8_t token, std::size_t pos, float* logits_out, bool write_kv);
    void configure(const EngineConfig& cfg);
    void import_weights(const std::uint8_t* packed, const std::string& json, std::istream& shared);
    void prepare_xnor16();
    void reserve_memory(std::uint64_t json_bytes);
    CpuLimits cpu_;
    DevicePlan plan_;
    RamBudget budget_;
    EngineConfig cfg_;
    KernelSet kernels_{ExecBackend::Scalar, pack_activations_scalar, gemm_scalar};
    std::string packed_sha256_;

    std::vector<float> tok_weight_; // [vocab * dim]
    std::vector<TransformerBlock> blocks_;
    LayerNormParams lnf_;

    std::vector<float> rope_cos_; // [ctx * (head_dim/2)]
    std::vector<float> rope_sin_; // [ctx * (head_dim/2)]

    void layout_workspace();
    NativeWorkspace workspace_;

    // KV cache: [layers * ctx * dim]
    NativeWorkspace::Slice<float> k_cache_;
    NativeWorkspace::Slice<float> v_cache_;

    // Preallocated scratch workspaces (zero heap allocations during inference)
    static constexpr std::size_t MAX_CHUNK_M = 32;
    static constexpr int MAX_BITPLANES = 24;
    NativeWorkspace::Slice<std::uint32_t> ws_tables_;
    NativeWorkspace::Slice<std::uint64_t> ws_packed_a_;
    NativeWorkspace::Slice<std::uint32_t> ws_gemm_c_;
    NativeWorkspace::Slice<TokenQuantMeta> ws_meta_;

    NativeWorkspace::Slice<float> ws_h_;
    NativeWorkspace::Slice<float> ws_ln_;
    NativeWorkspace::Slice<float> ws_qkv_;
    NativeWorkspace::Slice<float> ws_attn_;
    NativeWorkspace::Slice<float> ws_proj_;
    NativeWorkspace::Slice<float> ws_mlp_;
    NativeWorkspace::Slice<float> ws_scores_; // private row per OpenMP worker
    NativeWorkspace::Slice<float> ws_logits_; // evaluate one block at a time
};

std::string sha256_bytes(const std::uint8_t* data, std::size_t len);
