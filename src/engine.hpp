#pragma once
#include "engram_hash.hpp"
#include "metal_ctx.hpp"
#include "vision.hpp"
#include "safetensors.hpp"
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace ds41 {

struct FP8Weight {
    id<MTLBuffer> w = nil;
    id<MTLBuffer> s = nil;
    uint32_t N = 0, K = 0;
};

struct LayerWeights {
    int layer_id = 0;
    int compress_ratio = 0;
    bool is_kv_source = false;
    bool is_index_source = false;
    int engram_slot = -1;
    uint32_t n_routed_experts = 384;
    uint32_t topk_experts = 6;

    id<MTLBuffer> hc_attn_fn = nil, hc_attn_base = nil, hc_attn_scale = nil;
    id<MTLBuffer> hc_ffn_fn = nil,  hc_ffn_base = nil,  hc_ffn_scale = nil;
    id<MTLBuffer> attn_norm = nil, ffn_norm = nil;
    id<MTLBuffer> attn_sink = nil;
    FP8Weight wq_a, wq_b, wkv, wo_a, wo_b;
    id<MTLBuffer> q_norm = nil, kv_norm = nil;

    id<MTLBuffer> comp_wkv = nil, comp_wgate = nil, comp_norm = nil;
    FP8Weight idx_wq_b;
    id<MTLBuffer> idx_weights_proj = nil;
    id<MTLBuffer> idx_wk = nil, idx_k_norm = nil;

    FP8Weight eng_wkv;
    id<MTLBuffer> eng_q_weight = nil, eng_k_weight = nil;

    id<MTLBuffer> gate_w = nil, gate_bias = nil, gate_bias_vl = nil;
    FP8Weight shared_w1, shared_w2, shared_w3;
    id<MTLBuffer> exp_w1 = nil, exp_s1 = nil;
    id<MTLBuffer> exp_w3 = nil, exp_s3 = nil;
    id<MTLBuffer> exp_w2 = nil, exp_s2 = nil;
};

struct LayerKVCache {
    id<MTLBuffer> win_kv = nil;
    id<MTLBuffer> comp_kv = nil;
    id<MTLBuffer> comp_kv_st = nil;
    id<MTLBuffer> comp_sc_st = nil;
    id<MTLBuffer> idx_k = nil;
};

struct ImageSpanSig {
    uint32_t start_pos = 0;
    uint32_t n_tokens = 0;
    uint64_t hash = 0;
    bool operator==(const ImageSpanSig& o) const {
        return start_pos == o.start_pos && n_tokens == o.n_tokens && hash == o.hash;
    }
};

struct KVSnapshot {
    std::vector<int32_t> tokens;
    std::vector<ImageSpanSig> img_sigs;
    std::vector<uint16_t> win_kv;      // [num_layers * 128 * 512]
    std::vector<uint16_t> mtp_win_kv;  // [3 * 128 * 512]
    id<MTLBuffer> comp_kv[4] = {nil, nil, nil, nil};
    id<MTLBuffer> idx_k[4]   = {nil, nil, nil, nil};
    size_t comp_kv_bytes[4]  = {0, 0, 0, 0};
    size_t idx_k_bytes[4]    = {0, 0, 0, 0};
    float r2_kv_st[3][512];
    float r2_sc_st[3][512];
    bool has_mtp_kv = false;
    bool pinned = false;
    std::string disk_path;   // warm or cold tier file holding this snapshot ("" = memory only)
    uint64_t used = 0;       // seconds since the epoch of the last save or match
};

struct EngineConfig {
    std::string model_dir;
    std::string shader_path = "shaders/ds41.metal";
    std::string engram_bin  = "engram_tables.bin";
    int num_layers = 40;
    bool load_lm_head = true;
    bool load_mtp = true;
    bool load_vision = true;
    bool ced_prefill = true;
    uint32_t max_seq_len = 131072;
    // Prefix KV disk tiers. An empty warm directory disables both tiers.
    std::string kv_warm_dir;
    std::string kv_cold_dir;
    uint64_t kv_warm_bytes = 12ULL << 30;
    uint64_t kv_cold_bytes = 0;          // 0 = no cap
    uint32_t kv_cold_after_s = 4u * 60u * 60u;
    uint32_t max_chunk = 8192;
    std::vector<int32_t> shortlist_ids;
};

struct DS41Engine {
    EngineConfig cfg;
    MetalCtx mtl;
    SafetensorsRepo repo;
    EngramHasher engram;
    VisionEncoder vision;

    id<MTLBuffer> embed_w = nil;
    id<MTLBuffer> norm_w  = nil;
    id<MTLBuffer> head_w  = nil;

    // DSpark MTP (3 stages: mtp.0..2)
    bool has_mtp = false;
    bool mtp_main_x_ready = false;
    FP8Weight mtp_main_proj;          // [5120, 15360]
    id<MTLBuffer> mtp_main_norm = nil; // BF16 [5120]
    id<MTLBuffer> mtp_out_norm = nil;  // BF16 [5120]
    id<MTLBuffer> mtp_markov_embed = nil; // BF16 [129280, 256]
    id<MTLBuffer> mtp_markov_head  = nil; // BF16 [129280, 256]
    id<MTLBuffer> mtp_conf_proj    = nil; // BF16 [1, 5376]
    id<MTLBuffer> head_w_short = nil;
    id<MTLBuffer> mtp_markov_head_short = nil;
    id<MTLBuffer> b_short_map = nil;
    uint32_t shortlist_size = 0;
    std::vector<uint8_t> in_shortlist;
    std::vector<LayerWeights> mtp_layers;
    std::vector<LayerKVCache> mtp_kv_caches;

    id<MTLBuffer> freqs_swa  = nil;
    id<MTLBuffer> freqs_comp = nil;

    std::vector<LayerWeights> layers;
    std::vector<LayerKVCache> kv_caches;

    // Reusable scratchpads (zero runtime allocations!)
    id<MTLBuffer> b_tok_ids = nil;
    id<MTLBuffer> b_h = nil, b_h_tmp = nil;
    id<MTLBuffer> b_pre = nil, b_pre_next = nil;
    id<MTLBuffer> b_post = nil, b_comb = nil;
    id<MTLBuffer> b_inv_rms = nil, b_hc_mixes = nil;
    id<MTLBuffer> b_x = nil;
    id<MTLBuffer> b_qr = nil, b_qr_norm = nil;
    id<MTLBuffer> b_q = nil, b_attn_o = nil;
    id<MTLBuffer> b_kv = nil, b_kv_norm = nil, b_win_concat = nil;
    id<MTLBuffer> b_wo_a = nil, b_sub_out = nil;
    id<MTLBuffer> b_comp_kv_raw = nil, b_comp_gate_raw = nil;
    id<MTLBuffer> b_latent = nil;
    id<MTLBuffer> b_idx_q = nil, b_idx_w = nil;
    id<MTLBuffer> b_idx_scores = nil, b_idx_topk = nil, b_idx_hist = nil;
    id<MTLBuffer> b_tree_win_kv = nil, b_tree_comp_kv = nil, b_tree_idx_k = nil, b_tree_tmp_idx = nil;
    id<MTLBuffer> b_eng_in[2] = {nil, nil};
    id<MTLBuffer> b_eng_kv = nil;
    id<MTLBuffer> b_gate_scores = nil;
    id<MTLBuffer> b_pair_tok = nil, b_pair_exp = nil, b_pair_w = nil;
    id<MTLBuffer> b_moe_mid = nil;
    id<MTLBuffer> b_moe_sorted_tok = nil, b_moe_sorted_w = nil, b_moe_pair_to_s = nil;
    id<MTLBuffer> b_moe_tiles = nil, b_moe_tiles32 = nil, b_moe_ind_w13 = nil, b_moe_ind_w2 = nil, b_moe_sorted_out = nil, b_moe_dedup = nil;
    id<MTLBuffer> b_sh_mid = nil, b_sh_out = nil;
    id<MTLBuffer> b_main_hidden = nil;   // [max_chunk, 15360] BF16 (from layers 37,38,39)
    id<MTLBuffer> b_mtp_main_x  = nil;   // [max_chunk, 5120] BF16
    id<MTLBuffer> b_logits = nil;        // [12, 129280] F32 (Shared for t>0)
    id<MTLBuffer> b_logits_mtp = nil;    // [11, 129280] F32 (Private for MTP!)
    id<MTLBuffer> b_markov_bias = nil;   // [129280] F32
    id<MTLBuffer> b_argmax = nil;        // [8] int32
    id<MTLBuffer> b_tg_vals = nil, b_tg_idxs = nil, b_conf = nil;
    id<MTLBuffer> b_img_mask = nil;
    id<MTLBuffer> b_dummy = nil;
    id<MTLSharedEvent> eng_event[2] = {nil, nil};
    uint64_t eng_event_val[2] = {0, 0};
    id<MTLBuffer> b_eng_next[2] = {nil, nil};
    id<MTLSharedEvent> eng_next_ev[2] = {nil, nil};
    uint64_t eng_next_val[2] = {0, 0};
    dispatch_group_t eng_prefetch_grp = nullptr;
    uint32_t eng_prefetch_start = UINT32_MAX, eng_prefetch_M = 0;

    // Snapshot for compressor r=2 rollback on rejected MTP drafts (3 layers x 4KB = 12KB)
    id<MTLBuffer> b_r2_snap_kv[3] = {nil, nil, nil};
    id<MTLBuffer> b_r2_snap_gt[3] = {nil, nil, nil};
    float snap_comp_kv[3][512];
    float snap_comp_sc[3][512];

    // Prefix KV Cache Snapshots (5.6 MB/snapshot, zero-copy reuse of append-only comp_kv/idx_k!)
    std::vector<int32_t> live_tokens;
    std::vector<KVSnapshot> kv_snapshots;
    void save_kv_snapshot(const std::vector<int32_t>& seq, uint32_t len, bool mtp_seeded, bool pinned = false,
                          const std::vector<ImageSpanSig>* img_sigs = nullptr);
    uint32_t restore_best_prefix(const std::vector<int32_t>& prompt_ids, bool& out_mtp_seeded,
                                 const std::vector<ImageSpanSig>* img_sigs = nullptr);
    uint32_t find_longest_common_prefix(const std::vector<int32_t>& prompt_ids, uint32_t max_len,
                                        const std::vector<ImageSpanSig>* img_sigs = nullptr) const;

    bool init(const EngineConfig& config);
    void reset_kv();

    // Prefix KV disk tiers: warm on a local SSD, cold on a second directory.
    struct KvDiskEntry {
        std::vector<int32_t> tokens;
        bool has_mtp_kv = false;
        bool cold = false;
        std::string path;
        uint64_t bytes = 0;
        uint64_t used = 0;   // seconds since the epoch of the last store, load or lookup
    };
    std::vector<KvDiskEntry> kv_disk_index;
    std::string kv_fingerprint;
    bool kv_disk_on = false;
    uint32_t kv_disk_last = 0;   // tokens restored from disk by the most recent prefix lookup
    uint32_t kv_window_tokens = 0;
    std::mutex kv_disk_mu;
    std::mutex kv_disk_write_mu;
    std::atomic<int> kv_disk_inflight{0};
    bool kv_disk_hit_cold = false;
    void kv_disk_init();
    void kv_disk_scan_dir(const std::string& dir, bool cold);
    bool kv_disk_serialize(const KVSnapshot& snap, std::vector<uint8_t>& out) const;
    bool kv_disk_store(KVSnapshot& snap, bool wait);
    bool kv_disk_load(size_t idx, KVSnapshot& snap);
    int kv_disk_find(const std::vector<int32_t>& prompt_ids, uint32_t min_len);
    void kv_disk_enforce();
    void kv_disk_spill(KVSnapshot& snap);
    void kv_disk_flush_all(double budget_s);
    void kv_disk_wait_idle(double budget_s);
    void kv_disk_drain(double budget_s);

    // Forward M tokens starting at start_pos.
    // If return_all_logits is true (M<=12), computes logits+argmax for all M tokens in b_logits/b_argmax.
    // Returns argmax token for last position (M-1).
    // ced_mode: -1=auto (start_pos==0 && M>128), 0=none, 1=multi-chunk encoder only (skip L20..39), 2=final chunk tail128
    void wait_engram_prefetch();
    void prepare_prompt_engram(const int32_t* token_ids, uint32_t count, uint32_t start_pos = 0);

    int32_t forward(const int32_t* token_ids, uint32_t M, uint32_t start_pos,
                    bool return_all_logits = false, bool seed_mtp_kv = false,
                    double* gpu_ms_out = nullptr, bool greedy_only = false, int ced_mode = -1,
                    const std::vector<EncodedImageSpan>* image_spans = nullptr,
                    uint32_t prefetch_start = 0, uint32_t prefetch_M = 0,
                    uint32_t trunk_len = 0);

    // Run 3-layer DSpark MTP draft from last accepted token + main_hidden slot -> outputs B_draft token IDs (+ optional top-2 alt0/alt1 for V15 tree speculation).
    void rollback_r2_tail(uint32_t accepted_idx, bool new_pos_is_odd);
    void commit_tree_alt(uint32_t alt_idx, int32_t alt_tok, uint32_t alt_pos, uint32_t trunk_len);
    void draft_mtp(int32_t last_tok, uint32_t start_pos, uint32_t n_new_mh, uint32_t mh_base_pos,
                   int32_t* out_drafts, float* out_conf = nullptr, double* gpu_ms_out = nullptr,
                   uint32_t B_draft = 5, bool use_shortlist = false,
                   int32_t* out_alt = nullptr, float* out_alt_prob = nullptr);

    // Sample token from b_logits[slot] (greedy if temperature <= 0, else top-p)
    int32_t sample_logits(uint32_t slot, float temperature, float top_p, uint64_t& rng_state);
};

} // namespace ds41
