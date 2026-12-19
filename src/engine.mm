#include "engine.hpp"
#include "arm64_kernels.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <thread>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <iterator>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <CommonCrypto/CommonDigest.h>

namespace ds41 {


// ---- Prefix KV disk tiers ---------------------------------------------------
// One file per snapshot: header, tokens, sliding windows, compressor state, then
// the compressed KV and indexer keys of the four KV source layers. Every file is
// bound to the weights, tokenizer and KV layout by a fingerprint in its header,
// so a file written under anything else is ignored, never loaded.

namespace {

struct KvFileHeader {
    char magic[8];
    uint32_t version, num_layers, n_tokens, has_mtp_kv, n_imgs, flags;
    uint32_t kv_src[4];
    uint32_t compress[4];
    uint64_t comp_bytes[4];
    uint64_t idx_bytes[4];
    uint64_t tokens_hash;
    char fingerprint[64];
    uint64_t window_tokens;
    uint64_t reserved[5];
};

uint64_t kv_tokens_hash(const std::vector<int32_t>& tokens) {
    uint64_t h = 1469598103934665603ULL;
    for (int32_t t : tokens)
        for (int b = 0; b < 4; ++b) {
            h ^= uint64_t((uint32_t(t) >> (8 * b)) & 0xffu);
            h *= 1099511628211ULL;
        }
    return h;
}

std::string kv_hex(uint64_t v) {
    static const char* digits = "0123456789abcdef";
    std::string s(16, '0');
    for (int i = 15; i >= 0; --i) {
        s[size_t(i)] = digits[v & 0xfu];
        v >>= 4;
    }
    return s;
}

std::string kv_digest_bytes(const void* data, size_t size) {
    unsigned char md[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data, (CC_LONG)size, md);
    static const char* digits = "0123456789abcdef";
    std::string s;
    s.reserve(64);
    for (unsigned char c : md) {
        s += digits[c >> 4];
        s += digits[c & 15];
    }
    return s;
}

std::string kv_digest_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return std::string();
    std::string data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return kv_digest_bytes(data.data(), data.size());
}

uint64_t kv_now_s() {
    return uint64_t(std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());
}

bool kv_read_full(int fd, void* out, size_t size) {
    size_t done = 0;
    while (done < size) {
        ssize_t r = ::read(fd, (char*)out + done, size - done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += size_t(r);
    }
    return true;
}

bool kv_make_dirs(const std::string& dir) {
    if (dir.empty()) return false;
    for (size_t i = 1; i < dir.size(); ++i) {
        if (dir[i] == '/' && i > 1) {
            const std::string part = dir.substr(0, i);
            if (::mkdir(part.c_str(), 0700) != 0 && errno != EEXIST) return false;
        }
    }
    if (::mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST) return false;
    struct stat st;
    return ::stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

std::string kv_basename(const std::string& path) {
    const size_t p = path.find_last_of('/');
    return p == std::string::npos ? path : path.substr(p + 1);
}

bool kv_copy_file(const std::string& from, const std::string& to) {
    const int in = ::open(from.c_str(), O_RDONLY);
    if (in < 0) return false;
    const int out = ::open(to.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (out < 0) {
        ::close(in);
        return false;
    }
    std::vector<char> buf(1u << 20);
    for (;;) {
        ssize_t r = ::read(in, buf.data(), buf.size());
        if (r < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (r == 0) {
            ::close(in);
            ::close(out);
            return true;
        }
        ssize_t done = 0;
        while (done < r) {
            ssize_t w = ::write(out, buf.data() + done, size_t(r - done));
            if (w < 0) {
                if (errno == EINTR) continue;
                done = -1;
                break;
            }
            done += w;
        }
        if (done < 0) break;
    }
    ::close(in);
    ::close(out);
    ::unlink(to.c_str());
    return false;
}

// Rename within one volume, copy across volumes. Returns true when the file is at dst.
bool kv_move_file(const std::string& from, const std::string& to) {
    struct stat a, b;
    if (::stat(from.c_str(), &a) == 0 && ::stat(to.substr(0, to.find_last_of('/')).c_str(), &b) == 0 && a.st_dev == b.st_dev)
        return ::rename(from.c_str(), to.c_str()) == 0;
    if (!kv_copy_file(from, to)) return false;
    ::unlink(from.c_str());
    return true;
}

bool kv_header_ok(const KvFileHeader& h, const std::string& fingerprint, int num_layers, uint32_t max_seq_len, uint32_t window_tokens) {
    static const int kv_src_layers[4] = {2, 8, 14, 20};
    if (std::memcmp(h.magic, "DSKV0001", 8) != 0) return false;
    if (h.version != 1u || h.num_layers != (uint32_t)num_layers || h.n_imgs != 0u || h.flags != 0u || h.has_mtp_kv > 1u) return false;
    if (h.n_tokens == 0u || h.n_tokens >= max_seq_len || h.window_tokens == 0u || h.window_tokens != window_tokens) return false;
    for (int s = 0; s < 4; ++s) {
        if (h.kv_src[s] != (uint32_t)kv_src_layers[s] || h.compress[s] == 0u) return false;
        const uint64_t comp = uint64_t(h.n_tokens / h.compress[s]);
        if (h.comp_bytes[s] != comp * 512u * 2u || h.idx_bytes[s] != comp * 128u * 2u) return false;
    }
    return std::memcmp(h.fingerprint, fingerprint.c_str(), 64) == 0;
}

uint64_t kv_file_bytes(const KvFileHeader& h, int num_layers) {
    uint64_t payload = 0;
    for (int s = 0; s < 4; ++s) payload += h.comp_bytes[s] + h.idx_bytes[s];
    return uint64_t(sizeof(KvFileHeader)) + uint64_t(h.n_tokens) * 4u + uint64_t(num_layers) * uint64_t(h.window_tokens) * 512u * 2u
         + (h.has_mtp_kv ? 3u * uint64_t(h.window_tokens) * 512u * 2u : 0u) + 2u * 3u * 512u * 4u + payload;
}

// Caps and tier moves. The caller holds kv_disk_mu.
// Move one cold entry back to the warm tier when it fits. The caller holds the lock.
bool kv_promote_locked(std::vector<DS41Engine::KvDiskEntry>& index, const EngineConfig& cfg, size_t idx) {
    auto& e = index[idx];
    if (!e.cold || cfg.kv_cold_dir.empty()) return false;
    uint64_t warm = 0;
    for (const auto& o : index)
        if (!o.cold) warm += o.bytes;
    if (warm + e.bytes > cfg.kv_warm_bytes) return false;
    const std::string dst = cfg.kv_warm_dir + "/" + kv_basename(e.path);
    if (!kv_move_file(e.path, dst)) return false;
    std::printf("[kv-disk] promoted to warm: %s\n", kv_basename(dst).c_str());
    e.cold = false;
    e.path = dst;
    return true;
}

void kv_enforce_locked(std::vector<DS41Engine::KvDiskEntry>& index, const EngineConfig& cfg) {
    const uint64_t now = kv_now_s();
    uint64_t warm = 0, cold = 0;
    for (const auto& e : index) (e.cold ? cold : warm) += e.bytes;
    for (auto& e : index) {
        if (e.cold || now - e.used < cfg.kv_cold_after_s) continue;
        const std::string dst = cfg.kv_cold_dir + "/" + kv_basename(e.path);
        if (!kv_move_file(e.path, dst)) continue;
        std::printf("[kv-disk] moved to cold after %llu s idle: %s\n", (unsigned long long)(now - e.used), kv_basename(dst).c_str());
        e.cold = true;
        e.path = dst;
        warm -= e.bytes;
        cold += e.bytes;
    }
    for (size_t i = 0; i < index.size(); ++i) {
        // Promote only what would not be moved to cold again right away.
        if (!index[i].cold || now - index[i].used >= cfg.kv_cold_after_s) continue;
        if (kv_promote_locked(index, cfg, i)) {
            cold -= index[i].bytes;
            warm += index[i].bytes;
        }
    }
    for (int pass = 0; pass < 2; ++pass) {
        const bool is_cold = pass == 1;
        uint64_t used = is_cold ? cold : warm;
        const uint64_t cap = is_cold ? cfg.kv_cold_bytes : cfg.kv_warm_bytes;
        while (cap && used > cap) {
            int victim = -1;
            for (size_t i = 0; i < index.size(); ++i)
                if (index[i].cold == is_cold && (victim < 0 || index[i].used < index[size_t(victim)].used)) victim = int(i);
            if (victim < 0) break;
            std::printf("[kv-disk] cap reached, deleted %s entry: %s\n", is_cold ? "cold" : "warm", kv_basename(index[size_t(victim)].path).c_str());
            ::unlink(index[size_t(victim)].path.c_str());
            used -= index[size_t(victim)].bytes;
            index.erase(index.begin() + victim);
        }
    }
}

} // namespace

struct GemmParams { uint32_t M, N, K; };
struct GroupParams { uint32_t M, G, R, D; };
struct NormParams { uint32_t M, D; float eps; };
struct HcParams { uint32_t M, D, hc, sinkhorn_iters; float norm_eps, hc_eps; };
struct RopeParams { uint32_t M, H, D, rope_dim, start_pos, inverse, stride_pos; uint32_t trunk_len = 0; };
struct MoeGateParams { uint32_t M, E, K, topk; float route_scale; };
struct MoeParams { uint32_t M, N, K, topk, num_pairs; float swiglu_limit; };
struct MoeHcFusedParams { uint32_t M, D, topk; float eps; };
struct GatherParams     { uint32_t V_short, K; };
struct Csa2MmaParams { uint32_t M, H, D, win_size, comp_len, topk_comp, start_pos, is_prefill, h_offset, stride_k, win_base_pos; float scale; };
struct RingCopyParams { uint32_t old_start, old_cnt, win_size; };
struct WqbRopeParams { uint32_t M, N, K, start_pos; uint32_t trunk_len = 0; };
struct MarkovStepParams { uint32_t step; uint32_t V; uint32_t D; };
struct KvFusedParams { uint32_t M; uint32_t start_pos; uint32_t win_size; uint32_t write_ring_start; float eps; uint32_t trunk_len = 0; };
struct AttnParams {
    uint32_t M, H, D, win_size, comp_len, topk_comp;
    uint32_t start_pos, is_prefill, win_base_pos; float scale;
    uint32_t trunk_len = 0, alt_comp_pos = 0xFFFFFFFFu;
};
struct EngramParams { uint32_t M, D, hc; float eps, clamp_val; };
struct CompR2Params { uint32_t M, D, start_pos; float eps; };
struct IndexerParams {
    uint32_t M, H, D, comp_len, ratio, topk;
    uint32_t start_pos, offset, is_prefill, use_cand;
    uint32_t is_cand_src, cand_topk_blocks, cand_block_size;
    float weight_scale;
    uint32_t trunk_len = 0, alt_comp_pos = 0xFFFFFFFFu;
};

static id<MTLBuffer> build_rope_table(MetalCtx& mtl, uint32_t dim, uint32_t max_seq,
                                      uint32_t orig_seq, double base, double factor,
                                      double beta_fast, double beta_slow) {
    size_t bytes = size_t(max_seq) * dim * sizeof(float);
    @autoreleasepool {
    id<MTLBuffer> buf = mtl.alloc_staging(bytes);
    float* out = (float*)[buf contents];
    uint32_t half = dim / 2;
    std::vector<double> inv_freq(half);
    for (uint32_t i = 0; i < half; ++i)
        inv_freq[i] = 1.0 / std::pow(base, double(2 * i) / double(dim));
    if (orig_seq > 0) {
        auto corrected = [&](double rot) {
            return double(dim) * std::log(double(orig_seq) / (rot * 2.0 * M_PI)) / (2.0 * std::log(base));
        };
        double low  = std::max(std::floor(corrected(beta_fast)), 0.0);
        double high = std::min(std::ceil(corrected(beta_slow)), double(dim - 1));
        for (uint32_t i = 0; i < half; ++i) {
            double ramp = std::clamp((double(i) - low) / std::max(high - low, 1e-3), 0.0, 1.0);
            double smooth = 1.0 - ramp;
            inv_freq[i] = (inv_freq[i] / factor) * (1.0 - smooth) + inv_freq[i] * smooth;
        }
    }
    for (uint32_t pos = 0; pos < max_seq; ++pos) {
        for (uint32_t i = 0; i < half; ++i) {
            double ang = double(pos) * inv_freq[i];
            out[size_t(pos) * dim + 2 * i]     = float(std::cos(ang));
            out[size_t(pos) * dim + 2 * i + 1] = float(std::sin(ang));
        }
    }
    return mtl.upload_private_ro(buf, bytes);
    }
}

static id<MTLBuffer> load_buf(MetalCtx& mtl, const SafetensorsRepo& repo, const std::string& name) {
    auto it = repo.tensors.find(name);
    if (it == repo.tensors.end()) {
        std::fprintf(stderr, "Missing tensor: %s\n", name.c_str());
        std::abort();
    }
    @autoreleasepool {
        id<MTLBuffer> stg = mtl.alloc_staging(it->second.nbytes);
        if (!repo.read_tensor(name, [stg contents], it->second.nbytes)) {
            std::fprintf(stderr, "Failed reading tensor: %s\n", name.c_str());
            std::abort();
        }
        return mtl.upload_private_ro(stg, it->second.nbytes);
    }
}

static FP8Weight load_fp8(MetalCtx& mtl, const SafetensorsRepo& repo, const std::string& prefix) {
    FP8Weight fw;
    auto it = repo.tensors.find(prefix + ".weight");
    if (it == repo.tensors.end()) {
        std::fprintf(stderr, "Missing FP8 weight: %s.weight\n", prefix.c_str());
        std::abort();
    }
    fw.N = (uint32_t)it->second.shape[0];
    fw.K = (uint32_t)it->second.shape[1];
    fw.w = load_buf(mtl, repo, prefix + ".weight");
    fw.s = load_buf(mtl, repo, prefix + ".scale");
    return fw;
}

static bool is_in(int v, std::initializer_list<int> lst) {
    for (int x : lst) if (x == v) return true;
    return false;
}

static void load_layer_common(MetalCtx& mtl, const SafetensorsRepo& repo,
                              const std::string& p, LayerWeights& L) {
    L.hc_attn_fn    = load_buf(mtl, repo, p + "hc_attn_fn");
    L.hc_attn_base  = load_buf(mtl, repo, p + "hc_attn_base");
    L.hc_attn_scale = load_buf(mtl, repo, p + "hc_attn_scale");
    L.hc_ffn_fn     = load_buf(mtl, repo, p + "hc_ffn_fn");
    L.hc_ffn_base   = load_buf(mtl, repo, p + "hc_ffn_base");
    L.hc_ffn_scale  = load_buf(mtl, repo, p + "hc_ffn_scale");
    L.attn_norm     = load_buf(mtl, repo, p + "attn_norm.weight");
    L.ffn_norm      = load_buf(mtl, repo, p + "ffn_norm.weight");

    L.attn_sink = load_buf(mtl, repo, p + "attn.attn_sink");
    L.wq_a      = load_fp8(mtl, repo, p + "attn.wq_a");
    L.q_norm    = load_buf(mtl, repo, p + "attn.q_norm.weight");
    L.wq_b      = load_fp8(mtl, repo, p + "attn.wq_b");
    L.wkv       = load_fp8(mtl, repo, p + "attn.wkv");
    L.kv_norm   = load_buf(mtl, repo, p + "attn.kv_norm.weight");
    L.wo_a      = load_fp8(mtl, repo, p + "attn.wo_a");
    L.wo_b      = load_fp8(mtl, repo, p + "attn.wo_b");

    L.gate_w    = load_buf(mtl, repo, p + "ffn.gate.weight");
    L.gate_bias = load_buf(mtl, repo, p + "ffn.gate.bias");
    L.gate_bias_vl = load_buf(mtl, repo, p + "ffn.gate.bias_vl");
    L.shared_w1 = load_fp8(mtl, repo, p + "ffn.shared_experts.w1");
    L.shared_w2 = load_fp8(mtl, repo, p + "ffn.shared_experts.w2");
    L.shared_w3 = load_fp8(mtl, repo, p + "ffn.shared_experts.w3");

    const uint32_t E = L.n_routed_experts;
    const size_t w13_e_bytes = size_t(2304) * 2560;
    const size_t s13_e_bytes = size_t(2304) * 160;
    const size_t w2_e_bytes  = size_t(5120) * 1152;
    const size_t s2_e_bytes  = size_t(5120) * 72;

    @autoreleasepool {
    id<MTLBuffer> stg_w1 = mtl.alloc_staging(E * w13_e_bytes);
    id<MTLBuffer> stg_s1 = mtl.alloc_staging(E * s13_e_bytes);
    id<MTLBuffer> stg_w3 = mtl.alloc_staging(E * w13_e_bytes);
    id<MTLBuffer> stg_s3 = mtl.alloc_staging(E * s13_e_bytes);
    id<MTLBuffer> stg_w2 = mtl.alloc_staging(E * w2_e_bytes);
    id<MTLBuffer> stg_s2 = mtl.alloc_staging(E * s2_e_bytes);

    uint8_t* pw1 = (uint8_t*)[stg_w1 contents];
    uint8_t* ps1 = (uint8_t*)[stg_s1 contents];
    uint8_t* pw3 = (uint8_t*)[stg_w3 contents];
    uint8_t* ps3 = (uint8_t*)[stg_s3 contents];
    uint8_t* pw2 = (uint8_t*)[stg_w2 contents];
    uint8_t* ps2 = (uint8_t*)[stg_s2 contents];

    constexpr int NTH = 16;
    std::vector<std::thread> threads;
    for (int t = 0; t < NTH; ++t) {
        threads.emplace_back([&, t]() {
            std::unordered_map<std::string, int> fds;
            auto read_fast = [&](const std::string& tname, uint8_t* dst, size_t expected) {
                const auto& ti = repo.tensors.at(tname);
                int fd;
                auto it = fds.find(ti.file);
                if (it == fds.end()) {
                    std::string fp = repo.model_dir + "/" + ti.file;
                    fd = ::open(fp.c_str(), O_RDONLY);
                    ::fcntl(fd, F_NOCACHE, 1);
                    fds[ti.file] = fd;
                } else {
                    fd = it->second;
                }
                ssize_t r = ::pread(fd, dst, expected, (off_t)ti.data_offset);
                if (r != (ssize_t)expected) {
                    std::fprintf(stderr, "Short pread on %s\n", tname.c_str());
                    std::abort();
                }
            };
            for (uint32_t e = t; e < E; e += NTH) {
                std::string ep = p + "ffn.experts." + std::to_string(e) + ".";
                read_fast(ep + "w1.weight", pw1 + e * w13_e_bytes, w13_e_bytes);
                read_fast(ep + "w1.scale",  ps1 + e * s13_e_bytes, s13_e_bytes);
                read_fast(ep + "w3.weight", pw3 + e * w13_e_bytes, w13_e_bytes);
                read_fast(ep + "w3.scale",  ps3 + e * s13_e_bytes, s13_e_bytes);
                read_fast(ep + "w2.weight", pw2 + e * w2_e_bytes,  w2_e_bytes);
                read_fast(ep + "w2.scale",  ps2 + e * s2_e_bytes,  s2_e_bytes);
            }
            for (auto& kv : fds) ::close(kv.second);
        });
    }
    for (auto& th : threads) th.join();

    L.exp_w1 = mtl.alloc_private_ro(E * w13_e_bytes);
    L.exp_s1 = mtl.alloc_private_ro(E * s13_e_bytes);
    L.exp_w3 = mtl.alloc_private_ro(E * w13_e_bytes);
    L.exp_s3 = mtl.alloc_private_ro(E * s13_e_bytes);
    L.exp_w2 = mtl.alloc_private_ro(E * w2_e_bytes);
    L.exp_s2 = mtl.alloc_private_ro(E * s2_e_bytes);
    id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:stg_w1 sourceOffset:0 toBuffer:L.exp_w1 destinationOffset:0 size:E * w13_e_bytes];
    [bl copyFromBuffer:stg_s1 sourceOffset:0 toBuffer:L.exp_s1 destinationOffset:0 size:E * s13_e_bytes];
    [bl copyFromBuffer:stg_w3 sourceOffset:0 toBuffer:L.exp_w3 destinationOffset:0 size:E * w13_e_bytes];
    [bl copyFromBuffer:stg_s3 sourceOffset:0 toBuffer:L.exp_s3 destinationOffset:0 size:E * s13_e_bytes];
    [bl copyFromBuffer:stg_w2 sourceOffset:0 toBuffer:L.exp_w2 destinationOffset:0 size:E * w2_e_bytes];
    [bl copyFromBuffer:stg_s2 sourceOffset:0 toBuffer:L.exp_s2 destinationOffset:0 size:E * s2_e_bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    }
}

bool DS41Engine::init(const EngineConfig& config) {
    cfg = config;
    auto t0 = std::chrono::steady_clock::now();
    if (!mtl.init(cfg.shader_path.c_str())) return false;
    if (!repo.load_index(cfg.model_dir)) {
        std::fprintf(stderr, "Failed to load safetensors index from %s\n", cfg.model_dir.c_str());
        return false;
    }
    if (!engram.init(cfg.engram_bin, repo)) {
        std::fprintf(stderr, "Failed to init Engram hasher\n");
        return false;
    }

    mtl.prewarm_all_psos();

    freqs_swa  = build_rope_table(mtl, 64, cfg.max_seq_len, 0,     10000.0,  16.0, 32.0, 1.0);
    freqs_comp = build_rope_table(mtl, 64, cfg.max_seq_len, 65536, 160000.0, 16.0, 32.0, 1.0);

    embed_w = load_buf(mtl, repo, "embed.weight");
    norm_w  = load_buf(mtl, repo, "norm.weight");
    if (cfg.load_lm_head) head_w = load_buf(mtl, repo, "head.weight");

    layers.resize(cfg.num_layers);
    kv_caches.resize(cfg.num_layers);
    for (int i = 0; i < cfg.num_layers; ++i) {
        auto& L = layers[i];
        L.layer_id = i;
        L.compress_ratio = (i < 2) ? 0 : (i < 20 ? 2 : 1);
        L.is_kv_source = is_in(i, {2, 8, 14, 20});
        L.is_index_source = is_in(i, {2, 8, 14, 20, 24, 28, 32, 36});
        L.engram_slot = (i == 1) ? 0 : ((i == 14) ? 1 : -1);
        L.n_routed_experts = 384;
        L.topk_experts = 6;

        std::string p = "layers." + std::to_string(i) + ".";
        load_layer_common(mtl, repo, p, L);
        if (L.is_kv_source) {
            L.comp_wkv  = load_buf(mtl, repo, p + "attn.compressor.wkv.weight");
            L.comp_norm = load_buf(mtl, repo, p + "attn.compressor.norm.weight");
            if (L.compress_ratio > 1) L.comp_wgate = load_buf(mtl, repo, p + "attn.compressor.wgate.weight");
            L.idx_wk     = load_buf(mtl, repo, p + "attn.indexer.wk.weight");
            L.idx_k_norm = load_buf(mtl, repo, p + "attn.indexer.k_norm.weight");
        }
        if (L.is_index_source) {
            L.idx_wq_b         = load_fp8(mtl, repo, p + "attn.indexer.wq_b");
            L.idx_weights_proj = load_buf(mtl, repo, p + "attn.indexer.weights_proj.weight");
        }
        if (L.engram_slot >= 0) {
            L.eng_wkv      = load_fp8(mtl, repo, p + "engram.wkv");
            L.eng_q_weight = load_buf(mtl, repo, p + "engram.q_weight");
            L.eng_k_weight = load_buf(mtl, repo, p + "engram.k_weight");
        }

        auto& C = kv_caches[i];
        C.win_kv = mtl.alloc_shared(128ULL * 512ULL * 2ULL);
        if (L.is_kv_source) {
            uint32_t max_comp = cfg.max_seq_len / L.compress_ratio;
            C.comp_kv = mtl.alloc_private_rw(size_t(max_comp) * 512ULL * 2ULL);
            C.idx_k   = mtl.alloc_private_rw(size_t(max_comp) * 128ULL * 2ULL);
            if (L.compress_ratio > 1) {
                C.comp_kv_st = mtl.alloc_shared(512ULL * 4ULL);
                C.comp_sc_st = mtl.alloc_shared(512ULL * 4ULL);
            }
        }
        if ((i + 1) % 8 == 0 || i + 1 == cfg.num_layers) {
            double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("Loaded %d/%d layers (%.1fs)\n", i + 1, cfg.num_layers, s);
            std::fflush(stdout);
        }
    }

    // Load 3 DSpark MTP layers if requested & full 40 layers loaded
    if (cfg.load_mtp && (cfg.num_layers == 40 || cfg.num_layers == 0) && repo.tensors.count("mtp.0.main_proj.weight")) {
        mtp_main_proj    = load_fp8(mtl, repo, "mtp.0.main_proj");
        mtp_main_norm    = load_buf(mtl, repo, "mtp.0.main_norm.weight");
        mtp_out_norm     = load_buf(mtl, repo, "mtp.2.norm.weight");
        mtp_markov_embed = load_buf(mtl, repo, "mtp.2.markov_head.embed.weight");
        mtp_markov_head  = load_buf(mtl, repo, "mtp.2.markov_head.head.weight");
        mtp_conf_proj    = load_buf(mtl, repo, "mtp.2.confidence_head.proj.weight");
        mtp_layers.resize(3);
        mtp_kv_caches.resize(3);
        for (int s = 0; s < 3; ++s) {
            auto& ML = mtp_layers[s];
            ML.layer_id = 40 + s;
            ML.compress_ratio = 0;
            ML.n_routed_experts = 128;
            ML.topk_experts = 3;
            load_layer_common(mtl, repo, "mtp." + std::to_string(s) + ".", ML);
            mtp_kv_caches[s].win_kv = mtl.alloc_shared(128ULL * 512ULL * 2ULL);
        }
        has_mtp = true;
        // Build zero-quantization packed All-ASCII+Special draft head & Markov head on GPU (~3ms!)
        if (head_w && mtp_markov_head && !cfg.shortlist_ids.empty()) {
            std::vector<int32_t> sids = cfg.shortlist_ids;
            in_shortlist.assign(129280, 0);
            for (int32_t id : sids) if (id >= 0 && id < 129280) in_shortlist[size_t(id)] = 1;
            while (sids.size() % 128u != 0u) sids.push_back(0);
            shortlist_size = (uint32_t)sids.size();
            @autoreleasepool {
                id<MTLBuffer> stg = mtl.alloc_staging(size_t(shortlist_size) * 4u);
                std::memcpy([stg contents], sids.data(), size_t(shortlist_size) * 4u);
                b_short_map = mtl.upload_private_ro(stg, size_t(shortlist_size) * 4u);
            }
            head_w_short          = mtl.alloc_private_ro(size_t(shortlist_size) * 5120ULL * 2ULL);
            mtp_markov_head_short = mtl.alloc_private_ro(size_t(shortlist_size) * 256ULL * 2ULL);
            id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            mtl.set_pso(enc, PSO_gather_bf16_rows);
            GatherParams GP1{shortlist_size, 5120};
            mtl.set_buf(enc, head_w, 0, 0); mtl.set_buf(enc, b_short_map, 0, 1);
            mtl.set_buf(enc, head_w_short, 0, 2); mtl.set_bytes(enc, &GP1, sizeof(GP1), 3);
            mtl.disp_th(enc, MTLSizeMake(5120 / 4, shortlist_size, 1), MTLSizeMake(256, 1, 1));
            GatherParams GP2{shortlist_size, 256};
            mtl.set_buf(enc, mtp_markov_head, 0, 0); mtl.set_buf(enc, b_short_map, 0, 1);
            mtl.set_buf(enc, mtp_markov_head_short, 0, 2); mtl.set_bytes(enc, &GP2, sizeof(GP2), 3);
            mtl.disp_th(enc, MTLSizeMake(256 / 4, shortlist_size, 1), MTLSizeMake(64, 1, 1));
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            std::printf("Built zero-quantization BF16 draft shortlist: %u / 129280 rows (%.0f MB)\n",
                        shortlist_size, double(shortlist_size) * 5376.0 * 2.0 / (1024.0 * 1024.0));
        }
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("Loaded 3 DSpark MTP draft layers (total %.1fs)\n", s);
        std::fflush(stdout);
    }

    uint32_t MC = cfg.max_chunk;
    b_tok_ids       = mtl.alloc_shared(size_t(MC) * 4);
    b_h             = mtl.alloc_private_rw(size_t(MC) * 4 * 5120 * 2);
    b_h_tmp         = mtl.alloc_private_rw(size_t(MC) * 4 * 5120 * 2);
    b_pre           = mtl.alloc_private_rw(size_t(MC) * 4 * 4);
    b_pre_next      = mtl.alloc_private_rw(size_t(MC) * 4 * 4);
    b_post          = mtl.alloc_private_rw(size_t(MC) * 4 * 4);
    b_comb          = mtl.alloc_private_rw(size_t(MC) * 16 * 4);
    b_inv_rms       = mtl.alloc_private_rw(size_t(MC) * 4);
    b_hc_mixes      = mtl.alloc_private_rw(size_t(MC) * 24 * 4);
    b_x             = mtl.alloc_private_rw(size_t(MC) * 5120 * 2);
    b_qr            = mtl.alloc_private_rw(size_t(MC) * 1280 * 2);
    b_qr_norm       = mtl.alloc_private_rw(size_t(MC) * 1280 * 2);
    b_q             = mtl.alloc_private_rw(size_t(MC) * 64 * 512 * 2);
    b_attn_o        = mtl.alloc_private_rw(size_t(MC) * 64 * 512 * 2);
    b_kv            = mtl.alloc_private_rw(size_t(MC) * 512 * 2);
    b_kv_norm       = mtl.alloc_private_rw(size_t(MC) * 512 * 2);
    b_win_concat    = mtl.alloc_private_rw(size_t(MC + 128u) * 512 * 2);
    b_wo_a          = mtl.alloc_private_rw(size_t(MC) * 8192 * 2);
    b_sub_out       = mtl.alloc_private_rw(size_t(MC) * 5120 * 2);
    b_comp_kv_raw   = mtl.alloc_private_rw(size_t(MC) * 512 * 4);
    b_comp_gate_raw = mtl.alloc_private_rw(size_t(MC) * 512 * 4);
    b_latent        = mtl.alloc_private_rw(size_t(MC) * 512 * 2);
    b_idx_q         = mtl.alloc_private_rw(size_t(MC) * 32 * 128 * 2);
    b_idx_w         = mtl.alloc_private_rw(size_t(MC) * 32 * 2);
    b_idx_scores    = mtl.alloc_private_rw(size_t(MC) * cfg.max_seq_len * 4);
    b_idx_topk      = mtl.alloc_private_rw(size_t(MC) * 512 * 4);
    b_idx_hist      = mtl.alloc_private_rw(12ULL * (2052ULL + 32ULL * 2048ULL) * 4ULL);
    b_tree_win_kv   = mtl.alloc_private_rw(40ULL * 2ULL * 512ULL * 2ULL);
    b_tree_comp_kv  = mtl.alloc_private_rw(4ULL * 2ULL * 512ULL * 2ULL);
    b_tree_idx_k    = mtl.alloc_private_rw(4ULL * 2ULL * 128ULL * 2ULL);
    b_tree_tmp_idx  = mtl.alloc_private_rw(4ULL * 128ULL * 2ULL);
    b_eng_in[0]     = mtl.alloc_shared(size_t(MC) * 6144 * 2);
    b_eng_in[1]     = mtl.alloc_shared(size_t(MC) * 6144 * 2);
    b_eng_next[0]   = mtl.alloc_shared(size_t(MC) * 6144 * 2);
    b_eng_next[1]   = mtl.alloc_shared(size_t(MC) * 6144 * 2);
    b_eng_kv        = mtl.alloc_private_rw(size_t(MC) * 25600 * 2);
    b_gate_scores   = mtl.alloc_private_rw(size_t(MC) * 384 * 4);
    b_pair_tok      = mtl.alloc_private_rw(size_t(MC) * 6 * 4);
    b_pair_exp      = mtl.alloc_private_rw(size_t(MC) * 6 * 4);
    b_pair_w        = mtl.alloc_private_rw(size_t(MC) * 6 * 4);
    b_moe_mid       = mtl.alloc_private_rw(size_t(MC) * 6 * 2304 * 2);
    b_moe_sorted_tok = mtl.alloc_private_rw(size_t(MC) * 6 * 4);
    b_moe_sorted_w   = mtl.alloc_private_rw(size_t(MC) * 6 * 4);
    b_moe_pair_to_s  = mtl.alloc_private_rw(size_t(MC) * 6 * 4);
    b_moe_tiles      = mtl.alloc_private_rw((size_t(MC) * 6 / 16 + 512) * 16);
    b_moe_tiles32    = mtl.alloc_private_rw((size_t(MC) * 6 / 32 + 512) * 16);
    b_moe_ind_w13    = mtl.alloc_private_rw(32);
    b_moe_ind_w2     = mtl.alloc_private_rw(64);
    b_moe_sorted_out = mtl.alloc_private_rw(size_t(MC) * 6 * 5120 * 2);
    b_moe_dedup      = mtl.alloc_private_rw(32768);
    for (int r = 0; r < 3; ++r) { b_r2_snap_kv[r] = mtl.alloc_shared(12ULL * 512 * 4); b_r2_snap_gt[r] = mtl.alloc_shared(12ULL * 512 * 4); }
    b_sh_mid        = mtl.alloc_private_rw(size_t(MC) * 2304 * 2);
    b_sh_out        = mtl.alloc_private_rw(size_t(MC) * 5120 * 2);
    b_main_hidden   = mtl.alloc_private_rw(size_t(MC) * 15360 * 2);
    b_mtp_main_x    = mtl.alloc_private_rw(size_t(MC) * 5120 * 2);
    b_logits        = mtl.alloc_shared(12ULL * 129280ULL * 4);
    b_logits_mtp    = mtl.alloc_private_rw(11ULL * 129280ULL * 4);
    b_markov_bias   = mtl.alloc_private_rw(129280ULL * 4);
    b_argmax        = mtl.alloc_shared(256);
    b_tg_vals       = mtl.alloc_private_rw(12ULL * 32768ULL * 4);
    b_tg_idxs       = mtl.alloc_private_rw(12ULL * 32768ULL * 4);
    b_conf          = mtl.alloc_shared(128);
    b_img_mask      = mtl.alloc_shared(size_t(MC));
    b_dummy         = mtl.alloc_private_rw(256);
    if (cfg.load_vision) vision.init(mtl, repo);
    eng_event[0]    = [mtl.device newSharedEvent];
    eng_event[1]    = [mtl.device newSharedEvent];
    eng_event_val[0] = 0; eng_event_val[1] = 0;
    eng_next_ev[0]  = [mtl.device newSharedEvent];
    eng_next_ev[1]  = [mtl.device newSharedEvent];
    eng_next_val[0] = 0; eng_next_val[1] = 0;

    reset_kv();
    mtl.commit_residency();
    return true;
}

void DS41Engine::wait_engram_prefetch() {
    if (eng_prefetch_grp) {
        dispatch_group_wait(eng_prefetch_grp, DISPATCH_TIME_FOREVER);
        eng_prefetch_grp = nullptr;
    }
    eng_prefetch_M = 0;
    eng_prefetch_start = UINT32_MAX;
}

void DS41Engine::prepare_prompt_engram(const int32_t* token_ids, uint32_t count, uint32_t start_pos) {
    wait_engram_prefetch();
    if (count > 0) engram.update_tokens(token_ids, count, start_pos);
}

void DS41Engine::reset_kv() {
    wait_engram_prefetch();
    mtp_main_x_ready = false;
    engram.reset();
    live_tokens.clear();
    for (auto& c : kv_caches) {
        std::memset([c.win_kv contents], 0, [c.win_kv length]);
        if (c.comp_kv_st) std::memset([c.comp_kv_st contents], 0, [c.comp_kv_st length]);
        if (c.comp_sc_st) {
            float* p = (float*)[c.comp_sc_st contents];
            for (int j = 0; j < 512; ++j) p[j] = -1e30f;
        }
    }
    for (auto& c : mtp_kv_caches) {
        std::memset([c.win_kv contents], 0, [c.win_kv length]);
    }
}

inline void membar(const MetalCtx& mtl, __unsafe_unretained id<MTLComputeCommandEncoder> enc) {
    mtl.barrier(enc);
}

static void encode_fp8_linear(MetalCtx& mtl, id<MTLComputeCommandEncoder> enc,
                              id<MTLBuffer> X, const FP8Weight& W, id<MTLBuffer> Y, uint32_t M, size_t x_off = 0) {
    GemmParams P{M, W.N, W.K};
    if (M >= 1 && M <= 7) {
        static const PsoId kv4[8] = {PSO_COUNT, PSO_fp8_gemv_v4_m1, PSO_fp8_gemv_v4_m2, PSO_fp8_gemv_v4_m3, PSO_fp8_gemv_v4_m4,
                                     PSO_fp8_gemv_v4_m5, PSO_fp8_gemv_v4_m6, PSO_fp8_gemv_v4_m7};
        mtl.set_pso(enc, kv4[M]);
        mtl.set_buf(enc, X, x_off, 0);
        mtl.set_buf(enc, W.w, 0, 1);
        mtl.set_buf(enc, W.s, 0, 2);
        mtl.set_buf(enc, Y, 0, 3);
        mtl.set_bytes(enc, &P, sizeof(P), 4);
        mtl.disp_tg(enc, MTLSizeMake((W.N + 3u) / 4u, 1, 1), MTLSizeMake(32, 1, 1));
    } else if (M >= 8 && M <= 12) {
        static const PsoId kv12[5] = {PSO_fp8_gemv_v10_m8, PSO_fp8_gemv_v12_m9, PSO_fp8_gemv_v12_m10, PSO_fp8_gemv_v12_m11, PSO_fp8_gemv_v12_m12};
        mtl.set_pso(enc, kv12[M - 8]);
        mtl.set_buf(enc, X, x_off, 0);
        mtl.set_buf(enc, W.w, 0, 1);
        mtl.set_buf(enc, W.s, 0, 2);
        mtl.set_buf(enc, Y, 0, 3);
        mtl.set_bytes(enc, &P, sizeof(P), 4);
        mtl.disp_tg(enc, MTLSizeMake((W.N + 1u) / 2u, 1, 1), MTLSizeMake(32, 1, 1));
    } else {
        mtl.set_pso(enc, PSO_fp8_gemm_prefill_mpp_v13_64x64);
        mtl.set_buf(enc, X, x_off, 0);
        mtl.set_buf(enc, W.w, 0, 1);
        mtl.set_buf(enc, W.s, 0, 2);
        mtl.set_buf(enc, Y, 0, 3);
        mtl.set_bytes(enc, &P, sizeof(P), 4);
        mtl.disp_tg(enc, MTLSizeMake((W.N + 63u) / 64u, (M + 63u) / 64u, 1), MTLSizeMake(128, 1, 1));
    }
}

static void encode_wo_a(MetalCtx& mtl, id<MTLComputeCommandEncoder> enc,
                        id<MTLBuffer> O, const FP8Weight& W, id<MTLBuffer> Y, uint32_t M) {
    GroupParams GP{M, 8, 1024, 4096};
    if (M >= 1 && M <= 7) {
        static const PsoId kn[8] = {PSO_COUNT, PSO_wo_a_fp8_v4_m1, PSO_wo_a_fp8_v4_m2, PSO_wo_a_fp8_v4_m3, PSO_wo_a_fp8_v4_m4,
                                    PSO_wo_a_fp8_v4_m5, PSO_wo_a_fp8_v4_m6, PSO_wo_a_fp8_v4_m7};
        mtl.set_pso(enc, kn[M]);
        mtl.set_buf(enc, O, 0, 0); mtl.set_buf(enc, W.w, 0, 1);
        mtl.set_buf(enc, W.s, 0, 2); mtl.set_buf(enc, Y, 0, 3);
        mtl.set_bytes(enc, &GP, sizeof(GP), 4);
        mtl.disp_tg(enc, MTLSizeMake(1024 / 4, 8, 1), MTLSizeMake(32, 1, 1));
    } else if (M >= 8 && M <= 12) {
        static const PsoId kn12[5] = {PSO_wo_a_fp8_v12_m8, PSO_wo_a_fp8_v12_m9, PSO_wo_a_fp8_v12_m10, PSO_wo_a_fp8_v12_m11, PSO_wo_a_fp8_v12_m12};
        mtl.set_pso(enc, kn12[M - 8]);
        mtl.set_buf(enc, O, 0, 0); mtl.set_buf(enc, W.w, 0, 1);
        mtl.set_buf(enc, W.s, 0, 2); mtl.set_buf(enc, Y, 0, 3);
        mtl.set_bytes(enc, &GP, sizeof(GP), 4);
        mtl.disp_tg(enc, MTLSizeMake(1024 / 2, 8, 1), MTLSizeMake(32, 1, 1));
    } else if (M >= 16) {
        mtl.set_pso(enc, PSO_wo_a_fp8_prefill_mpp_v13);
        mtl.set_buf(enc, O, 0, 0); mtl.set_buf(enc, W.w, 0, 1);
        mtl.set_buf(enc, W.s, 0, 2); mtl.set_buf(enc, Y, 0, 3);
        mtl.set_bytes(enc, &GP, sizeof(GP), 4);
        mtl.disp_tg(enc, MTLSizeMake((1024 + 63) / 64, (M + 63) / 64, 8), MTLSizeMake(128, 1, 1));
    } else if (false) {
        mtl.set_pso(enc, PSO_wo_a_fp8_prefill_mpp_v8);
        mtl.set_buf(enc, O, 0, 0); mtl.set_buf(enc, W.w, 0, 1);
        mtl.set_buf(enc, W.s, 0, 2); mtl.set_buf(enc, Y, 0, 3);
        mtl.set_bytes(enc, &GP, sizeof(GP), 4);
        mtl.disp_tg(enc, MTLSizeMake((1024 + 63) / 64, (M + 63) / 64, 8), MTLSizeMake(128, 1, 1));
    } else {
        mtl.set_pso(enc, PSO_wo_a_fp8_general);
        mtl.set_buf(enc, O, 0, 0); mtl.set_buf(enc, W.w, 0, 1);
        mtl.set_buf(enc, W.s, 0, 2); mtl.set_buf(enc, Y, 0, 3);
        mtl.set_bytes(enc, &GP, sizeof(GP), 4);
        mtl.disp_tg(enc, MTLSizeMake(1024 / 8, 8, M), MTLSizeMake(128, 1, 1));
    }
}

static void encode_shared_w13(MetalCtx& mtl, id<MTLComputeCommandEncoder> enc,
                              id<MTLBuffer> X, const LayerWeights& L, id<MTLBuffer> Out, id<MTLBuffer> TempU, uint32_t M) {
    (void)TempU;
    MoeParams MP{M, 2304, 5120, 1, M, 10.0f};
    if (M == 1) {
        mtl.set_pso(enc, PSO_shared_w13_v2_m1);
        mtl.set_buf(enc, X, 0, 0);
        mtl.set_buf(enc, L.shared_w1.w, 0, 1); mtl.set_buf(enc, L.shared_w1.s, 0, 2);
        mtl.set_buf(enc, L.shared_w3.w, 0, 3); mtl.set_buf(enc, L.shared_w3.s, 0, 4);
        mtl.set_buf(enc, Out, 0, 5); mtl.set_bytes(enc, &MP, sizeof(MP), 6);
        mtl.disp_tg(enc, MTLSizeMake((2304 + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1));
    } else if (M >= 2 && M <= 7) {
        static const PsoId kn[8] = {PSO_COUNT, PSO_COUNT, PSO_shared_w13_v4_m2, PSO_shared_w13_v4_m3, PSO_shared_w13_v4_m4,
                                    PSO_shared_w13_v4_m5, PSO_shared_w13_v4_m6, PSO_shared_w13_v4_m7};
        mtl.set_pso(enc, kn[M]);
        mtl.set_buf(enc, X, 0, 0);
        mtl.set_buf(enc, L.shared_w1.w, 0, 1); mtl.set_buf(enc, L.shared_w1.s, 0, 2);
        mtl.set_buf(enc, L.shared_w3.w, 0, 3); mtl.set_buf(enc, L.shared_w3.s, 0, 4);
        mtl.set_buf(enc, Out, 0, 5); mtl.set_bytes(enc, &MP, sizeof(MP), 6);
        mtl.disp_tg(enc, MTLSizeMake((2304 + 1) / 2, 1, 1), MTLSizeMake(32, 1, 1));
    } else if (M >= 8 && M <= 12) {
        static const PsoId kn12[5] = {PSO_shared_w13_v12_m8, PSO_shared_w13_v12_m9, PSO_shared_w13_v12_m10, PSO_shared_w13_v12_m11, PSO_shared_w13_v12_m12};
        mtl.set_pso(enc, kn12[M - 8]);
        mtl.set_buf(enc, X, 0, 0);
        mtl.set_buf(enc, L.shared_w1.w, 0, 1); mtl.set_buf(enc, L.shared_w1.s, 0, 2);
        mtl.set_buf(enc, L.shared_w3.w, 0, 3); mtl.set_buf(enc, L.shared_w3.s, 0, 4);
        mtl.set_buf(enc, Out, 0, 5); mtl.set_bytes(enc, &MP, sizeof(MP), 6);
        mtl.disp_tg(enc, MTLSizeMake(2304, 1, 1), MTLSizeMake(32, 1, 1));
    } else if (M >= 16) {
        mtl.set_pso(enc, PSO_shared_w13_swiglu_prefill_mpp_v13);
        mtl.set_buf(enc, X, 0, 0);
        mtl.set_buf(enc, L.shared_w1.w, 0, 1); mtl.set_buf(enc, L.shared_w1.s, 0, 2);
        mtl.set_buf(enc, L.shared_w3.w, 0, 3); mtl.set_buf(enc, L.shared_w3.s, 0, 4);
        mtl.set_buf(enc, Out, 0, 5); mtl.set_bytes(enc, &MP, sizeof(MP), 6);
        mtl.disp_tg(enc, MTLSizeMake((2304 + 31) / 32, (M + 63) / 64, 1), MTLSizeMake(128, 1, 1));
    } else if (false) {
        mtl.set_pso(enc, PSO_shared_w13_swiglu_prefill_mpp_v8);
        mtl.set_buf(enc, X, 0, 0);
        mtl.set_buf(enc, L.shared_w1.w, 0, 1); mtl.set_buf(enc, L.shared_w1.s, 0, 2);
        mtl.set_buf(enc, L.shared_w3.w, 0, 3); mtl.set_buf(enc, L.shared_w3.s, 0, 4);
        mtl.set_buf(enc, Out, 0, 5); mtl.set_bytes(enc, &MP, sizeof(MP), 6);
        mtl.disp_tg(enc, MTLSizeMake((2304 + 31) / 32, (M + 63) / 64, 1), MTLSizeMake(128, 1, 1));
    } else {
        mtl.set_pso(enc, PSO_shared_fp8_w13_swiglu);
        mtl.set_buf(enc, X, 0, 0);
        mtl.set_buf(enc, L.shared_w1.w, 0, 1); mtl.set_buf(enc, L.shared_w1.s, 0, 2);
        mtl.set_buf(enc, L.shared_w3.w, 0, 3); mtl.set_buf(enc, L.shared_w3.s, 0, 4);
        mtl.set_buf(enc, Out, 0, 5); mtl.set_bytes(enc, &MP, sizeof(MP), 6);
        mtl.disp_tg(enc, MTLSizeMake((2304 + 7) / 8, M, 1), MTLSizeMake(128, 1, 1));
    }
}

static void encode_hc_rms(MetalCtx& mtl, id<MTLComputeCommandEncoder> enc,
                          id<MTLBuffer> cur_h, id<MTLBuffer> b_inv_rms, uint32_t M) {
    HcParams HP{M, 5120, 4, 20, 1e-20f, 1e-6f};
    mtl.set_pso(enc, PSO_hc_rms_only);
    mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, b_inv_rms, 0, 1);
    mtl.set_bytes(enc, &HP, sizeof(HP), 2);
    mtl.disp_tg(enc, MTLSizeMake(M, 1, 1), MTLSizeMake(256, 1, 1));
}

static void encode_hc_dots(MetalCtx& mtl, id<MTLComputeCommandEncoder> enc,
                           id<MTLBuffer> cur_h, id<MTLBuffer> hc_fn,
                           id<MTLBuffer> b_inv_rms, id<MTLBuffer> b_hc_mixes, uint32_t M) {
    HcParams HP{M, 5120, 4, 20, 1e-20f, 1e-6f};
    if (M >= 16) {
        mtl.set_pso(enc, PSO_hc_mixes_dots_prefill);
        mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, hc_fn, 0, 1);
        mtl.set_buf(enc, b_inv_rms, 0, 2); mtl.set_buf(enc, b_hc_mixes, 0, 3);
        mtl.set_bytes(enc, &HP, sizeof(HP), 4);
        mtl.disp_tg(enc, MTLSizeMake(1, (M + 63) / 64, 1), MTLSizeMake(256, 1, 1));
    } else {
        mtl.set_pso(enc, PSO_hc_mixes_dots_parallel);
        mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, hc_fn, 0, 1);
        mtl.set_buf(enc, b_inv_rms, 0, 2); mtl.set_buf(enc, b_hc_mixes, 0, 3);
        mtl.set_bytes(enc, &HP, sizeof(HP), 4);
        mtl.disp_tg(enc, MTLSizeMake(24, M, 1), MTLSizeMake(256, 1, 1));
    }
}

static void encode_hc_sinkhorn(MetalCtx& mtl, id<MTLComputeCommandEncoder> enc,
                               id<MTLBuffer> b_hc_mixes, id<MTLBuffer> hc_scale, id<MTLBuffer> hc_base,
                               id<MTLBuffer> out_pre, id<MTLBuffer> out_post, id<MTLBuffer> out_comb, uint32_t M) {
    HcParams HP{M, 5120, 4, 20, 1e-20f, 1e-6f};
    mtl.set_pso(enc, PSO_hc_sinkhorn_finish);
    mtl.set_buf(enc, b_hc_mixes, 0, 0); mtl.set_buf(enc, hc_scale, 0, 1);
    mtl.set_buf(enc, hc_base, 0, 2); mtl.set_buf(enc, out_pre, 0, 3);
    mtl.set_buf(enc, out_post, 0, 4); mtl.set_buf(enc, out_comb, 0, 5);
    mtl.set_bytes(enc, &HP, sizeof(HP), 6);
    mtl.disp_th(enc, MTLSizeMake(M, 1, 1), MTLSizeMake(1, 1, 1));
}

static void encode_bf16_linear(MetalCtx& mtl, id<MTLComputeCommandEncoder> enc,
                               id<MTLBuffer> X, id<MTLBuffer> W, id<MTLBuffer> Y,
                               uint32_t M, uint32_t N, uint32_t K, bool to_f32, size_t x_off = 0) {
    GemmParams P{M, N, K};
    if (M >= 16) {
        mtl.set_pso(enc, to_f32 ? PSO_bf16_gemm_prefill_mpp_to_f32 : PSO_bf16_gemm_prefill_mpp_to_bf16);
        mtl.set_buf(enc, X, x_off, 0); mtl.set_buf(enc, W, 0, 1);
        mtl.set_buf(enc, Y, 0, 2); mtl.set_bytes(enc, &P, sizeof(P), 3);
        mtl.disp_tg(enc, MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1), MTLSizeMake(128, 1, 1));
    } else {
        mtl.set_pso(enc, to_f32 ? PSO_bf16_gemv_to_f32 : PSO_bf16_gemv_to_bf16);
        mtl.set_buf(enc, X, x_off, 0); mtl.set_buf(enc, W, 0, 1);
        mtl.set_buf(enc, Y, 0, 2); mtl.set_bytes(enc, &P, sizeof(P), 3);
        mtl.disp_tg(enc, MTLSizeMake((N + 3) / 4, M, 1), MTLSizeMake(128, 1, 1));
    }
}

static void encode_moe_ffn_concurrent(DS41Engine& eng, id<MTLComputeCommandEncoder> enc, const LayerWeights& L,
                                      id<MTLBuffer> cur_h, id<MTLBuffer> nxt_pre, id<MTLBuffer> b_post, id<MTLBuffer> b_comb,
                                      id<MTLBuffer> b_x, id<MTLBuffer> b_sub_out, uint32_t M, bool with_hc, bool defer_reduce = false,
                                      bool has_img = false) {
    auto& mtl = eng.mtl;
    auto b_gate_scores = eng.b_gate_scores;
    auto b_pair_tok = eng.b_pair_tok, b_pair_exp = eng.b_pair_exp, b_pair_w = eng.b_pair_w;
    auto b_sh_mid = eng.b_sh_mid, b_sh_out = eng.b_sh_out, b_moe_mid = eng.b_moe_mid;
    MoeGateParams MGP{M, L.n_routed_experts, 5120, L.topk_experts, 1.5f};

    // WAVE A (CONCURRENT): hc_ffn_dots + moe_gate_scores + shared_w13!
    if (with_hc) encode_hc_dots(mtl, enc, cur_h, L.hc_ffn_fn, eng.b_inv_rms, eng.b_hc_mixes, M);
    if (M >= 16) {
        GemmParams GP{M, L.n_routed_experts, 5120};
        mtl.set_pso(enc, PSO_bf16_gemm_prefill_mpp_moe_gate);
        mtl.set_buf(enc, b_x, 0, 0); mtl.set_buf(enc, L.gate_w, 0, 1);
        mtl.set_buf(enc, b_gate_scores, 0, 2); mtl.set_bytes(enc, &GP, sizeof(GP), 3);
        mtl.disp_tg(enc, MTLSizeMake((L.n_routed_experts + 63u) / 64u, (M + 63u) / 64u, 1), MTLSizeMake(128, 1, 1));
    } else {
        mtl.set_pso(enc, PSO_moe_gate_scores_parallel);
        mtl.set_buf(enc, b_x, 0, 0); mtl.set_buf(enc, L.gate_w, 0, 1);
        mtl.set_buf(enc, b_gate_scores, 0, 2); mtl.set_bytes(enc, &MGP, sizeof(MGP), 3);
        mtl.disp_tg(enc, MTLSizeMake((L.n_routed_experts + 3) / 4, M, 1), MTLSizeMake(128, 1, 1));
    }
    encode_shared_w13(mtl, enc, b_x, L, b_sh_mid, b_moe_mid, M);
    if (with_hc) membar(mtl, enc);

    uint32_t npairs = M * L.topk_experts;
    if (M >= 2 && M <= 12) {
        // WAVE B (CONCURRENT): hc_ffn_sinkhorn + MEGA-FUSED moe_gate_select_and_dedup + shared_w2!
        if (with_hc) encode_hc_sinkhorn(mtl, enc, eng.b_hc_mixes, L.hc_ffn_scale, L.hc_ffn_base, nxt_pre, b_post, b_comb, M);
        mtl.set_pso(enc, PSO_moe_gate_select_and_dedup);
        mtl.set_buf(enc, b_gate_scores, 0, 0); mtl.set_buf(enc, L.gate_bias, 0, 1);
        mtl.set_buf(enc, eng.b_moe_dedup, 0, 2);
        mtl.set_buf(enc, eng.b_moe_ind_w13, 0, 3); mtl.set_buf(enc, eng.b_moe_ind_w2, 0, 4);
        mtl.set_bytes(enc, &MGP, sizeof(MGP), 5);
        mtl.disp_tg(enc, MTLSizeMake(1, 1, 1), MTLSizeMake(M * 32u, 1, 1));
        encode_fp8_linear(mtl, enc, b_sh_mid, L.shared_w2, b_sh_out, M);
        if (with_hc) membar(mtl, enc);

        MoeParams MP13{M, 2304, 5120, L.topk_experts, npairs, 10.0f};
        mtl.set_pso(enc, PSO_mxfp4_moe_w13_dedup_v13);
        mtl.set_buf(enc, b_x, 0, 0);
        mtl.set_buf(enc, L.exp_w1, 0, 1); mtl.set_buf(enc, L.exp_s1, 0, 2);
        mtl.set_buf(enc, L.exp_w3, 0, 3); mtl.set_buf(enc, L.exp_s3, 0, 4);
        mtl.set_buf(enc, eng.b_moe_dedup, 0, 5); mtl.set_buf(enc, b_moe_mid, 0, 6);
        mtl.set_bytes(enc, &MP13, sizeof(MP13), 7);
        mtl.disp_ind(enc, eng.b_moe_ind_w13, 0, MTLSizeMake(128, 1, 1));
        if (with_hc) membar(mtl, enc);

        MoeParams MP2{M, 5120, 2304, L.topk_experts, npairs, 10.0f};
        mtl.set_pso(enc, PSO_mxfp4_moe_w2_dedup_v13);
        mtl.set_buf(enc, b_moe_mid, 0, 0);
        mtl.set_buf(enc, L.exp_w2, 0, 1); mtl.set_buf(enc, L.exp_s2, 0, 2);
        mtl.set_buf(enc, eng.b_moe_dedup, 0, 3); mtl.set_buf(enc, eng.b_moe_sorted_out, 0, 4);
        mtl.set_bytes(enc, &MP2, sizeof(MP2), 5);
        mtl.disp_ind(enc, eng.b_moe_ind_w2, 0, MTLSizeMake(128, 1, 1));
        if (!defer_reduce) {
            if (with_hc) membar(mtl, enc);
            mtl.set_pso(enc, PSO_moe_reduce_pairs_add_shared);
            mtl.set_buf(enc, eng.b_moe_sorted_out, 0, 0); mtl.set_buf(enc, b_sh_out, 0, 1);
            mtl.set_buf(enc, b_sub_out, 0, 2); mtl.set_bytes(enc, &MP2, sizeof(MP2), 3);
            mtl.disp_th(enc, MTLSizeMake(5120, M, 1), MTLSizeMake(256, 1, 1));
        }
    } else if (M >= 16) {
        if (with_hc) encode_hc_sinkhorn(mtl, enc, eng.b_hc_mixes, L.hc_ffn_scale, L.hc_ffn_base, nxt_pre, b_post, b_comb, M);
        if (has_img && L.gate_bias_vl != nil) {
            mtl.set_pso(enc, PSO_moe_gate_select_topk_vl);
            mtl.set_buf(enc, b_gate_scores, 0, 0); mtl.set_buf(enc, L.gate_bias, 0, 1);
            mtl.set_buf(enc, L.gate_bias_vl, 0, 2); mtl.set_buf(enc, eng.b_img_mask, 0, 3);
            mtl.set_buf(enc, b_pair_tok, 0, 4); mtl.set_buf(enc, b_pair_exp, 0, 5);
            mtl.set_buf(enc, b_pair_w, 0, 6); mtl.set_bytes(enc, &MGP, sizeof(MGP), 7);
        } else {
            mtl.set_pso(enc, PSO_moe_gate_select_topk);
            mtl.set_buf(enc, b_gate_scores, 0, 0); mtl.set_buf(enc, L.gate_bias, 0, 1);
            mtl.set_buf(enc, b_pair_tok, 0, 2); mtl.set_buf(enc, b_pair_exp, 0, 3);
            mtl.set_buf(enc, b_pair_w, 0, 4); mtl.set_bytes(enc, &MGP, sizeof(MGP), 5);
        }
        mtl.disp_tg(enc, MTLSizeMake(M, 1, 1), MTLSizeMake(32, 1, 1));
        encode_fp8_linear(mtl, enc, b_sh_mid, L.shared_w2, b_sh_out, M);
        if (with_hc) membar(mtl, enc);

        bool use_v13_moe = (M >= 256u);
        MoeParams BP{M, L.n_routed_experts, 5120, L.topk_experts, npairs, 10.0f};
        mtl.set_pso(enc, use_v13_moe ? PSO_moe_build_buckets_and_tiles_v13 : PSO_moe_build_buckets_and_tiles_v8);
        mtl.set_buf(enc, b_pair_tok, 0, 0); mtl.set_buf(enc, b_pair_exp, 0, 1);
        mtl.set_buf(enc, b_pair_w, 0, 2); mtl.set_buf(enc, eng.b_moe_sorted_tok, 0, 3);
        mtl.set_buf(enc, eng.b_moe_sorted_w, 0, 4); mtl.set_buf(enc, eng.b_moe_pair_to_s, 0, 5);
        mtl.set_buf(enc, eng.b_moe_tiles, 0, 6); mtl.set_buf(enc, eng.b_moe_tiles32, 0, 7);
        mtl.set_buf(enc, eng.b_moe_ind_w13, 0, 8); mtl.set_buf(enc, eng.b_moe_ind_w2, 0, 9);
        mtl.set_bytes(enc, &BP, sizeof(BP), 10);
        mtl.disp_tg(enc, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
        if (with_hc) membar(mtl, enc);

        MoeParams MP13{M, 2304, 5120, L.topk_experts, npairs, 10.0f};
        if (use_v13_moe) {
            // Concurrent BM=32 (full + 17..31) and BM=16 (1..16 remainders) -> disjoint rows, ZERO barrier between!
            mtl.set_pso(enc, PSO_mxfp4_grouped_w13_swiglu_mpp_32_v13);
            mtl.set_buf(enc, b_x, 0, 0);
            mtl.set_buf(enc, L.exp_w1, 0, 1); mtl.set_buf(enc, L.exp_s1, 0, 2);
            mtl.set_buf(enc, L.exp_w3, 0, 3); mtl.set_buf(enc, L.exp_s3, 0, 4);
            mtl.set_buf(enc, eng.b_moe_sorted_tok, 0, 5); mtl.set_buf(enc, eng.b_moe_sorted_w, 0, 6);
            mtl.set_buf(enc, eng.b_moe_tiles32, 0, 7); mtl.set_buf(enc, b_moe_mid, 0, 8);
            mtl.set_bytes(enc, &MP13, sizeof(MP13), 9);
            mtl.disp_ind(enc, eng.b_moe_ind_w13, 0, MTLSizeMake(128, 1, 1));

            mtl.set_pso(enc, PSO_mxfp4_grouped_w13_swiglu_mpp_16);
            mtl.set_buf(enc, eng.b_moe_tiles, 0, 7);
            mtl.disp_ind(enc, eng.b_moe_ind_w13, 12, MTLSizeMake(128, 1, 1));
        } else {
            mtl.set_pso(enc, PSO_mxfp4_grouped_w13_swiglu_mpp_16);
            mtl.set_buf(enc, b_x, 0, 0);
            mtl.set_buf(enc, L.exp_w1, 0, 1); mtl.set_buf(enc, L.exp_s1, 0, 2);
            mtl.set_buf(enc, L.exp_w3, 0, 3); mtl.set_buf(enc, L.exp_s3, 0, 4);
            mtl.set_buf(enc, eng.b_moe_sorted_tok, 0, 5); mtl.set_buf(enc, eng.b_moe_sorted_w, 0, 6);
            mtl.set_buf(enc, eng.b_moe_tiles, 0, 7); mtl.set_buf(enc, b_moe_mid, 0, 8);
            mtl.set_bytes(enc, &MP13, sizeof(MP13), 9);
            mtl.disp_ind(enc, eng.b_moe_ind_w13, 0, MTLSizeMake(128, 1, 1));
        }
        if (with_hc) membar(mtl, enc);

        MoeParams MP2{M, 5120, 2304, L.topk_experts, npairs, 10.0f};
        mtl.set_pso(enc, PSO_mxfp4_grouped_w2_mpp_32);
        mtl.set_buf(enc, b_moe_mid, 0, 0);
        mtl.set_buf(enc, L.exp_w2, 0, 1); mtl.set_buf(enc, L.exp_s2, 0, 2);
        mtl.set_buf(enc, eng.b_moe_tiles32, 0, 3); mtl.set_buf(enc, eng.b_moe_sorted_out, 0, 4);
        mtl.set_bytes(enc, &MP2, sizeof(MP2), 5);
        mtl.disp_ind(enc, eng.b_moe_ind_w2, 0, MTLSizeMake(128, 1, 1));
        if (with_hc) membar(mtl, enc);

        mtl.set_pso(enc, PSO_moe_unpermute_add_shared);
        mtl.set_buf(enc, eng.b_moe_sorted_out, 0, 0); mtl.set_buf(enc, eng.b_moe_pair_to_s, 0, 1);
        mtl.set_buf(enc, b_sh_out, 0, 2); mtl.set_buf(enc, b_sub_out, 0, 3);
        mtl.set_bytes(enc, &MP2, sizeof(MP2), 4);
        mtl.disp_th(enc, MTLSizeMake(5120, M, 1), MTLSizeMake(256, 1, 1));
    } else {
        // M == 1: overlap shared_w2 with moe_gate_select_topk + hc_ffn_sinkhorn!
        if (with_hc) encode_hc_sinkhorn(mtl, enc, eng.b_hc_mixes, L.hc_ffn_scale, L.hc_ffn_base, nxt_pre, b_post, b_comb, M);
        mtl.set_pso(enc, PSO_moe_gate_select_topk);
        mtl.set_buf(enc, b_gate_scores, 0, 0); mtl.set_buf(enc, L.gate_bias, 0, 1);
        mtl.set_buf(enc, b_pair_tok, 0, 2); mtl.set_buf(enc, b_pair_exp, 0, 3);
        mtl.set_buf(enc, b_pair_w, 0, 4); mtl.set_bytes(enc, &MGP, sizeof(MGP), 5);
        mtl.disp_tg(enc, MTLSizeMake(M, 1, 1), MTLSizeMake(32, 1, 1));
        encode_fp8_linear(mtl, enc, b_sh_mid, L.shared_w2, b_sh_out, M);
        if (with_hc) membar(mtl, enc);

        MoeParams MP{M, 2304, 5120, L.topk_experts, npairs, 10.0f};
        mtl.set_pso(enc, PSO_mxfp4_moe_w13_swiglu);
        mtl.set_buf(enc, b_x, 0, 0);
        mtl.set_buf(enc, L.exp_w1, 0, 1); mtl.set_buf(enc, L.exp_s1, 0, 2);
        mtl.set_buf(enc, L.exp_w3, 0, 3); mtl.set_buf(enc, L.exp_s3, 0, 4);
        mtl.set_buf(enc, b_pair_tok, 0, 5); mtl.set_buf(enc, b_pair_exp, 0, 6);
        mtl.set_buf(enc, b_pair_w, 0, 7); mtl.set_buf(enc, b_moe_mid, 0, 8);
        mtl.set_bytes(enc, &MP, sizeof(MP), 9);
        mtl.disp_tg(enc, MTLSizeMake((2304 + 7) / 8, npairs, 1), MTLSizeMake(128, 1, 1));
        if (with_hc) membar(mtl, enc);

        MoeParams MP2{M, 5120, 2304, L.topk_experts, npairs, 10.0f};
        mtl.set_pso(enc, PSO_mxfp4_moe_w2_reduce_add_shared);
        mtl.set_buf(enc, b_moe_mid, 0, 0);
        mtl.set_buf(enc, L.exp_w2, 0, 1); mtl.set_buf(enc, L.exp_s2, 0, 2);
        mtl.set_buf(enc, b_pair_exp, 0, 3); mtl.set_buf(enc, b_sh_out, 0, 4);
        mtl.set_buf(enc, b_sub_out, 0, 5); mtl.set_bytes(enc, &MP2, sizeof(MP2), 6);
        mtl.disp_tg(enc, MTLSizeMake((5120 + 7) / 8, M, 1), MTLSizeMake(128, 1, 1));
    }
}

int32_t DS41Engine::forward(const int32_t* token_ids, uint32_t M, uint32_t start_pos,
                            bool return_all_logits, bool seed_mtp_kv, double* gpu_ms_out, bool greedy_only, int ced_mode,
                            const std::vector<EncodedImageSpan>* image_spans,
                            uint32_t prefetch_start, uint32_t prefetch_M,
                            uint32_t trunk_len) {
    @autoreleasepool {
        auto t0 = std::chrono::steady_clock::now();
        const bool is_tree = (trunk_len >= 2u && trunk_len < M && (M - trunk_len) <= 2u && M <= 7u);
        const uint32_t eff_trunk = is_tree ? trunk_len : M;
        const uint32_t n_alt = is_tree ? (M - trunk_len) : 0u;
        const uint32_t tree_trunk = is_tree ? trunk_len : 0u;

        if (live_tokens.size() < start_pos + eff_trunk) live_tokens.resize(start_pos + eff_trunk, 0);
        std::memcpy(live_tokens.data() + start_pos, token_ids, eff_trunk * sizeof(int32_t));
        if (live_tokens.size() > start_pos + eff_trunk) live_tokens.resize(start_pos + eff_trunk);

        // V13: Staggered L1-first + Double-Buffered Next-Chunk Async Engram Pipeline!
        bool overlap_l1  = (cfg.num_layers > 1);
        bool overlap_l14 = (cfg.num_layers > 14);
        dispatch_group_t eng_grp = nullptr;
        uint64_t l1_ev = 0, l14_ev = 0;

        if (M >= 16u && (overlap_l1 || overlap_l14)) {
            bool prefetch_hit = (eng_prefetch_M == M && eng_prefetch_start == start_pos);
            if (prefetch_hit) {
                std::swap(b_eng_in[0], b_eng_next[0]);
                std::swap(b_eng_in[1], b_eng_next[1]);
                std::swap(eng_event[0], eng_next_ev[0]);
                std::swap(eng_event[1], eng_next_ev[1]);
                std::swap(eng_event_val[0], eng_next_val[0]);
                std::swap(eng_event_val[1], eng_next_val[1]);
                l1_ev  = eng_event_val[0];
                l14_ev = eng_event_val[1];
                eng_grp = eng_prefetch_grp; // waited at end of forward() (already signaled!)
                eng_prefetch_grp = nullptr;
                eng_prefetch_M = 0;
                eng_prefetch_start = UINT32_MAX;

                if (prefetch_M > 0u) {
                    eng_prefetch_grp = dispatch_group_create();
                    eng_prefetch_start = prefetch_start;
                    eng_prefetch_M = prefetch_M;
                    uint64_t nl1  = overlap_l1  ? ++eng_next_val[0] : 0;
                    uint64_t nl14 = overlap_l14 ? ++eng_next_val[1] : 0;
                    uint16_t* nd0 = (uint16_t*)[b_eng_next[0] contents];
                    uint16_t* nd1 = (uint16_t*)[b_eng_next[1] contents];
                    id<MTLSharedEvent> nev0 = eng_next_ev[0], nev1 = eng_next_ev[1];
                    const EngramHasher* eh = &engram;
                    dispatch_group_t prev_grp = eng_grp;
                    dispatch_group_async(eng_prefetch_grp, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                        if (prev_grp) dispatch_group_wait(prev_grp, DISPATCH_TIME_FOREVER);
                        if (overlap_l1)  { eh->fetch_engram_bf16(0, prefetch_start, prefetch_M, nd0); nev0.signaledValue = nl1; }
                        if (overlap_l14) { eh->fetch_engram_bf16(1, prefetch_start, prefetch_M, nd1); nev1.signaledValue = nl14; }
                    });
                }
            } else {
                wait_engram_prefetch();
                if (engram.seq_cache.size() < start_pos + M) engram.update_tokens(token_ids, M, start_pos);
                else if (prefetch_M == 0u) engram.update_tokens(token_ids, M, start_pos);
                l1_ev  = overlap_l1  ? ++eng_event_val[0] : 0;
                l14_ev = overlap_l14 ? ++eng_event_val[1] : 0;
                uint16_t* dst0 = (uint16_t*)[b_eng_in[0] contents];
                uint16_t* dst1 = (uint16_t*)[b_eng_in[1] contents];
                id<MTLSharedEvent> ev0 = eng_event[0], ev1 = eng_event[1];
                const EngramHasher* eh = &engram;

                if (prefetch_M > 0u) {
                    eng_prefetch_grp = dispatch_group_create();
                    eng_prefetch_start = prefetch_start;
                    eng_prefetch_M = prefetch_M;
                    uint64_t nl1  = overlap_l1  ? ++eng_next_val[0] : 0;
                    uint64_t nl14 = overlap_l14 ? ++eng_next_val[1] : 0;
                    uint16_t* nd0 = (uint16_t*)[b_eng_next[0] contents];
                    uint16_t* nd1 = (uint16_t*)[b_eng_next[1] contents];
                    id<MTLSharedEvent> nev0 = eng_next_ev[0], nev1 = eng_next_ev[1];
                    dispatch_group_async(eng_prefetch_grp, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                        if (overlap_l1)  { eh->fetch_engram_bf16(0, start_pos, M, dst0); ev0.signaledValue = l1_ev; }
                        if (overlap_l14) { eh->fetch_engram_bf16(1, start_pos, M, dst1); ev1.signaledValue = l14_ev; }
                        if (overlap_l1)  { eh->fetch_engram_bf16(0, prefetch_start, prefetch_M, nd0); nev0.signaledValue = nl1; }
                        if (overlap_l14) { eh->fetch_engram_bf16(1, prefetch_start, prefetch_M, nd1); nev1.signaledValue = nl14; }
                    });
                } else {
                    eng_grp = dispatch_group_create();
                    dispatch_group_async(eng_grp, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                        if (overlap_l1)  { eh->fetch_engram_bf16(0, start_pos, M, dst0); ev0.signaledValue = l1_ev; }
                        if (overlap_l14) { eh->fetch_engram_bf16(1, start_pos, M, dst1); ev1.signaledValue = l14_ev; }
                    });
                }
            }
        } else {
            wait_engram_prefetch();
            engram.update_tokens(token_ids, eff_trunk, start_pos);
            int32_t lt0 = (n_alt >= 1u) ? token_ids[trunk_len] : 0;
            int32_t lt1 = (n_alt >= 2u) ? token_ids[trunk_len + 1u] : 0;
            if (overlap_l1 || overlap_l14) eng_grp = dispatch_group_create();
            if (overlap_l1) {
                l1_ev = ++eng_event_val[0];
                uint16_t* dst0 = (uint16_t*)[b_eng_in[0] contents];
                const EngramHasher* eh = &engram;
                id<MTLSharedEvent> ev0 = eng_event[0];
                dispatch_group_async(eng_grp, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                    if (is_tree) {
                        int32_t lts[2] = {lt0, lt1};
                        eh->fetch_engram_tree_bf16(0, start_pos, trunk_len, lts, n_alt, dst0);
                    } else {
                        eh->fetch_engram_bf16(0, start_pos, M, dst0);
                    }
                    ev0.signaledValue = l1_ev;
                });
            }
            if (overlap_l14) {
                l14_ev = ++eng_event_val[1];
                uint16_t* dst1 = (uint16_t*)[b_eng_in[1] contents];
                const EngramHasher* eh = &engram;
                id<MTLSharedEvent> ev1 = eng_event[1];
                dispatch_group_async(eng_grp, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                    if (is_tree) {
                        int32_t lts[2] = {lt0, lt1};
                        eh->fetch_engram_tree_bf16(1, start_pos, trunk_len, lts, n_alt, dst1);
                    } else {
                        eh->fetch_engram_bf16(1, start_pos, M, dst1);
                    }
                    ev1.signaledValue = l14_ev;
                });
            }
        }

        std::memcpy([b_tok_ids contents], token_ids, M * sizeof(int32_t));
        bool is_prefill = (M > 8);
        int eff_ced = 0;
        if (cfg.ced_prefill && cfg.num_layers > 20) {
            if (ced_mode < 0) eff_ced = (is_prefill && start_pos == 0 && M > 128) ? 2 : 0;
            else eff_ced = ced_mode; // 0=none, 1=skip L20..39, 2=tail128
        }
        bool do_ced_skip = (eff_ced > 0);
        uint32_t cur_M = M;
        uint32_t cur_start_pos = start_pos;

        id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        id<MTLBuffer> cur_h = b_h, nxt_h = b_h_tmp;
        id<MTLBuffer> cur_pre = b_pre, nxt_pre = b_pre_next;

        {
            NormParams NP{cur_M, 5120, 0.0f};
            mtl.set_pso(enc, PSO_embed_lookup_expand_hc);
            mtl.set_buf(enc, b_tok_ids, 0, 0); mtl.set_buf(enc, embed_w, 0, 1);
            mtl.set_buf(enc, cur_h, 0, 2); mtl.set_buf(enc, cur_pre, 0, 3);
            mtl.set_bytes(enc, &NP, sizeof(NP), 4);
            mtl.disp_th(enc, MTLSizeMake(5120, cur_M, 1), MTLSizeMake(256, 1, 1));
            membar(mtl, enc);
        }
        bool has_img_in_chunk = false;
        if (image_spans && !image_spans->empty()) {
            uint8_t* msk = (uint8_t*)[b_img_mask contents];
            std::memset(msk, 0, cur_M);
            struct ImgMergeP { uint32_t start_m, n_tok, D; };
            for (const auto& sp : *image_spans) {
                uint32_t sp_end = sp.start_pos + sp.n_tokens;
                uint32_t ch_end = cur_start_pos + cur_M;
                uint32_t ov_s = std::max(sp.start_pos, cur_start_pos);
                uint32_t ov_e = std::min(sp_end, ch_end);
                if (ov_s < ov_e) {
                    has_img_in_chunk = true;
                    uint32_t loc_s = ov_s - cur_start_pos;
                    uint32_t cnt = ov_e - ov_s;
                    uint32_t sp_off = ov_s - sp.start_pos;
                    std::memset(msk + loc_s, 1, cnt);
                    ImgMergeP IMP{loc_s, cnt, 5120u};
                    mtl.set_pso(enc, PSO_overwrite_hc_embed_span);
                    mtl.set_buf(enc, cur_h, 0, 0);
                    mtl.set_buf(enc, sp.embeds, size_t(sp_off) * 5120u * 2u, 1);
                    mtl.set_bytes(enc, &IMP, sizeof(IMP), 2);
                    mtl.disp_th(enc, MTLSizeMake(5120, cnt, 1), MTLSizeMake(256, 1, 1));
                }
            }
            if (has_img_in_chunk) membar(mtl, enc);
        }

        id<MTLBuffer> shared_comp_kv = b_dummy;
        id<MTLBuffer> shared_idx_k   = b_dummy;
        size_t shared_alt_comp_off = 0, shared_alt_idx_off = 0;
        uint32_t shared_alt_comp_pos = 0xFFFFFFFFu;
        uint32_t shared_topk_len = 0;
        bool pre_already_ready = false;

        bool ced_encoder_only = false;
        for (int i = 0; i < cfg.num_layers; ++i) {
            // Split CB before Layer 1 (wait L1 Engram) and Layer 14 (wait L14 Engram)!
            if (i == 1 && overlap_l1) {
                [enc endEncoding];
                [cb commit];
                cb = [mtl.queue commandBuffer];
                [cb encodeWaitForEvent:eng_event[0] value:l1_ev];
                enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            } else if (i == 14 && overlap_l14) {
                [enc endEncoding];
                [cb commit];
                cb = [mtl.queue commandBuffer];
                [cb encodeWaitForEvent:eng_event[1] value:l14_ev];
                enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            }
            const auto& L = layers[i];
            auto& C = kv_caches[i];
            id<MTLBuffer> freqs = (L.compress_ratio > 0) ? freqs_comp : freqs_swa;

            bool layer20_ced_precomputed = false;
            if (i == 20 && do_ced_skip) {
                NormParams NP{cur_M, 5120, 1e-20f};
                mtl.set_pso(enc, PSO_hc_pre_rmsnorm);
                mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, cur_pre, 0, 1);
                mtl.set_buf(enc, L.attn_norm, 0, 2); mtl.set_buf(enc, b_x, 0, 3);
                mtl.set_bytes(enc, &NP, sizeof(NP), 4);
                mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
                membar(mtl, enc);

                encode_bf16_linear(mtl, enc, b_x, L.comp_wkv, b_comp_kv_raw, cur_M, 512, 5120, false);
                membar(mtl, enc);
                NormParams NP512{cur_M, 512, 1e-20f};
                mtl.set_pso(enc, PSO_rmsnorm_bf16);
                mtl.set_buf(enc, b_comp_kv_raw, 0, 0); mtl.set_buf(enc, L.comp_norm, 0, 1);
                mtl.set_buf(enc, b_latent, 0, 2); mtl.set_bytes(enc, &NP512, sizeof(NP512), 3);
                mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
                membar(mtl, enc);

                encode_bf16_linear(mtl, enc, b_latent, L.idx_wk, b_comp_gate_raw, cur_M, 128, 512, false);
                membar(mtl, enc);
                NormParams NP128{cur_M, 128, 1e-20f};
                mtl.set_pso(enc, PSO_rmsnorm_bf16);
                mtl.set_buf(enc, b_comp_gate_raw, 0, 0); mtl.set_buf(enc, L.idx_k_norm, 0, 1);
                mtl.set_buf(enc, C.idx_k, size_t(cur_start_pos) * 128 * 2, 2); mtl.set_bytes(enc, &NP128, sizeof(NP128), 3);
                mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(128, 1, 1));
                membar(mtl, enc);

                RopeParams RPk{cur_M, 1, 128, 64, cur_start_pos, 0, 1};
                mtl.set_pso(enc, PSO_rope_apply);
                mtl.set_buf(enc, C.idx_k, size_t(cur_start_pos) * 128 * 2, 0); mtl.set_buf(enc, freqs_comp, 0, 1);
                mtl.set_bytes(enc, &RPk, sizeof(RPk), 2);
                mtl.disp_th(enc, MTLSizeMake(32, 1, cur_M), MTLSizeMake(32, 1, 1));

                RopeParams RPl{cur_M, 1, 512, 64, cur_start_pos, 0, 1};
                mtl.set_pso(enc, PSO_rope_apply);
                mtl.set_buf(enc, b_latent, 0, 0); mtl.set_buf(enc, freqs_comp, 0, 1);
                mtl.set_bytes(enc, &RPl, sizeof(RPl), 2);
                mtl.disp_th(enc, MTLSizeMake(32, 1, cur_M), MTLSizeMake(32, 1, 1));

                uint32_t tail = std::min(128u, cur_M), skip = cur_M - tail;
                if (eff_ced == 2 && skip > 0u) {
                    uint32_t h_elems = tail * 4u * 5120u, p_elems = tail * 4u;
                    mtl.set_pso(enc, PSO_copy_bf16_slice);
                    mtl.set_buf(enc, cur_h, size_t(skip) * 4 * 5120 * 2, 0); mtl.set_buf(enc, nxt_h, 0, 1);
                    mtl.set_bytes(enc, &h_elems, 4, 2);
                    mtl.disp_th(enc, MTLSizeMake(h_elems, 1, 1), MTLSizeMake(256, 1, 1));

                    mtl.set_pso(enc, PSO_copy_f32_slice);
                    mtl.set_buf(enc, cur_pre, size_t(skip) * 4 * 4, 0); mtl.set_buf(enc, nxt_pre, 0, 1);
                    mtl.set_bytes(enc, &p_elems, 4, 2);
                    mtl.disp_th(enc, MTLSizeMake(p_elems, 1, 1), MTLSizeMake(64, 1, 1));
                }
                membar(mtl, enc);

                AttnParams CP_W{cur_M, 1, 512, cfg.max_seq_len, 0, 0, cur_start_pos, 0, 0, 0.0f};
                mtl.set_pso(enc, PSO_window_kv_write);
                mtl.set_buf(enc, b_latent, 0, 0); mtl.set_buf(enc, C.comp_kv, 0, 1);
                mtl.set_bytes(enc, &CP_W, sizeof(CP_W), 2);
                mtl.disp_th(enc, MTLSizeMake(512, cur_M, 1), MTLSizeMake(128, 1, 1));
                membar(mtl, enc);

                if (eff_ced == 1) {
                    ced_encoder_only = true;
                    break;
                }
                if (skip > 0u) {
                    std::swap(cur_h, nxt_h);
                    std::swap(cur_pre, nxt_pre);
                    cur_start_pos += skip;
                    cur_M = tail;
                }
                shared_comp_kv = C.comp_kv;
                shared_idx_k = C.idx_k;
                layer20_ced_precomputed = true;
                pre_already_ready = false;
            }

            if (L.engram_slot >= 0) {
                encode_fp8_linear(mtl, enc, b_eng_in[L.engram_slot], L.eng_wkv, b_eng_kv, cur_M);
                membar(mtl, enc);
                EngramParams EP{cur_M, 5120, 4, 1e-20f, 1e-6f};
                if (has_img_in_chunk) {
                    mtl.set_pso(enc, PSO_engram_gate_add_masked);
                    mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, b_eng_kv, 0, 1);
                    mtl.set_buf(enc, L.eng_q_weight, 0, 2); mtl.set_buf(enc, L.eng_k_weight, 0, 3);
                    mtl.set_buf(enc, b_img_mask, 0, 4); mtl.set_bytes(enc, &EP, sizeof(EP), 5);
                } else {
                    mtl.set_pso(enc, PSO_engram_gate_add);
                    mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, b_eng_kv, 0, 1);
                    mtl.set_buf(enc, L.eng_q_weight, 0, 2); mtl.set_buf(enc, L.eng_k_weight, 0, 3);
                    mtl.set_bytes(enc, &EP, sizeof(EP), 4);
                }
                mtl.disp_tg(enc, MTLSizeMake(4, cur_M, 1), MTLSizeMake(256, 1, 1));
                membar(mtl, enc);
                pre_already_ready = false;
            }

            if (has_mtp && (i == 37 || i == 38 || i == 39)) {
                uint32_t slot = uint32_t(i - 37);
                NormParams NP{cur_M, 5120, 0.0f};
                mtl.set_pso(enc, PSO_collect_hc_mean);
                mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, b_main_hidden, 0, 1);
                mtl.set_bytes(enc, &NP, sizeof(NP), 2); mtl.set_bytes(enc, &slot, 4, 3);
                mtl.disp_th(enc, MTLSizeMake(5120, cur_M, 1), MTLSizeMake(256, 1, 1));
            }
            // WAVE 1: skipped completely on 34/40 layers because previous layer's hc_post_rms_pre_norm already computed b_inv_rms & b_x!
            if (!pre_already_ready) {
                encode_hc_rms(mtl, enc, cur_h, b_inv_rms, cur_M);
                {
                    NormParams NP{cur_M, 5120, 1e-20f};
                    mtl.set_pso(enc, PSO_hc_pre_rmsnorm);
                    mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, cur_pre, 0, 1);
                    mtl.set_buf(enc, L.attn_norm, 0, 2); mtl.set_buf(enc, b_x, 0, 3);
                    mtl.set_bytes(enc, &NP, sizeof(NP), 4);
                    mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
                }
                membar(mtl, enc);
            }

            uint32_t comp_len = 0, topk_comp = 0, comp_start = 0, n_new_comp = 0, ratio = 0, end_pos = 0;
            uint32_t cur_eff_trunk = is_tree ? eff_trunk : cur_M;
            bool do_kv_src = false, do_idx_src = false, do_tree_alt_comp = false;
            uint32_t kv_src_slot = (i == 2) ? 0u : ((i == 8) ? 1u : ((i == 14) ? 2u : 3u));
            if (L.compress_ratio > 0) {
                ratio = (uint32_t)L.compress_ratio;
                end_pos = cur_start_pos + cur_eff_trunk;
                comp_len = end_pos / ratio;
                comp_start = cur_start_pos / ratio;
                n_new_comp = comp_len - comp_start;
                do_kv_src = (L.is_kv_source && !layer20_ced_precomputed);
                if (do_kv_src) {
                    shared_comp_kv = C.comp_kv; shared_idx_k = C.idx_k;
                    shared_alt_comp_off = size_t(kv_src_slot) * 2ULL * 512ULL * 2ULL;
                    shared_alt_idx_off  = size_t(kv_src_slot) * 2ULL * 128ULL * 2ULL;
                    if (is_tree && ratio == 2u && (cur_start_pos & 1u) == 0u) {
                        shared_alt_comp_pos = cur_start_pos / 2u;
                        do_tree_alt_comp = true;
                    } else if (is_tree && ratio == 1u) {
                        shared_alt_comp_pos = cur_start_pos + 1u;
                        do_tree_alt_comp = true;
                    } else {
                        shared_alt_comp_pos = 0xFFFFFFFFu;
                    }
                }
                if (L.is_index_source) {
                    if (comp_len == 0) shared_topk_len = 0;
                    else { shared_topk_len = std::min(512u, comp_len); do_idx_src = true; }
                }
                topk_comp = shared_topk_len;
            }

            // WAVE 2 (CONCURRENT): hc_attn_dots + wq_a + wkv + comp_wkv/wgate + idx_weights_proj (+ ring copy if multi-tok start_pos>0)!
            bool need_win_concat = (cur_M > 1u && cur_start_pos > 0u && !(do_ced_skip && i >= 20));
            uint32_t old_cnt = need_win_concat ? std::min(cur_start_pos, 128u) : 0u;
            uint32_t old_start = need_win_concat ? (cur_start_pos - old_cnt) : 0u;
            if (need_win_concat) {
                RingCopyParams RCP{old_start, old_cnt, 128u};
                mtl.set_pso(enc, PSO_copy_ring_to_linear);
                mtl.set_buf(enc, C.win_kv, 0, 0); mtl.set_buf(enc, b_win_concat, 0, 1);
                mtl.set_bytes(enc, &RCP, sizeof(RCP), 2);
                mtl.disp_th(enc, MTLSizeMake(128, old_cnt, 1), MTLSizeMake(128, 1, 1));
            }
            encode_hc_dots(mtl, enc, cur_h, L.hc_attn_fn, b_inv_rms, b_hc_mixes, cur_M);
            encode_fp8_linear(mtl, enc, b_x, L.wq_a, b_qr, cur_M);
            encode_fp8_linear(mtl, enc, b_x, L.wkv, b_kv, cur_M);
            if (do_kv_src) {
                if (ratio == 2) {
                    encode_bf16_linear(mtl, enc, b_x, L.comp_wkv, b_comp_kv_raw, cur_M, 512, 5120, true);
                    encode_bf16_linear(mtl, enc, b_x, L.comp_wgate, b_comp_gate_raw, cur_M, 512, 5120, true);
                } else {
                    encode_bf16_linear(mtl, enc, b_x, L.comp_wkv, b_comp_kv_raw, cur_M, 512, 5120, false);
                }
            }
            if (do_idx_src) {
                encode_bf16_linear(mtl, enc, b_x, L.idx_weights_proj, b_idx_w, cur_M, 32, 5120, false);
            }
            membar(mtl, enc);

            // WAVE 3 (CONCURRENT): hc_attn_sinkhorn + q_norm + MEGA-FUSED kv_norm_rope_win_write + comp_pool!
            encode_hc_sinkhorn(mtl, enc, b_hc_mixes, L.hc_attn_scale, L.hc_attn_base, nxt_pre, b_post, b_comb, cur_M);
            {
                NormParams NP{cur_M, 1280, 1e-20f};
                mtl.set_pso(enc, PSO_rmsnorm_bf16);
                mtl.set_buf(enc, b_qr, 0, 0); mtl.set_buf(enc, L.q_norm, 0, 1);
                mtl.set_buf(enc, b_qr_norm, 0, 2); mtl.set_bytes(enc, &NP, sizeof(NP), 3);
                mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
            }
            {
                uint32_t w_start = (cur_M > 128) ? (cur_M - 128) : 0;
                KvFusedParams KP{cur_M, cur_start_pos, 128, w_start, 1e-20f, tree_trunk};
                mtl.set_pso(enc, PSO_kv_norm_rope_win_write);
                mtl.set_buf(enc, b_kv, 0, 0); mtl.set_buf(enc, L.kv_norm, 0, 1);
                mtl.set_buf(enc, freqs, 0, 2);
                mtl.set_buf(enc, (need_win_concat ? b_win_concat : b_kv_norm), (need_win_concat ? size_t(old_cnt) * 512 * 2 : 0), 3);
                mtl.set_buf(enc, C.win_kv, 0, 4); mtl.set_bytes(enc, &KP, sizeof(KP), 5);
                mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(128, 1, 1));
            }
            if (do_kv_src) {
                if (ratio == 2) {
                    if (return_all_logits && cur_M <= 12 && (i == 2 || i == 8 || i == 14)) {
                        int rs = (i == 2) ? 0 : ((i == 8) ? 1 : 2);
                        mtl.set_pso(enc, PSO_save_r2_verify_snap);
                        mtl.set_buf(enc, b_comp_kv_raw, 0, 0); mtl.set_buf(enc, b_comp_gate_raw, 0, 1);
                        [enc setBuffer:b_r2_snap_kv[rs] offset:0 atIndex:2]; [enc setBuffer:b_r2_snap_gt[rs] offset:0 atIndex:3];
                        mtl.set_bytes(enc, &cur_M, 4, 4);
                        mtl.disp_th(enc, MTLSizeMake(512, cur_M, 1), MTLSizeMake(256, 1, 1));
                    }
                    if (n_new_comp > 0) {
                        CompR2Params CP{cur_eff_trunk, 512, cur_start_pos, 1e-20f};
                        mtl.set_pso(enc, PSO_compressor_r2_pool);
                        mtl.set_buf(enc, b_comp_kv_raw, 0, 0); mtl.set_buf(enc, b_comp_gate_raw, 0, 1);
                        mtl.set_buf(enc, C.comp_kv_st, 0, 2); mtl.set_buf(enc, C.comp_sc_st, 0, 3);
                        mtl.set_buf(enc, L.comp_norm, 0, 4); mtl.set_buf(enc, b_latent, 0, 5);
                        mtl.set_bytes(enc, &CP, sizeof(CP), 6);
                        mtl.disp_tg(enc, MTLSizeMake(n_new_comp, 1, 1), MTLSizeMake(512, 1, 1));
                    }
                    if (do_tree_alt_comp) {
                        mtl.set_pso(enc, PSO_compressor_r2_pool_alt_v15);
                        mtl.set_buf(enc, b_comp_kv_raw, 0, 0); mtl.set_buf(enc, b_comp_gate_raw, 0, 1);
                        mtl.set_buf(enc, L.comp_norm, 0, 2); mtl.set_buf(enc, b_tree_comp_kv, shared_alt_comp_off, 3);
                        mtl.set_bytes(enc, &tree_trunk, 4, 4);
                        mtl.disp_tg(enc, MTLSizeMake(n_alt, 1, 1), MTLSizeMake(512, 1, 1));
                    }
                    if ((end_pos & 1u) != 0u) {
                        if (n_new_comp > 0 || do_tree_alt_comp) membar(mtl, enc);
                        uint32_t last_idx = cur_eff_trunk - 1;
                        mtl.set_pso(enc, PSO_compressor_r2_save_tail);
                        mtl.set_buf(enc, b_comp_kv_raw, 0, 0); mtl.set_buf(enc, b_comp_gate_raw, 0, 1);
                        mtl.set_buf(enc, C.comp_kv_st, 0, 2); mtl.set_buf(enc, C.comp_sc_st, 0, 3);
                        mtl.set_bytes(enc, &last_idx, 4, 4);
                        mtl.disp_th(enc, MTLSizeMake(512, 1, 1), MTLSizeMake(256, 1, 1));
                    }
                } else {
                    NormParams NP{cur_M, 512, 1e-20f};
                    mtl.set_pso(enc, PSO_rmsnorm_bf16);
                    mtl.set_buf(enc, b_comp_kv_raw, 0, 0); mtl.set_buf(enc, L.comp_norm, 0, 1);
                    mtl.set_buf(enc, b_latent, 0, 2); mtl.set_bytes(enc, &NP, sizeof(NP), 3);
                    mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
                }
            }
            membar(mtl, enc);

            // WAVE 4 (CONCURRENT): FUSED wq_b+RoPE (cur_M<=12) or wq_b (prefill) + idx_wk + idx_wq_b + tree win_kv save!
            bool wqb_fused_rope = (cur_M >= 1 && cur_M <= 12);
            if (wqb_fused_rope) {
                WqbRopeParams WP{cur_M, L.wq_b.N, L.wq_b.K, cur_start_pos, tree_trunk};
                static const PsoId wk[13] = {PSO_COUNT, PSO_wq_b_rope_v4_m1, PSO_wq_b_rope_v4_m2, PSO_wq_b_rope_v4_m3, PSO_wq_b_rope_v4_m4,
                                             PSO_wq_b_rope_v4_m5, PSO_wq_b_rope_v4_m6, PSO_wq_b_rope_v4_m7, PSO_wq_b_rope_v12_m8,
                                             PSO_wq_b_rope_v12_m9, PSO_wq_b_rope_v12_m10, PSO_wq_b_rope_v12_m11, PSO_wq_b_rope_v12_m12};
                mtl.set_pso(enc, wk[cur_M]);
                mtl.set_buf(enc, b_qr_norm, 0, 0); mtl.set_buf(enc, L.wq_b.w, 0, 1);
                mtl.set_buf(enc, L.wq_b.s, 0, 2); mtl.set_buf(enc, freqs, 0, 3);
                mtl.set_buf(enc, b_q, 0, 4); mtl.set_bytes(enc, &WP, sizeof(WP), 5);
                uint32_t wqb_gx = (cur_M <= 7) ? ((L.wq_b.N + 3u) / 4u) : ((L.wq_b.N + 1u) / 2u);
                mtl.disp_tg(enc, MTLSizeMake(wqb_gx, 1, 1), MTLSizeMake(32, 1, 1));
            } else {
                encode_fp8_linear(mtl, enc, b_qr_norm, L.wq_b, b_q, cur_M);
            }
            if (is_tree) {
                id<MTLBuffer> wsrc = need_win_concat ? b_win_concat : b_kv_norm;
                size_t wsrc_off = (size_t(need_win_concat ? old_cnt : 0u) + size_t(tree_trunk)) * 512ULL * 2ULL;
                AttnParams TW{n_alt, 1, 512, 2, 0, 0, 0, 0, 0, 0.0f};
                mtl.set_pso(enc, PSO_window_kv_write);
                mtl.set_buf(enc, wsrc, wsrc_off, 0);
                mtl.set_buf(enc, b_tree_win_kv, size_t(i) * 2ULL * 512ULL * 2ULL, 1);
                mtl.set_bytes(enc, &TW, sizeof(TW), 2);
                mtl.disp_th(enc, MTLSizeMake(512, n_alt, 1), MTLSizeMake(128, 1, 1));
            }
            if (do_kv_src && n_new_comp > 0) {
                encode_bf16_linear(mtl, enc, b_latent, L.idx_wk, b_comp_gate_raw, n_new_comp, 128, 512, false);
            }
            if (do_kv_src && do_tree_alt_comp) {
                id<MTLBuffer> alt_lat_buf = (ratio == 2u) ? b_tree_comp_kv : b_latent;
                size_t alt_lat_off = (ratio == 2u) ? shared_alt_comp_off : (size_t(tree_trunk) * 512ULL * 2ULL);
                encode_bf16_linear(mtl, enc, alt_lat_buf, L.idx_wk, b_tree_tmp_idx, n_alt, 128, 512, false, alt_lat_off);
            }
            if (do_idx_src) {
                encode_fp8_linear(mtl, enc, b_qr_norm, L.idx_wq_b, b_idx_q, cur_M);
            }
            membar(mtl, enc);

            // WAVE 5: SKIPPED COMPLETELY on normal decode layers when wqb_fused_rope == true!
            if (!wqb_fused_rope || (do_kv_src && (n_new_comp > 0 || do_tree_alt_comp)) || do_idx_src) {
                if (!wqb_fused_rope) {
                    RopeParams RP{cur_M, 64, 512, 64, cur_start_pos, 0, 1, tree_trunk};
                    mtl.set_pso(enc, PSO_rope_apply);
                    mtl.set_buf(enc, b_q, 0, 0); mtl.set_buf(enc, freqs, 0, 1);
                    mtl.set_bytes(enc, &RP, sizeof(RP), 2);
                    mtl.disp_th(enc, MTLSizeMake(32, 64, cur_M), MTLSizeMake(32, 4, 1));
                }
                if (do_kv_src && n_new_comp > 0) {
                    NormParams NP{n_new_comp, 128, 1e-20f};
                    mtl.set_pso(enc, PSO_rmsnorm_bf16);
                    mtl.set_buf(enc, b_comp_gate_raw, 0, 0); mtl.set_buf(enc, L.idx_k_norm, 0, 1);
                    mtl.set_buf(enc, C.idx_k, size_t(comp_start) * 128 * 2, 2);
                    mtl.set_bytes(enc, &NP, sizeof(NP), 3);
                    mtl.disp_tg(enc, MTLSizeMake(n_new_comp, 1, 1), MTLSizeMake(128, 1, 1));

                    RopeParams RP{n_new_comp, 1, 512, 64, comp_start * ratio, 0, ratio};
                    mtl.set_pso(enc, PSO_rope_apply);
                    mtl.set_buf(enc, b_latent, 0, 0); mtl.set_buf(enc, freqs_comp, 0, 1);
                    mtl.set_bytes(enc, &RP, sizeof(RP), 2);
                    mtl.disp_th(enc, MTLSizeMake(32, 1, n_new_comp), MTLSizeMake(32, 1, 1));
                }
                if (do_kv_src && do_tree_alt_comp) {
                    NormParams NP{n_alt, 128, 1e-20f};
                    mtl.set_pso(enc, PSO_rmsnorm_bf16);
                    mtl.set_buf(enc, b_tree_tmp_idx, 0, 0); mtl.set_buf(enc, L.idx_k_norm, 0, 1);
                    mtl.set_buf(enc, b_tree_idx_k, shared_alt_idx_off, 2);
                    mtl.set_bytes(enc, &NP, sizeof(NP), 3);
                    mtl.disp_tg(enc, MTLSizeMake(n_alt, 1, 1), MTLSizeMake(128, 1, 1));

                    id<MTLBuffer> alt_lat_buf = (ratio == 2u) ? b_tree_comp_kv : b_latent;
                    size_t alt_lat_off = (ratio == 2u) ? shared_alt_comp_off : (size_t(tree_trunk) * 512ULL * 2ULL);
                    RopeParams RP{n_alt, 1, 512, 64, shared_alt_comp_pos * ratio, 0, 0};
                    mtl.set_pso(enc, PSO_rope_apply);
                    mtl.set_buf(enc, alt_lat_buf, alt_lat_off, 0); mtl.set_buf(enc, freqs_comp, 0, 1);
                    mtl.set_bytes(enc, &RP, sizeof(RP), 2);
                    mtl.disp_th(enc, MTLSizeMake(32, 1, n_alt), MTLSizeMake(32, 1, 1));
                }
                if (do_idx_src) {
                    RopeParams RP{cur_M, 32, 128, 64, cur_start_pos, 0, 1, tree_trunk};
                    mtl.set_pso(enc, PSO_rope_apply);
                    mtl.set_buf(enc, b_idx_q, 0, 0); mtl.set_buf(enc, freqs_comp, 0, 1);
                    mtl.set_bytes(enc, &RP, sizeof(RP), 2);
                    mtl.disp_th(enc, MTLSizeMake(32, 32, cur_M), MTLSizeMake(32, 4, 1));
                }
                membar(mtl, enc);
            }

            if (do_kv_src && (n_new_comp > 0 || do_tree_alt_comp)) {
                if (n_new_comp > 0) {
                    RopeParams RP{n_new_comp, 1, 128, 64, comp_start * ratio, 0, ratio};
                    mtl.set_pso(enc, PSO_rope_apply);
                    mtl.set_buf(enc, C.idx_k, size_t(comp_start) * 128 * 2, 0);
                    mtl.set_buf(enc, freqs_comp, 0, 1);
                    mtl.set_bytes(enc, &RP, sizeof(RP), 2);
                    mtl.disp_th(enc, MTLSizeMake(32, 1, n_new_comp), MTLSizeMake(32, 1, 1));

                    AttnParams CP_W{n_new_comp, 1, 512, cfg.max_seq_len, 0, 0, comp_start, 0, 0, 0.0f};
                    mtl.set_pso(enc, PSO_window_kv_write);
                    mtl.set_buf(enc, b_latent, 0, 0); mtl.set_buf(enc, C.comp_kv, 0, 1);
                    mtl.set_bytes(enc, &CP_W, sizeof(CP_W), 2);
                    mtl.disp_th(enc, MTLSizeMake(512, n_new_comp, 1), MTLSizeMake(128, 1, 1));
                }
                if (do_tree_alt_comp) {
                    RopeParams RP{n_alt, 1, 128, 64, shared_alt_comp_pos * ratio, 0, 0};
                    mtl.set_pso(enc, PSO_rope_apply);
                    mtl.set_buf(enc, b_tree_idx_k, shared_alt_idx_off, 0);
                    mtl.set_buf(enc, freqs_comp, 0, 1);
                    mtl.set_bytes(enc, &RP, sizeof(RP), 2);
                    mtl.disp_th(enc, MTLSizeMake(32, 1, n_alt), MTLSizeMake(32, 1, 1));
                    if (ratio == 1u) {
                        AttnParams CP_A{n_alt, 1, 512, 2, 0, 0, 0, 0, 0, 0.0f};
                        mtl.set_pso(enc, PSO_window_kv_write);
                        mtl.set_buf(enc, b_latent, size_t(tree_trunk) * 512ULL * 2ULL, 0);
                        mtl.set_buf(enc, b_tree_comp_kv, shared_alt_comp_off, 1);
                        mtl.set_bytes(enc, &CP_A, sizeof(CP_A), 2);
                        mtl.disp_th(enc, MTLSizeMake(512, n_alt, 1), MTLSizeMake(128, 1, 1));
                    }
                }
                membar(mtl, enc);
            }
            if (do_idx_src) {
                IndexerParams IP{cur_M, 32, 128, comp_len, ratio, shared_topk_len, cur_start_pos, 0,
                                 uint32_t(is_prefill), 0, 0, 2048, 8, 1.0f / 64.0f, tree_trunk, shared_alt_comp_pos};
                bool use_v15_topk = (cur_M <= 12u && comp_len > shared_topk_len && comp_len >= 4096u);
                if (comp_len > shared_topk_len) {
                    if (use_v15_topk) {
                        // Clear b_idx_hist CONCURRENTLY with indexer_scores (zero extra barrier!)
                        uint32_t h_u32 = cur_M * 2052u;
                        mtl.set_pso(enc, PSO_indexer_clear_hist_v15);
                        mtl.set_buf(enc, b_idx_hist, 0, 0);
                        mtl.set_bytes(enc, &h_u32, 4, 1);
                        mtl.disp_th(enc, MTLSizeMake(h_u32, 1, 1), MTLSizeMake(256, 1, 1));
                    }
                    if (cur_M <= 5u && comp_len >= 4096u) {
                        mtl.set_pso(enc, PSO_indexer_scores_mpp_v15);
                        mtl.set_buf(enc, b_idx_q, 0, 0); mtl.set_buf(enc, shared_idx_k, 0, 1);
                        mtl.set_buf(enc, b_idx_w, 0, 2); mtl.set_buf(enc, b_idx_scores, 0, 3);
                        mtl.set_bytes(enc, &IP, sizeof(IP), 4);
                        mtl.set_buf(enc, b_tree_idx_k, shared_alt_idx_off, 5);
                        mtl.disp_tg(enc, MTLSizeMake((comp_len + 63) / 64, 1, 1), MTLSizeMake(128, 1, 1));
                    } else {
                        mtl.set_pso(enc, PSO_indexer_scores_mma);
                        mtl.set_buf(enc, b_idx_q, 0, 0); mtl.set_buf(enc, shared_idx_k, 0, 1);
                        mtl.set_buf(enc, b_idx_w, 0, 2); mtl.set_buf(enc, b_idx_scores, 0, 3);
                        mtl.set_bytes(enc, &IP, sizeof(IP), 4);
                        mtl.set_buf(enc, b_tree_idx_k, shared_alt_idx_off, 5);
                        mtl.disp_tg(enc, MTLSizeMake((comp_len + 63) / 64, cur_M, 1), MTLSizeMake(128, 1, 1));
                    }
                    membar(mtl, enc);
                }
                if (use_v15_topk) {
                    mtl.set_pso(enc, PSO_indexer_topk_pass1_v15);
                    mtl.set_buf(enc, b_idx_scores, 0, 0); mtl.set_buf(enc, b_idx_hist, 0, 1);
                    mtl.set_bytes(enc, &IP, sizeof(IP), 2);
                    mtl.disp_tg(enc, MTLSizeMake(32, cur_M, 1), MTLSizeMake(256, 1, 1));
                    membar(mtl, enc);

                    mtl.set_pso(enc, PSO_indexer_topk_pass2_v15);
                    mtl.set_buf(enc, b_idx_scores, 0, 0); mtl.set_buf(enc, b_idx_hist, 0, 1);
                    mtl.set_buf(enc, b_idx_topk, 0, 2); mtl.set_bytes(enc, &IP, sizeof(IP), 3);
                    mtl.disp_tg(enc, MTLSizeMake(32, cur_M, 1), MTLSizeMake(256, 1, 1));
                    membar(mtl, enc);
                } else {
                    mtl.set_pso(enc, PSO_indexer_select_topk_fast);
                    mtl.set_buf(enc, b_idx_scores, 0, 0); mtl.set_buf(enc, b_idx_topk, 0, 1);
                    mtl.set_bytes(enc, &IP, sizeof(IP), 2);
                    mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
                    membar(mtl, enc);
                }
            }

            // WAVE 6: CSA2 Attention WITH FUSED INVERSE-ROPE (8-SG Split-K for M<=8, 32x64 MMA for M>=16!)
            {
                bool use_linear_win = (cur_M > 1u);
                uint32_t win_base = need_win_concat ? old_start : (use_linear_win ? cur_start_pos : 0u);
                id<MTLBuffer> win_buf = need_win_concat ? b_win_concat : (use_linear_win ? b_kv_norm : C.win_kv);
                if (cur_M <= 7 || topk_comp == 0u) {
                    AttnParams AP{cur_M, 64, 512, 128, comp_len, topk_comp, cur_start_pos, uint32_t(use_linear_win), win_base, 1.0f / std::sqrt(512.0f), tree_trunk, shared_alt_comp_pos};
                    mtl.set_pso(enc, PSO_csa2_sparse_attn_decode_v4);
                    mtl.set_buf(enc, b_q, 0, 0);
                    mtl.set_buf(enc, win_buf, 0, 1);
                    mtl.set_buf(enc, shared_comp_kv, 0, 2);
                    mtl.set_buf(enc, b_idx_topk, 0, 3);
                    mtl.set_buf(enc, L.attn_sink, 0, 4);
                    mtl.set_buf(enc, freqs, 0, 5);
                    mtl.set_buf(enc, b_attn_o, 0, 6);
                    mtl.set_bytes(enc, &AP, sizeof(AP), 7);
                    mtl.set_buf(enc, b_tree_comp_kv, shared_alt_comp_off, 8);
                    mtl.disp_tg(enc, MTLSizeMake(64, cur_M, 1), MTLSizeMake(256, 1, 1));
                    membar(mtl, enc);
                } else {
                    uint32_t stride_k = ((128u + topk_comp + 63u) / 64u) * 64u;
                    uint32_t k_blks = stride_k / 64u;
                    bool use_csa2_v13 = (size_t(cfg.max_seq_len) * 4u >= size_t(64u) * stride_k * 2u);
                    if (use_csa2_v13) {
                        Csa2MmaParams CP{cur_M, 64, 512, 128, comp_len, topk_comp, cur_start_pos, uint32_t(use_linear_win), 0u, stride_k, win_base, 1.0f / std::sqrt(512.0f)};
                        mtl.set_pso(enc, PSO_csa2_qk_64x64_mpp_v13);
                        mtl.set_buf(enc, b_q, 0, 0);
                        mtl.set_buf(enc, win_buf, 0, 1);
                        mtl.set_buf(enc, shared_comp_kv, 0, 2);
                        mtl.set_buf(enc, b_idx_topk, 0, 3);
                        mtl.set_buf(enc, b_idx_scores, 0, 4);
                        mtl.set_bytes(enc, &CP, sizeof(CP), 5);
                        mtl.disp_tg(enc, MTLSizeMake(k_blks, cur_M, 1), MTLSizeMake(128, 1, 1));
                        membar(mtl, enc);

                        mtl.set_pso(enc, PSO_csa2_softmax_64_v13);
                        mtl.set_buf(enc, b_idx_scores, 0, 0);
                        mtl.set_buf(enc, L.attn_sink, 0, 1);
                        mtl.set_bytes(enc, &CP, sizeof(CP), 2);
                        mtl.disp_tg(enc, MTLSizeMake(64, cur_M, 1), MTLSizeMake(32, 1, 1));
                        membar(mtl, enc);

                        mtl.set_pso(enc, PSO_csa2_pv_64x64_mpp_v13);
                        mtl.set_buf(enc, b_idx_scores, 0, 0);
                        mtl.set_buf(enc, win_buf, 0, 1);
                        mtl.set_buf(enc, shared_comp_kv, 0, 2);
                        mtl.set_buf(enc, b_idx_topk, 0, 3);
                        mtl.set_buf(enc, freqs, 0, 4);
                        mtl.set_buf(enc, b_attn_o, 0, 5);
                        mtl.set_bytes(enc, &CP, sizeof(CP), 6);
                        mtl.disp_tg(enc, MTLSizeMake(8, cur_M, 1), MTLSizeMake(128, 1, 1));
                        membar(mtl, enc);
                    } else {
                        for (uint32_t hh = 0; hh < 64; hh += 32) {
                            Csa2MmaParams CP{cur_M, 64, 512, 128, comp_len, topk_comp, cur_start_pos, uint32_t(use_linear_win), hh, stride_k, win_base, 1.0f / std::sqrt(512.0f)};
                            mtl.set_pso(enc, PSO_csa2_qk_32x64_mma);
                            mtl.set_buf(enc, b_q, 0, 0);
                            mtl.set_buf(enc, win_buf, 0, 1);
                            mtl.set_buf(enc, shared_comp_kv, 0, 2);
                            mtl.set_buf(enc, b_idx_topk, 0, 3);
                            mtl.set_buf(enc, b_moe_sorted_out, 0, 4);
                            mtl.set_bytes(enc, &CP, sizeof(CP), 5);
                            mtl.disp_tg(enc, MTLSizeMake(k_blks, cur_M, 1), MTLSizeMake(128, 1, 1));
                            membar(mtl, enc);

                            mtl.set_pso(enc, PSO_csa2_softmax_32);
                            mtl.set_buf(enc, b_moe_sorted_out, 0, 0);
                            mtl.set_buf(enc, L.attn_sink, 0, 1);
                            mtl.set_bytes(enc, &CP, sizeof(CP), 2);
                            mtl.disp_tg(enc, MTLSizeMake(32, cur_M, 1), MTLSizeMake(32, 1, 1));
                            membar(mtl, enc);

                            mtl.set_pso(enc, PSO_csa2_pv_32x64_mma);
                            mtl.set_buf(enc, b_moe_sorted_out, 0, 0);
                            mtl.set_buf(enc, win_buf, 0, 1);
                            mtl.set_buf(enc, shared_comp_kv, 0, 2);
                            mtl.set_buf(enc, b_idx_topk, 0, 3);
                            mtl.set_buf(enc, freqs, 0, 4);
                            mtl.set_buf(enc, b_attn_o, 0, 5);
                            mtl.set_bytes(enc, &CP, sizeof(CP), 6);
                            mtl.disp_tg(enc, MTLSizeMake(8, cur_M, 1), MTLSizeMake(128, 1, 1));
                            membar(mtl, enc);
                        }
                    }
                }
            }

            encode_wo_a(mtl, enc, b_attn_o, L.wo_a, b_wo_a, cur_M);
            membar(mtl, enc);
            encode_fp8_linear(mtl, enc, b_wo_a, L.wo_b, b_sub_out, cur_M);
            membar(mtl, enc);

            // MEGA-FUSED hc_post_residual + hc_ffn_rms + hc_pre_rmsnorm(ffn_norm) in ONE kernel!
            {
                NormParams NP{cur_M, 5120, 1e-20f};
                mtl.set_pso(enc, PSO_hc_post_rms_pre_norm);
                mtl.set_buf(enc, b_sub_out, 0, 0); mtl.set_buf(enc, cur_h, 0, 1);
                mtl.set_buf(enc, b_post, 0, 2); mtl.set_buf(enc, b_comb, 0, 3);
                mtl.set_buf(enc, nxt_pre, 0, 4); mtl.set_buf(enc, L.ffn_norm, 0, 5);
                mtl.set_buf(enc, nxt_h, 0, 6); mtl.set_buf(enc, b_inv_rms, 0, 7);
                mtl.set_buf(enc, b_x, 0, 8); mtl.set_bytes(enc, &NP, sizeof(NP), 9);
                mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
                membar(mtl, enc);
            }
            std::swap(cur_h, nxt_h);
            std::swap(cur_pre, nxt_pre);

            bool fused_moe_hc = (cur_M >= 2u && cur_M <= 12u);
            encode_moe_ffn_concurrent(*this, enc, L, cur_h, nxt_pre, b_post, b_comb, b_x, b_sub_out, cur_M, true, fused_moe_hc, has_img_in_chunk);
            membar(mtl, enc);

            // Can we fuse FFN hc_post + NEXT layer's hc_attn_rms + hc_pre_rmsnorm(attn_norm)?
            bool fuse_next = (i + 1 < cfg.num_layers)
                          && (layers[i + 1].engram_slot < 0)
                          && !(i + 1 == 20 && do_ced_skip)
                          && !(has_mtp && (i + 1 == 37 || i + 1 == 38 || i + 1 == 39));
            if (fuse_next) {
                if (fused_moe_hc) {
                    MoeHcFusedParams FP{cur_M, 5120, L.topk_experts, 1e-20f};
                    mtl.set_pso(enc, PSO_moe_reduce_hc_post_rms_pre_norm);
                    mtl.set_buf(enc, b_moe_sorted_out, 0, 0); mtl.set_buf(enc, b_sh_out, 0, 1);
                    mtl.set_buf(enc, cur_h, 0, 2); mtl.set_buf(enc, b_post, 0, 3);
                    mtl.set_buf(enc, b_comb, 0, 4); mtl.set_buf(enc, nxt_pre, 0, 5);
                    [enc setBuffer:layers[i + 1].attn_norm offset:0 atIndex:6]; mtl.set_buf(enc, nxt_h, 0, 7);
                    mtl.set_buf(enc, b_inv_rms, 0, 8); mtl.set_buf(enc, b_x, 0, 9);
                    mtl.set_bytes(enc, &FP, sizeof(FP), 10);
                    mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
                } else {
                    NormParams NP{cur_M, 5120, 1e-20f};
                    mtl.set_pso(enc, PSO_hc_post_rms_pre_norm);
                    mtl.set_buf(enc, b_sub_out, 0, 0); mtl.set_buf(enc, cur_h, 0, 1);
                    mtl.set_buf(enc, b_post, 0, 2); mtl.set_buf(enc, b_comb, 0, 3);
                    mtl.set_buf(enc, nxt_pre, 0, 4); [enc setBuffer:layers[i + 1].attn_norm offset:0 atIndex:5];
                    mtl.set_buf(enc, nxt_h, 0, 6); mtl.set_buf(enc, b_inv_rms, 0, 7);
                    mtl.set_buf(enc, b_x, 0, 8); mtl.set_bytes(enc, &NP, sizeof(NP), 9);
                    mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
                }
                membar(mtl, enc);
                pre_already_ready = true;
            } else {
                if (fused_moe_hc) {
                    MoeHcFusedParams FP{cur_M, 5120, L.topk_experts, 0.0f};
                    mtl.set_pso(enc, PSO_moe_reduce_hc_post_residual);
                    mtl.set_buf(enc, b_moe_sorted_out, 0, 0); mtl.set_buf(enc, b_sh_out, 0, 1);
                    mtl.set_buf(enc, cur_h, 0, 2); mtl.set_buf(enc, b_post, 0, 3);
                    mtl.set_buf(enc, b_comb, 0, 4); mtl.set_buf(enc, nxt_h, 0, 5);
                    mtl.set_bytes(enc, &FP, sizeof(FP), 6);
                    mtl.disp_th(enc, MTLSizeMake(5120, cur_M, 1), MTLSizeMake(256, 1, 1));
                } else {
                    NormParams NP{cur_M, 5120, 0.0f};
                    mtl.set_pso(enc, PSO_hc_post_residual);
                    mtl.set_buf(enc, b_sub_out, 0, 0); mtl.set_buf(enc, cur_h, 0, 1);
                    mtl.set_buf(enc, b_post, 0, 2); mtl.set_buf(enc, b_comb, 0, 3);
                    mtl.set_buf(enc, nxt_h, 0, 4); mtl.set_bytes(enc, &NP, sizeof(NP), 5);
                    mtl.disp_th(enc, MTLSizeMake(5120, cur_M, 1), MTLSizeMake(256, 1, 1));
                }
                membar(mtl, enc);
                pre_already_ready = false;
            }
            std::swap(cur_h, nxt_h);
            std::swap(cur_pre, nxt_pre);
        }

        if (!ced_encoder_only && has_mtp && seed_mtp_kv) {
            encode_fp8_linear(mtl, enc, b_main_hidden, mtp_main_proj, b_x, cur_M);
            membar(mtl, enc);
            NormParams NP{cur_M, 5120, 1e-20f};
            mtl.set_pso(enc, PSO_rmsnorm_bf16);
            mtl.set_buf(enc, b_x, 0, 0); mtl.set_buf(enc, mtp_main_norm, 0, 1);
            mtl.set_buf(enc, b_mtp_main_x, 0, 2); mtl.set_bytes(enc, &NP, sizeof(NP), 3);
            mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
            membar(mtl, enc);
            for (int s = 0; s < 3; ++s) {
                encode_fp8_linear(mtl, enc, b_mtp_main_x, mtp_layers[s].wkv, b_kv, cur_M);
                membar(mtl, enc);
                uint32_t ws = (cur_M > 128) ? (cur_M - 128) : 0;
                KvFusedParams KP{cur_M, cur_start_pos, 128, ws, 1e-20f};
                mtl.set_pso(enc, PSO_kv_norm_rope_win_write);
                mtl.set_buf(enc, b_kv, 0, 0); [enc setBuffer:mtp_layers[s].kv_norm offset:0 atIndex:1];
                mtl.set_buf(enc, freqs_swa, 0, 2); mtl.set_buf(enc, b_kv_norm, 0, 3);
                [enc setBuffer:mtp_kv_caches[s].win_kv offset:0 atIndex:4]; mtl.set_bytes(enc, &KP, sizeof(KP), 5);
                mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(128, 1, 1));
                membar(mtl, enc);
            }
        }

        if (!ced_encoder_only) {
            NormParams NP{cur_M, 5120, 1e-20f};
            mtl.set_pso(enc, PSO_hc_pre_rmsnorm);
            mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, cur_pre, 0, 1);
            mtl.set_buf(enc, norm_w, 0, 2); mtl.set_buf(enc, b_x, 0, 3);
            mtl.set_bytes(enc, &NP, sizeof(NP), 4);
            mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
            membar(mtl, enc);
        }

        // V13: Overlap mtp_main_proj concurrently with bf16_head (and rmsnorm concurrently with reduce_tg_argmax)!
        bool overlap_mtp_proj = (!ced_encoder_only && has_mtp && !seed_mtp_kv && cur_M <= 12u && cfg.load_lm_head);
        mtp_main_x_ready = overlap_mtp_proj;
        if (!ced_encoder_only && cfg.load_lm_head) {
            uint32_t n_log = (return_all_logits && cur_M <= 12) ? cur_M : 1u;
            size_t x_off = (return_all_logits && cur_M <= 12) ? 0 : size_t(cur_M - 1) * 5120 * 2;
            GemmParams P{n_log, 129280, 5120};
            if (overlap_mtp_proj) {
                encode_fp8_linear(mtl, enc, b_main_hidden, mtp_main_proj, b_sub_out, cur_M, 0);
            }
            if (n_log == 1u && greedy_only) {
                uint32_t n_tgs = (129280u + 7u) / 8u;
                mtl.set_pso(enc, PSO_bf16_head_m1_fast_argmax);
                mtl.set_buf(enc, b_x, x_off, 0); mtl.set_buf(enc, head_w, 0, 1);
                mtl.set_buf(enc, b_tg_vals, 0, 2); mtl.set_buf(enc, b_tg_idxs, 0, 3);
                mtl.set_bytes(enc, &P, sizeof(P), 4);
                mtl.disp_tg(enc, MTLSizeMake(n_tgs, 1, 1), MTLSizeMake(128, 1, 1));
                membar(mtl, enc);

                mtl.set_pso(enc, PSO_reduce_tg_argmax);
                mtl.set_buf(enc, b_tg_vals, 0, 0); mtl.set_buf(enc, b_tg_idxs, 0, 1);
                mtl.set_buf(enc, b_argmax, 0, 2); mtl.set_bytes(enc, &n_tgs, 4, 3);
                mtl.disp_tg(enc, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
            } else if (n_log >= 2u && n_log <= 12u && greedy_only) {
                static const PsoId hfa[13] = {PSO_COUNT, PSO_COUNT, PSO_bf16_head_fast_argmax_m2, PSO_bf16_head_fast_argmax_m3,
                                              PSO_bf16_head_fast_argmax_m4, PSO_bf16_head_fast_argmax_m5, PSO_bf16_head_fast_argmax_m6,
                                              PSO_bf16_head_fast_argmax_m7, PSO_bf16_head_fast_argmax_m8, PSO_bf16_head_fast_argmax_m9,
                                              PSO_bf16_head_fast_argmax_m10, PSO_bf16_head_fast_argmax_m11, PSO_bf16_head_fast_argmax_m12};
                uint32_t n_tgs = (129280u + 3u) / 4u;
                mtl.set_pso(enc, hfa[n_log]);
                mtl.set_buf(enc, b_x, x_off, 0); mtl.set_buf(enc, head_w, 0, 1);
                mtl.set_buf(enc, b_tg_vals, 0, 2); mtl.set_buf(enc, b_tg_idxs, 0, 3);
                mtl.set_bytes(enc, &P, sizeof(P), 4);
                mtl.disp_tg(enc, MTLSizeMake(n_tgs, 1, 1), MTLSizeMake(128, 1, 1));
                membar(mtl, enc);

                mtl.set_pso(enc, PSO_reduce_tg_argmax_multi);
                mtl.set_buf(enc, b_tg_vals, 0, 0); mtl.set_buf(enc, b_tg_idxs, 0, 1);
                mtl.set_buf(enc, b_argmax, 0, 2); mtl.set_bytes(enc, &n_tgs, 4, 3);
                mtl.disp_tg(enc, MTLSizeMake(n_log, 1, 1), MTLSizeMake(256, 1, 1));
            } else {
                static const PsoId hk[13] = {PSO_COUNT, PSO_bf16_head_m1, PSO_bf16_head_m2, PSO_bf16_head_m3, PSO_bf16_head_m4,
                                             PSO_bf16_head_m5, PSO_bf16_head_m6, PSO_bf16_head_m7, PSO_bf16_head_m8,
                                             PSO_bf16_head_m9, PSO_bf16_head_m10, PSO_bf16_head_m11, PSO_bf16_head_m12};
                mtl.set_pso(enc, hk[n_log]);
                mtl.set_buf(enc, b_x, x_off, 0); mtl.set_buf(enc, head_w, 0, 1);
                mtl.set_buf(enc, b_logits, 0, 2); mtl.set_bytes(enc, &P, sizeof(P), 3);
                mtl.disp_tg(enc, MTLSizeMake((129280 + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1));
                membar(mtl, enc);

                GemmParams AP{n_log, 129280, 1};
                mtl.set_pso(enc, PSO_logits_argmax);
                mtl.set_buf(enc, b_logits, 0, 0); mtl.set_buf(enc, b_argmax, 0, 1);
                mtl.set_bytes(enc, &AP, sizeof(AP), 2);
                mtl.disp_tg(enc, MTLSizeMake(n_log, 1, 1), MTLSizeMake(256, 1, 1));
            }
            if (overlap_mtp_proj) {
                NormParams NP{cur_M, 5120, 1e-20f};
                mtl.set_pso(enc, PSO_rmsnorm_bf16);
                mtl.set_buf(enc, b_sub_out, 0, 0); mtl.set_buf(enc, mtp_main_norm, 0, 1);
                mtl.set_buf(enc, b_mtp_main_x, 0, 2); mtl.set_bytes(enc, &NP, sizeof(NP), 3);
                mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
            }
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (eng_grp) dispatch_group_wait(eng_grp, DISPATCH_TIME_FOREVER);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (gpu_ms_out) *gpu_ms_out = ms;
        if (!ced_encoder_only && cfg.load_lm_head) {
            uint32_t idx = (return_all_logits && cur_M <= 12) ? (cur_M - 1) : 0;
            return ((int32_t*)[b_argmax contents])[idx];
        }
        return 0;
    }
}

void DS41Engine::rollback_r2_tail(uint32_t accepted_idx, bool new_pos_is_odd) {
    if (!new_pos_is_odd || accepted_idx >= 12u) return;
    static const int r2_layers[3] = {2, 8, 14};
    for (int r = 0; r < 3; ++r) {
        if (r2_layers[r] >= cfg.num_layers) continue;
        const float* sk = ((const float*)[b_r2_snap_kv[r] contents]) + size_t(accepted_idx) * 512u;
        const float* sg = ((const float*)[b_r2_snap_gt[r] contents]) + size_t(accepted_idx) * 512u;
        std::memcpy([kv_caches[r2_layers[r]].comp_kv_st contents], sk, 512u * 4u);
        std::memcpy([kv_caches[r2_layers[r]].comp_sc_st contents], sg, 512u * 4u);
    }
}

void DS41Engine::commit_tree_alt(uint32_t alt_idx, int32_t alt_tok, uint32_t alt_pos, uint32_t trunk_len) {
    if (alt_idx >= 2u) return;
    @autoreleasepool {
        if (live_tokens.size() < alt_pos + 1u) live_tokens.resize(alt_pos + 1u, 0);
        live_tokens[alt_pos] = alt_tok;
        if (live_tokens.size() > alt_pos + 1u) live_tokens.resize(alt_pos + 1u);
        engram.update_tokens(&alt_tok, 1u, alt_pos);

        if ((alt_pos & 1u) == 0u) {
            rollback_r2_tail(trunk_len + alt_idx, true);
        }

        id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        size_t win_dst_off = size_t(alt_pos & 127u) * 512ULL * 2ULL;
        for (int i = 0; i < cfg.num_layers; ++i) {
            size_t win_src_off = (size_t(i) * 2ULL + size_t(alt_idx)) * 512ULL * 2ULL;
            [blit copyFromBuffer:b_tree_win_kv sourceOffset:win_src_off
                        toBuffer:kv_caches[i].win_kv destinationOffset:win_dst_off size:512ULL * 2ULL];
        }
        if ((alt_pos & 1u) == 1u) {
            static const int r2_layers[3] = {2, 8, 14};
            uint32_t c_r2 = alt_pos / 2u;
            for (int r = 0; r < 3; ++r) {
                if (r2_layers[r] >= cfg.num_layers) continue;
                size_t c_src = (size_t(r) * 2ULL + size_t(alt_idx)) * 512ULL * 2ULL;
                size_t k_src = (size_t(r) * 2ULL + size_t(alt_idx)) * 128ULL * 2ULL;
                [blit copyFromBuffer:b_tree_comp_kv sourceOffset:c_src
                            toBuffer:kv_caches[r2_layers[r]].comp_kv destinationOffset:size_t(c_r2) * 512ULL * 2ULL size:512ULL * 2ULL];
                [blit copyFromBuffer:b_tree_idx_k sourceOffset:k_src
                            toBuffer:kv_caches[r2_layers[r]].idx_k destinationOffset:size_t(c_r2) * 128ULL * 2ULL size:128ULL * 2ULL];
            }
        }
        if (20 < cfg.num_layers) {
            size_t c_src = (3ULL * 2ULL + size_t(alt_idx)) * 512ULL * 2ULL;
            size_t k_src = (3ULL * 2ULL + size_t(alt_idx)) * 128ULL * 2ULL;
            [blit copyFromBuffer:b_tree_comp_kv sourceOffset:c_src
                        toBuffer:kv_caches[20].comp_kv destinationOffset:size_t(alt_pos) * 512ULL * 2ULL size:512ULL * 2ULL];
            [blit copyFromBuffer:b_tree_idx_k sourceOffset:k_src
                        toBuffer:kv_caches[20].idx_k destinationOffset:size_t(alt_pos) * 128ULL * 2ULL size:128ULL * 2ULL];
        }
        if (has_mtp) {
            size_t mh_src = size_t(trunk_len + alt_idx) * 3ULL * 5120ULL * 2ULL;
            size_t mh_dst = 1ULL * 3ULL * 5120ULL * 2ULL;
            [blit copyFromBuffer:b_main_hidden sourceOffset:mh_src
                        toBuffer:b_main_hidden destinationOffset:mh_dst size:3ULL * 5120ULL * 2ULL];
            if (mtp_main_x_ready) {
                size_t mx_src = size_t(trunk_len + alt_idx) * 5120ULL * 2ULL;
                size_t mx_dst = 1ULL * 5120ULL * 2ULL;
                [blit copyFromBuffer:b_mtp_main_x sourceOffset:mx_src
                            toBuffer:b_mtp_main_x destinationOffset:mx_dst size:5120ULL * 2ULL];
            }
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
}

void DS41Engine::draft_mtp(int32_t last_tok, uint32_t start_pos, uint32_t n_new_mh, uint32_t mh_base_pos,
                           int32_t* out_drafts, float* out_conf, double* gpu_ms_out,
                           uint32_t B_draft, bool use_shortlist,
                           int32_t* out_alt, float* out_alt_prob) {
    @autoreleasepool {
        const uint32_t B = (B_draft == 11u) ? 11u : ((B_draft == 9u) ? 9u : ((B_draft == 7u) ? 7u : 5u));
        int32_t draft_in[11] = {last_tok, 128799, 128799, 128799, 128799, 128799, 128799, 128799, 128799, 128799, 128799};
        std::memcpy([b_tok_ids contents], draft_in, B * sizeof(int32_t));
        ((int32_t*)[b_argmax contents])[0] = last_tok;

        auto t0 = std::chrono::steady_clock::now();
        id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        id<MTLBuffer> cur_h = b_h, nxt_h = b_h_tmp;
        id<MTLBuffer> cur_pre = b_pre, nxt_pre = b_pre_next;

        bool need_mh_proj = (n_new_mh > 0u && !mtp_main_x_ready);
        mtp_main_x_ready = false;
        // WAVE 0 (CONCURRENT): mtp_main_proj (-> b_sub_out) [skipped when pre-computed in forward()!] + embed_lookup_expand_hc
        if (need_mh_proj) {
            encode_fp8_linear(mtl, enc, b_main_hidden, mtp_main_proj, b_sub_out, n_new_mh, 0);
        }
        {
            NormParams P{B, 5120, 1e-20f};
            mtl.set_pso(enc, PSO_embed_lookup_expand_hc);
            mtl.set_buf(enc, b_tok_ids, 0, 0); mtl.set_buf(enc, embed_w, 0, 1);
            mtl.set_buf(enc, cur_h, 0, 2); mtl.set_buf(enc, cur_pre, 0, 3);
            mtl.set_bytes(enc, &P, sizeof(P), 4);
            mtl.disp_th(enc, MTLSizeMake(5120, B, 1), MTLSizeMake(256, 1, 1));
        }
        membar(mtl, enc);

        // WAVE 1 (CONCURRENT): rmsnorm(b_sub_out -> b_mtp_main_x) + stage 0 hc_rms + hc_pre_rmsnorm
        if (need_mh_proj) {
            NormParams NP{n_new_mh, 5120, 1e-20f};
            mtl.set_pso(enc, PSO_rmsnorm_bf16);
            mtl.set_buf(enc, b_sub_out, 0, 0); mtl.set_buf(enc, mtp_main_norm, 0, 1);
            mtl.set_buf(enc, b_mtp_main_x, 0, 2); mtl.set_bytes(enc, &NP, sizeof(NP), 3);
            mtl.disp_tg(enc, MTLSizeMake(n_new_mh, 1, 1), MTLSizeMake(256, 1, 1));
        }
        encode_hc_rms(mtl, enc, cur_h, b_inv_rms, B);
        {
            NormParams NP{B, 5120, 1e-20f};
            mtl.set_pso(enc, PSO_hc_pre_rmsnorm);
            mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, cur_pre, 0, 1);
            [enc setBuffer:mtp_layers[0].attn_norm offset:0 atIndex:2]; mtl.set_buf(enc, b_x, 0, 3);
            mtl.set_bytes(enc, &NP, sizeof(NP), 4);
            mtl.disp_tg(enc, MTLSizeMake(B, 1, 1), MTLSizeMake(256, 1, 1));
        }
        membar(mtl, enc);

        for (int s = 0; s < 3; ++s) {
            const auto& L = mtp_layers[s];
            auto& C = mtp_kv_caches[s];

            // WAVE 2 (CONCURRENT): hc_attn_dots + L.wq_a + L.wkv(b_x -> b_kv) + L.wkv(b_mtp_main_x -> b_comp_kv_raw)
            encode_hc_dots(mtl, enc, cur_h, L.hc_attn_fn, b_inv_rms, b_hc_mixes, B);
            encode_fp8_linear(mtl, enc, b_x, L.wq_a, b_qr, B);
            encode_fp8_linear(mtl, enc, b_x, L.wkv, b_kv, B);
            if (n_new_mh > 0u) {
                encode_fp8_linear(mtl, enc, b_mtp_main_x, L.wkv, b_comp_kv_raw, n_new_mh);
            }
            membar(mtl, enc);

            // WAVE 3 (CONCURRENT): hc_attn_sinkhorn + q_norm + kv_norm + seed win_kv
            encode_hc_sinkhorn(mtl, enc, b_hc_mixes, L.hc_attn_scale, L.hc_attn_base, nxt_pre, b_post, b_comb, B);
            {
                NormParams NP{B, 1280, 1e-20f};
                mtl.set_pso(enc, PSO_rmsnorm_bf16);
                mtl.set_buf(enc, b_qr, 0, 0); mtl.set_buf(enc, L.q_norm, 0, 1);
                mtl.set_buf(enc, b_qr_norm, 0, 2); mtl.set_bytes(enc, &NP, sizeof(NP), 3);
                mtl.disp_tg(enc, MTLSizeMake(B, 1, 1), MTLSizeMake(256, 1, 1));
            }
            {
                NormParams NP{B, 512, 1e-20f};
                mtl.set_pso(enc, PSO_rmsnorm_bf16);
                mtl.set_buf(enc, b_kv, 0, 0); mtl.set_buf(enc, L.kv_norm, 0, 1);
                mtl.set_buf(enc, b_kv_norm, 0, 2); mtl.set_bytes(enc, &NP, sizeof(NP), 3);
                mtl.disp_tg(enc, MTLSizeMake(B, 1, 1), MTLSizeMake(256, 1, 1));
            }
            if (n_new_mh > 0u) {
                KvFusedParams KP{n_new_mh, mh_base_pos, 128, 0, 1e-20f};
                mtl.set_pso(enc, PSO_kv_norm_rope_win_write);
                mtl.set_buf(enc, b_comp_kv_raw, 0, 0); mtl.set_buf(enc, L.kv_norm, 0, 1);
                mtl.set_buf(enc, freqs_swa, 0, 2); mtl.set_buf(enc, b_latent, 0, 3);
                mtl.set_buf(enc, C.win_kv, 0, 4); mtl.set_bytes(enc, &KP, sizeof(KP), 5);
                mtl.disp_tg(enc, MTLSizeMake(n_new_mh, 1, 1), MTLSizeMake(128, 1, 1));
            }
            membar(mtl, enc);

            // WAVE 4 (CONCURRENT): fused wq_b_rope_v4_m{5,7} + rope_apply(b_kv_norm)
            {
                WqbRopeParams WP{B, L.wq_b.N, L.wq_b.K, start_pos + 1u};
                PsoId mwk = (B == 11u) ? PSO_wq_b_rope_v12_m11 : ((B == 9u) ? PSO_wq_b_rope_v12_m9 : ((B == 7u) ? PSO_wq_b_rope_v4_m7 : PSO_wq_b_rope_v4_m5));
                uint32_t mgx = (B <= 8u) ? ((L.wq_b.N + 3u) / 4u) : ((L.wq_b.N + 1u) / 2u);
                mtl.set_pso(enc, mwk);
                mtl.set_buf(enc, b_qr_norm, 0, 0); mtl.set_buf(enc, L.wq_b.w, 0, 1);
                mtl.set_buf(enc, L.wq_b.s, 0, 2); mtl.set_buf(enc, freqs_swa, 0, 3);
                mtl.set_buf(enc, b_q, 0, 4); mtl.set_bytes(enc, &WP, sizeof(WP), 5);
                mtl.disp_tg(enc, MTLSizeMake(mgx, 1, 1), MTLSizeMake(32, 1, 1));
            }
            {
                RopeParams RP{B, 1, 512, 64, start_pos + 1u, 0, 1};
                mtl.set_pso(enc, PSO_rope_apply);
                mtl.set_buf(enc, b_kv_norm, 0, 0); mtl.set_buf(enc, freqs_swa, 0, 1);
                mtl.set_bytes(enc, &RP, sizeof(RP), 2);
                mtl.disp_th(enc, MTLSizeMake(32, 1, B), MTLSizeMake(32, 1, 1));
            }
            membar(mtl, enc);

            // WAVE 5: V10 fused dspark_attn_v3 (inline inverse RoPE!) -> wo_a -> wo_b -> fused hc_post_rms_pre_norm
            {
                AttnParams AP{B, 64, 512, 128, 0, 0, start_pos, 0, 0, 1.0f / std::sqrt(512.0f)};
                mtl.set_pso(enc, PSO_dspark_attn_v3);
                mtl.set_buf(enc, b_q, 0, 0); mtl.set_buf(enc, C.win_kv, 0, 1);
                mtl.set_buf(enc, b_kv_norm, 0, 2); mtl.set_buf(enc, L.attn_sink, 0, 3);
                mtl.set_buf(enc, freqs_swa, 0, 4); mtl.set_buf(enc, b_attn_o, 0, 5);
                mtl.set_bytes(enc, &AP, sizeof(AP), 6);
                mtl.disp_tg(enc, MTLSizeMake(64, B, 1), MTLSizeMake(32, 1, 1));
                membar(mtl, enc);
            }
            encode_wo_a(mtl, enc, b_attn_o, L.wo_a, b_wo_a, B);
            membar(mtl, enc);
            encode_fp8_linear(mtl, enc, b_wo_a, L.wo_b, b_sub_out, B);
            membar(mtl, enc);
            {
                NormParams NP{B, 5120, 1e-20f};
                mtl.set_pso(enc, PSO_hc_post_rms_pre_norm);
                mtl.set_buf(enc, b_sub_out, 0, 0); mtl.set_buf(enc, cur_h, 0, 1);
                mtl.set_buf(enc, b_post, 0, 2); mtl.set_buf(enc, b_comb, 0, 3);
                mtl.set_buf(enc, nxt_pre, 0, 4); mtl.set_buf(enc, L.ffn_norm, 0, 5);
                mtl.set_buf(enc, nxt_h, 0, 6); mtl.set_buf(enc, b_inv_rms, 0, 7);
                mtl.set_buf(enc, b_x, 0, 8); mtl.set_bytes(enc, &NP, sizeof(NP), 9);
                mtl.disp_tg(enc, MTLSizeMake(B, 1, 1), MTLSizeMake(256, 1, 1));
                membar(mtl, enc);
            }
            std::swap(cur_h, nxt_h);
            std::swap(cur_pre, nxt_pre);

            // WAVE 6 (CONCURRENT): V10 MoE FFN (dedup_v4, deferred reduce!) overlapped with HC FFN dots + sinkhorn!
            encode_moe_ffn_concurrent(*this, enc, L, cur_h, nxt_pre, b_post, b_comb, b_x, b_sub_out, B, true, true);
            membar(mtl, enc);

            // WAVE 7: V10 MEGA-FUSED moe_reduce_hc_post_rms_pre_norm for next stage attn_norm (or mtp_out_norm)!
            {
                id<MTLBuffer> nxt_norm = (s < 2) ? mtp_layers[s + 1].attn_norm : mtp_out_norm;
                MoeHcFusedParams FP{B, 5120, L.topk_experts, 1e-20f};
                mtl.set_pso(enc, PSO_moe_reduce_hc_post_rms_pre_norm);
                mtl.set_buf(enc, b_moe_sorted_out, 0, 0); mtl.set_buf(enc, b_sh_out, 0, 1);
                mtl.set_buf(enc, cur_h, 0, 2); mtl.set_buf(enc, b_post, 0, 3);
                mtl.set_buf(enc, b_comb, 0, 4); mtl.set_buf(enc, nxt_pre, 0, 5);
                mtl.set_buf(enc, nxt_norm, 0, 6); mtl.set_buf(enc, nxt_h, 0, 7);
                mtl.set_buf(enc, b_inv_rms, 0, 8); mtl.set_buf(enc, b_x, 0, 9);
                mtl.set_bytes(enc, &FP, sizeof(FP), 10);
                mtl.disp_tg(enc, MTLSizeMake(B, 1, 1), MTLSizeMake(256, 1, 1));
                membar(mtl, enc);
            }
            std::swap(cur_h, nxt_h);
            std::swap(cur_pre, nxt_pre);
        }

        // V11 Single-CB LM head (Zero-Quantization All-ASCII+Special Shortlist OR Full 129K!) + B=5/7 Markov + Conf!
        {
            const bool sl = (use_shortlist && shortlist_size > 0u && head_w_short != nil && mtp_markov_head_short != nil);
            const uint32_t V_cur = sl ? shortlist_size : 129280u;
            id<MTLBuffer> cur_head = sl ? head_w_short : head_w;
            id<MTLBuffer> cur_mk_h = sl ? mtp_markov_head_short : mtp_markov_head;

            GemmParams P{B, V_cur, 5120};
            PsoId mhk = (B == 11u) ? PSO_bf16_head_m11 : ((B == 9u) ? PSO_bf16_head_m9 : ((B == 7u) ? PSO_bf16_head_m7 : PSO_bf16_head_m5));
            mtl.set_pso(enc, mhk);
            mtl.set_buf(enc, b_x, 0, 0); mtl.set_buf(enc, cur_head, 0, 1);
            mtl.set_buf(enc, b_logits_mtp, 0, 2); mtl.set_bytes(enc, &P, sizeof(P), 3);
            mtl.disp_tg(enc, MTLSizeMake((V_cur + 3u) / 4u, 1, 1), MTLSizeMake(128, 1, 1));
            membar(mtl, enc);

            uint32_t n_tgs = (V_cur + 127u) / 128u;
            for (uint32_t step = 0; step < B; ++step) {
                MarkovStepParams MP{step, V_cur, 256};
                if (step == 0u && out_alt != nullptr) {
                    mtl.set_pso(enc, PSO_markov_add_top3_tg_v15);
                    mtl.set_buf(enc, mtp_markov_embed, 0, 0);
                    mtl.set_buf(enc, cur_mk_h, 0, 1);
                    mtl.set_buf(enc, b_argmax, 0, 2);
                    mtl.set_buf(enc, b_logits_mtp, 0, 3);
                    mtl.set_buf(enc, b_tg_vals, 0, 4);
                    mtl.set_buf(enc, b_tg_idxs, 0, 5);
                    mtl.set_bytes(enc, &MP, sizeof(MP), 6);
                    mtl.disp_tg(enc, MTLSizeMake(n_tgs, 1, 1), MTLSizeMake(128, 1, 1));
                    membar(mtl, enc);

                    MarkovStepParams RP{step, n_tgs * 3u, uint32_t(sl ? 1u : 0u)};
                    mtl.set_pso(enc, PSO_reduce_tg_top3_step_v15);
                    mtl.set_buf(enc, b_tg_vals, 0, 0);
                    mtl.set_buf(enc, b_tg_idxs, 0, 1);
                    mtl.set_buf(enc, sl ? b_short_map : b_argmax, 0, 2);
                    mtl.set_buf(enc, b_argmax, 0, 3);
                    mtl.set_buf(enc, b_conf, 0, 4);
                    mtl.set_bytes(enc, &RP, sizeof(RP), 5);
                    mtl.disp_tg(enc, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
                    membar(mtl, enc);
                } else {
                    mtl.set_pso(enc, PSO_markov_add_argmax_tg_v10);
                    mtl.set_buf(enc, mtp_markov_embed, 0, 0);
                    mtl.set_buf(enc, cur_mk_h, 0, 1);
                    mtl.set_buf(enc, b_argmax, 0, 2);
                    mtl.set_buf(enc, b_logits_mtp, 0, 3);
                    mtl.set_buf(enc, b_tg_vals, 0, 4);
                    mtl.set_buf(enc, b_tg_idxs, 0, 5);
                    mtl.set_bytes(enc, &MP, sizeof(MP), 6);
                    mtl.disp_tg(enc, MTLSizeMake(n_tgs, 1, 1), MTLSizeMake(128, 1, 1));
                    membar(mtl, enc);

                    MarkovStepParams RP{step, n_tgs, 0};
                    if (sl) {
                        mtl.set_pso(enc, PSO_reduce_tg_argmax_step_mapped);
                        mtl.set_buf(enc, b_tg_vals, 0, 0);
                        mtl.set_buf(enc, b_tg_idxs, 0, 1);
                        mtl.set_buf(enc, b_short_map, 0, 2);
                        mtl.set_buf(enc, b_argmax, 0, 3);
                        mtl.set_bytes(enc, &RP, sizeof(RP), 4);
                    } else {
                        mtl.set_pso(enc, PSO_reduce_tg_argmax_step);
                        mtl.set_buf(enc, b_tg_vals, 0, 0);
                        mtl.set_buf(enc, b_tg_idxs, 0, 1);
                        mtl.set_buf(enc, b_argmax, 0, 2);
                        mtl.set_bytes(enc, &RP, sizeof(RP), 3);
                    }
                    mtl.disp_tg(enc, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
                    membar(mtl, enc);
                }
            }
            if (mtp_conf_proj != nil) {
                mtl.set_pso(enc, PSO_dspark_confidence_n);
                mtl.set_buf(enc, cur_h, 0, 0);
                mtl.set_buf(enc, cur_pre, 0, 1);
                mtl.set_buf(enc, mtp_markov_embed, 0, 2);
                mtl.set_buf(enc, b_argmax, 0, 3);
                mtl.set_buf(enc, mtp_conf_proj, 0, 4);
                mtl.set_buf(enc, b_conf, 0, 5);
                mtl.set_bytes(enc, &B, sizeof(B), 6);
                mtl.disp_tg(enc, MTLSizeMake(B, 1, 1), MTLSizeMake(256, 1, 1));
            }
        }
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

        const int32_t* res = (const int32_t*)[b_argmax contents];
        const float* cf = (const float*)[b_conf contents];
        for (uint32_t i = 0; i < B; ++i) {
            out_drafts[i] = res[i + 1u];
            if (out_conf) out_conf[i] = (mtp_conf_proj != nil) ? cf[i] : 0.9f;
        }
        if (out_alt) {
            out_alt[0] = res[16];
            out_alt[1] = res[17];
        }
        if (out_alt_prob) {
            out_alt_prob[0] = cf[17];
            out_alt_prob[1] = cf[18];
        }
        if (gpu_ms_out) *gpu_ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
}

int32_t DS41Engine::sample_logits(uint32_t slot, float temperature, float top_p, uint64_t& rng_state) {
    if (temperature <= 1e-4f) {
        return ((const int32_t*)[b_argmax contents])[slot];
    }
    const float* lg = ((const float*)[b_logits contents]) + size_t(slot) * 129280ULL;
    return arm64_sample_top_p(lg, 129280u, temperature, top_p, &rng_state);
}

static bool extract_img_prefix_sigs(const std::vector<ImageSpanSig>* img_sigs, uint32_t len,
                                    std::vector<ImageSpanSig>& out) {
    out.clear();
    if (!img_sigs || img_sigs->empty()) return true;
    for (const auto& sp : *img_sigs) {
        if (sp.start_pos >= len) continue;
        if (sp.start_pos + sp.n_tokens > len) return false; // boundary straddles an image span
        out.push_back(sp);
    }
    return true;
}

void DS41Engine::save_kv_snapshot(const std::vector<int32_t>& seq, uint32_t len, bool mtp_seeded, bool pinned,
                                  const std::vector<ImageSpanSig>* img_sigs) {
    if (len == 0 || len > seq.size()) return;
    std::vector<ImageSpanSig> prefix_imgs;
    if (!extract_img_prefix_sigs(img_sigs, len, prefix_imgs)) return;
    @autoreleasepool {
        KVSnapshot snap;
        snap.tokens.assign(seq.begin(), seq.begin() + len);
        snap.img_sigs = std::move(prefix_imgs);
        snap.win_kv.resize(size_t(cfg.num_layers) * 128u * 512u);
        for (int i = 0; i < cfg.num_layers; ++i) {
            std::memcpy(snap.win_kv.data() + size_t(i) * 128u * 512u,
                        [kv_caches[i].win_kv contents], 128u * 512u * 2u);
        }
        snap.has_mtp_kv = (has_mtp && mtp_seeded);
        if (snap.has_mtp_kv) {
            snap.mtp_win_kv.resize(3u * 128u * 512u);
            for (int s = 0; s < 3; ++s) {
                std::memcpy(snap.mtp_win_kv.data() + size_t(s) * 128u * 512u,
                            [mtp_kv_caches[s].win_kv contents], 128u * 512u * 2u);
            }
        }
        static const int r2_layers[3] = {2, 8, 14};
        for (int r = 0; r < 3; ++r) {
            if (r2_layers[r] < cfg.num_layers && kv_caches[r2_layers[r]].comp_kv_st) {
                std::memcpy(snap.r2_kv_st[r], [kv_caches[r2_layers[r]].comp_kv_st contents], 512u * 4u);
                std::memcpy(snap.r2_sc_st[r], [kv_caches[r2_layers[r]].comp_sc_st contents], 512u * 4u);
            }
        }
        // Full GPU-to-GPU blit of comp_kv + idx_k for all 4 KV source layers (survives interleaved requests!)
        static const int kv_src_layers[4] = {2, 8, 14, 20};
        id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        bool did_blit = false;
        for (int s = 0; s < 4; ++s) {
            int l = kv_src_layers[s];
            if (l >= cfg.num_layers || !layers[l].is_kv_source) continue;
            uint32_t comp_len = len / layers[l].compress_ratio;
            if (comp_len == 0) continue;
            size_t kb = size_t(comp_len) * 512ULL * 2ULL;
            size_t ib = size_t(comp_len) * 128ULL * 2ULL;
            snap.comp_kv[s] = [mtl.device newBufferWithLength:kb options:MTLResourceStorageModePrivate];
            snap.idx_k[s]   = [mtl.device newBufferWithLength:ib options:MTLResourceStorageModePrivate];
            snap.comp_kv_bytes[s] = kb;
            snap.idx_k_bytes[s]   = ib;
            [blit copyFromBuffer:kv_caches[l].comp_kv sourceOffset:0 toBuffer:snap.comp_kv[s] destinationOffset:0 size:kb];
            [blit copyFromBuffer:kv_caches[l].idx_k   sourceOffset:0 toBuffer:snap.idx_k[s]   destinationOffset:0 size:ib];
            did_blit = true;
        }
        [blit endEncoding];
        if (did_blit) { [cb commit]; [cb waitUntilCompleted]; }

        snap.pinned = pinned;
        for (size_t idx = 0; idx < kv_snapshots.size(); ++idx) {
            if (kv_snapshots[idx].tokens.size() == snap.tokens.size() &&
                kv_snapshots[idx].tokens == snap.tokens &&
                kv_snapshots[idx].img_sigs == snap.img_sigs) {
                snap.pinned = snap.pinned || kv_snapshots[idx].pinned;
                snap.disk_path = kv_snapshots[idx].disk_path;
                snap.used = kv_snapshots[idx].used;
                kv_snapshots.erase(kv_snapshots.begin() + idx);
                break;
            }
        }
        snap.used = kv_now_s();
        kv_snapshots.push_back(std::move(snap));

        // Bounded LRU eviction: preserve up to 4 pinned system-prefix snapshots, cap at 32 slots and 4 GiB GPU KV memory.
        auto snap_gpu_bytes = [](const KVSnapshot& s) -> size_t {
            size_t tot = 0;
            for (int k = 0; k < 4; ++k) tot += s.comp_kv_bytes[k] + s.idx_k_bytes[k];
            return tot;
        };
        constexpr size_t MAX_SLOTS = 32;
        constexpr size_t MAX_PINNED = 8;
        constexpr size_t MAX_GPU_BYTES = 36ULL << 30;

        size_t pinned_cnt = 0, total_gpu_bytes = 0;
        for (const auto& s : kv_snapshots) {
            if (s.pinned) ++pinned_cnt;
            total_gpu_bytes += snap_gpu_bytes(s);
        }
        while (pinned_cnt > MAX_PINNED) {
            bool erased = false;
            for (size_t idx = 0; idx + 1 < kv_snapshots.size(); ++idx) {
                if (kv_snapshots[idx].pinned) {
                    total_gpu_bytes -= snap_gpu_bytes(kv_snapshots[idx]);
                    kv_disk_spill(kv_snapshots[idx]);
                    kv_snapshots.erase(kv_snapshots.begin() + idx);
                    --pinned_cnt;
                    erased = true;
                    break;
                }
            }
            if (!erased) break;
        }
        while (kv_snapshots.size() > MAX_SLOTS || (total_gpu_bytes > MAX_GPU_BYTES && kv_snapshots.size() > 1)) {
            int victim = -1;
            for (size_t idx = 0; idx + 1 < kv_snapshots.size(); ++idx) {
                if (!kv_snapshots[idx].pinned) { victim = (int)idx; break; }
            }
            if (victim < 0) victim = 0;
            if (kv_snapshots[victim].pinned) --pinned_cnt;
            total_gpu_bytes -= snap_gpu_bytes(kv_snapshots[victim]);
            kv_disk_spill(kv_snapshots[victim]);
            kv_snapshots.erase(kv_snapshots.begin() + victim);
        }
    }
}

uint32_t DS41Engine::find_longest_common_prefix(const std::vector<int32_t>& prompt_ids, uint32_t max_len,
                                                const std::vector<ImageSpanSig>* img_sigs) const {
    uint32_t best = 0;
    uint32_t lim_p = std::min<uint32_t>(max_len, (uint32_t)prompt_ids.size());
    std::vector<ImageSpanSig> p_imgs;
    for (const auto& s : kv_snapshots) {
        uint32_t lim = std::min<uint32_t>(lim_p, (uint32_t)s.tokens.size());
        if (lim <= best) continue;
        uint32_t k = 0;
        while (k < lim && s.tokens[k] == prompt_ids[k]) ++k;
        if (k <= best) continue;
        if (img_sigs && !img_sigs->empty()) {
            // Clamp k so it never crosses a mismatched or straddling image span.
            uint32_t clamped = k;
            size_t si = 0;
            for (const auto& sp : *img_sigs) {
                if (sp.start_pos >= clamped) break;
                if (sp.start_pos + sp.n_tokens > clamped) { clamped = sp.start_pos; break; }
                if (si >= s.img_sigs.size() || !(s.img_sigs[si] == sp)) { clamped = sp.start_pos; break; }
                ++si;
            }
            if (si < s.img_sigs.size() && s.img_sigs[si].start_pos < clamped) {
                clamped = s.img_sigs[si].start_pos;
            }
            k = clamped;
        } else if (!s.img_sigs.empty()) {
            if (s.img_sigs[0].start_pos < k) k = s.img_sigs[0].start_pos;
        }
        if (k > best) best = k;
    }
    (void)p_imgs;
    return best;
}

uint32_t DS41Engine::restore_best_prefix(const std::vector<int32_t>& prompt_ids, bool& out_mtp_seeded,
                                         const std::vector<ImageSpanSig>* img_sigs) {
    out_mtp_seeded = false;
    int best_idx = -1;
    uint32_t best_len = 0;
    kv_disk_last = 0;
    std::vector<ImageSpanSig> prefix_imgs;
    for (int idx = 0; idx < (int)kv_snapshots.size(); ++idx) {
        const auto& s = kv_snapshots[idx];
        uint32_t L = (uint32_t)s.tokens.size();
        if (L == 0 || L >= prompt_ids.size() || L <= best_len) continue;
        if (std::memcmp(s.tokens.data(), prompt_ids.data(), L * sizeof(int32_t)) != 0) continue;
        if (!extract_img_prefix_sigs(img_sigs, L, prefix_imgs)) continue;
        if (prefix_imgs != s.img_sigs) continue;
        best_idx = idx;
        best_len = L;
    }
    // A file on disk may hold a longer prefix than memory does. The loaded
    // snapshot joins the pool and takes the same restore path as any other.
    auto try_disk = [&](uint32_t min_len) -> bool {
        const int d = kv_disk_find(prompt_ids, min_len);
        if (d < 0) return false;
        KVSnapshot loaded;
        if (!kv_disk_load(size_t(d), loaded)) return false;
        const uint32_t L = (uint32_t)loaded.tokens.size();
        if (L >= prompt_ids.size()) return false;
        if (has_mtp && !loaded.has_mtp_kv && prompt_ids.size() - L < 129u) return false;
        if (!extract_img_prefix_sigs(img_sigs, L, prefix_imgs) || prefix_imgs != loaded.img_sigs) return false;
        kv_snapshots.push_back(std::move(loaded));
        kv_snapshots.back().used = kv_now_s();
        best_idx = (int)kv_snapshots.size() - 1;
        best_len = L;
        return true;
    };
    if (best_idx < 0) {
        if (!try_disk(1u)) {
            reset_kv();
            return 0;
        }
    } else {
        try_disk(best_len + 1u);
    }
    @autoreleasepool {
        // Move matched snapshot to MRU tail
        if (best_idx + 1 < (int)kv_snapshots.size()) {
            KVSnapshot tmp = std::move(kv_snapshots[best_idx]);
            kv_snapshots.erase(kv_snapshots.begin() + best_idx);
            kv_snapshots.push_back(std::move(tmp));
            best_idx = (int)kv_snapshots.size() - 1;
        }
        kv_snapshots[size_t(best_idx)].used = kv_now_s();
        const auto& snap = kv_snapshots[best_idx];
        for (int i = 0; i < cfg.num_layers; ++i) {
            std::memcpy([kv_caches[i].win_kv contents],
                        snap.win_kv.data() + size_t(i) * 128u * 512u, 128u * 512u * 2u);
        }
        if (snap.has_mtp_kv && has_mtp) {
            for (int s = 0; s < 3; ++s) {
                std::memcpy([mtp_kv_caches[s].win_kv contents],
                            snap.mtp_win_kv.data() + size_t(s) * 128u * 512u, 128u * 512u * 2u);
            }
            out_mtp_seeded = true;
        }
        static const int r2_layers[3] = {2, 8, 14};
        for (int r = 0; r < 3; ++r) {
            if (r2_layers[r] < cfg.num_layers && kv_caches[r2_layers[r]].comp_kv_st) {
                std::memcpy([kv_caches[r2_layers[r]].comp_kv_st contents], snap.r2_kv_st[r], 512u * 4u);
                std::memcpy([kv_caches[r2_layers[r]].comp_sc_st contents], snap.r2_sc_st[r], 512u * 4u);
            }
        }
        static const int kv_src_layers[4] = {2, 8, 14, 20};
        id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        bool did_blit = false;
        for (int s = 0; s < 4; ++s) {
            int l = kv_src_layers[s];
            if (l >= cfg.num_layers || !layers[l].is_kv_source) continue;
            if (snap.comp_kv[s] != nil && snap.comp_kv_bytes[s] > 0) {
                [blit copyFromBuffer:snap.comp_kv[s] sourceOffset:0 toBuffer:kv_caches[l].comp_kv destinationOffset:0 size:snap.comp_kv_bytes[s]];
                [blit copyFromBuffer:snap.idx_k[s]   sourceOffset:0 toBuffer:kv_caches[l].idx_k   destinationOffset:0 size:snap.idx_k_bytes[s]];
                did_blit = true;
            }
        }
        [blit endEncoding];
        if (did_blit) { [cb commit]; [cb waitUntilCompleted]; }

        live_tokens = snap.tokens;
        wait_engram_prefetch();
        engram.reset();
        engram.update_tokens(snap.tokens.data(), best_len, 0);
        return best_len;
    }
}
void DS41Engine::kv_disk_scan_dir(const std::string& dir, bool cold) {
    DIR* d = ::opendir(dir.c_str());
    if (!d) return;
    size_t kept = 0, skipped = 0;
    uint64_t bytes = 0;
    while (struct dirent* ent = ::readdir(d)) {
        const std::string name = ent->d_name;
        if (name.size() < 4 || name.compare(name.size() - 3, 3, ".kv") != 0) continue;
        const std::string path = dir + "/" + name;
        int fd = ::open(path.c_str(), O_RDONLY);
        struct stat st;
        KvFileHeader h;
        bool ok = fd >= 0 && ::fstat(fd, &st) == 0 && kv_read_full(fd, &h, sizeof(h));
        if (ok) ok = kv_header_ok(h, kv_fingerprint, cfg.num_layers, cfg.max_seq_len, kv_window_tokens) && uint64_t(st.st_size) == kv_file_bytes(h, cfg.num_layers);
        if (ok) {
            std::vector<int32_t> tokens(h.n_tokens);
            ok = kv_read_full(fd, tokens.data(), size_t(h.n_tokens) * 4u) && kv_tokens_hash(tokens) == h.tokens_hash;
            if (ok) {
                KvDiskEntry e;
                e.tokens = std::move(tokens);
                e.has_mtp_kv = h.has_mtp_kv != 0u;
                e.cold = cold;
                e.path = path;
                e.bytes = uint64_t(st.st_size);
                e.used = uint64_t(st.st_mtime);
                kv_disk_index.push_back(std::move(e));
                ++kept;
                bytes += e.bytes;
            }
        }
        if (!ok) {
            ++skipped;
            std::printf("[kv-disk] ignored %s file: %s\n", cold ? "cold" : "warm", name.c_str());
        }
        if (fd >= 0) ::close(fd);
    }
    ::closedir(d);
    std::printf("[kv-disk] scanned %s dir %s: kept %zu, ignored %zu, %.2f GiB\n", cold ? "cold" : "warm", dir.c_str(), kept, skipped,
                double(bytes) / 1073741824.0);
}

void DS41Engine::kv_disk_init() {
    kv_disk_last = 0;
    if (cfg.kv_warm_dir.empty()) return;
    std::setvbuf(stdout, nullptr, _IOLBF, 0);   // tier lines must reach the log file at once, in order
    if (!kv_make_dirs(cfg.kv_warm_dir)) {
        std::printf("[kv-disk] warm dir unavailable, tiers off: %s\n", cfg.kv_warm_dir.c_str());
        return;
    }
    static const int kv_src_layers[4] = {2, 8, 14, 20};
    for (const auto& c : kv_caches)
        if (c.win_kv) {
            kv_window_tokens = uint32_t([c.win_kv length] / 1024u);
            break;
        }
    std::string layout = "DSKV1|" + std::to_string(cfg.num_layers);
    for (int s = 0; s < 4; ++s)
        layout += "|" + std::to_string(kv_src_layers[s]) + ":" + std::to_string(layers[size_t(kv_src_layers[s])].compress_ratio);
    layout += "|512|128|" + std::to_string(kv_window_tokens);
    // Identity of what produced the KV: the layout, then the tokenizer, the engram tables
    // and whatever config files the model directory carries. A missing file is a dash.
    std::string fp_in = layout;
    for (const char* kv_name : {"/tokenizer.bin", "/engram_tables.bin", "/config.json", "/tokenizer_config.json"}) {
        const std::string d = kv_digest_file(cfg.model_dir + kv_name);
        fp_in += std::string("|") + (d.empty() ? std::string("-") : d);
    }
    kv_fingerprint = kv_digest_bytes(fp_in.data(), fp_in.size());
    kv_disk_on = true;
    kv_disk_scan_dir(cfg.kv_warm_dir, false);
    if (!cfg.kv_cold_dir.empty()) {
        if (kv_make_dirs(cfg.kv_cold_dir)) kv_disk_scan_dir(cfg.kv_cold_dir, true);
        else std::printf("[kv-disk] cold dir unavailable, cold tier off: %s\n", cfg.kv_cold_dir.c_str());
    }
    {
        std::lock_guard<std::mutex> lk(kv_disk_mu);
        kv_enforce_locked(kv_disk_index, cfg);
    }
    std::printf("[kv-disk] tiers on: warm %s (cap %.2f GiB), cold %s (cap %.2f GiB), cold after %u s\n", cfg.kv_warm_dir.c_str(),
                double(cfg.kv_warm_bytes) / 1073741824.0, cfg.kv_cold_dir.empty() ? "off" : cfg.kv_cold_dir.c_str(),
                double(cfg.kv_cold_bytes) / 1073741824.0, cfg.kv_cold_after_s);
}

bool DS41Engine::kv_disk_serialize(const KVSnapshot& snap, std::vector<uint8_t>& out) const {
    static const int kv_src_layers[4] = {2, 8, 14, 20};
    const uint32_t n = (uint32_t)snap.tokens.size();
    KvFileHeader h;
    std::memset(&h, 0, sizeof(h));
    std::memcpy(h.magic, "DSKV0001", 8);
    h.version = 1u;
    h.num_layers = (uint32_t)cfg.num_layers;
    h.n_tokens = n;
    h.has_mtp_kv = snap.has_mtp_kv ? 1u : 0u;
    size_t gpu = 0;
    for (int s = 0; s < 4; ++s) {
        h.kv_src[s] = (uint32_t)kv_src_layers[s];
        h.compress[s] = (uint32_t)layers[size_t(kv_src_layers[s])].compress_ratio;
        h.comp_bytes[s] = snap.comp_kv_bytes[s];
        h.idx_bytes[s] = snap.idx_k_bytes[s];
        gpu += snap.comp_kv_bytes[s] + snap.idx_k_bytes[s];
    }
    h.tokens_hash = kv_tokens_hash(snap.tokens);
    std::memcpy(h.fingerprint, kv_fingerprint.c_str(), 64);
    h.window_tokens = kv_window_tokens;
    const size_t win = size_t(cfg.num_layers) * size_t(kv_window_tokens) * 512u * 2u;
    const size_t mwin = snap.has_mtp_kv ? size_t(3) * size_t(kv_window_tokens) * 512u * 2u : 0u;
    if (snap.win_kv.size() * 2u != win || gpu == 0) return false;
    out.assign(kv_file_bytes(h, cfg.num_layers), 0);
    size_t o = 0;
    std::memcpy(out.data() + o, &h, sizeof(h));
    o += sizeof(h);
    std::memcpy(out.data() + o, snap.tokens.data(), size_t(n) * 4u);
    o += size_t(n) * 4u;
    std::memcpy(out.data() + o, snap.win_kv.data(), win);
    o += win;
    if (mwin) {
        if (snap.mtp_win_kv.size() * 2u != mwin) return false;
        std::memcpy(out.data() + o, snap.mtp_win_kv.data(), mwin);
        o += mwin;
    }
    std::memcpy(out.data() + o, snap.r2_kv_st, sizeof(snap.r2_kv_st));
    o += sizeof(snap.r2_kv_st);
    std::memcpy(out.data() + o, snap.r2_sc_st, sizeof(snap.r2_sc_st));
    o += sizeof(snap.r2_sc_st);
    @autoreleasepool {
        id<MTLBuffer> stage = [mtl.device newBufferWithLength:gpu options:MTLResourceStorageModeShared];
        if (stage == nil) return false;
        id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        size_t off = 0;
        for (int s = 0; s < 4; ++s) {
            if (snap.comp_kv_bytes[s]) {
                [bl copyFromBuffer:snap.comp_kv[s] sourceOffset:0 toBuffer:stage destinationOffset:off size:snap.comp_kv_bytes[s]];
                off += snap.comp_kv_bytes[s];
            }
            if (snap.idx_k_bytes[s]) {
                [bl copyFromBuffer:snap.idx_k[s] sourceOffset:0 toBuffer:stage destinationOffset:off size:snap.idx_k_bytes[s]];
                off += snap.idx_k_bytes[s];
            }
        }
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        std::memcpy(out.data() + o, [stage contents], gpu);
    }
    return true;
}

bool DS41Engine::kv_disk_store(KVSnapshot& snap, bool wait) {
    if (!kv_disk_on || snap.tokens.empty() || !snap.img_sigs.empty()) return false;
    if (uint64_t(snap.tokens.size()) >= cfg.max_seq_len) return false;
    if (!snap.disk_path.empty()) return true;
    const std::string name = kv_hex(kv_tokens_hash(snap.tokens)) + "-" + std::to_string(snap.tokens.size()) + ".kv";
    const std::string final_path = cfg.kv_warm_dir + "/" + name;
    {
        std::lock_guard<std::mutex> lk(kv_disk_mu);
        for (const auto& e : kv_disk_index)
            if (e.tokens == snap.tokens) {
                snap.disk_path = e.path;
                return true;
            }
    }
    struct statvfs vf;
    const uint64_t estimate = uint64_t(snap.tokens.size()) * 3200u + (16u << 20);
    if (::statvfs(cfg.kv_warm_dir.c_str(), &vf) == 0 && uint64_t(vf.f_bavail) * uint64_t(vf.f_frsize) < (2ULL << 30) + estimate) {
        std::printf("[kv-disk] warm volume low on space, entry of %zu tokens not written\n", snap.tokens.size());
        return false;
    }
    std::vector<uint8_t> payload;
    if (!kv_disk_serialize(snap, payload)) {
        std::printf("[kv-disk] could not serialise an entry of %zu tokens\n", snap.tokens.size());
        return false;
    }
    const uint64_t bytes = payload.size(), now = kv_now_s();
    const uint64_t used = snap.used ? snap.used : now;
    const bool mtp = snap.has_mtp_kv;
    auto body = [payload = std::move(payload), final_path, used]() -> bool {
        const std::string tmp = final_path + ".tmp";
        ::unlink(tmp.c_str());
        int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
        if (fd < 0) return false;
        size_t done = 0;
        while (done < payload.size()) {
            ssize_t w = ::write(fd, payload.data() + done, payload.size() - done);
            if (w <= 0) {
                if (w < 0 && errno == EINTR) continue;
                ::close(fd);
                ::unlink(tmp.c_str());
                return false;
            }
            done += size_t(w);
        }
        ::close(fd);
        if (::rename(tmp.c_str(), final_path.c_str()) != 0) {
            ::unlink(tmp.c_str());
            return false;
        }
        const struct timespec ts[2] = {{(time_t)used, 0}, {(time_t)used, 0}};
        ::utimensat(AT_FDCWD, final_path.c_str(), ts, 0);
        return true;
    };
    auto finish = [this, tokens = snap.tokens, mtp, final_path, bytes, used](bool ok) {
        if (!ok) {
            std::printf("[kv-disk] write failed: %s\n", kv_basename(final_path).c_str());
            return;
        }
        std::lock_guard<std::mutex> lk(kv_disk_mu);
        bool known = false;
        for (const auto& e : kv_disk_index)
            if (e.path == final_path) known = true;
        if (!known) {
            KvDiskEntry e;
            e.tokens = tokens;
            e.has_mtp_kv = mtp;
            e.cold = false;
            e.path = final_path;
            e.bytes = bytes;
            e.used = used;
            kv_disk_index.push_back(std::move(e));
        }
        std::printf("[kv-disk] stored %zu tokens, %.1f MiB: %s\n", tokens.size(), double(bytes) / 1048576.0, kv_basename(final_path).c_str());
        kv_enforce_locked(kv_disk_index, cfg);
    };
    snap.disk_path = final_path;
    if (wait) {
        std::lock_guard<std::mutex> w(kv_disk_write_mu);
        finish(body());
    } else {
        ++kv_disk_inflight;
        std::thread([this, body = std::move(body), finish = std::move(finish)]() mutable {
            std::lock_guard<std::mutex> w(this->kv_disk_write_mu);
            finish(body());
            --this->kv_disk_inflight;
        }).detach();
    }
    return true;
}

bool DS41Engine::kv_disk_load(size_t idx, KVSnapshot& snap) {
    KvDiskEntry e;
    {
        std::lock_guard<std::mutex> lk(kv_disk_mu);
        if (idx >= kv_disk_index.size()) return false;
        e = kv_disk_index[idx];
    }
    const int fd = ::open(e.path.c_str(), O_RDONLY);
    struct stat st;
    if (fd < 0 || ::fstat(fd, &st) != 0 || uint64_t(st.st_size) != e.bytes || e.bytes < sizeof(KvFileHeader)) {
        if (fd >= 0) ::close(fd);
        return false;
    }
    std::vector<uint8_t> data(e.bytes);
    const bool got = kv_read_full(fd, data.data(), data.size());
    ::close(fd);
    KvFileHeader h;
    std::memcpy(&h, data.data(), sizeof(h));
    if (!got || !kv_header_ok(h, kv_fingerprint, cfg.num_layers, cfg.max_seq_len, kv_window_tokens) || kv_file_bytes(h, cfg.num_layers) != e.bytes) return false;
    size_t o = sizeof(h);
    snap.tokens.assign(reinterpret_cast<const int32_t*>(data.data() + o), reinterpret_cast<const int32_t*>(data.data() + o) + h.n_tokens);
    o += size_t(h.n_tokens) * 4u;
    if (kv_tokens_hash(snap.tokens) != h.tokens_hash || snap.tokens != e.tokens) return false;
    snap.win_kv.assign(size_t(cfg.num_layers) * size_t(h.window_tokens) * 512u, 0);
    std::memcpy(snap.win_kv.data(), data.data() + o, snap.win_kv.size() * 2u);
    o += snap.win_kv.size() * 2u;
    snap.has_mtp_kv = h.has_mtp_kv != 0u;
    snap.mtp_win_kv.clear();
    if (snap.has_mtp_kv) {
        snap.mtp_win_kv.assign(size_t(3) * size_t(h.window_tokens) * 512u, 0);
        std::memcpy(snap.mtp_win_kv.data(), data.data() + o, snap.mtp_win_kv.size() * 2u);
        o += snap.mtp_win_kv.size() * 2u;
    }
    std::memcpy(snap.r2_kv_st, data.data() + o, sizeof(snap.r2_kv_st));
    o += sizeof(snap.r2_kv_st);
    std::memcpy(snap.r2_sc_st, data.data() + o, sizeof(snap.r2_sc_st));
    o += sizeof(snap.r2_sc_st);
    @autoreleasepool {
        for (int s = 0; s < 4; ++s) {
            snap.comp_kv[s] = nil;
            snap.idx_k[s] = nil;
            snap.comp_kv_bytes[s] = size_t(h.comp_bytes[s]);
            snap.idx_k_bytes[s] = size_t(h.idx_bytes[s]);
            if (snap.comp_kv_bytes[s]) {
                snap.comp_kv[s] = [mtl.device newBufferWithBytes:data.data() + o length:(NSUInteger)snap.comp_kv_bytes[s] options:MTLResourceStorageModeShared];
                o += snap.comp_kv_bytes[s];
            }
            if (snap.idx_k_bytes[s]) {
                snap.idx_k[s] = [mtl.device newBufferWithBytes:data.data() + o length:(NSUInteger)snap.idx_k_bytes[s] options:MTLResourceStorageModeShared];
                o += snap.idx_k_bytes[s];
            }
            if ((snap.comp_kv_bytes[s] && snap.comp_kv[s] == nil) || (snap.idx_k_bytes[s] && snap.idx_k[s] == nil)) return false;
        }
    }
    if (o != data.size()) return false;
    snap.pinned = false;
    snap.disk_path = e.path;
    snap.used = kv_now_s();
    kv_disk_last = h.n_tokens;
    ::utimensat(AT_FDCWD, e.path.c_str(), nullptr, 0);
    {
        std::lock_guard<std::mutex> lk(kv_disk_mu);
        kv_disk_index[idx].used = kv_now_s();
    }
    std::printf("[kv-disk] loaded %u tokens, %.1f MiB from %s: %s%s\n", h.n_tokens, double(e.bytes) / 1048576.0,
                kv_disk_hit_cold ? "cold" : "warm", kv_basename(e.path).c_str(),
                kv_disk_hit_cold && !e.cold ? " (promoted to warm)" : "");
    return true;
}

int DS41Engine::kv_disk_find(const std::vector<int32_t>& prompt_ids, uint32_t min_len) {
    if (!kv_disk_on || min_len == 0u) return -1;
    std::lock_guard<std::mutex> lk(kv_disk_mu);
    int best = -1;
    size_t best_len = min_len - 1u;
    for (size_t i = 0; i < kv_disk_index.size(); ++i) {
        const auto& e = kv_disk_index[i];
        if (e.tokens.size() <= best_len || e.tokens.size() >= prompt_ids.size()) continue;
        if (std::memcmp(e.tokens.data(), prompt_ids.data(), e.tokens.size() * sizeof(int32_t)) != 0) continue;
        best = int(i);
        best_len = e.tokens.size();
    }
    if (best >= 0) {
        kv_disk_hit_cold = kv_disk_index[size_t(best)].cold;
        kv_disk_index[size_t(best)].used = kv_now_s();
        // A cold entry that was just used goes back to the warm tier at once, when it fits.
        kv_promote_locked(kv_disk_index, cfg, size_t(best));
    }
    return best;
}

void DS41Engine::kv_disk_enforce() {
    if (!kv_disk_on) return;
    std::lock_guard<std::mutex> lk(kv_disk_mu);
    kv_enforce_locked(kv_disk_index, cfg);
}

void DS41Engine::kv_disk_wait_idle(double budget_s) {
    const auto t0 = std::chrono::steady_clock::now();
    while (kv_disk_inflight.load() > 0 &&
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < budget_s)
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    if (kv_disk_inflight.load() > 0)
        std::printf("[kv-disk] %d background writes still running at exit\n", kv_disk_inflight.load());
}

void DS41Engine::kv_disk_spill(KVSnapshot& snap) {
    if (!kv_disk_on || snap.tokens.empty() || !snap.img_sigs.empty() || !snap.disk_path.empty()) return;
    // The GPU part is copied out here; the file write itself continues in the background.
    kv_disk_store(snap, false);
}

void DS41Engine::kv_disk_flush_all(double budget_s) {
    if (!kv_disk_on) return;
    const auto t0 = std::chrono::steady_clock::now();
    size_t stored = 0;
    for (size_t i = kv_snapshots.size(); i-- > 0;) {
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > budget_s) break;
        KVSnapshot& s = kv_snapshots[i];
        if (s.img_sigs.empty() && s.disk_path.empty() && !s.tokens.empty() && kv_disk_store(s, false)) ++stored;
    }
    const double left = budget_s - std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    kv_disk_drain(left > 0.0 ? left : 0.0);
    std::printf("[kv-disk] stop flush: %zu snapshots handed to disk, %zu in memory\n", stored, kv_snapshots.size());
}

void DS41Engine::kv_disk_drain(double budget_s) {
    const auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < budget_s) {
        if (kv_disk_write_mu.try_lock()) {
            kv_disk_write_mu.unlock();
            return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}

} // namespace ds41
