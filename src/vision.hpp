#pragma once
#include "metal_ctx.hpp"
#include "safetensors.hpp"
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace ds41 {

struct VitBlockWeights {
    id<MTLBuffer> norm1 = nil;
    id<MTLBuffer> wqkv_w = nil, wqkv_b = nil;
    id<MTLBuffer> wo_w = nil, wo_b = nil;
    id<MTLBuffer> norm2 = nil;
    id<MTLBuffer> mlp_w1 = nil, mlp_w2 = nil;
};

struct EncodedImageSpan {
    uint32_t start_pos = 0;   // token index in prompt_ids
    uint32_t n_tokens = 0;    // n_llm_h * (n_llm_w + 1) + 2
    uint32_t n_llm_h = 0;
    uint32_t n_llm_w = 0;
    uint64_t content_hash = 0; // FNV-1a hash of source image URL/data for exact KV prefix caching
    id<MTLBuffer> embeds = nil; // [n_tokens, 5120] BF16
};

struct PreprocessedImage {
    uint32_t n_vit_h = 0, n_vit_w = 0;
    uint32_t n_llm_h = 0, n_llm_w = 0;
    std::vector<uint16_t> patches_bf16; // [n_vit_h * n_vit_w, 588]
};

static inline uint16_t float_to_bf16_rne(float f) {
#if defined(__aarch64__)
    uint16_t out;
    __asm__("bfcvt %h0, %s1" : "=w"(out) : "w"(f));
    return out;
#else
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
#endif
}

struct VisionEncoder {
    bool enabled = false;
    static constexpr uint32_t N_LAYERS = 32;
    static constexpr uint32_t DIM = 1024;
    static constexpr uint32_t HEADS = 16;
    static constexpr uint32_t HEAD_DIM = 64;
    static constexpr uint32_t INTER_DIM = 2816;
    static constexpr uint32_t PATCH_SIZE = 14;
    static constexpr uint32_t DOWNSAMPLE = 3;
    static constexpr uint32_t MAX_TOKENS = 1024;
    static constexpr uint32_t MIN_PIXELS = 295936;
    static constexpr float    ROPE_THETA = 10000.0f;

    id<MTLBuffer> patch_w = nil, patch_b = nil;
    std::vector<VitBlockWeights> blocks;
    id<MTLBuffer> final_norm = nil;
    id<MTLBuffer> aligner_w1_w = nil, aligner_w1_b = nil;
    id<MTLBuffer> aligner_w2_w = nil, aligner_w2_b = nil;
    std::vector<uint16_t> img_start_cpu, img_newline_cpu, img_end_cpu;

    static id<MTLBuffer> load_priv_bf16(MetalCtx& mtl, const SafetensorsRepo& repo, const std::string& name) {
        auto it = repo.tensors.find(name);
        if (it == repo.tensors.end()) return nil;
        size_t nb = it->second.nbytes;
        id<MTLBuffer> stg = mtl.alloc_staging(nb);
        if (!repo.read_tensor(name, [stg contents], nb)) return nil;
        return mtl.upload_private_ro(stg, nb);
    }

    static bool load_cpu_bf16(const SafetensorsRepo& repo, const std::string& name, std::vector<uint16_t>& out) {
        auto it = repo.tensors.find(name);
        if (it == repo.tensors.end()) return false;
        out.resize(it->second.nbytes / 2);
        return repo.read_tensor(name, out.data(), it->second.nbytes);
    }

    bool init(MetalCtx& mtl, const SafetensorsRepo& repo) {
        if (repo.tensors.find("vision.patch_embed.proj.weight") == repo.tensors.end()) {
            enabled = false;
            return false;
        }
        auto t0 = std::chrono::steady_clock::now();
        patch_w = load_priv_bf16(mtl, repo, "vision.patch_embed.proj.weight");
        patch_b = load_priv_bf16(mtl, repo, "vision.patch_embed.proj.bias");
        blocks.resize(N_LAYERS);
        for (uint32_t i = 0; i < N_LAYERS; ++i) {
            std::string p = "vision.blocks." + std::to_string(i) + ".";
            auto& b = blocks[i];
            b.norm1  = load_priv_bf16(mtl, repo, p + "norm1.weight");
            b.wqkv_w = load_priv_bf16(mtl, repo, p + "attn.wqkv.weight");
            b.wqkv_b = load_priv_bf16(mtl, repo, p + "attn.wqkv.bias");
            b.wo_w   = load_priv_bf16(mtl, repo, p + "attn.wo.weight");
            b.wo_b   = load_priv_bf16(mtl, repo, p + "attn.wo.bias");
            b.norm2  = load_priv_bf16(mtl, repo, p + "norm2.weight");
            b.mlp_w1 = load_priv_bf16(mtl, repo, p + "mlp.w1.weight");
            b.mlp_w2 = load_priv_bf16(mtl, repo, p + "mlp.w2.weight");
        }
        final_norm   = load_priv_bf16(mtl, repo, "vision.norm.weight");
        aligner_w1_w = load_priv_bf16(mtl, repo, "aligner.w1.weight");
        aligner_w1_b = load_priv_bf16(mtl, repo, "aligner.w1.bias");
        aligner_w2_w = load_priv_bf16(mtl, repo, "aligner.w2.weight");
        aligner_w2_b = load_priv_bf16(mtl, repo, "aligner.w2.bias");
        load_cpu_bf16(repo, "image_start", img_start_cpu);
        load_cpu_bf16(repo, "image_newline", img_newline_cpu);
        load_cpu_bf16(repo, "image_end", img_end_cpu);

        if (!patch_w || !final_norm || !aligner_w1_w || !aligner_w2_w ||
            img_start_cpu.size() != 5120 || img_newline_cpu.size() != 5120 || img_end_cpu.size() != 5120) {
            enabled = false;
            return false;
        }
        enabled = true;
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("Loaded DeepSeek-V4.1 Vision Tower (32L ViT + 3x3 Aligner, %.1fs)\n", dt);
        return true;
    }

    static uint32_t num_image_tokens(uint32_t h, uint32_t w) { return h * (w + 1u) + 2u; }

    static void plan_image_grid(int orig_w, int orig_h, uint32_t& out_llm_h, uint32_t& out_llm_w,
                                uint32_t& out_best_h, uint32_t& out_best_w) {
        double w = (double)orig_w, h = (double)orig_h;
        if (w * h > 0.0 && w * h < (double)MIN_PIXELS) {
            double ratio = std::sqrt((double)MIN_PIXELS / (w * h));
            w = (double)((int)(w * ratio));
            h = (double)((int)(h * ratio));
        }
        uint32_t bw = (uint32_t)std::ceil(w / (double)PATCH_SIZE) * PATCH_SIZE;
        uint32_t bh = (uint32_t)std::ceil(h / (double)PATCH_SIZE) * PATCH_SIZE;
        auto calc_llm = [&](uint32_t ph, uint32_t pw, uint32_t& lh, uint32_t& lw) {
            lh = ((ph / PATCH_SIZE) + DOWNSAMPLE - 1u) / DOWNSAMPLE;
            lw = ((pw / PATCH_SIZE) + DOWNSAMPLE - 1u) / DOWNSAMPLE;
        };
        calc_llm(bh, bw, out_llm_h, out_llm_w);
        if (num_image_tokens(out_llm_h, out_llm_w) > MAX_TOKENS) {
            double r = h / std::max(w, 1.0);
            double max_w_f = std::sqrt((double)(MAX_TOKENS - 2u) / r + 0.25) - 0.5;
            double max_h_f = max_w_f * r;
            uint32_t cell = PATCH_SIZE * DOWNSAMPLE;
            if (max_w_f < 1.0) {
                bh = ((MAX_TOKENS - 2u) / 2u) * cell;
                bw = cell;
            } else if (max_h_f < 1.0) {
                bh = cell;
                bw = (MAX_TOKENS - 3u) * cell;
            } else {
                double beta = std::min(std::floor(max_w_f) * cell / w, std::floor(max_h_f) * cell / h);
                bh = std::max(PATCH_SIZE, (uint32_t)std::floor(h * beta / PATCH_SIZE) * PATCH_SIZE);
                bw = std::max(PATCH_SIZE, (uint32_t)std::floor(w * beta / PATCH_SIZE) * PATCH_SIZE);
            }
            calc_llm(bh, bw, out_llm_h, out_llm_w);
        }
        out_best_h = bh;
        out_best_w = bw;
    }

    static bool decode_url_to_patches(const std::string& url, PreprocessedImage& out, std::string& err) {
        @autoreleasepool {
            NSData* imgData = nil;
            if (url.rfind("data:", 0) == 0) {
                size_t comma = url.find(',');
                if (comma == std::string::npos) { err = "malformed data URL"; return false; }
                NSString* b64 = [NSString stringWithUTF8String:url.c_str() + comma + 1];
                imgData = [[NSData alloc] initWithBase64EncodedString:b64 options:NSDataBase64DecodingIgnoreUnknownCharacters];
            } else if (url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0) {
                NSURL* nsurl = [NSURL URLWithString:[NSString stringWithUTF8String:url.c_str()]];
                if (!nsurl) { err = "invalid image URL"; return false; }
                NSURLRequest* req = [NSURLRequest requestWithURL:nsurl cachePolicy:NSURLRequestReloadIgnoringLocalCacheData timeoutInterval:15.0];
                dispatch_semaphore_t sem = dispatch_semaphore_create(0);
                __block NSData* fetched = nil;
                NSURLSessionDataTask* task = [[NSURLSession sharedSession] dataTaskWithRequest:req completionHandler:^(NSData* d, NSURLResponse* r, NSError* e) {
                    if (!e && d) fetched = d;
                    dispatch_semaphore_signal(sem);
                }];
                [task resume];
                dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 16LL * NSEC_PER_SEC));
                imgData = fetched;
            } else {
                // Raw base64 fallback
                NSString* b64 = [NSString stringWithUTF8String:url.c_str()];
                imgData = [[NSData alloc] initWithBase64EncodedString:b64 options:NSDataBase64DecodingIgnoreUnknownCharacters];
            }
            if (!imgData || [imgData length] == 0) { err = "failed to load image bytes"; return false; }

            CGImageSourceRef src = CGImageSourceCreateWithData((__bridge CFDataRef)imgData, NULL);
            if (!src) { err = "CGImageSourceCreateWithData failed"; return false; }
            CGImageRef cgImg = CGImageSourceCreateImageAtIndex(src, 0, NULL);
            CFRelease(src);
            if (!cgImg) { err = "failed to decode image"; return false; }

            int orig_w = (int)CGImageGetWidth(cgImg);
            int orig_h = (int)CGImageGetHeight(cgImg);
            if (orig_w <= 0 || orig_h <= 0) { CGImageRelease(cgImg); err = "empty image"; return false; }

            uint32_t best_h = 0, best_w = 0;
            plan_image_grid(orig_w, orig_h, out.n_llm_h, out.n_llm_w, best_h, best_w);
            out.n_vit_h = best_h / PATCH_SIZE;
            out.n_vit_w = best_w / PATCH_SIZE;

            // Letterbox pad to (best_w, best_h) with RGB (127, 127, 127), matching PIL.ImageOps.pad!
            std::vector<uint8_t> rgba(size_t(best_w) * best_h * 4u, 127);
            for (size_t i = 3; i < rgba.size(); i += 4) rgba[i] = 255;

            CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
            CGContextRef ctx = CGBitmapContextCreate(rgba.data(), best_w, best_h, 8, best_w * 4u, cs,
                                                     uint32_t(kCGImageAlphaNoneSkipLast) | uint32_t(kCGBitmapByteOrder32Big));
            CGColorSpaceRelease(cs);
            if (!ctx) { CGImageRelease(cgImg); err = "CGBitmapContextCreate failed"; return false; }

            CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
            CGContextSetRGBFillColor(ctx, 127.0 / 255.0, 127.0 / 255.0, 127.0 / 255.0, 1.0);
            CGContextFillRect(ctx, CGRectMake(0, 0, best_w, best_h));

            double scale = std::min((double)best_w / (double)orig_w, (double)best_h / (double)orig_h);
            double dw = std::round(orig_w * scale);
            double dh = std::round(orig_h * scale);
            double ox = std::floor((best_w - dw) * 0.5);
            double oy = std::floor((best_h - dh) * 0.5);
            CGContextDrawImage(ctx, CGRectMake(ox, oy, dw, dh), cgImg);
            CGContextRelease(ctx);
            CGImageRelease(cgImg);

            // Pack [n_vit_h * n_vit_w, 3, 14, 14] normalized (px/255 - 0.5)/0.5 -> BF16
            uint32_t n_patches = out.n_vit_h * out.n_vit_w;
            out.patches_bf16.resize(size_t(n_patches) * 3u * PATCH_SIZE * PATCH_SIZE);
            for (uint32_t ph = 0; ph < out.n_vit_h; ++ph) {
                for (uint32_t pw = 0; pw < out.n_vit_w; ++pw) {
                    uint16_t* dst = out.patches_bf16.data() + size_t(ph * out.n_vit_w + pw) * 588u;
                    for (uint32_t c = 0; c < 3u; ++c) {
                        for (uint32_t dy = 0; dy < PATCH_SIZE; ++dy) {
                            uint32_t y = ph * PATCH_SIZE + dy;
                            for (uint32_t dx = 0; dx < PATCH_SIZE; ++dx) {
                                uint32_t x = pw * PATCH_SIZE + dx;
                                uint8_t px = rgba[(size_t(y) * best_w + x) * 4u + c];
                                float v = ((float(px) / 255.0f) - 0.5f) / 0.5f;
                                dst[c * 196u + dy * PATCH_SIZE + dx] = float_to_bf16_rne(v);
                            }
                        }
                    }
                }
            }
            return true;
        }
    }

    bool encode_image_span(MetalCtx& mtl, const PreprocessedImage& img, uint32_t start_pos, EncodedImageSpan& out) {
        if (!enabled) return false;
        @autoreleasepool {
            const uint32_t N = img.n_vit_h * img.n_vit_w;
            const uint32_t n_blks = img.n_llm_h * img.n_llm_w;
            const uint32_t n_span = num_image_tokens(img.n_llm_h, img.n_llm_w);

            // Compute exact 2D RoPE cos/sin [N, 32]
            id<MTLBuffer> b_patches = mtl.alloc_shared(size_t(N) * 588u * 2u);
            std::memcpy([b_patches contents], img.patches_bf16.data(), size_t(N) * 588u * 2u);
            id<MTLBuffer> b_cos = mtl.alloc_shared(size_t(N) * 32u * 4u);
            id<MTLBuffer> b_sin = mtl.alloc_shared(size_t(N) * 32u * 4u);
            float* cos_p = (float*)[b_cos contents];
            float* sin_p = (float*)[b_sin contents];
            float inv_freq[16];
            for (int k = 0; k < 16; ++k) inv_freq[k] = 1.0f / std::pow(ROPE_THETA, float(2 * k) / 32.0f);
            for (uint32_t yh = 0; yh < img.n_vit_h; ++yh) {
                for (uint32_t xw = 0; xw < img.n_vit_w; ++xw) {
                    uint32_t idx = yh * img.n_vit_w + xw;
                    for (int k = 0; k < 16; ++k) {
                        float fh = float(yh) * inv_freq[k];
                        float fw = float(xw) * inv_freq[k];
                        cos_p[idx * 32u + k]      = std::cos(fh);
                        sin_p[idx * 32u + k]      = std::sin(fh);
                        cos_p[idx * 32u + 16 + k] = std::cos(fw);
                        sin_p[idx * 32u + 16 + k] = std::sin(fw);
                    }
                }
            }

            // Transient GPU scratchpads (auto-released by ARC after waitUntilCompleted)
            id<MTLBuffer> b_x    = mtl.alloc_private_rw(size_t(N) * DIM * 2u);
            id<MTLBuffer> b_norm = mtl.alloc_private_rw(size_t(N) * DIM * 2u);
            id<MTLBuffer> b_qkv  = mtl.alloc_private_rw(size_t(N) * 3u * DIM * 2u);
            id<MTLBuffer> b_Q    = mtl.alloc_private_rw(size_t(N) * DIM * 2u);
            id<MTLBuffer> b_K    = mtl.alloc_private_rw(size_t(N) * DIM * 2u);
            id<MTLBuffer> b_V    = mtl.alloc_private_rw(size_t(N) * DIM * 2u);
            id<MTLBuffer> b_ao   = mtl.alloc_private_rw(size_t(N) * DIM * 2u);
            id<MTLBuffer> b_w1   = mtl.alloc_private_rw(size_t(N) * 2u * INTER_DIM * 2u);
            id<MTLBuffer> b_mid  = mtl.alloc_private_rw(size_t(N) * INTER_DIM * 2u);
            id<MTLBuffer> b_unf  = mtl.alloc_private_rw(size_t(n_blks) * 9216u * 2u);
            id<MTLBuffer> b_al1  = mtl.alloc_private_rw(size_t(n_blks) * 5120u * 2u);
            id<MTLBuffer> b_al2  = mtl.alloc_shared(size_t(n_blks) * 5120u * 2u);

            id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            struct VitPatchP { uint32_t M, N, K; };
            struct GemmP     { uint32_t M, N, K; };
            struct NormP     { uint32_t M, D; float eps; };
            struct BiasP     { uint32_t M, N; };
            struct VitQkvP   { uint32_t N, H, D; };
            struct VitSdpaP  { uint32_t N, H; float scale; };
            struct UnfoldP   { uint32_t vh, vw, lh, lw, C, r; };

            auto enc_bf16_mpp = [&](id<MTLBuffer> X, id<MTLBuffer> W, id<MTLBuffer> Y, uint32_t M, uint32_t N_out, uint32_t K_in) {
                GemmP P{M, N_out, K_in};
                [enc setComputePipelineState:mtl.pso(PSO_bf16_gemm_prefill_mpp_to_bf16)];
                [enc setBuffer:X offset:0 atIndex:0];
                [enc setBuffer:W offset:0 atIndex:1];
                [enc setBuffer:Y offset:0 atIndex:2];
                [enc setBytes:&P length:sizeof(P) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((N_out + 63u) / 64u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            };

            // 1. PatchEmbed: [N, 588] -> [N, 1024] + bias
            {
                VitPatchP P{N, DIM, 588u};
                [enc setComputePipelineState:mtl.pso(PSO_vit_patch_embed_bf16)];
                [enc setBuffer:b_patches offset:0 atIndex:0];
                [enc setBuffer:patch_w offset:0 atIndex:1];
                [enc setBuffer:patch_b offset:0 atIndex:2];
                [enc setBuffer:b_x offset:0 atIndex:3];
                [enc setBytes:&P length:sizeof(P) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((DIM + 3u) / 4u, N, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            // 2. 32 ViT Blocks
            for (uint32_t l = 0; l < N_LAYERS; ++l) {
                const auto& B = blocks[l];
                // norm1 (eps=1e-6)
                {
                    NormP NP{N, DIM, 1e-6f};
                    [enc setComputePipelineState:mtl.pso(PSO_rmsnorm_bf16)];
                    [enc setBuffer:b_x offset:0 atIndex:0];
                    [enc setBuffer:B.norm1 offset:0 atIndex:1];
                    [enc setBuffer:b_norm offset:0 atIndex:2];
                    [enc setBytes:&NP length:sizeof(NP) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                // wqkv: [N, 1024] -> [N, 3072]
                enc_bf16_mpp(b_norm, B.wqkv_w, b_qkv, N, 3u * DIM, DIM);
                // qkv bias + 2D RoPE + split -> Q,K,V [16, N, 64]
                {
                    VitQkvP QP{N, HEADS, HEAD_DIM};
                    [enc setComputePipelineState:mtl.pso(PSO_vit_qkv_rope_split)];
                    [enc setBuffer:b_qkv offset:0 atIndex:0];
                    [enc setBuffer:B.wqkv_b offset:0 atIndex:1];
                    [enc setBuffer:b_cos offset:0 atIndex:2];
                    [enc setBuffer:b_sin offset:0 atIndex:3];
                    [enc setBuffer:b_Q offset:0 atIndex:4];
                    [enc setBuffer:b_K offset:0 atIndex:5];
                    [enc setBuffer:b_V offset:0 atIndex:6];
                    [enc setBytes:&QP length:sizeof(QP) atIndex:7];
                    [enc dispatchThreads:MTLSizeMake(32, HEADS, N) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                }
                // Bidirectional SDPA -> b_ao [N, 1024]
                {
                    VitSdpaP SP{N, HEADS, 1.0f / std::sqrt((float)HEAD_DIM)};
                    [enc setComputePipelineState:mtl.pso(PSO_vit_sdpa_bidirectional)];
                    [enc setBuffer:b_Q offset:0 atIndex:0];
                    [enc setBuffer:b_K offset:0 atIndex:1];
                    [enc setBuffer:b_V offset:0 atIndex:2];
                    [enc setBuffer:b_ao offset:0 atIndex:3];
                    [enc setBytes:&SP length:sizeof(SP) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(N, HEADS, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                // wo: [N, 1024] -> [N, 1024], residual + bias -> b_x
                enc_bf16_mpp(b_ao, B.wo_w, b_norm, N, DIM, DIM);
                {
                    uint32_t P[3] = {N, DIM, 1u};
                    [enc setComputePipelineState:mtl.pso(PSO_bf16_add_residual_bias_inplace)];
                    [enc setBuffer:b_x offset:0 atIndex:0];
                    [enc setBuffer:b_norm offset:0 atIndex:1];
                    [enc setBuffer:B.wo_b offset:0 atIndex:2];
                    [enc setBytes:P length:sizeof(P) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(DIM, N, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                // norm2 (eps=1e-6)
                {
                    NormP NP{N, DIM, 1e-6f};
                    [enc setComputePipelineState:mtl.pso(PSO_rmsnorm_bf16)];
                    [enc setBuffer:b_x offset:0 atIndex:0];
                    [enc setBuffer:B.norm2 offset:0 atIndex:1];
                    [enc setBuffer:b_norm offset:0 atIndex:2];
                    [enc setBytes:&NP length:sizeof(NP) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                // MLP w1 -> SwiGLU -> w2 -> residual add
                enc_bf16_mpp(b_norm, B.mlp_w1, b_w1, N, 2u * INTER_DIM, DIM);
                {
                    BiasP BP{N, INTER_DIM};
                    [enc setComputePipelineState:mtl.pso(PSO_vit_swiglu_split)];
                    [enc setBuffer:b_w1 offset:0 atIndex:0];
                    [enc setBuffer:b_mid offset:0 atIndex:1];
                    [enc setBytes:&BP length:sizeof(BP) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(INTER_DIM, N, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                enc_bf16_mpp(b_mid, B.mlp_w2, b_norm, N, DIM, INTER_DIM);
                {
                    uint32_t P[3] = {N, DIM, 0u};
                    [enc setComputePipelineState:mtl.pso(PSO_bf16_add_residual_bias_inplace)];
                    [enc setBuffer:b_x offset:0 atIndex:0];
                    [enc setBuffer:b_norm offset:0 atIndex:1];
                    [enc setBuffer:B.wo_b offset:0 atIndex:2];
                    [enc setBytes:P length:sizeof(P) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(DIM, N, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            }

            // 3. Final ViT norm (eps=1e-6)
            {
                NormP NP{N, DIM, 1e-6f};
                [enc setComputePipelineState:mtl.pso(PSO_rmsnorm_bf16)];
                [enc setBuffer:b_x offset:0 atIndex:0];
                [enc setBuffer:final_norm offset:0 atIndex:1];
                [enc setBuffer:b_norm offset:0 atIndex:2];
                [enc setBytes:&NP length:sizeof(NP) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // 4. 3x3 Aligner unfold -> w1 + bias + GELU -> w2 + bias
            {
                UnfoldP UP{img.n_vit_h, img.n_vit_w, img.n_llm_h, img.n_llm_w, DIM, DOWNSAMPLE};
                [enc setComputePipelineState:mtl.pso(PSO_vit_aligner_unfold_3x3)];
                [enc setBuffer:b_norm offset:0 atIndex:0];
                [enc setBuffer:b_unf offset:0 atIndex:1];
                [enc setBytes:&UP length:sizeof(UP) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(9216u, n_blks, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            enc_bf16_mpp(b_unf, aligner_w1_w, b_al1, n_blks, 5120u, 9216u);
            {
                BiasP BP{n_blks, 5120u};
                [enc setComputePipelineState:mtl.pso(PSO_bf16_gelu_bias_inplace)];
                [enc setBuffer:b_al1 offset:0 atIndex:0];
                [enc setBuffer:aligner_w1_b offset:0 atIndex:1];
                [enc setBytes:&BP length:sizeof(BP) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(5120u, n_blks, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            enc_bf16_mpp(b_al1, aligner_w2_w, b_al2, n_blks, 5120u, 5120u);
            {
                BiasP BP{n_blks, 5120u};
                [enc setComputePipelineState:mtl.pso(PSO_bf16_add_bias_inplace)];
                [enc setBuffer:b_al2 offset:0 atIndex:0];
                [enc setBuffer:aligner_w2_b offset:0 atIndex:1];
                [enc setBytes:&BP length:sizeof(BP) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(5120u, n_blks, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            // 5. Assemble [IMAGE_START, row0..., IMAGE_NEWLINE, ..., IMAGE_END] -> shared MTLBuffer
            id<MTLBuffer> b_span = mtl.alloc_shared(size_t(n_span) * 5120u * 2u);
            uint16_t* dst = (uint16_t*)[b_span contents];
            const uint16_t* al = (const uint16_t*)[b_al2 contents];
            size_t row_bytes = 5120u * 2u;
            uint32_t cur = 0;
            std::memcpy(dst + size_t(cur++) * 5120u, img_start_cpu.data(), row_bytes);
            for (uint32_t r = 0; r < img.n_llm_h; ++r) {
                for (uint32_t c = 0; c < img.n_llm_w; ++c) {
                    std::memcpy(dst + size_t(cur++) * 5120u, al + size_t(r * img.n_llm_w + c) * 5120u, row_bytes);
                }
                std::memcpy(dst + size_t(cur++) * 5120u, img_newline_cpu.data(), row_bytes);
            }
            std::memcpy(dst + size_t(cur++) * 5120u, img_end_cpu.data(), row_bytes);

            out.start_pos = start_pos;
            out.n_tokens = n_span;
            out.n_llm_h = img.n_llm_h;
            out.n_llm_w = img.n_llm_w;
            out.embeds = b_span;
            return true;
        }
    }
};

} // namespace ds41
