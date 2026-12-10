#pragma once
// strata/dense/nanbeige_executor.hpp - Strata-native CUDA executor for Nanbeige4.3-3B (Looped Dense Transformer)
// with 64K x 2-slot Paged KV Cache, Host RAM Prefix Snapshots, Vision Soft-Tokens, and Native DFlash2.

#include "strata/dense/dense_backend.hpp"
#include "strata/dense/nanbeige_layout.hpp"
#include "strata/dense/nanbeige_cuda_ops.hpp"
#include "strata/dense/nanbeige_dflash2.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/dequant_bf16.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::dense {

class NanbeigeExecutor final : public IDenseBackend {
    struct DevBuf {
        void* p = nullptr;
        size_t bytes = 0;
        DevBuf() = default;
        explicit DevBuf(size_t n) : bytes(n) {
            if (n) {
                cudaError_t rc = cudaMalloc(&p, n);
                if (rc != cudaSuccess) {
                    throw std::runtime_error(std::string("NanbeigeExecutor cudaMalloc(") +
                                             std::to_string(n / (1024 * 1024)) + " MiB): " + cudaGetErrorString(rc));
                }
            }
        }
        ~DevBuf() { if (p) cudaFree(p); }
        DevBuf(const DevBuf&) = delete;
        DevBuf& operator=(const DevBuf&) = delete;
        DevBuf(DevBuf&& o) noexcept : p(o.p), bytes(o.bytes) { o.p = nullptr; o.bytes = 0; }
        DevBuf& operator=(DevBuf&& o) noexcept {
            if (this != &o) {
                if (p) cudaFree(p);
                p = o.p; bytes = o.bytes; o.p = nullptr; o.bytes = 0;
            }
            return *this;
        }
        float* f() const { return static_cast<float*>(p); }
        int32_t* i32() const { return static_cast<int32_t*>(p); }
        uint8_t* u8() const { return static_cast<uint8_t*>(p); }
        uint16_t* u16() const { return static_cast<uint16_t*>(p); }
    };

    struct DevMat {
        DevBuf buf;
        int ggml_type = -1;
        int n_in = 0;
        int n_out = 0;
    };

    struct DevLayer {
        DevBuf attn_norm;
        DevMat attn_q, attn_k, attn_v, attn_o;
        DevBuf ffn_norm;
        DevMat ffn_gate, ffn_up, ffn_down;
    };

    struct PrefixSnap {
        unsigned pos = 0;
        std::vector<uint8_t> k_codes;
        std::vector<uint16_t> k_scales;
        std::vector<uint8_t> v_codes;
        std::vector<uint16_t> v_scales;
        size_t bytes() const {
            return k_codes.size() + k_scales.size() * 2 + v_codes.size() + v_scales.size() * 2;
        }
    };

    NanbeigeLayout layout_;
    unsigned slots_ = 2;
    unsigned max_ctx_ = 65536;
    unsigned max_pages_per_slot_ = 1024;
    unsigned prefill_chunk_ = 512;
    bool out_head_packed_ = false;
    bool prefill_fp16_acc_ = true;
    size_t snap_budget_bytes_ = 0;
    size_t snap_used_bytes_ = 0;
    uint64_t next_snap_id_ = 1;
    std::unordered_map<uint64_t, PrefixSnap> snaps_;

    cudaStream_t stream_ = nullptr;
    cublasHandle_t cublas_ = nullptr;

    DevMat tok_embd_;
    DevBuf out_norm_;
    DevMat out_head_;
    bool out_head_tied_ = false;
    std::vector<DevLayer> layers_;

    // Paged KV pool
    NbPagedKvPool kv_pool_{};
    DevBuf kv_k_codes_, kv_k_scales_, kv_v_codes_, kv_v_scales_;
    std::vector<int32_t> free_pages_;
    std::vector<std::vector<int32_t>> slot_pages_; // [slot][logical_page] -> phys_page (-1 if unallocated)
    std::vector<unsigned> slot_pos_;
    DevBuf page_table_dev_; // [slots_ * max_pages_per_slot_] int32

    // Runtime scratch buffers (sized for max_batch = prefill_chunk_)
    DevBuf d_tok_ids_, d_slot_ids_, d_positions_;
    DevBuf d_x_, d_xn_, d_q_, d_k_, d_v_, d_attn_out_, d_proj_out_;
    DevBuf d_gate_, d_up_;
    DevBuf d_logits_;       // [kMaxVerify * vocab]
    DevBuf d_argmax_;       // [kMaxVerify]
    DevBuf d_q8_scratch_;
    DevBuf d_il_scratch_;
    DevBuf d_split_scratch_;
    DevBuf d_f16_x_;
    DevBuf d_f16_y_;        // FP16 GEMM output scratch for 64 TFLOPS Turing TensorCore prefill
    DevBuf d_f16_w_;        // tiled dequant scratch for cuBLAS prefill

    static constexpr int kMaxVerify = 8;
    static constexpr int kMaxSplits = 16;
    static constexpr size_t kF16WTileLimit = 3072ull * 10752ull; // 63 MiB single-tile dequant for all FFN/QKV matrices!

    std::unique_ptr<NanbeigeDflash2Drafter> dflash_;
    bool dflash_taps_enabled_ = true;
    bool dflash_probabilistic_ = true;

    void check_cu(cudaError_t rc, const char* msg) {
        if (rc != cudaSuccess) throw std::runtime_error(std::string("NanbeigeExecutor ") + msg + ": " + cudaGetErrorString(rc));
    }

    DevMat upload_mat(const strata::GgufModel& m, const TensorRef& ref) {
        DevMat dm;
        dm.ggml_type = ref.ggml_type;
        dm.n_in = static_cast<int>(ref.n_in);
        dm.n_out = static_cast<int>(ref.n_out);
        dm.buf = DevBuf(ref.bytes);
        check_cu(cudaMemcpy(dm.buf.p, m.shard(ref.shard).tensor_data(*ref.tensor), ref.bytes, cudaMemcpyHostToDevice),
                 ref.name.c_str());
        return dm;
    }

    DevBuf upload_vec(const strata::GgufModel& m, const TensorRef& ref) {
        DevBuf b(ref.bytes);
        check_cu(cudaMemcpy(b.p, m.shard(ref.shard).tensor_data(*ref.tensor), ref.bytes, cudaMemcpyHostToDevice),
                 ref.name.c_str());
        return b;
    }

    void sync_page_table_slot(unsigned slot) {
        check_cu(cudaMemcpyAsync(
            page_table_dev_.i32() + static_cast<size_t>(slot) * max_pages_per_slot_,
            slot_pages_[slot].data(),
            max_pages_per_slot_ * sizeof(int32_t),
            cudaMemcpyHostToDevice, stream_), "page_table");
    }

    void ensure_pages(unsigned slot, unsigned needed_tokens) {
        const unsigned needed_pages = (needed_tokens + kNbPageTokens - 1) / kNbPageTokens;
        if (needed_pages > max_pages_per_slot_) {
            throw std::runtime_error("NanbeigeExecutor: sequence exceeds max_context");
        }
        bool dirty = false;
        for (unsigned p = 0; p < needed_pages; ++p) {
            if (slot_pages_[slot][p] < 0) {
                if (free_pages_.empty()) {
                    throw std::runtime_error("NanbeigeExecutor: paged KV pool exhausted (increase full_kv_budget_mib)");
                }
                slot_pages_[slot][p] = free_pages_.back();
                free_pages_.pop_back();
                dirty = true;
            }
        }
        if (dirty) sync_page_table_slot(slot);
    }

    void release_pages_above(unsigned slot, unsigned keep_tokens) {
        const unsigned keep_pages = (keep_tokens + kNbPageTokens - 1) / kNbPageTokens;
        bool dirty = false;
        for (unsigned p = keep_pages; p < max_pages_per_slot_; ++p) {
            if (slot_pages_[slot][p] >= 0) {
                free_pages_.push_back(slot_pages_[slot][p]);
                slot_pages_[slot][p] = -1;
                dirty = true;
            }
        }
        if (dirty) sync_page_table_slot(slot);
    }

    void matmul_quant(const DevMat& mat, const float* x, float* y, int ncols, bool prequant_valid = false, bool use_il = false) {
        if (ncols <= 8) {
            if (!prequant_valid) {
                if (ncols >= 2 && ncols <= 4 && strata::kernels::native_mmvq_il_supported(mat.ggml_type, ncols, mat.n_out)) {
                    strata::kernels::native_quantize_q8_1_il(x, d_q8_scratch_.p, d_il_scratch_.p, mat.n_in, ncols, stream_);
                    use_il = true;
                } else {
                    strata::kernels::native_quantize_q8_1(x, d_q8_scratch_.p, mat.n_in, ncols, stream_);
                    use_il = false;
                }
            }
            if (use_il && strata::kernels::native_mmvq_il_supported(mat.ggml_type, ncols, mat.n_out)) {
                strata::kernels::native_mmvq_il(mat.ggml_type, mat.buf.p, d_q8_scratch_.p, d_il_scratch_.p,
                                                y, mat.n_in, mat.n_out, ncols, stream_);
            } else {
                strata::kernels::native_mmvq(mat.ggml_type, mat.buf.p, d_q8_scratch_.p,
                                             y, mat.n_in, mat.n_out, ncols, stream_);
            }
            return;
        }
        // Prefill path: FP16 TensorCore GEMM via tiled dequant_f16 + cublasGemmEx
        if (!prequant_valid) {
            nb_f32_to_f16(x, d_f16_x_.u16(), static_cast<size_t>(ncols) * mat.n_in, stream_);
        }
        const int max_tile_rows = std::max(256, static_cast<int>(kF16WTileLimit / mat.n_in));
        if (prefill_fp16_acc_) {
            const uint16_t h_one = 0x3C00u; // 1.0 in IEEE FP16
            const uint16_t h_zero = 0x0000u;
            for (int r0 = 0; r0 < mat.n_out; r0 += max_tile_rows) {
                const int rows = std::min(max_tile_rows, mat.n_out - r0);
                strata::kernels::dequant_f16(mat.ggml_type, mat.buf.p, r0, rows, mat.n_in, d_f16_w_.u16(), stream_);
                cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                             rows, ncols, mat.n_in,
                             &h_one,
                             d_f16_w_.p, CUDA_R_16F, mat.n_in,
                             d_f16_x_.p, CUDA_R_16F, mat.n_in,
                             &h_zero,
                             d_f16_y_.u16() + r0, CUDA_R_16F, mat.n_out,
                             CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            }
            nb_f16_to_f32(d_f16_y_.u16(), y, static_cast<size_t>(ncols) * mat.n_out, stream_);
        } else {
            const float alpha = 1.0f, beta = 0.0f;
            for (int r0 = 0; r0 < mat.n_out; r0 += max_tile_rows) {
                const int rows = std::min(max_tile_rows, mat.n_out - r0);
                strata::kernels::dequant_f16(mat.ggml_type, mat.buf.p, r0, rows, mat.n_in, d_f16_w_.u16(), stream_);
                cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                             rows, ncols, mat.n_in,
                             &alpha,
                             d_f16_w_.p, CUDA_R_16F, mat.n_in,
                             d_f16_x_.p, CUDA_R_16F, mat.n_in,
                             &beta,
                             y + r0, CUDA_R_32F, mat.n_out,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            }
        }
    }

    // Run forward pass on `n_tok` tokens (1..prefill_chunk_).
    // If `tap_base_row >= 0` and dflash_ != nullptr, writes the 5 tapped layers to dflash_->taps_buffer().
    // If `emit_logits` is true, computes logits for all `n_tok` rows (requires n_tok <= kMaxVerify).
    void forward_chunk(const Input* toks, int n_tok, bool emit_logits, int tap_base_row = -1) {
        const int d = static_cast<int>(layout_.d_model);
        const int ff = static_cast<int>(layout_.d_ff);
        const int nh = static_cast<int>(layout_.n_heads);
        const int nkv = static_cast<int>(layout_.n_kv_heads);
        const float eps = layout_.rms_eps;

        std::vector<int32_t> h_ids(n_tok), h_slots(n_tok), h_pos(n_tok);
        for (int t = 0; t < n_tok; ++t) {
            const unsigned sl = toks[t].slot;
            if (sl >= slots_) throw std::invalid_argument("NanbeigeExecutor: invalid slot");
            const unsigned pos = slot_pos_[sl];
            ensure_pages(sl, pos + 1);
            h_slots[t] = static_cast<int32_t>(sl);
            h_pos[t] = static_cast<int32_t>(pos);
            h_ids[t] = (toks[t].embedding != nullptr) ? -1 : static_cast<int32_t>(toks[t].token);
            slot_pos_[sl] = pos + 1;
        }

        check_cu(cudaMemcpyAsync(d_tok_ids_.p, h_ids.data(), n_tok * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "tok_ids");
        check_cu(cudaMemcpyAsync(d_slot_ids_.p, h_slots.data(), n_tok * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "slot_ids");
        check_cu(cudaMemcpyAsync(d_positions_.p, h_pos.data(), n_tok * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "positions");

        // Embedding lookup + optional vision soft-token splice
        nb_embed_lookup(tok_embd_.ggml_type, tok_embd_.buf.p, d_tok_ids_.i32(), d_x_.f(), d, n_tok, stream_);
        for (int t = 0; t < n_tok; ++t) {
            if (toks[t].embedding != nullptr) {
                check_cu(cudaMemcpyAsync(d_x_.f() + static_cast<size_t>(t) * d, toks[t].embedding,
                                         d * sizeof(float), cudaMemcpyHostToDevice, stream_), "soft_embed");
            }
        }

        // Determine if all tokens in this chunk belong to a single slot (enables 24-Q / 4-tok shared-KV kernels)
        int single_slot = (n_tok > 0) ? h_slots[0] : -1;
        for (int t = 1; t < n_tok; ++t) {
            if (h_slots[t] != single_slot) { single_slot = -1; break; }
        }

        const bool want_taps = (tap_base_row >= 0 && dflash_ != nullptr && dflash_taps_enabled_);
        float* taps_dst = want_taps ? dflash_->taps_buffer() : nullptr;

        for (uint32_t loop = 0; loop < layout_.num_loops; ++loop) {
            for (uint32_t phys = 0; phys < layout_.n_layers_phys; ++phys) {
                const int logical = static_cast<int>(loop * layout_.n_layers_phys + phys);
                const auto& L = layers_[phys];

                // 1. Attention RMSNorm + Q, K, V sharing quantized/f16 input
                nb_rmsnorm(d_x_.f(), L.attn_norm.f(), d_xn_.f(), d, n_tok, eps, stream_);
                bool use_il = false;
                if (n_tok <= 8) {
                    if (n_tok >= 2 && n_tok <= 4) {
                        strata::kernels::native_quantize_q8_1_il(d_xn_.f(), d_q8_scratch_.p, d_il_scratch_.p, d, n_tok, stream_);
                        use_il = true;
                    } else {
                        strata::kernels::native_quantize_q8_1(d_xn_.f(), d_q8_scratch_.p, d, n_tok, stream_);
                    }
                } else {
                    nb_f32_to_f16(d_xn_.f(), d_f16_x_.u16(), static_cast<size_t>(n_tok) * d, stream_);
                }
                matmul_quant(L.attn_q, d_xn_.f(), d_q_.f(), n_tok, true, use_il);
                matmul_quant(L.attn_k, d_xn_.f(), d_k_.f(), n_tok, true, use_il);
                matmul_quant(L.attn_v, d_xn_.f(), d_v_.f(), n_tok, true, use_il);

                // 2. RoPE + Paged KV Store + Paged GQA Attention
                nb_rope_and_store_kv(d_q_.f(), d_k_.f(), d_v_.f(),
                                     d_slot_ids_.i32(), d_positions_.i32(),
                                     page_table_dev_.i32(), static_cast<int>(max_pages_per_slot_),
                                     kv_pool_, logical, nh, nkv, n_tok, layout_.rope_theta, stream_);

                nb_paged_attention(d_q_.f(), d_attn_out_.f(),
                                   d_slot_ids_.i32(), d_positions_.i32(),
                                   page_table_dev_.i32(), static_cast<int>(max_pages_per_slot_),
                                   kv_pool_, logical, nh, nkv, n_tok,
                                   d_split_scratch_.f(), kMaxSplits, single_slot, stream_);

                // 3. O projection + Fused Residual + FFN RMSNorm
                matmul_quant(L.attn_o, d_attn_out_.f(), d_proj_out_.f(), n_tok, false, false);
                nb_residual_rmsnorm(d_x_.f(), d_proj_out_.f(), L.ffn_norm.f(), d_xn_.f(), d, n_tok, eps, stream_);

                // 4. FFN gate & up sharing quantized/f16 input
                use_il = false;
                if (n_tok <= 8) {
                    if (n_tok >= 2 && n_tok <= 4) {
                        strata::kernels::native_quantize_q8_1_il(d_xn_.f(), d_q8_scratch_.p, d_il_scratch_.p, d, n_tok, stream_);
                        use_il = true;
                    } else {
                        strata::kernels::native_quantize_q8_1(d_xn_.f(), d_q8_scratch_.p, d, n_tok, stream_);
                    }
                } else {
                    nb_f32_to_f16(d_xn_.f(), d_f16_x_.u16(), static_cast<size_t>(n_tok) * d, stream_);
                }
                matmul_quant(L.ffn_gate, d_xn_.f(), d_gate_.f(), n_tok, true, use_il);
                matmul_quant(L.ffn_up, d_xn_.f(), d_up_.f(), n_tok, true, use_il);

                // 5. SiLU*up + down + residual add (fused SwiGLU->Q8_1 on decode path)
                if (n_tok <= 8) {
                    strata::kernels::native_swiglu_quantize_q8_1(d_gate_.f(), d_up_.f(), d_q8_scratch_.p, ff, n_tok, stream_);
                    bool down_il = false;
                    if (n_tok >= 2 && n_tok <= 4 &&
                        strata::kernels::native_mmvq_il_supported(L.ffn_down.ggml_type, n_tok, L.ffn_down.n_out)) {
                        strata::kernels::native_q8_1_interleave(d_q8_scratch_.p, d_il_scratch_.p, ff, n_tok, stream_);
                        down_il = true;
                    }
                    matmul_quant(L.ffn_down, d_gate_.f(), d_proj_out_.f(), n_tok, true, down_il);
                } else {
                    nb_silu_mul(d_gate_.f(), d_up_.f(), d_gate_.f(), ff, n_tok, stream_);
                    matmul_quant(L.ffn_down, d_gate_.f(), d_proj_out_.f(), n_tok, false, false);
                }
                nb_residual_add(d_x_.f(), d_proj_out_.f(), n_tok * d, stream_);

                // 6. Loop boundary final norm (when skip_loop_final_norm == false, between loop 0 and loop 1)
                if (phys + 1 == layout_.n_layers_phys && loop + 1 < layout_.num_loops && !layout_.skip_loop_final_norm) {
                    nb_rmsnorm(d_x_.f(), out_norm_.f(), d_x_.f(), d, n_tok, eps, stream_);
                }

                // 7. Capture DFlash2 target layer taps (0-indexed outputs: {1, 10, 22, 32, 40})
                if (want_taps) {
                    for (int k = 0; k < 5; ++k) {
                        if (logical == NanbeigeDflash2Drafter::kTargetOutLayers[k]) {
                            // taps layout: [row, 5 * d], copy each token's d floats to row (tap_base_row + t), offset k*d
                            check_cu(cudaMemcpy2DAsync(
                                taps_dst + static_cast<size_t>(tap_base_row) * (5 * d) + static_cast<size_t>(k) * d,
                                static_cast<size_t>(5 * d) * sizeof(float),
                                d_x_.f(),
                                static_cast<size_t>(d) * sizeof(float),
                                static_cast<size_t>(d) * sizeof(float),
                                static_cast<size_t>(n_tok),
                                cudaMemcpyDeviceToDevice, stream_), "tap_copy");
                            break;
                        }
                    }
                }
            }
        }

        if (emit_logits) {
            if (n_tok > kMaxVerify) throw std::runtime_error("NanbeigeExecutor: emit_logits n_tok > kMaxVerify");
            nb_rmsnorm(d_x_.f(), out_norm_.f(), d_xn_.f(), d, n_tok, eps, stream_);
            const auto& head = out_head_tied_ ? tok_embd_ : out_head_;
            matmul_quant(head, d_xn_.f(), d_logits_.f(), n_tok, false, false);
        }
    }

public:
    NanbeigeExecutor(const std::string& gguf_path, unsigned slots, unsigned context,
                     unsigned kv_budget_mib = 2800, unsigned snap_mib = 2048)
        : slots_(slots), max_ctx_(context),
          max_pages_per_slot_((context + kNbPageTokens - 1) / kNbPageTokens),
          snap_budget_bytes_(static_cast<size_t>(snap_mib) * 1024ull * 1024ull),
          slot_pages_(slots, std::vector<int32_t>((context + kNbPageTokens - 1) / kNbPageTokens, -1)),
          slot_pos_(slots, 0) {
        if (const char* pc = std::getenv("NANBEIGE_PREFILL_CHUNK"); pc && *pc) {
            int v = std::atoi(pc);
            if (v >= 32 && v <= 1024) prefill_chunk_ = static_cast<unsigned>(v);
        }
        if (const char* fp16 = std::getenv("NANBEIGE_PREFILL_FP16"); fp16 && std::string(fp16) == "0") {
            prefill_fp16_acc_ = false;
        }
        if (const char* me = std::getenv("NANBEIGE_MMVQ_EXACT"); me && std::string(me) == "0") {
            strata::kernels::native_mmvq_set_multi_exact(false);
        }

        auto model = strata::GgufModel::open(gguf_path);
        layout_ = NanbeigeLayout::parse(model);

        check_cu(cudaStreamCreate(&stream_), "streamCreate");
        if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("NanbeigeExecutor: cublasCreate failed");
        }
        cublasSetMathMode(cublas_, CUBLAS_TENSOR_OP_MATH);
        cublasSetStream(cublas_, stream_);

        // Upload target model weights to GPU
        tok_embd_ = upload_mat(model, layout_.token_embd);
        out_norm_ = upload_vec(model, layout_.output_norm);
        if (layout_.output.name == layout_.token_embd.name) {
            out_head_tied_ = true;
        } else {
            out_head_ = upload_mat(model, layout_.output);
            bool pack_head = true;
            if (const char* ph = std::getenv("NANBEIGE_PACK_HEAD"); ph && std::string(ph) == "0") pack_head = false;
            if (pack_head && out_head_.ggml_type == 8) {
                out_head_packed_ = strata::kernels::native_q8_0_sm60_pack_in_place(
                    out_head_.buf.p, out_head_.n_in, out_head_.n_out, "nanbeige.output");
            }
        }
        layers_.resize(layout_.n_layers_phys);
        for (uint32_t i = 0; i < layout_.n_layers_phys; ++i) {
            const auto& ref = layout_.layers[i];
            auto& L = layers_[i];
            L.attn_norm = upload_vec(model, ref.attn_norm);
            L.attn_q = upload_mat(model, ref.attn_q);
            L.attn_k = upload_mat(model, ref.attn_k);
            L.attn_v = upload_mat(model, ref.attn_v);
            L.attn_o = upload_mat(model, ref.attn_output);
            L.ffn_norm = upload_vec(model, ref.ffn_norm);
            L.ffn_gate = upload_mat(model, ref.ffn_gate);
            L.ffn_up = upload_mat(model, ref.ffn_up);
            L.ffn_down = upload_mat(model, ref.ffn_down);
        }

        // Optional native DFlash2 drafter
        const char* df_path = std::getenv("NANBEIGE_DFLASH_GGUF");
        if (!df_path || !*df_path) df_path = std::getenv("STRATA_DFLASH_GGUF");
        if (df_path && *df_path) {
            dflash_ = std::make_unique<NanbeigeDflash2Drafter>(df_path, static_cast<int>(slots_),
                                                               std::min<int>(512, static_cast<int>(prefill_chunk_)), stream_);
            if (const char* pr = std::getenv("NANBEIGE_DFLASH_PROBABILISTIC"); pr && *pr) {
                dflash_probabilistic_ = (std::string(pr) != "0");
            }
        }

        // Allocate runtime scratch buffers first so we know exact remaining VRAM for Paged KV Pool
        const size_t B = prefill_chunk_;
        const size_t d = layout_.d_model;
        const size_t ff = layout_.d_ff;
        const size_t qd = static_cast<size_t>(layout_.n_heads) * layout_.head_dim;
        const size_t kvd = static_cast<size_t>(layout_.n_kv_heads) * layout_.head_dim;
        d_tok_ids_ = DevBuf(B * sizeof(int32_t));
        d_slot_ids_ = DevBuf(B * sizeof(int32_t));
        d_positions_ = DevBuf(B * sizeof(int32_t));
        d_x_ = DevBuf(B * d * sizeof(float));
        d_xn_ = DevBuf(B * d * sizeof(float));
        d_q_ = DevBuf(B * qd * sizeof(float));
        d_k_ = DevBuf(B * kvd * sizeof(float));
        d_v_ = DevBuf(B * kvd * sizeof(float));
        d_attn_out_ = DevBuf(B * qd * sizeof(float));
        d_proj_out_ = DevBuf(B * d * sizeof(float));
        d_gate_ = DevBuf(B * ff * sizeof(float));
        d_up_ = DevBuf(B * ff * sizeof(float));
        d_logits_ = DevBuf(static_cast<size_t>(kMaxVerify) * layout_.vocab_size * sizeof(float));
        d_argmax_ = DevBuf(kMaxVerify * sizeof(int32_t));
        d_q8_scratch_ = DevBuf(static_cast<size_t>(kMaxVerify) * (ff / 32) * 36);
        d_il_scratch_ = DevBuf(strata::kernels::native_q8_1_il_bytes(static_cast<int>(ff), kMaxVerify));
        d_split_scratch_ = DevBuf(static_cast<size_t>(kMaxVerify) * layout_.n_heads * kMaxSplits * 130 * sizeof(float));
        d_f16_x_ = DevBuf(B * ff * sizeof(uint16_t));
        d_f16_y_ = DevBuf(B * ff * sizeof(uint16_t));
        d_f16_w_ = DevBuf(kF16WTileLimit * sizeof(uint16_t));
        page_table_dev_ = DevBuf(static_cast<size_t>(slots_) * max_pages_per_slot_ * sizeof(int32_t));

        // Allocate Paged KV Pool (Q4_0 default for full 64K x 2-slot residency; NANBEIGE_KV_K_Q8=1 for K8V4)
        bool k_q8 = false;
        if (const char* kq = std::getenv("NANBEIGE_KV_K_Q8"); kq && std::string(kq) == "1") k_q8 = true;
        kv_pool_.n_layers = static_cast<int>(layout_.n_layers_logical);
        kv_pool_.n_kv_heads = static_cast<int>(layout_.n_kv_heads);
        kv_pool_.k_is_q8 = k_q8;

        const size_t k_code_per_page = static_cast<size_t>(kv_pool_.n_layers) * kv_pool_.n_kv_heads * kNbPageTokens * (k_q8 ? 128 : 64);
        const size_t v_code_per_page = static_cast<size_t>(kv_pool_.n_layers) * kv_pool_.n_kv_heads * kNbPageTokens * 64;
        const size_t sc_per_page = static_cast<size_t>(kv_pool_.n_layers) * kv_pool_.n_kv_heads * kNbPageTokens * 4 * sizeof(uint16_t);
        const size_t bytes_per_page = k_code_per_page + v_code_per_page + 2 * sc_per_page;

        size_t free_vram = 0, total_vram = 0;
        cudaMemGetInfo(&free_vram, &total_vram);
        const size_t reserve = 256ull * 1024ull * 1024ull;
        const size_t avail_vram = (free_vram > reserve) ? (free_vram - reserve) : 0;
        const size_t want_bytes = (kv_budget_mib > 0)
            ? std::min<size_t>(avail_vram, static_cast<size_t>(kv_budget_mib) * static_cast<size_t>(1024u * 1024u))
            : avail_vram;
        const unsigned max_needed_pages = slots_ * max_pages_per_slot_;
        const int max_pages = static_cast<int>(std::min<size_t>(max_needed_pages, want_bytes / bytes_per_page));
        if (max_pages < 16) {
            throw std::runtime_error("NanbeigeExecutor: insufficient VRAM for paged KV pool");
        }
        kv_pool_.max_pages = max_pages;
        kv_k_codes_ = DevBuf(static_cast<size_t>(max_pages) * k_code_per_page);
        kv_k_scales_ = DevBuf(static_cast<size_t>(max_pages) * sc_per_page);
        kv_v_codes_ = DevBuf(static_cast<size_t>(max_pages) * v_code_per_page);
        kv_v_scales_ = DevBuf(static_cast<size_t>(max_pages) * sc_per_page);
        kv_pool_.k_codes = kv_k_codes_.u8();
        kv_pool_.k_scales = kv_k_scales_.u16();
        kv_pool_.v_codes = kv_v_codes_.u8();
        kv_pool_.v_scales = kv_v_scales_.u16();

        free_pages_.reserve(max_pages);
        for (int p = max_pages - 1; p >= 0; --p) free_pages_.push_back(p);
        for (unsigned s = 0; s < slots_; ++s) sync_page_table_slot(s);
        check_cu(cudaStreamSynchronize(stream_), "init_sync");

        std::cerr << "[strata-nanbeige] loaded Q6_K/Q8_0 (" << (layout_.total_weight_bytes / (1024 * 1024))
                  << " MiB), loops=" << layout_.num_loops << " (" << layout_.n_layers_logical
                  << " logical layers), paged_kv=" << max_pages << " pages ("
                  << (max_pages * kNbPageTokens) << " tok capacity, "
                  << (static_cast<size_t>(max_pages) * bytes_per_page / (1024 * 1024)) << " MiB, "
                  << (k_q8 ? "K8V4" : "Q4_0") << "), dflash2=" << (dflash_ ? "ON" : "OFF") << "\n" << std::flush;
    }

    ~NanbeigeExecutor() override {
        if (out_head_packed_ && out_head_.buf.p) {
            strata::kernels::native_q8_0_sm60_release(out_head_.buf.p);
        }
        if (cublas_) cublasDestroy(cublas_);
        if (stream_) cudaStreamDestroy(stream_);
    }

    std::string arch_name() const override { return "nanbeige"; }
    unsigned vocab_size() const override { return layout_.vocab_size; }
    unsigned embed_width() const override { return layout_.d_model; }
    unsigned num_slots() const override { return slots_; }
    unsigned max_context() const override { return max_ctx_; }
    bool has_dflash() const override { return dflash_ != nullptr; }
    void set_dflash_taps(bool on) override { dflash_taps_enabled_ = on; }

    void reset(unsigned slot) override {
        if (slot >= slots_) throw std::invalid_argument("NanbeigeExecutor: invalid reset slot");
        release_pages_above(slot, 0);
        slot_pos_[slot] = 0;
        if (dflash_) dflash_->reset(static_cast<int>(slot));
    }

    void prefill(const std::vector<Input>& tokens) override {
        if (tokens.empty()) return;
        // Group consecutive tokens of the same slot into chunks of up to prefill_chunk_
        // Only ingest DFlash2 taps for tokens within the last kRingCap (1024) of this prefill batch!
        const size_t total_n = tokens.size();
        size_t i = 0;
        while (i < total_n) {
            const unsigned sl = tokens[i].slot;
            size_t j = i + 1;
            while (j < total_n && tokens[j].slot == sl && (j - i) < prefill_chunk_) ++j;
            const int n = static_cast<int>(j - i);
            const unsigned pos0 = slot_pos_[sl];
            const bool within_ring = (total_n - j) < static_cast<size_t>(NanbeigeDflash2Drafter::kRingCap);
            const bool do_tap = (dflash_ != nullptr && dflash_taps_enabled_ && within_ring);
            if (do_tap && n > dflash_->max_tap_rows()) {
                // Sub-chunk to DFlash2 max_tap_rows only for the final ring tail
                const int sub = dflash_->max_tap_rows();
                for (int off = 0; off < n; off += sub) {
                    const int m = std::min(sub, n - off);
                    const unsigned p0 = slot_pos_[sl];
                    forward_chunk(tokens.data() + i + off, m, false, 0);
                    dflash_->ingest_taps(static_cast<int>(sl), static_cast<int>(p0), m, stream_);
                }
            } else {
                forward_chunk(tokens.data() + i, n, false, do_tap ? 0 : -1);
                if (do_tap) {
                    dflash_->ingest_taps(static_cast<int>(sl), static_cast<int>(pos0), n, stream_);
                }
            }
            i = j;
        }
        check_cu(cudaStreamSynchronize(stream_), "prefill_sync");
    }

    std::vector<unsigned> sample_step(const std::vector<Input>& tokens,
                                      std::vector<strata::core::gemma4_sampling::Sampling>& samplers) override {
        if (tokens.empty()) return {};
        std::vector<unsigned> out_ids(tokens.size(), 0);
        // Process in batches of up to kMaxVerify
        for (size_t off = 0; off < tokens.size(); off += kMaxVerify) {
            const int n = static_cast<int>(std::min<size_t>(kMaxVerify, tokens.size() - off));
            std::vector<unsigned> pos0s(n);
            for (int k = 0; k < n; ++k) pos0s[k] = slot_pos_[tokens[off + k].slot];
            const bool do_tap = (dflash_ != nullptr && dflash_taps_enabled_);
            forward_chunk(tokens.data() + off, n, true, do_tap ? 0 : -1);

            bool all_greedy = true;
            for (int k = 0; k < n; ++k) {
                if (samplers[tokens[off + k].slot].temperature > 0.0) { all_greedy = false; break; }
            }
            if (all_greedy) {
                nb_argmax_rows(d_logits_.f(), d_argmax_.i32(), static_cast<int>(layout_.vocab_size), n, stream_);
                int32_t h_arg[kMaxVerify];
                check_cu(cudaMemcpyAsync(h_arg, d_argmax_.p, n * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_), "argmax");
                if (do_tap) {
                    // Only single-slot or separate per-token ingest
                    for (int k = 0; k < n; ++k) {
                        // Shift tap row k to row 0 if k > 0 via direct ingest helper
                        if (k == 0) {
                            dflash_->ingest_taps(static_cast<int>(tokens[off + k].slot), static_cast<int>(pos0s[k]), 1, stream_);
                        } else {
                            const size_t stride = 5 * layout_.d_model;
                            check_cu(cudaMemcpyAsync(dflash_->taps_buffer(), dflash_->taps_buffer() + k * stride,
                                                     stride * sizeof(float), cudaMemcpyDeviceToDevice, stream_), "tap_shift");
                            dflash_->ingest_taps(static_cast<int>(tokens[off + k].slot), static_cast<int>(pos0s[k]), 1, stream_);
                        }
                    }
                }
                check_cu(cudaStreamSynchronize(stream_), "step_greedy_sync");
                for (int k = 0; k < n; ++k) out_ids[off + k] = static_cast<unsigned>(h_arg[k]);
            } else {
                std::vector<float> h_logits(static_cast<size_t>(n) * layout_.vocab_size);
                check_cu(cudaMemcpyAsync(h_logits.data(), d_logits_.p, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_), "logits");
                if (do_tap) {
                    for (int k = 0; k < n; ++k) {
                        if (k > 0) {
                            const size_t stride = 5 * layout_.d_model;
                            check_cu(cudaMemcpyAsync(dflash_->taps_buffer(), dflash_->taps_buffer() + k * stride,
                                                     stride * sizeof(float), cudaMemcpyDeviceToDevice, stream_), "tap_shift");
                        }
                        dflash_->ingest_taps(static_cast<int>(tokens[off + k].slot), static_cast<int>(pos0s[k]), 1, stream_);
                    }
                }
                check_cu(cudaStreamSynchronize(stream_), "step_sample_sync");
                for (int k = 0; k < n; ++k) {
                    out_ids[off + k] = sample_vocab(h_logits.data() + static_cast<size_t>(k) * layout_.vocab_size,
                                                    layout_.vocab_size, samplers[tokens[off + k].slot]);
                }
            }
        }
        return out_ids;
    }

    std::vector<unsigned> speculative_next(unsigned slot, size_t anchor_tok,
                                           strata::core::gemma4_sampling::Sampling* smp) override {
        if (!dflash_) throw std::runtime_error("NanbeigeExecutor: DFlash2 not enabled");
        if (slot >= slots_) throw std::invalid_argument("NanbeigeExecutor: invalid spec slot");
        const unsigned pos0 = slot_pos_[slot];
        const int n_draft = std::min<int>(dflash_->default_n_draft(),
                                          static_cast<int>(max_ctx_ > pos0 + 2 ? max_ctx_ - pos0 - 2 : 0));
        if (n_draft <= 0) {
            std::vector<strata::core::gemma4_sampling::Sampling> tmp(slots_);
            if (smp) tmp[slot] = *smp;
            auto res = sample_step({Input{slot, anchor_tok, nullptr}}, tmp);
            if (smp) *smp = tmp[slot];
            return res;
        }

        const float temp = (smp && smp->temperature > 0.0) ? static_cast<float>(smp->temperature) : 0.0f;
        const bool prob = dflash_probabilistic_ && (temp > 0.0f);
        std::mt19937 local_rng(42);
        std::mt19937& rng = smp ? smp->rng : local_rng;

        // 1. Propose n_draft tokens with DFlash2
        std::vector<int32_t> drafts;
        std::vector<Dflash2CandidateDist> q_dists;
        const auto& head = out_head_tied_ ? tok_embd_ : out_head_;
        dflash_->draft_tokens(static_cast<int>(slot), static_cast<int>(pos0), static_cast<int32_t>(anchor_tok),
                              n_draft, tok_embd_.buf.p, tok_embd_.ggml_type, head.buf.p, head.ggml_type,
                              temp, prob, rng, drafts, prob ? &q_dists : nullptr, stream_);

        // 2. Parallel target verify over [anchor_tok, draft_0, ..., draft_{n_draft-1}]
        const int n_ver = 1 + static_cast<int>(drafts.size());
        std::vector<Input> ver_in(n_ver);
        ver_in[0] = Input{slot, anchor_tok, nullptr};
        for (size_t i = 0; i < drafts.size(); ++i) ver_in[1 + i] = Input{slot, static_cast<size_t>(drafts[i]), nullptr};
        forward_chunk(ver_in.data(), n_ver, true, 0);

        std::vector<unsigned> accepted;
        accepted.reserve(n_ver);
        const size_t V = layout_.vocab_size;

        if (temp <= 0.0f) {
            // Greedy lossless verify on GPU argmax (zero logit D2H!)
            nb_argmax_rows(d_logits_.f(), d_argmax_.i32(), static_cast<int>(V), n_ver, stream_);
            int32_t h_arg[kMaxVerify];
            check_cu(cudaMemcpyAsync(h_arg, d_argmax_.p, n_ver * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_), "spec_argmax");
            check_cu(cudaStreamSynchronize(stream_), "spec_greedy_sync");

            for (int i = 0; i < static_cast<int>(drafts.size()); ++i) {
                accepted.push_back(static_cast<unsigned>(h_arg[i]));
                if (h_arg[i] != drafts[i]) break;
            }
            if (static_cast<int>(accepted.size()) == static_cast<int>(drafts.size()) &&
                static_cast<int32_t>(accepted.back()) == drafts.back()) {
                accepted.push_back(static_cast<unsigned>(h_arg[drafts.size()]));
            }
        } else {
            // Lossless probabilistic rejection sampling
            std::vector<float> h_logits(static_cast<size_t>(n_ver) * V);
            check_cu(cudaMemcpyAsync(h_logits.data(), d_logits_.p, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_), "spec_logits");
            check_cu(cudaStreamSynchronize(stream_), "spec_prob_sync");

            auto compute_probs = [&](const float* row, std::vector<double>& p_out) {
                p_out.resize(V);
                float mx = -1e38f;
                for (size_t v = 0; v < V; ++v) if (row[v] > mx) mx = row[v];
                double sum = 0.0;
                const double inv_t = 1.0 / static_cast<double>(temp);
                for (size_t v = 0; v < V; ++v) {
                    double e = std::exp((static_cast<double>(row[v]) - static_cast<double>(mx)) * inv_t);
                    p_out[v] = e;
                    sum += e;
                }
                const double inv_s = 1.0 / sum;
                for (size_t v = 0; v < V; ++v) p_out[v] *= inv_s;
            };

            std::vector<double> p_tgt;
            bool all_accepted = true;
            for (int i = 0; i < static_cast<int>(drafts.size()); ++i) {
                const float* row = h_logits.data() + static_cast<size_t>(i) * V;
                compute_probs(row, p_tgt);
                const int32_t dt = drafts[i];
                double q_dt = 1.0;
                if (prob && i < static_cast<int>(q_dists.size())) {
                    q_dt = 0.0;
                    for (int k = 0; k < q_dists[i].count; ++k) {
                        if (q_dists[i].tokens[k] == dt) { q_dt = std::max<double>(1e-9, q_dists[i].probs[k]); break; }
                    }
                }
                const double p_dt = p_tgt[dt];
                const double acc_prob = (q_dt > 0.0) ? std::min(1.0, p_dt / q_dt) : 0.0;
                const double u = std::generate_canonical<double, 53>(rng);
                if (u < acc_prob) {
                    accepted.push_back(static_cast<unsigned>(dt));
                } else {
                    // Residual resample: max(0, p_tgt - q_dist)
                    if (prob && i < static_cast<int>(q_dists.size())) {
                        for (int k = 0; k < q_dists[i].count; ++k) {
                            const int32_t tk = q_dists[i].tokens[k];
                            p_tgt[tk] = std::max(0.0, p_tgt[tk] - static_cast<double>(q_dists[i].probs[k]));
                        }
                    } else {
                        p_tgt[dt] = 0.0;
                    }
                    double rsum = 0.0;
                    for (size_t v = 0; v < V; ++v) rsum += p_tgt[v];
                    unsigned picked = 0;
                    if (rsum > 1e-12) {
                        double draw = std::generate_canonical<double, 53>(rng) * rsum;
                        for (size_t v = 0; v < V; ++v) {
                            draw -= p_tgt[v];
                            if (draw <= 0.0) { picked = static_cast<unsigned>(v); break; }
                        }
                    } else {
                        picked = sample_vocab(row, V, *smp);
                    }
                    accepted.push_back(picked);
                    all_accepted = false;
                    break;
                }
            }
            if (all_accepted) {
                const float* last_row = h_logits.data() + static_cast<size_t>(drafts.size()) * V;
                accepted.push_back(sample_vocab(last_row, V, *smp));
            }
        }

        // 3. Rewind KV cache to exact committed count (anchor + accepted drafts; bonus token is NOT in KV yet!)
        // Wait: ver_in[0] = anchor_tok (at pos0) -> accepted[0] is next token after anchor_tok!
        // If accepted.size() == m, then ver_in[0..m-1] are all committed in KV (pos0 .. pos0 + m - 1),
        // and accepted[m-1] is the next token to feed on the next step (at pos0 + m)!
        const unsigned committed_new = static_cast<unsigned>(accepted.size());
        slot_pos_[slot] = pos0 + committed_new;
        release_pages_above(slot, slot_pos_[slot]);

        // 4. Commit target taps for the `committed_new` accepted rows into DFlash2 KV ring
        dflash_->ingest_taps(static_cast<int>(slot), static_cast<int>(pos0), static_cast<int>(committed_new), stream_);
        check_cu(cudaStreamSynchronize(stream_), "spec_ingest_sync");
        return accepted;
    }

    // Prefix Snapshot Save/Load/Drop (Host RAM)
    bool supports_prefix_snapshots() const override { return snap_budget_bytes_ > 0; }

    uint64_t save_prefix(unsigned slot) override {
        if (slot >= slots_ || snap_budget_bytes_ == 0) return 0;
        const unsigned pos = slot_pos_[slot];
        if (pos == 0) return 0;
        const unsigned npages = (pos + kNbPageTokens - 1) / kNbPageTokens;
        const size_t k_per = static_cast<size_t>(kv_pool_.n_layers) * kv_pool_.n_kv_heads * kNbPageTokens * (kv_pool_.k_is_q8 ? 128 : 64);
        const size_t v_per = static_cast<size_t>(kv_pool_.n_layers) * kv_pool_.n_kv_heads * kNbPageTokens * 64;
        const size_t s_per = static_cast<size_t>(kv_pool_.n_layers) * kv_pool_.n_kv_heads * kNbPageTokens * 4;
        const size_t need = npages * (k_per + v_per + 2 * s_per * sizeof(uint16_t));
        if (snap_used_bytes_ + need > snap_budget_bytes_) return 0;

        PrefixSnap snap;
        snap.pos = pos;
        snap.k_codes.resize(npages * k_per);
        snap.v_codes.resize(npages * v_per);
        snap.k_scales.resize(npages * s_per);
        snap.v_scales.resize(npages * s_per);
        for (unsigned p = 0; p < npages; ++p) {
            const size_t phys = static_cast<size_t>(slot_pages_[slot][p]);
            check_cu(cudaMemcpyAsync(snap.k_codes.data() + p * k_per, kv_pool_.k_codes + phys * k_per, k_per, cudaMemcpyDeviceToHost, stream_), "snap_kc");
            check_cu(cudaMemcpyAsync(snap.v_codes.data() + p * v_per, kv_pool_.v_codes + phys * v_per, v_per, cudaMemcpyDeviceToHost, stream_), "snap_vc");
            check_cu(cudaMemcpyAsync(snap.k_scales.data() + p * s_per, kv_pool_.k_scales + phys * s_per, s_per * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_), "snap_ks");
            check_cu(cudaMemcpyAsync(snap.v_scales.data() + p * s_per, kv_pool_.v_scales + phys * s_per, s_per * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_), "snap_vs");
        }
        check_cu(cudaStreamSynchronize(stream_), "snap_save_sync");
        const uint64_t id = next_snap_id_++;
        snap_used_bytes_ += snap.bytes();
        snaps_.emplace(id, std::move(snap));
        return id;
    }

    unsigned load_prefix(unsigned slot, uint64_t handle) override {
        if (slot >= slots_) throw std::invalid_argument("NanbeigeExecutor: invalid load_prefix slot");
        auto it = snaps_.find(handle);
        if (it == snaps_.end()) throw std::invalid_argument("NanbeigeExecutor: unknown prefix handle");
        const auto& snap = it->second;
        reset(slot);
        ensure_pages(slot, snap.pos);
        const unsigned npages = (snap.pos + kNbPageTokens - 1) / kNbPageTokens;
        const size_t k_per = static_cast<size_t>(kv_pool_.n_layers) * kv_pool_.n_kv_heads * kNbPageTokens * (kv_pool_.k_is_q8 ? 128 : 64);
        const size_t v_per = static_cast<size_t>(kv_pool_.n_layers) * kv_pool_.n_kv_heads * kNbPageTokens * 64;
        const size_t s_per = static_cast<size_t>(kv_pool_.n_layers) * kv_pool_.n_kv_heads * kNbPageTokens * 4;
        for (unsigned p = 0; p < npages; ++p) {
            const size_t phys = static_cast<size_t>(slot_pages_[slot][p]);
            check_cu(cudaMemcpyAsync(kv_pool_.k_codes + phys * k_per, snap.k_codes.data() + p * k_per, k_per, cudaMemcpyHostToDevice, stream_), "load_kc");
            check_cu(cudaMemcpyAsync(kv_pool_.v_codes + phys * v_per, snap.v_codes.data() + p * v_per, v_per, cudaMemcpyHostToDevice, stream_), "load_vc");
            check_cu(cudaMemcpyAsync(kv_pool_.k_scales + phys * s_per, snap.k_scales.data() + p * s_per, s_per * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_), "load_ks");
            check_cu(cudaMemcpyAsync(kv_pool_.v_scales + phys * s_per, snap.v_scales.data() + p * s_per, s_per * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_), "load_vs");
        }
        check_cu(cudaStreamSynchronize(stream_), "snap_load_sync");
        slot_pos_[slot] = snap.pos;
        // Note: DFlash2 ring starts fresh from restored prefix (will self-populate on next tokens without error)
        if (dflash_) dflash_->reset(static_cast<int>(slot));
        return snap.pos;
    }

    void drop_prefix(uint64_t handle) noexcept override {
        auto it = snaps_.find(handle);
        if (it != snaps_.end()) {
            snap_used_bytes_ -= it->second.bytes();
            snaps_.erase(it);
        }
    }

    bool export_prefix(uint64_t handle, const std::string& path) override {
        auto it = snaps_.find(handle);
        if (it == snaps_.end()) return false;
        const auto& snap = it->second;
        std::ofstream os(path, std::ios::binary | std::ios::trunc);
        if (!os) return false;
        const char magic[8] = {'N','B','K','V','0','0','0','1'};
        const uint32_t hdr[6] = {
            snap.pos,
            static_cast<uint32_t>(kv_pool_.k_is_q8 ? 1u : 0u),
            static_cast<uint32_t>(snap.k_codes.size()),
            static_cast<uint32_t>(snap.k_scales.size()),
            static_cast<uint32_t>(snap.v_codes.size()),
            static_cast<uint32_t>(snap.v_scales.size()),
        };
        os.write(magic, 8);
        os.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        os.write(reinterpret_cast<const char*>(snap.k_codes.data()), static_cast<std::streamsize>(snap.k_codes.size()));
        os.write(reinterpret_cast<const char*>(snap.k_scales.data()), static_cast<std::streamsize>(snap.k_scales.size() * sizeof(uint16_t)));
        os.write(reinterpret_cast<const char*>(snap.v_codes.data()), static_cast<std::streamsize>(snap.v_codes.size()));
        os.write(reinterpret_cast<const char*>(snap.v_scales.data()), static_cast<std::streamsize>(snap.v_scales.size() * sizeof(uint16_t)));
        return os.good();
    }

    std::pair<uint64_t, unsigned> import_prefix(const std::string& path) override {
        if (snap_budget_bytes_ == 0) return {0, 0};
        std::ifstream is(path, std::ios::binary);
        if (!is) return {0, 0};
        char magic[8] = {};
        uint32_t hdr[6] = {};
        is.read(magic, 8);
        is.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (!is || std::memcmp(magic, "NBKV0001", 8) != 0) return {0, 0};
        const unsigned pos = hdr[0];
        const bool file_q8 = (hdr[1] != 0);
        if (file_q8 != kv_pool_.k_is_q8 || pos == 0 || pos > max_ctx_) return {0, 0};
        const size_t kc = hdr[2], ks = hdr[3], vc = hdr[4], vs = hdr[5];
        const size_t need = kc + ks * 2 + vc + vs * 2;
        if (snap_used_bytes_ + need > snap_budget_bytes_) return {0, 0};
        PrefixSnap snap;
        snap.pos = pos;
        snap.k_codes.resize(kc);
        snap.k_scales.resize(ks);
        snap.v_codes.resize(vc);
        snap.v_scales.resize(vs);
        is.read(reinterpret_cast<char*>(snap.k_codes.data()), static_cast<std::streamsize>(kc));
        is.read(reinterpret_cast<char*>(snap.k_scales.data()), static_cast<std::streamsize>(ks * sizeof(uint16_t)));
        is.read(reinterpret_cast<char*>(snap.v_codes.data()), static_cast<std::streamsize>(vc));
        is.read(reinterpret_cast<char*>(snap.v_scales.data()), static_cast<std::streamsize>(vs * sizeof(uint16_t)));
        if (!is) return {0, 0};
        const uint64_t id = next_snap_id_++;
        snap_used_bytes_ += snap.bytes();
        snaps_.emplace(id, std::move(snap));
        return {id, pos};
    }

    size_t active_kv_bytes() const override {
        const size_t used_pages = static_cast<size_t>(kv_pool_.max_pages) - free_pages_.size();
        const size_t k_per = static_cast<size_t>(kv_pool_.n_layers) * kv_pool_.n_kv_heads * kNbPageTokens * (kv_pool_.k_is_q8 ? 128 : 64);
        const size_t v_per = static_cast<size_t>(kv_pool_.n_layers) * kv_pool_.n_kv_heads * kNbPageTokens * 64;
        const size_t s_per = static_cast<size_t>(kv_pool_.n_layers) * kv_pool_.n_kv_heads * kNbPageTokens * 4 * sizeof(uint16_t);
        return used_pages * (k_per + v_per + 2 * s_per);
    }

    size_t total_kv_pages() const override {
        return static_cast<size_t>(kv_pool_.max_pages);
    }
};

} // namespace strata::dense
