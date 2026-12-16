#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::core {

/// Which portion of a verify window graph `Verifier::record_window` records.
/// Used by Wave 11 `STRATA_BATCH_SPLIT_K0` to split Layer 0 (inputs + embed + pre/post L0)
/// from the remaining layers + LM head so the GPU front-end launches a tiny ~45-node graph
/// before `k0` instead of a monolithic ~1,600-node 40-layer graph over USB4/PCIe.
enum class RecordSlice : uint8_t {
    kFull = 0,
    kFirstLayerOnly = 1,
    kAfterFirstLayer = 2,
};

/// Parse a default-on boolean environment variable (`nullptr`, empty, or non-'0' => true; "0" => false).
inline bool k0_env_default_on(const char* env) {
    return env == nullptr || env[0] == '\0' || env[0] != '0';
}

inline bool batch_split_k0_enabled(const char* env) { return k0_env_default_on(env); }
inline bool embed_stage_host_enabled(const char* env) { return k0_env_default_on(env); }
inline bool adapt_post_verify_enabled(const char* env) { return k0_env_default_on(env); }

/// Whether a batch capture should split into `exec_bm_` (Layer `lb`) + `exec_bm_tail_` (`lb + 1 .. le - 1` + head).
inline bool should_split_batch_k0(bool batch_rec, int64_t lb, int64_t le, bool loop_on, bool split_enabled) {
    return batch_rec && (le - lb) >= 2 && !loop_on && split_enabled;
}

/// Whether `NativeEmbed` rows should be gathered on the host CPU into a tiny contiguous mapped staging
/// buffer and transferred via one coalesced `float4` copy instead of scattered GPU PCIe reads over 300-500 MiB.
inline bool should_stage_native_embed_host(int64_t lb, bool has_native_embed, bool in_vram, bool has_host_ptr,
                                           size_t row_bytes, bool stage_enabled) {
    return lb == 0 && has_native_embed && !in_vram && has_host_ptr && row_bytes > 0 && stage_enabled;
}

/// 16-byte-padded byte size for `n_rows` of `row_bytes` (so `words = bytes / 4` is always a multiple of 4
/// for 16-byte `float4` coalescing in `copy_from_mapped_multi`).
inline size_t embed_stage_padded_bytes(int64_t n_rows, size_t row_bytes) {
    if (n_rows <= 0 || row_bytes == 0) return 0;
    const size_t raw = (size_t) n_rows * row_bytes;
    return (raw + 15u) & ~size_t(15u);
}

/// Gather `T` quantized embedding rows on the host CPU into contiguous mapped staging memory.
/// Out-of-range token IDs are zero-filled to match GPU `embed_rows_kernel` bounds safety.
inline void stage_embed_rows_host(uint8_t* dst, const uint8_t* src_table, size_t row_bytes, int64_t n_vocab,
                                  const int32_t* tokens, int T) {
    if (dst == nullptr || src_table == nullptr || row_bytes == 0 || tokens == nullptr || T <= 0) return;
    for (int t = 0; t < T; ++t) {
        uint8_t* out = dst + (size_t) t * row_bytes;
        const int32_t tok = tokens[t];
        if (tok >= 0 && (int64_t) tok < n_vocab) {
            std::memcpy(out, src_table + (size_t) tok * row_bytes, row_bytes);
        } else {
            std::memset(out, 0, row_bytes);
        }
    }
}

/// Generic copy descriptor mirroring `strata::kernels::MappedCopy` (max 8 entries per kernel launch).
struct MappedCopySpec {
    void* dst = nullptr;
    const void* src = nullptr;
    int64_t words = 0;
};

static constexpr int kMaxMappedInputCopies = 8;

/// Build a fused list of mapped-memory input copies for a verify window (`tok_`, `step_`, active `T` slices
/// of `pos_`, and optional host-staged quantized embedding rows `emb_raw_`).
/// Returns the number of entries written to `out` (<= 8).
inline int build_mapped_input_copies(MappedCopySpec* out, int T, int64_t MT, int64_t kStepCount,
                                     int64_t NH, int64_t NKV, int64_t IQ,
                                     int32_t* d_tok, const int32_t* m_tok,
                                     int32_t* d_step, const int32_t* m_step,
                                     int32_t* d_pos, const int32_t* m_pos,
                                     uint8_t* d_emb_raw, const uint8_t* m_emb_raw, size_t emb_row_bytes) {
    int n = 0;
    if (out == nullptr || T <= 0) return 0;
    if (d_tok != nullptr && m_tok != nullptr) {
        out[n++] = {d_tok, m_tok, (int64_t) T};
    }
    if (d_step != nullptr && m_step != nullptr && kStepCount > 0) {
        out[n++] = {d_step, m_step, (int64_t) T * kStepCount};
    }
    if (d_pos != nullptr && m_pos != nullptr && MT >= T) {
        if ((int64_t) T == MT) {
            const int64_t total_pos = MT * (NH + NKV + IQ);
            if (total_pos > 0) out[n++] = {d_pos, m_pos, total_pos};
        } else {
            if (NH > 0) out[n++] = {d_pos, m_pos, (int64_t) T * NH};
            if (NKV > 0) out[n++] = {d_pos + MT * NH, m_pos + MT * NH, (int64_t) T * NKV};
            if (IQ > 0) out[n++] = {d_pos + MT * (NH + NKV), m_pos + MT * (NH + NKV), (int64_t) T * IQ};
        }
    }
    if (d_emb_raw != nullptr && m_emb_raw != nullptr && emb_row_bytes > 0 && n < kMaxMappedInputCopies) {
        const size_t padded = embed_stage_padded_bytes(T, emb_row_bytes);
        if (padded > 0) out[n++] = {d_emb_raw, m_emb_raw, (int64_t) (padded / 4u)};
    }
    return n;
}

}  // namespace strata::core
