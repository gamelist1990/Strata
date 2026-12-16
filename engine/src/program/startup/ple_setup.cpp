#include "ple_setup.hpp"
#include "strata/core/session.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/prefill/w39_prefill_ram.hpp"
#include <cstdlib>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

namespace strata::program::ple_setup {
    // the six layer-1 weights the PLE reads, from CUDA0's table (again after a trimmed split reloads it)
bool wire_ple(const core::WeightTable& t, core::SessionState& ss, bool native_ple_key) {
        const strata::core::WeightRef* wk = t.find("blk.1.ple_key.weight");
        const strata::core::WeightRef* wv = t.find("blk.1.ple_value.weight");
        const strata::core::WeightRef* wnk = t.find("blk.1.ple_norm_key.weight");
        const strata::core::WeightRef* wnq = t.find("blk.1.ple_norm_query.weight");
        const strata::core::WeightRef* wnc = t.find("blk.1.ple_norm_conv.weight");
        const strata::core::WeightRef* wc = t.find("blk.1.ple_conv1d.weight");
        if (!wk || !wv || !wnk || !wnq || !wnc || !wc) {
            std::fprintf(stderr, "strata generate: the pack has no blk.1.ple_* tensors, so the PLE cannot be "
                                 "wired - and running without it is a DIFFERENT MODEL (LEDGER L123)\n");
            return false;
        }
        // `ple_key` is S2 and the loader has already widened its scales to f32, so the two planes are located
        // by the sizes the `WeightRef` records rather than re-derived - the same rule `plane_ptrs` follows.
        if (!wk->quantized()) {
            // plan v0.3 P6: the IQ model files' BF16 key (the pack's extra.bin, raw BF16)
            ss.ple.w.key_bf16 = (const uint16_t*) wk->data;
        } else if (wk->data != nullptr) {
            ss.ple.w.key_codes = (const uint8_t*) wk->data;
            ss.ple.w.key_scales = (const float*) ((const uint8_t*) wk->data + wk->codes_bytes);
        }
        if (native_ple_key && wk->quantized()) {
            if (!wk->native_data || (wk->native_type != 42 && wk->native_type != 18 && wk->native_type != 23 &&
                                     wk->native_type != 8) || !wk->native_q8_1) {
                std::fprintf(stderr, "strata generate: native PLE key is absent or incompatible\n");
                return false;
            }
            ss.ple.w.key_native_data = wk->native_data;
            ss.ple.w.key_native_type = wk->native_type;
            ss.ple.w.key_native_q8_1 = wk->native_q8_1;
        }
        ss.ple.w.value_bf16 = (const uint16_t*) wv->data;
        ss.ple.w.norm_key = (const float*) wnk->data;
        ss.ple.w.norm_query = (const float*) wnq->data;
        ss.ple.w.norm_conv = (const float*) wnc->data;
        // The conv1d kernel reads F16, so this cast is a claim about the pack's storage.  A checkpoint that keeps
        // the tensor F32 (Q8_0, UD-Q4_K_XL) would hand the kernel the low halves of the f32 words - not an error,
        // a plausible wrong layer-1 routing.  tools/iq_pack.py narrows it (index kind 3); a pack that did not is
        // refused here (#255, gopinath87607).  F16 is index kind 5 or 3 (F16InF32) in a native pack and kind 0
        // (verbatim 2-byte F16) in the canonical Q2_0 pack; BF16 (kind 4) has the same size and is not F16.
        const bool f16 = wc->kind == strata::core::WeightKind::F16InF32 ||
                         (wc->kind == strata::core::WeightKind::Verbatim && wc->code_bits == 0);
        if (!f16 || wc->bytes != (uint64_t) wc->elements * 2) {
            std::fprintf(stderr, "strata generate: blk.1.ple_conv1d.weight is not stored as F16 (pack index kind %d, "
                                 "%llu B for %lld values); the PLE conv1d kernel reads F16 - repack with "
                                 "tools/iq_pack.py\n",
                         (int) wc->kind, (unsigned long long) wc->bytes, (long long) wc->elements);
            return false;
        }
        ss.ple.w.conv1d_f16 = (const uint16_t*) wc->data;
        return true;
    }
// #1425 #1549 #1629: --ple-io direct (the default) does unbuffered random reads of the n-gram table; on some drives
// (DRAM-less NVMe, Windows unbuffered I/O) they run at 34 MB/s or 4-8 tok/s and a prompt reads layer 1 for minutes.
// Rows per second of a short cold probe: a few batches of random rows through the same batched reader a prompt chunk
// uses, stopped after ~0.6 s. Returns <= 0 when nothing could be measured.
double ple_direct_rows_per_s(strata::kernels::PleTable& t) {
    const uint64_t n = t.rows();
    if (n < 4096) return -1.0;
    constexpr size_t kTok = 4;   // 64 rows a batch
    std::vector<uint32_t> rows(kTok * 16);
    // one token's PLE rows are PLE_N_HEADS x PLE_HEAD_DIM floats = the compiled hidden size (2560 for Flash-Next, 4096 for q4_big): a
    // buffer of 2560 floats a token was a heap overflow of 24 KB at hidden 4096 (found by an ASan run; on Metal it landed in Apple's
    // shader-cache objects and the first pipeline of the first window died in MTLCompilerFSCache::getElementImpl)
    std::vector<float> out(kTok * (size_t) strata::kernels::PLE_N_HEADS * (size_t) strata::kernels::PLE_HEAD_DIM);
    uint64_t x = 0x9E3779B97F4A7C15ull ^ n;
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t done = 0;
    double el = 0;
    for (int b = 0; b < 64; ++b) {
        for (auto& r : rows) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; r = (uint32_t) (x % n); }
        std::string e;
        if (!t.gather_batch(rows.data(), kTok, out.data(), e)) return -1.0;
        done += rows.size();
        el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el > 0.6) break;
    }
    const double rps = el > 0 ? (double) done / el : -1.0;
    const auto w39_cfg = strata::prefill::w39::config();
    const auto dec = strata::prefill::w39::evaluate_ple_direct_probe(
        rps, w39_cfg.ple_slow_threshold_rps, w39_cfg.ple_smart_io);
    if (dec.enable_buffered_fallback) {
        strata::kernels::ple_prefetch_enable(true);
#if !defined(_WIN32)
        if (std::getenv("STRATA_PLE_AUTO_MMAP") == nullptr) {
            ::setenv("STRATA_PLE_AUTO_MMAP", "1", 0);
        }
#endif
        std::fprintf(stderr,
                     "strata generate: W39-PLE-SMART-IO safeguard: --ple-io direct probed %.0f rows/s (%.1f MB/s < %.0f rows/s); "
                     "armed buffered page-cache fallback (STRATA_PLE_AUTO_MMAP=1, ple_prefetch=on; 0-ULP identical bytes; "
                     "STRATA_W39_PLE_SMART_IO=0 disables)\n",
                     rps, dec.est_mb_per_s, w39_cfg.ple_slow_threshold_rps);
    }
    return rps;
}


} // namespace strata::program::ple_setup
