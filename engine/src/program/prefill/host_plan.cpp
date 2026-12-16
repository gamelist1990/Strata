#if defined(_WIN32) && !defined(NOMINMAX)
#define NOMINMAX
#endif
#include "host_plan.hpp"
#include "../generate_cli.hpp"
#include "../generate_diag.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/program/prefill_plan.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::program::host_plan {
    using diag::drive_read_gbps;
    using diag::g_last_h2d_gbps;

    int64_t host_plan_chunk(const cli::Options& o, const core::ModelGeometry& g,
                               core::ExpertSource* srcp, core::FileExpertSource& src,
                               int64_t chunk, uint64_t gpu_cache_bytes, int64_t cache_slots,
                               const std::function<bool(int64_t)>& fits_vram,
                               const std::function<void(int64_t, uint64_t&, int64_t&)>& lend_of,
                               const std::function<int64_t(int64_t)>& ring_full,
                               const std::function<void()>& restore, int64_t tokens_hint) {
        namespace pp = strata::program::prefill_plan;
        const char* off = std::getenv("STRATA_PREFILL_HOST_PLAN");
        if (!o.prefill_auto || chunk <= 0 || srcp != &src || (off != nullptr && off[0] == '0') ||
            !strata::prefill::Prefill::ring_bytes_enabled())
            return chunk;
        const auto& lay = strata::kernels::cpu::expert_layout();
        uint64_t total = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) total += (uint64_t) lay.blob_bytes(l) * (uint64_t) g.n_expert;
        if (total == 0 || gpu_cache_bytes >= total) return chunk;   // the GPU holds every expert: no file tier
        const auto hm = strata::core::sample_host_memory();
        if (!hm) return chunk;
        const uint64_t slack = 1200ull << 20;   // MemAvailable overstates what the cache can hold (~1 GiB on the #2824 box)
        pp::Host host;
        host.page_cache = src.unbuffered() ? 0 : (hm->available > slack ? hm->available - slack : 0);
        host.h2d_gbps = g_last_h2d_gbps > 0.0 ? g_last_h2d_gbps : 12.0;
        std::string why;
        host.ssd_gbps = drive_read_gbps(o.native_preset.empty() ? o.pack : o.native_preset, why);   // where the experts live
        if (const char* e = std::getenv("STRATA_PREFILL_PLAN_TOKS"); e != nullptr && std::atof(e) > 0.0)
            host.compute_tok_s = std::atof(e);
        const uint64_t ram_copy = src.complement_ready() ? src.resident_bytes() : 0;
        const int64_t kept_slots = src.complement_ready() ? src.resident_lent_slots() : 0;
        const uint64_t slot_avg = cache_slots > 0 ? gpu_cache_bytes / (uint64_t) cache_slots : 0;
        const uint64_t kept_bytes = (uint64_t) std::max<int64_t>(0, kept_slots) * slot_avg;   // the copy's lend region
        pp::Tier tier;
        tier.experts_total = total;
        tier.gpu_cache = gpu_cache_bytes;
        const uint64_t ram_outside_gpu = ram_copy > kept_bytes ? ram_copy - kept_bytes : 0;
        tier.file_tier = total > gpu_cache_bytes + ram_outside_gpu ? total - gpu_cache_bytes - ram_outside_gpu : 0;
        tier.extra_file = o.ple_gguf.empty() ? 0 : (350ull << 20);   // PLE rows the prompt touches (#2824: ~0.35 GiB)
        const int64_t tokens = tokens_hint > 0 ? tokens_hint
                                               : std::max<int64_t>(chunk, std::min<int64_t>(std::max<int64_t>(o.max_context, 4096), 32768));
        std::vector<pp::Option> opts;
        auto add = [&](int64_t c, int64_t ring_req) {
            strata::prefill::Prefill::set_ring_budget((int) ring_req, 0);
            if (!fits_vram(c)) return;
            pp::Option op;
            op.chunk = c;
            op.ring = strata::prefill::Prefill::ring_slots_for(c);
            op.ring_full = ring_full(c);
            uint64_t lb = 0;
            int64_t ls = 0;
            lend_of(c, lb, ls);
            op.lend_bytes = lb;
            op.lend_kept = std::min<uint64_t>(lb, kept_bytes);
            for (const pp::Option& e : opts) if (e.chunk == op.chunk && e.ring == op.ring) return;
            opts.push_back(op);
        };
        // today's pick first, priced under the ring state it left
        restore();
        pp::Option base;
        base.chunk = chunk;
        base.ring = strata::prefill::Prefill::ring_slots_for(chunk);
        base.ring_full = ring_full(chunk);
        {
            uint64_t lb = 0;
            int64_t ls = 0;
            lend_of(chunk, lb, ls);
            base.lend_bytes = lb;
            base.lend_kept = std::min<uint64_t>(lb, kept_bytes);
        }
        opts.push_back(base);
        for (int64_t c = chunk; c >= 512; c -= 256) {
            const int64_t full = ring_full(c);
            add(c, (int) full);
            if (full > 32) add(c, (int) (full / 2));
            if (full > 16) add(c, 16);
        }
        pp::Pick pick = pp::choose(host, tier, tokens, opts, 0);
        std::fprintf(stderr, "%s\n", pp::describe(pick, host, tokens).c_str());
        std::fprintf(stderr, "strata: prefill plan inputs: %.1f GiB experts, %.1f GiB in the GPU caches, %.1f GiB RAM copy "
                             "(%lld lend slots kept), file tier %.1f GiB; %.1f GiB available for the page cache%s; PCIe %.1f GB/s; "
                             "drive %.2f GB/s (%s); a %lld-token prompt\n",
                     (double) total / pp::kGiB, (double) gpu_cache_bytes / pp::kGiB, (double) ram_copy / pp::kGiB,
                     (long long) kept_slots, (double) tier.file_tier / pp::kGiB, (double) host.page_cache / pp::kGiB,
                     src.unbuffered() ? " (the file tier reads unbuffered: none)" : "", host.h2d_gbps, host.ssd_gbps, why.c_str(),
                     (long long) tokens);
        if (!pick.changed) {
            restore();
            return chunk;
        }
        strata::prefill::Prefill::set_ring_budget((int) pick.best.opt.ring, 0);
        return pick.best.opt.chunk;
    }
}  // namespace strata::program::host_plan
