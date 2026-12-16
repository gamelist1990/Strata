// CLI parsing, device / CPU policy, model geometry and RoPE resolution.
#include "model_bootstrap.hpp"
#include "../generate_diag.hpp"
#include "strata/platform/memory.hpp"
#include "strata/core/win_hip_risky.hpp"
#include "strata/core/arch_defaults.hpp"
#include "strata/core/kfd_settle.hpp"
#include "strata/core/kfd_quiet.hpp"
#include "strata/core/device_error_exit.hpp"
#if defined(STRATA_USE_HIP) && defined(__linux__)
#include "strata/kernels/fused_gr.hpp"
#endif
#include "strata/core/page_cache_drop.hpp"
#include "strata/core/gfx11_extra.hpp"
#include "strata/core/rdna23_opt.hpp"
#include "strata/core/gfx12_chunk.hpp"
#include "strata/core/nv_chunk.hpp"
#include "strata/core/nv_defaults.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/core/device.hpp"
#include "strata/core/expert_nibble.hpp"
#include "strata/core/lookup_default.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/coupled_draft.hpp"
#include "strata/core/pinned.hpp"
#include "strata/core/remote_experts.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/halo_q4.hpp"
#include "strata/core/session.hpp"
#include "strata/core/ple_residency.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/prefill/gp100_prompt_default.hpp"
#include "strata/prefill/moe_fp4_tc.hpp"
#include "strata/quant/nvfp4_recipe.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/card_node.hpp"
#include "strata/kernels/cpu/numa_pool.hpp"
#include "strata/platform/home_cpus.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/core/pcie_share_rule.hpp"
#include "strata/core/verify.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/core/sm120_series.hpp"
#if defined(STRATA_PREFILL_MMQ)
#include "strata/prefill/moe_mmq.hpp"
#endif
#include "strata/core/native_dense.hpp"
#include "strata/program/split_walk.hpp"
#include "strata/platform/host_limits.hpp"
#include "strata/spec/suffix_drafter.hpp"
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/family_layout.hpp"
#if defined(_WIN32)
#include "strata/platform/commit.hpp"
#else
#include <unistd.h>
#endif
#include <cuda_runtime.h>
#include "strata/core/nv8211.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <sstream>
#include <thread>

#if defined(STRATA_GPU_METAL)
namespace strata::metal_engine {
void set_model_shard(const char* shard1);
void set_batch_slots(int n);
void loop_adapter_set(const char* path, int passes);
void loop_coda_set(const char* sel);
}
#endif

namespace strata::program::startup {
namespace nib = strata::core::nibble;
using cli::usage;
using cli::nibble_refusal;
using diag::probe_pcie_h2d_gbps;
using diag::pcie_frac_for_gbps;

std::optional<int> configure_model(int argc, char** argv, cli::Options& o,
                                   ModelBootstrap& state, const BootstrapHooks& hooks) {
    [[maybe_unused]] auto& g_nv8211_main = hooks.nv8211_main;
    const auto& g_deterministic = hooks.deterministic;
    [[maybe_unused]] const bool kMmqBuilt = hooks.mmq_built;
    const auto spill_discrete_gpu = hooks.spill_discrete_gpu;
    const auto pcie_auto_split_ok = hooks.pcie_auto_split_ok;
    const auto decode_defaults_arch_ok = hooks.decode_defaults_arch_ok;
    const auto pcie_share_gfx12_default = hooks.pcie_share_gfx12_default;
    const auto pcie_auto_fork_arch_ok = hooks.pcie_auto_fork_arch_ok;

    bool have_tokens = false;
    bool ram_keep_by_flag = false;
    if (const int cli_rc = strata::program::cli::parse_cli_args(argc, argv, o, have_tokens, ram_keep_by_flag); cli_rc >= 0) {
        return cli_rc;
    }
    {   // --ram-keep-gib W (or STRATA_RAM_KEEP_GIB, for a program that cannot pass the flag; the flag wins): the RAM to leave free.  It also
        // raises the headroom of the explicit RAM modes (--resident-budget-gib, --resident-experts) to at least W, unless
        // STRATA_RESIDENT_HEADROOM_GIB is set (that value wins).
        if (!ram_keep_by_flag)
            if (const char* v = std::getenv("STRATA_RAM_KEEP_GIB"); v != nullptr && v[0] != '\0' && std::atof(v) > 0.0)
                o.ram_keep = strata::core::ram_keep_from_gib(std::atof(v));
        const char* hv = std::getenv("STRATA_RESIDENT_HEADROOM_GIB");
        if (o.ram_keep > 0 && !(hv != nullptr && std::atof(hv) >= 0.0) && o.resident_headroom < o.ram_keep)
            o.resident_headroom = o.ram_keep;
    }
    struct Rdna23UserEnv {
        bool attn_lanecell = false;
        bool verify_device_plan = false;
        bool verify_device_hits = false;
        bool b6_mmvq_rows = false;
        bool mtp_hip_prio = false;
        bool fuse_wait = false;
        bool fuse_hits = false;
        bool one_token_commit = false;
        bool qfuse_hc = false;
        bool hc_upmix = false;
        bool pf_hcdown = false;
        bool rdna2_sgemm = false;
        bool gr_rdna = false;
        bool q8_packed = false;
        bool expdec = false;
        bool mmq_tier_sort = false;
        bool pf_batch = false;
        bool gu_nt512 = false;
        bool hc_req8 = false;
        bool gr_fused = false;
        bool gdn_chunked = false;
    } rdna23_user_env;
    {
        auto has = [](const char* k) { return std::getenv(k) != nullptr; };
        rdna23_user_env.attn_lanecell = has("STRATA_ATTN_LANECELL");
        rdna23_user_env.verify_device_plan = has("STRATA_VERIFY_DEVICE_PLAN");
        rdna23_user_env.verify_device_hits = has("STRATA_VERIFY_DEVICE_HITS");
        rdna23_user_env.b6_mmvq_rows = has("STRATA_B6_MMVQ_ROWS");
        rdna23_user_env.mtp_hip_prio = has("STRATA_MTP_HIP_PRIO");
        rdna23_user_env.fuse_wait = has("STRATA_FUSE_WAIT");
        rdna23_user_env.fuse_hits = has("STRATA_FUSE_HITS");
        rdna23_user_env.one_token_commit = has("STRATA_ONE_TOKEN_COMMIT");
        rdna23_user_env.qfuse_hc = has("STRATA_QFUSE_HC");
        rdna23_user_env.hc_upmix = has("STRATA_HC_UPMIX");
        rdna23_user_env.pf_hcdown = has("STRATA_PF_HCDOWN");
        rdna23_user_env.rdna2_sgemm = has("STRATA_RDNA2_SGEMM");
        rdna23_user_env.gr_rdna = has("STRATA_GR_RDNA");
        rdna23_user_env.q8_packed = has("STRATA_Q8_PACKED");
        rdna23_user_env.expdec = has("STRATA_EXPDEC");
        rdna23_user_env.mmq_tier_sort = has("STRATA_MMQ_TIER_SORT");
        rdna23_user_env.pf_batch = has("STRATA_PF_BATCH");
        rdna23_user_env.gu_nt512 = has("STRATA_GU_NT512");
        rdna23_user_env.hc_req8 = has("STRATA_HC_REQ8");
        rdna23_user_env.gr_fused = has("STRATA_GR_FUSED");
        rdna23_user_env.gdn_chunked = has("STRATA_GDN_CHUNKED");
    }
    (void) rdna23_user_env;
#if defined(STRATA_USE_HIP)
    {   // gfx1151 (Strix Halo): the switches that are exact there are on by default (strata/core/arch_defaults.hpp); before
        // any engine code reads its switches (they are read at first use), and the user's own settings are kept
        cudaDeviceProp ad{};
        if (cudaGetDeviceProperties(&ad, 0) == cudaSuccess) {
            // an integrated Radeon (UMA / APU: the device property, not the name): the matrix-core prompt set is on by
            // default.  Only when EVERY visible GPU is integrated and of the same architecture, so a box that also holds a
            // discrete card (whichever the engine ends up using) keeps the old defaults.
            bool all_igpu = ad.integrated != 0;
            int ndev = 0;
            if (all_igpu && cudaGetDeviceCount(&ndev) == cudaSuccess) {
                for (int d = 1; d < ndev && d < 64; ++d) {
                    cudaDeviceProp od{};
                    if (cudaGetDeviceProperties(&od, d) != cudaSuccess || od.integrated == 0 ||
                        std::strncmp(od.gcnArchName, ad.gcnArchName, 7) != 0) { all_igpu = false; (void) cudaGetLastError(); break; }
                }
            }
            {   // Linux, every visible card gfx12: the chunked GDN scan from the first chunk (owner yes 2026-11-07; was the launcher's GDN_STACK_GFX12).
                // Before apply_arch_defaults, so its "30,000+ tokens" line is not printed when the variable is set.
                bool all_gfx12 = true;
                int nd12 = 0;
                if (cudaGetDeviceCount(&nd12) != cudaSuccess || nd12 < 1) all_gfx12 = false;
                for (int d = 0; all_gfx12 && d < nd12 && d < 64; ++d) {
                    cudaDeviceProp od{};
                    if (cudaGetDeviceProperties(&od, d) != cudaSuccess || !strata::kernels::gfx_arch_is_gfx12(od.gcnArchName)) all_gfx12 = false;
                }
                (void) cudaGetLastError();
#if defined(_WIN32)
                strata::core::apply_gdn_chunked_default(false, all_gfx12);
#else
                strata::core::apply_gdn_chunked_default(true, all_gfx12);
#endif
            }
            strata::core::apply_arch_defaults(ad.gcnArchName, all_igpu, o.batch, kMmqBuilt);
#if defined(_WIN32)
            const bool win_host = true;
#else
            const bool win_host = false;
#endif
            // UMA mode (021-minipc): the Radeon 780M's firmware (gc 11.0.1 MES) resets the GPU when the kernel evicts the queues of a
            // process that has a dispatch in a barrier loop, and a registered host arena is what gets it evicted (notes-021-minipc.md).
            // So its expert arena stays unregistered.  STRATA_UMA_REGISTER=1 (or STRATA_ARENA_PIN_GIB=0) registers it as before.
            if (strata::core::igpu_uma_arena_default(ad.gcnArchName, all_igpu, win_host))
                strata::core::arena_uma_no_register_flag().store(true);
            // and on Linux the arena asks for no transparent huge pages there (arch_defaults.hpp, igpu_arena_no_thp_default)
            if (strata::core::igpu_arena_no_thp_default(ad.gcnArchName, all_igpu, win_host))
                strata::core::arena_no_thp_flag().store(true);
            // and before READY it waits until its own KFD eviction counter has been quiet for 2 s (kfd_settle.hpp)
            if (strata::core::igpu_kfd_settle_default(ad.gcnArchName, all_igpu, win_host))
                strata::core::kfd_settle_flag().store(true);
#if defined(STRATA_USE_HIP) && defined(__linux__)
            // and the KFD is not provoked while our queues are busy (kfd_quiet.hpp): the same device class, HIP under Linux only
            if (strata::core::igpu_kfd_settle_default(ad.gcnArchName, all_igpu, win_host)) {
                strata::core::kfd_quiet::class_flag().store(true);
                // NOREG: the expert arena takes the unregistered path above (UMA mode) by default on the Radeon 780M class only (every
                // GPU node gfx1103, kfd_quiet.hpp nodes_in_noreg_class), without mlock: with the arena registered, the first request reset
                // the 780M on its first start (p2006, 11-15, three fixes in); unregistered, 12 of 12 starts ran clean.  gfx1150 and gfx1151
                // keep the registered arena.  STRATA_ARENA_PIN_GIB set by the user (or STRATA_UMA_REGISTER=1) wins; STRATA_KFD_QUIET_NOREG=0
                // registers.
                const bool noreg_cls =
                    strata::core::kfd_quiet::nodes_in_noreg_class(strata::core::kfd_quiet::read_topology("/sys/class/kfd/kfd/topology/nodes"));
                if (strata::core::kfd_quiet::noreg_default(noreg_cls, std::getenv("STRATA_KFD_QUIET"), std::getenv("STRATA_KFD_QUIET_NOREG"),
                                                           std::getenv("STRATA_UMA_REGISTER"))) {
                    strata::core::arena_uma_no_register_flag().store(true);
                    strata::core::kfd_quiet::noreg_flag().store(true);
                    if (std::getenv("STRATA_TRACE") != nullptr)
                        std::fprintf(stderr, "strata trace: kfd quiet: expert arena not registered with the driver, no mlock (%s)\n",
                                     strata::core::arena_no_register() ? "in effect" : "STRATA_ARENA_PIN_GIB set: registered as it says");
                }
                if (std::getenv("STRATA_TRACE") != nullptr && strata::core::kfd_quiet::on(strata::core::kfd_quiet::Fix::Load))
                    std::fprintf(stderr, "strata trace: kfd quiet: load order active (check first, settle after the expert cache, first prompt's buffers at init)\n");
                if (strata::core::kfd_quiet::on(strata::core::kfd_quiet::Fix::Exit)) {
                    int cur = 0;
                    if (cudaGetDevice(&cur) != cudaSuccess) { cur = 0; (void) cudaGetLastError(); }
                    hooks.install_kfd_exit(cur);
                    if (std::getenv("STRATA_TRACE") != nullptr)
                        std::fprintf(stderr, "strata trace: kfd quiet: stop on SIGTERM / SIGINT / SIGHUP drains the GPU first (at most 3 s)\n");
                }
            }
#endif
            // and the file cache of the model files is given back while the expert arena is read and after it (page_cache_drop.hpp):
            // the little free memory left beside the arena, the GPU's buffers and that cache is what makes the kernel's proactive compaction run
            if (strata::core::igpu_cache_drop_default(ad.gcnArchName, all_igpu, win_host))
                strata::core::arena_cache_drop_flag().store(true);
            // gfx1151 on Windows (#1630 capped a bare `--prefill auto` at 6144 for a 7900 XTX's commit charge): the Strix Halo has its
            // 8192 chunk back.  IQ3_S, 8K prompt: 691 -> 787 tok/s (one chunk streams 1,785 experts instead of 2,782), 64K 713 -> 748;
            // 4K is one chunk already.  STRATA_GFX1151_CHUNK=0 (or STRATA_GFX1151_DEFAULTS=0) keeps 6144.
            if (win_host && all_igpu && std::strncmp(ad.gcnArchName, "gfx1151", 7) == 0) {   // #1630 was a discrete RX 7900 XTX: no warning about a named chunk here
                const char* c1w = std::getenv("STRATA_GFX1151_CHUNK");
                const char* d1w = std::getenv("STRATA_GFX1151_DEFAULTS");
                if (!(c1w != nullptr && c1w[0] == '0') && !(d1w != nullptr && d1w[0] == '0')) o.prefill_cap_warn_skip = true;
            }
            if ((win_host || strata::core::halo_q4_active()) && all_igpu && o.prefill_auto_bare && o.prefill_auto_cap > 0 && std::strncmp(ad.gcnArchName, "gfx1151", 7) == 0) {
                const char* c1 = std::getenv("STRATA_GFX1151_CHUNK");
                const char* d1 = std::getenv("STRATA_GFX1151_DEFAULTS");
                if (!(c1 != nullptr && c1[0] == '0') && !(d1 != nullptr && d1[0] == '0')) {
                    o.prefill_auto_cap = 0;
                    // 0.2.8: 16,384 rather than 8,192.  The prompt reads every expert once per chunk, so a bigger chunk
                    // reads them fewer times: measured on strix (engine 0.1.52, own prompt buffers, IQ3_S) 32K 1,260.0 ->
                    // 1,307.9 tok/s and 64K 1,191.0 -> 1,238.2 (+3.8% / +4.0%); at 4K and 8K the chunk is the prompt, so
                    // nothing changes there.  The buffers' reserve grows to ~10.9 GiB and the cache keeps all 24,576 slots
                    // (the box reports 84.7 GiB free at a 64K context).  STRATA_GFX1151_CHUNK=0 keeps 6,144.
                    o.prefill_chunk = std::max<int64_t>(o.prefill_chunk, 16384);
                }
            }
            // 0.2.8: the Strix Halo prompt path keeps its own buffers instead of lending cache slots.  A lent slot's expert
            // is re-read from the host arena during every chunk, and on this box that copy runs at ~0.5 GB/s (the arena is
            // unregistered in UMA mode): measured on strix, engine 0.1.52, IQ3_S, 2026-10-27 - 823 slots = 2.75 s of a
            // 3.3 s 4K prompt, 1,408 slots = 5.5 s of a 6.1 s 8K prompt.  Without lending every expert stays in the cache
            // (24,576 slots) and the prompt reads VRAM only; the buffers' VRAM is reserved up front instead (the cache
            // still fits: 46.84 GiB of experts against a 63.6 GB carve-out).  STRATA_PREFILL_BORROW=1 keeps 0.2.7's
            // lending, STRATA_GFX1151_DEFAULTS=0 turns the whole gfx1151 block off.
            if ((win_host || strata::core::halo_q4_active()) && all_igpu && std::strncmp(ad.gcnArchName, "gfx1151", 7) == 0) {
                const char* pb = std::getenv("STRATA_PREFILL_BORROW");
                const char* pd = std::getenv("STRATA_GFX1151_DEFAULTS");
                if (!(pb != nullptr && pb[0] == '1') && !(pd != nullptr && pd[0] == '0')) {
                    o.no_prefill_borrow = true;
                    o.prefill_own_keep_chunk = true;
                }
            }
        } else (void) cudaGetLastError();
    }
#endif
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(_WIN32)
    // Linux CUDA, 2 or more batch slots: the exact parallel-request stack is the engine's own default (QUAL-PAR bit-exact; it was the launcher's
    // PARALLEL_STACK_ENV).  Each switch keeps =0 as its off switch and a value the user set is kept.  Before any engine code reads them.
    strata::core::apply_parallel_defaults_cuda(true, o.batch);
    strata::core::apply_gdn_defaults_cuda(true);   // STRATA_GDN_TC=1, STRATA_GDN_CONVL2=2 (owner yes 2026-11-07; was the launcher's GDN_STACK_CUDA)
#endif
    if (!o.prefill_cap_warn.empty() && !o.prefill_cap_warn_skip)
        std::fprintf(stderr, "strata: WARNING --prefill %s: prompt chunks of 8192 tokens or more crashed the engine "
                             "on Windows HIP (RX 7900 XTX: the commit charge jumped ~70 GB, exit code 0xC0000409, "
                             "#1630); 7500 and below were stable. Kept as asked; a bare --prefill auto stops at %lld\n",
                     o.prefill_cap_warn.c_str(), (long long) strata::platform::host_limits::kWinHipAutoChunkCap);
    strata::spec::SuffixDrafter::set_v2_default(false);   // REVIEW-NV M3: the released suffix index unless the main card takes the #8211 defaults (below)
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)
    // the start-up line about K-quant experts: the default is set here (before any engine code reads its switches), the line is printed once the expert layout is
    // loaded and only when the loaded set has K-quant experts (strata::core::nv_kq_line_wanted), so a model without them says nothing untrue
    bool kq_line_pending = false, kq_line_fused = false;
    {   // CUDA sm_86 / sm_60: the switches that are exact AND faster there are on by default (strata/core/nv_defaults.hpp), when every
        // visible card has that one compute capability; before any engine code reads its switches, the user's own settings are kept
        int nd = 0;
        if (cudaGetDeviceCount(&nd) == cudaSuccess && nd > 0) {
            int m0 = 0, n0 = 0;
            bool same = cudaDeviceGetAttribute(&m0, cudaDevAttrComputeCapabilityMajor, 0) == cudaSuccess &&
                        cudaDeviceGetAttribute(&n0, cudaDevAttrComputeCapabilityMinor, 0) == cudaSuccess;
            for (int d = 1; same && d < nd; ++d) {
                int m = 0, n = 0;
                same = cudaDeviceGetAttribute(&m, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                       cudaDeviceGetAttribute(&n, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess && m == m0 && n == n0;
            }
            if (same) {
                // STRATA_ADAPT_FETCH=2 for a card of 16 GiB or less: only a one-card run uses the switch (it is read once per process), so the engine's main card
                // (STRATA_PRIMARY_DEVICE, as read below) decides; a card's memory is read without making a context on it
                uint64_t main_vram = 0;
                {
                    const char* pv = std::getenv("STRATA_PRIMARY_DEVICE");
                    const int pd = pv != nullptr ? std::atoi(pv) : 0;
                    cudaDeviceProp mp{};
                    if (cudaGetDeviceProperties(&mp, pd > 0 && pd < nd ? pd : 0) == cudaSuccess) {
                        main_vram = (uint64_t) mp.totalGlobalMem;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
                        // REVIEW-NV M4: #8211's sm_120 additions of the table only where strata/core/nv8211.hpp says (opt-in)
                        strata::core::nv8211_main_card_flag() =
                            strata::nv8211_card(false, mp.major, mp.minor, mp.name, mp.multiProcessorCount, (double) mp.totalGlobalMem, mp.integrated != 0) ? 1 : 0;
#endif
                    } else {
                        (void) cudaGetLastError();
                        strata::core::nv8211_main_card_flag() = 0;
                    }
                }
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && defined(CUDART_VERSION)
                strata::core::apply_nv_defaults(m0, n0, main_vram, CUDART_VERSION);
#else
                strata::core::apply_nv_defaults(m0, n0, main_vram, 0);
#endif
                strata::core::apply_spec_adapt_default(m0, n0);
            } else if (nd > 1) {
                // #6423: mixed-arch multi-GPU split (e.g. RTX 5090 sm_120 + RTX 3090 sm_86): apply_nv_defaults was
                // skipped above (`!same`), and direct strata::sm120_default() gates must also stay off unless the user
                // explicitly set STRATA_SM120_PERF.
                bool has_sm120 = false;
                for (int d = 0; d < nd; ++d) {
                    int m = 0, n = 0;
                    if (cudaDeviceGetAttribute(&m, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                        cudaDeviceGetAttribute(&n, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess && m == 12 && n == 0) {
                        has_sm120 = true;
                        break;
                    }
                }
                if (has_sm120 && std::getenv("STRATA_SM120_PERF") == nullptr) {
#if defined(_WIN32)
                    _putenv_s("STRATA_SM120_PERF", "0");
#else
                    setenv("STRATA_SM120_PERF", "0", 0);
#endif
                    std::fprintf(stderr, "strata: mixed-arch multi-GPU with sm_120: STRATA_SM120_PERF=0 (set STRATA_SM120_PERF=1 to override)\n");
                }
            }
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
            // REVIEW-NV M4: ask the #8211 card table (strata/core/nv8211.hpp) for every card now, after the off switches above are set, so no kernel path
            // reads the device properties for the first time inside a graph capture
            for (int d = 0; d < nd; ++d) (void) strata::nv8211_device(d);
            {
                const char* pv = std::getenv("STRATA_PRIMARY_DEVICE");
                const int pd = pv != nullptr ? std::atoi(pv) : 0;
                g_nv8211_main = strata::nv8211_device(pd > 0 && pd < nd ? pd : 0);
                strata::spec::SuffixDrafter::set_v2_default(g_nv8211_main);
            }
#endif
            {   // round 0212: the K-quant MMQ prompt kernels, on by default for compute capability 8.0+ (STRATA_MMQ_KQ=0 or STRATA_NV_KQ_DEFAULT=0 turns them off); the lowest compute capability decides
                int lo_m = m0, lo_n = n0;
                for (int d = 1; d < nd; ++d) {
                    int m = 0, n = 0;
                    if (cudaDeviceGetAttribute(&m, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                        cudaDeviceGetAttribute(&n, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess && (m < lo_m || (m == lo_m && n < lo_n))) { lo_m = m; lo_n = n; }
                }
                // does Strata's own fused kernel read the K-quant experts on a visible card (the line says so then; strata::core::nv_kq_fused_here)
                bool kq_fused_here = false;
                for (int d = 0; d < nd; ++d) {
                    int m = 0, n = 0, sms = 0;
                    if (cudaDeviceGetAttribute(&m, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess && cudaDeviceGetAttribute(&n, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
                        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, d) == cudaSuccess && strata::core::nv_kq_fused_here(m, n, sms))
                        kq_fused_here = true;
                }
                kq_line_pending = !strata::core::apply_nv_kq_default(lo_m, lo_n, kq_fused_here, false).empty();
                kq_line_fused = kq_fused_here;
            }
        }
        (void) cudaGetLastError();
    }
#endif
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)
    if (o.prefill_auto_bare && o.prefill_auto_cap == 0) {
        // NVIDIA, compute capability 8.0 and up, and 7.0 (Volta, lane 10, one V100: 20K +134%, 32K +111%, see nv_chunk.hpp); Turing and Pascal keep 8192
        // (round 0212, owner 11-03 "after the full test suite passes on it"): a bare `--prefill auto` may reach
        // 32768 instead of 8192, by the gfx12 rule below.  The fit scan still picks a smaller chunk when the expert cache cannot lend the buffers, and
        // the RAM guard further down steps 32768 -> 16384 -> 8192 when the RAM available does not cover the extra loan.  An explicit --prefill N,
        // auto:N or STRATA_PREFILL_AUTO_MAX is never touched (prefill_auto_bare is false then).  STRATA_NV_CHUNK=0 or STRATA_DEFAULTS=026 keeps 8192,
        // STRATA_NV_CHUNK=16 keeps 16384.  A layer split takes 8192 back (like gfx12; STRATA_SPLIT_CHUNK16K=1 keeps the raised ceiling).
        // A6000 UD-Q4_K_XL (13.1K of 24.6K experts in VRAM): 20K +43.4%, 32K +22.5%, 64K +21.3%, 8K 0.0%; cards that hold every expert: flat.
        const char* nv_chunk_env = std::getenv("STRATA_NV_CHUNK");
        int nd = 0, lo_major = 99, lo_minor = 99;   // the lowest compute capability of the visible cards
        uint64_t min_vram_b = 0;
        if (cudaGetDeviceCount(&nd) == cudaSuccess && nd > 0) {
            for (int d = 0; d < nd; ++d) {
                int m = 0, n = 0;
                if (cudaDeviceGetAttribute(&m, cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess ||
                    cudaDeviceGetAttribute(&n, cudaDevAttrComputeCapabilityMinor, d) != cudaSuccess) { lo_major = 0; break; }
                const int cc = strata::cc_of(m, n);
                const int mj = cc / 10, mn = cc % 10;
                if (mj < lo_major || (mj == lo_major && mn < lo_minor)) { lo_major = mj; lo_minor = mn; }
                cudaDeviceProp vp{};
                if (cudaGetDeviceProperties(&vp, d) == cudaSuccess && vp.totalGlobalMem > 0)
                    min_vram_b = min_vram_b == 0 ? (uint64_t) vp.totalGlobalMem
                                                 : std::min<uint64_t>(min_vram_b, (uint64_t) vp.totalGlobalMem);
            }
            const int64_t top = strata::core::nv_chunk_ceiling_for_vram(nv_chunk_env, strata::qwen_defaults_026(), min_vram_b);
            if (top > 0 && strata::core::nv_chunk_card_ok(lo_major, lo_minor)) {
                o.prefill_auto_max = top;
                o.prefill_chunk = top;
                o.prefill_gfx12_16k = true;
                o.prefill_raise_who = "NVIDIA";
                std::fprintf(stderr, "strata generate: NVIDIA: --prefill auto may take chunks up to %lld (STRATA_NV_CHUNK=0 keeps 8192, =16 keeps 16384)\n", (long long) top);
            } else if (nv_chunk_env == nullptr && !strata::qwen_defaults_026() &&
                       min_vram_b > 0 && min_vram_b <= (16ull << 30) + (512ull << 20) &&
                       strata::core::nv_chunk_card_ok(lo_major, lo_minor)) {
                std::fprintf(stderr, "strata generate: NVIDIA (%.1f GiB): --prefill auto stays at 8192 so prompt loans do not "
                                     "cannibalize hot expert slots (#5199; STRATA_NV_CHUNK=16 or 1 raises it)\n",
                             (double) min_vram_b / 1073741824.0);
            }
        }
        (void) cudaGetLastError();
    }
#endif
#if defined(STRATA_USE_HIP) && !defined(_WIN32)
    if (o.prefill_auto_bare && o.prefill_auto_cap == 0) {
        // gfx1200 / gfx1201 (RDNA4, Linux): a bare `--prefill auto` may reach 16384 instead of 8192 (R9700, IQ3_S / Q2_0, 16K / 32K /
        // 64K prompts: +0.5 .. +5.8%, residuals identical to 8192).  The fit scan still picks a smaller chunk when the expert cache cannot lend
        // the buffers.  An explicit --prefill N, auto:N or STRATA_PREFILL_AUTO_MAX is never touched (prefill_auto_bare is false then).
        // STRATA_GFX12_DEFAULTS=0 or STRATA_GFX12_CHUNK=0 keeps 8192.
        // 0.2.10.1 (owner 11-03, "do all 5"): the ceiling is 32768, not 16384.  A 16384 chunk leaves a 20K prompt as 16384 + a 3.6K tail, and every
        // chunk of 1,024 tokens or more streams all the experts the card does not hold.  R9700 (p620, IQ3_S, 3 rounds interleaved): 20K +12.1%, 32K +1.3%,
        // 64K +2.6%, 8K +0.9%; UD-Q4_K_XL 20K +26%; first-token KL against 16384 at most 5e-5 (3 of 6 prompts bitwise).  The loan is only taken for
        // what a prompt needs, and the RAM guard below steps 32768 -> 16384 -> 8192.  STRATA_GFX12_CHUNK=16 keeps 16384.
        const char* c0 = std::getenv("STRATA_GFX12_CHUNK");
        const char* d0 = std::getenv("STRATA_GFX12_DEFAULTS");
        const char* c11 = std::getenv("STRATA_GFX11_CHUNK");
        cudaDeviceProp cp{};
        if (cudaGetDeviceProperties(&cp, 0) == cudaSuccess) {
            if (strata::core::gfx12_chunk_ceiling(c0) > 0 && !(d0 != nullptr && d0[0] == '0') &&
                strata::kernels::gfx_arch_is_gfx12(cp.gcnArchName)) {
                const int64_t top = strata::core::gfx12_chunk_ceiling(c0);
                o.prefill_auto_max = top;
                o.prefill_chunk = top;
                o.prefill_gfx12_16k = true;
                o.prefill_raise_who = "gfx12";
                std::fprintf(stderr, "strata generate: gfx12: --prefill auto may take chunks up to %lld (STRATA_GFX12_CHUNK=16 keeps 16384, =0 keeps 8192)\n", (long long) top);
            } else if (!cp.integrated && strata::kernels::gfx_arch_is_discrete_rdna3(cp.gcnArchName) &&
                       !strata::core::gfx11_defaults_disabled(strata::qwen_defaults_026()) &&
                       strata::core::gfx11_chunk_ceiling(c11, strata::qwen_defaults_026()) > 0) {
                const int64_t top = strata::core::gfx11_chunk_ceiling(c11, strata::qwen_defaults_026());
                o.prefill_auto_max = top;
                o.prefill_chunk = top;
                o.prefill_gfx12_16k = true;
                o.prefill_raise_who = "gfx11";
                std::fprintf(stderr, "strata generate: gfx11: --prefill auto may take chunks up to %lld (STRATA_GFX11_CHUNK=16 keeps 16384, =0 keeps 8192)\n", (long long) top);
            }
        }
        (void) cudaGetLastError();
    }
#elif defined(STRATA_USE_HIP) && defined(_WIN32)
    // Windows discrete RDNA3 keeps #1630's 6144 bare-auto cap by default to avoid Windows HIP pagefile commit spikes on tight systems,
    // while allowing explicit STRATA_GFX11_CHUNK=16 or 32 on high-RAM hosts (still guarded by #2090 RAM step-down below).
    if (o.prefill_auto_bare) {
        const char* c11w = std::getenv("STRATA_GFX11_CHUNK");
        cudaDeviceProp cpw{};
        if (c11w != nullptr && c11w[0] != '\0' && c11w[0] != '0' &&
            !strata::core::gfx11_defaults_disabled(strata::qwen_defaults_026()) &&
            cudaGetDeviceProperties(&cpw, 0) == cudaSuccess &&
            !cpw.integrated && strata::kernels::gfx_arch_is_discrete_rdna3(cpw.gcnArchName)) {
            const int64_t top = strata::core::gfx11_chunk_ceiling(c11w, false);
            if (top > 0) {
                o.prefill_auto_cap = 0;
                o.prefill_cap_warn_skip = true;
                o.prefill_auto_max = top;
                o.prefill_chunk = top;
                o.prefill_gfx12_16k = true;
                o.prefill_raise_who = "gfx11";
                std::fprintf(stderr, "strata generate: gfx11 (Windows): STRATA_GFX11_CHUNK raised --prefill auto up to %lld\n", (long long) top);
            }
        }
        (void) cudaGetLastError();
    }
#endif
#if defined(STRATA_HIP_GFX906)
    {   // #1728: the gfx906 build's kernels assume 64-lane waves; on a wave32 card they would fault or give wrong
        // numbers, so say so before the first launch (the ready-made wave32 engine is the one for those cards)
        int n_dev = 0;
        if (cudaGetDeviceCount(&n_dev) == cudaSuccess) {
            for (int d = 0; d < n_dev; ++d) {
                cudaDeviceProp wp{};
                if (cudaGetDeviceProperties(&wp, d) == cudaSuccess && wp.warpSize != 64) {
                    std::fprintf(stderr, "strata generate: this engine was built for gfx906 (wave64, STRATA_HIP_GFX906), but GPU %d "
                                         "(%s) has %d-lane waves: use the ready-made engine for that card, or hide it "
                                         "(HIP_VISIBLE_DEVICES)\n", d, wp.name, wp.warpSize);
                    return 2;
                }
            }
        } else (void) cudaGetLastError();
    }
#endif
    strata::core::set_coupled_draft(o.coupled_draft);
#if defined(__linux__) && !defined(STRATA_GPU_METAL)
    {   // THE CARD'S NUMA NODE (strata/kernels/cpu/card_node.hpp): on a machine with two or more memory nodes the process
        // restricts itself to the CPUs of the card's node, here, before the pool, the host thread and the stagers exist
        // and before the first large allocation, so every thread and the pinned memory they touch first follow.  One node,
        // STRATA_NUMA_CARD=0, or any case decide_card_node leaves as it is: nothing changes.
        namespace kc = strata::kernels::cpu;
        kc::CardNodeInput ci;
        ci.switch_off = kc::card_node_switch_off(std::getenv("STRATA_NUMA_CARD"));
        const std::map<int, std::vector<int>> node_cpus =
            ci.switch_off ? std::map<int, std::vector<int>>{} : kc::card_node_node_cpus("/sys");
        ci.nodes_with_cpus = ci.switch_off ? 1 : (std::max)(1, (int) node_cpus.size());
        std::string cards_text;
        if (!ci.switch_off && ci.nodes_with_cpus >= 2) {
            ci.mask = kc::card_node_describe("/sys", kc::card_node_thread_cpus(), node_cpus);
            std::string status;
            if (kc::card_node_read_file("/proc/self/status", status)) ci.mems_known = kc::card_node_mems_allowed(status, ci.mems_allowed);
            // the cards the run uses: the primary one; with a layer split, helper caches or a peer card, every visible one
            const char* pv = std::getenv("STRATA_PRIMARY_DEVICE");
            const int primary = pv != nullptr && std::atoi(pv) > 0 ? std::atoi(pv) : 0;
            bool several = !o.layer_split.empty() || o.peer_device >= 1;
            for (int r = 0; r < 3; ++r) several = several || o.expert_cache_remote[(size_t) r] > 0 || o.expert_cache_remote_auto[(size_t) r];
            int n_dev = 0;
            if (cudaGetDeviceCount(&n_dev) != cudaSuccess) n_dev = 0;
            (void) cudaGetLastError();
            for (int d = several ? 0 : primary; d < n_dev && (several || d == primary); ++d) {
                cudaDeviceProp p{};
                int node = -1;
                std::string bdf = "?";
                if (cudaGetDeviceProperties(&p, d) == cudaSuccess) {
                    bdf = kc::card_node_bdf((unsigned) p.pciDomainID, (unsigned) p.pciBusID, (unsigned) p.pciDeviceID);
                    node = kc::card_node_pci_node("/sys", bdf);
                } else {
                    (void) cudaGetLastError();
                }
                ci.card_nodes.push_back(node);
                cards_text += (cards_text.empty() ? "" : ", ") + std::string("CUDA") + std::to_string(d) + " " + bdf + " node " + std::to_string(node);
            }
            if (ci.card_nodes.empty() && primary >= n_dev) ci.card_nodes.push_back(-1);   // the primary is not visible: unknown
            if (!ci.card_nodes.empty()) ci.card_node_free_bytes = kc::card_node_free_bytes("/sys", ci.card_nodes.front());
            ci.pinned_need_bytes = kc::card_node_pinned_need(o.max_context);
            // the person placed the threads: their placement stays
            std::string pc = o.pool_cores, ac = o.aux_cpus;
            if (pc.empty())
                if (const char* e = std::getenv("STRATA_POOL_CORES")) pc = e;
            if (ac.empty())
                if (const char* e = std::getenv("STRATA_AUX_CPUS")) ac = e;
            const char* split_env = std::getenv("STRATA_NUMA_SPLIT");
            if (!pc.empty()) ci.user_placed = "--pool-cores is set";
            else if (split_env != nullptr && *split_env != '\0') ci.user_placed = "STRATA_NUMA_SPLIT is set";
            else if (!ac.empty() && ac != "auto" && ac != "off") ci.user_placed = "an --aux-cpus list is set";
            // the pool's worker count without the rule, as ExpertPool picks it (the span plan when the per-node split may run)
            const kc::CpuTopology topo = kc::detect_cpu_topology(true, o.pool_affinity);
            ci.hybrid = topo.is_hybrid;
            ci.cpu_quota = topo.cpu_quota;
            ci.user_workers = o.pool_workers > 0 ? o.pool_workers : 0;
            kc::PoolPlanInput pin = kc::pool_plan_input(topo);
            pin.span_packages = kc::pick_numa_pool(std::getenv("STRATA_NUMA_POOL"), split_env, ci.nodes_with_cpus).choice ==
                                kc::NumaPoolChoice::Auto;
            ci.today_workers = ci.user_workers > 0 ? ci.user_workers
                                                   : (std::min)(kc::plan_pool_workers(pin).workers,
                                                                (std::max)(1, (int) topo.worker_cores.size()));
        }
        const kc::CardNodeDecision cd = kc::decide_card_node(ci);
        int moved = 0, refused = 0;
        if (cd.on) moved = kc::restrict_process_cpus(cd.cpus, refused);
        // the threads that widen their mask later (background copies, checkpoint helpers) widen to the process's CPU set
        // as it is now: the card's node, or the set the process was started with (a taskset is kept); the switch off:
        // every CPU, as before
        if (!ci.switch_off) strata::platform::set_home_cpus(kc::card_node_thread_cpus());
        if (std::getenv("STRATA_TRACE") != nullptr) {
            std::string cpus;
            for (size_t i = 0; i < cd.cpus.size(); ++i) cpus += (i ? "," : "") + std::to_string(cd.cpus[i]);
            std::fprintf(stderr, "strata trace: card node: %d nodes with CPUs; cards: %s; card node free %lld MiB, pinned need %llu MiB; "
                                 "pool workers now %d, on the card's node %d (%d cores); %s%s (%d threads changed, %d refused)\n",
                         ci.nodes_with_cpus, cards_text.empty() ? "not read" : cards_text.c_str(),
                         (long long) (ci.card_node_free_bytes < 0 ? -1 : ci.card_node_free_bytes >> 20),
                         (unsigned long long) (ci.pinned_need_bytes >> 20), ci.today_workers, cd.node_workers, cd.node_cores,
                         cd.on ? "restricted to CPUs " : "left as is: ", cd.on ? cpus.c_str() : cd.why.c_str(), moved, refused);
        }
    }
#endif
    {   // --host-core / STRATA_HOST_CORE, before the pool and the session pin any thread
        std::string hc = o.host_core;
        if (hc.empty())
            if (const char* e = std::getenv("STRATA_HOST_CORE")) hc = e;
        if (hc == "last") strata::kernels::cpu::set_host_core(strata::kernels::cpu::HostCore::Last);
        if (hc == "sibling") strata::kernels::cpu::set_host_core(strata::kernels::cpu::HostCore::Sibling);
    }
    {   // --pool-cores / STRATA_POOL_CORES (experimental, off by default), before the pool is built.  A list that cannot be read is
        // said and left out: the pool keeps its default placement (recommend, never force).
        std::string pc = o.pool_cores;
        if (pc.empty())
            if (const char* e = std::getenv("STRATA_POOL_CORES")) pc = e;
        if (!pc.empty()) {
            std::vector<int> cpus;
            std::string perr;
            if (strata::kernels::cpu::parse_pool_cores(pc, cpus, perr)) strata::kernels::cpu::set_pool_cores(cpus);
            else std::fprintf(stderr, "strata generate: --pool-cores: %s; the pool uses its default placement\n", perr.c_str());
        }
    }
    {   // --aux-cpus / STRATA_AUX_CPUS: read the CPUs this process may use now, before any thread is pinned; the plan
        // follows once the pool exists (it needs the workers' CPUs)
        std::string ac = o.aux_cpus;
        if (ac.empty())
            if (const char* e = std::getenv("STRATA_AUX_CPUS")) ac = e;
        std::string aerr;
        if (!strata::aux_cpus::configure(ac, aerr)) {
            std::fprintf(stderr, "strata generate: STRATA_AUX_CPUS: %s\n", aerr.c_str());
            return 2;
        }
    }
    strata::core::set_peer_portable(o.peer_device >= 1);   // multi-GPU: the Portable flag on mapped host buffers only with a peer device (before any allocation)
    // Tesla P100: the prompt peer computes on MMQ only, so with --peer-device the GP100 FP16-path default stands aside (gp100_prompt_default.hpp)
    strata::prefill::peer_device_requested().store(o.peer_device >= 1);
    {   // the RAM guard (parking, session save/restore): --memory-limit-mib, else STRATA_MEMORY_LIMIT_MIB, else none
        int64_t mib = o.memory_limit_mib;
        if (mib < 0) {
            const char* env = std::getenv("STRATA_MEMORY_LIMIT_MIB");
            if (env != nullptr && env[0] != '\0') {
                const size_t len = std::strlen(env);
                const auto parsed = std::from_chars(env, env + len, mib);
                if (parsed.ec != std::errc{} || parsed.ptr != env + len || mib < 0 || mib > INT64_MAX / (1024 * 1024)) {
                    std::fprintf(stderr, "STRATA_MEMORY_LIMIT_MIB needs a nonnegative integer within range (got \"%s\")\n", env);
                    return 2;
                }
            } else mib = 0;
        }
        strata::core::set_memory_limit_bytes((uint64_t) mib << 20);
        if (o.serve || mib > 0) {
            constexpr double GiB = 1073741824.0;
            const auto mem = strata::core::sample_host_memory();
            if (!mem) {
                std::fprintf(stderr, "strata generate: memory guard: the available RAM cannot be read; parking and session "
                                     "save/restore are refused\n");
            } else {
                std::fprintf(stderr, "strata generate: memory guard: limit %.1f GiB (source: %s), current %.1f GiB, "
                                     "reclaimable cache credited %.1f GiB; available %.1f GiB (MemAvailable %.1f GiB%s), "
                                     "floor %lld MiB\n",
                             (double) mem->limit / GiB, strata::core::memory_source_name(mem->source),
                             (double) mem->current / GiB, (double) mem->credit / GiB, (double) mem->available / GiB,
                             (double) mem->mem_available / GiB,
                             mib > 0 ? (", --memory-limit-mib " + std::to_string((long long) mib)).c_str() : "",
                             (long long) o.conversation_cache_min_free_mib);
            }
        }
    }
    if (o.serve && o.conversation_cache_mib > 0 && (o.prompt_cache == 0 || o.conversation_cache_slots == 0))
        std::fprintf(stderr, "strata serve: warning: conversation caching is disabled by %s\n",
                     o.prompt_cache == 0 ? "--prompt-cache 0" : "--conversation-cache-slots 0");
    // STRATA_PRIMARY_DEVICE: which VISIBLE device the engine's own session runs on.  The Windows HIP runtime
    // enumerates the cards in a fixed order no HIP_VISIBLE_DEVICES list can change (it only filters), so with a
    // slower card first a run could only put the model on it (RX 6600 before RX 6800).  0 (unset) is upstream's
    // behavior; the helper caches and the peer tier follow it, a layer split still assumes device 0 (see below).
    const int primary_device = [] {
        const char* v = std::getenv("STRATA_PRIMARY_DEVICE");
        const int n = v != nullptr ? std::atoi(v) : 0;
        return n > 0 ? n : 0;
    }();
    strata::core::set_primary_device(primary_device);
    if (strata::core::rdna23_enabled()) {
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
        const strata::core::Rdna23Card card = strata::core::rdna23_device_card(primary_device);
        if (card == strata::core::Rdna23Card::None) {
            strata::core::rdna23_cpu_gate().store(false, std::memory_order_release);
        } else {
            auto set_default_env = [](const char* name, const char* val) {
                if (std::getenv(name) != nullptr) return;
#if defined(_WIN32)
                _putenv_s(name, val);
#else
                setenv(name, val, 0);
#endif
            };
            auto set_rdna23_env = [](const char* name, const char* val, bool user_was_set) {
                if (user_was_set) return;
#if defined(_WIN32)
                _putenv_s(name, val);
#else
                setenv(name, val, 1);
#endif
            };
            // Give back model file page cache during/after arena fill (page_cache_drop.hpp; Linux only, honors STRATA_NO_ARENA_CACHE_DROP=1).
            strata::core::arena_cache_drop_flag().store(true, std::memory_order_relaxed);
            // Bitwise-exact decode/prefill/verify defaults for both RX 7900 XT (gfx1100) and RX 6700 XT (gfx1031).
            set_rdna23_env("STRATA_ATTN_LANECELL", "0", rdna23_user_env.attn_lanecell);
            set_rdna23_env("STRATA_VERIFY_DEVICE_PLAN", "0", rdna23_user_env.verify_device_plan);
            set_rdna23_env("STRATA_VERIFY_DEVICE_HITS", "0", rdna23_user_env.verify_device_hits);
            set_rdna23_env("STRATA_B6_MMVQ_ROWS", "1", rdna23_user_env.b6_mmvq_rows);
            set_rdna23_env("STRATA_MTP_HIP_PRIO", "1", rdna23_user_env.mtp_hip_prio);
            set_rdna23_env("STRATA_FUSE_WAIT", "1", rdna23_user_env.fuse_wait);
            set_rdna23_env("STRATA_FUSE_HITS", "1", rdna23_user_env.fuse_hits);
            set_rdna23_env("STRATA_ONE_TOKEN_COMMIT", "1", rdna23_user_env.one_token_commit);
            set_rdna23_env("STRATA_QFUSE_HC", "1", rdna23_user_env.qfuse_hc);
            set_rdna23_env("STRATA_GU_NT512", "1", rdna23_user_env.gu_nt512);
            set_default_env("STRATA_I8_DEFER", "1");
            set_default_env("STRATA_VERIFY_ASYNC_LAUNCH", "1");
            // STRATA_ADAPT_OVERLAP places experts by wall-clock timing (which ones run on the CPU in Q8_K and which on the GPU in Q8_1): not under
            // STRATA_RDNA23_EXACT, whose placement follows the switch-off path's.
            if (!strata::core::rdna23_exact()) {
#if !defined(_WIN32)
                set_default_env("STRATA_ADAPT_OVERLAP", "1");
#endif
                set_default_env("STRATA_ADAPT_OVERLAP_RESIDENT", "1");
            }
            set_default_env("STRATA_PF_SHARE_OWN", "1");
            set_default_env("STRATA_Q80_ROWS1", "1");
            if (card == strata::core::Rdna23Card::Rx6700Xt) {
                const bool gdn_split_unset = std::getenv("STRATA_GDN_SPLIT") == nullptr;
                static const char* const kRx6700XtExact[][2] = {
                    {"STRATA_HC_SPLIT", "1"},
                    {"STRATA_ATTN_MERGE_V2", "1"},
                    {"STRATA_EXPERT_V2", "1"},
                    {"STRATA_LFUSE", "1"},
                    {"STRATA_GDN_SPLIT", "1"},
                    {"STRATA_QFUSE", "1"},
                    {"STRATA_SMALL_UNR", "3"},
                    {"STRATA_GR_Q32_G", "2"},
                    {"STRATA_GR_Q8_PFS", "1"},
                    {"STRATA_GDN_HEAD", "1"},
                    {"STRATA_GDN_PP", "2"},
                    {"STRATA_GDN_CONVL2", "1"},
                    {"STRATA_GDN_NOY", "1"},
                    {"STRATA_CVEC_FUSE", "1"},
                    {"STRATA_PF_PAD", "1"},
                };
                for (const auto& kv : kRx6700XtExact) set_default_env(kv[0], kv[1]);
                if (gdn_split_unset && std::getenv("STRATA_GDN_SPLIT") != nullptr)
                    strata::core::gdn_split_default_flag() = true;
                if (!strata::core::rdna23_exact()) {
                    set_rdna23_env("STRATA_MMQ_TIER_SORT", "1", rdna23_user_env.mmq_tier_sort);
                    set_default_env("STRATA_PLE_BATCH", "1");
                    set_default_env("STRATA_MMVF_ROWS", "1");
                    set_default_env("STRATA_HEAD_MIX_MULTI", "1");
                    set_default_env("STRATA_TSUM", "1");
                    set_rdna23_env("STRATA_HC_UPMIX", "1", rdna23_user_env.hc_upmix);
                    set_rdna23_env("STRATA_RDNA2_SGEMM", "1", rdna23_user_env.rdna2_sgemm);
                    set_rdna23_env("STRATA_GR_RDNA", "1", rdna23_user_env.gr_rdna);
                    set_rdna23_env("STRATA_HC_REQ8", "1", rdna23_user_env.hc_req8);
                }
            } else if (card == strata::core::Rdna23Card::Rx7900Xt) {
                set_rdna23_env("STRATA_HC_UPMIX", "1", rdna23_user_env.hc_upmix);
                if (!strata::core::rdna23_exact()) {
                    set_rdna23_env("STRATA_PF_HCDOWN", "1", rdna23_user_env.pf_hcdown);
                    set_rdna23_env("STRATA_GR_FUSED", "1", rdna23_user_env.gr_fused);
                    set_rdna23_env("STRATA_GDN_CHUNKED", "1", rdna23_user_env.gdn_chunked);
                }
            }
        }
#else
        strata::core::rdna23_warn_non_amd(primary_device);
        strata::core::rdna23_cpu_gate().store(false, std::memory_order_release);
#endif
    }
    // parking with --layer-split saves every stage (SavedConversation::stage_images)
    // Layer split (multi-GPU): the later stages run layers [K_i, K_i+1) on their own GPUs (--split-device, default
    // the next visible ones); "auto" places the K from each GPU's free VRAM once the weights are in (below).  KV
    // streaming and images (the server's GPU encoder) run across a split, also with parking and --batch.  Across
    // GPUs, not yet: control vectors, the helper caches (--expert-cache-remote), and lending cache slots to the
    // prompt path (each stage's prompt path has its own buffers).
    // --pcie-frac given: that one share is every stage's (the stages' own link probes are skipped), so a split over
    // a fast and a slow link cannot set the two apart from the command line (#485)
    if (g_deterministic) {   // --deterministic: every missed expert on the GPU, exactly as an explicit --pcie-frac 1 (so before pcie_given; a --pcie-frac you gave wins and is said)
        if (o.pcie_frac < 0.0) o.pcie_frac = 1.0;
        else if (o.pcie_frac < 1.0) std::fprintf(stderr, "strata: deterministic mode: --pcie-frac %.2f is kept, so a missed expert may still run on the CPU and the answers may not repeat exactly\n", o.pcie_frac);
    }
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if (strata::core::rdna23_active_for(primary_device) && !strata::core::rdna23_exact() &&
        o.pcie_frac < 0.0 && !g_deterministic && std::getenv("STRATA_RDNA23_KEEP_PCIE") == nullptr) {
        o.pcie_frac = 0.0;
    }
#endif
    const bool pcie_given = o.pcie_frac >= 0.0;
    auto& split_at = state.split_at.emplace();
    auto& split_devs = state.split_devs.emplace();
    bool split_auto = false, split_same = false;
    if (!o.layer_split.empty()) {
        int n_dev = 1;
        if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) n_dev = 1;
        cudaGetLastError();
        auto ints = [](const std::string& str, auto& out) -> bool {
            using V = typename std::decay_t<decltype(out)>::value_type;
            size_t a = 0;
            while (a < str.size()) {
                size_t b = str.find(',', a);
                if (b == std::string::npos) b = str.size();
                const std::string t = str.substr(a, b - a);
                if (t.empty() || t.find_first_not_of("0123456789") != std::string::npos) return false;
                out.push_back((V) std::atoll(t.c_str()));
                a = b + 1;
            }
            return !out.empty();
        };
        split_auto = o.layer_split == "auto";
        bool ok = o.serve && (split_auto || ints(o.layer_split, split_at));
        if (ok && !o.split_device.empty()) ok = ints(o.split_device, split_devs);
        else if (ok)
            for (int d = 1; d < n_dev && (split_auto || split_devs.size() < split_at.size()); ++d) split_devs.push_back(d);
        if (ok && !split_auto && split_devs.empty() && split_at.size() == 1) split_devs.push_back(0);   // one GPU
        split_same = ok && split_devs.size() == 1 && split_devs[0] == 0 && !split_auto;
        if (split_same && o.conversation_cache_mib > 0 && o.conversation_cache_slots > 0 && o.prompt_cache > 0) {
            std::fprintf(stderr, "strata serve: conversation parking does not support a layer split on one GPU "
                                 "(--split-device 0); disable parking with --conversation-cache-mib 0\n");
            return 2;
        }
        // THE LAYER SPLIT'S SPILL WALK, STEP 6: FEWER CARDS.  Under `auto`, a later card with too little free memory to hold even a trimmed share (a card another program fills) is left out
        // of the split, said plainly; with none left the start is the single card's, with its own walk and the rest of the experts in RAM.  Only the cards the engine would have picked.
        if (ok && split_auto && !split_devs.empty() && std::getenv("STRATA_SPILL_OFF") == nullptr && spill_discrete_gpu()) {
            std::vector<int> kept;
            for (const int d : split_devs) {
                size_t fb_c = 0, tb_c = 0;
                bool usable = true;
                {
                    const strata::core::OnDevice on_c(d);
                    usable = cudaMemGetInfo(&fb_c, &tb_c) != cudaSuccess || strata::program::split_walk::card_usable((int64_t) (fb_c >> 20));
                    (void) cudaGetLastError();
                }
                if (usable) { kept.push_back(d); continue; }
                std::fprintf(stderr, "strata generate: short of GPU memory: CUDA%d has only %.2f GiB free, too little to hold a share of the model beside its context, a working cache "
                                     "and the prompt buffers (%.1f GiB at least): the layer split runs without it\n",
                             d, (double) fb_c / 1073741824.0, (double) strata::program::split_walk::kMinCardMib / 1024.0);
            }
            if (kept.empty())
                std::fprintf(stderr, "strata generate: short of GPU memory: no other card has room, so the model runs on CUDA0 alone with the experts that do not fit in RAM\n");
            split_devs = kept;
        }
        if (ok && split_auto && split_devs.empty()) {
            std::fprintf(stderr, "strata generate: --layer-split auto: one GPU visible, so no split\n");
            o.layer_split.clear();
            split_auto = false;
        } else if (ok) {
            ok = (split_auto || split_at.size() == split_devs.size()) && split_devs.size() < (size_t) hooks.max_stages;
            for (size_t i = 0; ok && i < split_at.size(); ++i) ok = split_at[i] >= 2 && (i == 0 || split_at[i] > split_at[i - 1]);
            for (size_t i = 0; ok && !split_same && i < split_devs.size(); ++i) {
                ok = split_devs[i] > 0 && split_devs[i] < n_dev;
                for (size_t j = 0; ok && j < i; ++j) ok = split_devs[i] != split_devs[j];
            }
        }
        if (!ok) {
            std::fprintf(stderr, "strata generate: --layer-split K[,K2..]|auto needs --serve, rising K from 2, and one "
                                 "distinct GPU per K in --split-device (1..%d; or 0 with one K: the same GPU). K is the "
                                 "FIRST LAYER of each later GPU, not a count of layers per card: \"24,36,42\" for 4 "
                                 "GPUs, not \"24,12,6,6\" (got \"%s\")\n", n_dev - 1, o.layer_split.c_str());
            return 2;
        }
    }
    bool multi_gpu = !split_devs.empty() && !split_same;   // cleared by --split-skip-if-fits before any stage loads
    // STRATA_PRIMARY_DEVICE: a later stage's list (`--split-device` values must be > 0) still assumes the
    // primary is device 0 - refuse the combination rather than mis-place a stage.  The peer tier takes the
    // primary into account (peer_experts.cpp).
    if (primary_device != 0 && !o.layer_split.empty()) {
        std::fprintf(stderr, "strata generate: STRATA_PRIMARY_DEVICE %d is not supported with a layer split yet\n",
                     primary_device);
        return 2;
    }
    bool split_own_auto = false;   // #340: the split keeps own prompt buffers by its rule (not --no-prefill-borrow)
    if (o.mmap_experts && !o.shared_expert_arena.empty()) {
        std::fprintf(stderr, "strata generate: --shared-expert-arena backs the resident arena and cannot be used with --mmap-experts\n");
        return 2;
    }
    if (o.resident_cpu_experts && (!o.mmap_experts || o.expert_profile.empty())) {
        std::fprintf(stderr, "strata generate: --resident-cpu-experts requires --mmap-experts and a static --expert-profile\n");
        return 2;
    }
    const bool remote_caches = o.expert_cache_remote[0] > 0 || o.expert_cache_remote[1] > 0 ||
                               o.expert_cache_remote[2] > 0;
    // A layer split keeps the resident RAM mode: every stage's GPU cache is left out of the RAM copy, and an adaptive
    // swap copies an evicted expert back from the card that owns its layer (resident_stage_swaps).
    // The helper-GPU caches are allowed beside the resident RAM mode too: their experts are left out of the RAM copy
    // like a stage's (below), the helpers' refills read through the source (the RAM copy when it holds the bytes),
    // and the two adaptive tiers already keep each other's experts out (helper_holds in the primary's candidates,
    // RemoteExpertOpt::adapt's resident table).  Measured on RX 6800 + RX 6600, Windows (docs/SECOND_GPU.md).
    // the helper-GPU expert caches (--expert-cache-remote, docs/SECOND_GPU.md): CUDA1..3 on one GPU; with a layer
    // split, the visible GPUs no stage runs on, in order
    auto& remote_dev = state.remote_dev;
    if (primary_device != 0) {
        // STRATA_PRIMARY_DEVICE: the helpers are the visible devices except the primary, in order
        int n_vis = 1;
        if (cudaGetDeviceCount(&n_vis) != cudaSuccess || n_vis < 1) n_vis = 1;
        cudaGetLastError();
        int k = 0;
        for (int d = 0; d < n_vis && k < 3; ++d)
            if (d != primary_device) remote_dev[k++] = d;
        for (; k < 3; ++k) remote_dev[k] = -1;
    }
    if (multi_gpu) {
        if (o.expert_profile.empty()) {
            std::fprintf(stderr, "strata generate: a layer split across GPUs needs --expert-profile\n");
            return 2;
        }
        // A STAGE'S PROMPT PATH BORROWS FROM THAT STAGE'S OWN EXPERT CACHE.  This used to set
        // `no_prefill_borrow = true` - "each stage's prompt path has its own buffers" - which is true, but it is
        // a reason to give each stage its own LOAN, not a reason to make every stage withhold a chunk-sized
        // reserve from its cache for the whole session.  Forced on, it also collapsed `--prefill auto` to 2048
        // (below) and skipped the lend arm, so a stage paid for its prompt buffers twice over: once in VRAM it
        // never got back, once in the smaller chunk.  At `--prefill 5524` that reserve is 3.8 GiB per stage,
        // more than either 8 GB card had - which is how adding two GPUs to the two 12 GB ones lost 260K.
        // The loan is the tail of the stage's own cache (see `PfPart` in the serve block); outside the prompt
        // that tail is expert cache, so a large chunk costs a stage nothing permanent.
        // #340 - BUT A LOAN IS NOT FREE PER REQUEST: every stage streams the lent experts during the prompt and
        // copies them back after it, so on cards that hold (nearly) every expert of their layers a 2K prompt read
        // 37% slower than 0.1.29's own buffers (2x RX 9070 XT / R9700: 1570 -> 990 tok/s; 2x A5000 in #340: -35%).
        // So a split keeps 0.1.29's own buffers (2048-token chunks, priced into the split search) when they are a
        // small part of every card - at most 12% of its VRAM (16 GB and larger cards) - and borrows on smaller cards,
        // where the reserve would cost the cache (and the context) the paragraph above is about.  Measured with own
        // buffers on the 9070 XT + R9700: 2K 1588 tok/s, 16K 2006 (0.1.29 1568 / 1935, 0.1.31 993 / 1852).
        // OPT-IN (the owner's choice for 0.1.32): own buffers change which experts a full card keeps resident, so the
        // split's output differs from 0.1.31's; the default borrows as 0.1.31 did - with the concurrent refill and the
        // 96-blob split ring that alone gave 2K +27%, 16K +5% over 0.1.31, decode unchanged, output identical.
        // STRATA_SPLIT_OWN=auto: the 12% rule above; 1: own buffers on any cards; unset/0: borrow.
        // --split-skip-if-fits keeps the loans (it can fall back to one GPU, which must stay as it is).
        const char* own_env = std::getenv("STRATA_SPLIT_OWN");
        if (!o.no_prefill_borrow && !o.split_skip_if_fits && own_env != nullptr && own_env[0] != '0') {
            const char* v = std::string(own_env) == "auto" ? nullptr : own_env;
            bool own = v ? v[0] == '1' : true;
            // the buffers of a 2048-token chunk (or the --prefill one) + a 96-blob ring (as split_pf_mib prices them)
            const int64_t own_chunk = o.prefill_auto || o.prefill_chunk <= 0 ? 2048 : o.prefill_chunk;
            const int64_t reserve_mib = 160 + (own_chunk * 680) / 1024 + 96 * 4;
            std::string why;
            if (!v) {
                std::vector<int> devs = {0};
                for (const int d : split_devs) devs.push_back(d);
                for (const int d : devs) {
                    cudaDeviceProp prop{};
                    if (cudaGetDeviceProperties(&prop, d) != cudaSuccess) { cudaGetLastError(); own = false; break; }
                    const int64_t total_mib = (int64_t) (prop.totalGlobalMem >> 20);
                    if (reserve_mib * 100 > 12 * total_mib) {
                        own = false;
                        why = "CUDA" + std::to_string(d) + " has " + std::to_string(total_mib) + " MiB";
                        break;
                    }
                }
            }
            if (own) {
                o.no_prefill_borrow = true;
                split_own_auto = true;
                std::fprintf(stderr, "strata generate: layer split: every stage keeps its own prompt buffers (~%lld MiB "
                                     "each, %lld-token chunks)%s\n", (long long) reserve_mib, (long long) own_chunk,
                             v ? " (STRATA_SPLIT_OWN=1)" : "");
            } else if (!why.empty()) {
                std::fprintf(stderr, "strata generate: layer split: the prompt paths borrow from the caches (%s)\n",
                             why.c_str());
            }
        }
        int n_vis = 1;
        if (cudaGetDeviceCount(&n_vis) != cudaSuccess || n_vis < 1) n_vis = 1;
        cudaGetLastError();
        int next_free = 1;
        for (int r = 0; r < 3; ++r) {
            if (o.expert_cache_remote[(size_t) r] <= 0) continue;
            while (next_free < n_vis &&
                   std::find(split_devs.begin(), split_devs.end(), next_free) != split_devs.end()) ++next_free;
            if (next_free >= n_vis) {
                std::fprintf(stderr, "strata generate: --expert-cache-remote with a layer split needs a GPU that runs no "
                                     "stage (%d visible, %zu used by the split)\n", n_vis, split_devs.size() + 1);
                return 2;
            }
            remote_dev[r] = next_free++;
        }
        std::string devs;
        for (const int d : split_devs) devs += (devs.empty() ? "" : ",") + std::to_string(d);
        std::fprintf(stderr, "strata generate: layer split across %zu GPUs: CUDA0, then CUDA%s (split %s)\n",
                     split_devs.size() + 1, devs.c_str(), o.layer_split.c_str());
    }
#if defined(STRATA_USE_HIP)
    {
        // every GPU this run uses must be an architecture the binary has code for (a gfx1100 build on a gfx1201
        // card would otherwise fail later with "invalid device function")
        std::vector<int> used{primary_device};   // STRATA_PRIMARY_DEVICE: the primary is not always 0
        if (multi_gpu) used.insert(used.end(), split_devs.begin(), split_devs.end());
        for (int r = 0; r < 3; ++r)
            if (o.expert_cache_remote[(size_t) r] > 0) used.push_back(remote_dev[r]);
        for (const int d : used) {
            if (const std::string why = strata::core::gpu_arch_problem(d); !why.empty()) {
                std::fprintf(stderr, "strata generate: %s\n", why.c_str());
                return 1;
            }
        }
    }
#endif
    if (o.prefill_auto && (o.no_prefill_borrow || o.expert_profile.empty())) {
        o.prefill_auto = false;       // nothing to lend from: the buffers are reserved for the session, so keep them small
        // 0.2.8 Strix Halo: the gfx1151 rule above chose a chunk that fits this box; the "keep them small" 2048 would throw
        // the whole 8K prompt back into 4 chunks (measured: 2048 against 8192 costs ~26% of an 8K prompt on this box).
        o.prefill_chunk = o.prefill_own_keep_chunk ? o.prefill_chunk : 2048;
    }
    if (!have_tokens && o.serve) {   // plan v0.3 P8: requests bring their own tokens
        o.tokens = {248045};
        o.max_new = 1;
        have_tokens = true;
        o.stop_eos = true;
    }
    if (!have_tokens) {
        std::fprintf(stderr, "strata generate: --tokens is required (this build has no tokenizer; see the "
                             "header of src/program/generate.cpp)\n");
        usage();
        return 2;
    }

    if ((o.ple_io != "direct" && o.ple_io != "mmap" && o.ple_io != "ram") || o.ple_row_cache < 0 || o.ple_inflight < 1 ||
        o.ple_inflight > 1024 || !(o.ple_delay_us >= 0)) {
        std::fprintf(stderr, "strata generate: invalid --ple-io/--ple-row-cache/--ple-inflight/--ple-delay-us\n");
        return 2;
    }
    if (o.kv == "q4") o.kv = "q4_0";
#if defined(STRATA_KV_FP8)
    // --kv fp8 (lane Q4-KV, kv_fp8.hpp): the INT8 pools' layout with E4M3 bytes; the same process-wide switch every kernel reads
    if (o.kv != "fp16" && o.kv != "int8" && o.kv != "q4_0" && o.kv != "k8v4" && o.kv != "fp8") {
        std::fprintf(stderr, "strata generate: --kv must be fp16, int8, fp8, q4_0 or k8v4\n");
        return 2;
    }
    strata::kernels::kv_set_fp8(o.kv == "fp8");
    strata::core::qsa_set_kv_int8(o.kv == "int8" || o.kv == "fp8");
#else
    if (o.kv != "fp16" && o.kv != "int8" && o.kv != "q4_0" && o.kv != "k8v4") {
        std::fprintf(stderr, "strata generate: --kv must be fp16, int8, q4_0 or k8v4\n");
        return 2;
    }
    strata::core::qsa_set_kv_int8(o.kv == "int8");
#endif
    strata::core::qsa_set_kv_q4(o.kv == "q4_0");   // PR #21: 4-bit codes after a Hadamard rotation (kv_q4.hpp)
    // STRATA_KV_ROT=1: INT8 K/V through the Hadamard rotation --kv q4_0 already uses. Opt-in: first-token KL to
    // fp16 K/V improved on an NVFP4 pack (0.0066 -> 0.0051) but not on IQ2_XS (0.0022 -> 0.0054)
    const char* kv_rot = std::getenv("STRATA_KV_ROT");
    strata::core::qsa_set_kv_int8_rotate(kv_rot != nullptr && kv_rot[0] == '1');
    if (kv_rot != nullptr && kv_rot[0] == '1' && o.kv == "int8")
        std::fprintf(stderr, "strata generate: STRATA_KV_ROT=1: INT8 K/V through the Hadamard rotation (opt-in)\n");
    strata::core::qsa_set_kv_hybrid(o.kv == "k8v4");   // K8V4: INT8 K + rotated Q4_0 V, 816 B/cell
    if (o.kv_resident < 0) {
        std::fprintf(stderr, "strata generate: --kv-resident must be >= 0\n");
        return 2;
    }
    strata::core::qsa_set_kv_resident(o.kv_resident);
    // Prompt lookup (the suffix drafter, on by default): the MTP keeps its --spec windows and a lookup window may be
    // up to 2 tokens longer; the draft policy (strata/spec/draft_policy.hpp) takes one only where it pays. Code
    // edits +6-11%, ordinary text unchanged (bench/results/2026-09-27-spec). --suffix-draft 0 turns it off.
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if (strata::core::rdna23_active_for(primary_device) && !o.mtp.empty()) {
        if (const char* sp = std::getenv("STRATA_RDNA23_SPEC"); sp != nullptr && sp[0] != '\0') {
            const int sv = std::atoi(sp);
            const int cap8 = std::min<int>((int) strata::kernels::kVerifyNarrowT, (int) strata::kernels::kVerifyMaxT);
            if (sv >= 2) {
                o.spec = std::min<int>(sv, cap8);
                o.spec_min_p = std::min<double>(o.spec_min_p, 0.20);
            }
        }
    }
#endif
    if (o.suffix_draft > 0 && o.spec >= 2 && o.mtp_max_t == 0) {
        o.mtp_max_t = o.spec;
        o.spec = std::min(o.spec + 2, 8);   // kVerifyMaxT
    }
    // --lookup-max-t N: lookup windows up to N tokens, the MTP's stay at --spec.  Not given: 12 where the pr-nv2 runs measured it (serve, one GPU, the 8-row
    // build: rewrites and agent edit turns +11..14%, prose and code within noise); --lookup-max-t 0 or STRATA_LOOKUP_MAX_T=0 turns it off.  The wide
    // builds (HIP, 16 rows), a layer split, --batch, DFlash2 and --lookup-chain keep the old windows.
    if (o.lookup_max_t < 0) {
        const char* lme = std::getenv("STRATA_LOOKUP_MAX_T");
        const bool env_off = lme != nullptr && lme[0] == '0';
        const bool narrow = strata::kernels::kVerifyMaxT == strata::kernels::kVerifyNarrowT;
        strata::core::LookupDefaultIn ld;
        ld.env_off = env_off, ld.narrow_window = narrow, ld.serve = o.serve, ld.multi_gpu = multi_gpu;
        ld.layer_split = !o.layer_split.empty(), ld.batch = o.batch > 1, ld.dflash2 = o.draft == "dflash2";
        ld.lookup_chain = o.lookup_chain > 0, ld.suffix_draft = o.suffix_draft > 0, ld.spec_at_least_2 = o.spec >= 2;
#if defined(STRATA_GPU_METAL)
        ld.metal_build = true;   // (Metal's windows hold 8 rows and it has no 12-row window: "metal window: window size out of range")
#endif
        o.lookup_max_t = strata::core::default_lookup_max_t(ld);
    }
    // #6747: STRATA_GDN_SPLIT=1 (the sm_70 table's) holds kVerifyMaxT rows and has no batched commit, so it cannot run a lookup window past
    // kVerifyMaxT: the 12-token default of the 8-row build ended the engine on the first request.  Drop the table's switch, or (a user's own
    // STRATA_GDN_SPLIT=1) clamp the lookup window; never exit.
    if (o.lookup_max_t > (int) strata::kernels::kVerifyMaxT) {
        const char* gs = std::getenv("STRATA_GDN_SPLIT");
        const auto fix = strata::core::gdn_split_window_fix(gs != nullptr && std::atoi(gs) > 0, strata::core::gdn_split_is_default(),
                                                           o.lookup_max_t, (int) strata::kernels::kVerifyMaxT);
        if (fix.drop_default_split) {
#if defined(_WIN32)
            _putenv_s("STRATA_GDN_SPLIT", "");
#else
            unsetenv("STRATA_GDN_SPLIT");
#endif
            strata::core::gdn_split_default_flag() = false;
            std::fprintf(stderr, "strata generate: STRATA_GDN_SPLIT=1 (the sm_70 default) is dropped: a --lookup-max-t %d window is wider than this build's %d rows "
                                 "and needs the batched GDN commit (STRATA_GDN_SPLIT=1 with --lookup-max-t %d, or a -DSTRATA_WINDOW_MAX_T=16 build, keeps the switch)\n",
                         o.lookup_max_t, (int) strata::kernels::kVerifyMaxT, (int) strata::kernels::kVerifyMaxT);
        } else if (fix.lookup_max_t != o.lookup_max_t) {
            std::fprintf(stderr, "strata generate: STRATA_GDN_SPLIT=1 holds %d rows per window: --lookup-max-t %d is clamped to %d (unset STRATA_GDN_SPLIT for the wide window)\n",
                         (int) strata::kernels::kVerifyMaxT, o.lookup_max_t, fix.lookup_max_t);
            o.lookup_max_t = fix.lookup_max_t;
        }
    }
#ifdef STRATA_WITH_LOOP
    // --loop-adapter: the batched GDN commit is off (each extra pass replays its own states), so a window cannot be wider than
    // kVerifyMaxT rows: the 12-token lookup default is clamped instead of ending the engine on the first request.
    if (!o.loop_adapter.empty() && o.lookup_max_t > (int) strata::kernels::kVerifyMaxT) {
        std::fprintf(stderr, "strata generate: --loop-adapter: --lookup-max-t %d is clamped to %d (no batched GDN commit under the loop)\n",
                     o.lookup_max_t, (int) strata::kernels::kVerifyMaxT);
        o.lookup_max_t = (int) strata::kernels::kVerifyMaxT;
    }
#endif
    if (o.lookup_max_t > 0 && o.suffix_draft > 0 && o.spec >= 2) {
        if (o.mtp_max_t == 0) o.mtp_max_t = o.spec;
        o.spec = std::max(o.spec, std::min(o.lookup_max_t, strata::kernels::kVerifyLongT));
    }
    // --lookup-chain (opt-in): the MTP keeps its windows; a lookup chained after its drafts may lengthen one by up to K.
    // Sized from the cap actually in force: the suffix block above may already have raised --spec to --spec+2, so sizing
    // from mtp_max_t left K=1 and K=2 with a window identical to not passing the flag at all.
    if (o.lookup_chain > 0 && o.spec >= 2) {
        if (o.mtp_max_t == 0) o.mtp_max_t = o.spec;
        const int chain_base = o.spec;
        o.spec = std::max(chain_base, std::min(std::max(chain_base, o.mtp_max_t) + o.lookup_chain, 8));  // kVerifyNarrowT
    }
    // A speculative (solo) window holds at most kVerifyNarrowT rows: the hand-offs, the penalty history and the drafters'
    // buffers are sized for that.  Only a plain --batch forms the wider windows of a build with kVerifyMaxT > 8.
    // (--lookup-max-t: a prompt-lookup window may be longer, up to kVerifyLongT; the MTP drafts stay at mtp_max_t)
    const int spec_cap = o.lookup_max_t > 0 && o.suffix_draft > 0 ? (int) strata::kernels::kVerifyLongT
                                                                  : (int) strata::kernels::kVerifyNarrowT;
    if (o.spec > spec_cap) {
        std::fprintf(stderr, "strata generate: --spec %d: a speculative window holds 2..%d tokens\n", o.spec, spec_cap);
        return 1;
    }
    // dflash2-kern: right after the start the resident experts are the profile's, not this text's; a speculative round carries
    // 2-5 tokens, so the adaptive tier (one swap round per adapt_every VERIFY rounds) learned the text 2-5 times slower per
    // token.  For the first STRATA_SPEC_ADAPT_WARM rounds it swaps every STRATA_SPEC_ADAPT_EVERY rounds (set per card by
    // nv_defaults, where measured); later the normal interval.  An explicit --adapt-every is kept as it is.
    if (!o.adapt_every_given && o.spec >= 2 && o.adapt_every > 0) {
        const char* e = std::getenv("STRATA_SPEC_ADAPT_EVERY");
        const char* w = std::getenv("STRATA_SPEC_ADAPT_WARM");
        const int n = e ? std::atoi(e) : 0;
        const long long wr = w ? std::atoll(w) : 0;
        if (n > 0 && n < o.adapt_every && wr > 0) { o.adapt_warm_every = n; o.adapt_warm_rounds = wr; }
    }
    strata::core::layer_set_shared_early(!o.shared_late);
    if (!o.native_preset.empty()) {
        try {
            // every shard of the model (<name>-0000N-of-0000M.gguf beside --native).  A missing shard is an error
            // here: it used to be skipped, leaving a model with some tensors absent and a later error, or none.
            o.native_shards = strata::gguf_split_paths(o.native_preset);
            // a model family Strata recognises but has no engine path for yet (Qwen3.6-35B-A3B) is refused here,
            // with a message that says so, before anything else about the file is judged
            {
                const strata::GgufFile meta(o.native_shards.front());
                const std::string why = strata::model_family_not_supported(strata::model_family(meta));
                if (strata::model_family(meta) != strata::ModelFamily::Unknown && !why.empty()) {
                    std::fprintf(stderr, "strata generate: --native %s: %s\n", o.native_preset.c_str(), why.c_str());
                    return 2;
                }
            }
            // --ple-gguf defaults to the shard that holds the PLE table, found by name: shard 2 of the ISTA files
            // and of Unsloth's UD-Q4_K_XL, shard 1 of Swift's
            {
                const strata::GgufModel model(o.native_shards);
                if (o.ple_gguf.empty() && !o.no_ple) {
                    size_t at = 0;
                    if (model.find("per_layer_token_embd.weight", &at) != nullptr) o.ple_gguf = o.native_shards[at];
                }
                // Guard Blackwell W4A4 against uncalibrated NVFP4 weights lacking `<stem>.input_scale`.
                bool any_nvfp4_exp = false;
                bool missing_input_scale = false;
                for (size_t si = 0; si < model.size(); ++si) {
                    for (const auto& t : model.shard(si).tensors()) {
                        if (t.type == static_cast<uint32_t>(strata::quant::Type::NVFP4) &&
                            strata::quant::nvfp4_layer_eligible(t.name)) {
                            any_nvfp4_exp = true;
                            if (model.find_input_scale_for(t.name) == nullptr) missing_input_scale = true;
                        }
                    }
                }
                if (any_nvfp4_exp) {
                    strata::prefill::fp4_tc::set_model_has_input_scale(!missing_input_scale);
                }
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "strata generate: --native %s: %s\n", o.native_preset.c_str(), e.what());
            return 2;
        }
        if (o.no_ple || o.ple_gguf.empty()) {
            std::fprintf(stderr, "strata generate: --native requires --ple-gguf (the PLE key is native too), and no "
                                 "shard of the model holds per_layer_token_embd.weight\n");
            return 2;
        }
        o.stream_token = true;
        o.gr_native_mmvf = true;
        o.native_bf16 = o.native_bf16_extra = true;
        o.native_ple_key = o.native_moe_combine = o.native_gdn = o.native_router = true;
        o.native_qsa = o.native_qsa_indexer = o.native_rope = o.native_ple_postops = true;
        if (o.native_head_gguf.empty()) o.native_head_gguf = o.native_preset;
        if (o.native_dense_gguf.empty()) {
            // every shard of the model (<name>-0000N-of-0000M.gguf beside --native), then the PLE shard: a split
            // may put any layer in any shard (Swift's GGUFs: layers 13-47 in shard 2, the PLE table in shard 1)
            o.native_dense_gguf = o.native_shards;
            // a PLE-only table holds no projections (strata::kernels::ple_gguf_table_only says which files are one)
            bool ple_only = false;
            try {
                strata::GgufFile pg(o.ple_gguf);
                ple_only = strata::kernels::ple_gguf_table_only(pg);
            } catch (const std::exception&) {}
            // The PLE shard is often kept on another disk, so --ple-gguf can name the same file that the split
            // discovery found beside --native, through a different path (a symlink, a bind mount, a second mount
            // point). Compare file identity, not the path string: admitting one split.no twice makes NativeDense
            // refuse the model with "duplicate split shard number", which names the split metadata instead of the
            // repeated shard.
            auto same_shard = [](const std::string& a, const std::string& b) {
                if (a == b) return true;
                std::error_code ec;
                const bool same = std::filesystem::equivalent(a, b, ec);
                return !ec && same;
            };
            const bool ple_present = std::any_of(o.native_dense_gguf.begin(), o.native_dense_gguf.end(),
                                                 [&](const std::string& s) { return same_shard(s, o.ple_gguf); });
            if (!ple_only && !ple_present)
                o.native_dense_gguf.push_back(o.ple_gguf);
        }
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
        // CUDA, a file that carries the hyper-connection projections as Q8_0 (Unsloth's UD-* files): the Q8_0 read is on by default (owner yes
        // 2026-11-07; was setup's unsloth_default_env, "closer to the file and faster").  The GSQ-RCO packs keep them BF16 and stay as they were.
        // STRATA_HC_Q8=0 turns it off; a value the user set is kept.  Before the first read of the switch (the dense load below).
        strata::core::NativeDense::apply_hc_q8_default(o.native_dense_gguf);
#endif
        // Plan v0.3 (24 Sep): the CPU experts stay on the VNNI kernel.  The llama.cpp-CPU-exact q8_0 contract
        // cost 27.0 vs 17.2 ms/token of pool time and G-C does not need it; `--cpu-oracle-q8-0` still selects it.
    }
    if (o.logits_stride > 1 && (o.max_new != 1 || o.dump_logits.empty())) {
        std::fprintf(stderr, "strata generate: --logits-stride > 1 requires --max-new 1 and --dump-logits\n");
        return 2;
    }
    if (o.no_ple && !o.ple_gguf.empty()) {
        std::fprintf(stderr, "strata generate: --no-ple and --ple-gguf are mutually exclusive\n");
        return 2;
    }
    if (o.native_ple_postops && o.no_ple) {
        std::fprintf(stderr, "strata generate: --native-ple-postops requires PLE enabled\n");
        return 2;
    }
    if (!o.no_ple && o.ple_gguf.empty()) {
        std::fprintf(stderr, "strata generate: --ple-gguf is required; --no-ple explicitly enables a diagnostic ablation\n");
        return 2;
    }
    // P7 audit: positions, cells and pooled-block indices are cast to int32 on the device path.
    if (o.max_context > 2147483647LL - 8) {
        std::fprintf(stderr, "strata generate: --max-context must be below 2^31\n");
        return 2;
    }
    if (o.max_new <= 0 || o.max_context <= 0 || o.max_new > o.max_context ||
        o.tokens.size() > (size_t) (o.max_context - o.max_new)) {
        std::fprintf(stderr, "strata generate: positive --max-new and --max-context must fit the prompt and generation\n");
        return 2;
    }
    // THE ROPE KNOBS (rope_scaling.hpp).  Anything invalid dies here, at second zero, rather than becoming a
    // NaN angle inside one of the twelve QSA layers.  Only the RANGES are checked - the config itself is
    // resolved after the model file has had its say, right before session_init.
    auto& rope_cfg = state.rope_cfg.emplace();   // type filled here; the rest at the resolution below
    {
        using RST = strata::kernels::RopeScalingType;
        // an absent --rope-scaling (the empty default) leaves the type to the model file's rope keys,
        // resolved below; anything present must be one of the three names
        if (o.rope_scaling == "none") rope_cfg.type = RST::None;
        else if (o.rope_scaling == "linear") rope_cfg.type = RST::Linear;
        else if (o.rope_scaling == "yarn") rope_cfg.type = RST::YaRN;
        else if (!o.rope_scaling.empty()) {
            std::fprintf(stderr, "strata generate: --rope-scaling must be none, linear or yarn (got '%s')\n",
                         o.rope_scaling.c_str());
            return 2;
        }
        // every knob FINITE first: `atof("nan")` is NaN, and a NaN passes every range comparison below
        for (const double v : {o.rope_scale, o.rope_freq_base, o.rope_freq_scale, o.yarn_orig_ctx, o.yarn_ext_factor,
                               o.yarn_attn_factor, o.yarn_beta_fast, o.yarn_beta_slow})
            if (!std::isfinite(v)) {
                std::fprintf(stderr, "strata generate: a rope scaling knob is not a finite number (%g)\n", v);
                return 2;
            }
        // 0 is the absent default; an explicit factor must extend, not shrink
        if (o.rope_scale != 0 && o.rope_scale < 1.0) {
            std::fprintf(stderr, "strata generate: --rope-scale %g must be >= 1 (it extends the context, not shrinks it)\n",
                         o.rope_scale);
            return 2;
        }
        if (o.rope_freq_base != 0 && o.rope_freq_base <= 1.0) {
            std::fprintf(stderr, "strata generate: --rope-freq-base must be a base above 1 (0 = the model's)\n");
            return 2;
        }
        if (o.rope_freq_scale < 0 || o.yarn_orig_ctx < 0 || o.yarn_ext_factor < -1.0 || o.yarn_attn_factor <= 0 ||
            o.yarn_beta_fast <= 0 || o.yarn_beta_slow <= 0) {
            std::fprintf(stderr, "strata generate: invalid rope scaling knob (see usage: --yarn-ext-factor <0 = auto, "
                                 "--yarn-orig-ctx 0 = default, the rest positive)\n");
            return 2;
        }
    }
    if (!std::isfinite(o.temperature) || o.temperature < 0 || !std::isfinite(o.top_p) ||
        o.top_p <= 0 || o.top_p > 1 || o.top_k < 0 || o.expert_cache < -1 ||
        o.pool_workers < 0 || std::any_of(o.expert_cache_remote.begin(), o.expert_cache_remote.end(),
                                           [](int slots) { return slots < 0; }) ||
        (o.expert_cache_remote[1] > 0 && o.expert_cache_remote[0] == 0) ||
        (o.expert_cache_remote[2] > 0 && o.expert_cache_remote[1] == 0)) {
        std::fprintf(stderr, "strata generate: invalid sampling or resource parameter\n");
        return 2;
    }
    if (o.expert_cache_remote_placement != "stripe" && o.expert_cache_remote_placement != "layer") {
        std::fprintf(stderr, "strata generate: --expert-cache-remote-placement must be stripe or layer\n");
        return 2;
    }
    if (o.remote_expert_opt && !o.serve) {
        std::fprintf(stderr, "strata generate: --remote-expert-opt requires --serve\n");
        return 2;
    }
    // the peer tier is the second card's only user: a layer split or a remote expert cache would put a second engine
    // part (and a second copy of the same experts) on it
    if (o.peer_device >= 1 && (!o.layer_split.empty() || o.expert_cache_remote[0] > 0)) {
        std::fprintf(stderr, "strata generate: --peer-device cannot be combined with %s\n",
                     !o.layer_split.empty() ? "--layer-split (use one or the other)"
                                            : "--expert-cache-device1..3 (the peer tier already caches experts there)");
        return 2;
    }

    if (o.native_flash_attn_short && o.max_context > 256) {
        std::fprintf(stderr, "strata generate: --native-flash-attn-short requires --max-context <=256\n");
        return 2;
    }
    if (o.native_flash_attn_short && (o.gpu_only_full || o.graph_only || o.gpu_stages)) {
        std::fprintf(stderr, "strata generate: --native-flash-attn-short requires the normal decode loop for status validation\n");
        return 2;
    }
    // The whole-model graph measurements replay every layer through CUDA0's session, which a layer split carves to
    // CUDA0's own range - the answer would read another stage's state.  Refused here rather than at the call, so
    // the reason is visible before 55 GB is loaded.
    if (multi_gpu && (o.gpu_only_full || o.gpu_stages)) {
        std::fprintf(stderr, "strata generate: --gpu-only-full and --gpu-stages replay the whole model through one "
                             "session, which a layer split does not have; run them without --layer-split\n");
        return 2;
    }
    if (!o.native_head_gguf.empty()) {
        try {
            o.native_head_shards = o.native_head_gguf == o.native_preset ? o.native_shards
                                                                         : strata::gguf_split_paths(o.native_head_gguf);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "strata generate: --native-head-gguf %s: %s\n", o.native_head_gguf.c_str(), e.what());
            return 2;
        }
    }
    if (o.native_ple_key && (o.native_dense_gguf.empty() || o.no_ple)) {
        std::fprintf(stderr, "strata generate: --native-ple-key requires PLE and --native-dense-gguf\n");
        return 2;
    }
    if (o.cpu_oracle_q8_0 && (o.expert_cache != 0 || !o.expert_profile.empty())) {
        std::fprintf(stderr, "strata generate: --cpu-oracle-q8-0 cannot be combined with --expert-cache or --expert-profile until the GPU expert contract matches\n");
        return 2;
    }

    // **BEFORE ANYTHING ELSE.**  The CPU expert kernel is AVX-512 (VNNI + VBMI) and its translation unit is
    // compiled `/arch:AVX512`, so on a CPU without those features it does not fail - it executes an illegal
    // instruction at some unpredictable token.  Refusing at second zero is the whole point of P2.S3's check.
    strata::kernels::cpu::expert_set_oracle_q8_0(o.cpu_oracle_q8_0);
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86) || defined(STRATA_GPU_METAL)
    // ... and nothing runs on a CPU without AVX2: every CPU expert kernel is AVX2 at least (the AVX-512 ones are
    // chosen above it), and so is ggml-cpu in the release build, which the native pack's layout load initializes
    // next.  Refused here, by name, rather than an illegal instruction in the first expert.
    // The experimental older-CPU build (STRATA_ISA_FLOOR=avx|none, compiled on that PC; #394 #595 #623) has ggml-cpu
    // for that floor, so a native pack's experts run there on ggml-cpu (every AVX2 kernel is behind cpu_avx2_ok).
    const char* isa_floor = strata::kernels::cpu::isa_floor_build();
#if defined(STRATA_GPU_METAL)  // loop-metal
#if !defined(STRATA_GPU_METAL)
    if (!o.loop_adapter.empty()) { std::fprintf(stderr, "strata generate: --loop-adapter runs on the Metal engine only\n"); return 2; }
#endif
#endif
#if defined(STRATA_GPU_METAL)   // Apple Silicon: every expert is on the GPU; ggml-cpu (NEON) is the only CPU expert code
    strata::metal_engine::set_model_shard(o.native_preset.c_str());   // the decode window reads the model GGUF itself
    // the Metal window stores the QSA K/V as int8 (int8 codes + an fp16 scale per 64 values) and has no other format: say so, and report what runs
    if (o.kv_given && o.kv != "int8")
        std::fprintf(stderr, "strata generate: --kv %s: the Metal engine stores the KV cache as int8 only (10,560 B per Qwen4 token); running int8\n", o.kv.c_str());
    strata::metal_engine::set_batch_slots(o.batch);
#if defined(STRATA_GPU_METAL)  // loop-metal
    if (!o.loop_adapter.empty()) {
        if (o.batch > 0) { std::fprintf(stderr, "strata generate: --loop-adapter does not run --batch slots yet\n"); return 2; }
        // the looped core's extra K/V and GDN slots live only in the window: a parked conversation would come back without them
        if (o.conversation_cache_mib != 0) std::fprintf(stderr, "strata generate: --loop-adapter: conversation cache off\n");
        o.conversation_cache_mib = 0;
        strata::metal_engine::loop_coda_set(o.loop_coda.c_str());
        strata::metal_engine::loop_adapter_set(o.loop_adapter.c_str(), o.loop_passes);
    }
#endif
    o.mmap_experts = true;   // ... experts included: no resident copy of them (the GGUF shards in place)
    if (false) {
#else
    if (!strata::kernels::cpu::cpu_avx2_ok() && isa_floor[0] == '\0') {
#endif
        std::fprintf(stderr, "strata generate: this CPU (%s) does not support AVX2 with FMA and F16C, which this engine's "
                             "CPU expert kernels need; Strata runs on Intel Haswell (2013), AMD Zen (2017) or newer. "
                             "Older CPUs are EXPERIMENTAL and slow: setup compiles an engine for them on this PC "
                             "(STRATA_ISA_FLOOR, see \"Older CPUs\" in docs/INSTALL.md)\n",
                     strata::kernels::cpu::cpu_name().c_str());
        return 2;
    }
    if (isa_floor[0] != '\0') {
        const bool avx_floor = std::strcmp(isa_floor, "avx") == 0;
        if (avx_floor ? !strata::kernels::cpu::cpu_avx1_ok() : !strata::kernels::cpu::cpu_sse42_ok()) {
            std::fprintf(stderr, "strata generate: this engine is the older-CPU build for %s, which this CPU (%s) does "
                                 "not have%s\n", avx_floor ? "AVX" : "SSE4.2 with POPCNT",
                         strata::kernels::cpu::cpu_name().c_str(),
                         avx_floor ? "; compile it with STRATA_ISA_FLOOR=none" : "");
            return 2;
        }
        if (!strata::kernels::cpu::cpu_avx2_ok())
            std::fprintf(stderr, "strata generate: EXPERIMENTAL older-CPU build (ggml-cpu for %s): this CPU has no AVX2, "
                                 "so the CPU's experts run on ggml-cpu's kernels - expect it to be slow\n", isa_floor);
        else
            std::fprintf(stderr, "strata generate: this is the older-CPU build (ggml-cpu for %s); this CPU has AVX2, "
                                 "and the normal build is faster on it\n", isa_floor);
    }

#else
    if (o.cpu_oracle_q8_0) {
        std::fprintf(stderr, "strata generate: --cpu-oracle-q8-0 is the x86 Q8_0 activation contract; this CPU uses the "
                             "scalar quantizer\n");
        return 2;
    }
#endif

    auto& err = state.err.emplace();
    if (!o.native_head_gguf.empty() && !o.stream_token) {
        std::fprintf(stderr, "--native-head-gguf requires --stream-token\n");
        return 2;
    }
    // Plan v0.3 P6: where the experts live.  A native pack (tools/iq_pack.py: the IQ2_XS / IQ3_XXS files) keeps
    // every quantized tensor in its GGUF form, so it needs --native (the dense projections, head and embedding
    // come from the model file) and runs its experts in verify windows only (--spec).
    {
        const strata::core::ModelGeometry& g0 = strata::core::kCompiledGeometry;
        if (!strata::kernels::cpu::expert_layout_load(o.pack, g0.n_layers, g0.n_expert, err)) {
            std::fprintf(stderr, "strata generate: %s\n", err.c_str());
            return 1;
        }
        // Every layer's formats must have GPU expert kernels and a prompt-path dequantizer, checked here, before
        // anything is allocated: an unsupported down type used to exit from inside the first verify window, and
        // an unsupported dequant type left the prompt path's fp16 buffer unwritten.
        const auto& lay = strata::kernels::cpu::expert_layout();
        for (int64_t l = 0; lay.native && l < (int64_t) lay.fmt.size(); ++l) {
            const auto& f = lay.fmt[(size_t) l];
            if (!strata::kernels::native_expert_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff)) {
                std::fprintf(stderr, "strata generate: layer %lld's experts are %s/%s (ggml types %d/%d), which this "
                                     "engine has no GPU kernels for\n", (long long) l,
                             strata::gguf_type_name((uint32_t) f.gu_type), strata::gguf_type_name((uint32_t) f.d_type),
                             f.gu_type, f.d_type);
                return 1;
            }
#if defined(STRATA_PREFILL_MMQ)
            // MODEL-UPDATE Phase 1: the K-quants' prompt kernels (STRATA_MMQ_KQ=1) are a library of their own on CUDA
            // (strata_kq): asking for the formats opens it now, before the expert cache takes the free VRAM
            (void) strata::prefill::mmq::supported(f.gu_type);
            (void) strata::prefill::mmq::supported(f.d_type);
#endif
        }
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)
        if (kq_line_pending && lay.native) {
            std::vector<std::pair<int, int>> kq_types;
            kq_types.reserve(lay.fmt.size());
            for (const auto& f : lay.fmt) kq_types.emplace_back(f.gu_type, f.d_type);
            if (strata::core::nv_kq_line_wanted(kq_types))
                std::fprintf(stderr, "%s\n", strata::core::nv_kq_default_line(kq_line_fused, kMmqBuilt).c_str());
        }
#endif
        // APR (prism.hadamard) packs: every expert path rotates its activations (CPU pool: native_quant_act / _h;
        // GPU verify, remote GPUs, prompt FP16 path: hadamard_rows).  Validated end to end on CUDA (sm_86, sm_89 with
        // a two-GPU layer split and peer decode, sm_120) and on HIP gfx1151 and gfx1201 (R9700: Gyro-S speed gate and
        // forced-token KL against the FP16 path, 11-13).  Other HIP architectures run the same
        // kernels but have not been run end to end with such a pack: said here, not refused (the P2P prompt peer
        // says the same in Prefill::set_peer).  The former opt-in STRATA_APR is no longer read.
        if (strata::kernels::cpu::hadamard_spec().any()) {
            std::fprintf(stderr, "strata generate: APR pack: Hadamard-folded experts (block %d)\n",
                         strata::kernels::cpu::hadamard_spec().block);
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
            int dev = 0;
            cudaDeviceProp p{};
            if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
                std::string arch(p.gcnArchName);
                if (const size_t colon = arch.find(':'); colon != std::string::npos) arch.resize(colon);
                if (arch != "gfx1151" && arch != "gfx1201")
                    std::fprintf(stderr, "strata generate: warning: Hadamard-folded experts are validated end to end "
                                         "on gfx1151 and gfx1201 among AMD GPUs, not yet on %s\n", arch.c_str());
            } else {
                (void) cudaGetLastError();
            }
#endif
        }
    }
    const bool native_pack = strata::kernels::cpu::expert_layout().native;
    // STRATA_MMQ_DIRECT: the room each sized expert slot keeps after its blob (0 unless it is on: the slot costs and
    // the arena are then today's, byte for byte)
    const int64_t slot_guard = native_pack ? (int64_t) strata::prefill::Prefill::slot_guard_bytes() : 0;
    // STRATA_PRIMARY_DEVICE: switch the engine's own thread to the chosen card BEFORE any GPU
    // context or allocation exists below (the helper preflights, the PCIe probe, the weights and the
    // arena all follow it).  Every other device switch in the engine saves and restores the current
    // device, so this single call is where the primary is picked.
    if (primary_device != 0) {
        int n_vis = 0;
        if (cudaGetDeviceCount(&n_vis) != cudaSuccess || primary_device >= n_vis) {
            cudaGetLastError();
            std::fprintf(stderr, "strata generate: STRATA_PRIMARY_DEVICE=%d: no such visible device (%d visible)\n",
                         primary_device, n_vis);
            return 2;
        }
        if (cudaSetDevice(primary_device) != cudaSuccess) {
            std::fprintf(stderr, "strata generate: STRATA_PRIMARY_DEVICE=%d: cudaSetDevice failed: %s\n",
                         primary_device, cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        std::fprintf(stderr, "strata generate: primary device from STRATA_PRIMARY_DEVICE: CUDA%d\n", primary_device);
    }
    // ---- STRATA_EXPERT_NIBBLE=1 keeps the gate/up experts of IQ2_S / IQ3_XXS / IQ3_S layers as 4-bit codes in their VRAM
    // slots (strata/core/expert_nibble.hpp).  Unset or 0: nothing here runs, no table is set, and every slot size below is
    // the GGUF blob's, as before.  On: if anything would read a converted slot as GGUF blocks or write GGUF bytes into
    // one, the switch is ignored for this start with a warning (before anything is allocated); else the per-layer table
    // is set before the first slot estimate and the adaptive tier is off (it swaps GGUF blobs in and out of slots).
    // The residency, the loans and the prompt chunk are checked where they are known (those refuse the start).
    const bool nib_asked = nib::config().on || nib::config().error.rfind("STRATA_EXPERT_NIBBLE=", 0) == 0;
    const int64_t nib_chunk_asked = o.prefill_chunk;   // an explicit --prefill N must stay N (the chunking is in the bits)
    if (nib_asked) {
        std::string why = nibble_refusal(o);
        if (why.empty()) {
            nib::set_layers(nib::plan_layers(strata::kernels::cpu::expert_layout(), why));
            if (why.empty() && !nib::any_on())
                why = "no layer of this pack is IQ2_S / IQ3_XXS / IQ3_S at 2560 x 640 among STRATA_EXPERT_NIBBLE_FMTS "
                      "and outside STRATA_EXPERT_NIBBLE_SKIP";
            if (why.empty()) (void) strata::prefill::Prefill::nibble_prompt_check(why);
        }
        if (!why.empty()) {
            // a warning, not a refusal: this start goes on as it would without the switch (the usual GGUF slots)
            std::fprintf(stderr, "strata generate: WARNING: STRATA_EXPERT_NIBBLE is off for this start: %s; the expert slots "
                                 "stay GGUF blocks\n", why.c_str());
            nib::set_layers({});
        } else {
            o.adapt_swaps = 0;
            o.peer_adapt_swaps = 0;
            const auto& lay = strata::kernels::cpu::expert_layout();
            int64_t n_on = 0, by_fmt[3] = {0, 0, 0};
            uint64_t more = 0;
            for (int64_t l = 0; l < lay.n_layers; ++l) {
                const nib::LayerVram& v = nib::layer(l);
                if (!v.on) continue;
                ++n_on;
                ++by_fmt[v.gu_type == nib::kIQ2_S ? 0 : v.gu_type == nib::kIQ3_XXS ? 1 : 2];
                more += (v.slot_bytes - (v.raw_bytes + 255) / 256 * 256) * (uint64_t) lay.n_expert;
            }
            std::fprintf(stderr, "strata generate: STRATA_EXPERT_NIBBLE: %lld of %lld layers keep their gate/up experts as 4-bit "
                                 "codes in VRAM (IQ2_S %lld, IQ3_XXS %lld, IQ3_S %lld), %.2f GiB more VRAM than their GGUF "
                                 "blobs for all %lld experts of each; the adaptive tier is off (--adapt-swaps 0)%s\n",
                         (long long) n_on, (long long) lay.n_layers, (long long) by_fmt[0], (long long) by_fmt[1],
                         (long long) by_fmt[2], (double) more / 1073741824.0, (long long) lay.n_expert,
                         nib::config().recheck ? "; STRATA_EXPERT_NIBBLE_RECHECK: every slot's hash after each request" : "");
        }
    }
    // STRATA_EARLY_REMOTE_CONTEXTS=1: create EVERY secondary context here, like CUDA1's.  Under WSL2 the driver's
    // pinned/mapped host budget (dxg gpadl, ~1 GiB) is spent by CUDA0's weights and MTP before the later loop runs,
    // and a new context then fails with cudaErrorMemoryAllocation (CUDA2: "cudaSetDevice(2) failed: out of memory").
    const char* early_env = std::getenv("STRATA_EARLY_REMOTE_CONTEXTS");
    const bool early_remote = early_env && early_env[0] == '1';
    for (int r = 0; r < 3; ++r) if (o.expert_cache_remote[(size_t) r] > 0 && (r == 0 || early_remote)) {
        // Keep CUDA1's proven startup order: initialise its context before
        // allocating GPU0 weights or mapping the large host expert arena.
        double free_gib = 0;
        if (!strata::core::RemoteExperts::preflight(remote_dev[r], free_gib, err)) {
            std::fprintf(stderr, "strata generate: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "strata generate: CUDA%d context ready, %.2f GiB free before expert arena registration\n",
                     remote_dev[r], free_gib);
    }
    // plan v0.3 P6: the PCIe share of the missed experts, measured per kind of pack (the paper, finding on PCIe).
    // PR #44: a x8 link carries half of what the native default assumes - the GPU's SMs read that share over the
    // link (the copy kernel, since 0.1.14), so on a slower link it must shrink or the window waits for it.  The
    // real H2D bandwidth is probed once; from 20 GB/s up (x16 PCIe 4/5) the measured default stays.  The canonical
    // pack keeps 0.2 as its start value (0.1.43: PcieAuto refines it on CUDA).  `--calibrate` measures it outright.
    // NVFP4 packs: 0.25. Their 2.76 MB experts cross the link twice as long as the i-quants' the 0.55 was
    // measured on, and that copy sits on the GPU's critical path while the CPU pool runs beside it: decode
    // 103 -> 117 tok/s short, 105 -> 124 at 32K (RTX 5090, PCIe 5 x16, 9950X3D; 0.10 and 0.40 both slower).
    if (o.pcie_frac < 0.0) {
        const auto& lay0 = strata::kernels::cpu::expert_layout();
        const bool nvfp4_pack = native_pack && !lay0.fmt.empty() && lay0.fmt[0].gu_type == 40;
        const char* pfd = std::getenv("STRATA_PCIE_FRAC_DEFAULT");
        const bool pf_old = pfd != nullptr && std::strcmp(pfd, "old") == 0;
        // 0.2.7: gfx12 native packs start at 0.15 (see pcie_share_gfx12_default above); other cards and
        // STRATA_PCIE_FRAC_DEFAULT=old keep the x16 share measured for them.
        const double base = strata::pcie_start_frac(nvfp4_pack, native_pack, pcie_share_gfx12_default(), pf_old, strata::qwen_defaults_026());
        std::string bursts;
#if !defined(STRATA_USE_HIP) && defined(_WIN32)
        // Windows: opt-in (STRATA_PCIE_AUTO_CANON=1); an RTX 5070 decoded a short Q2_0 answer 3% slower with it, code 2.5% faster
        const char* pac = std::getenv("STRATA_PCIE_AUTO_CANON");
        const bool pf_old_canon = pf_old || !(pac != nullptr && pac[0] == '1');
#elif !defined(STRATA_USE_HIP)
        const bool pf_old_canon = pf_old;
#else
        const bool pf_old_canon = true;   // the canonical pack's PcieAuto is CUDA only
#endif
        // the canonical pack keeps its 0.2 as the START value, but is probed too (CUDA, unless
        // STRATA_PCIE_FRAC_DEFAULT=old) so that PcieAuto can refine the share from the CPU pool's speed
        const double bw = (native_pack || !pf_old_canon) ? probe_pcie_h2d_gbps(&bursts) : -1.0;
        if (!native_pack && !(bw > 0.0)) {
            o.pcie_frac = base;
        } else if (!native_pack) {
            o.pcie_frac = base;
            std::fprintf(stderr, "strata generate: PCIe probe: %.1f GB/s host->device (best of %s); the canonical pack "
                                 "starts at pcie_frac %.2f and refines it from the CPU pool's speed\n", bw, bursts.c_str(), base);
#if !defined(STRATA_USE_HIP)
            o.pcie_frac_auto = o.layer_split.empty();
            o.pcie_probe_gbps = bw;
#endif
        } else if (bw > 0.0) {
            o.pcie_frac = pcie_frac_for_gbps(bw, base);
            std::fprintf(stderr, "strata generate: PCIe probe: %.1f GB/s host->device (best of %s) -> pcie_frac %.2f "
                                 "(default %.2f)\n", bw, bursts.c_str(), o.pcie_frac, base);
            // 0.1.43: split opt-in + gfx12 default-on (decode_defaults_arch_ok).  #4007: discrete gfx103x default-on too; other HIP
            // parts: STRATA_PCIE_FRAC_DEFAULT=auto turns the refinement on (pcie_auto_fork_arch_ok); the pool timings and miss counts
            // it reads are engine-generic.
            // STRATA_PCIE_FRAC_DEFAULT=old keeps the start-up rule everywhere.
            o.pcie_frac_auto = (o.layer_split.empty() || pcie_auto_split_ok()) && !pf_old &&
                               (decode_defaults_arch_ok() || pcie_auto_fork_arch_ok());
            o.pcie_probe_gbps = bw;
        } else {
            o.pcie_frac = base;
            std::fprintf(stderr, "strata generate: PCIe probe failed -> pcie_frac default %.2f\n", base);
        }
        const char* dh_env = std::getenv("STRATA_VERIFY_DEVICE_HITS");
        if (dh_env != nullptr && std::atoi(dh_env) != 0 && !pf_old && native_pack && o.layer_split.empty() &&
            o.batch <= 0 && o.peer_device < 0) {
            o.pcie_frac = 0.0;
            o.pcie_frac_auto = false;
            std::fprintf(stderr, "strata generate: STRATA_VERIFY_DEVICE_HITS=1 -> pcie_frac 0.00 "
                                 "(on-device VRAM hit planning; pass --pcie-frac or STRATA_VERIFY_DEVICE_HITS=0 to override)\n");
        }
    }
    // the canonical Q2_0 pack's CPU kernels are AVX-512 only; a native pack runs on AVX2 CPUs as well
    if (!native_pack) {
        // #2347: an NVFP4 / i-quant / Unsloth pack IS a native pack and runs on an AVX2 CPU (its rows have AVX2
        // kernels).  This refusal is the canonical Q2_0 pack's, reached when the --pack folder has no
        // native_experts.txt - a hand-written config pointing --pack at the wrong folder reads as "this CPU is too
        // old".  Say so before the refusal, and where the file is when it sits one level down (a pack/ subfolder).
        if (!strata::kernels::cpu::cpu_features().usable()) {
            std::error_code ec;
            const std::filesystem::path pk(o.pack);
            std::fprintf(stderr, "strata generate: %s has no native_experts.txt, so it is read as the canonical Q2_0 "
                                 "pack, whose CPU kernel needs AVX-512.\n"
                                 "        An NVFP4, i-quant or Unsloth pack has that file in the folder given as --pack "
                                 "and runs on an AVX2 CPU as well;\n",
                         o.pack.c_str());
            if (std::filesystem::exists(pk / "pack" / "native_experts.txt", ec))
                std::fprintf(stderr, "        it is in %s: use that folder as --pack.\n", (pk / "pack").generic_string().c_str());
            else
                std::fprintf(stderr, "        if this is one of those packs, the folder is incomplete or the wrong one "
                                     "(setup writes it; run setup again).\n");
        }
        strata::kernels::cpu::cpu_require_expert_support();
    } else if (!strata::kernels::cpu::cpu_vnni_ok())
#if defined(__aarch64__)
        // arm64: every x86 test above is false, so say which expert pool this build links
        std::fprintf(stderr, "strata generate: CPU expert kernels: %s\n",
#if defined(STRATA_OWN_CPU_QUANT)
                     "the Strata quant layer (NEON)");
#else
                     "ggml-cpu (NEON)");
#endif
#else
        std::fprintf(stderr, "strata generate: CPU expert kernels: %s\n",
                     !strata::kernels::cpu::cpu_avx2_ok()
                         ? (strata::kernels::cpu::cpu_avx1_ok() && std::getenv("STRATA_NO_IQ128") == nullptr
                            ? "AVX1 (older-CPU build)"
                            : "ggml-cpu (older-CPU build)")
                     : std::getenv("STRATA_NO_IQ256") == nullptr ? "AVX-2" : "ggml-cpu (STRATA_NO_IQ256 set)");
#endif
    // the compiled shape; a native model's file replaces it below with its own metadata (read_geometry), which a
    // pruned variant (GSQ-RCO Coder, fewer than 512 experts) differs from
    auto& g = state.g.emplace(strata::core::kCompiledGeometry);
    auto& ple_consts_run = state.ple_consts_run.emplace(strata::kernels::ple_artifact_consts());   // the model file's PLE hash constants when it has them
    int64_t K = g.n_expert_used;
    // THE ROPE CONFIG RESOLVES HERE, BEFORE ANY WEIGHT MOVES - the CLI and the model file have both spoken,
    // and `session_init` below builds the rope table from it and captures the kernels reading its constants
    // (rope_scaling.hpp); the only hard constraint is "set before that", and dying on a bad rope key beats
    // scanning gigabytes of shards first.  Precedence: an EXPLICIT flag over the model file's rope keys over
    // the struct defaults.  The empty --rope-scaling and the 0 --rope-scale mean the flag is absent, so the
    // model file decides; an explicit value - `none` and `1` included, the opt-outs - wins over the model file.
    {
        // The model file's rope keys (llama.cpp's names under the arch prefix), when it carries any - the
        // artifact today ships none, so this is a no-op defaults channel for future fine-tunes.
        std::string gguf_rope_type;
        double gguf_rope_base = 0, gguf_rope_factor = 0, gguf_rope_orig_ctx = 0;
        if (!o.native_preset.empty()) {
            // The geometry is the model file's (core::geometry_from_gguf: every "<arch>.*" shape key), checked
            // against the shapes this engine's kernels are built for.  The expert count and top-k are run-time
            // sizes: a pruned variant (GSQ-RCO Coder) ships fewer experts than the canonical 512x10.
            try {
                strata::GgufFile model_gguf(o.native_shards.front());   // the metadata shard
                std::string gerr;
                if (!strata::core::geometry_from_gguf(model_gguf, g, K, gerr)) {
                    std::fprintf(stderr, "strata generate: %s\n", gerr.c_str());
                    return 1;
                }
                const std::string mismatch = strata::core::compiled_geometry_mismatch(g);
                if (!mismatch.empty()) {
                    std::fprintf(stderr, "strata generate: %s: %s\n", o.native_preset.c_str(), mismatch.c_str());
                    return 1;
                }
                const std::string p = std::string(strata::model_family_arch(g.family)) + ".";
                if (const strata::MetaValue* v = model_gguf.get(p + "rope.freq_base")) gguf_rope_base = v->num();
                if (const strata::MetaValue* v = model_gguf.get(p + "rope.scaling.type")) gguf_rope_type = v->s;
                if (const strata::MetaValue* v = model_gguf.get(p + "rope.scaling.factor")) gguf_rope_factor = v->num();
                if (const strata::MetaValue* v = model_gguf.get(p + "rope.scaling.original_context_length"))
                    gguf_rope_orig_ctx = v->num();
                // The PLE hash constants (multipliers, head sizes, head offsets) when the file carries them; the artifact's
                // own values stay the default for a file that does not.
                {
                    auto arr = [&](const char* k, std::vector<uint64_t>& out) {
                        const strata::MetaValue* v = model_gguf.get(p + k);
                        if (v == nullptr || v->type != strata::MetaType::ARRAY) return false;
                        for (const strata::MetaValue& e : v->items) out.push_back(e.u);
                        return true;
                    };
                    std::vector<uint64_t> pm, pv, po;
                    const bool a1 = arr("ple.layer_multipliers", pm), a2 = arr("ple.head_vocab_sizes", pv), a3 = arr("ple.head_offsets", po);
                    if (a1 || a2 || a3) {
                        std::string perr;
                        if (!(a1 && a2 && a3) || !strata::kernels::ple_consts_from_arrays(pm, pv, po, 0, ple_consts_run, perr)) {
                            std::fprintf(stderr, "strata generate: %s: the PLE hash constants in the model file are not usable: %s\n",
                                         o.native_preset.c_str(), (a1 && a2 && a3) ? perr.c_str() : "one of the three arrays is missing");
                            return 1;
                        }
                    }
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "strata generate: reading the model's geometry from %s: %s\n",
                             o.native_preset.c_str(), e.what());
                return 1;
            }
        }
        using RST = strata::kernels::RopeScalingType;
        if (!o.rope_scaling.empty()) {
            // the early validation pinned the spelling; `none` here is the CLI opting OUT of the model file's keys
            if (o.rope_scaling == "linear") rope_cfg.type = RST::Linear;
            else if (o.rope_scaling == "yarn") rope_cfg.type = RST::YaRN;
            else rope_cfg.type = RST::None;
        } else if (!gguf_rope_type.empty()) {
            if (gguf_rope_type == "linear") rope_cfg.type = RST::Linear;
            else if (gguf_rope_type == "yarn") rope_cfg.type = RST::YaRN;
            else if (gguf_rope_type != "none") {
                std::fprintf(stderr, "strata generate: %s carries rope.scaling.type '%s' - none, linear or yarn only\n",
                             o.native_preset.c_str(), gguf_rope_type.c_str());
                return 2;
            }
        }
        if (o.rope_scale > 0) rope_cfg.factor = o.rope_scale;            // an explicit factor, 1 included
        else if (gguf_rope_factor > 1.0) rope_cfg.factor = gguf_rope_factor;
        if (o.rope_freq_base > 0) rope_cfg.freq_base = o.rope_freq_base;
        else if (gguf_rope_base > 1.0) rope_cfg.freq_base = gguf_rope_base;
        if (o.yarn_orig_ctx > 0) rope_cfg.orig_ctx = o.yarn_orig_ctx;
        else if (gguf_rope_orig_ctx >= 1) rope_cfg.orig_ctx = gguf_rope_orig_ctx;
        rope_cfg.freq_scale_in = o.rope_freq_scale;
        rope_cfg.ext_factor = o.yarn_ext_factor >= 0 ? o.yarn_ext_factor
                                                     : (rope_cfg.type == RST::YaRN ? 1.0 : 0.0);
        rope_cfg.attn_factor = o.yarn_attn_factor;
        rope_cfg.beta_fast = o.yarn_beta_fast;
        rope_cfg.beta_slow = o.yarn_beta_slow;
        if (rope_cfg.type == RST::None) {
            // none is the trained rotation, exactly: the scaling knobs are inert (the table builder and
            // `kernel_args` ignore them), and resetting them keeps the logged/queried config honest.  Only the
            // frequency base survives - it is the rotation itself, not a scaling knob.
            const bool knobs = o.rope_scale > 1.0 || o.rope_freq_scale > 0 || o.yarn_ext_factor > 0 ||
                               o.yarn_attn_factor != 1.0;
            const double base = rope_cfg.freq_base;
            const double trained = rope_cfg.orig_ctx;   // the model's (or --yarn-orig-ctx), before the reset
            rope_cfg = strata::kernels::RopeScaling{};
            rope_cfg.freq_base = base;
            if (knobs)
                std::fprintf(stderr, "strata generate: note: no rope scaling is active (none), so --rope-scale, "
                                     "--rope-freq-scale and the --yarn-* knobs have no effect\n");
            // a --max-context set by hand past the trained one ran without a word: setup adds yarn there, a config
            // written by hand did not
            if (trained >= 1 && (double) o.max_context > trained)
                std::fprintf(stderr, "strata generate: WARNING: --max-context %lld is past the model's trained context "
                                     "of %.0f and no rope scaling is active: positions past it rotate by angles the model "
                                     "never saw, and it can lose track there. To extend the context: --rope-scaling yarn "
                                     "--rope-scale %.3g (what setup writes above %.0f)\n",
                             (long long) o.max_context, trained, (double) o.max_context / trained, trained);
        }
        // THE RESOLVED CONFIG IS VALIDATED AS A WHOLE, with the one rule every rotation site also applies
        // (rope_scaling.hpp): the CLI ranges above cannot see a model-file value, nor a combination such as a
        // --rope-freq-scale that turns the resolved factor non-finite.
        if (const char* why = strata::kernels::rope_scaling_invalid(rope_cfg)) {
            std::fprintf(stderr, "strata generate: invalid rope scaling configuration: %s (type %s, factor %g, "
                                 "freq_scale %g, base %g, original context %g)\n",
                         why, rope_cfg.type == RST::YaRN ? "yarn" : rope_cfg.type == RST::Linear ? "linear" : "none",
                         rope_cfg.factor, rope_cfg.freq_scale(), rope_cfg.freq_base, rope_cfg.orig_ctx);
            return 2;
        }
        strata::kernels::rope_scaling_set(rope_cfg);
        if (rope_cfg.type != RST::None) {
            const char* tn = rope_cfg.type == RST::YaRN ? "yarn" : "linear";
            std::fprintf(stderr,
                         "strata generate: rope scaling %s, factor %.6g (freq_scale %.6g, base %.6g, mscale %.6f), "
                         "--max-context %lld against a trained context of %.0f\n",
                         tn, rope_cfg.factor, rope_cfg.freq_scale(), rope_cfg.freq_base, rope_cfg.mscale(),
                         (long long) o.max_context, rope_cfg.orig_ctx);
            if ((double) o.max_context <= rope_cfg.orig_ctx)
                std::fprintf(stderr,
                             "strata generate: note: the context is within the trained %.0f - no position needs the "
                             "extension, and the resolved scaling still applies to every angle\n",
                             rope_cfg.orig_ctx);
            // only when there IS a magnitude correction: YaRN's log term (ext_factor != 0) or an explicit
            // --yarn-attn-factor; plain linear (mscale 1) has none, and saying otherwise was TODO 22
            if (rope_cfg.mscale() != 1.0)
                std::fprintf(stderr,
                             "strata generate: note: the %s magnitude correction scales cos and sin by %.6f "
                             "at every position\n",
                             rope_cfg.type == RST::YaRN ? "YaRN" : "--yarn-attn-factor", rope_cfg.mscale());
        }
    }

    state.primary_device = primary_device;
    state.pcie_given = pcie_given;
    state.split_auto = split_auto;
    state.split_same = split_same;
    state.multi_gpu = multi_gpu;
    state.split_own_auto = split_own_auto;
    state.remote_caches = remote_caches;
    state.native_pack = native_pack;
    state.slot_guard = slot_guard;
    state.nib_chunk_asked = nib_chunk_asked;
    state.early_remote = early_remote;
    state.K = K;
    return std::nullopt;
}

}  // namespace strata::program::startup
