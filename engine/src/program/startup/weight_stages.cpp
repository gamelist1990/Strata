// Primary weights and PLE, per-device layer placement, session construction.
#include "weight_stages.hpp"
#include "ple_setup.hpp"
#include "../generate_diag.hpp"
#include "strata/core/prefill_vram_guard.hpp"
#include "strata/core/expert_nibble.hpp"
#include "strata/core/vram_reclaim_surplus.hpp"
#include "strata/platform/memory.hpp"
#include "strata/core/rdna23_opt.hpp"
#include "strata/core/halo_q4.hpp"
#include "strata/core/device.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/core/ple_residency.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/remote_experts.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/pcie_qos.hpp"
#if defined(STRATA_HAVE_DFLASH2)
#include "strata/core/dflash2.hpp"
#endif
#include "strata/program/split_rules.hpp"
#include "strata/program/stage_reserve.hpp"
#include "strata/program/split_walk.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_gdn.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/cvec.hpp"
#ifdef STRATA_WITH_LOOP
#include "strata/kernels/loop_adapter.hpp"
#endif
#include "strata/spec/draft_vocab.hpp"
#if !defined(_WIN32)
#include <unistd.h>
#endif
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <thread>

#if defined(STRATA_GPU_METAL)
namespace strata::metal_engine {
std::string draft_vocab_default();
bool draft_vocab_whole_head();
}
#endif

namespace strata::program::startup {
namespace nib = strata::core::nibble;
using Clock = std::chrono::steady_clock;
using diag::print_startup_gpu_report;
using diag::probe_pcie_h2d_gbps;
using diag::pcie_frac_for_gbps;
#if !defined(_WIN32)
using diag::on_rotational_disk;
#endif
using ple_setup::ple_direct_rows_per_s;

std::optional<int> load_weight_stages(const WeightInputs& input, const WeightHooks& hooks,
                                       WeightStages& state) {
    auto& o = input.o;
    const int primary_device = input.primary_device;
    const bool pcie_given = input.pcie_given;
    auto& split_at = input.split_at;
    auto& split_devs = input.split_devs;
    auto& split_auto = input.split_auto;
    const bool split_same = input.split_same;
    auto& multi_gpu = input.multi_gpu;
    const bool& split_own_auto = input.split_own_auto;
    auto& err = input.err;
    const bool native_pack = input.native_pack;
    const int64_t slot_guard = input.slot_guard;
    auto& g = input.g;
    auto& ple_consts_run = input.ple_consts_run;
    int64_t K = input.K;
    const auto& g_lend_keep = hooks.lend_keep;
    [[maybe_unused]] const auto under_wddm = hooks.under_wddm;
    const auto spill_discrete_gpu = hooks.spill_discrete_gpu;
    const auto vram_free_note = hooks.vram_free_note;
    const auto mem_mark = hooks.mem_mark;
    const auto load_control_vectors = hooks.load_control_vectors;
    const auto mtp_first_default_on = hooks.mtp_first_default_on;
    const auto nibble_max_slot_bytes = hooks.nibble_max_slot_bytes;

    // Plan v0.3 P1: tensors served in native form are not also loaded in canonical form (~2.7 GB of VRAM back
    // to the expert cache with --native).  `--keep-canonical` loads both, as before.
    auto& skip = state.skip.emplace();
    if (!o.keep_canonical) {
        if (!o.native_dense_gguf.empty() &&
            !strata::core::NativeDense::served_names(o.native_dense_gguf, o.native_ple_key, skip, err)) {
            std::fprintf(stderr, "strata generate: %s\n", err.c_str());
            return 1;
        }
        if (!o.native_head_gguf.empty()) skip.insert("output.weight");
        // the PLE module validates its canonical key at construction (8 MB); a native pack has none to load
        if (!native_pack) skip.erase("blk.1.ple_key.weight");
        // #326: a --compat-bf16 pack (OrcaRouter IQ3_XXS) keeps its BF16 key in the arena
        if (native_pack && !strata::core::NativeDense::keep_unquantized_ple_key(o.pack, skip, err)) {
            std::fprintf(stderr, "strata generate: %s\n", err.c_str());
            return 1;
        }
        if (native_pack) skip.insert("token_embd.weight");
        // STRATA_HC_Q8=1 (single GPU): the layers' hyper-connection down / up projections live only as Q8_0 (NativeDense
        // quantizes them from the pack file), so their bf16 copy is not loaded
        if (!o.native_dense_gguf.empty() && !multi_gpu && strata::core::NativeDense::hc_q8_requested())
            strata::core::NativeDense::add_hc_skip(o.pack, skip);
    }
    // Layer split: every GPU holds only the dense weights of ITS layers (the PLE tensors stay everywhere).
    // Without this each card keeps a full copy (~3.4 GB for the Coder) that its stage never reads - VRAM the
    // expert cache wants.  Opt-in, STRATA_STAGE_TRIM=1, on HIP and CUDA alike: measured on 2x MI50 (PR #639),
    // and the default waits for its author's re-run of the release branch on his cards.
    const auto& skip_base = state.skip_base.emplace(skip);
    // --trim-stage-weights (PR #559) is the same switch as STRATA_STAGE_TRIM=1 (PR #639)
    // The trim is on by default with a split (PR #4522).  STRATA_STAGE_TRIM=0 and --no-trim-stage-weights turn it off (a given
    // --trim-stage-weights beats STRATA_STAGE_TRIM=0, as before); the spill walk below keeps its own rule, which is
    // that the user ASKED for the trim (flag or STRATA_STAGE_TRIM=1), not that the trim is on.
    const char* const stage_trim_env = std::getenv("STRATA_STAGE_TRIM");
    const bool trim_env_on = stage_trim_env != nullptr && stage_trim_env[0] != 0 && std::string(stage_trim_env) != "0";
    const bool trim_env_off = stage_trim_env != nullptr && std::string(stage_trim_env) == "0";
    const bool trim_off = o.trim_stage_flag == 0 || (trim_env_off && o.trim_stage_flag != 1);
    const bool trim_user_asked = !trim_off && (o.trim_stage_flag == 1 || trim_env_on);
    o.trim_stage_weights = !trim_off;
    bool trim_asked = !trim_off;
    // ---- THE LAYER SPLIT'S SPILL WALK, STEP 1 (include/strata/program/split_walk.hpp), EARLY: THE TRIM FOR EVERY CARD, CUDA0 TOO.  Under `--layer-split auto` CUDA0's weights load before the
    // search has chosen the split, so it could not be trimmed.  When the cards in the split are short (two 8 GB cards: every card would carry a 3.5 GiB copy of the dense set beside its
    // session, head, drafter, a working cache and the prompt buffers, and 6 of 6 starts failed in 0.2.10), the split is chosen here, before anything is loaded, from what each card has
    // free once its fixed costs are paid, so every layer gets the same cache bytes on every card; it then runs as an explicit split with every card trimmed.  The dense set's size is
    // estimated from the pack (the native projections at the ratio the IQ3_S pack has); the check after CUDA0's load decides again from the exact figure.  Never reached by cards with
    // room; STRATA_STAGE_TRIM=0, STRATA_SPLIT_EARLY_OFF=1 or STRATA_SPILL_OFF=1 keeps the old path.
    // Dynamic drafter VRAM reserve: Q2_0 S2 stays at kDrafterMib (1000 MiB); larger native packs (e.g. Q4_0 / IQ4_NL:
    // ~1675 MiB) scale up by their extra expert bytes so layer-split sizing keeps accurate VRAM headroom.
#ifdef STRATA_WITH_LOOP
    if (!o.loop_adapter.empty()) {
        if (o.batch > 0) {
            std::fprintf(stderr, "strata generate: --loop-adapter does not support --batch > 0 yet\n");
            return 2;
        }
        const int passes = o.loop_passes > 0 ? o.loop_passes : 2;
        std::string loop_sum, loop_err;
        strata::kernels::loop_adapter_set_coda(o.loop_coda);
        if (!strata::kernels::loop_adapter_load(o.loop_adapter, passes, o.loop_cd_omega, g.n_layers, g.n_embd, g.hc,
                                                loop_sum, loop_err, o.loop_cd_thinking, o.loop_cd_think_start,
                                                o.loop_cd_think_end)) {
            std::fprintf(stderr, "strata generate: %s\n", loop_err.c_str());
            return 2;
        }
        std::fprintf(stderr, "strata generate: loop adapter loaded (%s) from %s\n", loop_sum.c_str(),
                     o.loop_adapter.c_str());
    }
#endif
    const int64_t mtp_drafter_mib =
        !o.mtp.empty() ? strata::core::MtpDrafter::reserve_mib(o.mtp, strata::program::stage_reserve::kDrafterMib)
                       : strata::program::stage_reserve::kDrafterMib;
    if (multi_gpu && split_auto && !trim_user_asked && !split_devs.empty() && std::getenv("STRATA_SPILL_OFF") == nullptr &&
        !(std::getenv("STRATA_STAGE_TRIM") != nullptr && std::string(std::getenv("STRATA_STAGE_TRIM")) == "0") &&
        std::getenv("STRATA_SPLIT_EARLY_OFF") == nullptr && spill_discrete_gpu()) {
        namespace sw = strata::program::split_walk;
        sw::Model wm;
        uint64_t pool_est = 0;
        std::string perr;
        if (strata::core::WeightTable::pool_bytes(o.pack, pool_est, perr, skip.empty() ? nullptr : &skip)) {
            wm.dense_mib = (int64_t) ((pool_est + (o.native_dense_gguf.empty() ? 0 : pool_est * 138 / 100)) >> 20);
            std::vector<int> devs{primary_device};
            devs.insert(devs.end(), split_devs.begin(), split_devs.end());
            const int nd = (int) devs.size();
            wm.session_mib = (int64_t) (strata::core::session_bytes(g, o.max_context, K, 0, (g.n_layers + nd - 1) / nd) >> 20);
            if (!o.native_head_gguf.empty()) wm.head_mib = 410;   // the Q5_K head of this model family (0.41 GiB); the exact figure is read once the head loads
            wm.drafter_mib = (!o.mtp.empty() || o.draft == "dflash2") ? mtp_drafter_mib : 0;
            wm.slot_mib = 3;
            const int64_t later_reserve = (o.vram_reserve_later_mib >= 0 ? o.vram_reserve_later_mib : o.vram_reserve_mib) + strata::program::stage_reserve::kWindowMib;
            wm.reserve_mib = later_reserve;
            std::vector<int64_t> free_mib((size_t) nd, 0), room_mib((size_t) nd, 0);
            bool short_any = false;
            int short_dev = 0;
            int64_t short_free = 0;
            for (int i = 0; i < nd; ++i) {
                const strata::core::OnDevice on_e(devs[(size_t) i]);
                size_t fb_e = 0, tb_e = 0;
                if (cudaMemGetInfo(&fb_e, &tb_e) != cudaSuccess) { (void) cudaGetLastError(); fb_e = 0; }
                free_mib[(size_t) i] = (int64_t) (fb_e >> 20);
                const bool last_e = i + 1 == nd;
                if (!short_any && sw::trim_needed(free_mib[(size_t) i], wm, last_e)) { short_any = true; short_dev = devs[(size_t) i]; short_free = free_mib[(size_t) i]; }
                room_mib[(size_t) i] = free_mib[(size_t) i] - sw::kContextMib - (i == 0 ? (int64_t) o.vram_reserve_mib : later_reserve) - sw::kStageLateAllocMib -
                                       (last_e ? wm.head_mib + wm.drafter_mib : 0);
            }
            // FEWER CARDS (step 6): when even the whole walk (the drafter and the head moved off) does not pay for every layer on these cards, the card with the least room is left
            // out, one at a time, said plainly; with only CUDA0 left the start is the single card's, with its own walk and the rest of the experts in RAM.
            const int64_t per_layer_f = (wm.dense_mib + (int64_t) (strata::core::session_bytes(g, o.max_context, K, 0, g.n_layers) >> 20)) / std::max<int64_t>(g.n_layers, 1);
            auto base_room_of = [&](int i) {
                return free_mib[(size_t) i] - sw::kContextMib - (i == 0 ? (int64_t) o.vram_reserve_mib : later_reserve) - sw::kStageLateAllocMib;
            };
            while (short_any && devs.size() >= 2) {
                const int ndl = (int) devs.size();
                std::vector<int64_t> base_room((size_t) ndl);
                int64_t sum_room = 0;
                for (int i = 0; i < ndl; ++i) { base_room[(size_t) i] = base_room_of(i); sum_room += base_room[(size_t) i]; }
                if (sw::split_feasible(base_room.data(), ndl, g.n_layers, per_layer_f, wm.head_mib + wm.drafter_mib)) break;
                int worst = 1;
                for (int i = 2; i < ndl; ++i) if (base_room[(size_t) i] < base_room[(size_t) worst]) worst = i;
                std::fprintf(stderr, "strata generate: short of GPU memory: even with the drafter and the head moved off, %d cards with %.2f GiB of room in all cannot hold the %lld layers "
                                     "(%.2f GiB): the layer split runs without CUDA%d\n", ndl, (double) sum_room / 1024.0, (long long) g.n_layers,
                             (double) (per_layer_f * g.n_layers) / 1024.0, devs[(size_t) worst]);
                devs.erase(devs.begin() + worst);
                free_mib.erase(free_mib.begin() + worst);
            }
            if (short_any && devs.size() == 1) {
                std::fprintf(stderr, "strata generate: short of GPU memory: no other card has room, so the model runs on CUDA%d alone with the experts that do not fit in RAM\n", devs[0]);
                multi_gpu = false;
                split_auto = false;
                split_devs.clear();
                split_at.clear();
                o.layer_split.clear();
                short_any = false;
            }
            if (short_any) {
                const int nd = (int) devs.size();
                split_devs.assign(devs.begin() + 1, devs.end());
                // each remaining card's room; the last carries the head, and the drafter unless the room does not pay for it (the drafter step drops it then)
                room_mib.assign((size_t) nd, 0);
                int64_t sum_room = 0;
                for (int i = 0; i < nd; ++i) { room_mib[(size_t) i] = base_room_of(i); sum_room += room_mib[(size_t) i]; }
                room_mib[(size_t) nd - 1] -= wm.head_mib + (sum_room - wm.head_mib >= per_layer_f * g.n_layers + wm.drafter_mib ? wm.drafter_mib : 0);
                std::vector<int64_t> share((size_t) nd, 0);
                sw::proportional_layers(room_mib.data(), nd, g.n_layers, share.data());
                bool share_ok = true;
                for (const int64_t s : share) share_ok = share_ok && s >= 2;
                if (share_ok) {
                    std::vector<int64_t> at;
                    std::string ks;
                    int64_t run = 0;
#ifdef STRATA_WITH_LOOP
                    for (int i = 0; i + 1 < nd; ++i) {
                        run += share[(size_t) i];
                        at.push_back(run);
                        ks += (ks.empty() ? "" : ",") + std::to_string(run);
                    }
#else
                    for (int i = 0; i + 1 < nd; ++i) { run += share[(size_t) i]; at.push_back(run); ks += (ks.empty() ? "" : ",") + std::to_string(run); }
#endif
                    std::fprintf(stderr, "strata generate: short of GPU memory: CUDA%d has %.2f GiB free and a layer split card needs about %.2f GiB beside a full copy of the dense weights "
                                         "(%.2f GiB): the split is chosen from what each card has free (--layer-split %s) and every card loads only the dense weights of its own layers "
                                         "(STRATA_STAGE_TRIM=0 keeps the copies)\n",
                                 short_dev, (double) short_free / 1024.0,
                                 (double) sw::untrimmed_need_mib(wm, true) / 1024.0, (double) wm.dense_mib / 1024.0, ks.c_str());
                    split_at = at;
                    split_auto = false;
                    trim_asked = true;
                    o.layer_split = ks;
                }
            }
        }
    }
    // CUDA0'S ARENA IS BUILT BEFORE THE SPLIT IS KNOWN.  The prompt path's PLE tables are read out of it, here,
    // and `auto` does not choose its split points until 590 lines below - so CUDA0 can still only trim an
    // explicit --layer-split.  It is also the cheapest card to leave alone: it runs layers 0..split_at[0] on
    // the device with the most room, and on the 4-way IQ3_S rig the trim buys it 4598 -> 4608 slots.  The VRAM
    // is on the later cards (CUDA2 1241 -> 2485, CUDA3 533 -> 1772), and THEIR weights load after the search,
    // so they trim under `auto` too - see the block past it.
    const bool stage_trim = trim_asked && multi_gpu && !split_auto && !split_at.empty();
    if (o.trim_stage_flag == 1 && !multi_gpu)
        std::fprintf(stderr, "strata generate: --trim-stage-weights needs a layer split across GPUs (ignored)\n");
    // Only `--layer-split auto` WITH the trim asked loads the later stages' weights after the split search (they can
    // only be trimmed once the split is known).  Every other run keeps the 0.1.39 order: weights first, then the
    // search - so without the trim nothing about a split moves.
    bool late_weights = trim_asked && multi_gpu && split_auto;
    // THE LAYER SPLIT'S SPILL WALK, STEP 1 (include/strata/program/split_walk.hpp): a card too short for the whole dense set loads only its own layers' weights.  Decided below,
    // once the dense set's size is known and before any later stage loads; `walk_trim` is that decision, `later_trim` the stages' trim (asked for, or the walk's).
    bool walk_trim = false;
    // keep_routers: CUDA0 with --mmap-experts keeps every layer's router (ffn_gate_inp, ~2.5 MiB a layer) - the file
    // tier's routing-aware prefetch (RouterLookahead, below) copies all of them from CUDA0's arena, and would
    // otherwise turn itself off
    auto add_foreign = [&](int64_t lb, int64_t le, std::set<std::string>& out, bool keep_routers) {
        std::FILE* f = std::fopen((o.pack + "/index.txt").c_str(), "rb");
        if (!f) return;
        char line[1024], name[256];
        while (std::fgets(line, sizeof line, f)) {
            if (line[0] == '#' || std::sscanf(line, "%255s", name) != 1) continue;
            const std::string n = name;
            if (n.rfind("blk.", 0) != 0 || n.find("ple") != std::string::npos) continue;
            if (keep_routers && n.ends_with(".ffn_gate_inp.weight")) continue;
            const int64_t l = std::atoll(name + 4);
            if (l < lb || l >= le) out.insert(n);
        }
        std::fclose(f);
    };
    if (stage_trim) {
        add_foreign(0, split_at[0], skip, o.mmap_experts);
        strata::core::NativeDense::set_layer_range(0, (int) split_at[0]);
        std::fprintf(stderr, "strata generate: layer split: CUDA0 loads the dense weights of layers 0-%lld only\n",
                     (long long) split_at[0] - 1);
    }
    // STRATA_HC_REQ8=1 (opt-in, changes the output): the hyper-connection projections are not loaded as BF16;
    // load_hc_q8 below requantizes them to int8 + an fp32 scale per 32 values (~0.56x the bytes), and the freed VRAM
    // goes to the expert cache like any other.  (Upstream's STRATA_HC_Q8 is a different thing: the GGUF's Q8_0 bytes.)
    const bool hc_req8_env = std::getenv("STRATA_HC_REQ8") != nullptr && std::atoi(std::getenv("STRATA_HC_REQ8")) != 0;
    if (hc_req8_env && multi_gpu)
        std::fprintf(stderr, "strata generate: WARNING: STRATA_HC_REQ8 does not support a layer split yet - the BF16 "
                             "projections are used\n");
    const bool hc_q8 = hc_req8_env && !multi_gpu;
    if (hc_q8) strata::core::WeightTable::hc_q8_names(g.n_layers, skip);
    uint64_t pool_bytes = 0;
    if (!strata::core::WeightTable::pool_bytes(o.pack, pool_bytes, err, skip.empty() ? nullptr : &skip)) {
        std::fprintf(stderr, "strata generate: %s\n", err.c_str());
        return 1;
    }
    void* arena = nullptr;
    if (const cudaError_t ce = cudaMalloc(&arena, pool_bytes); ce != cudaSuccess) {
        // #486: the arena is the first large allocation and its size does not depend on the context, so what is
        // missing is held by something else: say how much was free
        cudaGetLastError();
#if (defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)) && !defined(_WIN32)
        // HIP sees no device at all and /dev/kfd exists but this user cannot open it: the missing render / video group,
        // not another program holding the memory (0 MiB of 0 MiB would blame the wrong thing)
        {
            int n_hip = 0;
            if ((cudaGetDeviceCount(&n_hip) != cudaSuccess || n_hip < 1) && ::access("/dev/kfd", F_OK) == 0 &&
                ::access("/dev/kfd", R_OK | W_OK) != 0) {
                cudaGetLastError();
                std::fprintf(stderr, "strata generate: no GPU is visible (%s) and this user cannot open /dev/kfd "
                                     "(permission denied): it is not another program holding the GPU. Add your user to "
                                     "the render and video groups - sudo usermod -aG render,video $USER - then log out "
                                     "and in again\n", cudaGetErrorString(ce));
                return 1;
            }
        }
#endif
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        std::fprintf(stderr, "strata generate: cudaMalloc(%llu) for the weight arena failed (%s): %llu MiB of %llu "
                             "MiB VRAM free on this GPU. The arena is allocated first, before the KV and expert "
                             "caches: another program (or an engine that is still exiting) holds the rest - "
                             "nvidia-smi / rocm-smi lists them\n",
                     (unsigned long long) pool_bytes, cudaGetErrorString(ce), (unsigned long long) (free_b >> 20),
                     (unsigned long long) (total_b >> 20));
        {   // #3797: every card of the run, and who else is on it
            std::vector<int> report_devs;
            int cur = 0;
            if (cudaGetDevice(&cur) == cudaSuccess) report_devs.push_back(cur); else (void) cudaGetLastError();
            for (const int d : split_devs) report_devs.push_back(d);
            print_startup_gpu_report(report_devs);
        }
        return 1;
    }
    mem_mark("the CUDA context and the weight arena");
    auto load_t0 = std::chrono::steady_clock::now();
    auto load_s = [&] {
        const auto t = std::chrono::steady_clock::now();
        const double s = std::chrono::duration<double>(t - load_t0).count();
        load_t0 = t;
        return s;
    };
    auto& wt = state.wt.emplace();
    if (!wt.load(o.pack, arena, pool_bytes, err, skip.empty() ? nullptr : &skip)) {
        std::fprintf(stderr, "strata generate: %s\n", err.c_str());
        return 1;
    }
    if (hc_q8) {
        uint64_t qb = 0;
        if (!wt.load_hc_q8(o.pack, qb, err)) { std::fprintf(stderr, "strata generate: %s\n", err.c_str()); return 1; }
        std::fprintf(stderr, "strata generate: STRATA_HC_REQ8: hyper-connection projections as int8 + fp32/32 scales, "
                             "%llu MiB\n", (unsigned long long) (qb >> 20));
    }
    std::fprintf(stderr, "strata generate: %llu MiB of weights loaded from %s in %.1f s (%zu canonical tensors "
                         "skipped: served natively)\n",
                 (unsigned long long) (pool_bytes >> 20), o.pack.c_str(), load_s(), skip.size());
    mem_mark("the pack weights");

    auto& native_dense = state.native_dense.emplace();
    if (!o.native_dense_gguf.empty()) {
        if (!native_dense.load(o.native_dense_gguf, wt, err, o.native_ple_key)) {
            std::fprintf(stderr, "strata generate: native dense projections: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "strata generate: %zu native projection matrices, %.2f MiB of weights, in %.1f s\n",
                     native_dense.tensor_count(), (double) native_dense.weight_bytes() / (1024.0 * 1024.0), load_s());
    }
    // ---- THE LAYER SPLIT'S SPILL WALK, STEP 1: THE TRIM.  CUDA0 holds the whole dense set now; every later card is about to load a copy of it (3.5 GiB for IQ3_S), which on a
    // card that is short (two 8 GB cards: 6 of 6 starts failed in 0.2.10) is what leaves its expert cache and its prompt path no room.  A card that cannot afford the copy
    // beside its session, its head, its drafter and a working cache loads only the dense weights of its own layers instead (--trim-stage-weights, bit-exact in itself:
    // the cache just gets the room).  A card with room never reaches this; STRATA_STAGE_TRIM=0 or STRATA_SPILL_OFF=1 keeps the old copy.  CUDA0 stays whole under
    // `--layer-split auto` (its weights load before the split is known); it runs the card's share of layers the search gives it.
    if (multi_gpu && !trim_user_asked && !split_devs.empty() && std::getenv("STRATA_SPILL_OFF") == nullptr &&
        !(std::getenv("STRATA_STAGE_TRIM") != nullptr && std::string(std::getenv("STRATA_STAGE_TRIM")) == "0") && spill_discrete_gpu()) {
        strata::program::split_walk::Model wm;
        wm.dense_mib = (int64_t) ((pool_bytes + (o.native_dense_gguf.empty() ? 0 : native_dense.weight_bytes())) >> 20);
        const int ns_w = (int) split_devs.size() + 1;
        wm.session_mib = (int64_t) (strata::core::session_bytes(g, o.max_context, K, 0, (g.n_layers + ns_w - 1) / ns_w) >> 20);
        if (const strata::core::WeightRef* wo_w = wt.find("output.weight"); wo_w != nullptr && !o.native_head_gguf.empty())
            wm.head_mib = (int64_t) (((uint64_t) wo_w->ne1 * (uint64_t) (g.n_embd / 256) * 176ull) >> 20);   // Q5_K: 176 bytes per 256 values
        wm.drafter_mib = (!o.mtp.empty() || o.draft == "dflash2") ? mtp_drafter_mib : 0;
        wm.slot_mib = std::max<int64_t>(1, (int64_t) ((strata::kernels::cpu::expert_layout().max_blob + (1u << 20) - 1) >> 20));
        wm.reserve_mib = (o.vram_reserve_later_mib >= 0 ? o.vram_reserve_later_mib : o.vram_reserve_mib) + strata::program::stage_reserve::kWindowMib;
        for (size_t i = 0; i < split_devs.size(); ++i) {
            const strata::core::OnDevice on_w(split_devs[i]);
            size_t fb_w = 0, tb_w = 0;
            if (cudaMemGetInfo(&fb_w, &tb_w) != cudaSuccess) { (void) cudaGetLastError(); continue; }
            const bool last_w = i + 1 == split_devs.size();
            if (strata::program::split_walk::trim_needed((int64_t) (fb_w >> 20), wm, last_w)) {
                std::fprintf(stderr, "strata generate: short of GPU memory: CUDA%d has %.2f GiB free and a layer split card needs about %.2f GiB beside a full copy of the dense weights "
                                     "(%.2f GiB): each later card loads only the dense weights of its own layers (STRATA_STAGE_TRIM=0 keeps the copy)\n",
                             split_devs[i], (double) fb_w / 1073741824.0, (double) strata::program::split_walk::untrimmed_need_mib(wm, last_w) / 1024.0,
                             (double) wm.dense_mib / 1024.0);
                walk_trim = true;
                break;
            }
        }
        if (walk_trim && split_auto) late_weights = true;
    }
    // the stages' dense weights are trimmed to their own layers: asked for (an explicit split), or by the walk; under `auto` they load after the split search (late_weights)
    const bool later_trim = stage_trim || (walk_trim && !split_auto && !split_at.empty());

    strata::kernels::gr_set_fp32_activations(o.gr_fp32_activations);
    strata::kernels::gr_set_native_mmvf(o.gr_native_mmvf);
    // Plan v0.3 P3: the fused hyper-connection read rides the native (FP32-activation) contract; the per-stage
    // and dump measurements need the unfused layout of R, so they keep the old kernels.
    strata::core::layer_set_fast_attn(!o.no_fast_attn);
    strata::core::layer_set_publish_kernel(!o.no_publish_kernel);
    strata::core::layer_set_fused_gdn(!o.no_fused_gdn);
    strata::core::layer_set_fast_select(!o.no_fast_select);
    strata::core::layer_set_fused_gr(o.gr_native_mmvf && !o.no_fused_gr && !o.gpu_stages && o.dump_layers.empty() &&
                                     o.dump_halves.empty() && !o.stage_timing);
    strata::core::layer_set_native_bf16(o.native_bf16);
    strata::core::layer_set_native_flash_attn_short(o.native_flash_attn_short);
    strata::kernels::ple_set_native_bf16(o.native_bf16_extra);
    strata::kernels::shared_expert_set_native_bf16(o.native_bf16_extra);
    strata::kernels::native_moe_combine_set_enabled(o.native_moe_combine);
    strata::kernels::native_gdn_set_enabled(o.native_gdn);
    strata::kernels::native_router_set_enabled(o.native_router);
    strata::kernels::native_qsa_set_enabled(o.native_qsa);
    strata::kernels::native_qsa_indexer_set_enabled(o.native_qsa_indexer);
    strata::kernels::native_rope_set_enabled(o.native_rope);
    // The vision path: every rope kernel reads a cell's (t, h, w) from this table (strata/kernels/mrope.hpp).  It is
    // the identity until an image request, and it is set here, before any CUDA graph captures a rope kernel.
    int32_t* d_mrope = nullptr;
    auto& mrope_host = state.mrope_host.emplace();
    if (o.vision) {
        const int64_t cells = o.max_context + 64;
        mrope_host.resize((size_t) cells * 3);
        for (int64_t c = 0; c < cells; ++c)
            mrope_host[(size_t) c * 3] = mrope_host[(size_t) c * 3 + 1] = mrope_host[(size_t) c * 3 + 2] = (int32_t) c;
        if (cudaMalloc(&d_mrope, mrope_host.size() * sizeof(int32_t)) != cudaSuccess ||
            cudaMemcpy(d_mrope, mrope_host.data(), mrope_host.size() * sizeof(int32_t), cudaMemcpyHostToDevice) !=
                cudaSuccess) {
            std::fprintf(stderr, "strata generate: cannot allocate the image position table\n");
            return 1;
        }
        strata::kernels::mrope_table_set(d_mrope);
    }
    strata::kernels::ple_set_native_postops(o.native_ple_postops);
    // before session_init: every graph captured from here on has the vector's kernels where it applies
    auto& cvec_summary = state.cvec_summary.emplace("0");
    uint64_t cvec_digest = 0;   // a session file is bound to the loaded vector (0: none)
    if (!o.cvec_files.empty()) {
        std::string ce;
        if (!load_control_vectors(o, g, cvec_summary, cvec_digest, ce)) {
            std::fprintf(stderr, "strata generate: control vector: %s\n", ce.c_str());
            return 2;
        }
    }
    if (o.max_context < (int64_t) o.tokens.size() + o.max_new) {
        std::fprintf(stderr, "strata generate: --max-context %lld cannot hold %zu prompt + %lld new tokens\n",
                     (long long) o.max_context, o.tokens.size(), (long long) o.max_new);
        return 2;
    }

    auto& ss = state.ss.emplace();
    void* sbuf = nullptr;   // allocated after the layer-split search, sized to CUDA0's own layer range (the carve)
    // **THE ENGINE RAN ON THE LEGACY DEFAULT STREAM, WHICH ON WDDM IS THE SLOW PATH.**  All four session
    // calls - `session_capture`, `session_replay`, `session_token` and `session_loop` - were handed `nullptr`,
    // i.e. stream 0.  `bench/micro/kernel_costs.cu` measures what that costs: EVERY kernel it launches through
    // a wrapper comes back at 28-31 us REGARDLESS OF SIZE, `scale_inplace` on 2,048 floats and `silu_inplace`
    // on 10,240 floats being indistinguishable, which is a fixed per-launch cost and not execution.
    // `bench/micro/graph_node_cost.cu` measures the same kernels on a real stream at 3.63 us ungrapped and
    // 0.805 us inside a graph.  **That is an ~8x penalty on every launch in the engine.**
    cudaStream_t main_stream = nullptr;
    if (strata::core::create_qos_stream(&main_stream, strata::core::StreamQos::High) != cudaSuccess) {
        std::fprintf(stderr, "strata generate: cannot create the main stream\n");
        return 1;
    }
    void* const main_cs = (void*) main_stream;

    // ---- **THE HALF-LEVEL DUMP HAS TO BE ARMED BEFORE `session_capture`, AND THE LADDER MUST NOT BE.**  The
    // half copies are issued from inside `block_layer_pre`/`block_layer_post`, so they are only ever enqueued
    // while a graph is being CAPTURED - arming `ss.block.dump` afterwards would produce a file of zeros that
    // reads exactly like a wrong answer.  The ladder is the opposite: `session_loop` enqueues it per token on
    // the replay stream, so it must be armed after capture to stay out of the graph.
    const uint64_t half_stride = (uint64_t) 2 * g.n_embd + (uint64_t) 2 * g.hc +
                                 (uint64_t) g.n_head * g.head_dim +
                                 (uint64_t) 5 * g.n_head_kv * g.head_dim + 8;
    std::FILE* half_dump = nullptr;
    float* half_stage = nullptr;
    if (!o.dump_halves.empty()) {
        half_dump = std::fopen(o.dump_halves.c_str(), "wb");
        if (half_dump == nullptr) {
            std::fprintf(stderr, "strata generate: cannot write %s\n", o.dump_halves.c_str());
            return 1;
        }
        const size_t n = (size_t) g.n_layers * (size_t) half_stride;
        if (cudaHostAlloc((void**) &half_stage, n * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
            std::fprintf(stderr, "strata generate: cannot pin the half-dump staging buffer\n");
            return 1;
        }
        ss.block.dump = half_stage;
    }

    auto& db = state.db.emplace();
    if (strata::core::doorbell_init(g, K, db) == 0) {
        std::fprintf(stderr, "strata generate: doorbell_init failed\n");
        return 1;
    }
    ss.db = &db;

    // ================================ THE PLE ================================
    //
    // **ITS ABSENCE IS WHY GATE C1 FAILED** (LEDGER L123): layer 1 carries six `blk.1.ple_*` tensors, the whole
    // module was built and parity-tested, and nothing called it.  Everything below is construction - the table
    // is a mapping of the ORIGINAL second GGUF shard, the six weights are already loaded in the arena, and the
    // three buffers are the only allocation.
    auto wire_ple = [&](const strata::core::WeightTable& t) -> bool {
        return strata::program::ple_setup::wire_ple(t, ss, o.native_ple_key);
    };
    auto& ple_table = state.ple_table.emplace();
    bool ple_lock_by_policy = false;   // the table was locked in RAM by the residency policy (not by --ple-io ram): #4518 may give the lock back
    auto& ple_emb_host = state.ple_emb_host.emplace((size_t) strata::kernels::NG_N_EMBD);
    float* ple_emb_dev = nullptr;
    float* ple_scratch = nullptr;
    if (!o.ple_gguf.empty()) {
        strata::kernels::PleIoOptions pio;
        pio.mode = o.ple_io == "mmap" || o.ple_io == "ram" ? strata::kernels::PleIo::Mmap : strata::kernels::PleIo::Direct;
        pio.lock = o.ple_io == "ram";
        const auto tpl = Clock::now();
        pio.max_inflight = (uint32_t) o.ple_inflight;
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
        if (strata::core::rdna23_active_for(primary_device)) {
            if (const char* qd = std::getenv("STRATA_RDNA23_PLE_QD"); qd != nullptr && qd[0] != '\0') {
                const int v = std::atoi(qd);
                if (v >= 1 && v <= 1024) pio.max_inflight = (uint32_t) v;
            } else if (!o.ple_inflight_explicit && pio.max_inflight <= 16) {
                pio.max_inflight = 256;
            }
        }
#endif
        pio.cache_rows = (uint64_t) o.ple_row_cache;
        pio.io_thread = !o.ple_sync_submit;
        // Keep the SSD awake while rows are being asked for (PleReader::set_keepalive): some SSDs stall the first
        // reads 50-150 ms after ~250 ms without a command.  STRATA_SSD_KEEPALIVE = ms without a read before one
        // page is read anyway (default 100, 0 = off), STRATA_SSD_KEEPALIVE_WINDOW = seconds after the last row
        // request that this goes on (default 60; then the SSD may sleep until the next request).
        {
            const char* ka = std::getenv("STRATA_SSD_KEEPALIVE");
            const char* kw = std::getenv("STRATA_SSD_KEEPALIVE_WINDOW");
            pio.keepalive_ms = ka != nullptr && *ka ? std::clamp(std::atof(ka), 0.0, 10000.0) : 100.0;
            pio.keepalive_window_s = kw != nullptr && *kw ? std::clamp(std::atof(kw), 1.0, 86400.0) : 60.0;
            if (pio.mode != strata::kernels::PleIo::Direct || !pio.io_thread) pio.keepalive_ms = 0;
        }
        if (!ple_table.open(o.ple_gguf, err, pio)) {
            std::fprintf(stderr, "strata generate: %s\n", err.c_str());
            return 1;
        }
        // 0.2.7 (R9700 measurement): keep the table resident in RAM when the PC can afford it.  The rows of a
        // prompt token are random 90 B reads in a 28.8 GB table, so even a cached direct read pays ~100 us a
        // token and a mapped read pays a minor fault a row.  Measured on p620 (R9700, IQ3_S, 8K prompt, 24576
        // expert pairs of which 13207 resident): PLE block 845 ms direct / 451 ms mmap / 132 ms resident,
        // prompt 2125 / 2368 / 2611 tok/s, and the answer md5 was identical in all three.  The RAM cost is the
        // table itself; the policy needs 8 GiB of headroom on top of it (available_host_bytes accounts for
        // cgroups and --memory-limit-mib), an explicit --ple-io always wins, and STRATA_PLE_AUTO_RAM=0 turns it off.
        // The expert arena is filled AFTER this point and wants its own RAM (51 GiB for IQ3_S), so the table is admitted
        // only when RAM holds table + arena + headroom (strata/core/ple_residency.hpp).  Measured on the 64 GB RTX 5070 PC
        // (2026-10-26): table + 8 GiB alone admitted it, the table's lock took the lockable memory and the expert load
        // died with error 1453 (ERROR_WORKING_SET_QUOTA).
        bool ple_auto_ram = false;
        if (pio.mode == strata::kernels::PleIo::Direct && !o.ple_io_explicit) {
            const strata::kernels::PleIoOptions direct_pio = pio;
            const char* auto_ram = std::getenv("STRATA_PLE_AUTO_RAM");
            bool allowed = strata::core::ple_auto_ram_allowed(auto_ram, strata::qwen_defaults_026());
#if defined(__APPLE__)
            // Not on the Mac unless asked (STRATA_PLE_AUTO_RAM=1): unified memory with the experts mapped from the file cache.  M5 Max,
            // IQ3_S, 3 interleaved pairs: with the 26.8 GiB table locked, a cold 4K prompt after decode work is 10.6% slower (-10.7 -10.6
            // -10.0) than the same build with direct reads, the footprint is 42 GB against 15 and free memory dips to 19 GB against 46;
            // decode is the same (+0.2..0.6% median, inside the spread).  The Mac had direct reads until sample_host_memory learned
            // to read macOS RAM (the conversation cache fix), which let this policy fire there.
            if (!(auto_ram && std::string(auto_ram) == "1")) allowed = false;
#endif
            const uint64_t need = ple_table.table_bytes();
            const auto available = strata::core::available_host_bytes();
            uint64_t experts_ram = 0;   // every routed expert's blob, the arena the engine copies into RAM at start
            {
                const auto& elay = strata::kernels::cpu::expert_layout();
                for (int64_t l = 0; l < elay.n_layers; ++l)
                    experts_ram += elay.blob_bytes(l) * (uint64_t) elay.n_expert;
            }
#if defined(STRATA_WITH_LOOP) && !defined(_WIN32) && !defined(__APPLE__) && !defined(STRATA_GPU_METAL)   // STRATA_WITH_LOOP is defined by the q4_lite geometry only: every other build compiles the text it had
            {   // the owner's rule (12-04): RAM before the drive.  The RAM copy of the experts is only the complement of what the card's cache holds (pin_cache_complement), so the experts the
                // card will hold do not count against the table.  The cache is sized later: estimate it from the free VRAM now, less the reserve and 6 GiB for the trunk, the K/V, the drafter and
                // the graphs, and take 60 % of that; never below a quarter of the experts.  A wrong guess only shrinks the RAM copy (the soft mode reads the rest from the files), it never fails
                // a load.  Not on Windows (error 1453 on a locked table that took the lockable memory, 2026-10-26).
                size_t fb_p = 0, tb_p = 0;
                if (experts_ram > 0 && cudaMemGetInfo(&fb_p, &tb_p) == cudaSuccess) {
                    const uint64_t keep = (uint64_t) (std::max(o.vram_reserve_mib, 0) + 6144) << 20;
                    const uint64_t card_est = fb_p > keep ? (uint64_t) ((double) (fb_p - keep) * 0.6) : 0;
                    experts_ram = std::max<uint64_t>(experts_ram > card_est ? experts_ram - card_est : 0, experts_ram / 4);
                } else {
                    (void) cudaGetLastError();
                }
            }
#endif
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
            const bool rdna23_ram_guard = strata::core::rdna23_active_for(primary_device);
            // STRATA_HALO_Q4=1: on Strix Halo when all experts fit in the GPU carve-out/UMA without a duplicate host arena,
            // do not charge `experts_ram` against PLE admission (otherwise PLE falls back to random 4 KiB direct SSD reads).
            // On tight Windows RAM (< 48 GiB, e.g. 96/32 BIOS split), use unlocked mmap instead of VirtualLocking 11-22 GiB.
            bool halo_ple_unlocked_mmap = false;
            if (strata::core::halo_q4_active()) {
                const uint64_t gpu_free_ple = strata::core::device_free_bytes();
                const bool experts_in_carveout = o.mmap_experts ||
                    (!multi_gpu && o.no_prefill_borrow && o.shared_expert_arena.empty() &&
                     experts_ram > 0 && experts_ram + (16ull << 30) <= gpu_free_ple);
                if (experts_in_carveout) experts_ram = 0;
#if defined(_WIN32)
                const uint64_t host_tot_ple = strata::platform::total_physical_memory();
                if (host_tot_ple > 0 && host_tot_ple < (48ull << 30)) halo_ple_unlocked_mmap = true;
#endif
            }
#else
            constexpr bool rdna23_ram_guard = false;
            const bool halo_ple_unlocked_mmap = false;
#endif
            if (rdna23_ram_guard && allowed && need > 0 && available.has_value() && *available < (72ull << 30) &&
                need + experts_ram + (20ull << 30) > *available) {
                if (need + experts_ram + (14ull << 30) > *available) {
                    std::fprintf(stderr, "strata generate: --ple-io direct kept under STRATA_RDNA23=1 "
                                         "(table %.1f GiB + experts %.1f GiB + 14.0 GiB headroom > %.1f GiB available; "
                                         "preserves >= 14 GiB MemAvailable)\n",
                                 (double) need / (1ull << 30), (double) experts_ram / (1ull << 30),
                                 (double) *available / (1ull << 30));
                } else {
                    ple_table.close();
                    pio.mode = strata::kernels::PleIo::Mmap;
                    pio.lock = false;
                    pio.keepalive_ms = 0;
                    std::string ram_err;
                    if (ple_table.open(o.ple_gguf, ram_err, pio)) {
                        ple_auto_ram = true;
                        ple_lock_by_policy = ple_table.locked();
                        std::fprintf(stderr, "strata generate: --ple-io mmap (unlocked) chosen for 60 GiB host under STRATA_RDNA23=1 "
                                             "(table %.1f GiB + experts %.1f GiB <= %.1f GiB available - 14.0 GiB; avoids mlock/swap pressure)\n",
                                     (double) need / (1ull << 30), (double) experts_ram / (1ull << 30),
                                     (double) *available / (1ull << 30));
                    } else {
                        std::fprintf(stderr, "strata generate: unlocked mmap PLE table failed (%s); keeping direct reads\n",
                                     ram_err.c_str());
                        pio = direct_pio;
                        if (!ple_table.open(o.ple_gguf, err, pio)) {
                            std::fprintf(stderr, "strata generate: %s\n", err.c_str());
                            return 1;
                        }
                    }
                }
            } else if (allowed && need > 0 && strata::core::ple_resident_admit(available, need, experts_ram, 8ull << 30)) {
                ple_table.close();
                pio.mode = strata::kernels::PleIo::Mmap;
                pio.lock = !halo_ple_unlocked_mmap;
                pio.keepalive_ms = 0;
                std::string ram_err;
                if (ple_table.open(o.ple_gguf, ram_err, pio)) {
                    ple_auto_ram = true;
                    ple_lock_by_policy = ple_table.locked();
                    std::fprintf(stderr, "strata generate: --ple-io %s chosen by the residency policy (the table is "
                                         "%.1f GiB, the expert arena still to fill %.1f GiB and %.1f GiB of RAM is available; "
                                         "STRATA_PLE_AUTO_RAM=0 keeps the direct reads, --ple-io direct forces them)\n",
                                 pio.lock ? "ram" : "mmap (unlocked, STRATA_HALO_Q4=1)",
                                 (double) need / (1ull << 30), (double) experts_ram / (1ull << 30),
                                 (double) *available / (1ull << 30));
                } else {
                    // Back to what was asked for; a table that cannot be mapped must not stop the engine.
                    std::fprintf(stderr, "strata generate: resident PLE table failed (%s); keeping direct reads\n",
                                 ram_err.c_str());
                    pio = direct_pio;
                    if (!ple_table.open(o.ple_gguf, err, pio)) {
                        std::fprintf(stderr, "strata generate: %s\n", err.c_str());
                        return 1;
                    }
                }
            }
        }
        // Recommend, never force: when the default direct reads measure slow, switch to the mapped reads (40-100x
        // faster on the reporters' drives); an explicit --ple-io direct is kept and only warned about.
        if (pio.mode == strata::kernels::PleIo::Direct && std::getenv("STRATA_PLE_PROBE") == nullptr) {
            constexpr double kSlowRowsPerS = 15000.0;   // ~60 MB/s of 4 KiB pages; a healthy NVMe is >100k
            const double rps = ple_direct_rows_per_s(ple_table);
            if (rps >= kSlowRowsPerS)
                std::fprintf(stderr, "strata generate: PLE direct read probe: %.0f rows/s (fine)\n", rps);
            if (rps > 0 && rps < kSlowRowsPerS) {
                // #1984 #1971 #2040: on no platform is the switch made on its own.  Windows: the mapped reads stalled prompts (the first chunk waits for 16 serial page faults
                // a token from a cold table with no progress mark).  Linux SATA SSD: the 15K rows/s bar is NVMe-calibrated, a SATA SSD
                // tops out at 10-14K with direct's 16 reads in flight and mapped reads were 7x slower.  The switch is only made when asked for
                // (STRATA_PLE_AUTO_MMAP=1, the 0.1.42 behaviour); otherwise the slow probe warns and direct is kept.
                bool auto_mmap = !o.ple_io_explicit;
                if (const char* am = std::getenv("STRATA_PLE_AUTO_MMAP"); am == nullptr || std::atoi(am) == 0) auto_mmap = false;
                if (auto_mmap) {
                    std::fprintf(stderr, "strata generate: --ple-io direct measures slow here (%.0f rows/s, about %.0f MB/s of "
                                         "random 4 KiB reads): using --ple-io mmap instead (the OS file cache holds the pages; "
                                         "--ple-io direct forces the old mode, --ple-io ram keeps the table in RAM)\n",
                                 rps, rps * 4096.0 / 1e6);
                    ple_table.close();
                    pio.mode = strata::kernels::PleIo::Mmap;
                    pio.keepalive_ms = 0;
                    if (!ple_table.open(o.ple_gguf, err, pio)) {
                        std::fprintf(stderr, "strata generate: %s\n", err.c_str());
                        return 1;
                    }
                } else {
                    std::fprintf(stderr, "strata generate: WARNING: --ple-io direct measures slow here (%.0f rows/s, about %.0f "
                                         "MB/s of random 4 KiB reads): a prompt can spend minutes reading layer 1 and trip the "
                                         "stall watchdog (#1425, #1629). --ple-io mmap was 40-100x faster on some DRAM-less NVMe drives but 7x slower on a SATA SSD (#2040), so it is not chosen for you; "
                                         "--ple-io ram needs the RAM for the table%s\n", rps, rps * 4096.0 / 1e6,
                                 o.ple_io_explicit ? "" : " (kept direct: pass --ple-io mmap or --ple-io ram to change it; in a config file's \"args\" they are two entries: \"--ple-io\", \"mmap\")");
                }
            }
        }
#if !defined(_WIN32)
        if (pio.mode == strata::kernels::PleIo::Direct) {
            // #605: --ple-io direct's random reads (up to --ple-inflight at once) are for SSDs; a rotational disk
            // can take longer than the stall watchdog's 60 s for one prompt chunk's rows.  Recommended, not forced.
            std::string dev;
            if (!under_wddm() && on_rotational_disk(o.ple_gguf, dev) == 1)   // (WSL's virtual disk says rotational)
                std::fprintf(stderr, "strata generate: WARNING: the n-gram table (%s) is on a rotational disk (%s): "
                                     "--ple-io direct reads it at random and can stall a prompt for minutes (#605). "
                                     "--ple-io ram (it then needs RAM for the table) or the model on an SSD is "
                                     "recommended\n", o.ple_gguf.c_str(), dev.c_str());
        }
#endif
        // the memory guard credits the process's own mapped file pages back only when they are not locked (conversation_memory.hpp)
        strata::core::set_locked_own_file_bytes(ple_table.locked() ? ple_table.table_bytes() : 0);
        if (pio.lock)
            std::fprintf(stderr, "strata generate: PLE table %s (%s) in %.1f s\n",
                         ple_table.locked() ? "locked in RAM" : "loaded (not locked)",
                         ple_auto_ram ? "--ple-io ram chosen by the residency policy" : "--ple-io ram",
                         std::chrono::duration<double>(Clock::now() - tpl).count());
        if (pio.keepalive_ms > 0)
            std::fprintf(stderr, "strata generate: the SSD is kept awake while rows are read: one page of the table after "
                                 "%.0f ms without a read, until %.0f s after the last request "
                                 "(STRATA_SSD_KEEPALIVE=0 turns it off)\n", pio.keepalive_ms, pio.keepalive_window_s);
        else if (pio.mode == strata::kernels::PleIo::Direct)
            std::fprintf(stderr, "strata generate: SSD keep-alive off: the SSD may fall asleep between reads\n");
        if (!wire_ple(wt)) return 1;
        ss.ple.consts = ple_consts_run;
        for (int h = 0; h < strata::kernels::PLE_N_HEADS; ++h) {   // the hash may only reach rows the table has
            if (ple_consts_run.offset[h] + ple_consts_run.vocab[h] > ple_table.rows()) {
                std::fprintf(stderr, "strata generate: PLE head %d reaches row %llu but the table has %llu rows (the model file's hash constants do not fit its PLE table)\n",
                             h, (unsigned long long) (ple_consts_run.offset[h] + ple_consts_run.vocab[h]), (unsigned long long) ple_table.rows());
                return 1;
            }
        }
        if (o.ple_delay_us > 0) ple_table.set_injected_delay_us(o.ple_delay_us);
        ss.ple.table = &ple_table;
        ss.ple.token = &ss.ple_token;
        ss.ple.prev = ss.ple_prev;
        // `ss.ple.hist` and the ready() check wait for `session_init`, which carves the history - the session is
        // now allocated after the layer-split search (see the carve), and the wiring lands there
        ss.ple.emb_host = ple_emb_host.data();
        if (cudaMalloc((void**) &ple_emb_dev, (size_t) strata::kernels::NG_N_EMBD * 4) != cudaSuccess ||
            cudaMalloc((void**) &ple_scratch, strata::core::ple_run_scratch_bytes()) != cudaSuccess) {
            std::fprintf(stderr, "strata generate: the PLE buffers failed\n");
            return 1;
        }
        ss.ple.emb_dev = ple_emb_dev;
        ss.ple.scratch = ple_scratch;
    } else {
        std::fprintf(stderr,
                     "strata generate: PLE OFF by explicit --no-ple diagnostic request.\n"
                     "  The tokens below are NOT this model's; this is only useful for A/B measurement.\n");
    }

    float* d_parts = nullptr;
    if (cudaMalloc(&d_parts, (size_t) K * g.n_embd * 4) != cudaSuccess ||
        cudaMemset(d_parts, 0, (size_t) K * g.n_embd * 4) != cudaSuccess) {
        std::fprintf(stderr, "strata generate: the parts buffer failed\n");
        return 1;
    }

    // ---- --split-skip-if-fits: before any later stage loads, does CUDA0 alone hold every profiled pair?  What it
    // still has to allocate on one GPU is the whole session (the KV of every layer), the drafter and the head
    // (kDrafterMib below), the verify windows and the reserve; the prompt path borrows from the cache.  If the
    // profile's pairs fit in what is left, a split would only add the hand-offs: run on CUDA0 alone.
    if (multi_gpu && split_auto && o.split_skip_if_fits) {
        std::vector<std::pair<int32_t, int32_t>> prof;
        int64_t pslots = 0;
        std::string perr;
        const bool remote = o.expert_cache_remote[0] > 0 || o.expert_cache_remote[1] > 0 || o.expert_cache_remote[2] > 0;
        if (remote || o.expert_profile.empty() ||
            !strata::core::read_expert_profile(o.expert_profile, g.n_layers, g.n_expert, prof, pslots, perr)) {
            std::fprintf(stderr, "strata generate: --split-skip-if-fits: %s; the split stays\n",
                         remote ? "remote expert caches are in use" : perr.empty() ? "no expert profile" : perr.c_str());
        } else {
            const auto& lay = strata::kernels::cpu::expert_layout();
            int64_t pairs_bytes = 0;
            for (const auto& pr : prof)
                pairs_bytes += native_pack ? strata::core::ExpertCache::slot_stride((int64_t) nib::slot_bytes(pr.first), slot_guard)
                                           : (int64_t) lay.max_blob;
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            const int64_t session = (int64_t) strata::core::session_bytes(g, o.max_context, K, 0, g.n_layers);
            const int64_t held_back = session + (((int64_t) o.vram_reserve_mib + mtp_drafter_mib + 96) << 20);   // + drafter/head, windows
            const int64_t room = (int64_t) fb - held_back;
            cudaDeviceProp dp{};
            cudaGetDeviceProperties(&dp, 0);
            if (pairs_bytes <= room) {
                std::fprintf(stderr, "strata generate: layer split skipped (--split-skip-if-fits): CUDA0 (%s) holds all "
                                     "%zu profiled pairs (%.2f GiB) with the session (%.2f GiB, %lld-token context), "
                                     "the drafter and the reserve: %.2f GiB free, %.2f GiB to spare - one GPU\n",
                             dp.name, prof.size(), (double) pairs_bytes / 1073741824.0, (double) session / 1073741824.0,
                             (long long) o.max_context, (double) fb / 1073741824.0,
                             (double) (room - pairs_bytes) / 1073741824.0);
                multi_gpu = false;
                split_auto = false;
                split_devs.clear();
                split_at.clear();
                o.layer_split.clear();
            } else {
                std::fprintf(stderr, "strata generate: --split-skip-if-fits: CUDA0 (%s) would hold only %.2f of the "
                                     "profile's %.2f GiB (%.2f GiB free, %.2f GiB for the session, drafter and "
                                     "reserve): the split stays\n", dp.name,
                             (double) std::max<int64_t>(room, 0) / 1073741824.0, (double) pairs_bytes / 1073741824.0,
                             (double) fb / 1073741824.0, (double) held_back / 1073741824.0);
            }
        }
    }
    strata::core::Verifier::set_commit_async(!multi_gpu);   // see Verifier::set_commit_async
    // --draft-fallback none: the MTP layer is not loaded and every "is there an MTP" test below sees --mtp as absent; DFlash2 drafts alone.  The draft
    // vocabulary file is taken from the --mtp directory first.  Anything DFlash2 cannot do here is an error at start (below), never a silent MTP.
    bool df2_solo = false;
    auto& df2_vocab_file = state.df2_vocab_file.emplace();
    if (o.draft == "dflash2" && o.draft_auto && o.draft_fallback == "none") {
        std::fprintf(stderr, "strata generate: --draft auto keeps both drafters (a request picks one); --draft-fallback none is for --draft dflash2\n");
        return 2;
    }
    if (o.draft == "dflash2" && !o.draft_auto && o.draft_fallback != "mtp") {   // (unset or none)
        const bool native_head = strata::core::Dflash2Drafter::head_native();
        if ((!native_head && (o.mtp.empty() && o.mtp_draft_vocab.empty())) || o.spec < 2 || o.draft_model.empty()) {   // --mtp-draft-vocab FILE (or STRATA_DF2_HEAD=native) needs no MTP folder
            std::fprintf(stderr, "strata generate: --draft dflash2 drafts without the MTP layer (--draft-fallback mtp loads it too) and needs --draft-model PACK, --spec 2 or more and --mtp-draft-vocab FILE (or --mtp DIR, for DIR/draft_vocab.bin)\n");
            return 2;
        }
        if (!strata::core::Dflash2Drafter::head_native()) {   // without the vocabulary subset the DFlash2 would run its head over all of the target's rows (+0.7 ms a round measured on Metal) without a word.
            // Metal alone has a packaged default subset to fall back to (the Mac's MTP folder is empty by design); everywhere else a missing file is the error.
            std::string packaged;
            bool whole_head_ok = false;
#if defined(STRATA_GPU_METAL)
            packaged = strata::metal_engine::draft_vocab_default();
            whole_head_ok = strata::metal_engine::draft_vocab_whole_head();
#endif
            const strata::spec::Df2Vocab dv = strata::spec::df2_vocab_resolve(o.mtp, o.mtp_draft_vocab, packaged, whole_head_ok, [](const std::string& p) {
                std::error_code vec;
                return std::filesystem::exists(p, vec);
            });
            if (!dv.ok) {
                std::fprintf(stderr, "strata generate: %s\n", dv.why.c_str());
                return 2;
            }
            if (dv.packaged) std::fprintf(stderr, "strata generate: --draft dflash2: no draft vocabulary in the MTP folder: using the packaged default subset %s\n", dv.path.c_str());
            df2_vocab_file = dv.path;
        }
        o.mtp.clear();
        df2_solo = true;
    }
    // --pipeline-windows (opt-in): one conversation's windows with the two stages of a layer split overlapped.  Decided
    // here, before any stage sizes its expert cache (the second verifier per stage and the snapshots are allocated
    // after the caches, so their room is kept out of them).  What it does not support turns it off, said once.
    // 0.1.43: not asked for (-1) = on (2) for gfx12 layer splits of three or more stages, where it was measured (4x R9700);
    // with two stages it loses (the drafter's chain shares the last card with its window).  STRATA_PIPELINE_AUTO=0 keeps
    // it off, --pipeline-windows N asks for it as before.  Anything it does not support leaves it off, said nothing.
    // 0.1.44: the drafter can sit on the first stage's card (see mtp_first below) when its draft head is the subset file: the main head
    // stays on the last card and only the subset's rows are copied over once
    const bool mtp_first_ok = [&] {
        if (o.mtp.empty() || o.spec < 2) return false;
        if (const char* fh = std::getenv("STRATA_MTP_FULL_HEAD"); fh != nullptr && fh[0] == '1') return false;
        std::error_code ec;
        return o.mtp_draft_vocab.empty() ? std::filesystem::exists(std::filesystem::path(o.mtp) / "draft_vocab.bin", ec)
                                         : std::filesystem::exists(o.mtp_draft_vocab, ec);
    }();
    // --batch with the solo path pipelined (opt-in, STRATA_PW_WITH_BATCH=1).  With slots, a request that is alone runs the solo
    // path (GEN, with drafts; serve/server.py goes back to it when a slot is left alone, #857), and that path can keep
    // --pipeline-windows: both parities' verifiers share the stage's session (ver_b.init(.., gs.ss, ..)), so when the solo
    // request is STOPped for a newcomer, copy_to_slot reads a whole state from `ss` after the pipeline has drained.  Batch
    // windows never use the second verifiers.  With --batch-mtp the slot drafters go where the solo drafter is: the first
    // stage's card when mtp_first (they share its weights and draft head, and copy the last stage's rows over as it does).
    // Without this, --batch turns --pipeline-windows off and a request alone loses its overlap (2x RX 6900 XT, IQ3_S, 0.1.45:
    // 75 -> 66.5 tok/s at 32K with "parallel": 2).
    const bool pw_with_batch = [] {
        const char* e = std::getenv("STRATA_PW_WITH_BATCH");
        return e != nullptr && e[0] == '1';
    }();
    const bool batch_blocks_pw = o.batch != 0 && !pw_with_batch;
    const bool pw_auto = o.pipeline_windows < 0;
    if (pw_auto) {
        static const char* ae = std::getenv("STRATA_PIPELINE_AUTO");
        static const char* am = std::getenv("STRATA_PIPELINE_AUTO_MIN_STAGES");
        // two stages pay off only with the drafter on the first card (0.1.44, mtp_first): its chain no longer shares the last card with the window
        const size_t min_st = am != nullptr ? (size_t) std::max(2, std::atoi(am))
                                            : (mtp_first_ok && mtp_first_default_on() ? 2 : 3);
        bool on = o.serve && multi_gpu && !split_same && split_devs.size() + 1 >= min_st && !(ae != nullptr && std::atoi(ae) == 0);
#if defined(STRATA_USE_HIP)
        on = on && decode_defaults_arch_ok();
#else
        on = false;
#endif
        const bool helpers_a = o.expert_cache_remote[0] > 0 || o.expert_cache_remote[1] > 0 || o.expert_cache_remote[2] > 0;
        if (on && o.draft == "dflash2" && !o.draft_auto && o.draft_fallback != "mtp")
            std::fprintf(stderr, "strata generate: --pipeline-windows is off by default here: DFlash2 drafts from the finished window's taps on "
                                 "every stage (--draft mtp keeps the pipeline)\n");
        on = on && !o.mtp.empty() && o.spec >= 2 && !batch_blocks_pw && o.peer_device < 0 && !helpers_a && !o.adapt_async &&
             !(o.draft == "dflash2" && !o.draft_auto && o.draft_fallback != "mtp");
        o.pipeline_windows = on ? 2 : 0;
        if (on)
            std::fprintf(stderr, "strata generate: --pipeline-windows 2 is on by default for a layer split of %zu stages "
                                 "(--pipeline-windows 0 or STRATA_PIPELINE_AUTO=0 turns it off)\n", split_devs.size() + 1);
    }
    if (o.pipeline_windows > 0) {
        const bool helpers = o.expert_cache_remote[0] > 0 || o.expert_cache_remote[1] > 0 || o.expert_cache_remote[2] > 0;
        const char* off = !o.serve ? "it needs --serve"
                        : split_same ? "it needs each stage of the layer split on its own GPU"
                        : !multi_gpu ? "it needs a layer split on two GPUs"
                        : split_devs.empty() ? "it needs a layer split into two or more stages"
                        : split_devs.size() > 1 && o.pipeline_windows == 1 ? "--pipeline-windows 1 needs exactly two stages"
                        : split_devs.size() > 1 && o.adapt_async ? "not with --adapt-async on three or more stages"
                        : o.draft == "dflash2" && !o.draft_auto && o.draft_fallback != "mtp"
                              ? "DFlash2 drafts from the finished window's taps on every stage, so the next window's drafts cannot exist while this one still runs (the speculative window the MTP's chain makes has no DFlash2 counterpart; see RESULTS-DF2MGPU.md)"
                        : o.mtp.empty() || o.spec < 2 ? "it needs the MTP drafter (--mtp, --spec)"
                        : batch_blocks_pw ? "not with --batch slots (STRATA_PW_WITH_BATCH=1 keeps it for the solo path)"
                        : o.peer_device >= 1 ? "not with --peer-device"
                        : helpers ? "not with the helper caches (--expert-cache-device1..3, --remote-expert-opt)"
#ifdef STRATA_WITH_LOOP
                        : strata::kernels::loop_adapter().loaded() ? "not with --loop-adapter (a cut inside the recurrent core visits the stages in turn)"
#endif
                        : nullptr;
        if (off != nullptr) {
            std::fprintf(stderr, "strata generate: --pipeline-windows %d is off: %s\n", o.pipeline_windows, off);
            o.pipeline_windows = 0;
        } else if (o.batch != 0) {
            std::fprintf(stderr, "strata generate: --pipeline-windows %d stays on for the solo path beside %d batch slots "
                                 "(STRATA_PW_WITH_BATCH=1); batch windows run without it\n", o.pipeline_windows, o.batch);
        } else if (!pw_auto && o.pipeline_windows >= 2 && split_devs.size() == 1) {
            // #2637: the default (above) takes two stages only with the draft layer on the first card (mtp_first); asked for by
            // hand it was taken without a word.  Recommend, never force: it stays on as asked, and the line says what it costs.
            const char* e0 = std::getenv("STRATA_MTP_STAGE0");
            const bool first_card = mtp_first_ok && (e0 != nullptr ? std::atoi(e0) != 0 : mtp_first_default_on());
            if (!first_card)
                std::fprintf(stderr, "strata generate: note: --pipeline-windows %d on a layer split of two stages without the draft layer "
                                     "on the first card (%s): the draft chain then shares the last card with its window and the "
                                     "pipeline lost to the serial loop on 2x R9700 before 0.1.44 (docs/MULTI_GPU.md); kept as asked, "
                                     "--pipeline-windows 0 turns it off\n", o.pipeline_windows,
                             !mtp_first_ok ? "it needs --mtp with --spec 2 or more and the draft head's subset file (draft_vocab.bin)"
                                           : "STRATA_MTP_STAGE0=1 asks for it");
        }
    }
    // ---- layer split across GPUs: each later stage's own copy of the dense weights, its session and (the last) the
    // head, made on its device before the host arena is mapped (as the drafter below, for the same WDDM reason)
    auto& stages = state.stages.emplace();
    // One stage's dense weights on its device (the caller has made it current): `trim` = only layers [lb, le).
    auto load_stage_weights = [&](GpuStage& st, int64_t lb, int64_t le, bool trim) -> bool {
        std::set<std::string> skip_s = skip_base;
        uint64_t pool_s = pool_bytes;
        if (trim) {
            add_foreign(lb, le, skip_s, false);
            strata::core::NativeDense::set_layer_range((int) lb, (int) le);
            if (!strata::core::WeightTable::pool_bytes(o.pack, pool_s, err, &skip_s)) {
                std::fprintf(stderr, "strata generate: %s\n", err.c_str());
                return false;
            }
            std::fprintf(stderr, "strata generate: layer split: CUDA%d loads the dense weights of layers %lld-%lld only\n",
                         st.dev, (long long) lb, (long long) le - 1);
        } else {
            skip_s = skip;
        }
        void* arena_s = nullptr;
        if (cudaMalloc(&arena_s, pool_s) != cudaSuccess ||
            !st.wt.load(o.pack, arena_s, pool_s, err, skip_s.empty() ? nullptr : &skip_s)) {
            cudaGetLastError();
            size_t free_b = 0, total_b = 0;   // #486: what that card had free
            cudaMemGetInfo(&free_b, &total_b);
            std::fprintf(stderr, "strata generate: layer split, CUDA%d weights: %s (%llu MiB needed, %llu MiB of %llu "
                                 "MiB free on that card)\n", st.dev,
                         err.empty() ? "the weight arena does not fit" : err.c_str(),
                         (unsigned long long) (pool_s >> 20), (unsigned long long) (free_b >> 20),
                         (unsigned long long) (total_b >> 20));
            {   // #3797: every card of the run, and who else is on it
                std::vector<int> report_devs;
                int cur = 0;
                if (cudaGetDevice(&cur) == cudaSuccess) report_devs.push_back(cur); else (void) cudaGetLastError();
                for (const int d : split_devs) report_devs.push_back(d);
                print_startup_gpu_report(report_devs);
            }
            return false;
        }
        st.arena = arena_s;
        st.arena_bytes = pool_bytes;
        if (!o.native_dense_gguf.empty() && !st.dense.load(o.native_dense_gguf, st.wt, err, o.native_ple_key)) {
            std::fprintf(stderr, "strata generate: layer split, CUDA%d native dense projections: %s\n", st.dev,
                         err.c_str());
            return false;
        }
        return true;
    };
    for (size_t i = 0; multi_gpu && i < split_devs.size(); ++i) {
        stages.push_back(std::make_unique<GpuStage>());
        GpuStage& st = *stages.back();
        st.dev = split_devs[i];
        double free_gib = 0;
        if (!strata::core::RemoteExperts::preflight(st.dev, free_gib, err)) {
            std::fprintf(stderr, "strata generate: %s\n", err.c_str());
            return 1;
        }
        const strata::core::OnDevice on(st.dev);
        // Later stages' weights load here (0.1.39), except `--layer-split auto` with the trim asked: those load after
        // the split search (see late_weights), so `auto` can trim them too.
        if (!late_weights) {
            const int64_t lb = later_trim ? split_at[i] : 0;
            const int64_t le = later_trim ? (i + 1 < split_at.size() ? split_at[i + 1] : g.n_layers) : 0;
            if (!load_stage_weights(st, lb, le, later_trim)) return 1;
        }
        // THE SESSION AND THE HEAD WAIT FOR THE SPLIT SEARCH.  `session_bytes` prices a stage's session by its
        // LAYER RANGE (the carve - every stage used to hold all 48 layers' state whatever it ran), so the
        // sessions are allocated after the search below has set `st.lb`/`st.le`; the last stage's head follows.
        if (strata::core::create_qos_stream(&st.stream, strata::core::StreamQos::High) != cudaSuccess ||
            strata::core::create_qos_stream(&st.adapt_stream, strata::core::StreamQos::Low) != cudaSuccess ||
            cudaEventCreateWithFlags(&st.adapt_ev, cudaEventDisableTiming) != cudaSuccess) {
            std::fprintf(stderr, "strata generate: layer split, CUDA%d: its streams failed\n", st.dev);
            return 1;
        }
        // a control vector (the speed projection): its tables on this device too - the stage's layers apply it here
        if (!strata::kernels::cvec_replicate(err)) {
            std::fprintf(stderr, "strata generate: layer split, CUDA%d: %s\n", st.dev, err.c_str());
            return 1;
        }
#ifdef STRATA_WITH_LOOP
        if (strata::kernels::loop_adapter().loaded() && !strata::kernels::loop_adapter_replicate(err)) {
            std::fprintf(stderr, "strata generate: layer split, CUDA%d: %s\n", st.dev, err.c_str());
            return 1;
        }
#endif
        // --vision: this device's image-position table (the identity until a picture request), read by every rope
        // kernel its stage runs - set before any of its graphs is captured
        if (o.vision) {
            if (cudaMalloc(&st.mrope, mrope_host.size() * sizeof(int32_t)) != cudaSuccess ||
                cudaMemcpy(st.mrope, mrope_host.data(), mrope_host.size() * sizeof(int32_t), cudaMemcpyHostToDevice) !=
                    cudaSuccess) {
                std::fprintf(stderr, "strata generate: layer split, CUDA%d: the image position table failed\n", st.dev);
                return 1;
            }
            strata::kernels::mrope_table_set(st.mrope);
        }
        // its own PCIe share of the missed experts (the same rule as CUDA0's above: its link is probed).  A given
        // --pcie-frac is every stage's share and skips these probes (pcie_given); there is no per-stage setting yet.
        st.pcie_frac = o.pcie_frac;
        if (!pcie_given && native_pack) {
            std::string bursts;
            const double bw = probe_pcie_h2d_gbps(&bursts);
            if (bw > 0.0) st.pcie_frac = pcie_frac_for_gbps(bw, 0.55);
            st.link_gbps = bw;
            std::fprintf(stderr, "strata generate: layer split: CUDA%d PCIe probe %.1f GB/s (best of %s) -> pcie_frac "
                                 "%.2f\n", st.dev, bw, bursts.c_str(), st.pcie_frac);
        }
        if (!late_weights) {
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            std::fprintf(stderr, "strata generate: layer split: CUDA%d holds its weights; %.2f GiB free (its session "
                                 "follows the split search)\n", st.dev, (double) fb / 1073741824.0);
        }
    }
    GpuStage* const last_st = stages.empty() ? nullptr : stages.back().get();
    // 0.1.44: the drafter on the FIRST stage's card, for a two-stage pipelined decode.  Its chain then runs while that card is idle
    // (stage 0 has finished the window the chain follows), not beside the last stage's window on the last card, where the two
    // streams share the card and each takes ~2x as long (stage-1 window 11 -> 25 ms, chain 7 -> 21 ms, 2x R9700).  The chain's
    // source rows are copied over once per chain (stage_source_R), the draft head's rows once at load.
    const bool mtp_first = [&] {
        if (!mtp_first_ok || o.pipeline_windows < 2 || stages.empty() || batch_blocks_pw) return false;
        const char* e = std::getenv("STRATA_MTP_STAGE0");
        if (e != nullptr) return std::atoi(e) != 0;   // 0 keeps the drafter on the last card, 1 asks for the first
        return mtp_first_default_on();
    }();
    // DFlash2 on a layer split: its card is the LAST stage's by default (the head rows, the embedding path and the Main role are there; only the
    // earlier stages' taps cross, a few KB a window), or the FIRST stage's with STRATA_DF2_STAGE=first (a measurement seam, not a default).
    const bool df2_first = [&] {
        if (!multi_gpu || stages.empty() || o.draft != "dflash2" || o.draft_auto) return false;
        const char* e = std::getenv("STRATA_DF2_STAGE");
        return e != nullptr && std::string(e) == "first";
    }();

    auto& profile = state.profile.emplace();
    if (!o.expert_profile.empty()) {
        int64_t pslots = 0;
        if (!strata::core::read_expert_profile(o.expert_profile, g.n_layers, g.n_expert, profile, pslots, err)) {
            std::fprintf(stderr, "strata generate: %s\n", err.c_str());
            return 1;
        }
        // An explicit number truncates the ranked list ("what would 2,000 slots give" without rebuilding the
        // file).  `--expert-cache 0` used to take the count the profile was built for; the profile now ranks
        // every pair (issue #46: a card that holds more than the old 8,000 used to stop there), so it means auto.
        if (o.expert_cache == 0) o.expert_cache = -1;
        // Multi-GPU: STRATA_PEER_HOT=<f> gives the peer card a share f of the HOT pairs, so both cards
        // compute routed experts every layer (the primary alone did ~25 of ~30 per layer-window).  Of the first
        // STRATA_PEER_HOT_AT (default 8700, ~ the primary's slots) ranks, every pair with floor((r+1)f) > floor(rf)
        // moves to just after that point: the primary fills past them, the peer (which takes what the primary does
        // not hold, in order) gets them first.
        if (o.peer_device >= 1) {   // default 0.45 (measured: 0.3-0.6 all better than 0; 0 = off, e.g. for the gate)
            const char* ph = std::getenv("STRATA_PEER_HOT");
            const double f = ph ? std::atof(ph) : 0.45;
            const char* pa = std::getenv("STRATA_PEER_HOT_AT");
            const size_t at = std::min(profile.size(), (size_t) (pa ? std::atoll(pa) : 8700));
            if (f > 0.0 && f < 1.0 && at > 0) {
                std::vector<std::pair<int32_t, int32_t>> keep, moved;
                for (size_t r = 0; r < at; ++r) {
                    const bool to_peer = (int64_t) ((double) (r + 1) * f) > (int64_t) ((double) r * f);
                    (to_peer ? moved : keep).push_back(profile[r]);
                }
                const size_t n_moved = moved.size();
                // the primary's share continues with the ranks after `at` until it is full; then the moved ones
                std::vector<std::pair<int32_t, int32_t>> out;
                out.reserve(profile.size());
                out.insert(out.end(), keep.begin(), keep.end());
                const size_t fill = std::min(profile.size(), at + n_moved);   // what the primary still takes
                out.insert(out.end(), profile.begin() + (long) at, profile.begin() + (long) fill);
                out.insert(out.end(), moved.begin(), moved.end());
                out.insert(out.end(), profile.begin() + (long) fill, profile.end());
                profile.swap(out);
                std::fprintf(stderr, "strata generate: STRATA_PEER_HOT %.2f: %zu of the first %zu ranked pairs moved "
                                     "behind rank %zu (the peer's)\n", f, n_moved, at, fill);
            }
        }
        std::fprintf(stderr, "strata generate: profile %s: %zu ranked pairs, built for %lld slots\n",
                     o.expert_profile.c_str(), profile.size(), (long long) pslots);
    }
    // #477: the whole ranking as loaded, the prior of --expert-profile-save's order (a layer split keeps only
    // CUDA0's pairs in `profile` below).  Empty without --expert-profile-save.
    auto& profile_loaded = state.profile_loaded.emplace();
    if (!o.expert_profile_save.empty()) profile_loaded = profile;
    // ---- layer split across GPUs: "auto" places the split points by a cost model of one decode window, measured on
    // the 5080 + 3090 rig (bench/results/2026-09-29-layer-split):
    //   - every layer costs its GPU a time inversely proportional to SMs x clock (0.33 ms on an RTX 5080, 0.50 on a
    //     3090: the per-layer round trip and kernels, not the bytes - both cards have ~950 GB/s);
    //   - an expert no cache holds costs ~190 ms per unit of routed mass: the CPU pool in decode and the PCIe stream
    //     in prompts (fitted: the sweep's best K, 26-28, is where one more layer on the faster card stops paying
    //     for the ~0.1% of the mass it pushes out of its cache);
    //     SCALED PER STAGE BY ITS PROBED LINK against the 20 GB/s x16 reference (pcie_frac_for_gbps' rule): the
    //     prompt path fetches a missed expert over ITS stage's link, so a stage on a narrow link pays
    //     proportionally more per missed unit.  Without this the search is blind to asymmetric cards:
    //     2026-10-04, 2x 4090 D with CUDA1 on a physical x1 link (1.6 GB/s), auto chose K=22 and read prompts
    //     at ~350 tok/s; with the scale (x12 on CUDA1) it chooses the fit-in-cache boundary K=38: ~1400 tok/s.
    //     With every scale 1.0 the objective is the formula the 190 ms was fitted with (unchanged).
    //   - which experts a cache holds: its layers' profiled pairs, hottest first, until its free VRAM (less the
    //     reserve, the prompt path's buffers and, on a later GPU, 1 GiB for its windows and the drafter) is used;
    //     the routed mass a cache holds follows the COVERAGE CURVE below, not the (r+1)^-1.2 this used to use.
    // Up to 4 GPUs every placement is tried; beyond, the layers are shared in proportion to speed.
    // A FOUR-WAY PLACEMENT USED TO BE THE PROPORTIONAL GUESS AND NOTHING ELSE.  That formula reads only
    // `layer_ms`, so on four GPUs the free VRAM a placement leaves for expert caches - the whole point of
    // the search - never entered it.  It does now; see the ns == 4 branch below.
    // STRATA_SPLIT_MISS_MS tunes the miss cost (a slower CPU: higher).
    // THE PROMPT PATH'S BUFFERS ARE BORROWED FROM THE CACHE, NOT WITHHELD BESIDE IT.  With borrowing the cache
    // is sized first and at full size, and the prompt path is laid out in the tail of it (`Prefill::relayout`),
    // so it withholds no VRAM of its own and this reserve is zero.  Only without borrowing - no profile to fill
    // a cache from, or --no-prefill-borrow - do the buffers take a reserve, and then this estimate stands in
    // for buffers that cannot be priced exactly yet because the sessions do not exist.  `plan_lend` uses the
    // exact `Prefill::bytes_needed` as soon as it can.
    bool pf_borrow = !o.no_prefill_borrow && !o.expert_profile.empty();   // (0.2.10: the auto cache sizing below can clear it, see AUTO NO-BORROW)
    // (#340: the estimate predates the streamed ring: from 1024-token chunks the prompt path also holds a ring of
    // whole expert blobs, which a split without borrowing sizes at 96 (Prefill::set_ring_override below) and books
    // here - without it a `--no-prefill-borrow` split filled the cards and the draft head no longer fit)
    const int64_t split_ring_mib =
        (multi_gpu && !pf_borrow && o.prefill_chunk >= strata::prefill::Prefill::stream_all_min_tokens())
            ? (int64_t) ((96ull * (uint64_t) strata::kernels::cpu::expert_layout().max_blob + (1ull << 20) - 1) >> 20)
            : 0;
    if (split_ring_mib > 0) strata::prefill::Prefill::set_ring_override(96);
    if (o.prefill_pipe >= 0.0) strata::prefill::Prefill::set_pipe(o.prefill_pipe);
    const int64_t split_pf_mib =
        (o.prefill_chunk > 0 && !pf_borrow) ? 160 + (o.prefill_chunk * 680) / 1024 + split_ring_mib : 0;
    // ---- WHAT A STAGE RESERVES, AND ON WHICH STAGE.  The flat 1 GiB this used to withhold from EVERY stage
    // after the first was booked "for its windows and the drafter", but the windows measure 75 MiB ("window up
    // to 6 tokens, 74.1 MiB of device buffers", on every boot) and the drafter is loaded on ONE stage - the
    // last one, which is also the only one that holds the head.  On the two identical 8 GB cards that GiB was
    // the entire difference between CUDA0's cache and CUDA1's: 814 slots against 188, 2026-09-30.  Both of
    // those allocations are already made before a stage's cache is sized, so what has to be held back here is
    // the windows and - only on the stage that carries them - the drafter and the head.
    // (the arithmetic is program/stage_reserve.hpp's: 96 MiB for the verify windows - 75 MiB measured, rounded up -
    // and 1000 MiB for the MTP drafter and the head on the last stage only; pinned by tests/program/stage_reserve_test.cpp)
    // --pipeline-windows: a second verifier on every stage (its arena alone is 70-75 MiB and its graphs come on top:
    // 64 MiB left two RTX 5070 Ti under Linux short of it) and, with the decode pipelined, two copies of the first
    // stage's GDN state (sized from its session where the first card's cache is sized; this is the split search's
    // estimate).  Allocated after the caches, so kept out of them.
    const int64_t kPipeWindowMib = o.pipeline_windows > 0 ? 160 : 0;
    const int64_t kPipeSnapMib = o.pipeline_windows >= 2 ? 96 : 0;   // ~3 MiB per GDN layer, twice, ~15 layers
    // #340: with the own prompt buffers chosen by the split's rule (not asked for with --no-prefill-borrow) the
    // boundary is searched as the borrowing configuration would (no reserve): the reserve then only makes the caches
    // smaller, which measured cost no decode (K=28 on 9070 XT + R9700: 58.4 tok/s own vs 58.5 borrowing), while a
    // search with the reserve moved the boundary to K=32 and decode to 54.8. STRATA_SPLIT_OWN_PLACE=reserve: the
    // search sees the reserve.
    // ---- `--layer-split auto` with the trim asked: a later stage's weights load after this search, so they are not in
    // `cudaMemGetInfo` yet and are priced from the pack for each candidate range [lb, le): `pool_bytes` of the trimmed
    // arena (reads the index, allocates nothing) and `NativeDense::weight_bytes_for` for the projections, which `load`
    // makes one cudaMalloc each (a 2 MiB granule per matrix of a MiB or more).  Priced as the full copy and without the
    // projections, a small card was over-credited and `auto` gave it layers it could not hold: P40 24 GB + RTX 3070
    // 8 GB picked K=2 where K=16 is right (#1238, #880).  Every other run has its weights loaded already, so its
    // `cap` is net of them and this is 0 (nothing about those placements moves); CUDA0's are loaded too.
    bool carve_ok = true;
    auto& carve_memo = state.carve_memo.emplace();
    auto& carve_dense_memo = state.carve_dense_memo.emplace();   // the second: the projections' share of the first
    auto carve_bytes = [&](int64_t lb, int64_t le) -> uint64_t {
        if (!late_weights) return 0;
        const std::pair<int64_t, int64_t> key(lb, le);
        if (const auto it = carve_memo.find(key); it != carve_memo.end()) return it->second;
        std::set<std::string> sk = skip_base;
        add_foreign(lb, le, sk, false);
        uint64_t total = 0;
        if (!strata::core::WeightTable::pool_bytes(o.pack, total, err, sk.empty() ? nullptr : &sk)) {
            carve_ok = false;
            return 0;
        }
        if (!o.native_dense_gguf.empty()) {
            uint64_t dense = 0;
            if (!strata::core::NativeDense::weight_bytes_for(o.native_dense_gguf, wt, o.native_ple_key, lb, le, dense, err)) {
                carve_ok = false;
                return 0;
            }
            total += dense;
            carve_dense_memo.emplace(key, dense);
        }
        carve_memo.emplace(key, total);
        return total;
    };
    // DFlash2 will draft on the last stage (its cache step takes `df2_after` out of that stage's room, below): the search plans it
    // there too.  The same conditions as that term and the DFlash2 block's refusals that are known this early.
#if defined(STRATA_HAVE_DFLASH2)
    const bool df2_last = multi_gpu && !stages.empty() && o.draft == "dflash2" && !o.draft_auto && !df2_first && o.pipeline_windows <= 0 &&
                          native_pack && !o.draft_model.empty() && (df2_solo || !o.mtp.empty()) && !strata::qwen_defaults_026();
#else
    constexpr bool df2_last = false;
#endif
    static const bool place_with_reserve = [] {
        const char* v = std::getenv("STRATA_SPLIT_OWN_PLACE");
        return v != nullptr && std::string(v) == "reserve";
    }();
    const auto& stage_room = state.stage_room.emplace(StageRoom{
        o, split_own_auto, place_with_reserve, split_pf_mib, mtp_drafter_mib,
        df2_last, kPipeWindowMib, kPipeSnapMib});
    // ---- TRIMMED STAGE WEIGHTS (the default with a split, --no-trim-stage-weights: off).  Every card has just
    // loaded the dense weights of all the layers and runs only its own: once the split is known each one reloads
    // its own layers' (below), and the search counts what that frees towards the card's expert cache.  On a 4060
    // Ti + 5080 with Swift 1.5 IQ3_XXS at K=20 that was 1.9 + 1.3 GiB, 2,174 more cached experts and none left to
    // read from the files: 98 -> 131 tok/s on code at a 32K context, its prompt 1,006 -> 1,978 tok/s.
    const bool trim = o.trim_stage_weights && multi_gpu && !stages.empty() && !stage_trim;   // #6110: stage_trim already trimmed CUDA0
    auto& layer_rows = state.layer_rows.emplace((size_t) g.n_layers);   // the arena's blk.<l>. rows
    auto& trim_prefix = state.trim_prefix.emplace((size_t) g.n_layers + 1, 0);           // the bytes of layers [0, l)
    if (trim) {
        if (std::FILE* f = std::fopen((o.pack + "/index.txt").c_str(), "rb")) {
            char line[1024], name[256];
            while (std::fgets(line, sizeof line, f))
                if (line[0] != '#' && std::sscanf(line, "%255s", name) == 1 && std::strncmp(name, "blk.", 4) == 0 &&
                    !skip.count(name) && std::strstr(name, "ple") == nullptr) {   // the PLE rows stay on every card (add_foreign keeps them too)
                    const long l = std::strtol(name + 4, nullptr, 10);
                    if (l >= 0 && l < g.n_layers) layer_rows[(size_t) l].push_back(name);
                }
            std::fclose(f);
        }
        for (int64_t l = 0; l < g.n_layers; ++l) {
            std::set<std::string> without = skip;
            without.insert(layer_rows[(size_t) l].begin(), layer_rows[(size_t) l].end());
            uint64_t rest = pool_bytes;
            if (!strata::core::WeightTable::pool_bytes(o.pack, rest, err, &without)) {
                std::fprintf(stderr, "strata generate: %s\n", err.c_str());
                return 1;
            }
            trim_prefix[(size_t) l + 1] = trim_prefix[(size_t) l] + (int64_t) (pool_bytes - rest) +
                                          (int64_t) native_dense.bytes_in(l, l + 1);
        }
    }
    // what a stage that runs [lb, le) frees by trimming (until then every card holds every layer)
    auto trim_frees = [&](int64_t lb, int64_t le) -> int64_t {
        return trim ? trim_prefix[(size_t) g.n_layers] - (trim_prefix[(size_t) le] - trim_prefix[(size_t) lb]) : 0;
    };
    if (multi_gpu && split_auto) {
        const auto& lay = strata::kernels::cpu::expert_layout();
        const int ns = (int) stages.size() + 1;
        std::vector<int64_t> cap((size_t) ns), used((size_t) ns);
        // what stage i has left for experts if it runs [lb, le): its room, minus its session and (a later stage) its weights
        auto stage_left = [&](int i, int64_t lb, int64_t le) -> int64_t {
            return cap[(size_t) i] - (int64_t) strata::core::session_bytes(g, o.max_context, K, lb, le) -
                   (i == 0 ? 0 : (int64_t) carve_bytes(lb, le));
        };
        std::vector<double> layer_ms((size_t) ns);
        for (int i = 0; i < ns; ++i) {
            const int dev = i == 0 ? 0 : stages[(size_t) i - 1]->dev;
            cap[(size_t) i] = stage_room(i == 0 ? -1 : dev, i > 0, (mtp_first || df2_first) ? i == 0 : i + 1 == ns, true);
            int sms = 0, khz = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            if (cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, dev) != cudaSuccess || khz <= 0) khz = 1800000;
            cudaGetLastError();
            double speed = std::max(1.0, (double) sms * (double) khz / 1e6);   // SMs x GHz
            // STRATA_SPLIT_SPEED_SCALE="1,0.55": each stage's speed times this factor (a test seam: an unequal pair, e.g. the
            // 4060 Ti + 3060 of #2644, on two equal cards); unset = nothing changes.
            if (const char* sc = std::getenv("STRATA_SPLIT_SPEED_SCALE"); sc != nullptr && *sc) {
                const char* p = sc;
                for (int k = 0; k < i && p != nullptr; ++k) { p = std::strchr(p, ','); if (p) ++p; }
                const double f = p != nullptr ? std::atof(p) : 0.0;
                if (f > 0.0) speed = std::max(1.0, speed * f);
            }
            layer_ms[(size_t) i] = 0.33 * (84.0 * 2.617) / speed;
            std::fprintf(stderr, "strata generate: layer split auto: CUDA%d %d SMs at %.2f GHz -> %.2f ms per layer, "
                                 "%.2f GiB free before its session carve\n", dev, sms, khz / 1e6, layer_ms[(size_t) i],
                         (double) cap[(size_t) i] / 1073741824.0);
        }
        // The per-stage link, measured here (the stage-setup probes are skipped when --pcie-frac is given, and the
        // search needs the reading either way).
        std::vector<double> link_gbps((size_t) ns, -1.0);
        for (int i = 0; i < ns; ++i) {
            const int dev = i == 0 ? 0 : stages[(size_t) i - 1]->dev;
            const strata::core::OnDevice on(dev);
            std::string bursts;
            link_gbps[(size_t) i] = native_pack ? probe_pcie_h2d_gbps(&bursts) : -1.0;
        }
        // #2007: relative to the fastest stage's link and only from a 4x gap on (split_rules::link_miss_scale): a
        // symmetric rig, or a moderate gap, keeps the fitted formula.  STRATA_SPLIT_LINK_ABS=1: 0.1.41's 20 GB/s rule.
        // STRATA_SPLIT_UNIFORM=1: no per-link scaling at all (the pre-0.1.41 uniform miss cost), for A/B on links
        // where any scaling moves auto off the balanced placement.
        static const bool link_abs = [] { const char* v = std::getenv("STRATA_SPLIT_LINK_ABS"); return v && v[0] == '1'; }();
        static const bool split_uniform = [] { const char* v = std::getenv("STRATA_SPLIT_UNIFORM"); return v && v[0] == '1'; }();
        // STRATA_SPLIT_LINK_MIN=r (BW-MG, opt-in): the gap from which the scale applies, 4 unless set (a x8 beside a x2 slot is a gap of 3.9: unscaled by default)
        static const double link_min = strata::program::split_rules::link_scale_min_resolve(std::getenv("STRATA_SPLIT_LINK_MIN"));
        std::vector<double> link_scale = strata::program::split_rules::link_miss_scale(link_gbps, link_min);
        for (int i = 0; i < ns; ++i) {
            const double bw = link_gbps[(size_t) i];
            if (split_uniform) link_scale[(size_t) i] = 1.0;
            else if (link_abs) link_scale[(size_t) i] = bw > 0.0 ? std::clamp(20.0 / bw, 1.0, 64.0) : 1.0;
            std::fprintf(stderr, "strata generate: layer split auto: CUDA%d link %.1f GB/s -> miss cost x%.2f\n",
                         i == 0 ? 0 : stages[(size_t) i - 1]->dev, bw, link_scale[(size_t) i]);
        }
        const double miss_ms = std::getenv("STRATA_SPLIT_MISS_MS") ? std::atof(std::getenv("STRATA_SPLIT_MISS_MS")) : 190.0;
        // ---- THE COVERAGE CURVE: HOW MUCH ROUTED MASS A CACHE HOLDS, AND WHY IT IS NO LONGER A POWER LAW.
        //
        // `mass[r]` used to be (r+1)^-1.2, fitted to the 5080+3090 sweep.  That fit is still right ON THE RIG IT
        // WAS FITTED TO - at 20,000 pairs held it predicts 99.35% of the routed mass and that rig measured 99.4%.
        // It is wrong on the IQ3_S 4-way rig, badly: it claims the top 5,805 pairs hold 94.9% of the mass, and
        // that rig measures 69.2% (four boots, 14.9M decode lookups).  No exponent reconciles them, because the
        // curve is a property of the MODEL'S ROUTING, not a universal constant - and the profile file carries
        // only a RANKING, with no counts, so it cannot be read off the data either.  (tools/make_profile.py has
        // the frequencies, and drops them; see the note there.)
        //
        // What the two rigs do agree on is that the hit rate follows the HELD COUNT and almost nothing else: two
        // different splits held 14,541 and 14,384 pairs and measured 92.2% and 89.8% of the routed mass.  So the
        // curve is taken over the held FRACTION f, as H(f) = 1 - (1 - f)^b, and each rank's mass is that curve's
        // increment, which makes any prefix of N pairs sum to exactly H(N/total) while a cache holding
        // colder-than-prefix pairs still scores below it.
        //
        // b = 3 IS CHOSEN TO LEAVE THE PREVIOUSLY VALIDATED REGIME WHERE IT WAS.  At 20,000 held (f = 0.8138) it
        // gives 99.35%, against the old fit's 99.35% and that rig's measured 99.4% - the 2-GPU placement is
        // untouched.  At f = 0.59 it gives 93.2% against 92.2% measured.  Below f ~ 0.5 the two curves diverge,
        // and that is the whole point: it is exactly the regime where the old one was wrong, and where it told
        // the search that stranding a card's VRAM costs almost nothing.
        //
        // THE CURVE IS A FIT TO ONE MODEL'S TRAFFIC.  STRATA_SPLIT_COVER_B overrides b for a model whose routing
        // is sharper or flatter, and STRATA_SPLIT_MISS_MS still scales the miss cost it feeds.
        const size_t n_ranked = profile.size();
        const double cover_b = std::getenv("STRATA_SPLIT_COVER_B") ? std::atof(std::getenv("STRATA_SPLIT_COVER_B")) : 3.0;
        std::vector<double> mass(n_ranked);
        double total_mass = 0;
        // Up to 3 GPUs the 0.1.39 curve (r+1)^-1.2 is kept, so 2- and 3-GPU placements do not move (the new curve is a
        // fit to a 4-way rig and was not measured on them); STRATA_SPLIT_COVER_B asks for the coverage curve at any
        // GPU count.
        const bool coverage_curve = ns >= 4 || std::getenv("STRATA_SPLIT_COVER_B") != nullptr;
        for (size_t r = 0; r < n_ranked; ++r) {
            if (!coverage_curve) {
                total_mass += (mass[r] = std::pow((double) r + 1.0, -1.2));
                continue;
            }
            const double hi = std::pow(1.0 - (double) r / (double) n_ranked, cover_b);
            const double lo = std::pow(1.0 - (double) (r + 1) / (double) n_ranked, cover_b);
            total_mass += (mass[r] = hi - lo);
        }
        auto cost = [&](int64_t l) -> int64_t {
            return native_pack ? strata::core::ExpertCache::slot_stride((int64_t) nib::slot_bytes(l), slot_guard)
                               : (int64_t) lay.max_blob;
        };
#ifdef STRATA_WITH_LOOP
        // --loop-adapter: a window runs the recurrent core's layers once per pass, so a stage's work is its layers plus
        // (passes - 1) x its core layers, and a core layer's misses are paid on every pass.  A cut inside the core is a
        // cyclic split (the window visits the stages in turn); two equal cards balance at the core's middle.
        const auto& lad = strata::kernels::loop_adapter();
        auto loop_w = [&](int64_t l) -> double {
            return lad.loaded() && l >= lad.core_start && l < lad.core_end ? (double) lad.num_passes : 1.0;
        };
        auto work = [&](int64_t lb, int64_t le) -> double {
            if (!lad.loaded()) return (double) (le - lb);
            const int64_t in_core = std::max<int64_t>(0, std::min<int64_t>(le, lad.core_end) - std::max<int64_t>(lb, lad.core_start));
            return (double) (le - lb) + (double) (lad.num_passes - 1) * (double) in_core;
        };
#endif
        // the predicted window time (ms) of a placement, and the routed mass its caches hold
        std::vector<int64_t> held_cnt((size_t) ns, 0);   // per-stage fill count, for the startability gate
        const int64_t kAutoLendPct = [&g_lend_keep] {
            const char* v = std::getenv("STRATA_PREFILL_LEND_PCT");
            return v ? (int64_t) std::atoi(v)
                     : g_lend_keep != 128 ? (int64_t) 100   // a card too short for the usual loan (see the cache sizing) lends what it must: the cap is for cards with room
                     : (int64_t) (strata::prefill::Prefill::pinned_share() >= 0.9 ? 90 : 85);
        }();
        auto predict = [&](const std::vector<int64_t>& at, double& held_mass, int64_t& held) -> double {
            // THE CARVE, PRICED: a placement gives stage i the layers [lb, le), and that range's session is a
            // real cost on its device - subtracted here so the search knows what it leaves for experts.  This
            // is why the sessions are allocated after the search: `session_bytes` is pure arithmetic.
            std::vector<int64_t> capr((size_t) ns);
            for (int i = 0; i < ns; ++i) {
                const int64_t lb = i == 0 ? 0 : at[(size_t) i - 1];
                const int64_t le = i + 1 < ns ? at[(size_t) i] : g.n_layers;
                capr[(size_t) i] = stage_left(i, lb, le) + strata::program::split_rules::trim_credit(i, trim_frees(lb, le));
            }
            std::fill(used.begin(), used.end(), 0);
            std::fill(held_cnt.begin(), held_cnt.end(), 0);
            held_mass = 0;
            held = 0;
            std::vector<double> mass_i((size_t) ns, 0.0), held_i((size_t) ns, 0.0);
            std::vector<bool> full((size_t) ns, false);
            for (size_t r = 0; r < profile.size(); ++r) {
                const int64_t l = profile[r].first;
                int st = 0;
                while (st + 1 < ns && l >= at[(size_t) st]) ++st;
#ifdef STRATA_WITH_LOOP
                mass_i[(size_t) st] += mass[r] * loop_w(l);
#else
                mass_i[(size_t) st] += mass[r];
#endif
                if (full[(size_t) st]) continue;
                if (used[(size_t) st] + cost(l) > capr[(size_t) st]) { full[(size_t) st] = true; continue; }   // as the fill
                used[(size_t) st] += cost(l);
                held_mass += mass[r];
#ifdef STRATA_WITH_LOOP
                held_i[(size_t) st] += mass[r] * loop_w(l);
#else
                held_i[(size_t) st] += mass[r];
#endif
                ++held;
                ++held_cnt[(size_t) st];
            }
            held_mass /= std::max(total_mass, 1e-9);
            // Each stage's misses on its own link (link_scale; 1.0 everywhere = the fitted single-constant formula).
            double ms = 0.0;
            for (int i = 0; i < ns; ++i)
                ms += miss_ms * link_scale[(size_t) i] * std::max(0.0, mass_i[(size_t) i] - held_i[(size_t) i]) /
                      std::max(total_mass, 1e-9);
            for (int i = 0; i < ns; ++i) {
                const int64_t lb = i == 0 ? 0 : at[(size_t) i - 1], le = i + 1 < ns ? at[(size_t) i] : g.n_layers;
#ifdef STRATA_WITH_LOOP
                ms += work(lb, le) * layer_ms[(size_t) i];
#else
                ms += (double) (le - lb) * layer_ms[(size_t) i];
#endif
            }
            return ms;
        };
        std::vector<int64_t> best, at((size_t) ns - 1);
        double best_ms = 1e30, best_mass = 0;
        int64_t best_held = 0, tried = 0;
        // TIES GO TO THE BALANCED PLACEMENT.  When every placement holds the whole profile (the model fits the cards,
        // as IQ3_S does on two or more 32 GB cards) the predicted decode window is the same for all of them - the
        // layers' times just add - and which one "won" was floating-point noise in the sum: 3 layers on the first
        // card, 30 on the second.  A prompt flows through the stages as a pipeline, so its speed is the slowest stage's:
        // measured on 4x R9700 with --trim-stage-weights, 6,36,41 read a 32K prompt at 1,750 tok/s and 12,24,36 at 2,780,
        // same decode speed, same tokens.  Among placements whose window time agrees to 1e-6 ms the one with the
        // smallest slowest stage (layers x ms per layer) is kept; an earlier one stays on a second tie.
        double best_max = 1e30;
        auto stage_max = [&](const std::vector<int64_t>& cuts) {
            double m = 0;
            for (int i = 0; i < ns; ++i) {
                const int64_t lb = i == 0 ? 0 : cuts[(size_t) i - 1], le = i + 1 < ns ? cuts[(size_t) i] : g.n_layers;
#ifdef STRATA_WITH_LOOP
                m = std::max(m, work(lb, le) * layer_ms[(size_t) i]);
#else
                m = std::max(m, (double) (le - lb) * layer_ms[(size_t) i]);
#endif
            }
            return m;
        };
        const double tie_eps = 1e-6;
        // ---- LAYER SPLIT STARTABILITY GATE (LAYER 1).  The search must not price placements only by decode time:
        // a split is usable only if the prompt path can start, which requires (serve, `fits_one` 5625-5636 + own_fits
        // 5855-5869): every participant must lend a chunk, or else afford its own prompt buffers with the serve-time
        // 512 MiB headroom.  Here we check it for the last-resort chunk (512 tokens, bottom of kStepChunks 5849),
        // which is necessary and sufficient by monotonicity (both the slot test and `bytes_needed` grow with c).
        //
        // chunk_bytes uses a no-alloc fake SessionState.  qsa_state_init is NOT used: with base=nullptr it would
        // cudaMemcpy a null page table and kv_stream_reset a null map (CUDA "invalid argument") on a streamed
        // state.  bytes_needed only reads max_cells and kv_mode/n_pages/kv_int8/kv_q4/kv_hybrid, so we set those
        // fields directly, replicating kv_plan's arithmetic (layer.cpp:634) with the public getters.
        auto chunk_bytes = [&](int64_t lb, int64_t c) -> uint64_t {
            strata::core::qsa_set_kv_resident(o.kv_resident);
            const strata::kernels::QsaShapes s = strata::core::qsa_shapes(g);
            const int64_t pages = (o.max_context + s.page_size - 1) / s.page_size;
            int mode = 0;
            const int64_t kv_res = strata::core::qsa_kv_resident();
            if (kv_res > 0) {
                const int64_t r = (std::max(kv_res, strata::core::qsa_kv_resident_min()) + s.page_size - 1) / s.page_size;
                if (r < pages) mode = 1;
            }
            const bool q4 = strata::core::qsa_kv_q4();
            const bool hyb = strata::core::qsa_kv_hybrid();
            const bool i8 = strata::core::qsa_kv_int8() && !q4;
            std::vector<strata::core::QsaState> qs((size_t) g.n_qsa_layers());
            for (int64_t j = 0; j < g.n_qsa_layers(); ++j) {
                qs[(size_t) j].max_cells = o.max_context;
                qs[(size_t) j].kv_mode = mode;
                qs[(size_t) j].n_pages = pages;
                qs[(size_t) j].kv_int8 = i8;
                qs[(size_t) j].kv_q4 = q4;
                qs[(size_t) j].kv_hybrid = hyb;
            }
            strata::core::SessionState ss{};
            ss.max_cells = o.max_context;
            ss.qsa_states = qs.data();
            const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
            ss.qsa_ord0 = (int) (lb / I);
            // no_ring: serve sizes the streamed ring to what the rig affords (scan's ring_room), so the gate's
            // discriminator is the MOE set against each cache's slots - the ring is a separate budget, not a
            // reason a stage cannot lend.  bytes_needed's default ring (384 slots) would inflate a 2-layer
            // stage's need past its cache and reject a split serve accepts.
            return strata::prefill::Prefill::bytes_needed_no_ring(g, ss, c);
        };
        struct PartStat { int64_t lb, le; int64_t used; int64_t cnt; int64_t cap; };
        auto can_start = [&](const std::vector<PartStat>& parts) -> bool {
            const int64_t kMaxBlob = (int64_t) nibble_max_slot_bytes();   // max_blob (or a larger 4-bit slot)
            auto slots_est_of = [&](int i, uint64_t cn) -> int64_t {
                if (parts[i].cnt <= 0) return -1;
                const uint64_t avg = (parts[i].used > 0)
                    ? (uint64_t) parts[i].used / (uint64_t) parts[i].cnt : (uint64_t) kMaxBlob;
                return (int64_t) ((cn + avg - 1) / avg);
            };
            auto fit_one = [&](int i, int64_t c, bool cap) -> bool {   // mirrors fits_one (5820-5824)
                const int64_t k = slots_est_of(i, chunk_bytes(parts[i].lb, c));
                if (k <= 0 || k + g_lend_keep > parts[i].cnt) return false;
                return !(cap && k * 100 > kAutoLendPct * parts[i].cnt);
            };
            auto all_fit = [&](int64_t c, bool cap) -> bool {
                for (int i = 0; i < ns; ++i) if (!fit_one(i, c, cap)) return false;
                return true;
            };
            // the chunk serve picks: the largest the WHOLE rig can lend (scan(nullptr), 5876-5895).  A stage
            // whose cache is smaller than its layers' chunk (CUDA1's 512 slots for one layer) lends nothing, so
            // the bisection returns 0 and the loan is off - the host then has to afford its own buffers.
            int64_t chunk = 0;
            if (o.prefill_auto) {
                int64_t lo = 1, hi = 8192 / 256, best = 0;
                while (lo <= hi) {
                    const int64_t mid = lo + (hi - lo) / 2;
                    if (all_fit(mid * 256, true)) { best = mid * 256; lo = mid + 1; } else hi = mid - 1;
                }
                chunk = best;
            } else {
                for (int64_t c = o.prefill_chunk; c >= 256; c /= 2) if (all_fit(c, false)) { chunk = c; break; }
            }
            auto room_mib = [&](int i) -> int64_t { return (int64_t) ((parts[i].cap - parts[i].used) >> 20); };
            static const bool gate_dbg = std::getenv("STRATA_LAYER_SPLIT_GATE") != nullptr;
            if (gate_dbg) {
                std::fprintf(stderr, "gate: K=%lld chunk=%lld", (long long) (ns == 2 ? parts[1].lb : 0), (long long) chunk);
                for (int i = 0; i < ns; ++i) {
                    const uint64_t cn = chunk_bytes(parts[i].lb, chunk > 0 ? chunk : 256);
                    std::fprintf(stderr, " | CUDA%d lb=%lld cnt=%lld used=%lldMiB cap=%lldMiB room=%lldMiB need=%lldMiB slots=%lld",
                                 i == 0 ? 0 : (int) stages[(size_t) i - 1]->dev, (long long) parts[i].lb,
                                 (long long) parts[i].cnt, (long long) (parts[i].used >> 20),
                                 (long long) (parts[i].cap >> 20), (long long) room_mib(i),
                                 (long long) (cn >> 20), (long long) slots_est_of(i, cn));
                }
                std::fprintf(stderr, "\n");
            }
            if (chunk == 0) {   // no loan: every participant must afford its own buffers (serve 5960-5975)
                for (int i = 0; i < ns; ++i)
                    if (room_mib(i) < (int64_t) (chunk_bytes(parts[i].lb, 256) >> 20) + 1536) return false;
                return true;
            }
            for (int i = 0; i < ns; ++i) {
                const uint64_t cn = chunk_bytes(parts[i].lb, chunk);
                const int64_t k = slots_est_of(i, cn);
                const bool lends = k > 0 && k + g_lend_keep <= parts[i].cnt && k * 100 <= kAutoLendPct * parts[i].cnt;
                if (lends) continue;
                if (room_mib(i) >= (int64_t) (cn >> 20) + 1536) continue;   // affords its own buffers
                return false;
            }
            return true;
        };
        // participant stats for a candidate, from the fill `predict` just computed (ns==2/3 + proportional)
        auto parts_of = [&](const std::vector<int64_t>& at) {
            std::vector<PartStat> parts((size_t) ns);
            for (int i = 0; i < ns; ++i) {
                parts[i].lb = i == 0 ? 0 : at[i - 1];
                parts[i].le = i + 1 < ns ? at[i] : g.n_layers;
                parts[i].used = used[i];
                parts[i].cnt = held_cnt[i];
                parts[i].cap = stage_left(i, parts[i].lb, parts[i].le);
            }
            return parts;
        };
        bool gate_on = true;   // off only when no placement can start (below): then the best one is kept and a warning said
        bool slot_floor = false;   // with the gate off: first only placements whose later stages hold an expert slot (split_rules::later_stage_empty)
        int64_t min_stage_layers = 1;   // #1616: 3 in the second pass below, when the first pick has a one- or two-layer stage
        std::vector<int64_t> stage_floors;   // #2644: each stage's share of the room, in the share pass below (empty: off)
        // #1428: 2 and 3 GPUs - every placement priced, kept (a few hundred) so the near-tie warning below can name the
        // best placement that is really a different one (not the neighbour one layer over)
        std::vector<std::pair<double, std::vector<int64_t>>> priced;
        auto consider = [&]() {
            if (min_stage_layers > 1 && strata::program::split_rules::smallest_stage(at, g.n_layers) < min_stage_layers)
                return;
            if (!stage_floors.empty() && strata::program::split_rules::below_floors(at, g.n_layers, stage_floors))
                return;
            double hm = 0;
            int64_t held = 0;
            const double ms = predict(at, hm, held);
            if (slot_floor && strata::program::split_rules::later_stage_empty(held_cnt)) return;   // its cache step would end the start
            ++tried;
            if (ns <= 3) priced.emplace_back(ms, at);
            const double mx = stage_max(at);
            if (ms < best_ms - tie_eps || (ms <= best_ms + tie_eps && mx < best_max - tie_eps)) {
                // feasibility gate: mirrors the serve path (`fits_one` + own_fits) for the 512-token last resort;
                // a placement the prompt path cannot start is not chosen (#1094) - unless nothing can start, below
                if (gate_on && !can_start(parts_of(at))) return;
                best = at; best_ms = std::min(ms, best_ms); best_mass = hm; best_held = held; best_max = mx;
            }
        };
        const int64_t L = g.n_layers;
        // share the layers in proportion to speed: the fallback beyond four GPUs, and the only placement a
        // model too small to hold four stages has (see the ns == 4 branch).
        auto proportional = [&]() {
            double total = 0;
            for (const double c : layer_ms) total += 1.0 / c;
            double acc = 0;
            for (int i = 0; i + 1 < ns; ++i) {
                acc += 1.0 / layer_ms[(size_t) i];
#ifdef STRATA_WITH_LOOP
                int64_t k = (int64_t) std::llround(acc / total * (double) L);
                if (lad.loaded()) {   // the cut where the stages before it hold their share of the window's work
                    const double want = acc / total * work(0, L);
                    k = 1;
                    while (k < L && work(0, k) + 0.5 * loop_w(k) <= want) ++k;
                }
                at[(size_t) i] = std::clamp<int64_t>(k, i == 0 ? 2 : at[(size_t) i - 1] + 1, L - (ns - 1 - i));
#else
                at[(size_t) i] = std::clamp<int64_t>((int64_t) std::llround(acc / total * (double) L),
                                                     i == 0 ? 2 : at[(size_t) i - 1] + 1, L - (ns - 1 - i));
#endif
            }
            consider();
        };
        auto search = [&]() {
        priced.clear();
        if (ns == 2) {
            for (int64_t k = 2; k < L; ++k) { at[0] = k; consider(); }
            // a model with fewer than three layers enumerates nothing: keep the proportional guess rather than
            // leave `best` empty (an empty split would read split_at[i] out of bounds at the stage lb/le loop)
            if (best.empty()) proportional();
        } else if (ns == 3) {
            for (int64_t k1 = 2; k1 + 1 < L; ++k1)
                for (int64_t k2 = k1 + 1; k2 < L; ++k2) { at[0] = k1; at[1] = k2; consider(); }
            if (best.empty()) proportional();
        } else if (ns == 4) {
            // ---- EVERY FOUR-WAY PLACEMENT IS TRIED.  This branch used to share the layers in proportion to
            // speed and score that ONE candidate, and that formula reads only `layer_ms` - never the free VRAM.
            // So on a four-GPU rig cache capacity did not influence the placement AT ALL, and the card with
            // the most room left could be handed the fewest layers: on the 3060/3060/5060/5060 box CUDA1 ended
            // up with 1,841 MiB no cache could use while CUDA2 ran 15 layers it could only hold a third of.
            // All C(L-3,3) placements - 15,180 at 48 layers - are now scored.
            //
            // A STAGE'S FILL DEPENDS ONLY ON ITS OWN RANGE AND ITS OWN FREE VRAM.  `predict` hands each ranked
            // pair to the one stage that owns its layer and each stage stops at its first pair that does not
            // fit, so the four fills are independent and a placement's held mass is a SUM over its four
            // ranges.  That is what makes this affordable: each distinct range is walked once and memoised,
            // 1,121 walks instead of 15,180 - measured at 14 ms against 740 ms, for the same answer.
            // `le` runs to L inclusive, so a row is L+1 wide - keying on a stride of L would put the last
            // stage's [lb, L) one past the end of the vector.
            //
            // NOTE: on v0.1.39 the search only runs under `--layer-split auto`, where every card still holds
            // the whole model's dense weights, so `cap[i]` is already net of them and the stage's room is what
            // `predict` subtracts - the session.  (On the branch this came from the carve reached `auto` too,
            // and each stage's own weight bytes were taken off here as well.)
            const size_t stride = (size_t) L + 1;
            std::vector<double> held_mass_at((size_t) ns * (size_t) L * stride, -1.0);
            std::vector<int64_t> held_at(held_mass_at.size(), 0);
            std::vector<int64_t> used_at(held_mass_at.size(), 0);   // the fill's byte total, for the startability gate
#ifdef STRATA_WITH_LOOP
            std::vector<double> miss_w_at(lad.loaded() ? held_mass_at.size() : 0, 0.0);   // --loop-adapter: pass-weighted missed mass
#endif
            auto range_hold = [&](int i, int64_t lb, int64_t le) -> size_t {
                const size_t key = ((size_t) i * (size_t) L + (size_t) lb) * stride + (size_t) le;
                if (held_mass_at[key] < 0.0) {
#ifdef STRATA_WITH_LOOP
                    // one stage's own carve, exactly as `predict` prices it (--loop-adapter: with predict's trim credit too;
                    // the stock search keeps its own rule)
                    const int64_t room = miss_w_at.empty() ? stage_left(i, lb, le)
                                                           : stage_left(i, lb, le) + strata::program::split_rules::trim_credit(i, trim_frees(lb, le));
                    double hm = 0, mw = 0, hw = 0;
#else
                    // one stage's own carve, exactly as `predict` prices it
                    const int64_t room = stage_left(i, lb, le);
                    double hm = 0;
#endif
                    int64_t used = 0, cnt = 0;
#ifdef STRATA_WITH_LOOP
                    bool stop = false;
#endif
                    for (size_t r = 0; r < profile.size(); ++r) {
                        const int64_t l = profile[r].first;
                        if (l < lb || l >= le) continue;
#ifdef STRATA_WITH_LOOP
                        mw += mass[r] * loop_w(l);
                        if (stop) continue;
                        if (used + cost(l) > room) { stop = true; if (miss_w_at.empty()) break; continue; }   // the fill stops exactly where predict's does
#else
                        if (used + cost(l) > room) break;   // the fill stops exactly where predict's does
#endif
                        used += cost(l);
                        hm += mass[r];
#ifdef STRATA_WITH_LOOP
                        hw += mass[r] * loop_w(l);
#endif
                        ++cnt;
                    }
#ifdef STRATA_WITH_LOOP
                    if (!miss_w_at.empty()) miss_w_at[key] = mw - hw;
#endif
                    held_mass_at[key] = hm;
                    held_at[key] = cnt;
                    used_at[key] = used;
                }
                return key;
            };
            const double denom = std::max(total_mass, 1e-9);
            for (int64_t k1 = 2; k1 + 2 < L; ++k1)
                for (int64_t k2 = k1 + 1; k2 + 1 < L; ++k2)
                    for (int64_t k3 = k2 + 1; k3 < L; ++k3) {
                        const size_t a = range_hold(0, 0, k1), b = range_hold(1, k1, k2);
                        const size_t c = range_hold(2, k2, k3), d = range_hold(3, k3, L);
                        const double hm = held_mass_at[a] + held_mass_at[b] + held_mass_at[c] + held_mass_at[d];
#ifdef STRATA_WITH_LOOP
                        const double ms = miss_w_at.empty()
                            ? miss_ms * (1.0 - hm / denom) +
                              (double) k1 * layer_ms[0] + (double) (k2 - k1) * layer_ms[1] +
                              (double) (k3 - k2) * layer_ms[2] + (double) (L - k3) * layer_ms[3]
                            : miss_ms * (link_scale[0] * miss_w_at[a] + link_scale[1] * miss_w_at[b] +
                                         link_scale[2] * miss_w_at[c] + link_scale[3] * miss_w_at[d]) / denom +
                              work(0, k1) * layer_ms[0] + work(k1, k2) * layer_ms[1] +
                              work(k2, k3) * layer_ms[2] + work(k3, L) * layer_ms[3];
#else
                        const double ms = miss_ms * (1.0 - hm / denom) +
                                          (double) k1 * layer_ms[0] + (double) (k2 - k1) * layer_ms[1] +
                                          (double) (k3 - k2) * layer_ms[2] + (double) (L - k3) * layer_ms[3];
#endif
                        if (min_stage_layers > 1 &&
                            strata::program::split_rules::smallest_stage({k1, k2, k3}, L) < min_stage_layers) continue;
                        if (!stage_floors.empty() && strata::program::split_rules::below_floors({k1, k2, k3}, L, stage_floors)) continue;
                        if (slot_floor && strata::program::split_rules::later_stage_empty({held_at[a], held_at[b], held_at[c], held_at[d]})) continue;
                        ++tried;
                        const double mx = stage_max({k1, k2, k3});
                        if (!(ms < best_ms - tie_eps || (ms <= best_ms + tie_eps && mx < best_max - tie_eps))) continue;
                        if (gate_on) {   // the same startability gate as `consider`, over the memoised fills
                            const int64_t lbs[4] = {0, k1, k2, k3};
                            const int64_t les[4] = {k1, k2, k3, L};
                            std::vector<PartStat> parts((size_t) ns);
                            for (int i = 0; i < ns; ++i) {
                                const size_t key = i == 0 ? a : i == 1 ? b : i == 2 ? c : d;
                                parts[i].lb = lbs[i];
                                parts[i].le = les[i];
                                parts[i].used = used_at[key];
                                parts[i].cnt = held_at[key];
                                parts[i].cap = stage_left(i, lbs[i], les[i]);
                            }
                            if (!can_start(parts)) continue;
                        }
                        best = {k1, k2, k3};
                        best_ms = std::min(ms, best_ms);
                        best_max = mx;
                        best_mass = hm / denom;
                        best_held = held_at[a] + held_at[b] + held_at[c] + held_at[d];
                    }
            // Four stages into fewer than five layers: nothing was enumerated, so keep the old guess rather
            // than leave `best` empty - an empty split would leave every stage's lb/le unset.
            if (best.empty()) proportional();
        } else {
            // Beyond four GPUs the placements outnumber any budget worth spending at startup (C(46,4) is
            // 163,185 at five).  Nothing on this rig reaches it.
            proportional();
        }
        };
        search();
        // ---- #1616: a stage with one or two layers holds a handful of expert slots (a 12 GB 3060: 512), and the
        // prompt chunk of every card is clamped to what the smallest cache can lend.  When the pick has such a
        // stage, look again among placements that give every stage at least kMinStageLayers layers; keep the new
        // pick if there is one, and say so.  Recommend, never force: with none startable the first pick stays.
        if (!best.empty() && strata::program::split_rules::restriction_possible(g.n_layers, ns) &&
            strata::program::split_rules::has_tiny_stage(best, g.n_layers)) {
            const std::vector<int64_t> first = best;
            const double first_ms = best_ms;
            auto fmt = [](const std::vector<int64_t>& v) {
                std::string s;
                for (const int64_t k : v) s += (s.empty() ? "" : ",") + std::to_string(k);
                return s;
            };
            // ---- #2644 (two GPUs): first a placement in which each stage owns at least its share of the layers by its room for
            // experts.  The three-layer rule below lands on its own edge when the card that is predicted slower has little
            // room (4060 Ti 16 GB + 3060 12 GB: K=3, the 3060 idle, -44% prefill).  The rooms are read at the even split
            // (a session and a later stage's weights depend on the range).
            bool share_pick = false;
            if (ns == 2) {
                std::vector<int64_t> rooms((size_t) ns);
                for (int i = 0; i < ns; ++i)
                    rooms[(size_t) i] = stage_left(i, g.n_layers * i / ns, g.n_layers * (i + 1) / ns);
                const std::vector<int64_t> floors = strata::program::split_rules::share_floors(rooms, g.n_layers);
                if (strata::program::split_rules::floors_exceed_minimum(floors)) {
                    best.clear();
                    best_ms = 1e30; best_max = 1e30; best_mass = 0; best_held = 0;
                    stage_floors = floors;
                    search();
                    stage_floors.clear();
                    share_pick = !best.empty();
                    if (share_pick)
                        std::fprintf(stderr, "strata generate: layer split auto: K=%s would give a stage fewer than %lld layers "
                                             "(a tiny expert cache there clamps the prompt chunk of every card, #1616) and "
                                             "leave that card idle; chose K=%s instead, which gives each card at least its "
                                             "share of the layers by its room for experts (%.1f ms per decode window, not %.1f; "
                                             "--layer-split N sets it by hand, #2644)\n", fmt(first).c_str(),
                                     (long long) strata::program::split_rules::kMinStageLayers, fmt(best).c_str(), best_ms,
                                     first_ms);
                }
            }
            if (!share_pick) {
                best.clear();
                best_ms = 1e30; best_max = 1e30; best_mass = 0; best_held = 0;
                min_stage_layers = strata::program::split_rules::kMinStageLayers;
                search();
                min_stage_layers = 1;
                if (best.empty()) {
                    best = first; best_ms = first_ms;
                    std::fprintf(stderr, "strata generate: layer split auto: K=%s gives a stage fewer than %lld layers (a "
                                         "tiny expert cache clamps the prompt chunk, #1616), but no placement with at least "
                                         "that many layers can start; keeping it\n", fmt(first).c_str(),
                                 (long long) strata::program::split_rules::kMinStageLayers);
                } else {
                    std::fprintf(stderr, "strata generate: layer split auto: K=%s would give a stage fewer than %lld layers "
                                         "(a tiny expert cache there clamps the prompt chunk of every card, #1616); chose "
                                         "K=%s instead (%.1f ms per decode window, not %.1f)\n", fmt(first).c_str(),
                                 (long long) strata::program::split_rules::kMinStageLayers, fmt(best).c_str(), best_ms,
                                 first_ms);
                }
            }
        }
        // ---- no startable placement: fall back to proportional, and if that too is impossible, say what is short
        auto split_diagnosis = [&](const std::vector<int64_t>& at) {
            const int64_t c = 512;
            for (int i = 0; i < ns; ++i) {
                const int dev = i == 0 ? 0 : stages[(size_t) i - 1]->dev;
                const int64_t lb = i == 0 ? 0 : at[(size_t) i - 1];
                const int64_t le = i + 1 < ns ? at[(size_t) i] : g.n_layers;
                const uint64_t cn = chunk_bytes(lb, c);
                const int64_t room_mib = (int64_t) (stage_left(i, lb, le) >> 20);
                std::fprintf(stderr, "strata generate:   CUDA%d: a 512-token prompt needs %lld MiB of its own buffers "
                                     "(+512 MiB headroom); %lld MiB is left for them after its session and cache\n",
                             dev, (long long) (cn >> 20), (long long) room_mib);
            }
            std::fprintf(stderr, "strata generate: to make room: a smaller --max-context, --prefill 512, a smaller "
                                 "--vram-reserve-mib, an explicit --layer-split, or close other programs using the GPU\n");
        };
        // THE LAYER SPLIT'S SPILL WALK, STEP 2: THE KV WINDOW DOWN.  No placement can start the prompt path with the window asked for: the sessions of the cards are smaller with a
        // smaller one (the rest of the K/V streams from pinned RAM), so the search runs again at 20480, 8192, 4096 cells a layer (the engine's smallest) and keeps the first window
        // that has a startable placement.  The context and the number of requests are not touched.  Never reached by a start that has a placement.
        if (best.empty() && std::getenv("STRATA_SPILL_OFF") == nullptr && spill_discrete_gpu()) {
            const int64_t kv_asked = o.kv_resident;
            for (int64_t w; (w = strata::program::split_walk::next_kv_window(o.kv_resident, o.max_context, strata::core::qsa_kv_resident_min())) > 0;) {
                o.kv_resident = w;
                strata::core::qsa_set_kv_resident(w);
                search();
                if (!best.empty()) {
                    std::fprintf(stderr, "strata generate: short of GPU memory: the KV window is %lld cells a layer in VRAM instead of %s, the rest is read from RAM: the context "
                                         "(%lld tokens) is unchanged\n", (long long) w,
                                 kv_asked > 0 ? std::to_string((long long) kv_asked).c_str() : "the whole context", (long long) o.max_context);
                    break;
                }
            }
            if (best.empty()) {
                o.kv_resident = kv_asked;
                strata::core::qsa_set_kv_resident(kv_asked);
            }
        }
        if (best.empty()) {
            // recommend, never force: with nothing startable on paper the search runs again without the gate, so the
            // run is as it was before the gate, and what is short is said
            std::fprintf(stderr, "strata generate: layer split auto: no placement can start the prompt path on the "
                                 "figures here; choosing by decode speed alone\n");
            gate_on = false;
            // but not a placement whose later card has no room for one expert slot: that card's cache step ends the start ("expert cache: no
            // room"), and the server starts again without a drafter.  With none that has, the pick is as before.
            slot_floor = true;
            search();
            slot_floor = false;
            if (best.empty()) search();
            if (!best.empty()) split_diagnosis(best);
        }
        if (best.empty()) {
            std::fprintf(stderr, "strata generate: --layer-split auto: no valid split for %d GPUs (this model has %lld layers)\n",
                         ns, (long long) g.n_layers);
            return 2;
        }
        if (!carve_ok) {   // `carve_bytes` reports through `err`; it is called from the search, which cannot return
            std::fprintf(stderr, "strata generate: %s\n", err.c_str());
            return 1;
        }
        split_at = best;
        std::string ks;
        for (const int64_t k : split_at) ks += (ks.empty() ? "" : ",") + std::to_string(k);
        std::fprintf(stderr, "strata generate: layer split auto: K=%s - predicted %.1f ms per decode window; the caches "
                             "hold %lld of %zu profiled pairs (~%.1f%% of the routed mass), best of %lld placements\n",
                     ks.c_str(), best_ms, (long long) best_held, profile.size(), 100.0 * best_mass, (long long) tried);
        // #1428: a near tie on a mixed pair.  The model prices a decode window only (the prompt path is not in it), and on
        // cards of different speed or link the winner can flip within a few percent of error: say which other split is
        // almost as good, so the user can try it.  Recommend, never force: this only prints.
        {
            const double lo = *std::min_element(layer_ms.begin(), layer_ms.end());
            const double hi = *std::max_element(layer_ms.begin(), layer_ms.end());
            const double llo = *std::min_element(link_scale.begin(), link_scale.end());
            const double lhi = *std::max_element(link_scale.begin(), link_scale.end());
            const bool mixed = hi > lo * 1.10 || lhi > llo * 1.10;
            const double near_pct = std::getenv("STRATA_SPLIT_NEAR_TIE_PCT") ? std::atof(std::getenv("STRATA_SPLIT_NEAR_TIE_PCT")) : 4.0;
            if (mixed && near_pct > 0 && ns <= 3 && best_ms > 0 && !priced.empty()) {
                const std::vector<int64_t>* alt = nullptr;
                double alt_ms = 1e30;
                for (const auto& pc : priced) {
                    if (pc.first > best_ms * (1.0 + near_pct / 100.0) || pc.first >= alt_ms) continue;
                    int64_t dist = 0;   // how far the other split's boundaries lie from the chosen one's
                    for (size_t i = 0; i < pc.second.size() && i < best.size(); ++i)
                        dist = std::max<int64_t>(dist, std::llabs(pc.second[i] - best[i]));
                    if (dist < 3) continue;   // the neighbour one layer over is not a different split
                    if (gate_on && !can_start(parts_of(pc.second))) continue;
                    alt = &pc.second;
                    alt_ms = pc.first;
                }
                if (alt != nullptr) {
                    std::string as;
                    for (const int64_t k : *alt) as += (as.empty() ? "" : ",") + std::to_string(k);
                    std::fprintf(stderr, "strata generate: layer split auto: NEAR TIE - K=%s is predicted %.1f ms per decode "
                                         "window, within %.1f%% of K=%s (%.1f ms); the cards differ, so the prediction may not "
                                         "rank them (it prices decode, not the prompt). To try the other: --layer-split %s\n",
                                 as.c_str(), alt_ms, 100.0 * (alt_ms / best_ms - 1.0), ks.c_str(), best_ms, as.c_str());
                }
            }
        }
        // #6758: fewer cards (split_rules.hpp).  The same model predicts this placement without its first stages, down to
        // the last card alone.  The search does not predict these cases.  This block only prints a line, as the NEAR TIE
        // block does.
        if (const double fewer_pct = strata::program::split_rules::fewer_cards_pct_resolve(std::getenv("STRATA_SPLIT_FEWER_PCT"));
            fewer_pct > 0.0 && best_ms > 0.0) {
            // STRATA_SPLIT_FEWER_PCT is a number in percent (`fewer_cards_pct_resolve` reads it with strtod).  0 disables
            // this block.
            // `predict` reports a failed carve through `err` and `carve_ok`.  This advice must not stop a start.  Thus the
            // block restores `err` and sets `carve_ok` to true after the predictions.
            const std::string err_was = err;
            std::vector<double> without;
            for (int drop = 1; drop < ns; ++drop) {
                double hm = 0;
                int64_t held = 0;
                without.push_back(predict(strata::program::split_rules::without_first(best, drop), hm, held));
            }
            const bool carve_fine = carve_ok;
            carve_ok = true;
            err = err_was;
            {   // `predict` writes its fill to `used` and `held_cnt`.  This call writes the fill of the chosen placement again.
                double hm = 0;
                int64_t held = 0;
                (void) predict(best, hm, held);
            }
            const int leave = carve_fine ? strata::program::split_rules::fewer_cards(best_ms, without, fewer_pct) : 0;
            if (leave > 0) {
                // The line gives each card with its engine number and its model name.  The server puts the faster card last
                // (#1352).  Thus CUDA1 here can be "gpu": 0 in the server config, and a number alone can identify the wrong card.
                std::string gone, kept;
                std::vector<int> kept_devs;
                for (int i = 0; i < ns; ++i) {
                    const int dev = i == 0 ? 0 : stages[(size_t) i - 1]->dev;
                    if (i >= leave) kept_devs.push_back(dev);
                    std::string& s = i < leave ? gone : kept;
                    s += (s.empty() ? "CUDA" : ", CUDA") + std::to_string(dev);
                    cudaDeviceProp prop{};
                    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) s += std::string(" (") + prop.name + ")";
                    else (void) cudaGetLastError();
                }
                const double ms = without[(size_t) leave - 1];
                std::fprintf(stderr, "%s\n", strata::program::split_rules::fewer_cards_advice(gone, kept, kept_devs, ms, best_ms, ks).c_str());
            }
        }
    }
    for (size_t i = 0; i < split_at.size(); ++i)
        if (split_at[i] >= g.n_layers) {
            std::fprintf(stderr, "strata generate: --layer-split: layer %lld is past the last (%lld)\n",
                         (long long) split_at[i], (long long) (g.n_layers - 1));
            return 2;
        }
    // ---- the trimmed stage weights (see above): each card reloads only its own layers' dense weights.  Nothing
    // holds a pointer into the old copies yet but the PLE's six layer-1 weights, which are wired again.
    if (trim) {
        auto reload = [&](int dev, int64_t lo, int64_t hi, void*& base, uint64_t& base_bytes,
                          strata::core::WeightTable& table, strata::core::NativeDense& dense) -> bool {
            const strata::core::OnDevice on(dev);
            std::set<std::string> sk = skip;
            for (int64_t l = 0; l < g.n_layers; ++l)
                if (l < lo || l >= hi) sk.insert(layer_rows[(size_t) l].begin(), layer_rows[(size_t) l].end());
            uint64_t bytes = 0;
            if (!strata::core::WeightTable::pool_bytes(o.pack, bytes, err, &sk)) return false;
            dense.release();
            // the process-wide range that `load` also reads may be stale from an earlier stage's
            // set_layer_range (an explicit split loads its later stages eagerly): reset it to ours
            strata::core::NativeDense::set_layer_range((int) lo, (int) hi);
            table = strata::core::WeightTable{};
            cudaFree(base);
            base = nullptr;
            if (cudaMalloc(&base, bytes) != cudaSuccess) {
                cudaGetLastError();
                err = "the trimmed weight arena could not be allocated";
                return false;
            }
            base_bytes = bytes;
            return table.load(o.pack, base, bytes, err, &sk) &&
                   (o.native_dense_gguf.empty() ||
                    dense.load(o.native_dense_gguf, table, err, o.native_ple_key, lo, hi));
        };
        const int64_t before = trim_prefix[(size_t) g.n_layers];
        std::string kept;
        // CUDA0 only: the later stages' trimmed weights are loaded by upstream's `late_weights` loop below
        // (which also verifies the split search's pricing), and this block runs before it - reloading them
        // here too would leave `native dense: already loaded`.
        {
            const int64_t lo = 0, hi = split_at.empty() ? g.n_layers : split_at[0];
            const bool ok = reload(0, lo, hi, arena, pool_bytes, wt, native_dense) &&
                            (o.ple_gguf.empty() || wire_ple(wt));
            if (!ok) {
                std::fprintf(stderr, "strata generate: layer split, CUDA0: its own layers' weights: %s\n",
                             err.c_str());
                return 1;
            }
            kept += std::string("CUDA0 ") + std::to_string(lo) + "-" + std::to_string(hi - 1) + " (" +
                    std::to_string(trim_frees(lo, hi) >> 20) + " MiB freed)";
        }
        std::fprintf(stderr, "strata generate: layer split: CUDA0 keeps only its own layers' dense weights "
                             "(%.2f GiB in all): %s (the later cards trim in late_weights)\n",
                     (double) before / 1073741824.0, kept.c_str());
    }
    // the stage that runs a layer (0: CUDA0's)
    const auto& stage_of = state.stage_of.emplace(StageOf{split_at});
    // the whole ranking, hottest first, before each stage takes its own layers' share: the resident RAM copy ranks
    // the experts no GPU holds over ALL the layers (with CUDA0's share alone, a copy that did not fit kept only layers
    // 0..K-1's experts and read every later layer's from the files)
    auto& profile_all = state.profile_all.emplace();
    if (multi_gpu) {
        profile_all = profile;
        std::vector<std::pair<int32_t, int32_t>> mine;
        for (const auto& pr : profile) {
            const int st = stage_of(pr.first);
            (st == 0 ? mine : stages[(size_t) st - 1]->profile).push_back(pr);
        }
        profile.swap(mine);
        for (size_t i = 0; i < stages.size(); ++i) {
            stages[i]->lb = split_at[i];
            stages[i]->le = i + 1 < stages.size() ? split_at[i + 1] : g.n_layers;
        }
    }

    // ---- `--layer-split auto` with the trim asked: THE STAGES' WEIGHTS, NOW THAT THE SPLIT IS KNOWN.  Each later card
    // loads the dense weights of the layers it runs and nothing else (before this they loaded in the loop above, a
    // full copy per card: on the 4-way IQ3_S rig CUDA1 3650 expert slots, CUDA2 1241, CUDA3 533 and a 768-token prompt
    // chunk; carved 4608 / 2485 / 1772 and 6144).  The search priced these arenas from the pack index (`stage_pool`).
    if (late_weights)
        for (size_t i = 0; i < stages.size(); ++i) {
            GpuStage& st = *stages[i];
            const strata::core::OnDevice on(st.dev);
            size_t before = 0, total_b = 0;   // what this stage's load really costs, against what the search priced
            cudaMemGetInfo(&before, &total_b);
            if (!load_stage_weights(st, st.lb, st.le, true)) return 1;
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            {
                // under-pricing (past a few MiB of rounding) is what put layers on a card that could not hold them (#1238); a little over-pricing is
                // by design (a granule per matrix runs ~0.8% high).  Past 5% the pricing has drifted from the loading.
                const uint64_t took = before > fb ? (uint64_t) (before - fb) : 0;
                const uint64_t priced = carve_bytes(st.lb, st.le);
                if (priced + (8ull << 20) < took || (priced > took && priced - took > took / 20)) {   // 8 MiB: the card reports its free memory in 2 MiB steps
                    std::fprintf(stderr, "strata generate: layer split, CUDA%d: WARNING the split search priced this "
                                         "stage's weights at %llu MiB, it took %llu MiB\n", st.dev,
                                 (unsigned long long) (priced >> 20), (unsigned long long) (took >> 20));
                    // which part drifted: the projections (priced next to what `load` allocated) or the rest
                    const auto dm = carve_dense_memo.find(std::make_pair(st.lb, st.le));
                    const uint64_t dense_priced = dm != carve_dense_memo.end() ? dm->second : 0;
                    std::fprintf(stderr, "strata generate: layer split, CUDA%d: projections priced %llu MiB, loaded %llu MiB; "
                                         "the rest priced %llu MiB, took %llu MiB\n", st.dev,
                                 (unsigned long long) (dense_priced >> 20), (unsigned long long) (st.dense.allocated_bytes() >> 20),
                                 (unsigned long long) ((priced - std::min(priced, dense_priced)) >> 20),
                                 (unsigned long long) ((took - std::min(took, (uint64_t) st.dense.allocated_bytes())) >> 20));
                }
            }
            std::fprintf(stderr, "strata generate: layer split: CUDA%d holds its weights; %.2f GiB free (its session "
                                 "follows)\n", st.dev, (double) fb / 1073741824.0);
        }

    // ---- CUDA0's session, and the stages' sessions: sized to each device's own layer range (the carve).  A
    // stage that runs [lb, le) carves only those layers' GDN rows and QSA pools - before the carve every stage
    // held all 48 layers' state whatever layers it ran, which is the same disease the chunked-QSA-prefill PR
    // fixed in llama.cpp: allocation sized by the whole model instead of the device's own work.
    {
        const strata::core::OnDevice on0(primary_device);   // STRATA_PRIMARY_DEVICE (upstream: a literal 0)
        const int64_t hi0 = multi_gpu ? split_at[0] : -1;
        // the elastic K/V (--kv-grow, see kvg_ensure): one GPU, the whole K/V in VRAM (no streaming), a profiled cache
        // that can give slots up, and every expert in RAM for the CPU to compute the ones it gives up
        {
            const char* ev = std::getenv("STRATA_KV_GROW");
            bool remote = false;
            for (const int r : o.expert_cache_remote) remote = remote || r > 0;
            const bool asked = ev != nullptr && ev[0] != '\0' ? ev[0] != '0' : o.kv_grow;
            const char* res_ev = std::getenv("STRATA_KV_GROW_RESIDENT");
            const bool allow_resident = (res_ev == nullptr || res_ev[0] == '\0') ? true : (res_ev[0] != '0');
            const bool on = asked && !multi_gpu && o.kv_resident <= 0 &&
                            !o.expert_profile.empty() && (!o.resident_cpu_experts || allow_resident) && o.expert_cache != 0 && !remote &&
                            strata::core::vmm_available() &&
                            // --vram-elastic's cache is not one VMM range; --batch uses per-slot elastic pools
                            !o.vram_elastic && o.peer_device < 0;
            if (asked && !on)
                std::fprintf(stderr, "strata generate: --kv-grow is off (one GPU, a profile, the whole K/V in VRAM, "
                                     "every expert in RAM, no --vram-elastic or --peer-device)\n");
            const int64_t env_init_cells = strata::core::prefill_vram::read_env_i64("STRATA_KV_GROW_INIT", -1);
            const int64_t env_init_batch_cells = strata::core::prefill_vram::read_env_i64("STRATA_KV_GROW_INIT_BATCH", -1);
            const int64_t init_cells = strata::core::prefill_vram::effective_kv_grow_init_cells(
                o.serve, o.batch, env_init_cells, env_init_batch_cells);
#if !defined(_WIN32)
            if (on && o.batch <= 1 && std::getenv("STRATA_KV_SLAB_RECLAIM") == nullptr) {
                // W148: SharedLayerKvSlab is only meaningful for multi-slot batching (batch >= 2);
                // disabling it in solo mode avoids kv_append_q4 IMA on solo elastic K/V growth.
                setenv("STRATA_KV_SLAB_RECLAIM", "0", 0);
            }
#endif
            strata::core::qsa_set_kv_elastic(on, init_cells);
            strata::core::ExpertCache::set_vmm(on);
            if (on) {
                const int64_t va_slots = strata::core::vram_reclaim::compute_surplus_va_slots(
                    1, g.n_layers * g.n_expert,
                    strata::core::vram_reclaim::read_env_i64("STRATA_XCACHE_SURPLUS_VA_SLOTS", -1));
                // Reserve VA-only tail headroom (0 B physical VRAM) for dynamic VMM surplus-to-xcache growth.
                const uint64_t approx_stride = 1179648ull;  // ~1.125 MiB conservative upper bound per slot
                strata::core::ExpertCache::set_vmm_va_headroom_bytes((uint64_t) va_slots * approx_stride);
            }
        }
        if (cudaMalloc(&sbuf, strata::core::session_bytes(g, o.max_context, K, 0, hi0)) != cudaSuccess) {
            std::fprintf(stderr, "strata generate: session state allocation failed\n");
            return 1;
        }
        if (strata::core::session_init(g, o.max_context, K, sbuf, ss, 0, hi0) == 0) {
            std::fprintf(stderr, "strata generate: session_init failed\n");
            return 1;
        }
        if (g.n_qsa_layers() > 0 && ss.qsa_states[ss.qsa_primary()].kv_mode == 1)
            std::fprintf(stderr, "strata generate: KV streaming: %lld of %lld cells per QSA layer in VRAM, the K/V in "
                                 "%.2f GiB of pinned RAM\n",
                         (long long) (ss.qsa_states[ss.qsa_primary()].n_slots * 4),
                         (long long) o.max_context, (double) strata::core::qsa_kv_host_bytes() / 1073741824.0);
        // the PLE block above built everything but the history, which session_init has just carved
        ss.ple.hist = ss.ple_hist;
        // (#167) generate mode starts from an empty sequence, and nothing else zeroes this state before the prompt
        // path or the verifier reads it (--serve zeroes it per request when nothing is reused)
        strata::core::session_zero(ss, g, nullptr, main_cs);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "strata generate: zeroing the session state failed\n");
            return 1;
        }
        if (!o.ple_gguf.empty()) {
            if (!ss.ple.ready()) {
                std::fprintf(stderr, "strata generate: the PLE run is not ready after construction\n");
                return 1;
            }
            std::fprintf(stderr, "strata generate: PLE on, table %llu rows of %s\n",
                         (unsigned long long) ple_table.rows(), o.ple_gguf.c_str());
        }
    }
    mem_mark("the session (KV, GDN state, PLE history)");
    for (size_t i = 0; i < stages.size(); ++i) {
        GpuStage& st = *stages[i];
        const strata::core::OnDevice on(st.dev);
        void* sbuf_s = nullptr;
        if (cudaMalloc(&sbuf_s, strata::core::session_bytes(g, o.max_context, K, st.lb, st.le)) != cudaSuccess ||
            strata::core::session_init(g, o.max_context, K, sbuf_s, st.ss, st.lb, st.le) == 0) {
            std::fprintf(stderr, "strata generate: layer split, CUDA%d: the session state failed\n", st.dev);
            return 1;
        }
        const bool last = i + 1 == stages.size();
        const strata::core::WeightRef* wo_s = st.wt.find("output.weight");
        if (wo_s == nullptr ||
            (last && !o.native_head_gguf.empty() && !st.head.load(o.native_head_shards, g.n_embd, wo_s->ne1, err))) {
            std::fprintf(stderr, "strata generate: layer split, CUDA%d head: %s%s\n", st.dev,
                         wo_s == nullptr ? "output.weight is missing" : err.c_str(),
                         wo_s == nullptr ? "" : vram_free_note().c_str());
            return 1;
        }
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        std::fprintf(stderr, "strata generate: layer split: CUDA%d holds its weights, session [%lld, %lld)%s; "
                             "%.2f GiB free\n", st.dev, (long long) st.lb, (long long) st.le,
                     last ? " and the head" : "", (double) fb / 1073741824.0);
    }

    state.arena = arena;
    state.d_mrope = d_mrope;
    state.cvec_digest = cvec_digest;
    state.sbuf = sbuf;
    state.main_stream = main_stream;
    state.main_cs = main_cs;
    state.half_stride = half_stride;
    state.half_dump = half_dump;
    state.half_stage = half_stage;
    state.ple_lock_by_policy = ple_lock_by_policy;
    state.d_parts = d_parts;
    state.df2_solo = df2_solo;
    state.last_st = last_st;
    state.mtp_first = mtp_first;
    state.df2_first = df2_first;
    state.pf_borrow = pf_borrow;
    state.split_pf_mib = split_pf_mib;
    state.kPipeWindowMib = kPipeWindowMib;
    return std::nullopt;
}

}  // namespace strata::program::startup
