#include "strata/core/logit_bias.hpp"
#include "strata/core/tap_plan.hpp"
#include "strata/core/adapt_exchange_guard.hpp"
#include "strata/core/shmem_compact.hpp"
#include "strata/core/prefill_vram_guard.hpp"
#include "strata/prefill/w29_01_prefill_2k_3k.hpp"
#include "strata/core/vram_reclaim_surplus.hpp"
#include "strata/core/w36_decode_push.hpp"
#include "strata/core/batch_coalesce_scheduler.hpp"
#include "strata/core/graph_prio_deadlock_guard.hpp"
#include "strata/core/heap_compact.hpp"
#include "strata/core/startup_load_opt.hpp"
#include "strata/core/solo_parity_recovery_policy.hpp"
#include "strata/core/commit_emit_fastpath.hpp"
#include "strata/core/gdn_vmm_policy.hpp"
#include "strata/core/kv_slab_compaction.hpp"
#include "strata/core/verify_tail_fastpath.hpp"
// src/program/generate.cpp - P2.S6: `strata generate`.
//
// THE DRIVER, and the first program in this project that answers a question.  Everything below it is a
// component; this is the thing that composes them into a token:
//
//     embed_row(token)  ->  48 captured layer graphs (the CPU expert pool behind the doorbell)  ->
//     lm_head(R)        ->  sample        ->  embed_row(next)  ->  ...
//
// WHAT IT IS NOT.  There is no tokenizer here.  `pack/full/tokenizer/` and `tools/strata_tokenizer.py` exist,
// and a C++ BPE is Phase 1's deliverable rather than this program's, so the prompt arrives as IDS via
// `--tokens`.  That is not a placeholder: it is exactly what Gate C1 needs, because C1 compares logits against
// llama.cpp on the SAME ids, and a tokenizer on only one side of that comparison is a second variable.
//
// AND IT IS PHASE 2, so hit rate is `h = 0` and the number it prints is slow on purpose
// (`phase-2-correct-engine.md:5-9`).  What it is FOR is the honest tok/s figure and the logit dump.

#include "strata/platform/memory.hpp"
#include "strata/platform/cpu_relax.hpp"
#include "strata/platform/numa_balancing.hpp"
#include "strata/core/win_hip_risky.hpp"
#include "strata/platform/io_priority.hpp"
#include "strata/core/adapt_async_default.hpp"
#include "strata/core/kv_echo.hpp"
#include "strata/core/arch_defaults.hpp"
#include "strata/core/prompt_checkpoint_grid.hpp"
#include "strata/core/reader_room.hpp"
#include "strata/core/residency_trim.hpp"
#include "strata/core/kfd_settle.hpp"
#include "strata/core/kfd_quiet.hpp"
#include "strata/core/kpack_path.hpp"
#include "strata/core/volta_forever.hpp"
#include "strata/core/device_error_exit.hpp"
#include "strata/core/pcie_qos.hpp"
#include "strata/core/async_swap_pipeline.hpp"
#if defined(STRATA_USE_HIP) && defined(__linux__)
#include "strata/kernels/fused_gr.hpp"   // fused_gr_check, called early on an integrated gfx11 (kfd_quiet.hpp, LOAD)
#endif
#include "strata/core/page_cache_drop.hpp"
#include "strata/core/nvme_zero_read_decode.hpp"
#include "strata/core/ram_complement_tuner.hpp"
#include "strata/core/gfx11_extra.hpp"
#include "strata/core/rdna23_opt.hpp"
#include "strata/core/gfx12_chunk.hpp"
#include "strata/core/nv_chunk.hpp"
#include "strata/core/nv_defaults.hpp"
#include "strata/core/sm75_telemetry.hpp"
#include "strata/core/watchdog_limits.hpp"
#include "strata/core/adapt_coverage_rules.hpp"
#include "strata/core/low_vram_rules.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/core/batch_telemetry.hpp"
#include "strata/core/dma_batch.hpp"
#include "strata/program/adaptive_range.hpp"
#include "strata/program/adaptive_slot_budget.hpp"
#include "strata/program/wide_verify_cap.hpp"
#include "strata/core/run_manifest.hpp"
#include "strata/core/device.hpp"
#include "strata/core/remote_expert_opt.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/nonuniform_expert_budget.hpp"
#include "strata/core/expert_nibble.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/lookup_default.hpp"
#include "strata/core/serve_stop_bound.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/session_save_reclaim.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/core/conversation_spill.hpp"
#include "strata/core/park_pool_policy.hpp"
#include "strata/core/auto_cache.hpp"
#include "strata/core/ple_residency.hpp"
#include "strata/core/resident_ram_copy.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/coupled_draft.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/foresight_swap.hpp"
#include "strata/core/device_hits_async_telemetry.hpp"
#include "strata/core/markov_expert_pred.hpp"
#include "strata/core/vram_hit_live_tuner.hpp"
#include "strata/core/pinned.hpp"
#include "strata/core/pin_budget.hpp"
#include "strata/core/uma_cache.hpp"
#include "strata/core/remote_experts.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/peer_autonomous_policy.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/core/halo_q4.hpp"
#include "strata/core/kv_grow_rules.hpp"
#include "strata/core/layout.hpp"
#include "strata/core/session.hpp"
#include "strata/core/weights.hpp"
#include "strata/prefill/moe_fp4_tc.hpp"
#include "strata/quant/nvfp4_recipe.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/card_node.hpp"
#include "strata/kernels/cpu/numa_pool.hpp"
#include "strata/platform/home_cpus.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_gdn.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/spill_gate.hpp"
#include "strata/core/pcie_share_rule.hpp"
#include "strata/core/verify.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/gated_proposal.hpp"
#if defined(STRATA_HAVE_DFLASH2)
#include "strata/core/dflash2.hpp"
#include "strata/core/draft_cap.hpp"
#endif
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kva.hpp"
#include "strata/prefill/kva_floor.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/prefill/w32_04_coread_gdn.hpp"
#include "strata/prefill/pf_fused_override.hpp"
#include "strata/prefill/own_only_switches.hpp"
#include "strata/prefill/gp100_prompt_default.hpp"
#include "strata/core/sm120_series.hpp"
#if defined(STRATA_PREFILL_MMQ)
#include "strata/prefill/moe_mmq.hpp"
#endif
#include "strata/core/native_dense.hpp"
#include "strata/program/adapt_decay.hpp"
#include "strata/program/batch_read.hpp"
#include "strata/program/logits_selection.hpp"
#include "strata/program/conv_cache.hpp"
#include "strata/program/split_rules.hpp"
#include "strata/program/stage_reserve.hpp"
#include "strata/program/split_walk.hpp"
#include "strata/program/gpu_report.hpp"
#include "strata/prefill/loan_rules.hpp"
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
#include "strata/prefill/equal_cut_rule.hpp"
#include "strata/prefill/fit_out_rule.hpp"
#endif
#include "strata/prefill/share_rules.hpp"
#include "strata/platform/host_limits.hpp"
#include "strata/program/split_ring.hpp"
#include "strata/program/prefill_plan.hpp"
#include "strata/program/draft_kv_plan.hpp"
#include "strata/program/message_boundary.hpp"
#include "strata/program/reply_branch.hpp"
#include "strata/spec/draft_policy.hpp"
#include "strata/spec/draft_vocab.hpp"
#include "strata/spec/window_rule.hpp"
#include "strata/spec/batch_row_allocator.hpp"
#include "strata/spec/ubtree.hpp"
#include "strata/spec/draft_source.hpp"
#include "strata/spec/suffix_drafter.hpp"
#include "strata/spec/hybrid_spec_chain.hpp"
#include "strata/spec/spec_throughput_controller.hpp"
#include "strata/spec/prompt_lookup_wire.hpp"
#include "strata/spec/pack_bpe_codec.hpp"
#include "strata/spec/spec_start.hpp"
#include "strata/program/bdone_drafts.hpp"
#include "strata/program/batch_groups.hpp"
#include "strata/program/par_counters.hpp"
#if defined(__linux__)
#include <execinfo.h>
#include <fcntl.h>
#include <signal.h>
#include <unistd.h>
#endif
#include "strata/program/pipe_probe.hpp"
#include "strata/kernels/cvec.hpp"
#ifdef STRATA_WITH_LOOP
#include "strata/kernels/loop_adapter.hpp"
#endif
#include "strata/core/progress.hpp"
#include "strata/core/stream_watch.hpp"
#include "strata/core/gpu_pause_time.hpp"
#include "strata/core/vram_request_notice.hpp"
#include "strata/core/device.hpp"
#include "strata/core/emulate.hpp"
#ifndef NOMINMAX
#define NOMINMAX   // gguf_reader.hpp includes windows.h
#endif
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/family_layout.hpp"
#if defined(STRATA_HAVE_HY4_FLASH)
#include "strata/hy4flash_gguf/engine.hpp"
#endif
#if defined(STRATA_HAVE_QWEN35)
#include "strata/qwen35/engine.hpp"
#endif
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#include <tlhelp32.h>
#include <dbghelp.h>
#include <io.h>

#include "strata/platform/commit.hpp"
#else
#include <unistd.h>
#include <cerrno>
#include <sys/stat.h>
#if !defined(__APPLE__)   // major() / minor(): <sys/types.h> on macOS
#include <sys/sysmacros.h>
#endif
#endif

#include <cuda_runtime.h>
#include "strata/core/nv8211.hpp"
// REVIEW-NV M3: the engine's main card takes the #8211 drafting / batching defaults (a CUDA card of the strata/core/nv8211.hpp table).  Set once at
// start; false on HIP, Metal and SYCL, which keep the 0.1.75.1 defaults (STRATA_SUFFIX_SHADOW, STRATA_BATCH_WIDE_DF2, STRATA_BATCH_ASYNC_COMMIT,
// STRATA_SOLO_DF2_DEFER, the pipelined-groups MTP rows and the suffix index; each switch still wins in both directions).
static bool g_nv8211_main = false;
#if defined(STRATA_GPU_METAL)
namespace strata::metal_engine {
void set_model_shard(const char* shard1);   // metal/src/engine/window.cpp
void set_batch_slots(int n);   // metal/src/engine/window.cpp: how many --batch slots the window keeps state for
#if defined(STRATA_GPU_METAL)  // loop-metal
void loop_adapter_set(const char* path, int passes);   // metal/src/engine/loop.inc: --loop-adapter
void loop_coda_set(const char* sel);                  // metal/src/engine/loop.inc: --loop-coda universal|compact
#endif
// batch slot b <-> the main sequence: the running state (unless kv_only) and the first `upto` cells of K/V
bool window_slot_copy_main(bool into_slot, int slot, int64_t upto, bool kv_only, std::string& err);
std::string draft_vocab_default();   // metal/src/engine/window.cpp: the packaged default draft subset (data/draft_vocab.bin)
bool draft_vocab_whole_head();       // STRATA_METAL_DRAFT_VOCAB=full
}
#endif

#include <array>
#include <chrono>
#include <algorithm>
#include <memory>
#include <iostream>
#include <functional>
#include <future>
#include <thread>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <optional>
#include <new>
#include <charconv>
#include <cmath>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <exception>
#include <stdexcept>
#include <string>
#include <set>
#include <unordered_map>
#include <vector>
#include "generate_cli.hpp"
#include "generate_diag.hpp"
#include "decode/cli_generation.hpp"
#include "prefill/host_plan.hpp"
#include "prefill/read_windows.hpp"
#include "prefill/read_part.hpp"
#include "startup/stage_plan.hpp"
#include "startup/batch_draft.hpp"
#include "decode/batch_slot.hpp"
#include "decode/batch_timings.hpp"
#include "spec/dflash2_inflight.hpp"
#include "prefill/lend_plan.hpp"
#include "runtime/kv_runtime.hpp"
#include "startup/ple_setup.hpp"
#include "startup/model_bootstrap.hpp"
#include "startup/weight_stages.hpp"
#include "startup/expert_storage.hpp"


#include "decode/async_stdout.hpp"
#include "decode/batch_step.hpp"
#include "decode/piped_groups.hpp"
#include "decode/pipeline_windows.hpp"
#include "startup/resident_experts.hpp"
#include "runtime/conversation_runtime.hpp"
#include "serve/request_loop.hpp"

// STRATA_DF2_TAP_DUMP=FILE (research, off by default): every prompt tap batch the DFlash2 context takes is appended to FILE as
// int64 pos0, int64 rows, then rows x floats_per_row float32 (the tap rows [rows][taps][n_embd]), for the layer-major / chunk-major
// equivalence test (DF-08).  Nothing runs without the variable.
#include "runtime/generate_helpers.hpp"
#include "serve/adaptive_tier.hpp"
using namespace strata::program::helpers;
#include "serve/serve_draft_helpers.hpp"
#include "serve/serve_mode.hpp"
using namespace strata::program::serve_draft;

namespace {
namespace nib = strata::core::nibble;
// llama.cpp's MMQ prompt kernels are in this build (STRATA_PREFILL_MMQ, defined on strata_prefill only): the start-up lines that name them ask
#if defined(STRATA_PREFILL_MMQ)
[[maybe_unused]] constexpr bool kMmqBuilt = true;
#else
[[maybe_unused]] constexpr bool kMmqBuilt = false;
#endif
using strata::program::cli::Options;
using strata::program::cli::usage;

using strata::program::cli::adapt_lag;


// ---- --serve's conversation cache.  A chat or an agent sends the whole conversation again with every request, and
// reading it again is what made a long session wait minutes for every turn.  What a sequence leaves behind splits in
// two, and only one half needs copying:
//   * POSITIONAL state - the KV cache of the 12 QSA layers and their pooled indexer keys, the draft layer's KV.  A
//     cell is written once for its position and read only by later positions (the block scores take `dead` for the
//     block being filled, never its pooled row), so rewinding to a position just means writing from there again.
//   * RUNNING state - the 36 GDN recurrences and conv histories, each QSA layer's indexer tail (the unfinished
//     block's raw keys) and the PLE's normalized history.  Each describes "everything so far" and cannot be
//     rewound, so a checkpoint is a copy of exactly these: ~118 MB, the same set the verifier snapshots to roll
//     back rejected drafts.
// A checkpoint is only valid while the positional cells below it still hold ITS tokens, so the serve loop keeps
// just the checkpoints that are prefixes of the tokens the session holds now.
using ImgKey = strata::core::ConversationImageKey;
using ConvCheckpoint = strata::core::ConversationCheckpoint;

using ConvStateSizes = strata::core::ConversationStateSizes;


using strata::program::startup::NibbleCache;

/// With STRATA_EXPERT_NIBBLE=1, why this start cannot have 4-bit slots (empty: nothing here stops it): what the build,
/// the GPUs, the environment and the options decide, before anything is allocated.  The full residency, the loans and
/// the prompt chunk are checked where they are known.
using strata::program::cli::nibble_refusal;

}  // namespace

using strata::program::ple_setup::ple_direct_rows_per_s;

#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
// The R9700 / RX 9000 "bimodal prompt speed" (0.2.0 known limit).  The runtime opens the process's hardware queues
// lazily, as the first stream of each kind is used, and the kernel's scheduler (MES) puts a queue on one of the
// card's compute pipes when the queue first gets work.  The loader threads reach their streams in a different order
// every start, so in about half of the starts the prompt path's two busy queues (the compute stream and the expert
// staging stream) landed on the SAME pipe: every one of the ~30,000 hand-offs of a prompt then waits for the pipe to
// switch queues, and a 4K prompt reads 13% slower (p620, 1,980 vs 2,290 tok/s).  Opening the queues here, one after
// the other on the main thread and before any other thread exists, makes the placement the same in every start (and
// it is the fast one).  Streams are destroyed again; the runtime keeps the queues.
//   Two queues are enough (R9700, "nn": 0 slow of 32 fresh starts, unprimed 10 of 32); five (nnnnh) fixed the starts too but cost
//   decode 2 to 3.6% and two expert slots, four normal ones did not even fix the starts.
//   STRATA_HIP_QUEUE_PRIME unset: gfx1200 / gfx1201 on Linux only, "nn" (not when GPU_MAX_HW_QUEUES is 1 or 2, #3480); "0": off; any other string is a spec
//   ('n' = a stream at the default priority, 'h' = at the highest) for experiments on other cards.
using strata::program::diag::prime_hw_queues;
#endif

using strata::program::diag::exit_gpu_fatal;
using strata::program::diag::exit_if_gpu_fatal;

namespace {
// The client-cancel flag for the prompt read (the engine half of #962/#3675): the stdin reader thread and the
// in_shared stop flag live below where the E-9 on_chunk lambda needs the flag, so a file-scope atomic carries it.
std::atomic<bool> g_prompt_stop_req{false};

}

// --deterministic / STRATA_DETERMINISTIC=1 (opt-in, off by default; ioq-sweep 2026-12-01): which experts of a token run on the CPU and which on the GPU depends on timing
// (the adaptive tier's copies landing, the prefill's CPU share), and the CPU and GPU kernels do not give the same last bits, so two runs of the same prompt can diverge.
// This mode computes every missed expert on the GPU (--pcie-frac 1 when none is given), keeps the prefill's CPU share off (STRATA_PREFILL_CPU_SHARE=0 when it is not set) and fixes the
// draft policy's window sizes (STRATA_SPEC_FIXED=1 when it is not set; a window's size is a batch shape, and the live round times would pick it): 6 of 6 runs gave the same tokens, and two runs
// with STRATA_LOGITS_DUMP the same logits byte for byte (RTX A6000, IQ3_S pack, MTP spec 4, default cache; decode about 3% slower than the default flags).
static bool g_deterministic = false;

#if defined(STRATA_USE_HIP) && defined(_WIN32)
static int engine_main(int argc, char** argv) {   // main() is at the end of this file (#3431)
#else
using strata::program::cli::parse_i64_list;
using strata::program::diag::launch_blocking;
using strata::program::diag::mem_sample;
using strata::program::startup::GpuStage;
int main(int argc, char** argv) {
#endif
    // **UNBUFFERED, BECAUSE THE INTERESTING OUTPUT IS THE OUTPUT BEFORE A CRASH.**  `stdout` redirected to a
    // pipe or a file is block-buffered, so a program that dies loses every line it had already printed - which
    // turns "it crashed at step 7" into "it crashed somewhere", and the difference is a debugging session.
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    // A requested pipelined MTP window needs deferred commits. Keep an explicit
    // self-commit choice, but prevent architecture defaults from silently overriding the request.
    if (strata::program::batch_groups::disable_default_self_commit(std::getenv("STRATA_PIPED_MTP"), std::getenv("STRATA_BATCH_SELF_COMMIT"))) {
#if defined(_WIN32)
        _putenv_s("STRATA_BATCH_SELF_COMMIT", "0");
#else
        setenv("STRATA_BATCH_SELF_COMMIT", "0", 0);
#endif
    }
#if defined(STRATA_USE_HIP) && defined(__linux__)
    // #4866 (PR #4867): keep the kernel's NUMA scanner off the memory the GPU reads, before any thread is made or anything allocated
    // (include/strata/platform/numa_balancing.hpp: it evicted the GPU queues for minutes per start on a two-socket host).  AMD only:
    // the userptr / SVM registration of hipHostRegister is what the scanner's invalidations evict the queues for.
    if (const std::string numa = strata::platform::numa_balancing::keep_scanner_off(); !numa.empty())
        std::fprintf(stderr, "%s\n", numa.c_str());
#endif
    strata::platform::restore_normal_io_priority();   // #4733: not the low disk priority of the program that started this one
    const auto heap_compact_cfg = strata::core::heap_compact::HeapCompactConfig::from_env();
    (void) strata::core::heap_compact::configure_glibc_allocator(heap_compact_cfg);
#if defined(STRATA_USE_HIP) && defined(_WIN32)
    {   // 0.2.1.2: hipblas / libhipblaslt / rocblas are delay-loaded (CMakeLists.txt) and live in <exe folder>\rocm\bin, which only the
        // launcher puts on PATH; make the folder part of this process's DLL search, so `strata.exe --version` run straight from the
        // package folder works.  The HIP runtime and the C++ runtime sit beside the exe and are found without it.
        wchar_t exe[MAX_PATH * 2] = {};
        const DWORD n = GetModuleFileNameW(nullptr, exe, (DWORD) (sizeof(exe) / sizeof(exe[0])));
        if (n > 0 && n < sizeof(exe) / sizeof(exe[0])) {
            std::wstring dir(exe, n);
            const size_t cut = dir.find_last_of(L"\\/");
            if (cut != std::wstring::npos) {
                dir.resize(cut);
                dir += L"\\rocm\\bin";
                if (GetFileAttributesW(dir.c_str()) != INVALID_FILE_ATTRIBUTES) SetDllDirectoryW(dir.c_str());
            }
        }
    }
#endif
    // `strata --version` / `-V` (also `strata generate --version`): the version and nothing else, before any GPU is touched
    for (int i = 1; i < argc && i < 3; ++i) {
        if (std::strcmp(argv[i], "--version") == 0 || std::strcmp(argv[i], "-V") == 0) {
            std::printf("strata %s\n", STRATA_VERSION);
            return 0;
        }
        // `strata --families`: the GGUF architectures this build runs (setup asks before it installs one)
        if (std::strcmp(argv[i], "--families") == 0) {
            // hy_v4_flash only where STRATA_HY4_FLASH_RUNS is defined (not STRATA_HAVE_HY4_FLASH): the NVIDIA (CUDA) builds with
            // -DSTRATA_BUILD_HY4_FLASH=ON define it (cmake/hy4_flash_gguf.cmake); the Metal option defines only HAVE.  This list is what
            // setup and `strata launch` take as "a model of this family can be downloaded and served".
#if defined(STRATA_HY4_FLASH_RUNS) && defined(STRATA_HAVE_QWEN35)
            std::printf("qwen4exp qwen35moe hy_v4_flash\n");
#elif defined(STRATA_HY4_FLASH_RUNS)
            std::printf("qwen4exp hy_v4_flash\n");
#elif defined(STRATA_HAVE_QWEN35)
            std::printf("qwen4exp qwen35moe\n");
#else
            std::printf("qwen4exp\n");
#endif
            return 0;
        }
        // `strata --geometry`: the name of the model shape the kernels are compiled for (the geometry header's kGeometryName: flash_next for the default build);
        // Control checks it against the shape of the package's signed manifest (strata_control/shape_engine.py)
        if (std::strcmp(argv[i], "--geometry") == 0) {
            std::printf("%s\n", strata::core::kGeometryName);
            return 0;
        }
        // `strata --expert-support GU,D,N_EMBD,N_FF` (#6059): whether this BUILD has GPU expert kernels for experts of these ggml types
        // (gate/up, down) and sizes - "supported" (exit 0) or "unsupported" (exit 3); a malformed value exits 2.  Answered here, before any
        // GPU is touched (prime_hw_queues below asks the runtime for its devices): it says what the engine was compiled for, not whether a
        // card is present.  The type ids are bounded before the int cast and the sizes before any product is formed.
        if (std::strcmp(argv[i], "--expert-support") == 0) {
            std::vector<int64_t> v;
            std::string e;
            const auto type_ok = [](int64_t t) { return t >= 0 && t <= 255; };
            const auto size_ok = [](int64_t n) { return n > 0 && n <= (int64_t(1) << 20); };
            if (i + 1 >= argc || !parse_i64_list(argv[i + 1], v, e) || v.size() != 4 || !type_ok(v[0]) || !type_ok(v[1]) ||
                !size_ok(v[2]) || !size_ok(v[3])) {
                std::fprintf(stderr, "--expert-support wants GU,D,N_EMBD,N_FF: two ggml type ids (0-255) and two sizes (1-1048576)\n");
                return 2;
            }
            const bool ok = strata::kernels::native_expert_supported((int) v[0], (int) v[1], v[2], v[3]);
            std::printf("%s\n", ok ? "supported" : "unsupported");
            return ok ? 0 : 3;
        }
    }
#if (defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)) && !defined(_WIN32)
    // AMD, a file-backed arena (STRATA_ARENA_MMAP): ROCclr copies a pageable source of 1 MiB or more by locking its
    // pages in place (a GPU userptr), and keeps them - so every expert the VRAM fill copied from the mapped
    // experts.bin stayed resident, the release of the VRAM-held ones was undone by the driver at once, and a
    // 32 GB PC ran with ~0.3 GB free: the kernel swapped, and a turn's checkpoint took 25-80 s.  Above this size
    // ROCclr stages through its own pinned buffers instead; decode is unchanged (49.06 vs 49.16 ms/window).
    if (std::getenv("STRATA_ARENA_MMAP") && std::getenv("STRATA_ARENA_MMAP")[0] == '1')
        setenv("GPU_PINNED_MIN_XFER_SIZE", "1000000", 0);   // MiB; an explicit setting wins
#endif
#if defined(STRATA_USE_HIP) && defined(__linux__)
    // XFER (kfd_quiet.hpp): on an integrated gfx11 (every GPU node of the KFD topology a gfx1103 / gfx1150 / gfx1151: the class is
    // read from the topology files, since the device properties need HIP up) the same setting by default, so that no pageable
    // source of a copy (the check's vectors at load, the lent refill's blobs without a registered arena) becomes a userptr the
    // kernel can move under a running dispatch.  A value the caller set wins; STRATA_KFD_QUIET(_XFER)=0 sets nothing.
    {
        const bool cls = strata::core::kfd_quiet::nodes_in_class(strata::core::kfd_quiet::read_topology("/sys/class/kfd/kfd/topology/nodes"));
        if (const char* v = strata::core::kfd_quiet::xfer_value(cls, std::getenv("STRATA_KFD_QUIET"), std::getenv("STRATA_KFD_QUIET_XFER"),
                                                               std::getenv("GPU_PINNED_MIN_XFER_SIZE"))) {
            setenv("GPU_PINNED_MIN_XFER_SIZE", v, 0);
            if (std::getenv("STRATA_TRACE") != nullptr)
                std::fprintf(stderr, "strata trace: kfd quiet: GPU_PINNED_MIN_XFER_SIZE=%s (pageable copies staged by the runtime)\n", v);
        }
    }
    {   // #5060: a package built against a kpack ROCm carries rocBLAS's device code in <exe folder>/kpack; point the kpack loader at it
        // (kpack_path.hpp).  No such folder (every release package) = nothing set; a value the caller set wins.
        const std::string kp = strata::core::kpack_path::apply(strata::core::kpack_path::exe_dir());
        if (!kp.empty() && std::getenv("STRATA_TRACE") != nullptr) std::fprintf(stderr, "strata trace: ROCM_KPACK_PATH=%s\n", kp.c_str());
    }
#endif
    // Load every CUDA kernel when the context is created, before the expert cache takes the free VRAM — EXCEPT when
    // running on sm_70 (V100 / Titan V) through the volta-forever libcuda shim, where EAGER forces multi-minute JIT
    // translation of unused sm_80+/sm_90+/sm_120 kernels (volta_forever.hpp switches the default to LAZY).
    if (strata::core::apply_default_cuda_module_loading()) {
        std::fprintf(stderr, "strata: volta-forever detected (%s): setting CUDA_MODULE_LOADING=LAZY\n",
                     strata::core::volta_forever_version_str() ? strata::core::volta_forever_version_str() : "env");
    }
    if (launch_blocking())
        std::fprintf(stderr, "warning: CUDA_LAUNCH_BLOCKING=1: the verify windows cannot run with blocking launches, so "
                             "the first one after a prompt hangs until the watchdog ends the engine (#1341). Unset it; "
                             "STRATA_PF_STEP_SYNC=1 narrows down a failing prompt step without it\n");
    // --gpu LIST pins the visible GPUs (nvidia-smi/PCI order) from the command line instead of the caller's
    // environment: CUDA_VISIBLE_DEVICES is read at the first CUDA call, so this has to happen here, before
    // anything else.  The value itself is consumed again by the option loop below.
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) != "--gpu") continue;
        // The caller's own environment is overridden, so say so (a stale CUDA_VISIBLE_DEVICES from a launcher
        // would otherwise silently lose to the flag).
        const char* envname = "CUDA_VISIBLE_DEVICES";
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
        envname = "HIP_VISIBLE_DEVICES";   // the AMD runtime ignores CUDA_VISIBLE_DEVICES (serve/server.py sets this one)
#endif
        const char* prev = std::getenv(envname);
        if (prev && prev[0] && std::string(prev) != argv[i + 1])
            std::fprintf(stderr, "warning: --gpu %s overrides %s=%s from the environment\n", argv[i + 1], envname, prev);
#if defined(_WIN32)
        _putenv_s("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
        _putenv_s(envname, argv[i + 1]);
#else
        setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID", 1);
        setenv(envname, argv[i + 1], 1);
#endif
        break;
    }
    {   // --deterministic / STRATA_DETERMINISTIC=1: see g_deterministic above.  Nothing here runs without it.
        bool det = false;
        for (int i = 1; i < argc; ++i) if (std::string(argv[i]) == "--deterministic") det = true;
        if (const char* dv = std::getenv("STRATA_DETERMINISTIC")) det = det || (dv[0] != '\0' && dv[0] != '0');
        if (det) {
            g_deterministic = true;
            const char* sh = std::getenv("STRATA_PREFILL_CPU_SHARE");
            std::string share_note;
            if (sh == nullptr) {
#if defined(_WIN32)
                _putenv_s("STRATA_PREFILL_CPU_SHARE", "0");
#else
                setenv("STRATA_PREFILL_CPU_SHARE", "0", 0);
#endif
                share_note = "the prompt does not use CPU experts (STRATA_PREFILL_CPU_SHARE=0)";
            } else {
                share_note = std::string("STRATA_PREFILL_CPU_SHARE=") + sh + " is kept, so the prompt may not repeat exactly";
            }
            // the draft policy picks each verify window's size from live round times, and a different window is a different batch for the verifier, so two runs
            // can print different tokens: STRATA_SPEC_FIXED=1 is its fixed cost table (draft_policy.hpp), the same words it uses for --draft-costs
            if (std::getenv("STRATA_SPEC_FIXED") == nullptr) {
#if defined(_WIN32)
                _putenv_s("STRATA_SPEC_FIXED", "1");
#else
                setenv("STRATA_SPEC_FIXED", "1", 0);
#endif
                share_note += " and the window sizes follow a fixed cost table, not the round times (STRATA_SPEC_FIXED=1)";
            }
            std::fprintf(stderr, "strata: deterministic mode ON (--deterministic / STRATA_DETERMINISTIC=1): every missed expert is computed on the GPU "
                                 "(--pcie-frac 1 unless you give one) and %s, so the same prompt and settings give the same answer on every run. "
                                 "Measured on an NVIDIA card with an IQ3_S pack: decode about 3%% slower with the model mostly cached, none with a small expert cache; "
                                 "prompt speed and other cards and packs not measured yet\n", share_note.c_str());
        }
    }
    // Dispatch models with dedicated engines before entering the Flash-Next path.
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--native") != 0 && std::strcmp(argv[i], "--model") != 0) continue;
        strata::ModelFamily family = strata::ModelFamily::Unknown;
        try {
            // A split model carries general.architecture in its first shard only, and the flag may name any
            // shard, so resolve the set before reading the header.
            const strata::GgufFile meta(strata::gguf_split_paths(argv[i + 1]).front());
            family = strata::model_family(meta);
        } catch (const std::exception&) {
            // not readable here: the normal path below reports it
        }
#if defined(STRATA_HAVE_QWEN35)
        if (family == strata::ModelFamily::Qwen35Moe) return strata::qwen35::run(argc, argv);
#endif
#if defined(STRATA_HAVE_HY4_FLASH)
        if (family == strata::ModelFamily::Hy4Flash) return strata::hy4_flash::run(argc, argv);
#else
        if (family == strata::ModelFamily::Hy4Flash) {
            std::fprintf(stderr, "strata: this engine build has no Hy4-Flash (GGUF) support. Hy4-Flash GGUF runs in the NVIDIA (CUDA) builds "
                                 "of Strata; the Metal, AMD (HIP), Intel (SYCL) and CPU-only builds do not include it. Use an NVIDIA CUDA engine "
                                 "(a build with -DSTRATA_BUILD_HY4_FLASH=ON), or a model this engine runs.\n");
            return 2;
        }
#endif
        break;   // the first model flag decides; Flash-Next and anything unknown go on into this engine
    }
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    // #5162 / #5649 / #5718 / #6127: ROCm/TheRock dynamic queue assignment can colocate prompt H2D copy streams
    // onto the compute queue after a decode request (dropping prompt speed 10-25%, copy/kernel overlap -> 0.00 s)
    // and can stall blocked queues (ROCm/rocm-systems#9249). Must be set before the first HIP API call.
    // STRATA_HIP_DYNAMIC_QUEUES=1 or an explicit DEBUG_HIP_DYNAMIC_QUEUES keeps the runtime default.
    if (std::getenv("DEBUG_HIP_DYNAMIC_QUEUES") == nullptr) {
        const char* dyn = std::getenv("STRATA_HIP_DYNAMIC_QUEUES");
        if (!(dyn != nullptr && dyn[0] == '1')) {
#if defined(_WIN32)
            _putenv_s("DEBUG_HIP_DYNAMIC_QUEUES", "0");
#else
            setenv("DEBUG_HIP_DYNAMIC_QUEUES", "0", 0);
#endif
        }
    }
    prime_hw_queues();
#endif
    Options o;
    const strata::program::startup::BootstrapHooks bootstrap_hooks{
        g_nv8211_main, g_deterministic, kMmqBuilt, SplitDrive::kMax,
        spill_discrete_gpu, pcie_auto_split_ok, decode_defaults_arch_ok,
        pcie_share_gfx12_default, pcie_auto_fork_arch_ok,
#if defined(STRATA_USE_HIP) && defined(__linux__)
        kfdq_exit::install,
#endif
    };
    strata::program::startup::ModelBootstrap bootstrap;
    if (auto rc = strata::program::startup::configure_model(argc, argv, o, bootstrap, bootstrap_hooks); rc.has_value())
        return *rc;
    const int primary_device = bootstrap.primary_device;
    const bool pcie_given = bootstrap.pcie_given;
    auto& split_at = *bootstrap.split_at;
    auto& split_devs = *bootstrap.split_devs;
    bool split_auto = bootstrap.split_auto;
    bool split_same = bootstrap.split_same;
    bool multi_gpu = bootstrap.multi_gpu;
    bool split_own_auto = bootstrap.split_own_auto;
    const bool remote_caches = bootstrap.remote_caches;
    auto& remote_dev = bootstrap.remote_dev;
    auto& rope_cfg = *bootstrap.rope_cfg;
    auto& err = *bootstrap.err;
    const bool native_pack = bootstrap.native_pack;
    const int64_t slot_guard = bootstrap.slot_guard;
    const int64_t nib_chunk_asked = bootstrap.nib_chunk_asked;
    const bool early_remote = bootstrap.early_remote;
    auto& g = *bootstrap.g;
    auto& ple_consts_run = *bootstrap.ple_consts_run;
    int64_t K = bootstrap.K;
    // STRATA_PCIE_BALANCE=1 (opt-in): each verify layer's PCIe count from measured costs (Verifier::set_pcie_balance)
    // instead of the probe's fixed share above - the CPU's speed sets the right share as much as the link's.  IQ2_XS,
    // one AVX2 pool worker (emulated on an RTX 5090 + 9950X3D): 16.8-17.2 -> 12.8-13.0 ms a round; the 9950X3D's own
    // 16 workers: 12.2 either way.  One GPU, no batch slots, no --pcie-frac.
    auto pcie_balance = [&]() {
        const char* e = std::getenv("STRATA_PCIE_BALANCE");
        return !pcie_given && native_pack && !multi_gpu && o.batch <= 0 && e != nullptr && std::strcmp(e, "1") == 0;
    };
    strata::core::NativeEmbed native_embed;
    if (native_pack) {
        if (o.native_preset.empty() || o.spec < 2 || o.keep_canonical ||
            (o.prefill_chunk <= 0 && o.tokens.size() > 1)) {
            std::fprintf(stderr, "strata generate: %s is a native (IQ) pack: it needs --native SHARD1, --spec T (T >= 2) "
                                 "and --prefill CHUNK\n", o.pack.c_str());
            return 2;
        }
        const auto embed_t0 = std::chrono::steady_clock::now();
        if (!native_embed.load(o.embd_gguf.empty() ? o.native_shards : std::vector<std::string>{o.embd_gguf}, g.n_embd,
                               g.n_vocab, err)) {
            std::fprintf(stderr, "strata generate: %s\n", err.c_str());
            return 1;
        }
        strata::core::set_native_embed(&native_embed);
        std::fprintf(stderr, "strata generate: native pack: %s experts (largest blob %.2f MB), token embedding "
                             "%s %s (%.0f MiB, %.1f s)\n",
                     o.pack.c_str(), (double) strata::kernels::cpu::expert_layout().max_blob / 1e6,
                     strata::gguf_type_name((uint32_t) native_embed.type()),
                     native_embed.in_vram() ? "in VRAM" : "in mapped host memory",
                     (double) native_embed.bytes() / 1048576.0,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - embed_t0).count());
    }
    const strata::program::startup::WeightInputs weight_inputs{
        o, primary_device, pcie_given, split_at, split_devs, split_auto, split_same, multi_gpu,
        split_own_auto, err, native_pack, slot_guard, g, ple_consts_run, K};
    const strata::program::startup::WeightHooks weight_hooks{
        g_lend_keep, under_wddm, spill_discrete_gpu, vram_free_note, mem_mark, load_control_vectors,
        mtp_first_default_on, nibble_max_slot_bytes};
    strata::program::startup::WeightStages weights;
    if (auto rc = strata::program::startup::load_weight_stages(weight_inputs, weight_hooks, weights); rc.has_value())
        return *rc;
    void* arena = weights.arena;
    auto& wt = *weights.wt;
    int32_t* d_mrope = weights.d_mrope;
    auto& mrope_host = *weights.mrope_host;
    auto& cvec_summary = *weights.cvec_summary;
    uint64_t cvec_digest = weights.cvec_digest;
    auto& ss = *weights.ss;
    void* sbuf = weights.sbuf;
    cudaStream_t main_stream = weights.main_stream;
    void* const main_cs = weights.main_cs;
    const uint64_t half_stride = weights.half_stride;
    std::FILE* half_dump = weights.half_dump;
    float* half_stage = weights.half_stage;
    auto& db = *weights.db;
    auto& ple_table = *weights.ple_table;
    bool ple_lock_by_policy = weights.ple_lock_by_policy;
    float* d_parts = weights.d_parts;
    bool df2_solo = weights.df2_solo;
    auto& df2_vocab_file = *weights.df2_vocab_file;
    auto df2_vocab_path = [&]() -> std::string {   // the draft vocabulary file DFlash2 binds its head from
        return df2_solo ? df2_vocab_file : o.mtp_draft_vocab.empty() ? o.mtp + "/draft_vocab.bin" : o.mtp_draft_vocab;
    };
    auto& stages = *weights.stages;
    GpuStage* const last_st = weights.last_st;
    const bool mtp_first = weights.mtp_first;
    const bool df2_first = weights.df2_first;
    auto& profile = *weights.profile;
    auto& profile_loaded = *weights.profile_loaded;
    bool pf_borrow = weights.pf_borrow;
    const int64_t split_pf_mib = weights.split_pf_mib;
    const int64_t kPipeWindowMib = weights.kPipeWindowMib;
    auto gdn_snapshot_bytes = [&](const strata::core::SessionState& s0) -> size_t {
        return (size_t) s0.gdn_alloc * ((size_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                        (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1)) * sizeof(float);
    };
    const auto& stage_room = *weights.stage_room;
    const auto& stage_of = *weights.stage_of;
    auto& profile_all = *weights.profile_all;

    const strata::program::startup::DraftInputs draft_inputs{
        o, split_at, split_devs, split_same, multi_gpu, remote_caches, err, native_pack, g, K,
        wt, ss, df2_solo, stages, last_st, mtp_first, df2_first};
    const strata::program::startup::DraftHooks draft_hooks{spill_discrete_gpu, vram_free_note, vram_batch_hint};
    strata::program::startup::BatchDraft batch_draft;
    if (auto rc = strata::program::startup::setup_batch_draft(draft_inputs, draft_hooks, batch_draft); rc.has_value())
        return *rc;
    const bool batch_df2_wanted = batch_draft.batch_df2_wanted;
    bool batch_mtp = batch_draft.batch_mtp;
    bool piped_mtp = batch_draft.piped_mtp;
    int pm_drafts = batch_draft.pm_drafts;
    const bool pm_lookup = batch_draft.pm_lookup;
    const bool pm_read_wide = batch_draft.pm_read_wide;
    // These deferred policies must see the driver's current batch settings.
    auto pm_slot_rows = [&]() -> int {
        const int gs = o.batch_groups > 1 && o.batch > 0 ? std::max(1, o.batch / o.batch_groups) : std::max(1, o.batch);
        int rows = 1 + pm_drafts;
        if (pm_lookup) rows = std::max(rows, std::min<int>(o.spec, (int) strata::kernels::kVerifyNarrowT / gs));
        return rows;
    };
    auto pm_group_rows = [&]() -> int {
        const int gs = o.batch_groups > 1 && o.batch > 0 ? std::max(1, o.batch / o.batch_groups) : std::max(1, o.batch);
        const int rows = gs * pm_slot_rows();
        return pm_read_wide && o.batch_groups > 1 && rows < (int) strata::kernels::kVerifyNarrowT
                   ? (int) strata::kernels::kVerifyNarrowT : rows;
    };
    const strata::program::startup::DrafterRows pm_drafter_rows{o, piped_mtp, pm_read_wide};
    // The verifiers' window: the solo path's drafts (--spec rows), the plain batch windows (the slots) and, with
    // STRATA_PIPED_MTP, a group's rows: its slots, each its token and its proposals ((slots) * (1 + proposals), one slot
    // per group = at most --spec rows).  A function, not a number: --batch (the slots that fit) and the groups are final
    // only after this point, at the verifiers' init, and the plain value must stay what it was there.
    auto batch_mtp_wide = [&] {
        const char* v = std::getenv("STRATA_BATCH_MTP_WIDE");
        return batch_mtp && !piped_mtp && stages.empty() && strata::kernels::kVerifyMaxT > strata::kernels::kVerifyNarrowT &&
               v != nullptr && v[0] != '\0' && v[0] != '0';
    };
    auto batch_max_t = [&]() -> int {
        // Wide DFlash2+Suffix batch: allow full kVerifyMaxT rows per batch window (16/32/64) on wide builds!
        const bool wide_df2 = strata::program::wide_verify::resolve_wide_verify_policy_from_env(
            batch_df2_wanted, piped_mtp, g_nv8211_main, o.batch,
            (int) strata::kernels::kVerifyMaxT, (int) strata::kernels::kVerifyNarrowT).batch_wide_df2;
        if (wide_df2) return std::max(o.spec, (int) strata::kernels::kVerifyMaxT);
        if (batch_mtp_wide()) return strata::program::batch_groups::wide_batch_rows(batch_df2_wanted, o.spec, o.batch, (int) strata::kernels::kVerifyMaxT);
        if (batch_mtp && !piped_mtp)
            return g_nv8211_main ? strata::program::batch_groups::mtp_fallback_rows(o.batch, o.batch_groups, strata::kernels::kVerifyNarrowT, strata::kernels::kVerifyMaxT)
                                 : (int) strata::kernels::kVerifyNarrowT;   // 0.1.75.1
        const int plain = std::max(o.spec, std::min(o.batch, (int) strata::kernels::kVerifyMaxT));
        const int group_rows = (piped_mtp && o.batch_groups > 1 && o.batch > 0)
            ? std::min<int>(strata::kernels::kVerifyNarrowT, pm_group_rows()) : 0;
        return std::max(plain, group_rows);
    };
    auto& bslot_ss = *batch_draft.bslot_ss;
    auto& mtp = *batch_draft.mtp;
#if defined(STRATA_HAVE_DFLASH2)
    auto& df2 = *batch_draft.df2;
    bool use_df2 = batch_draft.use_df2;
    auto& slot_df2 = *batch_draft.slot_df2;
    bool batch_df2 = batch_draft.batch_df2;
#else
    constexpr bool use_df2 = false;
    constexpr bool batch_df2 = false;
#endif
    const auto& draft_geometry = *batch_draft.draft_geometry;
    auto& slot_mtp = *batch_draft.slot_mtp;
    const int64_t n_vocab = batch_draft.n_vocab;
    auto& native_head = *batch_draft.native_head;
    auto& logits = *batch_draft.logits;
    mem_mark("the native head");
    // what DFlash2's own draft head and logits will take when it binds (the MTP drafter's own bind_bytes when it is loaded; without the MTP
    // (--draft-fallback none) the same formula from the vocabulary file, which that drafter never read)
    // DF-05: with the MTP loaded and the same draft-head subset (the plain gather: no --mtp-q4 head, no repack) the DFlash2 shares the MTP's copy at bind
    // (STRATA_DF2_SHARE_HEAD_OFF=1: its own copy, the A/B), and the cache is sized without that second copy
    const bool df2_expect_share = !df2_solo && !strata::core::Dflash2Drafter::head_native() && !o.mtp.empty() && std::getenv("STRATA_DF2_SHARE_HEAD_OFF") == nullptr && o.mtp_q4 != "all" && o.mtp_q4 != "head" &&
                                  std::getenv("STRATA_MTP_FULL_HEAD") == nullptr && std::getenv("STRATA_Q6_PACKED") == nullptr && std::getenv("STRATA_MTP_Q8_SM60") == nullptr &&
                                  std::filesystem::exists(df2_vocab_path());
    auto df2_offer_head = [&]() {   // after mtp.bind, before df2.bind
#if defined(STRATA_HAVE_DFLASH2)
        strata::core::MtpDrafter::DraftHeadView hv;
        if (!o.mtp.empty() && mtp.draft_head_view(&native_head, df2_vocab_path(), hv)) {
            strata::core::Dflash2Drafter::SharedHead sh;
            sh.rows = hv.rows; sh.vocab_dev = hv.vocab_dev; sh.vocab_host = hv.vocab_host; sh.n = hv.n; sh.type = hv.type;
            df2.share_head(sh);
        }
#endif
    };
    auto df2_head_bytes = [&]() -> int64_t {
        if (df2_expect_share) return 0;   // (its logits are in the 48 MiB the callers add)
        if (strata::core::Dflash2Drafter::head_native()) return (int64_t) 7 * n_vocab * (int64_t) sizeof(float);   // STRATA_DF2_HEAD=native: no pruned copy, the logits of every row
        if (!df2_solo) return (int64_t) mtp.bind_bytes(native_head.row_bytes(), n_vocab);
        int64_t bytes = (int64_t) std::min(o.spec, (int) strata::kernels::kVerifyNarrowT) * n_vocab * (int64_t) sizeof(float);
        if (FILE* f = std::fopen(df2_vocab_path().c_str(), "rb")) {
            std::fseek(f, 0, SEEK_END);
            const long size = std::ftell(f);
            std::fclose(f);
            if (size >= 4 && size % 4 == 0) bytes += (int64_t) (size / 4) * (int64_t) native_head.row_bytes() + (int64_t) size;
        }
        return bytes;
    };
    float* d_logits = nullptr;
    if (cudaMalloc(&d_logits, (size_t) n_vocab * 4) != cudaSuccess) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "strata generate: the logits buffer failed%s\n", vram_free_note().c_str());
        return 1;
    }
    bool prefill_head_alias_bound = false;
    bool prefill_head_alias_df2_bound = false;
    const void* prefill_head_alias_at = nullptr;   // where the head came back the first time (or after the last move, #5188)
    const void* prefill_head_alias_scratch = nullptr;   // and its scratch
    if (o.prefill_head_alias) {
        const bool df2_alias_ok =
#if defined(STRATA_HAVE_DFLASH2)
            use_df2 && !strata::core::Dflash2Drafter::head_native() &&
            !df2_vocab_path().empty() && std::filesystem::exists(df2_vocab_path());
#else
            false;
#endif
        const char* why = !o.serve ? "it needs --serve"
                        : multi_gpu || !stages.empty() ? "it supports one GPU only"
                        : o.batch > 0 ? "it does not support --batch"
                        : o.pipeline_windows > 0 ? "it does not support --pipeline-windows"
                        : o.short_read > 0 ? "it needs --short-read 0"
                        : o.expert_cache != 1 && o.expert_cache >= 0 ? "it needs --expert-cache 1 or auto"
                        : (o.mtp.empty() && !df2_alias_ok) ? "it needs --mtp or --draft dflash2 with an existing --mtp-draft-vocab (not STRATA_DF2_HEAD=native)"
                        : !native_head.loaded() ? "it needs the native output head"
                        : nullptr;
        if (why != nullptr) {
            std::fprintf(stderr, "strata generate: --prefill-head-alias is unavailable: %s\n", why);
            return 2;
        }
        if (!o.mtp.empty() && !mtp.bind(wt, &native_head, nullptr, err)) {
            std::fprintf(stderr, "strata generate: --prefill-head-alias: %s\n", err.c_str());
            return 1;
        }
#if defined(STRATA_HAVE_DFLASH2)
        if (df2_alias_ok) {
            df2_offer_head();
            if (!df2.bind(wt, &native_head, df2_vocab_path(), err, -1)) {
                std::fprintf(stderr, "strata generate: --prefill-head-alias (dflash2): %s\n", err.c_str());
                return 1;
            }
            if (df2.n_draft_vocab() <= 0 || df2.n_draft_vocab() >= g.n_vocab) {
                std::fprintf(stderr, "strata generate: --prefill-head-alias (dflash2): requires an owned pruned draft head\n");
                return 1;
            }
            prefill_head_alias_df2_bound = true;
        }
#endif
        native_head.unload();
        prefill_head_alias_bound = true;
        std::fprintf(stderr, "strata generate: --prefill-head-alias: the %llu-byte output head is prompt workspace\n",
                     (unsigned long long) native_head.weight_bytes());
    }
    // Create the additional contexts after MTP has secured CUDA0 memory, but
    // before the host arena maps its expert pages into their address spaces.
    for (int r = 1; r < 3; ++r) if (o.expert_cache_remote[(size_t) r] > 0 && !early_remote) {
        double free_gib = 0;
        if (!strata::core::RemoteExperts::preflight(remote_dev[r], free_gib, err)) {
            std::fprintf(stderr, "strata generate: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "strata generate: CUDA%d context ready, %.2f GiB free before expert arena registration\n",
                     remote_dev[r], free_gib);
    }

    // ---- the CPU expert pool
    //
    // R2.1: the experts are loaded into a RESIDENT ARENA by default.  The mmap path is kept behind
    // `--mmap-experts` because it is the A/B arm, not because it is competitive.
    //
    // The reasoning is the review's C1 and it is now measured on both sides.  `FileExpertSource` maps the 34 GB
    // file, and mapped file pages are the first thing the OS reclaims; the engine's rate then depends on whether
    // the standby list happens to hold `experts.bin`, which is why two consecutive runs of the SAME BINARY with
    // the SAME FLAGS measured 71.97 and 34.78 ms/token in the pool (7.54 vs 12.18 tok/s).  The arena is
    // anonymous memory the engine owns, and the pool runs at 19.41 ms/token - 1.79x better than the warm mmap
    // and 3.7x better than the cold one.
    //
    // IT IS NOT PINNED, and that is reported rather than hidden: `cudaHostRegister` on 31.64 GiB fails with
    // "out of memory" (you cannot pin 34 of 63 GB) and the arena falls back to 4 KB anonymous pages.  That is
    // fine for the CPU pool - which is all that exists today - and NOT fine for Phase 3, whose cache fills and
    // CPU/PCIe miss split need the GPU to DMA out of this arena.  Read `note()` when that lands.
    //
    // The earlier "the arena does not fit" conclusion was WRONG and is worth recording: the failure was a stale
    // CUDA error left set by the failed `cudaHostRegister` and read later by `gr_read`'s launch check.  See the
    // note in `pinned.cu`.
    strata::core::FileExpertSource src;
    bool io_pf_by_default = false;   // the Linux file-tier defaults turned io prefetch on (no STRATA_IO_PREFETCH given)
    if (int rc = strata::program::startup::warm_expert_device(g_warm_thr, heap_compact_cfg)) return rc;
    strata::core::ArenaExpertSource arena_src;
    strata::core::ExpertSource* srcp = nullptr;
    bool ram_fallback_resident = false;
    strata::program::startup::ExpertStorage expert_storage{
        .o = o,
        .err = err,
        .g = g,
        .ss = ss,
        .ple_table = ple_table,
        .ple_lock_by_policy = ple_lock_by_policy,
        .stages = stages,
        .last_st = last_st,
        .stage_room = stage_room,
        .split_at = split_at,
        .profile = profile,
        .pf_borrow = pf_borrow,
        .multi_gpu = multi_gpu,
        .native_pack = native_pack,
        .mtp_first = mtp_first,
        .df2_first = df2_first,
        .use_df2 = use_df2,
        .batch_df2 = batch_df2,
        .kPipeWindowMib = kPipeWindowMib,
        .slot_guard = slot_guard,
        .K = K,
        .n_vocab = n_vocab,
        .mtp = mtp,
        .slot_mtp = slot_mtp,
        .native_head = native_head,
        .src = src,
        .arena_src = arena_src,
        .srcp = srcp,
        .io_pf_by_default = io_pf_by_default,
        .ram_fallback_resident = ram_fallback_resident,
        .heap_compact_cfg = heap_compact_cfg,
        .g_warm_thr = g_warm_thr,
        .g_nv8211_main = g_nv8211_main,
        .g_lend_keep = g_lend_keep,
        .g_cache_free_after_write_mib = g_cache_free_after_write_mib,
        .g_cache_priced_bound_mib = g_cache_priced_bound_mib,
        .g_cache_priced_late_mib = g_cache_priced_late_mib,
        .under_wddm = under_wddm,
        .spill_discrete_gpu = spill_discrete_gpu,
        .mem_mark = mem_mark,
        .nibble_max_slot_bytes = nibble_max_slot_bytes,
        .gdn_snapshot_bytes = gdn_snapshot_bytes,
        .df2_head_bytes = df2_head_bytes,
    };
    if (int rc = expert_storage.open_source()) return rc;
    if (o.pool_measure)
        o.pool_affinity = measure_pool_affinity(srcp, o.pool_workers, !o.no_host_worker, o.pool_tasks);
    strata::kernels::cpu::ExpertPool pool(o.pool_workers, /*pin=*/true, /*host_works=*/!o.no_host_worker,
                                        o.pool_affinity, o.pool_tasks);
    std::fprintf(stderr, "strata generate: CPU pool tasks/phase: %d%s, participating threads: %d\n",
                 o.pool_tasks ? o.pool_tasks : 3 * (pool.workers() + (pool.host_works() ? 1 : 0)),
                 o.pool_tasks ? " (capped by rows)" : " (automatic)",
                 pool.workers() + (pool.host_works() ? 1 : 0));
    if (pool.plan_limit()[0] != '\0' && !pool.explicit_cores())   // the default count: what it was bounded by (a configured count is never changed; --pool-cores has its own line below)
        std::fprintf(stderr, "strata generate: CPU pool: %d workers by default (%d physical cores, %d logical processors; bounded by %s)\n",
                     pool.workers(), pool.plan_cores(), pool.plan_logical(), pool.plan_limit());
    if (srcp == &arena_src && strata::kernels::cpu::active_numa_split().on && !strata::kernels::cpu::active_numa_split().test &&
        arena_src.note().find("NUMA slice-placed") == std::string::npos)
        std::fprintf(stderr, "strata generate: NUMA split on, but this model's experts come from the arena path: memory is "
                             "not placed per node (known limitation)\n");
    if (pool.is_hybrid() && pool.affinity() != strata::kernels::cpu::PoolAffinity::All) {
        const char* aff_str = pool.affinity() == strata::kernels::cpu::PoolAffinity::PCores ? "p-cores" :
                              pool.affinity() == strata::kernels::cpu::PoolAffinity::All ? "all" : "auto";
        std::fprintf(stderr, "strata generate: hybrid CPU detected (%d P-cores / %d threads, %d E-cores), pool workers: %d, affinity: %s\n",
                     pool.p_cores(), pool.p_threads(), pool.e_cores(), pool.workers(), aff_str);
    }
    {   // where the threads run (--host-core)
        const strata::kernels::cpu::CpuTopology ht = strata::kernels::cpu::detect_cpu_topology(true, o.pool_affinity);
        // the pool's own order, not a fresh detection's: STRATA_NUMA_SPLIT interleaves the sockets
        const std::vector<int>& wc = pool.worker_cores();
        std::string on;
        for (int i = 0; i < pool.workers() && i < (int) wc.size(); ++i)
            on += (i > 0 ? "," : "") + std::to_string(wc[(size_t) i]);
        std::fprintf(stderr, "strata generate: %d pool workers on logical processors %s, the host thread on %d%s "
                             "(--host-core %s)\n", pool.workers(), on.c_str(), ht.host_core,
                     pool.host_works() ? " (draining too)" : "",
                     strata::kernels::cpu::host_core_setting() == strata::kernels::cpu::HostCore::Last      ? "last"
                     : strata::kernels::cpu::host_core_setting() == strata::kernels::cpu::HostCore::Sibling ? "sibling"
                                                                                                             : "first");
        // the same facts in plain words, and whether each worker has a physical core of its own
        std::fprintf(stderr, "strata generate: %s\n", pool.placement_line().c_str());
        // --aux-cpus: the plan, now the workers' CPUs are known; the threads that exist already (the CUDA driver's) move
        // now when it is on, the ones created later pin themselves (strata/platform/aux_cpus.hpp)
        const size_t nw = std::min<size_t>((size_t) pool.workers(), wc.size());
        std::fprintf(stderr, "%s\n",
                     strata::aux_cpus::set_topology(ht.host_core, std::vector<int>(wc.begin(), wc.begin() + (long) nw)).c_str());
    }
    if (o.no_ple_prefetch) strata::kernels::ple_prefetch_enable(false);
    // ---- R4's slot storage.  Allocated AFTER the weights and the session, so `cudaMemGetInfo` inside `open`
    // sees the memory this process actually has left rather than the card's idle figure - and refuses with both
    // numbers if the slots do not fit, instead of handing back a cache smaller than it was asked for.
    mem_mark("the weights, the session and the drafter");
    strata::core::ExpertCache xcache;
    // THE HEAD BEFORE THE CACHE: the native head and the logits are allocated above, before the expert arena (#620)
    const bool auto_cache = o.expert_cache < 0;
    bool reserve_adapted = false;   // #496: the auto sizing lowered the reserve so a small card's cache fits
    std::optional<std::vector<int64_t>> expert_slot_sizes;
    if (int rc = expert_storage.open_cache(xcache, auto_cache, reserve_adapted, expert_slot_sizes)) return rc;
    // ---- R4.2e: fill the tier from the profile.  This is the only place the plan is applied, and it runs
    // ONCE: with `slots` pairs and `slots` slots the cache is full when this returns, so the decode-time
    // admission finds no room and every non-profiled expert stays a CPU miss.  That is what makes the profile
    // the policy rather than a hint.
    int64_t prefilled = 0;
    // STRATA_EXPERT_NIBBLE: each cache's converted slots (RECHECK reads them per request)
    NibbleCache nib_x;
    std::vector<NibbleCache> nib_st;
    if (int rc = expert_storage.fill_cache(xcache, prefilled, nib_x, nib_st)) return rc;

    // ---- LAYER 2: exact startability probe on the live free figures.  Every session, cache and batch slot is
    // carved by now, so `cudaMemGetInfo` reads what serve's own_fits (5855-5869) will read.  Run serve's own
    // predicates on the chosen split: every participant must lend a 512-token chunk, or afford its own buffers
    // with the 512 MiB headroom.  Serve's live checks stay as the guard; this is the pre-flight confirmation.
    // STRATA_LAYER_SPLIT_PROBE=0 skips it.
    static const bool split_probe = [] {
        const char* v = std::getenv("STRATA_LAYER_SPLIT_PROBE");
        return v == nullptr || v[0] != '0';
    }();
    if (multi_gpu && split_auto && split_probe && !split_at.empty()) {
        const int ns = (int) stages.size() + 1;
        const int64_t kPct = [] {
            const char* v = std::getenv("STRATA_PREFILL_LEND_PCT");
            return v ? (int64_t) std::atoi(v)
                     : g_lend_keep != 128 ? (int64_t) 100   // a card too short for the usual loan (see the cache sizing) lends what it must: the cap is for cards with room
                     : (int64_t) (strata::prefill::Prefill::pinned_share() >= 0.9 ? 90 : 85);
        }();
        const int64_t c = 512;
        bool probe_ok = true;
        int probe_dev = 0;
        int64_t probe_need = 0, probe_fb = 0, probe_slots = 0, probe_est = 0;
        for (int i = 0; i < ns; ++i) {
            const int dev = i == 0 ? 0 : stages[(size_t) i - 1]->dev;
            const strata::core::OnDevice on(dev);
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            const strata::core::ExpertCache& xc = i == 0 ? xcache : stages[(size_t) i - 1]->cache;
            const uint64_t cn = strata::prefill::Prefill::bytes_needed(g, i == 0 ? ss : stages[(size_t) i - 1]->ss, c);
            const int64_t slots = xc.slots();
            const uint64_t avg = slots > 0 ? xc.bytes() / (uint64_t) slots
                                           : (uint64_t) strata::kernels::cpu::expert_layout().max_blob;
            const int64_t slots_est = (int64_t) (((cn + 255) / 256 * 256 + avg - 1) / avg);
            const bool lends = slots > 0 && slots_est > 0 && slots_est + g_lend_keep <= slots && slots_est * 100 <= kPct * slots;
            if (lends) continue;
            if ((int64_t) cn + (512ll << 20) > (int64_t) fb) {
                probe_ok = false; probe_dev = dev; probe_need = (int64_t) cn; probe_fb = (int64_t) fb;
                probe_slots = slots; probe_est = slots_est;
                break;
            }
        }
        if (probe_ok) {
            std::fprintf(stderr, "strata generate: layer split auto: L2 probe: the split is startable on the live free figures\n");
        } else {
            std::fprintf(stderr, "strata generate: layer split auto: L2 probe: CUDA%d cannot start the prompt path: "
                                 "a 512-token chunk needs %lld MiB of its own buffers (+512 MiB headroom) with %lld MiB "
                                 "free, and its %lld-slot cache cannot lend it (needs %lld slots)\n",
                         probe_dev, (long long) (probe_need >> 20), (long long) (probe_fb >> 20),
                         (long long) probe_slots, (long long) probe_est);
            std::fprintf(stderr, "strata generate: to make room: a smaller --max-context, --prefill 512, a smaller "
                                 "--vram-reserve-mib, an explicit --layer-split, or close other programs using the GPU\n");
        }
    }

    std::array<strata::core::RemoteExperts, 3> remote_experts;
    std::unique_ptr<strata::core::RemoteExpertOpt> remote_opt;
    if (o.remote_expert_opt && o.expert_cache_remote[0] > 0) remote_opt = std::make_unique<strata::core::RemoteExpertOpt>();
    const bool multi_remote = o.expert_cache_remote[1] > 0 || o.expert_cache_remote[2] > 0;
    if (o.expert_cache_remote[0] > 0) {
        if (o.expert_cache <= 0 || profile.empty() || o.no_pool) {
            std::fprintf(stderr, "strata generate: remote experts need --expert-profile, "
                                 "a CUDA0 expert cache and the expert pool\n");
            return 2;
        }
        std::vector<std::pair<int32_t, int32_t>> ranked = profile;
        if (!stages.empty()) {   // a layer split: CUDA0's share of the profile, then the later stages' pairs no cache holds
            for (auto& st : stages)
                for (const auto& pr : st->profile)
                    if (st->cache.slot_of(pr.first, pr.second) < 0) ranked.push_back(pr);
        }
        if (multi_remote || std::any_of(o.expert_cache_remote_auto.begin(), o.expert_cache_remote_auto.end(),
                                        [](bool automatic) { return automatic; })) {
            // The shipped frequency profile names only 8000 of 24576 experts. Once exhausted,
            // fill remaining VRAM from unranked pairs in expert-then-layer order: this spreads
            // the tail across all layers instead of concentrating it on layer zero.
            std::vector<uint8_t> seen((size_t) g.n_layers * (size_t) g.n_expert, 0);
            for (const auto& pair : ranked)
                if (pair.first >= 0 && pair.first < g.n_layers && pair.second >= 0 && pair.second < g.n_expert)
                    seen[(size_t) pair.first * (size_t) g.n_expert + (size_t) pair.second] = 1;
            for (int64_t e = 0; e < g.n_expert; ++e)
                for (int64_t l = 0; l < g.n_layers; ++l)
                    if (!seen[(size_t) l * (size_t) g.n_expert + (size_t) e])
                        ranked.emplace_back((int32_t) l, (int32_t) e);
            std::fprintf(stderr, "strata generate: remote ranking: %zu profiled pairs, "
                                 "%zu other pairs to fill CUDA1..3\n", profile.size(), ranked.size() - profile.size());
        }
        std::array<std::vector<std::pair<int32_t, int32_t>>, 3> by_device;
        if (multi_remote) {
            // Either stripe experts for parallel GPU work, or give each layer one
            // secondary GPU to reduce switches and transfers over shared USB4.
            std::vector<uint8_t> assigned((size_t) g.n_layers * (size_t) g.n_expert, 0);
            const int devices = 1 + (o.expert_cache_remote[1] > 0) + (o.expert_cache_remote[2] > 0);
            int next = 0;
            for (const auto& pair : ranked) {
                if (pair.first < 0 || pair.first >= g.n_layers || pair.second < 0 || pair.second >= g.n_expert ||
                    xcache.slot_of(pair.first, pair.second) >= 0) continue;
                const size_t index = (size_t) pair.first * (size_t) g.n_expert + (size_t) pair.second;
                if (assigned[index]) continue;
                int target = -1;
                if (o.expert_cache_remote_placement == "layer") {
                    target = pair.first % devices;
                    // Other layers' owners may still have room: keep scanning ranks.
                    if (by_device[(size_t) target].size() >=
                        (size_t) o.expert_cache_remote[(size_t) target]) continue;
                } else {
                    for (int i = 0; i < devices; ++i) {
                        const int r = (next + i) % devices;
                        if (by_device[(size_t) r].size() < (size_t) o.expert_cache_remote[(size_t) r]) {
                            target = r;
                            break;
                        }
                    }
                    if (target < 0) break;
                }
                assigned[index] = 1;
                by_device[(size_t) target].push_back(pair);
                next = (target + 1) % devices;
            }
            std::fprintf(stderr, "strata generate: remote ranks %s across %d CUDA devices\n",
                         o.expert_cache_remote_placement == "layer" ? "grouped by layer" : "striped", devices);
        } else {
            by_device[0] = std::move(ranked);
        }
        std::vector<uint8_t> claimed((size_t) g.n_layers * (size_t) g.n_expert, 0);
        for (auto& st : stages)   // a layer split: what a stage's cache holds is no helper's
            for (const auto& pr : st->profile)
                if (st->cache.slot_of(pr.first, pr.second) >= 0)
                    claimed[(size_t) pr.first * (size_t) g.n_expert + (size_t) pr.second] = 1;
        for (int r = 0; r < 3; ++r) if (o.expert_cache_remote[(size_t) r] > 0) {
            if (remote_opt) remote_opt->attach(remote_experts[(size_t) r]);
            if (!remote_experts[(size_t) r].open(remote_dev[r], o.expert_cache_remote[(size_t) r],
                     g.n_layers, g.n_expert, by_device[(size_t) r], xcache, *srcp, claimed, err,
                     o.expert_cache_remote_auto[(size_t) r])) {
                std::fprintf(stderr, "strata generate: %s\n", err.c_str());
                return 1;
            }
            std::fprintf(stderr, "strata generate: CUDA%d: %lld additional experts, %.2f GiB; "
                                 "results return through pinned host rows\n", remote_dev[r],
                         (long long) remote_experts[(size_t) r].resident(), remote_experts[(size_t) r].gib());
        }
    }

    // ---- Multi-GPU: the second GPU's expert tier, filled with the ranked pairs the primary does not hold
    strata::core::PeerExperts peer;
    if (o.peer_device >= 1) {
        if (profile.empty() || srcp == nullptr || o.expert_cache <= 0) {
            std::fprintf(stderr, "strata generate: --peer-device needs --expert-profile and the expert cache\n");
            return 1;
        }
        const auto tp0 = Clock::now();
        if (!peer.open(o.peer_device, profile, xcache, *srcp, g.n_layers, g.n_expert, o.peer_reserve_mib, o.peer_slots,
                       err)) {
            std::fprintf(stderr, "strata generate: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "strata generate: peer GPU %d: %lld experts, %.2f GiB (filled in %.1f s); with the primary's "
                             "%lld that is %lld of %lld on the GPUs\n", o.peer_device, (long long) peer.resident(), peer.gib(),
                     std::chrono::duration<double>(Clock::now() - tp0).count(), (long long) xcache.slots(),
                     (long long) (peer.resident() + xcache.slots()), (long long) (g.n_layers * g.n_expert));
    }

    if (remote_opt && !remote_opt->init(err)) { std::fprintf(stderr, "strata generate: %s\n", err.c_str()); return 1; }
    Drive drive;
    // #731 (opt-in, STRATA_DISJOINT_ADAPT=1): the adaptive tiers leave an expert a helper GPU holds out of the primary's
    // promotion candidates (it would sit in both caches).  Asked live, from the helper's own cache (RemoteExperts::holds,
    // #854), so an expert the helper's tier swaps in or out later is followed - never a copy taken at load.
    const bool disjoint_adapt = [] { const char* v = std::getenv("STRATA_DISJOINT_ADAPT"); return v != nullptr && std::atoi(v) != 0; }();
    auto helper_holds = [&](int64_t l, int32_t e) -> bool {
        if (!disjoint_adapt) return false;
        for (int r = 0; r < drive.d.remote_count; ++r)
            if (drive.d.remote[r]->holds(l, e)) return true;
        return false;
    };
    for (int r = 0; r < 3; ++r) if (o.expert_cache_remote[(size_t) r] > 0)
        drive.d.remote[drive.d.remote_count++] = &remote_experts[(size_t) r];
    drive.d.peer = peer.valid() ? &peer : nullptr;
    drive.d.hit_cpu_order = o.expert_cache_cpu_order;
    drive.d.split_rows = !o.no_split_rows;
    drive.d.pool = &pool;
    drive.d.src = srcp;
    drive.d.n_expert = g.n_expert;
    drive.d.jobs.resize((size_t) K);
    // P1.8 (PR 4972, re-checked as residency changes): when every routed expert sits in the GPU caches the decode reads nothing
    // from the file tier, and its Linux defaults (io prefetch, the decode gate) and the routing-aware prefetch only cost time.
    // Measured on 2x W7900D (gfx1100), IQ3_S experts.bin, a layer split holding 24576 of 24576: decode 57 -> 80 tok/s, the
    // output byte-identical.  Only what the defaults switched on is touched: STRATA_IO_PREFETCH=1 keeps io prefetch and the
    // look-ahead as before, STRATA_LOOKAHEAD=1 keeps the look-ahead.  The check runs here, again at every request's start and
    // after a VRAM resize (a smaller cache, a loan that was not refilled, an adaptive swap), so a later eviction turns them
    // back on.  STRATA_FILE_TIER_IDLE=0 turns the whole policy off.
    const bool file_tier_idle_ok = [] { const char* v = std::getenv("STRATA_FILE_TIER_IDLE"); return v == nullptr || std::atoi(v) != 0; }();
    int64_t gpu_held_now = 0;
    bool gpu_holds_all = false, io_pf_suspended = false;
    // a (layer, expert) is held when a live slot of its stage's cache has it (a slot past the live ones was given back)
    auto count_gpu_held = [&]() -> int64_t {
        int64_t held = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            const int st = multi_gpu ? stage_of(l) : 0;
            const strata::core::ExpertCache& c = st > 0 ? stages[(size_t) st - 1]->cache : xcache;
            const int64_t live = c.slots();
            for (int64_t e = 0; e < g.n_expert; ++e) {
                const int32_t sl = c.slot_of(l, e);
                held += sl != strata::core::kNotResident && sl < live;
            }
        }
        return held;
    };
    if (srcp == &src && file_tier_idle_ok) {
        gpu_held_now = count_gpu_held();
        gpu_holds_all = gpu_held_now == g.n_layers * g.n_expert;
        if (gpu_holds_all && io_pf_by_default) {
            src.set_io_prefetch(false, 0);
            io_pf_suspended = true;
            const char* sv = std::getenv("STRATA_IO_STATS");
            src.set_io_stats(sv != nullptr && std::atoi(sv) != 0);
            std::fprintf(stderr, "strata generate: every expert is in the GPU caches (%lld of %lld): the file tier's Linux defaults "
                                 "(io prefetch, the decode gate) are off, the decode reads nothing from it (STRATA_IO_PREFETCH=1 keeps them)\n",
                         (long long) gpu_held_now, (long long) (g.n_layers * g.n_expert));
        }
    }
    const char* la_env = std::getenv("STRATA_LOOKAHEAD");
    const bool la_asked = (la_env != nullptr && la_env[0] != '\0' && std::atoi(la_env) != 0) ||
                          [] { const char* v = std::getenv("STRATA_IO_PREFETCH"); return v != nullptr && v[0] != '\0' && std::atoi(v) != 0; }();
    bool la_started = false;
    // CS-T: routing-aware prefetch of the file tier (the GGUF in place): the next layer's router on this layer's MoE
    // input predicts its experts and their pages are warmed meanwhile.  It only warms pages; STRATA_LOOKAHEAD=0 is
    // the A/B arm, STRATA_LOOKAHEAD_K the experts per token (default 10).
    strata::core::RouterLookahead lookahead;
    // #1348, one prefetch design: with the Foresight swap space on (STRATA_FS_SLOTS) the look-ahead also runs on the pinned-RAM
    // tiers, where there are no pages to warm, and feeds its predictions to the swap space (STRATA_FS_AHEAD=0: not)
    const bool fs_ahead = srcp != nullptr && [] { const char* v = std::getenv("STRATA_FS_SLOTS"); return v != nullptr && std::atoi(v) > 0; }() &&
                          [] { const char* v = std::getenv("STRATA_FS_AHEAD"); return v == nullptr || std::atoi(v) != 0; }();
    // STRATA_LOOKAHEAD_STATS=1 (measurement only): run the predictor on any tier and score it against the real routing
    const bool la_stats = srcp != nullptr && [] { const char* v = std::getenv("STRATA_LOOKAHEAD_STATS"); return v != nullptr && std::atoi(v) != 0; }();
    if (srcp != nullptr && ((srcp == &src && src.warms()) || fs_ahead || la_stats) &&
        (la_env == nullptr || std::atoi(la_env) != 0)) {
        std::vector<std::vector<uint16_t>> routers((size_t) g.n_layers);
        bool ok = true;
        for (int64_t l = 0; l < g.n_layers && ok; ++l) {
            const strata::core::WeightTable* owner = &wt;   // the card that runs the layer holds its router
            int owner_dev = 0;
            for (const auto& st : stages)
                if (l >= st->lb && l < st->le) { owner = &st->wt; owner_dev = st->dev; }
            const strata::core::OnDevice on_owner(owner_dev);
            const strata::core::WeightRef* w = owner->find("blk." + std::to_string(l) + ".ffn_gate_inp.weight");
            ok = w != nullptr && w->kind == strata::core::WeightKind::Bf16InF32 &&
                 w->bytes == (uint64_t) (g.n_expert * g.n_embd) * 2;
            if (!ok) break;
            routers[(size_t) l].resize((size_t) (g.n_expert * g.n_embd));
            ok = cudaMemcpy(routers[(size_t) l].data(), w->data, (size_t) w->bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
        }
        const char* kv = std::getenv("STRATA_LOOKAHEAD_K");
        if (ok && lookahead.start(std::move(routers), g.n_embd, g.n_expert, kv ? std::atoi(kv) : 10, srcp, err, fs_ahead || la_stats)) {
            drive.d.lookahead = &lookahead;
            if (la_stats) lookahead.enable_stats(g.n_layers);
            if (const char* dv = std::getenv("STRATA_IO_PREFETCH_DEPTH"); dv != nullptr && std::atoi(dv) > 0)
                lookahead.set_depth(std::atoi(dv));
            else if (srcp == &src && (src.io_prefetch() || o.ssd_experts))
                lookahead.set_depth(3);
            la_started = true;
            if (srcp == &src && gpu_holds_all && !la_asked && !fs_ahead && !la_stats) {   // started, but not attached while nothing is read
                drive.d.lookahead = nullptr;
                std::fprintf(stderr, "strata generate: routing-aware prefetch off (every expert is in the GPU caches; STRATA_LOOKAHEAD=1 runs it)\n");
            } else
                std::fprintf(stderr, "strata generate: routing-aware prefetch on (the next layer's router%s)\n",
                             fs_ahead ? ", feeding the Foresight swap space" : ", file tier");
        } else {
            (void) cudaGetLastError();
            std::fprintf(stderr, "strata generate: routing-aware prefetch off (%s)\n",
                         ok ? err.c_str() : "the routers are not BF16 in the arena");
            err.clear();
        }
    }
    // P1.8: the file tier's idle policy follows the residency.  Called at a quiet point (a request's start, a VRAM resize): nothing
    // is in flight.  Only what this policy turned off is turned on again.
    auto refresh_file_tier = [&]() {
        if (srcp != &src || !file_tier_idle_ok) return;
        const int64_t total = g.n_layers * g.n_expert;
        const int64_t held = count_gpu_held();
        const bool all = held == total;
        if (all == gpu_holds_all) return;
        gpu_holds_all = all;
        bool acted = false;
        if (all) {
            if (io_pf_by_default && src.io_prefetch()) {
                src.set_io_prefetch(false, 0);
                io_pf_suspended = true;
                acted = true;
                const char* sv = std::getenv("STRATA_IO_STATS");
                src.set_io_stats(sv != nullptr && std::atoi(sv) != 0);
            }
            if (la_started && !la_asked && !fs_ahead && !la_stats && drive.d.lookahead != nullptr) { drive.d.lookahead = nullptr; acted = true; }
            if (acted)
                std::fprintf(stderr, "strata serve: every expert is in the GPU caches again (%lld of %lld): the file tier's Linux defaults are off\n",
                             (long long) held, (long long) total);
        } else {
            if (io_pf_suspended) {
                const char* th = std::getenv("STRATA_IO_PF_THREADS");
                src.set_io_prefetch(true, th != nullptr ? std::atoi(th) : 0);
                io_pf_suspended = !src.io_prefetch();
                acted = true;
            }
            if (la_started && drive.d.lookahead == nullptr) {
                drive.d.lookahead = &lookahead;
                if (!std::getenv("STRATA_IO_PREFETCH_DEPTH") && src.io_prefetch()) lookahead.set_depth(3);
                acted = true;
            }
            if (acted)
                std::fprintf(stderr, "strata serve: %lld of %lld experts are in the GPU caches now: the file tier's Linux defaults are on again\n",
                             (long long) held, (long long) total);
        }
    };
    // ---- R4.2c: THE HIT PATH.  Every one of these is required for `hits_ready()`, which is all-or-nothing on
    // purpose: a half-configured hit path would compute some experts twice and others not at all, and a token
    // built on that is wrong rather than refused.
    void* hit_scratch = nullptr;
    int32_t* d_hit_slot = nullptr;
    int32_t* d_hit_dst = nullptr;
    uint8_t* d_hit_q8 = nullptr;
    float* d_hit_q8_scale = nullptr;   ///< R4.2h: the fp32 activation scales the CPU path also uses
    float* d_hit_out = nullptr;
    if (o.expert_cache > 0 && !o.no_pool) {
        const uint64_t sb = strata::kernels::moe_hit_grouped_scratch_bytes(K, g.n_embd, strata::kernels::cpu::FF);
        if (cudaMalloc(&hit_scratch, (size_t) sb) != cudaSuccess ||
            cudaMalloc((void**) &d_hit_slot, (size_t) K * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc((void**) &d_hit_dst, (size_t) K * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc((void**) &d_hit_q8, (size_t) (g.n_embd / 32) * 34) != cudaSuccess ||
            // R4.2h: the fp32 activation scales.  Without this the GPU's hits use the block's fp16 `d`
            // while the CPU's misses use `ActQ::scale`, which is fp32 - a 4.761e-04 relative disagreement on
            // every chunk, and the reason enabling the cache changed the tokens.
            cudaMalloc((void**) &d_hit_q8_scale, (size_t) (g.n_embd / 32) * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &d_hit_out, (size_t) K * g.n_embd * 4) != cudaSuccess) {
            std::fprintf(stderr, "strata generate: the R4 hit path could not allocate its device buffers\n");
            return 1;
        }
        drive.d.cache = &xcache;
        drive.d.cache_stream = main_cs;
        drive.d.cache_base = (const uint8_t*) xcache.device_slot(0);
        drive.d.cache_blob = (int64_t) strata::kernels::cpu::expert_layout().max_blob;
        drive.d.cache_slot_off = xcache.slot_offsets();
        drive.d.hit_scratch = hit_scratch;
        drive.d.parts_out = d_parts;
        drive.d.hit_out = d_hit_out;
        drive.d.parts_elems = K * g.n_embd;
        drive.d.mixed = ss.block.mixed;
        drive.d.x_q8_0_hit = d_hit_q8;
        drive.d.x_q8_0_hit_scale = d_hit_q8_scale;
        drive.d.d_slot = d_hit_slot;
        drive.d.d_dst = d_hit_dst;
        drive.d.h_slot.resize((size_t) K);
        cudaEvent_t hit_done = nullptr;
        if (cudaEventCreate(&hit_done) != cudaSuccess) {
            std::fprintf(stderr, "strata generate: the hit path could not create its probe event\n");
            return 1;
        }
        drive.d.hit_done = (void*) hit_done;
        drive.d.hit_poke = !o.no_hit_poke;
        drive.d.h_dst.resize((size_t) K);
        mem_mark("the R4 hit path");
        std::fprintf(stderr, "strata generate: R4 hit path ON - resident experts are computed on the GPU\n");
    }
    // ---- P0.S8: the routing trace.  Only meaningful with the pool running, because the ids arrive through
    // the doorbell that the pool consumes - so `--no-pool` is refused rather than silently producing an empty
    // file that would read as "the router selected nothing".
    // ---- PER-STAGE TIMING.  `--no-capture` only: an event recorded inside a stream capture is silently
    // dropped, so a captured graph cannot carry these events and the numbers would be zeros that read as
    // "every stage is free".  Refusing is the fix.
    if (o.stage_timing) {
        if (!o.no_capture) {
            std::fprintf(stderr, "strata generate: --stage-timing records CUDA events inside the layer path, "
                                 "and an event record inside a stream capture is silently dropped. Pass "
                                 "--no-capture as well.\n");
            return 2;
        }
        if (!strata::core::stage_timing_enable()) {
            std::fprintf(stderr, "strata generate: stage_timing_enable failed\n");
            return 1;
        }
        strata::core::stage_timing_name(0, "gr_read (attn)");
        strata::core::stage_timing_name(1, "attention block");
        strata::core::stage_timing_name(2, "gr_write (attn)");
        strata::core::stage_timing_name(3, "gr_read (ffn)");
        strata::core::stage_timing_name(4, "moe_route");
        strata::core::stage_timing_name(5, "moe_finish");
        strata::core::stage_timing_name(6, "gr_write (ffn)");
        // The GDN block's internals.  It is 36 of the 48 layers, 0.96 ms each, and its entire weight traffic
        // is ~26 MB - so ~0.11 ms at the measured read rate.  ~13 tiny latency-bound launches live in it and
        // a single "attention block" number cannot say which one costs anything.
        strata::core::stage_timing_name(8, "  gdn: quantize x");
        strata::core::stage_timing_name(9, "  gdn: qkv gemv");
        strata::core::stage_timing_name(10, "  gdn: conv+silu");
        strata::core::stage_timing_name(11, "  gdn: l2 norms");
        strata::core::stage_timing_name(12, "  gdn: alpha/beta/gate");
        strata::core::stage_timing_name(13, "  gdn: gdn_step");
        strata::core::stage_timing_name(14, "  gdn: z + out_norm");
        strata::core::stage_timing_name(15, "  gdn: out gemv");
    }
    std::FILE* routing = nullptr;
    if (!o.dump_routing.empty()) {
        if (o.no_pool) {
            std::fprintf(stderr, "strata generate: --dump-routing needs the expert pool; the routed ids reach "
                                 "the host through the doorbell the pool reads. Drop --no-pool.\n");
            return 2;
        }
        routing = std::fopen(o.dump_routing.c_str(), "wb");
        if (routing == nullptr) {
            std::fprintf(stderr, "strata generate: cannot write %s\n", o.dump_routing.c_str());
            return 1;
        }
        drive.routing = routing;
    }
    strata::core::PoolFn pool_fn = o.no_pool ? nullptr : &drive_pool;
    // The hit hook rides the same switch as the pool: with no pool there is no `parts` staging to
    // write into, and a hit path with nowhere to write is a wrong token rather than an error.
    strata::core::HitFn hit_fn =
        (o.no_pool || o.expert_cache <= 0) ? nullptr : &strata::core::expert_hit_run;
    void* pool_user = o.no_pool ? nullptr : (void*) &drive;
    std::fprintf(stderr, "strata generate: %d expert-pool workers%s%s\n", pool.workers(),
                 pool.host_works() ? " + the host thread" : "",
                 o.no_pool ? " (UNUSED: --no-pool)" : "");
    // STRATA_L3_PF=1 (opt-in): static row slices per worker, and after each layer the workers read the next layer's
    // likely non-resident experts (its router on this layer's input, the top STRATA_L3_PF_TOP by votes, default 4) into
    // their caches while the GPU works.  STRATA_POOL_STATIC=1: the static slices alone (an A/B arm).
    {
        const char* pf_env = std::getenv("STRATA_L3_PF");
        const char* st_env = std::getenv("STRATA_POOL_STATIC");
        size_t fb_pf = 0, tb_pf = 0;
        if (cudaMemGetInfo(&fb_pf, &tb_pf) != cudaSuccess) { (void) cudaGetLastError(); tb_pf = 0; }
        const bool want_pf = strata::core::l3_pf_auto_default(pf_env, (uint64_t) tb_pf, xcache.slots(), g.n_layers * g.n_expert, pool.workers());
        const bool want_static = want_pf || (st_env != nullptr && std::atoi(st_env) != 0);
        if (want_static && !o.no_pool && strata::kernels::cpu::expert_layout().native) {
            pool.set_static_slices(true);
            std::fprintf(stderr, "strata generate: expert pool: static row slices %s\n",
                         pool.static_slices() ? "on" : "off (the NUMA split, or one thread)");
        }
        if (want_pf && pool.static_slices()) {
            auto* fsrc = dynamic_cast<strata::core::FileExpertSource*>(srcp);
            auto* asrc = dynamic_cast<strata::core::ArenaExpertSource*>(srcp);
            std::vector<std::vector<uint16_t>> routers((size_t) g.n_layers);
            bool ok = (fsrc != nullptr || asrc != nullptr) && strata::kernels::cpu::cpu_avx2_ok() && stages.empty();
            for (int64_t l = 0; l < g.n_layers && ok; ++l) {
                const strata::core::WeightRef* w = wt.find("blk." + std::to_string(l) + ".ffn_gate_inp.weight");
                ok = w != nullptr && w->kind == strata::core::WeightKind::Bf16InF32 &&
                     w->bytes == (uint64_t) (g.n_expert * g.n_embd) * 2;
                if (!ok) break;
                routers[(size_t) l].resize((size_t) (g.n_expert * g.n_embd));
                ok = cudaMemcpy(routers[(size_t) l].data(), w->data, (size_t) w->bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
            }
            if (ok) {
                drive.l3_routers = std::move(routers);
                drive.l3_src = fsrc;
                drive.l3_arena = fsrc == nullptr ? asrc : nullptr;
                if (const char* v = std::getenv("STRATA_L3_PF_TOP")) drive.l3_top = std::max(1, std::min(16, std::atoi(v)));
                std::fprintf(stderr, "strata generate: L3 prefetch on: the next layer's top %d non-resident experts, %lld MiB of routers in RAM\n",
                             drive.l3_top, (long long) (g.n_layers * g.n_expert * g.n_embd * 2 >> 20));
            } else {
                (void) cudaGetLastError();
                std::fprintf(stderr, "strata generate: L3 prefetch off (needs the RAM copy, AVX2, one GPU and BF16 routers)\n");
            }
        }
    }

    // **THE MISALIGNMENT WARNING THAT STOOD HERE IS GONE, BECAUSE THE MISALIGNMENT IS FIXED.**
    //
    // It said the tokens were not the model's, and it was true: `session_loop` handed layer `l`'s expert
    // outputs to layer `l+1`, which multiplied them by layer `l+1`'s router weights (LEDGER L100).  The loop
    // now runs a captured PAIR per layer - `pre[l]` ending with the router and the doorbell, then the CPU
    // pool, then `post[l]` which combines those experts with THAT layer's weights - so layer `l`'s experts meet
    // layer `l`'s routing.  The generated ids changed the moment it landed, which is what a correctness fix
    // looks like from the outside.
    //
    // The cost is real and is recorded rather than hidden: the window for the CPU pool is now whatever GPU
    // work follows the ring inside `pre[l]`, which is the shared expert and nothing else - 0.038 ms against
    // 0.514 ms of CPU work per layer.  A per-layer CPU expert pool cannot be hidden behind a strictly serial
    // residual chain; the CPU term is answered by Phase 3's VRAM expert cache, not by this pipeline.

    // ---- the graphs
    strata::core::SessionGraphs gr;
    if (!o.no_capture && !native_pack) {   // plan v0.3 P6: a native pack runs verify windows only
        // a layer split's CUDA0 session owns only [0, split_at[0]), so its graphs cover that range; the
        // whole-model replay paths (`session_loop`, the plain generate loop) refuse rather than read another
        // stage's state - a split runs its layers on the stages' verifiers (serve) or prefill stage chain
        if (!strata::core::session_capture(wt, g, ss, d_parts, gr, err, /*split=*/o.gpu_stages, 0,
                                           multi_gpu ? split_at[0] : -1)) {
            std::fprintf(stderr, "strata generate: session_capture: %s\n", err.c_str());
            return 1;
        }
    }

    // **`--no-capture` AND THE EXPERTS ARE MUTUALLY EXCLUSIVE, AND SILENTLY SO.**
    //
    // The CPU expert pool is wired into `session_loop` - the host loop around the captured graphs - and
    // `session_token` has no pool hook at all.  So `--no-capture` did not merely change HOW the layers were
    // launched: it ran the whole model with `parts` left at whatever the buffer held, which is ZERO, and the
    // only symptom was `expert blobs 0` in a stats line nobody had to read.  A run that silently omits the
    // routed experts is not a slow measurement of this model, it is a measurement of a different model.
    //
    // Refusing is the fix.  `--no-pool` is the explicit way to say "I want the GPU-only floor".
    if (o.no_capture && !o.no_pool) {
        std::fprintf(stderr,
                     "strata generate: --no-capture runs `session_token`, which has NO CPU expert pool hook, so "
                     "the routed experts would silently contribute nothing. Pass --no-pool as well if the "
                     "GPU-only floor is what you want.\n");
        return 2;
    }
    // The ladder is written by `session_loop`, and `session_token` does not touch the staging buffer at all - so
    // accepting the flag there would produce a file of uninitialised memory, which reads as a wrong answer rather
    // than as a mistake.  `--no-capture` without `--no-pool` is already refused above, so this catches the pair.
    if (o.no_capture && !o.dump_layers.empty()) {
        std::fprintf(stderr,
                     "strata generate: --dump-layers is written by `session_loop`; `--no-capture` runs "
                     "`session_token` instead, which never fills the staging buffer. Drop one of the two.\n");
        return 2;
    }
    if (o.no_capture && !o.dump_halves.empty()) {
        std::fprintf(stderr,
                     "strata generate: --dump-halves is CAPTURED into the layer graphs, so it needs the "
                     "captured path; `--no-capture` never records it. Drop one of the two.\n");
        return 2;
    }

    mem_mark("the expert cache and the graphs");
    std::fprintf(stderr, "strata generate: session is up (engine %s)\n", STRATA_VERSION);
    auto run_head = [&](void* stream) -> bool {
        if (!native_head.loaded())
            return strata::core::lm_head(wt, g, ss.block, d_logits, stream, err);
        return strata::core::lm_head_mix(wt, g, ss.block, stream, err) &&
               native_head.run(ss.block.mixed, d_logits, stream, err);
    };
    float* d_emb = nullptr;
    if (cudaMalloc(&d_emb, (size_t) g.n_embd * 4) != cudaSuccess) {
        std::fprintf(stderr, "strata generate: the embedding buffer failed\n");
        return 1;
    }
    // **`sample_tokens` TAKES DEVICE POINTERS.**  It is a kernel launch; `logits` and `out` are both read and
    // written on the device.  Passing `logits.data()` - the host vector - faults inside the kernel and the
    // error surfaces at the NEXT synchronising call, which here was the next token's `embed_row`, reporting an
    // illegal access on a weight plane.  Nothing in the parameter names said device.
    int* d_next = nullptr;
    if (cudaMalloc(&d_next, sizeof(int)) != cudaSuccess) {
        std::fprintf(stderr, "strata generate: the sampler output buffer failed\n");
        return 1;
    }

    // **`R` IS BOTH THE INPUT AND THE OUTPUT, SO THE NEW TOKEN'S EMBEDDING HAS TO REPLACE THE OLD RESIDUAL.**
    // At `pos == 0` that is `session_zero`, which is the reference's own initial condition - the embedding
    // broadcast to all `hc` streams.  After that `session_zero` would also wipe the recurrence, so the
    // broadcast is done directly.  Getting this wrong is invisible for exactly one token.
    void* token_stream = o.stream_token ? main_cs : nullptr;
    auto put_input = [&](int64_t tok, int64_t pos) -> bool {
        if (!strata::core::embed_row(wt, g, tok, d_emb, token_stream, err)) {
            std::fprintf(stderr, "strata generate: %s\n", err.c_str());
            return false;
        }
        if (pos == 0) {
            strata::core::session_zero(ss, g, d_emb, token_stream);
        } else {
            for (int64_t c = 0; c < g.hc; ++c)
                if (cudaMemcpyAsync(ss.R + (size_t) c * g.n_embd, d_emb, (size_t) g.n_embd * 4,
                                    cudaMemcpyDeviceToDevice, (cudaStream_t) token_stream) != cudaSuccess) {
                    std::fprintf(stderr, "strata generate: the residual broadcast failed\n");
                    return false;
                }
        }
        return o.stream_token || cudaDeviceSynchronize() == cudaSuccess;
    };

    strata::kernels::SamplerParams sp;
    sp.greedy = o.greedy;
    sp.seed = o.seed;
    sp.top_k = o.top_k;
    sp.top_p = o.top_p;
    sp.temperature = o.temperature;
    // what this run actually samples with (the speculative loop below gets the same parameters); serve samples
    // per request instead
    if (!o.serve) {
        if (sp.greedy || sp.temperature <= 0.0f)
            std::fprintf(stderr, "strata generate: sampling greedy\n");
        else
            std::fprintf(stderr, "strata generate: sampling temperature=%g top_k=%d top_p=%g seed=%llu\n",
                         (double) sp.temperature, sp.top_k > 0 && sp.top_k < 64 ? sp.top_k : 64, (double) sp.top_p,
                         (unsigned long long) sp.seed);
    }

    std::FILE* dump = nullptr;
    // The logits header is written WITH THE FIRST ROW, not at open: a native pack never reaches the
    // per-token dump site, and a header promising rows that were never written is worse than no file.
    int32_t hdr[2] = {0, 0};
    bool hdr_written = false;
    const int64_t dump_positions = (int64_t) o.tokens.size() - 1 + o.max_new;
    if (!o.dump_logits.empty()) {
        if (dump_positions > INT32_MAX || n_vocab > INT32_MAX) {
            std::fprintf(stderr, "strata generate: logits dump dimensions exceed int32\n");
            return 2;
        }
        dump = std::fopen(o.dump_logits.c_str(), "wb");
        if (dump == nullptr) {
            std::fprintf(stderr, "strata generate: cannot write %s\n", o.dump_logits.c_str());
            return 1;
        }
        // **THE COUNT IS `n_prompt - 1 + max_new`, NOT `n_prompt + max_new`.**  The loop writes one row per
        // position from 0, and it stops once `produced` holds `max_new` tokens - and `produced` only starts
        // receiving at position `n_prompt - 1`.  So a 5-token prompt with `--max-new 6` writes 10 rows, and the
        // header used to claim 11.  A header that describes a different file from the one written is the same
        // class of defect as a self-check that verifies the wrong invariant: anything reading the count instead
        // of the size gets a wrong answer that looks authoritative.  `tools/logits_identical.py` caught it by
        // parsing the header and refusing the file.
        const int32_t n_rows = (int32_t) strata::program::logits_selection::row_count(dump_positions, o.logits_stride);
        hdr[0] = n_vocab; hdr[1] = n_rows;
    }

    // ---- THE C1 ORACLE: ONE RESIDUAL SNAPSHOT PER LAYER PER POSITION, so the engine can be bisected against
    // `llama-debug`'s `l_last-<il>` node instead of against a single end-to-end perplexity.  The buffer is
    // PINNED because `session_loop` enqueues a device-to-host copy into it after every layer and the transfer
    // would otherwise be staged through a pageable bounce buffer on the critical path.
    std::FILE* layer_dump = nullptr;
    float* layer_stage = nullptr;
    const size_t layer_floats = (size_t) (g.n_layers + 1) * (size_t) g.hc * (size_t) g.n_embd;
    if (!o.dump_layers.empty()) {
        layer_dump = std::fopen(o.dump_layers.c_str(), "wb");
        if (layer_dump == nullptr) {
            std::fprintf(stderr, "strata generate: cannot write %s\n", o.dump_layers.c_str());
            return 1;
        }
        if (cudaHostAlloc((void**) &layer_stage, layer_floats * sizeof(float), cudaHostAllocDefault) !=
            cudaSuccess) {
            std::fprintf(stderr, "strata generate: cannot pin the layer-dump staging buffer\n");
            return 1;
        }
    }

    // ---- prefill is the DECODE PATH ONE TOKEN AT A TIME, which `phase-2-correct-engine.md:12-13` says is
    // fine here: "process the prompt through the decode-style graphs in small batches; a 19K-token prompt will
    // take minutes".  A real batched prefill is P2.S6's other half and is not this.
    //
    // **THE LOOP IS `feed -> 48 layers -> head -> sample -> feed`, AND THE FIRST GENERATED TOKEN COMES FROM THE
    // LAST *PROMPT* POSITION.**  The first version sampled only on the decode positions, so `produced` was
    // still empty when the first generated position asked for `produced.back()` - an out-of-bounds read on an
    // empty vector.  Teacher forcing below is what makes the distinction unnecessary to special-case: for every
    // position before the last prompt one, the next input is the PROMPT's next token, and after that it is the
    // sampled one.
    strata::spec::PackBpeCodec cli_bpe_codec;
    if (!o.serve && o.spec >= 2 && (o.suffix_draft > 0 || o.lookup_chain > 0) && !o.pack.empty()) {
        const char* se = std::getenv("STRATA_SUFFIX_SHADOW");
        if (se != nullptr ? se[0] != '0' : g_nv8211_main) {
            std::string bpe_err;
            if (cli_bpe_codec.load(o.pack, bpe_err)) (void) cli_bpe_codec.preload_merges();
        }
    }
    std::vector<int64_t> produced;
    double total_ms = 0;
    double prefill_ms = 0;   // positions 0 .. n_prompt-2: prompt tokens that only condition
    const Clock::time_point t_start = Clock::now();
    double ttft_ms = 0;
    const int64_t n_prompt = (int64_t) o.tokens.size();
    int64_t tok = o.tokens[0];

    // ---- THE PURE-GPU MEASUREMENT.  `session_replay` launches all 48 `pre` graphs back to back on one stream
    // with NO host work between them - no doorbell poll, no pool, no parts copy - so what it times is the GPU
    // executing the layer sequence and nothing else.  It had been declared, defined and never called since the
    // day it was written.
    //
    // **THIS IS THE MEASUREMENT THAT SAYS WHETHER THE ENGINE IS HOST-BOUND OR GPU-BOUND**, and the stage table
    // cannot answer it: those events measure the interval between two marks on a stream, which includes every
    // gap where the GPU sat idle waiting for the host to enqueue the next kernel.  In `--no-capture` those gaps
    // are the host's launch latency and they are proportional to the KERNEL COUNT rather than to any work, so
    // the no-capture stage shares are shares of kernel count - which is why the attention block, with the most
    // kernels, looks like 55% of the token there.
    // ---- R0.9: THE PER-STAGE TABLE ON THE CAPTURED GRAPH.
    if (o.gpu_stages) {
        strata::core::doorbell_reset(db);
        double mix = 0, ffn = 0, post = 0;
        if (!strata::core::session_replay_stages(g, 0, 0, ss, gr, main_cs, mix, ffn, post, err)) {
            // #610: a native (IQ) pack captures no per-layer graphs; the serve path times its window's stages
            std::fprintf(stderr, "strata generate: %s%s\n", err.c_str(),
                         native_pack ? " - a native (IQ) pack has no per-layer graphs to replay. Its decode window's GPU "
                                       "stages are printed per request by the serve path instead: STRATA_VERIFY_PROFILE=1 "
                                       "STRATA_DECODE_TIMING=1 with --serve (docs/DETAILS.md, \"Where a decode window's "
                                       "time goes\")" : "");
            return 1;
        }
        const int reps = 20;
        double t_mix = 0, t_ffn = 0, t_post = 0;
        for (int r = 0; r < reps; ++r) {
            if (!strata::core::session_replay_stages(g, 0, 0, ss, gr, main_cs, mix, ffn, post, err)) {
                std::fprintf(stderr, "strata generate: %s\n", err.c_str());
                return 1;
            }
            t_mix += mix;
            t_ffn += ffn;
            t_post += post;
        }
        const double tot = t_mix + t_ffn + t_post;
        std::printf("\nper-stage GPU time on the CAPTURED graph, one token over %lld layers\n",
                    (long long) g.n_layers);
        std::printf("  %-22s %9.3f ms/token  %8.3f ms/layer  %6.1f%%\n", "mixer (gr_read+attn+gr_write)",
                    t_mix / reps, t_mix / reps / (double) g.n_layers, 100.0 * t_mix / tot);
        std::printf("  %-22s %9.3f ms/token  %8.3f ms/layer  %6.1f%%\n", "ffn front + router",
                    t_ffn / reps, t_ffn / reps / (double) g.n_layers, 100.0 * t_ffn / tot);
        std::printf("  %-22s %9.3f ms/token  %8.3f ms/layer  %6.1f%%\n", "post (moe_finish+gr_write)",
                    t_post / reps, t_post / reps / (double) g.n_layers, 100.0 * t_post / tot);
        std::printf("  %-22s %9.3f ms/token\n", "sum of the three", tot / reps);

        // ---- AND THE MIXER BY LAYER KIND, because 36 of the 48 are GDN and 12 are QSA and a total cannot
        // separate them.  Round 309's uncaptured table put GDN at 10.88 ms for 36 layers against QSA's 4.56 for
        // 12, which would make the recurrence the largest single R3 target - and that table had `moe_finish`
        // wrong by 4x, so the ratio is re-derived here from the captured graph rather than inherited.
        {
            // **ACCUMULATED OVER `reps`, NOT MEASURED ONCE AND THEN DIVIDED.**  The first version called the
            // per-layer replay a single time and printed `gdn / reps`, which reported GDN at 0.480 ms/token
            // against a mixer total of 14.039 - a factor of exactly `reps`, and the tell was that
            // 0.480 + 0.220 = 0.700 = 14.039 / 20.
            std::vector<double> acc((size_t) g.n_layers, 0.0), per;
            double f2 = 0, p2 = 0;
            for (int r = 0; r < reps; ++r) {
                if (!strata::core::session_replay_stages_per_layer(g, 0, 0, ss, gr, main_cs, per, f2, p2, err)) {
                    std::fprintf(stderr, "strata generate: %s\n", err.c_str());
                    return 1;
                }
                for (int64_t l = 0; l < g.n_layers; ++l) acc[(size_t) l] += per[(size_t) l];
            }
            double gdn = 0, qsa = 0, worst = 0;
            int64_t ng = 0, nq = 0, worst_l = 0;
            for (int64_t l = 0; l < g.n_layers; ++l) {
                const double v = acc[(size_t) l] / reps;
                if (strata::core::is_qsa_layer(g, l)) { qsa += v; ++nq; }
                else { gdn += v; ++ng; }
                if (v > worst) { worst = v; worst_l = l; }
            }
            std::printf("\n  the mixer by layer kind, averaged over %d runs\n", reps);
            std::printf("  %-22s %9.3f ms/token  %8.3f ms/layer  (%lld layers)\n", "GDN layers",
                        gdn, ng ? gdn / (double) ng : 0.0, (long long) ng);
            std::printf("  %-22s %9.3f ms/token  %8.3f ms/layer  (%lld layers)\n", "QSA layers",
                        qsa, nq ? qsa / (double) nq : 0.0, (long long) nq);
            std::printf("  %-22s layer %lld at %.3f ms\n", "worst mixer layer", (long long) worst_l, worst);
            std::printf("  %-22s %9.3f ms/token (must equal the mixer above)\n", "GDN + QSA", gdn + qsa);
        }

        // ================================ R0.11: THE FIVE STAGES SEPARATELY ================================
        //
        // Prefixes 1..5 are replayed per layer with the residual restored between them, and consecutive
        // differences are the per-stage times.  **THE CHECK IS THAT THE FIVE SUM TO THE THREE-GRAPH TOTAL** -
        // the same independent-restatement test that caught round 320's divide-by-reps bug, and it is the only
        // reason to believe a table built out of differences.
        {
            std::vector<double> acc5(5, 0.0), per, s5;
            for (int r = 0; r < reps; ++r) {
                if (!strata::core::session_replay_stage_prefixes(g, 0, 0, ss, gr, main_cs, s5, per, err)) {
                    std::fprintf(stderr, "strata generate: %s\n", err.c_str());
                    return 1;
                }
                for (int k = 0; k < 5; ++k) acc5[(size_t) k] += s5[(size_t) k];
            }
            static const char* sn[5] = {"0 gr_read (attn)", "1 attention", "2 gr_write (attn)",
                                        "3 gr_read (ffn)", "4 moe_route (router)"};
            const char* kind[5] = {"GR", "ATTN", "GR", "GR", "ROUTER"};
            double tot5 = 0, gr_ms = 0;
            std::printf("\n  the five stages separately, by differencing prefixes\n");
            std::printf("  %-24s %-8s %10s %10s %8s\n", "stage", "kind", "ms/token", "ms/layer", "share");
            for (int k = 0; k < 5; ++k) {
                const double v = acc5[(size_t) k] / reps;
                tot5 += v;
                if (k != 1 && k != 4) gr_ms += v;
                std::printf("  %-24s %-8s %10.3f %10.4f %7.1f%%\n", sn[k], kind[k], v,
                            v / (double) g.n_layers, 0.0);
            }
            for (int k = 0; k < 5; ++k) {
                const double v = acc5[(size_t) k] / reps;
                (void) v;
            }
            std::printf("  %-24s %-8s %10.3f\n", "sum of the five", "", tot5);
            std::printf("  %-24s %-8s %10.3f   <- R3.3's target is <= 3 ms for all four passes\n",
                        "GR passes (0,2,3)", "GR", gr_ms);
            std::printf("\n  the three-graph total above was %.3f ms/token; the five must account for it.\n",
                        tot / reps);

            // ================================ R3.5c: THE SAME TABLE, A DIFFERENT WAY ================================
            //
            // The differencing table above mixes five graphs per layer, so stage 4's interval carries the launch
            // of the FULL five-stage graph while stage 3's carries a four-stage one.  This sweep launches ONE
            // graph type per layer and nothing else, so that bias cannot exist.  **If the two disagree, the
            // difference IS the bias and this one is right** - and stage 4 is the router, so it is exactly the
            // number that must not be wrong.
            {
                double sweep[6] = {0, 0, 0, 0, 0, 0};
                for (int k = 1; k <= 5; ++k) {
                    double acc = 0, one = 0;
                    for (int r = 0; r < reps; ++r) {
                        if (!strata::core::session_replay_stage_sweep(g, 0, 0, ss, gr, main_cs, k, one, err)) {
                            std::fprintf(stderr, "strata generate: %s\n", err.c_str());
                            return 1;
                        }
                        acc += one;
                    }
                    sweep[k] = acc / reps;
                }
                std::printf("\n  the same five stages, by SWEEPING each prefix back to back (no graph switching)\n");
                std::printf("  %-24s %10s %10s %12s\n", "stage", "prefix sweep", "difference", "bias");
                static const char* sn2[5] = {"0 gr_read (attn)", "1 attention", "2 gr_write (attn)",
                                             "3 gr_read (ffn)", "4 moe_route (router)"};
                for (int k = 0; k < 5; ++k) {
                    const double sw = sweep[k + 1] - sweep[k];
                    const double df = acc5[(size_t) k] / reps;
                    std::printf("  %-24s %10.3f %10.3f %11.1f%%\n", sn2[k], sw, df,
                                sw != 0.0 ? 100.0 * (df / sw - 1.0) : 0.0);
                }
                std::printf("  %-24s %10.3f   (full pre, 48 layers)\n", "prefix 5 total", sweep[5]);
            }
        }
        std::printf("\n  compare `--gpu-only-full`, which replays the same work as TWO graphs per layer.  The\n");
        std::printf("  three sum slightly above it because each launch carries the driver's gap.\n");
        strata::core::session_graphs_free(gr);
        strata::core::doorbell_free(db);
        cudaFree(d_next);
        return 0;
    }

    if (o.graph_only) {
        strata::core::doorbell_reset(db);
        // one warm pass so the first launch does not pay for page mapping
        if (!strata::core::session_replay(g, 0, 0, ss, gr, main_cs, err)) {
            std::fprintf(stderr, "strata generate: session_replay warm: %s\n", err.c_str());
            return 1;
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "strata generate: session_replay warm faulted\n");
            return 1;
        }
        const int reps = 20;
        const Clock::time_point t0 = Clock::now();
        for (int r = 0; r < reps; ++r) {
            if (!strata::core::session_replay(g, 0, 0, ss, gr, main_cs, err)) {
                std::fprintf(stderr, "strata generate: session_replay: %s\n", err.c_str());
                return 1;
            }
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "strata generate: session_replay faulted: %s\n", cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / (double) reps;
        std::printf("pre graphs only   %8.2f ms per token over %lld layers  ->  %.2f tok/s of GPU work\n", ms,
                    (long long) g.n_layers, ms > 0 ? 1000.0 / ms : 0.0);
        std::printf("                  %8.3f ms per layer\n", ms / (double) g.n_layers);
        return 0;
    }

    // ---- R0.3: THE TRUE PER-TOKEN GPU FLOOR.
    //
    // `--graph-only` above launches ONLY `gr.execs[l]`, the `pre` graphs.  It omits the 48 `post` graphs - the
    // shared expert, the combine and the second `gr_write` - and the LM head.  Everything this project published
    // as "39.8 ms pure GPU" came from that loop while being described as the whole GPU, which also made the
    // "host's share = 49.4 - 39.8 = 9.6 ms" figure wrong by however much the missing work costs.  See
    // Memory/ERRORS.md A4/A5.
    //
    // This flag is what "pure GPU" has to mean, and it replaces that number everywhere.  No pool runs, so
    // `parts` keeps whatever the buffer holds and the timing is GPU work alone.
    if (o.gpu_only_full) {
        strata::core::doorbell_reset(db);
        const int reps = 20;
        double ms_layers = 0, ms_head = 0;
        for (int r = -1; r < reps; ++r) {          // r == -1 is the warm pass, not counted
            const Clock::time_point t0 = Clock::now();
            if (!strata::core::session_replay_full(g, 0, 0, ss, gr, main_cs, err)) {
                std::fprintf(stderr, "strata generate: session_replay_full: %s\n", err.c_str());
                return 1;
            }
            // The sync is INSIDE the interval on purpose: it is the wait for the GPU, so t1 - t0 is GPU time.
            if (cudaStreamSynchronize((cudaStream_t) main_cs) != cudaSuccess) {
                std::fprintf(stderr, "strata generate: gpu-only-full layers faulted: %s\n",
                             cudaGetErrorString(cudaGetLastError()));
                return 1;
            }
            const Clock::time_point t1 = Clock::now();
            if (!run_head(main_cs)) {
                std::fprintf(stderr, "strata generate: gpu-only-full lm_head: %s\n", err.c_str());
                return 1;
            }
            if (cudaStreamSynchronize((cudaStream_t) main_cs) != cudaSuccess) {
                std::fprintf(stderr, "strata generate: gpu-only-full head faulted: %s\n",
                             cudaGetErrorString(cudaGetLastError()));
                return 1;
            }
            const Clock::time_point t2 = Clock::now();
            if (r < 0) continue;
            ms_layers += std::chrono::duration<double, std::milli>(t1 - t0).count();
            ms_head += std::chrono::duration<double, std::milli>(t2 - t1).count();
        }
        ms_layers /= (double) reps;
        ms_head /= (double) reps;
        const double ms = ms_layers + ms_head;
        std::printf("GPU floor pre+post+head %7.2f ms per token  ->  %.2f tok/s of GPU work\n", ms,
                    ms > 0 ? 1000.0 / ms : 0.0);
        std::printf("                  %8.3f ms layers (%lld x pre+post)\n", ms_layers, (long long) g.n_layers);
        std::printf("                  %8.3f ms per layer\n", ms_layers / (double) g.n_layers);
        std::printf("                  %8.3f ms LM head\n", ms_head);
        return 0;
    }

    // ---- **THE TOKEN PATH ALLOCATES NOTHING (P2.T10, review finding H3).**
    //
    // `session_loop` used to allocate its pinned staging buffer, its probe event and its host pin ON EVERY
    // TOKEN, and `cudaFreeHost` at the end of each call implicitly synchronises the device - so every token
    // finished with a device-wide sync nobody asked for.  The scratch is created once here and reused; it also
    // owns the host pin for the whole session rather than taking and releasing it per token.
    strata::core::SessionLoopScratch loop_scratch;
    struct ScratchFree {
        strata::core::SessionLoopScratch* p;
        ~ScratchFree() { if (p != nullptr) p->free(); }
    } scratch_free{&loop_scratch};
    // Initialised unconditionally, including under --no-pool: the loop validates the scratch it is handed, so
    // passing a default-constructed one is an error rather than a fallback.  (It was, and the guard caught it -
    // which is the point of the guard.)  One allocation at setup either way.
    if (!loop_scratch.init((size_t) K * g.n_embd * 4, err)) {
        std::fprintf(stderr, "strata generate: %s\n", err.c_str());
        return 1;
    }
    // Plan v0.3 P3: the whole token as ONE graph whenever nothing needs a host step between the ring and post[l]
    // (the VRAM expert tier and the per-layer dumps do).  `--no-token-graph` keeps two graphs per layer.
    strata::core::TokenGraph tgraph;
    struct TokenGraphFree {
        strata::core::TokenGraph* p;
        ~TokenGraphFree() { strata::core::token_graph_free(*p); }
    } tgraph_free{&tgraph};
    // Plan v0.3 P4: with a PROFILE-filled cache the residency is static, so the hit decision moves onto the
    // device and the token graph keeps it.  (A cache filled on demand still needs the per-layer host path.)
    std::vector<int32_t> host_res;
    // The residency table is read by kernels on non-blocking streams, which do not wait for the legacy stream a plain
    // cudaMemcpy runs on, and a pageable copy can return before its DMA has landed: each upload waits for its own copy
    // (the current device's legacy stream, stream 0 - nothing else; HIP has no cudaStreamLegacy name, #550).
    auto res_put = [&host_res](int32_t* dst) -> cudaError_t {
        const cudaError_t e = cudaMemcpy(dst, host_res.data(), host_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        return e != cudaSuccess ? e : cudaStreamSynchronize(nullptr);
    };
    int32_t* d_res = nullptr;
    int32_t* d_hit_count = nullptr;
    strata::core::TokenHits thits;
    const bool zero_slot_res = (o.expert_cache == 0) && native_pack && !profile.empty() && !o.no_pool;
    const bool graph_hits = (hit_fn != nullptr || zero_slot_res) && !profile.empty() && !o.no_pool;
    if (graph_hits && !o.no_capture && !o.no_token_graph && layer_dump == nullptr && half_dump == nullptr) {
        host_res.assign((size_t) (g.n_layers * g.n_expert), strata::core::kNotResident);
        int64_t resident = 0;
        for (int64_t l = 0; l < g.n_layers; ++l)
            for (int64_t e = 0; e < g.n_expert; ++e) {
                const int st = multi_gpu ? stage_of(l) : 0;
                const int32_t slot = (st == 0 && xcache.slots() <= 0) ? strata::core::kNotResident
                                   : (st > 0 ? stages[(size_t) st - 1]->cache.slot_of(l, e) : xcache.slot_of(l, e));
                host_res[(size_t) (l * g.n_expert + e)] = slot;
                if (slot != strata::core::kNotResident) ++resident;
            }
        if (cudaMalloc((void**) &d_res, host_res.size() * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc((void**) &d_hit_count, sizeof(int32_t)) != cudaSuccess ||
            res_put(d_res) != cudaSuccess) {
            std::fprintf(stderr, "strata generate: the device residency table could not be staged\n");
            return 1;
        }
        thits.d_res = d_res;
        thits.n_expert = g.n_expert;
        if (zero_slot_res) {
            drive.d.cache_blob = (int64_t) strata::kernels::cpu::expert_layout().max_blob;
            drive.d.cache_base = nullptr;
        }
        // a file-backed arena (STRATA_ARENA_MMAP): the experts no GPU holds are the ones the CPU pool and the
        // prompt path will read - start reading them now instead of faulting them in 4 KB at a time mid-request
        // ... and the ones a GPU holds are handed back first (STRATA_ARENA_RELEASE=0 keeps them): the fill read the
        // whole arena, and left mapped and referenced it crowds every other allocation into swap
        {
            static const bool keep = std::getenv("STRATA_ARENA_RELEASE") && std::getenv("STRATA_ARENA_RELEASE")[0] == '0';
            rss_probe("before the release");
            uint64_t released = 0;
            if (!keep)
                for (size_t i = 0; i < host_res.size(); ++i)
                    if (host_res[i] != strata::core::kNotResident)
                        released += srcp->release((int64_t) i / g.n_expert, (int64_t) i % g.n_expert);
            if (released > 0)
                std::fprintf(stderr, "strata generate: expert arena: %.2f GiB of VRAM-held experts handed back to the OS\n",
                             (double) released / (1024.0 * 1024.0 * 1024.0));
            rss_probe("after the release");
            int64_t pf = 0;
            for (size_t i = 0; i < host_res.size(); ++i)
                if (host_res[i] == strata::core::kNotResident) {
                    srcp->prefetch((int64_t) i / g.n_expert, (int64_t) i % g.n_expert);
                    ++pf;
                }
            (void) pf;
            rss_probe("after the prefetch hints");
        }
        for (auto& st : stages) {   // layer split across GPUs: the same table on every device
            const strata::core::OnDevice on(st->dev);
            if (cudaMalloc((void**) &st->d_res, host_res.size() * sizeof(int32_t)) != cudaSuccess ||
                res_put(st->d_res) !=
                    cudaSuccess) {
                std::fprintf(stderr, "strata generate: layer split: CUDA%d residency table failed\n", st->dev);
                return 1;
            }
        }
        thits.cache_base = drive.d.cache_base;
        thits.blob = drive.d.cache_blob;
        thits.d_slot = drive.d.d_slot;
        thits.d_dst = drive.d.d_dst;
        thits.d_count = d_hit_count;
        thits.x_q8 = drive.d.x_q8_0_hit;
        thits.x_scale = drive.d.x_q8_0_hit_scale;
        thits.scratch = drive.d.hit_scratch;
        thits.hit_out = drive.d.hit_out;
        drive.d.host_res = host_res.data();
        std::fprintf(stderr, "strata generate: token graph hit path: %lld resident experts, decided on the device\n",
                     (long long) resident);
    }
    if (!o.no_capture && !o.no_token_graph && layer_dump == nullptr && half_dump == nullptr &&
        (hit_fn == nullptr || thits.on()) && !native_pack && !multi_gpu) {   // a split's token graph cannot span stages
        if (!strata::core::session_capture_token(wt, g, ss, d_parts, loop_scratch.y_miss, loop_scratch.parts_bytes,
                                                 tgraph, err, thits.on() ? &thits : nullptr)) {
            std::fprintf(stderr, "strata generate: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "strata generate: token graph captured (48 layers, one launch per token)\n");
    }

    // ================================ WHERE THE HOST TERM GOES, PER TOKEN ================================
    //
    // **`--gpu-only-full` MEASURES THE 48 LAYER GRAPHS AND THE LM HEAD AND NOTHING ELSE.**  It never enters
    // this loop, so it does not run `ple_stage_token`, `embed_row`, the whole-vocabulary logits readback, the
    // NaN scan or the sampler - and `--no-pool --stats` against that floor was being read as "the per-layer
    // round trip costs 12.4 ms" when an unknown part of it is per TOKEN, not per layer.  That is the same error
    // the review catalogued as A4/A5, one level down: a difference between two measurements attributed to a
    // mechanism that neither of them isolates.
    //
    // Six accumulators, because the six have different fixes.  Reported in `--stats` as ms/token.  **The
    // boundary after the layer loop is the one that matters**: without it the head's interval swallows all 48
    // layers and the report reads as "head = 50 ms", which is not a thing that can happen to 1.4 ms of GPU
    // work.  That is not hypothetical - it is what the first version of this printed.
    double ms_ple = 0, ms_embed = 0, ms_layers = 0, ms_head = 0, ms_readback = 0, ms_sample = 0;
    int64_t phase_tokens = 0;

    // ================================ plan v0.3 P8: THE PERSISTENT ENGINE (--serve) ================================
    //
    // The weights, the expert arena and the VRAM tier load once; then requests arrive on stdin, one per line,
    //
    //     GEN <max_new> <id,id,...>
    //
    // and each generated token is written to stdout as `T <id>` as soon as its verify window is done, followed by
    //
    //     DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <stop|length|cancel|nonfinite> <drafts accepted>
    //          <drafts offered> <prompt tokens reused> ... <prompt tokens read>   (see the DONE line below; #471)
    //
    // `nonfinite` (#879): a window's head logits held a NaN or an infinity (Verifier::nonfinite_row).  None of that
    // window's tokens was written; every state that may carry the poison (the live session, the checkpoints, the
    // parked conversations, the idle batch slots) is dropped at the next request's start, which reads its prompt from
    // token 0.  A batch slot ends the same way: `BDONE <slot> <n> nonfinite`.
    //
    // Before that, `RESUME <n>` (n prompt tokens are not read again), `PP <position> <prompt_tokens> <ms> <tok/s>`
    // after every prompt chunk, and `REUSED <n>` once the prompt is read.  (`ERR <message>` instead when a request
    // cannot run; `STOP` ends the running request at its next step; `QUIT` ends the process.)  A request continues
    // from the live session or the longest conversation checkpoint its prompt starts with (see ConvCheckpoint),
    // otherwise from an empty sequence (`session_zero`); the rest of the prompt goes through the batched prompt path
    // and its last token through the first verify window - the path all three model files share.  Decoding is greedy.
    // The expert-cache slots (from the end of the cache) that hold the prompt path's buffers for a chunk, and the
    // bytes from the first of them to the end.
    // the share of expert bytes the arena could pin (sizes the prompt path's streamed ring and its lend cap)
    if (srcp != nullptr && o.prefill_chunk > 0) {
        uint64_t pinned = 0, total = 0;
        const auto& lay = strata::kernels::cpu::expert_layout();
        for (int64_t l = 0; l < g.n_layers; ++l)
            for (int64_t e = 0; e < g.n_expert; ++e) {
                const uint64_t b = lay.blob_bytes(l);
                total += b;
                if (srcp->pinned(l, e)) pinned += b;
            }
        double share = total ? (double) pinned / (double) total : 1.0;
        if (const char* t = std::getenv("STRATA_TEST_PINNED_SHARE")) share = std::atof(t);   // tests: the Windows-like ring rule
        strata::prefill::Prefill::set_pinned_share(share);
    }
    // bytes -> slots for CUDA0's cache: exact when it knows its per-slot offsets (a native pack's blobs differ
    // per layer), otherwise max_blob each.
    auto slots_from_bytes = [&](uint64_t need) -> int64_t {
        const int64_t blob = (int64_t) strata::kernels::cpu::expert_layout().max_blob;
        int64_t k = (int64_t) ((need + (uint64_t) blob - 1) / (uint64_t) blob);
        if (xcache.slot_offsets() != nullptr) {   // sized slots: take slots from the end until they hold `need`
            k = 0;
            while (k < xcache.slots() &&
                   (uint64_t) (xcache.bytes() - (int64_t) xcache.slot_offsets()[xcache.slots() - k]) < need) ++k;
        }
        return k;
    };
    // ...and its inverse, for the ring's room: the bytes the cache's last `k` slots hold.  k can arrive <= 0: the
    // caller's lend budget is `min(slots - 128, pct * slots / 100)` and goes negative on a cache smaller than 128
    // slots, where `slots - k` would index slot_offsets() past its end.  Such a cache lends nothing, so say so.
    auto bytes_from_slots = [&](int64_t k) -> uint64_t {
        if (k <= 0) return 0;
        if (xcache.slot_offsets() != nullptr)
            return (uint64_t) (xcache.bytes() - (int64_t) xcache.slot_offsets()[xcache.slots() - k]);
        return (uint64_t) k * (uint64_t) strata::kernels::cpu::expert_layout().max_blob;
    };
    auto lend_slots = [&](int64_t c) -> int64_t {
        return slots_from_bytes(strata::prefill::Prefill::bytes_needed(g, ss, c, srcp != nullptr));
    };
    // `lend_bytes` went with the single-cache serve loan: a participant's loan is priced by `part_bytes` from its
    // OWN cache, and the only other user of the old helper was the serve path's own relayout.
    auto request_chunk = [](int64_t tokens, int64_t max_chunk) -> int64_t {
        if (tokens <= 0 || max_chunk <= 0) return 0;
        const int64_t rounded = tokens > std::numeric_limits<int64_t>::max() - 255
                                    ? tokens
                                    : ((tokens + 255) / 256) * 256;
        return std::min(max_chunk, rounded);
    };
    // The loan is sized from the walk the piece takes.  The chunk above is rounded UP to the 256 grid, but the walk is decided from
    // the real token count (a piece below stream_all_min() walks staged), so a 999-token piece under a 1,024 floor was lent the
    // streamed layout's 512-slot ring and fused buffers while it walked staged: 478 more experts streamed per prompt, 275 ms at 1,000
    // tokens (RTX A6000).  Applies to every piece within 255 tokens under the floor (769-1,023 at 1,024; 2,817-3,071 under the CPU
    // share's 3,072).  STRATA_PREFILL_LOAN_WALK=0 keeps the rounded chunk.
    static const bool loan_by_walk = [] { const char* e = std::getenv("STRATA_PREFILL_LOAN_WALK"); return !(e != nullptr && e[0] == '0'); }();
    // The lent fused layout's MMQ tail is sized from the segment's own last chunk, not from the stream floor (a floor of 3,584
    // against 1,024 costs ~92 expert slots on an RTX A6000, streamed again by every chunk above the floor).  One GPU, no peer, no
    // --batch above one slot, no head alias; a layer split keeps the floor's tail.  STRATA_PREFILL_TAIL_LOAN=0 keeps today's size.
    static const bool tail_loan_on = [] { const char* e = std::getenv("STRATA_PREFILL_TAIL_LOAN"); return !(e != nullptr && e[0] == '0'); }();
    // STRATA_DBG_TAIL_NOREUSE=1 (a test of the backstop): a loan is reused by chunk alone, as before the tail rule - a later short segment then
    // overruns the tail and the chunk check in Prefill::run_impl must end the request with its error
    static const bool dbg_tail_noreuse = [] { const char* e = std::getenv("STRATA_DBG_TAIL_NOREUSE"); return e != nullptr && e[0] == '1'; }();
    auto loan_chunk = [&](int64_t tokens, int64_t chunk) -> int64_t {
        return loan_by_walk ? strata::prefill::loan_rules::walk_chunk(tokens, chunk, strata::prefill::Prefill::stream_all_min_tokens())
                            : chunk;
    };
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
    // A build without MMQ (prefill.cpp STRATA_PF_OWN_ONLY): ONE GPU reads a segment longer than its chunk in n = ceil(tokens /
    // max_chunk) chunks of EQUAL size by default, also when today's last chunk would be under the stream floor (a sub-floor
    // remainder costs close to a full pass where most experts stream: RTX 5070 12 GB, Q2_0, 14,000-32,000 tokens, 0.923-1.001 of
    // today's time; equal_cut_rule.hpp).  `one_gpu`: no layer split, no peer card, one slot, no head alias.  A layer split keeps
    // today's cut, or with STRATA_PREFILL_EQUAL=1 the older opt-in rule below (#693); STRATA_PREFILL_EQUAL=0 keeps today's cut
    // everywhere.  `request_chunk` is unchanged (STRATA_SPLIT_SMALL_OWN uses it too).
    static const strata::prefill::equal_cut::Cut equal_cut_one = strata::prefill::equal_cut::pick(std::getenv("STRATA_PREFILL_EQUAL"), true);
    static const strata::prefill::equal_cut::Cut equal_cut_split = strata::prefill::equal_cut::pick(std::getenv("STRATA_PREFILL_EQUAL"), false);
    auto equal_chunk = [&](int64_t tokens, int64_t max_chunk, bool one_gpu) -> int64_t {
        return strata::prefill::equal_cut::chunk(one_gpu ? equal_cut_one : equal_cut_split, tokens, max_chunk,
                                                 strata::prefill::Prefill::stream_all_min_tokens());
    };
    // #2824: as below; a prompt with no host plan takes the cut above
    auto planned_chunk = [&](int64_t tokens, int64_t cap, int64_t plan, bool one_gpu) -> int64_t {
        if (plan <= 0 || plan >= cap || tokens <= 0) return equal_chunk(tokens, cap, one_gpu);
        return strata::program::prefill_plan::balanced_chunk(tokens, cap, plan);
    };
#else
    // STRATA_PREFILL_EQUAL=1 (opt-in, PR #693): a segment of `tokens` reads in n = ceil(tokens / max_chunk) chunks of EQUAL
    // size (ceil(tokens / n) rounded up to 256) instead of full chunks and a short last one.  A chunk of
    // stream_all_min_tokens() or more streams every expert the GPU does not hold, whatever its length, so a prompt's cost
    // is its number of such chunks and equal chunks borrow no more slots than that count needs.  A last chunk below
    // stream_all_min_tokens() stays as it is (it moves only the experts its own tokens route to).  Used ONLY where a
    // segment's chunk is chosen (the serve lend, generate's prompt); `request_chunk` is unchanged because
    // STRATA_SPLIT_SMALL_OWN uses it too.  The chunk geometry changes the rounding, so it is off by default.
    static const bool equal_chunks = [] { const char* e = std::getenv("STRATA_PREFILL_EQUAL"); return e != nullptr && e[0] == '1'; }();
    auto equal_chunk = [&](int64_t tokens, int64_t max_chunk) -> int64_t {
        const int64_t plain = request_chunk(tokens, max_chunk);
        if (!equal_chunks || tokens <= 0 || max_chunk <= 0) return plain;
        const int64_t n = tokens / max_chunk + (tokens % max_chunk != 0);
        const int64_t last = tokens - (n - 1) * max_chunk;
        if (n <= 1 || last < strata::prefill::Prefill::stream_all_min_tokens()) return plain;
        const int64_t per = tokens / n + (tokens % n != 0);
        const int64_t rounded = per > std::numeric_limits<int64_t>::max() - 255 ? per : ((per + 255) / 256) * 256;
        return std::min(max_chunk, rounded);
    };
    // #2824: the chunk a request of `tokens` reads in when the host-aware plan chose `plan` (< cap, the buffers' chunk = what the VRAM
    // scan picked).  A prompt that fits one chunk of `cap` keeps ONE chunk, as before (a single pass reads each expert once, so the
    // page cache cannot thrash, and splitting it would only add a pass); a longer one reads in n = ceil(tokens / plan) chunks of
    // EQUAL size (no tiny tail), at most `cap`.
    auto planned_chunk = [&](int64_t tokens, int64_t cap, int64_t plan) -> int64_t {
        if (plan <= 0 || plan >= cap || tokens <= 0) return equal_chunk(tokens, cap);
        return strata::program::prefill_plan::balanced_chunk(tokens, cap, plan);
    };
#endif
    // The prompt path's chunk and the slots it borrows for its buffers: the requested chunk halved until it fits,
    // or with --prefill auto the largest chunk whose buffers take at most kAutoLendPct % of the slots (a
    // lent slot's expert is streamed during the prompt and refilled after it; measured on a 12 GB card, 32K Q2_0
    // prompt: 4096 791 tok/s, 6144 878, 8192 973 with 69% of the slots lent).  A request lends only what its own
    // prompt needs (Prefill::relayout), so a big chunk costs short prompts nothing.  0 = none fits.
    // at 8192-token chunks nearly every expert streams anyway, so a lent slot costs little: 90% when the
    // copies are DMA from pinned RAM (Q2_0 8192 + a 384-slot ring: 1283 tok/s), 85% when host copies are the
    // limit (lending more only streams more through them).  STRATA_PREFILL_LEND_PCT overrides (tuning).
    // Hoisted out of plan_lend: the serve path's per-stage loans obey the same cap, one participant at a time.
    const int64_t kAutoLendPct = [] {
        const char* v = std::getenv("STRATA_PREFILL_LEND_PCT");
        return v ? (int64_t) std::atoi(v)
                 : g_lend_keep != 128 ? (int64_t) 100   // a card too short for the usual loan (see the cache sizing) lends what it must: the cap is for cards with room
                 : (int64_t) (strata::prefill::Prefill::pinned_share() >= 0.9 ? 90 : 85);
    }();
    // The largest chunk --prefill auto may pick: the operator's ceiling (--prefill auto:N) and never past the
    // context, but a bare `auto` always reaches 8192.  32768 and 16384 stay opt-in (#282): a 32K prompt with
    // IQ2_XS (RTX 5090, 64K context) read at 5,624 tok/s in 8192-token chunks and 6,465 in one 32768 chunk (40K
    // -> 18K experts streamed; an NVFP4 pack at 262K: 3,535 -> 5,201).
    int64_t auto_ceiling = std::max<int64_t>(8192, std::min<int64_t>(o.prefill_auto_max, o.max_context));
    // 0.1.44: a layer split reads a prompt as a pipeline of chunks (the later card reads chunk c while the first reads c+1), so a
    // 32K prompt in two 16384 chunks fills and drains the pipe for most of its time.  8192 chunks, same tokens: 2x R9700
    // pp32k +14%, 4x +19%, pp64k +4% / +16%.  STRATA_SPLIT_CHUNK16K=1 keeps the gfx12 16384 ceiling on a split.
    if (multi_gpu && o.prefill_gfx12_16k) {
        static const char* keep16 = std::getenv("STRATA_SPLIT_CHUNK16K");   // (the NVIDIA rule shares this: a layer split reads 8192-token chunks)
        if (!(keep16 != nullptr && std::atoi(keep16) != 0)) {
            auto_ceiling = std::min<int64_t>(auto_ceiling, 8192);
            o.prefill_auto_max = std::min<int64_t>(o.prefill_auto_max, 8192);   // the 0.1.39 chunk list reads this one
            o.prefill_chunk = std::min<int64_t>(o.prefill_chunk, 8192);
        }
    }
    // #2090 (bdwilton): the gfx12 16384 ceiling lends the prompt path about twice the slots of 8192 (R9700, Swift 1.5
    // IQ3_XXS: 3,907 slots / 6.38 GiB against 2,068 / 3.37 GiB), and every lent slot's expert is read from the RAM side
    // during the read.  On a 30 GB PC with --resident-experts that was 3.4 GB available, 20 GB in swap, 1.5M major faults
    // and a killed engine on 38-47K prompts; 8192 ran them at 95 tok/s.  The ceiling is the engine's default, not the
    // user's pick, so when the RAM available now does not cover the extra loan plus 6 GiB (that PC thrashed with 3.4 GB left and
    // ran with ~6.4) the default stays at 8192.
    // STRATA_GFX12_CHUNK=1 keeps the default ceiling anyway.  The ceiling is 32768 now: the guard steps it down 32768 -> 16384 -> 8192 until the loan fits.
    for (int64_t cand = auto_ceiling; o.prefill_gfx12_16k && cand > 8192;) {
        const char* chunk_env_name = std::strcmp(o.prefill_raise_who, "NVIDIA") == 0 ? "STRATA_NV_CHUNK"
                                   : std::strcmp(o.prefill_raise_who, "gfx11") == 0  ? "STRATA_GFX11_CHUNK"
                                                                                     : "STRATA_GFX12_CHUNK";
        const char* force16 = std::getenv(chunk_env_name);
        const int64_t extra_slots = std::max<int64_t>(0, lend_slots(cand) - lend_slots(8192));
        const uint64_t extra_mib = strata::core::prefill_loan_ram_mib(
            ((uint64_t) extra_slots * strata::kernels::cpu::expert_layout().max_blob) >> 20, o.resident_cpu_experts);   // #6687: half without pinned experts
        const auto hm = strata::core::sample_host_memory();   // the cgroup / --memory-limit-mib cap counts too
        const uint64_t avail_mib = hm ? hm->available >> 20 : mem_sample().avail_mib;
        // --resident-experts pins its RAM copy after this point, and that copy also holds the lent slots' experts: what
        // has to fit is every expert the cache does not hold plus the 16384 loan (R9700 IQ3_XXS: 23.35 GiB at 16384)
        uint64_t pin_mib = 0;
        if (o.resident_cpu_experts) {
            const uint64_t total = strata::kernels::cpu::expert_layout().total;
            const uint64_t cached = (uint64_t) std::max<int64_t>(0, (int64_t) xcache.bytes());
            pin_mib = ((total > cached ? total - cached : 0) +
                       (uint64_t) std::max<int64_t>(0, lend_slots(8192)) * strata::kernels::cpu::expert_layout().max_blob) >> 20;
        }
        const uint64_t ram_reserve_mib = strata::core::prefill_ram_reserve_mib(
            std::getenv("STRATA_PREFILL_RAM_RESERVE_MIB"), o.resident_cpu_experts);
        if (avail_mib > 0 && avail_mib < pin_mib + extra_mib + ram_reserve_mib && !(force16 != nullptr && std::strcmp(force16, "1") == 0)) {
            const int64_t next = strata::core::gfx12_chunk_step_down(cand);
            auto_ceiling = std::min<int64_t>(auto_ceiling, next);
            o.prefill_auto_max = std::min<int64_t>(o.prefill_auto_max, next);
            o.prefill_chunk = std::min<int64_t>(o.prefill_chunk, next);
            std::fprintf(stderr, "strata generate: %s: prompt chunks stay at %lld: %lld would lend %lld more cache slots "
                                 "(%llu MiB more held in RAM during a prompt), and %llu MiB of RAM is available for %llu MiB "
                                 "of resident experts plus that and %llu MiB reserve (#2090/#6687; %s=1 or STRATA_PREFILL_RAM_RESERVE_MIB=N overrides)\n",
                         o.prefill_raise_who, (long long) next, (long long) cand, (long long) extra_slots, (unsigned long long) extra_mib,
                         (unsigned long long) avail_mib, (unsigned long long) pin_mib, (unsigned long long) ram_reserve_mib, chunk_env_name);
            cand = next;
            continue;
        }
        break;
    }
    if (o.prefill_auto_cap > 0) auto_ceiling = std::min<int64_t>(auto_ceiling, o.prefill_auto_cap);   // #1630
    // The auto scan used to walk a fixed list of sizes - 32768, 16384, 8192, 6144, ... - and take the first that
    // fit.  That list is coarse exactly where a rig needs it: this one affords ~8,700 tokens and was handed 8192,
    // and 8704 is not on it.  `bytes_needed` is a sum of (T x positive constant) terms plus a max of such sums,
    // so it rises monotonically with T, and so does every test the scan applies - which makes the largest size
    // that fits a bisection on the 256-token grid the prompt path already works on (`request_chunk` rounds up to
    // it).  log2(32768/256) = 7 probes, against the list's 10, at one `bytes_needed` per probe.
    auto biggest_chunk = [](int64_t ceiling, auto&& ok) -> int64_t {
        if (ceiling < 256) return 0;
        int64_t lo = 1, hi = ceiling / 256, best = 0;   // n = T / 256, and ok() is monotone in n
        while (lo <= hi) {
            const int64_t mid = lo + (hi - lo) / 2;
            if (ok(mid * 256)) { best = mid * 256; lo = mid + 1; } else hi = mid - 1;
        }
        return best;
    };
    auto plan_lend = [&](int64_t& chunk, int64_t tail = -1) -> int64_t {
        return strata::program::lend_plan::plan_lend(o, g, ss, xcache, srcp != nullptr, g_lend_keep,
                                                   kAutoLendPct, auto_ceiling, chunk, tail, lend_slots,
                                                   slots_from_bytes, bytes_from_slots);
    };
    // ---- #2824: THE PROMPT PLAN PRICES THE HOST.  The scans above ask whether a loan fits the GPU cache.  But a lent
    // slot's expert is not in VRAM for the length of the prompt: it comes from the RAM copy if the copy kept it, else from
    // the model file, and a chunk streams every expert the GPU does not hold once per chunk.  When that file set is bigger
    // than the RAM the OS keeps file pages in, it cycles through the page cache and each chunk reads most of it again
    // (2x RTX 3060, 32 GB, IQ2_XS, 29K prompt: 8192-token chunks read 28-45 GB, 4096 read ~1 GB).  So the auto pick is
    // refined by prefill_plan (include/strata/program/prefill_plan.hpp): the chunk x ring grid at or below the VRAM pick,
    // each priced with the expert bytes its loan displaces without a RAM backup, the RAM left for the page cache, the
    // measured PCIe rate and a drive-speed class, and the least predicted prompt time wins.  A set that fits the page cache
    // keeps today's pick untouched.  Advisory: --prefill N and STRATA_PREFILL_RING are the operator's, and
    // STRATA_PREFILL_HOST_PLAN=0 turns this off.  No weights or experts change; only the chunk shape (rounding).
    //   fits_vram(c)       whether every participant can lend chunk c at the ring currently set
    //   lend_of(c, bytes, slots)   the cache bytes and slots the loan of chunk c takes at the ring currently set
    //   ring_full(c)       the largest ring slot count on offer for chunk c
    //   restore()          puts the ring state back as the VRAM pick left it
    // Returns the chunk to use (== `chunk` when nothing changes); the ring state is set for it.
    auto host_plan_chunk = [&](int64_t chunk, uint64_t gpu_cache_bytes, int64_t cache_slots,
                               const std::function<bool(int64_t)>& fits_vram,
                               const std::function<void(int64_t, uint64_t&, int64_t&)>& lend_of,
                               const std::function<int64_t(int64_t)>& ring_full,
                               const std::function<void()>& restore, int64_t tokens_hint = 0) -> int64_t {
        return strata::program::host_plan::host_plan_chunk(
            o, g, srcp, src, chunk, gpu_cache_bytes, cache_slots,
            fits_vram, lend_of, ring_full, restore, tokens_hint);
    };
    // ---- THE ELASTIC K/V (--kv-grow; vmm.hpp).  Allocated for the whole --max-context up front, the K/V of a 262K
    // context (3.35 GiB with the drafter's at int8) takes VRAM the expert cache could hold more experts in.  Now the K/V pools hold physical memory only for the cells
    // the requests reach.  When a request needs more, slots just below the prompt path's loan give up their experts
    // (the CPU computes those from RAM, like any miss) and their whole chunks are mapped into the K/V; a later short
    // request hands them back and the slots are refilled with the profile's hottest experts.  Neither side's
    // addresses move, so every captured graph stays valid.  The context is never smaller: --max-context cells always
    // fit, the cache simply holds fewer experts while a long one is live.
    strata::program::kv_runtime::State kvg;
    std::function<void(uint64_t)> kvg_reclaim_vram;
    std::function<void(int64_t)> kvg_on_surplus_reclaim;
    strata::program::kv_runtime::Controller kvg_ctl{
        kvg, o, g, ss, xcache, src, srcp, host_res, d_res, profile,
        drive.d.usage, res_put, kvg_reclaim_vram, kvg_on_surplus_reclaim};
    auto kvg_start = [&](int64_t top) -> void { return kvg_ctl.kvg_start(top); };
    auto kvg_ensure_session = [&](const strata::core::SessionState* target_ss, int64_t cells,
                                  const std::function<void()>& quiesce) -> bool { return kvg_ctl.kvg_ensure_session(target_ss, cells, quiesce); };
    auto kvg_ensure = [&](int64_t cells, const std::function<void()>& quiesce) -> bool { return kvg_ctl.kvg_ensure(cells, quiesce); };
    auto kvg_reserve_spare = [&](int64_t need_chunks, const strata::core::SessionState* keep_ss,
                                 const std::function<void()>& quiesce) -> bool { return kvg_ctl.kvg_reserve_spare(need_chunks, keep_ss, quiesce); };
    auto kvg_ensure_session_gdn = [&](strata::core::SessionState& target_ss, void* stream,
                                      const std::function<void()>& quiesce) -> bool { return kvg_ctl.kvg_ensure_session_gdn(target_ss, stream, quiesce); };
    auto kvg_ensure_solo_gdn = [&](void* stream, const std::function<void()>& quiesce) -> bool { return kvg_ctl.kvg_ensure_solo_gdn(stream, quiesce); };
    auto kvg_return_spare_to_cache = [&](bool sync_refill, int64_t* out_slots_returned) -> bool { return kvg_ctl.kvg_return_spare_to_cache(sync_refill, out_slots_returned); };
    auto kvg_unmap_session_gdn = [&](strata::core::SessionState& target_ss, bool sync_refill = false) -> int64_t { return kvg_ctl.kvg_unmap_session_gdn(target_ss, sync_refill); };
    auto kvg_trim_session = [&](const strata::core::SessionState* target_ss, int64_t cells, int64_t hold, bool sync_refill = true) -> bool { return kvg_ctl.kvg_trim_session(target_ss, cells, hold, sync_refill); };
    auto kvg_trim = [&](int64_t cells, int64_t hold) -> bool { return kvg_ctl.kvg_trim(cells, hold); };
    // ---- the resident RAM mode (--resident-experts / --resident-cpu-experts): the experts the GPU cache does not
    // hold are copied from experts.bin into RAM once, so no decode or prompt step reads the file (the plain mmap
    // mode reads them through the OS file cache, which a small-RAM PC keeps giving back to the SSD).  Built here,
    // after the prompt path's lend plan is known: the slots it may lend (the cache's last ones) have their experts
    // streamed during a prompt and copied back after it, so those are kept in RAM too as far as RAM allows.  The
    // bytes are the file's bytes and the placement is the same, so the answers are the plain mmap mode's; the
    // share-of-pinned figure above (which sizes the prompt path) is left as the mmap mode's for the same reason.
    // --adapt-async (opt-in): where the asynchronous adaptive tier does not apply, the blocking tier runs, said once.
    // It exchanges experts between the GPU caches and the resident RAM copy only (the copy is checked once it is
    // built, below).  Beside the --batch slots it advances between their windows, never between a prompt's chunks;
    // not with --batch-groups (pipelined slot groups), a peer tier or the helper GPUs' tier, which pick their swaps
    // from the same table.  The pipelined decode loop (--pipeline-windows 2) has windows in flight at every tick:
    // there the steps that overwrite something a window may still read wait for those windows (see adapt_tick);
    // STRATA_PIPELINE_ADAPT_ASYNC=0 keeps the blocking tier beside it instead.
    if (o.adapt_async) {   // Windows with an AMD card: refused unless STRATA_WIN_HIP_RISKY=1 (a display-driver reset on an RX 7900 XTX); everywhere else unchanged
        const auto verdict = strata::core::win_hip_risky_decide(true, kWinHip, kHipBuild, std::getenv("STRATA_WIN_HIP_RISKY"));
        if (verdict == strata::core::WinHipRisky::Refuse) {
            std::fprintf(stderr, "%s\n", strata::core::win_hip_refused_line("--adapt-async 1").c_str());
            o.adapt_async = 0;
        } else if (verdict == strata::core::WinHipRisky::AllowWithWarning) {
            std::fprintf(stderr, "%s\n", strata::core::win_hip_warning_line("--adapt-async 1").c_str());
        }
    }
    auto adapt_async_off = [&](const char* why) {
        std::fprintf(stderr, "strata generate: --adapt-async 1 is off (%s): the blocking adaptive tier\n", why);
        o.adapt_async = 0;
    };
    // Where the asynchronous tier could run on its own (CUDA, one GPU, the expert arena, no batch slots), the engine measures
    // and chooses during the session: see include/strata/core/adapt_async_default.hpp.  --adapt-async 0 or
    // STRATA_ADAPT_ASYNC=0 keep the blocking tier; --adapt-async 1 keeps its old meaning.
    if (o.adapt_async_given < 0) {
        strata::core::AdaptAsyncAuto aa;
        aa.flag = o.adapt_async_given;
        aa.env = strata::core::adapt_async_env();
#if !defined(STRATA_USE_HIP)
        aa.cuda = true;
#endif
        aa.serve = o.serve;
        aa.adaptive = o.adapt_every > 0 && o.adapt_swaps > 0;
        aa.arena = srcp == &arena_src;
        aa.multi_gpu = multi_gpu;
        aa.pipeline_windows = o.pipeline_windows >= 2;
        aa.batch = o.batch > 0;
        aa.peer = peer.valid();
        aa.remote_opt = remote_opt != nullptr;
        aa.adapt_overlap = adapt_overlap();
        aa.fetch = adapt_fetch();   // #5814
        o.adapt_async_self = strata::core::adapt_async_self_decides(aa);
    }
    if (o.adapt_async) {
        static const bool pl_async = [] {
            const char* v = std::getenv("STRATA_PIPELINE_ADAPT_ASYNC");
            return v == nullptr || std::atoi(v) != 0;
        }();
        const char* why = !o.serve ? "it needs --serve"
                        : o.adapt_every <= 0 || o.adapt_swaps <= 0 ? "the adaptive tier is off"
                        : !o.resident_cpu_experts && srcp != &arena_src ? "it needs the resident RAM mode, --resident-experts, or the expert arena"
                        : multi_gpu && srcp == &arena_src ? "not with a layer split in the arena mode"
                        : o.pipeline_windows >= 2 && srcp == &arena_src ? "not with --pipeline-windows 2 in the arena mode"
                        : o.batch > 0 && o.batch_groups > 1 ? "not with --batch-groups (the pipelined slot groups)"
                        : peer.valid() ? "not with --peer-device"
                        : remote_opt ? "not with --remote-expert-opt"
                        : o.pipeline_windows >= 2 && !pl_async ? "not with --pipeline-windows 2 (STRATA_PIPELINE_ADAPT_ASYNC=0)"
                        : nullptr;
        if (why != nullptr) adapt_async_off(why);
    }
    // STRATA_PIPE_ADAPT_EVERY (batch_groups.hpp; the rounds run in the pipelined loop below): said once here, with the
    // other start-up lines, before READY
    if (o.serve && o.batch > 0 && o.batch_groups > 1 && multi_gpu) {
        const char* pae = std::getenv("STRATA_PIPE_ADAPT_EVERY");
        const int every = strata::program::batch_groups::pipe_adapt_every(pae);
        const char* off = o.adapt_every <= 0 || o.adapt_swaps <= 0 ? " - but the adaptive tier is off" : "";
        if (strata::program::batch_groups::pipe_adapt_auto(pae))
            std::fprintf(stderr, "strata batch: STRATA_PIPE_ADAPT_EVERY=auto: the pipelined groups run an adaptive-tier round "
                                 "every %d to %d group windows, more often while the rounds find experts to move (the "
                                 "pipeline empties for each)%s\n", strata::program::batch_groups::kPipeAdaptMin,
                         strata::program::batch_groups::kPipeAdaptMax, off);
        else if (every > 0)
            std::fprintf(stderr, "strata batch: STRATA_PIPE_ADAPT_EVERY=%d: the pipelined groups run an adaptive-tier round "
                                 "every %d group windows (the pipeline empties for it)%s\n", every, every, off);
    }
    // #340 / STRATA_SPLIT_RING: a layer split's streamed-ring override, decided from the stage caches' residency.  It
    // has to be in place BEFORE the split's lend regions are sized (Prefill::bytes_needed counts the ring): they were
    // sized with the default ring and the override applied afterwards, so a ring of 384 borrowed 5396 slots and the RAM
    // copy kept 4662 (the rest streamed from the GGUF mmap on every chunk).  Called once; later calls do nothing.
    bool split_ring_decided = false;
    auto decide_split_ring = [&]() {
        if (split_ring_decided || !o.serve || !multi_gpu || host_res.empty()) return;
        split_ring_decided = true;
        int64_t res_n = 0;
        for (const int32_t r : host_res) res_n += r >= 0;
        const double res_share = (double) res_n / (double) host_res.size();
        const int ring = strata::program::split_ring_slots(std::getenv("STRATA_SPLIT_RING"), res_share);
        if (ring > 0) {
            strata::prefill::Prefill::set_ring_override(ring);
            std::fprintf(stderr, "strata serve: layer split: %.0f%% of the experts resident, the prompt path's "
                                 "streamed ring %d slots\n", 100.0 * res_share, ring);
        }
    };
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
    // fit_out_rule.hpp: what the serve scan knows when it picks its chunk, in ONE place: the scan below and the RAM copy's lend
    // region, which is sized before it, count the same tail
    auto fit_case = [&](int64_t chunk, bool small_path) -> strata::prefill::fit_out::ScanCase {
        strata::prefill::fit_out::ScanCase sc;
        sc.auto_chunk = o.prefill_auto && strata::prefill::Prefill::ring_bytes_enabled();
        sc.one_gpu = stages.empty() && !multi_gpu && !peer.valid() && !o.prefill_head_alias && o.batch <= 1;
        sc.tail_loan = tail_loan_on;
        sc.equal_cut = equal_cut_one == strata::prefill::equal_cut::Cut::equal;
        sc.small_path = small_path;
        sc.fused_at_chunk = strata::prefill::Prefill::tail_matters(chunk, srcp != nullptr);
        return sc;
    };
    int64_t region_chunk = 0;   // the chunk the RAM copy's lend region was sized for (the warning below names it)
    int64_t region_today = 0, region_today_k = 0;   // today's chunk and its start-up loan, which the scan keeps when the RAM holds less
#endif
    // #6583: arm the serve CPU prefill share BEFORE sizing plan_lend / stage_lend_regions so bytes_needed() sees
    // the exact stream_all_min() tail that the serve scan will borrow after pin_cache_complement(). Otherwise a
    // 2-card split (STRATA_SPLIT_CPU_SHARE raising stream_all_min 1024 -> 3072) reserved ~315 fewer RAM-backed
    // lend slots than the serve scan later borrowed, forcing hundreds of unbuffered SSD reads on every chunk.
    // The post-complement host-memory gate (share_default_ok) still runs below and disarms the default share if
    // RAM is too tight.
    static const bool share_batch_env = [] {
        const char* v = std::getenv("STRATA_PREFILL_CPU_SHARE_BATCH");
        return v != nullptr && v[0] == '1';
    }();
    const bool serve_share_pool = (o.batch <= 0 || share_batch_env) && !o.no_pool;
    bool serve_share_has_work = strata::prefill::share_rules::default_share_has_work(
        (int64_t) xcache.slots(), (int64_t) (g.n_layers * g.n_expert));   // #1595
#if defined(STRATA_USE_HIP) || defined(STRATA_USE_SYCL) || defined(__HIPCC__)
    constexpr bool serve_share_cuda_build = false;
#else
    constexpr bool serve_share_cuda_build = true;
#endif
    const bool serve_share_layout = strata::prefill::share_rules::default_share_layout(
        (int) stages.size(), multi_gpu,
        strata::prefill::share_rules::split_share_env_of(std::getenv("STRATA_SPLIT_CPU_SHARE")),
        serve_share_cuda_build);
    if (o.serve) {
        if (stages.empty() && !multi_gpu && o.batch <= 0)   // STRATA_SWITCH_POINT: before any bytes_needed
            strata::prefill::Prefill::set_card_expert_share(
                (int64_t) xcache.slots(), (int64_t) (g.n_layers * g.n_expert),
                xcache.slots() > 0 ? (double) xcache.bytes() / (double) xcache.slots() / 1e6 : 0.0,
                o.pcie_probe_gbps, pool.workers());
        if (serve_share_pool && !stages.empty() && o.batch <= 0 && serve_share_has_work) {
            double floor_ms = 0.0;
            bool links_ok = o.pcie_probe_gbps > 0.0, all_cc120 = true;
            auto stage_floor = [&](const strata::core::ExpertCache& xc, int64_t lb, int64_t le, double link, int dev) {
                if (!(link > 0.0) || xc.slots() <= 0) { links_ok = false; return; }
                const int64_t miss = std::max<int64_t>(0, (le - lb) * g.n_expert - (int64_t) xc.slots());
                floor_ms += (double) miss * ((double) xc.bytes() / (double) xc.slots() / 1e6) / link;
                cudaDeviceProp dp;
                if (cudaGetDeviceProperties(&dp, dev) != cudaSuccess || dp.major != 12 || dp.minor != 0) all_cc120 = false;
            };
            stage_floor(xcache, 0, stages.front()->lb, o.pcie_probe_gbps, 0);
            for (auto& st : stages) stage_floor(st->cache, st->lb, st->le, st->link_gbps, st->dev);
            if (links_ok)
                strata::prefill::Prefill::arm_cpu_share_split(true, floor_ms, pool.workers(), all_cc120);
        }
        strata::prefill::Prefill::arm_cpu_share(serve_share_pool,
                                                serve_share_pool && serve_share_layout && serve_share_has_work);
    }
    if (o.resident_cpu_experts) {
        auto resident_stage = [&](size_t i) -> strata::program::startup::ResidentStage {
            auto& st = *stages[i];
            return {st.cache, st.ss, st.dev, st.lb, st.le};
        };
        strata::program::startup::ResidentExperts resident{
            .stage_count = stages.size(),
            .stage = resident_stage,
            .g_lend_keep = g_lend_keep,
            .g_uma_pinned_complement = g_uma_pinned_complement,
            .heap_compact_cfg = heap_compact_cfg,
            .o = o,
            .split_at = split_at,
            .multi_gpu = multi_gpu,
            .err = err,
            .g = g,
            .ss = ss,
            .profile = profile,
            .pf_borrow = pf_borrow,
            .profile_all = profile_all,
            .src = src,
            .srcp = srcp,
            .ram_fallback_resident = ram_fallback_resident,
            .xcache = xcache,
            .remote_experts = remote_experts,
            .d_res = d_res,
            .lend_slots = lend_slots,
            .kAutoLendPct = kAutoLendPct,
            .auto_ceiling = auto_ceiling,
            .plan_lend = plan_lend,
            .adapt_async_off = adapt_async_off,
            .decide_split_ring = decide_split_ring,
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
            .fit_case = fit_case,
            .region_chunk = region_chunk,
            .region_today = region_today,
            .region_today_k = region_today_k,
#endif
        };
        if (const int rc = resident.configure()) return rc;
    }
    // (the arena mode has no RAM copy to exchange with: its experts are always in RAM, the tier only copies them in)
    if (o.adapt_async && !src.complement_ready() && srcp != &arena_src) adapt_async_off("the resident RAM mode is not running");
    // pp-opt: with the file tier unbuffered, the mapped view of experts.bin is only a fallback from here on - and while
    // it exists NTFS serves the unbuffered reads one at a time (drop_mapping).  STRATA_KEEP_MAPPING=1 keeps it (A/B).
    if (srcp == &src && src.unbuffered() && !src.is_unmapped() && std::getenv("STRATA_KEEP_MAPPING") == nullptr) {
        std::string why;
        const bool dropped = src.drop_mapping(why);
        std::fprintf(stderr, "strata generate: the mapped view of the experts %s (%s)\n",
                     dropped ? "is closed" : "stays open", why.c_str());
        // --ple-io mmap / ram maps the PLE shard for the whole run; when that shard also holds experts, NTFS still runs
        // the unbuffered reads of that one file one at a time (the default --ple-io direct keeps no mapping)
        if (dropped && src.gguf_mode() && !o.ple_gguf.empty() && o.ple_io != "direct")
            std::fprintf(stderr, "strata generate: note: --ple-io %s keeps %s mapped; if that shard holds experts, their "
                                 "reads stay serialized (--ple-io direct, the default, keeps no mapping)\n",
                         o.ple_io.c_str(), o.ple_gguf.c_str());
    }
    // 0.1.42 (H11): the default CPU share is armed only when the host has the memory for it.  One line says why not;
    // an explicit STRATA_PREFILL_CPU_SHARE (other than 0) is armed anyway, with a warning when memory is short.
    auto share_default_ok = [&]() -> bool {
        strata::prefill::share_rules::ShareMemory sm;
        strata::core::detail::HostMemory hm;
        if (strata::core::detail::host_available_memory(hm)) {
            sm.avail_ram = hm.available;
            sm.avail_commit = hm.commit == ~uint64_t{0} ? strata::prefill::share_rules::kUnknown : hm.commit;
        }
        sm.buffer_bytes = (uint64_t) (1024 + 8 * g.n_expert) * (uint64_t) g.n_embd * 4 + (256ull << 20);
        if (srcp == &src) {
            const auto& lay = strata::kernels::cpu::expert_layout();
            for (int64_t l = 0; l < g.n_layers; ++l)
                for (int64_t e = 0; e < g.n_expert; ++e)
                    if (xcache.slot_of(l, e) < 0 && src.resident_blob(l, e) == nullptr && !src.transient(l, e))
                        sm.inplace_bytes += (uint64_t) lay.blob_bytes(l);
        }
        const auto v = strata::prefill::share_rules::default_share_memory_verdict(sm);
        if (v.arm) return true;
        const char* ev = std::getenv("STRATA_PREFILL_CPU_SHARE");
        if (ev == nullptr)
            std::fprintf(stderr, "strata: the CPU prefill share is not armed by default: %s. STRATA_PREFILL_CPU_SHARE=auto "
                                 "turns it on anyway\n", v.why.c_str());
        else if (std::strcmp(ev, "0") != 0)
            std::fprintf(stderr, "strata: WARNING STRATA_PREFILL_CPU_SHARE=%s is set and kept, but %s: the share can slow "
                                 "prompts or fail on a machine this short of memory (STRATA_PREFILL_CPU_SHARE=0 turns it off)\n",
                         ev, v.why.c_str());
        return false;
    };
    if (o.serve) {
        strata::program::serve_mode::ServeModeDeps serve_deps{
            .argc = argc,
            .argv = argv,
            .o = o,
            .bootstrap = bootstrap,
            .weights = weights,
            .batch_draft = batch_draft,
            .kvg = kvg,
            .kvg_ctl = kvg_ctl,
            .drive = drive,
            .heap_compact_cfg = heap_compact_cfg,
            .native_embed = native_embed,
            .pm_drafter_rows = pm_drafter_rows,
            .prefill_head_alias_bound = prefill_head_alias_bound,
            .prefill_head_alias_df2_bound = prefill_head_alias_df2_bound,
            .prefill_head_alias_at = prefill_head_alias_at,
            .prefill_head_alias_scratch = prefill_head_alias_scratch,
            .src = src,
            .arena_src = arena_src,
            .srcp = srcp,
            .pool = pool,
            .xcache = xcache,
            .auto_cache = auto_cache,
            .reserve_adapted = reserve_adapted,
            .nib_x = nib_x,
            .nib_st = nib_st,
            .remote_experts = remote_experts,
            .remote_opt = remote_opt,
            .peer = peer,
            .gpu_holds_all = gpu_holds_all,
            .io_pf_suspended = io_pf_suspended,
            .lookahead = lookahead,
            .routing = routing,
            .host_res = host_res,
            .d_res = d_res,
            .thits = thits,
            .graph_hits = graph_hits,
            .kAutoLendPct = kAutoLendPct,
            .auto_ceiling = auto_ceiling,
            .kvg_reclaim_vram = kvg_reclaim_vram,
            .kvg_on_surplus_reclaim = kvg_on_surplus_reclaim,
            .serve_share_pool = serve_share_pool,
            .serve_share_has_work = serve_share_has_work,
            .serve_share_layout = serve_share_layout,
            .g_nv8211_main = g_nv8211_main,
            .g_lend_keep = g_lend_keep,
            .g_prompt_stop_req = g_prompt_stop_req,
            .tail_loan_on = tail_loan_on,
            .dbg_tail_noreuse = dbg_tail_noreuse,
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
            .equal_cut_one = equal_cut_one,
#endif
            .pcie_balance = pcie_balance,
            .df2_vocab_path = df2_vocab_path,
            .gdn_snapshot_bytes = gdn_snapshot_bytes,
            .pm_slot_rows = pm_slot_rows,
            .pm_group_rows = pm_group_rows,
            .batch_mtp_wide = batch_mtp_wide,
            .batch_max_t = batch_max_t,
            .df2_offer_head = df2_offer_head,
            .helper_holds = helper_holds,
            .refresh_file_tier = refresh_file_tier,
            .res_put = res_put,
            .loan_chunk = loan_chunk,
            .planned_chunk = planned_chunk,
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
            .fit_case = fit_case,
#endif
            .plan_lend = plan_lend,
            .host_plan_chunk = host_plan_chunk,
            .decide_split_ring = decide_split_ring,
            .share_default_ok = share_default_ok,
        };
        return strata::program::serve_mode::run_serve_mode(serve_deps);
    }

    // The CLI tail borrows the driver's state for one call, after --serve has returned.
    using strata::program::standalone::CliGeneration;
    using strata::program::standalone::CliSwap;
    using strata::program::standalone::LookupSizes;
    auto add_stage_slots = [&](int64_t& count) {
        for (const auto& stp : stages) count += stp->cache.slots();
    };
    auto stage_cli_swaps = [&](std::vector<CliSwap>& swaps, cudaStream_t stream) {
        return resident_stage_swaps(src, host_res, g.n_expert, swaps,
                                     [&](int64_t) -> SwapHome { return {&xcache, stream, -1}; });
    };
    auto cli_lookups = [](const Options& opt) {
        const auto m = lookup_size_mask(opt);
        return LookupSizes{m.lo, m.hi};
    };
    auto ssd_ready = [] { return g_ssd_draft_src != nullptr && g_ssd_draft_src->tokens_indexed() >= 8; };
    auto ssd_propose = [](const int32_t* tokens, int nt, int cap, int min_match, int32_t* out, int* match) {
        return g_ssd_draft_src->propose(tokens, nt, cap, min_match, out, match);
    };
    return CliGeneration{
        .drive = {drive.d, drive.cpu_ms, drive.calls, drive.routing, &drive},
        .add_stage_slots = add_stage_slots,
        .stage_cli_swaps = stage_cli_swaps,
        .lookup_size_mask = cli_lookups,
        .ssd_ready = ssd_ready,
        .ssd_propose = ssd_propose,
        .df2_tap_dump = df2_tap_dump,
        .g_lend_keep = g_lend_keep,
        .pin_blobs_on = pin_blobs_on,
        .adapt_copy_h2d = adapt_copy_h2d,
        .pin_blobs = pin_blobs,
        .unpin_blobs = unpin_blobs,
        .refill_blocking = refill_blocking,
        .chain_tail = chain_tail,
        .extra_sources_reset = extra_sources_reset,
        .extra_sources_append = extra_sources_append,
        .kv_ptr_draft = kv_ptr_draft,
        .draft_marginal_opt = draft_marginal_opt,
        .df2_dyn_conf = df2_dyn_conf,
        .df2_dyn_min_conf = df2_dyn_min_conf,
        .df2_two_step = df2_two_step,
        .df2_step2_conf = df2_step2_conf,
        .df2_step2_min_len = df2_step2_min_len,
        .df2_priority_branch = df2_priority_branch,
        .df2_min_branch_reach = df2_min_branch_reach,
        .hybrid_suffix_tree = hybrid_suffix_tree,
        .hybrid_target_nodes = hybrid_target_nodes,
        .hybrid_chain_steps = hybrid_chain_steps,
        .hybrid_chain_min_reach = hybrid_chain_min_reach,
        .hybrid_min_node_reach = hybrid_min_node_reach,
        .hybrid_sfx_min_match = hybrid_sfx_min_match,
        .tree_adaptive_shape = tree_adaptive_shape,
        .tree_low_entropy = tree_low_entropy,
        .tree_high_entropy = tree_high_entropy,
        .prompt_lookup_max_len = prompt_lookup_max_len,
        .g_pl_cfg = g_pl_cfg,
        .augment_kv_ptr_copy = augment_kv_ptr_copy,
        .drive_pool_multi = drive_pool_multi,
        .drive_pool_multi_invariant = drive_pool_multi_invariant,
        .stall_report = stall_report,
        .uma_refuse_chunk_if_full = uma_refuse_chunk_if_full,
        .mem_mark = mem_mark,
        .adapt_fetch = adapt_fetch,
        .adapt_evict_sync = adapt_evict_sync,
        .res_check = res_check,
        .res_patch_pairs = res_patch_pairs,
        .res_pairs_alloc = res_pairs_alloc,
        .gated_proposal_usable = gated_proposal_usable,
        .prepare_gated_window = prepare_gated_window,
        .peer_autonomous_guard = peer_autonomous_guard,
        .g_deterministic = g_deterministic,
        .heap_compact_cfg = heap_compact_cfg,
        .o = o,
        .multi_gpu = multi_gpu,
        .err = err,
        .native_pack = native_pack,
        .pcie_balance = pcie_balance,
        .g = g,
        .arena = arena,
        .wt = wt,
        .ss = ss,
        .sbuf = sbuf,
        .main_cs = main_cs,
        .half_stride = half_stride,
        .half_dump = half_dump,
        .half_stage = half_stage,
        .db = db,
        .ple_table = ple_table,
        .d_parts = d_parts,
        .df2_solo = df2_solo,
        .df2_vocab_path = df2_vocab_path,
        .mtp = mtp,
#if defined(STRATA_HAVE_DFLASH2)
        .df2 = df2,
        .use_df2 = use_df2,
#else
        .use_df2 = use_df2,
#endif
        .n_vocab = n_vocab,
        .native_head = native_head,
        .logits = logits,
        .df2_offer_head = df2_offer_head,
        .d_logits = d_logits,
        .src = src,
        .srcp = srcp,
        .pool = pool,
        .xcache = xcache,
        .remote_experts = remote_experts,
        .peer = peer,
        .helper_holds = helper_holds,
        .routing = routing,
        .pool_fn = pool_fn,
        .hit_fn = hit_fn,
        .pool_user = pool_user,
        .gr = gr,
        .run_head = run_head,
        .d_emb = d_emb,
        .d_next = d_next,
        .token_stream = token_stream,
        .put_input = put_input,
        .sp = sp,
        .dump = dump,
        .hdr = hdr,
        .hdr_written = hdr_written,
        .dump_positions = dump_positions,
        .layer_dump = layer_dump,
        .layer_stage = layer_stage,
        .layer_floats = layer_floats,
        .cli_bpe_codec = cli_bpe_codec,
        .produced = produced,
        .total_ms = total_ms,
        .prefill_ms = prefill_ms,
        .t_start = t_start,
        .ttft_ms = ttft_ms,
        .n_prompt = n_prompt,
        .tok = tok,
        .loop_scratch = loop_scratch,
        .tgraph = tgraph,
        .host_res = host_res,
        .res_put = res_put,
        .d_res = d_res,
        .thits = thits,
        .ms_embed = ms_embed,
        .ms_head = ms_head,
        .ms_layers = ms_layers,
        .ms_ple = ms_ple,
        .ms_readback = ms_readback,
        .ms_sample = ms_sample,
        .phase_tokens = phase_tokens,
        .bytes_from_slots = bytes_from_slots,
        .lend_slots = lend_slots,
        .request_chunk = request_chunk,
        .loan_chunk = loan_chunk,
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
        .equal_cut_one = equal_cut_one,
        .equal_chunk = equal_chunk,
        .planned_chunk = planned_chunk,
#else
        .equal_chunk = equal_chunk,
        .planned_chunk = planned_chunk,
#endif
        .kAutoLendPct = kAutoLendPct,
        .plan_lend = plan_lend,
        .host_plan_chunk = host_plan_chunk,
        .kvg = kvg,
        .kvg_start = kvg_start,
        .kvg_ensure = kvg_ensure,
        .share_default_ok = share_default_ok,
    }.run();
}

#if defined(STRATA_USE_HIP) && defined(_WIN32)
// #3431: no stack, heap block or mapping the engine uses may lie under the GPU alias of a pinned expert-arena range (see
// claim_alias in src/core/pinned.cu: such a range and the ones after it are left unpinned, which is right but slower).  The
// aliases sit low in the address space (seen between 8 and 300 GiB), where Windows also places stacks and heaps, and in about one
// start in ten an alias covered the engine thread's stack.  So the free address space below 1 TiB is reserved here, for the life
// of the process (address space only, nothing committed), and the engine runs on a new thread: its stack, and everything the
// process allocates later, is placed above.  The aliases are not moved by it; one inside the reservation is clear.  What existed
// before main stays low: this first thread's stack (it only waits from here on, so an alias may cover it) and a few blocks of the
// process, which claim_alias still checks.  STRATA_STACK_ISOLATE=0 runs the engine on the first thread with nothing reserved.
namespace {
struct EngineArgs {
    int argc;
    char** argv;
    int rc;
};
DWORD WINAPI engine_thread(LPVOID p) {
    EngineArgs* a = static_cast<EngineArgs*>(p);
    a->rc = engine_main(a->argc, a->argv);
    return 0;
}
// every free piece below `limit` that a reservation can start in (64 KiB-aligned), reserved; the start of each piece
std::vector<uint64_t> reserve_low_address_space(uint64_t limit) {
    std::vector<uint64_t> held;
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    const uint64_t gran = si.dwAllocationGranularity;
    uint64_t at = (uint64_t) si.lpMinimumApplicationAddress;
    MEMORY_BASIC_INFORMATION mbi;
    while (at < limit && VirtualQuery((void*) at, &mbi, sizeof mbi) == sizeof mbi) {
        const uint64_t end = (uint64_t) mbi.BaseAddress + mbi.RegionSize;
        if (mbi.State == MEM_FREE) {
            const uint64_t b = (at + gran - 1) & ~(gran - 1), e = std::min(end, limit);
            if (b < e) {
                if (VirtualAlloc((void*) b, (SIZE_T) (e - b), MEM_RESERVE, PAGE_NOACCESS) != nullptr) held.push_back(b);
            }
        }
        if (end <= at) break;
        at = end;
    }
    return held;
}
}  // namespace

int main(int argc, char** argv) {
    const char* iso = std::getenv("STRATA_STACK_ISOLATE");
    if (iso == nullptr || iso[0] != '0') {
        ULONG_PTR lo = 0, hi = 0;
        GetCurrentThreadStackLimits(&lo, &hi);
        strata::core::set_idle_thread_stack(lo, hi);
        strata::core::set_held_address_space(reserve_low_address_space(1ull << 40));
        EngineArgs a{argc, argv, 1};
        HANDLE h = CreateThread(nullptr, 0, engine_thread, &a, 0, nullptr);   // 0: the exe's own stack size, as the first thread's
        if (h != nullptr) {
            WaitForSingleObject(h, INFINITE);
            CloseHandle(h);
            return a.rc;
        }
        strata::core::set_idle_thread_stack(0, 0);   // the engine runs on this thread after all
    }
    return engine_main(argc, argv);
}
#endif
