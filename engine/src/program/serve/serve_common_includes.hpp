#pragma once
// src/program/serve/serve_common_includes.hpp - Shared include preamble for serve_setup.cpp and serve_runtime.cpp (C17).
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
#include "../generate_cli.hpp"
#include "../generate_diag.hpp"
#include "../decode/cli_generation.hpp"
#include "../prefill/host_plan.hpp"
#include "../prefill/read_windows.hpp"
#include "../prefill/read_part.hpp"
#include "../startup/stage_plan.hpp"
#include "../startup/batch_draft.hpp"
#include "../decode/batch_slot.hpp"
#include "../decode/batch_timings.hpp"
#include "../spec/dflash2_inflight.hpp"
#include "../prefill/lend_plan.hpp"
#include "../runtime/kv_runtime.hpp"
#include "../startup/ple_setup.hpp"
#include "../startup/model_bootstrap.hpp"
#include "../startup/weight_stages.hpp"
#include "../startup/expert_storage.hpp"


#include "../decode/async_stdout.hpp"
#include "../decode/batch_step.hpp"
#include "../decode/piped_groups.hpp"
#include "../decode/pipeline_windows.hpp"
#include "../startup/resident_experts.hpp"
#include "../runtime/conversation_runtime.hpp"
#include "request_loop.hpp"

// STRATA_DF2_TAP_DUMP=FILE (research, off by default): every prompt tap batch the DFlash2 context takes is appended to FILE as
// int64 pos0, int64 rows, then rows x floats_per_row float32 (the tap rows [rows][taps][n_embd]), for the layer-major / chunk-major
// equivalence test (DF-08).  Nothing runs without the variable.
#include "../runtime/generate_helpers.hpp"
#include "adaptive_tier.hpp"
using namespace strata::program::helpers;

#include "serve_draft_helpers.hpp"
#include "serve_mode.hpp"

using namespace strata::program::helpers;
using namespace strata::program::serve_draft;
namespace nib = strata::core::nibble;
using strata::program::cli::Options;
using strata::program::cli::adapt_lag;
using strata::program::cli::nibble_refusal;
using strata::program::serve::PfPart;
using strata::program::startup::NibbleCache;
using strata::program::diag::exit_gpu_fatal;
using strata::program::diag::exit_if_gpu_fatal;
using ImgKey = strata::core::ConversationImageKey;
using ConvCheckpoint = strata::core::ConversationCheckpoint;
using ConvStateSizes = strata::core::ConversationStateSizes;
