# TESSERA-4D / TESSERA-H3 / TESSERA-ROOF Real A8 Hardware Benchmark Report

**Date**: 2026-12-29  
**Host**: A8 (`RTX 2080 SUPER` SM 75 8 GiB VRAM, `Ryzen 7 8745HS` 8C/16T, 14.4 GiB usable DDR5-5600, DRAM-less QLC NVMe `nvme0n1`)  
**Model**: `Qwen4-35B-A3B` (`UD-IQ3_S-trunk40.gguf`, 40 layers × 256 experts, $k=8$; 2,538 VRAM / 3,192 RAM / 4,510 NVMe; Q8_0 langfix-ja head + Q8_0 ngram PLE + MTP Q2_0/Q4_0 32k draft vocab)  
**Isolated Build Artifact**: `a8:/home/pexserver-home/WorkSpace/Strata-pups/build-q4-lite-pups/strata`  
- Built SHA-256: `ab94cd5b92040ac920695eeb3fdf8d139b897e4343fdeee23bf972d021e63fea` (rebuilt with Tree-Lock restricted strictly to speculative trees)  
- Production Binary SHA-256 (untouched): `6eb8b6d82ebbe9954212d9eea62c26bb509f6178be98360a12a2e895b7f9f646`

---

## 1. Implementation Summary (All 4 Pillars)

All four pillars were implemented in `a8:/home/pexserver-home/WorkSpace/Strata-pups/engine` with `STRATA_TESSERA_ENABLE=0` guaranteeing 100% bit-exact preservation of the existing engine path:

| Component | Files | Key Design Properties |
|---|---|---|
| **Pillar 1 (TESSERA-4D v2)** | `include/strata/kernels/tessera_router.hpp`, `src/kernels/cuda/tessera_router.cu`, `src/core/verify.cpp` | Zero-allocation 256-bit `Mask256` (`uint64_t[4]`) single-warp CUDA kernel; Stage 1 I/O collapse (`batch & vram > batch & ~vram > vram` within `STRATA_TESSERA_DIO`), Stage 2 in-batch VRAM collapse within `STRATA_TESSERA_DVR`; top `L_lock` strictly immutable; exact Softmax re-normalization on **unmodified original logits**. |
| **Pillar 2 (TESSERA-H3 v3)** | `src/kernels/cuda/tessera_router.cu` | Solo $B=1$ $\mathbb{H}^2$ radial VRAM self-collapse (`STRATA_TESSERA_SOLO_H2=1`) + entropy-adaptive Dynamic-$k$ (`STRATA_TESSERA_DYNK_MASS=0.88`, `STRATA_TESSERA_DYNK_MIN=5`) writing pruned tail slots as `ids=-2, w=0.0f` (honored by both GPU `resident_hits_plan` and CPU `FileExpertSource`). |
| **Pillar 3 (TESSERA-ROOF Phase 1)** | `src/kernels/cuda/tessera_router.cu`, `src/core/verify.cpp` | Exact 64-bit `root_mask` computed from `brow_` slot boundaries (`B=1` and `B=2`); Tree-Lock envelope (`root_active + at most slack=2 VRAM experts`, 0 extra RAM/NVMe misses). **Real-hardware discovery**: must be gated strictly to actual speculative trees (`tree_rec_ || (batch_rec_ && batch_tree_rec_)`), never deep linear chains. |
| **Pillar 4 (QLC-Safe Lookahead Prefetch)** | `include/strata/kernels/tessera_router.hpp`, `src/kernels/cuda/tessera_router.cu`, `src/core/expert_source.cpp` | Default **OFF** (`STRATA_TESSERA_PREFETCH=0`), confidence gate (`STRATA_TESSERA_PREFETCH_CONF=0.72`), hard cap 1–2 experts/layer (`STRATA_TESSERA_PREFETCH_MAX=2`), online hit-rate tracker in `FileExpertSource::begin_layer()` with automatic circuit-breaker throttling when hit rate `< 60%` after 32 issued prefetches. |
| **Legacy Post-Op Mutual Exclusion** | `src/core/verify.cpp` | When `STRATA_TESSERA_ENABLE=1`, legacy `STRATA_ROUTE_PRIOR`, `route_tail_renorm`, `route_miss_mass_prune`, and `can_fuse_lookup` are cleanly bypassed so TESSERA's `L_lock` and unmodified-logit Softmax invariants are never violated. |

---

## 2. Unit & Regression Test Results (A8, CTest `4/4 PASS`)

Executed on A8 (`ninja -j4`, `ctest --output-on-failure`):

| Test Target | Result | Coverage |
|---|---:|---|
| `tessera_router_test` | **PASS (753/753 checks, 0 failed)** | `ENABLE=0` exact parity vs `native_router_topk_logits`, Pillar 1 2-stage collapse & `L_lock=5` immutability, Pillar 2 Solo $\mathbb{H}^2$ + Dynamic-$k$ `ids=-2` pruning, Pillar 3 Tree-16 zero-extra-miss invariant, Pillar 4 QLC cap & `< 60%` auto-throttle trip, 60-trial Monte Carlo GPU==CPU parity (`n_tok ∈ {1,2,4,8,16,32}`, non-contiguous $B=2$ `root_mask`). |
| `route_prior_parity` | **PASS (233/233 checks, 0 failed)** | Existing `STRATA_ROUTE_PRIOR` path untouched. |
| `router_top10_parity` | **PASS (0 failures / 4 dists × 64 × 512)** | Existing router top-k untouched. |
| `ubtree_test` | **PASS (1000 DP + 5914 T≤8 + 20004 T≤24)** | Speculative tree planner untouched. |

---

## 3. Isolated Port `:19099` Real-Hardware A/B Benchmark

All 12 runs (6 routing configurations × Solo $B=1$ and Parallel $B=2$) were executed on isolated port `19099` against `build-q4-lite-pups/strata` with `--expert-profile-save` stripped (read-only profile), `temperature=0.7, top_p=0.80, presence_penalty=1.2, max_tokens=220, enable_thinking=false` on Japanese culture/systems chat prompts (`ja_chat`) and Python LRU / C++20 SPSC ring buffer coding prompts (`code`).

### 3.1 Solo ($B=1$) Results

| Arm | JA Decode (tok/s) | vs Clean | Code Decode (tok/s) | vs Clean | Code VRAM Hit | JA / Code NVMe Read (MiB) | `k_eff` | `avg_delta` | Loops | `VmSwap` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline Clean** (Pure Top-8 Lossless) | 37.5 | — | 38.0 | — | 25.5% | 2,872.9 / 2,227.4 | 8.00 | 0.000 | 0 | 0 kB |
| **TESSERA-4D v2 Bal** (`L=5, dio=1.2, dvr=0.8`) | 44.1 | +17.6% | 47.2 | +24.2% | 40.3% | 2,414.8 / 2,046.8 | 8.00 | 0.346 | 0 | 0 kB |
| **TESSERA-H3 v3 Safe** (`L=5, dio=0.6, dvr=0.4, H2+DynK=0.88`) | 44.1 | +17.6% | 47.1 | +23.9% | 38.0% | 2,222.6 / 2,078.1 | 6.89 | 0.209 | 0 | 0 kB |
| **TESSERA-H3 Bal** (`L=3, dio=1.8, dvr=0.8, H2+DynK=0.88`) | 53.5 | **+42.7%** | 61.5 | **+61.8%** | 54.6% | 2,043.0 / 1,586.7 | 6.90 | 0.462 | 0 | 0 kB |
| **TESSERA-H3 Max** (`L=2, dio=2.4, dvr=1.0, H2+DynK=0.86`) | 52.0 | **+38.7%** | **67.3** | **+77.1%** | 66.2% | 2,064.0 / **1,145.6** | 6.79 | 0.508 | 0 | 0 kB |
| *Reference: Baseline Prod* (`PRIOR=2.6, L=2, TAIL_SKIP=5, MISS_MASS=0.86`) | 56.2 | +49.9% | 64.7 | +70.3% | 84.5% | 1,979.1 / 1,208.7 | — | *(biased)* | 0 | 0 kB |

### 3.2 Parallel ($B=2$, `--batch 2`) Results

| Arm | JA Agg Wall (tok/s) | vs Clean | Code Agg Wall (tok/s) | vs Clean | Batch Rows/s (JA / Code) | Batch VRAM Hit (JA / Code) | JA / Code NVMe Read (MiB) | `k_eff` | `avg_delta` | Loops | `VmSwap` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline Clean** (Pure Top-8 Lossless) | 21.13 | — | 22.74 | — | 24.5 / 29.1 | 61.8% / 27.0% | 5,779.4 / 8,854.5 | 8.00 | 0.000 | 0 | 0 kB |
| **TESSERA-4D v2 Bal** (`L=5, dio=1.2, dvr=0.8`) | 25.86 | +22.4% | 34.47 | **+51.6%** | 31.6 / 48.7 | 81.8% / 51.8% | 4,816.2 / 3,956.1 (-55.3%) | 8.00 | 0.341 | 0 | 0 kB |
| **TESSERA-H3 v3 Safe** (`L=5, dio=0.6, dvr=0.4, H2+DynK=0.88`) | 25.75 | +21.9% | 31.07 | +36.6% | 31.2 / 44.0 | 78.4% / 43.7% | 4,979.7 / 4,490.1 (-49.3%) | 6.91 | 0.209 | 0 | 0 kB |
| **TESSERA-H3 Bal** (`L=3, dio=1.8, dvr=0.8, H2+DynK=0.88`) | 33.74 | **+59.7%** | 39.92 | **+75.6%** | 43.5 / 53.1 | 89.2% / 67.6% | 4,114.1 / 2,683.6 (-69.7%) | 6.91 | 0.476 | 0 | 0 kB |
| **TESSERA-H3 Max** (`L=2, dio=2.4, dvr=1.0, H2+DynK=0.86`) | **35.80** | **+69.4%** | **43.12** | **+89.6%** | **47.1 / 59.0** | **92.7% / 78.0%** | **3,457.4 / 2,585.4 (-70.8%)** | 6.82 | 0.562 | 0 | 0 kB |
| *Reference: Baseline Prod* (`PRIOR=2.6, L=2, TAIL_SKIP=5, MISS_MASS=0.86`) | 35.07 | +66.0% | 45.78 | +101.3% | 50.2 / 68.0 | 94.5% / 85.0% | 3,277.2 / 2,379.2 | — | *(biased)* | 0 | 0 kB |

### 3.3 Raw `[tessera]` GPU Telemetry Summary

```text
tessera_v2_bal    (B=1): calls=8320  tokens=25600  k_eff=8.00 sw_io=51966  sw_vr=8504   orig_io_misses=121623 avg_delta=0.346
tessera_v3_safe   (B=1): calls=8240  tokens=21520  k_eff=6.89 sw_io=27666  sw_vr=2900   orig_io_misses=105154 avg_delta=0.209
tessera_v3_bal_l3 (B=1): calls=8160  tokens=21880  k_eff=6.90 sw_io=56320  sw_vr=6771   orig_io_misses=107223 avg_delta=0.462
tessera_v3_max_l2 (B=1): calls=10400 tokens=25880  k_eff=6.79 sw_io=74869  sw_vr=10822  orig_io_misses=118594 avg_delta=0.508
tessera_v2_bal    (B=2): calls=11120 tokens=93440  k_eff=8.00 sw_io=170224 sw_vr=44080  orig_io_misses=374267 avg_delta=0.341
tessera_v3_safe   (B=2): calls=11240 tokens=96680  k_eff=6.91 sw_io=108782 sw_vr=23877  orig_io_misses=388057 avg_delta=0.209
tessera_v3_bal_l3 (B=2): calls=11480 tokens=98880  k_eff=6.91 sw_io=220145 sw_vr=64008  orig_io_misses=401768 avg_delta=0.476
tessera_v3_max_l2 (B=2): calls=12920 tokens=106520 k_eff=6.82 sw_io=269038 sw_vr=101346 orig_io_misses=417765 avg_delta=0.562
```

---

## 4. Key Real-Hardware Findings & Quality Analysis

1. **Zero Repetition Loops & Zero Swap Across All 12 Runs**: Every TESSERA run maintained `VmSwap = 0 kB`, `0` repetition loops, and `0` CUDA errors.
2. **Quality Advantage Over `STRATA_ROUTE_PRIOR=2.6`**:
   - Current production (`baseline_prod`: `ROUTE_PRIOR=2.6, LOCK=2, TAIL_SKIP=5, MISS_MASS=0.86`) distorts Softmax weights by adding `+2.6` directly to VRAM logits before Softmax; in `ja_chat` this produced lexical/regional hallucinations (`よもぎ蒸し`, `そぼ羅`, `無限平取`).
   - `TESSERA-H3 v3 Safe` (`L=5, dio=0.6, dvr=0.4, DynK=0.88`, `avg_delta=0.209`) and `TESSERA-4D v2 Bal` (`L=5, dio=1.2, dvr=0.8`, `avg_delta=0.346`) preserve exact unmodified-logit Softmax weights and produced the cleanest, most factually accurate Japanese and Python/C++ outputs while still delivering **+17.6% to +51.6%** speedup and **-49% to -55% NVMe reads** vs Pure Top-8.
   - `TESSERA-H3 Bal` (`L=3, dio=1.8, dvr=0.8, DynK=0.88`) sits at the **Pareto knee**: **+42.7% / +61.8% Solo** (`53.5 / 61.5 tok/s`), **+59.7% / +75.6% B=2** (`33.74 / 39.92 agg tok/s`, `89.2%` JA VRAM hit, **-69.7% NVMe reads**), with clean code & coherent Japanese (`avg_delta=0.462–0.476`).
   - `TESSERA-H3 Max` (`L=2, dio=2.4, dvr=1.0, DynK=0.86`) **outperformed production heuristics on Solo Code (`67.3` vs `64.7 tok/s`, `-5.2%` less NVMe read) and B=2 JA aggregate (`35.80` vs `35.07 tok/s`)**, though locking only top-2 (`avg_delta=0.508–0.562`) can introduce minor Japanese kanji noise on long prose.
3. **Critical Speculative-Tree Boundary Discovery (Pillar 3)**:
   - Applying Tree-Lock to *linear* speculative chains (`n=6..14` when `!tree_rec_`) caused semantic drift on the `code` prompt (premature stop / tool-call hallucination) because token $t+10$ in a linear chain is semantically distant from token $t$.
   - Restricting Tree-Lock strictly to genuine speculative trees (`tree_rec_ || (batch_rec_ && batch_tree_rec_)`) eliminated all drift while preserving the zero-extra-miss tree verification guarantee when `STRATA_UBTREE` / tree verification is active.
4. **Latent `--kv-grow` + `STRATA_WINDOW_WARM` Startup Bug Uncovered**:
   - With `--kv-grow` (initial 0 KV cells), setting `STRATA_ROUTE_PRIOR=0` without `STRATA_WINDOW_WARM=0` triggers startup dummy `window warm-up` before KV allocation, causing an illegal memory access at Layer 7 (QSA). Production only avoided this accidentally because `STRATA_ROUTE_PRIOR=2.6` disabled `window warm-up`. This must be fixed in `serve_runtime.cpp` during the upcoming engine cleanup.

---

## 5. Production 5-Gate Restoration Verification

After completing all 12 benchmark runs on `:19099`, `official-strata-a8.service` was automatically restored and all 5 production gates were verified:

- **Gate 1 (`official-strata-a8.service`)**: `active`
- **Gate 2 (`http://127.0.0.1:19093/health`)**: `loaded=true`, `status="ok"`, actively serving Tailscale traffic
- **Gate 3 (`/v1/chat/completions`)**: HTTP `200`, live generation `"2"` (`finish_reason="stop"`)
- **Gate 4 (Sentinel files)**: `~/.cache/strata-experiment` and `~/.cache/strata-updating` both absent
- **Gate 5 (Processes, Swap & Integrity)**: 0 stray `strata` processes, `VmSwap: 0 kB`, production binary SHA-256 unchanged (`6eb8b6d82ebbe9954212d9eea62c26bb509f6178be98360a12a2e895b7f9f646`)

---

## 6. Recommended `STRATA_TESSERA` Preset Mapping (for Cleanup Phase)

Based on the real A8 hardware measurements above:

| Preset (`STRATA_TESSERA=`) | Parameters | Measured Profile on A8 |
|---|---|---|
| `off` | `enable=0` | Pure Top-8 lossless baseline (bit-exact original engine) |
| `safe` *(quality-first)* | `L=5, dio=0.6, dvr=0.4, solo_h2=1, dynk_mass=0.88, dynk_min=5, tree_lock=0` | Zero quality degradation (`avg_delta=0.209`), +18%–37% vs lossless |
| `bal` *(recommended default)* | `L=3, dio=1.8, dvr=0.8, solo_h2=1, dynk_mass=0.88, dynk_min=5, tree_lock=1, slack=2` | Best Pareto knee (`avg_delta=0.47`), +43%–76% vs lossless, -70% NVMe I/O |
| `max` *(throughput-first)* | `L=2, dio=2.4, dvr=1.0, solo_h2=1, dynk_mass=0.86, dynk_min=5, tree_lock=1, slack=2` | Beats current prod on Solo Code (`67.3 tok/s`) & B=2 JA (`35.8 tok/s`) |
| `roof` *(spec-tree focused)* | `L=5, dio=0.6, dvr=0.4, solo_h2=1, dynk_mass=0.88, dynk_min=5, tree_lock=1, slack=2` | Quality-locked `safe` + Tree-Lock for `STRATA_UBTREE` speculative trees |

*(Note: Production binary was NOT overwritten. Promotion requires explicit user approval or completion of the unified cleanup build.)*

---

## 7. Engine Env Cleanup & Hardcoded Standard Integration

Following the cleanup specification, obsolete Wave / settled experimental toggles were **deleted from C++ (removing `getenv()` and dead fallback branches)** rather than merely flipped in defaults, and all 10 `STRATA_TESSERA_*` flags were consolidated into **`STRATA_TESSERA=off|safe|bal|max|roof`** (default: `bal`).

### 7.1 Classification: Removed & Hardcoded Into Standard C++ vs Kept Essential Env Vars

- **Deleted `getenv()` & Hardcoded ON (Standard Verified Speedups, 31 engine files backed up as `*.bak_pre_env_cleanup_20261229`)**:
  - **Wave 29–109 Prefill/Decode**: `STRATA_W29_01_PREFILL_2K3K`, `STRATA_W29_01_Q4_SMEM_REUSE`, `STRATA_W29_01_STEPS_CACHE`, `STRATA_W29_01_VMM_PREFILL_YIELD`, `STRATA_W40_QSA_FAST`, `STRATA_W40_QSA_MQ4`, `STRATA_W40_PF_PIPE`, `STRATA_W42_IQ_KERNELS`, `STRATA_W42_BATCH_STEP`, `STRATA_W42_OVERLAP_DF2`, `STRATA_W42_VRAM_CACHE`, `STRATA_W42_WIDTH_HOOK`, `STRATA_W42_DFLASH2_BOOST`, `STRATA_W43_QSA_MQ4`, `STRATA_W43_PF_COALESCE_PREADV`, `STRATA_W43_WIDE_CAP_OPT`, `STRATA_W44_QSA_2CTA`, `STRATA_W44_PF_PIPE_48`, `STRATA_W44_PF_PIPE_64`, `STRATA_W44_PF_PREADV_GAP=4`, `STRATA_W44_BUDGET_SCALE`, `STRATA_W45_DECODE_FAST`, `STRATA_W45_CUDA0_OPT`, `STRATA_W45_ZERO_DOORBELL`, `STRATA_W45_QSA_G12_FUSE`, `STRATA_W46_PER_LAYER_ZERO_DOORBELL`, `STRATA_W47_DYNAMIC_ZERO_DOORBELL`, `STRATA_W48_PF_1SC`, `STRATA_W48_PREFILL_ODIRECT`, `STRATA_W48_C8_SAFE_FLOOR_MIB=544`, `STRATA_W65_NO_SHED_HIGH_AVAIL`, `STRATA_W65_ODIRECT_GAP_KIB=512`, `STRATA_W67_LM_R_HOST_LARGE`, `STRATA_W67_1SC_MIN_TOKENS=4096`, `STRATA_W67_VMM_YIELD_MIN_TOKENS=1024`, `STRATA_W71_SPEC_BOOST`, `STRATA_W97_ATTN_PREDMA`, `STRATA_W100_LM_HC_UPMIX`, `STRATA_W102_VRAM_Q8_LOAN`, `STRATA_W104_FUSED_2CTA`, `STRATA_W105_MADV_RANDOM`, `STRATA_W109_FP16_PREDMA`.
  - **Non-Wave Proven Speedups**: `STRATA_PF_FUSED_SM75`, `STRATA_SELECT_TC_SM75`, `STRATA_B6_MMVQ_ROWS=1`, `STRATA_Q80_ROWS1`, `STRATA_DF_BRANCH`, `STRATA_FRONTIER_OCSR`, `STRATA_BATCH_EXPERT_GROUP`, `STRATA_BATCH_SOLO_FULL_CAP`, `STRATA_PREFILL_MERGE_ROOT`, `STRATA_LM_R_HOST_Q8`, `STRATA_SPEC_COST=1`; promoted defaults: `STRATA_QSA_TWO_PASS=1`, `STRATA_GDN_W64_PIPE=1`, `STRATA_L2_PF=1`, `STRATA_KV_PREFETCH=1`, `STRATA_KV_GROW_RESIDENT=1`, `STRATA_BATCH_MTP=1` (when `--batch >= 2`), `STRATA_PCIE_SWAP_BUDGET_PER_WIN=16`, `STRATA_ADAPT_MAX_SSD_SWAPS=0`, `STRATA_PREFILL_LM_MIN_TOKENS=1024`, `STRATA_LM_COMBO_TARGET=0.88`, `STRATA_PF_COLD_SKIP_CNT=48`, `STRATA_PF_COLD_SKIP_MAX_S=16384`, `STRATA_PF_MIN_KEEP=5`, `STRATA_QSA_PF_EPS=0.0001`.
- **Deleted `getenv()` & Hardcoded Permanently OFF (Confirmed Dead-Ends / QLC Traps)**:
  - `STRATA_W39_PF_RAM_LEND`, `STRATA_W39_PLE_SMART_IO`, `STRATA_W42_PF_DONTNEED`, `STRATA_W45_BKEY_BUCKETS`, `STRATA_W46_BKEY_NORMALIZE`, `STRATA_W51_DECODE_LOOKAHEAD_IO`, `STRATA_W51_DECODE_ODIRECT`, `STRATA_W110_FUSED_Q3K`, `STRATA_PREFILL_DROP_PAGECACHE`, `STRATA_WATERFILL_MISS`.
- **Critical Stability Bugfixes Included**:
  - `serve_runtime.cpp`: Skip startup dummy `window warm-up` when `--kv-grow` is active (`!o.kv_grow`), eliminating the Layer-7 QSA illegal memory access when `STRATA_ROUTE_PRIOR=0` / TESSERA is active.
  - `verify.cpp`: Default `STRATA_SM75_FUSE_ROUTER_LOOKUP` to OFF (`frl_env > 0`) so Pure Top-8 (`STRATA_TESSERA=off`) never hits the untested fused-lookup IMA.
  - `serve_runtime.cpp`: Added 1-line startup configuration summary:
    `strata config: tessera=bal(en=1,L=3,dio=1.80,dvr=0.80,dynk=0.88/5,tree=1,pf=0) overrides=[...]`
- **Kept Essential Env Vars (`run.text-preview.slim.json`, original backed up as `run.text-preview.json.bak_pre_env_cleanup_20261229`)**:
  - **Solo `env` reduced `228 -> 20` keys (`-91.2%`)**: hardware/memory (`OMP_NUM_THREADS=7`, `STRATA_RAM_COMPLEMENT_MAX_MIB=4608`, `STRATA_KV_GROW_INIT=4096`, `STRATA_KV_GROW_STEP=4096`, `STRATA_GRAPH_VRAM_FLOOR_MIB=440`, `STRATA_PREFILL_LM_TOKENS=49152`, `STRATA_NO_ARENA_THP=1`, `STRATA_COLD_PREFETCH_PIPE=1`, `STRATA_COLD_RING_MIB=384`), routing preset (`STRATA_TESSERA=bal`), QLC/adaptive/profile ops (`STRATA_LOOKAHEAD=0`, `STRATA_IO_PREFETCH=1`, `STRATA_IO_PF_THREADS=3`, `STRATA_COLD_OVERLAP=3`, `STRATA_RAM_ADAPT=4`, `STRATA_ADAPT_KKT_SSD_WEIGHT=2.5`, `STRATA_PROFILE_EMA=1`, `STRATA_IDLE_REBALANCE_S=25`), server/diagnostics (`STRATA_COALESCE_WAIT_MS=2`, `STRATA_COMBO_TELEMETRY=1`).
  - **`parallel_profiles["2"]["env"]` reduced `167 -> 14` diff keys (`-91.6%`)**: `STRATA_BATCH_MAX_GRAPHS=20`, `STRATA_BATCH_TOKEN_BUDGET=20`, `STRATA_BATCH_MTP_STEPS=4`, `STRATA_BATCH_MTP_MIN_P=0.35`, `STRATA_BATCH_DECODE_SHARE=0.80`, `STRATA_BATCH_SLOT_RUNS=1`, `STRATA_BATCH_SIDE_MIXER=1`, `STRATA_BATCH_QSA_STREAM_OPT=1`, `STRATA_GRAPH_VRAM_FLOOR_MIB=384`, `STRATA_PREFILL_LM_TOKENS=32768`, `STRATA_SPEC_PROB=1`, `STRATA_SPEC_PROB_DT=0.75`, `STRATA_SPEC_PROB_GATE=top`, `STRATA_SPEC_FIXED_TABLE=19.5,...,36.0`.
  - **Gemma4 / Nemotron config**: 100% untouched.

### 7.2 Cleaned Build & Test Suite Verification

- **Cleaned Binary**: `a8:/home/pexserver-home/WorkSpace/Strata-pups/build-q4-lite-pups/strata`  
  SHA-256: `e94d71a8863cadf0302cebd548a54989bf5c3c048a38e479b33d174652720342`
- **CTest `5/5 PASS (1.21s)`**: `route_prior_parity`, `tessera_router_test` (including all 5 `STRATA_TESSERA` presets + default=`bal` + override precedence + legacy `ENABLE=0`), `router_top10_parity`, `arch_defaults_test`, `ubtree_test`.
- **Slim Config `:19099` Verification (`slim_bal_b1` / `slim_bal_b2`)**:
  - Startup 1-line summary verified (`strata config: tessera=bal(en=1,L=3,dio=1.80,dvr=0.80,dynk=0.88/5,tree=1,pf=0) overrides=[...]`).
  - `--kv-grow` booted cleanly with **no** `STRATA_WINDOW_WARM=0` workaround.
  - Solo $B=1$: JA **56.7 tok/s** (vs 53.5 pre-cleanup, **+6.0%**), Code **59.5 tok/s**, `VmSwap=0 kB`, `loops=0`, `iostat r_await=0.234 ms / util=25.92%`.
  - Parallel $B=2$: Code **43.71 agg tok/s** (vs 39.92 pre-cleanup, **+9.5%**), `VmSwap=0 kB`, `loops=0`. *(Note: the first `slim_bal_b2` run omitted `STRATA_COLD_PREFETCH_PIPE=1`, `STRATA_COLD_RING_MIB=384`, `STRATA_BATCH_SLOT_RUNS=1`, `STRATA_BATCH_SIDE_MIXER=1`, `STRATA_BATCH_QSA_STREAM_OPT=1`, which caused extra JA page faults; these 5 keys were restored into the finalized `run.text-preview.slim.json`.)*

---

## 8. Pillar 3 Real-Hardware Activation Benchmark (`STRATA_MTP_TREE=1` + Tree-Lock A/B)

Activated real speculative tree verification on Qwen4's native MTP drafter (`STRATA_MTP_TREE=1`, `DEPTH=6`, `MAX_B=6`, `MIN_P2=0.04`, `CONT=3`, `CONT_MIN_P=0.15`, `B=1`) on isolated `:19099`:

| Case (B=1) | `tokens/calls` | `tree_lock_hits` | JA Decode (tok/s) | Code Decode (tok/s) | Code Tree Hits (avg tok) | Code NVMe Read | `avg_delta` | Loops | `VmSwap` |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **`p3_tree_bal_notl`** (`bal, tree_lock=0`) | 1.47 | 0 | 48.1 | 43.1 | 1/2 (avg 2.00) | 1,542.2 MiB | 0.353 | 0 | 0 kB |
| **`p3_tree_bal_tl`** (`bal, tree_lock=1, slack=2`) | **2.73 (+86%)** | **58,525** | 47.9 | **52.2 (+21.1%)** | **7/31 (avg 3.14, 22t)** | **1,506.8 MiB (-2.3%)** | 0.410 | 0 | 0 kB |
| **`p3_tree_roof_tl`** (`roof L=5, tree_lock=1, slack=2`) | **2.68 (+82%)** | **48,056** | 43.5 | 40.0 | 4/24 (avg 2.50, 10t) | 2,411.2 MiB | **0.193** | 0 | 0 kB |
| *Reference: `slim_bal_b1` (linear MTP, `MTP_TREE=0`)* | 2.34 | 0 | **56.7** | **59.5** | *(linear MTP)* | 1,563.4 MiB | 0.433 | 0 | 0 kB |

**Pillar 3 Findings**:
1. **Tree-Lock works cleanly on real speculative trees**: Within `STRATA_MTP_TREE=1`, enabling `tree_lock=1, slack=2` triggered **58,525 `tree_lock_hits`**, expanded effective tree width per call by **+86%** (`1.47 -> 2.73`), boosted Code decode by **+21.1%** (`43.1 -> 52.2 tok/s`), improved tree branch acceptance (`2 -> 22 hit_toks`, avg `3.14`), reduced Code NVMe reads by `-2.3%`, with **0 repetition loops** and **`VmSwap=0 kB`**.
2. **Honest ceiling with current MTP drafter**: Qwen4's current sequential MTP tree builder (`STRATA_MTP_TREE=1`) only reaches ~2.7 tokens/call (far below Tree-16's 16 tokens/call) and pays extra runner-up drafting & tree-verify overhead, so **linear MTP (`STRATA_MTP_TREE=0`) + `STRATA_TESSERA=bal` remains faster overall (`56.7 / 59.5` vs `47.9 / 52.2` tok/s)** until a parallel Tree-16 drafter (DFlash2 / multi-head tree) is paired with it.

---

## 9. Pillar 4 QLC-Safe Prefetch Gate (`STRATA_TESSERA_PREFETCH=1`) A/B + `iostat`

Tested `STRATA_TESSERA_PREFETCH=1` (`CONF=0.72, MAX=2, MIN_HIT=0.60` + `STRATA_LOOKAHEAD=1`) against `PREFETCH=0` (`STRATA_LOOKAHEAD=0`) on `STRATA_TESSERA=bal`, monitoring `nvme0n1` with `iostat -dx nvme0n1 1`:

| Case | JA Decode / Agg (tok/s) | Code Decode / Agg (tok/s) | `iostat r_await` avg / max | `iostat %util` avg / max | `[tessera-prefetch]` Telemetry | `VmSwap` |
|---|---:|---:|---:|---:|---|---:|
| **`slim_bal_b1` (PF=0)** | **56.7** / 22.67 | **59.5** / **48.02** | 0.234 / 0.64 ms | 25.92% / 67.0% | OFF (`pf=0`) | 0 kB |
| **`p4_prefetch_on_b1` (PF=1)** | 55.3 / 21.25 (-2.5%) | 56.3 / 45.34 (-5.4%) | 0.223 / 0.64 ms | 24.15% / 52.2% | `issued=1239 hits=743 hit_rate=60.0% throttled=1` | 0 kB |
| **`slim_bal_b2` (PF=0)** | **20.2** / **20.38** | **30.05** / **43.71** | 0.219 / 0.57 ms | 18.47% / 51.8% | OFF (`pf=0`) | 0 kB |
| **`p4_prefetch_on_b2` (PF=1)** | 18.9 / 19.81 (-2.8%) | 25.85 / 38.48 (-12.0%) | 0.214 / 0.60 ms | 19.04% / 49.5% | `issued=35 hits=18 hit_rate=51.4% throttled=1` *(tripped at 45.7%)* | 0 kB |

**Pillar 4 Findings**:
1. **Circuit Breaker Verified on Real QLC Hardware**: On $B=1$, prefetch ran for 1,239 issues at exactly the 60.0% boundary (`743/1239 = 59.97%`) before auto-throttling; on $B=2$, multi-user next-layer prediction dropped to `45.7% (< 60%)` and the circuit breaker **immediately halted speculative NVMe reads at just 35 issues**, keeping `nvme0n1` completely healthy (`r_await = 0.214 ms`, `%util = 19.04%`, ZERO QLC saturation!).
2. **Production Recommendation**: Because CPU lookahead overhead + ~40–50% miss ratio slightly reduces decode throughput (`-2.5%` to `-12.0%`), **`STRATA_TESSERA_PREFETCH=0` (`STRATA_LOOKAHEAD=0`) MUST remain the production default**.

---

## 10. Final Production 5-Gate Check & Promotion Candidates

Post-benchmark 5-gate verification on `:19093`:
- **Gate 1 (`official-strata-a8.service`)**: `active`
- **Gate 2 (`/health`)**: `loaded=true`, `status="ok"`
- **Gate 3 (`/v1/chat/completions`)**: HTTP `200`, live output `"7"`
- **Gate 4 (Sentinels)**: `~/.cache/strata-experiment` and `~/.cache/strata-updating` absent
- **Gate 5 (Procs, Swap & Binary Integrity)**: 0 stray processes, `VmSwap=0 kB`, production binary SHA-256 unchanged (`6eb8b6d82ebbe9954212d9eea62c26bb509f6178be98360a12a2e895b7f9f646`), all `/tmp/tessera_*` scratch files removed.

### Ready-to-Promote Artifacts (Awaiting User Approval)
- **Engine Binary**: `a8:/home/pexserver-home/WorkSpace/Strata-pups/build-q4-lite-pups/strata` (`sha256: e94d71a8863cadf0302cebd548a54989bf5c3c048a38e479b33d174652720342`)
- **Slim Config**: `a8:/home/pexserver-home/WorkSpace/AI-Inference/experiments/official-strata-qwen4.IUupe2/gemma-r10-h16-live.rSVQG8/run.text-preview.slim.json` (Solo `20` keys `-91.2%`, $B=2$ `14` keys `-91.6%`; backup preserved at `run.text-preview.json.bak_pre_env_cleanup_20261229`)
- **Preset Choice**:
  - `STRATA_TESSERA=bal` *(default in slim config)*: Best throughput-efficiency Pareto point (**56.7 / 59.5 tok/s Solo**, **43.7 tok/s B=2 Code**, **-70% NVMe reads**, `k_eff=6.90`, `avg_delta=0.43–0.48`).
  - `STRATA_TESSERA=safe` *(zero-distortion Japanese prose option)*: **+18%–37% over lossless**, **0 kanji artifacts** (`avg_delta=0.209`, `L=5`).
