# Turing (`sm_75`, RTX 2080 SUPER 8 GB / USB4 eGPU) Optimization Report

Validated on `a8` (Ryzen 7 8745HS 8C/16T, 14 GiB RAM, RTX 2080 SUPER 8 GB over USB4 Gen3x2 / ASMedia ASM2464PD PCIe 3.0 x4 ~3.2 GB/s) running **Qwen4-35B-A3B MoE (`GSQ-RCO IQ2_S`, Strata `0.1.77`)** with DFlash2 speculative decoding, NVMe `O_DIRECT` N-gram PLE (`--ple-io direct`), `Q5_0` Japanese multilingual-fix output head, and Two-Stage Thinking Temperature (`0.9 -> 0.6`).

## Measured Progression

| Metric | Chunk-Major (`--kv q4_0`, `BF16_TC=0`) | Layer-Major (`--kv q4_0`, `BF16_TC=0`) | **Turing Turbo+ (`--kv int8`, `BF16_TC=1`, `SM75_PERF=1`, `SELECT_SIMT=2` + 22 `sm_75` flags)** |
|---|---:|---:|---:|
| 2.5K Cold Prefill | `~486 tok/s` | `~686 tok/s` | **`817.8 tok/s`** (`+14.5%` vs Turbo) |
| 14K–16K Cold Prefill | `~645 tok/s` | `1,018 tok/s` | **`1,821.3 tok/s`** (`qsa select` `179ms -> 99ms`, `1.85x` faster) |
| 26.5K Cold Prefill | — | — | **`1,819.9 tok/s`** (`14.57 s` wall / `14.14 s` GPU) |
| 14.5K Turn-2 KV Hit (HTTP) | — | `99.4%` | **`99.7%`** (`0.44 s` TTFT, **`32,820.6 tok/s`** effective) |
| Code Decode (DFlash2) | `~70 tok/s` | `83–86 tok/s` | **`92.9–95.2 tok/s` (14K) / `117.7–131.9 tok/s` (2.5K)** |
| USB4 PCIe `wait copy` share | `~45%+` | `~4.0%` | **`2.9%` (`225 ms` @ 14.7K) / `3.2%` (`456 ms` @ 26.5K)** |
| Free System RAM (14 GiB) | — | `3.9 GiB` | **`4.0 GiB`** (`--resident-experts --ram-keep-gib 2`, default 4 GiB headroom) |

## Additional `sm_75` Opt-in Audit (`Strata 0.1.77`)

- **`STRATA_SM75_PERF=1` (ENABLED)**: Activates Turing-specific `kIlRows_75` MMVQ and `STRATA_SM75_EXP` expert kernels (`+15.7%` short code decode `80.3 -> 92.9 tok/s`, `+8.9%` 14K decode `87.4 -> 95.2 tok/s`, `+14.5%` 2.5K prefill).
- **`STRATA_SELECT_SIMT=2` (ENABLED)**: Switches pre-`sm_80` QSA block scorer to 32x128 register-pipelined FP32 tiles (`qsa select` `179 ms -> 99 ms` at 14K, `20 ms -> 6-7 ms` at 2.5K).
- **`STRATA_HC_Q8=1`**: Already enabled automatically by default in `0.1.77` (`0.33 GiB` Q8_0 hyper-connection projections).
- **`STRATA_EXPDEC=1` (OMITTED)**: Compiled for `n_embd=2560` (Qwen3.5); logs `not covered` on Qwen4-35B-A3B (`n_embd=2048, n_ff=512`).
- **`STRATA_PREFILL_ROUTED_STREAM=1` (OMITTED)**: Redundant with `STRATA_PREFILL_LAYER_MAJOR=1` (`R in VRAM`), which already streams only active experts per layer; slightly slower on +2K follow-up turns (`594.7` vs `663.5 tok/s`).

## Key Findings

1. **`STRATA_BF16_TC=1`**: Default OFF on `sm_75`, forcing BF16 GEMMs (`hc read`, `gdn`, `qsa proj`, `router+shared`) onto FP32 SIMT fallback. Enabling FP16 TensorCore conversion cuts `hc read` by **~4.16x**.
2. **`--kv int8` vs `--kv q4_0` / `--kv fp16`**:
   - `--kv q4_0` disables TensorCore QSA prompt attention, falling back to 1-token decode attention (`~4.3x` slower `qsa attn`).
   - `--kv fp16` dropped prefill to `1,494 tok/s` and reduced GPU expert slots from `2,592 -> 1,865` (`79.6% -> 71.5%` hit rate).
   - `--kv int8` is optimal on 8 GB Turing for both prefill and decode.
3. **Missing `sm_75` Default Stack in `nv_defaults.cpp`**:
   - Upstream `nv_defaults.cpp` defined tables for `sm_60`, `sm_70`, `sm_86`, `sm_89`, `sm_120`, and `sm_121`, leaving `sm_75` empty.
   - Restoring the 22 validated flags (`STRATA_ADAPT_LAG=2`, `STRATA_ADAPT_OVERLAP=1`, `STRATA_ADAPT_NOWAIT=1`, `STRATA_SIDE_MIXER=2`, `STRATA_DEQUANT_SIDE=1`, `STRATA_HC_UPMIX=1`, `STRATA_LFUSE=1`, `STRATA_PLE_COMPACT=1`, `STRATA_PLE_COPY_STREAM=1`, `STRATA_Q80_ROWS1=1`, `STRATA_B6_MMVQ_ROWS=1`, `STRATA_EXP_MODE=8`, `STRATA_ATTN_DAILY=1`, `STRATA_GR_UP75=1`, `STRATA_GU_SWIGLU=1`, `STRATA_QSA_ROWS=1`, `STRATA_SMALL_UNR=3`, `STRATA_CPU_IQ_ALL_EXACT1=1`, `STRATA_SPEC_COST=1`, `STRATA_TSUM=1`, `STRATA_GDN_SPLIT=1`, `STRATA_SH_STREAM=1`) cut decode step latency by 23.6%.
   - **`STRATA_QFUSE=1` must remain OFF on partial-VRAM `sm_75`**: it overrides `STRATA_GR_UP75=1` and regressed 13K code decode from `94.0 -> 71.2 tok/s`.
4. **14,710-Token Cold Prefill GPU Timeline (`7,731 ms` = `1,903 tok/s`)**:
   - MoE (`gemm gate/up` 939 + `gemm down` 609 + `dequant` 699): `2,247 ms` (29.0%)
   - Dense GEMMs (`hc read` 1004 + `gdn` 640 + `router+shared` 599 + `gdn out` 367 + `qsa proj` 365): `2,975 ms` (38.5%)
   - QSA Attention (`qsa attn` 1038 + `qsa select` 211): `1,249 ms` (16.1%)
   - Scans & Combine (`gdn recurrence` 495 + `combine` 394 + `conv` 82 + `ple` 39 + `embed` 21): `1,031 ms` (13.4%)
   - **USB4 PCIe `wait copy`: `225 ms` (2.9%)**
