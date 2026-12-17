# A8 Prefill 2,000+ tok/s (32K / 96K / 256K) & Decode 100+ tok/s — Frontier + OCSR Plan

## Target KPIs (A8: RTX 2080 SUPER 8 GiB sm_75, Ryzen 7 8745HS, 14.4 GiB RAM, Qwen4-35B-A3B GSQ-RCO Q3_K, 0-ULP Exact)
- **Prefill**: Sustain **>= 2,000 tok/s** across **32K, 96K, and 256K** contexts (fresh input, `pswpout = 0`).
- **Decode**: Sustain **100+ tok/s** stably (solo & multi-slot, `pswpout = 0`, 0-ULP output match).
- **Zero Regression**: 100% lossless routing & accumulation order, no Turing VRAM paging cliff (`>= 320 MiB` hard floor), `pswpout = 0`.

## Baseline Diagnosis (2026-12-17 21:30 JST Live Production on A8)
- Observed `official-strata-a8.service` (`/health` + `strata-engine.log`):
  - `avg_prefill_tok_s`: **302.2 tok/s** (`7,466` fresh tokens took `18,496 ms` = `404.1 tok/s` layer-major / `379.2 tok/s` E2E).
  - **Root cause #1 (Super-chunk collapse)**: `--vram-reserve-mib 640` + MTP (`309 MiB`) + `2,698` resident expert slots left only **459 MiB free VRAM** before prefill. After `320 MiB` floor + `48 MiB` slack (`~91 MiB` room), `lm_prepare()` shrunk `super-chunk` to **2,048 tokens**, causing `7,466` tokens to run **4 super-chunks** and stream **31,441.6 MB** (`25,218` expert blobs) instead of 1 super-chunk. At 96K/256K, KV growth (`180K` cells = `1.19 GiB`) keeps free VRAM tight and multiplies expert streaming passes.
  - **Root cause #2 (Decode 65–78 tok/s avg, 107 tok/s peak)**: Solo MTP (`--spec 8 --mtp-max-t 8 --spec-min-p 0.45`) with `88.8–95.7%` expert cache hit rate; misses stall GPU waiting on CPU/SSD expert reads (tail latency on slow experts).
  - **Swap**: Host swap `3,391 MiB` used (`Memory: 11.8G, swap: 2.6G`).

## Architecture Pillars
1. **Long-Context Prefill 2,000+ tok/s (32K / 96K / 256K)**
   - Temporary VRAM spill / expert-cache lending during `lm_prepare` so `super-chunk` stays at `16K–32K` even under `459 MiB` idle free VRAM and `96K/256K` KV occupancy, with immediate post-prefill restore.
   - Audit & eliminate `96K/256K` QSA/attention/routing wait bottlenecks (`waiting for attention halves 4,685 ms` / `routing tables 710 ms` in 7.5K log).
2. **Frontier + OCSR (Online Cost-based Split & Ready-handoff)**
   - No speculative expert prediction; operate strictly on router-selected experts with unchanged accumulation order (0-ULP exact).
   - Overlap ready expert H2D + compute with slow expert I/O using the 2-lane cost model:
     - `transfer_done[g] = max(ready[g], transfer_done[g-1]) + fixed_overhead + bytes / eff_pcie_bw`
     - `compute_done[g] = max(transfer_done[g], compute_done[g-1]) + compute_time[g]`
   - Compare all-at-once vs split partitions (e.g. `2+2`, `1-by-1`) subject to free staging buffer availability; auto-fallback to existing batch when no makespan gain exists.
3. **Decode 100+ tok/s Stability**
   - Combine Frontier+OCSR miss-tail hiding with MTP/speculative window tuning, resident expert retention under long KV, and zero-swap memory governance.
