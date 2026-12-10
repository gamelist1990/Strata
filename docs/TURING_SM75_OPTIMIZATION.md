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

## Elastic 128K / 256K KV (`STRATA_KV_GROW_RESIDENT=1`)

Stock `generate.cpp` disabled `--kv-grow` whenever `--resident-experts` (`o.resident_cpu_experts`) was set, forcing static upfront allocation of the full `--max-context` KV pool. Unlocking `--kv-grow` under `--resident-experts` (`STRATA_KV_GROW_RESIDENT=1`, `STRATA_KV_GROW_INIT=16384`, `STRATA_KV_GROW_STEP=16384`, `STRATA_KV_GROW_FLOOR=512`, custom `sm_75` build) maps only `0.20 GiB` (16K cells) initially, grows on demand via CUDA VMM by evicting only the coldest expert slots, and auto-trims back to 16K + refills hot experts after long conversations:

| Mode | Max Context | Startup GPU Expert Slots | 12.4K Cold Prefill / Decode | Long-Context Growth Test | Post-Trim Recovery |
|---|---:|---:|---:|---|---|
| Previous Static 64K | `65,536` | `2,592` (`2.36 GiB`) | `1,821 tok/s` / `95.2 tok/s` | Hits 64K ceiling | — |
| **Elastic 128K (`E1`)** | `131,072` | **`2,997` (`2.72 GiB`, +405)** | `1,796 tok/s` / **`101.2 tok/s`** (`81.4%` hit) | **61.3K Cold `1,998.3 tok/s`**, grew to 64K (`0.66 GiB`, `2,473` slots) | Trimmed to 16K, 524 slots refilled (`82.5 tok/s`, `79.0%` hit) |
| **Elastic 256K (`E2`, Deployed)** | **`262,144`** | **`2,786` (`2.53 GiB`, +194)** | **`1,899.8 tok/s`** / **`96.0 tok/s`** (`80.6%` hit) | **114.1K Cold `1,951.9 tok/s`**, grew to 114K (`1.13 GiB`, `1,743` slots, `38.0 tok/s` dec) | Trimmed to 16K in 0.9s, 1,043 slots refilled (`79.8 tok/s`, `76.0%` hit) |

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


---

## 114K 超長文デコード限界突破（VRAM→RAM 自動降格 + Tail-Skip + SSD 退避）

114K コンテキスト実測（BoxGame 相当）のプロファイリング（`STRATA_DECODE_TIMING=1`）により、Elastic KV が 16K → 114K へ拡張する際に VRAM から追い出された 1,043 個のホットなエキスパートが RAM 補完キャッシュへ降格されず NVMe ディスク直読み（`jobs = 28.8〜35.1 ms/window`, `9,066` ファイル読込）に落ちていたボトルネックを特定。

`engine/src/program/generate.cpp`（`kvg_ensure`）および `engine/include/strata/core/expert_source.hpp` に **`STRATA_KV_GROW_DEMOTE_RAM=1`**（追い出し直前に VRAM→RAM 補完の最も冷たい枠へ自動降格・追加 RAM ゼロ・100% ビット完全一致）を実装し、`STRATA_ROUTE_TAIL_SKIP=7` + `STRATA_ROUTE_TAIL_RENORM=1`（`KL=0.0126`）と組み合わせて A/B 実測を行った。

| 構成 | 上限 | 12K Prefill | 12K Decode | 114K Prefill | 114K Cold Decode | 114K Hit | 114K `jobs` (I/O待) | 114K ファイル読込 | 空き RAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `D0` 256K Elastic Base（旧） | 256K | `1,674` | `79.5` | `1,929` | `48.9` | `62.7%` | `28.77 ms` | `9,066` blobs | `3,020 MiB` |
| `E0` 256K Elastic + **VRAM→RAM 降格（完全ロスレス）** | 256K | `1,687` | `63.2` | `1,919` | **`56.1` (+14.7%)** | `65.6%` | `14.32 ms` | `5,283` (-42%) | `2,936 MiB` |
| **`E1` 256K Elastic + VRAM→RAM 降格 + `TAIL_SKIP=7`（本番採用）** | **256K** | **`1,836`** | **`81.5`** | **`1,922`** | **`65.8` (+34.6%)** | **`71.4%`** | **`13.95 ms`** | **`3,427` (-62.2%)** | **`2,323 MiB`** |
| `D2` 128K `--kv-resident 8192` + Tier1 | 128K | `1,478` | `55.3` | `1,416` | `71.2` | `81.0%` | `4.22 ms` | — | `3,535 MiB` |
| `D3` 128K `--kv-resident 8192` + `TAIL_SKIP=7` + `PRIOR=0.6` | 128K | `1,713` | `62.2` | `1,394` | `80.3` | `89.1%` | `2.50 ms` | `2,416` | `2,974 MiB` |

> `STRATA_ROUTE_PRIOR` は長期エージェントセッションでのリピート誘発（`#4402`）が報告されているため本番では OFF とし、256K 全文脈・1,922 tok/s Prefill・12K 81.5 tok/s・114K 冷起動 65.8 tok/s（温間実セッションでは ~90〜105+ tok/s）を両立する **`E1`** を採用。あわせて `--conversation-spill-dir` / `--conversation-spill-mib 8192` / `--conversation-spill-persist` / `--conversation-cache-min-tokens 2048` により、短文サブリクエスト割り込み後の長文 KV 復元（実測 99.2%）を保証した。

---

## 2026-12 追加最適化：スワップ失速解消・`DEVICE_HITS=1`・`SmartRequestQueue`・256K スケーリング実測

### 1. Prefill 142 tok/s 急落の真因特定と A/B スイープ

実機ログ解析および 32K/64K A/B スイープにより、長文エージェント利用時の Prefill 低下と高負荷原因を特定・解消した。

1. **14 GiB RAM スワップスラッシング（真因 1）**:
   `STRATA_RESIDENT_HEADROOM_GIB="3.5"` が 14 GiB ホスト上に `6.65〜6.86 GiB` のエキスパートをピン留めしたため、2 GiB 会話キャッシュや OS 領域を圧迫して `4.0 GiB` の Linux スワップが発生（`available RAM 1,229 MiB` まで枯渇）。これを撤去して既定 `4.0 GiB` 安全余白に戻した結果、RAM 常駐は `5.83 GiB` へ適正化され、`available RAM` は **`3.5〜3.9 GiB`** に回復。
2. **`STRATA_PREFILL_LM_R=auto` vs `vram` と `LM_TOKENS` の落とし穴（真因 2）**:
   `lm_prepare()` は `auto` モード時、`fit(true) == STRATA_PREFILL_LM_TOKENS` の場合のみ `VRAM-BF16` を選択する。`--vram-reserve-mib 512` 下の空き VRAM `~589〜759 MiB` では 32K 分の `R_bf16` が収まらず、`LM_TOKENS=32768` + `LM_R=auto` は **`pinned RAM` 経路へ落ちて `992.7〜1,028.3 tok/s` まで半減**した。**`LM_R=vram` + `LM_TOKENS=16384`** とすることで `1,812.8 tok/s`（`VRAM-BF16`, `R_host` ピン RAM 消費ゼロ）を維持し、256K 時でも自動的に `9,216` トークン刻みで `VRAM-BF16` を継続できる。
3. **`STRATA_VERIFY_DEVICE_HITS=1` の効果**:
   オンデバイスで部分 VRAM ヒット計画を組む `STRATA_VERIFY_DEVICE_HITS=1` に加え、`STRATA_ROUTE_PRIOR=1.2`（`LOCK=2`）・`STRATA_ROUTE_TAIL_SKIP=7` を組み合わせることで、PCIe 転送ミス **0.0%**・64K Decode **`77.3 → 83.9 tok/s`**（T2 32K **`107.4 tok/s`**）へ改善。

| 検証アーム (`32K Cold` / `32K T2` / `64K`) | R1 32K Prefill | R1 Decode | R2 Eff Prefill | R2 Decode | 64K Eff Prefill | 64K Decode | 空き RAM (最小) | スワップ使用 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0_current` (`LM_R=vram`, `HR=3.5`) | `1,795.5` | `86.9` | `3,533.7` | `100.3` | `2,371.2` | `77.3` | `1,531 MiB` | `1,775 MiB` |
| `A1_auto_hr4` (`LM_R=auto`, `32768`) | `992.7` | `83.7` | `1,023.9` | `107.9` | — | — | `2,015 MiB` | `1,247 MiB` |
| `A1b_vram_hr4` (`LM_R=vram`, `HR=4.0`) | `1,815.2` | `86.8` | `3,565.7` | `91.7` | — | — | `2,493 MiB` | `700 MiB` |
| `A1c_auto_hr5` (`LM_R=auto`, `HR=5.0`) | `1,013.3` | `98.1` | `1,028.3` | `92.4` | — | — | `2,842 MiB` | `697 MiB` |
| `A2_devplan` (`+DEVICE_PLAN=1`) | `1,813.7` | `74.9` | `3,566.0` | `102.7` | — | — | `2,590 MiB` | `698 MiB` |
| **`A3_devhits` (`+DEVICE_HITS=1`, 採用ベース)** | **`1,812.8`** | **`93.1`** | **`3,554.3`** | **`107.4`** | **`2,369.6`** | **`83.9`** | **`2,409 MiB`** | `698 MiB` |
| `A4a/b` (`dc=0.25, rp=1.5, ts=7/6`) | `1,813.7〜1,814.1` | `85.0〜98.6` | `3,560.2〜3,565.3` | `102.6〜105.2` | — | — | `2,520 MiB` | `699 MiB` |

> 本番 6 問ライブ品質ゲート（`POST /api/eval/run`：`math_01`, `math_02`, `agent_04`, `code_01`, `code_03`, `code_08`）では **`10/12`**（`math_01=2`, `math_02=2`, `agent_04=2`, `code_03=2`, `code_08=2`, リピート崩壊ゼロ）を確認。

### 2. 本番 HTTP エンドポイント `16K〜256K` 実測テーブル

| コンテキスト帯 | 実測トークン (Cold / KV後) | Cold Prefill | Cold TTFT | KVあり実効 Prefill | KV 再利用率 | KVあり TTFT | Decode (Cold / KVあり) | VRAM 命中率 (PCIe) | KV 使用 / 常駐枠 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **16K** | `15,951` / `16,022` | `1,625.2 tok/s` | `9.14 s` | `26,356.3 tok/s` | `99.53%` | `0.634 s` | `87.5` / `116.6 tok/s` | `95.9%` / `98.7%` (`0.0%`) | `~0.20 GiB` |
| **32K** | `31,797` / `31,866` | `1,744.5 tok/s` | `17.57 s` | `25,578.7 tok/s` | `99.77%` | `0.644 s` | `86.4` / `98.0 tok/s` | `98.3%` / `98.3%` (`0.0%`) | `0.35 GiB` / `3,190` 枠 |
| **64K** | `63,615` / `63,697` | `1,736.3 tok/s` | `35.94 s` | `48,464.6 tok/s` | `99.86%` | `0.690 s` | `87.3` / `99.3 tok/s` | `98.5%` / `98.5%` (`0.0%`) | `0.66 GiB` / `2,841` 枠 |
| **128K** | `127,269` / `127,363` | `1,683.1 tok/s` | `75.00 s` | `131,058.9 tok/s` | `99.92%` | `0.796 s` | `89.8` / `93.6 tok/s` | `96.6%` / `98.5%` (`0.0%`) | `1.29 GiB` / `2,144` 枠 |
| **256K** | `246,605` / `246,683` | `1,342.5 tok/s` | `183.02 s` | `227,462.4 tok/s` | `99.97%` | `1.043 s` | `71.0` / `90.3 tok/s` | `94.1%` / `91.5%` (`0.0%`) | `2.58 GiB` / `1,064` 枠 |

### 3. キュー待ち軽減 `SmartRequestQueue`（`terminal/serve/server.py`）

- 優先順位ティア：`Tier 0` 飢餓昇格（`STRATA_QUEUE_MAX_WAIT_S=20.0`） ＞ `Tier 1` KV プレフィックス親和（直近 4 会話の 256-tok ブロック一致、`STRATA_QUEUE_AFFINITY_MIN=2048`） ＞ `Tier 2` 短文ファストレーン（`STRATA_QUEUE_SHORT_TOKENS=2048`） ＞ `Tier 3` FIFO。
- 切断／タイムアウトした待機エントリは `< 0.5s` で自動刈り取りし、`self.fifo` の直列保証を崩さずに `/metrics.queue_scheduler` へ集計する。ユニットテスト `serve.test_smart_queue` + `serve.test_queue_keepalive`（10/10）パス確認済み。
