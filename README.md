# Strata-mod

**RTX 2080 SUPER（8 GB VRAM / Turing `sm_75`）+ USB4 eGPU（PCIe 3.0 x4）+ 14 GiB RAM** の省リソース環境で、**Qwen4-35B-A3B MoE（最大 256K ctx）** と軽量 Dense モデルを実用最高速・安定稼働させるための [Niko1221/Strata](https://github.com/Niko1221/Strata) カスタムフォークです。

[実機スペック](#実機スペックa8-本番環境) · [Wave 108–133 無劣化 Q3_K](#wave-108133-無劣化-q3_k-最適化optwave109-q3k) · [最新実測](#最新本番構成と実測ベンチマーク) · [主な最適化](#主な独自最適化) · [運用ルール](#14-gib-ram--8-gb-vram-安全運用ルール) · [設定テンプレート](configs/a8-rtx2080s-production.json)

---

## 実機スペック（`a8` 本番環境）

| 項目 | スペック / 制約 |
|---|---|
| **CPU** | AMD Ryzen 7 8745HS（8C / 16T, AVX-512） |
| **RAM** | **14 GiB**（`--ram-keep-gib 4` で OS 安全余白を確保） |
| **GPU** | NVIDIA GeForce **RTX 2080 SUPER（8 GB VRAM / Turing `sm_75`）** |
| **バス帯域** | USB4 Gen3x2（ASMedia ASM2464PD, PCIe 3.0 x4, 実測 **3.2 GB/s**） |
| **ストレージ** | 1 TB NVMe SSD（BF16 n-gram `O_DIRECT` + 会話 KV 32 GB `conv-spill`） |
| **最大コンテキスト** | **262,144 tokens (256K)**（Qwen4 動的伸縮 KV / Dense モデル 64K × 2並列） |

本番設定テンプレート（API キー空欄化済み）: [`configs/a8-rtx2080s-production.json`](configs/a8-rtx2080s-production.json)

---

## Wave 108–133 無劣化 `Q3_K` 最適化（`opt/wave109-q3k`）

`opt/wave109-q3k` ブランチ（[PR #2](https://github.com/gamelist1990/Strata/pull/2)）では、**Turing `sm_75` + Zen 4 AVX-512** 環境における **100% 0-ULP 完全無劣化 `Q3_K`** 推論を徹底最適化しています（2026-12-17 時点、**Wave 129 本番稼働中**）。

- **検証モデル・環境**: `Qwen4-35B-A3B GSQ-RCO Q3_K` / RTX 2080 SUPER（`8 GiB`, `sm_75`）/ Ryzen 7 8745HS（Zen 4 AVX-512）/ `14.4 GiB` RAM / QLC NVMe
- **無劣化・安定性ゲート**: `route_skips=0` / `#879=0` / Rule `#795` PASS（非 AVX-512 C++ TU で `%zmm` ゼロ）/ `pswpout=0`

### 100% 0-ULP 無劣化実測ベンチマーク（Waves 108–133）

| ワークロード | Prefill 速度 | Decode (`SUM_DEC`) | 備考 |
|---|---:|---:|---|
| **`PARITY`** | — | **`58.9 tok/s`** | 0-ULP 品質ゲート基準 |
| **`2-PAR-32K`** | **`2,112.7 tok/s`** | **`54.3 tok/s`** | `51.74 ms/win` |
| **`2-PAR-CODE32K`** | **`1,936.1 tok/s`** | **`50.7 tok/s`** | `STRATA_BATCH_TREE=1` 有効時（MTP 受理率 `60.9%`） |
| **`4-PAR-16K`** | **`1,804.4 tok/s`** | **`69.1 tok/s`** | `wall 24.85s` |
| **`4-PAR-CODE16K`** | — | **`59.8 tok/s`** | コード長文 4 並列 |
| **`6-PAR-SP16K`** | **`1,774.6 tok/s`** | **`71.0 tok/s`** | `VRAM hit 92.5%` / `PP 95.3%` |

### 主なエンジン改善（Waves 108–133）

- **Prefill（全 40 層 FP16 + `w99_predma`）**: 全 40 層で FP16 Prefill と `w99_predma` 事前 DMA を適用（`STRATA_W110_FUSED_Q3K=0` デフォルト）。
- **Zen 4 AVX-512 VNNI 最適化**: `bsums` + スケールホイストを用いた 0-ULP マルチトークン `Q2_K`/`Q3_K` CPU エキスパートカーネルおよび `q8k_quant_avx512` を実装し、`kq_avx512.cpp` に厳格隔離（Rule `#795` 準拠）。
- **Decode I/O & `ver_pp` 高速化**:
  - 100% ページキャッシュ常駐ゼロコピー `prefetch_zc` + O(1) ビットセットにより `pread` を **`-49%`〜`-86.5%`** 削減。
  - `pp_pool_` `400 µs` スピン、常駐 `io_workers_` による `fill_many`、ロックフリー `staged_blob_pp`、並列 `ver`/`ver_pp` ステージング。
  - ポストアンカーフォロワー結合（`co_run`）と 64 トークン単独アンカー整列。
- **メモリ管理 & ゼロスワップ**: RAM 優先 `async adapt`（`a_cap=20`, `adapt_every=2`）、統一ゼロスワップ `WILLNEED` バジェット、`STRATA_W39_PLE_SMART_IO=0` により `pswpout=0` を維持。
- **オプトイン Batch 2-Branch UBTree 検証（`STRATA_BATCH_TREE=1`）**: Dual-Path `is_tree` グラフによる非破壊 GDN/QSA ツリー検証（追加メタデータ VRAM `< 4 KiB`）。利用時は `STRATA_VERIFY_HL_COMPACT=0` が必要（8 GiB VRAM 余白最大化のためデフォルトは無効）。

### 推奨本番フラグ（Wave 129 ベースライン）

```bash
# 基本パフォーマンス & ゼロスワップ設定
STRATA_W110_FUSED_Q3K=0
STRATA_W39_PLE_SMART_IO=0
STRATA_RAM_COMPLEMENT_MAX_MIB=3840

# 100% 0-ULP 完全無劣化フラグ
STRATA_ROUTE_TAIL_SKIP=0
STRATA_ROUTE_MISS_MASS=0
STRATA_SH_W64_TC=0
STRATA_QSA_PF_TOPK=0
STRATA_DECODE_IGPU_EXPERTS=0

# CLI オプション
--vram-reserve-mib 864

# オプトイン: Batch 2-Branch UBTree 検証（2-PAR-CODE32K 等で有効）
# STRATA_BATCH_TREE=1 STRATA_VERIFY_HL_COMPACT=0
```

---

## 最新本番構成と実測ベンチマーク

現在の本番主力は **Qwen4-35B-A3B `GSQ-RCO IQ3_XXS`**（公式 BF16 対比 100.2% 精度回復）＋ **無劣化 BF16 n-gram テーブル（40.96 GB, `O_DIRECT` 実測 41,177 rows/s）**＋ **DFlash2 投機デコード** の組み合わせです。

### 現行設定での実測（`a8` 実機 · 2並列モード）

| ワークロード | コンテキスト / 経路 | Prefill 速度 | Decode 速度 | VRAM エキスパート命中率 | 備考 |
|---|---|---:|---:|---:|---|
| **短文〜中文（ソロ）** | `520 tok` / Solo | `108 tok/s` | **`86.6 tok/s`** | **`95.8%`** | VRAM 空き `~1,024 MiB` |
| **長文 163K（ソロ）** | `163,459 tok` / Solo | **`1,229 tok/s`** | **`77.7 tok/s`** | **`90.0%`** | 4 super-chunks (47,104) |
| **長文 176K（ソロ）** | `176,343 tok` / Solo | **`1,345 tok/s`**（本体 174K） | **`80.4 tok/s`**（5,070 tok 生成） | **`90.4%`** | 4 super-chunks (49,152) / 累計 1,079 tok/s |
| **長文 181K（ソロ）** | `181,582 tok` / Solo | KV 再利用 `99.9%` | **`61.6 tok/s`**（1,804 tok 生成） | **`87.7%`** | VRAM 空き `864 MiB` 安定 |
| **2並列重複時（バッチ）** | 任意 / `strata batch` | — | `25〜34 tok/s` | `85〜91%` | 8 GB GPU でのバッチ経路上限 |

> **品質検証**: Top-2 エキスパート固定（`STRATA_ROUTE_PRIOR_LOCK=2`）＋ 境界付き VRAM ルーティング（`STRATA_ROUTE_RESIDENT=4.0`, `STRATA_ROUTE_PRIOR=4.5`, `STRATA_ROUTE_TAIL_SKIP=5`）の状態で、Python `exec()`・複雑エスケープ JSON・`<tool_call>` XML の構文テストを **100% 通過**（平均 `80.9 tok/s` / Python 生成 `95.1 tok/s`）しています。

<details>
<summary><b>過去フルスケール計測（16K〜256K 連続スウィープ & 1〜5 並列スウィープ）</b></summary>

#### 16K 〜 256K 連続ベンチマーク（`IQ2_S` · `--kv int8 --kv-grow`）

| コンテキスト帯 | Cold Prefill | Cold TTFT | KVあり実効 Prefill | KV 再利用率 | KVあり TTFT | Decode (KVあり) | VRAM 命中率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **16K** | `1,625 tok/s` | `9.14 s` | `26,356 tok/s` | `99.53%` | `0.63 s` | `116.6 tok/s` | `98.7%` |
| **32K** | `1,745 tok/s` | `17.57 s` | `25,579 tok/s` | `99.77%` | `0.64 s` | `98.0 tok/s` | `98.3%` |
| **64K** | `1,736 tok/s` | `35.94 s` | `48,465 tok/s` | `99.86%` | `0.69 s` | `99.3 tok/s` | `98.5%` |
| **128K** | `1,683 tok/s` | `75.00 s` | `131,059 tok/s` | `99.92%` | `0.80 s` | `93.6 tok/s` | `98.5%` |
| **256K (246.6K)** | `1,343 tok/s` | `183.02 s` | `227,462 tok/s` | `99.97%` | `1.04 s` | `90.3 tok/s` | `91.5%` |

#### 並列数スウィープ（`B = 1..5` · `max_tokens=256`）

| 並列数 | コンテキスト / 常駐枠 | 1本あたり速度 | 合計スループット | 平均 TTFT | VRAM 命中率 | 使用 VRAM |
|---|---|---:|---:|---:|---:|---:|
| **`B=1`** | `256K` / `3,362` 枠 | **`93.2 tok/s`** | `83.3 tok/s` | `0.34 s` | `96.9%` | `7,128 MiB` |
| **`B=2`** | `32K` / `2,527` 枠 | `43.1 tok/s` | `77.5 tok/s` | `0.65 s` | `98.6%` | `7,312 MiB` |
| **`B=3`** | `24K` / `2,396` 枠 | `32.9 tok/s` | `87.7 tok/s` | `0.81 s` | `99.4%` | `7,350 MiB` |
| **`B=4`** | `16K` / `2,487` 枠 | `26.2 tok/s` | `93.5 tok/s` | `0.98 s` | `99.5%` | `7,382 MiB` |
| **`B=5`** | `12K` / `2,457` 枠 | `22.9 tok/s` | **`96.7 tok/s`** | `1.17 s` | `99.4%` | `7,442 MiB` |

</details>

---

## 主な独自最適化

### 1. VRAM 余白と CUDA グラフ肥大の防止
8 GB VRAM 環境でバッチ用 CUDA グラフが増えすぎると、空き VRAM が 200 MiB 未満に落ちて NVIDIA ドライバのページング（Decode `15 tok/s` 失速）や Prefill super-chunk の縮退（4分割 → 7分割で PCIe 転送量倍増）を引き起こします。
- `--vram-reserve-mib 1088`、`STRATA_BATCH_TOKEN_BUDGET=12`、`STRATA_BATCH_MAX_GRAPHS=16` を設定し、180K 展開後も **860〜1,024 MiB の VRAM 余白** と **49,152 × 4分割の高速 Prefill** を維持します。

### 2. 無駄な SSD 退避・キャッシュ追い出しの排除
エージェント利用時に挟まる 200〜550 tok 程度の小リクエスト（タイトル生成・要約など）が 170K+ のメイン会話キャッシュを追い出したり、毎ターン 1.5 GB の SSD 書き戻しを起こす無駄を排除しています。
- `--conversation-cache-min-tokens 2048`: 短文リクエストを会話キャッシュへ退避させない
- `--conversation-cache-park-gain 4096`: 差分が小さい連続ターンでの頻繁な SSD 再書込みを抑制
- `--adapt-every 16` / `STRATA_DF2_LOG_MIB=192`: エキスパート入替とドラフターログのメモリ負荷を最適化

### 3. 次層先読み＋境界付き VRAM ルーティング
- **次層先読み**: `STRATA_LOOKAHEAD=1`, `STRATA_LOOKAHEAD_K=12` + `STRATA_VERIFY_DEVICE_HITS=1`, `STRATA_VERIFY_DEVICE_PLAN=1`
- **品質保護ルーティング**: `STRATA_ROUTE_PRIOR=4.5` + `STRATA_ROUTE_PRIOR_LOCK=2`（Top-2 は無バイアス固定）、`STRATA_ROUTE_RESIDENT=4.0`（`RANKS=2-7`）、`STRATA_ROUTE_TAIL_SKIP=5`
- 精度を崩さずに VRAM 命中率を **90〜96%** に押し上げ、PCIe 経由のエキスパート読込をほぼゼロに抑えます。

### 4. Layer-Major Prefill & 256K 動的伸縮 KV
- **Layer-Major + CPU 協調**: `STRATA_PREFILL_LM_TOKENS=49152`, `STRATA_PREFILL_LM_R=auto`, `STRATA_LM_R_HOST_BF16=1`, `STRATA_LM_R_HOST_Q8=1`, `STRATA_PREFILL_CPU_SHARE=auto` により、174K 長文でも **1,345 tok/s** を維持。
- **動的伸縮 KV＋RAM 自動降格**: `--kv q4_0 --kv-grow` + `STRATA_KV_GROW_DEMOTE_RAM=1` + `32 GB` NVMe `conv-spill` により、KV 拡大で押し出されたホットエキスパートを RAM 側へ自動降格し、ファイル読込を大幅削減します。

### 5. `SmartRequestQueue` & Web UI 拡張（[`terminal/serve/`](terminal/serve/)）
- **KV 親和性スケジューラ**: 会話プレフィックス一致（`>= 2048 tok`）を優先して KV 再利用を維持し、短文ファストレーン・20 秒飢餓防止・クライアント切断時の高速キャンセル（`< 0.5s`）を実装。
- **マルチモデル即時切替 & 並列数切替**: Web UI / API からモデル切替と `parallel_optimized` モデルの並列数（`1〜5`）をライブ変更可能（起動失敗時は自動ロールバック）。
  - **Qwen4-35B-A3B MoE**（`GSQ-RCO IQ3_XXS` + BF16 n-gram + DFlash2 + Vision · 256K）
  - **NVIDIA-Nemotron-3.5-Bolt-E4B**（`Apex V3 Q4_0` · 64K × 2並列 + Vision）
  - **Nanbeige4.3-3B**（`Q6_K` · Strata Native CUDA + DFlash2 + Vision）

---

## 14 GiB RAM / 8 GB VRAM 安全運用ルール

1. **メモリ安全余白を外さない**: `--ram-keep-gib 4` と `--vram-reserve-mib 1088` を維持してください。余白を削るとスワップや VRAM ページングで急激に失速します。
2. **2並列モードとソロ経路の違いを把握する**: 2並列モードでも単発実行はソロ経路（60〜87 tok/s）で走りますが、2本が重なって `strata batch` 経路に入ったリクエストは 8 GB GPU の構造上 **25〜34 tok/s** になります。常にソロ速度を優先したい場合は 1並列固定にしてください。
3. **再起動直後の初回 Prefill**: `STRATA_DROP_CACHE_ON_EXIT=1` が有効な場合、サービス再起動直後の先頭チャンクだけ NVMe がコールドになり +18〜20 秒かかります（2回目以降はキャッシュ温間）。
4. **サブプロセス実行時の `stderr`**: 自作スクリプトから `strata` を直接起動する場合、`stderr` は `PIPE` ではなくファイルへリダイレクトしてください（64 KB バッファ詰まりによるデッドロック防止）。

---

## リンク & ライセンス

- **Upstream**: [Niko1221/Strata](https://github.com/Niko1221/Strata)
- **Turing (`sm_75`) 最適化詳細**: [`docs/TURING_SM75_OPTIMIZATION.md`](docs/TURING_SM75_OPTIMIZATION.md)
- **ドキュメント一覧**: [`docs/`](docs/)
- **License**: [MIT License](LICENSE)
