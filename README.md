# Strata-mod — 8 GB VRAM & USB4 eGPU で 35B MoE・256K コンテキストを限界まで回す改造版 Strata

> 本リポジトリは [Niko1221/Strata](https://github.com/Niko1221/Strata) をベースに、**RTX 2080 SUPER (8 GB VRAM, Turing `sm_75`) + USB4 eGPU (PCIe 3.0 x4, 実測 3.2 GB/s) + 14 GiB RAM** というかなりシビアな環境で、**Qwen4-35B-A3B MoE（最大 256K ctx）** と軽量 Dense モデルを実用最高速・安定稼働させるために魔改造したフォークです。

---

## 実機スペック（`a8` 本番環境）

| 項目 | スペック / 制約 |
|---|---|
| **CPU** | AMD Ryzen 7 8745HS（8C / 16T, AVX-512） |
| **RAM** | **14 GiB**（安全余白 default **4.0 GiB** 維持・`--resident-experts --ram-keep-gib 2`） |
| **GPU** | NVIDIA GeForce **RTX 2080 SUPER（8 GB VRAM / Turing `sm_75` / CUDA）** |
| **バス帯域** | USB4 Gen3x2（ASMedia ASM2464PD, PCIe 3.0 x4, 実測 **3.2 GB/s**） |
| **ストレージ** | 1 TB NVMe SSD（PLE / N-gram `O_DIRECT` + 会話 KV 8 GB `conv-spill`） |
| **最大コンテキスト** | **262,144 tokens (256K)**（Qwen4 動的伸縮 KV / Bolt・Nanbeige 64K × 2 並列） |

設定テンプレート（API キーは空欄化済み）: [`configs/a8-rtx2080s-production.json`](configs/a8-rtx2080s-production.json)

---

## 16K 〜 256K フルスケール実測ベンチマーク（`a8` 実機 · Qwen4-35B-A3B IQ2_S）

本番稼働中のエンドポイント（`http://127.0.0.1:19093/v1/chat/completions`, `--kv int8 --kv-grow`, `STRATA_VERIFY_DEVICE_HITS=1`, `STRATA_PREFILL_LM_R=vram`, `STRATA_PREFILL_LM_TOKENS=16384`, `STRATA_ROUTE_PRIOR=1.2`, `STRATA_ROUTE_TAIL_SKIP=7`, `DFlash2`）で実測した生データです。
Cold Prefill（初回 `reused=0`）と KV-Cached Prefill（2 ターン目の会話継続時）の両方を掲載しています。

| コンテキスト帯 | 実測トークン数 (Cold / KV後) | Cold Prefill | Cold TTFT | **KVあり実効 Prefill** | **KV 再利用率** | **KVあり TTFT** | Decode (Cold / **KVあり**) | VRAM エキスパート命中率 (PCIe 読込) | KV 使用量 / 常駐枠 (3,364 枠中) | 空き RAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **16K** | `15,951` / `16,022` | `1,625.2 tok/s` | `9.14 s` | **`26,356.3 tok/s`** | `99.53%` | **`0.634 s`** | `87.5` / **`116.6 tok/s`** | `95.9%` / **`98.7%`** (`0.0%` PCIe) | `~0.20 GiB` (初期16K) | `3,171 MiB` |
| **32K** | `31,797` / `31,866` | `1,744.5 tok/s` | `17.57 s` | **`25,578.7 tok/s`** | `99.77%` | **`0.644 s`** | `86.4` / **`98.0 tok/s`** | `98.3%` / **`98.3%`** (`0.0%` PCIe) | `0.35 GiB` / `3,190` 枠 | `2,872 MiB` |
| **64K** | `63,615` / `63,697` | `1,736.3 tok/s` | `35.94 s` | **`48,464.6 tok/s`** | `99.86%` | **`0.690 s`** | `87.3` / **`99.3 tok/s`** | `98.5%` / **`98.5%`** (`0.0%` PCIe) | `0.66 GiB` / `2,841` 枠 | `2,533 MiB` |
| **128K** | `127,269` / `127,363` | `1,683.1 tok/s` | `75.00 s` | **`131,058.9 tok/s`** | `99.92%` | **`0.796 s`** | `89.8` / **`93.6 tok/s`** | `96.6%` / **`98.5%`** (`0.0%` PCIe) | `1.29 GiB` / `2,144` 枠 | `3,234 MiB` |
| **256K** | `246,605` / `246,683` | `1,342.5 tok/s` | `183.02 s` | **`227,462.4 tok/s`** | `99.97%` | **`1.043 s`** | `71.0` / **`90.3 tok/s`** | `94.1%` / **`91.5%`** (`0.0%` PCIe) | `2.58 GiB` / `1,064` 枠 | `3,835 MiB` |

> **メモ**
> - **246.6K（ほぼ 256K 上限）でも OOM なし・KV あり TTFT 1.04 秒・Decode 90.3 tok/s** を維持しました。
> - Cold Prefill も 128K まで **1,683〜1,745 tok/s** をキープ。256K では VRAM の KV 拡大に合わせて Super-chunk が `16,384 → 9,216` へ自動縮退し、`chunk-major` 墜落を防ぎながら `1,342.5 tok/s` で走り切ります。
> - 短文セッション（2.5K 帯）では過去実測で **Decode 最大 `117.7〜131.9 tok/s`**、別実測の 32K 温間リクエストでは **99.7% 再利用・TTFT `0.795s`・`94.2 tok/s`** を記録しています。

### なぜ 200+ tok/s（持続）や常に 2,000+ Cold Prefill に届かないのか？（物理上限について）
目標は大きく 2,000 Prefill / 200 Decode に置いて突き詰めましたが、ハードウェア側の物理上限も正直に押さえておきます：
1. **Decode 側（RTX 2080 SUPER GDDR6 帯域 616 GB/s）**:
   `STRATA_VERIFY_DEVICE_HITS=1` + `STRATA_ROUTE_PRIOR=1.2 (LOCK=2)` + `STRATA_ROUTE_TAIL_SKIP=7` により **VRAM エキスパート命中率 91.5〜98.7%・PCIe 転送ロス 0.0%** まで絞り切りましたが、8 GB Turing は世代的に TensorCore が FP16 止まり（INT4/FP8 TC 非搭載）かつ DFlash2 検証込みのため、35B MoE の持続 Decode 天井は **90〜117 tok/s（瞬間・短文最大 131.9 tok/s）** 付近になります。
2. **Cold Prefill 側（USB4 3.2 GB/s & SM 演算天井）**:
   `Layer-Major` + `VRAM-BF16`（`bf16_to_f32_wide` で残差ストリーム半減）と `B2b` CPU シェアにより、初回 Prefill の USB4 `wait copy` を 3% 前後まで削減済みで、現在の **1,740〜1,820 tok/s** が `sm_75` × 8 GB でのほぼ計算＋DMA 上限です。一方、**KV キャッシュあり（実会話ターン）は 25,500〜227,400 実効 tok/s・TTFT 0.6〜1.0 秒** なので体感は爆速です。

---

## 主な独自チューニング & 新機能

### 1. キュー待ち軽減スケジューラ `SmartRequestQueue`（[`terminal/serve/server.py`](terminal/serve/server.py)）
エージェント利用や並列ベンチ中に発生する「先行リクエスト完了待ちでの無駄なキュー詰まり」と「クライアント切断後の空回し」を抑えるスケジューラを導入しています。
- **KV プレフィックス親和性（`STRATA_QUEUE_AFFINITY_MIN=2048`）**: 直近 4 件の会話の 256-token ブロックハッシュを保持し、同じ会話の続き（`>= 2048 tok` 一致）を未関連の長文より優先して **KV 再利用（99%+）** を維持します。短い割り込みリクエストが挟まっても親和性履歴が消えません。
- **短文ファストレーン（`STRATA_QUEUE_SHORT_TOKENS=2048`）**: 要約・タイトル生成・簡単な確認などの短文を優先処理し、全体の体感待ち時間を短縮します。
- **飢餓防止（Starvation Guard, `STRATA_QUEUE_MAX_WAIT_S=20.0`）**: 待機時間が 20 秒を超えたリクエストは最優先ティアへ昇格させ、長文が永久に後回しになるのを防ぎます。
- **高速キャンセル刈り取り（`< 0.5s`）**: クライアントが切断した待機リクエストを即座に破棄し、推論ターン（`self.fifo`）を無駄に消費しません（`STRATA_SMART_QUEUE=0` で従来の純粋 FIFO に戻せます）。
- **`/metrics` テレメトリ**: `queue_scheduler` オブジェクトで `waiting`, `affinity_hits`, `fast_lane_hits`, `starvation_promotions`, `pruned_cancelled`, `avg_wait_ms` 等をリアルタイム確認できます。

### 2. Prefill / Decode 高速化パイプライン（[`engine/src/prefill/prefill.cpp`](engine/src/prefill/prefill.cpp) · [`engine/src/core/verify.cpp`](engine/src/core/verify.cpp)）
- **Layer-Major `VRAM-BF16` + `B2b` Layer-Major CPU シェア**:
  - `bf16_to_f32_wide`（[`engine/src/prefill/kernels.cu`](engine/src/prefill/kernels.cu)）により、Layer-Major 時の残差バッファ `R` を BF16 で VRAM 保持して必要メモリを半減。
  - **設定の重要ポイント**: `STRATA_PREFILL_LM_R=auto` かつ `STRATA_PREFILL_LM_TOKENS=32768` にすると、`589 MiB` しか空きがない VRAM に 32K 分の `R` が入らず `pinned RAM` 経路へ落ちて `993 tok/s` まで半減することが A/B テストで判明。**`STRATA_PREFILL_LM_R=vram` + `STRATA_PREFILL_LM_TOKENS=16384`** に固定することで `1,745〜1,815 tok/s` を維持し、256K 時も `9,216` へ柔軟ステップダウンして高速 Prefill を保てます。
- **On-Device VRAM Hit Plan（`STRATA_VERIFY_DEVICE_HITS=1`）＋ キャッシュ親和ルーティング（`STRATA_ROUTE_PRIOR=1.2`, `LOCK=2`, `TAIL_SKIP=7`）**:
  - Top-2 エキスパートは一切バイアス無しで精度を守り（`LOCK=2`）、3〜8 番手に常駐バイアスを掛けつつオンデバイスでヒット計画を組むことで、**PCIe 転送待ち 0.0%・VRAM 命中率 94〜98.7%** を達成（64K Decode `77.3 → 87.3〜99.3 tok/s`）。
- **Turing (`sm_75`) 向け 24 スイッチ + `nv_defaults.cpp` 補強**:
  - `STRATA_BF16_TC=1`（`hc read` 約 4.16× 高速化）、`STRATA_SM75_PERF=1`、`STRATA_SELECT_SIMT=2`、`--kv int8` などを常時適用。

### 3. 256K 動的伸縮 KV ＋ VRAM→RAM 自動降格 ＋ 8 GB SSD 退避（[`engine/src/program/generate.cpp`](engine/src/program/generate.cpp)）
- **`STRATA_KV_GROW_RESIDENT=1` + `STRATA_KV_GROW_DEMOTE_RAM=1` + `STRATA_KV_GROW_HOLD=1`**:
  - 初期 KV は 16K（`0.20 GiB`）だけ確保して残りをエキスパートキャッシュに回し、会話が 64K / 128K / 256K へ伸びるにつれ追い出されるホットなエキスパートを NVMe へ落とさず RAM 補完キャッシュの冷たい枠へロスレス自動降格（`file reads -62.2%`）。
- **8 GB NVMe `conv-spill` ＋ `spill_direct` 修正**:
  - `--conversation-cache-mib 2048` を超える巨大スナップショットでも `skip parking` せず直接 NVMe SSD へ退避するよう修正し、短文サブリクエスト割り込み後も長文 KV を復元できます。

### 4. MoE 並列リクエスト最適化 & `parallel_optimized` ゲート付き並列数切替（[`engine/`](engine/) · [`terminal/serve/server.py`](terminal/serve/server.py) · [`terminal/serve/web/`](terminal/serve/web/)）
複数のエージェントやブラウザタブから同時にリクエストが飛んでも 8 GB VRAM + USB4 環境で落ちず・遅くなりすぎないよう、MoE 並列推論パイプラインと Web UI の並列数切替を実装しています。

- **4 つの MoE 並列最適化アルゴリズム + CUDA グラフ VRAM 保護**:
  1. **マージン制限付きバッチ協調ルーティング（`STRATA_COOP_ROUTE=1`）**: CUDA カーネル `route_topk_logits_coop<256, 8>`（[`native_router.cu`](engine/src/kernels/cuda/native_router.cu)）でコア枠（`R_LOCK=2`）の選択を保護したまま、テール枠のみ常駐エキスパートとバッチ内共有エキスパートへ寄せます（`ALPHA_RES=1.25`, `ALPHA_BATCH=0.65`, `DELTA_MAX=2.40`, `P_CORE=0.0`）。
  2. **多重度ソート Water-Filling スケジューリング（`STRATA_WATERFILL_MISS=1`, `SOLVE=0`）**: [`expert_source.cpp`](engine/src/core/expert_source.cpp) で複数リクエストが共有するミス（多重度 $m_e \ge 2$）を PCIe 転送優先に並べ、孤立ミス（$m_e = 1$）を高速な 14 GiB RAM 側の CPU プールへ逃がします。
  3. **常駐部バッチ実行＋非同期コミット最適化**: `STRATA_VERIFY_DEVICE_PLAN=1`, `STRATA_BATCH_ASYNC_COMMIT=1`, `--adapt-every 8` により、ステップコミット待ちと USB4 越しのスワップ頻度を圧縮します。
  4. **並列数連動・動的 Speculative Depth 制御（`STRATA_BATCH_TOKEN_BUDGET=8`）**: [`generate.cpp`](engine/src/program/generate.cpp) でアクティブ並列数 $B \ge 2$ の検証ウィンドウ総予算を 8 トークンに抑えてバンド幅飽和を防ぎつつ、**単発（`nact == 1`）時は設定を変えずに DFlash2 フル深さ（`S=8`）をそのまま維持**します。
  5. **バッチ CUDA グラフ OOM 防止**: [`generate.cpp`](engine/src/program/generate.cpp) の正規昇順スロット配置（`start_slot=0`）と [`verify.cpp`](engine/src/core/verify.cpp) の `STRATA_BATCH_MAX_GRAPHS=12` + `STRATA_GRAPH_VRAM_FLOOR_MIB=288` により、途中の短い prefill でも `prefill gemm` 用 VRAM（実測 `730+ MiB` 以上空き）を常時確保して OOM をゼロにします。

- **`parallel_optimized` ゲート付きメインモデル並列数切替（`1 / 2 / 3 / 4 / 5`）**:
  - Settings カードおよび Chat ドロワーから、`"parallel_optimized": true` のモデル（`Qwen4-35B-A3B`）のみ並列数 `1`（デフォルト / 256K）〜 `5`（`2:32K / 3:24K / 4:16K / 5:12K`）をライブ切替できます（非対応モデルは UI 無効化・`POST /api/models/switch` でも拒否・起動失敗時は直前設定へ自動ロールバック）。

#### 本番 HTTP `B = 1..5` + `B=4` 単発 実測ベンチマーク（`a8` 実機 · `max_tokens=256`）

| 構成 (`parallel`) | コンテキスト / 常駐枠 | 1 本あたり生成速度 (`mean`) | 合計スループット | 平均 TTFT | VRAM エキスパート命中率 (PCIe) | 実測 VRAM (`8,192 MiB` 中) |
|---|---|---:|---:|---:|---:|---:|
| **`B=1`（既定・単発）** | `256K` / `3,362` 枠 | **`93.2 tok/s`** | `83.3 tok/s` | `0.338 s` | `96.9%` (`0.00%`) | `7,128 MiB` |
| **`B=2`（2 並列）** | `32K` / `2,527` 枠 | `43.1 tok/s` (`41.2〜45.0`) | `77.5 tok/s` | `0.646 s` | `98.6%` (`0.00%`) | `7,312 MiB` |
| **`B=3`（3 並列）** | `24K` / `2,396` 枠 | `32.9 tok/s` (`32.1〜34.1`) | `87.7 tok/s` | `0.809 s` | `99.4%` (`0.00%`) | `7,350 MiB` |
| **`B=4`（4 並列）** | `16K` / `2,487` 枠 | `26.2 tok/s` (`24.0〜28.6`) | `93.5 tok/s` | `0.976 s` | **`99.5%`** (`0.00%`) | `7,382 MiB` |
| **`B=4`（単発リクエスト時）** | `16K` / `2,487` 枠 | **`83.8〜94.6 tok/s`** | `81.9 tok/s` | **`0.082 s`** | `94.4%` (`0.00%`) | `7,412 MiB` |
| **`B=5`（5 並列）** | `12K` / `2,457` 枠 | `22.9 tok/s` (`19.3〜24.8`) | **`93.8〜96.7 tok/s`** | `1.172 s` | **`99.4%`** (`0.00%`) | `7,442 MiB` |

> **並列時の正直な物理上限について**: 単発 `B=1` 時点で DFlash2 (`S=8`) が 8 GB RTX 2080 SUPER (`sm_75`) のメモリ帯域と検証計算枠をほぼ使い切っているため、$B$ 本を同時実行するとアルゴリズム④で 1 本あたりドラフト深さ $S^*(B)$ が縮む分だけ 1 本あたり速度（`23〜43 tok/s`）は低下します。その代わり **VRAM エキスパート命中率 98.6〜99.5%・PCIe 転送 0.00%・OOM ゼロ** を維持し、`B=4` 設定時でも単発リクエストは **`83.8〜94.6 tok/s`** のフル速度で回り、合計出力は `93.5〜96.7 tok/s`（エンジン単体直接計測では最大 `115〜117 tok/s`）を引き出せます。

### 5. 対応モデル & Web UI / エージェント支援機能
- **マルチモデル即時切替（`/api/models/main`・`/api/models/switch`）**:
  1. **Qwen4-35B-A3B MoE**（本 README の主役、`GSQ-RCO IQ2_S` + `Q5_0` 日本語頭 + DFlash2 + Vision + Two-Stage ThinkTemp `0.9→0.6` · **`1〜5` 並列対応**）
  2. **NVIDIA-Nemotron-3.5-Bolt-E4B**（`Apex V3 Q4_0`, 64K × 2 並列, Coda KV 分離, Thinking-Only + `GLOOP002`, 標準ベンチ 91/100）
  3. **Nanbeige4.3-3B**（`Q6_K`, C++/CUDA 完全ネイティブ実装 `nanbeige_executor.hpp`, 3 階層 KV `NBKV0001`, DFlash2 + Vision）
- **Monitor & Benchmark UI 刷新**（[`terminal/serve/web/`](terminal/serve/web/)・[`terminal/serve/eval_suite.py`](terminal/serve/eval_suite.py)）:
  - 累計 KV キャッシュヒット率・SSD 退避状況の可視化、ベンチマークのカテゴリ個別選択・`unlimited` モード対応・`node --check` 検証修正。
- **IDE / Agent API 互換性**: OpenCode / VS Code Copilot / Claude 系クライアント向けに `adaptiveThinking` や編集ツール互換拡張を反映。

---

## 14 GiB 省 RAM 環境での安全運用ルール（必読）

1. **`STRATA_RESIDENT_HEADROOM_GIB` は 4.0 GiB 未満に下げない（未設定 = 既定 4.0 GiB を推奨）**
   - 今回 `STRATA_RESIDENT_HEADROOM_GIB="3.5"` が原因で 14 GiB 環境に `3.8〜4.1 GiB` のスワップが発生し、`Prefill 142 tok/s` まで失速する問題を確認・解消しました。`4.0 GiB` に戻すことで `free -m` の `available` が `3.2〜3.9 GiB` 台で安定します。
2. **必須メモリ保護フラグ**: `--resident-experts --ram-keep-gib 2` と `--vram-reserve-mib 512` を外さないでください。
3. **サブプロセス `stderr` の扱い**: 自作スクリプトで `strata` を直接起動する場合、`stderr` は必ずファイルへリダイレクトしてください（`PIPE` 未排出による 64 KB ブロックデッドロック防止）。
4. **オリジナル資産の保護**: 既存の `.bak-*`、元 `.gguf`、純正バイナリ（`strata-q4-lite-0.1.77/strata` 等）は上書きしないでください。

---

## 参考：MES-KV v27 との技術比較（なぜ Qwen4 にそのまま移植しないのか）

`Mutable Episodic-Semantic KV-Merge (MES-KV v27)` は、**ゼロから学習する軽量 Transformer 向けの $O(1)$ 有界メモリ Attention アーキテクチャ**であり、既存の事前学習済み巨大モデルにそのまま無学習で差し込む仕組みとはアプローチが異なります：

- **MES-KV v27 の構造**:
  - **二層記憶（`SWA=64` + `bank_cap=256`）**: 直近 64 トークンは生のまま、それ以前は 256 枠のバンクへ「残すべきエピソード記憶（Episodic）」と「統合して要約する意味記憶（Semantic）」に分けて圧縮・マージし、シーケンス長が伸びてもメモリを $O(1)$ に固定します。
  - **Norm-Preserving Trig Key-Shift & NorMuon**: 記憶を合体・時間経過させてもベクトルのノルムや経過順序が潰れないよう三角関数ベースの回転位相シフトとノルム保存制約を掛け（`Grad-Check: dk=1.0000 · dshift=1.0000`）、直交化オプティマイザ `NorMuon` と自作 BF16 CUDA カーネル（Zero-dependency Rust）で end-to-end 学習することで、学習時 512 → 推論時 2,048（Passkey 4×）で **90.62%** を維持します。
- **本リポジトリ（Qwen4-35B-A3B + Strata）でどう解決しているか**:
  - 凍結された事前学習済み重み（Qwen4 の **30 層 GDN [$O(1)$ 線形状態] ＋ 10 層スパース QSA**）に対して学習前提の `Trig Key-Shift` マージを後付けするとアテンション分布が崩れてしまうため、本エンジンでは **精度無劣化の `--kv int8` + `--kv-grow` 256K 動的伸縮 + `DEMOTE_RAM` + 8 GB NVMe `conv-spill`** を採用しています。
  - その結果、8 GB VRAM 上でも **246.6K トークンまで圧縮劣化なしで保持し、KV 再利用率 99.97%・TTFT 1.04 秒** を実運用で達成しています。

---

## 本家 Strata・ドキュメント・ライセンス

- Upstream: [Niko1221/Strata](https://github.com/Niko1221/Strata)
- 最適化レポート詳細: [`docs/TURING_SM75_OPTIMIZATION.md`](docs/TURING_SM75_OPTIMIZATION.md)
- 本家ドキュメント一覧: [`docs/`](docs/)
- License: [MIT License](LICENSE)
