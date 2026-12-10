# Strata-mod — Low-VRAM (8 GB) & USB4 eGPU Optimized Fork

> 本リポジトリは [Niko1221/Strata](https://github.com/Niko1221/Strata) をベースに、**8 GB VRAM / 14 GiB RAM / USB4 eGPU（RTX 2080 SUPER, Turing `sm_75`）** という厳しいハードウェア制約下で **35B MoE モデルと軽量 Dense モデルを実用最高速・高安定で稼働させる** ために独自最適化・機能拡張を行った改造版 Strata です。

---

## ターゲット実機環境（`a8` 本番プロファイル）

| 項目 | スペック / 制約 |
|---|---|
| **CPU** | AMD Ryzen 7 8745HS（8C / 16T, AVX-512） |
| **RAM** | **14 GiB**（安全ヘッドルーム 4 GiB 維持・`--resident-experts --ram-keep-gib 2`） |
| **GPU** | NVIDIA GeForce **RTX 2080 SUPER（8 GB VRAM / Turing `sm_75` / CUDA 12.9）** |
| **接続帯域** | USB4 Gen3x2（ASMedia ASM2464PD, PCIe 3.0 x4, 実測 **3.2 GB/s**） |
| **ストレージ** | 1 TB NVMe SSD（PLE / N-gram `O_DIRECT` 直接読み出し） |
| **最大コンテキスト** | **262,144 tokens (256K)**（Qwen4 動的伸縮 KV / Bolt・Nanbeige 64K） |

設定テンプレート: [`configs/a8-rtx2080s-production.json`](configs/a8-rtx2080s-production.json)

---

## 本番稼働中の 3 モデルと独自最適化

Web UI のモデル切替（`/api/models/main`・`/api/models/switch`）から 1 クリックで切り替え可能です。

### 1. Qwen4-35B-A3B MoE（`GSQ-RCO IQ2_S` · Strata `0.1.77` / `v0.2.29` ベース）
8 GB VRAM＋USB4 3.2 GB/s 環境で 35B MoE を限界まで引き出す **「Turing Turbo+」** 最適化を実装しています。

- **`sm_75`（Turing）向けデフォルト最適化テーブル追加**（[`engine/src/core/nv_defaults.cpp`](engine/src/core/nv_defaults.cpp)）
  - 本家 `nv_defaults.cpp` で定義が空だった `sm_75` に対し、実機検証済みの **24 スイッチ** を追加：
    - **`STRATA_BF16_TC=1`**：デフォルト OFF だった BF16→FP16 TensorCore 変換を有効化し、FP32 SIMT フォールバックを解消（`hc read` 約 4.16× 高速化）
    - **`STRATA_SM75_PERF=1`**：Turing 専用 `kIlRows_75` MMVQ / `STRATA_SM75_EXP` カーネル有効化（Decode +9〜16%、2.5K Prefill +14.5%）
    - **`STRATA_SELECT_SIMT=2`**：32×128 レジスタパイプライン FP32 タイル版 QSA ブロックスコアラー（`qsa select` **1.85〜3× 高速化**）
    - `STRATA_ADAPT_LAG=2`, `STRATA_ADAPT_OVERLAP=1`, `STRATA_ADAPT_NOWAIT=1`, `STRATA_SIDE_MIXER=2`, `STRATA_DEQUANT_SIDE=1`, `STRATA_HC_UPMIX=1`, `STRATA_LFUSE=1`, `STRATA_PLE_COMPACT=1`, `STRATA_PLE_COPY_STREAM=1`, `STRATA_Q80_ROWS1=1`, `STRATA_B6_MMVQ_ROWS=1`, `STRATA_EXP_MODE=8`, `STRATA_ATTN_DAILY=1`, `STRATA_GR_UP75=1`, `STRATA_GU_SWIGLU=1`, `STRATA_QSA_ROWS=1`, `STRATA_SMALL_UNR=3`, `STRATA_CPU_IQ_ALL_EXACT1=1`, `STRATA_SPEC_COST=1`, `STRATA_TSUM=1`, `STRATA_GDN_SPLIT=1`, `STRATA_SH_STREAM=1`
    - ※ `STRATA_QFUSE=1` は `STRATA_GR_UP75=1` を上書きして部分 VRAM 環境の Decode を低下させるため意図的に除外（`#6583`）
- **KV キャッシュ TensorCore 化＋CUDA VMM 動的伸縮 256K KV＋VRAM→RAM 自動降格（`--kv int8 --kv-grow` + `STRATA_KV_GROW_RESIDENT=1` + `STRATA_KV_GROW_DEMOTE_RAM=1`）**
  - [`engine/src/program/generate.cpp`](engine/src/program/generate.cpp) / [`engine/include/strata/core/expert_source.hpp`](engine/include/strata/core/expert_source.hpp) を改造し、14 GiB 省 RAM 用の `--resident-experts` 環境でも CUDA VMM による動的伸縮 KV（`--kv-grow`）を有効化。さらに KV 拡張時に VRAM から追い出されたホットなエキスパートを NVMe へ落とさず RAM 補完キャッシュの最も冷たい枠へ自動降格（`STRATA_KV_GROW_DEMOTE_RAM=1`、完全ロスレス・追加 RAM 0）する機構を実装。
  - **起動時は 16K 分（わずか `0.20 GiB`）のみ物理マップ**し、余剰 VRAM をすべてエキスパートキャッシュへ配分（**256K 上限でも `2,786` スロット常駐**、従来の 64K 固定 `2,592` スロットより **+194 スロット増加**）。
  - 114K 拡張時、ファイル読込を **62.2% 削減**（`9,066 → 3,427` blobs）し、`STRATA_ROUTE_TAIL_SKIP=7`（`KL=0.0126`）併用で **114K 冷起動 Decode を `48.9 → 65.8 tok/s`（+34.6%）**、**12K 冷起動 Decode を `81.5 tok/s`（12K Prefill `1,836 tok/s` / 114K Prefill `1,922 tok/s`）** へ引き上げ。短文に戻ると 1 秒未満で 16K へ自動縮小してホットなエキスパートを再充填。
- **NVMe 8 GB 会話 KV 退避（`--conversation-spill-dir` / `--conversation-spill-mib 8192` / `--conversation-cache-min-tokens 2048`）**
  - OpenCode 等の短文サブリクエスト（タイトル生成・要約など）割り込み時に 68K〜114K の長文セッション KV が消失（再利用 0%）する問題を根本解消（実機テストで割り込み後の次ターン **99.2% KV 復元**を確認）。
- **Layer-Major Prefill（`R in VRAM`）による USB4 通信の極小化**
  - `STRATA_PREFILL_LAYER_MAJOR=1` / `STRATA_PREFILL_LM_TOKENS=16384` / `STRATA_PREFILL_LM_R=vram` により、14K〜26.5K Cold Prefill 時の **USB4 PCIe 待ち時間を 2.9〜3.2%（225〜456 ms）** まで圧縮。
- **DFlash2 省 VRAM 投機デコード（`dflash2-q4-selq4.pack`, 213 MiB）**
  - 約 0.9 GiB の VRAM を消費する MTP 層の代わりに軽量 DFlash2（`--draft-fallback none`）を採用し、浮いた VRAM をエキスパートキャッシュへ全振り（実運用命中率 **80〜85%+**）。
- **NVMe `O_DIRECT` N-gram PLE（`--ple-io direct`）**
  - RAM を一切圧迫せずに 44〜55K rows/s で N-gram テーブルを直接参照。
- **日本語品質・推論品質強化**
  - **多言語混入対策 `Q5_0` 融合 Output Head**：簡体字・英語混入 **0%**（推論オーバーヘッド 0 ms、`Q8_0` 比で VRAM 182 MiB 節約）
  - **日本語＋コード特化エキスパートプロファイル**（`qwen4-ja-code-profile.bin`）
  - **Two-Stage Thinking Temperature**：思考中 `temperature=0.9` → 最終回答 `temperature=0.6` へ自動切替
  - **CPU Elastic Vision**（`strata-vision` + `mmproj-F16.gguf`）：VRAM を圧迫せず画像入力対応
- **公式 `v0.2.29` 厳選バックポート**
  - `EMPTY-0229`（[`terminal/serve/frontend.py`](terminal/serve/frontend.py)）：思考末尾のコードフェンス直後に `</think>` が来た際の空回答バグを修正
  - `safe_head_ids`（[`terminal/serve/server.py`](terminal/serve/server.py)）：エージェントの system-only `strata_prefix` 指定時のテンプレート例外を防止

詳細レポート: [`docs/TURING_SM75_OPTIMIZATION.md`](docs/TURING_SM75_OPTIMIZATION.md)

---

### 2. NVIDIA-Nemotron-3.5-Bolt-E4B（Apex V3 `Q4_0` · 64K / 2 並列）
- **Coda KV 分離**（`L18–41` は常にクリーンな Pass-0 KV を参照）
- **スロット単位 Thinking-Only + Margin Gate 動的ループ制御**
- **`GLOOP002` アダプター対応**（`pass_emb` + `L12–17` Pass 別 LoRA、Prefill 時 `lora_p=-1` 固定）
- 標準 50 問ベンチ **`91/100`**、22K Copilot 長文ツール呼び出し安定（9.1K Cold Prefill **`2,968〜3,389 tok/s`**、9.2K KV ヒット **`97.2%`**）

---

### 3. Nanbeige4.3-3B（`Q6_K` · Strata Native CUDA + DFlash2 + Vision）
- `llama.cpp` 依存を廃止し、**Strata C++ / CUDA ネイティブ実装**へ完全移行（[`engine/include/strata/dense/nanbeige_executor.hpp`](engine/include/strata/dense/nanbeige_executor.hpp) / [`engine/src/kernels/cuda/nanbeige_cuda_ops.cu`](engine/src/kernels/cuda/nanbeige_cuda_ops.cu)）
- **`NBKV0001` 3 階層 KV キャッシュ**（8.6K コンテキストで **`97.7%`** ヒット）
- **長文 Prefill 最適化**（`alpha==1` WMMA rescale skip + `exp2f`）
- **DFlash2 投機デコード**＋**Vision 対応**＋**Two-Stage Thinking Temperature（`0.9 → 0.6`）**（ツール呼び出し時 **`111.3 tok/s`**）

---

## 実測ベンチマーク（`a8` · RTX 2080 SUPER 8 GB / USB4）

### Qwen4-35B-A3B MoE 最適化推移

| 指標 | 初期（Chunk-Major, `q4_0`） | Layer-Major（`q4_0`） | **現行 Turing Turbo+（`int8` + `SM75_PERF` + `SELECT_SIMT=2`）** |
|---|---:|---:|---:|
| **2.5K Cold Prefill** | `~486 tok/s` | `~686 tok/s` | **`817.8 tok/s`** |
| **14K Cold Prefill** | `~645 tok/s` | `1,018 tok/s` | **`1,769 tok/s` (HTTP) / `1,821.3 tok/s` (native)** |
| **26.5K Cold Prefill** | — | — | **`1,819.9 tok/s`**（26,511 tok / 14.57s） |
| **14.5K Turn-2 KV ヒット (HTTP)** | — | `99.4%` | **`99.7%`**（TTFT `0.44s`, 実効 **`32,820.6 tok/s`**） |
| **Code Decode（DFlash2）** | `~70 tok/s` | `83〜86 tok/s` | **`92.9〜95.2 tok/s` (14K)** / **最大 `131.9 tok/s`** |
| **USB4 PCIe 待ち時間割合** | `~45%+` | `~4.0%` | **`2.9%`（225 ms @ 14.7K） / `3.2%`（456 ms @ 26.5K）** |
| **空きシステム RAM（14 GiB 中）** | — | `3.9 GiB` | **`3.9〜4.0 GiB`（安定稼働）** |

### 14,710 トークン Cold Prefill GPU タイムライン内訳（`7,731 ms` = `1,903 tok/s`）

| フェーズ | 時間 | 割合 |
|---|---:|---:|
| MoE 演算（`gemm gate/up`, `gemm down`, `dequant`） | `2,247 ms` | 29.0% |
| Dense GEMM（`hc read`, `gdn`, `router+shared`, `gdn out`, `qsa proj`） | `2,975 ms` | 38.5% |
| QSA Attention & Select（`qsa attn`, `qsa select`） | `1,249 ms` | 16.1% |
| スキャン・合成（`gdn recurrence`, `combine`, `conv`, `ple`, `embed`） | `1,031 ms` | 13.4% |
| **USB4 PCIe 転送待ち（`wait copy`）** | **`225 ms`** | **2.9%** |

> USB4 通信待ちは 2.9% まで隠蔽済みであり、残る 97.1% は RTX 2080 SUPER 本体の FP16→FP32 累算 Tensor Core（44.6 TFLOPS）および GDDR6 メモリ帯域の物理上限に張り付いています。

---

## 独自 Web UI / モニタリング拡張

- **メインモデル GUI 切替**（[`terminal/serve/server_parts/http_api.py`](terminal/serve/server_parts/http_api.py) / [`terminal/serve/web/app.js`](terminal/serve/web/app.js)）
  - 設定画面から Bolt / Nanbeige4.3-3B / Qwen4-35B-A3B を 1 クリック切替。
- **MoE 専用「エキスパート命中率」モニターカード**（[`terminal/serve/web/app.js`](terminal/serve/web/app.js) / [`terminal/serve/server.py`](terminal/serve/server.py)）
  - MoE モデル稼働時のみ自動表示（Dense モデル時は自動非表示）。
  - 直近リクエスト命中率・起動以降の加重平均命中率・PCIe フォールバック率・最小/最大・VRAM 常駐スロット比率（`2,592 / 10,240`）・推移スパークラインを表示。
  - `/metrics` の `totals` に累計 `expert_hits` / `expert_lookups` / `expert_offloaded` を追加。
- **KV キャッシュモニター（総平均表示＋SSD 退避状態）＆キャッシュ書込 API**
  - モニター `KV cache` カードの見出しを**起動以降の加重総平均**に統一し、サブ行に直近 1 リクエストの命中率・読込/書込トークン数・RAM/SSD 退避状況を表示。
  - `/v1/chat/completions` と `/v1/responses` の `usage` に `cache_write_tokens` / `cache_creation_tokens` / `cache_creation_input_tokens` / `cache_read_input_tokens` を追加。
- **高機能ベンチマーク UI & 実行中ライブステータス**
  - カテゴリ選択（数学・専門知識・エージェント・長文・コード）、思考レベル選択（`default / low / medium / high / none`）、最大出力トークン数指定、**制限なし（無制限モード）** に対応。
  - 実行中はリアルタイムの生成速度（`/metrics`）・平均速度・経過時間・GPU 負荷・エキスパート命中率・直近問題の正誤ログをライブ表示。

---

## 省 RAM（14 GiB）環境での安全運用ルール

- **必須フラグ**：`--resident-experts --ram-keep-gib 2` を必ず指定し、`STRATA_RESIDENT_HEADROOM_GIB` はデフォルト（4 GiB）未満に下げないこと（下げると CUDA ページロックによりスワップスラッシング／ハングの原因になります）。
- **ログ出力**：`strata` サブプロセスの `stderr` は必ずファイルへリダイレクトすること（未排出の `PIPE` による 64 KB デッドロック防止）。

---

## 本家 Strata・ライセンス

- Upstream: [Niko1221/Strata](https://github.com/Niko1221/Strata)
- License: [MIT License](LICENSE)
- 本家ドキュメント一覧は [`docs/`](docs/) を参照してください。
