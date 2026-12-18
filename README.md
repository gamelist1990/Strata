# Strata-mod

**RTX 2080 SUPER（8 GiB VRAM / Turing `sm_75`）+ USB4 eGPU + 14.4 GiB RAM** の省リソース環境で、**Qwen4-35B-A3B MoE（最大 256K ctx / 100% 0-ULP 無劣化）** を実用最高速・ゼロスワップ（`pswpout=0`）で稼働させる [Niko1221/Strata](https://github.com/Niko1221/Strata) カスタムフォークです。

## 実測ベンチマーク（`Qwen4-35B-A3B GSQ-RCO Q3_K` · 0-ULP 無劣化）

> 検証環境: Ryzen 7 8745HS（8C/16T, AVX-512） / 14.4 GiB RAM / RTX 2080 SUPER（8 GiB, USB4 PCIe 3.0 x4） / 1 TB NVMe

| コンテキスト帯 | Prefill（未キャッシュ） | Decode | 備考 |
|---|---:|---:|---|
| **短〜中文（256 tok 生成）** | — | **119.3 tok/s**（3領域平均） | `tech 117.9` / `code 108.8` / `ja 131.1` |
| **34K〜47K** | **2,039〜2,087 tok/s** | — | 47.3K 本番実測 `2,039.2 tok/s` |
| **95K〜99K** | **1,933〜1,973 tok/s** | — | `wait copy 2.3%`（GPU純計算上限の 97.6%） |
| **130K（`130,086 tok`）** | **1,988.6 tok/s** | **79.5〜84.9 tok/s** | `27.5–28.7 ms/w`, `decode waited 0.0 ms`, `pswp=0` |
| **250K** | **1,268.0 tok/s** | — | Paging Cliff 根絶・`pswpout=0` |

## 主な最適化（Wave 151–160）

- **`sm_75` MoE / HC CUDA カーネル最適化**: `Q3_K`・`Q2_K` の 32-bit 統合ロード＋共有 `apply2`（`STRATA_W42_IQ_KERNELS=1`、3,739,648 floats 0-ULP 完全一致）および `fused_gr.cu` Q8_0 HC デフォルト高速化により、`VRAM hits` を `-30〜-37%`、`hc down` を `-14.1%` 短縮。
- **Frontier + OCSR & 適応的 Paging Cliff ガード**: 2 レーン makespan DP によるプリフェッチ重複実行と、VRAM 残量に応じた自動マージン確保で 250K まで Layer-Major Prefill を維持。
- **長文 130K 構造改善 & 非同期空スロット補充**: W29-01 VMM yield の最冷上位テール化、`kv_grow` 全区間最冷ビクティム探索、不要なページキャッシュ破棄回避、および `adapt_async` による RAM 常駐エキスパートの 0-D2H / 0-NVMe 非同期補充。
- **Zen 4 AVX-512 VNNI & ゼロスワップ設計**: CPU エキスパート計算を `kq_avx512.cpp` へ隔離（Rule `#795` 準拠）しつつ、`RAM=5632 MiB` / `--ram-keep-gib 6` で `pswpout=0` を厳守。
- **Web UI & `SmartRequestQueue`**（[`terminal/serve/`](terminal/serve/)）: KV 親和性スケジューラ、短文ファストレーン、マルチモデル即時切替に対応。

## 推奨本番設定（0-ULP 無劣化・ゼロスワップ）

```bash
STRATA_W42_IQ_KERNELS=1
STRATA_W110_FUSED_Q3K=0
STRATA_ROUTE_TAIL_SKIP=0
STRATA_RAM_COMPLEMENT_MAX_MIB=5632
STRATA_L2_PF=0
STRATA_ADAPT_FETCH=2
STRATA_ADAPT_LAG=2

# CLI オプション例
--kv q4_0 --kv-grow --ram-keep-gib 6 --vram-reserve-mib 864
```

設定テンプレート: [`configs/a8-rtx2080s-production.json`](configs/a8-rtx2080s-production.json)

## リンク & ライセンス

- **Upstream**: [Niko1221/Strata](https://github.com/Niko1221/Strata)
- **設計・最適化詳細**: [`docs/PREFILL2K_DECODE100_FRONTIER.md`](docs/PREFILL2K_DECODE100_FRONTIER.md) · [`docs/TURING_SM75_OPTIMIZATION.md`](docs/TURING_SM75_OPTIMIZATION.md) · [`docs/`](docs/)
- **License**: [MIT License](LICENSE)
