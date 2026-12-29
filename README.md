# Strata-mod (with TESSERA-4D / v4)

**RTX 2080 SUPER（8 GiB VRAM / Turing `sm_75`）+ 14.7 GiB RAM + QLC NVMe** の省リソース環境で、**Qwen4-35B-A3B MoE（40層 × 256エキスパート・最大 256K ctx）** を高速・高品質・ゼロスワップ（`VmSwap = 0 kB`）で稼働させる [Niko1221/Strata](https://github.com/Niko1221/Strata) カスタムフォークです。

独自研究 **TESSERA（4D / H3 / ROOF / v4）** の理論設計・実機較正シミュレーション・CUDA/C++ 完全実装、および過去 Wave 実験フラグの大規模整理（環境変数 **-91%** 削減・標準処理化）を統合しています。

## 実機 A8 ベンチマーク（`Qwen4-35B-A3B UD-IQ3_S` · `RTX 2080 SUPER`）

> 検証環境: Ryzen 7 8745HS（8C/16T, AVX-512） / 14.7 GiB DDR5 / RTX 2080 SUPER（8 GiB VRAM, `sm_75`） / DRAM-less QLC NVMe (`nvme0n1`)  
> 全計測条件: `temperature=0.7, top_p=0.80, presence_penalty=1.2, max_tokens=220, enable_thinking=false`・全ラン `VmSwap = 0 kB`・ループ 0件

### Solo ($B=1$) / Parallel ($B=2$) 比較

| 構成 | ドラフト器 | Solo JA / Code (tok/s) | B=2 JA / Code Decode (tok/s) | B=2 Code NVMe 読込 | Cache Hit (Solo / B=2) |
|---|---|---:|---:|---:|---:|
| **Pure Top-8 Lossless (`off`)** | MTP | 37.5 / 38.0 | 21.13 / 22.74 *(Agg)* | 8,854.5 MiB | 25.5% / 27.0% |
| **TESSERA-v3 `safe` (`L=5`)** | MTP | 44.1 / 47.1 | 25.75 / 31.07 *(Agg)* | 4,490.1 MiB (-49%) | 38.0% / 43.7% |
| **TESSERA-v3 `bal` (`L=3`, 現行本番)** | MTP | 56.7 / 59.5 | 20.85 / 26.30 *(40.06 Agg)* | 2,366 MiB (-73%) | 57.4% / 68.4% |
| **TESSERA-v4 `bal` + DFlash2 (`dblaze-v4`, `conf=0.35`)** | **DFlash2** | **65.2 / 59.8** | **37.45 / 42.55** *(48.64 Agg)* | **1,854 MiB (-79%)** | **78.4% / 82.5%** |

- **B=2 並列性能**: TESSERA-v4 + DFlash2（`dblaze-v4`, `--draft-conf 0.35`, Block-Lock ON）で、現行本番 MTP 比 **JA +79.6% / Code +61.8%**、Code NVMe 読込さらに **-21.6%**（無劣化比 **-79%**）、ループ **0件**。
- **Solo 性能**: 日本語デコード **53.6 → 65.2 tok/s（+21.6%）**、Code NVMe **-18.5%**、VRAM 常駐エキスパート枠 **+94〜+103 スロット増**（MTP 層撤去効果）。
- **単体テスト**: CTest **5/5 PASS**（`tessera_router_test` **903/903 チェック**・GPU/CPU ビット完全一致）。

## 適用している研究・最適化（TESSERA-4D → v4）

1. **TESSERA-4D / H3 ルーティング（`tessera_router.cu`）**
   - ゼロ割当 256-bit `Mask256` 単一ワープ CUDA カーネルで、I/O ミスと VRAM 断片化を 2段階吸着（Stage 1 I/O 吸着 + Stage 2 バッチ内 VRAM 吸着）。
   - エントロピー適応 **Dynamic-$k$**（`ids=-2, w=0.0f` で低確率テールのみ剪定）と **無改変ロジットでの厳密 Softmax 再正規化** により、旧 `STRATA_ROUTE_PRIOR` の Softmax 歪みによる日本語ハルシネーションを根絶。
2. **層適応 $L_{\text{lock}}(l)$（TESSERA-v4）**
   - `STRATA_TESSERA=bal` にて意味・漢字精度を司る境界層（`0..5`, `34..39`）を **`L=5`** で保護し、冗長な中間28層（`6..33`）を **`L=2`**（加重平均 $\bar{L}=2.90$）へ配分。速度と日本語品質を両立。
3. **距離減衰 Block-Lock × DFlash2 並列ブロック検証（TESSERA-v4）**
   - `--draft dflash2 --draft-fallback none`（`dblaze-v4-q4-selq4.pack`, `block-input` タップ, `--draft-conf 0.35`）で MTP 層を解放し、VRAM 常駐エキスパート枠を拡張。
   - 並列ドラフト位置 $d \in [1..5]$ に距離減衰スラック $\text{slack}(d) = 2 + \lfloor d/3 \rfloor$（$d \ge 6$ は通常緩和）を適用し、8トークン同時検証時のユニーク NVMe ミス爆発を抑制（Block-Lock OFF 比で B=2 Code NVMe **-34.2%**）。
4. **Turing `sm_75` Tensor Core 崖（$T \ge 4$）最適化＆監査**
   - `sm75_telemetry.hpp` の `dense_i8_tc_min_t_for`（`Q8_0` は $T \ge 2$、その他量子化は $T \ge 4$）を実機検証。DFlash2 により検証窓を $T \ge 4$ 以上へ保ち、`dense_tc=231, dense_fb=0, qil_skip=40`（100% Tensor Core 実行）を達成。
5. **C++ 環境変数の大整理＆標準処理化（-91% 削減）**
   - 31ファイルから過去 Wave 29–110 / 決着済み実験フラグの `getenv()` と旧分岐を削除して標準パスへ組み込み、TESSERA 設定を **`STRATA_TESSERA=off|safe|bal|max|roof`**（既定 `bal`）の 1本に統合。
   - QLC SSD 保護のため投機的 NVMe 先読みは既定 OFF（`STRATA_TESSERA_PREFETCH=0`）＋ヒット率 `< 60%` 自動遮断サーキットブレーカーを実装。
6. **長文 256K・ゼロスワップ基盤（Wave 151–160 継承）**
   - `sm_75` MoE / HC カーネル最適化、Frontier + OCSR プリフェッチ、適応的 Paging Cliff ガード、Zen 4 AVX-512 隔離、`SmartRequestQueue` による KV 親和性スケジューリング。

## プリセット設定

```bash
# TESSERA ルーティングプリセット（これ1つで完結）
STRATA_TESSERA=bal   # off | safe (品質最優先 L=5) | bal (既定: 層適応 L=5/2/5 + Block-Lock) | max | roof
STRATA_TESSERA_PREFETCH=0
STRATA_LOOKAHEAD=0
```

## 研究ドキュメント・論文・シミュレータ

すべての研究ノート、LaTeX 論文、実機較正シミュレータ、A8 実機ベンチマークレポートを [`docs/tessera/`](docs/tessera/) に収録しています。

- **実機ベンチマークレポート**:
  - [`docs/tessera/REAL_A8_TESSERA_V4_REPORT.md`](docs/tessera/REAL_A8_TESSERA_V4_REPORT.md) — TESSERA-v4 + DFlash2 (`dblaze-v4` / `shunmoridev` / `efso`) 全実測＆予測対比
  - [`docs/tessera/REAL_A8_BENCHMARK_REPORT.md`](docs/tessera/REAL_A8_BENCHMARK_REPORT.md) — TESSERA-4D / H3 / ROOF 実機ベンチ＆C++ 環境変数大整理レポート
- **研究論文・理論解析**:
  - [`docs/tessera/paper/TESSERA-4D_Research_Paper.tex`](docs/tessera/paper/TESSERA-4D_Research_Paper.tex) — TESSERA-4D 研究論文（LuaLaTeX）
  - [`docs/tessera/TESSERA-v4_calibrated_study.md`](docs/tessera/TESSERA-v4_calibrated_study.md) — 実機ログ完全較正モデル（MAPE 7.26%）
  - [`docs/tessera/TESSERA-H3_v3_research.md`](docs/tessera/TESSERA-H3_v3_research.md) / [`docs/tessera/TESSERA-ROOF_deep_study.md`](docs/tessera/TESSERA-ROOF_deep_study.md) / [`docs/tessera/research_notes_ja.md`](docs/tessera/research_notes_ja.md)
- **シミュレータ**: [`docs/tessera/sim/`](docs/tessera/sim/)（`tessera_v4_calibrated_sim.py` 他）
- **従来最適化ドキュメント**: [`docs/PREFILL2K_DECODE100_FRONTIER.md`](docs/PREFILL2K_DECODE100_FRONTIER.md) · [`docs/TURING_SM75_OPTIMIZATION.md`](docs/TURING_SM75_OPTIMIZATION.md)

## リンク & ライセンス

- **Upstream**: [Niko1221/Strata](https://github.com/Niko1221/Strata)
- **License**: [MIT License](LICENSE)
