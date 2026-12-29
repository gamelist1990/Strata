# TESSERA-v4 実機ログ完全較正研究（A8 RTX 2080 SUPER）

**Date**: 2026-12-29  
**Simulator**: `sim/tessera_v4_calibrated_sim.py` (`MAPE = 7.26%` across all 20 real A8 `:19099` runs)

## 1. 実機ログから新たに特定した 4 つのボトルネックと物理係数
- **実効 QLC NVMe + CPU 展開 + DMA コスト**: `1.327 ms/MiB`（実効 `754 MiB/s` — 実機ログ `decode waited 1124.9 ms / 855 fetches = 1.316 ms/fetch` と 0.8% 以内で一致）
- **SM75 Tensor Core の崖（`T <= 3` vs `T >= 4`）**:
  - `T = 2, 3`: `dense_fb=110, qil_run=40`（密行列演算の約半分が Tensor Core からフォールバック）
  - `T >= 4`: `dense_tc=231, dense_fb=0, qil_skip=40`（100% Tensor Core 実行）
- **VRAM エキスパート枠（`2,233` スロット）**: `--draft dflash2 --draft-fallback none`（`dblaze-v4-q4-selq4.pack`, 213 MiB）により MTP 層（約 0.9 GiB）を解放し、正味 **+700 MiB（約 +460 エキスパート / +20.6%）** を VRAM 常駐枠へ還元可能。
- **Pillar 4（QLC 先読み）の完全除外**: 実機 `iostat` でヒット率 45.7〜60.0% により逆効果（-2.5〜-12%）と確定したため、v4 モデルでは先読み依存をゼロ化。

## 2. TESSERA-v4 の 4 大強化策
1. **DFlash2 並列ドラフト (`dblaze-v4`, `block_size=8`, `--draft-fallback none`)**: 1ショット並列生成＋SM75 `T>=4` 崖の完全突破＋VRAM +460 エキスパート増枠。
2. **距離減衰 Block-Lock（Pillar 3 の DFlash2 拡張）**: 8トークン並列検証時のユニーク NVMe ミス爆発（1.58x → 1.14x）を抑え、DFlash2 単体比でさらに **+18〜22 tok/s・NVMe -28%** を解放。
3. **層適応 `L_lock(l)`**: 意味・漢字精度を司る境界層（`0..5`, `34..39`）を `L=5`、冗長な中間28層（`6..33`）を `L=2`（平均 `L=2.90`）とし、`bal` 以上の速度で `safe` 級の日本語品質を維持。
4. **SM75 Tensor-Core Floor (`T_min = 4`)**: 短い検証窓でも `dense_fb=110` ゾーンへ落ちないよう調整。

## 3. 実機較正済み予測（A8, Qwen4-35B-A3B UD-IQ3_S）

| シナリオ | Solo JA | Solo Code | B=2 JA (合計) | B=2 Code (合計) | B=2 Code NVMe |
|---|---:|---:|---:|---:|---:|
| 現行本番 `TESSERA bal` (実測/較正) | 56.7 (46.8) | 59.5 (58.4) | 33.7 (30.7) | 43.7 (40.3) | 2,582 MiB |
| `v4-A`: Layer適応L + SM75 TC床のみ (MTP) | 51.2 | 64.1 | 31.6 | 41.4 | 2,453 MiB |
| `v4-NoLock`: DFlash2 標準 (Block-Lock無し) | 75.8 | 98.7 | 53.1 | 70.0 | 1,721 MiB |
| **`v4-B`: DFlash2 保守 (`tau=3.0/3.6`)** | **78.2** | **99.0** | **50.0** | **62.8** | **1,542 MiB** |
| **`v4-C`: DFlash2 標準 (`tau=3.6/4.4`)** | **93.8** | **121.0** | **60.4** | **77.9** | **1,242 MiB** |
| **`v4-D`: DFlash2 強気 (`tau=4.2/5.2`)** | **109.4** | **143.0** | **69.5** | **89.2** | **1,065 MiB** |
