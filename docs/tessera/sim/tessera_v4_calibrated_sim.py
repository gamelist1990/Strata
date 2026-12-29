#!/usr/bin/env python3
"""
TESSERA-v4 Log-Calibrated A8 Hardware Simulator (Physics-Constrained NNLS)
Anchored directly to all 20 real A8 (:19099) measurements from REAL_A8_BENCHMARK_REPORT.md
and live SM75 / NVMe / VRAM telemetry from official-strata-a8.service.
"""
import json
import numpy as np


# ============================================================================
# 1. REAL A8 MEASURED GROUND TRUTH (2026-12-29, Qwen4-35B-A3B UD-IQ3_S, RTX 2080 SUPER)
# ============================================================================
# (arm, mode, workload, meas_tok_s, vram_hit, nvme_mib, k_eff, avg_delta)
# Ground-truth tokens/call from [tessera] telemetry:
#   B=1 slim_bal_b1 average = 2.34 (JA ~2.15, Code ~2.55)
#   B=2 slim_bal_b2 average = 8.50 tokens/call (across 2 slots + verify window; ~3.5 accepted agg tok/call: JA ~3.1, Code ~3.9)
GROUND_TRUTH = [
    # Solo B=1
    ("Pure Top-8 (off)",  "B1", "JA",   37.5, 0.280, 2872.9, 8.00, 0.000, 2.15),
    ("Pure Top-8 (off)",  "B1", "Code", 38.0, 0.255, 2227.4, 8.00, 0.000, 2.55),
    ("TESSERA-v2 Bal",    "B1", "JA",   44.1, 0.420, 2414.8, 8.00, 0.346, 2.15),
    ("TESSERA-v2 Bal",    "B1", "Code", 47.2, 0.403, 2046.8, 8.00, 0.346, 2.55),
    ("TESSERA-v3 Safe",   "B1", "JA",   44.1, 0.400, 2222.6, 6.89, 0.209, 2.15),
    ("TESSERA-v3 Safe",   "B1", "Code", 47.1, 0.380, 2078.1, 6.89, 0.209, 2.55),
    ("TESSERA-v3 Bal",    "B1", "JA",   56.7, 0.560, 2043.0, 6.90, 0.433, 2.15),
    ("TESSERA-v3 Bal",    "B1", "Code", 59.5, 0.546, 1563.4, 6.90, 0.433, 2.55),
    ("TESSERA-v3 Max",    "B1", "JA",   52.0, 0.640, 2064.0, 6.79, 0.508, 2.15),
    ("TESSERA-v3 Max",    "B1", "Code", 67.3, 0.662, 1145.6, 6.79, 0.508, 2.55),

    # Parallel B=2
    ("Pure Top-8 (off)",  "B2", "JA",   21.13, 0.618, 5779.4, 8.00, 0.000, 3.10),
    ("Pure Top-8 (off)",  "B2", "Code", 22.74, 0.270, 8854.5, 8.00, 0.000, 3.90),
    ("TESSERA-v2 Bal",    "B2", "JA",   25.86, 0.818, 4816.2, 8.00, 0.341, 3.10),
    ("TESSERA-v2 Bal",    "B2", "Code", 34.47, 0.518, 3956.1, 8.00, 0.341, 3.90),
    ("TESSERA-v3 Safe",   "B2", "JA",   25.75, 0.784, 4979.7, 6.91, 0.209, 3.10),
    ("TESSERA-v3 Safe",   "B2", "Code", 31.07, 0.437, 4490.1, 6.91, 0.209, 3.90),
    ("TESSERA-v3 Bal",    "B2", "JA",   33.74, 0.892, 4114.1, 6.91, 0.476, 3.10),
    ("TESSERA-v3 Bal",    "B2", "Code", 43.71, 0.676, 2582.1, 6.91, 0.476, 3.90),
    ("TESSERA-v3 Max",    "B2", "JA",   35.80, 0.927, 3457.4, 6.82, 0.562, 3.10),
    ("TESSERA-v3 Max",    "B2", "Code", 43.12, 0.780, 2585.4, 6.82, 0.562, 3.90),
]

# Fit strictly non-negative physical coefficients:
#   theta = [base_b1_ms, base_b2_ms, ms_per_nvme_mib, ms_per_ram_miss_slot]
X = []
y = []
for arm, mode, wl, tps, vhit, nvme, keff, delta, tcall in GROUND_TRUTH:
    n_tok_total = 220.0 if mode == "B1" else 440.0
    n_calls = n_tok_total / tcall
    nvme_mib_per_call = nvme / n_calls
    nonvram_slots = keff * (1.0 - vhit) * (1.0 if mode == "B1" else 1.75)
    X.append([
        1.0 if mode == "B1" else 0.0,
        1.0 if mode == "B2" else 0.0,
        nvme_mib_per_call,
        nonvram_slots,
    ])
    y.append(1000.0 * tcall / tps)

X = np.array(X)
y = np.array(y)
# Pure-numpy projected gradient descent (bounded non-negative least squares)
lb = np.array([15.0, 28.0, 0.5, 0.2])
ub = np.array([50.0, 90.0, 4.0, 8.0])
theta = np.array([22.0, 45.0, 1.5, 0.8])
H = X.T @ X
g0 = X.T @ y
lr = 1.0 / (np.linalg.norm(H, 2) + 1e-9)
for _ in range(20000):
    theta = np.clip(theta - lr * (H @ theta - g0), lb, ub)
class _Res: pass
res = _Res()
res.x = theta
base_b1_ms, base_b2_ms, ms_per_nvme_mib, ms_per_ram_slot = res.x

print("=== PHYSICS-CONSTRAINED A8 COEFFICIENTS (ALL >= 0, 20 REAL POINTS) ===")
print(f"  Base compute + MTP draft (B=1, T<4 TC-fb) : {base_b1_ms:.2f} ms / call")
print(f"  Base compute + MTP draft (B=2, T>=4 TC)   : {base_b2_ms:.2f} ms / call")
print(f"  Real QLC NVMe + CPU dequant + DMA         : {ms_per_nvme_mib:.3f} ms / MiB  (eff BW = {1000.0/ms_per_nvme_mib:.0f} MiB/s)")
print(f"  RAM/Cold non-VRAM expert dispatch         : {ms_per_ram_slot:.2f} ms / miss-slot")

errs = []
print("\n=== VALIDATION: MODEL vs REAL A8 MEASUREMENTS ===")
print(f"{'Arm':<18} {'Mode':<4} {'WL':<4} {'Real tok/s':>10} {'Pred tok/s':>10} {'Err %':>7}")
for i, (arm, mode, wl, tps, vhit, nvme, keff, delta, tcall) in enumerate(GROUND_TRUTH):
    pred_ms = float(X[i] @ res.x)
    pred_tps = 1000.0 * tcall / pred_ms
    err = abs(pred_tps - tps) / tps * 100.0
    errs.append(err)
    print(f"{arm:<18} {mode:<4} {wl:<4} {tps:10.2f} {pred_tps:10.2f} {err:6.2f}%")

mape = float(np.mean(errs))
max_err = float(np.max(errs))
print(f"\n--> Calibration Accuracy: MAPE = {mape:.2f}%, Max Error = {max_err:.2f}% across all 20 real A8 runs!\n")

# ============================================================================
# 2. TESSERA-v4 PROJECTIONS (CONSERVATIVE / NOMINAL / OPTIMISTIC)
# ============================================================================
BASE_REF = {
    ("B1", "JA"):   (56.7, 2043.0, 0.560, 2.15),
    ("B1", "Code"): (59.5, 1563.4, 0.546, 2.55),
    ("B2", "JA"):   (33.74, 4114.1, 0.892, 3.10),
    ("B2", "Code"): (43.71, 2582.1, 0.676, 3.90),
}

def predict_v4(mode, wl, t_accept, t_verify_width, is_dflash2, has_tc_floor, has_layer_adapt_l, has_block_lock):
    _, base_nvme_total, base_vhit, base_tcall = BASE_REF[(mode, wl)]
    n_tok_total = 220.0 if mode == "B1" else 440.0
    base_nvme_per_call = base_nvme_total / (n_tok_total / base_tcall)
    keff = 6.90 if mode == "B1" else 6.91

    if mode == "B1":
        base_ms = base_b1_ms
        if is_dflash2:
            base_ms -= 3.5  # 1-shot DFlash2 (5L Q4 ~1.8ms) vs sequential MTP (~5.3ms)
        if has_tc_floor or t_verify_width >= 4:
            base_ms -= 3.0  # Eliminate SM75 dense_fb=110 + qil_run=40 cliff
        base_ms += 0.55 * max(0, t_verify_width - 3)  # GDN + KV verify scaling
    else:
        base_ms = base_b2_ms
        if is_dflash2:
            base_ms -= 1.5
        if has_tc_floor:
            base_ms -= 0.8
        base_ms += 0.45 * max(0, t_verify_width - 6)

    vhit = base_vhit
    nvme_scale = 1.0
    if is_dflash2:
        # --draft-fallback none drops ~0.9 GiB MTP layer -> +700 MiB net VRAM -> +460 resident experts (+20.6%)
        vhit = min(0.96, vhit + 0.065)
        nvme_scale *= 0.82
        # Verifying block-8 tokens widens unique expert union per call
        nvme_scale *= (1.14 if has_block_lock else 1.58)
    if has_layer_adapt_l:
        # L=5 on boundary layers (0..5, 34..39) + L=2 on middle 28 layers -> avg L=2.90, safe-class JA quality
        nvme_scale *= 0.95
        vhit = min(0.96, vhit + 0.02)

    nvme_per_call = base_nvme_per_call * nvme_scale
    nonvram_slots = keff * (1.0 - vhit) * (1.0 if mode == "B1" else 1.75)

    ms_per_call = base_ms + ms_per_nvme_mib * nvme_per_call + ms_per_ram_slot * nonvram_slots
    tok_s = 1000.0 * t_accept / ms_per_call
    total_nvme_mib = nvme_per_call * (n_tok_total / t_accept)
    return tok_s, ms_per_call, total_nvme_mib

scenarios = [
    ("現行本番 TESSERA bal (MTP)",          False, False, False, False, 2.15, 2.55, 3.10, 3.90, 3, 6),
    ("v4-A: Layer適応L + SM75 TC床(T>=4)",  False, True,  True,  False, 2.15, 2.55, 3.10, 3.90, 4, 6),
    ("v4-B: DFlash2 保守 (tau=3.0/3.6)",    True,  True,  True,  True,  3.00, 3.60, 4.80, 5.80, 8, 12),
    ("v4-C: DFlash2 標準 (tau=3.6/4.4)",    True,  True,  True,  True,  3.60, 4.40, 5.80, 7.20, 8, 12),
    ("v4-D: DFlash2 強気 (tau=4.2/5.2)",    True,  True,  True,  True,  4.20, 5.20, 6.80, 8.40, 8, 16),
    ("v4-NoLock: DFlash2 (Block-Lock無し)", True,  True,  True,  False, 3.60, 4.40, 5.80, 7.20, 8, 12),
]

print("=== TESSERA-v4 PHYSICS-CALIBRATED PROJECTIONS (A8 RTX 2080 SUPER) ===")
print(f"{'Scenario':<38} {'Solo JA':>8} {'Solo Code':>10} {'B=2 JA':>8} {'B=2 Code':>9} {'B=2 NVMe':>10}")
results = []
for sc in scenarios:
    label, df2, tcf, lad, blk, t1j, t1c, t2j, t2c, tw1, tw2 = sc
    r1j = predict_v4("B1", "JA",   t1j, tw1, df2, tcf, lad, blk)
    r1c = predict_v4("B1", "Code", t1c, tw1, df2, tcf, lad, blk)
    r2j = predict_v4("B2", "JA",   t2j, tw2, df2, tcf, lad, blk)
    r2c = predict_v4("B2", "Code", t2c, tw2, df2, tcf, lad, blk)
    print(f"{label:<38} {r1j[0]:7.1f}  {r1c[0]:9.1f}  {r2j[0]:7.1f}  {r2c[0]:8.1f}  {r2c[2]:8.0f} MiB")
    results.append({
        "label": label,
        "solo_ja": round(r1j[0], 1),
        "solo_code": round(r1c[0], 1),
        "b2_ja": round(r2j[0], 1),
        "b2_code": round(r2c[0], 1),
        "b2_code_nvme_mib": round(r2c[2], 1),
    })

out_json = "/home/pexserver/WorkSpace/TESSERA-4D/sim/tessera_v4_calibrated_results.json"
with open(out_json, "w") as f:
    json.dump({
        "mape_pct": round(mape, 2),
        "max_err_pct": round(max_err, 2),
        "coef": {
            "base_b1_ms": round(float(base_b1_ms), 2),
            "base_b2_ms": round(float(base_b2_ms), 2),
            "ms_per_nvme_mib": round(float(ms_per_nvme_mib), 3),
            "eff_nvme_bw_mib_s": round(float(1000.0 / ms_per_nvme_mib), 1),
            "ms_per_ram_slot": round(float(ms_per_ram_slot), 2),
        },
        "results": results,
    }, f, indent=2, ensure_ascii=False)
print(f"\nSaved JSON to {out_json}")
