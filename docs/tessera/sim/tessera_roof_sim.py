#!/usr/bin/env python3
"""
TESSERA-ROOF: Roofline + Tree-Locked Speculative Verification + Centroid/Low-Rank Simulator
Hardware: A8 RTX 2080 SUPER (SM 75, 496 GB/s GDDR6, 44.6 TFLOPS FP16-FP32 TC)
Model: Qwen4-35B-A3B UD-IQ3_S (L=40, E=256, k=8, avg 1.445 MiB/expert)
"""

import numpy as np

L = 40
E = 256
AVG_MIB = 1.445
PARAMS_PER_EXPERT = 3.44e6
FLOPS_PER_EXPERT_TOK = 2 * PARAMS_PER_EXPERT
EFF_TFLOPS = 32.0e12             # Conservative 72% of 44.6 TFLOPS FP16-FP32 TC
EFF_BW_GBS = 440.0
RIDGE_POINT = (EFF_TFLOPS / 1e12) / (EFF_BW_GBS / 1e3)  # 72.7 FLOPs/Byte

T_BASE_B = {1: 9.385, 2: 11.508, 3: 13.350, 4: 15.060}
C_V = 0.01728
C_R = 0.14325
C_N = 0.31017
EFF_C_N = C_N * (0.28 + 0.72 * 0.20)
EFF_C_R = C_R * (0.24 + 0.76 * 0.35)
LOOKAHEAD_OVH = 0.20

TREE_CONFIGS = [
    ("MTP-2 (現行)",       2,  1.92, 0.00, 0.00),
    ("Tree-8  (MTP+ng)",   8,  3.10, 0.45, 0.90),
    ("Tree-16 (EAGLE)",   16,  4.15, 0.85, 2.10),
    ("Tree-24 (Deep)",    24,  4.80, 1.15, 3.30),
    ("Tree-32 (Ridge)",   32,  5.25, 1.45, 4.60),
]


def eval_roof(B, n_tree, tau_solo, draft_ovh, extra_attn, mode="phase1_v3safe"):
    tau = tau_solo * (1.0 - 0.03 * (B - 1))
    M_total = B * n_tree

    if mode == "naive_tree":
        v_u = min(63.0, 6.81 * (M_total ** 0.58))
        r_u = min(80.0, 0.72 * (M_total ** 0.82))
        n_u = min(113.0, 0.47 * (M_total ** 0.85))
        t_v = L * v_u * (C_V + (M_total / max(1.0, v_u)) * FLOPS_PER_EXPERT_TOK / EFF_TFLOPS * 1000.0)
        t_io = L * (C_R * r_u + C_N * n_u)
        t_ms = T_BASE_B[B] + draft_ovh + B * extra_attn + t_v + t_io
        file_mib = n_u * L * AVG_MIB
        bytes_read = L * (v_u + r_u + n_u) * AVG_MIB * 1024 * 1024
        flops = L * M_total * 8.0 * FLOPS_PER_EXPERT_TOK
        ai = flops / bytes_read
    elif mode == "phase1_v3safe":
        base_v = {1: 4.71, 2: 7.49, 3: 9.67, 4: 11.49}[B]
        base_r = {1: 0.40, 2: 0.81, 3: 1.20, 4: 1.60}[B]
        base_n = {1: 0.27, 2: 0.53, 3: 0.80, 4: 1.06}[B]
        slack_v = 0.0 if n_tree == 2 else min(2.5, 0.65 * np.log2(n_tree / 2.0))
        v_u, r_u, n_u = base_v + slack_v, base_r, base_n
        k_eff = 5.40
        u_tot = v_u + r_u + n_u
        m_per_exp = (M_total * k_eff) / u_tot
        t_exp_v = C_V + max(0.0, m_per_exp - 1.0) * (FLOPS_PER_EXPERT_TOK / EFF_TFLOPS * 1000.0)
        t_ms = T_BASE_B[B] + LOOKAHEAD_OVH + draft_ovh + B * extra_attn + L * v_u * t_exp_v + L * (EFF_C_R * r_u + EFF_C_N * n_u)
        file_mib = n_u * L * AVG_MIB
        bytes_read = L * u_tot * AVG_MIB * 1024 * 1024
        flops = L * M_total * k_eff * FLOPS_PER_EXPERT_TOK
        ai = flops / bytes_read
    else:  # phase2_centroid_lr
        k_eff = 5.40
        base_u = {1: 5.38, 2: 8.84, 3: 11.67, 4: 14.14}[B]
        slack = 0.0 if n_tree == 2 else min(2.5, 0.65 * np.log2(n_tree / 2.0))
        u_tot = base_u + slack
        n_cent = min(8.0, 2.4 + 1.4 * (B - 1))
        eff_v_equiv = n_cent + 0.15 * u_tot
        total_layer_flops = (M_total + M_total * k_eff * 0.15) * FLOPS_PER_EXPERT_TOK
        t_moe = L * max(eff_v_equiv * C_V, (total_layer_flops / EFF_TFLOPS) * 1000.0 + 0.015)
        t_ms = T_BASE_B[B] + draft_ovh + B * extra_attn + t_moe
        file_mib = 0.0
        bytes_read = L * eff_v_equiv * AVG_MIB * 1024 * 1024
        ai = (L * total_layer_flops) / bytes_read

    tps_u = (tau * 1000.0) / t_ms
    tps_tot = tps_u * B
    regime = "演算律速" if ai >= RIDGE_POINT * 0.85 else ("遷移域" if ai >= RIDGE_POINT * 0.45 else "帯域律速")
    return dict(M=M_total, tau=tau, T=t_ms, tu=tps_u, tt=tps_tot, file=file_mib, ai=ai, regime=regime)


def main():
    print(f"RTX 2080 SUPER Effective Ridge Point: {RIDGE_POINT:.1f} FLOPs/Byte\n")
    for B in (1, 2, 4):
        print(f"=== B={B} ===")
        for tname, nt, tau, dovh, eattn in TREE_CONFIGS:
            r1 = eval_roof(B, nt, tau, dovh, eattn, "phase1_v3safe")
            r2 = eval_roof(B, nt, tau, dovh, eattn, "phase2_centroid_lr")
            print(
                f"{tname:18s} | P1: T={r1['T']:4.1f}ms {r1['tu']:5.1f}/u TOT={r1['tt']:6.1f} ({r1['tt']/80:.2f}x) AI={r1['ai']:5.1f} [{r1['regime']}] || "
                f"P2: T={r2['T']:4.1f}ms {r2['tu']:5.1f}/u TOT={r2['tt']:6.1f} ({r2['tt']/80:.2f}x) AI={r2['ai']:5.1f} [{r2['regime']}]"
            )


if __name__ == "__main__":
    main()
