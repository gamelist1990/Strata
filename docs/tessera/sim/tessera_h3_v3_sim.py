#!/usr/bin/env python3
"""
TESSERA-H3 (v3) A8-Calibrated 60,000 Layer-Step Monte Carlo Simulator
Space: Hyperbolic 2D (H^2: radius r = tier, angle theta = 8 semantic sectors)
       x Layer Trajectory (l -> l+1 NVMe Superblock Prefetch) x Batch Phase (Affinity)
"""

import numpy as np

L = 40
STEPS = 1500            # 40 * 1500 = 60,000 layer-steps
E = 256
K = 8
AVG_MIB = 1.445
ZIPF_ALPHA = 1.395      # Calibrated so Naive B=1 = 79.9-80.0 tok/s (T=24.0ms)
N_SECTORS = 8
N_VRAM = 63             # 2532 / 40
N_RAM = 80              # 3180 / 40

# Exact A8-fitted latency physics from v2 calibration (max error 0.36ms)
T_BASE = {1: 9.385, 2: 11.508, 3: 13.350, 4: 15.060}
MTP = {1: 1.92, 2: 1.82, 3: 1.75, 4: 1.68}
C_V = 0.01728
C_R = 0.14325
C_N = 0.31017

# Conservative lookahead & NVMe Superblock Prefetch parameters
LOOKAHEAD_OVH_MS = 0.20
PRED_ACC_NVME = 0.72
PRED_ACC_RAM = 0.76
RESIDUAL_NVME = 0.20
RESIDUAL_RAM = 0.35
SECTOR_BOOST = 0.55


def run_sim(rng, log_prior, expert_sector, B, d_io=0.0, d_vr=0.0, lock_top=8,
            use_solo_collapse=False, use_affinity=False,
            use_prefetch=False, use_dyn_k=False, tau_mass=1.0, k_min=8):
    total_steps = L * STEPS
    if use_affinity and B >= 2:
        base_sec = rng.integers(0, N_SECTORS, size=(total_steps, 1))
        other_sec = rng.integers(0, N_SECTORS, size=(total_steps, B))
        same_mask = rng.random((total_steps, B)) < 0.55
        same_mask[:, 0] = True
        req_sectors = np.where(same_mask, base_sec, other_sec)
    else:
        req_sectors = rng.integers(0, N_SECTORS, size=(total_steps, B))

    logit_scales = np.clip(rng.lognormal(0.0, 0.35, size=(total_steps, B)), 0.55, 2.2)

    sum_v = sum_r = sum_n = 0.0
    sum_k = sum_mass = 0.0
    sw_io = sw_vr = 0
    delta_sum = 0.0
    total_orig_slots = total_steps * B * K

    for idx in range(total_steps):
        gumbel = -np.log(-np.log(np.clip(rng.random((B, E)), 1e-12, 1.0)))
        sec_match = (expert_sector[None, :] == req_sectors[idx, :, None])
        logits = (log_prior[None, :] + SECTOR_BOOST * sec_match) * logit_scales[idx, :, None] + gumbel

        top_idx = np.argpartition(logits, -K, axis=1)[:, -K:]
        top_vals = np.take_along_axis(logits, top_idx, axis=1)
        order = np.argsort(-top_vals, axis=1)
        top_idx = np.take_along_axis(top_idx, order, axis=1)
        top_vals = np.take_along_axis(top_vals, order, axis=1)

        k_effs = [K] * B
        if use_dyn_k:
            for b in range(B):
                tv = top_vals[b] - top_vals[b, 0]
                probs = np.exp(tv)
                probs /= probs.sum()
                csum = np.cumsum(probs)
                k_sel = K
                for kk in range(k_min, K + 1):
                    if csum[kk - 1] >= tau_mass:
                        k_sel = kk
                        break
                k_effs[b] = k_sel
                sum_mass += float(csum[k_sel - 1])
        else:
            sum_mass += B * 1.0
        sum_k += sum(k_effs)

        selected = [list(top_idx[b, :min(lock_top, k_effs[b])]) for b in range(B)]
        batch_loaded = set()
        for sel in selected:
            batch_loaded.update(sel)

        do_collapse = (d_io > 0 or d_vr > 0) and (B >= 2 or use_solo_collapse)
        if do_collapse:
            for b in range(B):
                g = logits[b]
                cur = set(selected[b])
                for r_pos in range(min(lock_top, k_effs[b]), k_effs[b]):
                    e_r = int(top_idx[b, r_pos])
                    chosen = e_r
                    is_vram = (e_r < N_VRAM)

                    if not is_vram and d_io > 0:
                        best_c, best_g = -1, -1e9
                        for c in batch_loaded:
                            if c < N_VRAM and c not in cur and g[c] > best_g:
                                best_g = g[c]; best_c = c
                        if best_c == -1 or (g[e_r] - best_g) > d_io:
                            b2_c, b2_g = -1, -1e9
                            for c in batch_loaded:
                                if c >= N_VRAM and c not in cur and g[c] > b2_g:
                                    b2_g = g[c]; b2_c = c
                            if b2_c != -1 and (g[e_r] - b2_g) <= d_io:
                                best_c, best_g = b2_c, b2_g
                        if best_c == -1 or (g[e_r] - best_g) > d_io:
                            v_logits = g[:N_VRAM].copy()
                            for c in cur:
                                if c < N_VRAM:
                                    v_logits[c] = -1e9
                            c_v = int(np.argmax(v_logits))
                            if v_logits[c_v] > -1e8 and (g[e_r] - v_logits[c_v]) <= d_io:
                                best_c, best_g = c_v, float(v_logits[c_v])
                        if best_c != -1 and (g[e_r] - best_g) <= d_io:
                            chosen = best_c
                            sw_io += 1
                            delta_sum += float(g[e_r] - best_g)

                    elif is_vram and d_vr > 0 and B >= 2 and (e_r not in batch_loaded):
                        best_c, best_g = -1, -1e9
                        for c in batch_loaded:
                            if c < N_VRAM and c not in cur and g[c] > best_g:
                                best_g = g[c]; best_c = c
                        if best_c != -1 and (g[e_r] - best_g) <= d_vr:
                            chosen = best_c
                            sw_vr += 1
                            delta_sum += float(g[e_r] - best_g)

                    selected[b].append(chosen)
                    cur.add(chosen)
                    batch_loaded.add(chosen)
        else:
            for b in range(B):
                for r_pos in range(min(lock_top, k_effs[b]), k_effs[b]):
                    selected[b].append(int(top_idx[b, r_pos]))

        u_all = set()
        for sel in selected:
            u_all.update(sel)
        v = sum(1 for e in u_all if e < N_VRAM)
        r = sum(1 for e in u_all if N_VRAM <= e < N_VRAM + N_RAM)
        n = len(u_all) - v - r
        sum_v += v; sum_r += r; sum_n += n

    avg_v, avg_r, avg_n = sum_v / total_steps, sum_r / total_steps, sum_n / total_steps
    avg_u = avg_v + avg_r + avg_n
    avg_k = sum_k / (total_steps * B)
    avg_mass = 100.0 * sum_mass / (total_steps * B)
    file_mib = avg_n * L * AVG_MIB

    if use_prefetch:
        eff_c_n = C_N * ((1.0 - PRED_ACC_NVME) + PRED_ACC_NVME * RESIDUAL_NVME)
        eff_c_r = C_R * ((1.0 - PRED_ACC_RAM) + PRED_ACC_RAM * RESIDUAL_RAM)
        ovh = LOOKAHEAD_OVH_MS
    else:
        eff_c_n, eff_c_r, ovh = C_N, C_R, 0.0

    t_ms = T_BASE[B] + ovh + L * (C_V * avg_v + eff_c_r * avg_r + eff_c_n * avg_n)
    tps_u = (MTP[B] * 1000.0) / t_ms
    tps_tot = tps_u * B
    sw_cnt = sw_io + sw_vr
    avg_d = (delta_sum / sw_cnt) if sw_cnt else 0.0
    return dict(U=avg_u, V=avg_v, R=avg_r, N=avg_n, k=avg_k, mass=avg_mass,
                file=file_mib, sw_io=100 * sw_io / total_orig_slots, sw_vr=100 * sw_vr / total_orig_slots,
                d=avg_d, T=t_ms, tu=tps_u, tt=tps_tot)


def main():
    rng = np.random.default_rng(20261229)
    ranks = np.arange(E)
    zp = 1.0 / ((ranks + 1.0) ** ZIPF_ALPHA)
    log_prior = np.log(zp / zp.sum())
    expert_sector = ranks % N_SECTORS

    configs = [
        ("Naive",               dict(d_io=0.0, d_vr=0.0, lock_top=8)),
        ("v2 Bal (prev)",       dict(d_io=1.2, d_vr=0.8, lock_top=5)),
        ("v3-A (+SoloH2+Aff)",  dict(d_io=1.2, d_vr=0.8, lock_top=5, use_solo_collapse=True, use_affinity=True)),
        ("v3-B (+NVMePref)",    dict(d_io=1.2, d_vr=0.8, lock_top=5, use_solo_collapse=True, use_affinity=True, use_prefetch=True)),
        ("v3 Safe (+DynK .88)", dict(d_io=0.6, d_vr=0.4, lock_top=5, use_solo_collapse=True, use_affinity=True, use_prefetch=True, use_dyn_k=True, tau_mass=0.88, k_min=5)),
        ("v3 Bal  (+DynK .85)", dict(d_io=1.2, d_vr=0.8, lock_top=5, use_solo_collapse=True, use_affinity=True, use_prefetch=True, use_dyn_k=True, tau_mass=0.85, k_min=5)),
        ("v3 Max  (+DynK .80)", dict(d_io=1.2, d_vr=1.2, lock_top=4, use_solo_collapse=True, use_affinity=True, use_prefetch=True, use_dyn_k=True, tau_mass=0.80, k_min=4)),
    ]

    print(f"=== TESSERA-H3 (v3) Definitive Simulation: {L * STEPS:,} layer-steps ===")
    for B in (1, 2, 3, 4):
        print(f"\n--- B={B} (mtp={MTP[B]}) ---")
        for name, kw in configs:
            if B == 1 and name == "v2 Bal (prev)":
                continue
            r = run_sim(rng, log_prior, expert_sector, B, **kw)
            print(
                f"{name:20s} | k={r['k']:.2f} ({r['mass']:4.1f}%) | "
                f"U={r['U']:5.2f} (V:{r['V']:5.2f} R:{r['R']:4.2f} N:{r['N']:4.2f}) | "
                f"File={r['file']:5.1f}M | sw({r['sw_io']:4.1f}/{r['sw_vr']:4.1f} d:{r['d']:.2f}) | "
                f"T={r['T']:4.1f}ms | {r['tu']:5.1f}/u | TOT={r['tt']:5.1f} ({r['tt']/80.0:.2f}x)"
            )


if __name__ == "__main__":
    main()
