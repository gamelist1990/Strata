#!/usr/bin/env python3
"""
TESSERA-4D v2 A8-Calibrated Monte Carlo Simulator
Model: Qwen4-35B-A3B UD-IQ3_S (L=40, E=256, k=8, avg 1.445 MiB/expert)
3-tier residency: VRAM=2532, RAM=3180, File/NVMe=4528 (calibrated Zipf alpha=1.338)
"""

import math
import random
from dataclasses import dataclass
from typing import List, Tuple

L = 40
E = 256
K = 8
AVG_EXPERT_MIB = 1.445
ZIPF_ALPHA = 1.338

# Per-layer average tier boundaries (total: 2532 VRAM, 3180 RAM, 4528 File)
VRAM_PER_LAYER = round(2532 / L)   # 63
RAM_PER_LAYER = round(3180 / L)    # 80

# Calibrated step latency coefficients (ms) matching A8 Solo 80.0 tok/s (T=24.0ms @ mtp=1.92)
T_BASE_PER_B = {1: 4.2, 2: 5.0, 3: 5.8, 4: 6.6}
MTP_PER_B = {1: 1.92, 2: 1.82, 3: 1.75, 4: 1.68}
C_V = 0.044   # ms per unique VRAM expert per layer
C_R = 0.140   # ms per unique RAM expert per layer
C_N = 0.250   # ms per unique File/NVMe expert per layer


@dataclass
class Profile:
    name: str
    d_io: float
    d_vr: float
    lock_top: int


def make_zipf_logits(rng: random.Random, weights: List[float]) -> List[float]:
    # Gumbel-max sampling produces top-k consistent with Zipf prior
    return [math.log(w) - math.log(-math.log(max(rng.random(), 1e-12))) for w in weights]


def simulate(batch_size: int, prof: Profile, steps: int = 1500, seed: int = 42):
    rng = random.Random(seed)
    raw = [1.0 / ((r + 1) ** ZIPF_ALPHA) for r in range(E)]
    s = sum(raw)
    weights = [w / s for w in raw]

    tot_v = tot_r = tot_n = 0.0
    sw_io = sw_vr = 0
    delta_sum = 0.0
    total_slots = steps * L * batch_size * K

    for _ in range(steps * L):
        batch_logits = [make_zipf_logits(rng, weights) for _ in range(batch_size)]
        batch_top = [sorted(range(E), key=lambda e: batch_logits[b][e], reverse=True)[:K] for b in range(batch_size)]

        selected = [list(t[:prof.lock_top]) for t in batch_top]
        batch_loaded = set()
        for sel in selected:
            batch_loaded.update(sel)

        for b in range(batch_size):
            g = batch_logits[b]
            cur_set = set(selected[b])
            for e_r in batch_top[b][prof.lock_top:]:
                chosen = e_r
                is_vram = e_r < VRAM_PER_LAYER
                if not is_vram and prof.d_io > 0:
                    # Stage 1: IO collapse (batch_loaded VRAM > batch_loaded RAM/File > VRAM)
                    cands = [c for c in batch_loaded if c not in cur_set and c < VRAM_PER_LAYER]
                    if not cands:
                        cands = [c for c in batch_loaded if c not in cur_set]
                    if not cands:
                        cands = [c for c in range(VRAM_PER_LAYER) if c not in cur_set]
                    if cands:
                        best = max(cands, key=lambda c: g[c])
                        if g[e_r] - g[best] <= prof.d_io:
                            chosen = best
                            sw_io += 1
                            delta_sum += g[e_r] - g[best]
                elif is_vram and prof.d_vr > 0 and e_r not in batch_loaded:
                    # Stage 2: Intra-batch VRAM collapse
                    cands = [c for c in batch_loaded if c not in cur_set and c < VRAM_PER_LAYER]
                    if cands:
                        best = max(cands, key=lambda c: g[c])
                        if g[e_r] - g[best] <= prof.d_vr:
                            chosen = best
                            sw_vr += 1
                            delta_sum += g[e_r] - g[best]
                selected[b].append(chosen)
                cur_set.add(chosen)
                batch_loaded.add(chosen)

        u_all = set().union(*selected)
        v = sum(1 for e in u_all if e < VRAM_PER_LAYER)
        r = sum(1 for e in u_all if VRAM_PER_LAYER <= e < VRAM_PER_LAYER + RAM_PER_LAYER)
        n = len(u_all) - v - r
        tot_v += v
        tot_r += r
        tot_n += n

    denom = steps * L
    avg_v, avg_r, avg_n = tot_v / denom, tot_r / denom, tot_n / denom
    avg_u = avg_v + avg_r + avg_n
    file_mib = avg_n * L * AVG_EXPERT_MIB
    t_ms = T_BASE_PER_B[batch_size] + L * (C_V * avg_v + C_R * avg_r + C_N * avg_n)
    tps_user = (MTP_PER_B[batch_size] * 1000.0) / t_ms
    tps_tot = tps_user * batch_size
    sw_cnt = sw_io + sw_vr
    avg_d = (delta_sum / sw_cnt) if sw_cnt else 0.0
    return avg_u, avg_v, avg_r, avg_n, file_mib, 100.0 * sw_io / total_slots, 100.0 * sw_vr / total_slots, avg_d, t_ms, tps_user, tps_tot


def main():
    profiles = [
        Profile("Naive", 0.0, 0.0, 8),
        Profile("v1 IO only", 1.2, 0.0, 5),
        Profile("v2 Safe", 0.6, 0.4, 5),
        Profile("v2 Bal", 1.2, 0.8, 5),
        Profile("v2 Max", 1.2, 1.2, 4),
    ]
    for b in (1, 2, 3, 4):
        print(f"\n=== B={b} (mtp={MTP_PER_B[b]}) ===")
        for p in profiles:
            if b == 1 and p.name != "Naive":
                continue
            u, v, r, n, fm, sio, svr, d, t, tu, tt = simulate(b, p, steps=300)
            print(
                f"{p.name:11s} | U={u:5.2f} (V:{v:5.2f} R:{r:4.2f} N:{n:4.2f}) | "
                f"File={fm:5.1f}M | sw(IO:{sio:4.1f}% VR:{svr:4.1f}% d:{d:4.2f}) | "
                f"T={t:4.1f}ms | {tu:4.1f}/u | TOT={tt:5.1f} ({tt/80.0:.2f}x)"
            )


if __name__ == "__main__":
    main()
