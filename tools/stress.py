"""Stress grid: group sizes 4..16, multiple seeds, all profiles.

Same helpers as experiment.py but sweeping the full acceptance envelope.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from experiment import (WIDTHS, DIM, make_workload, fit_weights, predict)

RIDGE = 0.01
SEEDS = (1201, 2024, 777, 31337, 555)
PROFILES = ("base", "skew", "flat", "constant")

worst = {u: (1.0, None) for u in (0.001, 0.0005, 0.0002)}
total = 0
for gsize in range(4, 17):
    for profile in PROFILES:
        for seed in SEEDS:
            groups = 60
            wl = make_workload(seed + gsize, groups, gsize, profile)
            w = fit_weights(wl["samples"], RIDGE)
            p_exact, _ = predict(w, wl["queries"])
            q_exact = sum(a == b for a, b in zip(p_exact, wl["truth"])) / len(wl["truth"])
            row = [f"g={gsize:2d} {profile:8s} seed={seed+gsize:6d} exact={q_exact:.3f}"]
            for unit in (0.001, 0.0005, 0.0002):
                p_q, _ = predict(w, wl["queries"], unit)
                q_q = sum(a == b for a, b in zip(p_q, wl["truth"])) / len(wl["truth"])
                row.append(f"u{unit:g}={q_q:.3f}")
                if q_q < worst[unit][0]:
                    worst[unit] = (q_q, f"gsize={gsize} profile={profile} seed={seed+gsize}")
            total += 1
            if "u0.001=1.000" not in row[-3]:
                print("  " + " ".join(row))

print(f"\n{total} configurations evaluated")
for unit, (q, where) in worst.items():
    print(f"unit={unit:g}: worst={q:.4f} at {where}")
