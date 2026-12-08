"""Diagnose exact-weight misses: genuine truth ties vs estimation error."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from experiment import (WIDTHS, DIM, make_workload, fit_weights, predict,
                        cells_of, relevance)

RIDGE = 0.01
SEEDS = (1201, 2024, 777, 31337, 555)
PROFILES = ("base", "skew", "flat", "constant")

genuine_tie = 0
estimation_miss = 0
for gsize in range(4, 17):
    for profile in PROFILES:
        for seed in SEEDS:
            wl = make_workload(seed + gsize, 60, gsize, profile)
            w = fit_weights(wl["samples"], RIDGE)
            preds, _ = predict(w, wl["queries"])
            for qi, (guess, truth_i) in enumerate(zip(preds, wl["truth"])):
                if guess == truth_i:
                    continue
                group = wl["queries"][qi]
                true_scores = [relevance(doc) for doc in group]
                top = max(true_scores)
                holders = [i for i, s in enumerate(true_scores) if s == top]
                if len(holders) > 1:
                    genuine_tie += 1
                    kind = "GENUINE TIE"
                else:
                    estimation_miss += 1
                    kind = "ESTIMATION"
                    pred_score = sum(w[c] for c in cells_of(group[guess]))
                    truth_score = sum(w[c] for c in cells_of(group[truth_i]))
                    print(f"{kind} g={gsize} {profile} seed={seed+gsize} q={qi} "
                          f"guess={guess} truth={truth_i} "
                          f"est_gap={pred_score - truth_score:+.5f}")

print(f"\ngenuine truth ties (unavoidable by construction): {genuine_tie}")
print(f"estimation/ranking misses: {estimation_miss}")
