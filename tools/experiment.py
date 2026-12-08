"""Scratch experiments: ridge lambda, quantization unit, tie behavior.

Run from repo root: python3 tools/experiment.py
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

WIDTHS = (4, 8, 5, 10, 2, 8, 2, 2, 4, 5, 6, 3, 5, 4)
GRADE = (2.63, 1.17, 0.21, -1.42)
FRESH = (3.11, 2.37, 1.53, 0.82, 0.11, -0.63, -1.27, -2.03)
PRICE = (1.93, 0.71, 0.03, -1.13, -2.21)
CTR = (2.81, 2.23, 1.71, 1.19, 0.83, 0.31, -0.23, -0.71, -1.31, -2.07)
TITLE = (1.61, -0.43)
LIKES = (2.41, 1.79, 1.23, 0.61, 0.01, -0.53, -1.13, -1.71)
CAT = (1.41, -0.31)
BRAND = (1.23, -0.21)
STOCK = (0.91, 0.31, -0.41, -1.01)
SHIP = (1.11, 0.43, -0.21, -0.93, -1.61)
REVIEW = (2.11, 1.31, 0.41, -0.61, -1.43, -2.11)
DISCOUNT = (1.51, 0.21, -1.03)
SELLER = (1.81, 0.91, -0.11, -1.11, -1.91)
IMAGES = (0.71, 0.11, -0.61, -1.21)
TABLES = (GRADE, FRESH, PRICE, CTR, TITLE, LIKES, CAT, BRAND, STOCK, SHIP,
          REVIEW, DISCOUNT, SELLER, IMAGES)
DIM = sum(WIDTHS)


def relevance(features):
    return sum(table[value] for table, value in zip(TABLES, features))


def make_group(rnd, group_size, profile):
    docs = []
    for _ in range(group_size):
        values = []
        for width in WIDTHS:
            if profile == "skew":
                pick = int(rnd.triangular(0, width - 1, 0))
            elif profile == "flat":
                pick = int(rnd.triangular(0, width - 1, width - 1))
            else:
                pick = rnd.randrange(width)
            values.append(max(0, min(width - 1, pick)))
        if profile == "constant":
            values[6] = 0
            values[7] = 0
        docs.append(values)
    scores = [relevance(doc) for doc in docs]
    order = sorted(range(group_size), key=lambda i: (-scores[i], i))
    return docs, order


def make_workload(seed, groups, group_size, profile, query_groups=24):
    rnd = random.Random(seed)
    samples = []
    for _ in range(groups):
        docs, _ = make_group(rnd, group_size, profile)
        for doc in docs:
            samples.append({"features": doc, "relevance": relevance(doc)})
    queries, truth = [], []
    for _ in range(query_groups):
        docs, order = make_group(rnd, group_size, profile)
        queries.append(docs)
        truth.append(order[0])
    return {"samples": samples, "queries": queries, "truth": truth}


def cells_of(features):
    out, base = [], 0
    for value, width in zip(features, WIDTHS):
        slot = max(0, min(width - 1, int(value)))
        out.append(base + slot)
        base += width
    return out


def solve(matrix, target):
    n = len(target)
    rows = [list(matrix[i]) + [target[i]] for i in range(n)]
    for col in range(n):
        pivot = col
        best = abs(rows[col][col])
        for row in range(col + 1, n):
            if abs(rows[row][col]) > best:
                best = abs(rows[row][col])
                pivot = row
        rows[col], rows[pivot] = rows[pivot], rows[col]
        lead = rows[col][col]
        if abs(lead) < 1e-12:
            continue
        inv = 1.0 / lead
        for j in range(col, n + 1):
            rows[col][j] *= inv
        for row in range(n):
            if row == col:
                continue
            f = rows[row][col]
            if f == 0.0:
                continue
            for j in range(col, n + 1):
                rows[row][j] -= f * rows[col][j]
    return [rows[i][n] for i in range(n)]


def fit_weights(samples, ridge):
    gram = [[0.0] * DIM for _ in range(DIM)]
    moment = [0.0] * DIM
    for item in samples:
        cs = cells_of(item["features"])
        v = float(item["relevance"])
        for i in cs:
            moment[i] += v
            line = gram[i]
            for j in cs:
                line[j] += 1.0
    for i in range(DIM):
        gram[i][i] += ridge
    return solve(gram, moment)


def predict(weights, queries, unit=None):
    if unit is not None:
        weights = [max(-32768, min(32767, round(w / unit))) * unit
                   for w in weights]
    preds, ties = [], 0
    for group in queries:
        best_i, best_v = 0, None
        scored = []
        for idx, feats in enumerate(group):
            v = sum(weights[c] for c in cells_of(feats))
            scored.append(v)
            if best_v is None or v > best_v:
                best_v, best_i = v, idx
        preds.append(best_i)
        top = max(scored)
        if sum(1 for v in scored if v == top) > 1:
            ties += 1
    return preds, ties


def run_case(seed, groups, gsize, profile, ridge, unit):
    wl = make_workload(seed, groups, gsize, profile)
    w = fit_weights(wl["samples"], ridge)
    # exact (unquantized) accuracy
    p_exact, ties = predict(w, wl["queries"])
    q_exact = sum(a == b for a, b in zip(p_exact, wl["truth"])) / len(wl["truth"])
    # quantized accuracy
    p_q, _ = predict(w, wl["queries"], unit)
    q_q = sum(a == b for a, b in zip(p_q, wl["truth"])) / len(wl["truth"])
    max_abs = max(abs(x) for x in w)
    return q_exact, q_q, ties, len(wl["truth"]), max_abs


CASES = [
    ("baseline", 1201, 60, 8, "base"),
    ("wide", 1202, 52, 12, "base"),
    ("skew", 1203, 45, 6, "skew"),
    ("constant", 1204, 70, 8, "constant"),
    ("many", 1205, 85, 8, "base"),
]

def _main():
    for ridge in (0.01, 1e-4, 1e-6):
        for unit in (0.001, 0.0005, 0.0002):
            print(f"--- ridge={ridge:g} unit={unit:g} ---")
            for name, seed, groups, gsize, prof in CASES:
                qe, qq, ties, nq, mx = run_case(seed, groups, gsize, prof, ridge, unit)
                print(f"  {name:9s} exact={qe:.4f} quant={qq:.4f} "
                      f"tie_groups={ties:2d}/{nq} max|w|={mx:.3f}")


if __name__ == "__main__":
    _main()
