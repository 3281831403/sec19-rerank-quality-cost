"""Print the quality and the artifact size of the current reranker build.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import rerankcost as mod

QUALITY_MIN = 0.90
SIZE_MAX = 300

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

PROFILES = {
    "small": dict(features=5, groups=60, group_size=8, queries=24),
    "large": dict(features=14, groups=80, group_size=10, queries=24),
}


def make_workload(seed, features, groups, group_size, queries):
    rnd = random.Random(seed)
    widths = WIDTHS[:features]
    tables = TABLES[:features]

    def make_doc():
        return [rnd.randrange(width) for width in widths]

    def relevance(doc):
        return sum(table[value] for table, value in zip(tables, doc))

    samples = []
    for _ in range(groups):
        docs = [make_doc() for _ in range(group_size)]
        scores = [relevance(doc) for doc in docs]
        order = sorted(range(group_size), key=lambda i: (-scores[i], i))
        keep = set(order[:3])
        for index, doc in enumerate(docs):
            samples.append({"features": doc, "relevance": relevance(doc)})
    query_groups = []
    truth = []
    for _ in range(queries):
        docs = [make_doc() for _ in range(group_size)]
        scores = [relevance(doc) for doc in docs]
        query_groups.append(docs)
        truth.append(max(range(group_size), key=lambda i: (scores[i], -i)))
    return {"samples": samples, "queries": query_groups, "truth": truth}


def run(scale):
    config = PROFILES[scale]
    workload = make_workload(2024, **config)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    preds = mod.score(mod.deserialize(data), workload["queries"])
    hits = sum(1 for guess, best in zip(preds, workload["truth"]) if guess == best)
    quality = hits / len(workload["truth"])
    print(f"scale={scale} features={config['features']} queries={config['queries']}")
    print(f"quality={quality:.4f} (floor {QUALITY_MIN})")
    print(f"size={len(data)} bytes (ceiling {SIZE_MAX})")
    print("quality_ok=", quality >= QUALITY_MIN)
    print("size_ok=", len(data) <= SIZE_MAX)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=sorted(PROFILES), default="small")
    args = parser.parse_args()
    run(args.scale)


if __name__ == "__main__":
    main()
