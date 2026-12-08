"""Public acceptance tests for sec19-rerank-quality-cost.

Every test builds its own deterministic reranking workload, fits the weight
table, serializes it, restores it and reranks unseen candidate groups through
the restored copy.  Each test then asserts the two objectives together: the
top-1 accuracy floor and the serialized size ceiling.
"""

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


def make_workload(seed, groups=60, group_size=8, profile="base", query_groups=24):
    rnd = random.Random(seed)
    samples = []
    for _ in range(groups):
        docs, _ = make_group(rnd, group_size, profile)
        for doc in docs:
            samples.append({"features": doc, "relevance": relevance(doc)})
    queries = []
    truth = []
    for _ in range(query_groups):
        docs, order = make_group(rnd, group_size, profile)
        queries.append(docs)
        truth.append(order[0])
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth):
    hits = sum(1 for guess, best in zip(preds, truth) if guess == best)
    return hits / len(truth)


def evaluate(seed, **kwargs):
    workload = make_workload(seed, **kwargs)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    assert len(preds) == len(workload["queries"]), "score must answer every query"
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, **kwargs):
    quality, size = evaluate(seed, **kwargs)
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN} for seed {seed}"
    assert size <= SIZE_MAX, f"size {size} above {SIZE_MAX} for seed {seed}"


def test_balanced_rerank_baseline():
    assert_balanced(1201, groups=60, group_size=8)


def test_wide_candidate_groups():
    assert_balanced(1202, groups=52, group_size=12)


def test_skewed_value_distribution():
    assert_balanced(1203, groups=45, group_size=6, profile="skew")


def test_deterministic_roundtrip():
    workload = make_workload(1204, groups=70, group_size=8, profile="constant")
    first = mod.fit(workload["samples"])
    second = mod.fit(workload["samples"])
    data_first = mod.serialize(first)
    data_second = mod.serialize(second)
    assert data_first == data_second, "serialization must be deterministic"
    preds = mod.score(mod.deserialize(data_first), workload["queries"])
    again = mod.score(mod.deserialize(data_second), workload["queries"])
    assert preds == again, "restored model must rerank identically"
    quality = quality_of(preds, workload["truth"])
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN}"
    assert len(data_first) <= SIZE_MAX, f"size {len(data_first)} above {SIZE_MAX}"


def test_many_training_groups():
    assert_balanced(1205, groups=85, group_size=8)