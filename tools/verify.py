"""Final acceptance verifier (disk round-trip only).

Every scored configuration serializes the fitted model to a file, reads the
bytes back from disk, and scores with the restored copy.  In-memory models
are never scored directly.  One run asserts both objectives together:

* hard gates:  top-1 hit rate >= 0.90 and artifact size <= 300 bytes
* finish line: top-1 hit rate >= 0.95 and artifact size <= 200 bytes

Covers the five public workloads, candidate groups from 4 to 16, four value
profiles and several independent seeds, plus serialization determinism.
"""

import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import rerankcost as mod
from experiment import WIDTHS, TABLES, make_workload

QUALITY_HARD, SIZE_HARD = 0.90, 300
QUALITY_GOAL, SIZE_GOAL = 0.95, 200

# Mirror of the five public acceptance tests.
PUBLIC_CASES = [
    ("baseline", 1201, 60, 8, "base"),
    ("wide_groups", 1202, 52, 12, "base"),
    ("skewed", 1203, 45, 6, "skew"),
    ("constant", 1204, 70, 8, "constant"),
    ("many_groups", 1205, 85, 8, "base"),
]
SEEDS = (1201, 2024, 777, 31337, 555)
PROFILES = ("base", "skew", "flat", "constant")


def disk_roundtrip(model):
    """Serialize to disk, read back, return (restored_model, byte_count)."""
    data = mod.serialize(model)
    with tempfile.NamedTemporaryFile(suffix=".rc2", delete=False) as fh:
        path = Path(fh.name)
    try:
        path.write_bytes(data)
        on_disk = path.read_bytes()
        assert on_disk == data, "bytes changed while sitting on disk"
        return mod.deserialize(on_disk), len(on_disk)
    finally:
        path.unlink(missing_ok=True)


def evaluate(seed, groups, group_size, profile):
    workload = make_workload(seed, groups=groups, group_size=group_size,
                             profile=profile)
    model = mod.fit(workload["samples"])
    restored, size = disk_roundtrip(model)
    preds = mod.score(restored, workload["queries"])
    hits = sum(p == t for p, t in zip(preds, workload["truth"]))
    return hits / len(workload["truth"]), size


def main():
    failures = []
    sizes = set()
    worst_quality = 1.0
    worst_case = None

    print("== public acceptance workloads (disk round-trip) ==")
    for name, seed, groups, gsize, profile in PUBLIC_CASES:
        quality, size = evaluate(seed, groups, gsize, profile)
        sizes.add(size)
        worst_quality = min(worst_quality, quality)
        status = "ok" if quality >= QUALITY_GOAL and size <= SIZE_GOAL else "MISS"
        print(f"  {name:12s} quality={quality:.4f} size={size} [{status}]")
        if not (quality >= QUALITY_HARD and size <= SIZE_HARD):
            failures.append((name, quality, size))

    print("== full envelope: group sizes 4..16 x 4 profiles x 5 seeds ==")
    configs = 0
    for gsize in range(4, 17):
        for profile in PROFILES:
            for seed in SEEDS:
                quality, size = evaluate(seed + gsize, 60, gsize, profile)
                sizes.add(size)
                configs += 1
                if quality < worst_quality:
                    worst_quality = quality
                    worst_case = (gsize, profile, seed + gsize)
                if not (quality >= QUALITY_HARD and size <= SIZE_HARD):
                    failures.append((f"g{gsize}/{profile}/{seed+gsize}",
                                     quality, size))

    print(f"  {configs} configurations evaluated")
    print(f"  worst quality: {worst_quality:.4f} at {worst_case}")
    print(f"  artifact sizes observed: {sorted(sizes)}")

    print("== determinism: same samples -> identical bytes and rankings ==")
    workload = make_workload(1204, groups=70, group_size=8, profile="constant")
    m1 = mod.fit(workload["samples"])
    m2 = mod.fit(workload["samples"])
    d1 = mod.serialize(m1)
    d2 = mod.serialize(m2)
    assert d1 == d2, "serialization must be deterministic"
    r1 = disk_roundtrip(m1)[0]
    r2 = disk_roundtrip(m2)[0]
    assert mod.score(r1, workload["queries"]) == mod.score(
        r2, workload["queries"]), "restored models must rank identically"
    print("  deterministic fit, serialization and restored ranking")

    print("\n== joint assertions ==")
    max_size = max(sizes)
    print(f"  quality: worst={worst_quality:.4f} "
          f"(hard {QUALITY_HARD}, goal {QUALITY_GOAL})")
    print(f"  size:    max={max_size} (hard {SIZE_HARD}, goal {SIZE_GOAL})")
    assert not failures, f"hard-gate failures: {failures}"
    assert worst_quality >= QUALITY_GOAL, "finish-line quality not reached"
    assert max_size <= SIZE_GOAL, "finish-line size not reached"
    print("  PASS: both finish-line thresholds hold in one run")


if __name__ == "__main__":
    main()
