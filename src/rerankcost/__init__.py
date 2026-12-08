"""Pairwise reranker over categorical document features (initial build).

The weight table is a fixed size associative table: the first thirty two cells
seen during training get a slot, and the table is stored as signed 16 bit
integers behind one shared scale.  Documents that only touch a handful of cells
are covered completely by the table.
"""

import struct

WIDTHS = (4, 8, 5, 10, 2, 8, 2, 2, 4, 5, 6, 3, 5, 4)
DIM = sum(WIDTHS)
_MAGIC = b"RC1"
_CAPACITY = 32
_RIDGE = 0.01
_UNIT = 0.001


def _cells(features):
    cells = []
    base = 0
    for value, width in zip(features, WIDTHS):
        slot = int(value)
        if slot < 0:
            slot = 0
        elif slot >= width:
            slot = width - 1
        cells.append(base + slot)
        base += width
    return cells


def _solve(matrix, target):
    n = len(target)
    rows = [list(matrix[i]) + [target[i]] for i in range(n)]
    for col in range(n):
        pivot = col
        best = abs(rows[col][col])
        for row in range(col + 1, n):
            probe = abs(rows[row][col])
            if probe > best:
                best = probe
                pivot = row
        rows[col], rows[pivot] = rows[pivot], rows[col]
        lead = rows[col][col]
        if abs(lead) < 1e-12:
            continue
        inverse = 1.0 / lead
        for j in range(col, n + 1):
            rows[col][j] *= inverse
        for row in range(n):
            if row == col:
                continue
            factor = rows[row][col]
            if factor == 0.0:
                continue
            source = rows[col]
            host = rows[row]
            for j in range(col, n + 1):
                host[j] -= factor * source[j]
    return [rows[i][n] for i in range(n)]


def fit(samples):
    gram = [[0.0] * DIM for _ in range(DIM)]
    moment = [0.0] * DIM
    order = []
    marked = set()
    for item in samples:
        cells = _cells(item["features"])
        value = float(item["relevance"])
        for i in cells:
            moment[i] += value
            line = gram[i]
            for j in cells:
                line[j] += 1.0
            if i not in marked:
                marked.add(i)
                order.append(i)
    for i in range(DIM):
        gram[i][i] += _RIDGE
    weights = _solve(gram, moment)
    keep = order[:_CAPACITY]
    entries = [(cell, int(round(weights[cell] / _UNIT))) for cell in keep]
    return {"entries": entries}


def score(model, queries):
    weights = [0.0] * DIM
    for cell, unit in model["entries"]:
        weights[cell] = unit * _UNIT
    out = []
    for group in queries:
        best_index = 0
        best_value = None
        for index, features in enumerate(group):
            value = 0.0
            for cell in _cells(features):
                value += weights[cell]
            if best_value is None or value > best_value:
                best_value = value
                best_index = index
        out.append(best_index)
    return out


def serialize(model):
    entries = model["entries"]
    body = b"".join(struct.pack(">Bh", cell, unit) for cell, unit in entries)
    return _MAGIC + struct.pack(">H", len(entries)) + body


def deserialize(data):
    if not data.startswith(_MAGIC):
        raise ValueError("unsupported reranker artifact")
    count = struct.unpack(">H", data[len(_MAGIC):len(_MAGIC) + 2])[0]
    start = len(_MAGIC) + 2
    entries = []
    for index in range(count):
        cell, unit = struct.unpack(">Bh", data[start + index * 3:start + (index + 1) * 3])
        entries.append((cell, unit))
    return {"entries": entries}