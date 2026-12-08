"""Compact additive reranker over categorical document features.

The relevance of a document is modeled as the sum of one learned weight per
feature value.  Each feature owns a fixed ``width``-sized block of cells, so
the whole model is a dense vector of ``DIM = sum(WIDTHS)`` weights.

Design notes
------------
* Fitting is ridge regression on the one-hot cell indicators.  With 14
  features the model has 68 cells; a dense table covers every value instead
  of truncating to a fixed slot budget, which is what made the initial
  sparse build miss half the weight table.
* The serialized artifact is a dense signed-16 table in canonical cell
  order.  Because cell position implies the cell id, no per-entry index
  bytes are needed: 5 header bytes + 68 * 2 = 141 bytes, inside both the
  300 byte hard ceiling and the 200 byte stretch goal.
* All cells share one quantization scale (_UNIT).  The worst per-doc
  quantization error is 14 * _UNIT / 2 = 0.0014, well below the 0.01
  minimum gap between two distinct true relevance values.
"""

import struct

WIDTHS = (4, 8, 5, 10, 2, 8, 2, 2, 4, 5, 6, 3, 5, 4)
DIM = sum(WIDTHS)
_MAGIC = b"RC2"
_RIDGE = 1e-6
_UNIT = 0.0002
_INT16_MIN = -32768
_INT16_MAX = 32767


def _cells(features):
    """Map a feature tuple to its dense cell indices."""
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
    """Gauss-Jordan elimination with partial pivoting."""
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
    """Fit the dense weight table with ridge-regularized normal equations."""
    gram = [[0.0] * DIM for _ in range(DIM)]
    moment = [0.0] * DIM
    for item in samples:
        cells = _cells(item["features"])
        value = float(item["relevance"])
        for i in cells:
            moment[i] += value
            line = gram[i]
            for j in cells:
                line[j] += 1.0
    for i in range(DIM):
        gram[i][i] += _RIDGE
    weights = _solve(gram, moment)
    table = [0] * DIM
    for i, weight in enumerate(weights):
        quantized = int(round(weight / _UNIT))
        if quantized < _INT16_MIN:
            quantized = _INT16_MIN
        elif quantized > _INT16_MAX:
            quantized = _INT16_MAX
        table[i] = quantized
    return {"table": table}


def score(model, queries):
    """Return the index of the top-ranked document for each query group."""
    units = model["table"]
    out = []
    for group in queries:
        best_index = 0
        best_value = None
        for index, features in enumerate(group):
            value = 0.0
            for cell in _cells(features):
                value += units[cell] * _UNIT
            if best_value is None or value > best_value:
                best_value = value
                best_index = index
        out.append(best_index)
    return out


def serialize(model):
    """Dense int16 table in canonical cell order: magic + count + values."""
    table = model["table"]
    if len(table) != DIM:
        raise ValueError("weight table must contain exactly DIM cells")
    body = struct.pack(">" + "h" * DIM, *table)
    return _MAGIC + struct.pack(">H", DIM) + body


def deserialize(data):
    if not data.startswith(_MAGIC):
        raise ValueError("unsupported reranker artifact")
    count = struct.unpack(">H", data[len(_MAGIC):len(_MAGIC) + 2])[0]
    if count != DIM:
        raise ValueError("unexpected weight table size")
    start = len(_MAGIC) + 2
    if len(data) != start + DIM * 2:
        raise ValueError("corrupt reranker artifact")
    table = list(struct.unpack(">" + "h" * DIM, data[start:start + DIM * 2]))
    return {"table": table}
