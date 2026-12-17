"""Classical cross-check in the model's original column order, independent of the search."""
import hashlib
import struct
from collections import defaultdict

from qsv import read_model


def reference_digest(rows):
    """Fingerprint the best score, state, sparse work and tie status in input order."""
    digest = hashlib.sha256()
    for row in rows:
        digest.update(struct.pack('>dQII?', float(row['best']), int(row['k']),
                                  int(row['edges']), int(row['scores']), int(row['ties'])))
    return digest.hexdigest()


def classical_results(path, pairs):
    model = read_model(path)

    def nonempty(col):
        return [entry for entry in col['values'] if entry is not None] if col else []

    priors = dict(nonempty(model['P0']))
    transitions = {item[0]: nonempty(item[1]) for item in model['A']['vectors'] if item}
    emissions = [nonempty(col) for col in model['B']['vectors']]
    rows = []
    for x, y, _ in pairs:
        left = {i: priors[i] * b for i, b in emissions[x] if priors[i]}
        per_dest = defaultdict(float)
        edges = valid = 0
        for j, b in emissions[y]:
            incoming = transitions.get(j, ())
            edges += len(incoming)
            for i, a in incoming:
                if i in left:
                    valid += 1
                    per_dest[j] = max(per_dest[j], left[i] * a * b)
        best = max(per_dest.values(), default=0)  # Preserve the original integer zero in CSV.
        winners = [k for k, value in per_dest.items() if value == best]
        rows.append(dict(best=best, k=winners[0] if winners else 0, edges=edges,
                         scores=valid, ties=int(len(winners) > 1)))
    return rows
