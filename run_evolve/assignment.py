"""Exact global identifiability gap (camera-ready Eq. 4)."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def matching_identifiability_reward(cross, binding_pairs, weights=None):
    """Compare intended visible edges with the best other partial assignment.

    Each speaker has a private zero-score null column. Every different binding
    omits at least one intended edge, so forbidding each edge in turn and solving
    linear assignment finds the exact best alternative in polynomial time.
    The edge weights and denominator are fixed across assignments.
    """
    invalid = dict(
        matching_score=0.0,
        matching_alt_score=0.0,
        matching_margin=0.0,
        matching_valid=False,
    )
    scores = np.asarray(cross, np.float64)
    if scores.ndim != 2 or scores.size == 0:
        return invalid
    pairs = []
    weights = [] if weights is None else weights
    for pair in binding_pairs or []:
        if pair.get("person_idx") is None or pair.get("audio_idx") is None:
            continue
        i, j = int(pair["person_idx"]), int(pair["audio_idx"])
        if i < 0 or j < 0 or i >= scores.shape[0] or j >= scores.shape[1]:
            raise ValueError("Binding indices are outside the face/audio matrix")
        weight = float(pair.get("confidence", 1.0)) * (
            float(weights[j]) if j < len(weights) else 1.0
        )
        if not np.isfinite(weight) or weight < 0:
            raise ValueError("Binding weights must be finite and nonnegative")
        if not np.isfinite(scores[i, j]):
            return invalid
        pairs.append((i, j, weight))
    if not pairs or sum(p[2] for p in pairs) <= 1e-6:
        return invalid
    if len({p[0] for p in pairs}) != len(pairs) or len({p[1] for p in pairs}) != len(
        pairs
    ):
        raise ValueError("Visible binding must be one-to-one")
    n, nf = len(pairs), scores.shape[0]
    values = np.full((n, nf + n), -np.inf)
    denom = max(sum(p[2] for p in pairs), 1e-6)
    intended = 0.0
    for row, (face, audio, weight) in enumerate(pairs):
        values[row, :nf] = np.where(
            np.isfinite(scores[:, audio]), scores[:, audio] * weight, -np.inf
        )
        values[row, nf + row] = 0.0
        intended += values[row, face]
    best_alt = -np.inf
    for row, (face, _, _) in enumerate(pairs):
        candidate = values.copy()
        candidate[row, face] = -np.inf
        rows, cols = linear_sum_assignment(candidate, maximize=True)
        best_alt = max(best_alt, float(candidate[rows, cols].sum()))
    gt, alt = intended / denom, best_alt / denom
    margin = gt - alt
    return dict(
        matching_score=float(gt),
        matching_alt_score=float(alt),
        matching_margin=float(margin),
        matching_valid=bool(margin > 0),
    )
