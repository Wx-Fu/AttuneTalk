import itertools

import numpy as np
import pytest

from run_evolve.assignment import matching_identifiability_reward


def exhaustive(scores, pairs, weights):
    nf = scores.shape[0]
    intended = tuple(p["person_idx"] for p in pairs)
    w = np.array([p.get("confidence", 1.0) * weights[p["audio_idx"]] for p in pairs])
    w /= w.sum()

    def score(assignment):
        return sum(
            w[k] * scores[i, p["audio_idx"]] if i is not None else 0
            for k, (i, p) in enumerate(zip(assignment, pairs))
        )

    alternatives = []
    for assignment in itertools.product([*range(nf), None], repeat=len(pairs)):
        visible = [i for i in assignment if i is not None]
        if assignment != intended and len(visible) == len(set(visible)):
            alternatives.append(score(assignment))
    return score(intended), max(alternatives)


@pytest.mark.parametrize("nf,ns", [(1, 1), (2, 1), (2, 2), (3, 2), (3, 3), (4, 3)])
def test_exact_gap_matches_exhaustive_search(nf, ns):
    rng = np.random.default_rng(310)
    for _ in range(30):
        scores = rng.uniform(-1, 2, size=(nf, ns))
        order = rng.permutation(nf)[:ns]
        pairs = [
            dict(
                person_idx=int(order[j]),
                audio_idx=j,
                confidence=float(rng.uniform(0.1, 1)),
            )
            for j in range(ns)
        ]
        weights = rng.uniform(0.1, 1, ns)
        expected, alternative = exhaustive(scores, pairs, weights)
        actual = matching_identifiability_reward(scores, pairs, weights)
        assert actual["matching_score"] == pytest.approx(expected)
        assert actual["matching_alt_score"] == pytest.approx(alternative)
        assert actual["matching_margin"] == pytest.approx(expected - alternative)


def test_missing_active_edge_cannot_be_dropped_from_the_plan():
    scores = [[1, 0], [0, np.nan]]
    pairs = [dict(person_idx=i, audio_idx=i) for i in range(2)]
    assert not matching_identifiability_reward(scores, pairs)["matching_valid"]


def test_large_group_has_exact_multi_speaker_alternative():
    scores = np.eye(10)
    # A three-way cycle is better than every intended edge.
    scores[1, 0] = scores[2, 1] = scores[0, 2] = 2
    pairs = [dict(person_idx=i, audio_idx=i) for i in range(10)]
    result = matching_identifiability_reward(scores, pairs)
    assert result["matching_alt_score"] == pytest.approx(1.3)
    assert result["matching_margin"] == pytest.approx(-0.3)


def test_negative_and_duplicate_indices_are_rejected():
    with pytest.raises(ValueError):
        matching_identifiability_reward([[1]], [dict(person_idx=-1, audio_idx=0)])
    with pytest.raises(ValueError):
        matching_identifiability_reward(
            [[1, 1]], [dict(person_idx=0, audio_idx=i) for i in range(2)]
        )


def test_zero_weight_pairs_remain_in_the_alternative_assignment_set():
    pairs = [dict(person_idx=0, audio_idx=0), dict(person_idx=1, audio_idx=1)]
    scores = np.eye(2)
    weights = [1.0, 0.0]
    intended, alternative = exhaustive(scores, pairs, weights)
    result = matching_identifiability_reward(scores, pairs, weights)
    assert result["matching_margin"] == pytest.approx(intended - alternative)
    assert result["matching_margin"] == 0
