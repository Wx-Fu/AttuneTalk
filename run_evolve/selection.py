"""Camera-ready Eq. (8): maximize the preview reward subject to hard limits."""

import math


def accept_preview(
    candidate, base, step_frac, *, noise_ratio=1.2, noise_eps=0.01, shift_max=0.06
):
    score, base_score = float(candidate["score"]), float(base["score"])
    gain = score - base_score
    candidate["relative_score"] = gain
    if not math.isfinite(score) or not math.isfinite(base_score) or gain <= 0:
        return False, "reward"
    limits = (
        (
            "visual_noise",
            base.get("visual_noise", 0.0) * noise_ratio + noise_eps,
            "noise",
        ),
        ("visual_shift", shift_max, "shift"),
        (
            "velocity_rel_norm",
            0.020 if step_frac < 0.55 else 0.012,
            "velocity_rel_norm",
        ),
        ("velocity_nonmouth_ratio", 0.35, "nonmouth_velocity"),
    )
    for key, limit, reason in limits:
        value = float(candidate.get(key, 0.0))
        if not math.isfinite(value) or value > limit:
            return False, reason
    cosine = float(candidate.get("velocity_cos", 1.0))
    if not math.isfinite(cosine) or cosine < 0.995:
        return False, "velocity_cos"
    if step_frac > 0.65:
        jitter = float(candidate.get("temporal_jitter", 0.0))
        if (
            not math.isfinite(jitter)
            or jitter > base.get("temporal_jitter", 0.0) + 0.01
        ):
            return False, "late_jitter"
    # Binding terms already enter Eq. (5). Do not impose separate monotonicity
    # or subtract another soft velocity penalty from the selection objective.
    return True, None


def select_preview_branch(scored):
    accepted = [
        item
        for item in scored
        if item[3].get("accept") and math.isfinite(float(item[0]))
    ]
    if not accepted:
        raise ValueError("No finite admissible preview, including the base branch")
    return max(accepted, key=lambda item: item[0])
