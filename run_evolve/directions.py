"""Remove the span of other speakers from each audio-ablation direction."""

import torch


def decorrelate_speaker_directions(deltas):
    keys = sorted(deltas)
    if len(keys) <= 1:
        return deltas, {int(k): 1.0 for k in keys}
    flat = {k: deltas[k].detach().float().flatten() for k in keys}
    out, ratios = {}, {}
    for key in keys:
        # Only the small speaker-by-speaker Gram matrix is factorized; no large
        # pixel-by-pixel projector is constructed. Dependent directions are safe.
        others = torch.stack([flat[k] for k in keys if k != key])
        others = others / others.norm(dim=1, keepdim=True).clamp_min(1e-12)
        gram = others @ others.T
        coefficients = torch.linalg.pinv(gram, hermitian=True, rtol=1e-6) @ (
            others @ flat[key]
        )
        residual = flat[key] - coefficients @ others
        ratio = float(residual.norm() / flat[key].norm().clamp_min(1e-12))
        if ratio < 1e-6:
            residual = torch.zeros_like(residual)
            ratio = 0.0
        out[key] = residual.reshape_as(deltas[key]).to(deltas[key].dtype).detach()
        ratios[int(key)] = ratio
    return out, ratios
