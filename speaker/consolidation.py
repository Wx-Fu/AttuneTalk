"""Consolidate diarization fragments using voice evidence and turn timing."""

import numpy as np


def consolidate_speaker_ids(diar, embeddings, cosine_threshold=0.90):
    if not 0 <= cosine_threshold <= 1:
        raise ValueError("Voice merge threshold must be in [0, 1]")
    first = {}
    for segment in diar:
        sid = str(segment["speaker"])
        first[sid] = min(first.get(sid, float("inf")), float(segment["start"]))
    ids = sorted(first, key=lambda sid: (first[sid], sid))
    groups = [{sid} for sid in ids]
    vectors = {}
    for sid, vector in embeddings.items():
        v = np.asarray(vector, np.float64).reshape(-1)
        if np.isfinite(v).all() and np.linalg.norm(v) > 0:
            vectors[str(sid)] = v / np.linalg.norm(v)

    def compatible(a, b):
        if a not in vectors or b not in vectors:
            return False
        if (
            vectors[a].shape != vectors[b].shape
            or float(vectors[a] @ vectors[b]) < cosine_threshold
        ):
            return False
        # Different IDs speaking simultaneously cannot be fragments of one voice.
        return not any(
            max(float(x["start"]), float(y["start"]))
            < min(float(x["end"]), float(y["end"]))
            for x in diar
            if str(x["speaker"]) == a
            for y in diar
            if str(y["speaker"]) == b
        )

    edges = sorted(
        (
            (float(vectors[a] @ vectors[b]), a, b)
            for i, a in enumerate(ids)
            for b in ids[i + 1 :]
            if compatible(a, b)
        ),
        reverse=True,
    )
    for _, a, b in edges:
        ga = next(group for group in groups if a in group)
        gb = next(group for group in groups if b in group)
        if ga is gb:
            continue
        # Complete-link prevents chains of marginally similar voices merging.
        if all(compatible(x, y) for x in ga for y in gb):
            ga.update(gb)
            groups.remove(gb)
    aliases = {}
    for group in groups:
        canonical = min(group, key=lambda sid: (first[sid], sid))
        aliases.update({sid: canonical for sid in group})
    result = []
    for segment in diar:
        sid = str(segment["speaker"])
        result.append(
            {
                **segment,
                "speaker": aliases[sid],
                "original_speaker": str(segment.get("original_speaker", sid)),
            }
        )
    return result, aliases
