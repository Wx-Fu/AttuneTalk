"""Convert session ASR evidence into per-video EasyCom binding inputs."""

import json
import math
from pathlib import Path


def split_session_evidence(payload):
    offsets = payload.get("clip_offsets")
    if not offsets:
        raise ValueError("Session evidence requires clip_offsets from audio extraction")
    total = float(payload["session_duration"])
    ordered = sorted(offsets.items(), key=lambda item: float(item[1]))
    if not math.isfinite(total) or total <= 0:
        raise ValueError("Invalid session duration")
    output = {}
    for index, (stem, offset) in enumerate(ordered):
        start = float(offset)
        end = float(ordered[index + 1][1]) if index + 1 < len(ordered) else total
        if not 0 <= start < end <= total:
            raise ValueError("Invalid clip offsets")

        def localize(segment):
            a, b = max(start, float(segment["start"])), min(end, float(segment["end"]))
            return (
                {
                    **segment,
                    "speaker": str(segment["speaker"]),
                    "start": round(a - start, 6),
                    "end": round(b - start, 6),
                }
                if a < b
                else None
            )

        diar = [
            local
            for segment in payload.get("diar", [])
            if (local := localize(segment)) is not None
        ]
        segments = []
        for segment in payload.get("segments", []):
            local = localize(segment)
            if local is None:
                continue
            if segment.get("words"):
                words = [
                    w
                    for w in segment["words"]
                    if "start" in w
                    and "end" in w
                    and start <= (float(w["start"]) + float(w["end"])) / 2 < end
                ]
                if not words:
                    continue
                local["words"] = [
                    {
                        **w,
                        "start": max(0.0, float(w["start"]) - start),
                        "end": min(end - start, float(w["end"]) - start),
                    }
                    for w in words
                ]
                local["text"] = " ".join(
                    w.get("word", "").strip() for w in words
                ).strip()
            segments.append(local)
        sids = sorted({s["speaker"] for s in diar})
        name = f"{payload['name']}__{stem}"
        output[name] = dict(
            name=name,
            speakers=sids,
            diar=diar,
            segments=segments,
            evidence_source="asr",
            duration=round(end - start, 6),
        )
    return output


def export_easycom_clips(session_root, output_root):
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    written = []
    for path in sorted(Path(session_root).rglob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not payload.get("clip_offsets"):
            continue
        for name, clip in split_session_evidence(payload).items():
            target = output_root / f"{name}.json"
            if target.exists():
                previous = json.loads(target.read_text(encoding="utf-8"))
                # Preserve captions only if the exact evidence they describe is unchanged.
                if (
                    previous.get("diar") == clip["diar"]
                    and previous.get("segments") == clip["segments"]
                ):
                    if "audio_captions" in previous:
                        clip["audio_captions"] = previous["audio_captions"]
            target.write_text(
                json.dumps(clip, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            written.append(name)
    return written
