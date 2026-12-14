"""
pipeline.py - ASR + speaker diarization (single-GPU and multi-GPU)

Sources:
  easycom  - EasyCom dataset (session of clips)
  hq       - HQ-OpenHumanVid (per-video)

Single GPU:
  python pipeline.py --source easycom --session Session_1 [--test 3] [--check]
  python pipeline.py --source hq [--test 5] --device cuda:0

Multi GPU (8 GPUs, 2 prefetch threads each):
  python pipeline.py --source hq --workers 8 --prefetch 2
  python pipeline.py --source easycom --workers 4   # distributes all sessions
"""

import argparse
import json
import os
import queue
import sys
import threading
from pathlib import Path

import av
import numpy as np
import soundfile as sf
import yaml

SCRIPT_DIR = Path(__file__).parent
DIARIZEN_DIR = Path(
    os.environ.get("ATTUNETALK_DIARIZEN_ROOT", SCRIPT_DIR.parent / "DiariZen")
)
EASYCOM_FPS = 20.0


# Config


def load_config(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    m = Path(cfg["models_dir"])
    cfg["_diarizen_hub"] = str(m / cfg["diarizen"]["model_dir"])
    cfg["_embedding_model"] = str(
        m / cfg["diarizen"]["embedding_model_dir"] / "pytorch_model.bin"
    )
    cfg["_whisper_dir"] = str(m / cfg["whisperx"]["model_dir"])
    cfg["_align_dir"] = str(m / cfg["align"]["model_dir"])
    return cfg


# Audio extraction (CPU)


def _decode_pyav(path: Path, sr: int) -> np.ndarray:
    container = av.open(str(path))
    stream = next(s for s in container.streams if s.type == "audio")
    resampler = av.AudioResampler(format="fltp", layout="mono", rate=sr)
    chunks = []
    for packet in container.demux(stream):
        for frame in packet.decode():
            frame.pts = None
            for rf in resampler.resample(frame):
                chunks.append(rf.to_ndarray()[0])
    for rf in resampler.resample(None):
        chunks.append(rf.to_ndarray()[0])
    container.close()
    return np.concatenate(chunks).astype(np.float32)


def extract_session(
    session_dir: Path, out_wav: str, sr: int, max_clips: int = 0
) -> dict:
    """Concatenate session clips into a WAV file. Returns {clip_stem: start_sec}."""
    clips = sorted(session_dir.glob("*.mp4"))
    if max_clips > 0:
        clips = clips[:max_clips]
    if not clips:
        raise FileNotFoundError(f"No mp4 in {session_dir}")
    chunks, offsets = [], {}
    for clip in clips:
        offsets[clip.stem] = sum(len(c) for c in chunks) / sr
        chunks.append(_decode_pyav(clip, sr))
    audio = np.concatenate(chunks)
    sf.write(out_wav, audio, sr, subtype="PCM_16")
    return offsets


def extract_single(video_path: Path, out_wav: str, sr: int) -> float:
    audio = _decode_pyav(video_path, sr)
    sf.write(out_wav, audio, sr, subtype="PCM_16")
    return len(audio) / sr


# Model loading


def load_models(cfg: dict, device: str) -> dict:
    sys.path.insert(0, str(DIARIZEN_DIR))
    import whisperx
    from diarizen.pipelines.inference import DiariZenPipeline

    print(f"[{device}] Loading DiariZen...")
    diar = DiariZenPipeline(
        diarizen_hub=Path(cfg["_diarizen_hub"]),
        embedding_model=cfg["_embedding_model"],
    )

    print(f"[{device}] Loading Faster-Whisper (no VAD)...")
    if ":" in device:
        wx_device, wx_idx = device.split(":")
        wx_idx = int(wx_idx)
    else:
        wx_device, wx_idx = device, 0
    from faster_whisper import WhisperModel

    whisper = WhisperModel(
        cfg["_whisper_dir"],
        device=wx_device,
        device_index=wx_idx,
        compute_type=cfg["whisperx"]["compute_type"],
        local_files_only=True,
    )

    # Auto language is resolved after transcription, never passed as a language
    # code to WhisperX's language-specific alignment model loader.
    align_model, align_meta = None, None
    if cfg["whisperx"]["language"] != "auto":
        print(f"[{device}] Loading alignment model...")
        align_model, align_meta = whisperx.load_align_model(
            language_code=cfg["whisperx"]["language"],
            device=device,
            model_dir=cfg["_align_dir"],
        )
    print(f"[{device}] Models ready.\n")
    return {
        "diar": diar,
        "whisper": whisper,
        "align": align_model,
        "align_meta": align_meta,
    }


# Inference


def _overlap(a0, a1, b0, b1) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _flatten_words(aligned_segments: list) -> list:
    """Collect word-level entries with start/end across all whisper segments."""
    words = []
    for seg in aligned_segments:
        for w in seg.get("words", []) or []:
            if "start" in w and "end" in w and w["end"] > w["start"]:
                words.append(
                    {
                        "word": w.get("word", "").strip(),
                        "start": float(w["start"]),
                        "end": float(w["end"]),
                    }
                )
    return sorted(words, key=lambda x: x["start"])


def _group_isolated_short_utts(
    words: list, gap_thr: float = 0.3, max_dur: float = 1.2
) -> list:
    """Cluster consecutive words separated by < gap_thr; return short isolated groups."""
    if not words:
        return []
    groups, cur = [], [words[0]]
    for w in words[1:]:
        if w["start"] - cur[-1]["end"] <= gap_thr:
            cur.append(w)
        else:
            groups.append(cur)
            cur = [w]
    groups.append(cur)

    isolated = []
    for i, g in enumerate(groups):
        s, e = g[0]["start"], g[-1]["end"]
        dur = e - s
        if dur > max_dur or dur < 0.15:
            continue
        # Require silence padding both sides (or sequence boundary)
        prev_gap = (s - groups[i - 1][-1]["end"]) if i > 0 else 999.0
        next_gap = (groups[i + 1][0]["start"] - e) if i + 1 < len(groups) else 999.0
        if prev_gap < gap_thr or next_gap < gap_thr:
            continue
        isolated.append({"start": s, "end": e, "text": " ".join(w["word"] for w in g)})
    return isolated


def _embed_window(
    audio: np.ndarray, sr: int, s: float, e: float, embedder, device: str
):
    """Extract speaker embedding from audio[s:e]."""
    import torch

    if e <= s or audio is None or len(audio) == 0:
        return None
    i0, i1 = max(0, int(s * sr)), min(len(audio), int(e * sr))
    if i1 - i0 < int(0.15 * sr):
        return None
    wav = torch.from_numpy(audio[i0:i1]).float().unsqueeze(0).unsqueeze(0)  # [1,1,T]
    try:
        emb = embedder(wav.to(device))
    except Exception:
        return None
    if hasattr(emb, "detach"):
        emb = emb.detach().cpu().numpy()
    emb = np.asarray(emb).reshape(-1)
    n = np.linalg.norm(emb)
    return emb / n if n > 0 else None


def _build_speaker_refs(
    diar_segs: list,
    audio: np.ndarray,
    sr: int,
    embedder,
    device: str,
    min_dur: float = 2.0,
    max_per_spk: int = 5,
) -> dict:
    """Build mean L2-normalized reference embedding per speaker from clean long segments."""
    by_spk = {}
    for d in sorted(diar_segs, key=lambda x: -(x["end"] - x["start"])):
        if d["end"] - d["start"] < min_dur:
            continue
        by_spk.setdefault(d["speaker"], [])
        if len(by_spk[d["speaker"]]) < max_per_spk:
            by_spk[d["speaker"]].append(d)
    refs = {}
    for spk, segs in by_spk.items():
        embs = [
            _embed_window(audio, sr, s["start"], s["end"], embedder, device)
            for s in segs
        ]
        embs = [e for e in embs if e is not None]
        if not embs:
            continue
        stacked = np.stack(embs, axis=0)
        m = stacked.mean(axis=0)
        n = np.linalg.norm(m)
        if np.isfinite(n) and n > 0:
            refs[spk] = m / n
    return refs


def _find_containing(diar_segs: list, t: float):
    for d in diar_segs:
        if d["start"] <= t < d["end"]:
            return d
    return None


def _split_diar_for_backchannel(diar_segs: list, bc: dict, new_spk: str) -> list:
    """Insert bc as a new segment, splitting any host segment it falls inside."""
    out = []
    inserted = False
    for d in diar_segs:
        if d["end"] <= bc["start"] or d["start"] >= bc["end"]:
            out.append(d)
            continue
        # overlapping: split
        if d["start"] < bc["start"]:
            out.append(
                {"start": d["start"], "end": bc["start"], "speaker": d["speaker"]}
            )
        if not inserted:
            out.append({"start": bc["start"], "end": bc["end"], "speaker": new_spk})
            inserted = True
        if d["end"] > bc["end"]:
            out.append({"start": bc["end"], "end": d["end"], "speaker": d["speaker"]})
    if not inserted:
        out.append({"start": bc["start"], "end": bc["end"], "speaker": new_spk})
    return sorted(out, key=lambda x: x["start"])


def scan_intrusions(
    diar_segs: list, audio: np.ndarray, sr: int, embedder, device: str, cfg: dict
) -> tuple:
    """Audio-only sliding-window scan inside long diar segments to detect
    short intrusions by other speakers (backchannels missed by ASR).

    Returns (new_diar_segs, scan_log).
    """
    sc_cfg = cfg.get("intrusion_scan", {}) or {}
    if not sc_cfg.get("enabled", True):
        return diar_segs, []

    host_min_dur = float(sc_cfg.get("host_min_dur", 3.0))
    win_dur = float(sc_cfg.get("win_dur", 0.5))
    step = float(sc_cfg.get("step", 0.15))
    margin = float(
        sc_cfg.get("margin", 0.15)
    )  # extra distance over host before flagged
    min_intrusion_dur = float(sc_cfg.get("min_intrusion_dur", 0.3))
    accept_dist = float(sc_cfg.get("accept_dist", 0.55))  # winner must be < this
    accept_gap = float(
        sc_cfg.get("accept_gap", 0.08)
    )  # winner must be >= host_dist by this
    debug = bool(sc_cfg.get("debug", True))

    refs = _build_speaker_refs(diar_segs, audio, sr, embedder, device)
    if len(refs) < 2:
        return diar_segs, []
    if debug:
        print(f"  [scan] refs for speakers={list(refs.keys())}")

    new_segs = list(diar_segs)
    log = []
    # Iterate over a snapshot so we don't scan freshly inserted slices
    for host in sorted(diar_segs, key=lambda x: x["start"]):
        host_dur = host["end"] - host["start"]
        if host_dur < host_min_dur:
            continue
        host_spk = host["speaker"]
        if host_spk not in refs:
            continue
        host_ref = refs[host_spk]

        # 1) Sliding scan: distance to host speaker over time
        t = host["start"] + win_dur / 2
        timeline = []  # list of (t_center, dist_to_host, distances_dict)
        while t + win_dur / 2 <= host["end"]:
            ws, we = t - win_dur / 2, t + win_dur / 2
            emb = _embed_window(audio, sr, ws, we, embedder, device)
            if emb is not None:
                d_host = 1.0 - float(np.dot(emb, host_ref))
                ds = {spk: 1.0 - float(np.dot(emb, ref)) for spk, ref in refs.items()}
                timeline.append((t, d_host, ds, ws, we))
            t += step

        if not timeline:
            continue

        # 2) Find suspicious frames: dist_to_host high AND another speaker nearer
        flagged = []  # list of indices into timeline
        for i, (tc, d_host, ds, ws, we) in enumerate(timeline):
            others = {s: v for s, v in ds.items() if s != host_spk}
            if not others:
                continue
            best_other_spk, best_other_d = min(others.items(), key=lambda x: x[1])
            if best_other_d < d_host - margin and best_other_d < accept_dist:
                flagged.append((i, best_other_spk, best_other_d, d_host, ws, we))

        if not flagged:
            continue

        # 3) Group consecutive flagged frames per speaker
        groups = []
        cur = None
        for entry in flagged:
            i, spk, d_o, d_h, ws, we = entry
            if cur and cur[-1][0] == i - 1 and cur[-1][1] == spk:
                cur.append(entry)
            else:
                if cur:
                    groups.append(cur)
                cur = [entry]
        if cur:
            groups.append(cur)

        # 4) Validate each group with a longer window centered on group span
        for grp in groups:
            spk = grp[0][1]
            gs = grp[0][4]
            ge = grp[-1][5]
            if ge - gs < min_intrusion_dur:
                continue
            # validation: re-embed with the actual group span
            emb = _embed_window(audio, sr, gs, ge, embedder, device)
            if emb is None:
                continue
            d_other = 1.0 - float(np.dot(emb, refs[spk]))
            d_host = 1.0 - float(np.dot(emb, host_ref))
            if d_other > accept_dist:
                continue
            if d_host - d_other < accept_gap:
                continue

            # accept: split host with this intrusion
            new_segs = _split_diar_for_backchannel(
                new_segs, {"start": gs, "end": ge}, spk
            )
            log.append(
                {
                    "host_speaker": host_spk,
                    "host": [round(host["start"], 3), round(host["end"], 3)],
                    "intrusion": [round(gs, 3), round(ge, 3)],
                    "winner": spk,
                    "d_host": round(d_host, 3),
                    "d_winner": round(d_other, 3),
                }
            )
            if debug:
                print(
                    f"  [scan] host={host_spk}@{host['start']:.2f}-{host['end']:.2f}s "
                    f"intrusion {spk}@{gs:.2f}-{ge:.2f}s d_host={d_host:.3f} d_other={d_other:.3f}"
                )
    return new_segs, log


def refine_backchannels(
    diar_segs: list,
    aligned: dict,
    audio: np.ndarray,
    sr: int,
    embedder,
    device: str,
    cfg: dict,
) -> tuple:
    """Use ASR word timing + speaker embedding to recover short backchannels.

    Returns (new_diar_segs, refine_log).
    """
    bc_cfg = cfg.get("backchannel", {}) or {}
    if not bc_cfg.get("enabled", True):
        return diar_segs, []

    max_dur = float(bc_cfg.get("max_dur", 1.2))
    min_silence = float(bc_cfg.get("min_silence", 0.3))
    host_min_dur = float(bc_cfg.get("host_min_dur", 3.0))
    ratio_thr = float(bc_cfg.get("ratio_thr", 0.25))
    dist_thr = float(bc_cfg.get("dist_thr", 0.6))
    soft_penalty = float(bc_cfg.get("soft_penalty", 0.05))
    soft_gap = float(bc_cfg.get("soft_gap", 0.5))
    debug = bool(bc_cfg.get("debug", False))

    words = _flatten_words(aligned.get("segments", []))
    short_utts = _group_isolated_short_utts(words, gap_thr=min_silence, max_dur=max_dur)
    if debug:
        print(f"  [bc] words={len(words)} isolated_short_utts={len(short_utts)}")
    if not short_utts:
        return diar_segs, []

    refs = _build_speaker_refs(diar_segs, audio, sr, embedder, device)
    if debug:
        print(f"  [bc] reference embeddings built for speakers={list(refs.keys())}")
    if len(refs) < 2:
        return diar_segs, []

    log = []
    new_segs = list(diar_segs)
    rejected = {
        "no_host": 0,
        "host_short": 0,
        "ratio": 0,
        "no_emb": 0,
        "dist_high": 0,
        "same_as_host": 0,
    }
    for bc in short_utts:
        host = _find_containing(new_segs, (bc["start"] + bc["end"]) / 2)
        if host is None:
            rejected["no_host"] += 1
            continue
        host_dur = host["end"] - host["start"]
        bc_dur = bc["end"] - bc["start"]
        if host_dur < host_min_dur:
            rejected["host_short"] += 1
            if debug:
                print(
                    f"  [bc] reject host_short: '{bc['text']}' bc={bc_dur:.2f}s "
                    f"host={host['speaker']} {host['start']:.2f}-{host['end']:.2f}s "
                    f"({host_dur:.2f}s)"
                )
            continue
        if bc_dur / host_dur > ratio_thr:
            rejected["ratio"] += 1
            if debug:
                print(
                    f"  [bc] reject ratio: '{bc['text']}' bc/host={bc_dur / host_dur:.2f}"
                )
            continue

        emb_bc = _embed_window(audio, sr, bc["start"], bc["end"], embedder, device)
        if emb_bc is None:
            rejected["no_emb"] += 1
            continue

        dists = {spk: 1.0 - float(np.dot(emb_bc, ref)) for spk, ref in refs.items()}

        prev_long = None
        for d in new_segs:
            if (
                d["end"] <= bc["start"]
                and (bc["start"] - d["end"]) <= soft_gap
                and (d["end"] - d["start"]) >= host_min_dur
            ):
                prev_long = d
        if prev_long and prev_long["speaker"] in dists:
            dists[prev_long["speaker"]] += soft_penalty

        winner, w_dist = min(dists.items(), key=lambda x: x[1])
        if debug:
            print(
                f"  [bc] '{bc['text']}' {bc['start']:.2f}-{bc['end']:.2f}s "
                f"host={host['speaker']} dists={ {k: round(v, 3) for k, v in dists.items()} } "
                f"-> winner={winner} ({w_dist:.3f})"
            )
        if w_dist > dist_thr:
            rejected["dist_high"] += 1
            continue
        if winner == host["speaker"]:
            rejected["same_as_host"] += 1
            continue

        new_segs = _split_diar_for_backchannel(new_segs, bc, winner)
        log.append(
            {
                "bc_start": round(bc["start"], 3),
                "bc_end": round(bc["end"], 3),
                "text": bc["text"],
                "host_speaker": host["speaker"],
                "winner": winner,
                "dists": {k: round(v, 3) for k, v in dists.items()},
            }
        )
    if debug:
        print(f"  [bc] rejected: {rejected}, accepted={len(log)}")
    return new_segs, log


def run_pipeline(wav_path: str, models: dict, cfg: dict, device: str) -> tuple:
    import whisperx, contextlib, io

    with contextlib.redirect_stdout(io.StringIO()):
        ann = models["diar"](wav_path)
    diar_segs = sorted(
        [
            {"start": round(t.start, 3), "end": round(t.end, 3), "speaker": spk}
            for t, _, spk in ann.itertracks(yield_label=True)
        ],
        key=lambda x: x["start"],
    )

    # Preserve short/backchannel speakers. Voice evidence, rather than a blanket
    # duration cutoff, determines whether fragmented IDs are consolidated.
    audio = whisperx.load_audio(wav_path)
    # Use faster_whisper directly with NO VAD to keep short utterances. Whisper's own 30s
    # chunking handles long audio. Then re-align with whisperx.align for word timing.
    lang = cfg["whisperx"]["language"]
    fw_segs, info = models["whisper"].transcribe(
        audio,
        language=lang if lang != "auto" else None,
        beam_size=cfg["whisperx"].get("beam_size", 5),
        vad_filter=False,
        word_timestamps=False,
        condition_on_previous_text=False,
    )
    raw_segments = [
        {"start": float(s.start), "end": float(s.end), "text": s.text.strip()}
        for s in fw_segs
        if s.text and s.text.strip()
    ]
    # Determine detected language for alignment
    detected_lang = (
        info.language
        if hasattr(info, "language")
        else (lang if lang != "auto" else "en")
    )
    try:
        if __package__:
            from .alignment import ensure_alignment
        else:
            from alignment import ensure_alignment

        ensure_alignment(
            models, detected_lang, device, cfg["_align_dir"], whisperx.load_align_model
        )
        aligned = whisperx.align(
            raw_segments,
            models["align"],
            models["align_meta"],
            audio,
            device,
            return_char_alignments=False,
        )
    except Exception as exc:
        import warnings

        warnings.warn(
            f"Word alignment unavailable for {detected_lang}: {exc}; using segment timing"
        )
        # Alignment may fail if the required language model is unavailable.
        # Fallback: use raw segments without word-level alignment
        aligned = {
            "segments": [
                {"text": s["text"], "start": s["start"], "end": s["end"], "words": []}
                for s in raw_segments
            ]
        }

    # Backchannel refinement: use ASR word timing + speaker embedding to recover short
    # mis-attributed segments embedded inside long single-speaker stretches.
    sr = cfg["audio"]["sample_rate"]
    embedder = models["diar"]._embedding

    if __package__:
        from .consolidation import consolidate_speaker_ids
    else:
        from consolidation import consolidate_speaker_ids
    merge_cfg = cfg.get("speaker_merge", {})
    refs = _build_speaker_refs(
        diar_segs,
        audio,
        sr,
        embedder,
        device,
        min_dur=float(merge_cfg.get("min_utterance_duration", 0.5)),
    )
    diar_segs, aliases = consolidate_speaker_ids(
        diar_segs, refs, cosine_threshold=float(merge_cfg.get("cosine_threshold", 0.90))
    )

    models["speaker_aliases"] = aliases
    diar_segs, refine_log = refine_backchannels(
        diar_segs, aligned, audio, sr, embedder, device, cfg
    )
    if refine_log:
        print(f"[{device}] backchannel refined: {len(refine_log)} segments")
        for r in refine_log[:8]:
            print(
                f"    {r['bc_start']:.2f}-{r['bc_end']:.2f}s '{r['text']}' "
                f"host={r['host_speaker']} -> winner={r['winner']} dists={r['dists']}"
            )

    # Build speaker reference embeddings once for ASR-segment-level confidence checks
    asr_cfg = cfg.get("asr_speaker", {}) or {}
    short_dur_thr = float(
        asr_cfg.get("short_dur", 1.2)
    )  # treated as backchannel candidate
    host_dur_thr = float(
        asr_cfg.get("host_min_dur", 3.0)
    )  # host segment length to trigger
    host_close_thr = float(asr_cfg.get("host_close_dist", 0.6))
    other_margin = float(
        asr_cfg.get("other_margin", 0.08)
    )  # winner must beat host by this
    refs_for_asr = _build_speaker_refs(diar_segs, audio, sr, embedder, device)

    results = []
    for seg in aligned["segments"]:
        text = seg.get("text", "").strip()
        if not text:
            continue
        s, e = seg["start"], seg["end"]
        # Find all overlapping diar speakers, weighted by overlap duration
        ov_by_spk = {}
        for d in diar_segs:
            ov = _overlap(s, e, d["start"], d["end"])
            if ov > 0:
                ov_by_spk[d["speaker"]] = ov_by_spk.get(d["speaker"], 0.0) + ov
        if not ov_by_spk:
            results.append(
                {
                    "speaker": "UNKNOWN",
                    "speaker_confidence": "unknown",
                    "start": round(s, 3),
                    "end": round(e, 3),
                    "text": text,
                }
            )
            continue

        host_spk, host_ov = max(ov_by_spk.items(), key=lambda x: x[1])
        seg_dur = e - s
        host_seg = _find_containing(diar_segs, (s + e) / 2)
        host_seg_dur = (host_seg["end"] - host_seg["start"]) if host_seg else 0.0

        # Default: trust the diar overlap (high confidence path)
        if len(ov_by_spk) == 1 and not (
            seg_dur <= short_dur_thr and host_seg_dur >= host_dur_thr
        ):
            results.append(
                {
                    "speaker": host_spk,
                    "speaker_confidence": "high",
                    "start": round(s, 3),
                    "end": round(e, 3),
                    "text": text,
                }
            )
            continue

        # Backchannel candidate: short ASR segment embedded inside long host segment
        if (
            seg_dur <= short_dur_thr
            and host_seg_dur >= host_dur_thr
            and len(refs_for_asr) >= 2
        ):
            emb = _embed_window(audio, sr, s, e, embedder, device)
            if emb is not None:
                dists = {
                    sp: 1.0 - float(np.dot(emb, ref))
                    for sp, ref in refs_for_asr.items()
                }
                d_host = dists.get(host_spk, 1.0)
                others = {sp: v for sp, v in dists.items() if sp != host_spk}
                if others:
                    best_other_spk, best_other_d = min(
                        others.items(), key=lambda x: x[1]
                    )
                    if (
                        d_host < host_close_thr
                        and (best_other_d - d_host) >= other_margin
                    ):
                        # confidently the host speaker
                        results.append(
                            {
                                "speaker": host_spk,
                                "speaker_confidence": "high",
                                "start": round(s, 3),
                                "end": round(e, 3),
                                "text": text,
                            }
                        )
                        continue
                    if (
                        best_other_d < host_close_thr
                        and (d_host - best_other_d) >= other_margin
                    ):
                        # another speaker clearly closer
                        results.append(
                            {
                                "speaker": best_other_spk,
                                "speaker_confidence": "high",
                                "start": round(s, 3),
                                "end": round(e, 3),
                                "text": text,
                                "candidates": dists,
                            }
                        )
                        continue
                # ambiguous: keep the segment but mark unknown for downstream re-attribution
                results.append(
                    {
                        "speaker": "UNKNOWN",
                        "speaker_confidence": "low",
                        "start": round(s, 3),
                        "end": round(e, 3),
                        "text": text,
                        "host_speaker": host_spk,
                        "candidates": dists if emb is not None else None,
                    }
                )
                continue

        # multi-speaker overlap: use embedding to pick
        if len(ov_by_spk) > 1 and len(refs_for_asr) >= 2:
            emb = _embed_window(audio, sr, s, e, embedder, device)
            if emb is not None:
                dists = {
                    sp: 1.0 - float(np.dot(emb, ref))
                    for sp, ref in refs_for_asr.items()
                }
                pick_spk, pick_d = min(dists.items(), key=lambda x: x[1])
                conf = "high" if pick_d < host_close_thr else "low"
                results.append(
                    {
                        "speaker": pick_spk if conf == "high" else "UNKNOWN",
                        "speaker_confidence": conf,
                        "start": round(s, 3),
                        "end": round(e, 3),
                        "text": text,
                        "host_speaker": host_spk,
                        "candidates": dists,
                    }
                )
                continue

        # default fallback: largest-overlap speaker, marked low conf
        results.append(
            {
                "speaker": host_spk,
                "speaker_confidence": "low",
                "start": round(s, 3),
                "end": round(e, 3),
                "text": text,
            }
        )

    for result, segment in zip(
        results, [s for s in aligned["segments"] if s.get("text", "").strip()]
    ):
        result["words"] = [
            dict(word)
            for word in segment.get("words", [])
            if "start" in word and "end" in word
        ]
    return diar_segs, results


# Output


def save(results: list, diar: list, out_dir: Path, name: str, *, context=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": name,
        "speakers": sorted({d["speaker"] for d in diar}),
        "diar": diar,
        "segments": results,
    }
    if context and context.get("wav"):
        payload["duration"] = float(sf.info(context["wav"]).duration)
    if context and context.get("type") == "easycom":
        payload["clip_offsets"] = context["offsets"]
        payload["session_duration"] = payload["duration"]
    payload["speaker_aliases"] = (context or {}).get("speaker_aliases", {})
    with open(out_dir / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


# EasyCom GT check


def load_easycom_gt(trans_dir: Path, clip_offsets: dict) -> list:
    gt = []
    for stem, offset in clip_offsets.items():
        p = trans_dir / f"{stem}.json"
        if not p.exists():
            continue
        for e in json.load(open(p)):
            gt.append(
                {
                    "start": round(e["Start_Frame"] / EASYCOM_FPS + offset, 3),
                    "end": round(e["End_Frame"] / EASYCOM_FPS + offset, 3),
                    "speaker": f"P{e['Participant_ID']}",
                    "text": e["Transcription"].strip(),
                }
            )
    return sorted(gt, key=lambda x: x["start"])


def _wer(ref: str, hyp: str) -> float:
    r, h = ref.lower().split(), hyp.lower().split()
    if not r:
        return 0.0
    dp = list(range(len(h) + 1))
    for rw in r:
        ndp = [dp[0] + 1] + [0] * len(h)
        for j, hw in enumerate(h):
            ndp[j + 1] = min(dp[j] + (0 if rw == hw else 1), dp[j + 1] + 1, ndp[j] + 1)
        dp = ndp
    return min(dp[len(h)] / len(r), 1.0)


_GT_TOKEN_RE = __import__("re").compile(r"\[[A-Za-z]\]")
_PUNCT_RE = __import__("re").compile(r"[^\w\s']")


def _clean_text(s: str) -> str:
    s = _GT_TOKEN_RE.sub(" ", s)  # drop [H] [L] [N] etc.
    s = _PUNCT_RE.sub(" ", s)  # drop punctuation
    return " ".join(s.split())


def _build_speaker_map(gt: list, results: list) -> dict:
    """Greedy mapping pred_speaker -> gt_speaker by maximum total time-overlap."""
    pred_spks = sorted({r["speaker"] for r in results})
    gt_spks = sorted({g["speaker"] for g in gt})
    overlap_matrix = {p: {q: 0.0 for q in gt_spks} for p in pred_spks}
    for r in results:
        for g in gt:
            if (
                r["speaker"] in overlap_matrix
                and g["speaker"] in overlap_matrix[r["speaker"]]
            ):
                overlap_matrix[r["speaker"]][g["speaker"]] += _overlap(
                    r["start"], r["end"], g["start"], g["end"]
                )
    mapping, used = {}, set()
    pairs = sorted(
        ((p, q, overlap_matrix[p][q]) for p in pred_spks for q in gt_spks),
        key=lambda x: -x[2],
    )
    for p, q, ov in pairs:
        if ov <= 0:
            break
        if p in mapping or q in used:
            continue
        mapping[p] = q
        used.add(q)
    for p in pred_spks:
        mapping.setdefault(p, None)
    return mapping


def _speaker_time_accuracy(
    gt: list, results: list, mapping: dict, step: float = 0.05
) -> tuple:
    """Frame-level speaker accuracy. Returns (accuracy, gt_total_time, correct_time)."""
    if not gt:
        return 0.0, 0.0, 0.0
    t0 = min(g["start"] for g in gt)
    t1 = max(g["end"] for g in gt)
    n = max(int((t1 - t0) / step), 1)
    correct = 0
    total = 0
    for i in range(n):
        t = t0 + i * step
        gt_spk = next((g["speaker"] for g in gt if g["start"] <= t < g["end"]), None)
        if gt_spk is None:
            continue
        total += 1
        pred_spk = next(
            (mapping.get(r["speaker"]) for r in results if r["start"] <= t < r["end"]),
            None,
        )
        if pred_spk == gt_spk:
            correct += 1
    acc = correct / total if total else 0.0
    return acc, total * step, correct * step


def check_gt(diar_segs: list, results: list, gt: list, n_show: int = 8) -> dict:
    if not gt:
        print("  No GT found.")
        return {}

    gt_spks = sorted({g["speaker"] for g in gt})
    diar_spks = sorted({d["speaker"] for d in diar_segs})

    # Speaker mapping: pred_diar_speaker -> gt_speaker (greedy by total time overlap)
    mapping = _build_speaker_map(gt, diar_segs)

    # Frame-level speaker accuracy on diar_segs (independent of ASR segmentation)
    spk_acc, gt_active_time, correct_time = _speaker_time_accuracy(
        gt, diar_segs, mapping
    )

    # Per-GT-segment IoU against best-matching diar segment with correct mapped speaker
    seg_ious, pairs = [], []
    matched_correct_spk = 0
    for g in gt:
        cand = [
            d
            for d in diar_segs
            if mapping.get(d["speaker"]) == g["speaker"]
            and _overlap(g["start"], g["end"], d["start"], d["end"]) > 0
        ]
        if not cand:
            pairs.append((g, None, 0.0))
            continue
        best_d = max(
            cand, key=lambda d: _overlap(g["start"], g["end"], d["start"], d["end"])
        )
        inter = _overlap(g["start"], g["end"], best_d["start"], best_d["end"])
        union = (g["end"] - g["start"]) + (best_d["end"] - best_d["start"]) - inter
        iou = inter / union if union else 0.0
        seg_ious.append(iou)
        matched_correct_spk += 1
        pairs.append((g, best_d, iou))

    mean_iou = sum(seg_ious) / len(seg_ious) if seg_ious else 0.0

    # Global ASR WER (speaker-agnostic): concatenate by time order, normalize tokens
    gt_text = _clean_text(
        " ".join(g["text"] for g in sorted(gt, key=lambda x: x["start"]))
    )
    pred_text = _clean_text(
        " ".join(r["text"] for r in sorted(results, key=lambda x: x["start"]))
    )
    asr_wer = _wer(gt_text, pred_text)

    print(f"\n  === GT Check ===")
    print(
        f"  Speakers   GT={len(gt_spks)}  PRED={len(diar_spks)}  match={'OK' if len(gt_spks) == len(diar_spks) else 'MISMATCH'}"
    )
    print(f"  Mapping    {mapping}")
    print(
        f"  SpeakerAcc {spk_acc * 100:.1f}%   (correct {correct_time:.1f}s / active {gt_active_time:.1f}s)"
    )
    print(
        f"  Segments   GT={len(gt)}  diar={len(diar_segs)}  matched-correct-spk={matched_correct_spk}"
    )
    print(f"  Mean IoU   {mean_iou:.3f}")
    print(f"  ASR WER    {asr_wer * 100:.1f}%   (global, speaker-agnostic)")
    print(f"\n  {'GT':60s}  {'DIAR':60s}  IoU")
    for g, d, iou in pairs[:n_show]:
        gs = f"[{g['speaker']}|{g['start']:.1f}-{g['end']:.1f}s] {g['text']}"
        ds = (
            f"[{d['speaker']}->{mapping.get(d['speaker'])}|{d['start']:.1f}-{d['end']:.1f}s]"
            if d
            else "<no match>"
        )
        print(f"  {gs[:60]:60s}  {ds[:60]:60s}  {iou:.2f}")

    # Debug: for each unmatched GT, dump nearby diar segments (within +/- 2s)
    unmatched = [g for g, d, _ in pairs if d is None]
    if unmatched:
        print(f"\n  === Unmatched GT debug ({len(unmatched)} segments) ===")
        for g in unmatched:
            window_lo, window_hi = g["start"] - 2.0, g["end"] + 2.0
            nearby = [
                d
                for d in diar_segs
                if d["end"] >= window_lo and d["start"] <= window_hi
            ]
            print(
                f"  GT [{g['speaker']}|{g['start']:.2f}-{g['end']:.2f}s] {g['text'][:40]}"
            )
            if not nearby:
                print(f"    (no diar segments within +/-2s window)")
            for d in nearby:
                mapped = mapping.get(d["speaker"], "?")
                print(
                    f"    diar [{d['speaker']}->{mapped}|{d['start']:.2f}-{d['end']:.2f}s] dur={d['end'] - d['start']:.2f}s"
                )

    return {
        "n_speakers_gt": len(gt_spks),
        "n_speakers_diar": len(diar_spks),
        "speaker_count_ok": len(gt_spks) == len(diar_spks),
        "speaker_acc": round(spk_acc, 4),
        "mean_iou": round(mean_iou, 4),
        "asr_wer_global": round(asr_wer, 4),
        "matched_correct_spk": matched_correct_spk,
        "total_gt": len(gt),
        "total_diar": len(diar_segs),
        "mapping": mapping,
    }


# Job definitions
# Each job: {"type": "easycom"|"hq", ...source-specific fields..., "out_dir": Path}


def make_easycom_jobs(cfg: dict, sessions: list, test: int) -> list:
    video_root = Path(cfg["data"]["easycom_video_root"])
    out_root = Path(cfg["data"]["output_root"]) / "easycom"
    sr = cfg["audio"]["sample_rate"]
    jobs = []
    for s in sessions:
        out_dir = out_root / s
        if (out_dir / f"{s}.json").exists():
            print(f"  skip {s} (already done)")
            continue
        jobs.append(
            {
                "type": "easycom",
                "session": s,
                "session_dir": video_root / s,
                "trans_dir": Path(cfg["data"]["easycom_trans_root"]) / s,
                "out_dir": out_dir,
                "sr": sr,
                "max_clips": test,
            }
        )
    return jobs


def make_hq_jobs(cfg: dict, test: int) -> list:
    with open(cfg["data"]["hq_json"]) as f:
        videos = json.load(f)["videos"]
    if test > 0:
        videos = videos[:test]
    out_root = Path(cfg["data"]["output_root"]) / "hq"
    sr = cfg["audio"]["sample_rate"]
    jobs = []
    for v in videos:
        p = Path(v["video_path"])
        out_dir = out_root
        if (out_dir / f"{p.stem}.json").exists():
            continue
        jobs.append(
            {
                "type": "hq",
                "video_path": p,
                "out_dir": out_dir,
                "sr": sr,
            }
        )
    return jobs


# GPU worker (one process per GPU)


def _audio_extract(job: dict, tmp_wav: str) -> dict:
    """CPU-side: extract audio, return enriched job dict with wav path + offsets."""
    sr = job["sr"]
    if job["type"] == "easycom":
        offsets = extract_session(job["session_dir"], tmp_wav, sr, job["max_clips"])
        return {**job, "wav": tmp_wav, "offsets": offsets}
    else:
        extract_single(job["video_path"], tmp_wav, sr)
        return {**job, "wav": tmp_wav}


def gpu_worker(
    rank: int,
    n_gpus: int,
    job_q,
    cfg: dict,
    do_check: bool,
    prefetch: int,
    progress_q=None,
):
    """One process per GPU. Prefetch threads keep extraction ahead of GPU."""
    import warnings, logging

    warnings.filterwarnings("ignore")
    os.environ.setdefault("PYTHONWARNINGS", "ignore")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    for name in (
        "pyannote",
        "pyannote.audio",
        "speechbrain",
        "torchaudio",
        "transformers",
        "huggingface_hub",
        "faster_whisper",
        "ctranslate2",
        "diarizen",
        "whisperx",
    ):
        logging.getLogger(name).setLevel(logging.ERROR)
    device = f"cuda:{rank}"
    models = load_models(cfg, device)

    # prefetch queue: CPU threads push extracted WAVs; GPU loop pops them
    pq = queue.Queue(maxsize=prefetch + 1)

    def prefetch_loop():
        tid = threading.get_ident()
        tmp_counter = 0
        while True:
            try:
                job = job_q.get(timeout=5)
            except queue.Empty:
                continue
            if job is None:
                pq.put(None)
                return
            tmp_wav = str(job["out_dir"] / f".tmp_{rank}_{tid}_{tmp_counter}.wav")
            tmp_counter += 1
            try:
                job["out_dir"].mkdir(parents=True, exist_ok=True)
                enriched = _audio_extract(job, tmp_wav)
                pq.put(enriched)
            except Exception as e:
                print(f"[{device}] extract error: {e}")
                pq.put({"_error": str(e), **job})

    # start prefetch threads
    threads = [
        threading.Thread(target=prefetch_loop, daemon=True) for _ in range(prefetch)
    ]
    for t in threads:
        t.start()

    done = 0
    active_threads = prefetch
    while active_threads > 0:
        item = pq.get()
        if item is None:
            active_threads -= 1
            continue
        if "_error" in item:
            print(
                f"[{device}] skipping {item.get('session', item.get('video_path'))}: {item['_error']}"
            )
            continue

        wav = item["wav"]
        name = item.get("session") or Path(item["video_path"]).stem
        out_dir = item["out_dir"]

        try:
            print(f"[{device}] {name}")
            diar, results = run_pipeline(wav, models, cfg, device)
            print(f"[{device}]   diar:{len(diar)} asr:{len(results)}")
            save(
                results,
                diar,
                out_dir,
                name,
                context={**item, "speaker_aliases": models.get("speaker_aliases", {})},
            )

            if do_check and item["type"] == "easycom":
                gt = load_easycom_gt(item["trans_dir"], item["offsets"])
                stats = check_gt(diar, results, gt)
                with open(out_dir / f"{name}_check.json", "w") as f:
                    json.dump(stats, f, indent=2)

            done += 1
            if progress_q is not None:
                try:
                    progress_q.put((rank, name, "ok"))
                except Exception:
                    pass
        except Exception as e:
            print(f"[{device}] ERROR {name}: {e}")
            if progress_q is not None:
                try:
                    progress_q.put((rank, name, "err"))
                except Exception:
                    pass
        finally:
            if os.path.exists(wav):
                os.remove(wav)

    print(f"[{device}] done, processed {done} jobs")


# Orchestration


def run_multiprocess(jobs: list, cfg: dict, n_gpus: int, prefetch: int, do_check: bool):
    import multiprocessing as mp

    mp.set_start_method("spawn", force=True)

    job_q = mp.Queue()
    progress_q = mp.Queue()
    for job in jobs:
        job_q.put(job)
    # one sentinel per prefetch thread per worker
    for _ in range(n_gpus * prefetch):
        job_q.put(None)

    procs = [
        mp.Process(
            target=gpu_worker,
            args=(rank, n_gpus, job_q, cfg, do_check, prefetch, progress_q),
        )
        for rank in range(n_gpus)
    ]
    for p in procs:
        p.start()

    try:
        from tqdm import tqdm

        bar = tqdm(total=len(jobs), desc="Pipeline", unit="job")
    except Exception:
        bar = None

    finished = 0
    errors = 0
    while finished < len(jobs):
        alive = any(p.is_alive() for p in procs)
        try:
            rank, name, status = progress_q.get(timeout=1.0)
            finished += 1
            if status == "err":
                errors += 1
            if bar is not None:
                bar.set_postfix(errors=errors, last=name[:24])
                bar.update(1)
            else:
                print(f"  [progress] {finished}/{len(jobs)} ({name}, {status})")
        except Exception:
            if not alive and progress_q.empty():
                break

    if bar is not None:
        bar.close()

    for p in procs:
        p.join()


def run_single(jobs: list, cfg: dict, device: str, prefetch: int, do_check: bool):
    import queue as q_mod

    job_q = q_mod.Queue()
    for job in jobs:
        job_q.put(job)
    for _ in range(prefetch):
        job_q.put(None)
    rank = int(device.split(":")[-1]) if ":" in device else 0
    gpu_worker(rank, 1, job_q, cfg, do_check, prefetch)


# Main


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["easycom", "hq"], required=True)
    parser.add_argument(
        "--session",
        default=None,
        help="EasyCom: single session (default: all sessions)",
    )
    parser.add_argument("--config", default=str(SCRIPT_DIR / "config.yaml"))
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="Single-GPU device (ignored when --workers > 1)",
    )
    parser.add_argument(
        "--workers", type=int, default=1, help="Number of GPUs (uses cuda:0..cuda:N-1)"
    )
    parser.add_argument(
        "--prefetch", type=int, default=2, help="CPU prefetch threads per GPU worker"
    )
    parser.add_argument(
        "--test",
        type=int,
        default=0,
        help="Test: first N clips (easycom) or N videos (hq)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="EasyCom: compare against GT transcriptions",
    )
    args = parser.parse_args()

    if args.prefetch < 1 or args.workers < 1:
        parser.error("--prefetch and --workers must be positive")
    cfg = load_config(args.config)

    if args.source == "easycom":
        video_root = Path(cfg["data"]["easycom_video_root"])
        if args.session:
            sessions = [args.session]
        else:
            sessions = sorted(p.name for p in video_root.iterdir() if p.is_dir())
        jobs = make_easycom_jobs(cfg, sessions, args.test)
    else:
        jobs = make_hq_jobs(cfg, args.test)

    print(
        f"Total jobs: {len(jobs)}, workers: {args.workers}, prefetch/worker: {args.prefetch}"
    )

    if not jobs:
        print("Nothing to do.")
    elif args.workers > 1:
        run_multiprocess(jobs, cfg, args.workers, args.prefetch, args.check)
    else:
        run_single(jobs, cfg, args.device, args.prefetch, args.check)
    if args.source == "easycom":
        if __package__:
            from .evidence import export_easycom_clips
        else:
            from evidence import export_easycom_clips
        out_root = Path(cfg["data"]["output_root"])
        names = export_easycom_clips(out_root / "easycom", out_root / "easycom_clips")
        print(f"Exported {len(names)} per-video ASR evidence files")


if __name__ == "__main__":
    main()
