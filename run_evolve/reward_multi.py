from .audio import read_wav as _read_wav, wav_env
from .assignment import matching_identifiability_reward
import os, subprocess
import numpy as np

FPS = 25
WIN_SEC = float(os.environ.get("EVOLVE_WIN_SEC", "0.80"))
STRIDE_SEC = float(os.environ.get("EVOLVE_STRIDE_SEC", "0.30"))
OWN_DOM_DB = float(os.environ.get("EVOLVE_OWN_DOM_DB", "3.0"))
TIE_DB = float(os.environ.get("EVOLVE_TIE_DB", "1.5"))
SILENT_DB = float(os.environ.get("EVOLVE_SILENT_DB", "-42.0"))
LAG_MAX = int(os.environ.get("EVOLVE_PROXY_MAX_LAG", "5"))
OFFSET_SCALE = float(os.environ.get("EVOLVE_OFFSET_SCALE", "10.0"))
OFFSET_CAP = float(os.environ.get("EVOLVE_OFFSET_CAP", "6.0"))
SYNC_ABS_MIN = float(os.environ.get("EVOLVE_SYNC_ABS_MIN", "0.20"))
MARGIN_ABS_MIN = float(os.environ.get("EVOLVE_MARGIN_ABS_MIN", "0.12"))
LEAK_WEIGHT = float(os.environ.get("EVOLVE_LEAK_WEIGHT", "1.0"))
LEAK_MAX = float(os.environ.get("EVOLVE_LEAK_MAX", "0.05"))
VISUAL_NOISE_RATIO = float(os.environ.get("EVOLVE_VISUAL_NOISE_RATIO", "1.20"))
VISUAL_NOISE_EPS = float(os.environ.get("EVOLVE_VISUAL_NOISE_EPS", "0.01"))
VISUAL_SHIFT_MAX = float(os.environ.get("EVOLVE_VISUAL_SHIFT_MAX", "0.06"))
FINAL_VISUAL_WEIGHT = float(os.environ.get("EVOLVE_FINAL_VISUAL_WEIGHT", "8.0"))
FINAL_NOISE_MAX = float(os.environ.get("EVOLVE_FINAL_NOISE_MAX", "0.075"))
FINAL_JITTER_MAX = float(os.environ.get("EVOLVE_FINAL_JITTER_MAX", "0.075"))


def corr(a, b):
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    n = min(len(a), len(b))
    if n < 4:
        return 0.0
    a, b = a[:n], b[:n]
    return (
        float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-6 and np.std(b) > 1e-6 else 0.0
    )


def lagged_corr(a, b, max_lag=LAG_MAX):
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    n = min(len(a), len(b))
    if n < 4:
        return 0.0, 0
    a, b = a[:n], b[:n]
    best_c, best_lag = -1e9, 0
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            aa, bb = a[-lag:], b[: n + lag]
        elif lag > 0:
            aa, bb = a[: n - lag], b[lag:]
        else:
            aa, bb = a, b
        if len(aa) < 4:
            continue
        c = corr(aa, bb)
        if c > best_c:
            best_c, best_lag = c, lag
    return float(best_c if best_c > -1e8 else 0.0), int(best_lag)


def mouth_box(bb, W, H):
    x1, y1, x2, y2 = map(int, bb)
    h, w = y2 - y1, x2 - x1
    # Lower 48% of the face with 8% total horizontal expansion.
    pad_x = int(round(0.04 * w))
    return [
        max(0, x1 - pad_x),
        max(0, y1 + int(0.52 * h)),
        min(W, x2 + pad_x),
        min(H, y2),
    ]


def crop_motion(frames, bb, normalize=True):
    if not bb or len(frames) < 2:
        return np.zeros(max(0, len(frames) - 1), np.float32)
    H, W = frames[0].shape[:2]
    x1, y1, x2, y2 = mouth_box(bb, W, H)
    vals = []
    for a, b in zip(frames[:-1], frames[1:]):
        r = np.abs(
            b[y1:y2, x1:x2].astype(np.float32) - a[y1:y2, x1:x2].astype(np.float32)
        )
        vals.append(float(r.mean()) if r.size else 0.0)
    v = np.asarray(vals, np.float32)
    if not normalize:
        return v / 255.0
    if v.size:
        v -= v.min()
        v /= v.max() + 1e-8
    return v


def tensor_frames(video, max_frames=81):
    if video.ndim == 5:
        if video.shape[0] != 1:
            raise ValueError("Only single-video batches are supported")
        video = video[0]
    if video.ndim != 4 or video.shape[0] not in (1, 3, 4):
        raise ValueError("Expected MultiTalk tensor [C, T, H, W]")
    v = ((video + 1) / 2).permute(1, 2, 3, 0).detach().float().cpu().numpy()
    if not np.isfinite(v).all():
        raise ValueError("Video contains non-finite pixels")
    return np.clip(v[:max_frames] * 255, 0, 255).astype(np.uint8)


def make_windows(num_frames, fps=FPS, win_sec=WIN_SEC, stride_sec=STRIDE_SEC):
    win = max(8, int(round(win_sec * fps)))
    stride = max(1, int(round(stride_sec * fps)))
    if num_frames <= 0:
        return []
    if num_frames < win:
        return [
            {
                "start_frame": 0,
                "end_frame": int(num_frames),
                "start_sec": 0.0,
                "end_sec": float(num_frames) / fps,
                "dur_sec": float(num_frames) / fps,
            }
        ]
    out = []
    for s in range(0, num_frames - win + 1, stride):
        e = s + win
        out.append(
            {
                "start_frame": int(s),
                "end_frame": int(e),
                "start_sec": float(s) / fps,
                "end_sec": float(e) / fps,
                "dur_sec": float(e - s) / fps,
            }
        )
    if out and out[-1]["end_frame"] < num_frames:
        s = max(0, num_frames - win)
        if s > out[-1]["start_frame"]:
            e = num_frames
            out.append(
                {
                    "start_frame": int(s),
                    "end_frame": int(e),
                    "start_sec": float(s) / fps,
                    "end_sec": float(e) / fps,
                    "dur_sec": float(e - s) / fps,
                }
            )
    return out


def audio_activity_windows(audio_path, windows):
    dbs, rms = [], []
    for w in windows:
        x, _ = _read_wav(audio_path, w["start_sec"], w["dur_sec"])
        xf = x.astype(np.float32) / 32768.0 if x.size else np.zeros(1, np.float32)
        r = float(np.sqrt(np.mean(xf**2)) + 1e-8)
        rms.append(r)
        dbs.append(float(20.0 * np.log10(r)))
    db = np.asarray(dbs, np.float32)
    return {
        "rms": [float(x) for x in rms],
        "dbfs": [float(x) for x in db],
        "active": [False for _ in db],
    }


def _plan_sets(speaker_plan, na):
    if not speaker_plan:
        return set(range(na)), set()
    visible = {
        int(p["audio_idx"])
        for p in speaker_plan.get("binding_pairs", [])
        if p.get("audio_idx") is not None
    }
    offscreen = set()
    for b in speaker_plan.get("raw_bindings", []):
        a = b.get("audio_idx")
        if a is not None and (
            b.get("person_idx") is None or b.get("type") == "offscreen"
        ):
            offscreen.add(int(a))
    if not visible and not offscreen:
        visible = set(range(na))
    return {a for a in visible if a < na}, {a for a in offscreen if a < na}


def build_schedule(audio_paths, windows, speaker_plan=None):
    stats = [audio_activity_windows(a, windows) for a in audio_paths]
    na, nw = len(stats), len(windows)
    visible, offscreen = _plan_sets(speaker_plan, na)
    owned = [[False] * nw for _ in range(na)]
    ownership = []
    for wi in range(nw):
        vals = (
            np.array([stats[a]["dbfs"][wi] for a in range(na)], np.float32)
            if na
            else np.zeros(0, np.float32)
        )
        if vals.size == 0 or float(vals.max()) < SILENT_DB:
            ownership.append(
                {
                    "window_idx": wi,
                    "type": "silent",
                    "owner_idx": None,
                    "dbfs": [float(x) for x in vals],
                }
            )
            continue
        order = np.argsort(-vals)
        top = int(order[0])
        sec_db = float(vals[order[1]]) if na > 1 else -160.0
        gap = float(vals[top] - sec_db)
        if top in offscreen or top not in visible:
            ownership.append(
                {
                    "window_idx": wi,
                    "type": "offscreen",
                    "owner_idx": None,
                    "dbfs": [float(x) for x in vals],
                }
            )
        elif na == 1 or gap >= OWN_DOM_DB:
            owned[top][wi] = True
            ownership.append(
                {
                    "window_idx": wi,
                    "type": "own",
                    "owner_idx": top,
                    "dbfs": [float(x) for x in vals],
                }
            )
        else:
            ownership.append(
                {
                    "window_idx": wi,
                    "type": "overlap",
                    "owner_idx": None,
                    "dbfs": [float(x) for x in vals],
                }
            )
    for a in range(na):
        stats[a]["active"] = [bool(x) for x in owned[a]]
    return {"audio_activity": stats, "ownership": ownership, "windows": windows}


def active_weights_from_schedule(schedule):
    acts = schedule.get("audio_activity", [])
    vals = [
        float(np.mean(a.get("active", []))) if a.get("active") else 0.0 for a in acts
    ]
    if not vals:
        return []
    m = max(vals) + 1e-6
    return [v / m for v in vals]


def mouth_motion_windows(gray, faces, windows, normalize=True):
    frame_motions, win_vals = [], []
    for bb in faces:
        m = crop_motion(gray, bb, normalize=normalize)
        frame_motions.append(m)
        vals = []
        for w in windows:
            s = min(max(0, int(w["start_frame"])), len(m))
            e = min(max(s + 1, int(w["end_frame"]) - 1), len(m))
            vals.append(float(np.mean(m[s:e])) if e > s else 0.0)
        win_vals.append(vals)
    return frame_motions, np.asarray(win_vals, np.float32)


def _owner_window_stats(cross, binding_pairs):
    S = np.asarray(cross, np.float32)
    own, nonowner, wrong = [], [], []
    for pair in binding_pairs or []:
        i, j = int(pair["person_idx"]), int(pair["audio_idx"])
        if (
            i < 0
            or j < 0
            or i >= S.shape[0]
            or j >= S.shape[1]
            or not np.isfinite(S[i, j])
        ):
            continue
        own.append(float(S[i, j]))
        nonowner.extend(
            [
                float(S[k, j])
                for k in range(S.shape[0])
                if k != i and np.isfinite(S[k, j])
            ]
        )
        wrong.extend(
            [
                float(S[i, k])
                for k in range(S.shape[1])
                if k != j and np.isfinite(S[i, k])
            ]
        )
    return {
        "owner_sync_mean": float(np.mean(own)) if own else 0.0,
        "nonowner_sync_max": float(max(nonowner)) if nonowner else 0.0,
        "wrong_audio_sync_max": float(max(wrong)) if wrong else 0.0,
    }


def schedule_leakage(mouth_win, schedule, binding_pairs):
    ownership = schedule.get("ownership", [])
    leaks = []
    for pair in binding_pairs or []:
        i, j = int(pair["person_idx"]), int(pair["audio_idx"])
        conf = float(pair.get("confidence", 1.0))
        if i >= mouth_win.shape[0]:
            continue
        bad_idx = [
            w["window_idx"]
            for w in ownership
            if w.get("type") != "overlap"
            and not (w.get("type") == "own" and int(w.get("owner_idx", -1)) == j)
        ]
        bad_idx = [k for k in bad_idx if k < mouth_win.shape[1]]
        leak = float(np.mean(mouth_win[i, bad_idx])) if bad_idx else 0.0
        leaks.append(
            {
                "person_idx": i,
                "audio_idx": j,
                "inactive_windows": bad_idx,
                "leak": leak,
                "confidence": conf,
            }
        )
    if not leaks:
        return 0.0, []
    w = np.asarray([max(0.0, x["confidence"]) for x in leaks], np.float32)
    if float(w.sum()) <= 1e-6:
        w = np.ones(len(leaks), np.float32)
    w /= max(float(w.sum()), 1e-6)
    return float(sum(float(a) * x["leak"] for a, x in zip(w, leaks))), leaks


def all_null_leakage(mouth_win, schedule):
    """Measure visible-mouth motion when the semantic plan has no visible edge."""
    M = int(mouth_win.shape[0]) if getattr(mouth_win, "ndim", 0) == 2 else 0
    nw = mouth_win.shape[1] if M else 0
    bad = []
    for w in schedule.get("ownership", []):
        wi = int(w.get("window_idx", -1))
        if w.get("type") != "overlap" and 0 <= wi < nw:
            bad.append(wi)
    if not M or not bad:
        return 0.0, []
    leaks = [
        {
            "person_idx": i,
            "audio_idx": None,
            "inactive_windows": bad,
            "leak": float(np.mean(mouth_win[i, bad])),
            "confidence": 1.0,
        }
        for i in range(M)
    ]
    return float(np.mean([x["leak"] for x in leaks])), leaks


def windowed_proxy_cross(
    frame_motions, audio_paths, schedule, windows, offset_scale=OFFSET_SCALE
):
    nf, na = len(frame_motions), len(audio_paths)
    cross = np.full((nf, na), np.nan, np.float32)
    offs = np.full((nf, na), np.nan, np.float32)
    stats = [[[] for _ in range(na)] for _ in range(nf)]
    ownership = schedule.get("ownership", [])
    for wi, w in enumerate(windows):
        own = (
            ownership[wi]
            if wi < len(ownership)
            else {"type": "silent", "owner_idx": None}
        )
        if own.get("type") != "own" or own.get("owner_idx") is None:
            continue
        a = int(own["owner_idx"])
        if a >= len(audio_paths):
            continue
        s, e = int(w["start_frame"]), int(w["end_frame"]) - 1
        env = wav_env(audio_paths[a], max(1, e - s), w["start_sec"], w["dur_sec"])
        for f, m in enumerate(frame_motions):
            seg = m[min(s, len(m)) : min(e, len(m))]
            c, lag = lagged_corr(seg, env[: len(seg)])
            eff = c - min(abs(lag), OFFSET_CAP) / max(float(offset_scale), 1e-6)
            stats[f][a].append(
                {
                    "window_idx": wi,
                    "corr": float(c),
                    "offset": int(lag),
                    "effective": float(eff),
                }
            )
    for f in range(nf):
        for a in range(na):
            vals = [x["effective"] for x in stats[f][a]]
            lags = [x["offset"] for x in stats[f][a]]
            if vals:
                cross[f, a] = float(np.median(vals))
                offs[f, a] = float(np.median(lags))
    return cross, offs, stats


def effective_cross(
    conf, offsets=None, offset_scale=OFFSET_SCALE, offset_cap=OFFSET_CAP
):
    S = np.asarray(conf, np.float32)
    if offsets is None:
        return S
    O = np.asarray(offsets, np.float32)
    if O.shape != S.shape:
        return S
    penalty = np.minimum(np.abs(O), float(offset_cap)) / max(float(offset_scale), 1e-6)
    return S - penalty


def binding_margin_reward(
    cross, binding_pairs, weights=None, sync_min=None, margin_min=None
):
    S = np.asarray(cross, np.float32)
    if S.ndim != 2 or S.size == 0 or not binding_pairs:
        return {
            "score": -1e6,
            "binding_valid": False,
            "binding_positive": 0.0,
            "binding_margin": -1e6,
            "binding_pairs_eval": [],
        }
    weights = weights or []
    evals = []
    for pair in binding_pairs:
        i, j = int(pair["person_idx"]), int(pair["audio_idx"])
        aw = float(weights[j]) if j < len(weights) else 1.0
        conf = float(pair.get("confidence", 1.0)) * aw
        if (
            i < 0
            or j < 0
            or i >= S.shape[0]
            or j >= S.shape[1]
            or not np.isfinite(S[i, j])
        ):
            evals.append(
                {
                    "person_idx": i,
                    "audio_idx": j,
                    "positive": None,
                    "margin": -1e6,
                    "confidence": conf,
                }
            )
            continue
        pos = float(S[i, j])
        wrong_audio = [
            S[i, k] for k in range(S.shape[1]) if k != j and np.isfinite(S[i, k])
        ]
        wrong_face = [
            S[k, j] for k in range(S.shape[0]) if k != i and np.isfinite(S[k, j])
        ]
        imp = float(max(wrong_audio + wrong_face)) if wrong_audio or wrong_face else 0.0
        evals.append(
            {
                "person_idx": i,
                "audio_idx": j,
                "positive": pos,
                "impostor": imp,
                "margin": float(pos - imp),
                "confidence": conf,
            }
        )
    wv = np.asarray([max(0.0, e["confidence"]) for e in evals], np.float32)
    if float(wv.sum()) <= 1e-6:
        return {
            "score": -1e6,
            "binding_valid": False,
            "binding_positive": 0.0,
            "binding_margin": -1e6,
            "binding_worst_margin": -1e6,
            "binding_pairs_eval": evals,
            "sync_min": float(SYNC_ABS_MIN if sync_min is None else sync_min),
            "margin_min": float(MARGIN_ABS_MIN if margin_min is None else margin_min),
        }
    wv = wv / max(float(wv.sum()), 1e-6)
    pos = float(
        sum(
            w * (e["positive"] if e["positive"] is not None else 0.0)
            for w, e in zip(wv, evals)
        )
    )
    margin = float(sum(w * e["margin"] for w, e in zip(wv, evals)))
    active = [e for e in evals if e["confidence"] > 0.0]
    worst_margin = float(min(e["margin"] for e in active)) if active else margin
    margins = [e["margin"] for e in active] or [margin]
    positives = [e["positive"] for e in active if e["positive"] is not None] or [pos]
    adaptive_sync_min = float(np.quantile(positives, 0.35))
    adaptive_margin_min = max(0.0, float(np.median(np.maximum(margins, 0.0))) * 0.5)
    gate_sync_min = float(SYNC_ABS_MIN if sync_min is None else sync_min)
    base_margin_min = float(MARGIN_ABS_MIN if margin_min is None else margin_min)
    gate_margin_min = max(base_margin_min, 0.5 * adaptive_margin_min)
    valid = bool(
        pos >= gate_sync_min and worst_margin >= gate_margin_min and margin > 0.0
    )
    score = pos + 4.0 * margin + 2.0 * worst_margin
    if not valid:
        score -= 3.0 * max(0.0, gate_margin_min - worst_margin)
    return {
        "score": float(score),
        "binding_valid": valid,
        "binding_positive": pos,
        "binding_margin": margin,
        "binding_worst_margin": worst_margin,
        "binding_pairs_eval": evals,
        "sync_min": float(gate_sync_min),
        "margin_min": float(gate_margin_min),
        "adaptive_sync_min": float(adaptive_sync_min),
        "adaptive_margin_min": float(adaptive_margin_min),
    }


def diagnose_windows(mouth_win, cross, offs, schedule, speaker_plan):
    pairs = speaker_plan.get("binding_pairs", []) if speaker_plan else []
    a2p = {
        int(p["audio_idx"]): int(p["person_idx"])
        for p in pairs
        if p.get("audio_idx") is not None and p.get("person_idx") is not None
    }
    M = int(mouth_win.shape[0]) if getattr(mouth_win, "ndim", 0) == 2 else 0
    out = []
    for ow in schedule.get("ownership", []):
        wi = int(ow.get("window_idx", 0))
        typ = ow.get("type")
        owner = ow.get("owner_idx")
        etype, sev, person = "ok", 0.0, None
        if typ == "own" and owner is not None and int(owner) in a2p:
            a = int(owner)
            person = a2p[a]
            own_motion = (
                float(mouth_win[person, wi])
                if person < M and wi < mouth_win.shape[1]
                else 0.0
            )
            other_motion = max(
                [
                    float(mouth_win[q, wi])
                    for q in range(M)
                    if q != person and wi < mouth_win.shape[1]
                ]
                or [0.0]
            )
            own_sync = (
                float(cross[person, a])
                if person < cross.shape[0]
                and a < cross.shape[1]
                and np.isfinite(cross[person, a])
                else 0.0
            )
            wrong_sync = max(
                [
                    float(cross[q, a])
                    for q in range(cross.shape[0])
                    if q != person and a < cross.shape[1] and np.isfinite(cross[q, a])
                ]
                or [0.0]
            )
            off = (
                float(offs[person, a])
                if person < offs.shape[0]
                and a < offs.shape[1]
                and np.isfinite(offs[person, a])
                else 0.0
            )
            if wrong_sync > own_sync + 0.05:
                etype, sev = "swap", wrong_sync - own_sync
            elif own_motion < 0.015:
                etype, sev = "miss", 0.015 - own_motion
            elif other_motion > own_motion * 0.8 + 0.01:
                etype, sev = "leak", other_motion - own_motion
            elif abs(off) >= 3:
                etype, sev = "offset", abs(off) / 5.0
        elif typ in ("silent", "bgm", "offscreen"):
            leak = (
                float(np.max(mouth_win[:, wi]))
                if M and wi < mouth_win.shape[1]
                else 0.0
            )
            if leak > 0.015:
                etype, sev = "silence", leak
        out.append(
            {
                "window_idx": wi,
                "type": etype,
                "owner_idx": None if owner is None else int(owner),
                "person_idx": person,
                "severity": float(sev),
            }
        )
    worst = sorted(
        [x for x in out if x["severity"] > 0], key=lambda x: x["severity"], reverse=True
    )[:3]
    return {"window_errors": out, "worst_window_errors": worst}


def _json_matrix(a):
    arr = np.asarray(a)
    return [[None if not np.isfinite(x) else float(x) for x in row] for row in arr]


def _window_log(windows):
    return [
        {k: (int(v) if k.endswith("frame") else float(v)) for k, v in w.items()}
        for w in windows
    ]


def _schedule_summary(schedule):
    return {
        "audio_activity": schedule.get("audio_activity", []),
        "ownership": schedule.get("ownership", []),
        "windows": _window_log(schedule.get("windows", [])),
    }


def visual_stats(frames, faces, base_frames=None):
    arr = np.asarray(frames)
    if arr.ndim != 4 or len(arr) < 2 or not faces:
        return {"visual_noise": 0.0, "temporal_jitter": 0.0, "visual_shift": 0.0}
    noise_vals, jitter_vals, shift_vals = [], [], []
    for bb in faces:
        if not bb:
            continue
        x1, y1, x2, y2 = map(int, bb)
        roi = arr[:, y1:y2, x1:x2].astype(np.float32) / 255.0
        if roi.size == 0:
            continue
        gx = np.abs(roi[:, :, 1:] - roi[:, :, :-1]).mean() if roi.shape[2] > 1 else 0.0
        gy = np.abs(roi[:, 1:, :] - roi[:, :-1, :]).mean() if roi.shape[1] > 1 else 0.0
        noise_vals.append(float(gx + gy))
        jitter_vals.append(float(np.abs(roi[1:] - roi[:-1]).mean()))
        if base_frames is not None:
            base = np.asarray(base_frames)[:, y1:y2, x1:x2].astype(np.float32) / 255.0
            n = min(len(base), len(roi))
            if base.size and n:
                shift_vals.append(float(np.abs(roi[:n] - base[:n]).mean()))
    return {
        "visual_noise": float(np.mean(noise_vals)) if noise_vals else 0.0,
        "temporal_jitter": float(np.mean(jitter_vals)) if jitter_vals else 0.0,
        "visual_shift": float(np.mean(shift_vals)) if shift_vals else 0.0,
    }


def visual_penalty(stats):
    """Shared visual-degradation term used by preview and final rewards."""
    return (
        max(0.0, float(stats.get("visual_noise", 0.0)) - FINAL_NOISE_MAX)
        + max(0.0, float(stats.get("temporal_jitter", 0.0)) - FINAL_JITTER_MAX)
        + max(0.0, float(stats.get("visual_shift", 0.0)) - VISUAL_SHIFT_MAX)
    )


def score_preview_x0(
    preview,
    faces,
    audios,
    speaker_plan,
    step_frac,
    history,
    base_preview=None,
    sens=None,
):
    frames = preview if isinstance(preview, np.ndarray) else tensor_frames(preview)
    base_frames = (
        None
        if base_preview is None
        else (
            base_preview
            if isinstance(base_preview, np.ndarray)
            else tensor_frames(base_preview)
        )
    )
    gray = [f.mean(2) for f in frames]
    windows = make_windows(len(gray))
    schedule = build_schedule(audios, windows, speaker_plan)
    motions, _ = mouth_motion_windows(gray, faces, windows, normalize=True)
    _, mouth_win = mouth_motion_windows(gray, faces, windows, normalize=False)
    cross, offs, win_stats = windowed_proxy_cross(motions, audios, schedule, windows)
    aw = active_weights_from_schedule(schedule)
    pairs = speaker_plan.get("binding_pairs", [])
    all_null = not pairs
    if all_null:
        br = {
            "score": 0.0,
            "binding_valid": True,
            "binding_positive": 0.0,
            "binding_margin": 0.0,
            "binding_worst_margin": 0.0,
            "binding_pairs_eval": [],
        }
        mr = {
            "matching_score": 0.0,
            "matching_alt_score": 0.0,
            "matching_margin": 0.0,
            "matching_valid": True,
            "matching_applicable": False,
        }
    else:
        br = binding_margin_reward(cross, pairs, weights=aw)
        mr = matching_identifiability_reward(cross, pairs, weights=aw)
        mr["matching_applicable"] = True
    diag = diagnose_windows(mouth_win, cross, offs, schedule, speaker_plan)
    leak, leak_pairs = (
        all_null_leakage(mouth_win, schedule)
        if all_null
        else schedule_leakage(mouth_win, schedule, pairs)
    )
    margins = [h.get("binding_margin", 0.0) for h in history] + [br["binding_margin"]]
    drift = max(
        0.0,
        max([margins[i] - margins[i + 1] for i in range(len(margins) - 1)] or [0.0]),
    )
    stable = float(np.quantile(margins, 0.25) - drift)
    stats = visual_stats(frames, faces, base_frames)
    vpen = visual_penalty(stats)
    clean_binding_score = float(
        br["binding_positive"]
        + 4.0 * br["binding_margin"]
        + 2.0 * br["binding_worst_margin"]
    )
    score = (
        clean_binding_score
        + 3.0 * mr["matching_margin"]
        - LEAK_WEIGHT * leak
        - FINAL_VISUAL_WEIGHT * vpen
    )
    out = {
        "score": float(score),
        "binding_positive": br["binding_positive"],
        "binding_margin": br["binding_margin"],
        "binding_worst_margin": br["binding_worst_margin"],
        "binding_valid": br["binding_valid"],
        "binding_pairs_eval": br["binding_pairs_eval"],
        "sync_min": br.get("sync_min"),
        "margin_min": br.get("margin_min"),
        "adaptive_sync_min": br.get("adaptive_sync_min"),
        "adaptive_margin_min": br.get("adaptive_margin_min"),
        **mr,
        **diag,
        "all_null_plan": all_null,
        "audio_active_weights": aw,
        **_schedule_summary(schedule),
        **_owner_window_stats(cross, pairs),
        "cross_proxy": _json_matrix(cross),
        "proxy_offset": _json_matrix(offs),
        "proxy_window_stats": win_stats,
        "clean_binding_score": clean_binding_score,
        "silence_leak_mean": float(leak),
        "silence_leak_by_pair": leak_pairs,
        "audio_sensitivity": sens,
        "visual_penalty": float(vpen),
        "stability": stable,
        "drift": float(drift),
        "step_frac": float(step_frac),
        "windowed_reward": True,
        **stats,
    }
    return out


def process_reward(video, faces, audios, speaker_plan, step_frac, history, sens=None):
    return score_preview_x0(
        video,
        faces,
        audios,
        speaker_plan,
        step_frac,
        history,
        base_preview=None,
        sens=sens,
    )


def accept_candidate(candidate, base, step_frac):
    ok, reason = relative_accept_candidate(candidate, base, step_frac)
    if not ok:
        return ok, reason
    rel_norm = float(candidate.get("velocity_rel_norm", 0.0))
    nonmouth = float(candidate.get("velocity_nonmouth_ratio", 0.0))
    cos = float(candidate.get("velocity_cos", 1.0))
    max_rel = 0.020 if step_frac < 0.55 else 0.012
    if rel_norm > max_rel:
        return False, "velocity_rel_norm"
    if cos < 0.995:
        return False, "velocity_cos"
    if nonmouth > 0.35:
        return False, "nonmouth_velocity"
    candidate["relative_score"] = float(
        candidate.get("relative_score", 0.0)
        - 2.0 * rel_norm
        - 0.5 * max(0.0, 0.995 - cos)
        - 0.5 * max(0.0, nonmouth - 0.20)
    )
    return (candidate["relative_score"] > 0.0), (
        None if candidate["relative_score"] > 0.0 else "velocity_penalty"
    )


def relative_accept_candidate(candidate, base, step_frac):
    owner_gain = candidate.get("binding_positive", 0.0) - base.get(
        "binding_positive", 0.0
    )
    margin_gain = candidate.get("binding_margin", -1e9) - base.get(
        "binding_margin", -1e9
    )
    nonowner_gain = base.get("nonowner_sync_max", 0.0) - candidate.get(
        "nonowner_sync_max", 0.0
    )
    wrong_gain = base.get("wrong_audio_sync_max", 0.0) - candidate.get(
        "wrong_audio_sync_max", 0.0
    )
    leak_gain = base.get("silence_leak_mean", 0.0) - candidate.get(
        "silence_leak_mean", 0.0
    )
    binding_rel = (
        owner_gain + 2.0 * margin_gain + nonowner_gain + wrong_gain + 0.5 * leak_gain
    )
    reward_gain = float(candidate.get("score", -1e9) - base.get("score", -1e9))
    candidate["binding_relative_score"] = float(binding_rel)
    candidate["relative_score"] = reward_gain
    candidate["relative_terms"] = {
        "owner_gain": float(owner_gain),
        "margin_gain": float(margin_gain),
        "nonowner_gain": float(nonowner_gain),
        "wrong_gain": float(wrong_gain),
        "leak_gain": float(leak_gain),
        "reward_gain": reward_gain,
    }
    all_null = bool(
        candidate.get("all_null_plan", False) and base.get("all_null_plan", False)
    )
    if not all_null and binding_rel <= 0.0:
        return False, "relative_binding_score"
    if reward_gain <= 0.0:
        return False, "reward"
    if candidate.get("binding_worst_margin", -1e9) + 0.02 < base.get(
        "binding_worst_margin", -1e9
    ):
        return False, "worst_margin"
    if (
        candidate.get("visual_noise", 0.0)
        > base.get("visual_noise", 0.0) * VISUAL_NOISE_RATIO + VISUAL_NOISE_EPS
    ):
        return False, "noise"
    if candidate.get("visual_shift", 0.0) > VISUAL_SHIFT_MAX:
        return False, "shift"
    if (
        step_frac > 0.65
        and candidate.get("temporal_jitter", 0.0)
        > base.get("temporal_jitter", 0.0) + 0.01
    ):
        return False, "late_jitter"
    return True, None


def save_mp4(video, path, wav, fps=25):
    import imageio.v2 as imageio

    frames = tensor_frames(video, 10000)
    silent = str(path) + ".silent.mp4"
    path = str(path)
    wr = imageio.get_writer(
        silent, fps=fps, quality=8, codec="libx264", pixelformat="yuv420p"
    )
    for f in frames:
        wr.append_data(f)
    wr.close()
    ok = (
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                silent,
                "-t",
                f"{len(frames) / fps}",
                "-i",
                wav,
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-shortest",
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                path,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        ).returncode
        == 0
    )
    if not ok:
        raise RuntimeError("ffmpeg audio muxing failed; silent intermediate retained")
    os.remove(silent)
    return path


def final_reward(
    mp4, faces, audios, syncnet_dir, speaker_plan, history, reference_mp4=None
):
    from control.metrics import eval_clip_windowed

    met = eval_clip_windowed(
        str(mp4),
        faces,
        audios,
        syncnet_dir=syncnet_dir,
        win_sec=WIN_SEC,
        stride_sec=STRIDE_SEC,
        min_track=8,
        speaker_plan=speaker_plan,
    )
    cm = np.asarray(met.get("cross_matrix", []), dtype=np.float32)
    eff = effective_cross(cm, met.get("cross_offset"))
    schedule = {
        "audio_activity": met.get("audio_activity", []),
        "ownership": met.get("ownership", []),
        "windows": met.get("windows", []),
    }
    aw = active_weights_from_schedule(schedule)
    pairs = speaker_plan.get("binding_pairs", [])
    all_null = not pairs
    if all_null:
        br = {
            "score": 0.0,
            "binding_valid": True,
            "binding_positive": 0.0,
            "binding_margin": 0.0,
            "binding_worst_margin": 0.0,
            "binding_pairs_eval": [],
        }
        mr = {
            "matching_score": 0.0,
            "matching_alt_score": 0.0,
            "matching_margin": 0.0,
            "matching_valid": True,
            "matching_applicable": False,
        }
    else:
        br = binding_margin_reward(eff, pairs, weights=aw)
        mr = matching_identifiability_reward(eff, pairs, weights=aw)
        mr["matching_applicable"] = True
    try:
        import imageio.v2 as imageio

        rdr = imageio.get_reader(str(mp4))
        frames = []
        for idx, fr in enumerate(rdr):
            frames.append(fr)
            if idx + 1 >= 10000:
                break
        rdr.close()
        gray = [f.mean(2) for f in frames]
        _, mouth_win = mouth_motion_windows(
            gray, faces, met.get("windows", []), normalize=False
        )
        leak, leak_pairs = (
            all_null_leakage(mouth_win, schedule)
            if all_null
            else schedule_leakage(mouth_win, schedule, pairs)
        )
        reference_frames = None
        if reference_mp4:
            rr = imageio.get_reader(str(reference_mp4))
            reference_frames = []
            for idx, fr in enumerate(rr):
                reference_frames.append(fr)
                if idx + 1 >= 10000:
                    break
            rr.close()
        vst = visual_stats(np.asarray(frames), faces, reference_frames)
    except Exception as e:
        raise RuntimeError("Final video visual/leakage scoring failed") from e
    hs = [h.get("score", 0.0) for h in history]
    margins = [h.get("binding_margin", 0.0) for h in history]
    hscore = float(np.quantile(hs, 0.25)) if hs else 0.0
    mstable = float(np.quantile(margins, 0.25)) if margins else 0.0
    clean_binding_score = float(
        br["binding_positive"]
        + 4.0 * br["binding_margin"]
        + 2.0 * br["binding_worst_margin"]
    )
    vpen = visual_penalty(vst)
    reward = (
        clean_binding_score
        + 3.0 * mr["matching_margin"]
        - LEAK_WEIGHT * leak
        - FINAL_VISUAL_WEIGHT * vpen
    )
    silence_valid = bool(leak <= LEAK_MAX)
    visual_valid = bool(vpen <= 1e-8)
    valid_all = bool(
        br["binding_valid"] and mr["matching_valid"] and silence_valid and visual_valid
    )
    if valid_all:
        failure_reason = None
    elif not silence_valid:
        failure_reason = "failed_silence_leak"
    elif not visual_valid:
        failure_reason = "failed_visual_noise"
    elif not mr.get("matching_valid"):
        failure_reason = "failed_matching_margin"
    else:
        failure_reason = "failed_no_positive_binding_margin"
    met.update(
        {
            "final_cross_effective": _json_matrix(eff)
            if getattr(eff, "ndim", 0) == 2
            else [],
            "all_null_plan": all_null,
            "audio_active_weights": aw,
            **_owner_window_stats(eff, pairs),
            "final_binding_positive": br["binding_positive"],
            "final_binding_margin": br["binding_margin"],
            "final_binding_worst_margin": br["binding_worst_margin"],
            "binding_pairs_eval": br["binding_pairs_eval"],
            "sync_min": br.get("sync_min"),
            "margin_min": br.get("margin_min"),
            "adaptive_sync_min": br.get("adaptive_sync_min"),
            "adaptive_margin_min": br.get("adaptive_margin_min"),
            **mr,
            "history_score": hscore,
            "history_margin_q25": mstable,
            "clean_binding_score": clean_binding_score,
            "silence_leak_mean": float(leak),
            "silence_leak_by_pair": leak_pairs,
            "silence_valid": silence_valid,
            "visual_penalty": float(vpen),
            "visual_valid": visual_valid,
            "reward": float(reward),
            "reward_valid": valid_all,
            "failure_reason": failure_reason,
            "windowed_reward": True,
            **vst,
        }
    )
    return met
