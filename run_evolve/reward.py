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
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    n = min(len(a), len(b))
    if n < 4:
        return 0.0
    a, b = a[:n], b[:n]
    return (
        float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-6 and np.std(b) > 1e-6 else 0.0
    )


def lagged_corr(a, b, max_lag=LAG_MAX):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    n = min(len(a), len(b))
    if n < 4:
        return 0.0, 0
    a, b = a[:n], b[:n]
    best_c, best_lag = -1e9, 0
    for lag in range(-max_lag, max_lag + 1):
        aa, bb = (
            (a[-lag:], b[: n + lag])
            if lag < 0
            else ((a[: n - lag], b[lag:]) if lag > 0 else (a, b))
        )
        if len(aa) >= 4:
            c = corr(aa, bb)
            if c > best_c:
                best_c, best_lag = c, lag
    return float(best_c if best_c > -1e8 else 0.0), int(best_lag)


def frames_from_video(video, max_frames=10000):
    import torch

    if isinstance(video, np.ndarray):
        arr = video
    elif torch.is_tensor(video):
        v = video.detach().float().cpu()
        if v.ndim == 5:
            v = v[0]
        if v.ndim == 4 and v.shape[0] in (1, 3, 4):
            v = v[:3].permute(1, 2, 3, 0)
        elif v.ndim == 4 and v.shape[-1] in (1, 3, 4):
            v = v[..., :3]
        arr = v.numpy()
    else:
        arr = np.asarray(video)
    if arr.ndim != 4 or arr.shape[-1] not in (1, 3, 4) or not arr.size:
        raise ValueError(
            "Video must contain nonempty [T, H, W, C] RGB/grayscale frames"
        )
    if not np.isfinite(arr).all():
        raise ValueError("Video contains non-finite pixels")
    arr = arr[:max_frames]
    if arr.dtype != np.uint8:
        mn, mx = float(np.nanmin(arr)), float(np.nanmax(arr))
        if mn >= -0.5 and mx <= 1.5:
            arr = np.clip(arr, 0, 1) * 255
        elif mn >= -1.5 and mx <= 1.5:
            arr = (np.clip(arr, -1, 1) + 1) * 127.5
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 4 and arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    return np.ascontiguousarray(arr[..., :3])


def make_windows(
    num_frames, fps=FPS, win_sec=WIN_SEC, stride_sec=STRIDE_SEC, audio_start_sec=0.0
):
    win, stride = (
        max(8, int(round(win_sec * fps))),
        max(1, int(round(stride_sec * fps))),
    )
    if num_frames <= 0:
        return []
    starts = [0] if num_frames < win else list(range(0, num_frames - win + 1, stride))
    if starts and starts[-1] + win < num_frames:
        s = max(0, num_frames - win)
        if s > starts[-1]:
            starts.append(s)
    out = []
    for s in starts:
        e = min(num_frames, s + win)
        out.append(
            {
                "start_frame": int(s),
                "end_frame": int(e),
                "start_sec": audio_start_sec + s / fps,
                "end_sec": audio_start_sec + e / fps,
                "dur_sec": (e - s) / fps,
            }
        )
    return out


def audio_activity_windows(audio_path, windows):
    rms, dbs = [], []
    for w in windows:
        x, _ = _read_wav(audio_path, w["start_sec"], w["dur_sec"])
        xf = x.astype(np.float32) / 32768.0 if x.size else np.zeros(1, np.float32)
        r = float(np.sqrt(np.mean(xf**2)) + 1e-8)
        rms.append(r)
        dbs.append(float(20 * np.log10(r)))
    return {
        "rms": [float(x) for x in rms],
        "dbfs": [float(x) for x in dbs],
        "active": [False for _ in dbs],
    }


def _plan_sets(speaker_plan, na):
    visible = {
        int(p["audio_idx"])
        for p in (speaker_plan or {}).get("binding_pairs", [])
        if p.get("audio_idx") is not None
    }
    off = {
        int(b["audio_idx"])
        for b in (speaker_plan or {}).get("raw_bindings", [])
        if b.get("audio_idx") is not None
        and (b.get("person_idx") is None or b.get("type") == "offscreen")
    }
    if not visible and not off:
        visible = set(range(na))
    return {a for a in visible if a < na}, {a for a in off if a < na}


def build_schedule(audio_paths, windows, speaker_plan=None):
    stats = [audio_activity_windows(a, windows) for a in audio_paths]
    na, nw = len(stats), len(windows)
    visible, off = _plan_sets(speaker_plan, na)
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
        sec = float(vals[order[1]]) if na > 1 else -160.0
        if top in off or top not in visible:
            typ, owner = "offscreen", None
        elif na == 1 or float(vals[top] - sec) >= OWN_DOM_DB:
            typ, owner = "own", top
            owned[top][wi] = True
        else:
            typ, owner = "overlap", None
        ownership.append(
            {
                "window_idx": wi,
                "type": typ,
                "owner_idx": owner,
                "dbfs": [float(x) for x in vals],
            }
        )
    for a in range(na):
        stats[a]["active"] = [bool(x) for x in owned[a]]
    return {"audio_activity": stats, "ownership": ownership, "windows": windows}


def active_weights_from_schedule(schedule):
    vals = [
        float(np.mean(a.get("active", []))) if a.get("active") else 0.0
        for a in schedule.get("audio_activity", [])
    ]
    if not vals:
        return []
    m = max(vals) + 1e-6
    return [v / m for v in vals]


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


def mouth_motion_windows(gray, faces, windows, normalize=True):
    fm, win_vals = [], []
    for bb in faces:
        m = crop_motion(gray, bb, normalize=normalize)
        fm.append(m)
        vals = []
        for w in windows:
            s, e = (
                min(max(0, int(w["start_frame"])), len(m)),
                min(max(1, int(w["end_frame"]) - 1), len(m)),
            )
            vals.append(float(np.mean(m[s:e])) if e > s else 0.0)
        win_vals.append(vals)
    return fm, np.asarray(win_vals, np.float32)


def windowed_proxy_cross(frame_motions, audio_paths, schedule, windows):
    nf, na = len(frame_motions), len(audio_paths)
    cross = np.full((nf, na), np.nan, np.float32)
    offs = np.full((nf, na), np.nan, np.float32)
    stats = [[[] for _ in range(na)] for _ in range(nf)]
    for wi, w in enumerate(windows):
        own = (
            schedule.get("ownership", [])[wi]
            if wi < len(schedule.get("ownership", []))
            else {}
        )
        if own.get("type") != "own" or own.get("owner_idx") is None:
            continue
        a = int(own["owner_idx"])
        if a >= na:
            continue
        s, e = int(w["start_frame"]), int(w["end_frame"]) - 1
        env = wav_env(audio_paths[a], max(1, e - s), w["start_sec"], w["dur_sec"])
        for f, m in enumerate(frame_motions):
            seg = m[min(s, len(m)) : min(e, len(m))]
            c, lag = lagged_corr(seg, env[: len(seg)])
            eff = c - min(abs(lag), OFFSET_CAP) / max(OFFSET_SCALE, 1e-6)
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


def binding_margin_reward(cross, binding_pairs, weights=None):
    S = np.asarray(cross, np.float32)
    if S.ndim != 2 or S.size == 0 or not binding_pairs:
        return {
            "score": -1e6,
            "binding_valid": False,
            "binding_positive": 0.0,
            "binding_margin": -1e6,
            "binding_worst_margin": -1e6,
            "binding_pairs_eval": [],
        }
    evals = []
    for p in binding_pairs:
        i, j = int(p["person_idx"]), int(p["audio_idx"])
        conf = float(p.get("confidence", 1.0)) * (
            float(weights[j]) if weights and j < len(weights) else 1.0
        )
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
        imp = [
            S[i, k] for k in range(S.shape[1]) if k != j and np.isfinite(S[i, k])
        ] + [S[k, j] for k in range(S.shape[0]) if k != i and np.isfinite(S[k, j])]
        imp = float(max(imp)) if imp else 0.0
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
    w = np.asarray([max(0.0, e["confidence"]) for e in evals], np.float32)
    if float(w.sum()) <= 1e-6:
        return {
            "score": -1e6,
            "binding_valid": False,
            "binding_positive": 0.0,
            "binding_margin": -1e6,
            "binding_worst_margin": -1e6,
            "binding_pairs_eval": evals,
            "sync_min": SYNC_ABS_MIN,
            "margin_min": MARGIN_ABS_MIN,
        }
    w /= max(float(w.sum()), 1e-6)
    pos = float(
        sum(
            ww * (e["positive"] if e["positive"] is not None else 0.0)
            for ww, e in zip(w, evals)
        )
    )
    margin = float(sum(ww * e["margin"] for ww, e in zip(w, evals)))
    active = [e for e in evals if e["confidence"] > 0.0]
    worst = float(min(e["margin"] for e in active)) if active else margin
    valid = bool(pos >= SYNC_ABS_MIN and worst >= MARGIN_ABS_MIN and margin > 0.0)
    score = (
        pos
        + 4.0 * margin
        + 2.0 * worst
        - (0.0 if valid else 3.0 * max(0.0, MARGIN_ABS_MIN - worst))
    )
    return {
        "score": float(score),
        "binding_valid": valid,
        "binding_positive": pos,
        "binding_margin": margin,
        "binding_worst_margin": worst,
        "binding_pairs_eval": evals,
        "sync_min": SYNC_ABS_MIN,
        "margin_min": MARGIN_ABS_MIN,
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
    return [
        [None if not np.isfinite(x) else float(x) for x in row] for row in np.asarray(a)
    ]


def _owner_stats(cross, pairs):
    S = np.asarray(cross, np.float32)
    own, non, wrong = [], [], []
    for p in pairs or []:
        i, j = int(p["person_idx"]), int(p["audio_idx"])
        if 0 <= i < S.shape[0] and 0 <= j < S.shape[1] and np.isfinite(S[i, j]):
            own.append(float(S[i, j]))
            non += [
                float(S[k, j])
                for k in range(S.shape[0])
                if k != i and np.isfinite(S[k, j])
            ]
            wrong += [
                float(S[i, k])
                for k in range(S.shape[1])
                if k != j and np.isfinite(S[i, k])
            ]
    return {
        "owner_sync_mean": float(np.mean(own)) if own else 0.0,
        "nonowner_sync_max": float(max(non)) if non else 0.0,
        "wrong_audio_sync_max": float(max(wrong)) if wrong else 0.0,
    }


def schedule_leakage(mouth_win, schedule, pairs):
    leaks = []
    for p in pairs or []:
        i, j = int(p["person_idx"]), int(p["audio_idx"])
        if i >= mouth_win.shape[0]:
            continue
        bad = [
            w["window_idx"]
            for w in schedule.get("ownership", [])
            if w.get("type") != "overlap"
            and not (w.get("type") == "own" and int(w.get("owner_idx", -1)) == j)
        ]
        bad = [k for k in bad if k < mouth_win.shape[1]]
        leaks.append(
            {
                "person_idx": i,
                "audio_idx": j,
                "inactive_windows": bad,
                "leak": float(np.mean(mouth_win[i, bad])) if bad else 0.0,
                "confidence": float(p.get("confidence", 1.0)),
            }
        )
    if not leaks:
        return 0.0, []
    w = np.asarray([max(0.0, x["confidence"]) for x in leaks], np.float32)
    w = (
        w / max(float(w.sum()), 1e-6)
        if float(w.sum()) > 1e-6
        else np.ones(len(leaks)) / len(leaks)
    )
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


def visual_stats(frames, faces, base_frames=None):
    arr = np.asarray(frames)
    if arr.ndim != 4 or len(arr) < 2:
        return {"visual_noise": 0.0, "temporal_jitter": 0.0, "visual_shift": 0.0}
    ns, js, ss = [], [], []
    for bb in faces:
        if not bb:
            continue
        x1, y1, x2, y2 = map(int, bb)
        roi = arr[:, y1:y2, x1:x2].astype(np.float32) / 255.0
        if roi.size == 0:
            continue
        ns.append(
            float(
                (
                    np.abs(roi[:, :, 1:] - roi[:, :, :-1]).mean()
                    if roi.shape[2] > 1
                    else 0
                )
                + (np.abs(roi[:, 1:] - roi[:, :-1]).mean() if roi.shape[1] > 1 else 0)
            )
        )
        js.append(float(np.abs(roi[1:] - roi[:-1]).mean()))
        if base_frames is not None:
            base = np.asarray(base_frames)[:, y1:y2, x1:x2].astype(np.float32) / 255.0
            n = min(len(base), len(roi))
            if n:
                ss.append(float(np.abs(roi[:n] - base[:n]).mean()))
    return {
        "visual_noise": float(np.mean(ns)) if ns else 0.0,
        "temporal_jitter": float(np.mean(js)) if js else 0.0,
        "visual_shift": float(np.mean(ss)) if ss else 0.0,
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
    audio_start_sec=0.0,
):
    frames = frames_from_video(preview)
    base = None if base_preview is None else frames_from_video(base_preview)
    gray = [f.mean(2) for f in frames]
    windows = make_windows(len(gray), audio_start_sec=audio_start_sec)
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
        br = binding_margin_reward(cross, pairs, aw)
        mr = matching_identifiability_reward(cross, pairs, aw)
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
    stats = visual_stats(frames, faces, base)
    vpen = visual_penalty(stats)
    clean = float(
        br["binding_positive"]
        + 4.0 * br["binding_margin"]
        + 2.0 * br["binding_worst_margin"]
    )
    score = (
        clean
        + 3.0 * mr["matching_margin"]
        - LEAK_WEIGHT * leak
        - FINAL_VISUAL_WEIGHT * vpen
    )
    out = {
        **br,
        **mr,
        **diag,
        "score": float(score),
        "all_null_plan": all_null,
        "audio_active_weights": aw,
        "audio_activity": schedule.get("audio_activity", []),
        "ownership": schedule.get("ownership", []),
        "windows": schedule.get("windows", []),
        **_owner_stats(cross, pairs),
        "cross_proxy": _json_matrix(cross),
        "proxy_offset": _json_matrix(offs),
        "proxy_window_stats": win_stats,
        "clean_binding_score": clean,
        "silence_leak_mean": float(leak),
        "silence_leak_by_pair": leak_pairs,
        "visual_penalty": float(vpen),
        "stability": stable,
        "drift": float(drift),
        "step_frac": float(step_frac),
        "audio_start_sec": float(audio_start_sec),
        **stats,
    }
    return out


def accept_candidate(cand, base, step_frac):
    owner_gain = cand.get("binding_positive", 0.0) - base.get("binding_positive", 0.0)
    margin_gain = cand.get("binding_margin", -1e9) - base.get("binding_margin", -1e9)
    match_gain = cand.get("matching_margin", 0.0) - base.get("matching_margin", 0.0)
    non_gain = base.get("nonowner_sync_max", 0.0) - cand.get("nonowner_sync_max", 0.0)
    wrong_gain = base.get("wrong_audio_sync_max", 0.0) - cand.get(
        "wrong_audio_sync_max", 0.0
    )
    leak_gain = base.get("silence_leak_mean", 0.0) - cand.get("silence_leak_mean", 0.0)
    binding_rel = (
        owner_gain
        + 2 * margin_gain
        + 2.5 * match_gain
        + non_gain
        + wrong_gain
        + 0.5 * leak_gain
    )
    reward_gain = float(cand.get("score", -1e9) - base.get("score", -1e9))
    cand["binding_relative_score"] = float(binding_rel)
    cand["relative_score"] = reward_gain
    cand["relative_terms"] = {
        "owner_gain": float(owner_gain),
        "margin_gain": float(margin_gain),
        "matching_gain": float(match_gain),
        "nonowner_gain": float(non_gain),
        "wrong_gain": float(wrong_gain),
        "leak_gain": float(leak_gain),
        "reward_gain": reward_gain,
    }
    all_null = bool(
        cand.get("all_null_plan", False) and base.get("all_null_plan", False)
    )
    if not all_null and binding_rel <= 0:
        return False, "relative_binding_score"
    if reward_gain <= 0:
        return False, "reward"
    if cand.get("binding_worst_margin", -1e9) + 0.02 < base.get(
        "binding_worst_margin", -1e9
    ):
        return False, "worst_margin"
    if cand.get("matching_margin", -1e9) + 0.02 < base.get("matching_margin", -1e9):
        return False, "matching_margin"
    if (
        cand.get("visual_noise", 0.0)
        > base.get("visual_noise", 0.0) * VISUAL_NOISE_RATIO + VISUAL_NOISE_EPS
    ):
        return False, "noise"
    if cand.get("visual_shift", 0.0) > VISUAL_SHIFT_MAX:
        return False, "shift"
    if (
        step_frac > 0.65
        and cand.get("temporal_jitter", 0.0) > base.get("temporal_jitter", 0.0) + 0.01
    ):
        return False, "late_jitter"
    rel_norm = float(cand.get("velocity_rel_norm", 0.0))
    nonmouth = float(cand.get("velocity_nonmouth_ratio", 0.0))
    cos = float(cand.get("velocity_cos", 1.0))
    max_rel = 0.020 if step_frac < 0.55 else 0.012
    if rel_norm > max_rel:
        return False, "velocity_rel_norm"
    if cos < 0.995:
        return False, "velocity_cos"
    if nonmouth > 0.35:
        return False, "nonmouth_velocity"
    cand["relative_score"] = float(
        cand["relative_score"]
        - 2.0 * rel_norm
        - 0.5 * max(0.0, 0.995 - cos)
        - 0.5 * max(0.0, nonmouth - 0.20)
    )
    return (cand["relative_score"] > 0.0), (
        None if cand["relative_score"] > 0.0 else "velocity_penalty"
    )


def effective_cross(conf, offsets=None):
    S = np.asarray(conf, np.float32)
    if offsets is None or np.asarray(offsets).shape != S.shape:
        return S
    return S - np.minimum(np.abs(np.asarray(offsets, np.float32)), OFFSET_CAP) / max(
        OFFSET_SCALE, 1e-6
    )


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
    eff = effective_cross(
        np.asarray(met.get("cross_matrix", []), np.float32), met.get("cross_offset")
    )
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
        br = binding_margin_reward(eff, pairs, aw)
        mr = matching_identifiability_reward(eff, pairs, aw)
        mr["matching_applicable"] = True
    try:
        import imageio.v2 as imageio

        frames = []
        rdr = imageio.get_reader(str(mp4))
        for k, fr in enumerate(rdr):
            frames.append(fr)
            if k > 10000:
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
            for k, fr in enumerate(rr):
                reference_frames.append(fr)
                if k > 10000:
                    break
            rr.close()
        vst = visual_stats(np.asarray(frames), faces, reference_frames)
    except Exception as e:
        raise RuntimeError("Final video visual/leakage scoring failed") from e
    clean = float(
        br["binding_positive"]
        + 4 * br["binding_margin"]
        + 2 * br["binding_worst_margin"]
    )
    vpen = visual_penalty(vst)
    reward = (
        clean
        + 3.0 * mr["matching_margin"]
        - LEAK_WEIGHT * leak
        - FINAL_VISUAL_WEIGHT * vpen
    )
    met.update(
        {
            "final_cross_effective": _json_matrix(eff)
            if getattr(eff, "ndim", 0) == 2
            else [],
            "all_null_plan": all_null,
            "audio_active_weights": aw,
            **_owner_stats(eff, pairs),
            "final_binding_positive": br["binding_positive"],
            "final_binding_margin": br["binding_margin"],
            "final_binding_worst_margin": br["binding_worst_margin"],
            "binding_pairs_eval": br["binding_pairs_eval"],
            "clean_binding_score": clean,
            "silence_leak_mean": float(leak),
            "silence_leak_by_pair": leak_pairs,
            "silence_valid": bool(leak <= LEAK_MAX),
            "visual_penalty": float(vpen),
            "visual_valid": bool(vpen <= 1e-8),
            "reward": float(reward),
            "reward_valid": bool(
                br["binding_valid"]
                and mr["matching_valid"]
                and leak <= LEAK_MAX
                and vpen <= 1e-8
            ),
            **mr,
            **vst,
        }
    )
    return met
