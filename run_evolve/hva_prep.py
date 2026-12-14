from .task_queue import atomic_json
import csv, wave, contextlib, fcntl
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .reward import build_schedule, make_windows
from .trajectory import (
    debug_masks,
    face_masks_image,
    map_bboxes_resize,
    resize_hw,
    speaker_plan_from_clip,
    visible_face_boxes_from_clip,
)


def wav_frames(path, fps=25):
    try:
        with contextlib.closing(wave.open(str(path), "rb")) as f:
            return int(f.getnframes() / f.getframerate() * fps)
    except Exception:
        return 0


def mix_wavs(paths, out, sr=16000):
    xs = []
    try:
        import librosa

        for p in paths:
            x, _ = librosa.load(str(p), sr=sr, mono=True)
            xs.append(x.astype(np.float32))
    except Exception:
        xs = []
        for p in paths:
            with contextlib.closing(wave.open(str(p), "rb")) as f:
                r, n, ch = f.getframerate(), f.getnframes(), f.getnchannels()
                x = (
                    np.frombuffer(f.readframes(n), dtype=np.int16).astype(np.float32)
                    / 32768.0
                )
            if ch > 1 and x.size:
                x = x.reshape(-1, ch).mean(1)
            if r != sr:
                idx = np.linspace(0, len(x) - 1, max(1, int(len(x) * sr / r)))
                x = np.interp(idx, np.arange(len(x)), x).astype(np.float32)
            xs.append(x)
    if not xs or not any(x.size for x in xs):
        raise ValueError("No nonempty input audio to mix")
    n = max(len(x) for x in xs)
    y = np.zeros(n, np.float32)
    for x in xs:
        y[: len(x)] += x
    mx = float(np.max(np.abs(y))) if y.size else 1.0
    if mx > 0.98:
        y = y / mx * 0.98
    try:
        import soundfile as sf

        sf.write(str(out), y, sr)
    except Exception:
        yy = (np.clip(y, -1, 1) * 32767).astype(np.int16)
        with wave.open(str(out), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(sr)
            f.writeframes(yy.tobytes())
    return str(out)


def prep_clip_hva(clip, args, sampler, feature_extractor):
    cdir = Path(args.out_dir) / clip["name"]
    cdir.mkdir(parents=True, exist_ok=True)
    with (cdir / "prep.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _prep_clip_hva(clip, args, sampler, feature_extractor)


def _prep_clip_hva(clip, args, sampler, feature_extractor):
    from hymm_sp.data_kits.audio_dataset import VideoAudioTextLoaderVal

    cdir = Path(args.out_dir) / clip["name"]
    cdir.mkdir(parents=True, exist_ok=True)
    meta_p = cdir / "prep_evolve_v2.json"
    speakers = [dict(x) for x in clip.get("speakers", []) if x.get("audio_wav")]
    if len(speakers) < 1:
        raise RuntimeError("no_audio")
    audios = [s["audio_wav"] for s in speakers]
    src_wh = clip.get("frame_size")
    if not src_wh:
        from PIL import Image

        im = Image.open(clip["first_frame"])
        src_wh = [im.width, im.height]
    target_hw = resize_hw(src_wh, args.image_size)
    speaker_plan = speaker_plan_from_clip({**clip, "speakers": speakers})
    faces_src = visible_face_boxes_from_clip(clip, speakers, speaker_plan)
    if not any(faces_src):
        raise ValueError(
            "clip has no visible face boxes; global person_idx masks cannot be constructed"
        )
    faces_video = map_bboxes_resize(faces_src, src_wh, target_hw)
    face_ms, union_ms = face_masks_image(
        faces_video,
        [target_hw[1], target_hw[0]],
        target_hw,
        expand=float(args.face_expand),
    )
    speaker_face_ms = np.zeros((len(speakers), target_hw[0], target_hw[1]), np.float32)
    for p in speaker_plan.get("binding_pairs", []):
        a, i = int(p["audio_idx"]), int(p["person_idx"])
        if a < len(speaker_face_ms) and i < len(face_ms):
            speaker_face_ms[a] = face_ms[i]
    mix = mix_wavs(audios, cdir / "mix.wav")
    csvp = cdir / "input.csv"
    with open(csvp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["videoid", "image", "audio", "prompt", "fps"])
        w.writeheader()
        w.writerow(
            {
                "videoid": clip["name"],
                "image": clip["first_frame"],
                "audio": mix,
                "prompt": clip.get("prompt", "People having a conversation."),
                "fps": 25,
            }
        )
    ds = VideoAudioTextLoaderVal(
        args.image_size,
        str(csvp),
        text_encoder=sampler.text_encoder,
        text_encoder_2=sampler.text_encoder_2,
        feature_extractor=feature_extractor,
    )
    batch = next(iter(DataLoader(ds, batch_size=1, shuffle=False)))
    if args.infer_min:
        batch["audio_len"][0] = args.sample_n_frames
    frame_cap = min(
        int(args.sample_n_frames),
        min([wav_frames(a) for a in audios] or [args.sample_n_frames]),
    )
    windows = make_windows(frame_cap)
    schedule = build_schedule(audios, windows, speaker_plan)
    active_frames = [[False] * max(1, frame_cap) for _ in audios]
    routed_idx = [-1] * max(1, frame_cap)
    win_votes = [[] for _ in range(max(1, frame_cap))]
    for ow in schedule.get("ownership", []):
        if ow.get("type") != "own" or ow.get("owner_idx") is None:
            continue
        j = int(ow["owner_idx"])
        if j >= len(active_frames):
            continue
        w = windows[int(ow["window_idx"])]
        for t in range(
            max(0, int(w["start_frame"])),
            min(len(active_frames[j]), int(w["end_frame"])),
        ):
            active_frames[j][t] = True
            win_votes[t].append(j)
    for t, votes in enumerate(win_votes):
        if votes:
            routed_idx[t] = max(set(votes), key=votes.count)
    try:
        debug_masks(clip["first_frame"], faces_src, cdir / "debug_faces_src.png")
        debug_masks(clip["first_frame"], faces_video, cdir / "debug_faces_video.png")
    except Exception:
        pass
    routed = np.zeros((1, 1, max(1, frame_cap), target_hw[0], target_hw[1]), np.float32)
    for t, j in enumerate(routed_idx):
        if 0 <= j < speaker_face_ms.shape[0]:
            routed[0, 0, t] = speaker_face_ms[j]
    meta = {
        "name": clip["name"],
        "image_path": clip["first_frame"],
        "mix_wav": mix,
        "audios": audios,
        "faces_src": faces_src,
        "faces_video": faces_video,
        "frame_size": src_wh,
        "target_hw": list(target_hw),
        "speaker_plan": speaker_plan,
        "audio_active_frames": active_frames,
        "routed_face_owner": routed_idx,
        "audio_gate_schedule": schedule,
        "csv": str(csvp),
    }
    atomic_json(meta_p, meta)
    return {
        **meta,
        "batch": batch,
        "speaker_audio_paths": audios,
        "speaker_face_masks_image": torch.from_numpy(
            speaker_face_ms[:, None, None]
        ).float(),
        "union_face_mask_image": torch.from_numpy(union_ms[None]).float(),
        "routed_face_mask_image": torch.from_numpy(routed).float(),
    }
