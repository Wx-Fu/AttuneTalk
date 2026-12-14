import contextlib, math, wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def audio_envelope(wav_path, fps=25):
    with contextlib.closing(wave.open(str(wav_path), "rb")) as f:
        sr, n, ch = f.getframerate(), f.getnframes(), f.getnchannels()
        x = np.frombuffer(f.readframes(n), dtype=np.int16).astype(np.float32)
    if ch > 1 and x.size:
        x = x.reshape(-1, ch).mean(1)
    hop = max(1, int(sr / fps))
    m = int(math.ceil(len(x) / hop))
    e = np.zeros(m, np.float32)
    for i in range(m):
        s = x[i * hop : (i + 1) * hop]
        e[i] = float(np.sqrt(np.mean(s * s) + 1e-8)) if len(s) else 0.0
    e -= e.min() if e.size else 0.0
    e /= e.max() + 1e-8
    return e


def resize_hw(src_wh, image_size):
    w, h = map(float, src_wh)
    scale = float(image_size) / min(w, h)
    nw = round(w * scale / 64) * 64
    nh = round(h * scale / 64) * 64
    long = {704: 1216, 512: 768, 384: 576, 256: 384}.get(
        int(image_size), int(image_size * 1.5)
    )
    if nw * nh > image_size * long:
        scale = math.sqrt(image_size * long / w / h)
        nw = round(w * scale / 64) * 64
        nh = round(h * scale / 64) * 64
    return int(nh), int(nw)


def map_bboxes_resize(faces, src_wh, target_hw):
    sw, sh = map(float, src_wh)
    th, tw = map(float, target_hw)
    out = []
    for bb in faces:
        if not bb:
            out.append(None)
            continue
        x1, y1, x2, y2 = map(float, bb)
        nb = [x1 * tw / sw, y1 * th / sh, x2 * tw / sw, y2 * th / sh]
        nb = [
            max(0, min(tw, nb[0])),
            max(0, min(th, nb[1])),
            max(0, min(tw, nb[2])),
            max(0, min(th, nb[3])),
        ]
        out.append(
            None
            if nb[2] <= nb[0] + 1 or nb[3] <= nb[1] + 1
            else [int(round(v)) for v in nb]
        )
    return out


def _box_mask(bb, src_wh, h, w, lower=False, expand=0.0):
    m = np.zeros((h, w), np.float32)
    if not bb:
        return m
    sw, sh = map(float, src_wh)
    x1, y1, x2, y2 = map(float, bb)
    if lower:
        # Mouth ROI: lower 48% of the original face and 8% total horizontal expansion.
        factor = float(expand) if float(expand) >= 1.0 else 1.0 + float(expand)
        cx, bw = (x1 + x2) / 2, (x2 - x1) * factor
        x1, x2 = cx - bw / 2, cx + bw / 2
        y1 = y1 + 0.52 * (y2 - y1)
    elif expand:
        # Face masks use a multiplicative expansion factor (e.g. 1.4 means 1.4x).
        factor = float(expand) if float(expand) >= 1.0 else 1.0 + float(expand)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        bw, bh = (x2 - x1) * factor, (y2 - y1) * factor
        x1, x2 = cx - bw / 2, cx + bw / 2
        y1, y2 = cy - bh / 2, cy + bh / 2
    gx1 = max(0, min(w - 1, int(x1 / sw * w)))
    gx2 = max(0, min(w, int(math.ceil(x2 / sw * w))))
    gy1 = max(0, min(h - 1, int(y1 / sh * h)))
    gy2 = max(0, min(h, int(math.ceil(y2 / sh * h))))
    if gx2 > gx1 and gy2 > gy1:
        m[gy1:gy2, gx1:gx2] = 1.0
    return m


def mouth_masks(faces, frame_size, h, w):
    ms = [_box_mask(bb, frame_size, h, w, lower=True, expand=0.08) for bb in faces]
    return np.stack(ms, 0) if ms else np.zeros((1, h, w), np.float32)


def face_masks_image(faces, frame_size, target_hw, expand=1.4):
    h, w = map(int, target_hw)
    ms = [_box_mask(bb, frame_size, h, w, lower=False, expand=expand) for bb in faces]
    if not ms:
        ms = [np.ones((h, w), np.float32)]
    arr = np.stack(ms, 0)
    union = np.clip(arr.sum(0, keepdims=True), 0, 1)
    return arr, union


def visible_face_boxes_from_clip(clip, speakers, speaker_plan):
    """Return visible boxes indexed by the VLM's global person_idx."""
    raw_faces = (
        clip.get("faces") or clip.get("face_candidates") or clip.get("face_boxes")
    )
    if raw_faces:
        indexed = {}
        for k, face in enumerate(raw_faces):
            if isinstance(face, dict):
                idx = int(face.get("person_idx", k))
                bb = face.get("bbox_xyxy") or face.get("bbox")
            else:
                idx, bb = k, face
            if bb:
                indexed[idx] = bb
        if indexed:
            return [indexed.get(i) for i in range(max(indexed) + 1)]

    pairs = (speaker_plan or {}).get("binding_pairs", [])
    max_idx = max([int(p["person_idx"]) for p in pairs] or [-1])
    boxes = [None] * (max_idx + 1)
    for p in pairs:
        a, i = int(p["audio_idx"]), int(p["person_idx"])
        if a < len(speakers) and speakers[a].get("bbox_xyxy"):
            boxes[i] = speakers[a]["bbox_xyxy"]
    # Legacy prepared clips may contain only per-speaker boxes. Preserve every
    # remaining visible box without changing already compiled global indices.
    for s in speakers:
        bb = s.get("bbox_xyxy")
        if bb and bb not in boxes:
            try:
                slot = boxes.index(None)
                boxes[slot] = bb
            except ValueError:
                boxes.append(bb)
    return boxes


def speaker_plan_from_clip(clip):
    speakers = clip.get("speakers", [])
    sid_to_audio = {str(s.get("sid", i)): i for i, s in enumerate(speakers)}
    if len(sid_to_audio) != len(speakers):
        raise ValueError("Speaker IDs must be unique")
    if not clip.get("bindings"):
        raise ValueError("An explicit speaker-face binding plan is required")
    pairs, raw = [], []
    seen_sids, seen_faces = set(), set()
    for b in clip.get("bindings", []):
        sid = str(b.get("sid"))
        if sid not in sid_to_audio:
            raise ValueError(f"Unknown speaker ID in binding: {sid}")
        if sid in seen_sids or b.get("implementation_failure"):
            raise ValueError(f"Duplicate or failed binding for speaker: {sid}")
        seen_sids.add(sid)
        r = dict(b)
        r["sid"] = sid
        r["audio_idx"] = int(sid_to_audio[sid])
        confidence = float(r.get("confidence", 1.0))
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("Binding confidence must be finite and in [0, 1]")
        pid = r.get("person_idx")
        if isinstance(pid, str) and pid.isdigit():
            pid = int(pid)
        if type(pid) is int and pid >= 0:
            if pid in seen_faces:
                raise ValueError("Visible bindings must be one-to-one")
            seen_faces.add(pid)
            r["person_idx"] = pid
            pairs.append(
                {
                    "person_idx": pid,
                    "audio_idx": r["audio_idx"],
                    "confidence": confidence,
                    "sid": sid,
                }
            )
        elif pid is None or pid in ("offscreen", "unbound"):
            r["person_idx"] = None
            r["type"] = "offscreen"
        else:
            raise ValueError(f"Invalid person index for {sid}: {pid}")
        raw.append(r)
    if seen_sids != set(sid_to_audio):
        raise ValueError("Every speaker needs an explicit visible or offscreen binding")
    return {"binding_pairs": pairs, "raw_bindings": raw}


def debug_masks(image_path, faces, out_path):
    im = Image.open(image_path).convert("RGB")
    dr = ImageDraw.Draw(im)
    colors = ["red", "lime", "cyan", "yellow"]
    for i, bb in enumerate(faces):
        if bb:
            dr.rectangle(bb, outline=colors[i % len(colors)], width=4)
            dr.text((bb[0], max(0, bb[1] - 16)), str(i), fill=colors[i % len(colors)])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path)
