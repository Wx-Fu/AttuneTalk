"""Unified memory pipeline: face detection + voice embedding + VLM binding.

Multi-GPU: spawns one worker per GPU, each running the full pipeline on its shard.
Within each worker: CPU thread pool prefetches ffmpeg outputs ahead of GPU.

Output per video: <output_root>/<name>.bind.json

Usage:
  python run_memory.py --source hq --ngpus 8
  python run_memory.py --source easycom --ngpus 4 --limit 50
  python run_memory.py --source hq --ngpus 1 --gpu_offset 2  # use cuda:2 only
"""

import argparse
import json
import os
import subprocess
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context

_mp = get_context("spawn")
Process, Queue = _mp.Process, _mp.Queue
from pathlib import Path
from queue import Empty
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml
from PIL import Image
from tqdm import tqdm

warnings.filterwarnings("ignore")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

CFG_PATH = Path(__file__).parent / "pipeline.yaml"


def load_cfg(p: Path = CFG_PATH) -> dict:
    return yaml.safe_load(open(p))


# ============================================================
# Image loading (PIL-based, no cv2/libGL dependency)
# ============================================================


def load_image_bgr(path: Path) -> Optional[np.ndarray]:
    """Load image as BGR numpy array (what insightface expects)."""
    try:
        img = Image.open(str(path)).convert("RGB")
        return np.array(img)[:, :, ::-1].copy()  # RGB -> BGR
    except Exception:
        return None


# ============================================================
# Video locator
# ============================================================


def find_video(name: str, vroot: Path, recursive: bool) -> Optional[Path]:
    # EasyCom: "Session_X__<recording>" -> Session_X/<recording>.mp4
    if "__" in name:
        sess, rec = name.split("__", 1)
        for ext in (".mp4", ".mkv", ".avi", ".mov"):
            p = vroot / sess / f"{rec}{ext}"
            if p.exists():
                return p
    # Direct match
    for ext in (".mp4", ".mkv", ".avi", ".mov", ".wav"):
        p = vroot / f"{name}{ext}"
        if p.exists():
            return p
    # HQ-OpenHumanVid: videos live under part_XXX_flat/<hash>.mp4 (flat) or
    # part_XXX/<hash[0:2]>/<hash[2:4]>/<hash>.mp4 (nested).
    if len(name) == 32 and all(c in "0123456789abcdef" for c in name):
        prefix1, prefix2 = name[:2], name[2:4]
        for part_dir in vroot.iterdir():
            if not part_dir.name.startswith("part_"):
                continue
            for p in (
                part_dir / f"{name}.mp4",  # flat
                part_dir / prefix1 / prefix2 / f"{name}.mp4",
            ):  # nested
                if p.exists():
                    return p
    # Last resort: recursive glob (slow; only if enabled)
    if recursive:
        hit = next(vroot.rglob(f"{name}.mp4"), None)
        if hit:
            return hit
    return None


# ============================================================
# CPU extraction (threaded prefetch)
# ============================================================


def extract_first_frame(video: Path, dst: Path) -> bool:
    if dst.exists():
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(video),
        "-vframes",
        "1",
        "-q:v",
        "2",
        str(dst),
    ]
    return subprocess.run(cmd, capture_output=True).returncode == 0 and dst.exists()


def extract_audio_clip(
    video: Path, start: float, end: float, dst: Path, sr: int = 16000
) -> bool:
    if dst.exists():
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    dur = max(end - start, 0.05)
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-ss",
        f"{start:.3f}",
        "-t",
        f"{dur:.3f}",
        "-i",
        str(video),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sr),
        str(dst),
    ]
    return subprocess.run(cmd, capture_output=True).returncode == 0 and dst.exists()


def prefetch_one(name: str, src: dict, cfg: dict, work_dir: Path):
    """CPU-only: extract frame + audio clips. Returns prepared data dict or None.
    Returns the string "short" if the clip is too short to be usable downstream."""
    spk_json = Path(src["speaker_json_root"]) / f"{name}.json"
    if not spk_json.exists():
        return None
    payload = json.loads(spk_json.read_text())
    speakers = [str(s) for s in payload.get("speakers") or []]
    if not speakers:
        return None

    # Video-length filter: total span of diarization must clear the minimum
    # usable length for downstream generation (>=81 frames / 25fps ~= 3.3s).
    diar = payload.get("diar", [])
    min_video_dur = cfg.get("run", {}).get("min_video_dur", 3.3)
    if diar:
        span = max(float(d["end"]) for d in diar) - min(float(d["start"]) for d in diar)
        if span < min_video_dur:
            return "short"

    video = find_video(
        name, Path(src["video_root"]), src.get("video_search_recursive", False)
    )
    if video is None:
        return None

    frame_path = work_dir / f"{name}.jpg"
    if not extract_first_frame(video, frame_path):
        return None

    sr = cfg["audio"]["sample_rate"]
    top_k = cfg["audio"]["rep_top_k"]
    min_dur = cfg["audio"]["min_utt_dur"]
    max_dur = cfg["audio"]["max_concat_dur"]
    diar = payload.get("diar", [])

    # Pick segments per speaker
    audio_clips: Dict[str, List[Path]] = {}
    for spk in speakers:
        segs = [
            (float(d["start"]), float(d["end"]))
            for d in diar
            if str(d["speaker"]) == spk
            and float(d["end"]) - float(d["start"]) >= min_dur
        ]
        if not segs:
            segs = [
                (float(d["start"]), float(d["end"]))
                for d in diar
                if str(d["speaker"]) == spk
            ]
        segs.sort(key=lambda x: -(x[1] - x[0]))
        segs = segs[:top_k]

        clips, cum = [], 0.0
        for j, (s, e) in enumerate(segs):
            dur = min(e - s, max_dur - cum)
            if dur <= 0.1:
                break
            wav_path = work_dir / f"{name}_{spk}_{j}.wav"
            if extract_audio_clip(video, s, s + dur, wav_path, sr):
                clips.append(wav_path)
            cum += dur
            if cum >= max_dur:
                break
        audio_clips[spk] = clips

    return {
        "name": name,
        "payload": payload,
        "speakers": speakers,
        "frame_path": frame_path,
        "audio_clips": audio_clips,
    }


# ============================================================
# GPU models (loaded once per worker)
# ============================================================


class FaceDetector:
    def __init__(self, cfg: dict, device_id: int):
        from insightface.app import FaceAnalysis

        root = cfg["models"]["insightface_root"]
        os.environ.setdefault("INSIGHTFACE_HOME", root)
        # ctx_id < 0 => CPU: pin the CPU execution provider so onnxruntime does
        # not try (and fail) to grab CUDA.
        providers = (
            ["CPUExecutionProvider"]
            if device_id < 0
            else ["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
        self.app = FaceAnalysis(
            name=cfg["models"]["insightface_pack"],
            root=root,
            allowed_modules=["detection", "genderage"],
            providers=providers,
        )
        det = cfg["face"]["det_size"]
        self.app.prepare(ctx_id=device_id, det_size=(det, det))
        self.min_pix = cfg["face"]["min_face_pix"]

    def detect(self, img_bgr):
        out = []
        for f in self.app.get(img_bgr):
            x1, y1, x2, y2 = [int(v) for v in f.bbox]
            if min(x2 - x1, y2 - y1) < self.min_pix:
                continue
            out.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "det_score": round(float(f.det_score), 3),
                    "gender": "male" if int(f.gender) == 1 else "female",
                    "age": int(f.age),
                }
            )
        out.sort(key=lambda d: d["bbox"][0])
        for i, d in enumerate(out):
            d["person_idx"] = i
        return out


class VoiceEmbedder:
    def __init__(self, cfg: dict, device: str):
        import torch
        import importlib

        # Import ResNet34 directly, bypassing wespeaker/__init__.py which pulls
        # silero_vad, torchaudio, etc. We only need the model definition.
        repo = cfg["models"]["wespeaker_repo"]
        sys.path.insert(0, repo)
        # Block wespeaker's __init__ from executing
        import types

        sys.modules.setdefault("wespeaker", types.ModuleType("wespeaker"))
        sys.modules.setdefault("wespeaker.models", types.ModuleType("wespeaker.models"))
        # Now load just the files we need
        import importlib.util

        for mod_name, rel_path in [
            ("wespeaker.models.pooling_layers", "wespeaker/models/pooling_layers.py"),
            ("wespeaker.models.resnet", "wespeaker/models/resnet.py"),
        ]:
            spec = importlib.util.spec_from_file_location(
                mod_name, f"{repo}/{rel_path}"
            )
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
        ResNet34 = sys.modules["wespeaker.models.resnet"].ResNet34
        self.torch = torch
        self.device = torch.device(device)
        self.sr = cfg["audio"]["sample_rate"]
        model_dir = Path(cfg["models"]["wespeaker_model_dir"])
        self.model = ResNet34(
            feat_dim=80, embed_dim=256, pooling_func="TSTP", two_emb_layer=False
        )
        ckpt = next(model_dir.glob("*.pt"), None) or next(model_dir.glob("*.bin"))

        # This ckpt is pyannote-wrapped. Extract raw state_dict without importing pyannote.
        sd = self._load_state_dict_raw(ckpt, torch)
        for pref in (
            "model.",
            "module.",
            "speaker_model.",
            "speaker_encoder.",
            "embedding_model.",
        ):
            if all(k.startswith(pref) or "." not in k for k in sd):
                sd = {
                    k[len(pref) :] if k.startswith(pref) else k: v
                    for k, v in sd.items()
                }
                break
        self.model.load_state_dict(sd, strict=False)
        self.model.eval().to(self.device)

    @staticmethod
    def _load_state_dict_raw(ckpt_path: Path, torch_mod):
        """Load state_dict bypassing torch.load to avoid pyannote import chain."""
        import pickle
        import io
        import zipfile

        class _Dummy:
            def __init__(self, *a, **k):
                pass

            def __setstate__(self, state):
                if isinstance(state, dict):
                    self.__dict__.update(state)

            def state_dict(self):
                # Look for nested OrderedDict with tensors
                for v in self.__dict__.values():
                    if (
                        isinstance(v, dict)
                        and v
                        and hasattr(next(iter(v.values()), None), "shape")
                    ):
                        return v
                return {}

        class _TorchUnpickler(pickle.Unpickler):
            def find_class(self, module, name):
                safe = (
                    "torch",
                    "numpy",
                    "collections",
                    "builtins",
                    "_codecs",
                    "copyreg",
                    "functools",
                )
                if any(module.startswith(p) for p in safe):
                    return super().find_class(module, name)
                return _Dummy

            def persistent_load(self, pid):
                return self._pload(pid)

        # Open the zip and manually handle torch's storage format
        with zipfile.ZipFile(str(ckpt_path)) as zf:
            pkl_names = [n for n in zf.namelist() if n.endswith("data.pkl")]
            if not pkl_names:
                raise RuntimeError(f"no data.pkl in {ckpt_path}")
            data_prefix = pkl_names[0].rsplit("data.pkl", 1)[0]

            storage_cache = {}

            def persistent_load_fn(pid):
                # pid format: ('storage', StorageClass, key, device, numel)
                if not isinstance(pid, tuple) or len(pid) < 5:
                    return None
                _, storage_cls, key, device, numel = pid[:5]
                if key in storage_cache:
                    return storage_cache[key]
                data_path = f"{data_prefix}data/{key}"
                raw = zf.read(data_path)
                # Determine dtype from storage class name
                dtype_map = {
                    "FloatStorage": torch_mod.float32,
                    "HalfStorage": torch_mod.float16,
                    "BFloat16Storage": torch_mod.bfloat16,
                    "DoubleStorage": torch_mod.float64,
                    "LongStorage": torch_mod.int64,
                    "IntStorage": torch_mod.int32,
                    "ShortStorage": torch_mod.int16,
                    "ByteStorage": torch_mod.uint8,
                }
                cls_name = (
                    storage_cls.__name__
                    if hasattr(storage_cls, "__name__")
                    else type(storage_cls).__name__
                )
                dtype = dtype_map.get(cls_name, torch_mod.float32)
                # Return a typed storage (not UntypedStorage)
                tensor = torch_mod.frombuffer(bytearray(raw), dtype=dtype)
                storage_cache[key] = tensor.storage()
                return storage_cache[key]

            pkl_bytes = zf.read(pkl_names[0])
            unpickler = _TorchUnpickler(io.BytesIO(pkl_bytes))
            unpickler._pload = persistent_load_fn
            obj = unpickler.load()

        # Extract state_dict
        if isinstance(obj, dict):
            sd = obj.get("state_dict", obj)
        elif hasattr(obj, "state_dict") and callable(obj.state_dict):
            sd = obj.state_dict()
        elif hasattr(obj, "__dict__"):
            # Search attributes for tensor dict
            sd = {}
            for v in obj.__dict__.values():
                if isinstance(v, dict) and v:
                    sample = next(iter(v.values()), None)
                    if hasattr(sample, "shape"):
                        sd = v
                        break
        else:
            sd = {}

        return {k: v for k, v in sd.items() if hasattr(v, "shape")}

    def embed(self, wav_path: Path) -> Optional[np.ndarray]:
        import soundfile as sf
        import torch

        wav, sr = sf.read(str(wav_path), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != self.sr:
            # Simple resample via linear interpolation
            import numpy as _np

            ratio = self.sr / sr
            new_len = int(len(wav) * ratio)
            indices = _np.linspace(0, len(wav) - 1, new_len)
            wav = _np.interp(indices, _np.arange(len(wav)), wav).astype(_np.float32)
            sr = self.sr
        pcm = torch.from_numpy(wav).unsqueeze(0)  # [1, T]
        if pcm.numel() < self.sr * 0.5:
            return None
        # Compute fbank features manually (compatible with kaldi fbank)
        try:
            import torchaudio.compliance.kaldi as kaldi

            feat = kaldi.fbank(
                pcm,
                num_mel_bins=80,
                frame_length=25,
                frame_shift=10,
                sample_frequency=self.sr,
                window_type="hamming",
            )
        except Exception:
            # Fallback: use torchaudio functional if kaldi unavailable
            return None
        feat = (feat - feat.mean(0)).unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            out = self.model(feat)
            out = out[-1] if isinstance(out, tuple) else out
        v = out[0].detach().float().cpu().numpy()
        return (v / (np.linalg.norm(v) + 1e-8)).astype(np.float32)

    def embed_speaker(self, clips: List[Path]) -> Optional[np.ndarray]:
        vecs = [v for p in clips if (v := self.embed(p)) is not None]
        if not vecs:
            return None
        mean = np.mean(np.stack(vecs), 0)
        return (mean / (np.linalg.norm(mean) + 1e-8)).astype(np.float32)


class VLMBinder:
    def __init__(self, cfg: dict, device: str):
        import base64
        import requests as _req

        vlm_cfg = cfg.get("vlm", {})
        api_key_env = vlm_cfg.get("api_key_env", "ATTUNETALK_API_KEY")
        self.api_key = os.environ.get(api_key_env, "")
        self.base_url = (
            vlm_cfg.get("base_url")
            or os.environ.get("ATTUNETALK_API_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self.model = vlm_cfg.get("api_model", "gpt-5.5")
        self.max_tokens = vlm_cfg.get("max_new_tokens", 512)
        self.temperature = float(vlm_cfg.get("temperature", 0.2))
        self._base64 = base64
        self._requests = _req

    def _encode_image(self, img) -> str:
        import io

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        b64 = self._base64.b64encode(buf.getvalue()).decode()
        return f"data:image/jpeg;base64,{b64}"

    def chat(self, frame, anno, prompt: str) -> str:
        if not self.api_key:
            raise RuntimeError(
                "Missing API key. Set ATTUNETALK_API_KEY or configure vlm.api_key_env."
            )
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": self._encode_image(frame),
                                "detail": "high",
                            },
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": self._encode_image(anno),
                                "detail": "high",
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        resp = self._requests.post(url, headers=headers, json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]


# ============================================================
# Binding logic (from qwen_fuse_bind)
# ============================================================

import re
from PIL import Image, ImageDraw, ImageFont

JSON_RE = re.compile(r"[\[{][\s\S]*[\]}]")

PROMPT_TMPL = """Bind audio speakers (sid) to labeled faces (P0, P1, ...) in the first frame. Two images: original + boxed frame. {n_candidates} faces, {n_speakers} speakers.

Speaker evidence:
{speakers_block}

Steps:
1. Use the ASR to infer the dialogue structure and each speaker's conversational role (who asks vs answers, and who addresses whom). Use the Qwen-Audio description as supporting evidence for acoustic attributes such as age tendency, gender tendency, speaking rate, pitch, and timbre. Use the voiceprint diagnostics to check speaker consistency. Flag speech that clearly comes from someone not pictured (narration/off-camera).
2. For each face note gender, age, position, and whether the mouth looks open / facing camera.
3. Match each sid to the best-fitting face. PRIMARY criterion: which face's visual age/gender and conversational role best agree with the speaker's combined ASR and acoustic evidence. Use mouth-open / facing-camera ONLY as a secondary tie-breaker when the semantic and acoustic evidence fits two faces equally (a single frame is unreliable for who is speaking). One sid <-> one face. A clear gender mismatch between the acoustic and visual evidence is a strong signal against. Use "offscreen" only if the speech fits no visible face; otherwise prefer a distinct face per speaker. Assign a confidence in [0,1] to each visible or offscreen decision.

Output STRICT JSON only:
{{"analysis": "<1 sentence: conversation + roles>",
 "bindings": [{{"sid": "<sid>", "person_idx": <int or "offscreen">, "confidence": <float 0 to 1>, "reasoning": "<short>"}}, ...]}}"""


def prefilter_faces(faces, frame_size, n_speakers, cfg):
    """All detected faces are candidates. No background filtering.
    VLM decides which faces match speakers based on visual + ASR cues."""
    return faces, []


def annotate_frame(frame, candidates, background):
    img = frame.copy()
    drw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            max(20, img.size[1] // 36),
        )
    except Exception:
        font = ImageFont.load_default()
    colors = [
        "#ff3838",
        "#3aff3a",
        "#3a8aff",
        "#ffd23a",
        "#d23aff",
        "#3affff",
        "#ff8a3a",
    ]
    for f in candidates:
        x1, y1, x2, y2 = f["bbox"]
        c = colors[f["person_idx"] % len(colors)]
        drw.rectangle([x1, y1, x2, y2], outline=c, width=4)
        tag = f"P{f['person_idx']}"
        ty = max(0, y1 - 28)
        drw.rectangle([x1, ty, x1 + 60, ty + 28], fill=c)
        drw.text((x1 + 4, ty + 2), tag, fill="black", font=font)
    for f in background:
        x1, y1, x2, y2 = f["bbox"]
        drw.rectangle([x1, y1, x2, y2], outline="#888888", width=2)
    return img


def asr_excerpt(segments, sid, max_chars):
    parts, total = [], 0
    for s in segments:
        if str(s.get("speaker")) != sid:
            continue
        t = (s.get("text") or "").strip()
        if t:
            parts.append(t)
            total += len(t)
            if total >= max_chars:
                break
    return (" ".join(parts).strip() or "(no text)")[:max_chars]


def cosine_matrix(emb):
    keys = list(emb.keys())
    out = {k: {} for k in keys}
    for i, a in enumerate(keys):
        for j, b in enumerate(keys):
            out[a][b] = float(np.dot(emb[a], emb[b])) if i != j else 1.0
    return out


def build_prompt(candidates, frame_size, sids, sid_meta, cos):
    sb = []
    for sid in sids:
        m = sid_meta[sid]
        asr = m["asr"]
        caption = m.get("caption") or "no Qwen2-Audio description available"
        dur = m["total_dur"]
        turns = m.get("turn_stats", "turn statistics unavailable")
        peers = sorted(
            (
                (str(k), float(v))
                for k, v in cos.get(sid, {}).items()
                if str(k) != str(sid)
            ),
            key=lambda x: x[1],
            reverse=True,
        )
        voice = (
            ("closest voiceprint=" + ", ".join(f"{k}:{v:.3f}" for k, v in peers[:3]))
            if peers
            else "no cross-speaker voiceprint comparison"
        )
        asr_text = asr if asr and asr != "(no text)" else "(no transcription available)"
        sb.append(
            f"  sid={sid}\n"
            f"    duration: {dur:.1f}s; turn taking: {turns}\n"
            f"    ASR: {asr_text}\n"
            f"    Qwen2-Audio: {caption}\n"
            f"    voiceprint: {voice}"
        )
    return PROMPT_TMPL.format(
        speakers_block="\n".join(sb),
        n_speakers=len(sids),
        n_candidates=len(candidates),
    )


def postprocess(raw, sids, candidates, embs, frame_size):
    candidate_pids = {c["person_idx"] for c in candidates}
    m = JSON_RE.search(raw)
    parsed = None
    if m:
        try:
            parsed = json.loads(m.group(0))
        except Exception:
            pass

    # Normalize: accept {"bindings": [...]} or bare [...]
    if isinstance(parsed, list):
        binding_list = parsed
    elif isinstance(parsed, dict) and isinstance(parsed.get("bindings"), list):
        binding_list = parsed["bindings"]
    else:
        binding_list = None

    bindings = []

    def failed(sid, failure_type, reasoning=None):
        return {
            "sid": sid,
            "person_idx": "offscreen",
            "confidence": 0.0,
            "reasoning": reasoning or failure_type,
            "implementation_failure": True,
            "failure_type": failure_type,
        }

    if binding_list is not None:
        sid_counts = {}
        for b in binding_list:
            if isinstance(b, dict):
                key = str(b.get("sid"))
                sid_counts[key] = sid_counts.get(key, 0) + 1
        seen_sids, seen_pids = set(), set()
        for b in binding_list:
            if not isinstance(b, dict):
                continue
            sid = str(b.get("sid"))
            pid = b.get("person_idx")
            reason = str(b.get("reasoning", ""))[:200]
            if sid not in sids or sid in seen_sids:
                continue
            if sid_counts.get(sid, 0) != 1:
                bindings.append(
                    failed(sid, "duplicated_record", reason or "duplicated sid record")
                )
                seen_sids.add(sid)
                continue
            try:
                confidence = min(1.0, max(0.0, float(b.get("confidence", 0.0))))
            except (TypeError, ValueError):
                confidence = 0.0
            # VLM may return person_idx as string "0" instead of int 0
            if isinstance(pid, str) and pid.isdigit():
                pid = int(pid)
            if isinstance(pid, str) and pid.lower() == "offscreen":
                bindings.append(
                    {
                        "sid": sid,
                        "person_idx": "offscreen",
                        "reasoning": reason,
                        "confidence": confidence,
                        "implementation_failure": False,
                        "failure_type": None,
                    }
                )
            elif type(pid) is not int or pid not in candidate_pids:
                bindings.append(
                    failed(sid, "out_of_range_record", reason or "invalid person_idx")
                )
            elif pid in seen_pids:
                bindings.append(
                    failed(
                        sid,
                        "duplicated_face_record",
                        reason or "visible face already claimed",
                    )
                )
            else:
                seen_pids.add(pid)
                bindings.append(
                    {
                        "sid": sid,
                        "person_idx": pid,
                        "reasoning": reason,
                        "confidence": confidence,
                        "implementation_failure": False,
                        "failure_type": None,
                    }
                )
            seen_sids.add(sid)
        for sid in sids:
            if sid not in seen_sids:
                bindings.append(failed(sid, "missing_record", "missing binding record"))
    else:
        for sid in sids:
            bindings.append(failed(sid, "unparseable_response", "vlm_parse_failed"))
    return bindings


# ============================================================
# Worker: full pipeline on one GPU
# ============================================================


def worker(
    gpu_id: int,
    names: List[str],
    cfg: dict,
    src: dict,
    out_root: Path,
    work_dir: Path,
    result_queue: Queue,
):
    device = f"cuda:{gpu_id}"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    # Load all models on this GPU
    face_det = FaceDetector(cfg, 0)  # ctx_id=0 because CUDA_VISIBLE_DEVICES remaps
    voice_emb = VoiceEmbedder(cfg, "cuda:0")
    vlm = VLMBinder(cfg, "cuda:0")

    prefilter_cfg = cfg.get("prefilter", {})
    max_chars = cfg["run"]["asr_excerpt_max_chars"]
    stats: Dict[str, int] = {}

    # Thread pool for CPU prefetch (2 videos ahead)
    prefetch_pool = ThreadPoolExecutor(max_workers=2)
    futures = {}
    lookahead = min(2, len(names))
    for i in range(lookahead):
        futures[i] = prefetch_pool.submit(prefetch_one, names[i], src, cfg, work_dir)

    for idx, name in enumerate(names):
        # Get prefetched data
        fut = futures.pop(idx, None)
        prep = fut.result() if fut else prefetch_one(name, src, cfg, work_dir)

        # Submit next prefetch
        next_idx = idx + lookahead
        if next_idx < len(names):
            futures[next_idx] = prefetch_pool.submit(
                prefetch_one, names[next_idx], src, cfg, work_dir
            )

        if prep == "short":
            stats["skip_short"] = stats.get("skip_short", 0) + 1
            continue
        if prep is None:
            stats["skip_no_data"] = stats.get("skip_no_data", 0) + 1
            continue

        bind_path = out_root / f"{name}.bind.json"
        if bind_path.exists():
            stats["skip_exists"] = stats.get("skip_exists", 0) + 1
            continue

        try:
            payload = prep["payload"]
            speakers = prep["speakers"]
            frame_path = prep["frame_path"]
            audio_clips = prep["audio_clips"]

            # GPU: face detection
            img_bgr = load_image_bgr(frame_path)
            if img_bgr is None:
                stats["frame_read_failed"] = stats.get("frame_read_failed", 0) + 1
                continue
            h, w = img_bgr.shape[:2]
            faces = face_det.detect(img_bgr)
            if not faces:
                stats["no_faces"] = stats.get("no_faces", 0) + 1
                continue

            # GPU: voice embeddings
            embs = {}
            for spk, clips in audio_clips.items():
                v = voice_emb.embed_speaker(clips)
                if v is not None:
                    embs[spk] = v
                # Cleanup clips
                for p in clips:
                    try:
                        p.unlink()
                    except Exception:
                        pass

            # Prefilter faces
            frame_size = (w, h)
            candidates, background = prefilter_faces(
                faces, frame_size, len(speakers), prefilter_cfg
            )
            if not candidates:
                stats["no_candidates"] = stats.get("no_candidates", 0) + 1
                continue

            # Build VLM input
            sid_meta = {}
            diar_all = sorted(
                payload.get("diar", []), key=lambda d: float(d.get("start", 0.0))
            )
            for spk in speakers:
                segs = [
                    (float(d["start"]), float(d["end"]))
                    for d in diar_all
                    if str(d["speaker"]) == spk
                ]
                first = min((s for s, _ in segs), default=0.0)
                last = max((e for _, e in segs), default=0.0)
                sid_meta[spk] = {
                    "total_dur": sum(e - s for s, e in segs),
                    "turn_stats": f"{len(segs)} turns, first={first:.1f}s, last={last:.1f}s",
                    "asr": asr_excerpt(payload.get("segments", []), spk, max_chars),
                    "caption": (payload.get("audio_captions") or {}).get(spk, ""),
                }
            cos = cosine_matrix({k: embs[k] for k in speakers if k in embs})
            for k in speakers:
                cos.setdefault(k, {kk: 0.0 for kk in speakers})

            frame_pil = Image.open(str(frame_path)).convert("RGB")
            anno = annotate_frame(frame_pil, candidates, background)
            prompt = build_prompt(candidates, frame_size, speakers, sid_meta, cos)

            # GPU: VLM inference
            raw = vlm.chat(frame_pil, anno, prompt)
            bindings = postprocess(raw, speakers, candidates, embs, frame_size)
            failed_records = sum(
                bool(b.get("implementation_failure")) for b in bindings
            )
            if failed_records:
                stats["binding_failure_samples"] = (
                    stats.get("binding_failure_samples", 0) + 1
                )
                stats["binding_failure_records"] = (
                    stats.get("binding_failure_records", 0) + failed_records
                )

            # Save
            bind_path.write_text(
                json.dumps(
                    {
                        "name": name,
                        "speakers": speakers,
                        "faces": faces,
                        "candidates": [c["person_idx"] for c in candidates],
                        "background": [b["person_idx"] for b in background],
                        "frame_path": str(frame_path),
                        "frame_size": [w, h],
                        "speaker_meta": sid_meta,
                        "wespeaker_cosine": cos,
                        "bindings": bindings,
                        "vlm_raw": raw,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            stats["ok"] = stats.get("ok", 0) + 1

        except Exception as ex:
            stats[f"err"] = stats.get("err", 0) + 1

    prefetch_pool.shutdown(wait=False)
    result_queue.put((gpu_id, stats))


# ============================================================
# EasyCom stage-1 builder
# ============================================================


def build_easycom_stage1(easycom_root: Path, out_root: Path) -> List[str]:
    trans_root = easycom_root / "Speech_Transcriptions"
    fps = 20.0
    out_root.mkdir(parents=True, exist_ok=True)
    names = []
    for sess_dir in sorted(trans_root.iterdir()):
        if not sess_dir.is_dir():
            continue
        for tf in sorted(sess_dir.glob("*.json")):
            name = f"{sess_dir.name}__{tf.stem}"
            out_json = out_root / f"{name}.json"
            if out_json.exists():
                names.append(name)
                continue
            items = json.loads(tf.read_text(encoding="utf-8", errors="ignore"))
            if not isinstance(items, list):
                continue
            diar, segments, spk_set = [], [], set()
            for it in items:
                pid = str(it.get("Participant_ID", ""))
                sf, ef = int(it.get("Start_Frame", 0)), int(it.get("End_Frame", 0))
                txt = (it.get("Transcription") or "").strip()
                if not pid or ef <= sf:
                    continue
                s, e = round(sf / fps, 3), round(ef / fps, 3)
                diar.append({"start": s, "end": e, "speaker": pid})
                segments.append(
                    {
                        "speaker": pid,
                        "speaker_confidence": "high",
                        "start": s,
                        "end": e,
                        "text": txt,
                    }
                )
                spk_set.add(pid)
            if not spk_set:
                continue
            diar.sort(key=lambda d: d["start"])
            segments.sort(key=lambda d: d["start"])
            out_json.write_text(
                json.dumps(
                    {
                        "name": name,
                        "speakers": sorted(
                            spk_set,
                            key=lambda x: (0, int(x)) if x.isdigit() else (1, x),
                        ),
                        "diar": diar,
                        "segments": segments,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            names.append(name)
    return names


# ============================================================
# Main
# ============================================================


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["hq", "easycom"], required=True)
    ap.add_argument("--ngpus", type=int, default=1)
    ap.add_argument(
        "--gpu_offset",
        type=int,
        default=0,
        help="start GPU index (e.g. 0 means cuda:0..cuda:ngpus-1)",
    )
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--names", default="")
    ap.add_argument(
        "--cpu",
        action="store_true",
        help="run everything on CPU (insightface ctx_id=-1); "
        "binding is a gpt-5.5 API call so no GPU is needed",
    )
    ap.add_argument("--cfg", default=str(CFG_PATH))
    args = ap.parse_args()

    if args.ngpus < 1:
        ap.error("--ngpus must be positive")
    cfg = load_cfg(Path(args.cfg))
    src = cfg["paths"][args.source]
    out_root = Path(src["output_root"])
    out_root.mkdir(parents=True, exist_ok=True)
    work_dir = out_root / "_work"
    work_dir.mkdir(exist_ok=True)

    # EasyCom: build stage-1 from GT
    if args.source == "easycom":
        # Derive EasyCom root from video_root (strip /Video_Compressed)
        easycom_root = Path(src["video_root"]).parent
        stage1_root = Path(src["speaker_json_root"])
        print("[stage0] Building EasyCom stage-1 JSONs...")
        build_easycom_stage1(easycom_root, stage1_root)

    # Collect names
    json_root = Path(src["speaker_json_root"])
    if args.names:
        names = [n.strip() for n in args.names.split(",") if n.strip()]
    else:
        names = sorted(p.stem for p in json_root.glob("*.json"))
    if args.limit:
        names = names[: args.limit]

    # Skip done
    done = {p.stem.replace(".bind", "") for p in out_root.glob("*.bind.json")}
    todo = [n for n in names if n not in done]
    print(f"[info] total={len(names)} done={len(done)} todo={len(todo)}")
    if not todo:
        return

    # Shard across GPUs. --cpu forces the single in-process worker (no CUDA).
    ngpus = 1 if args.cpu else min(args.ngpus, len(todo))
    shards = [[] for _ in range(ngpus)]
    for i, name in enumerate(todo):
        shards[i % ngpus].append(name)

    if ngpus == 1:
        # Single worker: run in-process with tqdm + async prefetch
        result_q = Queue()
        if args.cpu:
            print("[info] CPU-only mode (insightface on CPU, gpt-5.5 via API)")
            face_ctx = -1
        else:
            print(f"[info] single GPU mode on cuda:{args.gpu_offset}")
            os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_offset)
            face_ctx = 0
        # Inline worker with progress bar
        face_det = FaceDetector(cfg, face_ctx)
        # Voiceprint similarities are part of the GPT-5.5 evidence block in
        # both CPU and GPU modes; do not silently drop them in single-worker runs.
        voice_emb = VoiceEmbedder(cfg, "cpu" if args.cpu else "cuda:0")
        vlm = VLMBinder(cfg, "cpu")
        prefilter_cfg = cfg.get("prefilter", {})
        max_chars = cfg["run"]["asr_excerpt_max_chars"]
        stats: Dict[str, int] = {}

        # Prefetch next videos' CPU work (ffmpeg) in background threads
        from concurrent.futures import ThreadPoolExecutor

        prefetch_pool = ThreadPoolExecutor(max_workers=3)
        futures = {}
        lookahead = min(3, len(shards[0]))
        for i in range(lookahead):
            futures[i] = prefetch_pool.submit(
                prefetch_one, shards[0][i], src, cfg, work_dir
            )

        for idx, name in enumerate(tqdm(shards[0], desc="binding")):
            # Get prefetched result
            fut = futures.pop(idx, None)
            prep = fut.result() if fut else prefetch_one(name, src, cfg, work_dir)

            # Submit next prefetch
            next_idx = idx + lookahead
            if next_idx < len(shards[0]):
                futures[next_idx] = prefetch_pool.submit(
                    prefetch_one, shards[0][next_idx], src, cfg, work_dir
                )
            if prep == "short":
                stats["skip_short"] = stats.get("skip_short", 0) + 1
                continue
            if prep is None:
                stats["skip_no_data"] = stats.get("skip_no_data", 0) + 1
                continue
            bind_path = out_root / f"{name}.bind.json"
            if bind_path.exists():
                stats["skip_exists"] = stats.get("skip_exists", 0) + 1
                continue
            try:
                payload = prep["payload"]
                speakers = prep["speakers"]
                img_bgr = load_image_bgr(prep["frame_path"])
                if img_bgr is None:
                    stats["err"] = stats.get("err", 0) + 1
                    continue
                h, w = img_bgr.shape[:2]
                faces = face_det.detect(img_bgr)
                if not faces:
                    stats["no_faces"] = stats.get("no_faces", 0) + 1
                    continue
                embs = {}
                for spk, clips in prep["audio_clips"].items():
                    if voice_emb is not None:
                        v = voice_emb.embed_speaker(clips)
                        if v is not None:
                            embs[spk] = v
                    for p in clips:
                        try:
                            p.unlink()
                        except:
                            pass

                frame_size = (w, h)
                candidates, background = prefilter_faces(
                    faces, frame_size, len(speakers), prefilter_cfg
                )
                if not candidates:
                    stats["no_candidates"] = stats.get("no_candidates", 0) + 1
                    continue

                sid_meta = {}
                diar_all = sorted(
                    payload.get("diar", []), key=lambda d: float(d.get("start", 0.0))
                )
                for spk in speakers:
                    segs = [
                        (float(d["start"]), float(d["end"]))
                        for d in diar_all
                        if str(d["speaker"]) == spk
                    ]
                    first = min((s for s, _ in segs), default=0.0)
                    last = max((e for _, e in segs), default=0.0)
                    sid_meta[spk] = {
                        "total_dur": sum(e - s for s, e in segs),
                        "turn_stats": f"{len(segs)} turns, first={first:.1f}s, last={last:.1f}s",
                        "asr": asr_excerpt(payload.get("segments", []), spk, max_chars),
                        "caption": (payload.get("audio_captions") or {}).get(spk, ""),
                    }
                cos = cosine_matrix({k: embs[k] for k in speakers if k in embs})
                for k in speakers:
                    cos.setdefault(k, {kk: 0.0 for kk in speakers})

                frame_pil = Image.open(str(prep["frame_path"])).convert("RGB")
                anno = annotate_frame(frame_pil, candidates, background)
                prompt = build_prompt(candidates, frame_size, speakers, sid_meta, cos)
                raw = vlm.chat(frame_pil, anno, prompt)
                bindings = postprocess(raw, speakers, candidates, embs, frame_size)
                failed_records = sum(
                    bool(b.get("implementation_failure")) for b in bindings
                )
                if failed_records:
                    stats["binding_failure_samples"] = (
                        stats.get("binding_failure_samples", 0) + 1
                    )
                    stats["binding_failure_records"] = (
                        stats.get("binding_failure_records", 0) + failed_records
                    )

                bind_path.write_text(
                    json.dumps(
                        {
                            "name": name,
                            "speakers": speakers,
                            "faces": faces,
                            "candidates": [c["person_idx"] for c in candidates],
                            "background": [b["person_idx"] for b in background],
                            "frame_path": str(prep["frame_path"]),
                            "frame_size": [w, h],
                            "speaker_meta": sid_meta,
                            "wespeaker_cosine": cos,
                            "bindings": bindings,
                            "vlm_raw": raw,
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                stats["ok"] = stats.get("ok", 0) + 1
            except Exception as ex:
                import traceback

                print(f"\n[err] {name}: {ex}")
                traceback.print_exc()
                stats["err"] = stats.get("err", 0) + 1

        print("\nSummary:", stats)
    else:
        # Multi-GPU: spawn processes
        result_q = Queue()
        procs = []
        for i in range(ngpus):
            gpu_id = args.gpu_offset + i
            p = Process(
                target=worker,
                args=(gpu_id, shards[i], cfg, src, out_root, work_dir, result_q),
            )
            p.start()
            procs.append(p)
            print(f"[info] spawned worker on cuda:{gpu_id} ({len(shards[i])} videos)")

        for p in procs:
            p.join()
        failed = [p.pid for p in procs if p.exitcode != 0]
        if failed:
            raise SystemExit(f"Binding workers failed: {failed}")

        # Collect stats
        all_stats: Dict[str, int] = {}
        for _ in procs:
            try:
                gpu_id, st = result_q.get(timeout=10)
            except Empty as exc:
                raise RuntimeError("Binding worker returned no statistics") from exc
            for k, v in st.items():
                all_stats[k] = all_stats.get(k, 0) + v
        print("\nSummary:", all_stats)


if __name__ == "__main__":
    main()
