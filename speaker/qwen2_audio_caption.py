"""Generate speaker-level audio captions with Qwen2-Audio-7B-Instruct.

This script enriches the speaker-stage JSON files with acoustic descriptions
that are later consumed by the VLM binding module. It keeps captions generic:
voice quality, speaking style, coarse demographic cues when clear, accent cues,
and background acoustic context. It does not infer private identity.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import soundfile as sf
import yaml


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    models_dir = Path(cfg["models_dir"])
    cap_cfg = cfg.get("caption", {})
    model_dir = Path(cap_cfg.get("model_dir", "Qwen2-Audio-7B-Instruct"))
    if not model_dir.is_absolute():
        model_dir = models_dir / model_dir
    cfg["_caption_model_dir"] = str(model_dir)
    return cfg


def decode_audio(path: Path, sr: int) -> np.ndarray:
    import av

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
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32)


def speaker_audio(
    audio: np.ndarray, sr: int, diar: List[dict], speaker: str, max_seconds: float
) -> np.ndarray:
    """Concatenate representative segments for one diarized speaker."""
    pieces = []
    total = 0
    segs = sorted(
        (d for d in diar if str(d.get("speaker")) == str(speaker)),
        key=lambda d: -(float(d["end"]) - float(d["start"])),
    )
    for seg in segs:
        start = max(0, int(float(seg["start"]) * sr))
        end = min(len(audio), int(float(seg["end"]) * sr))
        if end <= start:
            continue
        clip = audio[start:end]
        remaining = int(max_seconds * sr) - total
        if remaining <= 0:
            break
        pieces.append(clip[:remaining])
        total += min(len(clip), remaining)
    if not pieces:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(pieces).astype(np.float32)


class Qwen2AudioCaptioner:
    def __init__(self, cfg: dict, device: str):
        import torch
        from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

        cap_cfg = cfg.get("caption", {})
        self.prompt = cap_cfg.get(
            "prompt",
            "Describe the speaker's voice and acoustic context without inferring identity.",
        )
        self.max_new_tokens = int(cap_cfg.get("max_new_tokens", 128))
        self.temperature = float(cap_cfg.get("temperature", 0.0))
        self.processor = AutoProcessor.from_pretrained(
            cfg["_caption_model_dir"], trust_remote_code=True, local_files_only=True
        )
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.model = Qwen2AudioForConditionalGeneration.from_pretrained(
            cfg["_caption_model_dir"],
            torch_dtype=dtype,
            device_map=device if device.startswith("cuda") else None,
            trust_remote_code=True,
            local_files_only=True,
        )
        if not device.startswith("cuda"):
            self.model.to(device)
        self.device = device

    def caption(self, wav: np.ndarray, sr: int) -> str:
        if wav.size == 0:
            return "No reliable speech segment is available for this speaker."
        import torch

        expected_sr = int(self.processor.feature_extractor.sampling_rate)
        if sr != expected_sr:
            from scipy.signal import resample_poly
            from math import gcd

            divisor = gcd(sr, expected_sr)
            wav = resample_poly(wav, expected_sr // divisor, sr // divisor).astype(
                np.float32
            )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio_url": "in-memory.wav"},
                    {"type": "text", "text": self.prompt},
                ],
            }
        ]
        text = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        inputs = self.processor(
            text=text,
            audios=[wav],
            sampling_rate=expected_sr,
            return_tensors="pt",
            padding=True,
        )
        inputs = {
            k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()
        }
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=self.temperature > 0,
                temperature=self.temperature if self.temperature > 0 else None,
            )
        generated = out[:, inputs["input_ids"].shape[-1] :]
        return self.processor.batch_decode(
            generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()


def find_video_for_json(cfg: dict, source: str, item: dict, json_path: Path):
    if source == "hq":
        # The HQ JSON uses the video stem as the output file name.
        hq_meta = Path(cfg["data"]["hq_json"])
        if hq_meta.exists():
            videos = json.loads(hq_meta.read_text()).get("videos", [])
            for v in videos:
                p = Path(v["video_path"])
                if p.stem == json_path.stem:
                    return p
        raise FileNotFoundError(f"Cannot resolve source video for {json_path.name}")

    if "__" in item["name"]:
        session, clip = item["name"].split("__", 1)
        video = Path(cfg["data"]["easycom_video_root"]) / session / f"{clip}.mp4"
        if not video.is_file():
            raise FileNotFoundError(f"No source video for {item['name']}")
        return video
    # Legacy session-level inputs keep the concatenated session timeline.
    session_dir = Path(cfg["data"]["easycom_video_root"]) / item["name"]
    clips = sorted(session_dir.glob("*.mp4"))
    if not clips:
        raise FileNotFoundError(f"No EasyCom clips found for {item['name']}")
    return clips


def caption_json(
    path: Path, video_path: Path, cfg: dict, captioner: Qwen2AudioCaptioner
):
    item = json.loads(path.read_text())
    sr = int(cfg["audio"]["sample_rate"])
    max_seconds = float(cfg.get("caption", {}).get("max_seconds_per_speaker", 12.0))
    paths = video_path if isinstance(video_path, list) else [video_path]
    audio = np.concatenate([decode_audio(path, sr) for path in paths])
    captions: Dict[str, str] = {}
    for speaker in item.get("speakers", []):
        wav = speaker_audio(audio, sr, item.get("diar", []), speaker, max_seconds)
        captions[speaker] = captioner.caption(wav, sr)
    item["audio_captions"] = captions
    path.write_text(json.dumps(item, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["easycom", "hq"], required=True)
    parser.add_argument(
        "--config", default=str(Path(__file__).with_name("config.yaml"))
    )
    parser.add_argument("--input_dir", default="")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    input_dir = (
        Path(args.input_dir)
        if args.input_dir
        else Path(cfg["data"]["output_root"])
        / ("easycom_clips" if args.source == "easycom" else "hq")
    )
    files = sorted(input_dir.glob("*.json"))
    if args.limit:
        files = files[: args.limit]
    captioner = Qwen2AudioCaptioner(cfg, args.device)
    for path in files:
        item = json.loads(path.read_text())
        video_path = find_video_for_json(cfg, args.source, item, path)
        caption_json(path, video_path, cfg, captioner)
        print(f"[caption] {path.name}")


if __name__ == "__main__":
    main()
