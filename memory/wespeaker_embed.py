"""Per-sid speaker embedding via wespeaker.

For each (video, sid) take 1-3 valid utterances (longest >= min_utt_dur),
extract wespeaker embedding for each and average -> one vector per sid.

Usage:
  python wespeaker_embed.py --source hq      [--limit N] [--names a,b,c]
  python wespeaker_embed.py --source easycom [--limit N]
"""

import argparse, json, os, subprocess, sys, warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml
from tqdm import tqdm

warnings.filterwarnings("ignore")
CFG_PATH = Path(__file__).parent / "pipeline.yaml"


def load_cfg(p: Path = CFG_PATH) -> dict:
    return yaml.safe_load(open(p))


def extract_clip(
    video: Path, start: float, end: float, dst: Path, sr: int = 16000
) -> bool:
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


def find_video(name: str, vroot: Path, recursive: bool) -> Optional[Path]:
    for ext in (".mp4", ".mkv", ".avi", ".mov", ".wav"):
        p = vroot / f"{name}{ext}"
        if p.exists():
            return p
    if recursive:
        for ext in (".mp4", ".mkv", ".avi", ".mov", ".wav"):
            hits = list(vroot.rglob(f"{name}{ext}"))
            if hits:
                return hits[0]
    return None


def pick_segs(
    diar: List[dict], top_k: int, min_dur: float
) -> Dict[str, List[Tuple[float, float]]]:
    by: Dict[str, List[Tuple[float, float]]] = {}
    for d in diar:
        s, e = float(d["start"]), float(d["end"])
        spk = str(d["speaker"])
        if e - s < min_dur:
            continue
        by.setdefault(spk, []).append((s, e))
    out = {}
    for spk, segs in by.items():
        segs.sort(key=lambda x: -(x[1] - x[0]))
        out[spk] = segs[:top_k]
    return out


class WeSpeakerEmb:
    """Builds wespeaker ResNet34 (feat_dim=80, embed_dim=256, TSTP) and loads
    weights from <model_dir>/pytorch_model.bin (HF/pyannote variant) or
    <model_dir>/avg_model.pt (native wespeaker)."""

    def __init__(self, cfg: dict):
        import torch
        import torchaudio  # noqa: F401  (used by extract path)

        sys.path.insert(0, cfg["models"]["wespeaker_repo"])
        from wespeaker.models.resnet import ResNet34

        self.torch = torch
        self.device = torch.device(cfg["run"]["device"])
        self.sr = cfg["audio"]["sample_rate"]
        model_dir = Path(cfg["models"]["wespeaker_model_dir"])
        self.model = ResNet34(
            feat_dim=80, embed_dim=256, pooling_func="TSTP", two_emb_layer=False
        )
        ckpt = self._find_ckpt(model_dir)
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
        sd = self._strip_prefixes(sd)
        miss, unexp = self.model.load_state_dict(sd, strict=False)
        if len(miss) > 5:
            print(f"[wespeaker] missing keys (first 5): {miss[:5]}")
        if len(unexp) > 5:
            print(f"[wespeaker] unexpected keys (first 5): {unexp[:5]}")
        self.model.eval().to(self.device)

    @staticmethod
    def _find_ckpt(d: Path) -> Path:
        for n in ("avg_model.pt", "pytorch_model.bin", "model.pt"):
            p = d / n
            if p.exists():
                return p
        raise FileNotFoundError(f"no checkpoint in {d}")

    @staticmethod
    def _strip_prefixes(sd: dict) -> dict:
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
        return sd

    def _load_wav(self, path: Path):
        import torchaudio

        pcm, sr = torchaudio.load(str(path), normalize=True)
        if pcm.size(0) > 1:
            pcm = pcm.mean(0, keepdim=True)
        if sr != self.sr:
            pcm = torchaudio.transforms.Resample(sr, self.sr)(pcm)
        return pcm

    def emb(self, wav_path: Path) -> Optional[np.ndarray]:
        import torchaudio.compliance.kaldi as kaldi

        pcm = self._load_wav(wav_path)
        if pcm.numel() < self.sr * 0.5:
            return None
        feat = kaldi.fbank(
            pcm,
            num_mel_bins=80,
            frame_length=25,
            frame_shift=10,
            sample_frequency=self.sr,
            window_type="hamming",
        )
        feat = feat - feat.mean(0)
        feat = feat.unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            out = self.model(feat)
            out = out[-1] if isinstance(out, tuple) else out
        v = out[0].detach().float().cpu().numpy()
        n = np.linalg.norm(v) + 1e-8
        return (v / n).astype(np.float32)


def process_one(
    name: str, cfg: dict, src: dict, sp: WeSpeakerEmb, work_dir: Path
) -> dict:
    json_path = Path(src["speaker_json_root"]) / f"{name}.json"
    out_path = Path(src["output_root"]) / f"{name}.emb.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        return {"name": name, "status": "skip_exists"}
    if not json_path.exists():
        return {"name": name, "status": "missing_json"}
    payload = json.loads(json_path.read_text())
    speakers = [str(s) for s in payload.get("speakers") or []]
    if not speakers:
        return {"name": name, "status": "no_speakers"}
    video = find_video(
        name, Path(src["video_root"]), src.get("video_search_recursive", False)
    )
    if video is None:
        return {"name": name, "status": "missing_video"}

    segs_per_spk = pick_segs(
        payload.get("diar", []), cfg["audio"]["rep_top_k"], cfg["audio"]["min_utt_dur"]
    )
    sr = cfg["audio"]["sample_rate"]
    embs: Dict[str, np.ndarray] = {}
    used_segs: Dict[str, List[Tuple[float, float]]] = {}
    for spk in speakers:
        segs = segs_per_spk.get(spk) or []
        if not segs:
            for d in payload.get("diar", []):
                if str(d["speaker"]) == spk:
                    segs.append((float(d["start"]), float(d["end"])))
            segs.sort(key=lambda x: -(x[1] - x[0]))
            segs = segs[: cfg["audio"]["rep_top_k"]]
        if not segs:
            continue
        cum, vecs, kept = 0.0, [], []
        for j, (s, e) in enumerate(segs):
            dur = min(e - s, cfg["audio"]["max_concat_dur"] - cum)
            if dur <= 0.1:
                break
            wav = work_dir / f"{name}_{spk}_{j}.wav"
            if not extract_clip(video, s, s + dur, wav, sr):
                continue
            v = sp.emb(wav)
            if v is None:
                continue
            vecs.append(v)
            kept.append((round(s, 3), round(s + dur, 3)))
            cum += dur
            try:
                wav.unlink()
            except Exception:
                pass
            if cum >= cfg["audio"]["max_concat_dur"]:
                break
        if not vecs:
            continue
        mean = np.mean(np.stack(vecs, 0), 0)
        mean /= np.linalg.norm(mean) + 1e-8
        embs[spk] = mean.astype(np.float32)
        used_segs[spk] = kept

    if not embs:
        return {"name": name, "status": "no_emb"}
    np.savez(
        out_path,
        speakers=np.array(list(embs.keys())),
        embeddings=np.stack([embs[k] for k in embs.keys()], 0),
        segs_json=json.dumps(used_segs),
    )
    return {"name": name, "status": "ok", "n_spk": len(embs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["hq", "easycom"], required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--names", default="")
    ap.add_argument("--cfg", default=str(CFG_PATH))
    args = ap.parse_args()
    cfg = load_cfg(Path(args.cfg))
    src = cfg["paths"][args.source]
    out_root = Path(src["output_root"])
    out_root.mkdir(parents=True, exist_ok=True)
    work = out_root / "_clips"
    work.mkdir(exist_ok=True)
    json_root = Path(src["speaker_json_root"])
    names = (
        [n.strip() for n in args.names.split(",") if n.strip()]
        if args.names
        else sorted(p.stem for p in json_root.glob("*.json"))
    )
    if args.limit:
        names = names[: args.limit]
    print(f"[wespeaker] {len(names)} videos, device={cfg['run']['device']}")
    sp = WeSpeakerEmb(cfg)
    stats: Dict[str, int] = {}
    for n in tqdm(names):
        try:
            r = process_one(n, cfg, src, sp, work)
        except Exception as ex:
            r = {"name": n, "status": f"err:{type(ex).__name__}:{ex}"}
        stats[r["status"]] = stats.get(r["status"], 0) + 1
    print("\nSummary:")
    for k, v in stats.items():
        print(f"  {k:20s}: {v}")


if __name__ == "__main__":
    main()
