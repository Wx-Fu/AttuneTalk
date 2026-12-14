"""InsightFace first-frame face detector.

For each video, extract the first frame, run InsightFace (buffalo_l) and
output bbox + det_score + (gender, age) per face, plus the frame jpg path.

Usage:
  python insightface_firstframe.py --source hq      [--limit N] [--names a,b]
  python insightface_firstframe.py --source easycom [--limit N]
"""

import argparse, json, os, subprocess, warnings
from pathlib import Path
from typing import List, Optional

import numpy as np
import yaml
from tqdm import tqdm

warnings.filterwarnings("ignore")
CFG_PATH = Path(__file__).parent / "pipeline.yaml"


def load_cfg(p: Path = CFG_PATH) -> dict:
    return yaml.safe_load(open(p))


def first_frame(video: Path, dst: Path) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return True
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


def find_video(name: str, vroot: Path, recursive: bool) -> Optional[Path]:
    for ext in (".mp4", ".mkv", ".avi", ".mov"):
        p = vroot / f"{name}{ext}"
        if p.exists():
            return p
    if recursive:
        for ext in (".mp4", ".mkv", ".avi", ".mov"):
            hits = list(vroot.rglob(f"{name}{ext}"))
            if hits:
                return hits[0]
    return None


class FaceDet:
    def __init__(self, cfg: dict):
        from insightface.app import FaceAnalysis

        os.environ.setdefault("INSIGHTFACE_HOME", cfg["models"]["insightface_root"])
        self.app = FaceAnalysis(
            name=cfg["models"]["insightface_pack"],
            root=cfg["models"]["insightface_root"],
            allowed_modules=["detection", "genderage"],
        )
        det = cfg["face"]["det_size"]
        self.app.prepare(ctx_id=0, det_size=(det, det))
        self.min_pix = cfg["face"]["min_face_pix"]

    def detect(self, img_bgr: np.ndarray) -> List[dict]:
        out = []
        for f in self.app.get(img_bgr):
            x1, y1, x2, y2 = [int(v) for v in f.bbox]
            if min(x2 - x1, y2 - y1) < self.min_pix:
                continue
            out.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "det_score": float(f.det_score),
                    "gender": "male" if int(f.gender) == 1 else "female",
                    "age": int(f.age),
                }
            )
        out.sort(key=lambda d: d["bbox"][0])  # left -> right
        for i, d in enumerate(out):
            d["person_idx"] = i
        return out


def process_one(
    name: str, cfg: dict, src: dict, det: FaceDet, frames_dir: Path
) -> dict:
    import cv2

    out_path = Path(src["output_root"]) / f"{name}.faces.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        return {"name": name, "status": "skip_exists"}
    video = find_video(
        name, Path(src["video_root"]), src.get("video_search_recursive", False)
    )
    if video is None:
        return {"name": name, "status": "missing_video"}
    frame = frames_dir / f"{name}.jpg"
    if not first_frame(video, frame):
        return {"name": name, "status": "ffmpeg_failed"}
    img = cv2.imread(str(frame))
    if img is None:
        return {"name": name, "status": "frame_read_failed"}
    h, w = img.shape[:2]
    faces = det.detect(img)
    out_path.write_text(
        json.dumps(
            {
                "name": name,
                "frame_path": str(frame),
                "frame_size": [w, h],
                "faces": faces,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return {"name": name, "status": "ok", "n_faces": len(faces)}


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
    frames = out_root / "_frames"
    frames.mkdir(exist_ok=True)
    json_root = Path(src["speaker_json_root"])
    names = (
        [n.strip() for n in args.names.split(",") if n.strip()]
        if args.names
        else sorted(p.stem for p in json_root.glob("*.json"))
    )
    if args.limit:
        names = names[: args.limit]
    print(f"[insightface] {len(names)} videos")
    det = FaceDet(cfg)
    stats = {}
    for n in tqdm(names):
        try:
            r = process_one(n, cfg, src, det, frames)
        except Exception as ex:
            r = {"name": n, "status": f"err:{type(ex).__name__}:{ex}"}
        stats[r["status"]] = stats.get(r["status"], 0) + 1
    print("\nSummary:")
    for k, v in stats.items():
        print(f"  {k:20s}: {v}")


if __name__ == "__main__":
    main()
