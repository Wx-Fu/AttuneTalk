"""Build stage-1 JSON for EasyCom directly from GT timestamps.

Produces files identical in format to speaker/output/hq/*.json so that
bind_speakers.py works on it without changes.

EasyCom GT format (one JSON per recording in Speech_Transcriptions/):
  {
    "Recording_*.wav": {
        "Transcriptions": [
            {"Start_Sec": 0.12, "End_Sec": 1.55, "Participant_ID": "1",
             "Transcription": "..."}, ...
        ]
    }
  }

Output JSON (matches stage-1 format):
  {
    "name": "Session_<i>_<view>",
    "speakers": [participant_ids ...],
    "diar":     [{"start","end","speaker"}, ...],
    "segments": [{"speaker","start","end","text","speaker_confidence":"high"}, ...]
  }
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import yaml

CFG_PATH = Path(__file__).parent / "config.yaml"


def convert_session(trans_json: Path) -> Dict[str, dict]:
    payload = json.loads(trans_json.read_text())
    sessions = {}
    for rec_name, body in payload.items():
        items = body.get("Transcriptions") or body.get("transcription") or []
        diar, segments = [], []
        spk_set = set()
        for it in items:
            spk = str(
                it.get("Participant_ID")
                or it.get("participant_id")
                or it.get("speaker")
                or ""
            )
            if not spk:
                continue
            s = float(it.get("Start_Sec") or it.get("start") or 0.0)
            e = float(it.get("End_Sec") or it.get("end") or 0.0)
            txt = (it.get("Transcription") or it.get("text") or "").strip()
            if e <= s:
                continue
            diar.append({"start": round(s, 3), "end": round(e, 3), "speaker": spk})
            segments.append(
                {
                    "speaker": spk,
                    "speaker_confidence": "high",
                    "start": round(s, 3),
                    "end": round(e, 3),
                    "text": txt,
                }
            )
            spk_set.add(spk)
        diar.sort(key=lambda d: d["start"])
        segments.sort(key=lambda d: d["start"])
        rec_stem = Path(rec_name).stem  # Recording_X
        sess_stem = trans_json.stem.replace("_Transcription", "")
        name = f"{sess_stem}__{rec_stem}"
        sessions[name] = {
            "name": name,
            "speakers": sorted(
                spk_set, key=lambda x: (0, int(x)) if x.isdigit() else (1, x)
            ),
            "diar": diar,
            "segments": segments,
        }
    return sessions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", type=str, default=str(CFG_PATH))
    ap.add_argument(
        "--trans-root",
        type=str,
        default="/path/to/EasyCom/Main/Speech_Transcriptions",
    )
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.cfg))
    out_root = Path(cfg["paths"]["easycom"]["speaker_json_root"])
    out_root.mkdir(parents=True, exist_ok=True)

    trans_root = Path(args.trans_root)
    files = sorted(trans_root.glob("*.json"))
    print(f"[info] {len(files)} transcription files under {trans_root}")
    n_written = 0
    for f in files:
        sessions = convert_session(f)
        for name, payload in sessions.items():
            (out_root / f"{name}.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2)
            )
            n_written += 1
    print(f"[info] wrote {n_written} per-recording JSONs to {out_root}")


if __name__ == "__main__":
    main()
