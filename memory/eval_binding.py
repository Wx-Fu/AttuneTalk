"""Evaluate semantic plans against EasyCom participant annotations.

This annotation/IoU check is distinct from the paper's SyncNet-based BindAcc.

Handles new binding format where unmatched speakers have person_idx="offscreen"
(legacy "unbound" also accepted).

EasyCom GT:
  - Face_Bounding_Boxes/<Session>/<Recording>.json (per-frame Participant_ID -> bbox)

Pipeline outputs:
  output/easycom/<Session>__<Recording>.bind.json

Usage:
  python eval_binding.py [--cfg pipeline.yaml] [--limit N] [--iou_thr 0.4]
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import yaml

CFG_PATH = Path(__file__).parent / "pipeline.yaml"


def iou(a: List[int], b: List[int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def is_unbound(pid) -> bool:
    return pid in ("unbound", "offscreen") or not isinstance(pid, int)


def gt_first_frame_bboxes(
    name: str, easycom_root: Path
) -> Optional[Dict[str, List[int]]]:
    """name = 'Session_X__<Recording>' -> {participant_id: bbox}."""
    if "__" not in name:
        return None
    sess, rec = name.split("__", 1)
    bbox_json = easycom_root / "Face_Bounding_Boxes" / sess / f"{rec}.json"
    if not bbox_json.exists():
        return None
    arr = json.loads(bbox_json.read_text())
    if not arr:
        return None
    first = next((x for x in arr if x.get("Frame_Number") == 1), arr[0])
    out = {}
    for p in first.get("Participants", []):
        pid = str(p["Participant_ID"])
        out[pid] = [int(p["x1"]), int(p["y1"]), int(p["x2"]), int(p["y2"])]
    return out


def match_gt_person_idx(
    pred_faces: List[dict], gt_bbox: List[int], iou_thr: float
) -> Optional[int]:
    """Find which detected face (person_idx) best matches a GT bbox."""
    best_idx, best_iou = None, 0.0
    for f in pred_faces:
        v = iou(f["bbox"], gt_bbox)
        if v > best_iou:
            best_idx, best_iou = f["person_idx"], v
    return best_idx if best_iou >= iou_thr else None


def evaluate_one(bind_json: Path, iou_thr: float, easycom_root: Path) -> Optional[dict]:
    pkg = json.loads(bind_json.read_text())
    name = pkg["name"]
    faces = pkg.get("faces", [])
    gt_map = gt_first_frame_bboxes(name, easycom_root)
    if gt_map is None:
        return None

    by_sid = {}
    for binding in pkg.get("bindings", []):
        by_sid.setdefault(str(binding.get("sid")), []).append(binding)
    expected = [str(s) for s in pkg.get("speakers", [])]
    if not expected:
        raise ValueError("Prediction must declare the complete speaker list")
    if len(expected) != len(set(expected)):
        raise ValueError("Speaker IDs must be unique")
    unknown = set(by_sid) - set(expected)
    if unknown:
        raise ValueError(f"Unexpected speaker IDs: {sorted(unknown)}")
    rows = []
    for sid in expected:
        records = by_sid.get(sid, [])
        b = records[0] if len(records) == 1 else {}
        pred = b.get("person_idx")
        invalid = len(records) != 1 or bool(b.get("implementation_failure"))
        invalid = invalid or not (
            type(pred) is int and pred >= 0 or pred in (None, "offscreen", "unbound")
        )
        invalid = invalid or "person_idx" not in b
        visible = sid in gt_map
        if visible:
            gt_idx = match_gt_person_idx(faces, gt_map[sid], iou_thr)
            # A missed face detection is a visible failure, never an offscreen success.
            gt_label = gt_idx if gt_idx is not None else "visible_not_detected"
        else:
            gt_label = "offscreen"
        pred_norm = pred if type(pred) is int else "offscreen"
        correct = not invalid and pred_norm == gt_label
        rows.append(
            {
                "sid": sid,
                "pred": pred_norm,
                "gt": gt_label,
                "visible": visible,
                "correct": correct,
                "implementation_failure": invalid,
                "confidence": b.get("confidence", 0.0),
                "reasoning": b.get("reasoning", ""),
            }
        )
    return {"name": name, "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default=str(CFG_PATH))
    ap.add_argument(
        "--easycom_root",
        default="",
        help="EasyCom Main directory containing Face_Bounding_Boxes",
    )
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--iou_thr", type=float, default=0.4)
    ap.add_argument("--out", default="")
    ap.add_argument("--source", default="easycom", choices=["easycom"])
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.cfg))
    src = cfg["paths"][args.source]
    easycom_root = Path(
        args.easycom_root
        or src.get("annotation_root")
        or Path(src["video_root"]).parent
    )
    if not (easycom_root / "Face_Bounding_Boxes").is_dir():
        ap.error("Set --easycom_root to a directory containing Face_Bounding_Boxes")
    out_root = Path(src["output_root"])
    bind_files = sorted(out_root.glob("*.bind.json"))
    if args.limit:
        bind_files = bind_files[: args.limit]
    print(f"[eval] {len(bind_files)} predictions in {out_root}")

    n_skipped = 0
    n_total = n_correct = 0
    n_vis = vis_correct = 0
    n_inv = inv_correct = 0
    tp = fp = fn = tn = 0
    per_video: List[dict] = []

    for f in bind_files:
        r = evaluate_one(f, args.iou_thr, easycom_root)
        if r is None:
            n_skipped += 1
            continue
        per_video.append(r)
        for row in r["rows"]:
            n_total += 1
            n_correct += int(row["correct"])
            if row["visible"]:
                n_vis += 1
                vis_correct += int(row["correct"])
                if not is_unbound(row["pred"]):
                    if row["correct"]:
                        tp += 1
                    else:
                        fp += 1
                        fn += 1
                else:
                    fn += 1
            else:
                n_inv += 1
                inv_correct += int(row["correct"])
                if not is_unbound(row["pred"]):
                    fp += 1
                else:
                    tn += 1

    def safe(num, den):
        return (num / den) if den else 0.0

    prec = safe(tp, tp + fp)
    rec = safe(tp, tp + fn)
    f1 = safe(2 * prec * rec, prec + rec)

    print(
        f"\nbinding_accuracy           : {n_correct}/{n_total} = {safe(n_correct, n_total):.4f}"
    )
    print(
        f"visible_binding_accuracy   : {vis_correct}/{n_vis} = {safe(vis_correct, n_vis):.4f}"
    )
    print(
        f"invisible_unbound_accuracy : {inv_correct}/{n_inv} = {safe(inv_correct, n_inv):.4f}"
    )
    print(f"precision/recall/F1 (bind) : {prec:.4f} / {rec:.4f} / {f1:.4f}")
    print(f"confusion (TP FP FN TN)    : {tp} {fp} {fn} {tn}")

    print(f"missing/empty annotations skipped: {n_skipped}")
    if n_total == 0:
        raise SystemExit("No annotated speaker decisions were evaluated")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps(
                {
                    "skipped_missing_annotations": n_skipped,
                    "n_total": n_total,
                    "n_correct": n_correct,
                    "binding_accuracy": safe(n_correct, n_total),
                    "visible_binding_accuracy": safe(vis_correct, n_vis),
                    "invisible_unbound_accuracy": safe(inv_correct, n_inv),
                    "precision": prec,
                    "recall": rec,
                    "f1": f1,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "tn": tn,
                    "per_video": per_video,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        print(f"[eval] wrote {args.out}")


if __name__ == "__main__":
    main()
