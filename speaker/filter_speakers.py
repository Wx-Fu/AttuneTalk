"""Delete output JSONs whose `speakers` count is below threshold.

Usage:
  python filter_speakers.py --dir /path/to/output/hq [--min-speakers 2] [--workers 32] [--dry-run]
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


def check_one(path_str: str, min_speakers: int, dry_run: bool) -> tuple:
    p = Path(path_str)
    try:
        with open(p, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception as ex:
        return ("error_read", path_str, str(ex))

    speakers = payload.get("speakers")
    if speakers is None:
        speakers = sorted({d.get("speaker") for d in payload.get("diar", [])})
    n = len(speakers) if isinstance(speakers, list) else 0

    if n >= min_speakers:
        return ("keep", path_str, n)

    if dry_run:
        return ("would_delete", path_str, n)

    try:
        os.remove(p)
        return ("deleted", path_str, n)
    except Exception as ex:
        return ("error_delete", path_str, str(ex))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dir", required=True, help="Output directory containing per-video JSONs"
    )
    ap.add_argument("--min-speakers", type=int, default=2)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 16)
    ap.add_argument("--dry-run", action="store_true", help="Only report; do not delete")
    args = ap.parse_args()

    root = Path(args.dir)
    files = sorted(str(p) for p in root.glob("*.json"))
    print(
        f"Scanning {len(files)} json files under {root} (min_speakers={args.min_speakers}, "
        f"workers={args.workers}, dry_run={args.dry_run})"
    )

    counts = {
        "keep": 0,
        "deleted": 0,
        "would_delete": 0,
        "error_read": 0,
        "error_delete": 0,
    }
    errors = []

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [
            ex.submit(check_one, f, args.min_speakers, args.dry_run) for f in files
        ]
        for i, fu in enumerate(as_completed(futures), 1):
            status, path, info = fu.result()
            counts[status] = counts.get(status, 0) + 1
            if status.startswith("error"):
                errors.append((status, path, info))
            if i % 500 == 0:
                print(f"  processed {i}/{len(files)}  {counts}")

    print("\nDone.")
    for k, v in counts.items():
        print(f"  {k:14s}: {v}")
    if errors:
        print(f"\nFirst 10 errors:")
        for s, p, info in errors[:10]:
            print(f"  [{s}] {p}: {info}")


if __name__ == "__main__":
    main()
