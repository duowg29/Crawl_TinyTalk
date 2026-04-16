"""
Normalize asset filenames for storage systems (e.g. Supabase).

Rules implemented:
- Remove apostrophes: ' and ’
- Remove diacritics/accents: café -> cafe

By default, this script targets assets/vocab/*.png.
"""

from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path


def strip_accents(text: str) -> str:
    # NFKD separates base chars + combining marks, then we drop combining marks.
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_stem(stem: str) -> str:
    out = strip_accents(stem)
    out = out.replace("'", "").replace("’", "")
    out = re.sub(r"\s+", " ", out).strip()
    return out or "file"


def unique_target_path(target: Path) -> Path:
    if not target.exists():
        return target
    base = target.stem
    suffix = target.suffix
    parent = target.parent
    i = 2
    while True:
        candidate = parent / f"{base}__renamed{i}{suffix}"
        if not candidate.exists():
            return candidate
        i += 1


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Normalize image filenames for Supabase upload")
    parser.add_argument(
        "--dir",
        type=Path,
        default=root / "assets" / "vocab",
        help="Target folder containing images",
    )
    parser.add_argument(
        "--glob",
        type=str,
        default="*.png",
        help="File glob to process (default: *.png)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Preview changes only")
    args = parser.parse_args()

    target_dir = args.dir
    files = sorted(target_dir.glob(args.glob))
    if not files:
        print(f"No files found in {target_dir} with glob {args.glob}")
        return

    changed = 0
    skipped = 0
    for src in files:
        new_stem = normalize_stem(src.stem)
        if new_stem == src.stem:
            skipped += 1
            continue
        dst = src.with_name(new_stem + src.suffix)
        dst = unique_target_path(dst)
        changed += 1
        if args.dry_run:
            print(f"[DRY] {src.name}  ->  {dst.name}")
        else:
            src.rename(dst)
            print(f"{src.name}  ->  {dst.name}")

    mode = "DRY-RUN" if args.dry_run else "DONE"
    print(f"{mode}: renamed {changed}, unchanged {skipped}, total {len(files)}")


if __name__ == "__main__":
    main()

