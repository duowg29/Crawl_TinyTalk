"""
Batch-remove solid / near-white backgrounds from PNGs (flood-fill from edges).

Fast path for icons with white margins: does NOT use rembg/ML. For photos or
complex backgrounds, use rembg separately.

Usage:
  python batch_remove_white_bg.py --input assets/vocab --output assets/vocab_nobg
  python batch_remove_white_bg.py --input assets/vocab --in-place --backup assets/vocab_backup

Requires: opencv-python-headless, numpy
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np


def _flood_mask_bgr(bgr: np.ndarray, tol: int) -> np.ndarray:
    """Binary mask (H, W) uint8 0/255: background connected to edges, white-ish."""
    h, w = bgr.shape[:2]
    flags = (
        cv2.FLOODFILL_MASK_ONLY
        | cv2.FLOODFILL_FIXED_RANGE
        | (255 << 8)
    )
    seeds = [
        (0, 0),
        (w - 1, 0),
        (0, h - 1),
        (w - 1, h - 1),
        (w // 2, 0),
        (w // 2, h - 1),
        (0, h // 2),
        (w - 1, h // 2),
    ]
    combined = np.zeros((h, w), np.uint8)
    for x, y in seeds:
        ref = bgr.copy()
        m = np.zeros((h + 2, w + 2), np.uint8)
        cv2.floodFill(
            ref,
            m,
            (x, y),
            (0, 0, 0),
            (tol, tol, tol),
            (tol, tol, tol),
            flags,
        )
        combined = np.maximum(combined, m[1:-1, 1:-1])
    return combined


def remove_white_bg(
    src: Path,
    dst: Path,
    tol: int,
    *,
    feather: int = 0,
) -> tuple[bool, str]:
    bgr = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if bgr is None:
        return False, f"cannot read: {src}"

    bg = _flood_mask_bgr(bgr, tol)
    if feather > 0:
        k = 2 * feather + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        bg = cv2.dilate(bg, kernel)

    alpha = np.where(bg > 0, 0, 255).astype(np.uint8)
    bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = alpha

    dst.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(dst), bgra)
    if not ok:
        return False, f"cannot write: {dst}"
    return True, ""


def _job(args: tuple[str, str, int, int]) -> tuple[str, bool, str]:
    src_s, dst_s, tol, feather = args
    ok, msg = remove_white_bg(Path(src_s), Path(dst_s), tol, feather=feather)
    return src_s, ok, msg


def main() -> int:
    ap = argparse.ArgumentParser(description="Batch white-background removal (edge flood-fill).")
    ap.add_argument("--input", "-i", type=Path, required=True, help="Folder of PNGs")
    ap.add_argument("--output", "-o", type=Path, help="Output folder (default: input with _nobg)")
    ap.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite PNGs in --input (use with --backup recommended)",
    )
    ap.add_argument("--backup", type=Path, help="Copy entire --input tree here before in-place")
    ap.add_argument("--tol", type=int, default=18, help="BGR tolerance for flood fill (0-80)")
    ap.add_argument(
        "--feather",
        type=int,
        default=0,
        help="Dilate background mask by N px to eat anti-alias fringe (0=off)",
    )
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    ap.add_argument("--limit", type=int, default=0, help="Process at most N files (debug)")
    args = ap.parse_args()

    inp = args.input.resolve()
    if not inp.is_dir():
        print(f"Not a directory: {inp}", file=sys.stderr)
        return 1

    if args.in_place and args.output:
        print("Use either --in-place or --output, not both.", file=sys.stderr)
        return 1

    if args.backup:
        if not args.in_place:
            print("--backup only applies with --in-place", file=sys.stderr)
            return 1
        b = args.backup.resolve()
        if b.exists():
            print(f"Backup path already exists: {b}", file=sys.stderr)
            return 1
        print(f"Copying {inp} -> {b} ...")
        shutil.copytree(inp, b)

    if args.in_place:
        out_root = inp
    else:
        out_root = (args.output or inp.parent / f"{inp.name}_nobg").resolve()

    files = sorted(inp.rglob("*.png"))
    if args.limit:
        files = files[: args.limit]

    if not files:
        print(f"No PNG files under {inp}")
        return 0

    work: list[tuple[str, str, int, int]] = []
    for p in files:
        rel = p.relative_to(inp)
        if args.in_place:
            dst = p
        else:
            dst = out_root / rel
        work.append((str(p), str(dst), args.tol, args.feather))

    ok_n = 0
    err_n = 0
    if args.workers <= 1:
        for item in work:
            src_s, good, msg = _job(item)
            if good:
                ok_n += 1
            else:
                err_n += 1
                print(msg or src_s, file=sys.stderr)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(_job, item): item[0] for item in work}
            for fut in as_completed(futs):
                src_s, good, msg = fut.result()
                if good:
                    ok_n += 1
                else:
                    err_n += 1
                    print(msg or src_s, file=sys.stderr)

    print(f"Done: {ok_n} ok, {err_n} errors, output: {out_root}")
    return 0 if err_n == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
