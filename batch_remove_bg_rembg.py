"""
Safer batch background removal using rembg with quality gate and fallback model.

This version tries to avoid over-cutting by:
1) checking foreground mask quality,
2) retrying with a secondary model when needed,
3) optionally falling back to the original image.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

try:
    from rembg import new_session, remove
except ImportError:
    print(
        "Missing rembg. Install: pip install \"rembg[cpu]\" "
        "(or onnxruntime-gpu for NVIDIA).",
        file=sys.stderr,
    )
    raise


def run_remove(
    data: bytes,
    *,
    session,
    alpha_matting: bool,
    fg_th: int,
    bg_th: int,
    erode: int,
    post_process_mask: bool,
) -> bytes:
    try:
        out = remove(
            data,
            session=session,
            alpha_matting=alpha_matting,
            alpha_matting_foreground_threshold=fg_th,
            alpha_matting_background_threshold=bg_th,
            alpha_matting_erode_size=erode,
            post_process_mask=post_process_mask,
        )
    except Exception as e:
        raise RuntimeError(str(e)) from e
    return out


def analyze_alpha(png_bytes: bytes) -> tuple[float, float]:
    """Return (foreground_ratio, largest_component_ratio)."""
    with Image.open(io.BytesIO(png_bytes)) as img:
        rgba = img.convert("RGBA")
        alpha = np.array(rgba)[:, :, 3]

    fg = alpha > 0
    fg_px = int(fg.sum())
    total_px = int(alpha.size)
    if total_px == 0 or fg_px == 0:
        return 0.0, 0.0

    fg_ratio = fg_px / total_px
    # Approximate largest component by scanline clustering fallback:
    # for reliability and zero extra dependencies, use simple row/col occupancy.
    # This is coarse but useful for detecting fragmented masks.
    rows = np.where(fg.any(axis=1))[0]
    cols = np.where(fg.any(axis=0))[0]
    if rows.size == 0 or cols.size == 0:
        return fg_ratio, 0.0
    box_area = (rows[-1] - rows[0] + 1) * (cols[-1] - cols[0] + 1)
    largest_component_ratio = min(1.0, fg_px / max(1, box_area))
    return fg_ratio, largest_component_ratio


def quality_pass(
    png_bytes: bytes,
    *,
    min_fg_ratio: float,
    max_fg_ratio: float,
    min_compact_ratio: float,
) -> tuple[bool, dict]:
    fg_ratio, compact_ratio = analyze_alpha(png_bytes)
    ok = (
        min_fg_ratio <= fg_ratio <= max_fg_ratio
        and compact_ratio >= min_compact_ratio
    )
    return ok, {
        "fg_ratio": round(fg_ratio, 4),
        "compact_ratio": round(compact_ratio, 4),
        "ok": bool(ok),
    }


def preserve_entity_mask(
    png_bytes: bytes,
    *,
    min_component_pixels: int = 64,
    keep_component_ratio: float = 0.03,
) -> bytes:
    """
    Fix internal cut artifacts by:
    - filling holes inside foreground,
    - removing tiny fragmented components,
    - keeping all significant components (not only one).
    """
    with Image.open(io.BytesIO(png_bytes)) as img:
        rgba = img.convert("RGBA")
        arr = np.array(rgba)

    alpha = arr[:, :, 3]
    fg = alpha > 0
    if not fg.any():
        return png_bytes

    # Fill holes inside foreground:
    # holes = inverse(fg) minus inverse(fg) connected to image border.
    inv = (~fg).astype(np.uint8) * 255
    h, w = inv.shape
    flood = inv.copy()
    mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, mask, (0, 0), 128)
    border_bg = flood == 128
    holes = (inv == 255) & (~border_bg)
    fg_filled = fg | holes

    # Remove tiny fragments but keep meaningful disconnected parts.
    labels_n, labels, stats, _ = cv2.connectedComponentsWithStats(
        fg_filled.astype(np.uint8), connectivity=8
    )
    if labels_n <= 1:
        return png_bytes

    areas = stats[1:, cv2.CC_STAT_AREA]
    if areas.size == 0:
        return png_bytes
    largest = int(areas.max())
    dyn_min = max(min_component_pixels, int(largest * keep_component_ratio))

    keep = np.zeros_like(fg_filled, dtype=bool)
    for label_idx in range(1, labels_n):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area >= dyn_min:
            keep |= labels == label_idx

    if not keep.any():
        keep = fg_filled

    # Preserve original soft edges; only force-filled holes to opaque.
    holes_kept = holes & keep
    new_alpha = alpha.copy()
    new_alpha[~keep] = 0
    new_alpha[holes_kept] = 255
    arr[:, :, 3] = new_alpha

    out = io.BytesIO()
    Image.fromarray(arr, mode="RGBA").save(out, format="PNG")
    return out.getvalue()


def process_one(
    src: Path,
    dst: Path,
    *,
    session_primary,
    session_secondary,
    alpha_matting: bool,
    fg_th: int,
    bg_th: int,
    erode: int,
    post_process_mask: bool,
    min_fg_ratio: float,
    max_fg_ratio: float,
    min_compact_ratio: float,
    fallback_original: bool,
    preserve_entity: bool,
) -> tuple[bool, str, str, dict]:
    try:
        data = src.read_bytes()
    except OSError as e:
        return False, "io_error", str(e), {}

    try:
        out_primary = run_remove(
            data,
            session=session_primary,
            alpha_matting=alpha_matting,
            fg_th=fg_th,
            bg_th=bg_th,
            erode=erode,
            post_process_mask=post_process_mask,
        )
    except Exception as e:
        out_primary = b""
        primary_err = str(e)
    else:
        primary_err = ""

    if out_primary:
        if preserve_entity:
            out_primary = preserve_entity_mask(out_primary)
        ok_primary, metrics_primary = quality_pass(
            out_primary,
            min_fg_ratio=min_fg_ratio,
            max_fg_ratio=max_fg_ratio,
            min_compact_ratio=min_compact_ratio,
        )
        if ok_primary:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(out_primary)
            return True, "primary", "", metrics_primary
    else:
        metrics_primary = {"ok": False, "error": primary_err}

    if session_secondary is not None:
        try:
            out_secondary = run_remove(
                data,
                session=session_secondary,
                alpha_matting=alpha_matting,
                fg_th=fg_th,
                bg_th=bg_th,
                erode=erode,
                post_process_mask=post_process_mask,
            )
            if preserve_entity:
                out_secondary = preserve_entity_mask(out_secondary)
            ok_secondary, metrics_secondary = quality_pass(
                out_secondary,
                min_fg_ratio=min_fg_ratio,
                max_fg_ratio=max_fg_ratio,
                min_compact_ratio=min_compact_ratio,
            )
            if ok_secondary:
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(out_secondary)
                return True, "secondary", "", metrics_secondary
        except Exception as e:
            metrics_secondary = {"ok": False, "error": str(e)}
    else:
        metrics_secondary = {"ok": False, "skipped": True}

    if fallback_original:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        return True, "fallback_original", "", {
            "primary": metrics_primary,
            "secondary": metrics_secondary,
        }
    return False, "quality_failed", f"{src}", {
        "primary": metrics_primary,
        "secondary": metrics_secondary,
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Batch HQ background removal (rembg).",
    )
    ap.add_argument("-i", "--input", type=Path, required=True)
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument(
        "--model",
        default="isnet-general-use",
        help="rembg model: birefnet-general (sharp, default), "
        "isnet-general-use (good alternative), u2net (older, faster)",
    )
    ap.add_argument(
        "--secondary-model",
        default="birefnet-general",
        help="Fallback model when primary fails quality gate; empty to disable.",
    )
    ap.add_argument(
        "--alpha-matting",
        dest="alpha_matting",
        action="store_true",
        default=False,
        help="Refine edges with alpha matting (default: off for safer batch)",
    )
    ap.add_argument(
        "--no-alpha-matting",
        dest="alpha_matting",
        action="store_false",
        help="Faster, harder mask edges",
    )
    ap.add_argument("--fg-threshold", type=int, default=240)
    ap.add_argument("--bg-threshold", type=int, default=10)
    ap.add_argument(
        "--erode",
        type=int,
        default=6,
        help="Alpha-matting trimap erosion (smaller = finer hair/detail, default 6)",
    )
    ap.add_argument(
        "--post-process-mask",
        action="store_true",
        help="Clean up mask (can help speckles; may alter thin lines)",
    )
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--min-fg-ratio", type=float, default=0.10)
    ap.add_argument("--max-fg-ratio", type=float, default=0.95)
    ap.add_argument(
        "--min-compact-ratio",
        type=float,
        default=0.05,
        help="Lower means more tolerant to fragmented masks",
    )
    ap.add_argument(
        "--no-fallback-original",
        action="store_true",
        help="Fail image instead of keeping original when both models fail",
    )
    ap.add_argument(
        "--preserve-entity",
        dest="preserve_entity",
        action="store_true",
        default=True,
        help="Fill internal holes and keep significant components (default: on)",
    )
    ap.add_argument(
        "--no-preserve-entity",
        dest="preserve_entity",
        action="store_false",
        help="Disable internal-hole protection",
    )
    ap.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Optional path to write per-image decisions as JSONL",
    )
    args = ap.parse_args()

    inp = args.input.resolve()
    out_root = args.output.resolve()
    if not inp.is_dir():
        print(f"Not a directory: {inp}", file=sys.stderr)
        return 1

    files = sorted(inp.rglob("*.png"))
    if args.limit:
        files = files[: args.limit]

    if not files:
        print("No PNG files found.")
        return 0

    print(f"Loading primary model {args.model!r} (may download on first run)...")
    t0 = time.perf_counter()
    session_primary = new_session(args.model)
    print(f"Primary model ready in {time.perf_counter() - t0:.1f}s")

    session_secondary = None
    if args.secondary_model:
        print(f"Loading secondary model {args.secondary_model!r}...")
        t1 = time.perf_counter()
        session_secondary = new_session(args.secondary_model)
        print(f"Secondary model ready in {time.perf_counter() - t1:.1f}s")

    ok_n = 0
    err_n = 0
    primary_n = 0
    secondary_n = 0
    fallback_n = 0
    report_fp = None
    if args.report_json:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        report_fp = args.report_json.open("w", encoding="utf-8")
    t_batch = time.perf_counter()
    for i, p in enumerate(files, 1):
        rel = p.relative_to(inp)
        dst = out_root / rel
        ok, source, msg, metrics = process_one(
            p,
            dst,
            session_primary=session_primary,
            session_secondary=session_secondary,
            alpha_matting=args.alpha_matting,
            fg_th=args.fg_threshold,
            bg_th=args.bg_threshold,
            erode=args.erode,
            post_process_mask=args.post_process_mask,
            min_fg_ratio=args.min_fg_ratio,
            max_fg_ratio=args.max_fg_ratio,
            min_compact_ratio=args.min_compact_ratio,
            fallback_original=not args.no_fallback_original,
            preserve_entity=args.preserve_entity,
        )
        if source == "primary":
            primary_n += 1
        elif source == "secondary":
            secondary_n += 1
        elif source == "fallback_original":
            fallback_n += 1

        if report_fp is not None:
            report_fp.write(
                json.dumps(
                    {
                        "file": str(rel).replace("\\", "/"),
                        "status": "ok" if ok else "error",
                        "source": source,
                        "metrics": metrics,
                    },
                    ensure_ascii=True,
                )
                + "\n"
            )

        if ok:
            ok_n += 1
        else:
            err_n += 1
            print(msg, file=sys.stderr)
        if i % 50 == 0 or i == len(files):
            elapsed = time.perf_counter() - t_batch
            rate = i / elapsed if elapsed > 0 else 0
            print(f"  {i}/{len(files)}  ({rate:.2f} img/s)")

    if report_fp is not None:
        report_fp.close()
    print(
        "Done: "
        f"{ok_n} ok, {err_n} errors -> {out_root} | "
        f"primary={primary_n}, secondary={secondary_n}, fallback_original={fallback_n}"
    )
    return 0 if err_n == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
