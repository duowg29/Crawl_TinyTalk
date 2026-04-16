from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run rembg test batch for assets/test -> assets/testRemovebg",
    )
    ap.add_argument("--limit", type=int, default=20, help="Number of images to process")
    ap.add_argument("--model", default="isnet-general-use", help="rembg model name")
    ap.add_argument(
        "--no-alpha-matting",
        action="store_true",
        help="Disable alpha matting for faster testing",
    )
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    script = root / "batch_remove_bg_rembg.py"
    inp = root / "assets" / "test"
    out = root / "assets" / "testRemovebg"
    report = out / "_removebg_report.jsonl"

    if not script.is_file():
        print(f"Missing script: {script}", file=sys.stderr)
        return 1
    if not inp.is_dir():
        print(f"Missing input folder: {inp}", file=sys.stderr)
        return 1

    cmd = [
        sys.executable,
        str(script),
        "-i",
        str(inp),
        "-o",
        str(out),
        "--limit",
        str(args.limit),
        "--model",
        args.model,
        "--report-json",
        str(report),
    ]
    if args.no_alpha_matting:
        cmd.append("--no-alpha-matting")

    print("Running:", " ".join(cmd))
    return subprocess.call(cmd, cwd=str(root))


if __name__ == "__main__":
    raise SystemExit(main())
