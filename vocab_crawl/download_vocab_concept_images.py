"""
Iconscout-only vocab crawler (one run, each word gets its own image).

This script intentionally uses ONLY Iconscout sources.
No Openverse, no Wikimedia, no other websites.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests
from PIL import Image

INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')

# Keep this strict: only Iconscout domains are accepted.
ALLOWED_ICONSCOUT_HOST_PATTERNS = (
    r"(^|\.)iconscout\.com$",
    r"(^|\.)api\.iconscout\.com$",
    r"(^|\.)cdn-iconscout\.com$",
    r"(^|\.)cdni\.iconscout\.com$",
    r"(^|\.)ik\.imagekit\.io$",  # Iconscout commonly uses ImageKit CDN
)

ICONSCOUT_SEARCH_API = "https://api.iconscout.com/v3/search"

def word_variants(word: str) -> list[str]:
    w = normalize_word(word)
    out = [w]
    if w.endswith("ies") and len(w) > 4:
        out.append(w[:-3] + "y")
    if w.endswith("s") and len(w) > 3 and not w.endswith("ss"):
        out.append(w[:-1])
    if len(w) > 2 and not w.endswith("s"):
        out.append(w + "s")
    # unique order-preserving
    uniq: list[str] = []
    for x in out:
        if x and x not in uniq:
            uniq.append(x)
    return uniq


def safe_stem(name: str) -> str:
    s = INVALID_FILENAME_CHARS.sub(" ", name).strip()
    s = re.sub(r"\s+", " ", s)
    return s.rstrip(". ") or "word"


def normalize_word(w: str) -> str:
    return re.sub(r"\s+", " ", w.strip().lower())


def is_schema_row(text: str) -> bool:
    t = text.strip()
    return not t or t.startswith("{") or '"displayName"' in t


def normalize_row_id(rid) -> int | str:
    if isinstance(rid, float) and rid == int(rid):
        return int(rid)
    try:
        return int(rid)
    except (TypeError, ValueError):
        return str(rid).strip() or "unknown"


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_dotenv_file(path: Path) -> dict[str, str]:
    """
    Minimal .env parser:
    - KEY=VALUE
    - ignores blank/comment lines
    - strips single/double quotes around values
    """
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip()
        val = v.strip().strip("'").strip('"')
        if key:
            out[key] = val
    return out


def is_allowed_iconscout_url(url: str) -> bool:
    try:
        from urllib.parse import urlparse

        host = (urlparse(url).hostname or "").lower()
    except Exception:  # noqa: BLE001
        return False
    if not host:
        return False
    return any(re.search(pat, host, re.I) for pat in ALLOWED_ICONSCOUT_HOST_PATTERNS)


def iconscout_headers(api_key: str, client_id: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {api_key}",
        "Client-ID": client_id,
        "Accept": "application/json",
        "User-Agent": "TinyTalkIconscoutCrawler/1.0",
    }


def search_iconscout_illustration(
    session: requests.Session,
    api_key: str,
    client_id: str,
    query: str,
    target_word: str,
    per_page: int = 20,
) -> list[tuple[str, str]]:
    """Return ranked [(thumb_url, asset_name), ...] from Iconscout v3 search."""
    r = session.get(
        ICONSCOUT_SEARCH_API,
        params={
            "query": query,
            "asset": "illustration",
            "per_page": str(per_page),
            "sort": "relevant",
        },
        headers=iconscout_headers(api_key, client_id),
        timeout=45,
    )
    r.raise_for_status()
    data = r.json()
    items = (((data.get("response") or {}).get("items") or {}).get("data") or [])
    variants = word_variants(target_word)
    scored: list[tuple[int, str, str]] = []
    fallback: list[tuple[str, str]] = []
    for it in items:
        if str(it.get("asset") or "").lower() != "illustration":
            continue
        name = str(it.get("name") or "")
        lowered = name.lower()
        score = 0
        matched = False
        for v in variants:
            if re.search(rf"\b{re.escape(v)}\b", lowered):
                score += 10
                matched = True
            elif v in lowered:
                score += 4
                matched = True
        # Prefer clean illustration-style names.
        if "illustration" in lowered:
            score += 2
        if "cartoon" in lowered or "2d" in lowered:
            score += 1
        thumb = ((it.get("urls") or {}).get("thumb") or "").strip()
        if not thumb or not is_allowed_iconscout_url(thumb):
            continue
        fallback.append((thumb, name))
        # First pass: prioritize entries that match the word.
        if matched:
            scored.append((score, thumb, name))

    if scored:
        scored.sort(key=lambda x: -x[0])
        return [(t, n) for _, t, n in scored]
    return fallback


def to_png_landscape_or_square(raw: bytes, dest: Path, max_side: int) -> tuple[bool, str | None]:
    try:
        im = Image.open(BytesIO(raw))
        if getattr(im, "is_animated", False):
            im.seek(0)
        im.load()
    except OSError as e:
        return False, f"decode: {e}"

    if im.mode == "P" and "transparency" in im.info:
        im = im.convert("RGBA")
    elif im.mode != "RGBA":
        im = im.convert("RGB")

    w, h = im.size
    if w < h:
        return False, "portrait_not_allowed"

    if max(w, h) > max_side:
        ratio = max_side / max(w, h)
        im = im.resize((max(1, int(w * ratio)), max(1, int(h * ratio))), Image.Resampling.LANCZOS)

    dest.parent.mkdir(parents=True, exist_ok=True)
    im.save(dest, format="PNG", optimize=True)
    return True, None


def _image_brightness(im: Image.Image) -> float:
    gray = im.convert("L")
    hist = gray.histogram()
    total = sum(hist) or 1
    return sum(i * c for i, c in enumerate(hist)) / total


def _corner_whiteness(im: Image.Image, patch: int = 24) -> float:
    rgb = im.convert("RGB")
    w, h = rgb.size
    p = max(4, min(patch, max(4, w // 4), max(4, h // 4)))
    boxes = [
        (0, 0, p, p),
        (w - p, 0, w, p),
        (0, h - p, p, h),
        (w - p, h - p, w, h),
    ]
    vals: list[float] = []
    for box in boxes:
        vals.append(_image_brightness(rgb.crop(box)))
    return sum(vals) / len(vals)


def normalize_visual_style(raw: bytes, max_side: int) -> tuple[Image.Image | None, str | None]:
    """
    Decode + normalize for app consistency:
    - landscape/square only
    - flatten transparent background onto white
    - reject dark/non-white-looking backgrounds
    """
    try:
        im = Image.open(BytesIO(raw))
        if getattr(im, "is_animated", False):
            im.seek(0)
        im.load()
    except OSError as e:
        return None, f"decode: {e}"

    if im.mode == "P" and "transparency" in im.info:
        im = im.convert("RGBA")
    elif im.mode not in ("RGBA", "RGB"):
        im = im.convert("RGB")

    w, h = im.size
    if w < h:
        return None, "portrait_not_allowed"

    # Force white background so transparent/dark assets won't appear black in viewer.
    if im.mode == "RGBA":
        canvas = Image.new("RGBA", im.size, (255, 255, 255, 255))
        canvas.alpha_composite(im)
        out = canvas.convert("RGB")
    else:
        out = im.convert("RGB")

    mean_brightness = _image_brightness(out)
    corner_white = _corner_whiteness(out)
    if mean_brightness < 95 or corner_white < 165:
        return None, "dark_or_non_white_background"

    ow, oh = out.size
    if max(ow, oh) > max_side:
        ratio = max_side / max(ow, oh)
        out = out.resize((max(1, int(ow * ratio)), max(1, int(oh * ratio))), Image.Resampling.LANCZOS)

    return out, None


def pick_iconscout_asset_auto(
    session: requests.Session,
    word: str,
    api_key: str,
    client_id: str,
    delay: float = 0.2,
) -> list[tuple[str, str]]:
    queries = [word]
    all_hits: list[tuple[str, str]] = []
    seen: set[str] = set()
    for q in queries:
        try:
            hits = search_iconscout_illustration(
                session,
                api_key,
                client_id,
                q,
                target_word=word,
                per_page=24,
            )
            for url, title in hits:
                if url in seen:
                    continue
                seen.add(url)
                all_hits.append((url, title))
        except requests.RequestException:
            pass
        time.sleep(delay)
    return all_hits


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    dotenv = load_dotenv_file(root / ".env")

    parser = argparse.ArgumentParser(description="Iconscout-only crawler (word-by-word)")
    parser.add_argument("--excel", type=Path, default=root / "assets" / "VocabData.xlsx")
    parser.add_argument("--out-vocab", type=Path, default=root / "assets" / "vocab")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-side", type=int, default=1400)
    parser.add_argument("--delay", type=float, default=0.2)
    parser.add_argument("--iconscout-api-key", type=str, default="")
    parser.add_argument("--iconscout-client-id", type=str, default="")
    parser.add_argument("--overwrite", action="store_true", help="Redownload even if file exists")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    df = pd.read_excel(args.excel)
    if "word" not in df.columns or "id" not in df.columns:
        raise SystemExit("Excel must include word and id")

    api_key = (
        args.iconscout_api_key
        or os.getenv("ICONSCOUT_API_KEY")
        or dotenv.get("ICONSCOUT_API_KEY")
        or ""
    ).strip()
    client_id = (
        args.iconscout_client_id
        or os.getenv("ICONSCOUT_CLIENT_ID")
        or dotenv.get("ICONSCOUT_CLIENT_ID")
        or ""
    ).strip()
    if not api_key or not client_id:
        raise SystemExit(
            "Missing Iconscout credentials. Set ICONSCOUT_API_KEY and ICONSCOUT_CLIENT_ID "
            "or pass --iconscout-api-key/--iconscout-client-id."
        )

    words = df["word"].dropna().astype(str)
    word_counts = words.value_counts()

    targets: list[dict] = []
    for _, row in df.iterrows():
        rw = row.get("word")
        if pd.isna(rw):
            continue
        word = str(rw).strip()
        if is_schema_row(word):
            continue

        nid = normalize_row_id(row.get("id"))
        stem = safe_stem(word)
        filename = f"{stem}__{nid}.png" if word_counts.get(word, 0) > 1 else f"{stem}.png"
        targets.append({"id": nid, "word": word, "file": filename})

    if args.limit:
        targets = targets[: args.limit]

    args.out_vocab.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({"User-Agent": "TinyTalkIconscoutCrawler/1.0"})

    report_items: list[dict] = []
    failed: list[dict] = []

    for t in targets:
        rec = {
            "id": t["id"],
            "word": t["word"],
            "file": t["file"],
            "ok": False,
            "sourceProvider": "iconscout",
            "sourceUrl": None,
            "sourceTitle": None,
            "error": None,
        }

        dest = args.out_vocab / t["file"]
        if dest.exists() and not args.overwrite:
            rec["ok"] = True
            rec["error"] = "skipped_existing_file"
            report_items.append(rec)
            continue

        candidates = pick_iconscout_asset_auto(
            session,
            t["word"],
            api_key=api_key,
            client_id=client_id,
            delay=args.delay,
        )
        if not candidates:
            rec["error"] = "no_iconscout_asset_for_word"
            failed.append({**rec})
            report_items.append(rec)
            continue

        picked = False
        last_err: str | None = None
        for url, asset_name in candidates[:10]:
            rec["sourceUrl"] = url
            rec["sourceTitle"] = asset_name
            if args.dry_run:
                picked = True
                break
            try:
                r = session.get(url, timeout=60)
                r.raise_for_status()
                normalized, err = normalize_visual_style(r.content, args.max_side)
                if normalized is not None:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    normalized.save(dest, format="PNG", optimize=True)
                    picked = True
                    break
                last_err = err or "invalid_image"
                # try next candidate for orientation/background quality issues
                if err in ("portrait_not_allowed", "dark_or_non_white_background"):
                    continue
                break
            except requests.RequestException as e:
                last_err = f"download: {e}"
                continue

        if not picked:
            rec["error"] = last_err or "no_valid_iconscout_candidate"
            failed.append({**rec})
            report_items.append(rec)
            continue

        rec["ok"] = True
        report_items.append(rec)

    report_path = args.out_vocab / "_vocab_concept_report.json"
    report_path.write_text(
        json.dumps({"items": report_items, "failed": failed}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    ok_count = sum(1 for x in report_items if x.get("ok"))
    print(f"Done: {ok_count}/{len(report_items)} mapped. Report: {report_path}")


if __name__ == "__main__":
    main()
