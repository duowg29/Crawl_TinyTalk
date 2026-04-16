from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import time
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests
from PIL import Image

INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
ICONSCOUT_SEARCH_API = "https://api.iconscout.com/v3/search"
DEFAULT_UA = "TinyTalkIconscoutCrawler/1.0"
ALLOWED_ICONSCOUT_HOST_PATTERNS = (
    r"(^|\.)iconscout\.com$",
    r"(^|\.)api\.iconscout\.com$",
    r"(^|\.)cdn-iconscout\.com$",
    r"(^|\.)cdni\.iconscout\.com$",
    r"(^|\.)ik\.imagekit\.io$",
)
QUERY_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "to",
        "of",
        "in",
        "on",
        "at",
        "for",
        "and",
        "or",
        "be",
        "is",
        "are",
        "with",
        "by",
    }
)
TITLE_NEGATIVE = re.compile(
    r"\b("
    r"knife|sword|gun|weapon|blood|kill|murder|crime|attack|fight|war|"
    r"horror|scary|angry|rage|threat|terror|monster|zombie|skull|funeral|"
    r"dead|death|coffin|injury|wound|toxic|poison|smoking|alcohol|drunk"
    r")\b",
    re.I,
)
TITLE_BRIGHT = re.compile(
    r"\b("
    r"happy|smile|smiling|family|friend|kids?|children|play|playing|"
    r"love|care|kind|gift|celebrat|party|sunny|bright|colorful|cute"
    r")\b",
    re.I,
)


def load_dotenv_file(path: Path) -> dict[str, str]:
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


def is_schema_row(word: str) -> bool:
    t = word.strip()
    return not t or t.startswith("{") or '"displayName"' in t


def safe_stem(word: str) -> str:
    s = INVALID_FILENAME_CHARS.sub(" ", word).strip()
    s = re.sub(r"\s+", " ", s)
    return s.rstrip(". ") or "word"


def normalize_row_id(rid) -> int | str:
    if isinstance(rid, float) and rid == int(rid):
        return int(rid)
    try:
        return int(rid)
    except (TypeError, ValueError):
        return str(rid).strip() or "unknown"


def word_tokens(word: str) -> list[str]:
    parts = re.findall(r"[a-z0-9']+", word.lower())
    return [p for p in parts if p not in QUERY_STOPWORDS and len(p) >= 2]


def is_allowed_iconscout_url(url: str) -> bool:
    try:
        host = (urlparse(url).hostname or "").lower()
    except Exception:
        return False
    if not host:
        return False
    return any(re.search(pat, host, re.I) for pat in ALLOWED_ICONSCOUT_HOST_PATTERNS)


def iconscout_headers(api_key: str, client_id: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {api_key}",
        "Client-ID": client_id,
        "Accept": "application/json",
        "User-Agent": DEFAULT_UA,
    }


def iconscout_title_score(word: str, title: str) -> int:
    lowered = title.lower()
    score = 0
    matched = False
    for tok in word_tokens(word):
        if re.search(rf"\b{re.escape(tok)}\b", lowered):
            score += 12
            matched = True
        elif tok in lowered:
            score += 6
            matched = True
    if not matched:
        score -= 20
    if "illustration" in lowered:
        score += 4
    if TITLE_NEGATIVE.search(lowered):
        score -= 24
    if TITLE_BRIGHT.search(lowered):
        score += 8
    return score


def search_iconscout_illustration(
    session: requests.Session,
    api_key: str,
    client_id: str,
    query: str,
    per_page: int = 30,
) -> list[tuple[int, str, str]]:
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
    out: list[tuple[int, str, str]] = []
    for it in items:
        if str(it.get("asset") or "").lower() != "illustration":
            continue
        title = str(it.get("name") or "").strip()
        urls = it.get("urls") or {}
        url = str(urls.get("thumb") or urls.get("512") or urls.get("256") or "").strip()
        if not url or not is_allowed_iconscout_url(url):
            continue
        out.append((0, url, title))
    return out


class LocalClipScorer:
    def __init__(self, model_name: str = "ViT-B-32", pretrained: str = "laion2b_s34b_b79k", device: str = "auto"):
        self._ok = False
        self._err: str | None = None
        try:
            import open_clip
            import torch
        except ImportError as e:
            self._err = f"missing_dependency: {e}"
            return

        if device == "auto":
            real_dev = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            real_dev = device
        self._torch = torch
        self._device = real_dev
        try:
            model, _, preprocess = open_clip.create_model_and_transforms(
                model_name,
                pretrained=pretrained,
                device=real_dev,
            )
            self._tokenizer = open_clip.get_tokenizer(model_name)
            self._model = model.eval()
            self._preprocess = preprocess
            self._ok = True
        except Exception as e:
            self._err = f"init_failed: {e}"

    @property
    def ready(self) -> bool:
        return self._ok

    @property
    def error(self) -> str | None:
        return self._err

    def score(self, word: str, raw: bytes) -> float | None:
        if not self._ok:
            return None
        try:
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            prompts = [f"a clean illustration of {word}", f"an illustration representing {word}", word]
            image_input = self._preprocess(im).unsqueeze(0).to(self._device)
            text_input = self._tokenizer(prompts).to(self._device)
            with self._torch.no_grad():
                img_feat = self._model.encode_image(image_input)
                txt_feat = self._model.encode_text(text_input)
                img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
                txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
                sims = (img_feat @ txt_feat.T).squeeze(0)
                best = float(sims.max().item())
            return (best + 1.0) * 50.0
        except Exception:
            return None


def download_image_bytes(session: requests.Session, url: str) -> bytes:
    r = session.get(url, timeout=90)
    r.raise_for_status()
    return r.content


def to_png_landscape_file(raw: bytes, dest: Path, max_side: int = 1600) -> tuple[bool, str | None]:
    try:
        im = Image.open(io.BytesIO(raw))
        if getattr(im, "is_animated", False):
            im.seek(0)
        im.load()
    except OSError as e:
        return False, f"PIL: {e}"

    if im.mode == "P" and "transparency" in im.info:
        im = im.convert("RGBA")
    elif im.mode == "RGBA":
        pass
    else:
        im = im.convert("RGB")

    w, h = im.size
    if w < h:
        return False, "portrait_after_decode"

    # Force white background for transparent illustrations to avoid dark UI output.
    if im.mode == "RGBA":
        canvas = Image.new("RGBA", im.size, (255, 255, 255, 255))
        canvas.alpha_composite(im)
        im = canvas.convert("RGB")

    # Keep style positive/clean: reject too dark or too grayscale illustrations.
    stat = im.convert("L").getextrema()
    if stat:
        lo, hi = stat
        if hi < 85:
            return False, "too_dark"
    hsv = im.convert("HSV")
    sat_band = hsv.split()[1]
    sat_stat = sat_band.getextrema()
    if sat_stat:
        s_lo, s_hi = sat_stat
        if s_hi < 20:
            return False, "too_gray"

    if max(w, h) > max_side:
        ratio = max_side / max(w, h)
        im = im.resize((max(1, int(w * ratio)), max(1, int(h * ratio))), Image.Resampling.LANCZOS)
    dest.parent.mkdir(parents=True, exist_ok=True)
    im.save(dest, format="PNG", optimize=True)
    return True, None


def rerank_with_local_ai(
    session: requests.Session,
    word: str,
    pool: list[tuple[int, str, str]],
    scorer: LocalClipScorer,
    topk: int,
    ai_weight: float,
) -> list[tuple[float, str, str, int, float | None]]:
    n = min(max(topk, 1), len(pool))
    rescored: list[tuple[float, str, str, int, float | None]] = []
    for idx, (rule_sc, url, title) in enumerate(pool):
        ai_sc: float | None = None
        if idx < n:
            try:
                ai_sc = scorer.score(word, download_image_bytes(session, url))
            except requests.RequestException:
                ai_sc = None
        if ai_sc is None or math.isnan(ai_sc):
            final_sc = float(rule_sc)
        else:
            final_sc = (1.0 - ai_weight) * float(rule_sc) + ai_weight * ai_sc
        rescored.append((final_sc, url, title, rule_sc, ai_sc))
    rescored.sort(key=lambda x: -x[0])
    return rescored


def run() -> None:
    root = Path(__file__).resolve().parent.parent
    dotenv = load_dotenv_file(root / ".env")

    parser = argparse.ArgumentParser(description="Download vocab images from Iconscout illustrations only")
    parser.add_argument("--excel", type=Path, default=root / "assets" / "VocabData.xlsx")
    parser.add_argument("--out", type=Path, default=root / "assets" / "vocab")
    parser.add_argument("--delay", type=float, default=0.30)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-side", type=int, default=1600)
    parser.add_argument("--iconscout-api-key", type=str, default="")
    parser.add_argument("--iconscout-client-id", type=str, default="")
    parser.add_argument("--ai-score", action="store_true")
    parser.add_argument("--ai-topk", type=int, default=5)
    parser.add_argument("--ai-weight", type=float, default=0.60)
    parser.add_argument("--ai-model", type=str, default="ViT-B-32")
    parser.add_argument("--ai-pretrained", type=str, default="laion2b_s34b_b79k")
    parser.add_argument("--ai-device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    api_key = (args.iconscout_api_key or os.getenv("ICONSCOUT_API_KEY") or dotenv.get("ICONSCOUT_API_KEY") or "").strip()
    client_id = (args.iconscout_client_id or os.getenv("ICONSCOUT_CLIENT_ID") or dotenv.get("ICONSCOUT_CLIENT_ID") or "").strip()
    if not api_key or not client_id:
        raise SystemExit("Missing ICONSCOUT_API_KEY / ICONSCOUT_CLIENT_ID in .env or CLI args.")

    df = pd.read_excel(args.excel)
    if "word" not in df.columns or "id" not in df.columns:
        raise SystemExit("Excel can co cot word va id")
    words = df["word"].dropna().astype(str)
    word_counts = words.value_counts()

    session = requests.Session()
    session.headers.update({"User-Agent": DEFAULT_UA})

    ai_weight = max(0.0, min(1.0, args.ai_weight))
    scorer = LocalClipScorer(args.ai_model, args.ai_pretrained, args.ai_device) if args.ai_score else None
    if args.ai_score and scorer and not scorer.ready:
        print(f"[WARN] AI scorer unavailable: {scorer.error}. Fallback to rule-only.")

    report: list[dict] = []
    failed: list[dict] = []
    n_ok = 0
    processed = 0

    for _, row in df.iterrows():
        if args.limit and processed >= args.limit:
            break
        raw_w = row["word"]
        if pd.isna(raw_w):
            continue
        word = str(raw_w).strip()
        if is_schema_row(word):
            continue

        nid = normalize_row_id(row["id"])
        stem = safe_stem(word)
        filename = f"{stem}__{nid}.png" if word_counts.get(word, 0) > 1 else f"{stem}.png"
        rec: dict = {
            "id": nid,
            "word": word,
            "file": filename,
            "ok": False,
            "sourceProvider": "iconscout",
            "sourceTitle": None,
            "sourceUrl": None,
            "rankScore": None,
            "aiScore": None,
            "finalScore": None,
            "scoringMode": "rule",
            "queryTag": "illustration",
            "error": None,
        }

        time.sleep(args.delay)
        try:
            hits = search_iconscout_illustration(session, api_key, client_id, query=word, per_page=30)
        except requests.RequestException as e:
            rec["error"] = f"iconscout_search: {e}"
            failed.append({**rec})
            report.append(rec)
            processed += 1
            continue

        pool: list[tuple[int, str, str]] = []
        seen: set[str] = set()
        for _, url, title in hits:
            if url in seen:
                continue
            seen.add(url)
            sc = iconscout_title_score(word, title)
            pool.append((sc, url, title))
        pool.sort(key=lambda x: -x[0])

        if args.ai_score and scorer and scorer.ready and pool:
            rec["scoringMode"] = "rule+clip_local"
            ranked = rerank_with_local_ai(session, word, pool, scorer, args.ai_topk, ai_weight)
        else:
            ranked = [(float(sc), url, title, sc, None) for sc, url, title in pool]

        if args.dry_run:
            first = ranked[0] if ranked else None
            if first:
                final_sc, url, title, rule_sc, ai_sc = first
                rec["sourceTitle"] = title
                rec["sourceUrl"] = url
                rec["rankScore"] = rule_sc
                rec["aiScore"] = ai_sc
                rec["finalScore"] = final_sc
                rec["ok"] = True
                n_ok += 1
            else:
                rec["error"] = "no_iconscout_illustration_found"
                failed.append({**rec})
            report.append(rec)
            processed += 1
            continue

        saved = False
        last_err: str | None = None
        for final_sc, url, title, rule_sc, ai_sc in ranked:
            rec["sourceTitle"] = title
            rec["sourceUrl"] = url
            rec["rankScore"] = rule_sc
            rec["aiScore"] = ai_sc
            rec["finalScore"] = final_sc
            try:
                ok, err = to_png_landscape_file(download_image_bytes(session, url), args.out / filename, max_side=args.max_side)
                if ok:
                    rec["ok"] = True
                    n_ok += 1
                    saved = True
                    break
                last_err = err or "save_failed"
                if err == "portrait_after_decode":
                    continue
                break
            except requests.RequestException as e:
                last_err = f"download: {e}"
                continue

        if not saved:
            rec["error"] = last_err or "no_valid_iconscout_candidate"
            failed.append({**rec})
        report.append(rec)
        processed += 1
        if processed % 25 == 0:
            print(f"... {processed} words, ok {n_ok}")

    args.out.mkdir(parents=True, exist_ok=True)
    out_json = args.out / "_vocab_download_report.json"
    out_json.write_text(json.dumps({"items": report, "failed": failed}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Done: {n_ok}/{len(report)} saved PNG. Report: {out_json}")


if __name__ == "__main__":
    run()
