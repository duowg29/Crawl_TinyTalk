"""
Doc anh PNG cho tung tu trong VocabData.xlsx (nguon: Wikimedia Commons).

Anh phai ngang hoac vuong (width >= height). Bo qua anh doc (portrait).

Uu tien: truy van kieu "tu photograph", cham diem tieu de (sat nghia, tich cuc),
loc bo anh diagram/ngu phap/anh tieu cuc neu co the.

Chay: pip install -r requirements.txt
      python download_vocab_images.py

Thu muc output mac dinh: ../assets/vocab/
"""

from __future__ import annotations

import argparse
import io
import json
import math
import re
import time
from pathlib import Path

import pandas as pd
import requests
from PIL import Image

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
DEFAULT_UA = "TinyTalkVocabImageCrawl/1.0 (educational; Python requests)"

INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')

ALLOWED_MIME_PREFIXES = (
    "image/jpeg",
    "image/png",
    "image/gif",
    "image/webp",
)
SKIP_MIME = frozenset({"image/svg+xml", "image/tiff"})

# Tu thuong trong cum dong tu va gioi tu — khong dung lam token bat buoc trong tieu de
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
        "was",
        "were",
        "with",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "it",
        "by",
        "as",
    }
)

# Bo hoan toan (giong diagram/sense lac)
TITLE_HARD_REJECT = re.compile(
    r"\b(semantic|disequilibrium)\b|"
    r"relative\s+clause|semantic\s+relationships?|"
    r"\bdiagram\b|cross-?section|illustration\s+of\s+the|"
    r"\b(chart|graph)\s+of|versus\b|\bvs\.|comparison\s+of\s+"
    r"equation|calculus|microscope|dissection|autopsy|"
    r"smallpox|child\s+labor|laborer\b|corpse|massacre|genocide|"
    r"execution\(|torture|mutilation",
    re.I,
)

# Diem am (van giu ung vien nhung sap xep xuong)
TITLE_SOFT_DOWN = re.compile(
    r"\b(grammar|syntax|linguistics|phonetic|ipa)\b|"
    r"battle\s+map|military\s+map|"
    r"19\d\d\s+(war|battle)|wwii|wwi\b|dictator|propaganda",
    re.I,
)

# Goi y tich cuc / giao duc thieu nhi (tieu de file)
TITLE_BRIGHT = re.compile(
    r"\b(happy|smiling|smile|play|playing|children|kids|kid\b|school|student|"
    r"family|together|friend|fun|outdoor|park|sunny|classroom|learning)\b",
    re.I,
)

# Bo sung cum tim kiem cho tu de tranh anh so do / grammar
WORD_QUERY_SUFFIX: dict[str, tuple[str, ...]] = {
    "relation": ("family happy", "people group smile"),
    "relative": ("family person", "people happy"),
}

_TOKEN_ALIASES: dict[str, frozenset[str]] = {
    "child": frozenset({"children", "kids", "kid", "infant", "baby", "boy", "girl"}),
    "children": frozenset({"child", "kids", "kid"}),
    "man": frozenset({"men", "male", "father", "husband"}),
    "woman": frozenset({"women", "female", "mother", "wife", "lady"}),
    "person": frozenset({"people", "group"}),
    "parent": frozenset({"parents", "mother", "father", "family"}),
    "parents": frozenset({"parent", "family", "mother", "father"}),
    "baby": frozenset({"infant", "newborn", "mother"}),
    "wife": frozenset({"woman", "couple", "wedding", "bride"}),
    "husband": frozenset({"man", "couple", "wedding", "groom"}),
    "marry": frozenset({"wedding", "couple", "marriage"}),
    "family": frozenset({"parents", "children", "mother", "father"}),
}


def is_schema_row(word: str) -> bool:
    t = word.strip()
    return not t or t.startswith("{") or '"displayName"' in t


def safe_stem(word: str) -> str:
    s = INVALID_FILENAME_CHARS.sub(" ", word).strip()
    s = re.sub(r"\s+", " ", s)
    s = s.rstrip(". ") or "word"
    return s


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


def wikimedia_search_queries(word: str) -> list[str]:
    w = word.strip()
    seen: set[str] = set()
    out: list[str] = []

    def add(q: str) -> None:
        q = q.strip()
        if q and q not in seen:
            seen.add(q)
            out.append(q)

    add(f"{w} photograph")
    add(f"{w} photo")
    if " " in w:
        add(f'"{w}"')
        add(f'"{w}" photograph')
    if w.lower() in WORD_QUERY_SUFFIX:
        for suf in WORD_QUERY_SUFFIX[w.lower()]:
            add(f"{w} {suf}")
    add(w)
    return out


def normalized_file_title(title: str) -> str:
    t = re.sub(r"^file:\s*", "", title.strip(), flags=re.I)
    if "." in t:
        t = re.sub(r"\.(jpe?g|png|gif|webp|tiff?)\s*$", "", t, flags=re.I)
    return re.sub(r"[_\-]+", " ", t).lower()


def title_relevance_score(word: str, title: str, width: int, height: int) -> int | None:
    nt = normalized_file_title(title)
    if TITLE_HARD_REJECT.search(nt):
        return None
    score = 0
    tokens = word_tokens(word)
    if not tokens:
        tokens = [word.lower().strip()]

    matched_any = False
    for tok in tokens:
        if re.search(rf"\b{re.escape(tok)}\b", nt):
            score += 28
            matched_any = True
        else:
            for alt in _TOKEN_ALIASES.get(tok, frozenset()):
                if re.search(rf"\b{re.escape(alt)}\b", nt):
                    score += 20
                    matched_any = True
                    break

    if not matched_any:
        score -= 40

    if TITLE_BRIGHT.search(nt):
        score += 12

    if TITLE_SOFT_DOWN.search(nt):
        score -= 18

    r = width / max(height, 1)
    if 1.0 <= r <= 2.3:
        score += 6
    elif r > 3.5:
        score -= 4

    return score


def commons_search_files(
    session: requests.Session, query: str, limit: int = 30, offset: int | None = None
) -> tuple[list[str], int | None]:
    data = {
        "action": "query",
        "format": "json",
        "list": "search",
        "srsearch": query,
        "srnamespace": "6",
        "srlimit": str(min(limit, 50)),
        "formatversion": "2",
    }
    if offset is not None:
        data["sroffset"] = str(offset)
    r = session.get(COMMONS_API, params=data, timeout=60)
    r.raise_for_status()
    payload = r.json()
    search = payload.get("query", {}).get("search") or []
    titles = [x["title"] for x in search if x.get("title", "").startswith("File:")]
    cont = payload.get("continue", {})
    next_off = cont.get("sroffset")
    try:
        next_off = int(next_off) if next_off is not None else None
    except (TypeError, ValueError):
        next_off = None
    return titles, next_off


def commons_imageinfo_map(
    session: requests.Session, titles: list[str]
) -> dict[str, dict]:
    out: dict[str, dict] = {}
    chunk = 45
    for i in range(0, len(titles), chunk):
        part = titles[i : i + chunk]
        r = session.post(
            COMMONS_API,
            data={
                "action": "query",
                "format": "json",
                "formatversion": "2",
                "titles": "|".join(part),
                "prop": "imageinfo",
                "iiprop": "url|size|mime",
                "iilimit": "1",
            },
            timeout=90,
        )
        r.raise_for_status()
        for page in r.json().get("query", {}).get("pages") or []:
            if page.get("missing"):
                continue
            title = page.get("title")
            ii = page.get("imageinfo") or []
            if not title or not ii:
                continue
            info = ii[0]
            mime = (info.get("mime") or "").lower()
            w, h = info.get("width"), info.get("height")
            url = info.get("url")
            if not url or w is None or h is None:
                continue
            out[title] = {"url": url, "width": int(w), "height": int(h), "mime": mime}
    return out


def mime_ok(mime: str) -> bool:
    if mime in SKIP_MIME:
        return False
    if mime == "image/svg+xml":
        return False
    return any(mime.startswith(p) for p in ALLOWED_MIME_PREFIXES)


def _collect_unique_landscapes(
    session: requests.Session,
    word: str,
    max_search_pages: int,
) -> list[tuple[str, str, int, int]]:
    """(url, title, width, height) doc lap theo url."""
    seen_url: set[str] = set()
    rows: list[tuple[str, str, int, int]] = []

    for q in wikimedia_search_queries(word):
        offset: int | None = None
        pages = 0
        while pages < max_search_pages:
            titles, next_off = commons_search_files(session, q, limit=30, offset=offset)
            pages += 1
            if not titles:
                break
            info_map = commons_imageinfo_map(session, titles)
            for t in titles:
                meta = info_map.get(t)
                if not meta or not mime_ok(meta["mime"]):
                    continue
                if meta["width"] < meta["height"]:
                    continue
                url = meta["url"]
                if url in seen_url:
                    continue
                seen_url.add(url)
                rows.append((url, t, meta["width"], meta["height"]))
            if next_off is None:
                break
            offset = next_off
            time.sleep(0.12)
        time.sleep(0.08)

    return rows


def gather_landscape_pool(
    session: requests.Session,
    word: str,
    max_search_pages: int = 4,
) -> list[tuple[int, str, str]]:
    """(rankScore, url, title) giam dan — bo qua file bi hard-reject."""
    rows = _collect_unique_landscapes(session, word, max_search_pages)
    scored: list[tuple[int, str, str]] = []
    for url, title, w, h in rows:
        sc = title_relevance_score(word, title, w, h)
        if sc is not None:
            scored.append((sc, url, title))
    scored.sort(key=lambda x: -x[0])
    if not scored and rows:
        for url, title, _, _ in rows[:20]:
            scored.append((-1000, url, title))
    return scored


def iter_landscape_candidates(
    session: requests.Session, word: str, max_search_pages: int = 4
):
    pool = gather_landscape_pool(session, word, max_search_pages=max_search_pages)
    for item in pool:
        yield item[1], item[2], item[0]


class LocalClipScorer:
    def __init__(self, model_name: str = "ViT-B-32", pretrained: str = "laion2b_s34b_b79k", device: str = "auto"):
        self._ok = False
        self._err: str | None = None
        self.device = device
        try:
            import torch
            import open_clip
        except ImportError as e:
            self._err = f"missing_dependency: {e}"
            return

        dev = "cpu"
        if device == "auto":
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        elif device in {"cpu", "cuda"}:
            dev = device
        self._torch = torch
        self._open_clip = open_clip
        self._device = dev

        try:
            model, _, preprocess = open_clip.create_model_and_transforms(
                model_name,
                pretrained=pretrained,
                device=dev,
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
            prompts = [
                f"a clear photo of {word}",
                f"an image representing {word}",
                f"{word}",
            ]
            image_input = self._preprocess(im).unsqueeze(0).to(self._device)
            text_input = self._tokenizer(prompts).to(self._device)
            with self._torch.no_grad():
                img_feat = self._model.encode_image(image_input)
                txt_feat = self._model.encode_text(text_input)
                img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
                txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
                sims = (img_feat @ txt_feat.T).squeeze(0)
                best = float(sims.max().item())
            # cosine similarity in [-1,1], convert to score-like range
            return (best + 1.0) * 50.0
        except Exception:
            return None


def rerank_with_local_ai(
    session: requests.Session,
    word: str,
    pool: list[tuple[int, str, str]],
    scorer: LocalClipScorer,
    topk: int,
    ai_weight: float,
) -> list[tuple[float, str, str, int, float | None]]:
    if not pool:
        return []
    if not scorer.ready:
        return [(float(rule_sc), url, title, rule_sc, None) for rule_sc, url, title in pool]

    n = min(max(topk, 1), len(pool))
    rescored: list[tuple[float, str, str, int, float | None]] = []
    for idx, (rule_sc, url, title) in enumerate(pool):
        ai_sc: float | None = None
        if idx < n:
            try:
                raw = download_image_bytes(session, url)
                ai_sc = scorer.score(word, raw)
            except requests.RequestException:
                ai_sc = None
        if ai_sc is None or math.isnan(ai_sc):
            final_sc = float(rule_sc)
        else:
            final_sc = (1.0 - ai_weight) * float(rule_sc) + ai_weight * ai_sc
        rescored.append((final_sc, url, title, rule_sc, ai_sc))

    rescored.sort(key=lambda x: -x[0])
    return rescored


def download_image_bytes(session: requests.Session, url: str) -> bytes:
    r = session.get(url, timeout=120)
    r.raise_for_status()
    return r.content


def to_png_landscape_file(
    raw: bytes, dest: Path, max_side: int = 1600
) -> tuple[bool, str | None]:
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

    if max(w, h) > max_side:
        ratio = max_side / max(w, h)
        im = im.resize(
            (max(1, int(w * ratio)), max(1, int(h * ratio))),
            Image.Resampling.LANCZOS,
        )

    dest.parent.mkdir(parents=True, exist_ok=True)
    im.save(dest, format="PNG", optimize=True)
    return True, None


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Tai anh PNG tu Wikimedia Commons theo tu vung")
    parser.add_argument(
        "--excel",
        type=Path,
        default=root / "assets" / "VocabData.xlsx",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=root / "assets" / "vocab",
        help="Thu muc luu file .png",
    )
    parser.add_argument("--delay", type=float, default=0.35, help="Giua cac request Commons (giay)")
    parser.add_argument("--limit", type=int, default=0, help="Gioi han so tu (0 = het)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-side", type=int, default=1600, help="Canh dai lon nhat (pixel)")
    parser.add_argument(
        "--search-pages",
        type=int,
        default=4,
        help="So trang tim kiem Commons moi truy van",
    )
    parser.add_argument("--ai-score", action="store_true", help="Bat CLIP local de cham lai top-k ung vien")
    parser.add_argument("--ai-topk", type=int, default=5, help="So ung vien dau bang rule score de AI cham")
    parser.add_argument("--ai-weight", type=float, default=0.60, help="Trong so diem AI trong final score (0..1)")
    parser.add_argument("--ai-model", type=str, default="ViT-B-32", help="Ten model open-clip")
    parser.add_argument(
        "--ai-pretrained",
        type=str,
        default="laion2b_s34b_b79k",
        help="Ten pretrained checkpoint open-clip",
    )
    parser.add_argument(
        "--ai-device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Thiet bi local cho CLIP",
    )
    args = parser.parse_args()
    max_side = args.max_side
    ai_weight = max(0.0, min(1.0, args.ai_weight))

    df = pd.read_excel(args.excel)
    if "word" not in df.columns or "id" not in df.columns:
        raise SystemExit("Excel can co cot word va id")

    words = df["word"].dropna().astype(str)
    word_counts = words.value_counts()

    session = requests.Session()
    session.headers.update({"User-Agent": DEFAULT_UA})
    scorer = LocalClipScorer(
        model_name=args.ai_model,
        pretrained=args.ai_pretrained,
        device=args.ai_device,
    ) if args.ai_score else None
    if args.ai_score and scorer and not scorer.ready:
        print(f"[WARN] AI scorer unavailable: {scorer.error}. Fallback to rule-based ranking.")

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
        if word_counts.get(word, 0) > 1:
            filename = f"{stem}__{nid}.png"
        else:
            filename = f"{stem}.png"

        dest = args.out / filename
        rec: dict = {
            "id": nid,
            "word": word,
            "file": filename,
            "ok": False,
            "sourceTitle": None,
            "sourceUrl": None,
            "rankScore": None,
            "aiScore": None,
            "finalScore": None,
            "scoringMode": "rule",
            "error": None,
        }

        time.sleep(args.delay)

        pool = gather_landscape_pool(session, word, max_search_pages=args.search_pages)
        if args.ai_score and scorer is not None and scorer.ready:
            rec["scoringMode"] = "rule+clip_local"
            ranked = rerank_with_local_ai(
                session=session,
                word=word,
                pool=pool,
                scorer=scorer,
                topk=args.ai_topk,
                ai_weight=ai_weight,
            )
        else:
            ranked = [(float(sc), url, title, sc, None) for sc, url, title in pool]
        cand_iter = ((url, title, rule_sc, ai_sc, final_sc) for final_sc, url, title, rule_sc, ai_sc in ranked)
        if args.dry_run:
            first = next(cand_iter, None)
            if first:
                url, title, rule_sc, ai_sc, final_sc = first
                rec["sourceTitle"] = title
                rec["sourceUrl"] = url
                rec["rankScore"] = rule_sc
                rec["aiScore"] = ai_sc
                rec["finalScore"] = final_sc
                rec["ok"] = True
                n_ok += 1
            else:
                rec["error"] = "no_landscape_image_found"
                failed.append({**rec})
            report.append(rec)
            processed += 1
            continue

        saved = False
        last_err: str | None = None
        for url, title, rule_sc, ai_sc, final_sc in cand_iter:
            rec["sourceTitle"] = title
            rec["sourceUrl"] = url
            rec["rankScore"] = rule_sc
            rec["aiScore"] = ai_sc
            rec["finalScore"] = final_sc
            try:
                raw = download_image_bytes(session, url)
                ok, err = to_png_landscape_file(raw, dest, max_side=max_side)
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
            except OSError as e:
                last_err = f"io: {e}"
                break

        if not saved:
            rec["error"] = last_err or "no_landscape_image_found"
            failed.append({**rec})

        report.append(rec)
        processed += 1
        if processed % 25 == 0:
            print(f"... {processed} words, ok {n_ok}")

    out_json = args.out / "_vocab_download_report.json"
    args.out.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps({"items": report, "failed": failed}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Done: {n_ok}/{len(report)} saved PNG. Report: {out_json}")


if __name__ == "__main__":
    from download_vocab_images_iconscout import run

    run()
