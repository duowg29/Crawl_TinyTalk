"""
Đọc UnitData.xlsx, tìm icon SVG qua API Iconify cho mỗi unit, lưu theo tên unit.

Cần: pip install -r requirements.txt
Chạy: python download_unit_icons.py
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Iterator

import pandas as pd
import requests

ICONIFY_SEARCH = "https://api.iconify.design/search"
ICONIFY_SVG = "https://api.iconify.design/{icon_id}.svg"

SESSION = requests.Session()
SESSION.headers.update(
    {
        "User-Agent": "TinyTalk-UnitIconFetcher/1.0 (educational; +https://iconify.design/)",
        "Accept": "application/json, image/svg+xml, */*",
    }
)

# Ưu tiên bộ icon đơn sắc / MIT-Apache, tránh emoji làm icon chủ đề
PREFERRED_PREFIXES = (
    "mdi:",
    "lucide:",
    "heroicons-outline:",
    "material-symbols:",
    "tabler:",
    "ph:",
    "solar:",
    "iconoir:",
    "carbon:",
)
SKIP_PREFIXES = (
    "twemoji:",
    "noto:",
    "noto-v1:",
    "openmoji:",
    "emojione",
    "fxemoji:",
    "fluent-emoji",
)

# Bộ logo/app — thường khớp từ khóa kém (ví dụ "conversations", "parts")
LOW_PRIORITY_PREFIXES = ("arcticons:",)

INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
STOPWORDS = frozenset(
    {
        "and",
        "the",
        "with",
        "from",
        "that",
        "your",
        "have",
        "been",
        "for",
        "are",
        "was",
        "out",
    }
)

# Iconify Search đôi khi trả về rỗng với từ cụ thể — thêm gợi ý thủ công (key = unitName.lower())
EXTRA_QUERIES_FOR_TITLE: dict[str, tuple[str, ...]] = {
    "feelings": ("mood", "emotion", "heart"),
    "in the countryside": ("rural", "farm", "landscape", "tree"),
    "travelling": ("travel", "luggage", "vacation", "earth"),
    "manner": ("gesture", "handshake", "bow"),
    "prefixes": ("alphabetical", "grammar", "abc", "letter-a"),
    "suffixes": ("grammar", "word", "typography", "tags"),
    "phoning and texting": ("smartphone", "sms", "phone", "message"),
    "opinions, agreeing and disagreeing": ("discussion", "debate", "chat", "forum"),
    "adjectives": ("tags", "alphabetical", "letter-a", "dictionary"),
    "adverbs": ("format-size", "speed", "run-fast", "lyrics"),
    "abbreviations": ("abc", "shortcut", "typography", "minimize"),
    "guessing and explaining meaning": ("puzzle", "dictionary", "think", "question"),
    "belief and opinion": ("pray", "discussion", "church", "think"),
    "pleasant and unpleasant feelings": ("smile", "emotion", "mood", "heart"),
    "praising and criticising": ("award", "clap", "thumb", "medal"),
    "binomials": ("formula", "calculator", "puzzle", "math"),
    "abbreviations and acronyms": ("abc", "typography", "shortcut", "dictionary"),
    "homophones and homographs": ("spelling", "ear", "sound", "text-grammar"),
    "similes": ("compare", "metaphor", "quote", "balance"),
    "proverbs": ("scroll", "book-open", "library", "quote"),
    "attracting tourists": ("landmark", "vacation", "camera", "monument"),
    "beliefs": ("pray", "church", "globe", "think"),
    "difficulties and dilemmas": ("crossroads", "think", "puzzle", "help"),
    "complaining and protesting": ("complain", "megaphone", "comment", "alert"),
    "reminiscences and regrets": ("history", "photo", "memory", "clock"),
}


def is_schema_row(unit_name: str) -> bool:
    t = unit_name.strip()
    return not t or t.startswith("{") or '"displayName"' in t


def safe_stem(name: str) -> str:
    s = INVALID_FILENAME_CHARS.sub(" ", name).strip()
    s = re.sub(r"\s+", " ", s)
    s = s.rstrip(". ") or "unit"
    return s


def search_queries(unit_name: str, max_queries: int = 12) -> list[str]:
    s = unit_name.strip()
    seen: set[str] = set()
    out: list[str] = []

    def add(q: str) -> None:
        q = q.strip()
        if not q or len(q) < 2 or q in seen:
            return
        seen.add(q)
        out.append(q)

    add(s)
    key = s.lower()
    if key in EXTRA_QUERIES_FOR_TITLE:
        for eq in EXTRA_QUERIES_FOR_TITLE[key]:
            add(eq)
    mc = re.match(r"^Conversations?\s*\d+\s*:\s*(.+)$", s, re.I)
    if mc:
        for w in re.findall(r"[A-Za-z]{3,}", mc.group(1)):
            wl = w.lower()
            if wl not in STOPWORDS:
                add(w)
                if wl.endswith("s") and len(wl) >= 5 and not wl.endswith("ss"):
                    add(w[:-1])
    m = re.match(r"^[^:]+:\s*(.+)$", s)
    if m:
        add(m.group(1).strip())
    for part in s.split(","):
        add(part.strip())
    no_paren = re.sub(r"\([^)]*\)", "", s).strip()
    add(no_paren)
    for pat in (
        r"\bof the\s+([A-Za-z]+)\s*$",
        r"\bin the\s+([A-Za-z]+)\s*$",
        r"\band\s+([A-Za-z]+)\s*$",
    ):
        mx = re.search(pat, s, re.I)
        if mx:
            add(mx.group(1))
    words = re.findall(r"[A-Za-z]{3,}", s)
    for w in sorted(set(words), key=len, reverse=True):
        if w.lower() not in STOPWORDS:
            add(w)
        if len(out) >= max_queries:
            break
    return out[:max_queries]


def pick_icon(icons: list[str]) -> str | None:
    if not icons:
        return None

    def rank(icon: str) -> tuple[int, int]:
        for i, pref in enumerate(PREFERRED_PREFIXES):
            if icon.startswith(pref):
                return (0, i)
        if any(icon.startswith(p) for p in SKIP_PREFIXES):
            return (4, 99)
        if any(icon.startswith(p) for p in LOW_PRIORITY_PREFIXES):
            return (3, 0)
        return (1, 0)

    return min(icons, key=rank)


def iconify_search(query: str, limit: int = 48) -> list[str]:
    r = SESSION.get(
        ICONIFY_SEARCH,
        params={"query": query, "limit": str(limit)},
        timeout=30,
    )
    r.raise_for_status()
    data = r.json()
    return list(data.get("icons") or [])


def iconify_search_with_variants(query: str, limit: int = 48) -> list[str]:
    icons = iconify_search(query, limit=limit)
    if icons:
        return icons
    ql = query.lower()
    if len(query) > 3 and ql.endswith("s") and not ql.endswith("ss"):
        return iconify_search(query[:-1], limit=limit)
    if len(query) > 3 and ql.endswith("ies"):
        return iconify_search(query[:-3] + "y", limit=limit)
    return []


def download_svg(icon_id: str) -> str:
    url = ICONIFY_SVG.format(icon_id=icon_id)
    r = SESSION.get(url, timeout=30)
    r.raise_for_status()
    text = r.text
    if "<svg" not in text.lower():
        raise ValueError("Response is not SVG")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description="Tải SVG icon cho từng unit từ UnitData.xlsx")
    parser.add_argument(
        "--excel",
        type=Path,
        default=Path(__file__).resolve().parent / "assets" / "UnitData.xlsx",
        help="Đường dẫn UnitData.xlsx",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "assets" / "unit",
        help="Thư mục lưu file .svg",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.2,
        help="Giãn cách giữa các request (giây)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chỉ in mapping, không tải file",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Giới hạn số dòng (0 = hết); hữu ích khi thử",
    )
    args = parser.parse_args()

    df = pd.read_excel(args.excel)
    if "unitName" not in df.columns:
        raise SystemExit("File Excel thiếu cột unitName")
    if "id" not in df.columns:
        raise SystemExit("File Excel thiếu cột id (cần để phân biệt trùng tên)")

    name_counts = df["unitName"].dropna().astype(str).value_counts()
    args.out.mkdir(parents=True, exist_ok=True)

    report: list[dict] = []
    failed: list[dict] = []

    processed = 0
    for _, row in df.iterrows():
        if args.limit and processed >= args.limit:
            break
        raw_name = row["unitName"]
        if pd.isna(raw_name):
            continue
        unit_name = str(raw_name).strip()
        if is_schema_row(unit_name):
            continue

        rid = row["id"]
        if isinstance(rid, float) and rid == int(rid):
            nid = int(rid)
        else:
            try:
                nid = int(rid)
            except (TypeError, ValueError):
                nid = str(rid).strip() or "unknown"

        stem = safe_stem(unit_name)
        if name_counts.get(unit_name, 0) > 1:
            filename = f"{stem}__{nid}.svg"
        else:
            filename = f"{stem}.svg"

        dest = args.out / filename

        chosen_id: str | None = None
        used_query: str | None = None
        for q in search_queries(unit_name):
            try:
                icons = iconify_search_with_variants(q)
            except requests.RequestException as e:
                failed.append(
                    {"unitName": unit_name, "id": nid, "stage": "search", "error": str(e)}
                )
                chosen_id = None
                break
            chosen_id = pick_icon(icons)
            if chosen_id:
                used_query = q
                break
            time.sleep(args.delay)

        rec = {
            "unitName": unit_name,
            "id": nid,
            "file": filename,
            "iconifyId": chosen_id,
            "searchQuery": used_query,
        }

        if not chosen_id:
            rec["ok"] = False
            if not any(f.get("unitName") == unit_name and f.get("id") == nid for f in failed):
                failed.append(
                    {
                        "unitName": unit_name,
                        "id": nid,
                        "stage": "pick",
                        "error": "Không tìm thấy icon phù hợp",
                    }
                )
            report.append(rec)
            time.sleep(args.delay)
            continue

        if args.dry_run:
            rec["ok"] = True
            report.append(rec)
            time.sleep(args.delay)
            continue

        try:
            svg = download_svg(chosen_id)
            dest.write_text(svg, encoding="utf-8")
            rec["ok"] = True
        except (requests.RequestException, OSError, ValueError) as e:
            rec["ok"] = False
            failed.append(
                {"unitName": unit_name, "id": nid, "stage": "download", "error": str(e)}
            )

        report.append(rec)
        processed += 1
        time.sleep(args.delay)

    summary_path = args.out / "_download_report.json"
    summary_path.write_text(
        json.dumps({"items": report, "failed": failed}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    ok = sum(1 for x in report if x.get("ok"))
    print(f"Xong: {ok}/{len(report)} unit có icon. Báo cáo: {summary_path}")
    if failed:
        print(f"Cảnh báo: {len(failed)} lỗi (xem failed trong JSON).")


if __name__ == "__main__":
    main()
