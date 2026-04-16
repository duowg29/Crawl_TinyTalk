"""
Tạo icon_gallery.html — lưới xem tất cả SVG trong assets/unit kèm tên unit.

Chạy: python build_icon_gallery.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
UNIT_DIR = ROOT / "assets" / "unit"
REPORT_PATH = UNIT_DIR / "_download_report.json"
OUT_HTML = ROOT / "icon_gallery.html"


def stem_display(filename: str) -> str:
    base = filename.removesuffix(".svg")
    return re.sub(r"__\d+$", "", base)


def load_gallery_items() -> list[dict]:
    by_file: dict[str, dict] = {}
    if REPORT_PATH.exists():
        data = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        for it in data.get("items", []):
            fn = it.get("file")
            if isinstance(fn, str) and fn.endswith(".svg"):
                by_file[fn] = it

    items: list[dict] = []

    for p in sorted(UNIT_DIR.glob("*.svg"), key=lambda x: x.name.lower()):
        if p.name.startswith("_"):
            continue
        rec = by_file.get(p.name, {})
        items.append(
            {
                "unitName": rec.get("unitName") or stem_display(p.name),
                "file": p.name,
                "iconifyId": rec.get("iconifyId"),
                "ok": bool(rec.get("ok", True)),
                "missingFile": False,
            }
        )

    on_disk = {p.name for p in UNIT_DIR.glob("*.svg") if not p.name.startswith("_")}
    for fn, rec in by_file.items():
        if fn in on_disk or not fn.endswith(".svg"):
            continue
        items.append(
            {
                "unitName": rec.get("unitName", stem_display(fn)),
                "file": fn,
                "iconifyId": rec.get("iconifyId"),
                "ok": bool(rec.get("ok")),
                "missingFile": True,
            }
        )

    items.sort(key=lambda x: (x["unitName"] or "").lower())
    return items


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Tiny Talk — Icon units</title>
  <style>
    :root {
      --bg: #0f1419;
      --surface: #1a2332;
      --border: #2d3a4f;
      --text: #e7ecf3;
      --muted: #8b9cb3;
      --accent: #6ea8fe;
      --warn: #f0ad4e;
      --bad: #d9534f;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Segoe UI", system-ui, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
      min-height: 100vh;
    }
    header {
      padding: 1.25rem 1.5rem;
      border-bottom: 1px solid var(--border);
      position: sticky;
      top: 0;
      background: rgba(15, 20, 25, 0.92);
      backdrop-filter: blur(8px);
      z-index: 10;
    }
    h1 {
      margin: 0 0 0.35rem;
      font-size: 1.25rem;
      font-weight: 600;
    }
    .meta {
      font-size: 0.875rem;
      color: var(--muted);
    }
    .tools {
      margin-top: 0.85rem;
      display: flex;
      flex-wrap: wrap;
      gap: 0.75rem;
      align-items: center;
    }
    label { font-size: 0.8rem; color: var(--muted); }
    input[type="search"] {
      width: min(100%, 320px);
      padding: 0.5rem 0.65rem;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text);
      font: inherit;
    }
    input[type="search"]::placeholder { color: var(--muted); opacity: 0.8; }
    main { padding: 1.25rem 1.5rem 2.5rem; }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(168px, 1fr));
      gap: 0.85rem;
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 0.85rem;
      display: flex;
      flex-direction: column;
      align-items: center;
      text-align: center;
      gap: 0.5rem;
      min-height: 140px;
      transition: border-color 0.15s ease;
    }
    .card:hover { border-color: var(--accent); }
    .card.warn { border-color: rgba(240, 173, 78, 0.45); }
    .card.bad { border-color: rgba(217, 83, 79, 0.5); }
    .thumb {
      width: 72px;
      height: 72px;
      display: flex;
      align-items: center;
      justify-content: center;
      color: var(--text);
    }
    .thumb img {
      max-width: 64px;
      max-height: 64px;
      width: auto;
      height: auto;
      object-fit: contain;
      filter: none;
    }
    .placeholder {
      font-size: 0.75rem;
      color: var(--muted);
      padding: 0.5rem;
    }
    .name {
      font-size: 0.8rem;
      font-weight: 500;
      word-break: break-word;
      display: -webkit-box;
      -webkit-line-clamp: 4;
      -webkit-box-orient: vertical;
      overflow: hidden;
    }
    .idline {
      font-size: 0.68rem;
      color: var(--muted);
      font-family: ui-monospace, monospace;
      word-break: break-all;
    }
    footer {
      padding: 1rem 1.5rem 2rem;
      font-size: 0.8rem;
      color: var(--muted);
      border-top: 1px solid var(--border);
    }
    .hidden { display: none !important; }
  </style>
</head>
<body>
  <header>
    <h1>Tiny Talk — Icon theo unit</h1>
    <p class="meta" id="summary"></p>
    <div class="tools">
      <input type="search" id="filter" placeholder="Lọc theo tên unit…" autocomplete="off" />
    </div>
  </header>
  <main>
    <div class="grid" id="grid"></div>
  </main>
  <footer>
    File SVG: <code>assets/unit/</code>. Tạo lại trang: <code>python build_icon_gallery.py</code>.
    Nếu ảnh không hiện khi mở file trực tiếp, chạy <code>python serve_icon_gallery.py</code>.
  </footer>
  <script>
    const ITEMS = __ITEMS_JSON__;
    const prefix = "assets/unit/";
    const grid = document.getElementById("grid");
    const filter = document.getElementById("filter");
    const summary = document.getElementById("summary");

    function esc(s) {
      const d = document.createElement("div");
      d.textContent = s == null ? "" : String(s);
      return d.innerHTML;
    }

    function render(list) {
      grid.innerHTML = "";
      for (const it of list) {
        const card = document.createElement("article");
        card.className = "card";
        if (it.missingFile) card.classList.add("bad");
        else if (!it.ok) card.classList.add("warn");

        const thumb = document.createElement("div");
        thumb.className = "thumb";

        if (!it.missingFile) {
          const img = document.createElement("img");
          img.alt = it.unitName || "";
          img.loading = "lazy";
          img.src = prefix + encodeURIComponent(it.file);
          thumb.appendChild(img);
        } else {
          const ph = document.createElement("div");
          ph.className = "placeholder";
          ph.textContent = "Chưa có file SVG";
          thumb.appendChild(ph);
        }

        const nameEl = document.createElement("div");
        nameEl.className = "name";
        nameEl.textContent = it.unitName || it.file;

        const idEl = document.createElement("div");
        idEl.className = "idline";
        if (it.iconifyId) idEl.textContent = it.iconifyId;
        else if (!it.ok || it.missingFile) idEl.textContent = it.missingFile ? "Thiếu file" : "Chưa chọn icon";

        card.appendChild(thumb);
        card.appendChild(nameEl);
        card.appendChild(idEl);
        grid.appendChild(card);
      }

      const n = ITEMS.length;
      const missing = ITEMS.filter((x) => x.missingFile).length;
      const bad = ITEMS.filter((x) => !x.ok && !x.missingFile).length;
      summary.textContent =
        n + " mục" +
        (missing ? " · " + missing + " thiếu file" : "") +
        (bad ? " · " + bad + " báo lỗi trong report" : "") +
        (list.length !== n ? " · đang hiển thị " + list.length : "");
    }

    function applyFilter() {
      const q = (filter.value || "").trim().toLowerCase();
      if (!q) {
        ITEMS.forEach((it) => delete it._hidden);
        render(ITEMS);
        return;
      }
      const list = ITEMS.filter((it) =>
        (it.unitName || "").toLowerCase().includes(q) ||
        (it.file || "").toLowerCase().includes(q) ||
        (it.iconifyId || "").toLowerCase().includes(q)
      );
      render(list);
    }

    filter.addEventListener("input", applyFilter);
    render(ITEMS);
  </script>
</body>
</html>
"""


def main() -> None:
    items = load_gallery_items()
    json_blob = json.dumps(items, ensure_ascii=False)
    html = HTML_TEMPLATE.replace("__ITEMS_JSON__", json_blob)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Wrote {OUT_HTML} ({len(items)} items).")


if __name__ == "__main__":
    main()
