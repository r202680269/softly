"""Read-only viewer that shows JSONL training/eval rows as chat conversations."""
import json
from pathlib import Path

from django.conf import settings
from django.core.paginator import Paginator
from django.shortcuts import render

ACTIONS = ["keep", "rewrite", "pause", "safety"]
_cache = {}  # path -> (mtime, rows)


def _data_files():
    """Files in data/ plus one level of subfolders (e.g. results/), skipping archive folders."""
    folder = Path(settings.SOFTLY_DATA_DIR)
    names = [p.name for p in folder.glob("*.jsonl")]
    for sub in sorted(folder.iterdir()) if folder.exists() else []:
        if sub.is_dir() and not sub.name.startswith(("archive", ".")):
            names += [f"{sub.name}/{p.name}" for p in sub.glob("*.jsonl")]
    return sorted(names)


def _load(name):
    path = Path(settings.SOFTLY_DATA_DIR) / name
    mtime = path.stat().st_mtime
    if name in _cache and _cache[name][0] == mtime:
        return _cache[name][1]
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # a half-written last line while the generator is running
            if "draft" not in row:
                continue
            row.setdefault("id", f"row{len(rows) + 1}")
            row["thread"] = [_split(m) for m in row.get("recent_thread") or []]
            rows.append(row)
    _cache[name] = (mtime, rows)
    return rows


def _split(message):
    """'partner: hi' -> ('partner', 'hi'); anything else counts as the writer's side."""
    who, sep, text = message.partition(":")
    if sep and who.strip().lower() == "partner":
        return {"side": "them", "text": text.strip()}
    if sep and who.strip().lower() == "me":
        return {"side": "me", "text": text.strip()}
    if sep and len(who) < 20:  # a named partner, e.g. 'Daniel: ...'
        return {"side": "them", "text": text.strip(), "name": who.strip()}
    return {"side": "me", "text": message}


def index(request):
    files = _data_files()
    name = request.GET.get("file") or (files[0] if files else None)
    if name not in files:
        name = files[0] if files else None
    rows = _load(name) if name else []

    action = request.GET.get("action", "")
    q = request.GET.get("q", "").strip().lower()
    shown = [r for r in rows
             if (not action or r.get("action") == action)
             and (not q or q in r["draft"].lower() or q in (r.get("topic") or "").lower())]

    counts = {a: sum(1 for r in rows if r.get("action") == a) for a in ACTIONS}
    page = Paginator(shown, 40).get_page(request.GET.get("page"))

    selected_id = request.GET.get("row")
    selected = next((r for r in shown if r["id"] == selected_id), None) or (page[0] if page else None)

    return render(request, "viewer/index.html", {
        "files": files, "file": name, "rows_total": len(rows), "counts": counts,
        "actions": ACTIONS, "action": action, "q": request.GET.get("q", ""),
        "page": page, "selected": selected,
    })
