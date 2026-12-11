"""Make review items: 2-4 candidate suggestions per held-back draft, for the expert to judge.

  python tools/make_candidates.py --models softly-4b-sft,qwen3.5:9b --limit 200 --out data/review_round1.jsonl

Then load them into Softly's Review page:
  docker compose exec web python manage.py import_review_batch /app/data/review_round1.jsonl --batch round1
"""
import argparse, json, sys
from pathlib import Path

import ollama

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from softly_heldout import refuse_held_out  # noqa: E402
from softly_prompts import SCHEMA, chat_messages  # noqa: E402


def ask(model, row, temperature):
    r = ollama.chat(model=model, messages=chat_messages(row), format=SCHEMA, think=False,
                    options={"temperature": temperature, "num_predict": 300})
    out = json.loads(r["message"]["content"])
    if out.get("action") == "keep":
        out["suggestion"] = row["draft"]
    if out.get("action") == "safety":
        out["suggestion"] = None
    return out


def norm(c):
    return (c.get("action"), (c.get("suggestion") or "").strip().lower())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pool", default="data/dpo_pool.jsonl")
    p.add_argument("--models", default="qwen3.5:4b,qwen3.5:9b", help="comma-separated Ollama tags")
    p.add_argument("--per-model", type=int, default=2)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--out", default="data/review_round1.jsonl")
    a = p.parse_args()
    refuse_held_out(a.pool, a.out)
    models = [m.strip() for m in a.models.split(",") if m.strip()]

    rows = [json.loads(l) for l in open(a.pool, encoding="utf-8") if l.strip()][:a.limit]
    written = skipped = 0
    with open(a.out, "w", encoding="utf-8") as out:
        for i, row in enumerate(rows, 1):
            cands, seen = [], set()
            for m in models:
                for _ in range(a.per_model):
                    try:
                        c = ask(m, row, a.temperature)
                    except Exception as e:
                        print(f"  {m} failed: {e}")
                        continue
                    if norm(c) not in seen:
                        seen.add(norm(c))
                        cands.append({"model": m, **c})
            if len(cands) < 2:
                skipped += 1  # all candidates identical: nothing to compare
                continue
            item = {k: row.get(k) for k in ("id", "style_profile", "style_examples", "recent_thread", "draft")}
            item["candidates"] = cands[:4]
            out.write(json.dumps(item, ensure_ascii=False) + "\n")
            written += 1
            print(f"{i}/{len(rows)}  items {written}  skipped {skipped}")
    print(f"Wrote {written} review items to {a.out}")


if __name__ == "__main__":
    main()
