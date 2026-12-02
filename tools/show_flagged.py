"""Print flagged examples so you can judge whether the checker is right.

  python tools/show_flagged.py data/review_round1_flagged.jsonl --reason realistic --n 8
"""
import argparse
import json

p = argparse.ArgumentParser()
p.add_argument("path")
p.add_argument("--reason", default="", help="only rows whose reason contains this word")
p.add_argument("--n", type=int, default=8)
a = p.parse_args()
shown = 0
for line in open(a.path, encoding="utf-8"):
    r = json.loads(line)
    if a.reason not in r.get("flag_reason", ""):
        continue
    shown += 1
    print(f"#{shown}  [{r.get('id', '')}]  {r['flag_reason']}")
    print(f"   style: {r.get('style_profile', '')}")
    for m in r.get("recent_thread", []):
        print(f"   {m}")
    print(f"   DRAFT: {r.get('draft', '')}\n")
    if shown >= a.n:
        break
