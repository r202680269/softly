"""Split a candidates file into a shared part (every reviewer judges it) and one part per reviewer.

  python tools/split_review_batch.py data/review_round1.jsonl --shared 30 --reviewers sister,friend

Writes data/review_round1_shared.jsonl, data/review_round1_sister.jsonl, data/review_round1_friend.jsonl.
The shared items let review_stats measure how often reviewers agree; the rest are split evenly so no
time is spent judging the same item twice. Rows are shuffled first, with a fixed seed.
"""
import argparse
import json
import random
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("--shared", type=int, default=30)
    p.add_argument("--reviewers", required=True, help="comma-separated names, used in the file names")
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()

    rows = [json.loads(l) for l in open(a.path, encoding="utf-8") if l.strip()]
    random.Random(a.seed).shuffle(rows)
    names = [n.strip() for n in a.reviewers.split(",") if n.strip()]
    shared, rest = rows[:a.shared], rows[a.shared:]
    parts = {"shared": shared, **{n: rest[i::len(names)] for i, n in enumerate(names)}}

    src = Path(a.path)
    for name, part in parts.items():
        out = src.with_name(f"{src.stem}_{name}.jsonl")
        with open(out, "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{out}: {len(part)} items")


if __name__ == "__main__":
    main()
