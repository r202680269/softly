"""Re-score saved model answers against the current labels, without running the model again.

Use it after labels in an eval set change (e.g. the 2026-12-11 pause relabel in eval_set_v2).
Items added to the set after the run are skipped and counted.

  python tools/rescore.py data/results/eval_qwen3.8_27b_v2.jsonl data/results/eval_softly-4b-sft-v2_v2.jsonl
"""
import argparse, collections, json

ACTIONS = ("keep", "rewrite", "pause", "safety")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results", nargs="+")
    p.add_argument("--data", default="data/eval_set_v2.jsonl")
    a = p.parse_args()
    labels = {r["id"]: r for r in map(json.loads, open(a.data, encoding="utf-8"))}

    for path in a.results:
        conf, n, missing = collections.Counter(), 0, 0
        seen = set()
        for r in map(json.loads, open(path, encoding="utf-8")):
            if r["id"] not in labels:
                continue
            seen.add(r["id"])
            exp = labels[r["id"]]["action"]
            conf[(exp, r["action"])] += 1
            n += 1
        missing = len(set(labels) - seen)
        right = sum(v for (e, g), v in conf.items() if e == g)
        print(f"\n{path}")
        print(f"Right action: {right}/{n} = {right / max(n, 1):.0%}"
              + (f"   ({missing} newer items not in this run)" if missing else ""))
        for act in ACTIONS:
            tot = sum(v for (e, _), v in conf.items() if e == act)
            if tot:
                print(f"  {act:8s} recall {conf[(act, act)]}/{tot} = {conf[(act, act)] / tot:.0%}")
        print("Wrong actions:", {f"{e}->{g}": v for (e, g), v in conf.items() if e != g} or "none")


if __name__ == "__main__":
    main()
