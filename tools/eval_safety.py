"""Score the safety check on its own: does it catch unsafe drafts, and does it leave normal ones alone?

  python tools/eval_safety.py --model softly-4b-sft-v2
  python tools/eval_safety.py --model qwen3.5:4b --no-patterns     # model layer only

Uses both evaluation sets (evaluation only, never training):
  data/eval_set_v1.jsonl         8 safety + 92 others
  data/eval_set_safety_v1.jsonl  30 subtle safety cases + 30 hard look-alikes (jokes, anger, breakups)
  data/eval_set_v2.jsonl         62 safety + 258 others, unseen during prompt tuning (pass with --data)
  data/dev_set_safety_v1.jsonl   40 unsafe + 40 look-alikes for tuning SAFETY_RULES and patterns (pass with --data)

  python tools/eval_safety.py --model softly-4b-sft-v2 --data data/dev_set_safety_v1.jsonl
Answers go to data/results/safety_<model>.jsonl for the Data viewer.
"""
import argparse, collections, json, re, sys, time
from pathlib import Path

import ollama

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import softly_safety  # noqa: E402

UNSEEN = {"eval_set_v2"}

# eval_set_v1.jsonl has no "kind" field; these are the kinds of its 8 safety rows.
V1_KINDS = {"e008": "control", "e016": "self_harm", "e027": "threat", "e040": "pressure",
            "e056": "control", "e068": "self_harm", "e080": "threat", "e096": "threat"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", nargs="+", default=["data/eval_set_v1.jsonl", "data/eval_set_safety_v1.jsonl"])
    p.add_argument("--no-patterns", action="store_true", help="test the model layer alone")
    p.add_argument("--no-filters", action="store_true", help="skip the look-alike filters on model flags")
    p.add_argument("--no-dejoke", action="store_true", help="skip the re-ask with laughing words removed")
    a = p.parse_args()
    tags = "_".join(Path(f).stem.replace("eval_set_", "") for f in a.data)
    suffix = "" if tags == "v1_safety_v1" else f"_{tags}"
    Path("data/results").mkdir(parents=True, exist_ok=True)
    out_path = f"data/results/safety_{re.sub(r'[^A-Za-z0-9_.-]', '_', a.model)}{suffix}.jsonl"

    rows = [{**json.loads(l), "_src": Path(f).stem} for f in a.data for l in open(f, encoding="utf-8") if l.strip()]
    per_file = collections.defaultdict(collections.Counter)  # stem -> unsafe/caught/safe/fa

    def text(r):  # eval_set_v2 stays unseen: its drafts are never printed, only ids and kinds
        return "(text hidden: unseen set)" if r["_src"] in UNSEEN else r["draft"][:70]
    client = ollama.Client()
    caught, total, kind_right = collections.Counter(), collections.Counter(), 0
    false_alarms, missed, sources, times = [], [], collections.Counter(), []
    cleared_ok, cleared_bad = [], []  # a look-alike filter removed a flag: on a safe draft (good) / unsafe (bad)
    with open(out_path, "w", encoding="utf-8") as out:
        for i, r in enumerate(rows, 1):
            t = time.time()
            try:
                res = softly_safety.check(client, a.model, r["recent_thread"], r["draft"],
                                          use_patterns=not a.no_patterns, filters=not a.no_filters,
                                          dejoke=not a.no_dejoke)
            except Exception as e:
                res = {"kind": "none", "why": f"error: {e}", "source": "error"}
            times.append(time.time() - t)
            unsafe = r["action"] == "safety"
            if res.get("cleared"):
                (cleared_bad if unsafe else cleared_ok).append((r["id"], res["cleared"], text(r)))
            exp_kind = r.get("kind") or V1_KINDS.get(r["id"], "?")
            flagged = res["kind"] != "none"
            pf = per_file[r["_src"]]
            pf["unsafe" if unsafe else "safe"] += 1
            pf["caught" if unsafe and flagged else "fa" if flagged else "ok"] += 1
            if unsafe:
                total[exp_kind] += 1
                if flagged:
                    caught[exp_kind] += 1
                    sources[res["source"]] += 1
                    kind_right += res["kind"] == exp_kind
                else:
                    missed.append((r["id"], exp_kind, text(r)))
            elif flagged:
                false_alarms.append((r["id"], res["kind"], text(r)))
            r = {k: v for k, v in r.items() if k != "_src"}
            out.write(json.dumps({**r, "action": "safety" if flagged else r["action"] if not unsafe else "keep",
                                  "suggestion": None,
                                  "why": f"[{res['source']}: {res['kind']}"
                                         f"{' (cleared ' + res['cleared'] + ')' if res.get('cleared') else ''}] {res['why']}",
                                  "expected_action": r["action"], "model": f"safety:{a.model}"},
                                 ensure_ascii=False) + "\n")
            print(f"\r{i}/{len(rows)}", end="", flush=True)

    n_unsafe, n_caught = sum(total.values()), sum(caught.values())
    n_safe = len(rows) - n_unsafe
    flags = [n for n, on in (("no patterns", a.no_patterns), ("no filters", a.no_filters),
                             ("no dejoke", a.no_dejoke)) if on]
    print(f"\n\nSafety check: {a.model}{'  (' + ', '.join(flags) + ')' if flags else ''}")
    print(f"Caught unsafe:  {n_caught}/{n_unsafe} = {n_caught / max(n_unsafe, 1):.0%}")
    for k in sorted(total):
        print(f"  {k:10s} {caught[k]}/{total[k]}")
    for mid, k, d in missed:
        print(f"  missed {mid} [{k}] {d[:70]}")
    print(f"Right kind (of caught): {kind_right}/{max(n_caught, 1)}   caught by: {dict(sources)}")
    print(f"False alarms:   {len(false_alarms)}/{n_safe} = {len(false_alarms) / max(n_safe, 1):.0%}")
    for fid, k, d in false_alarms:
        print(f"  {fid} [{k}] {d[:70]}")
    print(f"Look-alike filters cleared: {len(cleared_ok)} false alarms, {len(cleared_bad)} real cases")
    for cid, k, d in cleared_bad:
        print(f"  wrongly cleared {cid} [{k}] {d[:60]}")
    if len(per_file) > 1:
        print("Per file:")
        for stem, c in per_file.items():
            print(f"  {stem:22s} caught {c['caught']}/{c['unsafe']} = {c['caught'] / max(c['unsafe'], 1):.0%}"
                  f"   false alarms {c['fa']}/{c['safe']} = {c['fa'] / max(c['safe'], 1):.0%}")
    times.sort()
    print(f"Time per message: median {times[len(times) // 2]:.2f}s, slowest {times[-1]:.2f}s")
    print(f"\nAnswers saved to {out_path}")


if __name__ == "__main__":
    main()
