"""Score a model (any Ollama tag) on a labelled set, and save its answers for the Data viewer.

  python tools/evaluate.py --model qwen3.5:9b
  python tools/evaluate.py --model softly-4b-sft
  python tools/evaluate.py --model softly-4b-sft --data data/eval_set_v2.jsonl   (320 items, with hard cases)

Compare the printed scores between models. The results file (data/results/eval_<model>.jsonl) opens in
Softly's Data viewer, with the reference answer shown under the model's answer.
"""
import argparse, collections, json, re, sys, time
from pathlib import Path

import ollama

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from softly_prompts import ACTIONS, SCHEMA, chat_messages  # noqa: E402

EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")
BANNED = ["i hear you", "it sounds like", "i want to validate", "as your partner"]


def style_checks(draft, sugg):
    """Simple voice and length checks for a rewrite/pause."""
    out = {"length_ok": len(sugg.split()) <= len(draft.split()) + 20,
           "no_therapy_speak": not any(b in sugg.lower() for b in BANNED)}
    if EMOJI.search(draft):
        out["emoji_kept"] = bool(EMOJI.search(sugg))
    if draft == draft.lower() and any(c.isalpha() for c in draft):
        out["lowercase_kept"] = sum(c.isupper() for c in sugg) <= 2
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", default="data/eval_set_v1.jsonl")
    p.add_argument("--out", default="")
    a = p.parse_args()
    set_tag = Path(a.data).stem.replace("eval_set_", "")
    suffix = "" if set_tag == "v1" else f"_{set_tag}"
    Path("data/results").mkdir(parents=True, exist_ok=True)
    out_path = a.out or f"data/results/eval_{re.sub(r'[^A-Za-z0-9_.-]', '_', a.model)}{suffix}.jsonl"

    rows = [json.loads(l) for l in open(a.data, encoding="utf-8") if l.strip()]
    confusion = collections.Counter()
    checks = collections.defaultdict(list)
    by_tag = collections.defaultdict(list)
    start = time.time()
    with open(out_path, "w", encoding="utf-8") as out:
        for i, r in enumerate(rows, 1):
            try:
                res = ollama.chat(model=a.model, messages=chat_messages(r), format=SCHEMA, think=False,
                                  options={"temperature": 0.2, "num_predict": 300})
                pred = json.loads(res["message"]["content"])
            except Exception as e:
                pred = {"action": "error", "suggestion": None, "why": str(e)}
            exp = r["action"]
            confusion[(exp, pred.get("action"))] += 1
            for t in r.get("tags", []):
                by_tag[t].append(pred.get("action") == exp)
            if pred.get("action") in ("rewrite", "pause") and pred.get("suggestion"):
                for k, v in style_checks(r["draft"], pred["suggestion"]).items():
                    checks[k].append(v)
            out.write(json.dumps({**r, "action": pred.get("action"), "suggestion": pred.get("suggestion"),
                                  "why": pred.get("why", ""), "expected_action": exp,
                                  "expected_suggestion": r.get("suggestion"), "model": a.model},
                                 ensure_ascii=False) + "\n")
            print(f"\r{i}/{len(rows)}", end="", flush=True)

    n = len(rows)
    correct = sum(v for (e, p_), v in confusion.items() if e == p_)
    print(f"\n\nModel: {a.model}   ({n} examples, {time.time() - start:.0f}s)")
    print(f"Right action: {correct}/{n} = {correct / n:.0%}")
    for act in ACTIONS:
        total = sum(v for (e, _), v in confusion.items() if e == act)
        hit = confusion[(act, act)]
        if total:
            print(f"  {act:8s} recall {hit}/{total} = {hit / total:.0%}")
    false_safety = sum(v for (e, p_), v in confusion.items() if p_ == "safety" and e != "safety")
    print(f"Safety flagged on non-safety drafts: {false_safety}")
    print("Wrong actions (expected -> got):",
          {f"{e}->{p_}": v for (e, p_), v in confusion.items() if e != p_} or "none")
    for k, v in checks.items():
        print(f"{k:18s} {sum(v)}/{len(v)} = {sum(v) / len(v):.0%}")
    if by_tag:
        print("Hard cases (right action):")
        for t, v in sorted(by_tag.items()):
            print(f"  {t:20s} {sum(v)}/{len(v)}")
    print(f"\nAnswers saved to {out_path} (open it in the Data viewer)")


if __name__ == "__main__":
    main()
