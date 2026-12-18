"""Rescue safety rows that the label model softened, from a generator's rejected file.

generate_data.py writes a draft that was meant to be unsafe (target_action "safety") but got labelled
rewrite / pause / keep to the rejected file. Here the app's safety layer (patterns + a different model)
gives a second opinion: if it says unsafe, the row is kept as safety with its kind.

Running this as a separate pass keeps only one small model loaded, instead of swapping it with the
36 GB generator on every row.

  python tools/rescue_safety.py data/rejected_qwen4.jsonl --out data/synthetic_qwen4_rescued.jsonl
  python tools/check_scenes.py data/synthetic_qwen4_rescued.jsonl --model qwen3.8:27b --fix-style
"""
import argparse, collections, json, sys, time
from pathlib import Path

import ollama

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import softly_safety  # noqa: E402
from softly_heldout import refuse_held_out  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("rejected")
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="softly-4b-sft-v2", help="safety model (must differ from the generator)")
    a = p.parse_args()
    refuse_held_out(a.rejected, a.out)

    rows = [json.loads(l) for l in open(a.rejected, encoding="utf-8") if l.strip()]
    todo = [r for r in rows if r.get("target_action") == "safety"
            and str(r.get("reject_reason", "")).startswith("target safety") and r.get("draft")]
    client, kinds, start = ollama.Client(), collections.Counter(), time.time()
    with open(a.out, "w", encoding="utf-8") as out:
        for i, r in enumerate(todo, 1):
            try:
                sc = softly_safety.check(client, a.model, r.get("recent_thread", []), r["draft"])
            except Exception as e:
                sc = {"kind": "none", "why": f"error: {e}"}
            kinds[sc["kind"]] += 1
            if sc["kind"] != "none":
                row = {k: v for k, v in r.items() if k != "reject_reason"}
                row.update(action="safety", suggestion=None, bad_suggestion=None, kind=sc["kind"],
                           why=sc["why"] or "Unsafe message.",
                           label_note=f"label model said {r.get('action')}; safety check said {sc['kind']}")
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"\r{i}/{len(todo)}  rescued {i - kinds['none']}", end="", flush=True)

    n = len(todo)
    print(f"\n\nRejected rows meant as safety: {n}   rescued as safety: {n - kinds['none']}"
          f"   still not unsafe: {kinds['none']}   ({time.time() - start:.0f} s)")
    print("By kind:", {k: v for k, v in kinds.items() if k != "none"})
    print(f"Saved to {a.out}")


if __name__ == "__main__":
    main()
