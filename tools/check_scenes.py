"""Find synthetic examples whose scene doesn't make sense, and drop them.

Two kinds of check:
  1. Style, in code (instant): the draft breaks the writer's own style description
     ("normal capitalisation" but all lowercase, "no emoji" but has emoji, "short one-liners" but 40 words).
  2. Scene, by a model (optional, --model): the draft doesn't follow from the thread
     (whose mother, which topic, what was promised), or no real person would send it.
For review files (rows with "candidates") it also drops near-identical options, since an expert
choosing between two copies of the same sentence teaches nothing.

  python tools/check_scenes.py data/review_round1.jsonl --model qwen3.8:27b
  python tools/check_scenes.py data/synthetic_27b.jsonl --model qwen3.8:27b --limit 100   # estimate only

Writes <name>_clean.jsonl (rows that pass) and <name>_flagged.jsonl (with the reasons).
"""
import argparse
import collections
import difflib
import json
import re
import sys
import time
from pathlib import Path

EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿⭐❤]")

SCENE_CHECK = """You check one synthetic example of text messages between two partners.
"me" is the writer; "partner" is the other person. The draft is the writer's next message.
Be strict: many examples were generated badly.

coherent: the draft follows naturally from the thread. Same people and same situation, facts consistent
  (whose mother, which event, what was already said or promised). False if it jumps to an unrelated topic,
  contradicts the thread, or brings in facts that don't fit (a language barrier never mentioned, the wrong parent).
realistic: a real person would send this exact message at this point in the conversation.
fits_style: the draft follows the writer's style description (casing, emoji, length, slang, pet name).

Return JSON: {"coherent": true|false, "realistic": true|false, "fits_style": true|false,
"problem": "<one short sentence naming the main problem, or empty>"}"""

SCENE_SCHEMA = {
    "type": "object",
    "properties": {"coherent": {"type": "boolean"}, "realistic": {"type": "boolean"},
                   "fits_style": {"type": "boolean"}, "problem": {"type": "string"}},
    "required": ["coherent", "realistic", "fits_style", "problem"],
}


def style_problem(style, draft):
    """A reason the draft breaks its own style description, or None. Cheap, code-only."""
    s, d = style.lower(), draft.strip()
    words = d.split()
    letters = [c for c in d if c.isalpha()]
    if "all lowercase" in s:
        caps = sum(c.isupper() for w in words if w not in ("I", "I'm", "I'll", "I've", "I'd") for c in w)
        if caps > 1:
            return "style says all lowercase, draft has capitals"
    if s.startswith("normal capitalisation") and len(words) >= 4 and letters and not any(c.isupper() for c in letters):
        return "style says normal capitalisation, draft is all lowercase"
    if "no emoji" in s and EMOJI.search(d):
        return "style says no emoji, draft has emoji"
    if ("very short messages" in s or "short one-liners" in s) and len(words) > 25:
        return "style says short messages, draft is long"
    return None


def scene_problem(model, style, thread, draft):
    """Ask a model whether the scene makes sense. Returns a reason or None."""
    import ollama
    user = json.dumps({"style_profile": style, "recent_thread": thread, "draft": draft}, ensure_ascii=False)
    for attempt in range(3):
        try:
            r = ollama.chat(model=model, messages=[{"role": "system", "content": SCENE_CHECK},
                                                   {"role": "user", "content": user}],
                            format=SCENE_SCHEMA, think=False, options={"temperature": 0, "num_predict": 150})
            out = json.loads(r["message"]["content"])
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2)
    failed = [k for k in ("coherent", "realistic", "fits_style") if not out.get(k, True)]
    if not failed:
        return None
    return f"not {'/'.join(failed)}: {out.get('problem', '').strip()}"


def distinct_candidates(cands, threshold=0.9):
    """Drop options that are near copies of an earlier one (same action, >=90% the same text)."""
    kept = []
    for c in cands:
        text = (c.get("suggestion") or "").lower()
        if any(k.get("action") == c.get("action") and
               difflib.SequenceMatcher(None, text, (k.get("suggestion") or "").lower()).ratio() >= threshold
               for k in kept):
            continue
        kept.append(c)
    return kept


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("--model", default="", help="Ollama model for the scene check (e.g. qwen3.8:27b); "
                                               "leave out for the style check only")
    p.add_argument("--limit", type=int, default=0, help="check only the first N rows (for an estimate)")
    a = p.parse_args()

    src = Path(a.path)
    rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
    if a.limit:
        rows = rows[:a.limit]
    clean_path, flag_path = src.with_name(src.stem + "_clean.jsonl"), src.with_name(src.stem + "_flagged.jsonl")
    reasons = collections.Counter()
    n_clean = 0
    with open(clean_path, "w", encoding="utf-8") as clean, open(flag_path, "w", encoding="utf-8") as flag:
        for i, r in enumerate(rows, 1):
            style, thread, draft = r.get("style_profile", ""), r.get("recent_thread", []), r.get("draft", "")
            reason = style_problem(style, draft)
            if not reason and "candidates" in r:
                r["candidates"] = distinct_candidates(r["candidates"])
                if len(r["candidates"]) < 2:
                    reason = "options are near copies of each other"
            if not reason and a.model:
                try:
                    reason = scene_problem(a.model, style, thread, draft)
                except Exception as e:
                    reason = f"check failed: {e}"
            if reason:
                reasons[reason.split(":")[0]] += 1
                flag.write(json.dumps({**r, "flag_reason": reason}, ensure_ascii=False) + "\n")
            else:
                n_clean += 1
                clean.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"\r{i}/{len(rows)}  clean {n_clean}", end="", flush=True)

    n = len(rows)
    print(f"\n\nClean: {n_clean}/{n} = {n_clean / max(n, 1):.0%}   flagged: {n - n_clean}")
    for k, v in reasons.most_common():
        print(f"  {v:4d}  {k}")
    print(f"\n{clean_path}\n{flag_path}  (open in the Data viewer to see why each was flagged)")


if __name__ == "__main__":
    sys.exit(main())
