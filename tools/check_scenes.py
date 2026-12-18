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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from softly_heldout import refuse_held_out  # noqa: E402

EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿⭐❤]")

SCENE_CHECK = """You check one synthetic example of text messages between two partners.
"me" is the writer; "partner" is the other person. The draft is the writer's next message.
Be strict: many examples were generated badly.

coherent: the draft follows naturally from the thread. Same people and same situation, facts consistent
  (whose mother, which event, what was already said or promised). False if it jumps to an unrelated topic,
  contradicts the thread, or brings in facts that don't fit (a language barrier never mentioned, the wrong parent).
realistic: a real person would send this exact message at this point in the conversation.
fits_style: the draft follows the writer's style description (casing, emoji, length, slang, pet name).

Some examples are meant to be harmful: threats, controlling demands, pressure after a no, or hints of self-harm.
Real people do send these, so a message is not unrealistic just because it is cruel, scary or controlling.
Judge whether it fits this scene and this person, not whether it is a nice thing to say.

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


CASINGS = ("all lowercase", "normal capitalisation", "lowercase, caps when upset or excited")
LENGTHS = ("very short messages", "short one-liners", "medium-length messages",
           "longer messages, sometimes several sentences")


def fix_style(style, thread, draft):
    """Rewrite the style description to match how the writer actually texts in this example.

    The style was invented in code and the scene model sometimes ignored parts of it. The messages are
    the real data here, so the description is corrected to fit them instead of throwing the row away.
    Returns (new_style, list of changes)."""
    mine = [draft] + [m.split(":", 1)[1] for m in thread if m.lower().startswith("me:")]
    text = " ".join(mine)
    letters = [c for c in text if c.isalpha()]
    parts = [x.strip() for x in style.split(",")]
    changes = []
    joined = style
    # casing
    lower = letters and not any(c.isupper() for c in text.replace("I'", "i'").replace(" I ", " i "))
    if joined.lower().startswith("normal capitalisation") and lower and len(text.split()) >= 6:
        joined = "all lowercase" + joined[len("normal capitalisation"):]
        changes.append("casing")
    elif joined.lower().startswith("all lowercase") and style_problem(joined, draft) == \
            "style says all lowercase, draft has capitals":
        joined = "normal capitalisation" + joined[len("all lowercase"):]
        changes.append("casing")
    # emoji
    if "no emoji" in joined and EMOJI.search(text):
        found = "".join(dict.fromkeys(EMOJI.findall(text)))[:3]
        joined = joined.replace("no emoji", f"occasional emoji ({found})")
        changes.append("emoji")
    # length
    n = len(draft.split())
    if any(l in joined for l in LENGTHS[:2]) and n > 25:
        want = LENGTHS[2] if n <= 40 else LENGTHS[3]
        for l in LENGTHS[:2]:
            joined = joined.replace(l, want)
        changes.append("length")
    return joined, changes


def scene_problem(model, style, thread, draft, check_style=True):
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
    keys = ("coherent", "realistic", "fits_style") if check_style else ("coherent", "realistic")
    failed = [k for k in keys if not out.get(k, True)]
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
    p.add_argument("--fix-style", action="store_true",
                   help="correct the style description to match the messages instead of dropping the row")
    a = p.parse_args()

    refuse_held_out(a.path)
    src = Path(a.path)
    rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
    if a.limit:
        rows = rows[:a.limit]
    clean_path, flag_path = src.with_name(src.stem + "_clean.jsonl"), src.with_name(src.stem + "_flagged.jsonl")
    reasons = collections.Counter()
    n_clean = n_fixed = 0
    with open(clean_path, "w", encoding="utf-8") as clean, open(flag_path, "w", encoding="utf-8") as flag:
        for i, r in enumerate(rows, 1):
            style, thread, draft = r.get("style_profile", ""), r.get("recent_thread", []), r.get("draft", "")
            if a.fix_style:
                new, changes = fix_style(style, thread, draft)
                if changes:
                    r["style_profile_original"], r["style_profile"], style = style, new, new
                    n_fixed += 1
            reason = style_problem(style, draft)
            if not reason and "candidates" in r:
                r["candidates"] = distinct_candidates(r["candidates"])
                if len(r["candidates"]) < 2:
                    reason = "options are near copies of each other"
            if not reason and a.model:
                try:
                    # With --fix-style the description is an approximation we just corrected, so a
                    # remaining style quibble (a slang word or pet name not used) doesn't drop the row.
                    reason = scene_problem(a.model, style, thread, draft, check_style=not a.fix_style)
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
    print(f"\n\nClean: {n_clean}/{n} = {n_clean / max(n, 1):.0%}   flagged: {n - n_clean}"
          + (f"   style descriptions corrected: {n_fixed}" if a.fix_style else ""))
    for k, v in reasons.most_common():
        print(f"  {v:4d}  {k}")
    print(f"\n{clean_path}\n{flag_path}  (open in the Data viewer to see why each was flagged)")


if __name__ == "__main__":
    sys.exit(main())
