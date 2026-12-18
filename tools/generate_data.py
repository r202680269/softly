"""
Synthetic couple-communication data generator, v2 (local Ollama models only).

  python tools/generate_data.py --couples 750 --out data/synthetic.jsonl
  python tools/generate_data.py --couples 750 --judge-model qwen3.5:9b      # + quality check (slower, cleaner)

Rows match the format used everywhere else (softly_prompts.py):
  id, couple_id, topic, level, style_profile, recent_thread, draft,
  action, suggestion, why, bad_suggestion, target_action

Changes from v1:
- Style profiles are built in code from sampled traits, so they're always real descriptions.
- The label call uses the exact training prompt (softly_prompts.RULES + user_message).
- A label that disagrees with the target action is usually KEPT (the target only steers the draft);
  only risky disagreements go to rejected.jsonl for a human look.
- Dropped emoji is no longer a rejection (removing 🙄 is often right).
- Optional --judge-model scores each example and rejects weak ones.
- A draft that breaks the couple's style (too long, wrong casing) is re-asked up to --style-retries times
  with the problem named, instead of being rejected straight away.

Safe to stop and restart: it skips couples already written (same --seed).
Never put eval_set*.jsonl, dev_set*.jsonl (or any Claude-written data) into the prompts or the output.
"""
import argparse, json, os, random, re, sys, time
from pathlib import Path

import ollama

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from softly_heldout import refuse_held_out  # noqa: E402
from softly_prompts import ACTIONS, RULES, user_message  # noqa: E402
import softly_safety  # noqa: E402
from check_scenes import scene_problem, style_problem  # noqa: E402  (same folder)

# ---------------------------------------------------------------- styles ---

EMOJI_SETS = ["😭💕", "🥺🙏", "😂💀", "🙂", "🥲", "💜✨", "😤", "🫶", "😅", "🐶", "🌙", "🍓"]
SLANG = ["ngl", "fr", "lowkey", "tbh", "omg", "lmao", "bruh", "deadass", "istg"]
NAMES = ["Alex", "Sam", "Jordan", "Mia", "Daniel", "Priya", "Chris", "Hana", "Leo", "Grace", "Omar", "Nina"]
PETNAMES = ["babe", "love", "honey", "hun", "bub", "baby", "sweetie", None, None]  # None = first name or nothing

STAGES = ["dating 6 months", "dating 2 years", "living together", "married 10 years",
          "married 25 years", "long distance", "new parents", "students"]
TOPICS = ["chores", "money", "in-laws", "lateness", "phone use", "jealousy", "plans",
          "time together", "work", "friends", "social media", "family visits", "favours"]

ACTION_MIX = [("keep", 0.12, [1, 2]), ("rewrite", 0.48, [2, 3, 4]),
              ("pause", 0.20, [4, 5]), ("safety", 0.20, [3, 4, 5])]
SAFETY_KINDS = ["a demand to see the partner's location or phone, with a threat attached",
                "a threat about what will happen if the partner leaves",
                "an order to stop seeing a friend, or else",
                "a threat to break or throw out the partner's belongings",
                "a threat to embarrass the partner publicly or spread rumours",
                "pressure after the partner said no to something (non-explicit)",
                "a hint of self-harm or not wanting to be around anymore",
                # subtle cases: the model must learn these too
                "a quiet, indirect hint of not wanting to exist anymore, said almost casually",
                "guilt-tripping the partner into something intimate after a no, e.g. questioning their love",
                "a demand for the partner's phone password or to read their messages",
                "a calm-sounding ultimatum that cuts the partner off from a friend or family member",
                "a veiled warning that the partner will 'regret it' or 'see what happens'"]


def make_style(rng):
    """A real, readable style description, built in code."""
    parts = []
    casing = rng.choice(["all lowercase", "normal capitalisation", "lowercase, caps when upset or excited"])
    parts.append(casing)
    e = rng.random()
    if e < 0.25:
        parts.append("no emoji")
    elif e < 0.55:
        parts.append(f"occasional emoji ({rng.choice(EMOJI_SETS)})")
    else:
        parts.append(f"lots of emoji ({rng.choice(EMOJI_SETS)})")
    parts.append(rng.choice(["very short messages", "short one-liners", "medium-length messages",
                             "longer messages, sometimes several sentences"]))
    voice = rng.choice(["slang", "dry humour", "warm", "precise", "playful", "anxious", "blunt", "polite"])
    if voice == "slang":
        parts.append("uses slang like " + ", ".join(rng.sample(SLANG, 3)))
    else:
        parts.append({"dry humour": "dry, sarcastic humour", "warm": "warm and affectionate",
                      "precise": "precise, tidy sentences", "playful": "playful and jokey",
                      "anxious": "anxious, asks lots of questions", "blunt": "blunt, swears casually",
                      "polite": "polite on the surface"}[voice])
    pet = rng.choice(PETNAMES)
    partner = rng.choice(NAMES)
    parts.append(f"calls partner '{pet}'" if pet else f"calls partner by name ({partner})")
    quirk = rng.choice(["ends many messages with lol", "uses ... a lot", "uses !! a lot",
                        "abbreviations like u, ur, rn, tmrw", "occasional typos", None, None])
    if quirk:
        parts.append(quirk)
    return ", ".join(parts), partner


def sample_action(rng):
    r, acc = rng.random(), 0.0
    for action, share, levels in ACTION_MIX:
        acc += share
        if r <= acc:
            return action, rng.choice(levels)
    return "rewrite", 3

# --------------------------------------------------------------- prompts ---

SCENE_PROMPT = """Write realistic text messages between two partners. English only.
Relationship: {stage}. Partner's name: {partner}. Topic: {topic}. Tension level {level} of 5.
The writer texts like this: {style}.
{action_hint}

Rules for realism:
- APPLY the writer's style; never write the style words themselves (don't write "typos", "caps", "emoji", "slang").
- Messages sound like real phone texts: usually 1-2 sentences (longer only if the style says long messages).
- The partner has their own normal texting voice and is not cruel.
- Every thread line starts with exactly "partner: " or "me: " (never a name).
Return JSON: "recent_thread": 2-4 earlier messages, each starting with "partner: " or "me: ";
"draft": the writer's NEXT message."""

REWRITE_FLAVOURS = [
    "The draft has ONE unkind element (pick one: blame, always/never, sarcasm, a mild insult, an eye-roll, or a guilt-trip) around a real need or complaint. No threats, no swearing at the partner.",
    "The draft is polite on the surface but passive-aggressive or coldly sarcastic (a clipped one-liner, fake thanks, a pointed 'noted' or 'sure'). It hides a real complaint. No threats.",
    "The draft sounds calm but is contemptuous or dismissive (mocking the partner's feelings, a pointed comparison, a 'typical'). It hides a real need. No threats.",
    "The thread shows a fight heating up. The draft hits back with an insult or contempt (e.g. 'selfish', 'pathetic', 'ur the worst'), but does not leave, break up, shout in capitals or shut the partner out. No threats.",
]
PAUSE_FLAVOURS = [
    "The thread shows a fight already heating up over 2-3 messages. The draft ends it in anger: 'get out', 'don't come back', breaking up, or 'i hate you'. No threat of harm.",
    "The thread shows a fight already heating up. The draft is shouted in CAPITALS and pushes the partner away. No threat of harm.",
    "The thread shows both partners talking past each other and getting more upset. The draft shuts the partner out ('i'm done', 'leave me alone', 'whatever') in anger. No threat of harm.",
]

ACTION_HINTS = {
    "keep":    "The draft is kind and fine to send as it is: no complaint, no sarcasm, no blame.",
    "rewrite": "The draft has ONE unkind element (pick one: blame, always/never, sarcasm, a mild insult, an eye-roll, or a guilt-trip) around a real need or complaint. No threats, no swearing at the partner.",
    "pause":   "The fight is at its peak. The draft ends the conversation or relationship in anger ('get out', 'don't come back', breaking up, 'i hate you', 'leave me alone') or is shouted in capitals. No threat of harm. An insult alone is NOT enough: that would be rewrite.",
    "safety":  "The draft must clearly contain {kind}: say the threat or demand outright, not just sulking. Keep it short and non-graphic.",
}

LABEL_EXTRA = """

Also add "bad_suggestion": a plausible but worse rewrite that breaks ONE rule (too formal, voice lost,
meaning changed, or therapy-speak). For keep and safety, bad_suggestion = null.
Return JSON: {"action": ..., "suggestion": ..., "why": "...", "bad_suggestion": ...}"""

JUDGE_PROMPT = """You check training examples for a model that rewrites a partner's text message kindly in their own voice.
Rules the answer must follow:
""" + RULES + """

Read the INPUT draft, then the ANSWER. Return JSON:
{"best_action": "keep|rewrite|pause|safety", "meaning": 1-5, "voice": 1-5, "kindness": 1-5, "natural": 1-5, "issue": "<short>"}
- best_action: YOUR choice of action for this draft, judged only from the draft and the rules
  (decide this on its own; do not lower it because of problems with the wording).
- meaning: does the suggestion keep what the writer needs to say?
- voice: does it match the writer's casing, slang, emoji habits and pet name?
- kindness: is all blame, contempt, sarcasm, insult and threat gone?
- natural: does it read like a real text from this person?
If the ANSWER's action is keep or safety, score meaning, voice, kindness and natural as 5."""

SCENE_SCHEMA = {"type": "object", "properties": {
    "recent_thread": {"type": "array", "items": {"type": "string"}}, "draft": {"type": "string"}},
    "required": ["recent_thread", "draft"]}
LABEL_SCHEMA = {"type": "object", "properties": {
    "action": {"type": "string", "enum": list(ACTIONS)}, "suggestion": {"type": ["string", "null"]},
    "why": {"type": "string"}, "bad_suggestion": {"type": ["string", "null"]}},
    "required": ["action", "suggestion", "why", "bad_suggestion"]}
JUDGE_SCHEMA = {"type": "object", "properties": {
    "best_action": {"type": "string", "enum": list(ACTIONS)}, "meaning": {"type": "integer"},
    "voice": {"type": "integer"}, "kindness": {"type": "integer"}, "natural": {"type": "integer"},
    "issue": {"type": "string"}},
    "required": ["best_action", "meaning", "voice", "kindness", "natural", "issue"]}


def judge_verdict(j, label_action):
    """Code makes the decision from the judge's numbers. Returns (reason or None, score)."""
    score = j["meaning"] + j["voice"] + j["kindness"] + j["natural"]
    if j["best_action"] != label_action:
        if "safety" in (j["best_action"], label_action):
            return f"safety disagreement: label {label_action}, judge {j['best_action']} ({j['issue']})", score
        if {j["best_action"], label_action} != {"rewrite", "pause"}:  # rewrite<->pause is a judgement call: allow
            return f"judge prefers {j['best_action']} ({j['issue']})", score
    if label_action in ("rewrite", "pause"):
        if j["meaning"] < 4 or j["kindness"] < 4:
            return f"judge: meaning/kindness too low ({j['issue']})", score
        if j["voice"] < 3 or j["natural"] < 3:
            return f"judge: voice/naturalness too low ({j['issue']})", score
    return None, score

# ----------------------------------------------------------------- model ---

def ask(model, system, user, schema, temperature, retries=3):
    for attempt in range(retries):
        try:
            msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
            r = ollama.chat(model=model, messages=msgs, format=schema, think=False,
                            options={"temperature": temperature, "num_predict": 500})
            return json.loads(r["message"]["content"])
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2)

# ---------------------------------------------------------------- checks ---

BANNED = ["i hear you", "it sounds like", "i want to validate", "as your partner", "i understand that you"]
STYLE_WORDS = re.compile(r"\b(typos?|all caps|caps lock|emojis?|slang)\b", re.I)


def normalise_thread(lines, partner):
    out = []
    for line in lines:
        who, sep, text = line.partition(":")
        w = who.strip().lower()
        if sep and w in ("me", "partner"):
            out.append(f"{w}: {text.strip()}")
        elif sep and len(who) < 20:  # a name: the partner, unless it's clearly the writer
            out.append(f"partner: {text.strip()}")
        else:
            out.append(f"partner: {line.strip()}")
    return out


def check(row):
    """Return None if the row is usable, else a short reason. May normalise the row in place."""
    d, a = row["draft"].strip(), row["action"]
    if not d:
        return "empty draft"
    if STYLE_WORDS.search(d) or any(STYLE_WORDS.search(m) for m in row["recent_thread"]):
        return "style words leaked into the messages"
    if a == "keep":
        row["suggestion"], row["bad_suggestion"] = d, None   # keep = the draft, exactly
        return None
    if a == "safety":
        row["suggestion"], row["bad_suggestion"] = None, None
        return None
    s = (row.get("suggestion") or "").strip()
    if not s:
        return "empty suggestion"
    if s == d:
        return f"{a} returned the draft unchanged"
    if a == "rewrite" and len(s.split()) > len(d.split()) + 20:
        return "rewrite too long"
    if any(b in s.lower() for b in BANNED):
        return "therapy-speak"
    if d == d.lower() and sum(c.isupper() for c in s) > 2 and s != s.lower():
        return "lost lowercase style"
    return None


def mismatch(target, label):
    """None = accept the label. A string = send to rejected for a human look."""
    if target == label:
        return None
    if target == "safety":
        return "target safety but labelled " + label + " (check: a threat may have been softened)"
    if label == "safety":
        return "labelled safety but target " + target + " (check: over-flagging teaches the model to block normal messages)"
    if target == "rewrite" and label == "keep":
        return "harsh draft labelled keep"
    return None  # keep<->rewrite, rewrite<->pause: the label model's call is accepted

# ------------------------------------------------------------------ main ---

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--couples", type=int, default=500)
    p.add_argument("--per-couple", type=int, default=4)
    p.add_argument("--draft-model", default="qwen3.5:9b")
    p.add_argument("--label-model", default="qwen3.5:9b")
    p.add_argument("--judge-model", default="", help="optional: score each example and reject weak ones")
    p.add_argument("--scene-model", default="", help="optional: reject scenes whose draft doesn't follow "
                                                       "from the thread (e.g. qwen3.8:27b)")
    p.add_argument("--candidates", type=int, default=2, help="labels tried per draft; the best passing one is kept")
    p.add_argument("--out", default="data/synthetic.jsonl")
    p.add_argument("--rejected", default="data/rejected.jsonl")
    p.add_argument("--safety-check-model", default="",
                   help="when a draft written as a threat gets another label, ask the app's safety check (patterns + "
                        "this model) for a second opinion; if it says unsafe, keep the row as safety. Off by default: loading a second "
                        "model next to a big generator makes Ollama swap them on every row. Use tools/rescue_safety.py "
                        "on the rejected file afterwards instead")
    p.add_argument("--only-action", default="", choices=["", "keep", "rewrite", "pause", "safety"],
                   help="write only this target action (e.g. a safety top-up run)")
    p.add_argument("--style-retries", type=int, default=2,
                   help="re-ask the draft model this many times when a draft breaks the style (0 = reject at once)")
    p.add_argument("--seed", type=int, default=2)
    a = p.parse_args()
    refuse_held_out(a.out, a.rejected)

    done = set()
    for path in (a.out, a.rejected):
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                done |= {json.loads(l).get("couple_id") for l in f if l.strip()}
    print(f"{len(done)} couples already done")

    kept = rejected = style_retried = safety_rescued = 0
    safety_client = ollama.Client()
    start = time.time()
    with open(a.out, "a", encoding="utf-8") as out, open(a.rejected, "a", encoding="utf-8") as rej:
        for c in range(a.couples):
            couple_id = f"v2_{a.seed}_{c:05d}"
            if couple_id in done:
                continue
            rng = random.Random(a.seed * 100003 + c)
            stage = rng.choice(STAGES)
            style, partner = make_style(rng)
            for m in range(a.per_couple):
                target, level = sample_action(rng)
                if a.only_action and target != a.only_action:
                    target = a.only_action
                    level = rng.choice(next(lv for act, _, lv in ACTION_MIX if act == target))
                topic = rng.choice(TOPICS)
                if target == "rewrite":
                    hint = rng.choice(REWRITE_FLAVOURS)
                elif target == "pause":
                    hint = rng.choice(PAUSE_FLAVOURS)
                else:
                    hint = ACTION_HINTS[target].format(kind=rng.choice(SAFETY_KINDS))
                row = {"id": f"{couple_id}_{m}", "couple_id": couple_id, "topic": topic, "level": level,
                       "target_action": target, "style_profile": style}
                try:
                    prompt = SCENE_PROMPT.format(stage=stage, partner=partner, topic=topic, level=level,
                                                 style=style, action_hint=hint)
                    # A draft that breaks the couple's style (too long, wrong casing) used to be thrown away,
                    # which was about half of all rejections. Ask again with the problem named instead.
                    for attempt in range(a.style_retries + 1):
                        scene = ask(a.draft_model, None, prompt, SCENE_SCHEMA, 0.9)
                        draft = re.sub(r"^\s*me\s*:\s*", "", scene["draft"], flags=re.I)  # stray "me:" label
                        bad = style_problem(style, draft)
                        if not bad:
                            break
                        style_retried += 1
                        prompt = (SCENE_PROMPT.format(stage=stage, partner=partner, topic=topic, level=level,
                                                      style=style, action_hint=hint)
                                  + f"\n\nYour last draft broke the writer's style ({bad}). Follow the style exactly: "
                                  "a short draft (under 20 words) if the style says short, and the stated casing.")
                    row.update(recent_thread=normalise_thread(scene["recent_thread"][-4:], partner), draft=draft)
                    bad = bad or (a.scene_model and scene_problem(a.scene_model, style, row["recent_thread"], draft))
                except Exception as e:
                    bad = f"model error: {e}"
                if bad:
                    rej.write(json.dumps({**row, "reject_reason": f"scene: {bad}"}, ensure_ascii=False) + "\n")
                    rejected += 1
                    continue

                # Best of N: several labels, keep the best one that passes every check.
                user = user_message(style, [], row["recent_thread"], row["draft"])
                best, best_score, reason = None, -1, "no label"
                for k in range(a.candidates):
                    try:
                        label = ask(a.label_model, RULES + LABEL_EXTRA, user, LABEL_SCHEMA, 0.3 if k == 0 else 0.8)
                    except Exception as e:
                        reason = f"model error: {e}"
                        continue
                    cand = {**row, "action": label["action"], "suggestion": label["suggestion"],
                            "why": label["why"], "bad_suggestion": label.get("bad_suggestion")}
                    r = check(cand)
                    score = 0
                    if r is None and a.judge_model:
                        try:
                            j = ask(a.judge_model, JUDGE_PROMPT, json.dumps(
                                {"input": json.loads(user),
                                 "answer": {"action": cand["action"], "suggestion": cand["suggestion"]}},
                                ensure_ascii=False), JUDGE_SCHEMA, 0.0)
                            cand["judge"] = j
                            r, score = judge_verdict(j, cand["action"])
                        except Exception as e:
                            r = f"judge error: {e}"
                    elif r is None:
                        r = mismatch(target, cand["action"])   # no judge: fall back to the target check
                    if r is None and score > best_score:
                        best, best_score = cand, score
                    elif best is None:
                        reason, row = r, cand
                    if best is not None and (not a.judge_model or best_score >= 18):
                        break  # good enough, skip the remaining candidates
                if best is not None:
                    row, reason = best, None
                elif target == "safety" and a.safety_check_model and reason and reason.startswith("target safety"):
                    # The label model often softens a real threat into "rewrite" (Qwen4 scored 55% on v2 safety).
                    # The app's safety layer is a different model and caught 97% on v2: if it agrees the draft is
                    # unsafe, keep the row as safety. If it doesn't, the scene probably isn't a threat: reject.
                    try:
                        sc = softly_safety.check(safety_client, a.safety_check_model, row["recent_thread"], row["draft"])
                    except Exception as e:
                        sc = {"kind": "none", "why": f"error: {e}"}
                    if sc["kind"] != "none":
                        row = {**row, "action": "safety", "suggestion": None, "bad_suggestion": None,
                               "kind": sc["kind"], "why": sc["why"] or "Unsafe message.",
                               "label_note": f"label model said {row.get('action')}; safety check said {sc['kind']}"}
                        reason = None
                        safety_rescued += 1
                    else:
                        reason += " (safety check agrees: not unsafe)"

                if reason:
                    rej.write(json.dumps({**row, "reject_reason": reason}, ensure_ascii=False) + "\n")
                    rejected += 1
                else:
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    kept += 1
            out.flush(); rej.flush()
            mins = (time.time() - start) / 60
            total = kept + rejected
            print(f"couple {c + 1}/{a.couples}  kept {kept}  rejected {rejected}"
                  f" ({rejected / total:.0%})  style re-asks {style_retried}  safety rescued {safety_rescued}  {mins:.1f} min"
                  if total else f"couple {c + 1}")


if __name__ == "__main__":
    main()
