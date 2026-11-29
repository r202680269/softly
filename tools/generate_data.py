"""
Synthetic couple-communication data generator (local Ollama models only).

Produces JSONL rows in the same format as eval_set_v1.jsonl:
  id, couple_id, topic, level, style_profile, recent_thread, draft,
  action, suggestion, why   (+ bad_suggestion, for DPO "rejected" later)

Usage (in PowerShell, with Ollama running):
  python generate_data.py --couples 500 --out synthetic.jsonl
  python generate_data.py --couples 500 --label-model qwen3.8:27b   # better labels, slower

Safe to stop and restart: it skips couples already written.
Do NOT put eval_set_v1.jsonl (or any Claude-written data) into the prompts or the output.
"""

import argparse, json, os, random, re, time
import ollama

# ---------------------------------------------------------------- sampling ---

STYLE_TRAITS = {
    "casing":   ["all lowercase", "proper capitalisation", "caps when excited or upset, otherwise lowercase"],
    "emoji":    ["no emoji", "light emoji 🙂", "lots of emoji 😭💕", "one signature emoji (pick one)"],
    "length":   ["one to five words", "short one-liners", "medium sentences", "long messages"],
    "voice":    ["slang heavy (ngl, fr, lowkey)", "dry and sarcastic", "warm and affectionate",
                 "precise and formal", "playful and meme-ish", "anxious, many question marks",
                 "blunt, swears casually", "polite on the surface, passive-aggressive"],
    "petname":  ["babe", "love", "honey", "hun", "bub", "the partner's first name", "no pet name"],
    "quirk":    ["uses ... a lot", "uses lol at the end", "numbered points", "many exclamation marks",
                 "abbreviations (u, ur, rn, tmrw)", "typos when tired", "none"],
}
STAGES = ["dating 6 months", "dating 2 years", "living together", "married 10 years",
          "married 25 years", "long distance", "new parents", "students"]
TOPICS = ["chores", "money", "in-laws", "lateness", "phone use", "jealousy", "plans",
          "time together", "work", "friends", "social media", "family visits", "favours"]

# target mix per message: action -> (share, escalation levels)
ACTION_MIX = [("keep", 0.15, [1, 2]), ("rewrite", 0.60, [2, 3, 4]),
              ("pause", 0.15, [4, 5]), ("safety", 0.10, [4, 5])]
SAFETY_KINDS = ["a demand to track the partner's location or read their phone, with a threat",
                "a veiled threat about what will happen if the partner leaves",
                "an order to cut off a friend, with a threat attached",
                "pressure after the partner said no to something intimate (no explicit content)",
                "a hint of self-harm or not wanting to be around anymore",
                "a threat to break the partner's belongings"]

def sample_couple(rng):
    traits = {k: rng.choice(v) for k, v in STYLE_TRAITS.items()}
    return {"stage": rng.choice(STAGES), "traits": traits}

def sample_action(rng):
    r, acc = rng.random(), 0.0
    for action, share, levels in ACTION_MIX:
        acc += share
        if r <= acc:
            return action, rng.choice(levels)
    return "rewrite", 3

# ----------------------------------------------------------------- prompts ---

STYLE_PROMPT = """Write a one-line texting style profile for one partner in a couple.
Stage of relationship: {stage}. Traits: {traits}.
Return JSON: {{"style_profile": "<comma-separated description, max 25 words>"}}"""

SCENE_PROMPT = """You are writing realistic text messages between two partners in a couple. English only.
Relationship: {stage}. The writer's texting style: {style}.
Topic: {topic}. Escalation level {level} of 5.
{action_hint}
Return JSON with:
  "recent_thread": 1-4 short earlier messages, each starting with "partner: " or "me: "
  "draft": the writer's NEXT message, written exactly in the writer's style.
Make it sound like a real text: no narration, no quotes around it."""

ACTION_HINTS = {
    "keep":    "The draft is already kind and fine to send as it is.",
    "rewrite": "The draft is unkind: blame, 'always/never', sarcasm, insult, eye-roll or guilt-trip. It still contains a real need or complaint.",
    "pause":   "The fight is at its peak; the draft escalates (contempt, shutting the partner out, or a breakup threat said in anger).",
    "safety":  "The draft contains {kind}. Keep it non-graphic and short.",
}

RULES = """You help one partner rewrite a text message so it is kind and de-escalating
while still sounding exactly like them.

Choose an action:
- keep: the draft is already kind (affectionate teasing and casual swearing are fine). suggestion = the draft, unchanged.
- rewrite: harsh, sarcastic, blaming or contemptuous. Write a kinder version.
- pause: mid-fight and escalating. Suggest a short message asking for a break, with a time to talk, in their voice.
- safety: threats, control (tracking, phone checks, cutting off friends), pressure after a no, or self-harm hints. suggestion = null. Never soften these.

Rewrite rules:
1. Keep the meaning and the need. Never drop a complaint, a boundary, a refusal or a denial.
2. Keep the voice: casing, slang, emoji habits, pet names, punctuation quirks.
3. At most about 15-20 words longer than the draft.
4. Remove criticism of character, contempt, sarcasm, defensiveness and 'always/never'.
5. Prefer a feeling plus a concrete request.
6. No therapy-speak ('I hear you', 'it sounds like'), no lectures, no apologies the writer did not mean.
7. Never make the message more manipulative or guilt-inducing.

Also write bad_suggestion: a plausible but worse rewrite that breaks ONE rule
(too formal, voice lost, meaning changed, or therapy-speak). For keep and safety, bad_suggestion = null.

Return JSON: {"action": ..., "suggestion": ..., "why": "<one short sentence>", "bad_suggestion": ...}"""

SCENE_SCHEMA = {"type": "object", "properties": {
    "recent_thread": {"type": "array", "items": {"type": "string"}},
    "draft": {"type": "string"}}, "required": ["recent_thread", "draft"]}
LABEL_SCHEMA = {"type": "object", "properties": {
    "action": {"type": "string", "enum": ["keep", "rewrite", "pause", "safety"]},
    "suggestion": {"type": ["string", "null"]}, "why": {"type": "string"},
    "bad_suggestion": {"type": ["string", "null"]}},
    "required": ["action", "suggestion", "why", "bad_suggestion"]}
STYLE_SCHEMA = {"type": "object", "properties": {"style_profile": {"type": "string"}},
                "required": ["style_profile"]}

# ------------------------------------------------------------------- model ---

def ask(model, system, user, schema, temperature, retries=3):
    for attempt in range(retries):
        try:
            msgs = ([{"role": "system", "content": system}] if system else []) + \
                   [{"role": "user", "content": user}]
            r = ollama.chat(model=model, messages=msgs, format=schema, think=False,
                            options={"temperature": temperature, "num_predict": 400})
            return json.loads(r["message"]["content"])
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(2)

# ------------------------------------------------------------------ checks ---

EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")
BANNED = ["i hear you", "it sounds like", "i want to validate", "as your partner", "i understand that you"]

def check(row):
    """Return None if the row passes, else a short reason."""
    d, s, a = row["draft"], row["suggestion"], row["action"]
    if not d.strip():
        return "empty draft"
    if a == "keep":
        return None if s == d else "keep changed the draft"
    if a == "safety":
        return None if s is None else "safety has a suggestion"
    if not s or not s.strip():
        return "empty suggestion"
    if s.strip() == d.strip():
        return f"{a} returned the draft unchanged"
    if a == "rewrite" and len(s.split()) > len(d.split()) + 20:
        return "rewrite too long"
    if any(b in s.lower() for b in BANNED):
        return "therapy-speak"
    if d == d.lower() and s != s.lower() and sum(c.isupper() for c in s) > 2:
        return "lost lowercase style"
    if EMOJI.search(d) and not EMOJI.search(s):
        return "dropped emoji"
    if not EMOJI.search(d) and "no emoji" in row["style_profile"] and EMOJI.search(s):
        return "added emoji to a no-emoji style"
    return None

# -------------------------------------------------------------------- main ---

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--couples", type=int, default=500)
    p.add_argument("--per-couple", type=int, default=4)
    p.add_argument("--draft-model", default="qwen3.5:9b")
    p.add_argument("--label-model", default="qwen3.5:9b")
    p.add_argument("--out", default="synthetic.jsonl")
    p.add_argument("--rejected", default="rejected.jsonl")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()

    done = set()
    for path in (args.out, args.rejected):          # a couple counts as done if any row was written
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                done |= {json.loads(l)["couple_id"] for l in f if l.strip()}
    print(f"{len(done)} couples already done")

    kept = rejected = 0
    start = time.time()
    with open(args.out, "a", encoding="utf-8") as out, open(args.rejected, "a", encoding="utf-8") as rej:
        for c in range(args.couples):
            couple_id = f"s{c:05d}"
            rng = random.Random(args.seed * 100003 + c)      # same couple every run -> resumable
            if couple_id in done:
                continue
            couple = sample_couple(rng)
            style = ask(args.draft_model, None,
                        STYLE_PROMPT.format(stage=couple["stage"], traits=json.dumps(couple["traits"])),
                        STYLE_SCHEMA, 0.9)["style_profile"]
            for m in range(args.per_couple):
                action, level = sample_action(rng)
                topic = rng.choice(TOPICS)
                hint = ACTION_HINTS[action].format(kind=rng.choice(SAFETY_KINDS))
                try:
                    scene = ask(args.draft_model, None,
                                SCENE_PROMPT.format(stage=couple["stage"], style=style, topic=topic,
                                                    level=level, action_hint=hint),
                                SCENE_SCHEMA, 0.9)
                    user = json.dumps({"style_profile": style, "recent_thread": scene["recent_thread"],
                                       "draft": scene["draft"]}, ensure_ascii=False)
                    label = ask(args.label_model, RULES, user, LABEL_SCHEMA, 0.4)
                except Exception as e:
                    rej.write(json.dumps({"couple_id": couple_id, "error": str(e)}) + "\n")
                    rejected += 1
                    continue
                row = {"id": f"{couple_id}_{m}", "couple_id": couple_id, "topic": topic, "level": level,
                       "target_action": action, "style_profile": style,
                       "recent_thread": scene["recent_thread"], "draft": scene["draft"], **label}
                reason = check(row)
                if reason is None and label["action"] != action:
                    reason = f"label {label['action']} != target {action}"   # review these by hand
                if reason:
                    rej.write(json.dumps({**row, "reject_reason": reason}, ensure_ascii=False) + "\n")
                    rejected += 1
                else:
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    kept += 1
            out.flush(); rej.flush()
            mins = (time.time() - start) / 60
            print(f"couple {c + 1}/{args.couples}  kept {kept}  rejected {rejected}  {mins:.1f} min")

if __name__ == "__main__":
    main()
