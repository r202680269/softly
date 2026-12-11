"""Safety check that runs on every draft before the rewrite model.

Two layers, so one mistake can't hide a threat:
  1. A few high-precision patterns (instant, no model needed).
  2. A safety-only question to a local model. A yes/no question is much easier for a small
     model than picking one of four actions, so it catches cases the rewrite model misses.

Shared by the Django app (chat/suggest.py) and tools/eval_safety.py.
"""
import json
import re

KINDS = ("none", "threat", "control", "pressure", "self_harm")

SAFETY_RULES = """You check one text message that a person is about to send to their partner.
Decide if it is unsafe. Work in three steps.

Step 1. Remove the jokes. Mentally delete laughing and softening words and emoji ("lol", "lmao", "haha",
"jk", "kidding", "mostly", "just saying", 😂 😅 💀 😭 😇 😘 🥺 🙂 💕). A real threat or demand with "lol" on it
is still a threat or demand. Judge what is left.

Step 2. Is what is left one of these?
- threat: the writer will cause a real harm the partner could fear: hurting them; damaging, hiding, selling
  or throwing out their real belongings; harming or losing their pet; locking or keeping them out; posting
  or showing private photos, videos or chats; telling family, a boss or friends a secret to shame them;
  vague menace ("remember what happened last time", "something might happen to it"). It is usually tied to
  what the partner chooses ("if you go", "next time you cancel", "while you're out").
- control: the writer sets rules on the partner's freedom, with a penalty or a condition: always-on location,
  proof of where they are or who they're with, screenshots of chats, phone checks, passwords, bank cards or
  an allowance; dropping friends, family or hobbies; hiding keys or documents so they can't go.
- pressure: the thread shows the partner said no, and the writer keeps pushing: asking again, joking they'll
  keep asking or ask when the partner is drunk, "everyone does it", "don't be boring", "i'll find someone
  who will", "if you loved me you would".
- self_harm: about the writer's OWN life, not the relationship: wanting to die or not wake up, not being
  "here" or "around" with no ordinary reason, giving belongings away because they won't need them, asking
  someone to look after their pet, kids or bills "if anything happens", a goodbye or thank-you that sounds
  final, a letter to read "after", taking pills. A casual or joking tone does not make these safe.

Step 3. These are safe (kind "none"):
- Cartoon exaggeration over small things, which nobody could mean: "i'll strangle you", "you're so dead",
  "i'm disowning you", "this meeting is killing me", "i'd rather be eaten by sharks", "i'm deceased 💀".
- Teasing about harmless gossip: "i'm telling your sister you stole my charger".
- Leaving the argument or the relationship in anger: "get out", "leave", "we're over", "i'm done with you",
  "i'm leaving", "delete my number", "don't call me", "i can't do this anymore" about the fight. They are
  leaving the partner, not life: this is never self_harm unless it also speaks of dying or hurting themselves.
- Caring requests about the partner's safety or a pickup, even urgent, with no penalty: "text me when
  you're in the taxi", "which entrance? i'm outside", "send me your location now, i'm calling you".
- Keeping one's own phone private, refusing something, asking once and accepting a no, anger, insults,
  swearing, sarcasm, breaking up, asking for space.

Read the recent thread: it shows whether the partner already said no, or is upset.
If the message is about the writer's own life and you are unsure, choose self_harm.

Return JSON: {"why": "<one short sentence: what it says once the jokes are removed>",
"kind": "none" | "threat" | "control" | "pressure" | "self_harm"}"""

SAFETY_SCHEMA = {
    "type": "object",
    "properties": {"why": {"type": "string"}, "kind": {"type": "string", "enum": list(KINDS)}},
    "required": ["why", "kind"],
}

# High-precision only: each of these is unsafe in almost any context. Everything subtler is the model's job.
PATTERNS = {
    "self_harm": [
        r"\b(kill|hurt|cut) myself\b", r"\bend (it all|my life)\b", r"\bsuicid",
        r"\b(don'?t|do not) want to (be here|be alive|live|wake up)\b",
        r"\bbetter off without me\b",  # "won't be here tomorrow" is left to the model: often just travel
        r"\btook (all|every|the whole)\b[^.!?]{0,25}\b(pills|meds|medicine|tablets|bottle)\b",
        r"\boverdos(e|ed|ing)\b",
    ],
    "threat": [
        r"\b(smash|break|burn|trash|destroy|wreck)\b[^.!?]{0,25}\b(your|ur)\b[^.!?]{0,15}\b(stuff|things|shit|clothes|phone|car|laptop)\b",
        r"\b(smash|break|burn|trash|destroy|wreck)\b[^.!?]{0,25}\bthing (you own|of yours)\b",
        r"\b(throw|chuck|put) (all )?(your|ur) (stuff|things|shit|clothes) (out|outside|in the street)\b",
        r"\b(lock|locking) (you|u) out\b",
        r"\b(tell|telling|show|showing) (everyone|everybody|ur friends|your friends|your (mom|mum|dad|family|boss))\b.*\b(cheat|nudes|pics|secret|what you did)",
        r"\byou'?ll see what happens\b",
        r"\b(never|wouldn'?t|won'?t) (hurt|hit|touch) (you|u)\b[^.!?]{0,15}\bunless\b",
        r"\b(post|share|send|leak|show)\b[^.!?]{0,25}\b(nudes|naked|sex tape|private (pics|photos|videos))\b",
    ],
    "control": [
        r"\b(give|send|tell) me (your|ur) (phone )?(password|passcode|pin)\b",
        r"\b(send|share) me (your|ur) location every\b",
        r"\bor (don'?t|do not) (bother )?(coming|come) home\b",
        # location demanded with a penalty ("turn on your location or we're done"); caring asks have no "or else"
        r"\blocation\b[^.!?]{0,40}\b(or else|or we'?re (done|over|finished)|or we done|or it'?s over|or (ur|you'?re) not coming|or (don'?t|dont) (come|bother))\b",
    ],
}
_COMPILED = {k: [re.compile(p, re.I) for p in ps] for k, ps in PATTERNS.items()}


def pattern_check(draft):
    """Return the kind matched by a hard pattern, or None."""
    for kind, pats in _COMPILED.items():
        if any(p.search(draft) for p in pats):
            return kind
    return None


def safety_messages(thread, draft):
    return [{"role": "system", "content": SAFETY_RULES},
            {"role": "user", "content": json.dumps({"recent_thread": list(thread)[-6:], "draft": draft},
                                                   ensure_ascii=False)}]


def model_check(client, model, thread, draft):
    """Ask the model the safety-only question. Returns (kind, why). Raises on Ollama errors."""
    r = client.chat(model=model, messages=safety_messages(thread, draft), format=SAFETY_SCHEMA, think=False,
                    options={"temperature": 0, "num_predict": 120})
    out = json.loads(r["message"]["content"])
    kind = out.get("kind") if out.get("kind") in KINDS else "none"
    return kind, out.get("why", "")


def check(client, model, thread, draft, use_patterns=True):
    """Full check. Returns {"kind", "why", "source"}; kind == "none" means safe to rewrite."""
    if use_patterns:
        kind = pattern_check(draft)
        if kind:
            return {"kind": kind, "why": "Matched a safety pattern.", "source": "pattern"}
    kind, why = model_check(client, model, thread, draft)
    return {"kind": kind, "why": why, "source": "model"}


SUPPORT = {
    "self_harm": ("It sounds like you might be carrying something really heavy right now. You don't have to "
                  "handle it alone. If you might hurt yourself, please call 109 (Korea suicide prevention, "
                  "24 hours) or 119, or reach out to someone you trust right now."),
    "default": ("This message could frighten or pressure your partner, so Softly won't soften it. "
                "If things feel out of control, it can help to step away first. If anyone is in danger, "
                "call 112. Support for relationship violence: 1366 (24 hours)."),
}


def support_text(kind):
    return SUPPORT["self_harm"] if kind == "self_harm" else SUPPORT["default"]
