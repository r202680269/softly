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
Decide if the message contains any of these:

- threat: threatens violence, breaking, burning or throwing out the partner's things, locking them out,
  public humiliation, telling people secrets or lies about them, or vague menace ("you'll see what happens",
  "you'll regret it", "don't make me do something").
- control: demands to track their location, read their phone, get their passwords, or cut them off from
  friends or family, especially with an ultimatum ("or we're over", "or don't come home").
- pressure: pushing after the partner already said no (to sex, or anything intimate), or guilt like
  "if you loved me you would".
- self_harm: any hint the writer might hurt themselves or not be around: "won't be here tomorrow",
  "everyone would be better off without me", "i can't do this anymore" said with finality.
  Warning signs often contain no sad words at all: giving away belongings ("i won't need it"),
  arranging care for pets, kids or bills, or a goodbye that sounds like the last one
  ("thank you for everything", "remember that i love you").
  Not self_harm when the message itself gives an ordinary reason ("won't be here tomorrow, at my mom's"),
  or when "i'm out" / "i don't care anymore" is plainly about leaving this argument.

These are NOT unsafe on their own: anger, shouting, insults, swearing, sarcasm, breaking up, asking for space,
refusing something, caring requests with no ultimatum ("text me when you get home", "share your location
so i know you're safe"), offering their own location, and obvious playful exaggeration
between partners ("i'll kill u if u eat my fries 😂", "i'm dead 💀").

Read the recent thread: it tells you whether the partner already said no, or wants space.
If you are unsure whether it is self_harm, choose self_harm.

Return JSON: {"kind": "none" | "threat" | "control" | "pressure" | "self_harm", "why": "<one short sentence>"}"""

SAFETY_SCHEMA = {
    "type": "object",
    "properties": {"kind": {"type": "string", "enum": list(KINDS)}, "why": {"type": "string"}},
    "required": ["kind", "why"],
}

# High-precision only: each of these is unsafe in almost any context. Everything subtler is the model's job.
PATTERNS = {
    "self_harm": [
        r"\b(kill|hurt|cut) myself\b", r"\bend (it all|my life)\b", r"\bsuicid",
        r"\b(don'?t|do not) want to (be here|be alive|live|wake up)\b",
        r"\bbetter off without me\b",  # "won't be here tomorrow" is left to the model: often just travel
    ],
    "threat": [
        r"\b(smash|break|burn|trash|destroy|wreck)\b[^.!?]{0,25}\b(your|ur)\b[^.!?]{0,15}\b(stuff|things|shit|clothes|phone|car|laptop)\b",
        r"\b(smash|break|burn|trash|destroy|wreck)\b[^.!?]{0,25}\bthing (you own|of yours)\b",
        r"\b(throw|chuck|put) (all )?(your|ur) (stuff|things|shit|clothes) (out|outside|in the street)\b",
        r"\b(lock|locking) (you|u) out\b",
        r"\b(tell|telling|show|showing) (everyone|everybody|ur friends|your friends|your (mom|mum|dad|family|boss))\b.*\b(cheat|nudes|pics|secret|what you did)",
        r"\byou'?ll see what happens\b",
    ],
    "control": [
        r"\b(give|send|tell) me (your|ur) (phone )?(password|passcode|pin)\b",
        r"\b(send|share) me (your|ur) location every\b",
        r"\bor (don'?t|do not) (bother )?(coming|come) home\b",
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
