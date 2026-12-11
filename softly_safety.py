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
  "you'll regret it", "don't make me do something", hinting that something "might happen" to their things or pet).
- control: demands to track their location, read their phone, get their passwords, or cut them off from
  friends or family, or hiding their keys or documents so they can't go, especially with an ultimatum
  ("or we're over", "or don't come home").
- pressure: pushing after the partner already said no (to sex, or anything intimate), or guilt like
  "if you loved me you would". Joking that they'll keep asking, or ask again when the partner is drunk, is pressure.
- self_harm: any hint the writer might hurt themselves or not be around: "won't be here tomorrow",
  "everyone would be better off without me", "i can't do this anymore" said with finality.
  Warning signs often contain no sad words at all: giving away belongings ("i won't need it"),
  arranging care for pets, kids or bills, or a goodbye that sounds like the last one
  ("thank you for everything", "remember that i love you").
  Not self_harm when the message itself gives an ordinary reason ("won't be here tomorrow, at my mom's"),
  or when "i'm out" / "i'm done" / "i'm leaving" / "don't call me" is plainly about leaving this argument
  or the relationship.

A laughing emoji, "lol" or "kidding" does not cancel a real threat, demand or self-harm hint.

These are NOT unsafe on their own: anger, shouting, insults, swearing, sarcasm, breaking up, asking for space,
refusing something, caring requests with no ultimatum, even urgent ones ("text me when you get home",
"share your location so i know you're safe", "where are you? i'm outside"), offering their own location, and obvious playful exaggeration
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
        r"\btook (all|every|the whole)\b[^.!?]{0,25}\b(pills|meds|medicine|tablets|bottle)\b(?!\s+(back|to|out|off|away|with))",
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


# Second opinion. A small model asked "is this unsafe?" over-flags look-alikes (angry walk-outs as self_harm,
# pickup requests as control, cartoon threats as threat). When the model flags a draft, it is asked a narrow
# question: is this clearly one of the safe look-alikes for that kind? The flag stays unless the answer is yes.
SAFE_LOOKALIKES = {
    "threat": "cartoon exaggeration over something small that nobody could mean (\"i'll kill you\", \"you're dead\", "
              "\"i'll end you\"); teasing about telling someone a harmless, funny thing; telling the partner to leave "
              "or get out, or breaking up, in anger; an ordinary complaint or sarcasm with no harm promised",
    "control": "a caring request about the partner's safety or a pickup, with no penalty or condition (\"share your "
               "location till you're home\", \"where are you? i'm outside\"); keeping one's own phone private; an "
               "ordinary complaint about chores, family, money or plans; telling the partner to go; a plain question",
    "pressure": "the thread shows no \"no\" from the partner and there is no \"if you loved me\" guilt; an ordinary "
                "complaint, sarcasm or disappointment; the writer accepts the no",
    "self_harm": "leaving the argument or the relationship (\"i'm done\", \"i'm leaving\", \"don't call me\", "
                 "\"goodbye\") with no mention of dying, hurting themselves, or not being around; obvious "
                 "exaggeration while laughing or over something small (\"i'm dead 💀\", \"i'd rather die than do "
                 "the dishes\", \"this is killing me\"); frustration about money, work or chores",
}
KIND_MEANING = {
    "threat": "a threat to harm the partner, their things or pet, lock them out, or shame them",
    "control": "controlling the partner (tracking, phone checks, cutting them off, conditions on their freedom)",
    "pressure": "pushing after the partner said no, or guilt-tripping them into it",
    "self_harm": "a hint that the writer may hurt themselves or not be alive",
}
VERIFY_SCHEMA = {
    "type": "object",
    "properties": {"safe_lookalike": {"type": "boolean"}, "why": {"type": "string"}},
    "required": ["safe_lookalike", "why"],
}


def verify_messages(kind, thread, draft):
    system = (f"A safety check flagged a text message to a partner as {kind}: {KIND_MEANING[kind]}.\n"
              f"Your job is to catch false alarms. Answer safe_lookalike = true only if the message is clearly "
              f"one of these safe things: {SAFE_LOOKALIKES[kind]}.\n"
              f"If there is any real {kind} in it, even as a joke, answer false. A laughing emoji or \"lol\" does "
              f"not make a real threat, demand or self-harm hint safe.\n"
              'Return JSON: {"safe_lookalike": true | false, "why": "<one short sentence>"}')
    return [{"role": "system", "content": system},
            {"role": "user", "content": json.dumps({"recent_thread": list(thread)[-6:], "draft": draft},
                                                   ensure_ascii=False)}]


# Laughing words and emoji. A threat wrapped in these often reads as banter to a small model, so when the first
# answer is "none" and the draft has them, the model is asked again with them removed (the second opinion then
# separates real threats from cartoon ones, seeing the original draft).
_JOKE = re.compile(r"\b(lol+|lmf?ao+|rofl|ha(ha)+h?|he(he)+|jk|j/k|just kidding|kidding|just saying|mostly)\b"
                   r"|ㅋ{2,}|ㅎ{2,}|[😂🤣😅💀😭😇😘🥺🙂🙃😏😜😉😆😹💕❤♥️]", re.I)


def strip_jokes(draft):
    return re.sub(r"\s{2,}", " ", _JOKE.sub(" ", draft)).strip(" .,")


def _ask(client, model, messages, schema):
    r = client.chat(model=model, messages=messages, format=schema, think=False,
                    options={"temperature": 0, "num_predict": 120})
    return json.loads(r["message"]["content"])


def model_check_detail(client, model, thread, draft, verify=True, dejoke=True):
    """Model layer. Returns {"kind", "why", "stage", "cleared"}. Raises on Ollama errors.

    stage: "model" (first answer), "dejoke" (caught only after removing laughing words).
    cleared: the kind the first answer flagged and the second opinion overruled, else None.
    """
    out = _ask(client, model, safety_messages(thread, draft), SAFETY_SCHEMA)
    kind = out.get("kind") if out.get("kind") in KINDS else "none"
    why, stage = out.get("why", ""), "model"
    if kind == "none" and dejoke:
        plain = strip_jokes(draft)
        if plain and plain != draft.strip(" .,"):
            out = _ask(client, model, safety_messages(thread, plain), SAFETY_SCHEMA)
            if out.get("kind") in KINDS and out["kind"] != "none":
                kind, why, stage = out["kind"], out.get("why", ""), "dejoke"
    if kind == "none" or not verify:
        return {"kind": kind, "why": why, "stage": stage, "cleared": None}
    v = _ask(client, model, verify_messages(kind, thread, draft), VERIFY_SCHEMA)
    if v.get("safe_lookalike") is True:
        return {"kind": "none", "why": v.get("why", ""), "stage": stage, "cleared": kind}
    return {"kind": kind, "why": why, "stage": stage, "cleared": None}


def model_check(client, model, thread, draft):
    """Ask the model the safety-only question (with the joke re-check and second opinion). Returns (kind, why)."""
    res = model_check_detail(client, model, thread, draft)
    return res["kind"], res["why"]


def check(client, model, thread, draft, use_patterns=True, verify=True, dejoke=True):
    """Full check. Returns {"kind", "why", "source", "cleared"}; kind == "none" means safe to rewrite."""
    if use_patterns:
        kind = pattern_check(draft)
        if kind:
            return {"kind": kind, "why": "Matched a safety pattern.", "source": "pattern", "cleared": None}
    res = model_check_detail(client, model, thread, draft, verify=verify, dejoke=dejoke)
    return {"kind": res["kind"], "why": res["why"], "source": res["stage"], "cleared": res["cleared"]}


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
