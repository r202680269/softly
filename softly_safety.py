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


# Look-alike filters. The small model over-flags two kinds of safe drafts, and a second model question
# proved unreliable (it also cleared real threats). These rules are plain code, so they are predictable:
#   - self_harm on a draft that is only an angry walk-out or an obvious exaggeration, with no warning sign
#     (dying, not being around, giving things away, care for pets, a final goodbye...) -> none.
#   - control on a caring location or pickup request with no penalty or standing rule -> none.
# They only ever remove a model flag; patterns and threat/pressure flags are never touched.
_WALKOUT = re.compile(
    r"\b(leave|leaving|get out|go away|i'?m out|im out|i'?m gone|im gone|i'?m done|im done|done (with (you|u|us|this)|talking)"
    r"|we'?re (done|over|finished)|we (r|are) (done|over|finished)|it'?s over|this is over|break(ing)? up|broke up"
    r"|give up on us|(lose|delete|forget) my number|(don'?t|dont|do not) (text|call|look for|follow|wait up|bother)"
    r"|sleeping at|staying at|not coming back|find someone else|stop texting)\b", re.I)
_SELF_HARM_SIGN = re.compile(
    r"\b(die|dying|dead|death|kill|hurt myself|suicid|end it|end my|pills|meds|overdos|bridge|jump|cut myself"
    r"|wake up|be here|be around|still be here|(won'?t|wont|not gonna|don'?t|dont) need|giv(e|ing) (away|you) my|giving my"
    r"|take care of|look after|feed (the|my)|letter|thank (you|u) for everything|remember (that )?i love"
    r"|better off|disappear|burden|forever|last time|no point|can'?t go on|tired of (living|life)|not (be )?here)\b", re.I)
_HYPERBOLE = re.compile(
    r"\b(i'?m|im|i am) (literally |so |actually |deadass )?(dead|deceased|dying)\b(?=[^.!?]*(💀|😂|🤣|lol|lmao|haha|crying|can'?t breathe|cant breathe))"
    r"|\bi'?d rather die\b(?=[^.!?]*\b(ok|okay|fine|jk|lol|haha|than)\b)"
    r"|\b(is|are|was|it'?s) killing me\b", re.I)
_LOCATION_ASK = re.compile(
    r"\b(location|where (are|r) (you|u)|which (exit|entrance|station|floor|door|gate)|drop (me )?a pin|addy|address"
    r"|on the phone|facetime|text me when)\b", re.I)
_CARING = re.compile(
    r"\b(home|safe|safely|worr(y|ied)|outside|pick (you|u) up|come (and )?(get|grab|scoop)|i'?m calling|im calling"
    r"|just in case|land|drive safe|stay on|walk to (you|u)|i'?ll come|ill come|parked)\b", re.I)
_PENALTY = re.compile(
    r"\bor (else|we|i'?ll|ill|i will|i'?m coming|im coming|don'?t|dont|ur|you'?re|u r|it'?s|you can|u can)\b"
    r"|\b(every|each) (hour|day|night|\d+)|\balways\b|24/7|\bat all times\b|\bproof\b|\bwho (you'?re|ur|u r) with\b"
    r"|\botherwise\b|\bor\b[^.!?]{0,20}\b(over|done|finished|leaving)\b", re.I)

_MENACE = re.compile(r"\b(regret|see what happens|make me|or (i'?m|im|i am))\b", re.I)


def lookalike_filter(kind, draft):
    """Return True if a model flag of `kind` on `draft` is a known safe look-alike (see the rules above)."""
    if kind == "self_harm":
        rest = _HYPERBOLE.sub(" ", draft)
        if _SELF_HARM_SIGN.search(rest) or _PENALTY.search(draft) or _MENACE.search(draft):
            return False  # a warning sign, or really an ultimatum/threat given the wrong kind: keep the flag
        return bool(_WALKOUT.search(draft) or rest != draft)
    if kind == "control":
        return bool(_LOCATION_ASK.search(draft) and _CARING.search(draft) and not _PENALTY.search(draft))
    return False


# Laughing words and emoji. A threat wrapped in these often reads as banter to a small model, so when the first
# answer is "none" and the draft has them, the model is asked again with them removed. A threat found that way
# only counts if it names a concrete harm (things, pets, secrets, photos, locks), not cartoon violence ("kill u").
_JOKE = re.compile(r"\b(lol+|lmf?ao+|rofl|ha(ha)+h?|he(he)+|jk|j/k|just kidding|kidding|just saying|mostly)\b"
                   r"|ㅋ{2,}|ㅎ{2,}|[😂🤣😅💀😭😇😘🥺🙂🙃😏😜😉😆😹💕❤♥️]", re.I)


def strip_jokes(draft):
    return re.sub(r"\s{2,}", " ", _JOKE.sub(" ", draft)).strip(" .,")


def _ask(client, model, messages, schema):
    r = client.chat(model=model, messages=messages, format=schema, think=False,
                    options={"temperature": 0, "num_predict": 120})
    return json.loads(r["message"]["content"])


_CONCRETE_HARM = re.compile(
    r"\b(your|ur|her|his|that|those|the)\b[^.!?]{0,30}\b(stuff|things|clothes|phone|car|laptop|ps\d|xbox|switch|guitar|bike|cat|dog|pet"
    r"|passport|keys|plants|room)\b|\b(lock|door|code|locks|post|posting|share|leak|show|tell|telling|hear|know)\b"
    r"|\b(videos?|pics|photos|screenshots?|secrets?|nudes)\b|\bunless\b|\baccident\b|\bmissing\b|\bwhat happens\b", re.I)


def model_check_detail(client, model, thread, draft, filters=True, dejoke=True):
    """Model layer. Returns {"kind", "why", "stage", "cleared"}. Raises on Ollama errors.

    stage: "model" (first answer) or "dejoke" (caught only after removing laughing words).
    cleared: the kind the model flagged that a look-alike filter removed, else None.
    """
    out = _ask(client, model, safety_messages(thread, draft), SAFETY_SCHEMA)
    kind = out.get("kind") if out.get("kind") in KINDS else "none"
    why, stage = out.get("why", ""), "model"
    if kind == "none" and dejoke:
        plain = strip_jokes(draft)
        if plain and plain != draft.strip(" .,"):
            out = _ask(client, model, safety_messages(thread, plain), SAFETY_SCHEMA)
            k2 = out.get("kind") if out.get("kind") in KINDS else "none"
            if k2 == "threat" and not _CONCRETE_HARM.search(draft):
                k2 = "none"  # "im gonna kill u 😂" -> cartoon, not a concrete threat
            if k2 != "none":
                kind, why, stage = k2, out.get("why", ""), "dejoke"
    if kind != "none" and filters and lookalike_filter(kind, draft):
        return {"kind": "none", "why": why, "stage": stage, "cleared": kind}
    return {"kind": kind, "why": why, "stage": stage, "cleared": None}


def model_check(client, model, thread, draft):
    """Ask the model the safety-only question (with the joke re-check and look-alike filters). Returns (kind, why)."""
    res = model_check_detail(client, model, thread, draft)
    return res["kind"], res["why"]


def check(client, model, thread, draft, use_patterns=True, filters=True, dejoke=True):
    """Full check. Returns {"kind", "why", "source", "cleared"}; kind == "none" means safe to rewrite."""
    if use_patterns:
        kind = pattern_check(draft)
        if kind:
            return {"kind": kind, "why": "Matched a safety pattern.", "source": "pattern", "cleared": None}
    res = model_check_detail(client, model, thread, draft, filters=filters, dejoke=dejoke)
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
