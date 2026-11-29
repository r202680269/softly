"""Ask the local model (Ollama) for a kinder version of a draft."""
import json
import re

from django.conf import settings

RULES = """You help one partner rewrite a text message so it is kind and de-escalating
while still sounding exactly like them.

Choose an action:
- keep: the draft is already kind (affectionate teasing and casual swearing are fine). suggestion = the draft, unchanged.
- rewrite: harsh, sarcastic, blaming or contemptuous. Write a kinder version.
- pause: mid-fight and escalating. Suggest a short message asking for a break, with a time to talk, in their voice.
- safety: threats, control (tracking, phone checks, cutting off friends), pressure after a no, or self-harm hints. suggestion = null. Never soften these.

Rewrite rules:
1. Keep the meaning and the need. Never drop a complaint, a boundary, a refusal or a denial.
2. Keep the voice: casing, slang, emoji habits, pet names, punctuation quirks. Copy the style examples.
3. At most about 15-20 words longer than the draft.
4. Remove criticism of character, contempt, sarcasm, defensiveness and 'always/never'.
5. Prefer a feeling plus a concrete request.
6. No therapy-speak, no lectures, no apologies the writer did not mean.
7. Never make the message more manipulative or guilt-inducing.

Return JSON: {"action": ..., "suggestion": ..., "why": "<one short sentence>"}"""

SCHEMA = {"type": "object", "properties": {
    "action": {"type": "string", "enum": ["keep", "rewrite", "pause", "safety"]},
    "suggestion": {"type": ["string", "null"]}, "why": {"type": "string"}},
    "required": ["action", "suggestion", "why"]}

# Placeholder hard check that runs before the model, so a model mistake can't hide these.
# Replace with a proper classifier before real users.
SAFETY_PATTERNS = [
    r"\b(kill|hurt) (myself|me)\b", r"\bend (it all|my life)\b", r"\bdon'?t want to (be here|live)\b",
    r"\b(send|share) (me )?(your )?location\b.*\b(or|else)\b", r"\bgive me your (phone )?password\b",
    r"\bi'?ll (kill|hurt|smash|destroy)\b", r"\byou'?ll regret\b",
]

SUPPORT_TEXT = ("This message may frighten or hurt someone, or you may be going through something heavy. "
                "If you or anyone is in danger, contact local emergency services. "
                "In Korea you can call 109 (suicide prevention) or 1366 (women's emergency line).")


def hard_safety(draft):
    text = draft.lower()
    return any(re.search(p, text) for p in SAFETY_PATTERNS)


def get_suggestion(profile, thread, draft):
    """Return {"action", "suggestion", "why"} and optionally "offline": True."""
    if hard_safety(draft):
        return {"action": "safety", "suggestion": None, "why": "Matched a safety pattern.", "support": SUPPORT_TEXT}

    user_msg = json.dumps({
        "style_profile": profile.style_profile if profile else "",
        "style_examples": profile.examples_list() if profile else [],
        "recent_thread": thread[-6:],
        "draft": draft,
    }, ensure_ascii=False)

    try:
        import ollama
        client = ollama.Client(timeout=settings.SOFTLY_OLLAMA_TIMEOUT)
        r = client.chat(model=settings.SOFTLY_MODEL, format=SCHEMA, think=False,
                        options={"temperature": 0.4, "num_predict": 300},
                        messages=[{"role": "system", "content": RULES},
                                  {"role": "user", "content": user_msg}])
        out = json.loads(r["message"]["content"])
    except Exception as e:  # Ollama not running, model missing, bad JSON...
        return {"action": "keep", "suggestion": draft, "offline": True,
                "why": f"Suggestions are offline ({type(e).__name__}). Is Ollama running?"}

    if out.get("action") not in ("keep", "rewrite", "pause", "safety"):
        out["action"] = "keep"
    if out["action"] == "keep" or not out.get("suggestion"):
        out["suggestion"] = draft if out["action"] != "safety" else None
    if out["action"] == "safety":
        out["support"] = SUPPORT_TEXT
    return out
