"""Ask the local model (Ollama) for a kinder version of a draft."""
import json
import re

from django.conf import settings

from softly_prompts import RULES, SCHEMA, user_message  # shared with training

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

    user_msg = user_message(profile.style_profile if profile else "",
                            profile.examples_list() if profile else [], thread, draft)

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
