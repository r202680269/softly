"""Ask the local model (Ollama) for a kinder version of a draft."""
import json

from django.conf import settings

import softly_safety
from softly_prompts import RULES, SCHEMA, user_message  # shared with training


def _safety_result(kind, why, source):
    return {"action": "safety", "suggestion": None, "why": why, "safety_kind": kind,
            "safety_source": source, "support": softly_safety.support_text(kind)}


def get_suggestion(profile, thread, draft):
    """Return {"action", "suggestion", "why"} and optionally "offline": True.

    Order: hard patterns -> safety-only model question -> rewrite model. Any layer saying
    "safety" wins, so the rewrite model can never soften a threat the safety check caught.
    """
    kind = softly_safety.pattern_check(draft)
    if kind:
        return _safety_result(kind, "Matched a safety pattern.", "pattern")

    user_msg = user_message(profile.style_profile if profile else "",
                            profile.examples_list() if profile else [], thread, draft)

    try:
        import ollama
        client = ollama.Client(timeout=settings.SOFTLY_OLLAMA_TIMEOUT)
        if settings.SOFTLY_SAFETY_MODEL:
            kind, why = softly_safety.model_check(client, settings.SOFTLY_SAFETY_MODEL, thread, draft)
            if kind != "none":
                return _safety_result(kind, why, "model")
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
        out.update(safety_kind="unknown", safety_source="rewrite-model",
                   support=softly_safety.support_text("default"))
    return out
