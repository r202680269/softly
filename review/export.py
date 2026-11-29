"""Turn expert judgments into DPO preference pairs (conversational format for TRL)."""
from softly_prompts import answer, chat_messages

from .models import Judgment


def chosen_for(j):
    """The answer the expert prefers, or None if there is nothing usable."""
    item = j.item
    if j.choice is not None and 0 <= j.choice < len(item.candidates):
        c = item.candidates[j.choice]
        action = j.correct_action or c.get("action")
        if action == "safety":
            return {"action": "safety", "suggestion": None, "why": "Needs support, not a rewrite."}
        if action == "keep":
            return {"action": "keep", "suggestion": item.draft, "why": "Already kind."}
        return {"action": action, "suggestion": c.get("suggestion"), "why": c.get("why", "")}
    if j.written_text.strip():
        action = j.correct_action or "rewrite"
        return {"action": action, "suggestion": j.written_text.strip(), "why": "Written by the reviewer."}
    if j.correct_action in ("safety", "keep"):
        sugg = None if j.correct_action == "safety" else item.draft
        return {"action": j.correct_action, "suggestion": sugg, "why": "Corrected by the reviewer."}
    return None


def same(a, b):
    return a.get("action") == b.get("action") and \
        (a.get("suggestion") or "").strip().lower() == (b.get("suggestion") or "").strip().lower()


def build_pairs(batch=None):
    qs = Judgment.objects.filter(skipped=False).select_related("item", "reviewer")
    if batch:
        qs = qs.filter(item__batch=batch)
    pairs = []
    for j in qs:
        chosen = chosen_for(j)
        if not chosen:
            continue
        row = {"style_profile": j.item.style_profile, "style_examples": j.item.style_examples,
               "recent_thread": j.item.recent_thread, "draft": j.item.draft}
        for i, c in enumerate(j.item.candidates):
            if i == j.choice or same(c, chosen):
                continue
            pairs.append({
                "prompt": chat_messages(row),
                "chosen": [{"role": "assistant", "content": answer(chosen["action"], chosen["suggestion"], chosen["why"])}],
                "rejected": [{"role": "assistant", "content": answer(c.get("action"), c.get("suggestion"), c.get("why", ""))}],
                "meta": {"item": j.item.pk, "batch": j.item.batch, "reviewer": j.reviewer.username,
                         "rejected_model": c.get("model"), "notes": j.notes},
            })
    return pairs
