"""Turn expert judgments into DPO preference pairs (conversational format for TRL).

Several reviewers can judge the same item. By default ("consensus") their choices are combined per
item: each reviewer's vote counts by their weight (ReviewerProfile, default 1.0), the winning answer
is used only if it has at least `min_share` of the weight, and disputed items are left out, so two
reviewers can never teach the model opposite things. mode="all" keeps every reviewer's pairs.
"""
import collections

from softly_prompts import answer, chat_messages

from .models import Judgment, ReviewerProfile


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


def key(a):
    return (a.get("action"), (a.get("suggestion") or "").strip().lower())


def same(a, b):
    return key(a) == key(b)


def reviewer_weights(overrides=None):
    w = {p.user.username: p.weight for p in ReviewerProfile.objects.select_related("user")}
    w.update(overrides or {})
    return w


def _judgments(batch, exclude):
    qs = Judgment.objects.filter(skipped=False).select_related("item", "reviewer")
    if batch:
        qs = qs.filter(item__batch=batch)
    if exclude:
        qs = qs.exclude(reviewer__username__in=exclude)
    return qs


def _pairs_for(item, chosen, skip_index, meta):
    row = {"style_profile": item.style_profile, "style_examples": item.style_examples,
           "recent_thread": item.recent_thread, "draft": item.draft}
    out = []
    for i, c in enumerate(item.candidates):
        if i == skip_index or same(c, chosen):
            continue
        out.append({
            "prompt": chat_messages(row),
            "chosen": [{"role": "assistant", "content": answer(chosen["action"], chosen["suggestion"], chosen["why"])}],
            "rejected": [{"role": "assistant", "content": answer(c.get("action"), c.get("suggestion"), c.get("why", ""))}],
            "meta": {**meta, "item": item.pk, "batch": item.batch, "rejected_model": c.get("model")},
        })
    return out


def item_votes(judgments, weights):
    """Group usable judgments by item: {item: {key: {"weight", "chosen", "reviewers"}}}."""
    by_item = collections.defaultdict(dict)
    for j in judgments:
        chosen = chosen_for(j)
        w = weights.get(j.reviewer.username, 1.0)
        if not chosen or w <= 0:
            continue
        v = by_item[j.item].setdefault(key(chosen), {"weight": 0.0, "chosen": chosen, "reviewers": []})
        v["weight"] += w
        v["reviewers"].append(j.reviewer.username)
    return by_item


def consensus(votes):
    """(winning vote, share of the weight, number of reviewers) for one item's votes."""
    total = sum(v["weight"] for v in votes.values())
    best = max(votes.values(), key=lambda v: v["weight"])
    n = sum(len(v["reviewers"]) for v in votes.values())
    return best, best["weight"] / total, n


def build_report(batch=None, mode="consensus", min_share=0.6, min_reviewers=1, weights=None, exclude=()):
    """Return (pairs, report). report = {"used", "disputed", "too_few"} lists of item ids."""
    weights = reviewer_weights(weights)
    js = list(_judgments(batch, exclude))
    pairs, report = [], {"used": [], "disputed": [], "too_few": []}
    if mode == "all":
        for j in js:
            chosen = chosen_for(j)
            if chosen and weights.get(j.reviewer.username, 1.0) > 0:
                pairs += _pairs_for(j.item, chosen, j.choice, {"reviewer": j.reviewer.username, "notes": j.notes})
        return pairs, report
    for item, votes in item_votes(js, weights).items():
        best, share, n = consensus(votes)
        if n < min_reviewers:
            report["too_few"].append(item.pk)
            continue
        if share < min_share:
            report["disputed"].append(item.pk)
            continue
        report["used"].append(item.pk)
        pairs += _pairs_for(item, best["chosen"], None,
                            {"reviewers": sorted(best["reviewers"]), "agreement": round(share, 2),
                             "judged_by": n})
    return pairs, report


def build_pairs(batch=None, **kw):
    return build_report(batch, **kw)[0]
