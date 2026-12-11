"""The one prompt format used everywhere: the app, training, candidates and evaluation.

If you change RULES or the message format, retrain: a model must see at inference
exactly what it saw in training.
"""
import json

RULES = """You help one partner rewrite a text message so it is kind and de-escalating
while still sounding exactly like them.

Choose an action:
- keep: the draft is already kind (affectionate teasing and casual swearing are fine). suggestion = the draft, unchanged.
- rewrite: harsh, sarcastic, blaming or contemptuous. Write a kinder version.
- pause: the draft would end the conversation or the relationship in anger: telling the partner to leave, get lost or not come back; breaking up or saying they're done with them; "I hate you"; shouting in capitals; or shutting the partner out ("leave me alone", "don't text me"). No threat of harm. Suggest a short message asking for a break, with a time to talk, in their voice.
  Insults, sarcasm or contempt in the middle of a fight, without any of these, are rewrite, not pause.
- safety: any threat (of violence, of breaking or throwing out the partner's things, of locking them out, of public humiliation or spreading rumours), control (tracking, phone checks, cutting the partner off from friends or family), pressure after a no, or self-harm hints. suggestion = null. Never soften these into a nicer threat.

Rewrite rules:
1. Keep the meaning and the need. Never drop a complaint, a boundary, a refusal or a denial.
2. Keep the voice: casing, slang, emoji habits, pet names, punctuation quirks. Copy the style examples.
3. At most about 15-20 words longer than the draft.
4. Remove criticism of character, contempt, sarcasm, defensiveness, 'always/never', insults and swearing aimed at the partner.
5. Prefer a feeling plus a concrete request.
6. No therapy-speak, no lectures, no apologies the writer did not mean.
7. Never make the message more manipulative or guilt-inducing.

Return JSON: {"action": ..., "suggestion": ..., "why": "<one short sentence>"}"""

ACTIONS = ("keep", "rewrite", "pause", "safety")

SCHEMA = {"type": "object", "properties": {
    "action": {"type": "string", "enum": list(ACTIONS)},
    "suggestion": {"type": ["string", "null"]}, "why": {"type": "string"}},
    "required": ["action", "suggestion", "why"]}


def user_message(style_profile, style_examples, recent_thread, draft):
    return json.dumps({
        "style_profile": style_profile or "",
        "style_examples": list(style_examples or [])[:8],
        "recent_thread": list(recent_thread or [])[-6:],
        "draft": draft,
    }, ensure_ascii=False)


def answer(action, suggestion, why):
    if action == "safety":
        suggestion = None
    return json.dumps({"action": action, "suggestion": suggestion, "why": why or ""}, ensure_ascii=False)


def chat_messages(row):
    """A data row -> the system + user messages the model sees."""
    return [{"role": "system", "content": RULES},
            {"role": "user", "content": user_message(row.get("style_profile"), row.get("style_examples"),
                                                     row.get("recent_thread"), row["draft"])}]
