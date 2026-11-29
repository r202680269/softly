import json

from django.conf import settings
from django.contrib.auth.decorators import login_required
from django.http import HttpResponseBadRequest, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.utils import timezone
from django.views.decorators.http import require_POST

from .models import Couple, Message, Profile, Suggestion
from .realtime import broadcast, serialize
from .suggest import get_suggestion


def _profile(user):
    return Profile.objects.get_or_create(user=user, defaults={"display_name": user.username})[0]


def _couple_for(user, couple_id):
    return get_object_or_404(Couple, pk=couple_id, members=user)


def _name(user):
    return _profile(user).display_name or user.username


@login_required
def home(request):
    couple = request.user.couples.first()
    if couple is None:
        from review.views import is_reviewer
        if is_reviewer(request.user):
            return redirect("review:dashboard")
        return render(request, "chat/no_couple.html")
    return redirect("chat:room", couple_id=couple.pk)


@login_required
def room(request, couple_id):
    couple = _couple_for(request.user, couple_id)
    partner = couple.partner_of(request.user)
    return render(request, "chat/room.html", {
        "couple": couple, "partner_name": _name(partner) if partner else "your partner",
        "partner_id": partner.pk if partner else 0,
        "me": _profile(request.user),
    })


@login_required
def messages_api(request, couple_id):
    """History, and a catch-up after a reconnect: messages after ?after=, plus current read/heart state."""
    couple = _couple_for(request.user, couple_id)
    after = int(request.GET.get("after", 0) or 0)
    qs = couple.messages.filter(pk__gt=after).order_by("-created", "-id")[:200]
    return JsonResponse({"messages": [serialize(m) for m in reversed(qs)]})


@login_required
@require_POST
def suggest_api(request, couple_id):
    couple = _couple_for(request.user, couple_id)
    draft = (json.loads(request.body or "{}").get("text") or "").strip()
    if not draft:
        return HttpResponseBadRequest("empty")
    me = _profile(request.user)
    if not me.suggestions_on:
        return JsonResponse({"action": "keep", "suggestion": draft, "why": "", "id": None})

    thread = [("me: " if m.sender_id == request.user.pk else "partner: ") + m.text
              for m in couple.messages.order_by("-created", "-id")[:6]][::-1]
    out = get_suggestion(me, thread, draft)
    s = Suggestion.objects.create(user=request.user, couple=couple, draft=draft, action=out["action"],
                                  suggestion=out.get("suggestion") or "", why=out.get("why", ""),
                                  model_name="" if out.get("offline") else settings.SOFTLY_MODEL)
    return JsonResponse({**out, "id": s.pk})


@login_required
@require_POST
def send_api(request, couple_id):
    couple = _couple_for(request.user, couple_id)
    data = json.loads(request.body or "{}")
    text = (data.get("text") or "").strip()
    outcome = data.get("outcome") or "sent_original"
    if not text and outcome != "cancelled":
        return HttpResponseBadRequest("empty")

    sid = data.get("suggestion_id")
    if sid:
        s = Suggestion.objects.filter(pk=sid, user=request.user).first()
        if s:
            s.outcome, s.final_text = outcome, text
            s.save(update_fields=["outcome", "final_text"])
    if outcome == "cancelled":
        return JsonResponse({"ok": True})

    m = Message.objects.create(couple=couple, sender=request.user, text=text)
    data = serialize(m)
    broadcast(couple.pk, {"type": "message", "message": data})   # instant delivery to both screens
    return JsonResponse({"ok": True, "message": data})


@login_required
def profile(request):
    me = _profile(request.user)
    saved = False
    if request.method == "POST":
        me.display_name = request.POST.get("display_name", "").strip()[:60]
        me.style_profile = request.POST.get("style_profile", "").strip()
        me.style_examples = request.POST.get("style_examples", "").strip()
        me.suggestions_on = request.POST.get("suggestions_on") == "on"
        me.save()
        saved = True
    return render(request, "chat/profile.html", {"me": me, "saved": saved})
