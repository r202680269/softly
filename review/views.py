import json
import random
from functools import wraps

from django.contrib.auth.decorators import login_required
from django.db.models import Count, Q
from django.http import HttpResponse, HttpResponseForbidden
from django.shortcuts import get_object_or_404, redirect, render
from django.utils import timezone

from viewer.views import _split

from .export import build_pairs
from .models import Judgment, ReviewItem


def is_reviewer(user):
    return user.is_authenticated and (user.is_staff or user.groups.filter(name="reviewers").exists())


def reviewer_required(view):
    @wraps(view)
    @login_required
    def wrapped(request, *args, **kwargs):
        if not is_reviewer(request.user):
            return HttpResponseForbidden("This page is for reviewers.")
        return view(request, *args, **kwargs)
    return wrapped


@reviewer_required
def dashboard(request):
    batches = (ReviewItem.objects.values("batch").annotate(
        total=Count("id"),
        mine=Count("judgments", filter=Q(judgments__reviewer=request.user)),
    ).order_by("batch"))
    rows = []
    for b in batches:
        b["pct"] = round(100 * b["mine"] / b["total"]) if b["total"] else 0
        rows.append(b)
    pairs = len(build_pairs()) if request.user.is_staff else None
    return render(request, "review/dashboard.html", {"batches": rows, "pairs": pairs})


@reviewer_required
def next_item(request, batch):
    done = Judgment.objects.filter(reviewer=request.user, item__batch=batch).values("item_id")
    item = ReviewItem.objects.filter(batch=batch).exclude(pk__in=done).first()
    if item is None:
        return render(request, "review/done.html", {"batch": batch})
    return redirect("review:item", pk=item.pk)


@reviewer_required
def item(request, pk):
    it = get_object_or_404(ReviewItem, pk=pk)
    if request.method == "POST":
        choice = request.POST.get("choice", "")
        Judgment.objects.update_or_create(item=it, reviewer=request.user, defaults={
            "choice": int(choice) if choice.isdigit() else None,
            "written_text": request.POST.get("written_text", "").strip() if choice == "own" else "",
            "correct_action": request.POST.get("correct_action", ""),
            "notes": request.POST.get("notes", "").strip(),
            "skipped": choice == "skip",
        })
        return redirect("review:next", batch=it.batch)

    # Show candidates in a random order per reviewer and hide model names, so choices aren't biased.
    order = list(range(len(it.candidates)))
    random.Random(f"{it.pk}-{request.user.pk}").shuffle(order)
    letters = "ABCD"
    cands = [{"index": i, "letter": letters[n], **it.candidates[i]} for n, i in enumerate(order)]
    total = ReviewItem.objects.filter(batch=it.batch).count()
    done = Judgment.objects.filter(reviewer=request.user, item__batch=it.batch).count()
    existing = Judgment.objects.filter(item=it, reviewer=request.user).first()
    return render(request, "review/item.html", {
        "item": it, "thread": [_split(m) for m in it.recent_thread], "cands": cands,
        "progress": f"{min(done + 1, total)} of {total}", "existing": existing,
        "actions": ["keep", "rewrite", "pause", "safety"],
    })


@reviewer_required
def export(request):
    if not request.user.is_staff:
        return HttpResponseForbidden("Only staff can export.")
    batch = request.GET.get("batch") or None
    body = "\n".join(json.dumps(p, ensure_ascii=False) for p in build_pairs(batch)) + "\n"
    name = f"dpo_{batch or 'all'}_{timezone.localdate():%Y%m%d}.jsonl"
    resp = HttpResponse(body, content_type="application/jsonl; charset=utf-8")
    resp["Content-Disposition"] = f'attachment; filename="{name}"'
    return resp
