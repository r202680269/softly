"""Load review items made by tools/make_candidates.py.

  python manage.py import_review_batch data/review_round1.jsonl --batch round1

A row may carry "gold_action" (keep/rewrite/pause/safety): a check item whose answer is known.
Reviewers can't tell it apart; review_stats reports how often each reviewer gets these right.
"""
import json

from django.core.management.base import BaseCommand, CommandError

from review.models import ReviewItem
from softly_heldout import is_held_out


class Command(BaseCommand):
    help = "Import a JSONL file of drafts with candidate suggestions into a review batch"

    def add_arguments(self, parser):
        parser.add_argument("path")
        parser.add_argument("--batch", required=True)

    def handle(self, path, batch, **opts):
        if is_held_out(path):
            raise CommandError(f"Refusing {path}: eval_set*/dev_set* files are held out, never review items.")
        made = skipped = 0
        try:
            lines = open(path, encoding="utf-8").read().splitlines()
        except OSError as e:
            raise CommandError(str(e))
        for line in lines:
            if not line.strip():
                continue
            row = json.loads(line)
            cands = row.get("candidates") or []
            if not row.get("draft") or len(cands) < 2:
                skipped += 1
                continue
            ReviewItem.objects.create(
                batch=batch, source_id=str(row.get("id") or ""), style_profile=row.get("style_profile") or "",
                style_examples=row.get("style_examples") or [], recent_thread=row.get("recent_thread") or [],
                draft=row["draft"], candidates=cands[:4], gold_action=row.get("gold_action") or "")
            made += 1
        self.stdout.write(self.style.SUCCESS(f"Imported {made} items into batch '{batch}' (skipped {skipped})."))
