"""Write expert choices as DPO pairs.

  python manage.py export_dpo --out data/dpo_round1.jsonl --batch round1
  python manage.py export_dpo --min-reviewers 2 --min-share 0.67     # only items 2+ reviewers agree on
  python manage.py export_dpo --weight amina=2 --exclude trial_user   # trust one reviewer more, drop one
  python manage.py export_dpo --mode all                              # every reviewer's pairs, no merging
"""
import collections
import json

from django.core.management.base import BaseCommand, CommandError

from review.export import build_report


class Command(BaseCommand):
    help = "Export reviewer judgments as DPO preference pairs (JSONL)"

    def add_arguments(self, parser):
        parser.add_argument("--out", default="data/dpo_round1.jsonl")
        parser.add_argument("--batch", default=None)
        parser.add_argument("--mode", choices=["consensus", "all"], default="consensus")
        parser.add_argument("--min-share", type=float, default=0.6,
                            help="share of reviewer weight the winning answer needs (consensus mode)")
        parser.add_argument("--min-reviewers", type=int, default=1)
        parser.add_argument("--weight", action="append", default=[], metavar="USER=W",
                            help="override a reviewer's weight for this export (repeatable)")
        parser.add_argument("--exclude", action="append", default=[], metavar="USER")

    def handle(self, out, batch, mode, min_share, min_reviewers, weight, exclude, **opts):
        weights = {}
        for w in weight:
            user, _, val = w.partition("=")
            try:
                weights[user] = float(val)
            except ValueError:
                raise CommandError(f"--weight needs USER=NUMBER, got {w!r}")
        pairs, rep = build_report(batch, mode=mode, min_share=min_share, min_reviewers=min_reviewers,
                                  weights=weights, exclude=exclude)
        with open(out, "w", encoding="utf-8") as f:
            for p in pairs:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        self.stdout.write(self.style.SUCCESS(f"Wrote {len(pairs)} pairs to {out}"))
        if mode == "consensus":
            self.stdout.write(f"Items used: {len(rep['used'])}   disputed (left out): {len(rep['disputed'])}"
                              f"   too few reviewers: {len(rep['too_few'])}")
            if rep["disputed"]:
                self.stdout.write(f"Disputed item ids: {rep['disputed'][:30]}  (see review_stats --disputed)")
        else:
            by = collections.Counter(p["meta"]["reviewer"] for p in pairs)
            self.stdout.write(f"Pairs per reviewer: {dict(by)}")
