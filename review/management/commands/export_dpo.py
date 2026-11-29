"""Write expert choices as DPO pairs:  python manage.py export_dpo --out data/dpo_round1.jsonl [--batch round1]"""
import collections
import json

from django.core.management.base import BaseCommand

from review.export import build_pairs


class Command(BaseCommand):
    help = "Export reviewer judgments as DPO preference pairs (JSONL)"

    def add_arguments(self, parser):
        parser.add_argument("--out", default="data/dpo_round1.jsonl")
        parser.add_argument("--batch", default=None)

    def handle(self, out, batch, **opts):
        pairs = build_pairs(batch)
        with open(out, "w", encoding="utf-8") as f:
            for p in pairs:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        by_reviewer = collections.Counter(p["meta"]["reviewer"] for p in pairs)
        self.stdout.write(self.style.SUCCESS(f"Wrote {len(pairs)} pairs to {out}  {dict(by_reviewer)}"))
