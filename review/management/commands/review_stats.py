"""How each reviewer is doing, so you can decide whose choices to trust more.

  python manage.py review_stats [--batch round1] [--disputed]

For each reviewer:
  done / skipped     how many items they judged or skipped
  check items        right answers on items with a known answer (gold_action)
  agrees w/ others   on items others also judged: how often their answer matches the others' majority
  same action        the same, counting only the action (keep/rewrite/pause/safety)
"""
import collections

from django.core.management.base import BaseCommand

from review.export import _judgments, chosen_for, consensus, item_votes, key, reviewer_weights
from review.models import Judgment


class Command(BaseCommand):
    help = "Per-reviewer quality: check-item accuracy and agreement with other reviewers"

    def add_arguments(self, parser):
        parser.add_argument("--batch", default=None)
        parser.add_argument("--disputed", action="store_true", help="list items where reviewers disagree")

    def handle(self, batch, disputed, **opts):
        weights = reviewer_weights()
        qs = Judgment.objects.select_related("item", "reviewer")
        if batch:
            qs = qs.filter(item__batch=batch)
        by_item = collections.defaultdict(list)
        stats = collections.defaultdict(collections.Counter)
        for j in qs:
            s = stats[j.reviewer.username]
            if j.skipped:
                s["skipped"] += 1
                continue
            c = chosen_for(j)
            if not c:
                continue
            s["done"] += 1
            by_item[j.item_id].append((j.reviewer.username, c))
            if j.item.gold_action:
                s["gold"] += 1
                s["gold_ok"] += c["action"] == j.item.gold_action

        for answers in by_item.values():
            for user, c in answers:
                others = [(u, o) for u, o in answers if u != user]
                if not others:
                    continue
                tally = collections.Counter()
                acts = collections.Counter()
                for u, o in others:
                    tally[key(o)] += weights.get(u, 1.0)
                    acts[o["action"]] += weights.get(u, 1.0)
                s = stats[user]
                s["shared"] += 1
                s["agree"] += key(c) == tally.most_common(1)[0][0]
                s["agree_action"] += c["action"] == acts.most_common(1)[0][0]

        pct = lambda a, b: f"{a}/{b} = {a / b:.0%}" if b else "-"
        self.stdout.write(f"{'reviewer':16s} {'weight':>6s} {'done':>5s} {'skip':>5s}  {'check items':16s} "
                          f"{'agrees w/ others':18s} {'same action':16s}")
        for user in sorted(stats):
            s = stats[user]
            self.stdout.write(f"{user:16s} {weights.get(user, 1.0):6.1f} {s['done']:5d} {s['skipped']:5d}  "
                              f"{pct(s['gold_ok'], s['gold']):16s} {pct(s['agree'], s['shared']):18s} "
                              f"{pct(s['agree_action'], s['shared']):16s}")

        if disputed:
            self.stdout.write("\nItems where the top answer has under 60% of the weight:")
            for item, votes in item_votes(_judgments(batch, ()), weights).items():
                best, share, n = consensus(votes)
                if share < 0.6:
                    self.stdout.write(f"  #{item.pk} ({n} reviewers, top {share:.0%}): {item.draft[:70]}")
                    for v in votes.values():
                        c = v["chosen"]
                        self.stdout.write(f"      {', '.join(v['reviewers'])}: {c['action']} "
                                          f"{(c['suggestion'] or '')[:60]}")
