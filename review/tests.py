import json
from io import StringIO

from django.contrib.auth.models import User
from django.core.management import call_command
from django.test import TestCase

from review.export import build_report
from review.models import Judgment, ReviewerProfile, ReviewItem

CANDS = [{"model": "a", "action": "rewrite", "suggestion": "kind one", "why": ""},
         {"model": "b", "action": "rewrite", "suggestion": "harsh one", "why": ""},
         {"model": "c", "action": "keep", "suggestion": "draft", "why": ""}]


class MultiReviewerTests(TestCase):
    def setUp(self):
        self.item = ReviewItem.objects.create(batch="b1", draft="draft", candidates=CANDS)
        self.u = {n: User.objects.create(username=n) for n in ("amina", "bo", "cy")}

    def judge(self, name, choice, item=None):
        Judgment.objects.create(item=item or self.item, reviewer=self.u[name], choice=choice)

    def test_reviewers_are_kept_separate(self):
        self.judge("amina", 0)
        self.judge("bo", 1)
        self.assertEqual(Judgment.objects.filter(item=self.item).count(), 2)

    def test_majority_wins_and_never_contradicts(self):
        self.judge("amina", 0); self.judge("bo", 0); self.judge("cy", 1)
        pairs, rep = build_report(min_share=0.6)
        self.assertEqual(rep["used"], [self.item.pk])
        chosen = {json.loads(p["chosen"][0]["content"])["suggestion"] for p in pairs}
        self.assertEqual(chosen, {"kind one"})  # no pair teaches "harsh one" as better

    def test_tie_is_left_out(self):
        self.judge("amina", 0); self.judge("bo", 1)
        pairs, rep = build_report()
        self.assertEqual((pairs, rep["disputed"]), ([], [self.item.pk]))

    def test_weight_breaks_tie(self):
        ReviewerProfile.objects.create(user=self.u["amina"], weight=2.0)
        self.judge("amina", 0); self.judge("bo", 1)
        pairs, rep = build_report()
        self.assertEqual(rep["used"], [self.item.pk])
        self.assertEqual(json.loads(pairs[0]["chosen"][0]["content"])["suggestion"], "kind one")

    def test_weight_zero_and_exclude_ignore_a_reviewer(self):
        self.judge("bo", 1)
        self.assertEqual(build_report(weights={"bo": 0})[0], [])
        self.assertEqual(build_report(exclude=["bo"])[0], [])

    def test_min_reviewers(self):
        self.judge("amina", 0)
        self.assertEqual(build_report(min_reviewers=2)[1]["too_few"], [self.item.pk])

    def test_stats_report_check_items(self):
        gold = ReviewItem.objects.create(batch="b1", draft="d2", candidates=CANDS, gold_action="keep")
        self.judge("amina", 2, gold); self.judge("bo", 0, gold)
        out = StringIO()
        call_command("review_stats", stdout=out)
        text = out.getvalue()
        self.assertIn("1/1 = 100%", text.split("amina")[1].splitlines()[0])
        self.assertIn("0/1 = 0%", text.split("bo")[1].splitlines()[0])
