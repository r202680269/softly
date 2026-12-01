from django.conf import settings
from django.db import models


class ReviewItem(models.Model):
    """One draft with 2-4 candidate suggestions, for an expert to judge."""
    batch = models.CharField(max_length=60, db_index=True)
    source_id = models.CharField(max_length=60, blank=True)
    style_profile = models.TextField(blank=True)
    style_examples = models.JSONField(default=list, blank=True)
    recent_thread = models.JSONField(default=list, blank=True)
    draft = models.TextField()
    candidates = models.JSONField(default=list)  # [{model, action, suggestion, why}]
    # Optional known answer, used to check reviewers (they can't tell which items have one).
    gold_action = models.CharField(max_length=10, blank=True)
    created = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["id"]

    def __str__(self):
        return f"{self.batch} #{self.pk}: {self.draft[:40]}"


class Judgment(models.Model):
    ACTIONS = [("keep", "keep"), ("rewrite", "rewrite"), ("pause", "pause"), ("safety", "safety")]
    item = models.ForeignKey(ReviewItem, on_delete=models.CASCADE, related_name="judgments")
    reviewer = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)
    choice = models.IntegerField(null=True, blank=True)        # index into item.candidates; None = wrote own
    written_text = models.TextField(blank=True)                # reviewer's own version
    correct_action = models.CharField(max_length=10, choices=ACTIONS, blank=True)
    notes = models.TextField(blank=True)
    skipped = models.BooleanField(default=False)
    created = models.DateTimeField(auto_now=True)

    class Meta:
        unique_together = [("item", "reviewer")]


class ReviewerProfile(models.Model):
    """How much a reviewer's choices count in the exported training pairs.

    1.0 = normal, 2.0 = counts double (e.g. a senior therapist), 0 = ignored (e.g. a trial reviewer).
    """
    user = models.OneToOneField(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="review_profile")
    weight = models.FloatField(default=1.0)
    note = models.CharField(max_length=200, blank=True)

    def __str__(self):
        return f"{self.user.username} (weight {self.weight})"
