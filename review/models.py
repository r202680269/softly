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
