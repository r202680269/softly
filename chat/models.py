from django.conf import settings
from django.db import models


class Couple(models.Model):
    name = models.CharField(max_length=100)
    members = models.ManyToManyField(settings.AUTH_USER_MODEL, related_name="couples")
    created = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.name

    def partner_of(self, user):
        return self.members.exclude(pk=user.pk).first()


class Profile(models.Model):
    """How this person writes. Later filled in by the style extractor."""
    user = models.OneToOneField(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="profile")
    display_name = models.CharField(max_length=60, blank=True)
    style_profile = models.TextField(blank=True, help_text="e.g. lowercase, uses 🥲, calls partner jae")
    style_examples = models.TextField(blank=True, help_text="One real message per line, written at your kindest.")
    suggestions_on = models.BooleanField(default=True)

    def __str__(self):
        return self.display_name or self.user.username

    def examples_list(self):
        return [line.strip() for line in self.style_examples.splitlines() if line.strip()][:8]


class Message(models.Model):
    couple = models.ForeignKey(Couple, on_delete=models.CASCADE, related_name="messages")
    sender = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)
    text = models.TextField()
    created = models.DateTimeField(auto_now_add=True)
    read_at = models.DateTimeField(null=True, blank=True)   # when the partner saw it
    hearted = models.BooleanField(default=False)            # partner reacted with a heart

    class Meta:
        ordering = ["created", "id"]


class Suggestion(models.Model):
    """Every suggestion and what the writer did with it: the feedback log for DPO."""
    OUTCOMES = [("pending", "pending"), ("sent_original", "sent original"),
                ("sent_suggestion", "sent suggestion"), ("edited", "edited"), ("cancelled", "cancelled")]
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)
    couple = models.ForeignKey(Couple, on_delete=models.CASCADE)
    draft = models.TextField()
    action = models.CharField(max_length=10)
    suggestion = models.TextField(blank=True)
    why = models.TextField(blank=True)
    outcome = models.CharField(max_length=20, choices=OUTCOMES, default="pending")
    final_text = models.TextField(blank=True)
    model_name = models.CharField(max_length=60, blank=True)
    created = models.DateTimeField(auto_now_add=True)
