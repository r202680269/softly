from django.contrib import admin
from .models import Judgment, ReviewerProfile, ReviewItem


@admin.register(ReviewItem)
class ReviewItemAdmin(admin.ModelAdmin):
    list_display = ("id", "batch", "gold_action", "draft")
    list_filter = ("batch",)
    search_fields = ("draft",)


@admin.register(Judgment)
class JudgmentAdmin(admin.ModelAdmin):
    list_display = ("item", "reviewer", "choice", "correct_action", "skipped", "created")
    list_filter = ("reviewer", "correct_action", "skipped", "item__batch")
    search_fields = ("written_text", "notes")


@admin.register(ReviewerProfile)
class ReviewerProfileAdmin(admin.ModelAdmin):
    list_display = ("user", "weight", "note")
    list_editable = ("weight",)
