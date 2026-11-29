from django.contrib import admin
from .models import Judgment, ReviewItem


@admin.register(ReviewItem)
class ReviewItemAdmin(admin.ModelAdmin):
    list_display = ("id", "batch", "draft")
    list_filter = ("batch",)
    search_fields = ("draft",)


@admin.register(Judgment)
class JudgmentAdmin(admin.ModelAdmin):
    list_display = ("item", "reviewer", "choice", "correct_action", "skipped", "created")
    list_filter = ("reviewer", "correct_action", "skipped", "item__batch")
    search_fields = ("written_text", "notes")
