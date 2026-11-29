from django.contrib import admin
from .models import Couple, Message, Profile, Suggestion


@admin.register(Suggestion)
class SuggestionAdmin(admin.ModelAdmin):
    list_display = ("created", "user", "action", "outcome", "draft", "suggestion")
    list_filter = ("action", "outcome")
    search_fields = ("draft", "suggestion", "final_text")


admin.site.register(Couple)
admin.site.register(Profile)
admin.site.register(Message)
