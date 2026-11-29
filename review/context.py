from .views import is_reviewer


def reviewer_flag(request):
    user = getattr(request, "user", None)
    authed = bool(user and user.is_authenticated)
    return {"is_reviewer": is_reviewer(user) if authed else False,
            "in_couple": authed and user.couples.exists()}
