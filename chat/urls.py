from django.urls import path
from . import views

app_name = "chat"
urlpatterns = [
    path("", views.home, name="home"),
    path("profile/", views.profile, name="profile"),
    path("c/<int:couple_id>/", views.room, name="room"),
    path("c/<int:couple_id>/messages/", views.messages_api, name="messages"),
    path("c/<int:couple_id>/suggest/", views.suggest_api, name="suggest"),
    path("c/<int:couple_id>/send/", views.send_api, name="send"),
]
