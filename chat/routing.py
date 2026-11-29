from django.urls import path
from . import consumers

websocket_urlpatterns = [path("ws/c/<int:couple_id>/", consumers.ChatConsumer.as_asgi())]
