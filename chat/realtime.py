"""Helpers shared by the HTTP views and the WebSocket consumer."""
from asgiref.sync import async_to_sync
from channels.layers import get_channel_layer
from django.utils import timezone


def group_name(couple_id):
    return f"couple_{couple_id}"


def hm(dt):
    return timezone.localtime(dt).strftime("%H:%M") if dt else None


def serialize(m):
    return {"id": m.pk, "sender_id": m.sender_id, "text": m.text, "time": hm(m.created),
            "read_at": hm(m.read_at), "hearted": m.hearted}


def broadcast(couple_id, event):
    """Send an event to everyone connected to this couple's chat (call from sync code)."""
    layer = get_channel_layer()
    if layer is not None:
        async_to_sync(layer.group_send)(group_name(couple_id), {"type": "relay", "event": event})
