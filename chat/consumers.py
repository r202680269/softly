"""WebSocket: live messages, read receipts, typing, presence and heart reactions."""
from channels.db import database_sync_to_async
from channels.generic.websocket import AsyncJsonWebsocketConsumer
from django.utils import timezone

from .models import Couple, Message
from .realtime import group_name, hm


class ChatConsumer(AsyncJsonWebsocketConsumer):
    async def connect(self):
        self.user = self.scope["user"]
        self.couple_id = self.scope["url_route"]["kwargs"]["couple_id"]
        if not self.user.is_authenticated or not await self._is_member():
            await self.close(code=4403)
            return
        self.group = group_name(self.couple_id)
        await self.channel_layer.group_add(self.group, self.channel_name)
        await self.accept()
        # tell the partner we're here, and ask them to say whether they are
        await self._send_group({"type": "presence", "user_id": self.user.pk, "online": True, "ask": True})

    async def disconnect(self, code):
        if hasattr(self, "group"):
            await self._send_group({"type": "presence", "user_id": self.user.pk, "online": False})
            await self.channel_layer.group_discard(self.group, self.channel_name)

    async def receive_json(self, content, **kwargs):
        kind = content.get("type")
        if kind == "typing":
            await self._send_group({"type": "typing", "user_id": self.user.pk, "typing": bool(content.get("typing"))})
        elif kind == "here":
            await self._send_group({"type": "presence", "user_id": self.user.pk, "online": True})
        elif kind == "read":
            up_to = int(content.get("up_to") or 0)
            at = await self._mark_read(up_to)
            if at:
                await self._send_group({"type": "read", "reader_id": self.user.pk, "up_to": up_to, "at": hm(at)})
        elif kind == "heart":
            result = await self._toggle_heart(int(content.get("id") or 0))
            if result is not None:
                await self._send_group({"type": "heart", "id": result[0], "hearted": result[1]})

    async def relay(self, event):
        await self.send_json(event["event"])

    async def _send_group(self, event):
        await self.channel_layer.group_send(self.group, {"type": "relay", "event": event})

    @database_sync_to_async
    def _is_member(self):
        return Couple.objects.filter(pk=self.couple_id, members=self.user).exists()

    @database_sync_to_async
    def _mark_read(self, up_to):
        now = timezone.now()
        n = (Message.objects.filter(couple_id=self.couple_id, pk__lte=up_to, read_at__isnull=True)
             .exclude(sender=self.user).update(read_at=now))
        return now if n else None

    @database_sync_to_async
    def _toggle_heart(self, msg_id):
        m = Message.objects.filter(couple_id=self.couple_id, pk=msg_id).exclude(sender=self.user).first()
        if not m:
            return None  # you can only heart your partner's messages
        m.hearted = not m.hearted
        m.save(update_fields=["hearted"])
        return m.pk, m.hearted
