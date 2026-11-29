"""Create two demo users in one couple, for local testing:  python manage.py create_demo"""
from django.contrib.auth.models import User
from django.core.management.base import BaseCommand

from chat.models import Couple, Message, Profile

PEOPLE = [
    ("jae", "Jae", "lowercase, says ngl, uses 🥲 and 💜, short messages, calls partner mina",
     "ngl i miss u today 🥲\nmina did u eat yet\nim kinda upset about earlier, can we talk tonight\nomw home 💜"),
    ("mina", "Mina", "proper punctuation, warm, light emoji 🙂, calls partner Jae",
     "Thank you for cooking tonight 🙂\nI felt a bit left out earlier. Can we plan something this weekend?\nGood luck today, Jae!"),
]


class Command(BaseCommand):
    help = "Create demo users jae and mina (password: softly-demo) in one couple"

    def handle(self, *args, **opts):
        users = []
        for username, name, style, examples in PEOPLE:
            u, created = User.objects.get_or_create(username=username)
            if created:
                u.set_password("softly-demo")
                u.save()
            Profile.objects.update_or_create(user=u, defaults={
                "display_name": name, "style_profile": style, "style_examples": examples})
            users.append(u)
        couple, _ = Couple.objects.get_or_create(name="Jae & Mina")
        couple.members.set(users)
        if not couple.messages.exists():
            Message.objects.create(couple=couple, sender=users[1], text="Running 20 minutes late, sorry! 🙂")
            Message.objects.create(couple=couple, sender=users[0], text="all good, ill grab us a table 💜")
        self.stdout.write(self.style.SUCCESS(
            "Demo ready. Log in as jae or mina, password: softly-demo (local testing only)."))
