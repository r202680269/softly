"""Create a reviewer account:  python manage.py create_reviewer dr_kim"""
import secrets

from django.contrib.auth.models import Group, User
from django.core.management.base import BaseCommand


class Command(BaseCommand):
    help = "Create (or update) a reviewer login for the Review page"

    def add_arguments(self, parser):
        parser.add_argument("username")
        parser.add_argument("--password", default=None, help="leave out to generate one")

    def handle(self, username, password, **opts):
        password = password or secrets.token_urlsafe(9)
        user, created = User.objects.get_or_create(username=username)
        user.set_password(password)
        user.save()
        user.groups.add(Group.objects.get_or_create(name="reviewers")[0])
        verb = "Created" if created else "Updated"
        self.stdout.write(self.style.SUCCESS(f"{verb} reviewer '{username}' with password: {password}"))
