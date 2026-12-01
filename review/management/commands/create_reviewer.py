"""Create a reviewer account:  python manage.py create_reviewer dr_kim [--weight 2 --note "family therapist"]"""
import secrets

from django.contrib.auth.models import Group, User
from django.core.management.base import BaseCommand

from review.models import ReviewerProfile


class Command(BaseCommand):
    help = "Create (or update) a reviewer login for the Review page"

    def add_arguments(self, parser):
        parser.add_argument("username")
        parser.add_argument("--password", default=None, help="leave out to generate one")
        parser.add_argument("--weight", type=float, default=None,
                            help="how much their choices count in training (default 1.0)")
        parser.add_argument("--note", default=None, help="e.g. their profession")

    def handle(self, username, password, weight, note, **opts):
        password = password or secrets.token_urlsafe(9)
        user, created = User.objects.get_or_create(username=username)
        user.set_password(password)
        user.save()
        user.groups.add(Group.objects.get_or_create(name="reviewers")[0])
        profile, _ = ReviewerProfile.objects.get_or_create(user=user)
        if weight is not None:
            profile.weight = weight
        if note is not None:
            profile.note = note
        profile.save()
        verb = "Created" if created else "Updated"
        self.stdout.write(self.style.SUCCESS(f"{verb} reviewer '{username}' (weight {profile.weight}) with password: {password}"))
