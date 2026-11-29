#!/bin/sh
set -e
python manage.py migrate --noinput
if [ "$SOFTLY_CREATE_DEMO" = "1" ]; then
  python manage.py create_demo
fi
exec "$@"
