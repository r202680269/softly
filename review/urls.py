from django.urls import path
from . import views

app_name = "review"
urlpatterns = [
    path("", views.dashboard, name="dashboard"),
    path("export/", views.export, name="export"),
    path("batch/<str:batch>/next/", views.next_item, name="next"),
    path("item/<int:pk>/", views.item, name="item"),
]
