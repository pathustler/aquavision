from django.urls import path
from . import views


urlpatterns = [
    path("", views.home, name="home"),
     path(
        "api/flood-assessment/",
        views.flood_assessment, name="flood_assessment"
    ),
]

