from django.urls import path
from . import views

urlpatterns = [
    path('rumortitle/', views.match),
    path('news/', views.judge),
    path('a/', views.showcontent),
    path('dashboard/', views.dashboard, name='dashboard'),
    path('train/', views.train_model, name='train'),
    path('api/search-suggestions/', views.search_suggestions, name='search_suggestions'),
    path('api/search-history/', views.search_history_api, name='search_history'),
    path('api/dashboard-data/', views.dashboard_data, name='dashboard_data'),
]
