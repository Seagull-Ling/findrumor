from django.urls import path
from . import views
from django.conf.urls import url

urlpatterns = [
    url(r'rumortitle/', views.match),
    url(r'news/', views.judge),
    url(r'a/', views.showcontent),
    url(r'dashboard/', views.dashboard, name='dashboard'),
    url(r'train/', views.train_model, name='train'),
    path('api/search-suggestions/', views.search_suggestions, name='search_suggestions'),
    path('api/search-history/', views.search_history_api, name='search_history'),
    path('api/dashboard-data/', views.dashboard_data, name='dashboard_data'),
]
