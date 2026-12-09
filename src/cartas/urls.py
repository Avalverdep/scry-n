from django.urls import path

from cartas import views

urlpatterns = [
    path('', views.bienvenida, name='bienvenida'),
    path('carta/', views.carta, name='carta'),
    path('api/buscar', views.api_buscar, name='api_buscar'),
    path('api/impresiones', views.api_impresiones, name='api_impresiones'),
    path('api/carta/<uuid:carta_id>', views.api_ficha, name='api_ficha'),
]
