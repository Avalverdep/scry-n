from django.http import Http404, JsonResponse
from django.shortcuts import render

from cartas.models import Carta
from cartas.servicios import prediccion


def bienvenida(request):
    return render(request, 'cartas/bienvenida.html')


def carta(request):
    return render(request, 'cartas/carta.html')


def api_buscar(request):
    """/api/buscar?q=sheol -> nombres para el autocompletado"""
    return JsonResponse({'nombres': prediccion.buscar_nombres(request.GET.get('q', ''))})


def api_impresiones(request):
    """/api/impresiones?nombre=Sheoldred, the Apocalypse -> sus impresiones (miniaturas)"""
    nombre = request.GET.get('nombre', '')
    return JsonResponse({'nombre': nombre, 'impresiones': prediccion.impresiones(nombre)})


def api_ficha(request, carta_id):
    """/api/carta/<id>?acabado=foil -> datos, imagen, historial y predicción"""
    try:
        return JsonResponse(prediccion.ficha(carta_id, request.GET.get('acabado')))
    except Carta.DoesNotExist:
        raise Http404('No existe esa carta')
