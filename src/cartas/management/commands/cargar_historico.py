"""
python manage.py cargar_historico --descargar          -> baja AllPrices y AllIdentifiers de MTGJSON y carga ~90 días
python manage.py cargar_historico --solo-coleccion     -> lo mismo pero solo para tus cartas (mucho más ligero)
"""
from django.conf import settings
from django.core.management.base import BaseCommand

from cartas.servicios import mtgjson


class Command(BaseCommand):
    help = 'Carga el histórico de precios (~90 días) de MTGJSON. Se ejecuta una vez.'

    def add_arguments(self, parser):
        parser.add_argument('--descargar', action='store_true', help='Descargar los archivos de MTGJSON')
        parser.add_argument('--precios', default=None, help='Ruta a AllPrices.json.gz')
        parser.add_argument('--identificadores', default=None, help='Ruta a AllIdentifiers.json.gz')
        parser.add_argument('--solo-coleccion', action='store_true', help='Solo las cartas de tu colección')

    def handle(self, *args, **o):
        carpeta = settings.CARPETA_DESCARGAS
        if o['descargar']:
            self.stdout.write('Descargando archivos de MTGJSON (son grandes, paciencia)...')
            precios = mtgjson.descargar('AllPrices.json.gz')
            identificadores = mtgjson.descargar('AllIdentifiers.json.gz')
        else:
            precios = o['precios'] or carpeta / 'AllPrices.json.gz'
            identificadores = o['identificadores'] or carpeta / 'AllIdentifiers.json.gz'
        resumen = mtgjson.cargar_historico(precios, identificadores, solo_coleccion=o['solo_coleccion'],
                                           aviso=self.stdout.write)
        self.stdout.write(self.style.SUCCESS(
            f"Hecho: {resumen['filas_precio']:,} precios diarios de {resumen['cartas']:,} cartas"))
