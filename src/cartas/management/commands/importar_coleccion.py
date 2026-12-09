"""python manage.py importar_coleccion src/data/coleccion_magic_limpia.csv --reemplazar"""
from django.core.management.base import BaseCommand

from cartas.servicios.coleccion import importar_coleccion


class Command(BaseCommand):
    help = 'Importa tu colección de ManaBox (CSV) a la base de datos'

    def add_arguments(self, parser):
        parser.add_argument('csv', help='Ruta al CSV de la colección')
        parser.add_argument('--reemplazar', action='store_true', help='Borrar la colección anterior antes de importar')

    def handle(self, *args, **o):
        resumen = importar_coleccion(o['csv'], reemplazar=o['reemplazar'], aviso=self.stdout.write)
        self.stdout.write(self.style.SUCCESS(f"Hecho: {resumen['importadas']} filas importadas, "
                                             f"{resumen['saltadas']} saltadas"))
