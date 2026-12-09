"""
python manage.py actualizar_diario                  -> descarga Scryfall de hoy y lo vuelca a la base de datos
python manage.py actualizar_diario --archivo X.json -> usa un archivo ya descargado
"""
from django.core.management.base import BaseCommand

from cartas.servicios.scryfall import actualizar_diario


class Command(BaseCommand):
    help = 'Descarga las cartas de Scryfall y guarda el precio del día'

    def add_arguments(self, parser):
        parser.add_argument('--archivo', help='JSON de Scryfall ya descargado (si no, se descarga)')
        parser.add_argument('--conservar', action='store_true', help='No borrar el JSON descargado al terminar')

    def handle(self, *args, **opciones):
        resumen = actualizar_diario(archivo=opciones['archivo'], borrar_archivo=not opciones['conservar'],
                                    aviso=self.stdout.write)
        self.stdout.write(self.style.SUCCESS(
            f"Hecho: {resumen['cartas']:,} cartas actualizadas, {resumen['con_precio']:,} con precio el {resumen['fecha']}"))
