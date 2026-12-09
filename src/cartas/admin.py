from django.contrib import admin

from .models import Carta, Precio

from django.contrib import admin, messages
from django.shortcuts import redirect
from django.urls import path, reverse

from cartas.servicios.scryfall import actualizar_diario


class PrecioEnLinea(admin.TabularInline):
    """El historial de precios aparece dentro de la ficha de cada carta."""
    model = Precio
    extra = 0
    ordering = ['-fecha']
    fields = ['fecha', 'fuente', 'eur', 'eur_foil', 'usd']
    readonly_fields = fields


@admin.register(Carta)
class CartaAdmin(admin.ModelAdmin):

    change_list_template = 'admin/cartas/precio/change_list.html'

    def get_urls(self):
        propias = [path('actualizar/', self.admin_site.admin_view(self.actualizar_hoy),
                        name='cartas_precio_actualizar')]
        return propias + super().get_urls()

    def actualizar_hoy(self, request):
        if request.method == 'POST':
            try:
                r = actualizar_diario(aviso=lambda *args: None)
                messages.success(request, f"Precios actualizados: {r['cartas']:,} cartas, "
                                          f"{r['con_precio']:,} con precio el {r['fecha']}")
            except Exception as e:
                messages.error(request, f'Error al actualizar: {e}')
        return redirect(reverse('admin:cartas_precio_changelist'))
    
    list_display = ['nombre', 'set_codigo', 'numero', 'rareza', 'idioma', 'actualizada']
    list_filter = ['rareza', 'idioma']
    search_fields = ['nombre', 'set_codigo']
    inlines = [PrecioEnLinea]


@admin.register(Precio)
class PrecioAdmin(admin.ModelAdmin):
    list_display = ['carta', 'fecha', 'fuente', 'eur', 'eur_foil']
    list_filter = ['fuente', 'fecha']
    search_fields = ['carta__nombre']
    raw_id_fields = ['carta']
# Register your models here.
