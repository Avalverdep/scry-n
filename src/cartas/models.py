from django.db import models


class Carta(models.Model):
    """Una impresión concreta de una carta: Sheoldred del set DMU en inglés es una fila distinta a la de otro set."""
    scryfall_id = models.UUIDField(primary_key=True)
    oracle_id = models.UUIDField(null=True, blank=True)
    nombre = models.CharField(max_length=300, db_index=True)
    set_codigo = models.CharField(max_length=10, db_index=True)
    set_nombre = models.CharField(max_length=200)
    numero = models.CharField(max_length=20)
    rareza = models.CharField(max_length=20)
    idioma = models.CharField(max_length=5)
    fecha_salida = models.DateField(null=True, blank=True)
    datos = models.JSONField()
    actualizada = models.DateTimeField(auto_now=True)

    class Meta:
        indexes = [models.Index(fields=['set_codigo', 'numero'])]

    def __str__(self):
        return f'{self.nombre} ({self.set_codigo.upper()} #{self.numero})'


class Precio(models.Model):
    """El precio de una carta un día concreto, según una fuente."""
    FUENTES = [
        ('scryfall', 'Scryfall'),
        ('mtgjson', 'MTGJSON (Cardmarket)'),
    ]

    carta = models.ForeignKey(Carta, on_delete=models.CASCADE, related_name='precios')
    fecha = models.DateField(db_index=True)
    fuente = models.CharField(max_length=10, choices=FUENTES)
    eur = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    eur_foil = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    eur_etched = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    usd = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    usd_foil = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=['carta', 'fecha', 'fuente'], name='precio_unico_por_dia'),
        ]

    def __str__(self):
        return f'{self.carta.nombre} · {self.fecha} · {self.eur} €'

class CartaColeccion(models.Model):
    carta = models.ForeignKey(Carta, on_delete=models.PROTECT, related_name='en_coleccion')
    caja = models.CharField(max_length=100)
    acabado = models.CharField(max_length=30)
    cantidad = models.PositiveIntegerField(default=1)
    precio_compra = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    estado = models.CharField(max_length=30, blank=True)
    idioma = models.CharField(max_length=5, blank=True)
    fecha_alta = models.DateField(null=True, blank=True)

def __str__(self):
    return f'{self.cantidad}x {self.carta.nombre} [{self.acabado}] - {self.caja}'