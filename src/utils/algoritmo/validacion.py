"""
PASO 3. Separar por FECHAS (nunca al azar) y medir.

    |------- entrenamiento -------| origen |------ test (DIAS_TEST días) ------|
Desde el día 'origen' se predice el futuro y se compara con lo que pasó de verdad.
Si se mezclara al azar, el modelo vería el futuro al entrenar y los resultados serían mentira.
"""
import numpy as np
import pandas as pd

from . import config


def fecha_origen(fechas):
    """El último día que se puede usar: el que va justo antes de los DIAS_TEST días de examen."""
    fechas = pd.DatetimeIndex(sorted(pd.unique(fechas)))
    return fechas[-config.DIAS_TEST - 1]


def separar_por_fecha(tabla):
    """
    train: filas hasta el origen. Ojo: con horizonte h, una fila del día t mira el precio de t+h,
           así que para entrenar el horizonte h solo valen las filas con t + h <= origen (ver filas_train).
    test:  las filas del día origen (desde ahí se predice).
    """
    origen = fecha_origen(tabla['fecha'])
    return tabla[tabla['fecha'] <= origen], tabla[tabla['fecha'] == origen]


def fecha_limite(fechas, origen, h):
    """
    Último día cuyo objetivo a h días ya se conocía en el origen. Se cuenta en DÍAS CON MERCADO (filas),
    no en días de calendario: como quitamos los días congelados, '7 días' son 7 filas de la serie.
    """
    fechas = pd.DatetimeIndex(sorted(pd.unique(fechas)))
    pos = fechas.get_loc(origen)
    return fechas[pos - h] if pos - h >= 0 else fechas[0] - pd.Timedelta(days=1)


def filas_train(train, h):
    limite = fecha_limite(train['fecha'], train['fecha'].max(), h)
    filas = train[train['fecha'] <= limite]
    return filas.dropna(subset=[f'objetivo_{h}'])


def metricas(real_log, pred_log, precio_hoy):
    """
    En euros y en porcentaje, para poder explicarlas en la defensa:
      mae_eur:            media de |precio real - precio predicho|
      error_pct_mediano:  mediana de |real - predicho| / real
      acierto_direccion:  % de veces que acierta si sube o baja. Solo cuenta las cartas que se movieron más
                          de un 1 % y en las que el modelo se mojó (predijo algún cambio). El ingenuo nunca
                          se moja, así que para él sale vacío.
    """
    real_log, pred_log, precio_hoy = map(np.asarray, (real_log, pred_log, precio_hoy))
    real = precio_hoy * np.exp(real_log)
    pred = precio_hoy * np.exp(pred_log)
    cuenta = (np.abs(real_log) > 0.01) & (np.abs(pred_log) > 1e-4)
    direccion = np.mean(np.sign(real_log[cuenta]) == np.sign(pred_log[cuenta])) * 100 if cuenta.any() else np.nan
    return {
        'mae_eur': float(np.mean(np.abs(real - pred))),
        'error_pct_mediano': float(np.median(np.abs(real - pred) / real) * 100),
        'acierto_direccion': float(direccion),
    }
