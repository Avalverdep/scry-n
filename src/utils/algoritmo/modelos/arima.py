"""
ARIMA: un modelo POR CARTA, que solo mira su propia serie de precios (la teoría de clase).

Recordatorio de las letras:
  AR (p): "mañana se parece a los últimos p días"
  I  (d): en vez del precio, trabaja con cuánto cambia de un día a otro (d=1)
  MA (q): "corrijo según lo que me equivoqué los últimos q días"

Se trabaja con el LOGARITMO del precio, así una subida del 10 % pesa igual en una carta de 1 € que en una de 100 €.
Es lento (un ajuste por carta), así que se evalúa con una muestra de cartas, no con las 100.000.
"""
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from .. import config
from ..validacion import metricas

# Combinaciones que se prueban por carta: (p, d, q) y si lleva "deriva".
# La deriva ('t') permite una tendencia constante (sube o baja X % al día); sin ella ('n'), ARIMA con d=1
# solo puede predecir "más o menos igual que hoy". Se queda con la de menor AIC.
ORDENES = [((p, 1, q), tendencia) for p, q in [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (0, 2)]
           for tendencia in ('n', 't')]


def ajustar(serie_log):
    """
    Prueba varias combinaciones (p, d, q) y devuelve el ARIMA con menor AIC.
    El AIC premia ajustar bien a la serie, pero castiga ser complicado: evita memorizar ruido.
    """
    mejor, mejor_aic = None, np.inf
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')                 # statsmodels avisa mucho con series planas
        for orden, tendencia in ORDENES:
            try:
                ajuste = ARIMA(serie_log, order=orden, trend=tendencia).fit()
            except Exception:
                continue
            if ajuste.aic < mejor_aic:
                mejor, mejor_aic = ajuste, ajuste.aic
    return mejor


def predecir_serie(serie_log, horizontes=config.HORIZONTES):
    """
    serie_log: precios en log, del más antiguo al más reciente (sin huecos).
    Devuelve {h: log_cambio_predicho} = log(precio[t+h] / precio[t]) para cada horizonte.
    Si ARIMA no consigue ajustar, devuelve 0 (el modelo ingenuo) en vez de romperse.
    """
    serie_log = np.asarray(serie_log, dtype=float)
    ultimo = serie_log[-1]
    ajuste = ajustar(serie_log)
    if ajuste is None:
        return {h: 0.0 for h in horizontes}
    futuro = np.asarray(ajuste.forecast(steps=max(horizontes)))
    return {h: float(futuro[h - 1] - ultimo) for h in horizontes}


def evaluar_muestra(series, n_cartas=200, semilla=42, horizontes=config.HORIZONTES):
    """
    Examen de ARIMA contra el modelo ingenuo, con una muestra de cartas.

    series: DataFrame ancho (filas = fechas en orden, columnas = cartas, valores = precio en €).
    Para cada carta: se entrena con todo menos los últimos DIAS_TEST días ("corte"),
    se predice desde el corte y se compara con lo que pasó de verdad.

    Devuelve un DataFrame: filas = horizonte, columnas = métricas de ARIMA e ingenuo.
    """
    corte = len(series) - config.DIAS_TEST            # posición del último día que se puede usar para entrenar
    if corte < 30:
        raise ValueError('Muy pocos días de historial para entrenar ARIMA')

    muestra = series.columns.to_series().sample(min(n_cartas, series.shape[1]), random_state=semilla)
    filas = {h: {'real': [], 'arima': [], 'hoy': []} for h in horizontes}

    for i, carta in enumerate(muestra, 1):
        serie = series[carta]
        pasado = serie.iloc[:corte]
        if pasado.isna().any() or (pasado <= 0).any():
            continue                                    # se espera la serie ya limpia; si no, se salta
        pred = predecir_serie(np.log(pasado.values), horizontes)
        hoy = pasado.iloc[-1]
        for h in horizontes:
            real = serie.iloc[corte - 1 + h] if corte - 1 + h < len(serie) else np.nan
            if pd.notna(real) and real > 0:
                filas[h]['real'].append(np.log(real / hoy))
                filas[h]['arima'].append(pred[h])
                filas[h]['hoy'].append(hoy)
        if i % 50 == 0:
            print(f'  ARIMA: {i}/{len(muestra)} cartas')

    resultados = []
    for h in horizontes:
        real, pred, hoy = (np.array(filas[h][k]) for k in ('real', 'arima', 'hoy'))
        if len(real) == 0:
            continue
        m_arima = metricas(real, pred, hoy)
        m_ingenuo = metricas(real, np.zeros_like(real), hoy)
        resultados.append({'horizonte': h, 'cartas': len(real),
                           **{f'arima_{k}': v for k, v in m_arima.items()},
                           **{f'ingenuo_{k}': v for k, v in m_ingenuo.items()}})
    return pd.DataFrame(resultados).set_index('horizonte')
