"""
CALIBRAR: que un "12 %" signifique de verdad un 12 %.

Los detectores se entrenan con is_unbalance (para que no ignoren los casos raros) y eso INFLA sus
probabilidades: el orden es bueno (AUC, top 1 %), pero el número no es una probabilidad real.
La calibración aprende la traducción "nota del modelo -> cuántas veces pasó de verdad" con una
regresión isotónica (una escalera que solo sube: más nota, nunca menos probabilidad).

Para comprobarla sin hacer trampa: se aprende con la primera mitad de los días del examen y se mira
en la segunda mitad. Para la web, se aprende con todo el examen (son días ya pasados).
"""
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

TRAMOS = [0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50, 1.0]


def ajustar(prob, y):
    return IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1).fit(np.asarray(prob), np.asarray(y))


def aplicar(calibrador, prob):
    """prob: número o array. Sin calibrador, se devuelve tal cual."""
    if calibrador is None:
        return prob
    salida = calibrador.predict(np.atleast_1d(np.asarray(prob, dtype=float)))
    return float(salida[0]) if np.ndim(prob) == 0 else salida


def mitades(fechas):
    """Máscara de la primera mitad de los días (True) y de la segunda (False)."""
    fechas = pd.to_datetime(pd.Series(np.asarray(fechas)))
    dias = np.sort(fechas.unique())
    return (fechas <= dias[len(dias) // 2 - 1]).to_numpy()


def comprobar(prob, y, fechas):
    """
    Aprende con la 1.ª mitad de los días y compara en la 2.ª: lo que dice el modelo vs lo que pasó.
    Devuelve una tabla por tramos de probabilidad: en un modelo bien calibrado las dos columnas se parecen.
    """
    prob, y = np.asarray(prob), np.asarray(y)
    m = mitades(fechas)
    cal = ajustar(prob[m], y[m])
    p2, y2 = aplicar(cal, prob[~m]), y[~m]
    tramo = pd.cut(p2, TRAMOS, include_lowest=True)
    t = pd.DataFrame({'dice_%': p2 * 100, 'pasa_%': y2 * 100, 'tramo': tramo})
    t = t.groupby('tramo', observed=True).agg(casos=('pasa_%', 'size'), dice_media_pct=('dice_%', 'mean'),
                                              pasa_de_verdad_pct=('pasa_%', 'mean')).round(2)
    sin = pd.DataFrame({'sin calibrar: dice': [prob[~m].mean() * 100], 'pasa de verdad': [y2.mean() * 100]}).round(2)
    return t, sin
