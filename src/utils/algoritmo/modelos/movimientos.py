"""
DETECTOR DE MOVIMIENTOS para cartas de PRECIO_MINIMO o más.

El precio exacto a pocos días es casi ruido (lo demostró la tabla de regresión), pero los movimientos
GRANDES sí dejan pistas (lo demostró el detector de subidones). Así que se cambia la pregunta:

    ¿subirá más de un X % en los próximos N días?   -> modelo "sube"
    ¿bajará más de un X % en los próximos N días?   -> modelo "baja"

Se prueban varios X (UMBRALES_MOVIMIENTO) para ver cuál tiene sentido: con un umbral bajo pasa a menudo
pero es poco útil; con uno alto es muy útil pero tan raro que cuesta aprenderlo.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .. import config
from ..validacion import fecha_limite

PARAMETROS = dict(
    n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=100,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    is_unbalance=True, random_state=config.SEMILLA, verbose=-1,
)


def etiqueta(tabla, direccion, umbral, h=config.MOVIMIENTO_HORIZONTE):
    """1 si sube (o baja) más del umbral en h días; 0 si no; NaN si aún no se sabe."""
    cambio = np.exp(tabla[f'objetivo_{h}']) - 1                     # en tanto por uno: 0.25 = +25 %
    si = cambio >= umbral if direccion == 'sube' else cambio <= -umbral
    return si.astype('float32').where(tabla[f'objetivo_{h}'].notna())


def separar(tabla, origen, y, h=config.MOVIMIENTO_HORIZONTE):
    """Entrenamiento: días cuyo futuro se conocía en el origen. Examen: todos los días desde el origen."""
    train = (tabla['fecha'] <= fecha_limite(tabla['fecha'], origen, h)) & y.notna()
    test = (tabla['fecha'] >= origen) & y.notna()
    return train, test


def evaluar(y, prob):
    y = np.asarray(y)
    orden = np.argsort(-prob)
    top1, top5 = orden[:max(1, len(y) // 100)], orden[:max(1, len(y) // 20)]
    return {
        'casos_examen': int(len(y)),
        'pasa_de_verdad_%': round(float(y.mean() * 100), 2),
        'auc': round(float(roc_auc_score(y, prob)), 3) if 0 < y.mean() < 1 else np.nan,
        'precision_top1_%': round(float(y[top1].mean() * 100), 1),
        'precision_top5_%': round(float(y[top5].mean() * 100), 1),
    }


def explorar(tabla, columnas_x, origen):
    """Entrena y evalúa 'sube' y 'baja' para cada umbral. Devuelve (tabla de resultados, modelos)."""
    filas, modelos = [], {}
    for umbral in config.UMBRALES_MOVIMIENTO:
        for direccion in ('sube', 'baja'):
            y = etiqueta(tabla, direccion, umbral)
            m_tr, m_te = separar(tabla, origen, y)
            if y[m_tr].sum() < 20:
                print(f'  {direccion} {umbral:.0%}: muy pocos casos para aprender, se salta')
                continue
            modelo = lgb.LGBMClassifier(**PARAMETROS).fit(tabla.loc[m_tr, columnas_x], y[m_tr])
            prob = modelo.predict_proba(tabla.loc[m_te, columnas_x])[:, 1]
            # Referencia: ¿sabe el modelo algo más que "las cartas nerviosas se mueven más"?
            vol = tabla.loc[m_te, 'volatilidad_30d'].fillna(0).to_numpy()
            filas.append({'umbral': f'{umbral:.0%}', 'direccion': direccion,
                          'pasa_en_train_%': round(float(y[m_tr].mean() * 100), 2),
                          **evaluar(y[m_te], prob),
                          'auc_solo_volatilidad': round(float(roc_auc_score(y[m_te], vol)), 3)})
            modelos[(direccion, umbral)] = modelo
            print(f'  {direccion} más de un {umbral:.0%} en {config.MOVIMIENTO_HORIZONTE} días: listo')
    return pd.DataFrame(filas).set_index(['umbral', 'direccion']), modelos


def importancias(modelo, columnas_x):
    imp = pd.Series(modelo.booster_.feature_importance('gain'), index=columnas_x)
    return (imp / imp.sum() * 100).sort_values(ascending=False).round(2)
