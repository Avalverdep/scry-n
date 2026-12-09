"""
LightGBM: un solo modelo para TODAS las cartas, con la serie convertida en columnas + datos fijos.
Un modelo por horizonte, y para cada uno tres versiones (cuantiles 10 %, 50 % y 90 %):
el del 50 % es la predicción; el del 10 % y el del 90 % dan el rango "entre X y Y".
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

from .. import config

CUANTILES = [0.1, 0.5, 0.9]

PARAMETROS = dict(
    n_estimators=400,
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=200,     # hojas con muchas filas: con datos tan ruidosos, evita memorizar
    subsample=0.8, subsample_freq=1,
    colsample_bytree=0.8,
    random_state=config.SEMILLA,
    verbose=-1,
)


def entrenar(train, columnas_x, horizonte):
    """Devuelve {cuantil: modelo} para ese horizonte."""
    from ..validacion import filas_train
    filas = filas_train(train, horizonte)
    X, y = filas[columnas_x], filas[f'objetivo_{horizonte}']
    modelos = {}
    for q in CUANTILES:
        m = lgb.LGBMRegressor(objective='quantile', alpha=q, **PARAMETROS)
        modelos[q] = m.fit(X, y)
    return modelos


def predecir(modelos, tabla, columnas_x):
    """Devuelve {cuantil: array de log-cambios}. Ordena los cuantiles para que bajo <= medio <= alto."""
    preds = np.column_stack([modelos[q].predict(tabla[columnas_x]) for q in CUANTILES])
    preds.sort(axis=1)
    return dict(zip(CUANTILES, preds.T))


def importancias(modelos_por_horizonte, columnas_x):
    """
    Qué features pesan más, sumando la "ganancia" de cada una en el modelo del 50 % de cada horizonte.
    Responde a: ¿influyen la rareza, la demanda en Commander, la Reserved List...?
    """
    total = pd.Series(0.0, index=columnas_x)
    for modelos in modelos_por_horizonte.values():
        total += pd.Series(modelos[0.5].booster_.feature_importance('gain'), index=columnas_x)
    return (total / total.sum() * 100).sort_values(ascending=False).round(2)
