"""
DETECTOR DE SUBIDONES para cartas baratas (entre PRECIO_BULK_MINIMO y PRECIO_MINIMO).

Las cartas baratas están "dormidas" casi siempre y de vez en cuando pegan un salto (la comunidad las
descubre, entran en un mazo de Commander, salen en un torneo...). La pregunta no es "¿cuánto valdrá?"
sino "¿va a pegar un salto?": CLASIFICACIÓN, sí o no.

    subidón = en los próximos SUBIDON_HORIZONTE días sube más de un SUBIDON_PCT y más de SUBIDON_EUR €

Como los subidones son raros (como los morosos de los préstamos), se mide con AUC y con
"precisión en el top 1 %": de las cartas que el modelo ve más probables, ¿cuántas subieron de verdad?
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .. import config

PARAMETROS = dict(
    n_estimators=400,
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=100,
    subsample=0.8, subsample_freq=1,
    colsample_bytree=0.8,
    is_unbalance=True,          # hay muchos más "no" que "sí": que no se limite a decir siempre "no"
    random_state=config.SEMILLA,
    verbose=-1,
)


def etiqueta(tabla, h=config.SUBIDON_HORIZONTE):
    """1 si en h días sube más de SUBIDON_PCT y más de SUBIDON_EUR; 0 si no; NaN si aún no se sabe."""
    hoy = np.exp(tabla['log_precio'])
    cambio = tabla[f'objetivo_{h}']
    futuro = hoy * np.exp(cambio)
    sube = ((futuro / hoy - 1) >= config.SUBIDON_PCT) & ((futuro - hoy) >= config.SUBIDON_EUR)
    return sube.astype('float32').where(cambio.notna())


def separar(tabla, origen, h=config.SUBIDON_HORIZONTE):
    """
    Entrenamiento: días cuyo futuro (t + h) ya se conocía en el origen.
    Examen: TODOS los días desde el origen cuyo futuro se conoce (varios días de partida, no uno solo:
    los subidones son raros y con un único día habría poquísimos para medir).
    """
    from ..validacion import fecha_limite
    y = etiqueta(tabla, h)
    train = tabla[(tabla['fecha'] <= fecha_limite(tabla['fecha'], origen, h)) & y.notna()]
    test = tabla[(tabla['fecha'] >= origen) & y.notna()]
    return train, y.loc[train.index], test, y.loc[test.index]


def entrenar(X, y):
    return lgb.LGBMClassifier(**PARAMETROS).fit(X, y)


def evaluar(modelo, X, y):
    prob = modelo.predict_proba(X)[:, 1]
    vol = X['volatilidad_30d'].fillna(0).to_numpy()
    n_top = max(1, int(len(y) * 0.01))
    top = np.argsort(-prob)[:n_top]
    return {
        'casos_examen': int(len(y)),
        'subidones_reales_%': round(float(y.mean() * 100), 2),
        'auc': round(float(roc_auc_score(y, prob)), 3) if 0 < y.mean() < 1 else np.nan,
        'precision_top1_%': round(float(np.asarray(y)[top].mean() * 100), 1),
        # referencia: ¿sabe más que "las cartas nerviosas saltan más"?
        'auc_solo_volatilidad': round(float(roc_auc_score(y, vol)), 3) if 0 < y.mean() < 1 else np.nan,
    }


def importancias(modelo, columnas_x):
    imp = pd.Series(modelo.booster_.feature_importance('gain'), index=columnas_x)
    return (imp / imp.sum() * 100).sort_values(ascending=False).round(2)
