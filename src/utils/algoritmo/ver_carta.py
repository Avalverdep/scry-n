"""
Mirar qué opina el modelo de una carta concreta (para comprobar casos como "esta infrecuente ha subido 4 €"):

    python -m algoritmo.ver_carta "Sheoldred, the Apocalypse"
    python -m algoritmo.ver_carta "sheoldred" --set dmu
    python -m algoritmo.ver_carta "sheoldred" --acabado foil     (solo la versión foil)

Usa los Parquet exportados y los modelos ya entrenados. Enseña sus últimos precios, sus señales y la predicción.
"""
import argparse

import numpy as np
import pandas as pd

from . import config, datos, features
from .predecir import predecir, _sin_dias_congelados


def main(nombre, set_codigo=None, hace=0, solo_acabado=None):
    cartas = pd.read_parquet(config.CARPETA_DATOS / 'cartas.parquet')
    candidatas = cartas[cartas['nombre'].str.contains(nombre, case=False, regex=False)]
    if set_codigo:
        candidatas = candidatas[candidatas['set_codigo'].str.lower() == set_codigo.lower()]
    if candidatas.empty:
        print('No encuentro ninguna carta con ese nombre.')
        return
    ids = set(candidatas['scryfall_id'])
    precios = pd.read_parquet(config.CARPETA_DATOS / 'precios.parquet',
                              filters=[('scryfall_id', 'in', list(ids))])
    precios['fecha'] = pd.to_datetime(precios['fecha'])

    for _, fila in candidatas.iterrows():
        de_esta = precios[precios['scryfall_id'] == fila['scryfall_id']]
        for acabado, p in datos.series_de_una_carta(de_esta).items():   # normal, foil, etched (las que tenga)
            if solo_acabado and acabado != solo_acabado:
                continue
            carta = fila.copy()
            carta['acabado_serie'] = acabado
            _mostrar(carta, _sin_dias_congelados(p), hace)


def _mostrar(carta, serie, hace):
    if hace:
        serie = serie.iloc[:-hace]          # la carta tal y como estaba hace N días con precio
    print(f"\n=== {carta['nombre']} ({carta['set_codigo'].upper()}, {carta['rareza']}, precio {carta['acabado_serie']}) ===")
    print(f"  {len(serie)} días con precio | hace 30 días: {serie.iloc[-31] if len(serie) > 30 else np.nan:.2f} € "
          f"| hace 7: {serie.iloc[-8] if len(serie) > 7 else np.nan:.2f} € | hoy: {serie.iloc[-1]:.2f} €")
    if len(serie) < 31:
        print('  Poco historial para predecir.')
        return
    anchas = features.features_de_series(serie.to_frame('x').astype('float32'))
    for n in ('cambio_7d', 'cambio_30d', 'pendiente_14d', 'dias_subiendo_14d', 'volatilidad_30d'):
        v = anchas[n].iloc[-1, 0]
        print(f'  {n:<20} {v:+.3f}' + ('  (~ %+.1f %%)' % (100 * (np.exp(v) - 1)) if n.startswith('cambio') else ''))
    r = predecir(serie, carta.to_dict())
    if r['tipo'] == 'precio':
        for h, v in r['predicciones'].items():
            print(f"  a {h:>2} días: {v['precio']:.2f} € (entre {v['bajo']:.2f} y {v['alto']:.2f})")
        if 'subidon' in r:
            print(f"  prob. de ESTIRÓN (+50 % en {r['subidon']['dias']} días): {r['subidon']['probabilidad']}")
        if 'movimiento' in r:
            m = r['movimiento']
            print(f"  prob. de SUBIR más de un {m['umbral']:.0%} en {m['dias']} días: {m['prob_subir']}"
                  f" | de BAJAR: {m['prob_bajar']}")
    else:
        print('  ' + str(r))


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('nombre')
    a.add_argument('--set', dest='set_codigo')
    a.add_argument('--hace', type=int, default=0, help='mirar la carta como estaba hace N días')
    a.add_argument('--acabado', choices=['normal', 'foil', 'etched'], help='solo ese acabado (por defecto, todos)')
    args = a.parse_args()
    main(args.nombre, args.set_codigo, args.hace, args.acabado)
