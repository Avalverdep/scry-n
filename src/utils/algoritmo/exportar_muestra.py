"""
train.csv y test.csv para src/data/ (lo que pide la estructura del proyecto).

    python -m algoritmo.exportar_muestra              (500 series al azar)
    python -m algoritmo.exportar_muestra --series 2000

La tabla completa de entrenamiento son 2,9 millones de filas x 112 columnas (varios GB en CSV), demasiado
para GitHub (100 MB por archivo). Esto exporta una MUESTRA de series con exactamente las mismas columnas
y la misma separación por fecha que el entrenamiento real:
  - train.csv: días anteriores al origen del examen
  - test.csv:  los últimos días (el examen), que el modelo nunca ve al entrenar
Los modelos de src/model/ se entrenaron con la tabla completa (python -m algoritmo.entrenar).
"""
import argparse

from . import config, datos, features, validacion


def main(n_series=500, semilla=config.SEMILLA):
    destino = config.SRC / 'data'
    destino.mkdir(parents=True, exist_ok=True)
    cartas, precios = datos.cargar()
    todas = datos.construir_series(precios)
    del precios
    cartas = datos.cartas_por_serie(cartas, todas)
    series = datos.filtrar(todas, cartas, muestra=n_series, semilla=semilla)
    tabla = features.construir_tabla(series, cartas, todas)
    origen = validacion.fecha_origen(tabla['fecha'])
    train, test = tabla[tabla['fecha'] < origen], tabla[tabla['fecha'] >= origen]
    train.to_csv(destino / 'train.csv', index=False, float_format='%.5g')
    test.to_csv(destino / 'test.csv', index=False, float_format='%.5g')
    for nombre, t in (('train.csv', train), ('test.csv', test)):
        mb = (destino / nombre).stat().st_size / 1e6
        print(f'  {nombre}: {len(t):,} filas x {t.shape[1]} columnas ({mb:.1f} MB)')
    print(f'  Origen del examen: {origen:%d-%m-%Y}. Guardado en {destino}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--series', type=int, default=500)
    a = p.parse_args()
    main(a.series)
