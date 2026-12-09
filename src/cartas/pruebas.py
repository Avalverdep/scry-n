from algoritmo import datos
cartas, precios = datos.cargar()
series = datos.filtrar(datos.construir_series(precios), cartas)
congelado = (series.diff().abs() < 1e-6).mean(axis=1) * 100
print(congelado.round(1).to_string())