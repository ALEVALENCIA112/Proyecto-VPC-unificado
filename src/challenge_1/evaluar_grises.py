
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from time import perf_counter

# CARPETAS
carpeta = Path("data/bus")
salida = Path("resultados/challenge_1")
salida.mkdir(parents=True, exist_ok=True)

# BUSCAR IMÁGENES
imagenes = sorted([
    p for p in carpeta.rglob("*")
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
])

# CONVERSIÓN PROPIA
def convertir_grises_numpy(imagen):
    R = imagen[:, :, 0].astype(float)
    G = imagen[:, :, 1].astype(float)
    B = imagen[:, :, 2].astype(float)

    gris = 0.299 * R + 0.587 * G + 0.114 * B

    return np.clip(np.rint(gris), 0, 255).astype(np.uint8)


# PROCESAR DATASET
resultados = []

for ruta in imagenes:
    imagen_bgr = cv2.imread(str(ruta))

    if imagen_bgr is None:
        print("No se pudo leer:", ruta)
        continue

    imagen_rgb = cv2.cvtColor(
        imagen_bgr, cv2.COLOR_BGR2RGB
    )

    # NUMPY
    inicio = perf_counter()
    gris_numpy = convertir_grises_numpy(imagen_rgb)
    tiempo_numpy = perf_counter() - inicio

    # OPENCV
    inicio = perf_counter()
    gris_opencv = cv2.cvtColor(
        imagen_rgb, cv2.COLOR_RGB2GRAY
    )
    tiempo_opencv = perf_counter() - inicio

    diferencia = np.abs(
        gris_numpy.astype(float) -
        gris_opencv.astype(float)
    )

    resultados.append({
        "imagen": ruta.name,
        "error_mae": np.mean(diferencia),
        "error_maximo": np.max(diferencia),
        "tiempo_numpy_ms": tiempo_numpy * 1000,
        "tiempo_opencv_ms": tiempo_opencv * 1000
    })

# GUARDAR RESULTADOS
tabla = pd.DataFrame(resultados)

if tabla.empty:
    raise ValueError("No se procesó ninguna imagen")

tabla.to_csv(
    salida / "metricas_grises.csv",
    index=False
)

# RESUMEN
resumen = tabla[
    ["error_mae", "error_maximo",
     "tiempo_numpy_ms", "tiempo_opencv_ms"]
].agg(["mean", "std", "min", "max"])

print("Imágenes procesadas:", len(tabla))
print()
print(resumen.round(6))

resumen.to_csv(salida / "resumen_grises.csv")

# GRÁFICA DE TIEMPOS PROMEDIO
promedios = [
    tabla["tiempo_numpy_ms"].mean(),
    tabla["tiempo_opencv_ms"].mean()
]

plt.figure(figsize=(7, 4))
plt.bar(["NumPy", "OpenCV"], promedios)
plt.ylabel("Tiempo promedio (ms)")
plt.title("Comparación de tiempos de procesamiento")
plt.tight_layout()

plt.savefig(
    salida / "comparacion_tiempos.png",
    dpi=150
)
plt.close()

# GRÁFICA DE ERRORES
plt.figure(figsize=(10, 4))
plt.plot(tabla["error_mae"].to_numpy())
plt.xlabel("Índice de imagen")
plt.ylabel("Error absoluto promedio")
plt.title("Diferencia entre NumPy y OpenCV")
plt.tight_layout()

plt.savefig(
    salida / "comparacion_errores.png",
    dpi=150
)
plt.close()

# MEJOR Y PEOR COINCIDENCIA
mejor = tabla.loc[tabla["error_mae"].idxmin()]
peor = tabla.loc[tabla["error_mae"].idxmax()]

print()
print("Menor error:", mejor["imagen"], mejor["error_mae"])
print("Mayor error:", peor["imagen"], peor["error_mae"])
print("Resultados guardados en:", salida)