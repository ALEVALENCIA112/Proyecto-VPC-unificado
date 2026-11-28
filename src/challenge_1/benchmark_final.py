
import cv2
import numpy as np
import pandas as pd

from pathlib import Path
from time import perf_counter

carpeta = Path("data/dataset_final")
salida = Path("resultados/challenge_1/final")
salida.mkdir(parents=True, exist_ok=True)

repeticiones = 30

imagenes = sorted(
    p for p in carpeta.rglob("*")
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
)

def convertir_numpy(imagen):
    R = imagen[:, :, 0].astype(float)
    G = imagen[:, :, 1].astype(float)
    B = imagen[:, :, 2].astype(float)

    gris = 0.299 * R + 0.587 * G + 0.114 * B
    return np.clip(np.rint(gris), 0, 255).astype(np.uint8)

def convertir_opencv(imagen):
    return cv2.cvtColor(imagen, cv2.COLOR_RGB2GRAY)

resultados = []

for ruta in imagenes:
    imagen = cv2.imread(str(ruta))

    if imagen is None:
        continue

    imagen = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)

    # Calentamiento
    for _ in range(5):
        convertir_numpy(imagen)
        convertir_opencv(imagen)

    tiempos_numpy = []
    tiempos_opencv = []

    for i in range(repeticiones):
        # Alternar el orden para reducir sesgos
        if i % 2 == 0:
            metodos = [
                ("numpy", convertir_numpy),
                ("opencv", convertir_opencv)
            ]
        else:
            metodos = [
                ("opencv", convertir_opencv),
                ("numpy", convertir_numpy)
            ]

        for nombre, funcion in metodos:
            inicio = perf_counter()
            resultado = funcion(imagen)
            tiempo = (perf_counter() - inicio) * 1000

            if nombre == "numpy":
                tiempos_numpy.append(tiempo)
            else:
                tiempos_opencv.append(tiempo)

    resultados.append({
    "clase": ruta.parent.name,
    "imagen": ruta.name,
    "numpy_mediana_ms": np.median(tiempos_numpy),
    "opencv_mediana_ms": np.median(tiempos_opencv),
    "numpy_desviacion_ms": np.std(tiempos_numpy),
    "opencv_desviacion_ms": np.std(tiempos_opencv)
    })

tabla = pd.DataFrame(resultados)

if tabla.empty:
    raise ValueError("No se procesaron imágenes")

tabla.to_csv(
    salida / "benchmark_grises.csv",
    index=False
)

numpy_ms = tabla["numpy_mediana_ms"].mean()
opencv_ms = tabla["opencv_mediana_ms"].mean()

print("Imágenes:", len(tabla))
print("Repeticiones por imagen:", repeticiones)
print("NumPy promedio de medianas:", round(numpy_ms, 6), "ms")
print("OpenCV promedio de medianas:", round(opencv_ms, 6), "ms")
print("Factor de velocidad:", round(numpy_ms / opencv_ms, 2))
print()
print(tabla.describe().round(6))
print()
print("Archivo guardado:", salida / "benchmark_grises.csv")
