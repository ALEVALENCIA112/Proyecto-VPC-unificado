
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from time import perf_counter
import sys

# ELEGIR CLASE
clase = sys.argv[1] if len(sys.argv) > 1 else "jeep"

carpetas = {
    "jeep": Path("dataset/jeep"),
    "school_bus": Path("data/bus"),
    "tractor": Path("dataset/tractor"),
    "space_shuttle": Path("dataset/space_shuttle")
}

if clase not in carpetas:
    raise ValueError(f"Clase no reconocida: {clase}")

carpeta = carpetas[clase]
salida = Path("resultados/challenge_1") / clase
salida.mkdir(parents=True, exist_ok=True)

imagenes = sorted(
    p for p in carpeta.rglob("*")
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
)

if not imagenes:
    raise ValueError(f"No se encontraron imágenes en {carpeta}")

# CONVERSIÓN PROPIA
def convertir_numpy(imagen):
    R = imagen[:, :, 0].astype(float)
    G = imagen[:, :, 1].astype(float)
    B = imagen[:, :, 2].astype(float)

    gris = 0.299 * R + 0.587 * G + 0.114 * B
    return np.clip(np.rint(gris), 0, 255).astype(np.uint8)


resultados = []

for ruta in imagenes:

    imagen_bgr = cv2.imread(str(ruta))

    if imagen_bgr is None:
        print("Imagen inválida:", ruta)
        continue

    imagen_rgb = cv2.cvtColor(
        imagen_bgr, cv2.COLOR_BGR2RGB
    )

    # NUMPY
    inicio = perf_counter()
    gris_numpy = convertir_numpy(imagen_rgb)
    tiempo_numpy = (perf_counter() - inicio) * 1000

    # OPENCV
    inicio = perf_counter()
    gris_opencv = cv2.cvtColor(
        imagen_rgb, cv2.COLOR_RGB2GRAY
    )
    tiempo_opencv = (perf_counter() - inicio) * 1000

    diferencia = np.abs(
        gris_numpy.astype(np.int16) -
        gris_opencv.astype(np.int16)
    )

    resultados.append({
        "clase": clase,
        "imagen": ruta.name,
        "categoria": ruta.parent.name,
        "error_mae": np.mean(diferencia),
        "error_maximo": np.max(diferencia),
        "tiempo_numpy_ms": tiempo_numpy,
        "tiempo_opencv_ms": tiempo_opencv
    })

# GUARDAR CSV
tabla = pd.DataFrame(resultados)

if tabla.empty:
    raise ValueError("No se pudo procesar ninguna imagen")

tabla.to_csv(
    salida / "metricas.csv",
    index=False
)

# RESUMEN
columnas = [
    "error_mae",
    "error_maximo",
    "tiempo_numpy_ms",
    "tiempo_opencv_ms"
]

resumen = tabla[columnas].agg(
    ["mean", "std", "min", "max"]
)

resumen.to_csv(salida / "resumen.csv")

print("Clase:", clase)
print("Imágenes procesadas:", len(tabla))
print()
print(resumen.round(6))

# COMPARACIÓN VISUAL
ejemplo = imagenes[0]
imagen = cv2.imread(str(ejemplo))
imagen = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)

gris_numpy = convertir_numpy(imagen)
gris_opencv = cv2.cvtColor(
    imagen, cv2.COLOR_RGB2GRAY
)

fig, ax = plt.subplots(1, 3, figsize=(12, 4))

ax[0].imshow(imagen)
ax[0].set_title("RGB")

ax[1].imshow(gris_numpy, cmap="gray", vmin=0, vmax=255)
ax[1].set_title("NumPy")

ax[2].imshow(gris_opencv, cmap="gray", vmin=0, vmax=255)
ax[2].set_title("OpenCV")

for a in ax:
    a.axis("off")

plt.tight_layout()
plt.savefig(
    salida / "comparacion.png",
    dpi=150
)
plt.close()

print()
print("Resultados guardados en:", salida)