
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

# RUTAS
carpeta = Path("data/bus")
salida = Path("resultados/challenge_1")
tabla = pd.read_csv(salida / "metricas_grises.csv")

# IDENTIFICAR CASOS
mejor = tabla.loc[tabla["error_mae"].idxmin()]
peor = tabla.loc[tabla["error_mae"].idxmax()]

mediana = tabla["error_mae"].median()
indice = (tabla["error_mae"] - mediana).abs().idxmin()
tipico = tabla.loc[indice]

casos = [
    ("Mejor caso", mejor),
    ("Caso típico", tipico),
    ("Peor caso", peor)
]

# FUNCIÓN PROPIA
def convertir_grises(imagen):
    R = imagen[:, :, 0].astype(float)
    G = imagen[:, :, 1].astype(float)
    B = imagen[:, :, 2].astype(float)

    gris = 0.299 * R + 0.587 * G + 0.114 * B

    return np.clip(np.rint(gris), 0, 255).astype(np.uint8)

# CREAR COMPARACIÓN
fig, ax = plt.subplots(3, 4, figsize=(14, 11))

for i, (nombre, caso) in enumerate(casos):

    rutas = list(carpeta.rglob(caso["imagen"]))

    if not rutas:
        raise FileNotFoundError(caso["imagen"])

    imagen_bgr = cv2.imread(str(rutas[0]))
    imagen = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB)

    gris_numpy = convertir_grises(imagen)
    gris_opencv = cv2.cvtColor(
        imagen, cv2.COLOR_RGB2GRAY
    )

    diferencia = np.abs(
        gris_numpy.astype(np.int16) -
        gris_opencv.astype(np.int16)
    )

    ax[i, 0].imshow(imagen)
    ax[i, 0].set_title("Original RGB")

    ax[i, 1].imshow(
        gris_numpy, cmap="gray", vmin=0, vmax=255
    )
    ax[i, 1].set_title("NumPy")

    ax[i, 2].imshow(
        gris_opencv, cmap="gray", vmin=0, vmax=255
    )
    ax[i, 2].set_title("OpenCV")

    ax[i, 3].imshow(
        diferencia, cmap="gray", vmin=0, vmax=1
    )
    ax[i, 3].set_title("Diferencias (0 o 1)")

    ax[i, 0].set_ylabel(
        f"{nombre}\n{caso['imagen']}\nMAE: {caso['error_mae']:.6f}"
    )

    for j in range(4):
        ax[i, j].set_xticks([])
        ax[i, j].set_yticks([])

plt.suptitle("Challenge 1 - Comparación de casos", fontsize=16)
plt.tight_layout()

plt.savefig(
    salida / "mejor_tipico_peor.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()

print("Mejor caso:", mejor["imagen"])
print("Caso típico:", tipico["imagen"])
print("Peor caso:", peor["imagen"])
print("Gráfico guardado correctamente")
