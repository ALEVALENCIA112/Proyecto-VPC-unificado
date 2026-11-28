import cv2
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

origen = Path("data/dataset_final")
salida = Path("resultados/challenge_1/final")

clases = [
    "school_bus",
    "jeep",
    "tractor",
    "space_shuttle"
]

def convertir_numpy(rgb):
    r = rgb[:, :, 0].astype(float)
    g = rgb[:, :, 1].astype(float)
    b = rgb[:, :, 2].astype(float)

    gris = 0.299 * r + 0.587 * g + 0.114 * b

    return np.clip(np.rint(gris), 0, 255).astype(np.uint8)


fig, axes = plt.subplots(4, 3, figsize=(11, 14))

for fila, clase in enumerate(clases):

    imagenes = sorted((origen / clase).glob("*.jpg"))

    if not imagenes:
        raise ValueError(f"No hay imágenes de {clase}")

    ruta = imagenes[len(imagenes) // 2]

    bgr = cv2.imread(str(ruta))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    gris_numpy = convertir_numpy(rgb)
    gris_opencv = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    axes[fila, 0].imshow(rgb)
    axes[fila, 1].imshow(gris_numpy, cmap="gray", vmin=0, vmax=255)
    axes[fila, 2].imshow(gris_opencv, cmap="gray", vmin=0, vmax=255)

    for columna in range(3):
        axes[fila, columna].axis("off")

    axes[fila, 0].set_ylabel(
        clase.replace("_", " ").title(),
        fontsize=12
    )

for columna, titulo in enumerate(["Original", "NumPy", "OpenCV"]):
    axes[0, columna].set_title(titulo, fontsize=14)

plt.suptitle(
    "Challenge 1 - Conversión RGB a escala de grises",
    fontsize=16
)
plt.tight_layout()
plt.savefig(
    salida / "comparacion_visual_final.png",
    dpi=150,
    bbox_inches="tight"
)
plt.close()

print("Comparación visual generada correctamente")
