
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Buscar imágenes del dataset
carpeta = Path("data/bus")

imagenes = sorted(
    list(carpeta.rglob("*.jpg")) +
    list(carpeta.rglob("*.jpeg")) +
    list(carpeta.rglob("*.png"))
)

print("Imágenes encontradas:", len(imagenes))

if not imagenes:
    raise FileNotFoundError("No se encontraron imágenes en data/bus")

# Leer primera imagen
imagen_bgr = cv2.imread(str(imagenes[0]))
imagen_rgb = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB)

# IMPLEMENTACIÓN PROPIA CON NUMPY
R = imagen_rgb[:, :, 0].astype(float)
G = imagen_rgb[:, :, 1].astype(float)
B = imagen_rgb[:, :, 2].astype(float)

gris_propio = np.clip(
    np.rint(0.299 * R + 0.587 * G + 0.114 * B),
    0, 255
).astype(np.uint8)

# IMPLEMENTACIÓN CON OPENCV
gris_opencv = cv2.cvtColor(imagen_rgb, cv2.COLOR_RGB2GRAY)

# ERROR ABSOLUTO PROMEDIO
error = np.mean(
    np.abs(
        gris_propio.astype(float) -
        gris_opencv.astype(float)
    )
)

print("Imagen:", imagenes[0].name)
print("Dimensiones:", imagen_rgb.shape)
print("Error absoluto promedio:", error)

# MOSTRAR RESULTADOS
fig, ax = plt.subplots(1, 3, figsize=(12, 4))

ax[0].imshow(imagen_rgb)
ax[0].set_title("Imagen original RGB")

ax[1].imshow(gris_propio, cmap="gray", vmin=0, vmax=255)
ax[1].set_title("Escala de grises NumPy")

ax[2].imshow(gris_opencv, cmap="gray", vmin=0, vmax=255)
ax[2].set_title("Escala de grises OpenCV")

for a in ax:
    a.axis("off")

#plt.tight_layout()
#plt.show()

plt.tight_layout()

plt.savefig(
    "resultados/challenge_1/comparacion_grises.png",
    dpi=150,
    bbox_inches="tight"
)

print("Gráfico guardado correctamente")
plt.close()