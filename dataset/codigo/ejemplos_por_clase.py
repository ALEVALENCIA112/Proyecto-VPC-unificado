# =====================================================================
# Cargar el dataset y mostrar una imagen de ejemplo por cada clase
# con sus dimensiones y canales de color (usa os, cv2, numpy y matplotlib)
#
# USO: uv run --with opencv-python --with matplotlib ejemplos_por_clase.py
# =====================================================================

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

CARPETA = r"C:\Users\mcaja\OneDrive\Escritorio\ProyectoVC_def\Metodos_Transportes\Dataset_Final\todas"
CLASES = ["bus", "cohete", "jeep", "tractor"]

# ---- 1. Cargar el dataset: lista de imágenes de cada clase ----
archivos = sorted(os.listdir(CARPETA))
dataset = {c: [a for a in archivos if a.startswith(c + "_")] for c in CLASES}
for c in CLASES:
    print(f"{c}: {len(dataset[c])} imágenes")

# ---- 2. Mostrar la primera imagen de cada clase ----
fig, axs = plt.subplots(1, len(CLASES), figsize=(14, 4))
for ax, c in zip(axs, CLASES):
    nombre = dataset[c][0]
    img = cv2.imread(os.path.join(CARPETA, nombre), cv2.IMREAD_UNCHANGED)  # tal como está guardada

    alto, ancho = img.shape[:2]
    canales = 1 if img.ndim == 2 else img.shape[2]

    if canales == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)   # OpenCV lee en BGR, matplotlib usa RGB
        tipo = "RGB"
        ax.imshow(img)
    else:
        tipo = "escala de grises"
        ax.imshow(img, cmap="gray")

    print(f"{nombre}: {ancho} x {alto} px, {canales} canal(es) ({tipo}), tipo de dato {img.dtype}")
    ax.set_title(f"{c}\n{ancho} x {alto} px · {canales} canales ({tipo})", fontsize=10)
    ax.axis("off")

plt.suptitle("Una imagen de ejemplo por clase")
plt.tight_layout()
plt.show()
