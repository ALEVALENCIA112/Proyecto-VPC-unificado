# =====================================================================
# UNIVERSIDAD POLITÉCNICA SALESIANA - Visión por Computador
# Integrantes: Emily Ortega, Antony Cajamarca
# Tema: Sacar de una carpeta las imágenes con problemas de contraste
#
# Miramos el histograma con la media (brillo) y la desviación (contraste):
#   - Histograma a la IZQUIERDA  -> SUBEXPUESTA (oscura)
#   - Histograma a la DERECHA    -> SOBREEXPUESTA (clara)
#   - Histograma ESTRECHO al centro -> BAJO CONTRASTE (medio)
#   - Histograma repartido (rectángulo) -> buena, NO se guarda
#
# USO: cambia CARPETA y ejecuta:  python seleccion_contraste.py
# Necesita: pip install numpy pillow pandas
# =====================================================================

import os
import shutil
import numpy as np
import pandas as pd
from PIL import Image

# ---- Carpeta a revisar y carpeta donde se guardan las seleccionadas ----
CARPETA = r"C:\Users\mcaja\OneDrive\Escritorio\Transportes\school_bus"
SALIDA = CARPETA + "_seleccionadas"          # crea: ...\Transportes\school_bus_seleccionadas

# ---- Límites (súbelos o bájalos para sacar más o menos imágenes) ----
LIMITE_OSCURA = 70     # media menor a esto  -> subexpuesta
LIMITE_CLARA = 140     # media mayor a esto  -> sobreexpuesta
LIMITE_DESV = 50       # desviación menor a esto -> bajo contraste

EXTENSIONES = (".jpg", ".jpeg", ".png")


# ---- Media y desviación (función de la práctica) ----
def miStat(P):
    media = np.sum(P) / P.size
    desviacion = np.sqrt(np.sum((P - media) ** 2) / P.size)
    return media, desviacion


# ---- Leer imagen en gris 0..255 (promedio de R, G y B) ----
def leer_gris(ruta):
    I = np.asarray(Image.open(ruta).convert("RGB"), dtype=float)
    return (I[:, :, 0] + I[:, :, 1] + I[:, :, 2]) / 3


# ---- Buscar las imágenes de la carpeta (también en subcarpetas) ----
rutas = []
for raiz, _, archivos in os.walk(CARPETA):
    for a in archivos:
        if a.lower().endswith(EXTENSIONES):
            rutas.append(os.path.join(raiz, a))
print("Imágenes en la carpeta:", len(rutas))

# ---- Crear carpetas de salida ----
shutil.rmtree(SALIDA, ignore_errors=True)
for grupo in ["Subexpuesta", "Sobreexpuesta", "Bajo contraste"]:
    os.makedirs(os.path.join(SALIDA, grupo))

# ---- Revisar cada imagen y copiar las que tienen problema ----
filas = []
for i, ruta in enumerate(rutas, start=1):
    try:
        media, desv = miStat(leer_gris(ruta))
    except Exception:
        print("No se pudo leer:", os.path.basename(ruta))
        continue

    if media < LIMITE_OSCURA:
        grupo = "Subexpuesta"
    elif media > LIMITE_CLARA:
        grupo = "Sobreexpuesta"
    elif desv < LIMITE_DESV:
        grupo = "Bajo contraste"
    else:
        grupo = "Buena (descartada)"

    if grupo != "Buena (descartada)":
        shutil.copy(ruta, os.path.join(SALIDA, grupo, os.path.basename(ruta)))

    filas.append({"archivo": os.path.basename(ruta), "grupo": grupo,
                  "media": round(media, 1), "desviacion": round(desv, 1)})
    if i % 100 == 0:
        print(f"  revisadas {i} de {len(rutas)}")   # para ver que avanza

# ---- Resultado ----
tabla = pd.DataFrame(filas)
print(tabla["grupo"].value_counts())
tabla.to_csv(os.path.join(SALIDA, "clasificacion.csv"), index=False)
print("\nImágenes guardadas en:", os.path.abspath(SALIDA))

