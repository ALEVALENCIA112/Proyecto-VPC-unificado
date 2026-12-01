"""
sensibilidad_clahe.py
---------------------
Analisis de sensibilidad de hiperparametros en CLAHE sobre las 200 imagenes:
evalua 12 combinaciones de clipLimit ([1.0, 2.0, 4.0, 8.0]) y
tileGridSize ([(4, 4), (8, 8), (16, 16)]).
"""

import numpy as np
import pandas as pd

from ecualizacion import aplicar_clahe
from metricas_ecualizacion import calcular_metricas


CLIP_LIMITS_GRID = [1.0, 2.0, 4.0, 8.0]
TILE_GRIDS = [(4, 4), (8, 8), (16, 16)]


def evaluar_sensibilidad_clahe(registros):
    """Ejecuta la busqueda en rejilla de clipLimit y tileGridSize."""
    filas = []
    for tile in TILE_GRIDS:
        etiqueta_tile = f"{tile[0]}x{tile[1]}"
        for clip in CLIP_LIMITS_GRID:
            medias, desvs, entropias, gradientes, saturaciones = [], [], [], [], []
            for item in registros:
                img_clahe = aplicar_clahe(item["img"], clip_limit=clip, tile_grid=tile)
                m = calcular_metricas(img_clahe)
                medias.append(m["media"])
                desvs.append(m["desviacion"])
                entropias.append(m["entropia"])
                gradientes.append(m["gradiente_medio"])
                saturaciones.append(m["saturacion_pct"])

            filas.append(
                {
                    "clip_limit": clip,
                    "tile_grid": etiqueta_tile,
                    "n_imagenes": len(registros),
                    "media_media": round(float(np.mean(medias)), 3),
                    "media_de": round(float(np.std(medias, ddof=1)), 3),
                    "desviacion_media": round(float(np.mean(desvs)), 3),
                    "desviacion_de": round(float(np.std(desvs, ddof=1)), 3),
                    "entropia_media": round(float(np.mean(entropias)), 4),
                    "entropia_de": round(float(np.std(entropias, ddof=1)), 4),
                    "gradiente_media": round(float(np.mean(gradientes)), 3),
                    "gradiente_de": round(float(np.std(gradientes, ddof=1)), 3),
                    "saturacion_media": round(float(np.mean(saturaciones)), 3),
                    "saturacion_de": round(float(np.std(saturaciones, ddof=1)), 3),
                }
            )

    return pd.DataFrame(filas)
