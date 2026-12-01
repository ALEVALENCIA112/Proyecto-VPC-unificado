"""
ecualizacion.py
---------------
Funciones de procesamiento de imagen del Challenge 3:
  - Clasificacion de iluminacion (Subexpuesta, Sobreexpuesta, Bajo contraste, Normal)
  - Ampliacion de histograma (Contrast Stretching, percentiles 2% - 98%)
  - Ecualizacion global (cv2.equalizeHist)
  - CLAHE (cv2.createCLAHE)
"""

import cv2
import numpy as np


# Umbrales de iluminacion del grupo (Seleccion_Contraste.R)
UMBRAL_SUBEXPUESTA = 70.0
UMBRAL_SOBREEXPUESTA = 150.0
UMBRAL_BAJO_CONTRASTE = 50.0

# Parametros base recomendados de CLAHE
CLAHE_CLIP_BASE = 2.0
CLAHE_TILE_BASE = (8, 8)

TECNICAS_ORDEN = [
    "Original",
    "Ampliacion",
    "Ecualizacion Global",
    "CLAHE",
]


def clasificar_iluminacion(img_gris):
    """Clasifica una imagen en grises segun su brillo medio y desviacion."""
    media = float(np.mean(img_gris))
    desv = float(np.std(img_gris))
    if media < UMBRAL_SUBEXPUESTA:
        return "Subexpuesta"
    elif media > UMBRAL_SOBREEXPUESTA:
        return "Sobreexpuesta"
    elif desv < UMBRAL_BAJO_CONTRASTE:
        return "Bajo contraste"
    else:
        return "Normal"


def aplicar_ampliacion_histograma(img_gris):
    """
    Aplica ampliacion lineal de histograma (Contrast Stretching) entre los
    percentiles 2% y 98% hacia [0, 255] para evitar sensibilidad a pixeles atipicos.
    """
    p_bajo, p_alto = np.percentile(img_gris, (2, 98))
    if p_alto <= p_bajo:
        return img_gris.copy()

    estirada = (img_gris.astype(np.float64) - p_bajo) * 255.0 / (p_alto - p_bajo)
    return np.clip(estirada, 0, 255).astype(np.uint8)


def aplicar_ecualizacion_global(img_gris):
    """Aplica ecualizacion global de histograma con OpenCV."""
    return cv2.equalizeHist(img_gris)


def aplicar_clahe(img_gris, clip_limit=CLAHE_CLIP_BASE, tile_grid=CLAHE_TILE_BASE):
    """Aplica CLAHE (Contrast Limited Adaptive Histogram Equalization)."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    return clahe.apply(img_gris)


def procesar_imagen_todas_tecnicas(img_gris):
    """Devuelve un diccionario con las 4 versiones procesadas de la imagen."""
    return {
        "Original": img_gris,
        "Ampliacion": aplicar_ampliacion_histograma(img_gris),
        "Ecualizacion Global": aplicar_ecualizacion_global(img_gris),
        "CLAHE": aplicar_clahe(img_gris, CLAHE_CLIP_BASE, CLAHE_TILE_BASE),
    }
