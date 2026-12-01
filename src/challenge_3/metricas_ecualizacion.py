"""
metricas_ecualizacion.py
------------------------
Calculo de metricas cuantitativas (brillo, contraste, entropia de Shannon,
gradiente Sobel, rango dinamico y saturacion en extremos), evaluacion del
dataset completo y generacion de tablas resumen.
"""

from pathlib import Path
import cv2
import numpy as np
import pandas as pd

from ecualizacion import TECNICAS_ORDEN, procesar_imagen_todas_tecnicas


def calcular_entropia(img_gris):
    """Calcula la entropia de Shannon (en bits) del histograma de 256 niveles."""
    hist = cv2.calcHist([img_gris], [0], None, [256], [0, 256]).ravel()
    total = np.sum(hist)
    if total == 0:
        return 0.0
    prob = hist / total
    prob = prob[prob > 0]
    return float(-np.sum(prob * np.log2(prob)))


def calcular_gradiente_medio(img_gris):
    """Calcula la magnitud media del gradiente Sobel (nitidez / detalle local)."""
    gx = cv2.Sobel(img_gris, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img_gris, cv2.CV_64F, 0, 1, ksize=3)
    return float(np.mean(np.sqrt(gx * gx + gy * gy)))


def calcular_metricas(img_gris):
    """Calcula las 6 metricas cuantitativas para una imagen en grises."""
    return {
        "media": round(float(np.mean(img_gris)), 3),
        "desviacion": round(float(np.std(img_gris)), 3),
        "entropia": round(calcular_entropia(img_gris), 4),
        "gradiente_medio": round(calcular_gradiente_medio(img_gris), 3),
        "rango_dinamico": round(
            float(np.percentile(img_gris, 99) - np.percentile(img_gris, 1)), 2
        ),
        "saturacion_pct": round(
            float(100.0 * np.mean((img_gris <= 5) | (img_gris >= 250))), 3
        ),
    }


def evaluar_dataset(registros, carpeta_clahe_out):
    """
    Evalua las 4 tecnicas en todas las imagenes del dataset y guarda las
    200 imagenes mejoradas con CLAHE en carpeta_clahe_out (para Challenge 4).
    """
    filas = []
    for item in registros:
        versiones = procesar_imagen_todas_tecnicas(item["img"])

        # Guardar imagen CLAHE en resultados/challenge_3/clahe/<clase>/<stem>.png
        ruta_clahe = (
            Path(carpeta_clahe_out)
            / item["clase"]
            / f"{Path(item['archivo']).stem}.png"
        )
        ruta_clahe.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(ruta_clahe), versiones["CLAHE"])

        for tecnica in TECNICAS_ORDEN:
            metricas = calcular_metricas(versiones[tecnica])
            fila = {
                "clase": item["clase"],
                "clase_nombre": item["clase_nombre"],
                "grupo": item["grupo"],
                "archivo": item["archivo"],
                "tecnica": tecnica,
            }
            fila.update(metricas)
            filas.append(fila)

    return pd.DataFrame(filas)


def resumir_metricas(df, columnas_agrupacion):
    """Calcula media y desviacion estandar agrupadas por las columnas indicadas."""
    cols_metricas = [
        "media",
        "desviacion",
        "entropia",
        "gradiente_medio",
        "rango_dinamico",
        "saturacion_pct",
    ]
    filas = []
    for clave, subdf in df.groupby(columnas_agrupacion, sort=False):
        fila = {}
        if isinstance(clave, tuple):
            for col, val in zip(columnas_agrupacion, clave):
                fila[col] = val
        else:
            fila[columnas_agrupacion[0]] = clave

        fila["n_imagenes"] = int(len(subdf))
        for m in cols_metricas:
            fila[f"{m}_media"] = round(float(subdf[m].mean()), 3)
            desv = float(subdf[m].std(ddof=1)) if len(subdf) > 1 else 0.0
            fila[f"{m}_de"] = round(desv, 3)
        filas.append(fila)

    return pd.DataFrame(filas)
