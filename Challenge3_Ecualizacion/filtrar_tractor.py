"""
filtrar_tractor.py
------------------
Clasifica las imagenes de la Clase 4 (Tractor) en escala de grises (0 a 255)
siguiendo la logica de Seleccion_Contraste.R del grupo:
  - media < 70        -> Subexpuesta
  - media > 150       -> Sobreexpuesta
  - desviacion < 50   -> Bajo contraste
  - resto             -> Buena (descartada)

Selecciona las 20 imagenes mas representativas por categoria (60 en total),
guarda la estructura en dataset/Tractor/ y genera Tractor.zip en la raiz.
"""

import csv
import os
import shutil
import zipfile
import cv2
import numpy as np


# Configuracion principal
CARPETA_ORIGEN = "tractor_raw"
ZIP_ORIGEN_RAW = "tractor_kaggle_raw.zip"
CARPETA_SALIDA = os.path.join("dataset", "Tractor")
ZIP_SALIDA = "Tractor.zip"

# Umbrales del script Seleccion_Contraste.R
UMBRAL_SUBEXPUESTA = 70.0
UMBRAL_SOBREEXPUESTA = 150.0
UMBRAL_BAJO_CONTRASTE = 50.0

# Objetivo: 50 a 60 imagenes bien balanceadas (20 por subcarpeta = 60 en total)
MAX_POR_GRUPO = 20

GRUPOS = ["Subexpuesta", "Sobreexpuesta", "Bajo contraste"]


def preparar_carpeta_origen():
    """Extrae el zip raw de Kaggle si aun no existe la carpeta tractor_raw."""
    if not os.path.exists(CARPETA_ORIGEN):
        if not os.path.exists(ZIP_ORIGEN_RAW):
            raise FileNotFoundError(
                f"No se encontro ni '{CARPETA_ORIGEN}' ni '{ZIP_ORIGEN_RAW}'."
            )
        os.makedirs(CARPETA_ORIGEN, exist_ok=True)
        with zipfile.ZipFile(ZIP_ORIGEN_RAW, "r") as zf:
            zf.extractall(CARPETA_ORIGEN)
        print(f"Extraido '{ZIP_ORIGEN_RAW}' en '{CARPETA_ORIGEN}/'.")


def clasificar_imagen(media, desviacion):
    """Clasifica una imagen segun su brillo (media) y contraste (desviacion)."""
    if media < UMBRAL_SUBEXPUESTA:
        return "Subexpuesta"
    elif media > UMBRAL_SOBREEXPUESTA:
        return "Sobreexpuesta"
    elif desviacion < UMBRAL_BAJO_CONTRASTE:
        return "Bajo contraste"
    else:
        return "Buena (descartada)"


def analizar_imagenes(carpeta_origen):
    """Recorre todas las imagenes, calcula media y desviacion y las agrupa."""
    extensiones = (".jpg", ".jpeg", ".png", ".bmp")
    candidatos = {
        "Subexpuesta": [],
        "Sobreexpuesta": [],
        "Bajo contraste": [],
    }
    descartadas = 0
    total_leidas = 0

    archivos = sorted(os.listdir(carpeta_origen))
    for nombre in archivos:
        if not nombre.lower().endswith(extensiones):
            continue

        ruta = os.path.join(carpeta_origen, nombre)
        img_gris = cv2.imread(ruta, cv2.IMREAD_GRAYSCALE)
        if img_gris is None:
            continue

        total_leidas += 1
        media = float(np.mean(img_gris))
        desviacion = float(np.std(img_gris))
        grupo = clasificar_imagen(media, desviacion)

        if grupo in candidatos:
            candidatos[grupo].append(
                {
                    "archivo": nombre,
                    "ruta_origen": ruta,
                    "grupo": grupo,
                    "media": round(media, 2),
                    "desviacion": round(desviacion, 2),
                }
            )
        else:
            descartadas += 1

    print(f"Total de imagenes analizadas: {total_leidas}")
    print("Conteo antes de balancear (umbrales exactos <70, >150, DE<50):")
    for g in GRUPOS:
        print(f"  - {g}: {len(candidatos[g])}")
    print(f"  - Buena (descartada): {descartadas}")

    return candidatos


def seleccionar_mas_representativas(candidatos, max_por_grupo):
    """
    Prioriza las imagenes mas representativas de cada condicion:
      - Subexpuesta: menor media (mas oscuras)
      - Sobreexpuesta: mayor media (mas claras/quemadas)
      - Bajo contraste: menor desviacion estandar (histograma mas estrecho)
    """
    seleccionadas = []

    # Mas subexpuestas (media mas baja)
    sub_ordenadas = sorted(candidatos["Subexpuesta"], key=lambda x: x["media"])
    seleccionadas.extend(sub_ordenadas[:max_por_grupo])

    # Mas sobreexpuestas (media mas alta)
    sob_ordenadas = sorted(
        candidatos["Sobreexpuesta"], key=lambda x: x["media"], reverse=True
    )
    seleccionadas.extend(sob_ordenadas[:max_por_grupo])

    # Menor contraste (desviacion mas baja)
    bajo_ordenadas = sorted(
        candidatos["Bajo contraste"], key=lambda x: x["desviacion"]
    )
    seleccionadas.extend(bajo_ordenadas[:max_por_grupo])

    return seleccionadas


def guardar_dataset_y_csv(seleccionadas, carpeta_salida):
    """Crea la estructura de carpetas, copia las imagenes y guarda clasificacion.csv."""
    # Limpiar salida previa si existe para evitar archivos residuales
    if os.path.exists(carpeta_salida):
        shutil.rmtree(carpeta_salida)

    for g in GRUPOS:
        os.makedirs(os.path.join(carpeta_salida, g), exist_ok=True)

    # Copiar imagenes seleccionadas
    for item in seleccionadas:
        destino = os.path.join(carpeta_salida, item["grupo"], item["archivo"])
        shutil.copy2(item["ruta_origen"], destino)

    # Guardar clasificacion.csv con las mismas columnas que Bus.zip
    ruta_csv = os.path.join(carpeta_salida, "clasificacion.csv")
    with open(ruta_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["archivo", "grupo", "media", "desviacion"])
        for item in seleccionadas:
            writer.writerow(
                [item["archivo"], item["grupo"], item["media"], item["desviacion"]]
            )

    print(f"\nDataset guardado en '{carpeta_salida}/':")
    for g in GRUPOS:
        conteo = sum(1 for x in seleccionadas if x["grupo"] == g)
        print(f"  - {g}: {conteo} imagenes")
    print(f"  - TOTAL: {len(seleccionadas)} imagenes")
    print(f"  - CSV generado: {ruta_csv}")


def comprimir_tractor(carpeta_salida, zip_salida):
    """Comprime dataset/Tractor/ en Tractor.zip manteniendo la raiz 'Tractor/'."""
    if os.path.exists(zip_salida):
        os.remove(zip_salida)

    carpeta_padre = os.path.dirname(carpeta_salida)
    with zipfile.ZipFile(zip_salida, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for raiz, _, archivos in os.walk(carpeta_salida):
            for nombre in sorted(archivos):
                ruta_completa = os.path.join(raiz, nombre)
                ruta_relativa = os.path.relpath(ruta_completa, carpeta_padre)
                zf.write(ruta_completa, arcname=ruta_relativa)

    tamano_kb = os.path.getsize(zip_salida) / 1024.0
    print(f"\nArchivo '{zip_salida}' creado correctamente ({tamano_kb:.1f} KB).")


def main():
    preparar_carpeta_origen()
    candidatos = analizar_imagenes(CARPETA_ORIGEN)
    seleccionadas = seleccionar_mas_representativas(candidatos, MAX_POR_GRUPO)
    guardar_dataset_y_csv(seleccionadas, CARPETA_SALIDA)
    comprimir_tractor(CARPETA_SALIDA, ZIP_SALIDA)


if __name__ == "__main__":
    main()
