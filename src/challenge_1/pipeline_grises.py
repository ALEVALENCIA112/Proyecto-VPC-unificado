import cv2
import numpy as np
import pandas as pd

from pathlib import Path

# CARPETAS DEL PROYECTO
origen = Path("dataset")
destino = Path("resultados/challenge_1/grises")

clases = [
    "school_bus",
    "jeep",
    "tractor",
    "space_shuttle"
]

def convertir_numpy(imagen):
    R = imagen[:, :, 0].astype(float)
    G = imagen[:, :, 1].astype(float)
    B = imagen[:, :, 2].astype(float)

    gris = 0.299 * R + 0.587 * G + 0.114 * B

    return np.clip(np.rint(gris), 0, 255).astype(np.uint8)


resultados = []

for clase in clases:

    carpeta = origen / clase

    if not carpeta.exists():
        print("Clase pendiente:", clase)
        continue

    imagenes = sorted(
        p for p in carpeta.rglob("*")
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    )

    print(f"Procesando {clase}: {len(imagenes)} imágenes")

    for ruta in imagenes:

        imagen_bgr = cv2.imread(str(ruta))

        if imagen_bgr is None:
            print("No se pudo leer:", ruta)
            continue

        imagen_rgb = cv2.cvtColor(
            imagen_bgr, cv2.COLOR_BGR2RGB
        )

        gris_numpy = convertir_numpy(imagen_rgb)

        gris_opencv = cv2.cvtColor(
            imagen_rgb, cv2.COLOR_RGB2GRAY
        )

        error = np.abs(
            gris_numpy.astype(np.int16) -
            gris_opencv.astype(np.int16)
        ).mean()

        # PRESERVAR LA ESTRUCTURA DE CARPETAS
        ruta_relativa = ruta.relative_to(carpeta)

        archivo_salida = (
            destino / clase / ruta_relativa
        ).with_suffix(".png")

        archivo_salida.parent.mkdir(
            parents=True, exist_ok=True
        )

        cv2.imwrite(
            str(archivo_salida),
            gris_opencv
        )

        resultados.append({
            "clase": clase,
            "imagen": ruta.name,
            "ruta_original": str(ruta),
            "ruta_gris": str(archivo_salida),
            "error_mae": float(error)
        })

# GUARDAR RESULTADOS
tabla = pd.DataFrame(resultados)

if tabla.empty:
    raise ValueError("No se procesaron imágenes")

salida_csv = Path("resultados/challenge_1")
salida_csv.mkdir(parents=True, exist_ok=True)

tabla.to_csv(
    salida_csv / "pipeline_grises.csv",
    index=False
)

print()
print("Total procesadas:", len(tabla))
print(tabla.groupby("clase")["error_mae"].agg(
    ["count", "mean", "std"]
))
print()
print("Imágenes grises guardadas en:", destino)