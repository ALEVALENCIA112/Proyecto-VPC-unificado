import cv2
import numpy as np
import pandas as pd

from pathlib import Path
from time import perf_counter

# CONFIGURACIÓN
origen = Path("data/dataset_final")
destino = Path("resultados/challenge_1/final")
grises = destino / "grises"

clases = [
    "school_bus",
    "jeep",
    "tractor",
    "space_shuttle"
]


def convertir_numpy(imagen_rgb):
    r = imagen_rgb[:, :, 0].astype(np.float64)
    g = imagen_rgb[:, :, 1].astype(np.float64)
    b = imagen_rgb[:, :, 2].astype(np.float64)

    gris = 0.299 * r + 0.587 * g + 0.114 * b
    return np.clip(np.rint(gris), 0, 255).astype(np.uint8)


resultados = []

for clase in clases:
    carpeta = origen / clase

    imagenes = sorted(carpeta.glob("*.jpg"))

    print(f"\nProcesando {clase}: {len(imagenes)} imágenes")

    for ruta in imagenes:
        imagen_bgr = cv2.imread(str(ruta))

        if imagen_bgr is None:
            print("Imagen inválida:", ruta)
            continue

        imagen_rgb = cv2.cvtColor(
            imagen_bgr, cv2.COLOR_BGR2RGB
        )

        inicio = perf_counter()
        gris_numpy = convertir_numpy(imagen_rgb)
        tiempo_numpy = (perf_counter() - inicio) * 1000

        inicio = perf_counter()
        gris_opencv = cv2.cvtColor(
            imagen_rgb, cv2.COLOR_RGB2GRAY
        )
        tiempo_opencv = (perf_counter() - inicio) * 1000

        diferencia = np.abs(
            gris_numpy.astype(np.int16) -
            gris_opencv.astype(np.int16)
        )

        salida = grises / clase / f"{ruta.stem}.png"
        salida.parent.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(str(salida), gris_opencv)

        resultados.append({
            "clase": clase,
            "imagen": ruta.name,
            "error_mae": float(diferencia.mean()),
            "error_maximo": int(diferencia.max()),
            "tiempo_numpy_ms": tiempo_numpy,
            "tiempo_opencv_ms": tiempo_opencv,
            "ruta_gris": str(salida)
        })

# GUARDAR MÉTRICAS
destino.mkdir(parents=True, exist_ok=True)

tabla = pd.DataFrame(resultados)

tabla.to_csv(
    destino / "metricas_finales.csv",
    index=False
)

# RESUMEN POR CLASE
resumen = tabla.groupby("clase").agg(
    imagenes=("imagen", "count"),
    error_mae_promedio=("error_mae", "mean"),
    error_mae_desviacion=("error_mae", "std"),
    tiempo_numpy_ms=("tiempo_numpy_ms", "mean"),
    tiempo_opencv_ms=("tiempo_opencv_ms", "mean")
)

resumen["factor_velocidad"] = (
    resumen["tiempo_numpy_ms"] /
    resumen["tiempo_opencv_ms"]
)

resumen.to_csv(
    destino / "resumen_final.csv"
)

print("\n=== RESULTADOS FINALES ===")
print(resumen.round(6).to_string())

print("\nTOTAL:", len(tabla), "imágenes procesadas")
print("Resultados guardados en:", destino)
