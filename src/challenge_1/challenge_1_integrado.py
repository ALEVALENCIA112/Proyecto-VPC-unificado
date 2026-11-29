import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from time import perf_counter

# CONFIGURACIÓN
DATASET = Path("data/dataset_final")
SALIDA = Path("resultados/challenge_1/integrado")
GRISES = SALIDA / "grises"

CLASES = [
    "jeep",
    "space_shuttle",
    "tractor",
    "school_bus"
]

REPETICIONES = 30

SALIDA.mkdir(parents=True, exist_ok=True)


# 1. CONVERSIÓN PROPIA CON NUMPY
def convertir_numpy(rgb):
    r = rgb[:, :, 0].astype(np.float64)
    g = rgb[:, :, 1].astype(np.float64)
    b = rgb[:, :, 2].astype(np.float64)

    gris = 0.299 * r + 0.587 * g + 0.114 * b

    return np.clip(
        np.rint(gris), 0, 255
    ).astype(np.uint8)


# 2. CONVERSIÓN CON OPENCV
def convertir_opencv(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


resultados = []
ejemplos = {}
monocromaticas = 0

# 3. PROCESAR LAS CUATRO CLASES
for clase in CLASES:
    carpeta = DATASET / clase
    imagenes = sorted(carpeta.glob("*.jpg"))

    if len(imagenes) != 50:
        raise ValueError(
            f"{clase}: se esperaban 50 imágenes, "
            f"pero se encontraron {len(imagenes)}"
        )

    print(f"Procesando {clase}: {len(imagenes)} imágenes")

    for ruta in imagenes:

        original = cv2.imread(
            str(ruta), cv2.IMREAD_UNCHANGED
        )

        if original is None:
            raise ValueError(f"Imagen inválida: {ruta}")

        if original.ndim == 2:
            monocromaticas += 1

        bgr = cv2.imread(str(ruta), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        gris_numpy = convertir_numpy(rgb)
        gris_opencv = convertir_opencv(rgb)

        # 4. ERROR ABSOLUTO
        diferencia = np.abs(
            gris_numpy.astype(np.int16) -
            gris_opencv.astype(np.int16)
        )

        # 5. GUARDAR IMAGEN GRIS
        archivo = GRISES / clase / f"{ruta.stem}.png"
        archivo.parent.mkdir(
            parents=True, exist_ok=True
        )

        if not cv2.imwrite(str(archivo), gris_opencv):
            raise IOError(f"No se pudo guardar: {archivo}")

        # 6. BENCHMARK
        for _ in range(5):
            convertir_numpy(rgb)
            convertir_opencv(rgb)

        tiempos_numpy = []
        tiempos_opencv = []

        for i in range(REPETICIONES):

            if i % 2 == 0:
                metodos = [
                    ("numpy", convertir_numpy),
                    ("opencv", convertir_opencv)
                ]
            else:
                metodos = [
                    ("opencv", convertir_opencv),
                    ("numpy", convertir_numpy)
                ]

            for nombre, funcion in metodos:
                inicio = perf_counter()
                funcion(rgb)
                tiempo = (perf_counter() - inicio) * 1000

                if nombre == "numpy":
                    tiempos_numpy.append(tiempo)
                else:
                    tiempos_opencv.append(tiempo)

        resultados.append({
            "clase": clase,
            "imagen": ruta.name,
            "error_mae": float(diferencia.mean()),
            "error_maximo": int(diferencia.max()),
            "numpy_ms": float(np.median(tiempos_numpy)),
            "opencv_ms": float(np.median(tiempos_opencv)),
            "desviacion_numpy_ms": float(np.std(tiempos_numpy)),
            "desviacion_opencv_ms": float(np.std(tiempos_opencv))
        })

        # UNA IMAGEN REPRESENTATIVA POR CLASE
        if len(ejemplos.get(clase, [])) == 0:
            ejemplos[clase] = [
                rgb, gris_numpy, gris_opencv
            ]


# 7. GUARDAR MÉTRICAS
tabla = pd.DataFrame(resultados)
tabla.to_csv(SALIDA / "metricas.csv", index=False)

resumen = tabla.groupby("clase").agg(
    imagenes=("imagen", "count"),
    error_mae=("error_mae", "mean"),
    numpy_ms=("numpy_ms", "mean"),
    opencv_ms=("opencv_ms", "mean"),
    desviacion_numpy_ms=("numpy_ms", "std"),
    desviacion_opencv_ms=("opencv_ms", "std")
)

resumen["factor_velocidad"] = (
    resumen["numpy_ms"] / resumen["opencv_ms"]
)

resumen = resumen.reindex(CLASES)
resumen.to_csv(SALIDA / "resumen.csv")


# 8. COMPARACIÓN VISUAL
fig, axes = plt.subplots(4, 3, figsize=(10, 13))

for fila, clase in enumerate(CLASES):
    rgb, gris_numpy, gris_opencv = ejemplos[clase]

    axes[fila, 0].imshow(rgb)
    axes[fila, 1].imshow(
        gris_numpy, cmap="gray", vmin=0, vmax=255
    )
    axes[fila, 2].imshow(
        gris_opencv, cmap="gray", vmin=0, vmax=255
    )

    axes[fila, 0].set_ylabel(
        clase.replace("_", " ").title()
    )

    for columna in range(3):
        axes[fila, columna].axis("off")

for i, titulo in enumerate(["Original", "NumPy", "OpenCV"]):
    axes[0, i].set_title(titulo)

plt.tight_layout()
plt.savefig(
    SALIDA / "comparacion_visual.png", dpi=150
)
plt.close()


# 9. GRÁFICAS DE RENDIMIENTO
resumen[["numpy_ms", "opencv_ms"]].plot(
    kind="bar", figsize=(9, 5), rot=15
)

plt.title("Tiempo promedio de medianas por clase")
plt.ylabel("Tiempo (ms)")
plt.xlabel("Clase")
plt.legend(["NumPy", "OpenCV"])
plt.tight_layout()
plt.savefig(SALIDA / "tiempos.png", dpi=150)
plt.close()

resumen["error_mae"].plot(
    kind="bar", figsize=(9, 5), rot=15
)

plt.title("Error MAE promedio por clase")
plt.ylabel("MAE")
plt.xlabel("Clase")
plt.tight_layout()
plt.savefig(SALIDA / "errores.png", dpi=150)
plt.close()


# 10. RESULTADOS
print("\n=== RESULTADOS CHALLENGE 1 ===")
print(resumen.round(6).to_string())

print("\nTotal imágenes:", len(tabla))
print("Repeticiones:", REPETICIONES)
print("Originales de un canal:", monocromaticas)
print("Imágenes grises:", len(list(GRISES.rglob("*.png"))))
print("Resultados:", SALIDA)