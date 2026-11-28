import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

carpeta = Path("resultados/challenge_1")

clases = [
    "school_bus",
    "jeep",
    "tractor",
    "space_shuttle"
]

resultados = []

for clase in clases:

    archivo = carpeta / clase / "metricas.csv"

    if not archivo.exists():
        print("Pendiente:", clase)
        continue

    tabla = pd.read_csv(archivo)

    resultados.append({
        "clase": clase,
        "imagenes": len(tabla),
        "error_mae_promedio": tabla["error_mae"].mean(),
        "error_mae_desviacion": tabla["error_mae"].std(),
        "tiempo_numpy_ms": tabla["tiempo_numpy_ms"].mean(),
        "tiempo_opencv_ms": tabla["tiempo_opencv_ms"].mean()
    })

resumen = pd.DataFrame(resultados)

if resumen.empty:
    raise ValueError("No hay resultados para comparar")

resumen["factor_velocidad"] = (
    resumen["tiempo_numpy_ms"] /
    resumen["tiempo_opencv_ms"]
)

resumen.to_csv(
    carpeta / "comparacion_clases.csv",
    index=False
)

print()
print(resumen.round(6).to_string(index=False))

# COMPARAR TIEMPOS
ax = resumen.plot(
    x="clase",
    y=["tiempo_numpy_ms", "tiempo_opencv_ms"],
    kind="bar",
    figsize=(9, 5),
    rot=0
)

ax.set_title("Challenge 1 - Comparación por clase")
ax.set_ylabel("Tiempo promedio (ms)")
ax.set_xlabel("Clase")

plt.tight_layout()
plt.savefig(
    carpeta / "comparacion_clases.png",
    dpi=150
)
plt.close()

print()
print("CSV y gráfica generados correctamente")