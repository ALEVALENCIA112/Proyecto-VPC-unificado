import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

carpeta = Path("resultados/challenge_1/final")
resumen = pd.read_csv(carpeta / "resumen_final.csv")

# GRÁFICA 1: TIEMPOS
ax = resumen.plot(
    x="clase",
    y=["tiempo_numpy_ms", "tiempo_opencv_ms"],
    kind="bar",
    figsize=(10, 5),
    rot=15
)

ax.set_title("Challenge 1 - Tiempo de conversión por clase")
ax.set_ylabel("Tiempo promedio (ms)")
ax.set_xlabel("Clase")

plt.tight_layout()
plt.savefig(carpeta / "tiempos_finales.png", dpi=150)
plt.close()

# GRÁFICA 2: ERROR MAE
ax = resumen.plot(
    x="clase",
    y="error_mae_promedio",
    kind="bar",
    figsize=(10, 5),
    rot=15,
    legend=False
)

ax.set_title("Challenge 1 - Error MAE promedio por clase")
ax.set_ylabel("Error absoluto medio")
ax.set_xlabel("Clase")

plt.tight_layout()
plt.savefig(carpeta / "errores_finales.png", dpi=150)
plt.close()

print("Gráficas generadas correctamente:")
print(carpeta / "tiempos_finales.png")
print(carpeta / "errores_finales.png")
