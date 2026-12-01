"""
challenge_3_integrado.py
------------------------
Orquestador principal del Challenge 3 - Ecualizacion de Histograma (UPS).

Conecta de forma modular:
  - cargar_dataset.py        (carga de las 200 imagenes oficiales desde Challenge 1)
  - ecualizacion.py          (Ampliacion, equalizeHist y CLAHE)
  - metricas_ecualizacion.py (calculo de metricas y tablas CSV)
  - sensibilidad_clahe.py    (busqueda en rejilla de clipLimit y tileGridSize)
  - graficas_ecualizacion.py (5 graficas PNG en resultados/challenge_3/)
"""

import sys
from pathlib import Path
import pandas as pd

# Permite ejecutar este script desde la raiz del repo (como en Google Colab)
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cargar_dataset import CLASES_ORDEN, GRUPOS_ORDEN, cargar_imagenes_oficiales
from ecualizacion import TECNICAS_ORDEN
from metricas_ecualizacion import evaluar_dataset, resumir_metricas
from sensibilidad_clahe import evaluar_sensibilidad_clahe
from graficas_ecualizacion import (
    graficar_casos_destacados,
    graficar_comparacion_entre_clases,
    graficar_comparacion_metricas,
    graficar_ejemplos_histogramas_por_grupo,
    graficar_sensibilidad_clahe,
)


CARPETA_SALIDA = Path("resultados/challenge_3")
CARPETA_CLAHE_OUT = CARPETA_SALIDA / "clahe"


def main():
    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
    CARPETA_CLAHE_OUT.mkdir(parents=True, exist_ok=True)

    print("=== CHALLENGE 3: ECUALIZACION DE HISTOGRAMA ===")
    registros = cargar_imagenes_oficiales()
    print(f"Total de imagenes cargadas: {len(registros)}")

    print("\nDistribucion por condicion de iluminacion (umbrales <70, >150, DE<50):")
    for g in GRUPOS_ORDEN:
        n_g = sum(1 for r in registros if r["grupo"] == g)
        print(f"  - {g}: {n_g} imagenes")

    # 1. Evaluacion principal sobre las 4 tecnicas + exportacion de 200 imagenes CLAHE
    df_metricas = evaluar_dataset(registros, CARPETA_CLAHE_OUT)
    df_metricas.to_csv(
        CARPETA_SALIDA / "metricas_por_imagen.csv", index=False, encoding="utf-8"
    )

    # 2. Resumen global por tecnica
    df_resumen_tecnica = resumir_metricas(df_metricas, ["tecnica"])
    df_resumen_tecnica["tecnica"] = pd.Categorical(
        df_resumen_tecnica["tecnica"], categories=TECNICAS_ORDEN, ordered=True
    )
    df_resumen_tecnica = df_resumen_tecnica.sort_values("tecnica").reset_index(drop=True)
    df_resumen_tecnica.to_csv(
        CARPETA_SALIDA / "resumen_por_tecnica.csv", index=False, encoding="utf-8"
    )

    # 3. Resumen por condicion de iluminacion
    df_resumen_grupo = resumir_metricas(df_metricas, ["grupo", "tecnica"])
    df_resumen_grupo["grupo"] = pd.Categorical(
        df_resumen_grupo["grupo"], categories=GRUPOS_ORDEN, ordered=True
    )
    df_resumen_grupo["tecnica"] = pd.Categorical(
        df_resumen_grupo["tecnica"], categories=TECNICAS_ORDEN, ordered=True
    )
    df_resumen_grupo = df_resumen_grupo.sort_values(["grupo", "tecnica"]).reset_index(
        drop=True
    )
    df_resumen_grupo.to_csv(
        CARPETA_SALIDA / "resumen_por_grupo.csv", index=False, encoding="utf-8"
    )

    # 4. Resumen por clase
    df_resumen_clase = resumir_metricas(df_metricas, ["clase", "clase_nombre", "tecnica"])
    df_resumen_clase["clase"] = pd.Categorical(
        df_resumen_clase["clase"], categories=CLASES_ORDEN, ordered=True
    )
    df_resumen_clase["tecnica"] = pd.Categorical(
        df_resumen_clase["tecnica"], categories=TECNICAS_ORDEN, ordered=True
    )
    df_resumen_clase = df_resumen_clase.sort_values(["clase", "tecnica"]).reset_index(
        drop=True
    )
    df_resumen_clase.to_csv(
        CARPETA_SALIDA / "resumen_por_clase.csv", index=False, encoding="utf-8"
    )

    # 5. Analisis de sensibilidad de CLAHE (12 combinaciones)
    print("\nEjecutando analisis de sensibilidad de CLAHE (12 configuraciones)...")
    df_sens = evaluar_sensibilidad_clahe(registros)
    df_sens.to_csv(
        CARPETA_SALIDA / "sensibilidad_clahe.csv", index=False, encoding="utf-8"
    )

    # 6. Generacion de las 5 graficas PNG
    print(f"Generando graficas PNG en: {CARPETA_SALIDA}")
    graficar_casos_destacados(
        registros, df_metricas, CARPETA_SALIDA / "01_casos_destacados.png"
    )
    graficar_ejemplos_histogramas_por_grupo(
        registros, CARPETA_SALIDA / "02_ejemplos_histogramas_por_grupo.png"
    )
    graficar_comparacion_metricas(
        df_resumen_tecnica, CARPETA_SALIDA / "03_comparacion_metricas_tecnicas.png"
    )
    graficar_sensibilidad_clahe(
        df_sens, CARPETA_SALIDA / "04_sensibilidad_clahe.png"
    )
    graficar_comparacion_entre_clases(
        df_metricas, CARPETA_SALIDA / "05_comparacion_entre_clases.png"
    )

    print("\n=== Resumen global por tecnica ===")
    cols = [
        "tecnica",
        "n_imagenes",
        "media_media",
        "media_de",
        "desviacion_media",
        "desviacion_de",
        "entropia_media",
        "entropia_de",
        "gradiente_medio_media",
        "saturacion_pct_media",
    ]
    print(df_resumen_tecnica[cols].to_string(index=False))
    print("\nChallenge 3 completado sin errores.")


if __name__ == "__main__":
    main()
