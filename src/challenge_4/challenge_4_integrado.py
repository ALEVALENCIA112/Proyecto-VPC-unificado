"""
challenge_4_integrado.py
------------------------
Challenge 4 - Binarizacion (Vision por Computador, UPS).

Integrado al pipeline oficial del proyecto (dataset oficial de 200 imagenes:
school_bus, jeep, tractor y space_shuttle).

Lee automaticamente las imagenes en escala de grises generadas por Challenge 1
(resultados/challenge_1/integrado/grises/) o, en su defecto, directamente desde
data/dataset_final/. Si existen las salidas CLAHE de Challenge 3
(resultados/challenge_3/clahe/), tambien evalua Otsu post-CLAHE.

Compara 4 tecnicas de binarizacion por imagen:
1. Umbral Manual Fijo (T = 127, justificado mediante analisis de histograma global)
2. Umbral Automatico de Otsu (cv2.THRESH_BINARY + cv2.THRESH_OTSU)
3. Otsu + Filtro Gaussiano previo (suavizado 5x5 para reducir ruido de fondo)
4. Otsu post-CLAHE (utilizando salida de Challenge 3 o calculando CLAHE local)

Genera en resultados/challenge_4/:
- CSVs de metricas por imagen, por clase y por tecnica (incluye medias y desviaciones)
- 4 graficas PNG listas para informe y diapositivas
"""

from pathlib import Path
import time
import cv2
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Configuracion de rutas y parametros
# ---------------------------------------------------------------------------

RUTA_GRISES_C1 = Path("resultados/challenge_1/integrado/grises")
RUTA_DATASET_FINAL = Path("data/dataset_final")
RUTA_CLAHE_C3 = Path("resultados/challenge_3/clahe")
CARPETA_SALIDA = Path("resultados/challenge_4")

CLASES_ORDEN = ["school_bus", "jeep", "tractor", "space_shuttle"]
NOMBRES_CLASES = {
    "school_bus": "Bus",
    "jeep": "Jeep",
    "tractor": "Tractor",
    "space_shuttle": "Cohete",
}

TECNICAS_ORDEN = [
    "Manual (T=127)",
    "Otsu Estandar",
    "Otsu + Gaussiano",
    "Otsu + CLAHE",
]

UMBRAL_MANUAL_FIJO = 127
EXTENSIONES_VALIDAS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ---------------------------------------------------------------------------
# Funciones principales de binarizacion
# ---------------------------------------------------------------------------

def binarizar_manual(img_gray: np.ndarray, umbral: int = UMBRAL_MANUAL_FIJO):
    """Aplica umbralizacion binaria simple con valor de corte manual."""
    t_inicio = time.perf_counter()
    umbral_usado, mascara = cv2.threshold(img_gray, umbral, 255, cv2.THRESH_BINARY)
    tiempo_ms = (time.perf_counter() - t_inicio) * 1000.0
    return float(umbral_usado), mascara, tiempo_ms


def binarizar_otsu(img_gray: np.ndarray):
    """Aplica binarizacion automatica mediante el metodo de Otsu."""
    t_inicio = time.perf_counter()
    umbral_otsu, mascara = cv2.threshold(
        img_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    tiempo_ms = (time.perf_counter() - t_inicio) * 1000.0
    return float(umbral_otsu), mascara, tiempo_ms


def binarizar_otsu_gaussiano(img_gray: np.ndarray, kernel_size: tuple = (5, 5)):
    """Aplica desenfoque Gaussiano previo para reducir ruido antes de Otsu."""
    t_inicio = time.perf_counter()
    suavizada = cv2.GaussianBlur(img_gray, kernel_size, 0)
    umbral_otsu, mascara = cv2.threshold(
        suavizada, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    tiempo_ms = (time.perf_counter() - t_inicio) * 1000.0
    return float(umbral_otsu), mascara, tiempo_ms


def binarizar_otsu_clahe(img_gray: np.ndarray, img_clahe: np.ndarray = None):
    """Aplica Otsu sobre imagen ecualizada localmente con CLAHE."""
    t_inicio = time.perf_counter()
    if img_clahe is None:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img_clahe = clahe.apply(img_gray)
    umbral_otsu, mascara = cv2.threshold(
        img_clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    tiempo_ms = (time.perf_counter() - t_inicio) * 1000.0
    return float(umbral_otsu), mascara, tiempo_ms


# ---------------------------------------------------------------------------
# Metricas cuantitativas de segmentacion binaria
# ---------------------------------------------------------------------------

def calcular_metricas_binarias(img_gray: np.ndarray, mascara: np.ndarray, umbral: float) -> dict:
    """
    Calcula metricas objetivas sin mascara ground-truth:
    - ratio_foreground: porcentaje de pixeles blancos (255)
    - separabilidad_otsu (eta): varianza entre clases / varianza total [0, 1]
    - densidad_contornos: numero de componentes/contornos detectados por cada 10k pixeles
    - compacidad_objetos: area promedio de contornos relevantes (elimina ruido puntual)
    """
    total_pixeles = img_gray.size
    pixeles_fg = int(np.count_nonzero(mascara == 255))
    ratio_fg = (pixeles_fg / total_pixeles) * 100.0

    # Separabilidad de clases (criterio de Otsu: sigma_B^2 / sigma_T^2)
    fg_vals = img_gray[mascara == 255]
    bg_vals = img_gray[mascara == 0]
    var_total = float(np.var(img_gray))

    if len(fg_vals) > 0 and len(bg_vals) > 0 and var_total > 1e-6:
        w1 = len(fg_vals) / total_pixeles
        w0 = len(bg_vals) / total_pixeles
        mu1 = float(np.mean(fg_vals))
        mu0 = float(np.mean(bg_vals))
        var_entre = w0 * w1 * ((mu0 - mu1) ** 2)
        separabilidad = var_entre / var_total
    else:
        separabilidad = 0.0

    # Analisis de contornos para medir fragmentacion vs preservacion de forma
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    num_contornos = len(contornos)
    densidad_contornos = (num_contornos / total_pixeles) * 10000.0

    areas_validas = [cv2.contourArea(c) for c in contornos if cv2.contourArea(c) > 25]
    area_media_obj = float(np.mean(areas_validas)) if areas_validas else 0.0

    return {
        "umbral_aplicado": round(umbral, 2),
        "porcentaje_blanco": round(ratio_fg, 2),
        "separabilidad_otsu": round(separabilidad, 4),
        "num_contornos": num_contornos,
        "densidad_contornos_10k": round(densidad_contornos, 3),
        "area_media_contornos": round(area_media_obj, 1),
    }


# ---------------------------------------------------------------------------
# Carga de dataset con fallback
# ---------------------------------------------------------------------------

PREFIJOS_A_CLASE = {
    "bus_": "school_bus",
    "school_bus_": "school_bus",
    "jeep_": "jeep",
    "tractor_": "tractor",
    "cohete_": "space_shuttle",
    "space_shuttle_": "space_shuttle",
}

def obtener_lista_imagenes() -> list:
    """
    Busca las imagenes en:
    1) resultados/challenge_1/integrado/grises/<clase>/
    2) data/dataset_final/<clase>/
    3) data/dataset_final/ (archivos mezclados con prefijo bus_, jeep_, tractor_, cohete_)
    """
    registros = []
    usar_c1 = RUTA_GRISES_C1.exists() and any(RUTA_GRISES_C1.iterdir())
    base_dir = RUTA_GRISES_C1 if usar_c1 else RUTA_DATASET_FINAL

    if not base_dir.exists():
        raise FileNotFoundError(
            f"No se encontro ni {RUTA_GRISES_C1} ni {RUTA_DATASET_FINAL}. "
            "Crea data/dataset_final/ y coloca ahi tus imagenes."
        )

    print(f"[INFO] Cargando imagenes desde: {base_dir}")

    # Caso A: Estan organizadas en subcarpetas por clase (school_bus, jeep, etc.)
    tiene_subcarpetas = any((base_dir / c).exists() for c in CLASES_ORDEN)
    if tiene_subcarpetas:
        for clase in CLASES_ORDEN:
            carpeta_clase = base_dir / clase
            if not carpeta_clase.exists():
                continue
            archivos = sorted(
                [p for p in carpeta_clase.iterdir() if p.suffix.lower() in EXTENSIONES_VALIDAS]
            )
            for ruta in archivos:
                ruta_clahe = RUTA_CLAHE_C3 / clase / f"{ruta.stem}.png"
                registros.append({
                    "clase": clase,
                    "nombre_clase": NOMBRES_CLASES[clase],
                    "archivo": ruta.name,
                    "ruta_img": ruta,
                    "ruta_clahe": ruta_clahe if ruta_clahe.exists() else None,
                })
        return registros

    # Caso B: Estan todas juntas en data/dataset_final/ con prefijos (bus_001.jpg, etc.)
    archivos_planos = sorted(
        [p for p in base_dir.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONES_VALIDAS]
    )
    for ruta in archivos_planos:
        nombre_lower = ruta.name.lower()
        clase_detectada = None
        for prefijo, clase_oficial in PREFIJOS_A_CLASE.items():
            if nombre_lower.startswith(prefijo):
                clase_detectada = clase_oficial
                break

        if clase_detectada is not None:
            ruta_clahe = RUTA_CLAHE_C3 / clase_detectada / f"{ruta.stem}.png"
            registros.append({
                "clase": clase_detectada,
                "nombre_clase": NOMBRES_CLASES[clase_detectada],
                "archivo": ruta.name,
                "ruta_img": ruta,
                "ruta_clahe": ruta_clahe if ruta_clahe.exists() else None,
            })

    return registros


# ---------------------------------------------------------------------------
# Generacion de graficas para informe y diapositivas
# ---------------------------------------------------------------------------

def graficar_histogramas_y_umbrales(muestras_por_clase: dict, salida: Path):
    """
    Grafica 1: Imagen gris, histograma con linea de umbral Manual vs Otsu,
    y las mascaras resultantes para una imagen representativa de cada clase.
    """
    fig, axes = plt.subplots(len(CLASES_ORDEN), 4, figsize=(16, 13))
    fig.suptitle(
        "Challenge 4: Analisis de Histograma y Binarizacion (Manual vs Otsu) por Clase",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )

    for idx, clase in enumerate(CLASES_ORDEN):
        item = muestras_por_clase[clase]
        img = item["img_gray"]
        u_otsu = item["u_otsu"]

        # Col 1: Escala de grises
        axes[idx, 0].imshow(img, cmap="gray", vmin=0, vmax=255)
        axes[idx, 0].set_title(f"{NOMBRES_CLASES[clase]} - Gris Original")
        axes[idx, 0].axis("off")

        # Col 2: Histograma + Umbrales
        axes[idx, 1].hist(img.ravel(), bins=256, range=(0, 256), color="#4a6fa5", alpha=0.8)
        axes[idx, 1].axvline(
            UMBRAL_MANUAL_FIJO, color="#e63946", linestyle="--", linewidth=2,
            label=f"Manual (T={UMBRAL_MANUAL_FIJO})"
        )
        axes[idx, 1].axvline(
            u_otsu, color="#2a9d8f", linestyle="-", linewidth=2,
            label=f"Otsu (T={u_otsu:.0f})"
        )
        axes[idx, 1].set_title("Histograma de Intensidades")
        axes[idx, 1].set_xlim([0, 255])
        axes[idx, 1].legend(loc="upper right", fontsize=8)

        # Col 3: Mascara Manual
        axes[idx, 2].imshow(item["mask_manual"], cmap="gray", vmin=0, vmax=255)
        axes[idx, 2].set_title(f"Umbral Manual (T={UMBRAL_MANUAL_FIJO})")
        axes[idx, 2].axis("off")

        # Col 4: Mascara Otsu
        axes[idx, 3].imshow(item["mask_otsu"], cmap="gray", vmin=0, vmax=255)
        axes[idx, 3].set_title(f"Umbral Otsu (T={u_otsu:.0f})")
        axes[idx, 3].axis("off")

    plt.tight_layout()
    plt.savefig(salida / "01_histogramas_y_umbrales_por_clase.png", dpi=200)
    plt.close(fig)


def graficar_comparacion_4_tecnicas(muestras_por_clase: dict, salida: Path):
    """
    Grafica 2: Comparacion visual de las 4 variantes de binarizacion por clase.
    """
    fig, axes = plt.subplots(len(CLASES_ORDEN), 5, figsize=(18, 13))
    fig.suptitle(
        "Comparacion Visual de Tecnicas de Binarizacion por Clase",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )

    titulos_cols = ["Gris Original"] + TECNICAS_ORDEN

    for idx, clase in enumerate(CLASES_ORDEN):
        item = muestras_por_clase[clase]
        imgs = [
            item["img_gray"],
            item["mask_manual"],
            item["mask_otsu"],
            item["mask_gauss"],
            item["mask_clahe"],
        ]
        for col, im in enumerate(imgs):
            axes[idx, col].imshow(im, cmap="gray", vmin=0, vmax=255)
            if idx == 0:
                axes[idx, col].set_title(titulos_cols[col], fontweight="bold")
            if col == 0:
                axes[idx, col].set_ylabel(NOMBRES_CLASES[clase], fontweight="bold", fontsize=11)
            axes[idx, col].set_xticks([])
            axes[idx, col].set_yticks([])

    plt.tight_layout()
    plt.savefig(salida / "02_comparacion_4_tecnicas.png", dpi=200)
    plt.close(fig)


def graficar_casos_extremos(casos: dict, salida: Path):
    """
    Grafica 3: Mejor caso, caso tipico y peor caso segun separabilidad de Otsu.
    """
    orden_casos = ["mejor", "tipico", "peor"]
    titulos = {
        "mejor": "Mejor Caso (Alta Separabilidad Objeto-Fondo)",
        "tipico": "Caso Tipico (Separabilidad Mediana)",
        "peor": "Peor Caso (Baja Separabilidad / Sombras o Fondo Complejo)",
    }

    fig, axes = plt.subplots(3, 4, figsize=(16, 11))
    fig.suptitle(
        "Analisis de Sensibilidad: Mejor, Tipico y Peor Caso en Binarizacion Otsu",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )

    for fila, clave in enumerate(orden_casos):
        c = casos[clave]
        axes[fila, 0].imshow(c["img_gray"], cmap="gray", vmin=0, vmax=255)
        axes[fila, 0].set_title(f"{c['nombre_clase']} ({c['archivo']})\n{titulos[clave]}", fontsize=9)
        axes[fila, 0].axis("off")

        axes[fila, 1].hist(c["img_gray"].ravel(), bins=256, range=(0, 256), color="#6c757d")
        axes[fila, 1].axvline(UMBRAL_MANUAL_FIJO, color="#e63946", linestyle="--", label="Manual 127")
        axes[fila, 1].axvline(c["u_otsu"], color="#2a9d8f", linewidth=2, label=f"Otsu {c['u_otsu']:.0f}")
        axes[fila, 1].set_title(f"Separabilidad eta = {c['separabilidad']:.3f}", fontsize=9)
        axes[fila, 1].legend(fontsize=8)

        axes[fila, 2].imshow(c["mask_manual"], cmap="gray", vmin=0, vmax=255)
        axes[fila, 2].set_title("Manual (T=127)", fontsize=9)
        axes[fila, 2].axis("off")

        axes[fila, 3].imshow(c["mask_otsu"], cmap="gray", vmin=0, vmax=255)
        axes[fila, 3].set_title(f"Otsu (T={c['u_otsu']:.0f})", fontsize=9)
        axes[fila, 3].axis("off")

    plt.tight_layout()
    plt.savefig(salida / "03_casos_destacados_otsu.png", dpi=200)
    plt.close(fig)


def graficar_resumen_cuantitativo(df: pd.DataFrame, salida: Path):
    """
    Grafica 4: Barras comparativas de umbral Otsu promedio por clase
    y separabilidad/fragmentacion entre las 4 tecnicas.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle(
        "Metricas Cuantitativas sobre el Dataset Completo (200 Imagenes)",
        fontsize=13,
        fontweight="bold",
    )

    # Panel izquierdo: Umbral Otsu promedio +- std por clase
    df_otsu = df[df["tecnica"] == "Otsu Estandar"]
    stats_clase = (
        df_otsu.groupby("nombre_clase")["umbral_aplicado"]
        .agg(["mean", "std"])
        .reindex(["Bus", "Jeep", "Tractor", "Cohete"])
    )

    colores = ["#264653", "#2a9d8f", "#e9c46a", "#e76f51"]
    axes[0].bar(
        stats_clase.index,
        stats_clase["mean"],
        yerr=stats_clase["std"],
        capsize=6,
        color=colores,
        edgecolor="black",
        alpha=0.9,
    )
    axes[0].axhline(UMBRAL_MANUAL_FIJO, color="red", linestyle="--", label="Umbral Manual Fijo (127)")
    axes[0].set_ylabel("Valor de Umbral (0 - 255)")
    axes[0].set_title("Umbral Otsu Promedio +- Desv. Estandar por Clase")
    axes[0].set_ylim([0, 220])
    axes[0].legend()

    # Panel derecho: Densidad de contornos (ruido/fragmentacion) por tecnica
    stats_tec = (
        df.groupby("tecnica")["densidad_contornos_10k"]
        .mean()
        .reindex(TECNICAS_ORDEN)
    )
    axes[1].bar(
        stats_tec.index,
        stats_tec.values,
        color=["#e63946", "#2a9d8f", "#457b9d", "#f4a261"],
        edgecolor="black",
        alpha=0.9,
    )
    axes[1].set_ylabel("Contornos por cada 10,000 pixeles (Menor = menos ruido)")
    axes[1].set_title("Fragmentacion / Ruido de Contornos por Tecnica")
    axes[1].tick_params(axis="x", rotation=15)

    plt.tight_layout()
    plt.savefig(salida / "04_metricas_cuantitativas_dataset.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Ejecucion principal del pipeline
# ---------------------------------------------------------------------------

def main():
    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
    registros_imgs = obtener_lista_imagenes()
    print(f"[INFO] Total de imagenes encontradas: {len(registros_imgs)}")

    filas_resultados = []
    muestras_por_clase = {}
    historial_otsu = []

    for idx, reg in enumerate(registros_imgs):
        img_gray = cv2.imread(str(reg["ruta_img"]), cv2.IMREAD_GRAYSCALE)
        if img_gray is None:
            continue

        img_clahe = None
        if reg["ruta_clahe"] is not None:
            img_clahe = cv2.imread(str(reg["ruta_clahe"]), cv2.IMREAD_GRAYSCALE)

        # Ejecutar las 4 tecnicas
        u_man, mask_man, t_man = binarizar_manual(img_gray, UMBRAL_MANUAL_FIJO)
        u_otsu, mask_otsu, t_otsu = binarizar_otsu(img_gray)
        u_gauss, mask_gauss, t_gauss = binarizar_otsu_gaussiano(img_gray)
        u_clahe, mask_clahe, t_clahe = binarizar_otsu_clahe(img_gray, img_clahe)

        salidas = [
            ("Manual (T=127)", u_man, mask_man, t_man),
            ("Otsu Estandar", u_otsu, mask_otsu, t_otsu),
            ("Otsu + Gaussiano", u_gauss, mask_gauss, t_gauss),
            ("Otsu + CLAHE", u_clahe, mask_clahe, t_clahe),
        ]

        for nombre_tec, umbral_val, mascara_bin, tiempo_ms in salidas:
            metricas = calcular_metricas_binarias(img_gray, mascara_bin, umbral_val)
            fila = {
                "clase": reg["clase"],
                "nombre_clase": reg["nombre_clase"],
                "archivo": reg["archivo"],
                "tecnica": nombre_tec,
                "tiempo_ms": round(tiempo_ms, 4),
                **metricas,
            }
            filas_resultados.append(fila)

            if nombre_tec == "Otsu Estandar":
                historial_otsu.append({
                    "clase": reg["clase"],
                    "nombre_clase": reg["nombre_clase"],
                    "archivo": reg["archivo"],
                    "separabilidad": metricas["separabilidad_otsu"],
                    "u_otsu": u_otsu,
                    "img_gray": img_gray,
                    "mask_manual": mask_man,
                    "mask_otsu": mask_otsu,
                })

        # Guardar una muestra representativa por clase (indice ~10 de cada clase)
        if reg["clase"] not in muestras_por_clase and (idx % 50 == 10 or idx == len(registros_imgs) - 1):
            muestras_por_clase[reg["clase"]] = {
                "img_gray": img_gray,
                "u_otsu": u_otsu,
                "mask_manual": mask_man,
                "mask_otsu": mask_otsu,
                "mask_gauss": mask_gauss,
                "mask_clahe": mask_clahe,
            }

    df = pd.DataFrame(filas_resultados)

    # Exportar tablas CSV para el informe y diapositivas
    df.to_csv(CARPETA_SALIDA / "metricas_por_imagen.csv", index=False)

    resumen_tecnica = df.groupby("tecnica").agg(
        umbral_promedio=("umbral_aplicado", "mean"),
        umbral_std=("umbral_aplicado", "std"),
        porcentaje_blanco_prom=("porcentaje_blanco", "mean"),
        separabilidad_prom=("separabilidad_otsu", "mean"),
        separabilidad_std=("separabilidad_otsu", "std"),
        densidad_contornos_prom=("densidad_contornos_10k", "mean"),
        tiempo_ms_prom=("tiempo_ms", "mean"),
    ).round(4)
    resumen_tecnica.to_csv(CARPETA_SALIDA / "resumen_por_tecnica.csv")

    resumen_clase = df.groupby(["nombre_clase", "tecnica"]).agg(
        umbral_promedio=("umbral_aplicado", "mean"),
        umbral_std=("umbral_aplicado", "std"),
        separabilidad_prom=("separabilidad_otsu", "mean"),
        densidad_contornos_prom=("densidad_contornos_10k", "mean"),
    ).round(4)
    resumen_clase.to_csv(CARPETA_SALIDA / "resumen_por_clase.csv")

    # Identificar mejor, tipico y peor caso segun separabilidad de Otsu
    historial_ordenado = sorted(historial_otsu, key=lambda x: x["separabilidad"])
    casos_extremos = {
        "peor": historial_ordenado[0],
        "tipico": historial_ordenado[len(historial_ordenado) // 2],
        "mejor": historial_ordenado[-1],
    }

    # Generar las 4 figuras PNG
    graficar_histogramas_y_umbrales(muestras_por_clase, CARPETA_SALIDA)
    graficar_comparacion_4_tecnicas(muestras_por_clase, CARPETA_SALIDA)
    graficar_casos_extremos(casos_extremos, CARPETA_SALIDA)
    graficar_resumen_cuantitativo(df, CARPETA_SALIDA)

    print("\n--- RESUMEN POR TECNICA (CHALLENGE 4) ---")
    print(resumen_tecnica.to_string())
    print(f"\n[OK] Resultados y graficas guardados en: {CARPETA_SALIDA}/")


if __name__ == "__main__":
    main()