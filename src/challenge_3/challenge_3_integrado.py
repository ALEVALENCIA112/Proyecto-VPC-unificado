"""
challenge_3_integrado.py
------------------------
Challenge 3 - Ecualizacion de Histograma (Vision por Computador, UPS).

Integrado al pipeline oficial del proyecto (dataset oficial de 200 imagenes:
school_bus, jeep, tractor y space_shuttle).

Lee automaticamente las imagenes en escala de grises generadas por Challenge 1
(resultados/challenge_1/integrado/grises/) o, en su defecto, directamente desde
data/dataset_final/.

Compara 4 versiones por imagen:
  1. Original (escala de grises)
  2. Ampliacion de histograma (Contrast Stretching, percentiles 2% - 98%)
  3. Ecualizacion Global (cv2.equalizeHist)
  4. CLAHE (cv2.createCLAHE con clipLimit=2.0 y tileGridSize=(8, 8))

Genera en resultados/challenge_3/:
  - CSVs de metricas por imagen, tecnica, condicion, clase y sensibilidad CLAHE
  - 5 graficas PNG listas para Colab, GitHub y diapositivas
  - Carpeta clahe/<clase>/*.png con las 200 imagenes mejoradas con CLAHE
"""

from pathlib import Path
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
CARPETA_SALIDA = Path("resultados/challenge_3")
CARPETA_CLAHE_OUT = CARPETA_SALIDA / "clahe"

CLASES_ORDEN = ["school_bus", "jeep", "tractor", "space_shuttle"]
NOMBRES_CLASES = {
    "school_bus": "Bus",
    "jeep": "Jeep",
    "tractor": "Tractor",
    "space_shuttle": "Cohete",
}

GRUPOS_ORDEN = ["Subexpuesta", "Sobreexpuesta", "Bajo contraste", "Normal"]
GRUPOS_PROBLEMA = ["Subexpuesta", "Sobreexpuesta", "Bajo contraste"]
TECNICAS_ORDEN = [
    "Original",
    "Ampliacion",
    "Ecualizacion Global",
    "CLAHE",
]

# Umbrales de iluminacion del grupo (Seleccion_Contraste.R)
UMBRAL_SUBEXPUESTA = 70.0
UMBRAL_SOBREEXPUESTA = 150.0
UMBRAL_BAJO_CONTRASTE = 50.0

# Parametros base de CLAHE
CLAHE_CLIP_BASE = 2.0
CLAHE_TILE_BASE = (8, 8)

# Rejilla para analisis de sensibilidad de CLAHE
CLIP_LIMITS_GRID = [1.0, 2.0, 4.0, 8.0]
TILE_GRIDS = [(4, 4), (8, 8), (16, 16)]

COLORES_TECNICAS = {
    "Original": "#607D8B",
    "Ampliacion": "#2196F3",
    "Ecualizacion Global": "#FF9800",
    "CLAHE": "#2E7D32",
}


# ---------------------------------------------------------------------------
# 1. Procesamiento de imagen (4 tecnicas)
# ---------------------------------------------------------------------------

def clasificar_iluminacion(img_gris):
    """Clasifica la condicion de iluminacion segun media y desviacion."""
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
    Aplica ampliacion lineal de histograma (Contrast Stretching) usando
    percentiles 2% y 98% para evitar sensibilidad a pixeles atipicos.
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
    """Devuelve las 4 versiones procesadas de la imagen en escala de grises."""
    return {
        "Original": img_gris,
        "Ampliacion": aplicar_ampliacion_histograma(img_gris),
        "Ecualizacion Global": aplicar_ecualizacion_global(img_gris),
        "CLAHE": aplicar_clahe(img_gris, CLAHE_CLIP_BASE, CLAHE_TILE_BASE),
    }


# ---------------------------------------------------------------------------
# 2. Metricas cuantitativas
# ---------------------------------------------------------------------------

def calcular_entropia(img_gris):
    """Calcula la entropia de Shannon (bits) del histograma de 256 niveles."""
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
    """Calcula todas las metricas cuantitativas para una imagen."""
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


# ---------------------------------------------------------------------------
# 3. Carga del dataset oficial (200 imagenes) y evaluacion
# ---------------------------------------------------------------------------

def detectar_fuente_imagenes():
    """
    Usa primero las imagenes en grises generadas por Challenge 1.
    Si aun no existen, lee directamente desde data/dataset_final/.
    """
    if RUTA_GRISES_C1.exists():
        total_c1 = sum(
            len(list((RUTA_GRISES_C1 / c).glob("*.png")))
            for c in CLASES_ORDEN
            if (RUTA_GRISES_C1 / c).exists()
        )
        if total_c1 > 0:
            return RUTA_GRISES_C1, "*.png"

    if RUTA_DATASET_FINAL.exists():
        return RUTA_DATASET_FINAL, "*.jpg"

    raise FileNotFoundError(
        "No se encontro ni 'resultados/challenge_1/integrado/grises' "
        "ni 'data/dataset_final'. Ejecuta antes la carga de todas.zip o Challenge 1."
    )


def cargar_imagenes_oficiales():
    """Carga las 4 clases oficiales en escala de grises y asigna su condicion."""
    carpeta_base, patron = detectar_fuente_imagenes()
    print(f"Fuente de imagenes detectada: {carpeta_base} ({patron})")

    registros = []
    for clase in CLASES_ORDEN:
        carpeta_clase = carpeta_base / clase
        if not carpeta_clase.exists():
            continue

        archivos = sorted(carpeta_clase.glob(patron))
        print(f"  - {clase} ({NOMBRES_CLASES[clase]}): {len(archivos)} imagenes")

        for ruta in archivos:
            img_gris = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
            if img_gris is None:
                continue

            registros.append(
                {
                    "clase": clase,
                    "clase_nombre": NOMBRES_CLASES[clase],
                    "grupo": clasificar_iluminacion(img_gris),
                    "archivo": ruta.name,
                    "ruta": ruta,
                    "img": img_gris,
                }
            )

    if len(registros) == 0:
        raise RuntimeError(f"No se pudieron cargar imagenes desde '{carpeta_base}'.")

    return registros


def evaluar_dataset(registros):
    """Evalua las 4 tecnicas en todas las imagenes y guarda las salidas CLAHE."""
    filas = []
    for item in registros:
        versiones = procesar_imagen_todas_tecnicas(item["img"])

        # Guardar imagen mejorada con CLAHE para uso posterior (ej. Challenge 4)
        ruta_clahe = CARPETA_CLAHE_OUT / item["clase"] / f"{Path(item['archivo']).stem}.png"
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
    """Calcula media y desviacion estandar por las columnas indicadas."""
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


def evaluar_sensibilidad_clahe(registros):
    """Evalua combinaciones de clipLimit y tileGridSize sobre las 200 imagenes."""
    filas = []
    for tile in TILE_GRIDS:
        etiqueta_tile = f"{tile[0]}x{tile[1]}"
        for clip in CLIP_LIMITS_GRID:
            medias, desvs, entropias, gradientes, saturaciones = [], [], [], [], []
            for item in registros:
                img_clahe = aplicar_clahe(item["img"], clip_limit=clip, tile_grid=tile)
                m = calcular_metricas(img_clahe)
                medias.append(m["media"])
                desvs.append(m["desviacion"])
                entropias.append(m["entropia"])
                gradientes.append(m["gradiente_medio"])
                saturaciones.append(m["saturacion_pct"])

            filas.append(
                {
                    "clip_limit": clip,
                    "tile_grid": etiqueta_tile,
                    "n_imagenes": len(registros),
                    "media_media": round(float(np.mean(medias)), 3),
                    "media_de": round(float(np.std(medias, ddof=1)), 3),
                    "desviacion_media": round(float(np.mean(desvs)), 3),
                    "desviacion_de": round(float(np.std(desvs, ddof=1)), 3),
                    "entropia_media": round(float(np.mean(entropias)), 4),
                    "entropia_de": round(float(np.std(entropias, ddof=1)), 4),
                    "gradiente_media": round(float(np.mean(gradientes)), 3),
                    "gradiente_de": round(float(np.std(gradientes, ddof=1)), 3),
                    "saturacion_media": round(float(np.mean(saturaciones)), 3),
                    "saturacion_de": round(float(np.std(saturaciones, ddof=1)), 3),
                }
            )

    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# 4. Generacion de las 5 graficas PNG con plt.subplot()
# ---------------------------------------------------------------------------

def graficar_casos_destacados(registros, df_metricas, ruta_salida):
    """
    Grafica 01: Mejor mejora CLAHE, caso tipico (mediana) y fallo de
    ecualizacion global (mayor saturacion o perdida de entropia vs CLAHE).
    """
    puntajes = []
    for idx, item in enumerate(registros):
        sub = df_metricas[
            (df_metricas["clase"] == item["clase"])
            & (df_metricas["archivo"] == item["archivo"])
        ].set_index("tecnica")

        ganancia_clahe = (
            (sub.loc["CLAHE", "desviacion"] - sub.loc["Original", "desviacion"]) / 40.0
            + (sub.loc["CLAHE", "entropia"] - sub.loc["Original", "entropia"])
        )
        fallo_eq = (
            (sub.loc["Ecualizacion Global", "saturacion_pct"] - sub.loc["CLAHE", "saturacion_pct"])
            + 5.0 * (sub.loc["CLAHE", "entropia"] - sub.loc["Ecualizacion Global", "entropia"])
        )
        puntajes.append((idx, ganancia_clahe, fallo_eq))

    orden_gan = sorted(puntajes, key=lambda x: x[1], reverse=True)
    idx_mejor = orden_gan[0][0]

    orden_fallo = sorted(puntajes, key=lambda x: x[2], reverse=True)
    idx_peor = orden_fallo[0][0] if orden_fallo[0][0] != idx_mejor else orden_fallo[1][0]

    mitad = len(orden_gan) // 2
    idx_tipico = orden_gan[mitad][0]
    for paso in range(len(orden_gan)):
        cand = orden_gan[(mitad + paso) % len(orden_gan)][0]
        if cand not in (idx_mejor, idx_peor):
            idx_tipico = cand
            break

    casos = [
        ("Mejor mejora (CLAHE)", registros[idx_mejor]),
        ("Caso tipico (mediana)", registros[idx_tipico]),
        ("Fallo Ec. Global (artefactos/perdida)", registros[idx_peor]),
    ]

    plt.figure(figsize=(15, 10.5))
    pos = 1
    for titulo_fila, item in casos:
        versiones = procesar_imagen_todas_tecnicas(item["img"])
        for col_idx, tecnica in enumerate(TECNICAS_ORDEN):
            img_t = versiones[tecnica]
            m = calcular_metricas(img_t)

            plt.subplot(3, 4, pos)
            plt.imshow(img_t, cmap="gray", vmin=0, vmax=255)
            plt.xticks([])
            plt.yticks([])
            plt.title(
                f"{tecnica}\nmu={m['media']:.1f} | DE={m['desviacion']:.1f} | H={m['entropia']:.2f}",
                fontsize=9.2,
                pad=5,
            )
            if col_idx == 0:
                plt.ylabel(
                    f"{titulo_fila}\n[{item['clase_nombre']} - {item['grupo']}]\n{item['archivo']}",
                    fontsize=9.2,
                    fontweight="bold",
                )
            pos += 1

    plt.suptitle(
        f"Challenge 3: Casos Destacados sobre el Dataset Oficial (n = {len(registros)} imagenes)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0.02, 0.01, 0.99, 0.94])
    plt.savefig(ruta_salida, dpi=150)
    plt.close()


def graficar_ejemplos_histogramas_por_grupo(registros, ruta_salida):
    """
    Grafica 02: Ejemplo representativo e histograma para cada condicion
    de iluminacion problematica (Subexpuesta, Sobreexpuesta, Bajo contraste).
    """
    ejemplos = []
    clases_pref = ["tractor", "space_shuttle", "jeep"]

    for i, grupo in enumerate(GRUPOS_PROBLEMA):
        cands = [r for r in registros if r["grupo"] == grupo]
        if len(cands) == 0:
            # Si ninguna imagen cumple el umbral exacto, tomamos la mas extrema
            if grupo == "Subexpuesta":
                cands = sorted(registros, key=lambda r: float(np.mean(r["img"])))[:5]
            elif grupo == "Sobreexpuesta":
                cands = sorted(registros, key=lambda r: float(np.mean(r["img"])), reverse=True)[:5]
            else:
                cands = sorted(registros, key=lambda r: float(np.std(r["img"])))[:5]

        pref = [r for r in cands if r["clase"] == clases_pref[i]]
        lista_uso = pref if len(pref) > 0 else cands

        if grupo == "Bajo contraste":
            ordenados = sorted(lista_uso, key=lambda r: float(np.std(r["img"])))
        else:
            ordenados = sorted(lista_uso, key=lambda r: float(np.mean(r["img"])))
        ejemplos.append((grupo, ordenados[len(ordenados) // 2]))

    plt.figure(figsize=(15, 16))
    for fila_g, (grupo, item) in enumerate(ejemplos):
        versiones = procesar_imagen_todas_tecnicas(item["img"])
        fila_img = fila_g * 2
        fila_hist = fila_g * 2 + 1

        for col_idx, tecnica in enumerate(TECNICAS_ORDEN):
            img_t = versiones[tecnica]
            m = calcular_metricas(img_t)

            plt.subplot(6, 4, fila_img * 4 + col_idx + 1)
            plt.imshow(img_t, cmap="gray", vmin=0, vmax=255)
            plt.xticks([])
            plt.yticks([])
            plt.title(
                f"{tecnica} (DE={m['desviacion']:.1f}, H={m['entropia']:.2f})",
                fontsize=9,
                pad=4,
            )
            if col_idx == 0:
                plt.ylabel(
                    f"{grupo}\n({item['clase_nombre']}/{item['archivo']})",
                    fontsize=9.5,
                    fontweight="bold",
                )

            plt.subplot(6, 4, fila_hist * 4 + col_idx + 1)
            hist = cv2.calcHist([img_t], [0], None, [256], [0, 256]).ravel()
            plt.fill_between(
                range(256), hist, color=COLORES_TECNICAS[tecnica], alpha=0.75
            )
            plt.xlim(0, 255)
            plt.ylim(bottom=0, top=max(float(np.max(hist)) * 1.15, 10.0))
            plt.xlabel("Intensidad (0-255)", fontsize=8)
            if col_idx == 0:
                plt.ylabel("Pixeles", fontsize=8.5)
            plt.tick_params(labelsize=7.5)
            plt.grid(axis="y", linestyle="--", alpha=0.35)

    plt.suptitle(
        "Ejemplos e Histogramas por Condicion de Iluminacion (Subexpuesta, Sobreexpuesta, Bajo contraste)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.965], h_pad=1.2)
    plt.savefig(ruta_salida, dpi=150)
    plt.close()


def graficar_comparacion_metricas(df_resumen_tecnica, ruta_salida):
    """Grafica 03: Barras comparativas (Media +- DE) entre las 4 tecnicas."""
    metricas_cfg = [
        ("desviacion", "Contraste Global (DE de intensidad)", "Desviacion estandar"),
        ("entropia", "Entropia de Shannon (bits)", "Entropia (bits)"),
        ("media", "Brillo Medio (0-255)", "Intensidad media"),
        ("gradiente_medio", "Nitidez / Gradiente Medio (Sobel)", "Gradiente medio"),
    ]

    df_ord = df_resumen_tecnica.set_index("tecnica").loc[TECNICAS_ORDEN].reset_index()
    etiquetas_x = [
        "Original",
        "Ampliacion\n(2%-98%)",
        "Ecualizacion\nGlobal",
        "CLAHE\n(2.0, 8x8)",
    ]
    colores = [COLORES_TECNICAS[t] for t in TECNICAS_ORDEN]
    pos = np.arange(len(TECNICAS_ORDEN))

    plt.figure(figsize=(13.5, 9.5))
    for i, (col, titulo, ylabel) in enumerate(metricas_cfg, start=1):
        plt.subplot(2, 2, i)
        medias = df_ord[f"{col}_media"].values
        desvs = df_ord[f"{col}_de"].values
        err_inf = np.minimum(medias, desvs)

        barras = plt.bar(
            pos,
            medias,
            yerr=[err_inf, desvs],
            capsize=5,
            color=colores,
            alpha=0.88,
            edgecolor="#263238",
            linewidth=0.8,
            width=0.58,
        )

        max_tope = float(np.max(medias + desvs))
        techo = max_tope * 1.24 if max_tope > 0 else 1.0
        if col == "entropia":
            techo = max(techo, 9.2)

        plt.ylim(bottom=0, top=techo)
        plt.xticks(pos, etiquetas_x, fontsize=9)
        plt.ylabel(ylabel, fontsize=9.5)
        plt.title(titulo, fontsize=11, fontweight="bold", pad=8)
        plt.grid(axis="y", linestyle="--", alpha=0.35)

        for idx_b, barra in enumerate(barras):
            altura = medias[idx_b] + desvs[idx_b]
            plt.text(
                barra.get_x() + barra.get_width() / 2.0,
                altura + techo * 0.025,
                f"{medias[idx_b]:.2f} ± {desvs[idx_b]:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    n_total = int(df_ord["n_imagenes"].iloc[0])
    plt.suptitle(
        f"Comparacion Cuantitativa por Tecnica (Media ± DE, n = {n_total} imagenes)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.94])
    plt.savefig(ruta_salida, dpi=150)
    plt.close()


def graficar_sensibilidad_clahe(df_sens, ruta_salida):
    """Grafica 04: Sensibilidad de CLAHE variando clipLimit y tileGridSize."""
    metricas_cfg = [
        ("desviacion_media", "Contraste Promedio (DE)", "Desviacion estandar", 0.0),
        ("entropia_media", "Entropia Promedio (bits)", "Entropia (bits)", 6.0),
        ("gradiente_media", "Gradiente Medio (Detalle / Ruido)", "Gradiente Sobel", 0.0),
    ]
    estilos = {
        "4x4": ("#1E88E5", "o", "-"),
        "8x8": ("#2E7D32", "s", "-"),
        "16x16": ("#D81B60", "^", "--"),
    }

    plt.figure(figsize=(15, 5.2))
    for i, (col, titulo, ylabel, ymin_base) in enumerate(metricas_cfg, start=1):
        plt.subplot(1, 3, i)
        for tile_str, (color, marker, ls) in estilos.items():
            sub = df_sens[df_sens["tile_grid"] == tile_str].sort_values("clip_limit")
            plt.plot(
                sub["clip_limit"],
                sub[col],
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=2.0,
                markersize=7,
                label=f"tileGridSize = {tile_str}",
            )

        punto_base = df_sens[
            (df_sens["clip_limit"] == CLAHE_CLIP_BASE)
            & (df_sens["tile_grid"] == "8x8")
        ]
        if len(punto_base) > 0:
            val_base = float(punto_base[col].iloc[0])
            plt.scatter(
                [CLAHE_CLIP_BASE],
                [val_base],
                color="#FFD600",
                edgecolor="#000000",
                s=150,
                zorder=6,
                label="Config. base (2.0, 8x8)",
            )

        val_max = float(df_sens[col].max())
        val_min = float(df_sens[col].min())
        if col == "entropia_media":
            plt.ylim(
                bottom=max(0.0, min(ymin_base, val_min - 0.3)),
                top=min(8.2, val_max + 0.35),
            )
        else:
            plt.ylim(bottom=0.0, top=val_max * 1.18)

        plt.xticks(CLIP_LIMITS_GRID, [str(c) for c in CLIP_LIMITS_GRID])
        plt.xlabel("clipLimit", fontsize=10)
        plt.ylabel(ylabel, fontsize=10)
        plt.title(titulo, fontsize=11, fontweight="bold", pad=8)
        plt.grid(True, linestyle="--", alpha=0.35)
        plt.legend(fontsize=8.5, loc="best")

    plt.suptitle(
        "Analisis de Sensibilidad de Parametros en CLAHE (clipLimit y tileGridSize)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.92])
    plt.savefig(ruta_salida, dpi=150)
    plt.close()


def graficar_comparacion_entre_clases(df_metricas, ruta_salida):
    """
    Grafica 05: Comparacion entre las 4 clases oficiales (Bus, Jeep, Tractor,
    Cohete) de equalizeHist vs CLAHE (con Original como base) en contraste y
    entropia promedio.
    """
    clases_presentes = [c for c in CLASES_ORDEN if c in df_metricas["clase"].unique()]
    tecnicas_comp = ["Original", "Ecualizacion Global", "CLAHE"]
    etiquetas_leg = {
        "Original": "Original (base)",
        "Ecualizacion Global": "equalizeHist (Global)",
        "CLAHE": "CLAHE (2.0, 8x8)",
    }

    metricas_cfg = [
        ("desviacion", "Contraste Promedio por Clase (DE)", "Desviacion estandar"),
        ("entropia", "Entropia Promedio por Clase (bits)", "Entropia (bits)"),
    ]

    x = np.arange(len(clases_presentes))
    ancho = 0.25

    plt.figure(figsize=(14.5, 5.8))
    for i, (col, titulo, ylabel) in enumerate(metricas_cfg, start=1):
        plt.subplot(1, 2, i)
        max_altura = 0.0

        for j, tecnica in enumerate(tecnicas_comp):
            medias, desvs = [], []
            for clase in clases_presentes:
                sub = df_metricas[
                    (df_metricas["clase"] == clase)
                    & (df_metricas["tecnica"] == tecnica)
                ]
                medias.append(float(sub[col].mean()))
                desvs.append(float(sub[col].std(ddof=1)))

            medias = np.array(medias)
            desvs = np.array(desvs)
            err_inf = np.minimum(medias, desvs)
            despl = (j - 1) * ancho

            barras = plt.bar(
                x + despl,
                medias,
                width=ancho,
                yerr=[err_inf, desvs],
                capsize=3.5,
                color=COLORES_TECNICAS[tecnica],
                alpha=0.88,
                edgecolor="#263238",
                linewidth=0.8,
                label=etiquetas_leg[tecnica],
            )
            max_altura = max(max_altura, float(np.max(medias + desvs)))

            for idx_b, barra in enumerate(barras):
                y_txt = medias[idx_b] + desvs[idx_b]
                plt.text(
                    barra.get_x() + barra.get_width() / 2.0,
                    y_txt + (0.20 if col == "entropia" else 2.2),
                    f"{medias[idx_b]:.1f}" if col == "desviacion" else f"{medias[idx_b]:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="bold",
                )

        techo = max_altura * 1.38 if col != "entropia" else max(max_altura * 1.28, 10.6)
        plt.ylim(bottom=0, top=techo)

        etiquetas_clases = []
        for clase in clases_presentes:
            n_c = len(
                df_metricas[
                    (df_metricas["clase"] == clase)
                    & (df_metricas["tecnica"] == "Original")
                ]
            )
            etiquetas_clases.append(f"{NOMBRES_CLASES[clase]}\n(n = {n_c})")

        plt.xticks(x, etiquetas_clases, fontsize=9.5)
        plt.ylabel(ylabel, fontsize=10)
        plt.title(titulo, fontsize=11.5, fontweight="bold", pad=8)
        plt.grid(axis="y", linestyle="--", alpha=0.35)
        plt.legend(fontsize=8.3, loc="upper center", ncol=3, framealpha=0.95)

    plt.suptitle(
        "Comparacion Entre las 4 Clases: equalizeHist vs CLAHE en Contraste y Entropia (Media ± DE)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.92])
    plt.savefig(ruta_salida, dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# 5. Flujo principal
# ---------------------------------------------------------------------------

def main():
    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
    CARPETA_CLAHE_OUT.mkdir(parents=True, exist_ok=True)

    print("=== CHALLENGE 3: ECUALIZACION DE HISTOGRAMA ===")
    registros = cargar_imagenes_oficiales()
    print(f"Total de imagenes cargadas: {len(registros)}")

    # Mostrar conteo por condicion de iluminacion
    print("\nDistribucion por condicion de iluminacion (umbrales <70, >150, DE<50):")
    for g in GRUPOS_ORDEN:
        n_g = sum(1 for r in registros if r["grupo"] == g)
        print(f"  - {g}: {n_g} imagenes")

    # 1. Evaluar todas las imagenes con las 4 tecnicas
    df_metricas = evaluar_dataset(registros)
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

    # 5. Sensibilidad de CLAHE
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
