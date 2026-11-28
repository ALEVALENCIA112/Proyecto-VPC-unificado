"""
challenge3_ecualizacion.py
--------------------------
Challenge 3 - Ecualizacion de Histograma (Vision por Computador, UPS).

Evalua todas las imagenes presentes en dataset/<Clase>/<Condicion>/ comparando:
  1. Original (escala de grises)
  2. Ampliacion de histograma (Contrast Stretching, percentiles 2% - 98%)
  3. Ecualizacion global (cv2.equalizeHist)
  4. CLAHE (cv2.createCLAHE con clipLimit=2.0 y tileGridSize=(8, 8))

Genera CSVs de metricas, analisis de sensibilidad de CLAHE y 5 graficas PNG
en la carpeta resultados_challenge3/.
"""

import os
import cv2
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Configuracion de rutas y parametros
CARPETA_DATASET = "dataset"
CARPETA_RESULTADOS = "resultados_challenge3"

GRUPOS_ORDEN = ["Subexpuesta", "Sobreexpuesta", "Bajo contraste"]
TECNICAS_ORDEN = [
    "Original",
    "Ampliacion",
    "Ecualizacion Global",
    "CLAHE",
]

# Parametros base de CLAHE
CLAHE_CLIP_BASE = 2.0
CLAHE_TILE_BASE = (8, 8)

# Rejilla para analisis de sensibilidad de CLAHE
CLIP_LIMITS_GRID = [1.0, 2.0, 4.0, 8.0]
TILE_GRIDS = [(4, 4), (8, 8), (16, 16)]

# Paleta sobria y consistente para las graficas
COLORES_TECNICAS = {
    "Original": "#607D8B",
    "Ampliacion": "#2196F3",
    "Ecualizacion Global": "#FF9800",
    "CLAHE": "#2E7D32",
}


# ---------------------------------------------------------------------------
# 1. Funciones de procesamiento de imagen
# ---------------------------------------------------------------------------

def aplicar_ampliacion_histograma(img_gris):
    """
    Aplica ampliacion lineal de histograma (Contrast Stretching) usando los
    percentiles 2% y 98% para evitar sensibilidad a pixeles atipicos en 0 o 255.
    """
    p_bajo, p_alto = np.percentile(img_gris, (2, 98))
    if p_alto <= p_bajo:
        return img_gris.copy()

    estirada = (img_gris.astype(np.float64) - p_bajo) * 255.0 / (p_alto - p_bajo)
    estirada = np.clip(estirada, 0, 255).astype(np.uint8)
    return estirada


def aplicar_ecualizacion_global(img_gris):
    """Aplica ecualizacion global de histograma con OpenCV."""
    return cv2.equalizeHist(img_gris)


def aplicar_clahe(img_gris, clip_limit=CLAHE_CLIP_BASE, tile_grid=CLAHE_TILE_BASE):
    """Aplica CLAHE (Contrast Limited Adaptive Histogram Equalization)."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    return clahe.apply(img_gris)


def procesar_imagen_todas_tecnicas(img_gris):
    """Devuelve un diccionario con las 4 versiones de la imagen."""
    return {
        "Original": img_gris,
        "Ampliacion": aplicar_ampliacion_histograma(img_gris),
        "Ecualizacion Global": aplicar_ecualizacion_global(img_gris),
        "CLAHE": aplicar_clahe(img_gris, CLAHE_CLIP_BASE, CLAHE_TILE_BASE),
    }


# ---------------------------------------------------------------------------
# 2. Calculo de metricas cuantitativas
# ---------------------------------------------------------------------------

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
    magnitud = np.sqrt(gx * gx + gy * gy)
    return float(np.mean(magnitud))


def calcular_metricas(img_gris):
    """Calcula todas las metricas de evaluacion para una imagen en grises."""
    media = float(np.mean(img_gris))
    desviacion = float(np.std(img_gris))
    entropia = calcular_entropia(img_gris)
    gradiente = calcular_gradiente_medio(img_gris)
    rango_dinamico = float(np.percentile(img_gris, 99) - np.percentile(img_gris, 1))
    saturacion_pct = float(100.0 * np.mean((img_gris <= 5) | (img_gris >= 250)))

    return {
        "media": round(media, 3),
        "desviacion": round(desviacion, 3),
        "entropia": round(entropia, 4),
        "gradiente_medio": round(gradiente, 3),
        "rango_dinamico": round(rango_dinamico, 2),
        "saturacion_pct": round(saturacion_pct, 3),
    }


# ---------------------------------------------------------------------------
# 3. Carga del dataset y evaluacion
# ---------------------------------------------------------------------------

def cargar_lista_imagenes(carpeta_dataset):
    """
    Escanea dataset/<Clase>/<Grupo>/ y devuelve la lista de imagenes a evaluar.
    Permite agregar facilmente nuevas clases (Clase 2, Clase 3, etc.).
    """
    extensiones = (".jpg", ".jpeg", ".png", ".bmp")
    registros = []

    clases = sorted(os.listdir(carpeta_dataset))
    for clase in clases:
        ruta_clase = os.path.join(carpeta_dataset, clase)
        if not os.path.isdir(ruta_clase):
            continue

        for grupo in GRUPOS_ORDEN:
            ruta_grupo = os.path.join(ruta_clase, grupo)
            if not os.path.isdir(ruta_grupo):
                continue

            archivos = sorted(os.listdir(ruta_grupo))
            for archivo in archivos:
                if not archivo.lower().endswith(extensiones):
                    continue
                ruta_img = os.path.join(ruta_grupo, archivo)
                img_gris = cv2.imread(ruta_img, cv2.IMREAD_GRAYSCALE)
                if img_gris is None:
                    continue

                registros.append(
                    {
                        "clase": clase,
                        "grupo": grupo,
                        "archivo": archivo,
                        "ruta": ruta_img,
                        "img": img_gris,
                    }
                )

    return registros


def evaluar_dataset(registros):
    """Evalua las 4 tecnicas en todas las imagenes del dataset."""
    filas = []
    for item in registros:
        versiones = procesar_imagen_todas_tecnicas(item["img"])
        for tecnica in TECNICAS_ORDEN:
            metricas = calcular_metricas(versiones[tecnica])
            fila = {
                "clase": item["clase"],
                "grupo": item["grupo"],
                "archivo": item["archivo"],
                "tecnica": tecnica,
            }
            fila.update(metricas)
            filas.append(fila)

    return pd.DataFrame(filas)


def resumir_metricas(df, columnas_agrupacion):
    """Calcula media y desviacion estandar por grupo especificado."""
    cols_metricas = [
        "media",
        "desviacion",
        "entropia",
        "gradiente_medio",
        "rango_dinamico",
        "saturacion_pct",
    ]
    filas = []
    agrupado = df.groupby(columnas_agrupacion, sort=False)

    for clave, subdf in agrupado:
        fila = {}
        if isinstance(clave, tuple):
            for col, val in zip(columnas_agrupacion, clave):
                fila[col] = val
        else:
            fila[columnas_agrupacion[0]] = clave

        fila["n_imagenes"] = int(len(subdf))
        for m in cols_metricas:
            fila[f"{m}_media"] = round(float(subdf[m].mean()), 3)
            fila[f"{m}_de"] = round(float(subdf[m].std(ddof=1)), 3)
        filas.append(fila)

    return pd.DataFrame(filas)


def evaluar_sensibilidad_clahe(registros):
    """Evalua combinaciones de clipLimit y tileGridSize sobre todo el dataset."""
    filas = []
    for tile in TILE_GRIDS:
        etiqueta_tile = f"{tile[0]}x{tile[1]}"
        for clip in CLIP_LIMITS_GRID:
            medias = []
            desvs = []
            entropias = []
            gradientes = []
            saturaciones = []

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
# 4. Generacion de graficas con plt.subplot()
# ---------------------------------------------------------------------------

def graficar_casos_destacados(registros, df_metricas, ruta_salida):
    """
    Grafica 01: Mejor caso (mayor ganancia CLAHE), caso tipico (mediano)
    y peor caso / fallo de ecualizacion global (sobre-amplificacion o perdida
    de entropia respecto a CLAHE).
    """
    # Calcular puntajes por imagen
    puntajes = []
    for idx, item in enumerate(registros):
        sub = df_metricas[
            (df_metricas["clase"] == item["clase"])
            & (df_metricas["grupo"] == item["grupo"])
            & (df_metricas["archivo"] == item["archivo"])
        ].set_index("tecnica")

        ganancia_clahe = (
            (sub.loc["CLAHE", "desviacion"] - sub.loc["Original", "desviacion"]) / 40.0
            + (sub.loc["CLAHE", "entropia"] - sub.loc["Original", "entropia"])
        )
        # Fallo de ecualizacion global: alta saturacion o perdida de entropia vs CLAHE
        fallo_eq = (
            (sub.loc["Ecualizacion Global", "saturacion_pct"] - sub.loc["CLAHE", "saturacion_pct"])
            + 5.0 * (sub.loc["CLAHE", "entropia"] - sub.loc["Ecualizacion Global", "entropia"])
        )
        puntajes.append((idx, ganancia_clahe, fallo_eq))

    # Mejor caso CLAHE
    orden_ganancia = sorted(puntajes, key=lambda x: x[1], reverse=True)
    idx_mejor = orden_ganancia[0][0]

    # Peor caso / fallo de ecualizacion global (distinto del mejor)
    orden_fallo = sorted(puntajes, key=lambda x: x[2], reverse=True)
    idx_peor = orden_fallo[0][0]
    if idx_peor == idx_mejor:
        idx_peor = orden_fallo[1][0]

    # Caso tipico (mediano en ganancia CLAHE, distinto de mejor y peor)
    mitad = len(orden_ganancia) // 2
    idx_tipico = orden_ganancia[mitad][0]
    for desplazamiento in range(len(orden_ganancia)):
        candidato = orden_ganancia[(mitad + desplazamiento) % len(orden_ganancia)][0]
        if candidato not in (idx_mejor, idx_peor):
            idx_tipico = candidato
            break

    casos = [
        ("Mejor mejora (CLAHE)", registros[idx_mejor]),
        ("Caso tipico (mediana)", registros[idx_tipico]),
        ("Fallo Ec. Global (saturacion/ruido)", registros[idx_peor]),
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

            titulo_col = (
                f"{tecnica}\n"
                f"mu={m['media']:.1f} | DE={m['desviacion']:.1f} | H={m['entropia']:.2f}"
            )
            plt.title(titulo_col, fontsize=9.5, pad=5)

            if col_idx == 0:
                etiqueta_izq = (
                    f"{titulo_fila}\n"
                    f"[{item['clase']} - {item['grupo']}]\n"
                    f"{item['archivo']}"
                )
                plt.ylabel(etiqueta_izq, fontsize=9.5, fontweight="bold")
            pos += 1

    plt.suptitle(
        "Challenge 3: Casos Destacados (Mejor, Tipico y Fallo de Ecualizacion Global)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0.02, 0.01, 0.99, 0.94])
    plt.savefig(ruta_salida, dpi=150)
    plt.close()


def graficar_ejemplos_histogramas_por_grupo(registros, ruta_salida):
    """
    Grafica 02: Un ejemplo representativo por cada condicion de iluminacion
    (Subexpuesta, Sobreexpuesta, Bajo contraste) con su imagen e histograma
    para las 4 tecnicas.
    """
    ejemplos = []
    # Alternamos clases para mostrar diversidad visual entre Tractor y Bus
    clases_preferidas = ["Tractor", "Bus", "Tractor"]

    for i, grupo in enumerate(GRUPOS_ORDEN):
        candidatos = [r for r in registros if r["grupo"] == grupo]
        preferidos = [r for r in candidatos if r["clase"] == clases_preferidas[i]]
        lista_uso = preferidos if len(preferidos) > 0 else candidatos

        # Escoger imagen cercana a la mediana de brillo (o de contraste en Bajo contraste)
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

            # Subgrafica de la imagen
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
                    f"{grupo}\n({item['clase']}/{item['archivo']})",
                    fontsize=9.5,
                    fontweight="bold",
                )

            # Subgrafica del histograma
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
    """
    Grafica 03: Barras comparativas (media +- DE) entre las 4 tecnicas
    sin ejes negativos ni textos cortados.
    """
    metricas_cfg = [
        ("desviacion", "Contraste Global (DE de intensidad)", "Desviacion estandar"),
        ("entropia", "Entropia de Shannon (bits)", "Entropia (bits)"),
        ("media", "Brillo Medio (0-255)", "Intensidad media"),
        ("gradiente_medio", "Nitidez / Gradiente Medio (Sobel)", "Gradiente medio"),
    ]

    df_ord = df_resumen_tecnica.set_index("tecnica").loc[TECNICAS_ORDEN].reset_index()
    etiquetas_x = ["Original", "Ampliacion\n(2%-98%)", "Ecualizacion\nGlobal", "CLAHE\n(2.0, 8x8)"]
    colores = [COLORES_TECNICAS[t] for t in TECNICAS_ORDEN]
    posiciones = np.arange(len(TECNICAS_ORDEN))

    plt.figure(figsize=(13.5, 9.5))

    for i, (col, titulo, ylabel) in enumerate(metricas_cfg, start=1):
        plt.subplot(2, 2, i)
        medias = df_ord[f"{col}_media"].values
        desvs = df_ord[f"{col}_de"].values

        # Evitar barras de error que bajen de cero
        err_inf = np.minimum(medias, desvs)
        barras = plt.bar(
            posiciones,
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
        plt.xticks(posiciones, etiquetas_x, fontsize=9)
        plt.ylabel(ylabel, fontsize=9.5)
        plt.title(titulo, fontsize=11, fontweight="bold", pad=8)
        plt.grid(axis="y", linestyle="--", alpha=0.35)

        for idx_b, barra in enumerate(barras):
            altura = medias[idx_b] + desvs[idx_b]
            texto = f"{medias[idx_b]:.2f} ± {desvs[idx_b]:.2f}"
            plt.text(
                barra.get_x() + barra.get_width() / 2.0,
                altura + techo * 0.025,
                texto,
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
    """
    Grafica 04: Sensibilidad de CLAHE al variar clipLimit (1, 2, 4, 8)
    y tileGridSize (4x4, 8x8, 16x16).
    """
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

        # Resaltar configuracion recomendada (clipLimit=2.0, tileGridSize=8x8)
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
            plt.ylim(bottom=max(0.0, min(ymin_base, val_min - 0.3)), top=min(8.2, val_max + 0.35))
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
    Grafica 05 (extra): Comparacion directa entre clases (Bus vs Tractor)
    del efecto de equalizeHist (Ecualizacion Global) vs CLAHE (con Original
    como referencia base) en contraste y entropia promedio.
    """
    clases = sorted(df_metricas["clase"].unique().tolist())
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

    x = np.arange(len(clases))
    ancho = 0.24

    plt.figure(figsize=(13, 5.6))
    for i, (col, titulo, ylabel) in enumerate(metricas_cfg, start=1):
        plt.subplot(1, 2, i)
        max_altura = 0.0

        for j, tecnica in enumerate(tecnicas_comp):
            medias = []
            desvs = []
            for clase in clases:
                sub = df_metricas[
                    (df_metricas["clase"] == clase)
                    & (df_metricas["tecnica"] == tecnica)
                ]
                medias.append(float(sub[col].mean()))
                desvs.append(float(sub[col].std(ddof=1)))

            medias = np.array(medias)
            desvs = np.array(desvs)
            err_inf = np.minimum(medias, desvs)
            desplazamiento = (j - 1) * ancho

            barras = plt.bar(
                x + desplazamiento,
                medias,
                width=ancho,
                yerr=[err_inf, desvs],
                capsize=4,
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
                    y_txt + (0.22 if col == "entropia" else 2.2),
                    f"{medias[idx_b]:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                )

        techo = max_altura * 1.38 if col != "entropia" else max(max_altura * 1.28, 10.6)
        plt.ylim(bottom=0, top=techo)

        # Etiquetas de eje X con el conteo de imagenes por clase
        etiquetas_clases = []
        for clase in clases:
            n_c = len(
                df_metricas[
                    (df_metricas["clase"] == clase)
                    & (df_metricas["tecnica"] == "Original")
                ]
            )
            etiquetas_clases.append(f"{clase}\n(n = {n_c})")

        plt.xticks(x, etiquetas_clases, fontsize=10)
        plt.ylabel(ylabel, fontsize=10)
        plt.title(titulo, fontsize=11.5, fontweight="bold", pad=8)
        plt.grid(axis="y", linestyle="--", alpha=0.35)
        plt.legend(fontsize=8.5, loc="upper center", ncol=3, framealpha=0.95)

    plt.suptitle(
        "Comparacion Entre Clases: equalizeHist vs CLAHE en Contraste y Entropia (Media ± DE)",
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
    os.makedirs(CARPETA_RESULTADOS, exist_ok=True)

    print("Cargando imagenes desde:", CARPETA_DATASET)
    registros = cargar_lista_imagenes(CARPETA_DATASET)
    if len(registros) == 0:
        raise RuntimeError(f"No se encontraron imagenes en '{CARPETA_DATASET}/'.")

    clases_encontradas = sorted(set(r["clase"] for r in registros))
    print(f"Clases detectadas: {clases_encontradas}")
    print(f"Total de imagenes cargadas: {len(registros)}")

    # 1. Evaluacion principal sobre las 4 tecnicas
    df_metricas = evaluar_dataset(registros)
    ruta_img_csv = os.path.join(CARPETA_RESULTADOS, "metricas_por_imagen.csv")
    df_metricas.to_csv(ruta_img_csv, index=False, encoding="utf-8")

    # 2. Resumen por tecnica
    df_resumen_tecnica = resumir_metricas(df_metricas, ["tecnica"])
    df_resumen_tecnica["tecnica"] = pd.Categorical(
        df_resumen_tecnica["tecnica"], categories=TECNICAS_ORDEN, ordered=True
    )
    df_resumen_tecnica = df_resumen_tecnica.sort_values("tecnica").reset_index(drop=True)
    ruta_tec_csv = os.path.join(CARPETA_RESULTADOS, "resumen_por_tecnica.csv")
    df_resumen_tecnica.to_csv(ruta_tec_csv, index=False, encoding="utf-8")

    # 3. Resumen por grupo de iluminacion y tecnica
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
    ruta_grp_csv = os.path.join(CARPETA_RESULTADOS, "resumen_por_grupo.csv")
    df_resumen_grupo.to_csv(ruta_grp_csv, index=False, encoding="utf-8")

    # 4. Analisis de sensibilidad de CLAHE
    print("Ejecutando analisis de sensibilidad de CLAHE...")
    df_sens = evaluar_sensibilidad_clahe(registros)
    ruta_sens_csv = os.path.join(CARPETA_RESULTADOS, "sensibilidad_clahe.csv")
    df_sens.to_csv(ruta_sens_csv, index=False, encoding="utf-8")

    # 5. Generacion de graficas PNG
    print("Generando graficas en:", CARPETA_RESULTADOS)
    graficar_casos_destacados(
        registros,
        df_metricas,
        os.path.join(CARPETA_RESULTADOS, "01_casos_destacados.png"),
    )
    graficar_ejemplos_histogramas_por_grupo(
        registros,
        os.path.join(CARPETA_RESULTADOS, "02_ejemplos_histogramas_por_grupo.png"),
    )
    graficar_comparacion_metricas(
        df_resumen_tecnica,
        os.path.join(CARPETA_RESULTADOS, "03_comparacion_metricas_tecnicas.png"),
    )
    graficar_sensibilidad_clahe(
        df_sens,
        os.path.join(CARPETA_RESULTADOS, "04_sensibilidad_clahe.png"),
    )
    graficar_comparacion_entre_clases(
        df_metricas,
        os.path.join(CARPETA_RESULTADOS, "05_comparacion_entre_clases.png"),
    )

    print("\n=== Resumen global por tecnica ===")
    cols_mostrar = [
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
    print(df_resumen_tecnica[cols_mostrar].to_string(index=False))
    print("\nProceso completado sin errores.")


if __name__ == "__main__":
    main()
