"""
graficas_ecualizacion.py
------------------------
Generacion de las 5 graficas PNG del Challenge 3 con plt.subplot():
  01_casos_destacados.png
  02_ejemplos_histogramas_por_grupo.png
  03_comparacion_metricas_tecnicas.png
  04_sensibilidad_clahe.png
  05_comparacion_entre_clases.png
"""

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cargar_dataset import CLASES_ORDEN, NOMBRES_CLASES
from ecualizacion import (
    CLAHE_CLIP_BASE,
    TECNICAS_ORDEN,
    procesar_imagen_todas_tecnicas,
)
from metricas_ecualizacion import calcular_metricas
from sensibilidad_clahe import CLIP_LIMITS_GRID


GRUPOS_PROBLEMA = ["Subexpuesta", "Sobreexpuesta", "Bajo contraste"]

COLORES_TECNICAS = {
    "Original": "#607D8B",
    "Ampliacion": "#2196F3",
    "Ecualizacion Global": "#FF9800",
    "CLAHE": "#2E7D32",
}


def graficar_casos_destacados(registros, df_metricas, ruta_salida):
    """Grafica 01: Mejor mejora CLAHE, caso tipico y fallo de ecualizacion global."""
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
    """Grafica 02: Ejemplo representativo e histograma para cada condicion."""
    ejemplos = []
    clases_pref = ["tractor", "space_shuttle", "jeep"]

    for i, grupo in enumerate(GRUPOS_PROBLEMA):
        cands = [r for r in registros if r["grupo"] == grupo]
        if len(cands) == 0:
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
    """Grafica 05: Comparacion entre las 4 clases oficiales en Contraste y Entropia."""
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
