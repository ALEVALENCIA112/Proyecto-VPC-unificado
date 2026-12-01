"""
challenge_2_integrado.py
------------------------
Challenge 2 - Ajuste de Contraste (Vision por Computador, UPS).

Version integrada y corregida de cha2.py para el pipeline oficial (200 imagenes:
school_bus, jeep, tractor y space_shuttle).

Mantiene exactamente la logica original del Challenge 2:
  - Selecciona por clase 30 imagenes (10 Subexpuestas, 10 Sobreexpuestas y
    10 de Bajo contraste = 120 imagenes evaluadas en total).
  - Aplica las transformaciones no lineales:
      * Funcion cuadrada:       X1 = (P^2) / 255   (oscurece / comprime altas luces)
      * Funcion raiz cuadrada:  X2 = sqrt(255 * P) (aclara sombras / realza zonas oscuras)

Correcciones aplicadas respecto a cha2.py:
  - Usa los nombres oficiales de carpetas del Challenge 1 (school_bus, space_shuttle).
  - Evita generar 120 figuras interactivas en Colab; en su lugar exporta tablas
    CSV de metricas y 3 graficas PNG resumidas y legibles en resultados/challenge_2/.
"""

from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Configuracion de rutas y constantes
# ---------------------------------------------------------------------------

RUTA_GRISES_C1 = Path("resultados/challenge_1/integrado/grises")
RUTA_DATASET_FINAL = Path("data/dataset_final")
CARPETA_SALIDA = Path("resultados/challenge_2")

CLASES_ORDEN = ["school_bus", "jeep", "tractor", "space_shuttle"]
NOMBRES_CLASES = {
    "school_bus": "Bus",
    "jeep": "Jeep",
    "tractor": "Tractor",
    "space_shuttle": "Cohete",
}

GRUPOS_ORDEN = ["Subexpuesta", "Sobreexpuesta", "Bajo contraste"]
TECNICAS_ORDEN = ["Original", "Funcion Cuadrada", "Funcion Raiz Cuadrada"]

COLORES_TECNICAS = {
    "Original": "#607D8B",
    "Funcion Cuadrada": "#E65100",
    "Funcion Raiz Cuadrada": "#1565C0",
}


# ---------------------------------------------------------------------------
# 1. Transformaciones del Challenge 2 (logica original)
# ---------------------------------------------------------------------------

def miCuadrada(P):
    """Transformacion cuadratica: X = (P^2) / 255. Util en imagenes sobreexpuestas."""
    L = 255.0
    X = (P.astype(np.float64) ** 2) / L
    return np.clip(np.rint(X), 0, 255).astype(np.uint8)


def miRaizCuadrada(P):
    """Transformacion raiz cuadrada: X = sqrt(255 * P). Util en imagenes subexpuestas."""
    L = 255.0
    X = np.sqrt(L * P.astype(np.float64))
    return np.clip(np.rint(X), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 2. Metricas cuantitativas
# ---------------------------------------------------------------------------

def calcular_entropia(img_gris):
    """Entropia de Shannon (bits) del histograma de 256 niveles."""
    hist = cv2.calcHist([img_gris], [0], None, [256], [0, 256]).ravel()
    total = np.sum(hist)
    if total == 0:
        return 0.0
    prob = hist / total
    prob = prob[prob > 0]
    return float(-np.sum(prob * np.log2(prob)))


def calcular_metricas(img_gris):
    """Calcula brillo medio, contraste (DE), entropia y saturacion en extremos."""
    return {
        "media": round(float(np.mean(img_gris)), 3),
        "desviacion": round(float(np.std(img_gris)), 3),
        "entropia": round(calcular_entropia(img_gris), 4),
        "saturacion_pct": round(
            float(100.0 * np.mean((img_gris <= 5) | (img_gris >= 250))), 3
        ),
    }


# ---------------------------------------------------------------------------
# 3. Carga y seleccion de 30 imagenes por clase (120 en total)
# ---------------------------------------------------------------------------

def detectar_fuente():
    """Lee primero las imagenes grises de Challenge 1 o data/dataset_final/."""
    if RUTA_GRISES_C1.exists():
        total = sum(
            len(list((RUTA_GRISES_C1 / c).glob("*.png")))
            for c in CLASES_ORDEN
            if (RUTA_GRISES_C1 / c).exists()
        )
        if total > 0:
            return RUTA_GRISES_C1, "*.png"

    if RUTA_DATASET_FINAL.exists():
        return RUTA_DATASET_FINAL, "*.jpg"

    raise FileNotFoundError(
        "No se encontro ni 'resultados/challenge_1/integrado/grises' "
        "ni 'data/dataset_final'."
    )


def seleccionar_imagenes_por_clase():
    """
    Para cada clase selecciona sin repeticion:
      - 10 Subexpuestas (menor media)
      - 10 Sobreexpuestas (mayor media entre las restantes)
      - 10 Bajo contraste (menor desviacion entre las restantes)
    """
    carpeta_base, patron = detectar_fuente()
    print(f"Fuente de imagenes detectada: {carpeta_base} ({patron})")

    seleccion = []
    for clase in CLASES_ORDEN:
        carpeta = carpeta_base / clase
        if not carpeta.exists():
            raise FileNotFoundError(f"No se encontro la carpeta: {carpeta}")

        imagenes = []
        for ruta in sorted(carpeta.glob(patron)):
            P = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
            if P is not None:
                imagenes.append(
                    {
                        "clase": clase,
                        "clase_nombre": NOMBRES_CLASES[clase],
                        "archivo": ruta.name,
                        "img": P,
                        "media": float(np.mean(P)),
                        "desviacion": float(np.std(P)),
                    }
                )

        if len(imagenes) < 30:
            raise ValueError(f"{clase}: se esperaban al menos 30 imagenes, hay {len(imagenes)}")

        subexpuestas = sorted(imagenes, key=lambda x: x["media"])[:10]
        usados = {x["archivo"] for x in subexpuestas}

        restantes = [x for x in imagenes if x["archivo"] not in usados]
        sobreexpuestas = sorted(restantes, key=lambda x: x["media"], reverse=True)[:10]
        usados.update(x["archivo"] for x in sobreexpuestas)

        restantes = [x for x in imagenes if x["archivo"] not in usados]
        bajo_contraste = sorted(restantes, key=lambda x: x["desviacion"])[:10]

        print(
            f"  - {clase} ({NOMBRES_CLASES[clase]}): "
            f"Sub={len(subexpuestas)}, Sobre={len(sobreexpuestas)}, Bajo={len(bajo_contraste)}"
        )

        for grupo, lista in [
            ("Subexpuesta", subexpuestas),
            ("Sobreexpuesta", sobreexpuestas),
            ("Bajo contraste", bajo_contraste),
        ]:
            for item in lista:
                item_copy = dict(item)
                item_copy["grupo"] = grupo
                seleccion.append(item_copy)

    return seleccion


def evaluar_challenge2(seleccion):
    """Aplica miCuadrada y miRaizCuadrada sobre las 120 imagenes seleccionadas."""
    filas = []
    for item in seleccion:
        P = item["img"]
        versiones = {
            "Original": P,
            "Funcion Cuadrada": miCuadrada(P),
            "Funcion Raiz Cuadrada": miRaizCuadrada(P),
        }
        for tecnica in TECNICAS_ORDEN:
            m = calcular_metricas(versiones[tecnica])
            fila = {
                "clase": item["clase"],
                "clase_nombre": item["clase_nombre"],
                "grupo": item["grupo"],
                "archivo": item["archivo"],
                "tecnica": tecnica,
            }
            fila.update(m)
            filas.append(fila)
    return pd.DataFrame(filas)


def resumir(df, cols_grupo):
    """Resumen con media y desviacion estandar por grupo."""
    metricas = ["media", "desviacion", "entropia", "saturacion_pct"]
    filas = []
    for clave, sub in df.groupby(cols_grupo, sort=False):
        fila = {}
        if isinstance(clave, tuple):
            for c, v in zip(cols_grupo, clave):
                fila[c] = v
        else:
            fila[cols_grupo[0]] = clave
        fila["n_imagenes"] = int(len(sub))
        for m in metricas:
            fila[f"{m}_media"] = round(float(sub[m].mean()), 3)
            fila[f"{m}_de"] = round(float(sub[m].std(ddof=1)) if len(sub) > 1 else 0.0, 3)
        filas.append(fila)
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# 4. Graficas limpias con plt.subplot()
# ---------------------------------------------------------------------------

def graficar_ejemplos_por_condicion(seleccion, ruta_salida):
    """Grafica 01: Ejemplos representativos e histogramas para cada condicion."""
    clases_pref = ["school_bus", "space_shuttle", "jeep"]
    ejemplos = []
    for i, grupo in enumerate(GRUPOS_ORDEN):
        cands = [x for x in seleccion if x["grupo"] == grupo and x["clase"] == clases_pref[i]]
        if not cands:
            cands = [x for x in seleccion if x["grupo"] == grupo]
        if grupo == "Bajo contraste":
            ordenados = sorted(cands, key=lambda x: x["desviacion"])
        else:
            ordenados = sorted(cands, key=lambda x: x["media"])
        ejemplos.append((grupo, ordenados[len(ordenados) // 2]))

    plt.figure(figsize=(13.5, 15.5))
    for fila_g, (grupo, item) in enumerate(ejemplos):
        P = item["img"]
        versiones = {
            "Original": P,
            "Funcion Cuadrada": miCuadrada(P),
            "Funcion Raiz Cuadrada": miRaizCuadrada(P),
        }
        fila_img = fila_g * 2
        fila_hist = fila_g * 2 + 1

        for col_idx, tecnica in enumerate(TECNICAS_ORDEN):
            img_t = versiones[tecnica]
            m = calcular_metricas(img_t)

            plt.subplot(6, 3, fila_img * 3 + col_idx + 1)
            plt.imshow(img_t, cmap="gray", vmin=0, vmax=255)
            plt.xticks([])
            plt.yticks([])
            plt.title(
                f"{tecnica}\nmu={m['media']:.1f} | DE={m['desviacion']:.1f} | H={m['entropia']:.2f}",
                fontsize=9.2,
                pad=4,
            )
            if col_idx == 0:
                nombre_corto = Path(item["archivo"]).stem
                plt.ylabel(
                    f"{grupo}\n({item['clase_nombre']} / {nombre_corto})",
                    fontsize=8.5,
                    fontweight="bold",
                    labelpad=6,
                )

            plt.subplot(6, 3, fila_hist * 3 + col_idx + 1)
            hist = cv2.calcHist([img_t], [0], None, [256], [0, 256]).ravel()
            plt.fill_between(range(256), hist, color=COLORES_TECNICAS[tecnica], alpha=0.78)
            plt.xlim(0, 255)
            plt.ylim(bottom=0, top=max(float(np.max(hist)) * 1.15, 10.0))
            plt.xlabel("Intensidad (0-255)", fontsize=8.2)
            if col_idx == 0:
                plt.ylabel("Pixeles", fontsize=8.5)
            plt.tick_params(labelsize=7.8)
            plt.grid(axis="y", linestyle="--", alpha=0.35)

    plt.suptitle(
        "Challenge 2: Ajuste de Contraste (Cuadrada vs Raiz Cuadrada) e Histogramas por Condicion",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.965], h_pad=1.2)
    plt.savefig(ruta_salida, dpi=150)
    plt.close()


def graficar_comparacion_cuantitativa(df_res_tec, df_res_grp, ruta_salida):
    """Grafica 02: Brillo medio por condicion y Contraste/Entropia global."""
    plt.figure(figsize=(14.5, 5.4))

    # Subplot 1: Brillo medio por condicion de iluminacion
    plt.subplot(1, 3, 1)
    x = np.arange(len(GRUPOS_ORDEN))
    ancho = 0.25
    max_y = 0.0
    for j, tecnica in enumerate(TECNICAS_ORDEN):
        vals = []
        for g in GRUPOS_ORDEN:
            sub = df_res_grp[(df_res_grp["grupo"] == g) & (df_res_grp["tecnica"] == tecnica)]
            vals.append(float(sub["media_media"].iloc[0]))
        barras = plt.bar(
            x + (j - 1) * ancho, vals, width=ancho,
            color=COLORES_TECNICAS[tecnica], alpha=0.88, edgecolor="#263238", linewidth=0.7,
            label=tecnica.replace("Funcion ", "")
        )
        max_y = max(max_y, max(vals))
        for b, v in zip(barras, vals):
            plt.text(b.get_x() + b.get_width() / 2.0, v + 3.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    plt.ylim(0, max_y * 1.28)
    plt.xticks(x, ["Subexp.", "Sobreexp.", "Bajo\ncontr."], fontsize=9)
    plt.ylabel("Brillo medio (0-255)", fontsize=9.5)
    plt.title("Brillo Medio por Condicion", fontsize=11, fontweight="bold", pad=8)
    plt.grid(axis="y", linestyle="--", alpha=0.35)
    plt.legend(fontsize=8, loc="upper center", ncol=3)

    # Subplots 2 y 3: Contraste y Entropia global (Media +- DE)
    df_ord = df_res_tec.set_index("tecnica").loc[TECNICAS_ORDEN].reset_index()
    etiquetas = ["Original", "Cuadrada\n(P²/255)", "Raiz\n(√255P)"]
    colores = [COLORES_TECNICAS[t] for t in TECNICAS_ORDEN]
    pos = np.arange(len(TECNICAS_ORDEN))

    for idx_sub, (col, tit, ylab) in enumerate(
        [("desviacion", "Contraste Global (DE)", "Desviacion estandar"),
         ("entropia", "Entropia Global (bits)", "Entropia (bits)")],
        start=2,
    ):
        plt.subplot(1, 3, idx_sub)
        medias = df_ord[f"{col}_media"].values
        desvs = df_ord[f"{col}_de"].values
        err_inf = np.minimum(medias, desvs)
        barras = plt.bar(
            pos, medias, yerr=[err_inf, desvs], capsize=4.5, width=0.55,
            color=colores, alpha=0.88, edgecolor="#263238", linewidth=0.8
        )
        techo = float(np.max(medias + desvs)) * 1.26
        if col == "entropia":
            techo = max(techo, 9.0)
        plt.ylim(0, techo)
        plt.xticks(pos, etiquetas, fontsize=9)
        plt.ylabel(ylab, fontsize=9.5)
        plt.title(tit, fontsize=11, fontweight="bold", pad=8)
        plt.grid(axis="y", linestyle="--", alpha=0.35)
        for idx_b, b in enumerate(barras):
            plt.text(
                b.get_x() + b.get_width() / 2.0,
                medias[idx_b] + desvs[idx_b] + techo * 0.025,
                f"{medias[idx_b]:.2f} ± {desvs[idx_b]:.2f}",
                ha="center", va="bottom", fontsize=8.2, fontweight="bold"
            )

    plt.suptitle(
        "Challenge 2: Evaluacion Cuantitativa (120 imagenes seleccionadas: 30 por clase)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.92])
    plt.savefig(ruta_salida, dpi=150)
    plt.close()


def graficar_comparacion_clases(df_metricas, ruta_salida):
    """Grafica 03: Comparacion entre las 4 clases en Brillo y Contraste."""
    x = np.arange(len(CLASES_ORDEN))
    ancho = 0.25

    plt.figure(figsize=(14, 5.4))
    for i, (col, tit, ylab) in enumerate(
        [("media", "Brillo Medio por Clase (0-255)", "Intensidad media"),
         ("desviacion", "Contraste Medio por Clase (DE)", "Desviacion estandar")],
        start=1,
    ):
        plt.subplot(1, 2, i)
        max_h = 0.0
        for j, tecnica in enumerate(TECNICAS_ORDEN):
            medias, desvs = [], []
            for c in CLASES_ORDEN:
                sub = df_metricas[(df_metricas["clase"] == c) & (df_metricas["tecnica"] == tecnica)]
                medias.append(float(sub[col].mean()))
                desvs.append(float(sub[col].std(ddof=1)))
            medias = np.array(medias)
            desvs = np.array(desvs)
            err_inf = np.minimum(medias, desvs)
            barras = plt.bar(
                x + (j - 1) * ancho, medias, width=ancho, yerr=[err_inf, desvs],
                capsize=3.5, color=COLORES_TECNICAS[tecnica], alpha=0.88,
                edgecolor="#263238", linewidth=0.7,
                label=tecnica.replace("Funcion ", "")
            )
            max_h = max(max_h, float(np.max(medias + desvs)))
            for idx_b, b in enumerate(barras):
                plt.text(
                    b.get_x() + b.get_width() / 2.0,
                    medias[idx_b] + desvs[idx_b] + (4.0 if col == "media" else 2.2),
                    f"{medias[idx_b]:.1f}",
                    ha="center", va="bottom", fontsize=7.8, fontweight="bold"
                )
        plt.ylim(0, max_h * 1.35)
        plt.xticks(x, [f"{NOMBRES_CLASES[c]}\n(n = 30)" for c in CLASES_ORDEN], fontsize=9.5)
        plt.ylabel(ylab, fontsize=10)
        plt.title(tit, fontsize=11.5, fontweight="bold", pad=8)
        plt.grid(axis="y", linestyle="--", alpha=0.35)
        plt.legend(fontsize=8.5, loc="upper center", ncol=3, framealpha=0.95)

    plt.suptitle(
        "Challenge 2: Efecto de Cuadrada vs Raiz Cuadrada por Clase (Media ± DE)",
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
    print("=== CHALLENGE 2: AJUSTE DE CONTRASTE (CUADRADA vs RAIZ CUADRADA) ===")

    seleccion = seleccionar_imagenes_por_clase()
    print(f"Total de imagenes seleccionadas: {len(seleccion)}")

    df_metricas = evaluar_challenge2(seleccion)
    df_metricas.to_csv(CARPETA_SALIDA / "metricas_por_imagen.csv", index=False, encoding="utf-8")

    df_res_tec = resumir(df_metricas, ["tecnica"])
    df_res_tec["tecnica"] = pd.Categorical(df_res_tec["tecnica"], categories=TECNICAS_ORDEN, ordered=True)
    df_res_tec = df_res_tec.sort_values("tecnica").reset_index(drop=True)
    df_res_tec.to_csv(CARPETA_SALIDA / "resumen_por_tecnica.csv", index=False, encoding="utf-8")

    df_res_grp = resumir(df_metricas, ["grupo", "tecnica"])
    df_res_grp["grupo"] = pd.Categorical(df_res_grp["grupo"], categories=GRUPOS_ORDEN, ordered=True)
    df_res_grp["tecnica"] = pd.Categorical(df_res_grp["tecnica"], categories=TECNICAS_ORDEN, ordered=True)
    df_res_grp = df_res_grp.sort_values(["grupo", "tecnica"]).reset_index(drop=True)
    df_res_grp.to_csv(CARPETA_SALIDA / "resumen_por_grupo.csv", index=False, encoding="utf-8")

    df_res_cls = resumir(df_metricas, ["clase", "clase_nombre", "tecnica"])
    df_res_cls["clase"] = pd.Categorical(df_res_cls["clase"], categories=CLASES_ORDEN, ordered=True)
    df_res_cls["tecnica"] = pd.Categorical(df_res_cls["tecnica"], categories=TECNICAS_ORDEN, ordered=True)
    df_res_cls = df_res_cls.sort_values(["clase", "tecnica"]).reset_index(drop=True)
    df_res_cls.to_csv(CARPETA_SALIDA / "resumen_por_clase.csv", index=False, encoding="utf-8")

    graficar_ejemplos_por_condicion(seleccion, CARPETA_SALIDA / "01_ejemplos_por_condicion.png")
    graficar_comparacion_cuantitativa(df_res_tec, df_res_grp, CARPETA_SALIDA / "02_comparacion_cuantitativa.png")
    graficar_comparacion_clases(df_metricas, CARPETA_SALIDA / "03_comparacion_entre_clases.png")

    print("\n=== Resumen global Challenge 2 ===")
    print(df_res_tec[["tecnica", "n_imagenes", "media_media", "desviacion_media", "entropia_media", "saturacion_pct_media"]].to_string(index=False))
    print("\nChallenge 2 completado sin errores.")


if __name__ == "__main__":
    main()
