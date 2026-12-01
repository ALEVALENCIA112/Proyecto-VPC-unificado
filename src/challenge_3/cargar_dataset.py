"""
cargar_dataset.py
-----------------
Carga las 200 imagenes oficiales del proyecto (school_bus, jeep, tractor,
space_shuttle) desde la salida en escala de grises del Challenge 1 o, como
respaldo, directamente desde data/dataset_final/.
"""

from pathlib import Path
import cv2

from ecualizacion import clasificar_iluminacion


RUTA_GRISES_C1 = Path("resultados/challenge_1/integrado/grises")
RUTA_DATASET_FINAL = Path("data/dataset_final")

CLASES_ORDEN = ["school_bus", "jeep", "tractor", "space_shuttle"]
NOMBRES_CLASES = {
    "school_bus": "Bus",
    "jeep": "Jeep",
    "tractor": "Tractor",
    "space_shuttle": "Cohete",
}
GRUPOS_ORDEN = ["Subexpuesta", "Sobreexpuesta", "Bajo contraste", "Normal"]


def detectar_fuente_imagenes():
    """
    Prioriza las imagenes en escala de grises generadas por Challenge 1.
    Si aun no existen, usa directamente data/dataset_final/.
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
    """Carga las 4 clases oficiales en escala de grises y clasifica su iluminacion."""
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
