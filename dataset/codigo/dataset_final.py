# =====================================================================
# UNIVERSIDAD POLITÉCNICA SALESIANA - Visión por Computador
# Integrantes: Emily Ortega, Antony Cajamarca
# Tema: Juntar las imágenes seleccionadas de cada clase, renombrarlas
#       (jeep_001.jpg, tractor_001.jpg, ...) y crear el CSV final
#
# RESULTADO (carpeta Dataset_Final):
#   Dataset_Final\
#     jeep\
#       Bajo contraste\   jeep_001.jpg ...
#       Subexpuesta\      jeep_018.jpg ...
#       Sobreexpuesta\    jeep_034.jpg ...
#     tractor\ ...
#     todas\              <- las 200 imágenes juntas, sin nombres repetidos
#     dataset.csv         <- archivo, clase, condicion
#
# USO: revisa las rutas y ejecuta:  python dataset_final.py
# Necesita: pip install pandas
# =====================================================================

import os
import shutil
import pandas as pd

BASE = r"C:\Users\mcaja\OneDrive\Escritorio\ProyectoVC_def\Metodos_Transportes"
SALIDA = os.path.join(BASE, "Dataset_Final")

# ---- Una ruta para cada clase (nombre de la clase: ruta de su carpeta) ----
# Agrega o quita líneas según las clases que tengan
RUTAS = {
    "jeep":    os.path.join(BASE, "jeep_seleccionadas_d"),
    "tractor": os.path.join(BASE, "tractor_seleccionadas_d"),
    "bus":     os.path.join(BASE, "school_bus_seleccionadas_d"),
    "cohete":  os.path.join(BASE, "space_shuttle_seleccionadas"),
}

CONDICIONES = ["Bajo contraste", "Subexpuesta", "Sobreexpuesta"]
EXTENSIONES = (".jpg", ".jpeg", ".png")

# ---- Crear la carpeta de salida (se borra si ya existía) ----
shutil.rmtree(SALIDA, ignore_errors=True)
os.makedirs(os.path.join(SALIDA, "todas"))

filas = []
for clase, ruta_clase in RUTAS.items():
    if not os.path.isdir(ruta_clase):
        print("NO EXISTE la carpeta de", clase, "->", ruta_clase)
        continue

    numero = 1   # el contador empieza en 1 para cada clase

    for condicion in CONDICIONES:
        carpeta = os.path.join(ruta_clase, condicion)
        if os.path.isdir(carpeta):
            imagenes = sorted(f for f in os.listdir(carpeta) if f.lower().endswith(EXTENSIONES))
        else:
            imagenes = []

        destino = os.path.join(SALIDA, clase, condicion)
        os.makedirs(destino, exist_ok=True)

        for img in imagenes:
            extension = img.split(".")[-1].lower()
            if extension == "jpeg":
                extension = "jpg"
            nuevo = f"{clase}_{numero:03d}.{extension}"     # ej. jeep_001.jpg

            shutil.copy(os.path.join(carpeta, img), os.path.join(destino, nuevo))          # por clase
            shutil.copy(os.path.join(carpeta, img), os.path.join(SALIDA, "todas", nuevo))  # todas

            filas.append({"archivo": nuevo, "clase": clase,
                          "condicion": condicion, "original": img})
            numero += 1
        print(f"{clase} - {condicion}: {len(imagenes)} imágenes")

# ---- CSV final ----
tabla = pd.DataFrame(filas)
tabla[["archivo", "clase", "condicion"]].to_csv(os.path.join(SALIDA, "dataset.csv"), index=False)
# (opcional) el nombre original de cada archivo, por si hay que buscarlo
tabla.to_csv(os.path.join(SALIDA, "nombres_originales.csv"), index=False)

# ---- Resumen ----
print("\nTotal de imágenes:", len(tabla), "\n")
print(pd.crosstab(tabla["clase"], tabla["condicion"]))
print("\nListo. Todo guardado en:", os.path.abspath(SALIDA))
