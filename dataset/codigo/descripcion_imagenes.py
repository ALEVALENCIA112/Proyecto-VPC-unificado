import os
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

CARPETA = r"C:\Users\mcaja\OneDrive\Escritorio\ProyectoVC_def\Metodos_Transportes\Dataset_Final\todas"
SALIDA = os.path.dirname(CARPETA)        # los CSV se guardan en Dataset_Final
EXTENSIONES = (".jpg", ".jpeg", ".png")

# Bits según el modo de la imagen en PIL
BITS = {"1": 1, "L": 8, "P": 8, "LA": 16, "RGB": 24, "RGBA": 32,
        "CMYK": 32, "I;16": 16, "I": 32, "F": 32}

# ---- 1. Revisar todas las imágenes de la carpeta ----
filas = []
for a in os.listdir(CARPETA):
    if not a.lower().endswith(EXTENSIONES):
        continue
    ruta = os.path.join(CARPETA, a)
    nombre, extension = os.path.splitext(a)
    formato = extension[1:].upper()
    if formato == "JPEG":
        formato = "JPG"
    try:
        with Image.open(ruta) as img:      # solo lee la cabecera: es rápido
            ancho, alto = img.size
            bits = BITS.get(img.mode, 0)
    except Exception:
        print("No se pudo leer:", a)
        continue
    filas.append({"archivo": a,
                  "clase": nombre.rsplit("_", 1)[0],   # jeep_001 -> jeep, space_shuttle_017 -> space_shuttle
                  "formato": formato,
                  "peso_KB": os.path.getsize(ruta) / 1024,
                  "ancho": ancho, "alto": alto, "bits": bits})

datos = pd.DataFrame(filas)
print("Total de imágenes:", len(datos))

# ---- 2. Formato ----
print("\n===== FORMATO =====")
print(datos["formato"].value_counts())

# ---- 3. Peso ----
print("\n===== PESO DE LOS ARCHIVOS =====")
print("Peso promedio:", round(datos["peso_KB"].mean(), 1), "KB")
print("Peso mínimo  :", round(datos["peso_KB"].min(), 1), "KB")
print("Peso máximo  :", round(datos["peso_KB"].max(), 1), "KB")
print("Peso total   :", round(datos["peso_KB"].sum() / 1024, 1), "MB")

# ---- 4. Tamaño ----
print("\n===== TAMAÑO PROMEDIO =====")
print("Ancho promedio:", round(datos["ancho"].mean()), "px")
print("Alto promedio :", round(datos["alto"].mean()), "px")
print("Más pequeña   :", datos["ancho"].min(), "x", datos["alto"].min(), "px")
print("Más grande    :", datos["ancho"].max(), "x", datos["alto"].max(), "px")

# ---- 5. Profundidad de bit ----
print("\n===== PROFUNDIDAD DE BIT =====")
print(datos["bits"].astype(str).add(" bits").value_counts())
grises = datos[datos["bits"] == 8]["archivo"].tolist()
if grises:
    print("Imágenes en escala de grises (8 bits):", grises)

# ---- 6. Clases y cardinalidad ----
cardinalidad = datos["clase"].value_counts()
print("\n===== CLASES =====")
print("Número de clases:", len(cardinalidad))
print("\nCardinalidad (imágenes por clase):")
print(cardinalidad)

cardinalidad.to_frame("imagenes").to_csv(os.path.join(SALIDA, "cardinalidad_clases.csv"))
datos.to_csv(os.path.join(SALIDA, "descripcion_dataset.csv"), index=False)
print("\nCSV guardados en:", SALIDA)

# ---- 7. Gráfico de la cardinalidad ----
plt.figure(figsize=(7, 4))
plt.bar(cardinalidad.index, cardinalidad.values, color="steelblue")
for i, v in enumerate(cardinalidad.values):
    plt.text(i, v + 0.5, str(v), ha="center")          # número encima de cada barra
plt.title("Cardinalidad de cada clase")
plt.ylabel("Imágenes")
plt.tight_layout()
plt.show()