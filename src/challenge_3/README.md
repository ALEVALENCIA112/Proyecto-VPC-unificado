# Challenge 3: Ecualización de Histograma (Global vs. CLAHE)

**Materia:** Visión por Computador — Parcial 1 (UPS)  
**Responsable:** Emily Ortega (Clase 4 `tractor` y Challenge 3)  
**Dataset oficial evaluado:** **200 imágenes** (`school_bus`: 50, `jeep`: 50, `tractor`: 50, `space_shuttle`: 50)

---

## 1. Arquitectura Modular e Integración con Google Colab

El Challenge 3 está organizado en módulos independientes según su responsabilidad (siguiendo la estructura de `src/challenge_1/`):

| Archivo | Responsabilidad |
| :--- | :--- |
| [`cargar_dataset.py`](cargar_dataset.py) | Detecta la fuente de las 200 imágenes oficiales (grises de Challenge 1 o `data/dataset_final/`) y clasifica su iluminación. |
| [`ecualizacion.py`](ecualizacion.py) | Implementa las 4 técnicas: Original, Ampliación lineal (`2%–98%`), `cv2.equalizeHist` y `CLAHE (2.0, 8×8)`. |
| [`metricas_ecualizacion.py`](metricas_ecualizacion.py) | Calcula brillo, contraste, entropía de Shannon, gradiente Sobel, rango dinámico, saturación y tablas CSV. |
| [`sensibilidad_clahe.py`](sensibilidad_clahe.py) | Ejecuta la búsqueda en rejilla de 12 configuraciones (`clipLimit × tileGridSize`) sobre las 200 imágenes. |
| [`graficas_ecualizacion.py`](graficas_ecualizacion.py) | Genera las 5 gráficas PNG (`01` a `05`) con `plt.subplot()`. |
| [`challenge_3_integrado.py`](challenge_3_integrado.py) | Orquestador principal que conecta todos los módulos para ejecutarse con un solo comando en Google Colab. |

Flujo al ejecutar [`challenge_3_integrado.py`](challenge_3_integrado.py):

1. Lee automáticamente las **200 imágenes en escala de grises** generadas por Challenge 1 en `resultados/challenge_1/integrado/grises/<clase>/*.png` (o, como respaldo, directamente desde `data/dataset_final/<clase>/*.jpg`).
2. Clasifica la condición de iluminación de cada imagen con los umbrales del grupo (`media < 70` → Subexpuesta, `media > 150` → Sobreexpuesta, `desviación < 50` → Bajo contraste, resto → Normal):
   - **Subexpuesta:** 54 imágenes
   - **Sobreexpuesta:** 56 imágenes
   - **Bajo contraste:** 62 imágenes
   - **Normal:** 28 imágenes
3. Compara **4 versiones** por imagen:
   - **Original** (escala de grises `0–255`)
   - **Ampliación de histograma** (estiramiento lineal con percentiles `2%–98%`)
   - **Ecualización Global** (`cv2.equalizeHist`)
   - **CLAHE** (`cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))`)
4. Guarda todas las métricas y gráficas en `resultados/challenge_3/`, además de las 200 imágenes mejoradas con CLAHE en `resultados/challenge_3/clahe/<clase>/*.png` (disponibles para uso posterior en Colab).

### Ejecución rápida en Google Colab (después del Challenge 1)
```python
!python src/challenge_3/challenge_3_integrado.py
```
```python
from IPython.display import display, Image

for grafica in [
    "01_casos_destacados.png",
    "02_ejemplos_histogramas_por_grupo.png",
    "03_comparacion_metricas_tecnicas.png",
    "04_sensibilidad_clahe.png",
    "05_comparacion_entre_clases.png",
]:
    display(Image(filename=f"resultados/challenge_3/{grafica}"))
```

---

## 2. Justificación Teórica y Empírica de Parámetros en CLAHE

Con base en el análisis de sensibilidad sobre las **200 imágenes** (`resultados/challenge_3/sensibilidad_clahe.csv`):

- **`clipLimit = 2.0`:** limita la pendiente máxima de la función de distribución acumulada (CDF) local para evitar amplificar ruido en regiones homogéneas (cielo, asfalto, fondos lisos). Un valor bajo (`1.0`) sub-ecualiza (`σ = 57.33`, entropía `7.38` bits), mientras que valores altos (`4.0`–`8.0`) aportan ganancias marginales en entropía (`7.69`–`7.79` bits) pero disparan el gradiente Sobel de `136.28` hasta `185.23` (+36 %), introduciendo ruido granular y artefactos de compresión JPEG.
- **`tileGridSize = (8, 8)`:** sobre imágenes de `256×256` píxeles, genera bloques locales de **`32×32` píxeles** (1 024 píxeles por bloque), logrando suficiente estabilidad estadística en el histograma local sin perder adaptabilidad espacial. Una rejilla `4×4` (`64×64` px) se aproxima demasiado al comportamiento global, mientras que `16×16` (`16×16` px) sobre-segmenta la imagen y eleva el gradiente de ruido hasta `204.07` (con `clipLimit = 8.0`).

---

## 3. Resultados Cuantitativos Oficiales ($n = 200$ imágenes)

### 3.1 Comparación global por técnica (Media ± DE)

| Técnica | Brillo medio ($\mu$) | Contraste global ($\sigma$) | Entropía de Shannon (bits) | Nitidez / Gradiente Sobel | Saturación extremos (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Original** | 111.51 ± 43.60 | 53.72 ± 14.00 | 7.11 ± 0.45 | 85.83 ± 29.44 | 5.35 ± 8.56 |
| **Ampliación (2%–98%)** | 117.16 ± 39.12 | 67.63 ± 10.41 | 6.96 ± 0.45 | 108.75 ± 35.03 | 11.24 ± 8.52 |
| **Ecualización Global (`equalizeHist`)** | 128.31 ± 4.39 | **74.23 ± 1.86** | 6.87 ± 0.47 | 131.92 ± 46.72 | 5.53 ± 4.15 |
| **CLAHE (`clipLimit=2.0`, `8×8`)** | 125.03 ± 32.10 | 59.94 ± 9.47 | **7.54 ± 0.34** | **136.28 ± 44.07** | **3.54 ± 6.14** |

### 3.2 Desglose por condición de iluminación (Media)

| Condición ($n$) | Técnica | Brillo ($\mu$) | Contraste ($\sigma$) | Entropía (bits) | Gradiente Sobel | Saturación (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Subexpuesta** ($n = 54$) | Original | 58.15 | 51.44 | 6.89 | 80.77 | 8.71 |
| | Ampliación | 71.01 | 65.96 | 6.75 | 104.09 | 14.73 |
| | Ecualización Global | 126.43 | 73.88 | 6.65 | 135.14 | 5.73 |
| | **CLAHE** | **84.95** | **60.17** | **7.43** | **129.59** | **4.21** |
| **Sobreexpuesta** ($n = 56$) | Original | 164.62 | 62.98 | 7.07 | 81.84 | 7.06 |
| | Ampliación | 161.00 | 73.74 | 6.93 | 95.60 | 13.56 |
| | Ecualización Global | 129.84 | 75.28 | 6.79 | 106.65 | 6.97 |
| | **CLAHE** | **162.44** | **63.11** | **7.43** | **121.91** | **5.88** |
| **Bajo contraste** ($n = 62$) | Original | 108.77 | 43.65 | 7.20 | 86.63 | 0.88 |
| | Ampliación | 117.86 | 61.07 | 7.02 | 119.19 | 6.06 |
| | Ecualización Global | 128.65 | 73.71 | 6.99 | 151.51 | 4.29 |
| | **CLAHE** | **124.93** | **54.23** | **7.64** | **147.39** | **0.95** |
| **Normal** ($n = 28$) | Original | 114.26 | 61.88 | 7.43 | 101.82 | 5.35 |
| | Ampliación | 116.96 | 73.13 | 7.29 | 120.89 | 11.31 |
| | Ecualización Global | 128.13 | 73.99 | 7.20 | 132.87 | 5.01 |
| | **CLAHE** | **127.76** | **65.81** | **7.76** | **153.34** | **3.31** |

### 3.3 Comparación entre las 4 clases oficiales ($n = 50$ por clase)

| Clase | Original ($\sigma$ / $H$) | `equalizeHist` ($\sigma$ / $H$) | **CLAHE** ($\sigma$ / $H$) | Saturación CLAHE vs. Original |
| :--- | :---: | :---: | :---: | :---: |
| **Bus** (`school_bus`) | 54.93 / 7.20 bits | 74.49 / 6.98 bits | **62.17 / 7.60 bits** (+0.41) | **4.27 %** vs. 6.74 % |
| **Jeep** (`jeep`) | 54.10 / 7.20 bits | 74.22 / 6.96 bits | **59.98 / 7.60 bits** (+0.40) | **3.31 %** vs. 4.70 % |
| **Tractor** (`tractor`) | 54.08 / 7.19 bits | 74.07 / 6.96 bits | **61.26 / 7.62 bits** (+0.43) | **3.45 %** vs. 5.80 % |
| **Cohete** (`space_shuttle`) | 51.76 / 6.86 bits | 74.15 / 6.60 bits | **56.35 / 7.33 bits** (+0.47) | **3.13 %** vs. 4.18 % |

---

## 4. Análisis Cualitativo de Ganancias y Fallos

- **Zonas oscuras (Subexpuestas):** `equalizeHist` eleva el brillo medio bruscamente de `58.15` a `126.43`, lavando sombras profundas y generando efecto peine en el histograma (ver `tractor_024.png`). **CLAHE** recupera detalles estructurales con brillo natural (`84.95`), reduce la saturación extrema a menos de la mitad (`8.71 % → 4.21 %`) y aumenta la entropía en `+0.54` bits (`6.89 → 7.43`).
- **Zonas sobreexpuestas:** la ampliación de histograma empeora el recorte (`13.56 %` de saturación) y `equalizeHist` destruye cielos y fondos uniformes con bloques de cuantización JPEG y bandas artificiales (ver `cohete_039.png` y `jeep_044.png`, donde la entropía cae a `6.22` y `6.45` bits). **CLAHE** mantiene fondos limpios mientras recupera detalles de la torre de lanzamiento y del chasis (`H = 7.33` y `7.34` bits).
- **Imágenes de bajo contraste:** `equalizeHist` introduce huecos visibles en el histograma (`jeep_016.png` y `cohete_008.png`), reduciendo la entropía (`7.20 → 6.99`). **CLAHE** ensancha el histograma de forma continua sin saturar extremos (`0.95 %` vs. `4.29 %` de global), logrando `7.64` bits promedio.
- **Diferencias entre clases:** `Cohete` presenta la menor entropía original (`6.86` bits) por la abundancia de cielos planos y fondos espaciales oscuros, y es precisamente la clase donde **CLAHE** consigue la mayor ganancia de entropía (`+0.47` bits) frente al peor descenso de `equalizeHist` (`-0.26` bits). En las **4 clases**, CLAHE supera consistentemente a las técnicas globales en entropía y control de saturación.

---

## 5. Conclusiones

1. **CLAHE ofrece el mejor compromiso entre contraste, riqueza tonal y naturalidad en las 4 clases:** Aunque `cv2.equalizeHist` maximiza el contraste global (`74.23` vs. `59.94`), lo logra imponiendo una distribución casi uniforme ($\mu \approx 128$, $\sigma \approx 74$) que fusiona tonos discretos y reduce la entropía promedio (`7.11 → 6.87` bits). **CLAHE (`clipLimit=2.0`, `8×8`)** es la única técnica que mejora simultáneamente contraste (`+11.6 %`), nitidez Sobel (`+58.8 %`) y entropía (`7.11 → 7.54` bits) mientras minimiza la saturación (`3.54 %`).
2. **Escenarios donde falla la ecualización global:** La ecualización global falla de forma sistemática en escenas con **fondos extensos y homogéneos** (cielos despejados en `cohete_039.png`, `jeep_044.png`, `cohete_008.png`), donde el pico dominante del fondo distorsiona la CDF global y amplifica bloques JPEG/halos; y en escenas **subexpuestas o de bajo contraste**, donde genera el efecto peine con pérdida de niveles de gris.
3. **Mejoras futuras para pipelines en color y etapas posteriores:** Como evolución del sistema se propone: (a) aplicar CLAHE exclusivamente en el **canal de luminancia `L` (espacio CIELAB)** para mejorar contraste sin distorsionar colores originales; (b) anteponer un **filtro bilateral suave** en imágenes severamente subexpuestas para no amplificar ruido de sensor; y (c) ajustar `clipLimit` dinámicamente según la desviación estándar inicial de cada imagen.

---

## 6. Gráficas Generadas

![Casos destacados](../../resultados/challenge_3/01_casos_destacados.png)
![Ejemplos e histogramas por condición](../../resultados/challenge_3/02_ejemplos_histogramas_por_grupo.png)
![Comparación cuantitativa por técnica](../../resultados/challenge_3/03_comparacion_metricas_tecnicas.png)
![Sensibilidad de parámetros CLAHE](../../resultados/challenge_3/04_sensibilidad_clahe.png)
![Comparación entre las 4 clases](../../resultados/challenge_3/05_comparacion_entre_clases.png)
