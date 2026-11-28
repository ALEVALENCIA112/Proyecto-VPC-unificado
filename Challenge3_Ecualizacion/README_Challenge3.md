# Challenge 3: Ecualización de Histograma (Global vs. CLAHE)

**Materia:** Visión por Computador — Parcial 1 (UPS)  
**Responsable:** Clase 4 (`Tractor`) y Challenge 3  
**Dataset evaluado:** 110 imágenes en escala de grises (`Bus`: 50 + `Tractor`: 60)

---

## 1. Metodología y Estructura del Dataset

### 1.1 Selección y balanceo de la Clase 4 (`Tractor`)
A partir de las 799 imágenes de la clase `tractor` del dataset `imagenet-256`, el script [`filtrar_tractor.py`](filtrar_tractor.py) convierte cada imagen a escala de grises (`0–255`), calcula el brillo medio ($\mu$) y la desviación estándar ($\sigma$) y aplica la misma regla de clasificación del grupo (`Seleccion_Contraste.R`):

- **Subexpuesta:** $\mu < 70$
- **Sobreexpuesta:** $\mu > 150$
- **Bajo contraste:** $70 \le \mu \le 150$ y $\sigma < 50$
- **Buena (descartada):** resto

Del total de 799 imágenes (36 subexpuestas, 33 sobreexpuestas, 93 de bajo contraste y 637 descartadas), se seleccionaron las **20 más representativas por condición** (las más oscuras, las más quemadas y las de menor $\sigma$), conformando un conjunto perfectamente balanceado de **60 imágenes** en `dataset/Tractor/`, empaquetado en `Tractor.zip`.

Al integrarse con `Bus.zip` (`dataset/Bus/`, 50 imágenes), el conjunto experimental suma **110 imágenes**:

| Clase | Subexpuesta | Sobreexpuesta | Bajo contraste | Total |
| :--- | :---: | :---: | :---: | :---: |
| **Bus** (Clase 1) | 27 | 9 | 14 | **50** |
| **Tractor** (Clase 4) | 20 | 20 | 20 | **60** |
| **Total combinado** | **47** | **29** | **34** | **110** |

### 1.2 Técnicas evaluadas
El script [`challenge3_ecualizacion.py`](challenge3_ecualizacion.py) procesa automáticamente todas las clases dentro de `dataset/` y compara cuatro versiones por imagen:

1. **Original:** imagen en escala de grises (`0–255`).
2. **Ampliación de histograma (Contrast Stretching):** estiramiento lineal entre los percentiles $P_2$ y $P_{98}$ hacia $[0, 255]$ para reducir la sensibilidad a píxeles atípicos en los extremos.
3. **Ecualización Global (`cv2.equalizeHist`):** transforma los niveles de gris mediante la función de distribución acumulada (CDF) global buscando un histograma aproximadamente uniforme.
4. **CLAHE (`cv2.createCLAHE`):** ecualización adaptativa por regiones con limitación de contraste e interpolación bilineal entre bloques.

### 1.3 Justificación teórica y empírica de los parámetros de CLAHE
Se eligió la configuración base **`clipLimit = 2.0`** y **`tileGridSize = (8, 8)`** con base en fundamentos teóricos y el análisis de sensibilidad (`resultados_challenge3/sensibilidad_clahe.csv` y `04_sensibilidad_clahe.png`):

- **`clipLimit = 2.0`:** limita la pendiente máxima de la CDF local redistribuyendo el exceso de píxeles del histograma de cada bloque. Un valor bajo (`1.0`) apenas mejora el contraste ($\sigma = 58.92$, entropía $7.27$ bits), mientras que valores altos (`4.0`–`8.0`) generan retornos decrecientes en entropía ($7.58$–$7.68$ bits) pero disparan el gradiente Sobel de `141.30` a `189.39` (+34 %), amplificando ruido de compresión JPEG en zonas lisas (cielo, asfalto, fondos blancos). Con `2.0` se captura la mayor parte de la ganancia de entropía (`7.44` bits) manteniendo el ruido controlado.
- **`tileGridSize = (8, 8)`:** sobre imágenes de `256×256` píxeles (resolución estándar de `imagenet-256`), una rejilla de $8 \times 8$ produce bloques locales de **`32×32` píxeles** (1 024 píxeles por bloque). Esto ofrece suficiente muestra estadística para estimar un histograma local estable sin perder adaptabilidad espacial: una rejilla más gruesa (`4×4`, bloques de `64×64`) se comporta de forma demasiado global, mientras que una más fina (`16×16`, bloques de `16×16`) sobre-segmenta la imagen y eleva el gradiente de ruido hasta `208.98` (con `clipLimit = 8.0`).

---

## 2. Resultados Cuantitativos (`Bus` + `Tractor`, $n = 110$)

### 2.1 Comparación global por técnica (Media ± DE)

| Técnica | Brillo medio ($\mu$) | Contraste global ($\sigma$) | Entropía de Shannon (bits) | Nitidez / Gradiente Sobel | Saturación extremos (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Original** | 108.56 ± 44.59 | 54.63 ± 16.47 | 6.99 ± 0.68 | 88.54 ± 31.47 | 9.00 ± 14.83 |
| **Ampliación (2%–98%)** | 115.82 ± 37.74 | 70.12 ± 12.90 | 6.85 ± 0.67 | 114.43 ± 36.02 | 14.20 ± 14.12 |
| **Ecualización Global (`equalizeHist`)** | 128.50 ± 8.56 | **75.55 ± 5.06** | 6.76 ± 0.70 | 138.80 ± 49.06 | 7.82 ± 9.53 |
| **CLAHE (`clipLimit=2.0`, `8×8`)** | 123.45 ± 34.31 | 62.03 ± 10.58 | **7.44 ± 0.63** | **141.30 ± 45.97** | **6.31 ± 11.68** |

> *Nota:* La saturación mide el porcentaje de píxeles en los extremos (`≤ 5` o `≥ 250`). Los valores exactos por imagen y por grupo están disponibles en `resultados_challenge3/resumen_por_tecnica.csv` y `resultados_challenge3/resumen_por_grupo.csv`.

### 2.2 Desglose por condición de iluminación (Media)

| Condición ($n$) | Técnica | Brillo ($\mu$) | Contraste ($\sigma$) | Entropía (bits) | Gradiente Sobel | Saturación (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Subexpuesta** ($n = 47$) | Original | 69.05 | 53.60 | 6.98 | 90.71 | 10.26 |
| | Ampliación | 83.12 | 69.70 | 6.85 | 114.59 | 14.37 |
| | Ecualización Global | 125.40 | 74.20 | 6.76 | 140.08 | 6.68 |
| | **CLAHE** | **93.66** | **62.00** | **7.46** | **140.54** | **4.86** |
| **Sobreexpuesta** ($n = 29$) | Original | 168.85 | 72.32 | 6.79 | 87.24 | 16.87 |
| | Ampliación | 164.03 | 80.96 | 6.68 | 97.50 | 23.66 |
| | Ecualización Global | 133.58 | 79.84 | 6.48 | 105.84 | 13.71 |
| | **CLAHE** | **167.82** | **70.82** | **7.12** | **126.43** | **15.20** |
| **Bajo contraste** ($n = 34$) | Original | 111.75 | 40.97 | 7.17 | 86.65 | 0.54 |
| | Ampliación | 119.91 | 61.44 | 6.99 | 128.65 | 5.90 |
| | Ecualización Global | 128.45 | 73.76 | 6.99 | 165.15 | 4.38 |
| | **CLAHE** | **126.80** | **54.57** | **7.69** | **155.04** | **0.74** |

### 2.3 Comparación entre clases (`Bus` vs. `Tractor`)

| Clase ($n$) | Técnica | Contraste ($\sigma$, Media ± DE) | Entropía (bits, Media ± DE) | Saturación media (%) |
| :--- | :--- | :---: | :---: | :---: |
| **Bus** ($n = 50$) | Original | 55.77 ± 12.08 | 7.29 ± 0.40 | 5.30 |
| | `equalizeHist` | 74.53 ± 2.04 | 7.07 ± 0.41 | 5.95 |
| | **CLAHE** | **63.04 ± 8.34** | **7.65 ± 0.32** | **3.94** |
| **Tractor** ($n = 60$) | Original | 53.68 ± 19.44 | 6.74 ± 0.76 | 12.08 |
| | `equalizeHist` | 76.41 ± 6.49 | 6.50 ± 0.79 | 9.39 |
| | **CLAHE** | **61.19 ± 12.13** | **7.26 ± 0.75** | **8.28** |

---

## 3. Análisis Cualitativo de Ganancias y Fallos

A partir de las gráficas `01_casos_destacados.png`, `02_ejemplos_histogramas_por_grupo.png` y `05_comparacion_entre_clases.png`:

1. **Imágenes subexpuestas (zonas oscuras):**
   - `equalizeHist` empuja el brillo medio de `69.05` hasta `125.40` de forma rígida, lo que aclara en exceso las sombras profundas y lava el fondo (ver `Tractor/256.jpg` y `Bus/160.jpg`, donde el asfalto mojado aparece granulado y grisáceo).
   - **CLAHE** recupera detalles estructurales ocultos (chasis, neumáticos, señal `STOP` en `Bus/160.jpg`) con un brillo natural (`93.66`), reduce la saturación extrema a más de la mitad (`10.26 % → 4.86 %`) y logra la mayor riqueza tonal (`7.46` bits vs. `6.76` bits de ecualización global).
2. **Imágenes sobreexpuestas:**
   - La **ampliación de histograma** empeora el recorte en altas luces (`23.66 %` de saturación) al empujar aún más los píxeles cercanos al blanco hacia `255`.
   - `equalizeHist` falla de forma evidente cuando existe un fondo brillante dominante (ejemplo crítico: `Tractor/554.jpg`, fondo blanco de catálogo): al intentar aplanar el pico del fondo, genera halos y bloques de cuantización JPEG alrededor de la silueta del tractor, bajando la entropía de `5.46` a `5.09` bits.
   - **CLAHE** preserva la limpieza del fondo mientras realza el contraste interno del objeto (`H = 6.94` bits en `Tractor/554.jpg` y `H = 7.73` bits en `Bus/353.jpg`).
3. **Imágenes de bajo contraste:**
   - En `Tractor/564.jpg`, el histograma original está concentrado en tonos medios (`σ = 39.2`). Aunque `equalizeHist` logra el mayor $\sigma$ (`73.8`), su histograma muestra el característico **efecto peine** (huecos entre niveles y fusión de tonos vecinos) que reduce la entropía (`7.24 → 7.06`).
   - **CLAHE** expande suavemente el histograma sin crear vacíos ni saturar extremos (`0.74 %` de saturación frente a `4.38 %` de global), alcanzando la entropía más alta del experimento (**`7.69` bits** promedio en el grupo).
4. **Diferencias entre clases (`Bus` vs. `Tractor`):**
   - `Tractor` presenta mayor variabilidad de contraste inicial ($\sigma = 53.68 \pm 19.44$) y menor entropía base (`6.74` bits) que `Bus` (`7.29` bits), debido a la presencia de fondos muy uniformes (cielo despejado, fondos blancos de catálogo y campos homogéneos) y mayor proporción de sobreexpuestas (`20/60` vs. `9/50`).
   - Aun así, en **ambas clases** el patrón es idéntico: `equalizeHist` impone un contraste casi fijo ($\sigma \approx 75$) a costa de perder entropía (`-0.22` bits en `Bus` y `-0.24` bits en `Tractor`), mientras que **CLAHE** aumenta la entropía consistentemente (`+0.36` bits en `Bus` y `+0.52` bits en `Tractor`) y minimiza la saturación en las dos clases.

---

## 4. Conclusiones

1. **Superioridad de CLAHE frente a técnicas globales en balance información–naturalidad:** Aunque `cv2.equalizeHist` maximiza la desviación estándar global (`75.55` vs. `62.03` de CLAHE), lo hace forzando toda imagen hacia una distribución uniforme ($\mu \approx 128$, $\sigma \approx 74$), lo que fusiona niveles discretos de gris y **reduce** la entropía promedio (`6.99 → 6.76` bits). En contraste, **CLAHE (`clipLimit=2.0`, `8×8`)** es la única técnica que incrementa simultáneamente el contraste (`+13.5 %`), la nitidez de bordes (`+59.6 %` en gradiente Sobel) y la entropía de Shannon (`6.99 → 7.44` bits), a la vez que obtiene la menor saturación de píxeles (`6.31 %`), comportándose de forma consistente tanto en `Bus` como en `Tractor`.
2. **Cuándo falla la ecualización global:** La ecualización global fracasa principalmente en dos escenarios identificados experimentalmente: (a) imágenes con **fondos extensos y homogéneos** (p. ej., `Tractor/554.jpg` con fondo blanco o cielos planos), donde un pico dominante en el histograma distorsiona la CDF global y produce halos, posterización y amplificación de artefactos JPEG; y (b) escenas **muy oscuras o de bajo contraste**, donde eleva el piso de ruido en regiones planas y provoca el efecto peine con pérdida de detalle tonal fino.
3. **Mejoras futuras recomendadas:** Para extender este módulo al resto del proyecto (al incorporar las Clases 2 y 3) y a pipelines de detección/clasificación en color, se recomienda: (a) aplicar CLAHE exclusivamente sobre el **canal de luminancia `L` en espacio CIELAB** (o `Y` en YCrCb) para preservar la fidelidad cromática sin alterar la saturación de color; (b) incorporar un **pre-filtrado suave preservador de bordes** (como filtro bilateral) antes de CLAHE en imágenes severamente subexpuestas para evitar realzar ruido de sensor; y (c) evaluar un ajuste adaptativo de `clipLimit` condicionado a la desviación estándar inicial de la imagen.

---

## 5. Archivos Generados

- [`filtrar_tractor.py`](filtrar_tractor.py) — Clasificación y balanceo de la Clase 4 (`Tractor`) + generación de `Tractor.zip`.
- [`challenge3_ecualizacion.py`](challenge3_ecualizacion.py) — Evaluación cuantitativa, análisis de sensibilidad CLAHE y generación de gráficas.
- `resultados_challenge3/`:
  - `metricas_por_imagen.csv`, `resumen_por_tecnica.csv`, `resumen_por_grupo.csv`, `sensibilidad_clahe.csv`
  - `01_casos_destacados.png`
  - `02_ejemplos_histogramas_por_grupo.png`
  - `03_comparacion_metricas_tecnicas.png`
  - `04_sensibilidad_clahe.png`
  - `05_comparacion_entre_clases.png`
