# Proyecto de Visión por Computador — Parcial 1 (UPS)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ALEVALENCIA112/Proyecto-VPC-unificado/blob/main/notebooks/Proyecto_Vision_Computador.ipynb)

**Asignatura:** Visión por Computador — Universidad Politécnica Salesiana  
**Integrantes:** Kevin Aguirre · Antony Cajamarca · Ronny Catucuago · Michael Merino · Emily Ortega · Alejandro Valencia  
**Dataset oficial:** 200 imágenes de medios de transporte con condiciones críticas de iluminación (`256×256` px, JPG, procedentes de ImageNet-256 en Kaggle): `school_bus` (50), `jeep` (50), `tractor` (50) y `space_shuttle` (50).

---

## Pipeline Completo (Extremo a Extremo)

Todos los módulos están conectados de extremo a extremo y se ejecutan en orden desde el cuaderno maestro ([`notebooks/Proyecto_Vision_Computador.ipynb`](notebooks/Proyecto_Vision_Computador.ipynb)):

```text
todas.zip (200 imágenes RGB, 4 clases × 50)
   │
   ▼
[Challenge 1] Conversión a Escala de Grises (NumPy vs. OpenCV)
   │  └─► resultados/challenge_1/integrado/grises/<clase>/*.png
   ├─────────────────────────────────────────────┐
   ▼                                             ▼
[Challenge 2] Ajuste de Contraste          [Challenge 3] Ecualización de Histograma
 (Cuadrada vs. Raíz Cuadrada, 120 imgs)     (Ampliación, Global vs. CLAHE, 200 imgs)
   │  └─► resultados/challenge_2/                │  └─► resultados/challenge_3/clahe/
   │                                             ▼
   │                                       [Challenge 4] Binarización
   │                                        (Manual T=127, Otsu, Gaussiano y Otsu+CLAHE)
   │                                             └─► resultados/challenge_4/
   ▼
Visualización integrada del pipeline completo en Google Colab
```

![Pipeline Completo C1 a C4](resultados/pipeline_completo.png)

---

## Módulos del Repositorio

| Módulo | Descripción | Script principal | Documentación |
| :--- | :--- | :--- | :--- |
| **Dataset Oficial** | Selección, filtrado por brillo/contraste y balanceo de las 4 clases (200 imágenes) | [`dataset/codigo/`](dataset/codigo/) | — |
| **Challenge 1** | Conversión RGB → Escala de Grises (`0.299R + 0.587G + 0.114B` en NumPy vs. `cv2.cvtColor`) | [`src/challenge_1/challenge_1_integrado.py`](src/challenge_1/challenge_1_integrado.py) | [`README`](src/challenge_1/README.md) |
| **Challenge 2** | Ajuste de Contraste no lineal: Función Cuadrada ($P^2/255$) vs. Raíz Cuadrada ($\sqrt{255P}$) | [`src/challenge_2/challenge_2_integrado.py`](src/challenge_2/challenge_2_integrado.py) | [`README`](src/challenge_2/README.md) |
| **Challenge 3** | Ecualización de Histograma (modular): Ampliación (2%–98%), `cv2.equalizeHist` y `CLAHE (2.0, 8×8)` | [`src/challenge_3/challenge_3_integrado.py`](src/challenge_3/challenge_3_integrado.py) | [`README`](src/challenge_3/README.md) |
| **Challenge 4** | Binarización: Umbral Manual ($T=127$), Otsu, Otsu + Gaussiano ($5×5$) y Otsu + CLAHE | [`src/challenge_4/challenge_4_integrado.py`](src/challenge_4/challenge_4_integrado.py) | [`README`](src/challenge_4/README.md) |

---

## Resumen de Resultados Oficiales ($n = 200$ imágenes)

### Challenge 1 — Escala de Grises (NumPy vs. OpenCV)
- **Equivalencia numérica:** Error Absoluto Medio (MAE) entre `0.000005` (`space_shuttle`) y `0.000049` (`school_bus`).
- **Rendimiento (30 repeticiones/imagen):** OpenCV resulta **30× a 39× más rápido** que la implementación manual en NumPy (`~0.029 ms` vs. `~0.98 ms` por imagen).

![Challenge 1 - Tiempos de ejecución](resultados/resumen_challenge_1/tiempos.png)

---

### Challenge 2 — Ajuste de Contraste ($n = 120$: 30 por clase)

| Técnica | Brillo medio ($\mu$) | Contraste ($\sigma$) | Entropía (bits) | Saturación (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Original** | 110.53 | 51.22 | 6.97 | 6.01 |
| **Función Cuadrada ($P^2/255$)** | 68.36 | 49.77 | 6.12 | 22.19 |
| **Función Raíz Cuadrada ($\sqrt{255P}$)** | 155.93 | 43.93 | 6.56 | 4.42 |

![Challenge 2 - Comparación cuantitativa](resultados/challenge_2/02_comparacion_cuantitativa.png)

---

### Challenge 3 — Ecualización de Histograma ($n = 200$)

| Técnica | Brillo ($\mu$) | Contraste ($\sigma$) | Entropía (bits) | Gradiente Sobel | Saturación (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Original** | 111.51 ± 43.60 | 53.72 ± 14.00 | 7.11 ± 0.45 | 85.83 ± 29.44 | 5.35 ± 8.56 |
| **Ampliación (2%–98%)** | 117.16 ± 39.12 | 67.63 ± 10.41 | 6.96 ± 0.45 | 108.75 ± 35.03 | 11.24 ± 8.52 |
| **Ecualización Global** | 128.31 ± 4.39 | **74.23 ± 1.86** | 6.87 ± 0.47 | 131.92 ± 46.72 | 5.53 ± 4.15 |
| **CLAHE (`2.0`, `8×8`)** | 125.03 ± 32.10 | 59.94 ± 9.47 | **7.54 ± 0.34** | **136.28 ± 44.07** | **3.54 ± 6.14** |

![Challenge 3 - Comparación entre las 4 clases](resultados/challenge_3/05_comparacion_entre_clases.png)

---

### Challenge 4 — Binarización ($n = 200$)

| Técnica | Umbral promedio | % Blanco | Separabilidad ($\eta$) | Densidad contornos | Tiempo (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Manual (`T = 127`)** | 127.00 ± 0.00 | 40.53 % | 0.6351 | 40.23 | 0.020 |
| **Otsu Estándar** | 115.09 ± 29.71 | 46.32 % | **0.7174** | 37.50 | 0.032 |
| **Otsu + Gaussiano (`5×5`)** | 115.48 ± 31.94 | 45.47 % | 0.6641 | **6.70** | 0.204 |
| **Otsu + CLAHE** | 123.51 ± 19.19 | **50.92 %** | 0.6250 | 42.92 | 0.037 |

![Challenge 4 - Métricas cuantitativas](resultados/challenge_4/04_metricas_cuantitativas_dataset.png)

---

## Estructura del Repositorio

```text
Proyecto-VPC-unificado/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── Proyecto_Vision_Computador.ipynb   # Notebook maestro pre-ejecutado (listo para GitHub y Colab)
├── dataset/
│   └── codigo/                            # Scripts de selección y descripción del dataset
├── src/
│   ├── challenge_1/                       # Conversión a escala de grises
│   ├── challenge_2/                       # Ajuste de contraste (Cuadrada vs. Raíz)
│   ├── challenge_3/                       # Ecualización global vs. CLAHE (modularizado)
│   └── challenge_4/                       # Binarización (Manual, Otsu, Gaussiano, CLAHE)
└── resultados/
    ├── pipeline_completo.png              # Vista integrada de las 4 clases (C1 → C2 → C3 → C4)
    ├── resumen_challenge_1/               # Gráficas resumen del Challenge 1
    ├── challenge_2/                       # 3 gráficas PNG + 4 CSVs (120 imágenes)
    ├── challenge_3/                       # 5 gráficas PNG + 5 CSVs (200 imágenes)
    └── challenge_4/                       # 4 gráficas PNG + 3 CSVs (200 imágenes)
```

---

## Cómo ejecutar el proyecto completo

### En Google Colab (1 clic)
Haz clic en el botón **Open in Colab** al inicio de este documento y ejecuta **Entorno de ejecución → Ejecutar todas**. El notebook permite cargar `todas.zip` desde Google Drive (`/content/drive/MyDrive/Proyecto_VPC/todas.zip`) o subirlo directamente desde tu computadora.

### En local (Python 3.10+)
```bash
pip install -r requirements.txt
python src/challenge_1/challenge_1_integrado.py
python src/challenge_2/challenge_2_integrado.py
python src/challenge_3/challenge_3_integrado.py
python src/challenge_4/challenge_4_integrado.py
```
