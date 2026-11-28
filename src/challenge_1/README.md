
# Challenge 1 - Conversión a escala de grises

## Objetivo

Convertir imágenes RGB a escala de grises mediante una implementación
propia con NumPy y compararla con la función optimizada de OpenCV.

## Implementación

Se utiliza la fórmula ponderada:

Y = 0.299R + 0.587G + 0.114B

Los coeficientes permiten representar la intensidad de cada píxel
considerando que el ojo humano es más sensible al verde que al azul.

Se compara la implementación propia con cv2.cvtColor().

## Dataset inicial

- Clase: school_bus
- Imágenes: 50
- Resolución: 256 x 256
- Canales originales: RGB

## Resultados iniciales

- Error absoluto promedio: 0.000054
- Error máximo promedio por imagen: 0.000443
- Tiempo NumPy (benchmark): 2.188319 ms
- Tiempo OpenCV (benchmark): 0.193483 ms
- Factor de velocidad: 11.31 veces

Las mediciones corresponden al dataset inicial de 50 imágenes
y a 30 repeticiones por imagen.

## Programas

- escala_grises.py: prueba visual con una imagen.
- evaluar_grises.py: evaluación de errores y tiempos.
- benchmark_grises.py: mediciones repetidas de rendimiento.
- comparar_casos.py: mejor caso, caso típico y peor caso.

## Ejecución

Desde la raíz del repositorio:

python src/challenge_1/escala_grises.py
python src/challenge_1/evaluar_grises.py
python src/challenge_1/benchmark_grises.py
python src/challenge_1/comparar_casos.py

## Conclusión preliminar

Ambos métodos generan imágenes prácticamente idénticas.

OpenCV presenta un menor tiempo de procesamiento debido a su
implementación optimizada.

Estos resultados corresponden a las primeras 50 imágenes;
se ampliará el análisis cuando estén disponibles las demás clases.


## Procesamiento del dataset completo

El archivo `pipeline_grises.py` permite convertir las imágenes
RGB de las cuatro clases a escala de grises.

Clases:
- school_bus
- jeep
- tractor
- space_shuttle

### Ejecutar

Desde la raíz del repositorio:

```bash
python src/challenge_1/pipeline_grises.py
```

### Entrada

```text
dataset/
├── school_bus/
├── jeep/
├── tractor/
└── space_shuttle/
```

Cada carpeta puede contener subcarpetas con imágenes.

### Salida

Las imágenes convertidas se guardan en:

`resultados/challenge_1/grises/`

Se conserva la estructura original de cada clase,
pero las imágenes se guardan en formato PNG para
evitar pérdidas adicionales de compresión.

También se genera:

`resultados/challenge_1/pipeline_grises.csv`

Este CSV contiene la clase, el nombre del archivo,
la ruta original, la ruta convertida y el error MAE
entre NumPy y OpenCV.

### Resultados preliminares

- School Bus: 50 imágenes evaluadas.
- Jeep: 60 imágenes evaluadas.
- Error MAE promedio Jeep: 0.000011.

Las clases Tractor y Space Shuttle se incorporarán
cuando esté disponible el dataset unificado.