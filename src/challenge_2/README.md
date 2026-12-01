
# Proyecto de Visión por Computador – Parcial 1

## Challenge 2: Ajuste del contraste

### Descripción del proyecto

Este proyecto tiene como objetivo aplicar técnicas de procesamiento digital de imágenes para analizar y mejorar el contraste de imágenes pertenecientes a diferentes categorías.

Se trabaja con un dataset compuesto por cuatro clases: Jeep, Tractor, Bus y Cohete.

### Dataset

El dataset contiene 200 imágenes distribuidas de la siguiente manera:

| Clase | Cantidad de imágenes |
|---|---:|
| Jeep | 50 |
| Tractor | 50 |
| Bus | 50 |
| Cohete | 50 |
| **Total** | **200** |

Las imágenes se encuentran almacenadas en Google Drive, dentro de una carpeta denominada `todas`.

### Desarrollo del Challenge 2

El procesamiento se realiza individualmente para cada clase.

Se seleccionan tres grupos de imágenes:

- **Subexpuestas:** se seleccionan las 10 imágenes con menor media de intensidad.
- **Sobreexpuestas:** se seleccionan las 10 imágenes restantes con mayor media de intensidad.
- **Bajo contraste:** se seleccionan las 10 imágenes restantes con menor desviación estándar.

En total se procesan 30 imágenes por clase y 120 imágenes entre las cuatro clases.

### Algoritmos utilizados

Se implementan dos funciones para transformar los niveles de intensidad de las imágenes:

1. Función cuadrada.
2. Función raíz cuadrada.

Ambas se aplican a las imágenes seleccionadas para comparar sus resultados.

### Análisis de resultados

Para cada imagen se presentan:

- Imagen original.
- Imagen transformada mediante la función cuadrada.
- Imagen transformada mediante la función raíz cuadrada.
- Histograma original.
- Histograma de la función cuadrada.
- Histograma de la función raíz cuadrada.

Se comparan las transformaciones para evaluar sus efectos sobre el brillo y la distribución de intensidades, y determinar su comportamiento en cada categoría.

### Herramientas utilizadas

- Python
- Google Colab
- NumPy
- OpenCV
- Matplotlib

### Ejecución

1. Abrir el notebook `Challenge_2.ipynb` en Google Colab.
2. Montar Google Drive.
3. Colocar la ruta correcta de la carpeta `todas`.
4. Ejecutar las celdas del notebook.
5. Revisar las imágenes procesadas y sus histogramas.
