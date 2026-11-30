# Challenge 4: Binarización (Umbralización Manual y Método de Otsu)

Este módulo implementa la etapa de segmentación binaria sobre el dataset oficial (200 imágenes: `school_bus`, `jeep`, `tractor`, `space_shuttle`).

## Técnicas Evaluadas
1. **Umbral Manual Fijo (`T = 127`):** Corte binario simple (`cv2.THRESH_BINARY`) definido tras el análisis de histogramas de intensidades.
2. **Umbral Automático de Otsu (`cv2.THRESH_OTSU`):** Cálculo dinámico del umbral óptimo maximizando la varianza entre clases ($\sigma_B^2$).
3. **Otsu + Filtro Gaussiano (`5x5`):** Suavizado previo para atenuar ruido de alta frecuencia y mejorar la continuidad de contornos.
4. **Otsu post-CLAHE:** Binarización sobre imágenes ecualizadas localmente (conectado con la salida del Challenge 3).

## Ejecución
Desde la raíz del proyecto:
```bash
python src/challenge_4/challenge_4_integrado.py