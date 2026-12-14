# MCDI501 – Estadística Computacional para la Toma de Decisiones

## Proyecto final integrado

**Título:** Factores asociados al incumplimiento de pago de tarjetas de crédito.

- Universidad Andrés Bello (UNAB).
- Magíster en Ciencia de Datos e Inteligencia Artificial.
- Estudiante: Pamela Espinoza Díaz.
- Grupo: 9.
- Profesor: Jean Paul Maidana González.
- Año: 2026.

## 1. Objetivo del proyecto

Identificar los factores asociados al incumplimiento de pago mediante técnicas de inferencia estadística, simulación computacional y modelamiento predictivo, evaluando el impacto de los datos faltantes y la estabilidad de los resultados.

## 2. Dataset

Default of Credit Card Clients – UCI Machine Learning Repository.

- 30.000 clientes.
- 6.636 incumplimientos.
- Tasa de incumplimiento: 22,12 %.
- Variable objetivo: DEFAULT.
- Datos faltantes artificiales mediante mecanismo MCAR.

## 3. Etapas del proyecto

| Etapa | Contenido | Acceso |
|---|---|---|
| S1 | Análisis exploratorio e inferencia estadística | [Sumativa 1](./S1/) |
| S2 | Bootstrap, permutación, Monte Carlo y robustez | [Sumativa 2](./S2/) |
| S3 | Imputación, regresión logística y evaluación predictiva | [Sumativa 3](./S3/) |

## 4. Principales resultados

| Indicador | Resultado |
|---|---:|
| Tasa de incumplimiento | 22,12 % |
| Diferencia promedio del límite de crédito | -48.544 NT$ |
| Incremento del riesgo bajo estrés simulado | 15,4 veces |
| R² de imputación de factura | 0,926 |
| R² de imputación del límite | 0,191 |
| VIF máximo del modelo final | 1,81 |
| AUC del modelo M3 | 0,7523 |
| Exactitud | 77,38 % |
| Precisión | 49,00 % |
| Recall | 55,10 % |
| F1-score | 0,519 |
| Réplicas bootstrap válidas | 1.990 de 2.000 |

## 5. Evidencias de la Sumativa 3

| Criterio | Puntaje máximo | Evidencia |
|---|---:|---|
| Imputación y datos faltantes | 21 | Comparación de tres estrategias |
| Regresión logística | 30 | Modelos M1, M2 y M3 |
| Estabilidad y bootstrap | 30 | Coeficientes, odds ratios e intervalos |
| Impacto de la imputación | 9 | Comparación del desempeño predictivo |
| Informe integrado | 9 | Informe técnico final |
| Presentación | 9 | Presentación de resultados |
| Total | 108 | |

## 6. Archivos de la entrega final

- [Notebook Sumativa 3](./S3/Sumativa3.ipynb)
- [Código Python](./S3/analisis.py)
- [Resultados estadísticos](./S3/resultados/)
- [Gráficos y visualizaciones](./S3/figuras/)
- [Informe técnico](./S3/informe/)
- [Presentación PowerPoint](./S3/presentacion/)
- [Documentación S3](./S3/README.md)

## 7. Reproducibilidad

Instalar las dependencias del proyecto:

    pip install -r requirements.txt

Ejecutar los notebooks respetando el orden S1, S2 y S3.

Se conserva la base procesada original, las semillas y la trazabilidad de los resultados. La imputación y el preprocesamiento se ajustan utilizando los datos de entrenamiento.

## 8. Limitaciones

Los resultados corresponden a una base histórica de Taiwán del año 2005. Las asociaciones estadísticas no implican causalidad ni permiten extrapolar directamente los resultados a otras poblaciones.

El modelo constituye una herramienta de apoyo a la toma de decisiones y requiere validación externa antes de su aplicación real.

## 9. Referencia del dataset

Yeh, I.-C. (2009). Default of credit card clients.
UCI Machine Learning Repository.
https://doi.org/10.24432/C55S3H

## Presentación audiovisual – Sumativa 3

[Ver video de exposición final](https://youtu.be/EKgR334sRs8)
