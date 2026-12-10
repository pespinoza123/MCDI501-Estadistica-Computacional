# S3 · Cierre y comunicación del proyecto

Ejecuta desde la raíz el [notebook maestro](../Notebook_Maestro.ipynb) o el [notebook S3](Sumativa3.ipynb). Ambos contienen las celdas ejecutadas. La versión `analisis.py` es la fuente equivalente. Las decisiones y su justificación se documentan en el [informe](informe/Informe_Final_UNAB.pdf).

| Evidencia | Contenido |
| --- | --- |
| `01_particion` | ID y asignación fija 70/30; prevalencia aproximada de 22,12 % |
| `02_predictores_imputacion`, `03_*` | Spearman fuente, ajustes OLS y pruebas sobre residuos |
| `04_*` | Faltantes, tamaños, distribución y preservación de correlaciones |
| `05_*`, `06_*` | Validación interna, selección de bloques, AIC/BIC y trayectorias |
| `07_*` | Coeficientes/OR de tres logísticas, matrices, ROC y predicciones |
| `08_*` | Error de imputación frente a valores ocultos, OR por estrategia y test común/propio |
| `09_*` | VIF, prueba cuadrática del logit, residuos, influencia y sensibilidad |
| `10_*` | Remuestras, separaciones/no convergencias, estimaciones e IC 95 %, unidades |
| `11_auditoria.json` | Huella del insumo, recuentos, pesos, semillas y modelo final |

**Figuras:** 01 ROC (ranking), 02 matrices (errores al umbral), 03 OR (dirección e incertidumbre), 04 bootstrap (variación de coeficientes), 05 imputación (real frente a reconstruido), 06 residuos/influencia (diagnóstico y sensibilidad), 07 OLS (heterocedasticidad y colas), 08 estrés S2 (cola de la cartera simulada). Pie e interpretación en el notebook.

**Consideraciones:** AIC/BIC se comparan con log-verosimilitud no ponderada y filas idénticas, luego se refitan las tres especificaciones con pesos. M3 es reducido hasta cuatro bloques. La auditoría de imputación y el contraste de desempeño no miran valores ocultos para entrenar. Para las estrategias se congela M3. Los IC bootstrap son condicionales al preprocesamiento, variables y pesos aprendidos. Los OR describen asociaciones y el score de clase ponderada no está calibrado.
