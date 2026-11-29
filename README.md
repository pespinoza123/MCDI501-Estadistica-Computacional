Sumativa 1 — MCDI501

Análisis estadístico de factores asociados al riesgo crediticio

Universidad: Universidad Andrés Bello
Programa: Magíster en Ciencia de Datos e Inteligencia Artificial
Asignatura: Estadística Computacional
Estudiante: Pamela Espinoza Díaz
Docente: Juan Pablo Maidana
Dataset: Give Me Some Credit (cs-training.csv)
Año: 2026

1. Objetivo del proyecto

Analizar los factores financieros y demográficos asociados al riesgo crediticio mediante procedimientos de estadística descriptiva e inferencial, contribuyendo a la toma de decisiones bajo incertidumbre y sustentando las conclusiones preliminares mediante evidencia estadística.

2. Contenido del repositorio

Informe técnico de la Sumativa 1 en formato PDF.

Notebook de Python (Sumativa1.ipynb).

Archivo de dependencias (requirements.txt).

Reporte de calidad de datos.

Tablas de estadística descriptiva.

Matriz de correlaciones.

Histogramas y diagramas de caja.

Gráficos de dispersión.

Visualizaciones de resultados estadísticos.

3. Fuente de datos

El análisis utiliza el conjunto de datos Give Me Some Credit (cs-training.csv), disponible en el repositorio académico del docente:

https://github.com/jpmaidana/MCDI501-202683

El archivo original se encuentra en la carpeta datos/raw del repositorio docente.

4. Reproducibilidad del análisis

Descargar el archivo original cs-training.csv desde el repositorio académico del docente.

Guardar el archivo en la carpeta del proyecto, respetando la ruta definida en el notebook.

Crear un entorno Python 3.13.

Instalar las dependencias mediante el comando pip install -r requirements.txt.

Iniciar Jupyter Notebook mediante el comando jupyter notebook.

Abrir el archivo Sumativa1.ipynb.

Reiniciar el kernel y ejecutar todas las celdas.

Los archivos CSV de resultados y las visualizaciones PNG se regeneran durante la ejecución del notebook. La edad igual a cero se recodifica como valor faltante, sin realizar imputaciones. El conjunto de datos original se conserva intacto.

5. Metodología estadística

El análisis comprende los siguientes procedimientos:

Evaluación de la calidad y estructura de los datos.

Identificación y clasificación de variables.

Identificación de valores faltantes e inconsistencias.

Estadística descriptiva univariada y bivariada.

Medidas de tendencia central y dispersión.

Análisis de correlaciones de Spearman.

Estimación puntual de parámetros.

Construcción de intervalos de confianza al 95 % mediante la distribución t.

Pruebas de hipótesis mediante el método de Welch bilateral.

Interpretación estadística y práctica de los resultados.

6. Documentación y trazabilidad

La organización del repositorio facilita la revisión de los procedimientos estadísticos, la trazabilidad de los resultados y la continuidad metodológica del proyecto.

El notebook, las tablas estadísticas y las representaciones gráficas complementan el informe técnico y constituyen evidencia del desarrollo computacional del análisis.

7. Limitaciones del estudio

Los resultados se interpretan considerando las limitaciones asociadas a la representatividad de la muestra, la independencia de las observaciones, la presencia de valores faltantes, las distribuciones asimétricas y los posibles valores atípicos.

Las asociaciones estadísticas identificadas no implican causalidad ni deben utilizarse de manera aislada para determinar la aprobación o el rechazo de solicitudes crediticias.

8. Continuidad del proyecto

Los resultados de la Sumativa 1 constituyen la base metodológica para las siguientes etapas del proyecto, incorporando:

Validación de intervalos de confianza mediante Bootstrap.

Pruebas de permutación.

Evaluación de estabilidad de correlaciones.

Simulación Monte Carlo.

Análisis de sensibilidad y robustez estadística.

Estas técnicas permitirán fortalecer la confiabilidad de los resultados y su aplicación en la toma de decisiones bajo incertidumbre.

Proyecto académico desarrollado en el marco del Magíster en Ciencia de Datos e Inteligencia Artificial de la Universidad Andrés Bello — 2026.
