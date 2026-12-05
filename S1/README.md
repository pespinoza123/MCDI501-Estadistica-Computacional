# MCDI501 — Sumativa 1 corregida
Pamela Espinoza Díaz, grupo 9. Dataset 7: Default of Credit Card Clients.

## Ejecución
Desde la raíz del proyecto: `python -m pip install -r requirements.txt`, luego `jupyter notebook Sumativa1.ipynb`. Ejecutar todas las celdas. El notebook ya contiene resultados ejecutados.

- datos/original.xlsx: fuente original, Yeh (2009), https://doi.org/10.24432/C55S3H.
- datos/datos_procesados.csv: versión fija para las siguientes sumativas.
- datos/verdad_mcar.csv: valores originales ocultados; usar solo para evaluar imputación, nunca como predictor.
- resultados/: tablas CSV; figuras/: gráficos; informe/: Word y PDF de 8 páginas.

MCAR: 12% de LIMIT_BAL y BILL_AMT1, semilla 42, sin imputación. Reejecutar siempre desde el original reproduce la misma máscara; no aplicar nuevamente sobre el CSV procesado.

## Entrega
Actualizar el repositorio GitHub existente con estos archivos (retirar o archivar la versión Give Me Some Credit). Comprobar que el enlace sea accesible al docente. Enviar PDF y notebook por Canvas y correo según instrucciones del profesor. La autorización individual y la extensión no están confirmadas.
