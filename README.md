# Evidencias de la Sumativa 2
Abrir el [README del proyecto](../README.md) para ejecución e instalación.

| Criterio | Puntos | Evidencia en resultados y figuras |
| --- | ---: | --- |
| Bootstrap | 18 | 01_intervalos, 01_remuestras_bootstrap y figura 01. Tres IC clásicos de S1 y dos referencias nuevas comparables. |
| Permutación | 15 | 02_permutacion, 02_distribucion_nula y figura 02. Welch bilateral, corrección de conteo y resolución del p. |
| Correlaciones | 6 | 03_correlaciones, 03_remuestras_correlaciones y figura 03. Cinco pares, Spearman y estabilidad. |
| Monte Carlo | 24 | 04_resumen_mc, 04_convergencia, figuras 04–05 y datos_sinteticos. Convergencia, contraste analítico y estrés. |
| Robustez | 15 | Archivos 05_*, figura 06. Vallas, winsorización, recorte, influencia y escenarios de faltantes. |
| Handoff a S3 | 9 | 06_insumos_S3, 06_vif_facturas, 06_reproducibilidad e informe. |
| **Total** | **87** | |

- `LI` y `LS`: límites inferior y superior; `B`: remuestras; `P`: permutaciones; `M`: iteraciones por escenario; `MCSE`: error estándar Monte Carlo. `DEFAULT=1`: incumplió.
- Diferencias de límite siempre en el sentido «incumplió menos no incumplió». Montos en nuevos dólares taiwaneses (NT$).
- Los intervalos están al 95%. Para el diagnóstico de límites extremos, una cota de escenario no es un intervalo de confianza. Las significaciones no se interpretan como efectos causales.
- Los CSV usan punto decimal para reproducibilidad. Los archivos `.csv.gz` se leen directamente con pandas.
