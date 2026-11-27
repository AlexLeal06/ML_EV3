# Predicción de precios de viviendas en Ames, Iowa

Proyecto de Machine Learning para el Caso B de MLY1101. Estima el precio de venta (`SalePrice`) de una vivienda usando sus atributos físicos y de transacción. La solución funciona como apoyo para una estimación inicial; no reemplaza una tasación profesional.

## Problema de negocio

Una empresa inmobiliaria necesita una referencia inicial y consistente para revisar el valor de viviendas comparables. Estimar el precio con datos históricos permite priorizar tasaciones y detectar propiedades que requieren revisión más detallada.

La pregunta que responde el proyecto es: **¿qué precio de venta histórico se puede estimar para una vivienda de Ames dadas sus características observables?**

## Objetivos y métricas de evaluación

1. Preparar el dataset y documentar calidad, faltantes y patrones relevantes.
2. Optimizar y comparar Ridge, árbol de decisión, Random Forest y Gradient Boosting en datos no vistos.
3. Identificar perfiles de viviendas con K-means, sin usar `SalePrice` para formar los grupos.
4. Guardar una solución reproducible para generar predicciones nuevas.

Las siguientes son **métricas técnicas del modelo**, no indicadores de impacto comercial medido. MAE, RMSE y R² se calculan para el Gradient Boosting seleccionado en el conjunto de test reservado. Silhouette corresponde al análisis K-means con `k=2`; no mide el error de predicción del precio.

| Métrica técnica | Qué mide | Resultado observado e interpretación | Criterio de éxito |
|---|---|---|---|
| **MAE (USD)** | Promedio de las diferencias absolutas entre precios reales y predichos. | **USD 15.471** en el test de Gradient Boosting. En ese conjunto, el error absoluto promedio fue de aproximadamente USD 15.471; no significa que cada predicción tenga ese error. | Definir con el negocio el error promedio máximo aceptable para el uso previsto. |
| **RMSE (USD)** | Raíz del promedio de los errores al cuadrado; da mayor peso a errores absolutos grandes. | **USD 27.065** en el test de Gradient Boosting. Es mayor que el MAE porque penaliza con más fuerza los errores grandes; no indica por sí solo que estos correspondan a viviendas de alto valor. | Acordar un máximo tolerable considerando el costo de los errores grandes. |
| **R²** | Compara la variabilidad de precios explicada por el modelo con la variabilidad observada. | **0,909** en el test: el modelo explica aproximadamente el 90,9% de la variabilidad observada en ese conjunto. No es el porcentaje de predicciones correctas. | Interpretarlo junto con MAE y RMSE; no usarlo como único criterio de aprobación. |
| **Silhouette** | Evalúa cohesión de cada grupo y separación respecto de otros; su rango es de -1 a 1. | **0,315** para K-means con `k=2`, lo que sugiere una separación moderada entre perfiles. Evalúa el clustering, no la precisión del precio predicho. | Interpretarlo junto con los perfiles y su utilidad para el negocio; no existe un umbral universal que garantice clusters útiles. |

Los criterios de éxito aún no se han acordado con una inmobiliaria ni validado en un proceso real. Por ello, los resultados se presentan como evaluación técnica del dataset, y cualquier meta comercial queda **por definir con el negocio**.

Como KPI de negocio propuesto para un futuro piloto, se plantea medir el **porcentaje de estimaciones dentro de un margen de error porcentual aceptable**: `100 × viviendas con error porcentual absoluto dentro del margen acordado / total de viviendas evaluadas`. El margen y la meta deben acordarse con el negocio antes de interpretar este indicador; no se reporta como resultado actual porque todavía no existe ese acuerdo ni una validación en operación.

Como referencia observada en el test reservado, y sin considerar este valor como accuracy, el modelo Gradient Boosting quedó dentro de:

| Margen relativo | Predicciones dentro del margen | Porcentaje |
|---|---:|---:|
| ±5% | 250 de 586 | 42,66% |
| ±10% | 423 de 586 | 72,18% |
| ±15% | 504 de 586 | 86,01% |
| ±20% | 544 de 586 | 92,83% |

El error porcentual absoluto mediano fue 5,84% y el promedio fue 8,22%. Estos porcentajes describen cuántas viviendas quedaron dentro de cada margen; no representan predicciones literalmente exactas y no deben llamarse accuracy.

## Fuente de datos

`data/raw/Ames_Iowa_Housing_Dataset.csv` contiene 2.930 ventas residenciales de Ames, Iowa, entre 2006 y 2010, con 82 columnas. Cada fila es una venta y las variables describen ubicación, superficie, calidad, antigüedad y condiciones de la vivienda.

## Flujo de datos y preparación

```text
data/raw/Ames_Iowa_Housing_Dataset.csv
                 │ validación de SalePrice y duplicados
                 ▼
data/interim/ames_validated.csv
                 │ exclusión de identificadores Order y PID
                 ▼
data/processed/ames_modeling.csv
                 │ split 80/20; selección por CV en train; transformaciones ajustadas dentro de cada fold
                 ▼
models/preprocessor.joblib + models/best_model.joblib
```

- **raw:** archivo original entregado; no se modifica.
- **interim:** registros con `SalePrice` válido y sin duplicados exactos. Se usa para EDA y clustering.
- **processed:** tabla de modelamiento sin `Order` ni `PID`. Mantiene nulos de manera intencional: imputar, escalar o codificar aquí antes de separar train y test provocaría fuga de datos.
- **models:** el preprocesador ajustado guarda la imputación, escalamiento y codificación; el estimador se guarda separado. `src/predict.py` carga ambos en el orden correcto.

Los nulos numéricos se imputan con mediana y las categorías faltantes se reemplazan por `Sin dato`. La ausencia puede significar que una propiedad no tiene esa característica o que el dato es desconocido; el modelo conserva esa señal, aunque no diferencia ambas causas.

## Análisis exploratorio (EDA)

La ejecución actual no detecta duplicados ni precios nulos. `SalePrice` tiene mediana de USD 160.000 y va de USD 12.789 a USD 755.000, con sesgo hacia valores altos. Las asociaciones numéricas más altas con el precio son `Overall Qual`, `Gr Liv Area`, `Garage Cars` y `Year Built`. Estas relaciones son descriptivas, no causales.

Los faltantes se concentran en atributos poco frecuentes, como `Pool QC`, `Misc Feature`, `Alley` y `Fence`. El notebook genera las tablas y figuras de EDA en `reports/`, organizadas por tipo de resultado.

## Metodología CRISP-DM

1. **Comprensión del negocio:** definir la estimación de precio como apoyo a tasación y priorización.
2. **Comprensión de los datos:** revisar estructura, calidad, faltantes, distribución de precios, correlaciones y barrios.
3. **Preparación:** crear las capas interim y processed; excluir IDs; mantener nulos para imputarlos dentro del entrenamiento.
4. **Modelamiento:** optimizar Ridge, árbol de decisión, Random Forest y Gradient Boosting mediante validación cruzada de cinco particiones sobre el 80% de entrenamiento; aplicar K-means a ocho variables físicas estandarizadas.
5. **Evaluación:** elegir el modelo por RMSE promedio de validación cruzada, evaluar ese modelo una sola vez en el 20% de test reservado y compararlo con una baseline; revisar predicción versus valor real, residuos y MAE por barrio; seleccionar k con codo y silhouette.
6. **Uso:** guardar el mejor tipo de modelo y el preprocesador ajustados con todos los datos etiquetados.

## Optimización de hiperparámetros y ensamble

La selección supervisada utiliza `GridSearchCV` con validación cruzada de cinco particiones dentro del 80% de entrenamiento. El test no participa en la búsqueda ni en la selección.

| Candidato | Espacio de hiperparámetros probado | Mejor configuración encontrada |
|---|---|---|
| Ridge | `alpha`: 0,1; 1; 10; 100 | `alpha=0,1` |
| Árbol de decisión | Profundidad 5, 10, 20; hojas mínimas 2, 5, 10 | Profundidad 10; hojas mínimas 10 |
| Random Forest | Profundidad 10 o sin límite; hojas mínimas 2 o 5; `max_features` 0,8 o 1,0 | Sin límite de profundidad; hojas mínimas 2; `max_features=0,8` |
| Gradient Boosting | 50 o 100 estimadores; learning rate 0,05 o 0,1; profundidad 2 o 3 | 100 estimadores; learning rate 0,1; profundidad 3 |

Random Forest y Gradient Boosting son técnicas de ensamble basadas en árboles. Random Forest combina estimadores en paralelo para reducir varianza; Gradient Boosting construye árboles secuencialmente y corrige errores residuales. Gradient Boosting obtuvo el menor RMSE promedio de validación cruzada, USD 25.184, y fue seleccionado como solución final.

## Resultados

Comparación de modelos por validación cruzada de cinco particiones dentro del conjunto de entrenamiento (80%). Solo el modelo seleccionado y la baseline se evalúan en test (20% reservado), con semilla 42:

| Modelo | RMSE CV promedio (USD) | Desv. estándar RMSE CV (USD) | MAE test (USD) | RMSE test (USD) | R² test |
|---|---:|---:|---:|---:|---:|
| Gradient Boosting (seleccionado) | 25.184 | 7.084 | 15.471 | 27.065 | 0,909 |
| Random Forest | 26.373 | 5.500 | — | — | — |
| Ridge | 28.796 | 9.327 | — | — | — |
| Árbol de decisión | 34.261 | 3.945 | — | — | — |
| Baseline mediana | — | — | 63.838 | 94.323 | -0,110 |

La validación cruzada selecciona el modelo con menor RMSE promedio sin consultar el conjunto de test. Las métricas de test se reportan únicamente para el modelo seleccionado y la baseline: Ridge, árbol y Random Forest se comparan por su desempeño de CV optimizado, mientras que su desempeño en test no se evalúa para conservar el test como una única evaluación final. Si el RMSE es mayor que el MAE, la métrica indica que existen errores grandes en la muestra evaluada; no permite concluir por sí sola dónde ni por qué aparecen esos errores.

Para K-means, `k=2` alcanza el silhouette más alto (0,315), una separación moderada. Un segmento reúne viviendas más nuevas, de mayor calidad y precio mediano; el otro agrupa viviendas más antiguas, más pequeñas y de menor precio mediano. Son perfiles exploratorios, no reglas para fijar un precio individual.

La mejora frente a la baseline se calcula con:

```text
Mejora RMSE = (1 - RMSE_gradient_boosting / RMSE_baseline) × 100
            = (1 - 27.065 / 94.323) × 100
            ≈ 71,3%
```

Esta comparación corresponde al conjunto de test reservado. R² tampoco representa el porcentaje de viviendas estimadas correctamente: indica qué proporción de la variabilidad observada del precio queda explicada por el modelo en ese conjunto.

## Selección analítica óptima y conclusión

La solución final es el ensamble Gradient Boosting optimizado porque obtuvo el menor RMSE promedio de validación cruzada entre los candidatos probados. En el test reservado alcanzó MAE USD 15.471, RMSE USD 27.065 y R² 0,909. Frente a la baseline de mediana, el RMSE test pasó de USD 94.323 a USD 27.065, una reducción aproximada del 71,3%.

Esta mejora es la evidencia de generalización disponible en el test. No se seleccionó por el test: la decisión se realizó con la validación cruzada dentro del 80% de entrenamiento. El modelo final se ajusta nuevamente con todos los datos etiquetados para crear el artefacto de predicción, y no se usa ese reentrenamiento para modificar las métricas del test.

Desde el punto de vista de negocio, la solución puede apoyar la priorización de tasaciones, pero requiere validación temporal y geográfica antes de cualquier automatización. Las diferencias de error por barrio deben investigarse y el sistema debe mantenerse bajo revisión humana.

## Conclusiones y recomendaciones

### Conclusiones técnicas

1. El problema corresponde a una tarea de regresión supervisada porque `SalePrice` es una variable numérica continua.
2. La preparación evita fuga de datos: identificadores se excluyen, faltantes se mantienen hasta el pipeline y las transformaciones se ajustan dentro de las particiones de entrenamiento.
3. La optimización con `GridSearchCV` y validación cruzada de cinco particiones comparó Ridge, árbol de decisión, Random Forest y Gradient Boosting con sus hiperparámetros.
4. Gradient Boosting obtuvo el menor RMSE promedio de validación cruzada (USD 25.184) y fue seleccionado sin consultar el test.
5. En el test reservado, Gradient Boosting obtuvo MAE USD 15.471, RMSE USD 27.065 y R² 0,909. El resultado supera ampliamente la baseline de mediana, cuyo RMSE fue USD 94.323.
6. K-means con `k=2` identifica dos perfiles exploratorios con un silhouette moderado de 0,315. Los clusters describen patrones comerciales, pero no predicen ni fijan precios.

### Recomendaciones al negocio

- Utilizar las estimaciones como apoyo inicial para priorizar tasaciones comparables, no como precio automático.
- Revisar manualmente viviendas con residuos altos o fuera del rango esperado por el proceso de tasación.
- Definir con el área inmobiliaria un margen de error aceptable y medir el porcentaje de estimaciones dentro de ese margen en un piloto.
- Validar el modelo con ventas posteriores a 2010 y con datos geográficamente representativos antes de un uso operativo.
- Monitorear MAE, RMSE y residuo promedio por barrio o por otros grupos relevantes.
- Mantener trazabilidad de cambios, versiones del modelo y revisión humana antes de incorporar nuevas predicciones al proceso.

### Limitaciones

- El conjunto corresponde a Ames, Iowa, entre 2006 y 2010; no representa necesariamente otros mercados ni precios actuales.
- El análisis por barrio es descriptivo y no demuestra discriminación causal o estadísticamente significativa.
- El test fue una partición fija con semilla 42. Una validación temporal posterior permitiría evaluar mejor la capacidad de generalización.
- El modelo puede reproducir desigualdades históricas presentes en los datos de ubicación o atributos de las viviendas.
- El proyecto no midió aun el costo operativo de los errores ni acordó un umbral comercial con una empresa real.

## Reportes generados

La carpeta `reports/` separa cada tipo de evidencia para evitar una carpeta plana con archivos mezclados:

```text
reports/
├── figures/   gráficos de EDA, modelos, residuos, clustering y sesgos
├── metrics/   métricas del modelo y resumen de ejecución
└── tables/    calidad de datos, asociaciones y perfiles de clusters
```

El notebook genera estos archivos. Las evidencias centrales son `metrics/model_metrics.csv`, `figures/02_model_comparison.png`, `figures/03_test_predictions_residuals.png`, `figures/04_kmeans_selection.png`, `tables/05_cluster_profiles.csv`, `tables/06_bias_by_neighborhood.csv`, `tables/07_prediction_tolerance.csv` y `figures/06_bias_by_neighborhood.png`.

## Estructura del repositorio

```text
config/       Parámetros y rutas del proyecto
data/raw/     Dataset original
data/interim/ Dataset validado para EDA y clustering
data/processed/ Dataset sin IDs, listo para separar train/test
notebooks/    Notebook reproducible de principio a fin
src/          Funciones de preparación, entrenamiento y predicción
models/       Preprocesador y estimador serializados
reports/      Evidencia organizada de la ejecución
README.md     Informe técnico reproducible
```

## Reproducibilidad

Desde la raíz del proyecto:

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m notebook
```

En Jupyter, abre `notebooks/procesamiento.ipynb` y ejecuta todas las celdas de arriba hacia abajo. El notebook crea `interim`, `processed`, los reportes y los artefactos de `models/` sin requerir ajustes de rutas.

También puedes entrenar desde consola:

```bash
python src/train.py
```

Para generar predicciones, entrega un `DataFrame` con las columnas de la vivienda a `make_prediction` desde `src/predict.py`. La función carga el preprocesador y el estimador guardados.

## Límites, ética y uso responsable

Los datos son históricos y de una sola ciudad. Características como el barrio pueden reflejar desigualdades socioeconómicas. El notebook presenta MAE por barrio como diagnóstico exploratorio para grupos con al menos 20 casos de test; una diferencia no prueba por sí sola discriminación. No se debe usar este modelo para conceder crédito, determinar acceso a vivienda ni fijar precios automáticamente sin validación temporal, geográfica, de sesgo y revisión humana.

### Evaluación de sesgos

Como dimensión geográfica susceptible de reflejar desigualdades históricas se utiliza `Neighborhood`. El notebook calcula para cada barrio con al menos 20 observaciones en test el MAE, RMSE, R² y residuo promedio del modelo. También genera `reports/tables/06_bias_by_neighborhood.csv` y `reports/figures/06_bias_by_neighborhood.png`.

El residuo promedio ayuda a verificar si, en conjunto, el modelo tiende a subestimar o sobreestimar los precios dentro de cada barrio. Una diferencia de MAE o residuo identifica dónde revisar datos y desempeño; no demuestra por sí sola sesgo discriminatorio, porque puede estar influida por tamaño muestral, distribución de viviendas o variables no observadas. Las conclusiones deben complementarse con datos actuales, muestras adicionales y revisión humana.

En la ejecución actual, `NridgHt` presenta el MAE observado más alto (USD 33.027) y un residuo promedio positivo de aproximadamente USD 13.181, lo que indica subestimación en esa partición. `Gilbert` presenta el MAE observado más bajo (USD 11.240). El resto de barrios y sus medidas se encuentran en `reports/tables/06_bias_by_neighborhood.csv`. Estas cifras describen el desempeño de una partición histórica concreta y no prueban sesgo por sí mismas.

El análisis permite identificar dónde se concentra la diferencia de errores y dónde conviene revisar datos o validación. No permite afirmar discriminación ni atribuir causalmente la diferencia a características socioeconómicas; para ello se necesitarían más datos, validación temporal y pruebas estadísticas o auditorías externas.