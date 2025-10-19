

# Yellow Taxi Trips
## Predictor de demanda de taxis amarillos en la ciudad de New York  

#### Trabajo enmarcado en la Carrera de Especialización en inteligencia Artificial FIUBA.
#### Asignatura: Aprendizaje de Máquina.
#### Profesor: *Antonio Zarauz Moreno*
#### Alumnos: *Jorge Adrián Álvarez, Alejandro López Bayona, Daniel Eduardo Peñaranda Peralta*  

## *Resumen* 
A partir de los registros diarios de viajes en taxis amarillos recopilados por la Comisión de Taxis y Limusinas de la Ciudad de Nueva York (TLC, por sus siglas en inglés) y de información meteorológica proveniente de la Red Global de Climatología Histórica (GHCN), se construyó y procesó un conjunto de datos integrado.

Sobre este dataset se entrenó un modelo de clasificación basado en XGBoost, con el objetivo de predecir la demanda de taxis amarillos, estratificada por franja horaria y por las zonas geográficas definidas por la TLC.

El desarrollo incluyó un proceso de búsqueda secuencial de hiperparámetros, que luego sirvió como punto de partida para una búsqueda bayesiana más exhaustiva. Finalmente, se presentan los principales resultados obtenidos y las conclusiones derivadas del estudio.

## *Objetivo* 

Entrenar un modelo predictivo capaz de estimar la demanda estacional de viajes en taxis amarillos en la ciudad de Nueva York.
Modelar la demanda en función de:
- Franja horaria del día,
- Condiciones climáticas, y
- Zona de operación del taxi, según las divisiones oficiales establecidas por la TLC.

## *Desallollo*

### El clima

***Todo el procesamiento y la preparación de estos datos se realizó mediante los procedimientos implementados en el cuaderno de trabajo Jupyter [clima.ipynb](clima/clima.ipynb)***

En principio el clima influye directamente en los patrones de movilidad urbana, por lo que resulta de interés incorporarlo en el modelo propuesto para mejorar la precisión predictiva, considerando las variaciones meteorológicas que afectan el comportamiento de los pasajeros.

Los datos climáticos utilizados provienen de la [*Red Global de Climatología Histórica (GHCN, por sus siglas en inglés*)](https://www1.ncdc.noaa.gov/pub/data/ghcn/daily/), una iniciativa de los *Centros Nacionales de Información Ambiental (NCEI)* de la *NOAA* (*National Oceanic and Atmospheric Administration*, Administración Nacional Oceánica y Atmosférica de los Estados Unidos).

#### **Transformación de los datos de clima**

A partir de la base GHCN se obtuvieron los promedios diarios de **temperatura**, **precipitaciones** y **nevadas** registrados por las estaciones meteorológicas durante los años **2022, 2023 y 2024**.
Estos datos pueden consultarse en el archivo [**2022-2024.csv**](clima/2022-2024.csv), mientras que una descripción detallada del contenido de la base se encuentra en el documento [**GHCND_documentation.pdf**](pdf/GHCND_documentation.pdf).

Para el presente trabajo se seleccionaron las siguientes **variables de interés**:

| Variable (GHCN) | Tipo de dato      | Descripción                                      |
| --------------- | ----------------- | ------------------------------------------------ |
| `LATITUDE`      | Numérica continua | Latitud geográfica de la estación meteorológica  |
| `LONGITUDE`     | Numérica continua | Longitud geográfica de la estación meteorológica |
| `DATE`          | Fecha             | Fecha del registro                               |
| `PRCP`          | Numérica continua | Precipitación (mm)                               |
| `SNOW`          | Numérica continua | Nieve caída (mm)                                 |
| `TOBS`          | Numérica discreta | Temperatura observada (°C)                 |


Con esta información se realizó una interpolación espacial sobre el área de la Ciudad de Nueva York, obteniendo los valores de **temperatura**, **precipitación** y **nieve** a partir de los registros de las estaciones meteorológicas más próximas.
En la coordenada geográfica del centroide de cada zona taxi<sup>1</sup> se asignó el valor un valor promedio, calculado a partir de todos los valores interpolados contenidos espacialmente dentro de dicha zona.

El resultado de este proceso fue la construcción del dataset [**ny-weather.csv**](clima/ny-weather.csv), que contiene las siguientes variables finales:

| Variable     | Tipo de dato                   | Descripción                                                      |
| ------------ | ------------------------------ | ---------------------------------------------------------------- |
| `LocationID` | Numérica discreta (categórica) | Identificador de zona taxi                                       |
| `date`       | Fecha                          | Día del registro                                                 |
| `mean_temp`  | Numérica continua              | Temperatura promedio interpolada en el polígonos de la zona taxi |
| `mean_prcp`  | Numérica continua              | Precipitación promedio (mm) interpolada en polígono          |
| `mean_snow`  | Numérica continua              | Nieve caída promedio (mm) interpolada en polígono            |

<sup>1</sup> Los **centroides** de las zonas taxi fueron extraídos a partir de los **polígonos geoespaciales** definidos en [**taxi_zones.shp**](../taxi_zones/taxi_zones.shp).

Este último dateset tiene como fin enriquecer el dataset de viajes de taxis amarillos cuyo análisis se describe a continuación.

### Dataset viajes de taxis amarillos

*** Para este caso todo el procesamiento y la preparación de estos datos se realizó mediante los procedimientos implementados en el cuaderno de trabajo Jupyter [taxi_trips_data.ipynb](taxi_trips/taxi_trips_data.ipynb)***


#### *Datos de viajes en taxis amarillos:*
Los datos utilizados provienen de la base pública de registros de viajes de taxis amarillos de la [Taxi and Limousine Commission (TLC)](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) de la Ciudad de Nueva York.
Los registros se encuentran organizados por año y, dentro de cada año, subdivididos por mes.\
Cada archivo contiene la información detallada de los viajes realizados, incluyendo datos de origen, destino, horarios y características del servicio.\
A continuación se presenta un resumen de las principales variables incluidas en cada registro:

**Yellow Taxi Trips Records**                                                              
| Variable                | Tipo de dato      | Detalle                                  |
| ----------------------- | ----------------- | ---------------------------------------- |
| `VendorID`              | Categórica        | 4 categorías (1, 2, 6, 7)                |
| `tpep_pickup_datetime`  | Fecha y hora      | Timestamp de inicio de viaje             |
| `tpep_dropoff_datetime` | Fecha y hora      | Timestamp de fin de viaje                |
| `passenger_count`       | Numérica entera   | Número de pasajeros                      |
| `trip_distance`         | Numérica continua | Distancia del viaje (millas)             |
| `RatecodeID`            | Categórica        | 7 categorías (1–6, 99)                   |
| `store_and_fwd_flag`    | Categórica        | 2 categorías: Y/N                        |
| `PULocationID`          | Categórica        | ID de zona TLC de origen                 |
| `DOLocationID`          | Categórica        | ID de zona TLC de destino                |
| `payment_type`          | Categórica        | 7 categorías (0–6)                       |
| `fare_amount`           | Numérica continua | Monto de la tarifa base                  |
| `extra`                 | Numérica continua | Cargos adicionales                       |
| `mta_tax`               | Numérica continua | Impuesto automático                      |
| `tip_amount`            | Numérica continua | Propina (solo CC)                        |
| `tolls_amount`          | Numérica continua | Total de peajes                          |
| `improvement_surcharge` | Numérica continua | Recargo fijo desde 2015                  |
| `total_amount`          | Numérica continua | Total cobrado (sin propinas en efectivo) |
| `congestion_surcharge`  | Numérica continua | Recargo por congestión (NYS)             |
| `airport_fee`           | Numérica continua | Tarifa adicional en aeropuertos          |


Una descripción detallada de las características de estos registros puede consultarse en el documento [data_dictionary_trip_records_yellow](pdf\data_dictionary_trip_records_yellow.pdf)\

Cada viaje registra dos **zonas taxi**:
- `PULocationID`: identificador de la zona donde el pasajero inicia el viaje (pickup),
- `DOLocationID`: identificador de la zona donde el pasajero finaliza el viaje (dropoff).

Para este trabajo, solo se utilizó la zona de inicio (`PULocationID`), ya que es la variable relevante para estimar la demanda.
La ubicación geográfica y descripción de cada zona taxi fueron provistas por la TLC y se encuentran disponibles en el archivo [taxi_zone_lookup](taxi_zones\taxi_zone_lookup.csv) 

#### *Transformación de datos de viajes en taxis amarillos* ####

Con el objetivo de incorporar información de estacionalidad y patrones temporales, se construyeron datasets correspondientes a los años 2022, 2023 y 2024.

Los datos mensuales originales fueron unificados por año, conformando un dataset anual de viajes.
Dada la magnitud de estos conjuntos (aproximadamente 40 millones de registros por año), se extrajo una muestra aleatoria del 30 % de los viajes de cada año.

A partir de esta muestra se conformó el dataset base del proyecto, denominado [yellow_tripdata_sample_22_24](https://drive.google.com/file/d/1ltoeczWhgB07I8OP0gY6qF2-Q7b_7bX3/view?usp=drive_link) compuesto por 39 712 014 registros de viajes.

Sobre este dataset se seleccionaron las **variables de interés** para el modelo:

- `PULocationID`: identificador de la zona donde se inicia el viaje.

- `tpep_pickup_datetime`: fecha y hora en que comenzó el viaje.

Es importante destacar que el resto de las variables disponibles en los registros originales —como aquellas relacionadas con la tarifa, el método de pago o la información del registrador— no fueron consideradas, ya que no están disponibles a priori en el momento de realizar la predicción y, por lo tanto, no aportan información útil para un modelo predictivo de demanda.

Posteriormente, sobre este conjunto reducido de variables se incorporaron las siguientes variables complementarias:


| Variable agregada              | Tipo de dato                    | Detalle                                  |
| ------------------------------ | ------------------------------- | ---------------------------------------- |
| `year`                         | Numérica discreta | Extraído de `tpep_pickup_datetime`                     |
| `month`                        | Numérica discreta | Extraído de `tpep_pickup_datetime`                     |
| `day`                          | Numérica discreta | Extraído de `tpep_pickup_datetime`                     |
| `weekday`                      | Numérica discreta | Calculado de `tpep_pickup_datetime`                    |
| `yearday`                      | Numérica discreta | Calculado de `tpep_pickup_datetime`                    |
| `hour_in_minute`                         | Numérica discreta | Extraído del `tpep_pickup_datetime`                    |

En esta etapa se generaron bandas horarias acordes a los patrones habituales de uso del transporte urbano, y los registros de viajes fueron agrupados por zona taxi, día y banda horaria.

**Bandas horarias**

- 2–6 hs → "Late Night" (poca actividad, viajes nocturnos, after-hours)
- 6–10 hs → "Morning Peak" (hora pico laboral de la mañana)
- 10–14 hs → "Midday" (actividad media, almuerzo, turismo, compras)
- 14–18 hs → "Afternoon" (actividad moderada, previa a la hora pico tarde)
- 18–22 hs → "Evening Peak" (salida de oficinas + ocio temprano, mucho tráfico)
- 22–2 hs → "Night" (vida nocturna, ocio, viajes a casa, aeropuertos)

Adicionalmente, se imputaron aquellas combinaciones de zonas y franjas horarias sin viajes registrados, asignándoles un valor de 0 viajes.
Esta imputación fue necesaria, ya que el dataset original —por su propia naturaleza, al registrar únicamente viajes realizados— no contiene información sobre las ausencias de demanda.

Como etapa final del procesamiento, se realizó la integración del dataset climático ny-weather.csv con el dataset de viajes previamente procesado.
A continuación, se discretizaron las variables continuas mediante intervalos representativos: por ejemplo, se clasificaron las temperaturas en categorías como muy frío, frío, templado y caluroso, y se aplicó un criterio análogo para las variables de precipitación y nieve.

Finalmente, se incorporaron las coordenadas geográficas (`lat`, `lon`) correspondientes al centroide de cada zona taxi.

El resultado de este proceso es el dataset [trips_weather_encoded.parquet](trips_weather_encoded.parquet), utilizado como insumo para el entrenamiento del **clasificador XGBoost**.

### *El modelo*

Los descripto en el desarrollo, resultados y conclusiones sobre el entrenamiento del modelo se basa en lo implementado en el cuaderno de trabajo Jupyter [model_train.ipynb](model_train.ipynb), donde pueden encontrase comentarios adicionales. 

Se empleó un **clasificador XGBoost**, seleccionado por su "robustez frente a datos heterogéneos y su capacidad de manejar relaciones no lineales entre variables". Conjuntamente la elección del este tipo de modelo fue impulsada por la intensión de los autores de evaluar y conocer con más detalle el funcionamiento y desempeño del mismo.
Inicialmente, se entrenó un *modelo base* con los hiperparámetros por *defecto*, con el objetivo de establecer una línea base sobre la cual comparar iteraciones posteriores.

Posteriormente, se implementó una *búsqueda secuencial de hiperparámetros*, donde cada parámetro se ajustó de manera independiente a partir de subconjuntos de datos. Este procedimiento permitió identificar valores de referencia razonables, los cuales se utilizaron como punto de partida para una optimización posterior.

Con los resultados obtenidos, se llevó a cabo una *optimización bayesiana* en un espacio de búsqueda acotado alrededor de los hiperparámetros iniciales.
La métrica empleada fue el *log loss*, elegida por su capacidad para evaluar no solo la clasificación correcta de las observaciones, sino también la *calibración de las probabilidades* asignadas a cada clase.
Esta métrica penaliza con mayor severidad las predicciones erróneas en las que el modelo asigna una alta probabilidad a una clase incorrecta, lo que favorece modelos mejor calibrados y más conservadores.
Adicionalmente, pueden incorporarse  *pesos de clase inversamente proporcionales a su frecuencia*, con el fin de mitigar el desbalance existente entre los distintos niveles de demanda.

Una vez obtenidos los mejores hiperparámetros bayesianos, se realizaron **ajustes manuales finales**, de manera subjetiva, buscando configuraciones menos propensas al sobreajuste.

Con el modelo ajustado se exploraron mejoras mediante la inclusión de *lag features*, particularmente la demanda registrada en la franja horaria anterior.
Si bien esta variable mostró una importancia elevada, se observó que podía inducir un comportamiento indeseado: el modelo tendía a aprender que las zonas con alta demanda continuarían presentándola, sin captar adecuadamente variaciones como las de condiciones climáticas, anteriormente incorporadas.

El entrenamiento se realizó inicialmente con los datos del año *2022*, y posteriormente se implementó un esquema de *reentrenamiento secuencial* sobre los años *2023* y *2024*.
En este esquema, el modelo se entrenó con los datos de un mes determinado y se evaluó con el mes siguiente, avanzando de forma incremental.
Este enfoque buscó capturar *comportamientos estacionales* sin incurrir en sobreajuste.

## *Resultados*

El seguimiento temporal del *log loss* mostró valores comprendidos entre *0.42 y 0.54*, considerados adecuados para el tipo de problema abordado, según criterio de los autores.
Estos valores indican que el modelo se mantuvo *estable*, sin evidencias significativas de sobreajuste (overfitting) ni de subajuste (underfitting).

En cuanto a la *importancia de las variables** se observó que las características con mayor contribución al modelo fueron:

- la **zona taxi** (`Lat` y `Log`),
- la **franja horaria del día**, 
- el **día de la semana** y
- el **mes**.

Las variables climáticas (`mean_temp`, `mean_prcp`, `mean_snow`) mostraron una *importancia menor a la esperada*, lo cual podría indicar que su influencia en la demanda es despreciable.

El modelo final seleccionado fue la versión *“Manual”*, derivada del ajuste posterior al proceso bayesiano.
Si bien no presentó las métricas más altas en términos absolutos, mostró un *comportamiento más estable y menos propenso al sobreajuste*, especialmente en las clases minoritarias.


## *Conclusiones*

El modelo desarrollado logró capturar  *patrones espacio-temporales* de la demanda de taxis amarillos en la ciudad de Nueva York, mostrando un desempeño aceptable.
El uso del *log loss* como métrica de evaluación resultó adecuado.

Priorizar hiperparámetros que muestren capacidad de generalización resaltó la importancia de tomar decisiones en el contexto del problema en lugar de optimizar para el mejor desempeño numérico.

Si bien las *variables climáticas* no tuvieron el impacto esperado, el análisis sugiere que la demanda está fuertemente determinada por factores *temporales y espaciales recurrentes*, como la hora del día y la zona de operación.

Esto abre la posibilidad de futuras mejoras, incorporando variables externas más específicas (eventos, transporte público, festividades).

En términos generales, el modelo **XGBoost ajustado manualmente** mostró un *comportamiento más estable y menos propenso al sobreajuste*.