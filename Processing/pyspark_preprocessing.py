"""
Script de preprocesamiento de datos con PySpark para SageMaker Processing.

Este script realiza las siguientes operaciones de procesamiento de datos:
1. Indexación de cadenas (StringIndexer) para variables categóricas
2. Codificación one-hot (OneHotEncoder) de las variables indexadas
3. Ensamblaje de vectores (VectorAssembler) para combinar características
4. División 80-20 del dataset en conjuntos de entrenamiento y validación
5. Exportación de los datos procesados a formato CSV en S3

El script está diseñado para ejecutarse como un trabajo de procesamiento de SageMaker
y procesa el dataset Adult Census Income para tareas de clasificación.
"""

from __future__ import print_function
from __future__ import unicode_literals

# Importaciones de librerías estándar de Python
import argparse  # Para parsear argumentos de línea de comandos
import csv
import os
import shutil
import sys
import time

# Importaciones de PySpark para procesamiento distribuido
import pyspark
from pyspark.sql import SparkSession  # Punto de entrada principal para funcionalidad de Spark
from pyspark.ml import Pipeline  # Para encadenar múltiples transformadores
from pyspark.ml.feature import (
    OneHotEncoder,      # Convierte variables categóricas en vectores binarios
    StringIndexer,      # Convierte strings en índices numéricos
    VectorAssembler,    # Combina múltiples columnas en un vector de características
    VectorIndexer,      # Indexa características categóricas en un vector
)
from pyspark.sql.functions import *
from pyspark.sql.types import (
    IntegerType,   # Tipo de dato entero
    StringType,    # Tipo de dato cadena
    StructField,   # Define un campo en el esquema
    StructType,    # Define la estructura del esquema
)

# Pandas para conversión final a CSV
import pandas as pd


def csv_line(data):
    """
    Convierte una tupla de datos en una línea CSV formateada.
    
    Args:
        data: Tupla donde data[0] es el primer elemento y data[1] es una lista de elementos
        
    Returns:
        str: Cadena formateada como línea CSV
    """
    r = ",".join(str(d) for d in data[1])
    return str(data[0]) + "," + r


def main():
    """
    Función principal que ejecuta el pipeline completo de preprocesamiento de datos.
    
    El flujo de trabajo incluye:
    1. Parseo de argumentos de entrada (buckets y prefijos de S3)
    2. Inicialización de la sesión de Spark
    3. Carga de datos desde S3
    4. Transformación de variables categóricas (indexación y codificación)
    5. Ensamblaje de características numéricas y categóricas
    6. División en conjuntos de entrenamiento y validación
    7. Exportación de resultados a S3
    """
    # Configuración del parser de argumentos de línea de comandos
    parser = argparse.ArgumentParser(description="entradas y salidas de la aplicación")
    parser.add_argument("--s3_input_bucket", type=str, help="bucket de entrada de s3")
    parser.add_argument("--s3_input_key_prefix", type=str, help="prefijo de clave de entrada de s3")
    parser.add_argument("--s3_output_bucket", type=str, help="bucket de salida de s3")
    parser.add_argument("--s3_output_key_prefix", type=str, help="prefijo de clave de salida de s3")
    args = parser.parse_args()

    # Crear o recuperar una sesión de Spark existente
    # SparkSession es el punto de entrada para trabajar con DataFrames y SQL
    spark = SparkSession.builder.appName("PySparkApp").getOrCreate()

    # Configurar el committer de salida de Hadoop para compatibilidad con S3
    # Esto asegura que los archivos se escriban correctamente en S3
    spark.sparkContext._jsc.hadoopConfiguration().set(
        "mapred.output.committer.class", "org.apache.hadoop.mapred.FileOutputCommitter"
    )

    # Definir el esquema del dataset Adult Census Income
    # El esquema especifica el nombre y tipo de cada columna
    # True indica que el campo puede contener valores nulos
    schema = StructType(
        [
            StructField("age", IntegerType(), True),                    # Edad de la persona
            StructField("workclass", StringType(), True),               # Clase de trabajo (Private, Self-emp, etc.)
            StructField("fnlwgt", IntegerType(), True),                 # Peso final (ponderación del censo)
            StructField("education", StringType(), True),               # Nivel educativo
            StructField("education_num", IntegerType(), True),          # Años de educación (numérico)
            StructField("marital_status", StringType(), True),          # Estado civil
            StructField("occupation", StringType(), True),              # Ocupación
            StructField("relationship", StringType(), True),            # Relación familiar
            StructField("race", StringType(), True),                    # Raza
            StructField("sex", StringType(), True),                     # Sexo
            StructField("capital_gain", IntegerType(), True),           # Ganancia de capital
            StructField("capital_loss", IntegerType(), True),           # Pérdida de capital
            StructField("hours_per_week", IntegerType(), True),         # Horas trabajadas por semana
            StructField("native_country", StringType(), True),          # País de origen
            StructField("income", StringType(), True)                   # Ingreso (>50K o <=50K)
        ]
    )

    # Cargar el dataset desde S3 en un DataFrame de Spark
    # Se construye la ruta completa de S3 y se lee el CSV aplicando el esquema definido
    adult_df = spark.read.csv(("s3://" + os.path.join(args.s3_input_bucket, args.s3_input_key_prefix, "spark_adult_data.csv")), 
                              header=False,   # El archivo no tiene fila de encabezado
                              schema=schema)  # Aplicar el esquema definido anteriormente

    # ========== PASO 1: INDEXACIÓN DE VARIABLES CATEGÓRICAS ==========
    # Definir las columnas que contienen valores categóricos (texto)
    # Estas columnas necesitan ser convertidas a valores numéricos para el modelo
    categorical_variables = ['workclass', 'education', 'marital_status', 'occupation', 
                            'relationship', 'race', 'sex', 'native_country']

    # Crear un StringIndexer para cada variable categórica
    # StringIndexer asigna un índice numérico único a cada valor categórico
    # Ejemplo: "Male" -> 0, "Female" -> 1
    # inputCol: columna original, outputCol: nueva columna con índices
    indexers = [StringIndexer(inputCol=column, outputCol=column+"-index") 
                for column in categorical_variables]

    # ========== PASO 2: CODIFICACIÓN ONE-HOT ==========
    # La codificación one-hot convierte índices en vectores binarios dispersos
    # Ejemplo: índice 2 con 5 categorías -> [0, 0, 1, 0, 0]
    # Esto evita que el modelo interprete los índices como valores ordinales
    encoder = OneHotEncoder(
        inputCols=[indexer.getOutputCol() for indexer in indexers],  # Columnas indexadas
        outputCols=["{0}-encoded".format(indexer.getOutputCol()) for indexer in indexers]  # Columnas codificadas
    )

    # ========== PASO 3: ENSAMBLAJE DE CARACTERÍSTICAS CATEGÓRICAS ==========
    # VectorAssembler combina múltiples columnas en un único vector de características
    # Esto es necesario porque los algoritmos de ML esperan un vector de entrada
    assembler = VectorAssembler(
        inputCols=encoder.getOutputCols(),  # Todas las columnas codificadas
        outputCol="cat_features"             # Nombre de la columna de salida con el vector
    )
    
    # ========== PASO 4: CREAR Y EJECUTAR EL PIPELINE ==========
    # Pipeline encadena múltiples transformadores en una secuencia
    # Se ejecutan en orden: indexers -> encoder -> assembler
    pipeline = Pipeline(stages=indexers + [encoder, assembler])

    # Ajustar el pipeline al DataFrame y transformar los datos
    # fit() aprende los parámetros (ej: mapeo de categorías a índices)
    # transform() aplica las transformaciones aprendidas
    adult_df = pipeline.fit(adult_df).transform(adult_df)
    
    # Seleccionar la columna de características categóricas (operación de visualización)
    adult_df.select('cat_features')
    
    # ========== PASO 5: COMBINAR CARACTERÍSTICAS NUMÉRICAS Y CATEGÓRICAS ==========
    # Definir las columnas numéricas que se usarán como características
    # Estas columnas ya están en formato numérico y no necesitan transformación
    num_cols = ['age', 'fnlwgt', 'education_num', 'capital_gain', 'capital_loss', 'hours_per_week']

    # Crear un nuevo VectorAssembler para combinar:
    # - cat_features: vector de características categóricas codificadas
    # - num_cols: columnas numéricas individuales
    # El operador * desempaqueta la lista de columnas numéricas
    assembler = VectorAssembler(
        inputCols=['cat_features', *num_cols],  # Combinar categóricas + numéricas
        outputCol='features'                     # Vector final de todas las características
    )

    # Aplicar la transformación para crear el DataFrame con todas las características combinadas
    transformed_adult_df = assembler.transform(adult_df)

    # ========== PASO 6: DIVISIÓN EN CONJUNTOS DE ENTRENAMIENTO Y VALIDACIÓN ==========
    # Dividir aleatoriamente el dataset en:
    # - 80% para entrenamiento (train_df)
    # - 20% para validación (validation_df)
    # Esta división es estándar en machine learning para evaluar el rendimiento del modelo
    (train_df, validation_df) = transformed_adult_df.randomSplit([0.8, 0.2])
    
    # ========== PASO 7: CONVERSIÓN A PANDAS Y EXTRACCIÓN DE CARACTERÍSTICAS ==========
    # Convertir los DataFrames de Spark a Pandas para facilitar la exportación a CSV
    # Seleccionar solo la columna 'features' que contiene el vector de características procesadas
    train_df_pd = train_df.toPandas()['features']
    validation_df_pd = validation_df.toPandas()['features']
    
    # ========== PASO 8: DEFINIR RUTAS DE SALIDA ==========
    # Definir las rutas locales donde se guardarán los archivos CSV
    # /opt/ml/processing/ es el directorio estándar de SageMaker Processing
    # Estos archivos se sincronizarán automáticamente con S3
    train_features_output_path = os.path.join("/opt/ml/processing/train", "train_features.csv")
    validation_features_output_path = os.path.join("/opt/ml/processing/validation", "validation_features.csv")
    
    # ========== PASO 9: EXPORTAR A CSV ==========
    # Guardar los DataFrames de Pandas como archivos CSV
    # header=False: no incluir nombres de columnas
    # index=False: no incluir el índice de fila
    train_df_pd.to_csv(train_features_output_path, header=False, index=False)
    validation_df_pd.to_csv(validation_features_output_path, header=False, index=False)

# Punto de entrada del script
# Este bloque se ejecuta solo cuando el script se ejecuta directamente
# (no cuando se importa como módulo)
if __name__ == "__main__":
    main()
