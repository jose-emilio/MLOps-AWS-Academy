"""
================================================================================
SCRIPT DE PROCESAMIENTO DE DATOS DESDE FEATURE STORE
================================================================================
Este script lee datos desde Amazon SageMaker Feature Store, los procesa y
los divide en conjuntos de entrenamiento, validación y prueba.

Flujo del script:
1. Instalar dependencias necesarias
2. Conectar con Feature Store
3. Consultar datos usando Athena
4. Limpiar y preparar datos
5. Generar muestras especiales (baseline, batch)
6. Dividir datos en train/validation/test (70%/15%/15%)
7. Guardar datasets procesados

Outputs generados:
- train.csv: Datos de entrenamiento (70%)
- validation.csv: Datos de validación (15%)
- test.csv: Datos de prueba (15%)
- baseline.csv: Muestra pequeña para análisis de Clarify
- batch.csv: Muestra para inferencia batch

Ubicaciones de salida:
- /opt/ml/processing/train/
- /opt/ml/processing/validation/
- /opt/ml/processing/test/
- /opt/ml/processing/baseline/
- /opt/ml/processing/batch/
================================================================================
"""

# ============================================================================
# INSTALACIÓN DE DEPENDENCIAS
# ============================================================================
# Instalar el SDK de SageMaker en el contenedor de procesamiento

import subprocess  # Para ejecutar comandos del sistema
import sys         # Para acceder al intérprete de Python

# Instalar sagemaker usando pip
subprocess.check_call([sys.executable, "-m", "pip", "install", "sagemaker"])


# ============================================================================
# IMPORTACIÓN DE LIBRERÍAS
# ============================================================================
import os          # Para operaciones del sistema de archivos
import tempfile    # Para crear archivos temporales (no usado actualmente)
import numpy as np # Para operaciones numéricas y manipulación de arrays
import pandas as pd # Para manipulación de datos tabulares
import datetime as dt # Para manejo de fechas (no usado actualmente)
import boto3       # SDK de AWS para interactuar con servicios
import argparse    # Para parsear argumentos de línea de comandos
import sagemaker   # SDK de SageMaker
import re          # Para expresiones regulares (no usado actualmente)
from sagemaker import get_execution_role  # Para obtener rol IAM (no usado actualmente)
from sagemaker.session import Session  # Para crear sesión de SageMaker
from sagemaker.feature_store.feature_group import FeatureGroup  # Para acceder a Feature Store
from time import gmtime, strftime  # Para formateo de tiempo (no usado actualmente)
import math        # Para funciones matemáticas (no usado actualmente)
import json        # Para parsear JSON (no usado actualmente)
import zipfile     # Para comprimir archivos (no usado actualmente)


if __name__ == "__main__":

    # ========================================================================
    # PASO 1: PARSEAR ARGUMENTOS DE LÍNEA DE COMANDOS
    # ========================================================================
    # El script recibe parámetros desde el paso del pipeline
    
    parser = argparse.ArgumentParser()
    
    # Nombre del Feature Group de donde leer los datos
    parser.add_argument("--featuregroupname", type=str, required=True)
    
    # Bucket S3 por defecto para almacenar resultados
    parser.add_argument("--default-bucket", type=str, required=True)
    
    # Región de AWS donde están los recursos
    parser.add_argument("--region", type=str, required=True)
    
    # Parsear argumentos
    args = parser.parse_args()
    bucket = args.default_bucket
    region = args.region
    
    # Directorio base de procesamiento en el contenedor
    base_dir = "/opt/ml/processing"
    
    
    # ========================================================================
    # PASO 2: CONFIGURAR SESIONES Y CLIENTES DE AWS
    # ========================================================================
    # Crear sesiones para interactuar con Feature Store
    
    # Sesión de boto3 en la región especificada
    boto_session = boto3.Session(region_name=region)

    # Cliente de SageMaker para operaciones de control
    sagemaker_client = boto_session.client(
        service_name='sagemaker', 
        region_name=region
    )
    
    # Cliente de Feature Store Runtime para operaciones de datos
    featurestore_runtime = boto_session.client(
        service_name='sagemaker-featurestore-runtime', 
        region_name=region
    )

    # Sesión integrada de Feature Store
    feature_store_session = Session(
        boto_session=boto_session,
        sagemaker_client=sagemaker_client,
        sagemaker_featurestore_runtime_client=featurestore_runtime
    )

    
    # ========================================================================
    # PASO 3: CONECTAR CON FEATURE GROUP Y CONSULTAR DATOS
    # ========================================================================
    # Usar Athena para consultar datos del Feature Store
    
    # Obtener referencia al Feature Group
    feature_group_name = args.featuregroupname
    feature_group = FeatureGroup(
        name=feature_group_name, 
        sagemaker_session=feature_store_session
    )
    
    # Crear objeto de consulta de Athena
    # Feature Store automáticamente crea una tabla de Athena para consultas SQL
    fs_query = feature_group.athena_query()
    
    # Obtener el nombre de la tabla de Athena
    fs_table = fs_query.table_name
    
    # Construir consulta SQL para obtener todos los datos
    query_string = 'SELECT * FROM "' + fs_table + '"'
    
    # Ejecutar la consulta
    # output_location: Ubicación S3 donde Athena guardará resultados temporales
    fs_query.run(
        query_string=query_string, 
        output_location='s3://' + bucket + '/fs_query_results/'
    )
    
    # Esperar a que la consulta termine
    fs_query.wait()
    
    # Obtener resultados como DataFrame de pandas
    model_data = fs_query.as_dataframe()

    
    # ========================================================================
    # PASO 4: LIMPIAR DATOS
    # ========================================================================
    # Eliminar columnas de metadatos de Feature Store que no son características
    
    # Columnas a eliminar:
    # - fs_id: Identificador único del registro
    # - fs_time: Timestamp del evento
    # - write_time: Timestamp de escritura en Feature Store
    # - api_invocation_time: Timestamp de invocación de API
    # - is_deleted: Flag de eliminación lógica
    df = model_data.drop(
        ['fs_id', 'fs_time', 'write_time', 'api_invocation_time', 'is_deleted'], 
        axis=1
    )
    
    
    # ========================================================================
    # PASO 5: GENERAR MUESTRA BASELINE PARA CLARIFY
    # ========================================================================
    # Crear una muestra pequeña sin la variable objetivo para análisis SHAP
    
    # Hacer una copia del DataFrame
    base_data = df.copy()
    
    # Eliminar la columna objetivo (retained)
    # Esta muestra solo contiene características, no etiquetas
    base_data.pop("retained")
    
    # Tomar una muestra aleatoria del 0.02% de los datos
    # frac=0.0002 significa 0.02% del total
    # Esta muestra se usa como baseline para calcular valores SHAP en Clarify
    baseline_sample = base_data.sample(frac=0.0002)
    
    # Guardar sin encabezados ni índice
    baseline_sample.to_csv(
        f"{base_dir}/baseline/baseline.csv", 
        header=False, 
        index=False
    )
    
    
    # ========================================================================
    # PASO 6: GENERAR MUESTRA PARA INFERENCIA BATCH
    # ========================================================================
    # Crear una muestra más grande para probar la inferencia batch
    
    # Tomar una muestra aleatoria del 20% de los datos
    # Esta muestra se usará en el paso de transformación batch del pipeline
    batch_sample = base_data.sample(frac=0.2)
    
    # Guardar sin encabezados ni índice
    batch_sample.to_csv(
        f"{base_dir}/batch/batch.csv", 
        header=False, 
        index=False
    )
    
    
    # ========================================================================
    # PASO 7: PREPARAR DATOS PARA ENTRENAMIENTO
    # ========================================================================
    # Reorganizar datos con la variable objetivo en la primera columna
    
    # Extraer la columna objetivo (retained)
    y = df.pop("retained")
   
    # Las características restantes
    X_pre = df
    
    # Convertir la variable objetivo a array de NumPy con forma (n, 1)
    # reshape(-1, 1) convierte un array 1D en un array 2D con una columna
    y_pre = y.to_numpy().reshape(len(y), 1)
    
    # Concatenar la variable objetivo como primera columna
    # axis=1 indica concatenación horizontal (agregar columnas)
    # Formato final: [target, feature1, feature2, ..., featureN]
    X = np.concatenate((y_pre, X_pre), axis=1)
    
    # Mezclar aleatoriamente las filas
    # Importante para evitar sesgos en la división train/validation/test
    np.random.shuffle(X)
    
    
    # ========================================================================
    # PASO 8: DIVIDIR EN CONJUNTOS DE ENTRENAMIENTO, VALIDACIÓN Y PRUEBA
    # ========================================================================
    # División: 70% train, 15% validation, 15% test
    
    # np.split divide el array en las posiciones especificadas
    # int(.7*len(X)): Índice del 70% (fin de train)
    # int(.85*len(X)): Índice del 85% (fin de validation)
    train, validation, test = np.split(
        X, 
        [int(.7 * len(X)), int(.85 * len(X))]
    )
    
    # Obtener número de filas de cada conjunto
    train_rows = np.shape(train)[0]
    validation_rows = np.shape(validation)[0]
    test_rows = np.shape(test)[0]
    
    # Convertir arrays de NumPy a DataFrames de pandas
    train = pd.DataFrame(train)
    test = pd.DataFrame(test)
    validation = pd.DataFrame(validation)
    
    
    # ========================================================================
    # PASO 9: CONVERTIR COLUMNA OBJETIVO A ENTEROS
    # ========================================================================
    # La columna objetivo debe ser de tipo entero para clasificación binaria
    
    # Columna 0 es la variable objetivo (retained)
    # Convertir de float a int (0 o 1)
    train[0] = train[0].astype(int)
    test[0] = test[0].astype(int)
    validation[0] = validation[0].astype(int)
    
    
    # ========================================================================
    # PASO 10: GUARDAR DATASETS PROCESADOS
    # ========================================================================
    # Guardar cada conjunto como archivo CSV sin encabezados
    
    # Guardar conjunto de entrenamiento
    train.to_csv(
        f"{base_dir}/train/train.csv", 
        header=False,  # Sin nombres de columnas
        index=False    # Sin índice de filas
    )
    
    # Guardar conjunto de validación
    validation.to_csv(
        f"{base_dir}/validation/validation.csv", 
        header=False, 
        index=False
    )
    
    # Guardar conjunto de prueba
    test.to_csv(
        f"{base_dir}/test/test.csv", 
        header=False, 
        index=False
    )
    
    # Imprimir resumen
    print(f"✓ Datos procesados exitosamente desde Feature Group: {feature_group_name}")
    print(f"✓ Total de registros: {len(X)}")
    print(f"✓ Train: {train_rows} registros ({train_rows/len(X)*100:.1f}%)")
    print(f"✓ Validation: {validation_rows} registros ({validation_rows/len(X)*100:.1f}%)")
    print(f"✓ Test: {test_rows} registros ({test_rows/len(X)*100:.1f}%)")
    print(f"✓ Baseline: {len(baseline_sample)} registros (0.02%)")
    print(f"✓ Batch: {len(batch_sample)} registros (20%)")
