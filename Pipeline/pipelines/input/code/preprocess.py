"""
================================================================================
SCRIPT DE PREPROCESAMIENTO DE DATOS
================================================================================
Este script realiza el preprocesamiento completo de los datos de clientes,
incluyendo ingeniería de características, limpieza de datos y división en
conjuntos de entrenamiento, validación y prueba.

NOTA: Este script es una alternativa a processfeaturestore.py cuando NO se
usa Feature Store. Lee datos directamente desde un archivo CSV.

Flujo del script:
1. Leer datos crudos desde CSV
2. Convertir columnas de fechas a formato datetime
3. Crear características temporales (días entre eventos)
4. Limpiar datos (eliminar nulos)
5. Aplicar one-hot encoding a variables categóricas
6. Generar muestras especiales (baseline, batch)
7. Dividir datos en train/validation/test (70%/15%/15%)
8. Guardar datasets procesados

Características generadas:
- first_last_days_diff: Días entre primera y última orden
- created_first_days_diff: Días desde creación de cuenta a primera orden
- favday_*: Variables dummy para día favorito de la semana
- city_*: Variables dummy para ciudad

Outputs generados:
- train.csv: Datos de entrenamiento (70%)
- validation.csv: Datos de validación (15%)
- test.csv: Datos de prueba (15%)
- baseline.csv: Muestra pequeña para análisis de Clarify (0.02%)
- batch.csv: Muestra para inferencia batch (20%)
================================================================================
"""

# ============================================================================
# IMPORTACIÓN DE LIBRERÍAS
# ============================================================================
import os          # Para operaciones del sistema de archivos
import tempfile    # Para crear archivos temporales (no usado actualmente)
import numpy as np # Para operaciones numéricas y manipulación de arrays
import pandas as pd # Para manipulación de datos tabulares
import datetime as dt # Para manejo de fechas (no usado actualmente)
import boto3       # SDK de AWS (no usado actualmente)
import argparse    # Para parsear argumentos (no usado actualmente)


if __name__ == "__main__":
    
    # ========================================================================
    # PASO 1: CONFIGURACIÓN Y LECTURA DE DATOS
    # ========================================================================
    
    # Directorio base de procesamiento en el contenedor de SageMaker
    base_dir = "/opt/ml/processing"
    
    # Leer el archivo CSV con los datos crudos de clientes
    # Ubicación: /opt/ml/processing/input/storedata_total.csv
    # Este archivo es montado por SageMaker desde S3
    df = pd.read_csv(f"{base_dir}/input/storedata_total.csv")
    
    
    # ========================================================================
    # PASO 2: CONVERSIÓN DE COLUMNAS DE FECHAS
    # ========================================================================
    # Convertir columnas de texto a tipo datetime para poder hacer cálculos
    
    # Convertir columna 'created' (fecha de creación de cuenta) a datetime
    df["created"] = pd.to_datetime(df["created"])
    
    # Convertir columna 'firstorder' (fecha de primera orden) a datetime
    # errors='coerce' convierte valores inválidos a NaT (Not a Time)
    df["firstorder"] = pd.to_datetime(df["firstorder"], errors='coerce')
    
    # Convertir columna 'lastorder' (fecha de última orden) a datetime
    # errors='coerce' convierte valores inválidos a NaT (Not a Time)
    df["lastorder"] = pd.to_datetime(df["lastorder"], errors='coerce')
    
    
    # ========================================================================
    # PASO 3: LIMPIEZA DE DATOS
    # ========================================================================
    # Eliminar filas con valores nulos o inválidos
    
    # dropna() elimina todas las filas que contengan al menos un valor NaN o NaT
    # Esto asegura que todas las características tengan valores válidos
    df = df.dropna()
    
    
    # ========================================================================
    # PASO 4: INGENIERÍA DE CARACTERÍSTICAS TEMPORALES
    # ========================================================================
    # Crear nuevas características basadas en diferencias de fechas
    
    # Característica 1: Días entre la primera y la última orden
    # Indica el período de actividad del cliente
    # Valores altos = cliente activo por mucho tiempo
    # Valores bajos = cliente nuevo o inactivo
    df['first_last_days_diff'] = (df['lastorder'] - df['firstorder']).dt.days
    
    # Característica 2: Días entre la creación de cuenta y la primera orden
    # Indica qué tan rápido el cliente hizo su primera compra
    # Valores bajos = conversión rápida (buena señal)
    # Valores altos = tardó en convertir (posible señal de riesgo)
    df['created_first_days_diff'] = (df['created'] - df['firstorder']).dt.days
    
    
    # ========================================================================
    # PASO 5: ELIMINAR COLUMNAS INNECESARIAS
    # ========================================================================
    # Eliminar columnas que ya no se necesitan o que no deben usarse en el modelo
    
    # Columnas a eliminar:
    # - custid: Identificador único del cliente (no debe usarse para predicción)
    # - created: Ya se extrajo información temporal de esta columna
    # - firstorder: Ya se extrajo información temporal de esta columna
    # - lastorder: Ya se extrajo información temporal de esta columna
    df.drop(
        ['custid', 'created', 'firstorder', 'lastorder'], 
        axis=1,      # axis=1 indica eliminar columnas (no filas)
        inplace=True # Modificar el DataFrame original
    )
    
    
    # ========================================================================
    # PASO 6: ONE-HOT ENCODING DE VARIABLES CATEGÓRICAS
    # ========================================================================
    # Convertir variables categóricas en variables binarias (dummy variables)
    
    # get_dummies() crea una columna binaria (0/1) para cada categoría
    # 
    # Ejemplo para 'favday' (día favorito):
    # Si favday = "Monday", se crean:
    #   favday_Monday = 1
    #   favday_Tuesday = 0
    #   favday_Wednesday = 0
    #   ... etc
    #
    # Ejemplo para 'city':
    # Si city = "BLR", se crean:
    #   city_BLR = 1
    #   city_BOM = 0
    #   city_DEL = 0
    #   city_MAA = 0
    #
    # prefix: Prefijo para los nombres de las nuevas columnas
    # columns: Columnas a codificar
    df = pd.get_dummies(
        df, 
        prefix=['favday', 'city'],  # Prefijos para las nuevas columnas
        columns=['favday', 'city']  # Columnas a codificar
    )
    
    
    # ========================================================================
    # PASO 7: GENERAR MUESTRA BASELINE PARA CLARIFY
    # ========================================================================
    # Crear una muestra pequeña sin la variable objetivo para análisis SHAP
    
    # Hacer una copia del DataFrame para no modificar el original
    base_data = df.copy()
    
    # Eliminar la columna objetivo (retained)
    # Esta muestra solo contiene características, no etiquetas
    base_data.pop("retained")
    
    # Tomar una muestra aleatoria del 0.02% de los datos
    # Esta muestra se usa como baseline para calcular valores SHAP en Clarify
    # SHAP compara cada predicción contra este baseline para explicar diferencias
    baseline_sample = base_data.sample(frac=0.0002)
    
    # Guardar sin encabezados ni índice
    baseline_sample.to_csv(
        f"{base_dir}/baseline/baseline.csv", 
        header=False,  # Sin nombres de columnas
        index=False    # Sin índice de filas
    )
    
    
    # ========================================================================
    # PASO 8: GENERAR MUESTRA PARA INFERENCIA BATCH
    # ========================================================================
    # Crear una muestra más grande para probar la inferencia batch
    
    # Tomar una muestra aleatoria del 20% de los datos
    # Esta muestra se usará para probar el paso de transformación batch
    # Permite validar que el modelo funciona correctamente en producción
    batch_sample = base_data.sample(frac=0.2)
    
    # Guardar sin encabezados ni índice
    batch_sample.to_csv(
        f"{base_dir}/batch/batch.csv", 
        header=False, 
        index=False
    )
    
    
    # ========================================================================
    # PASO 9: PREPARAR DATOS PARA ENTRENAMIENTO
    # ========================================================================
    # Reorganizar datos con la variable objetivo en la primera columna
    
    # Extraer la columna objetivo (retained)
    # pop() elimina la columna del DataFrame y la retorna
    y = df.pop("retained")
   
    # Las características restantes (todas las columnas excepto 'retained')
    X_pre = df
    
    # Convertir la variable objetivo a array de NumPy con forma (n, 1)
    # reshape(len(y), 1) convierte un array 1D en un array 2D con una columna
    # Esto es necesario para poder concatenar con las características
    y_pre = y.to_numpy().reshape(len(y), 1)
    
    # Concatenar la variable objetivo como primera columna
    # axis=1 indica concatenación horizontal (agregar columnas)
    # Formato final: [target, feature1, feature2, ..., featureN]
    # XGBoost espera que la primera columna sea la variable objetivo
    X = np.concatenate((y_pre, X_pre), axis=1)
    
    # Mezclar aleatoriamente las filas
    # Importante para:
    # 1. Evitar sesgos si los datos están ordenados
    # 2. Asegurar distribución uniforme en train/validation/test
    np.random.shuffle(X)
    
    
    # ========================================================================
    # PASO 10: DIVIDIR EN CONJUNTOS DE ENTRENAMIENTO, VALIDACIÓN Y PRUEBA
    # ========================================================================
    # División estándar: 70% train, 15% validation, 15% test
    
    # np.split divide el array en las posiciones especificadas
    # Posición 1: int(.7*len(X)) = 70% del total (fin de train)
    # Posición 2: int(.85*len(X)) = 85% del total (fin de validation)
    # Resultado:
    #   train: filas 0 a 70%
    #   validation: filas 70% a 85%
    #   test: filas 85% a 100%
    train, validation, test = np.split(
        X, 
        [int(.7 * len(X)), int(.85 * len(X))]
    )
    
    # Obtener número de filas de cada conjunto
    # np.shape(array)[0] retorna el número de filas
    train_rows = np.shape(train)[0]
    validation_rows = np.shape(validation)[0]
    test_rows = np.shape(test)[0]
    
    # Convertir arrays de NumPy a DataFrames de pandas
    # Esto facilita operaciones posteriores y guardado a CSV
    train = pd.DataFrame(train)
    test = pd.DataFrame(test)
    validation = pd.DataFrame(validation)
    
    
    # ========================================================================
    # PASO 11: CONVERTIR COLUMNA OBJETIVO A ENTEROS
    # ========================================================================
    # La columna objetivo debe ser de tipo entero para clasificación binaria
    
    # Columna 0 es la variable objetivo (retained)
    # Convertir de float a int (0 o 1)
    # Esto es importante porque:
    # 1. XGBoost espera etiquetas enteras para clasificación
    # 2. Evita problemas de precisión numérica
    train[0] = train[0].astype(int)
    test[0] = test[0].astype(int)
    validation[0] = validation[0].astype(int)
    
    
    # ========================================================================
    # PASO 12: GUARDAR DATASETS PROCESADOS
    # ========================================================================
    # Guardar cada conjunto como archivo CSV sin encabezados
    # SageMaker espera CSVs sin encabezados para entrenamiento
    
    # Guardar conjunto de entrenamiento
    # Usado para entrenar el modelo
    train.to_csv(
        f"{base_dir}/train/train.csv", 
        header=False,  # Sin nombres de columnas
        index=False    # Sin índice de filas
    )
    
    # Guardar conjunto de validación
    # Usado durante el entrenamiento para ajustar hiperparámetros
    validation.to_csv(
        f"{base_dir}/validation/validation.csv", 
        header=False, 
        index=False
    )
    
    # Guardar conjunto de prueba
    # Usado para evaluar el modelo final (nunca visto durante entrenamiento)
    test.to_csv(
        f"{base_dir}/test/test.csv", 
        header=False, 
        index=False
    )
    
    # Imprimir resumen del procesamiento
    print(f"✓ Datos preprocesados exitosamente")
    print(f"✓ Total de registros: {len(X)}")
    print(f"✓ Train: {train_rows} registros ({train_rows/len(X)*100:.1f}%)")
    print(f"✓ Validation: {validation_rows} registros ({validation_rows/len(X)*100:.1f}%)")
    print(f"✓ Test: {test_rows} registros ({test_rows/len(X)*100:.1f}%)")
    print(f"✓ Baseline: {len(baseline_sample)} registros (0.02%)")
    print(f"✓ Batch: {len(batch_sample)} registros (20%)")
    print(f"✓ Características generadas: first_last_days_diff, created_first_days_diff")
    print(f"✓ Variables categóricas codificadas: favday, city")
