"""
================================================================================
SCRIPT DE EVALUACIÓN DEL MODELO
================================================================================
Este script evalúa el rendimiento del modelo XGBoost entrenado usando el
conjunto de datos de prueba (test set). Calcula métricas de clasificación
binaria y genera un reporte en formato JSON compatible con SageMaker Model Registry.

Flujo del script:
1. Cargar el modelo entrenado desde archivo tar.gz
2. Leer los datos de prueba
3. Ejecutar predicciones
4. Calcular métricas (AUC-ROC)
5. Guardar reporte de evaluación en formato JSON

Ubicaciones de archivos (dentro del contenedor de SageMaker):
- Input modelo: /opt/ml/processing/model/model.tar.gz
- Input datos: /opt/ml/processing/test/test.csv
- Output: /opt/ml/processing/evaluation/evaluation.json
================================================================================
"""

# ============================================================================
# IMPORTACIÓN DE LIBRERÍAS
# ============================================================================
import json        # Para crear y guardar el reporte JSON
import pathlib     # Para crear directorios de forma segura
import pickle      # Para deserializar objetos Python (no usado actualmente)
import tarfile     # Para extraer el modelo del archivo tar.gz
import joblib      # Para cargar modelos serializados (no usado actualmente)
import numpy as np # Para operaciones numéricas
import pandas as pd # Para manipulación de datos tabulares
import xgboost     # Framework de gradient boosting
import datetime as dt # Para manejo de fechas (no usado actualmente)
from sklearn.metrics import roc_curve, auc  # Métricas de evaluación


if __name__ == "__main__":
    
    # ========================================================================
    # PASO 1: CARGAR EL MODELO ENTRENADO
    # ========================================================================
    # El modelo viene comprimido en formato tar.gz desde el paso de entrenamiento
    
    # Ruta donde SageMaker monta el modelo como input del trabajo de procesamiento
    model_path = f"/opt/ml/processing/model/model.tar.gz"
    
    # Extraer el archivo tar.gz en el directorio actual
    # Esto descomprime el archivo "xgboost-model" que contiene el modelo entrenado
    with tarfile.open(model_path) as tar:
        tar.extractall(path=".")
    
    # Crear una instancia del modelo XGBoost (Booster es la clase de bajo nivel)
    model = xgboost.Booster()
    
    # Cargar los parámetros del modelo desde el archivo extraído
    # "xgboost-model" es el nombre estándar del archivo de modelo de XGBoost
    model.load_model("xgboost-model")
    
    
    # ========================================================================
    # PASO 2: CARGAR DATOS DE PRUEBA
    # ========================================================================
    # Los datos de prueba fueron generados por el paso de procesamiento
    
    # Ruta donde SageMaker monta los datos de prueba
    test_path = "/opt/ml/processing/test/test.csv"
    
    # Leer el CSV sin encabezados (header=None)
    # Formato esperado: primera columna = etiqueta (target), resto = características
    df = pd.read_csv(test_path, header=None)
    
    # Extraer la columna objetivo (primera columna)
    # iloc[:, 0] selecciona todas las filas de la primera columna
    # to_numpy() convierte a array de NumPy para compatibilidad con sklearn
    y_test = df.iloc[:, 0].to_numpy()
    
    # Eliminar la columna objetivo del DataFrame
    # axis=1 indica que se elimina una columna (no una fila)
    # inplace=True modifica el DataFrame original sin crear una copia
    df.drop(df.columns[0], axis=1, inplace=True)
    
    # Convertir las características a formato DMatrix de XGBoost
    # DMatrix es la estructura de datos optimizada de XGBoost para predicciones
    X_test = xgboost.DMatrix(df.values)
    
    
    # ========================================================================
    # PASO 3: EJECUTAR PREDICCIONES
    # ========================================================================
    # El modelo genera probabilidades de pertenencia a la clase positiva (churn=1)
    
    # predict() retorna un array con las probabilidades predichas
    # Para clasificación binaria, cada valor está entre 0 y 1
    predictions = model.predict(X_test)
    
    
    # ========================================================================
    # PASO 4: CALCULAR MÉTRICAS DE EVALUACIÓN
    # ========================================================================
    # Se calcula el AUC-ROC (Area Under the Curve - Receiver Operating Characteristic)
    
    # roc_curve calcula la curva ROC:
    # - fpr: False Positive Rate (tasa de falsos positivos) para cada umbral
    # - tpr: True Positive Rate (tasa de verdaderos positivos) para cada umbral
    # - thresholds: Umbrales de decisión usados
    fpr, tpr, thresholds = roc_curve(y_test, predictions)
    
    # auc calcula el área bajo la curva ROC
    # Valores cercanos a 1.0 indican un modelo excelente
    # Valores cercanos a 0.5 indican un modelo sin capacidad predictiva
    auc_score = auc(fpr, tpr)
    
    # Crear el diccionario de reporte siguiendo el formato de SageMaker Model Registry
    # Este formato permite que las métricas se visualicen en la consola de SageMaker
    # Documentación: https://docs.aws.amazon.com/sagemaker/latest/dg/model-monitor-model-quality-metrics.html
    report_dict = {
        "binary_classification_metrics": {  # Tipo de métricas (clasificación binaria)
            "auc": {  # Métrica AUC-ROC
                "value": auc_score,  # Valor calculado del AUC
                "standard_deviation": "0"  # Desviación estándar (0 para una sola evaluación)
            },
        }
    }
    
    
    # ========================================================================
    # PASO 5: GUARDAR REPORTE DE EVALUACIÓN
    # ========================================================================
    # El reporte se guarda en formato JSON para ser consumido por pasos posteriores
    
    # Directorio de salida donde SageMaker espera el reporte
    output_dir = "/opt/ml/processing/evaluation"
    
    # Crear el directorio si no existe
    # parents=True crea directorios padres si es necesario
    # exist_ok=True no genera error si el directorio ya existe
    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Ruta completa del archivo de evaluación
    evaluation_path = f"{output_dir}/evaluation.json"
    
    # Escribir el reporte en formato JSON
    # json.dumps() convierte el diccionario Python a string JSON
    with open(evaluation_path, "w") as f:
        f.write(json.dumps(report_dict))
    
    print(f"✓ Evaluación completada. AUC-ROC: {auc_score:.4f}")
    print(f"✓ Reporte guardado en: {evaluation_path}")