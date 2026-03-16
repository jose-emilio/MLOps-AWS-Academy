"""
================================================================================
SCRIPT DE GENERACIÓN DE CONFIGURACIÓN PARA SAGEMAKER CLARIFY
================================================================================
Este script genera el archivo de configuración JSON necesario para ejecutar
análisis de sesgo y explicabilidad con Amazon SageMaker Clarify.

SageMaker Clarify proporciona:
1. Análisis de sesgo pre-entrenamiento (en los datos)
2. Análisis de sesgo post-entrenamiento (en las predicciones)
3. Explicabilidad del modelo usando valores SHAP

El archivo de configuración generado define:
- Datos de entrada y salida
- Configuración del modelo
- Características sensibles para análisis de sesgo
- Parámetros de explicabilidad SHAP

Flujo del script:
1. Instalar dependencias (sagemaker SDK)
2. Parsear argumentos de línea de comandos
3. Configurar datos, modelo y análisis de sesgo
4. Generar archivo de configuración JSON
5. Subir configuración a S3
================================================================================
"""

# ============================================================================
# INSTALACIÓN DE DEPENDENCIAS
# ============================================================================
# Instalar el SDK de SageMaker en el contenedor de procesamiento
# Esto es necesario porque el contenedor base puede no tener sagemaker instalado

import subprocess  # Para ejecutar comandos del sistema
import sys         # Para acceder al intérprete de Python actual

# check_call ejecuta el comando y lanza excepción si falla
# Instala sagemaker usando pip del mismo intérprete de Python que ejecuta el script
subprocess.check_call([sys.executable, "-m", "pip", "install", "sagemaker"])


# ============================================================================
# IMPORTACIÓN DE LIBRERÍAS
# ============================================================================
import os          # Para operaciones del sistema de archivos
import tempfile    # Para crear archivos temporales (no usado actualmente)
import numpy as np # Para operaciones numéricas (no usado actualmente)
import pandas as pd # Para manipulación de datos (no usado actualmente)
import datetime as dt # Para manejo de fechas (no usado actualmente)
import sagemaker   # SDK de SageMaker para configurar Clarify
import argparse    # Para parsear argumentos de línea de comandos
import json        # Para crear y guardar archivos JSON
import boto3       # SDK de AWS para interactuar con S3


if __name__ == "__main__":
    
    # ========================================================================
    # PASO 1: PARSEAR ARGUMENTOS DE LÍNEA DE COMANDOS
    # ========================================================================
    # El script recibe parámetros desde el paso del pipeline que lo invoca
    
    parser = argparse.ArgumentParser()
    
    # Nombre del modelo de SageMaker a analizar
    parser.add_argument("--modelname", type=str, required=True)
    
    # Ruta S3 donde se guardará el reporte de sesgo
    parser.add_argument("--bias-report-output-path", type=str, required=True)
    
    # Tipo de instancia para ejecutar el análisis de Clarify
    parser.add_argument("--clarify-instance-type", type=str, required=True)
    
    # Bucket S3 por defecto para almacenar artefactos
    parser.add_argument("--default-bucket", type=str, required=True)
    
    # Número de instancias para el análisis (típicamente 1)
    parser.add_argument("--instance-count", type=int, required=True)
    
    # Número de muestras del baseline para calcular valores SHAP
    parser.add_argument("--num-baseline-samples", type=int, required=True)
    
    # Parsear todos los argumentos
    args = parser.parse_args()
    
    # Directorio base de procesamiento en el contenedor de SageMaker
    base_dir = "/opt/ml/processing"
    
    
    # ========================================================================
    # PASO 2: CONFIGURAR DATOS PARA CLARIFY
    # ========================================================================
    # DataConfig define dónde están los datos y cómo interpretarlos
    
    data_config = sagemaker.clarify.DataConfig(
        # Ruta S3 de los datos de entrenamiento para analizar
        s3_data_input_path=f's3://{args.default_bucket}/output/train/train.csv',
        
        # Ruta S3 donde se guardarán los resultados del análisis
        s3_output_path=args.bias_report_output_path,
        
        # Índice de la columna objetivo (0 = primera columna)
        label=0,
        
        # Nombres de todas las columnas en el orden correcto
        # Primera columna: 'target' (variable objetivo: retained)
        # Resto: características del modelo
        headers=[
            'target',                    # Variable objetivo (1=retenido, 0=churn)
            'esent',                     # Emails enviados
            'eopenrate',                 # Tasa de apertura de emails
            'eclickrate',                # Tasa de clicks en emails
            'avgorder',                  # Valor promedio de órdenes
            'ordfreq',                   # Frecuencia de órdenes
            'paperless',                 # Facturación electrónica
            'refill',                    # Reabastecimiento automático
            'doorstep',                  # Entrega a domicilio (característica sensible)
            'first_last_days_diff',      # Días entre primera y última orden
            'created_first_days_diff',   # Días desde creación a primera orden
            'favday_Friday',             # Día favorito: Viernes
            'favday_Monday',             # Día favorito: Lunes
            'favday_Saturday',           # Día favorito: Sábado
            'favday_Sunday',             # Día favorito: Domingo
            'favday_Thursday',           # Día favorito: Jueves
            'favday_Tuesday',            # Día favorito: Martes
            'favday_Wednesday',          # Día favorito: Miércoles
            'city_BLR',                  # Ciudad: Bangalore
            'city_BOM',                  # Ciudad: Mumbai
            'city_DEL',                  # Ciudad: Delhi
            'city_MAA'                   # Ciudad: Chennai
        ],
        
        # Tipo de dataset (CSV de texto)
        dataset_type="text/csv",
    )
    
    
    # ========================================================================
    # PASO 3: CONFIGURAR EL MODELO
    # ========================================================================
    # ModelConfig define cómo invocar el modelo para obtener predicciones
    
    model_config = sagemaker.clarify.ModelConfig(
        # Nombre del modelo de SageMaker a analizar
        model_name=args.modelname,
        
        # Tipo de instancia para ejecutar el modelo durante el análisis
        instance_type=args.clarify_instance_type,
        
        # Número de instancias (convertir a int por seguridad)
        instance_count=int(args.instance_count),
        
        # Formato de respuesta esperado del modelo
        accept_type="text/csv",
    )
    
    
    # ========================================================================
    # PASO 4: CONFIGURAR UMBRAL DE PREDICCIÓN
    # ========================================================================
    # Define el umbral para convertir probabilidades en etiquetas binarias
    
    # probability_threshold: Si la probabilidad predicha > 0.5, se clasifica como 1 (churn)
    # Si la probabilidad <= 0.5, se clasifica como 0 (retenido)
    model_predicted_label_config = sagemaker.clarify.ModelPredictedLabelConfig(
        probability_threshold=0.5
    )
    
    
    # ========================================================================
    # PASO 5: CONFIGURAR ANÁLISIS DE SESGO
    # ========================================================================
    # BiasConfig define qué característica analizar y qué valores comparar
    
    bias_config = sagemaker.clarify.BiasConfig(
        # Valores de la etiqueta que se consideran "favorables"
        # [1] significa que retener al cliente (retained=1) es el resultado favorable
        label_values_or_threshold=[1],
        
        # Nombre de la característica sensible a analizar
        # "doorstep" = entrega a domicilio (0=no, 1=sí)
        # Se analiza si hay sesgo entre clientes con/sin entrega a domicilio
        facet_name="doorstep",
        
        # Valores de la característica sensible que se consideran "desfavorecidos"
        # [0] significa que clientes SIN entrega a domicilio son el grupo desfavorecido
        # Se comparará: clientes con doorstep=0 vs clientes con doorstep=1
        facet_values_or_threshold=[0],
    )
    
    
    # ========================================================================
    # PASO 6: CONSTRUIR CONFIGURACIÓN COMPLETA DE ANÁLISIS
    # ========================================================================
    # Combinar todas las configuraciones en un solo diccionario JSON
    
    # Obtener configuración base de datos
    analysis_config = data_config.get_config()
    
    # Agregar configuración de sesgo
    analysis_config.update(bias_config.get_config())
    
    # Agregar configuración del predictor (modelo)
    analysis_config["predictor"] = model_config.get_predictor_config()
    
    # Agregar configuración de umbral de predicción si existe
    if model_predicted_label_config:
        (
            probability_threshold,
            predictor_config,
        ) = model_predicted_label_config.get_predictor_config()
        
        # Actualizar configuración del predictor
        if predictor_config:
            analysis_config["predictor"].update(predictor_config)
        
        # Agregar umbral de probabilidad
        if probability_threshold is not None:
            analysis_config["probability_threshold"] = probability_threshold
    
    
    # ========================================================================
    # PASO 7: CONFIGURAR MÉTODOS DE ANÁLISIS
    # ========================================================================
    # Define qué análisis ejecutar y con qué parámetros
    
    analysis_config["methods"] = {
        # Análisis de sesgo PRE-entrenamiento (en los datos)
        # Detecta sesgos en la distribución de los datos de entrenamiento
        "pre_training_bias": {
            "methods": 'all'  # Ejecutar todas las métricas disponibles
        },
        
        # Análisis de sesgo POST-entrenamiento (en las predicciones)
        # Detecta sesgos en las predicciones del modelo
        "post_training_bias": {
            "methods": 'all'  # Ejecutar todas las métricas disponibles
        },
        
        # Análisis de explicabilidad con SHAP (SHapley Additive exPlanations)
        # Explica la contribución de cada característica a las predicciones
        "shap": {
            # Ruta S3 del dataset baseline (muestra representativa de los datos)
            # Se usa como referencia para calcular valores SHAP
            "baseline": f"s3://{args.default_bucket}/input/baseline/baseline.csv",
            
            # Número de muestras del baseline a usar
            # Más muestras = mayor precisión pero más tiempo de cómputo
            "num_samples": int(args.num_baseline_samples),
            
            # Método de agregación de valores SHAP
            # "mean_abs" = promedio de valores absolutos (importancia global)
            "agg_method": "mean_abs",
            
            # Guardar valores SHAP individuales para cada predicción
            # Útil para análisis detallado posterior
            "save_local_shap_values": True
        },
    }
    
    # Configurar generación de reporte
    analysis_config["methods"]["report"] = {
        "name": "report",
        "title": "Analysis Report"
    }
    
    
    # ========================================================================
    # PASO 8: GUARDAR CONFIGURACIÓN LOCALMENTE
    # ========================================================================
    # Crear archivo JSON con toda la configuración
    
    # Ruta del archivo de configuración en el contenedor
    analysis_config_file = os.path.join(f"{base_dir}/analysis_config.json")
    
    # Escribir el diccionario como JSON
    # indent para formato legible (opcional)
    with open(analysis_config_file, "w") as f:
        json.dump(analysis_config, f)
    
    
    # ========================================================================
    # PASO 9: SUBIR CONFIGURACIÓN A S3
    # ========================================================================
    # El archivo debe estar en S3 para que Clarify pueda accederlo
    
    # Crear cliente de S3
    s3_client = boto3.resource('s3')
    
    # Subir el archivo de configuración al bucket
    # Ruta en S3: s3://{bucket}/clarify-output/bias/analysis_config.json
    s3_client.Bucket(args.default_bucket).upload_file(
        analysis_config_file,  # Archivo local
        "clarify-output/bias/analysis_config.json"  # Ruta en S3
    )
    
    print(f"✓ Configuración de Clarify generada exitosamente")
    print(f"✓ Archivo guardado en: s3://{args.default_bucket}/clarify-output/bias/analysis_config.json")
    print(f"✓ Característica sensible analizada: doorstep")
    print(f"✓ Grupo desfavorecido: doorstep=0 (sin entrega a domicilio)")
    