# Importaciones necesarias para el despliegue del modelo
import json  # Para serialización/deserialización de datos JSON
import os    # Para operaciones del sistema de archivos

import mxnet as mx  # Framework de deep learning MXNet
from mxnet import gluon, nd  # Componentes de alto nivel de MXNet
from mxnet.contrib import onnx as onnx_mxnet  # Soporte para modelos ONNX


def model_fn(model_dir):
    """
    Cargar el modelo ONNX para inferencia. Se llama una vez cuando inicia el servicio.
    
    Esta función es parte de la API de SageMaker para endpoints personalizados.
    Se ejecuta una sola vez al inicializar el endpoint y debe devolver el modelo
    cargado y listo para hacer predicciones.
    
    Args:
        model_dir (str): Directorio donde están almacenados los archivos del modelo
                        Típicamente contiene model.onnx y otros archivos relacionados
    
    Returns:
        gluon.nn.SymbolBlock: Modelo MXNet listo para inferencia
        
    Proceso de carga:
    1. Localizar archivo model.onnx
    2. Importar símbolo y parámetros del modelo ONNX
    3. Crear red neuronal Gluon con la arquitectura importada
    4. Cargar pesos entrenados en la red
    5. Hibridizar para optimizar rendimiento
    """
    # Construir ruta al archivo del modelo ONNX
    onnx_path = os.path.join(model_dir, "model.onnx")
    
    # Definir contexto de ejecución (CPU en este caso)
    # TODO: Podría parametrizarse para usar GPU si está disponible
    ctx = mx.cpu()
    
    # Importar modelo ONNX: obtener símbolo (arquitectura) y parámetros (pesos)
    sym, arg_params, aux_params = onnx_mxnet.import_model(onnx_path)
    
    # Obtener metadatos del modelo para conocer las entradas esperadas
    model_metadata = onnx_mxnet.get_model_metadata(onnx_path)
    
    # Extraer nombres de las tensores de entrada
    # Primer índice es el nombre, segundo índice es la forma (shape)
    input_names = [inputs[0] for inputs in model_metadata.get("input_tensor_data")]
    
    # Crear símbolos de entrada para la red
    input_symbols = [mx.sym.var(i) for i in input_names]
    
    # Crear bloque de red neuronal usando el símbolo importado
    net = gluon.nn.SymbolBlock(outputs=sym, inputs=input_symbols)
    
    # Obtener colección de parámetros de la red
    net_params = net.collect_params()
    
    # Cargar parámetros entrenados en el contexto correcto
    # arg_params: parámetros principales (pesos y sesgos)
    for param in arg_params:
        if param in net_params:
            net_params[param]._load_init(arg_params[param], ctx=ctx)
    
    # aux_params: parámetros auxiliares (estadísticas de normalización, etc.)
    for param in aux_params:
        if param in net_params:
            net_params[param]._load_init(aux_params[param], ctx=ctx)
    
    # Hibridizar la red para mejorar el rendimiento
    # Convierte el grafo dinámico en estático para optimización
    net.hybridize()
    
    return net


def transform_fn(net, data, input_content_type, output_content_type):
    """
    Transformar una solicitud usando el modelo Gluon. Se llama una vez por solicitud.
    
    Esta función es parte de la API de SageMaker para endpoints personalizados.
    Se ejecuta cada vez que llega una solicitud de predicción al endpoint.
    
    Args:
        net: Modelo Gluon cargado (resultado de model_fn)
        data: Payload de la solicitud (datos de entrada en formato JSON)
        input_content_type: Tipo de contenido de la solicitud (ej: "application/json")
        output_content_type: Tipo de contenido deseado para la respuesta
    
    Returns:
        tuple: (payload_respuesta, tipo_contenido)
            - payload_respuesta: Predicciones en formato JSON
            - tipo_contenido: Tipo de contenido de la respuesta
    
    Proceso de inferencia:
    1. Deserializar datos de entrada desde JSON
    2. Convertir a tensor MXNet con dimensión de batch
    3. Ejecutar predicción con el modelo
    4. Convertir resultado a formato Python/JSON
    5. Serializar y devolver respuesta
    """
    # Deserializar datos JSON de entrada
    # Se espera una lista de 9 elementos (tablero de tres en raya aplanado)
    input_list = json.loads(data)
    
    # Convertir lista Python a tensor MXNet
    # expand_dims(0) añade dimensión de batch (convierte [9] en [1,9])
    input_nd = mx.nd.array(input_list).expand_dims(0)
    
    # Ejecutar predicción con el modelo
    # El modelo devuelve probabilidades para cada acción (9 valores)
    output = net(input_nd)
    
    # Procesar salida del modelo según su tipo
    if type(output) == list:
        # Si la salida es una lista de tensores, convertir cada uno
        output_list = [o.asnumpy().tolist() for o in output]
    elif type(output) == mx.nd.NDArray:
        # Si la salida es un solo tensor, convertir a lista
        output_list = [output.asnumpy().tolist()]
    
    # Serializar resultado a JSON y devolver con tipo de contenido
    return json.dumps(output_list), output_content_type
