# Importaciones de Intel Coach para configurar el agente de aprendizaje por refuerzo
from rl_coach.agents.clipped_ppo_agent import ClippedPPOAgentParameters  # Agente PPO
from rl_coach.base_parameters import PresetValidationParameters, VisualizationParameters
from rl_coach.core_types import EnvironmentEpisodes, EnvironmentSteps, TrainingSteps
from rl_coach.environments.gym_environment import GymVectorEnvironment  # Wrapper para entornos Gym
from rl_coach.graph_managers.basic_rl_graph_manager import BasicRLGraphManager  # Gestor principal
from rl_coach.graph_managers.graph_manager import ScheduleParameters  # Programación del entrenamiento

####################
# Programación del Grafo #
####################

# Configuración del cronograma de entrenamiento y evaluación
# Define cuándo y cómo se entrena y evalúa el agente
parametros_programacion = ScheduleParameters()

# El agente entrenará durante 20,000 pasos de entrenamiento total
# Cada paso de entrenamiento = una actualización de los pesos de la red neuronal
# Más pasos = más aprendizaje pero también más tiempo de entrenamiento
parametros_programacion.improve_steps = TrainingSteps(20000)

# Cada 1,000 pasos de interacción con el entorno, se evalúa el rendimiento del agente
# Durante la evaluación, el agente no aprende, solo se mide qué tan bien juega
# Esto permite monitorear el progreso del aprendizaje
parametros_programacion.steps_between_evaluation_periods = EnvironmentSteps(1000)

# En cada período de evaluación, el agente juega 10 episodios completos
# Un episodio = una partida completa de tres en raya (hasta ganar, perder o empatar)
# Más episodios de evaluación = medición más precisa pero más tiempo
parametros_programacion.evaluation_steps = EnvironmentEpisodes(10)

# Sin período de "calentamiento" inicial (heatup = 0)
# Normalmente se usa para llenar el buffer de experiencias antes de entrenar
# En este caso comenzamos a entrenar inmediatamente
parametros_programacion.heatup_steps = EnvironmentSteps(0)

#########
# Agente #
#########

# Configuración del agente PPO (Proximal Policy Optimization)
# PPO es un algoritmo de policy gradient que es estable y eficiente
parametros_agente = ClippedPPOAgentParameters()

# Configuración de la red neuronal principal del agente
# La red neuronal aprende a mapear estados del juego a acciones

# Función de activación ReLU para las capas ocultas de la red neuronal
# ReLU(x) = max(0, x) - introduce no-linealidad y es computacionalmente eficiente
parametros_agente.network_wrappers["main"].middleware_parameters.activation_function = "relu"

# Función de activación ReLU para la capa de entrada que procesa las observaciones
# Esta capa toma el estado del tablero (9 valores) y los procesa
parametros_agente.network_wrappers["main"].input_embedders_parameters[
    "observation"
].activation_function = "relu"

# Tasa de aprendizaje: controla qué tan rápido la red ajusta sus pesos
# 0.001 es un valor conservador que permite aprendizaje estable
# Valores más altos = aprendizaje más rápido pero potencialmente inestable
parametros_agente.network_wrappers["main"].learning_rate = 0.001

###############
# Entorno #
###############

# Configuración del entorno de tres en raya
# GymVectorEnvironment permite usar entornos personalizados que siguen la API de OpenAI Gym
# "tres_en_raya:EntornoTresEnRaya" especifica el módulo y clase del entorno personalizado
parametros_entorno = GymVectorEnvironment(level="tres_en_raya:EntornoTresEnRaya")

########
# Prueba #
########

# Configuración de validación del preset
# Permite verificar que la configuración es válida antes del entrenamiento
parametros_validacion_preset = PresetValidationParameters()
parametros_validacion_preset.test = True  # Habilitar pruebas de validación

# Gestor principal que coordina todos los componentes del sistema de RL
# Actúa como el "director de orquesta" que coordina agente, entorno y programación
graph_manager = BasicRLGraphManager(
    agent_params=parametros_agente,        # Configuración del agente PPO
    env_params=parametros_entorno,         # Configuración del entorno de tres en raya
    schedule_params=parametros_programacion, # Cronograma de entrenamiento y evaluación
    vis_params=VisualizationParameters(),  # Parámetros de visualización (por defecto)
    preset_validation_params=parametros_validacion_preset, # Validación del preset
)
