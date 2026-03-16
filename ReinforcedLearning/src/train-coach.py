# Importar la clase base para lanzar trabajos de entrenamiento con Intel Coach en SageMaker
from sagemaker_rl.coach_launcher import SageMakerCoachPresetLauncher


class MiLanzador(SageMakerCoachPresetLauncher):
    """
    Clase personalizada que hereda de SageMakerCoachPresetLauncher
    
    Esta clase actúa como punto de entrada para el entrenamiento de aprendizaje por refuerzo
    en SageMaker usando Intel Coach como framework. Su única responsabilidad es especificar
    qué archivo de configuración (preset) usar para definir los parámetros del entrenamiento.
    """
    
    def default_preset_name(self):
        """
        Especifica el nombre del archivo de configuración previa (preset) a utilizar
        
        Returns:
            str: Nombre del archivo de preset sin extensión .py
            
        Este método define qué archivo contiene la configuración del agente de RL,
        incluyendo algoritmo, hiperparámetros, arquitectura de red, etc.
        
        El archivo preset.py debe estar en el mismo directorio que este script.
        Puede ser sobrescrito en tiempo de ejecución especificando el hiperparámetro 
        RLCOACH_PRESET al crear el RLEstimator.
        """
        return "preset"


if __name__ == "__main__":
    """
    Punto de entrada principal del script
    
    Cuando SageMaker ejecuta este script en el contenedor de entrenamiento,
    llama a train_main() que:
    1. Carga la configuración del preset especificado
    2. Inicializa el entorno de tres en raya
    3. Configura el agente de aprendizaje por refuerzo
    4. Ejecuta el bucle de entrenamiento
    5. Guarda el modelo entrenado
    """
    MiLanzador.train_main()
