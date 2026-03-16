# Importaciones necesarias para crear el entorno de aprendizaje por refuerzo
import os    # Para operaciones del sistema de archivos

import gym         # Framework OpenAI Gym para entornos de RL
import numpy as np # Para operaciones matemáticas y manejo de arrays
from gym import spaces  # Para definir espacios de observación y acción


class EntornoTresEnRaya(gym.Env):
    """
    Entorno personalizado de tres en raya que sigue la API de OpenAI Gym
    
    Este entorno permite entrenar un agente de aprendizaje por refuerzo para jugar
    tres en raya contra un oponente con diferentes niveles de dificultad.
    
    El agente juega como 'X' (representado por 1 en el tablero)
    El oponente juega como 'O' (representado por -1 en el tablero)
    Las casillas vacías se representan con 0
    
    Atributos:
        oponente: Nivel de dificultad del oponente ("aleatorio" o "moderado")
        episodio: Contador de episodios jugados
        observation_space: Espacio de observaciones (tablero aplanado de 9 elementos)
        action_space: Espacio de acciones (9 posiciones posibles en el tablero)
    """
    
    def __init__(self, oponente="moderado"):
        """
        Inicializar el entorno de tres en raya
        
        Args:
            oponente: Tipo de oponente ("aleatorio" o "moderado")
                     - "aleatorio": hace movimientos completamente aleatorios
                     - "moderado": intenta ganar y bloquear, con 10% de aleatoriedad
        """
        self.oponente = oponente  # Tipo de estrategia del oponente
        self.episodio = 0         # Contador de episodios para tracking
        
        # Definir espacio de observaciones: array de 9 elementos (tablero aplanado)
        # Valores posibles: -1 (O), 0 (vacío), 1 (X)
        self.observation_space = spaces.Box(low=-1, high=1, shape=(9,), dtype=np.int)
        
        # Definir espacio de acciones: 9 acciones discretas (una por cada casilla)
        # Acción 0 = casilla (0,0), acción 1 = casilla (0,1), ..., acción 8 = casilla (2,2)
        self.action_space = spaces.Discrete(9)

    def reset(self):
        """
        Reiniciar el entorno para comenzar un nuevo episodio
        
        Este método se llama al inicio de cada nuevo juego y:
        1. Incrementa el contador de episodios
        2. Reinicia las variables de estado del juego
        3. Crea un tablero vacío
        4. Devuelve el estado inicial
        
        Returns:
            numpy.array: Estado inicial del tablero (array de 9 elementos con ceros)
        """
        self.episodio += 1           # Incrementar contador de episodios
        self.recompensa_total = 0    # Reiniciar acumulador de recompensas del episodio
        self.ocupado = 0             # Reiniciar contador de movimientos inválidos consecutivos
        self.tablero = np.zeros((3, 3))  # Crear tablero vacío 3x3
        
        # Devolver estado inicial como array aplanado de 9 elementos
        estado = self.tablero.flatten()
        return estado

    def step(self, accion):
        """
        Ejecutar una acción en el entorno y devolver el resultado
        
        Este es el método principal del entorno que:
        1. Procesa la acción del agente
        2. Verifica si la acción es válida
        3. Actualiza el tablero
        4. Verifica condiciones de victoria/empate
        5. Ejecuta el movimiento del oponente
        6. Calcula recompensas
        
        Args:
            accion (int): Índice de la casilla donde el agente quiere jugar (0-8)
        
        Returns:
            tuple: (observacion, recompensa, terminado, info)
                - observacion: Estado actual del tablero (array de 9 elementos)
                - recompensa: Recompensa obtenida por la acción
                - terminado: Boolean indicando si el episodio terminó
                - info: Diccionario con información adicional
        """
        # Convertir acción (índice 0-8) en coordenadas del tablero (fila, columna)
        fila = accion // 3      # Fila: 0-2
        columna = accion % 3    # Columna: 0-2

        # MANEJO DE MOVIMIENTOS INVÁLIDOS
        # Si el agente elige una casilla ya ocupada
        if self.tablero[fila, columna] != 0:
            self.ocupado += 1  # Incrementar contador de movimientos inválidos
            
            # Si hace más de 10 movimientos inválidos consecutivos, terminar juego
            # Esto evita bucles infinitos y penaliza fuertemente la mala estrategia
            if self.ocupado > 10:
                recompensa = -1  # Penalización máxima por persistir en movimientos inválidos
                self.recompensa_total += recompensa
                self.guardar_tablero(self.recompensa_total)  # Guardar estado final
                return self.tablero.flatten(), recompensa, True, {"reward": recompensa}
            else:
                # Penalización menor por movimiento inválido, pero el juego continúa
                recompensa = -0.1
                self.recompensa_total += recompensa
                return self.tablero.flatten(), recompensa, False, {"reward": recompensa}
        else:
            # Movimiento válido: reiniciar contador de movimientos inválidos
            self.ocupado = 0

        # PROCESAR MOVIMIENTO VÁLIDO DEL AGENTE
        self.tablero[fila, columna] = 1  # Marcar casilla con X (agente)
        
        # Verificar si el agente ganó con este movimiento
        if verificar_victoria(self.tablero) == 1:
            recompensa = 1  # Recompensa máxima por ganar
            self.recompensa_total += recompensa
            self.guardar_tablero(self.recompensa_total)
            return self.tablero.flatten(), recompensa, True, {"reward": recompensa}

        # Verificar si el tablero está lleno (empate)
        if (self.tablero != 0).all():
            recompensa = 0  # Recompensa neutra por empate
            self.recompensa_total += recompensa
            self.guardar_tablero(self.recompensa_total)
            return self.tablero.flatten(), recompensa, True, {"reward": recompensa}
            
        # TURNO DEL OPONENTE
        # Si el juego no terminó, el oponente hace su movimiento
        else:
            self.mover_oponente()  # Oponente hace su movimiento
            
            # Verificar si el oponente ganó
            if verificar_victoria(self.tablero) == -1:
                recompensa = -1  # Penalización por perder
                self.recompensa_total += recompensa
                self.guardar_tablero(self.recompensa_total)
                return self.tablero.flatten(), recompensa, True, {"reward": recompensa}

        # Si llegamos aquí, el juego continúa sin ganador
        # Recompensa neutra para mantener el juego en progreso
        return self.tablero.flatten(), 0, False, {"reward": 0}

    def mover_oponente(self):
        """
        Ejecutar el movimiento del oponente según su nivel de dificultad
        
        Implementa dos estrategias diferentes:
        - "aleatorio": Selecciona una casilla vacía al azar
        - "moderado": Estrategia más inteligente con prioridades:
          1. Ganar si es posible (90% del tiempo)
          2. Bloquear victoria del agente
          3. Movimiento aleatorio como último recurso
          4. 10% de aleatoriedad para evitar predictibilidad perfecta
        """
        if self.oponente == "aleatorio":
            # ESTRATEGIA ALEATORIA: seleccionar cualquier casilla vacía
            opciones = np.argwhere(self.tablero == 0)  # Encontrar casillas vacías
            idx = np.random.randint(opciones.shape[0])  # Seleccionar índice aleatorio
            self.tablero[tuple(opciones[idx])] = -1     # Marcar con O
            
        elif self.oponente == "moderado":
            # ESTRATEGIA MODERADA: más inteligente pero no perfecta
            movimiento = None
            opciones = np.argwhere(self.tablero == 0)  # Casillas disponibles
            
            # 10% de probabilidad de hacer movimiento completamente aleatorio
            # Esto introduce imperfección para que el agente no aprenda contra un oponente perfecto
            if np.random.rand() < 0.1:
                idx = np.random.randint(opciones.shape[0])
                self.tablero[tuple(opciones[idx])] = -1
            else:
                # PRIORIDAD 1: Verificar si el oponente puede ganar en el próximo movimiento
                for o in opciones:
                    tablero_prueba = self.tablero.copy()  # Crear copia para probar
                    tablero_prueba[tuple(o)] = -1         # Simular movimiento del oponente
                    if verificar_victoria(tablero_prueba) == -1:  # ¿Gana el oponente?
                        movimiento = tuple(o)  # Guardar movimiento ganador
                        break
                
                # PRIORIDAD 2: Si no puede ganar, verificar si debe bloquear al agente
                if not movimiento:
                    for o in opciones:
                        tablero_prueba = self.tablero.copy()  # Crear copia para probar
                        tablero_prueba[tuple(o)] = 1          # Simular movimiento del agente
                        if verificar_victoria(tablero_prueba) == 1:  # ¿Ganaría el agente?
                            movimiento = tuple(o)  # Bloquear movimiento ganador del agente
                            break
                
                # PRIORIDAD 3: Si no hay amenazas inmediatas, movimiento aleatorio
                if not movimiento:
                    idx = np.random.randint(opciones.shape[0])
                    movimiento = tuple(opciones[idx])
                
                # Ejecutar el movimiento seleccionado
                self.tablero[movimiento] = -1

    def guardar_tablero(self, recompensa, ruta="/opt/ml/output/data/"):
        """
        Guardar el estado final del tablero para análisis posterior
        
        Guarda el tablero como archivo .npy cuando termina un episodio.
        Útil para debugging, análisis de partidas y visualización de resultados.
        
        Args:
            recompensa (float): Recompensa total obtenida en el episodio
            ruta (str): Directorio donde guardar el archivo
                       Por defecto usa la ruta estándar de SageMaker
        
        El nombre del archivo incluye el número de episodio y la recompensa
        para facilitar el análisis posterior de los resultados.
        """
        # Crear nombre de archivo descriptivo con episodio y recompensa
        nombre_archivo = "episodio_{}_recompensa_{}.npy".format(self.episodio, recompensa)
        ruta_completa = os.path.join(ruta, nombre_archivo)
        
        # Guardar tablero como archivo numpy
        np.save(ruta_completa, self.tablero)


def verificar_victoria(tablero):
    """
    Verificar si hay un ganador en el tablero de tres en raya
    
    Examina todas las posibles líneas ganadoras:
    - 3 filas horizontales
    - 3 columnas verticales
    - 2 diagonales
    
    Args:
        tablero (numpy.array): Tablero 3x3 con valores 1 (X), -1 (O), 0 (vacío)
    
    Returns:
        int: 1 si ganan las X, -1 si ganan las O, 0 si no hay ganador
    
    La lógica se basa en que:
    - Una línea de 3 X suma 3 (1+1+1)
    - Una línea de 3 O suma -3 ((-1)+(-1)+(-1))
    - Cualquier otra combinación suma un valor diferente
    """
    # Calcular sumas por columnas (victoria vertical)
    v = tablero.sum(axis=0)  # Suma cada columna
    # Calcular sumas por filas (victoria horizontal)  
    h = tablero.sum(axis=1)  # Suma cada fila
    # Calcular suma de diagonal principal (esquina superior izq. a inferior der.)
    dd = tablero[0, 0] + tablero[1, 1] + tablero[2, 2]
    # Calcular suma de diagonal secundaria (esquina superior der. a inferior izq.)
    du = tablero[2, 0] + tablero[1, 1] + tablero[0, 2]

    # Verificar victoria de X (cualquier línea suma 3)
    if max(v.max(), h.max()) == 3 or dd == 3 or du == 3:
        return 1
    # Verificar victoria de O (cualquier línea suma -3)
    elif min(v.min(), h.min()) == -3 or dd == -3 or du == -3:
        return -1
    # No hay ganador
    else:
        return 0
