# Importar funciones y librerías necesarias
from functools import partial  # Para crear funciones con parámetros predefinidos

import numpy as np  # Para operaciones matemáticas y manejo de arrays
from IPython.display import display  # Para mostrar widgets en Jupyter
from ipywidgets import HBox, Layout, VBox, widgets  # Para crear interfaz gráfica


class JuegoTresEnRaya(object):
    """
    Clase que implementa un juego interactivo de tres en raya dentro de Jupyter Notebook
    
    El agente IA juega como 'X' y siempre comienza el juego
    El usuario humano juega como 'O' y responde a los movimientos del agente
    
    Atributos:
        tablero: Array 3x3 que representa el estado del juego (1=X, -1=O, 0=vacío)
        juego_terminado: Booleano que indica si el juego ha terminado
        turno: String que indica de quién es el turno ('X' o 'O')
        agente: Objeto predictor de SageMaker para obtener movimientos del agente IA
    """

    def __init__(self, agente):
        """
        Inicializar el juego con un agente IA
        
        Args:
            agente: Predictor de SageMaker que genera movimientos del agente IA
        """
        self.tablero = np.zeros((3, 3))  # Tablero vacío 3x3
        self.juego_terminado = False     # El juego comienza activo
        self.turno = "X"                 # El agente IA (X) siempre comienza
        self.agente = agente             # Referencia al predictor del agente

    def iniciar(self):
        """
        Reiniciar el juego y comenzar una nueva partida
        
        Resetea el tablero, estado del juego y dibuja la interfaz
        El agente IA hace el primer movimiento automáticamente
        """
        self.tablero = np.zeros((3, 3))  # Limpiar tablero
        self.juego_terminado = False     # Reactivar el juego
        self.turno = "X"                 # El agente IA comienza
        self.dibujar_tablero()           # Crear interfaz gráfica
        self.mover_agente()              # Agente hace primer movimiento

    def marcar_tablero(self):
        """
        Actualizar la interfaz gráfica para mostrar las marcas X y O
        
        Busca posiciones con valor 1 (X) y -1 (O) en el tablero
        y actualiza los botones correspondientes con las letras apropiadas
        """
        # Encontrar todas las posiciones marcadas con X (valor 1)
        Xs = np.argwhere(self.tablero == 1)
        for X in Xs:
            # Convertir coordenadas 2D a índice 1D y marcar botón
            self.espacios[X[0] * 3 + X[1]].description = "X"
            
        # Encontrar todas las posiciones marcadas con O (valor -1)
        Os = np.argwhere(self.tablero == -1)
        for O in Os:
            # Convertir coordenadas 2D a índice 1D y marcar botón
            self.espacios[O[0] * 3 + O[1]].description = "O"

    def hacer_clic_espacio(self, accion, espacio):
        """
        Manejar el clic del usuario en una casilla del tablero
        
        Args:
            accion: Índice de la casilla clickeada (0-8)
            espacio: Widget del botón clickeado (no usado pero requerido por ipywidgets)
        """
        # Convertir índice 1D a coordenadas 2D del tablero
        fila = accion // 3
        columna = accion % 3

        # No permitir movimientos si el juego ya terminó
        if self.juego_terminado:
            return

        # Verificar si la casilla ya está ocupada
        if self.tablero[fila, columna] != 0:
            self.caja_texto.value = "Inválido"  # Mostrar mensaje de error
            return

        # Procesar movimiento del usuario (solo si es su turno)
        if self.turno == "O":
            self.tablero[fila, columna] = -1  # Marcar casilla con O (-1)
            self.marcar_tablero()             # Actualizar interfaz gráfica
            
            # Verificar si el usuario ganó
            if verificar_victoria(self.tablero) == -1:
                self.caja_texto.value = "Ganan las O"
                self.juego_terminado = True
            else:
                # Cambiar turno al agente IA
                self.turno = "X"
                self.caja_texto.value = "Turno de X"

        # Después del movimiento del usuario, el agente hace su movimiento
        self.mover_agente()

    def dibujar_tablero(self):
        """
        Crear y mostrar la interfaz gráfica del juego usando widgets de Jupyter
        
        Crea un tablero 3x3 de botones clickeables y una caja de texto para mensajes
        Cada botón está conectado a la función hacer_clic_espacio con su índice correspondiente
        """
        # Crear caja de texto para mostrar mensajes del juego
        self.caja_texto = widgets.Text(
            value="Turno de X", 
            layout=Layout(width="100px", height="50px")
        )
        
        # Lista para almacenar los 9 botones del tablero
        self.espacios = []

        # Crear 9 botones (uno por cada casilla del tablero)
        for i in range(9):
            espacio = widgets.Button(
                description="",                              # Texto del botón (vacío inicialmente)
                disabled=False,                             # Botón habilitado
                button_style="",                            # Estilo por defecto
                tooltip="Haz clic para hacer movimiento",   # Texto de ayuda
                icon="",                                    # Sin icono
                layout=Layout(width="75px", height="75px")  # Tamaño cuadrado
            )
            self.espacios.append(espacio)
            # Conectar evento de clic con el índice de la casilla
            espacio.on_click(partial(self.hacer_clic_espacio, i))
            
        # Organizar botones en una cuadrícula 3x3 usando HBox y VBox
        tablero = VBox([
            HBox([self.espacios[0], self.espacios[1], self.espacios[2]]),  # Fila superior
            HBox([self.espacios[3], self.espacios[4], self.espacios[5]]),  # Fila media
            HBox([self.espacios[6], self.espacios[7], self.espacios[8]]),  # Fila inferior
        ])
        
        # Mostrar el tablero y la caja de texto en el notebook
        display(VBox([tablero, self.caja_texto]))

        return

    def mover_agente(self):
        """
        Ejecutar el movimiento del agente IA usando el predictor de SageMaker
        
        El agente recibe el estado actual del tablero y devuelve probabilidades
        para cada acción posible. Se selecciona la acción válida con mayor probabilidad.
        Incluye manejo de errores con fallback a movimientos aleatorios.
        """
        # No hacer nada si el juego ya terminó
        if self.juego_terminado:
            return

        # Solo mover si es el turno del agente IA (X)
        if self.turno == "X":
            try:
                # Enviar estado del tablero al endpoint (aplanado como lista)
                respuesta = self.agente.predict(self.tablero.flatten().tolist())
                
                # Procesar respuesta del endpoint
                # El endpoint devuelve una lista con las probabilidades de cada acción
                if isinstance(respuesta, list) and len(respuesta) > 0:
                    probabilidades = respuesta[0]  # Primera (y única) lista de probabilidades
                else:
                    # Fallback: probabilidades uniformes si formato inesperado
                    probabilidades = [1/9] * 9
                
                # Seleccionar la primera acción válida con mayor probabilidad
                # np.argsort(-array) ordena índices de mayor a menor probabilidad
                for accion in np.argsort(-np.array(probabilidades)):
                    fila = accion // 3
                    columna = accion % 3
                    # Verificar si la casilla está vacía
                    if self.tablero[fila, columna] == 0:
                        self.tablero[accion // 3, accion % 3] = 1  # Marcar con X (1)
                        break
                        
            except Exception as e:
                # Fallback: movimiento aleatorio en caso de error del endpoint
                posiciones_vacias = np.argwhere(self.tablero == 0)
                if len(posiciones_vacias) > 0:
                    pos = posiciones_vacias[np.random.randint(len(posiciones_vacias))]
                    self.tablero[pos[0], pos[1]] = 1
            
            # Actualizar interfaz gráfica con el nuevo movimiento
            self.marcar_tablero()
            
            # Verificar condiciones de fin de juego
            if verificar_victoria(self.tablero) == 1:
                self.caja_texto.value = "Ganan las X"
                self.juego_terminado = True
            elif (self.tablero != 0).all():  # Tablero lleno
                self.caja_texto.value = "Empate"
                self.juego_terminado = True
            else:
                # Cambiar turno al usuario
                self.turno = "O"
                self.caja_texto.value = "Turno de O"


def verificar_victoria(tablero):
    """
    Verificar si hay un ganador en el tablero de tres en raya
    
    Args:
        tablero: Array numpy 3x3 con valores 1 (X), -1 (O), 0 (vacío)
    
    Returns:
        1: Ganan las X
        -1: Ganan las O  
        0: No hay ganador (juego continúa o empate)
    
    Verifica todas las condiciones de victoria:
    - 3 filas horizontales
    - 3 columnas verticales  
    - 2 diagonales
    """
    # Sumar valores por columnas (victoria vertical)
    v = tablero.sum(axis=0)
    # Sumar valores por filas (victoria horizontal)
    h = tablero.sum(axis=1)
    # Sumar diagonal principal (esquina superior izquierda a inferior derecha)
    dd = tablero[0, 0] + tablero[1, 1] + tablero[2, 2]
    # Sumar diagonal secundaria (esquina superior derecha a inferior izquierda)
    du = tablero[2, 0] + tablero[1, 1] + tablero[0, 2]

    # Verificar victoria de X (suma = 3 en cualquier línea)
    if max(v.max(), h.max()) == 3 or dd == 3 or du == 3:
        return 1
    # Verificar victoria de O (suma = -3 en cualquier línea)
    elif min(v.min(), h.min()) == -3 or dd == -3 or du == -3:
        return -1
    # No hay ganador
    else:
        return 0
