# Guardería

Prototipo de visión artificial que marca acercamientos entre una mano, un posible objeto y la boca de una persona en la zona vigilada. Apoya la observación de quien supervisa.

## Casos

- **Caso 1 · Video original**. Usa el clip de 10 segundos con un niño, un adulto y una pieza azul. El perfil de detección azul corresponde a la versión etiquetada como `caso-1`.
- **Caso 2 · Abrir otro video**. Busca contornos de objetos coloreados, claros y oscuros cerca de los dedos. La marca roja indica un **posible objeto**. La marca ámbar indica un **acercamiento de mano para revisar** cuando no hay un contorno de objeto asociado.
- **Caso 3 · Interacción**. Usa MediaPipe Pose para seguir hombros, codos y muñecas. Estima el movimiento de cada muñeca respecto de los hombros y lo normaliza por el tamaño del torso. La marca ámbar **Revisar interacción** indica movimiento rápido sostenido dentro de la zona marcada con OpenCV. El aviso permite localizar un momento del video para revisión humana. La velocidad por sí sola tampoco distingue una acción cotidiana de un incidente.

## Ejecutar en Windows

Desde la carpeta del repositorio, con Python 3.13 de 64 bits:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe demo.py
```

La primera ejecución descarga los modelos de MediaPipe y el video de muestra. Tras analizar el clip, la ventana se detiene en el primer evento. **Volver al inicio** y **Reproducir** muestran la secuencia completa. Selecciona un evento en el panel para saltar a ese momento. **Caso 1 · Video original** vuelve a cargar la muestra.

Para producir un MP4 anotado sin la interfaz:

```powershell
.\.venv\Scripts\python.exe detector.py
.\.venv\Scripts\python.exe detector.py --caso 2 --video muestra.mp4 --salida analizado.mp4 --diagnostico cuadros.csv
.\.venv\Scripts\python.exe interaction.py --video muestra.mp4 --salida interaccion.mp4 --diagnostico movimiento.csv
```

La interfaz guarda el video anotado en `.demo/caso-1.mp4` o `.demo/caso-2.mp4`. El CSV opcional recoge los segundos, la presencia de rostro y manos, las distancias normalizadas y el estado de alerta por cuadro. Si cambia el encuadre, `--franja 0.30 0.57` permite ajustar el intervalo vertical admitido para la nariz del rostro que se sigue.

En el Caso 3, elige un archivo de video local desde la interfaz o ábrelo con `demo.py --interaccion muestra.mp4`. El resultado se guarda en `.demo/caso-3.mp4`. En la consola, `--zona IZQ ARRIBA DER ABAJO` acepta coordenadas entre 0 y 1 y `--umbral` ajusta la velocidad en longitudes estimadas de torso por segundo. El CSV registra la velocidad, la visibilidad de los brazos y los avisos por cuadro.

## Cómo detecta la aproximación

- **MediaPipe Face Landmarker** localiza los labios. En el Caso 1 la franja vertical ayuda a seguir al niño del clip. En el Caso 2 se prioriza inicialmente el rostro más prominente dentro de la zona y después se sigue su posición.
- **MediaPipe Hand Landmarker** localiza los dedos. El sistema relaciona la pieza con la mano mediante la distancia a su contorno y tolera pérdidas breves de la mano.
- **OpenCV** analiza una región de interés alrededor de la boca. El Caso 1 segmenta los azules en HSV. El Caso 2 combina saturación, contraste local, bordes y una referencia visual tomada de la palma para buscar candidatos en distintas condiciones de color. Ambos limpian las máscaras, extraen contornos y normalizan las distancias con el tamaño del rostro.
- La alerta requiere varios cuadros consecutivos de aproximación. Se mantiene brevemente cuando el objeto sale de la zona o deja de verse para evitar parpadeos.

El análisis sigue a una persona por vez. La precisión depende de la visibilidad de los dedos y los labios y del contraste de la pieza con la mano y el fondo. El aviso estima cercanía en la imagen. La supervisión y la identificación del peligro corresponden a la persona que revisa el evento.

Video de prueba: [Kid Putting Toys in Mouth, Keira Burton en Pexels](https://www.pexels.com/video/kid-putting-toys-in-mouth-6622671/).
