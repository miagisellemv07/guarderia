# Guardería

Prototipo de visión artificial que marca cuándo un objeto azul sostenido con la mano se acerca a la boca de una persona en la zona vigilada. La demo usa un clip de 10 segundos con un niño, un adulto y una pieza azul. El sistema está calibrado para esa escena y apoya la observación de quien supervisa.

## Ejecutar en Windows

Desde la carpeta del repositorio, con Python 3.13 de 64 bits:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe demo.py
```

La primera ejecución descarga los modelos de MediaPipe y el video de muestra. Tras analizar el clip, la ventana se detiene en el primer evento. **Volver al inicio** y **Reproducir** muestran la secuencia completa. Selecciona una alerta en el panel para saltar a ese momento. **Abrir otro video** analiza un archivo local con la misma configuración.

Para producir un MP4 anotado sin la interfaz:

```powershell
.\.venv\Scripts\python.exe detector.py
.\.venv\Scripts\python.exe detector.py --video muestra.mp4 --salida analizado.mp4 --diagnostico cuadros.csv
```

La salida de la demo se guarda en `.demo/resultado.mp4`. El CSV opcional recoge los segundos, la presencia de rostro y manos, las distancias normalizadas y el estado de alerta por cuadro. Si cambia el encuadre, `--franja 0.30 0.57` permite ajustar el intervalo vertical admitido para la nariz del rostro que se sigue.

## Cómo detecta la aproximación

- **MediaPipe Face Landmarker** localiza los labios. La franja vertical y la continuidad de la posición ayudan a seguir al niño del clip, con el adulto al fondo.
- **MediaPipe Hand Landmarker** localiza los dedos. El sistema relaciona la pieza con la mano mediante la distancia a su contorno y tolera pérdidas breves de la mano.
- **OpenCV** recorta una región de interés alrededor de la boca, segmenta azules en HSV, limpia la máscara con operaciones morfológicas y extrae contornos. Las distancias se normalizan con el tamaño del rostro.
- La alerta requiere varios cuadros consecutivos de aproximación. Se mantiene brevemente cuando el objeto sale de la zona o deja de verse para evitar parpadeos.

El análisis usa una cámara y una región vigilada por vez. El alcance de la demo es un objeto azul visible y una toma similar a la del video. La alerta indica cercanía basada en la imagen, sin inferir ingestión ni clasificar el peligro de la pieza.

Video de prueba: [Kid Putting Toys in Mouth, Keira Burton en Pexels](https://www.pexels.com/video/kid-putting-toys-in-mouth-6622671/).
