# Guardería

Prototipo de visión artificial que marca acercamientos entre una mano, un posible objeto y la boca de una persona en la zona vigilada. Apoya la observación de quien supervisa.

## Inicio rápido en Windows

Necesitas Git, **Python 3.13 de 64 bits** con el iniciador `py` de Windows y acceso a este repositorio privado. La primera ejecución requiere conexión a Internet para instalar dependencias y descargar los modelos de MediaPipe y el video de muestra.

```powershell
git clone https://github.com/miagisellemv07/guarderia.git
cd guarderia
.\iniciar.cmd
```

También puedes abrir `iniciar.cmd` con doble clic desde la carpeta clonada. El iniciador crea `.venv` e instala las dependencias allí. Los modelos y el video de muestra se conservan localmente para las siguientes ejecuciones.

La ventana abre directamente el **Caso 2** con un clip de 10 segundos. Después del análisis se detiene en la primera detección. Pulsa **Volver al inicio** y **Reproducir** para ver el clip completo, o selecciona un evento en el panel para saltar a ese momento. **Abrir otro video** analiza un archivo local con el Caso 2. **Caso 1 · Video original** abre la misma muestra con el perfil específico para la pieza azul.

Si la descarga automática de `input.mp4` falla, descarga el video desde su página de Pexels y ábrelo con **Abrir otro video**. También puedes guardarlo como `.demo/input.mp4` dentro del repositorio para que se cargue al iniciar.

## Cámara en vivo y sonido

1. Abre `iniciar.cmd` y elige **Cámara en vivo** cuando termine de cargar la demo.
2. Colócate frente a la cámara con buena luz. Para la prueba, acerca un objeto grande y visible a los labios, con la mano dentro del encuadre.
3. Si aparece una alerta roja, la computadora reproduce un tono al inicio del evento. El aviso ámbar solo se muestra en pantalla. Usa **Probar sonido** para comprobar el volumen.
4. Pulsa **Detener cámara** para soltar la cámara y volver al video que estabas viendo.

El modo en vivo usa la cámara predeterminada del equipo. Procesa la imagen localmente y funciona como vista previa, sin crear un archivo de video. Si Windows no permite abrirla, revisa el acceso a la cámara para aplicaciones de escritorio y cierra cualquier otra aplicación que la esté usando.

## Ejecución manual

Si prefieres preparar el entorno desde una terminal, ejecuta estos comandos en la carpeta del repositorio.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe demo.py
```

Para producir un MP4 anotado desde la terminal con el Caso 2, usa el video de muestra o proporciona un archivo local.

```powershell
.\.venv\Scripts\python.exe detector.py --caso 2
.\.venv\Scripts\python.exe detector.py --caso 2 --video muestra.mp4 --salida analizado.mp4 --diagnostico cuadros.csv
```

La interfaz guarda un MP4 anotado sin audio en `.demo/caso-1.mp4` o `.demo/caso-2.mp4`. El CSV opcional recoge los segundos, la presencia de rostro y manos, las distancias normalizadas y el estado de alerta por cuadro. Si cambia el encuadre, `--franja 0.30 0.57` permite ajustar el intervalo vertical admitido para la nariz del rostro que se sigue.

## Cómo detecta la aproximación

- **MediaPipe Face Landmarker** localiza los labios. En el Caso 1 la franja vertical ayuda a seguir al niño del clip. En el Caso 2 se prioriza inicialmente el rostro más prominente dentro de la zona y después se sigue su posición.
- **MediaPipe Hand Landmarker** localiza los dedos. El sistema relaciona la pieza con la mano mediante la distancia a su contorno y tolera pérdidas breves de la mano.
- **OpenCV** analiza una región de interés alrededor de la boca. El Caso 1 segmenta los azules en HSV. El Caso 2 combina saturación, contraste local, bordes y una referencia visual tomada de la palma para buscar candidatos en distintas condiciones de color. Ambos limpian las máscaras, extraen contornos y normalizan las distancias con el tamaño del rostro.
- La alerta requiere varios cuadros consecutivos de aproximación. Se mantiene brevemente cuando el objeto sale de la zona o deja de verse para evitar parpadeos.

El análisis sigue a una persona por vez. La precisión depende de la visibilidad de los dedos y los labios y del contraste de la pieza con la mano y el fondo. El aviso estima cercanía en la imagen. La supervisión y la identificación del peligro corresponden a la persona que revisa el evento.

La marca roja indica un **posible objeto cerca de la boca**. La marca ámbar invita a **revisar el acercamiento de la mano** cuando falta evidencia visual del objeto.

Video de prueba de Keira Burton. [Kid Putting Toys in Mouth, Pexels](https://www.pexels.com/video/kid-putting-toys-in-mouth-6622671/).
