"""Detecta aproximaciones de objetos y manos a los labios en video."""

from __future__ import annotations

import argparse
import csv
import math
import time
import urllib.request
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".demo"
MODELS = ROOT / ".models"
SAMPLE = CACHE / "input.mp4"
SAMPLE_URL = "https://videos.pexels.com/video-files/6622671/6622671-hd_720_1280_24fps.mp4"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/{0}/{0}/float16/1/{0}.task"
LIPS = (61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91)
FINGERS = (4, 7, 8, 11, 12, 15, 16, 19, 20)


@dataclass
class Event:
    start: float
    end: float
    kind: str = "objeto"


def download(url: str, destination: Path) -> Path:
    if destination.is_file() and destination.stat().st_size:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "Guarderia-Demo/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=45) as response, temporary.open("wb") as output:
            while chunk := response.read(128 * 1024):
                output.write(chunk)
        temporary.replace(destination)
    except OSError as error:
        raise RuntimeError(f"No se pudo descargar {destination.name}. {error}") from error
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def pixels(landmarks, width, height, y_offset=0):
    return np.array([(point.x * width, point.y * height + y_offset) for point in landmarks])


def nearest_polygon(points, polygon):
    # La distancia se mide al borde visible de la pieza (cero en su interior).
    return min(max(0.0, -cv2.pointPolygonTest(polygon, tuple(point), True)) for point in points)


def object_contours(frame, mouth, scale, case, hands):
    height, width = frame.shape[:2]
    x, y = mouth
    horizontal = max(35, int(scale * 2.65))
    vertical = max(26, int(scale * 1.75))
    left, right = max(0, int(x) - horizontal), min(width, int(x) + horizontal)
    top, bottom = max(0, int(y) - vertical), min(height, int(y) + vertical)
    if left >= right or top >= bottom:
        return None, []
    roi = frame[top:bottom, left:right]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    kernel = np.ones((3, 3), np.uint8)
    if case == 1:
        masks = [cv2.inRange(hsv, (93, 115, 72), (132, 255, 255))]
    else:
        masks = varied_object_masks(frame, roi, hsv, hands, kernel)
    objects = []
    offset = np.array([[[left, top]]], dtype=np.int32)
    for mask in masks:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if not 12 <= area <= 2.3 * scale ** 2:
                continue
            if case == 2:
                _, _, object_width, object_height = cv2.boundingRect(contour)
                if (max(object_width, object_height) > 1.20 * scale or
                        area < 0.20 * object_width * object_height):
                    continue
            objects.append(contour + offset)
    return (left, top, right, bottom), objects


def varied_object_masks(frame, roi, hsv, hands, kernel):
    if not hands:
        return []
    # Separar claro y oscuro evita que una pieza neutra se fusione con el fondo.
    hue, saturation, value = cv2.split(hsv)
    chromatic = (saturation > 105) & (value > 48)
    pale = (saturation < 55) & (value > 175)
    dark = value < 80
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 35, 95)
    near_edges = cv2.dilate(edges, kernel, iterations=2) > 0
    # Compara con el tono y la saturación observados en las palmas del cuadro.
    # El umbral depende de la imagen, sin una paleta fija de tonos de piel.
    height, width = frame.shape[:2]
    resembles_hand = np.zeros_like(chromatic)
    for hand in hands:
        palm = hand[[0, 5, 9, 13, 17]].mean(axis=0).astype(int)
        x, y = np.clip(palm, (0, 0), (width - 1, height - 1))
        patch = frame[max(0, y - 2):y + 3, max(0, x - 2):x + 3]
        reference = np.median(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3), axis=0)
        hue_gap = np.abs(hue.astype(float) - reference[0])
        hue_gap = np.minimum(hue_gap, 180 - hue_gap)
        resembles_hand |= ((hue_gap < 12) & (np.abs(saturation - reference[1]) < 58)
                           & (np.abs(value - reference[2]) < 60))
    return [np.uint8(mask) * 255 for mask in (chromatic & ~resembles_hand,
            pale & near_edges & ~resembles_hand, dark & near_edges & ~resembles_hand)]


def analyze(source, output, progress=lambda fraction: None, diagnostics=None,
            monitor_band=None, case=1):
    """Guarda una copia anotada y devuelve los intervalos detectados en segundos."""
    return _analyze(source, output, progress, diagnostics, monitor_band, case)


def analyze_camera(on_frame, stop, camera_index=0):
    """Procesa la cámara con Caso 2 y entrega cuadros sin escribir un video."""
    if not stop.is_set():
        _analyze(camera_index, None, lambda fraction: None, None, (0.03, 0.86), 2, on_frame, stop)


def confirmed(count, elapsed, duration, minimum, fps):
    if fps is None:
        return count >= minimum and elapsed >= duration
    return count >= max(minimum, math.ceil(fps * duration))


def _analyze(source, output, progress, diagnostics, monitor_band, case, on_frame=None, stop=None):
    if case not in (1, 2):
        raise ValueError("El caso debe ser 1 o 2.")
    if monitor_band is None:
        monitor_band = (0.30, 0.57) if case == 1 else (0.10, 0.72)
    if not 0 <= monitor_band[0] < monitor_band[1] <= 1:
        raise ValueError("La franja del rostro debe estar entre 0 y 1.")
    camera = on_frame is not None
    temporary = None
    if not camera:
        source, output = Path(source), Path(output)
        if source.resolve() == output.resolve():
            raise ValueError("El video de entrada y el de salida deben ser archivos diferentes.")
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(output.stem + ".part.mp4")
    tasks = mp.tasks.vision
    capture = cv2.VideoCapture(source if camera else str(source))
    writer = None
    events = []
    frame_index = 0
    last_timestamp = -1
    close_frames = 0
    first_evidence = 0.0
    active = None
    last_evidence = -math.inf
    last_hand_match = -math.inf
    hand_close_frames = 0
    first_hand_near = 0.0
    last_hand_near = -math.inf
    hand_event = None
    tracked_center = None
    previous_nose = None
    camera_start = None
    missed_frames = 0
    succeeded = False
    try:
        if not capture.isOpened():
            if camera:
                raise RuntimeError("No se pudo abrir la cámara. Comprueba que Windows permita el acceso y que ninguna otra app la esté usando.")
            raise ValueError(f"No se pudo abrir el video {source.name}.")
        fps = None
        total = 0
        if camera:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(fps) or fps <= 0:
                raise ValueError("El video debe tener una frecuencia de cuadros válida.")
            total = max(1, capture.get(cv2.CAP_PROP_FRAME_COUNT))
        with ExitStack() as stack:
            options = {}
            for name in ("face_landmarker", "hand_landmarker"):
                path = download(MODEL_URL.format(name), MODELS / f"{name}.task")
                options[name] = mp.tasks.BaseOptions(model_asset_path=str(path))
            face_model = stack.enter_context(tasks.FaceLandmarker.create_from_options(
                tasks.FaceLandmarkerOptions(
                    base_options=options["face_landmarker"], running_mode=tasks.RunningMode.VIDEO,
                    num_faces=2, min_face_detection_confidence=0.40,
                    min_face_presence_confidence=0.40, min_tracking_confidence=0.45)))
            hand_model = stack.enter_context(tasks.HandLandmarker.create_from_options(
                tasks.HandLandmarkerOptions(
                    base_options=options["hand_landmarker"], running_mode=tasks.RunningMode.VIDEO,
                    num_hands=2, min_hand_detection_confidence=0.38,
                    min_hand_presence_confidence=0.38, min_tracking_confidence=0.40)))
            log = None
            if diagnostics:
                log = csv.writer(stack.enter_context(Path(diagnostics).open("w", newline="")))
                log.writerow(("time", "face", "hands", "objects", "lip_dist", "hand_dist",
                              "evidence", "alert", "hand_notice"))
            while stop is None or not stop.is_set():
                ok, original = capture.read()
                if not ok:
                    if camera and not stop.is_set():
                        missed_frames += 1
                        close_frames = hand_close_frames = 0
                        if missed_frames < 5:
                            stop.wait(0.05)
                            continue
                        raise RuntimeError("Se perdió la imagen de la cámara. Vuelve a abrirla desde la demo.")
                    break
                missed_frames = 0
                if camera:
                    captured_at = time.monotonic()
                    if camera_start is None:
                        camera_start = captured_at
                    seconds = captured_at - camera_start
                    original = cv2.flip(original, 1)
                else:
                    seconds = frame_index / fps
                height, width = original.shape[:2]
                ratio = min(1.0, 854 / max(width, height))
                width, height = max(2, int(width * ratio) // 2 * 2), max(2, int(height * ratio) // 2 * 2)
                frame = cv2.resize(original, (width, height), interpolation=cv2.INTER_AREA)
                if not camera and writer is None:
                    writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps, (width, height))
                    if not writer.isOpened():
                        raise RuntimeError("OpenCV no pudo crear el video de salida.")
                timestamp = max(last_timestamp + 1, round(seconds * 1000))
                last_timestamp = timestamp
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                faces = face_model.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp).face_landmarks
                valid_faces = [
                    pixels(face, width, height) for face in faces
                    if monitor_band[0] <= face[1].y <= monitor_band[1]
                ]
                hand_top = max(0, int((monitor_band[0] - 0.08) * height))
                hand_bottom = min(height, int((monitor_band[1] + 0.21) * height))
                hands = hand_model.detect_for_video(mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=np.ascontiguousarray(rgb[hand_top:hand_bottom])), timestamp).hand_landmarks
                hands_px = [pixels(hand, width, hand_bottom - hand_top, hand_top) for hand in hands]
                fingertips = [hand[list(FINGERS)] for hand in hands_px]
                face = None
                if valid_faces:
                    face = min(valid_faces, key=lambda candidate: (
                        np.linalg.norm(candidate[1] - previous_nose) if previous_nose is not None
                        else (abs(candidate[1, 1] - height * sum(monitor_band) / 2) if case == 1
                              else -np.linalg.norm(candidate[234] - candidate[454]))
                    ))
                    previous_nose = face[1]
                region = contour = lips = None
                objects = []
                lip_distance = hand_distance = math.inf
                evidence = False
                hand_near = False
                if face is not None:
                    lips = face[list(LIPS)]
                    center = lips.mean(axis=0)
                    face_width = float(np.linalg.norm(face[234] - face[454]))
                    scale = max(13.0, 0.34 * face_width,
                                float(np.linalg.norm(face[61] - face[291])))
                    if case == 2:
                        hand_near = any(np.linalg.norm(points[:, None] - lips, axis=2).min()
                                        < scale * 0.33 for points in fingertips)
                    region, objects = object_contours(frame, center, scale, case, hands_px)
                    if objects:
                        candidates = []
                        for obj in objects:
                            lip_gap = nearest_polygon(lips, obj) / scale
                            object_center = obj.reshape(-1, 2).mean(axis=0)
                            if case == 2 and not any(np.linalg.norm(points - object_center,
                                                                    axis=1).min() < scale * 0.70
                                                     for points in fingertips):
                                continue
                            hand_gap = min((nearest_polygon(points, obj) / scale
                                            for points in fingertips), default=math.inf)
                            candidates.append((lip_gap, hand_gap, object_center, obj))
                        held = [item for item in candidates if item[0] < 1.50 and item[1] < 0.53]
                        if held:
                            lip_distance, hand_distance, tracked_center, contour = min(
                                held, key=lambda item: item[0] + 0.5 * item[1])
                            last_hand_match = seconds
                        elif candidates and tracked_center is not None and seconds - last_hand_match <= 0.22:
                            closest = min(candidates, key=lambda item: np.linalg.norm(
                                item[2] - tracked_center))
                            if np.linalg.norm(closest[2] - tracked_center) < scale * 0.43:
                                lip_distance, hand_distance, tracked_center, contour = closest
                        evidence = lip_distance < 0.43
                if evidence:
                    if close_frames == 0:
                        first_evidence = seconds
                    close_frames += 1
                    last_evidence = seconds
                else:
                    close_frames = 0
                object_started = active is None and confirmed(
                    close_frames, seconds - first_evidence, 0.10, 2, fps)
                if object_started:
                    active = Event(seconds, seconds)
                    if not camera:
                        events.append(active)
                if active is not None:
                    if seconds - last_evidence > 0.25:
                        active = None
                    else:
                        active.end = seconds
                if case == 2:
                    if hand_near and active is None and not evidence:
                        if hand_close_frames == 0:
                            first_hand_near = seconds
                        last_hand_near = seconds
                        hand_close_frames += 1
                    else:
                        hand_close_frames = 0
                    if hand_event is None and confirmed(
                            hand_close_frames, seconds - first_hand_near, 0.18, 3, fps):
                        hand_event = Event(seconds, seconds, "mano")
                        if not camera:
                            events.append(hand_event)
                    if hand_event is not None:
                        if active is not None or seconds - last_hand_near > 0.18:
                            hand_event = None
                        else:
                            hand_event.end = seconds
                annotate(frame, seconds, lips, region, contour, fingertips, active is not None,
                         evidence, hand_event is not None)
                if camera:
                    kind = "objeto" if active else "mano" if hand_event else None
                    on_frame(frame, seconds, kind, object_started)
                else:
                    writer.write(frame)
                if log:
                    log.writerow((round(seconds, 3), int(face is not None), len(hands), len(objects),
                                  round(lip_distance, 2), round(hand_distance, 2),
                                  int(evidence), int(active is not None), int(hand_event is not None)))
                frame_index += 1
                if not camera and frame_index % 6 == 0:
                    progress(min(0.99, frame_index / total))
        if not camera and frame_index == 0:
            raise ValueError("El video no contiene cuadros que se puedan leer.")
        succeeded = True
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if temporary is not None and not succeeded:
            temporary.unlink(missing_ok=True)
    if camera:
        return
    temporary.replace(output)
    progress(1)
    return events


def annotate(frame, seconds, lips, region, contour, fingertips, alert, evidence, hand_notice):
    height, width = frame.shape[:2]
    cyan = (242, 220, 74)
    red = (67, 78, 250)
    color = red if alert else (64, 182, 250) if hand_notice else cyan
    if region:
        x0, y0, x1, y1 = region
        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x1, y1), color, 1)
        cv2.addWeighted(overlay, 0.50, frame, 0.50, 0, frame)
        cv2.polylines(frame, [np.rint(lips).astype(np.int32)], True, color, 2, cv2.LINE_AA)
    if contour is not None:
        cv2.drawContours(frame, [contour], -1, color, 2, cv2.LINE_AA)
    if region:
        for points in fingertips:
            for x, y in points.astype(int):
                if x0 <= x <= x1 and y0 <= y <= y1:
                    cv2.circle(frame, (x, y), 2, (183, 244, 159), -1, cv2.LINE_AA)
    box_height = max(40, height // 14)
    cv2.rectangle(frame, (0, 0), (width, box_height), (33, 23, 16), -1)
    cv2.rectangle(frame, (0, 0), (max(4, width // 125), box_height), color, -1)
    label = ("ALERTA  |  Objeto cerca de la boca" if alert else
             "REVISAR  |  Mano cerca de la boca" if hand_notice else
             "Observando aproximacion" if evidence else
             "Rostro fuera de la zona" if lips is None else "Monitoreo activo")
    scale = max(0.32, min(0.64, width / 760))
    cv2.putText(frame, label, (14, box_height // 2 + 3), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (246, 245, 241), 1, cv2.LINE_AA)
    cv2.putText(frame, f"{seconds:05.2f} s", (14, box_height - 6), cv2.FONT_HERSHEY_SIMPLEX,
                scale * 0.76, color, 1, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, help="Archivo de entrada. Sin argumento usa Pexels.")
    parser.add_argument("--salida", type=Path)
    parser.add_argument("--caso", type=int, choices=(1, 2), help="1: azul. 2: objetos variados.")
    parser.add_argument("--diagnostico", type=Path)
    parser.add_argument("--franja", nargs=2, type=float,
                        metavar=("ARRIBA", "ABAJO"), help="Zona vertical del rostro, entre 0 y 1.")
    args = parser.parse_args()
    case = args.caso or (2 if args.video else 1)
    output = args.salida or CACHE / ("resultado.mp4" if case == 1 else "video-analizado.mp4")
    source = args.video or download(SAMPLE_URL, SAMPLE)
    events = analyze(source, output, diagnostics=args.diagnostico, monitor_band=args.franja, case=case)
    print(f"Video analizado: {output}")
    for index, event in enumerate(events, 1):
        label = "Objeto" if event.kind == "objeto" else "Revisar mano"
        print(f"{label} {index}: {event.start:.2f}–{event.end:.2f} s")
    print(f"Total de eventos: {len(events)}")


if __name__ == "__main__":
    main()
