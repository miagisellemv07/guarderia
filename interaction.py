"""Caso 3: marca movimientos rápidos de brazos para revisar el video."""

from __future__ import annotations

import argparse
import csv
import math
from collections import deque
from collections.abc import Callable
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from detector import CACHE, MODELS, Event, download, pixels

POSE_MODEL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
DEFAULT_ZONE = (0.12, 0.22, 0.88, 0.88)
DEFAULT_SPEED = 2.1
ARMS = ((11, 13, 15), (12, 14, 16))
SHOULDERS = (11, 12)
HIPS = (23, 24)
MOTION_WINDOW = 0.18
CONFIRM_SECONDS = 0.10
REVIEW_TAIL = 0.38
MIN_VISIBILITY = 0.52


class ArmMotion:
    """Estima la velocidad de las muñecas en longitudes de torso por segundo."""

    def __init__(self):
        self.history = [deque() for _ in ARMS]

    def reset(self):
        for history in self.history:
            history.clear()

    def update(self, seconds, points, visibility, zone):
        self.clear_old(seconds)
        if not visibility[list(SHOULDERS)].all():
            self.reset()
            return 0.0, []
        shoulders = points[list(SHOULDERS)].mean(axis=0)
        torso_length = body_scale(points, visibility)
        if torso_length < 18:
            self.reset()
            return 0.0, []

        speeds = []
        arms = []
        x0, y0, x1, y1 = zone
        for arm, history in zip(ARMS, self.history):
            if not visibility[list(arm)].all():
                history.clear()
                continue
            arm_points = points[list(arm)]
            wrist_x, wrist_y = arm_points[-1]
            arms.append(arm_points)
            relative_wrist = arm_points[-1] - shoulders
            if history:
                past_seconds, past_wrist, past_scale = history[0]
                elapsed = seconds - past_seconds
                if elapsed >= 0.075 and x0 <= wrist_x <= x1 and y0 <= wrist_y <= y1:
                    reference = (torso_length + past_scale) / 2
                    speeds.append(float(np.linalg.norm(relative_wrist - past_wrist) /
                                        (elapsed * reference)))
            history.append((seconds, relative_wrist, torso_length))
        return max(speeds, default=0.0), arms

    def clear_old(self, seconds):
        for history in self.history:
            while history and seconds - history[0][0] > MOTION_WINDOW:
                history.popleft()


def body_scale(points, visibility):
    shoulder_scale = np.linalg.norm(points[11] - points[12]) * 1.2
    if visibility[list(HIPS)].all():
        shoulder_middle = points[list(SHOULDERS)].mean(axis=0)
        hip_middle = points[list(HIPS)].mean(axis=0)
        return float(max(shoulder_scale, np.linalg.norm(shoulder_middle - hip_middle)))
    return float(shoulder_scale)


def select_person(poses, width, height, previous):
    candidates = []
    for pose in poses:
        points = pixels(pose, width, height)
        visibility = np.array([point.visibility >= MIN_VISIBILITY for point in pose])
        if not visibility[list(SHOULDERS)].all():
            continue
        shoulder = points[list(SHOULDERS)].mean(axis=0)
        length = body_scale(points, visibility)
        if length >= 18:
            candidates.append((points, visibility, shoulder, length))
    if not candidates:
        return None
    if previous is None:
        return max(candidates, key=lambda candidate: candidate[3])
    return min(candidates, key=lambda candidate: np.linalg.norm(candidate[2] - previous))


def draw_interaction(frame, seconds, zone, arms, speed, active):
    height, width = frame.shape[:2]
    shade = (63, 183, 247) if active else (226, 202, 91)
    x0, y0, x1, y1 = zone
    cv2.rectangle(frame, (x0, y0), (x1, y1), shade, 1, cv2.LINE_AA)
    for arm in arms:
        line = np.rint(arm).astype(np.int32)
        cv2.polylines(frame, [line], False, shade, 2, cv2.LINE_AA)
        cv2.circle(frame, tuple(line[-1]), 5, shade, -1, cv2.LINE_AA)
    header = max(42, height // 15)
    cv2.rectangle(frame, (0, 0), (width, header), (33, 23, 16), -1)
    cv2.rectangle(frame, (0, 0), (5, header), shade, -1)
    title = "REVISAR INTERACCION" if active else (
        "Seguimiento de brazos" if arms else "Postura no visible")
    size = max(0.30, min(0.70, width / 650))
    cv2.putText(frame, title, (13, header // 2), cv2.FONT_HERSHEY_SIMPLEX,
                size, (248, 248, 245), 1, cv2.LINE_AA)
    metric = f"{seconds:05.2f} s"
    if arms and width >= 210:
        metric += f"   |   {speed:.1f} torsos/s"
    cv2.putText(frame, metric, (13, header - 7), cv2.FONT_HERSHEY_SIMPLEX,
                size * 0.73, shade, 1, cv2.LINE_AA)


def analyze_interaction(
    source: Path,
    output: Path,
    progress: Callable[[float], None] = lambda fraction: None,
    *,
    zone=DEFAULT_ZONE,
    threshold=DEFAULT_SPEED,
    diagnostics: Path | None = None,
) -> list[Event]:
    """Exporta un video anotado y devuelve los intervalos que requieren revisión."""
    source, output = Path(source), Path(output)
    if source.resolve() == output.resolve():
        raise ValueError("El video de entrada y el de salida deben ser archivos diferentes.")
    left, top, right, bottom = zone
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError("Los límites de la zona deben estar ordenados y entre 0 y 1.")
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("El umbral de velocidad debe ser positivo.")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.stem + ".part.mp4")
    capture = cv2.VideoCapture(str(source))
    writer = None
    diagnostic_file = None
    succeeded = False
    events = []
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"No se pudo leer el video {source.name}.")
        total = max(1, capture.get(cv2.CAP_PROP_FRAME_COUNT))
        model_path = download(POSE_MODEL, MODELS / "pose_landmarker_lite.task")
        tasks = mp.tasks.vision
        options = tasks.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=tasks.RunningMode.VIDEO,
            num_poses=2,
            min_pose_detection_confidence=0.45,
            min_pose_presence_confidence=0.45,
            min_tracking_confidence=0.45,
        )
        if diagnostics:
            diagnostic_file = Path(diagnostics).open("w", newline="", encoding="utf-8")
            log = csv.writer(diagnostic_file)
            log.writerow(("segundos", "brazos_visibles", "velocidad_torsos_por_segundo", "aviso"))
        motion = ArmMotion()
        previous_thumbnail = previous_person = None
        high_since = None
        last_high = -math.inf
        active = None
        frame_index = 0
        with tasks.PoseLandmarker.create_from_options(options) as model:
            while True:
                ok, original = capture.read()
                if not ok:
                    break
                height, width = original.shape[:2]
                scale = min(1.0, 854 / max(height, width))
                width = max(2, int(width * scale) // 2 * 2)
                height = max(2, int(height * scale) // 2 * 2)
                frame = cv2.resize(original, (width, height), interpolation=cv2.INTER_AREA)
                region = (int(left * width), int(top * height),
                          int(right * width), int(bottom * height))
                if writer is None:
                    writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps, (width, height))
                    if not writer.isOpened():
                        raise RuntimeError("OpenCV no pudo crear el video de salida.")
                seconds = frame_index / fps
                thumbnail = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (48, 48))
                if (previous_thumbnail is not None and
                        float(cv2.absdiff(thumbnail, previous_thumbnail).mean()) > 32):
                    motion.reset()
                    previous_person = high_since = active = None
                previous_thumbnail = thumbnail

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = model.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                    max(frame_index, round(1000 * seconds)))
                person = select_person(result.pose_landmarks, width, height, previous_person)
                speed, arms = 0.0, []
                if person is None:
                    motion.reset()
                    previous_person = None
                else:
                    points, visibility, center, torso_length = person
                    if (previous_person is not None and
                            np.linalg.norm(center - previous_person) > torso_length * 0.40):
                        motion.reset()
                        high_since = active = None
                    previous_person = center
                    speed, arms = motion.update(seconds, points, visibility, region)

                if speed >= threshold:
                    if high_since is None:
                        high_since = seconds
                    last_high = seconds
                    if active is None and seconds - high_since + 1e-8 >= CONFIRM_SECONDS:
                        active = Event(seconds, seconds, "interaccion")
                        events.append(active)
                else:
                    high_since = None
                if active is not None:
                    if seconds - last_high > REVIEW_TAIL:
                        active = None
                    else:
                        active.end = seconds

                draw_interaction(frame, seconds, region, arms, speed, active is not None)
                writer.write(frame)
                if diagnostic_file:
                    log.writerow((round(seconds, 3), len(arms), round(speed, 3),
                                  int(active is not None)))
                frame_index += 1
                if frame_index % 6 == 0:
                    progress(min(0.99, frame_index / total))
        if frame_index == 0:
            raise ValueError("El video no contiene cuadros legibles.")
        succeeded = True
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if diagnostic_file is not None:
            diagnostic_file.close()
        if not succeeded:
            temporary.unlink(missing_ok=True)
    temporary.replace(output)
    progress(1)
    return events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--salida", type=Path, default=CACHE / "caso-3.mp4")
    parser.add_argument("--zona", type=float, nargs=4, default=DEFAULT_ZONE,
                        metavar=("IZQ", "ARRIBA", "DER", "ABAJO"))
    parser.add_argument("--umbral", type=float, default=DEFAULT_SPEED,
                        help="Velocidad en longitudes de torso por segundo.")
    parser.add_argument("--diagnostico", type=Path)
    args = parser.parse_args()
    events = analyze_interaction(args.video, args.salida, zone=args.zona, threshold=args.umbral,
                                 diagnostics=args.diagnostico)
    for event in events:
        print(f"Revisar interacción: {event.start:.2f} a {event.end:.2f} s")
    print(f"Eventos: {len(events)}. Video: {args.salida}")


if __name__ == "__main__":
    main()
